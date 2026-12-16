/* p-par / fitq-ep2's dense BF16 projections for the dsv41 family on HIP (registered in registry.json as group "dense";
 * dense.zig launches them, hip_load.zig binds them).
 *
 * Decode / verify GEMV (100% row-invariant: every row sums the exact same K tiles in the exact same order regardless of
 * batch size):
 *   - tf_ds_dense_gemv / tf_ds_dense_gemv_bf16: WCols=1 (8 cols/block, 256 threads, <=43 VGPRs, 0 spills), K-staggered
 *     packed-uint4 main loop + uint2 128-element tail. Breaks 8 KB power-of-2 stride conflicts on K=4096 (wo_b, wo_a).
 *   - tf_ds_dense_gemv_w2 / tf_ds_dense_gemv_bf16_w2: WCols=2 (16 cols/block, 256 threads, <=64 VGPRs, 0 spills), for
 *     K >= 5120 and N >= 1024 (wq_a, head) where sharing x across 2 columns maximizes LPDDR5X utilization.
 *   - tf_ds_dense_shared_swiglu: fused shared-expert gate (w1) + up (w3, staggered by +shift tiles to avoid 256 KB
 *     channel conflict) + FP32 SwiGLU clamp/silu -> BF16 h in one launch (decode windows).
 *   - tf_ds_dense_woa_bf16: fused multi-group (<=4) wo_a BF16->BF16 GEMV in one launch (decode windows).
 *
 * Prefill GEMM (BF16 in, FP32 compute & out, optional accumulate):
 *   - tf_ds_dense_gemm_wmma_128_f32 (BM=128, BN=128, BK=32, 256 threads, 0 spills)
 *   - tf_ds_dense_gemm_wmma_64_f32  (BM=64,  BN=64,  BK=32, 128 threads, 0 spills)
 *   Native gfx1151 WMMA_F32_16x16x16_BF16 with 8-row L2/MALL tile swizzle, K-staggered start, and register prefetch,
 *   replacing rocBLAS's scalar BSS fallback (4x-7x faster on gfx1151).
 *
 * tf_ds_dense_swiglu & tf_ds_dense_edit: kept exact for prefill shared experts and rank-1 edited weights. */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"

#define TF_DS_DENSE_WAVES 8
#define TF_DS_DENSE_PASS 4

static __device__ inline float tf_ds_dot_u4_bf16(uint4 wv, uint4 xv, float a) {
    a = fmaf(__uint_as_float(wv.x << 16),         __uint_as_float(xv.x << 16),         a);
    a = fmaf(__uint_as_float(wv.x & 0xffff0000u), __uint_as_float(xv.x & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.y << 16),         __uint_as_float(xv.y << 16),         a);
    a = fmaf(__uint_as_float(wv.y & 0xffff0000u), __uint_as_float(xv.y & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.z << 16),         __uint_as_float(xv.z << 16),         a);
    a = fmaf(__uint_as_float(wv.z & 0xffff0000u), __uint_as_float(xv.z & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.w << 16),         __uint_as_float(xv.w << 16),         a);
    a = fmaf(__uint_as_float(wv.w & 0xffff0000u), __uint_as_float(xv.w & 0xffff0000u), a);
    return a;
}

static __device__ inline float tf_ds_dot_u2_bf16(uint2 wv, uint2 xv, float a) {
    a = fmaf(__uint_as_float(wv.x << 16),         __uint_as_float(xv.x << 16),         a);
    a = fmaf(__uint_as_float(wv.x & 0xffff0000u), __uint_as_float(xv.x & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.y << 16),         __uint_as_float(xv.y << 16),         a);
    a = fmaf(__uint_as_float(wv.y & 0xffff0000u), __uint_as_float(xv.y & 0xffff0000u), a);
    return a;
}

static __device__ inline float tf_ds_wave_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

template <int WCols, bool OutBf16>
static __device__ void tf_ds_dense_gemv_body(const uint16_t* __restrict__ w, const uint16_t* __restrict__ x,
                                             void* __restrict__ y, int32_t k, int32_t n, int32_t rows,
                                             int64_t ldx, int64_t ldy, int32_t accumulate) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int wid = blockIdx.x * TF_DS_DENSE_WAVES + wave;
    const int c0 = wid * WCols;
    if (c0 >= n) return;
    const uint16_t* wc[WCols];
#pragma unroll
    for (int c = 0; c < WCols; ++c) wc[c] = w + int64_t(min(c0 + c, n - 1)) * k;

    const int ntiles = k >> 8;
    const int t0 = (ntiles > 0) ? ((wid * 3) % ntiles) : 0;
    const int k256 = ntiles << 8;

    for (int r0 = 0; r0 < rows; r0 += TF_DS_DENSE_PASS) {
        const int rr = min(TF_DS_DENSE_PASS, rows - r0);
        float acc[WCols][TF_DS_DENSE_PASS];
#pragma unroll
        for (int c = 0; c < WCols; ++c)
#pragma unroll
            for (int r = 0; r < TF_DS_DENSE_PASS; ++r) acc[c][r] = 0.0f;

        for (int step = 0; step < ntiles; ++step) {
            int ti = t0 + step;
            if (ti >= ntiles) ti -= ntiles;
            const int t = ti << 8;
            uint4 wv[WCols];
#pragma unroll
            for (int c = 0; c < WCols; ++c) wv[c] = *reinterpret_cast<const uint4*>(wc[c] + t + lane * 8);
            for (int r = 0; r < rr; ++r) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + int64_t(r0 + r) * ldx + t + lane * 8);
#pragma unroll
                for (int c = 0; c < WCols; ++c) acc[c][r] = tf_ds_dot_u4_bf16(wv[c], xv, acc[c][r]);
            }
        }
        if (k256 < k) {
            uint2 wv[WCols];
#pragma unroll
            for (int c = 0; c < WCols; ++c) wv[c] = *reinterpret_cast<const uint2*>(wc[c] + k256 + lane * 4);
            for (int r = 0; r < rr; ++r) {
                const uint2 xv = *reinterpret_cast<const uint2*>(x + int64_t(r0 + r) * ldx + k256 + lane * 4);
#pragma unroll
                for (int c = 0; c < WCols; ++c) acc[c][r] = tf_ds_dot_u2_bf16(wv[c], xv, acc[c][r]);
            }
        }
#pragma unroll
        for (int c = 0; c < WCols; ++c) {
            const int col = c0 + c;
            if (col >= n) break;
            for (int r = 0; r < rr; ++r) {
                const float v = tf_ds_wave_sum(acc[c][r]);
                if (lane == 0) {
                    if constexpr (OutBf16) {
                        reinterpret_cast<__hip_bfloat16*>(y)[int64_t(r0 + r) * ldy + col] = __float2bfloat16(v);
                    } else {
                        float* out = reinterpret_cast<float*>(y) + int64_t(r0 + r) * ldy + col;
                        *out = accumulate ? (*out + v) : v;
                    }
                }
            }
        }
    }
}

// y [rows, n] fp32 (rows ldy apart) = (y +) x [rows, k] bf16 (rows ldx apart) . w^T, w bf16 [n, k].
// WCols=1 (8 output cols/block, grid (n + 7) / 8). k a multiple of 128; w and x's rows 16-byte aligned.
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_gemv(const uint16_t* w, const uint16_t* x, float* y, int32_t k,
                                                                   int32_t n, int32_t rows, int64_t ldx, int64_t ldy,
                                                                   int32_t accumulate) {
    tf_ds_dense_gemv_body<1, false>(w, x, y, k, n, rows, ldx, ldy, accumulate);
}

// Same as tf_ds_dense_gemv with WCols=2 (16 output cols/block, grid (n + 15) / 16) for K >= 5120, N >= 1024.
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_gemv_w2(const uint16_t* w, const uint16_t* x, float* y, int32_t k,
                                                                      int32_t n, int32_t rows, int64_t ldx, int64_t ldy,
                                                                      int32_t accumulate) {
    tf_ds_dense_gemv_body<2, false>(w, x, y, k, n, rows, ldx, ldy, accumulate);
}

// y [rows, n] bf16 (rows ldy apart) = x [rows, k] bf16 (rows ldx apart) . w^T, w bf16 [n, k]. WCols=1 (8 cols/block).
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_gemv_bf16(const uint16_t* w, const uint16_t* x,
                                                                        __hip_bfloat16* y, int32_t k, int32_t n,
                                                                        int32_t rows, int64_t ldx, int64_t ldy) {
    tf_ds_dense_gemv_body<1, true>(w, x, y, k, n, rows, ldx, ldy, 0);
}

// Same as tf_ds_dense_gemv_bf16 with WCols=2 (16 cols/block, grid (n + 15) / 16) for K >= 5120, N >= 1024.
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_gemv_bf16_w2(const uint16_t* w, const uint16_t* x,
                                                                           __hip_bfloat16* y, int32_t k, int32_t n,
                                                                           int32_t rows, int64_t ldx, int64_t ldy) {
    tf_ds_dense_gemv_body<2, true>(w, x, y, k, n, rows, ldx, ldy, 0);
}

// Fused shared-expert gate + up + SwiGLU for decode windows (8 cols/block, grid (n + 7) / 8):
// h [rows, n] bf16 = silu(min(x . w1^T, limit)) * clamp(x . w3^T, -limit, limit).
// w3 tiles are staggered relative to w1 to avoid 256 KB channel/set conflicts when w1 and w3 sit at matching offsets.
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_shared_swiglu(const uint16_t* __restrict__ w1,
                                                                            const uint16_t* __restrict__ w3,
                                                                            const uint16_t* __restrict__ x,
                                                                            __hip_bfloat16* __restrict__ h,
                                                                            int32_t k, int32_t n, int32_t rows,
                                                                            int64_t ldx, int64_t ldh, float limit) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int col = blockIdx.x * TF_DS_DENSE_WAVES + wave;
    if (col >= n) return;
    const uint16_t* p1 = w1 + int64_t(col) * k;
    const uint16_t* p3 = w3 + int64_t(col) * k;
    const int ntiles = k >> 8;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int shift = (ntiles > 7) ? 7 : (ntiles >> 1);
    const int k256 = ntiles << 8;

    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int rr = min(4, rows - r0);
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

        for (int step = 0; step < ntiles; ++step) {
            int ti1 = t0 + step;
            if (ti1 >= ntiles) ti1 -= ntiles;
            int ti3 = ti1 + shift;
            if (ti3 >= ntiles) ti3 -= ntiles;
            const int t1 = ti1 << 8;
            const int t3 = ti3 << 8;
            const uint4 v1 = *reinterpret_cast<const uint4*>(p1 + t1 + lane * 8);
            const uint4 v3 = *reinterpret_cast<const uint4*>(p3 + t3 + lane * 8);
            ag0 = tf_ds_dot_u4_bf16(v1, *reinterpret_cast<const uint4*>(x + int64_t(r0 + 0) * ldx + t1 + lane * 8), ag0);
            au0 = tf_ds_dot_u4_bf16(v3, *reinterpret_cast<const uint4*>(x + int64_t(r0 + 0) * ldx + t3 + lane * 8), au0);
            if (rr > 1) {
                ag1 = tf_ds_dot_u4_bf16(v1, *reinterpret_cast<const uint4*>(x + int64_t(r0 + 1) * ldx + t1 + lane * 8), ag1);
                au1 = tf_ds_dot_u4_bf16(v3, *reinterpret_cast<const uint4*>(x + int64_t(r0 + 1) * ldx + t3 + lane * 8), au1);
            }
            if (rr > 2) {
                ag2 = tf_ds_dot_u4_bf16(v1, *reinterpret_cast<const uint4*>(x + int64_t(r0 + 2) * ldx + t1 + lane * 8), ag2);
                au2 = tf_ds_dot_u4_bf16(v3, *reinterpret_cast<const uint4*>(x + int64_t(r0 + 2) * ldx + t3 + lane * 8), au2);
            }
            if (rr > 3) {
                ag3 = tf_ds_dot_u4_bf16(v1, *reinterpret_cast<const uint4*>(x + int64_t(r0 + 3) * ldx + t1 + lane * 8), ag3);
                au3 = tf_ds_dot_u4_bf16(v3, *reinterpret_cast<const uint4*>(x + int64_t(r0 + 3) * ldx + t3 + lane * 8), au3);
            }
        }
        if (k256 < k) {
            const uint2 v1 = *reinterpret_cast<const uint2*>(p1 + k256 + lane * 4);
            const uint2 v3 = *reinterpret_cast<const uint2*>(p3 + k256 + lane * 4);
            {
                const uint2 xv = *reinterpret_cast<const uint2*>(x + int64_t(r0 + 0) * ldx + k256 + lane * 4);
                ag0 = tf_ds_dot_u2_bf16(v1, xv, ag0);
                au0 = tf_ds_dot_u2_bf16(v3, xv, au0);
            }
            if (rr > 1) {
                const uint2 xv = *reinterpret_cast<const uint2*>(x + int64_t(r0 + 1) * ldx + k256 + lane * 4);
                ag1 = tf_ds_dot_u2_bf16(v1, xv, ag1);
                au1 = tf_ds_dot_u2_bf16(v3, xv, au1);
            }
            if (rr > 2) {
                const uint2 xv = *reinterpret_cast<const uint2*>(x + int64_t(r0 + 2) * ldx + k256 + lane * 4);
                ag2 = tf_ds_dot_u2_bf16(v1, xv, ag2);
                au2 = tf_ds_dot_u2_bf16(v3, xv, au2);
            }
            if (rr > 3) {
                const uint2 xv = *reinterpret_cast<const uint2*>(x + int64_t(r0 + 3) * ldx + k256 + lane * 4);
                ag3 = tf_ds_dot_u2_bf16(v1, xv, ag3);
                au3 = tf_ds_dot_u2_bf16(v3, xv, au3);
            }
        }
        const float ags[4] = {ag0, ag1, ag2, ag3};
        const float aus[4] = {au0, au1, au2, au3};
        for (int r = 0; r < rr; ++r) {
            float gv = tf_ds_wave_sum(ags[r]);
            float uv = tf_ds_wave_sum(aus[r]);
            if (lane == 0) {
                if (limit > 0.0f) {
                    uv = uv < -limit ? -limit : (uv > limit ? limit : uv);
                    gv = gv > limit ? limit : gv;
                }
                const float s = gv / (1.0f + expf(-gv));
                h[int64_t(r0 + r) * ldh + col] = __float2bfloat16(s * uv);
            }
        }
    }
}

// Fused multi-group (<=4) wo_a BF16->BF16 GEMV for decode windows (8 cols/block, grid (groups * n_group + 7) / 8):
// For each group g in [0, groups): y[:, g*n_group .. (g+1)*n_group) = x[:, g*k .. (g+1)*k) . w[g]^T.
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_woa_bf16(const uint16_t* w0, const uint16_t* w1,
                                                                       const uint16_t* w2, const uint16_t* w3,
                                                                       const uint16_t* __restrict__ x,
                                                                       __hip_bfloat16* __restrict__ y,
                                                                       int32_t k, int32_t n_group, int32_t groups,
                                                                       int32_t rows, int64_t ldx, int64_t ldy) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int wid = blockIdx.x * TF_DS_DENSE_WAVES + wave;
    const int g = wid / n_group;
    if (g >= groups) return;
    const int col_g = wid - g * n_group;
    const uint16_t* wptr = (g == 0) ? w0 : (g == 1) ? w1 : (g == 2) ? w2 : w3;
    const uint16_t* wp = wptr + int64_t(col_g) * k;
    const uint16_t* xg = x + int64_t(g) * k;
    const int ntiles = k >> 8;
    const int t0 = (ntiles > 0) ? ((wid * 3) % ntiles) : 0;
    const int k256 = ntiles << 8;

    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int rr = min(4, rows - r0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int step = 0; step < ntiles; ++step) {
            int ti = t0 + step;
            if (ti >= ntiles) ti -= ntiles;
            const int t = ti << 8;
            const uint4 wv = *reinterpret_cast<const uint4*>(wp + t + lane * 8);
            a0 = tf_ds_dot_u4_bf16(wv, *reinterpret_cast<const uint4*>(xg + int64_t(r0 + 0) * ldx + t + lane * 8), a0);
            if (rr > 1) a1 = tf_ds_dot_u4_bf16(wv, *reinterpret_cast<const uint4*>(xg + int64_t(r0 + 1) * ldx + t + lane * 8), a1);
            if (rr > 2) a2 = tf_ds_dot_u4_bf16(wv, *reinterpret_cast<const uint4*>(xg + int64_t(r0 + 2) * ldx + t + lane * 8), a2);
            if (rr > 3) a3 = tf_ds_dot_u4_bf16(wv, *reinterpret_cast<const uint4*>(xg + int64_t(r0 + 3) * ldx + t + lane * 8), a3);
        }
        if (k256 < k) {
            const uint2 wv = *reinterpret_cast<const uint2*>(wp + k256 + lane * 4);
            a0 = tf_ds_dot_u2_bf16(wv, *reinterpret_cast<const uint2*>(xg + int64_t(r0 + 0) * ldx + k256 + lane * 4), a0);
            if (rr > 1) a1 = tf_ds_dot_u2_bf16(wv, *reinterpret_cast<const uint2*>(xg + int64_t(r0 + 1) * ldx + k256 + lane * 4), a1);
            if (rr > 2) a2 = tf_ds_dot_u2_bf16(wv, *reinterpret_cast<const uint2*>(xg + int64_t(r0 + 2) * ldx + k256 + lane * 4), a2);
            if (rr > 3) a3 = tf_ds_dot_u2_bf16(wv, *reinterpret_cast<const uint2*>(xg + int64_t(r0 + 3) * ldx + k256 + lane * 4), a3);
        }
        const float as[4] = {a0, a1, a2, a3};
        for (int r = 0; r < rr; ++r) {
            const float v = tf_ds_wave_sum(as[r]);
            if (lane == 0) y[int64_t(r0 + r) * ldy + wid] = __float2bfloat16(v);
        }
    }
}

// Native gfx1151 WMMA BF16->FP32 prefill GEMM: y [m, n] fp32 (+)= x [m, k] bf16 . w [n, k]^T bf16.
// k must be a positive multiple of 32; w and x's rows 16-byte aligned (ldx multiple of 8).
using tf_ds_bf16x16_t = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using tf_ds_f32x8_t   = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// BM=128, BN=128, BK=32, 8 waves (256 threads): 2x4 wave grid, each wave 64x32 (4x2 WMMA).
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_gemm_wmma_128_f32(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, float* __restrict__ y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 2;
    const int wn = wave & 3;

    const int num_m = (m + 127) >> 7;
    const int num_n = (n + 127) >> 7;
    const int bid = blockIdx.x;
    constexpr int kGroupM = 8;
    const int tiles_per_grp = kGroupM * num_n;
    const int grp = bid / tiles_per_grp;
    const int first_m = grp * kGroupM;
    const int gm = min(num_m - first_m, kGroupM);
    const int rem = bid - grp * tiles_per_grp;
    const int tile_m = first_m + (rem % gm);
    const int tile_n = rem / gm;
    if (tile_m >= num_m || tile_n >= num_n) return;

    const int bm = tile_m * 128;
    const int bn = tile_n * 128;

    __shared__ uint16_t sX[128][40];
    __shared__ uint16_t sW[128][40];

    tf_ds_f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int l16 = lane & 15;
    const int k_tiles = k >> 5;
    const int k_start = (bid * 5) % k_tiles;
    const int lr = tid >> 2;
    const int lc = (tid & 3) * 8;

    int kt0 = k_start;
    const int k0 = kt0 << 5;
    uint4 rx0 = (bm + lr      < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr)      * ldx + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rx1 = (bm + lr + 64 < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr + 64) * ldx + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rw0 = (bn + lr      < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr)      * k   + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rw1 = (bn + lr + 64 < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr + 64) * k   + k0 + lc) : make_uint4(0, 0, 0, 0);

    for (int step = 0; step < k_tiles; ++step) {
        *reinterpret_cast<uint4*>(&sX[lr][lc])      = rx0;
        *reinterpret_cast<uint4*>(&sX[lr + 64][lc]) = rx1;
        *reinterpret_cast<uint4*>(&sW[lr][lc])      = rw0;
        *reinterpret_cast<uint4*>(&sW[lr + 64][lc]) = rw1;
        __syncthreads();

        if (step + 1 < k_tiles) {
            int ktn = kt0 + 1;
            if (ktn >= k_tiles) ktn -= k_tiles;
            kt0 = ktn;
            const int kn = ktn << 5;
            rx0 = (bm + lr      < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr)      * ldx + kn + lc) : make_uint4(0, 0, 0, 0);
            rx1 = (bm + lr + 64 < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr + 64) * ldx + kn + lc) : make_uint4(0, 0, 0, 0);
            rw0 = (bn + lr      < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr)      * k   + kn + lc) : make_uint4(0, 0, 0, 0);
            rw1 = (bn + lr + 64 < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr + 64) * k   + kn + lc) : make_uint4(0, 0, 0, 0);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            tf_ds_bf16x16_t a_frag[4];
            tf_ds_bf16x16_t b_frag[2];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_frag[mi] = *reinterpret_cast<const tf_ds_bf16x16_t*>(&sX[wm * 64 + mi * 16 + l16][ks * 16]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) b_frag[ni] = *reinterpret_cast<const tf_ds_bf16x16_t*>(&sW[wn * 32 + ni * 16 + l16][ks * 16]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[mi], b_frag[ni], acc[mi][ni]);
        }
        __syncthreads();
    }

    const int l_hi = lane >> 4;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = bn + wn * 32 + ni * 16 + l16;
            if (col >= n) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = bm + wm * 64 + mi * 16 + i * 2 + l_hi;
                if (row < m) {
                    float* dst = y + int64_t(row) * ldy + col;
                    *dst = accumulate ? (*dst + acc[mi][ni][i]) : acc[mi][ni][i];
                }
            }
        }
    }
}

// BM=64, BN=64, BK=32, 4 waves (128 threads): 2x2 wave grid, each wave 32x32 (2x2 WMMA).
extern "C" __global__ void __launch_bounds__(128) tf_ds_dense_gemm_wmma_64_f32(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, float* __restrict__ y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 1;
    const int wn = wave & 1;

    const int num_m = (m + 63) >> 6;
    const int num_n = (n + 63) >> 6;
    const int bid = blockIdx.x;
    constexpr int kGroupM = 8;
    const int tiles_per_grp = kGroupM * num_n;
    const int grp = bid / tiles_per_grp;
    const int first_m = grp * kGroupM;
    const int gm = min(num_m - first_m, kGroupM);
    const int rem = bid - grp * tiles_per_grp;
    const int tile_m = first_m + (rem % gm);
    const int tile_n = rem / gm;
    if (tile_m >= num_m || tile_n >= num_n) return;

    const int bm = tile_m * 64;
    const int bn = tile_n * 64;

    __shared__ uint16_t sX[64][40];
    __shared__ uint16_t sW[64][40];

    tf_ds_f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int l16 = lane & 15;
    const int k_tiles = k >> 5;
    const int k_start = (bid * 5) % k_tiles;
    const int lr = tid >> 2;
    const int lc = (tid & 3) * 8;

    int kt0 = k_start;
    const int k0 = kt0 << 5;
    uint4 rx0 = (bm + lr      < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr)      * ldx + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rx1 = (bm + lr + 32 < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr + 32) * ldx + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rw0 = (bn + lr      < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr)      * k   + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rw1 = (bn + lr + 32 < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr + 32) * k   + k0 + lc) : make_uint4(0, 0, 0, 0);

    for (int step = 0; step < k_tiles; ++step) {
        *reinterpret_cast<uint4*>(&sX[lr][lc])      = rx0;
        *reinterpret_cast<uint4*>(&sX[lr + 32][lc]) = rx1;
        *reinterpret_cast<uint4*>(&sW[lr][lc])      = rw0;
        *reinterpret_cast<uint4*>(&sW[lr + 32][lc]) = rw1;
        __syncthreads();

        if (step + 1 < k_tiles) {
            int ktn = kt0 + 1;
            if (ktn >= k_tiles) ktn -= k_tiles;
            kt0 = ktn;
            const int kn = ktn << 5;
            rx0 = (bm + lr      < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr)      * ldx + kn + lc) : make_uint4(0, 0, 0, 0);
            rx1 = (bm + lr + 32 < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr + 32) * ldx + kn + lc) : make_uint4(0, 0, 0, 0);
            rw0 = (bn + lr      < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr)      * k   + kn + lc) : make_uint4(0, 0, 0, 0);
            rw1 = (bn + lr + 32 < n) ? *reinterpret_cast<const uint4*>(w + int64_t(bn + lr + 32) * k   + kn + lc) : make_uint4(0, 0, 0, 0);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            tf_ds_bf16x16_t a_frag[2];
            tf_ds_bf16x16_t b_frag[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) a_frag[mi] = *reinterpret_cast<const tf_ds_bf16x16_t*>(&sX[wm * 32 + mi * 16 + l16][ks * 16]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) b_frag[ni] = *reinterpret_cast<const tf_ds_bf16x16_t*>(&sW[wn * 32 + ni * 16 + l16][ks * 16]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[mi], b_frag[ni], acc[mi][ni]);
        }
        __syncthreads();
    }

    const int l_hi = lane >> 4;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = bn + wn * 32 + ni * 16 + l16;
            if (col >= n) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = bm + wm * 32 + mi * 16 + i * 2 + l_hi;
                if (row < m) {
                    float* dst = y + int64_t(row) * ldy + col;
                    *dst = accumulate ? (*dst + acc[mi][ni][i]) : acc[mi][ni][i];
                }
            }
        }
    }
}

// h [rows, width] bf16 (rows ldh apart) = silu(min(g, limit)) * clamp(u, -limit, limit) of g, u fp32 [rows, width]
// (rows ld apart); limit <= 0: no clamps.
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_swiglu(const float* g, const float* u, int64_t ld, __hip_bfloat16* h,
                                                                     int64_t ldh, int32_t rows, int32_t width, float limit) {
    const int64_t total = int64_t(rows) * width;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t r = i / width, j = i % width;
        float gv = g[r * ld + j];
        float uv = u[r * ld + j];
        if (limit > 0.0f) {
            uv = uv < -limit ? -limit : (uv > limit ? limit : uv);
            gv = gv > limit ? limit : gv;
        }
        const float s = gv / (1.0f + expf(-gv));
        h[r * ldh + j] = __float2bfloat16(s * uv);
    }
}

// out [rows, n] fp32 (rows ldo apart) = (out +) g * (y - alpha * r * (r . y)) of y [rows, n] fp32 (rows ldy apart),
// r and g fp32 [n]; a block of 256 threads a row (grid rows). out may be y when not accumulating: each thread writes
// only the elements it reads.
extern "C" __global__ void __launch_bounds__(256) tf_ds_dense_edit(const float* r, const float* g, float alpha,
                                                                   const float* y, int64_t ldy, float* out, int64_t ldo,
                                                                   int32_t n, int32_t accumulate) {
    __shared__ float part[8];
    const float* yr = y + int64_t(blockIdx.x) * ldy;
    float* orow = out + int64_t(blockIdx.x) * ldo;
    float acc = 0.0f;
    for (int j = threadIdx.x; j < n; j += 256) acc = fmaf(r[j], yr[j], acc);
    acc += __shfl_xor(acc, 16);
    acc += __shfl_xor(acc, 8);
    acc += __shfl_xor(acc, 4);
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 1);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
    __syncthreads();
    float dot = part[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) dot += part[w];
    const float s = alpha * dot;
    for (int j = threadIdx.x; j < n; j += 256) {
        const float v = g[j] * fmaf(-s, r[j], yr[j]);
        orow[j] = accumulate ? orow[j] + v : v;
    }
}
