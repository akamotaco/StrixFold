/* Native 0-bit lossless FP8 E4M3fn + UE8M0 (block-32) projections for the dsv41 family on HIP
 * (registered in registry.json; dense.zig dispatches them when weights.Linear.fp8_scales != 0,
 * hip_load.zig binds them).
 *
 * Every protected linear in DeepSeek-V4.1-Flash-1214-FITQ (wq_a, wkv, shared_experts.{w1,w3,w2},
 * engram.wkv, indexer.wq_b) originates from the official FP8 E4M3fn + UE8M0 (block 32) checkpoint;
 * storing weights as u8 [N, K] E4M3fn + u8 [N, K/32] UE8M0 cuts decode weight bandwidth in half
 * with 0-bit mathematical loss (every E4M3fn * 2^(sc-127) value is exact in both FP32 and BF16).
 *
 * Decode / verify projections (100% row-invariant; 0 spills):
 *   - Scalar K-staggered GEMV (Pass=1..3, WCols=1, 8 cols/block, 256 threads) for R=1..3:
 *       tf_ds_fp8_gemv / tf_ds_fp8_gemv_bf16 / tf_ds_fp8_shared_swiglu.
 *   - Coalesced KSplit LDS-WMMA decode (BN=16, KSplit=4 BK=128 or KSplit=8 BK=256, 2-barrier
 *     SeparateW3 for SwiGLU) for verify windows / parallel batches (2.2x-2.7x faster at R=16):
 *       tf_ds_fp8_gemv_wmma_ks{4,8} / tf_ds_fp8_gemv_bf16_wmma_ks{4,8} /
 *       tf_ds_fp8_shared_swiglu_wmma_ks{4,8}.
 *
 * Prefill GEMM (BF16 x in, FP8 E4M3 + UE8M0 w in, FP32 compute, FP32 or BF16 out; unified template):
 *   - tf_ds_fp8_gemm_wmma_128_f32 / tf_ds_fp8_gemm_wmma_128_bf16 (BM=128, BN=128, BK=64, 4x4 waves = 512 threads)
 *   - tf_ds_fp8_gemm_wmma_64_f32  / tf_ds_fp8_gemm_wmma_64_bf16  (BM=64,  BN=64,  BK=64, 2x4 waves = 256 threads)
 *   Each tile dequantizes w directly to exact BF16 in LDS and executes native gfx1151 WMMA_F32_16x16x16_BF16. */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

#define TF_DS_FP8_WAVES 8
#define TF_DS_FP8_SCALAR_PASS 3

// Exact branchless E4M3fn (0..255, no NaN/Inf in verified weights) -> unscaled FP32.
// Normal (mag >= 8): exp_f32 = exp_e4 + 120 -> (mag << 20) + 0x3C000000.
// Subnormal (mag 0..7): (1 + mag/8) * 2^-6 - 2^-6 = mag * 2^-9 (exact by Sterbenz's Lemma).
static __device__ __forceinline__ float tf_ds_e4m3_to_f32(uint32_t b) {
    const uint32_t mag = b & 0x7Fu;
    const uint32_t m20 = mag << 20;
    const uint32_t norm = m20 + 0x3C000000u;
    const uint32_t sub = __float_as_uint(__uint_as_float(m20 | 0x3C800000u) - 0.015625f);
    const uint32_t abs_v = (mag >= 8u) ? norm : sub;
    return __uint_as_float(abs_v | ((b & 0x80u) << 24));
}

static __device__ __forceinline__ void tf_ds_fp8_decode4(uint32_t w4, float fw[4]) {
    fw[0] = tf_ds_e4m3_to_f32(w4 & 0xFFu);
    fw[1] = tf_ds_e4m3_to_f32((w4 >> 8) & 0xFFu);
    fw[2] = tf_ds_e4m3_to_f32((w4 >> 16) & 0xFFu);
    fw[3] = tf_ds_e4m3_to_f32(w4 >> 24);
}

static __device__ __forceinline__ float tf_ds_fp8_dot4_bf16(const float w[4], uint2 x4, float acc) {
    acc = fmaf(w[0], __uint_as_float(x4.x << 16),         acc);
    acc = fmaf(w[1], __uint_as_float(x4.x & 0xFFFF0000u), acc);
    acc = fmaf(w[2], __uint_as_float(x4.y << 16),         acc);
    acc = fmaf(w[3], __uint_as_float(x4.y & 0xFFFF0000u), acc);
    return acc;
}

static __device__ __forceinline__ uint32_t tf_ds_e4m3_nomul_f32u(uint32_t b, uint32_t sc_norm, uint32_t sc_sub, float sc_sub_f) {
    const uint32_t mag = b & 0x7Fu;
    const uint32_t m20 = mag << 20;
    const uint32_t norm = m20 + sc_norm;
    const uint32_t sub = __float_as_uint(__uint_as_float(m20 | sc_sub) - sc_sub_f);
    return ((mag >= 8u) ? norm : sub) | ((b & 0x80u) << 24);
}

// Zero-multiply exact 8x (E4M3fn, UE8M0) -> 8x BF16 (uint4).
// Valid for sc >= 7 (all verified weights have sc in [107, 121]; OOB rows pass w8=(0,0), sc=127 -> exact zeros).
static __device__ __forceinline__ uint4 tf_ds_fp8_u2_to_bf16_u4(uint2 w8, uint32_t sc) {
    const uint32_t sc_norm = (sc - 7u) << 23;
    const uint32_t sc_sub = sc_norm + 0x00800000u;
    const float sc_sub_f = __uint_as_float(sc_sub);
    const uint32_t b0 = tf_ds_e4m3_nomul_f32u(w8.x & 0xFFu,         sc_norm, sc_sub, sc_sub_f);
    const uint32_t b1 = tf_ds_e4m3_nomul_f32u((w8.x >> 8) & 0xFFu,  sc_norm, sc_sub, sc_sub_f);
    const uint32_t b2 = tf_ds_e4m3_nomul_f32u((w8.x >> 16) & 0xFFu, sc_norm, sc_sub, sc_sub_f);
    const uint32_t b3 = tf_ds_e4m3_nomul_f32u(w8.x >> 24,           sc_norm, sc_sub, sc_sub_f);
    const uint32_t b4 = tf_ds_e4m3_nomul_f32u(w8.y & 0xFFu,         sc_norm, sc_sub, sc_sub_f);
    const uint32_t b5 = tf_ds_e4m3_nomul_f32u((w8.y >> 8) & 0xFFu,  sc_norm, sc_sub, sc_sub_f);
    const uint32_t b6 = tf_ds_e4m3_nomul_f32u((w8.y >> 16) & 0xFFu, sc_norm, sc_sub, sc_sub_f);
    const uint32_t b7 = tf_ds_e4m3_nomul_f32u(w8.y >> 24,           sc_norm, sc_sub, sc_sub_f);
    return make_uint4((b0 >> 16) | (b1 & 0xFFFF0000u),
                      (b2 >> 16) | (b3 & 0xFFFF0000u),
                      (b4 >> 16) | (b5 & 0xFFFF0000u),
                      (b6 >> 16) | (b7 & 0xFFFF0000u));
}

template <int Pass, bool Exact = false>
static __device__ __forceinline__ void tf_ds_fp8_accum16(
    uint4 wv, float bs, const uint16_t* __restrict__ x, int64_t ldx,
    int r0, int rr, int t, int lane, float a[Pass]) {
    float fw[16];
    tf_ds_fp8_decode4(wv.x, fw + 0);
    tf_ds_fp8_decode4(wv.y, fw + 4);
    tf_ds_fp8_decode4(wv.z, fw + 8);
    tf_ds_fp8_decode4(wv.w, fw + 12);
#pragma unroll
    for (int r = 0; r < Pass; ++r) {
        if (Exact || r < rr) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + int64_t(r0 + r) * ldx + t + lane * 16);
            const uint4 xa = xp[0];
            const uint4 xb = xp[1];
            float d = tf_ds_fp8_dot4_bf16(fw + 0, make_uint2(xa.x, xa.y), 0.0f);
            d = tf_ds_fp8_dot4_bf16(fw + 4, make_uint2(xa.z, xa.w), d);
            d = tf_ds_fp8_dot4_bf16(fw + 8, make_uint2(xb.x, xb.y), d);
            d = tf_ds_fp8_dot4_bf16(fw + 12, make_uint2(xb.z, xb.w), d);
            a[r] = fmaf(d, bs, a[r]);
        }
    }
}

template <int Pass, bool Exact = false>
static __device__ __forceinline__ void tf_ds_fp8_tail8(
    const uint8_t* __restrict__ pw, const uint8_t* __restrict__ ps,
    const uint16_t* __restrict__ x, int64_t ldx,
    int r0, int rr, int off, int lane, float a[Pass]) {
    const uint2 wv = *reinterpret_cast<const uint2*>(pw + off + lane * 8);
    const float bs = __uint_as_float(static_cast<uint32_t>(ps[(off >> 5) + (lane >> 2)]) << 23);
    float fw0[4], fw1[4];
    tf_ds_fp8_decode4(wv.x, fw0);
    tf_ds_fp8_decode4(wv.y, fw1);
#pragma unroll
    for (int r = 0; r < Pass; ++r) {
        if (Exact || r < rr) {
            const uint4 xa = *reinterpret_cast<const uint4*>(x + int64_t(r0 + r) * ldx + off + lane * 8);
            float d = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
            d = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), d);
            a[r] = fmaf(d, bs, a[r]);
        }
    }
}

template <int Pass, bool Exact = false>
static __device__ __forceinline__ void tf_ds_fp8_tail4(
    const uint8_t* __restrict__ pw, const uint8_t* __restrict__ ps,
    const uint16_t* __restrict__ x, int64_t ldx,
    int r0, int rr, int off, int lane, float a[Pass]) {
    const uint32_t wv = *reinterpret_cast<const uint32_t*>(pw + off + lane * 4);
    const float bs = __uint_as_float(static_cast<uint32_t>(ps[(off >> 5) + (lane >> 3)]) << 23);
    float fw[4];
    tf_ds_fp8_decode4(wv, fw);
#pragma unroll
    for (int r = 0; r < Pass; ++r) {
        if (Exact || r < rr) {
            const uint2 xa = *reinterpret_cast<const uint2*>(x + int64_t(r0 + r) * ldx + off + lane * 4);
            a[r] = fmaf(tf_ds_fp8_dot4_bf16(fw, xa, 0.0f), bs, a[r]);
        }
    }
}

template <int Pass, bool OutBf16, bool Exact = false>
static __device__ __forceinline__ void tf_ds_fp8_gemv_pass(
    const uint8_t* __restrict__ wc, const uint8_t* __restrict__ sc_row,
    const uint16_t* __restrict__ x, void* __restrict__ y,
    int k, int col, int64_t ldx, int64_t ldy, int accumulate,
    int ntiles, int t0, int k512, int r0, int rr, int lane) {
    float a[Pass];
#pragma unroll
    for (int r = 0; r < Pass; ++r) a[r] = 0.0f;

    for (int step = 0; step < ntiles; ++step) {
        int ti = t0 + step;
        if (ti >= ntiles) ti -= ntiles;
        const int t = ti << 9;
        const uint4 wv = *reinterpret_cast<const uint4*>(wc + t + lane * 16);
        const float bs = __uint_as_float(static_cast<uint32_t>(sc_row[(t >> 5) + (lane >> 1)]) << 23);
        tf_ds_fp8_accum16<Pass, Exact>(wv, bs, x, ldx, r0, rr, t, lane, a);
    }
    int rem = k - k512;
    int off = k512;
    if (rem >= 256) {
        tf_ds_fp8_tail8<Pass, Exact>(wc, sc_row, x, ldx, r0, rr, off, lane, a);
        off += 256;
        rem -= 256;
    }
    if (rem >= 128) {
        tf_ds_fp8_tail4<Pass, Exact>(wc, sc_row, x, ldx, r0, rr, off, lane, a);
    }
#pragma unroll
    for (int r = 0; r < Pass; ++r) {
        if (Exact || r < rr) {
            const float v = tf_ds_wave_sum(a[r]);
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

template <bool OutBf16>
static __device__ void tf_ds_fp8_gemv_body(const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
                                           const uint16_t* __restrict__ x, void* __restrict__ y,
                                           int32_t k, int32_t n, int32_t rows,
                                           int64_t ldx, int64_t ldy, int32_t accumulate) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int col = blockIdx.x * TF_DS_FP8_WAVES + wave;
    if (col >= n) return;
    const int ks = k >> 5;
    const uint8_t* wc = w + int64_t(col) * k;
    const uint8_t* sc_row = scales + int64_t(col) * ks;

    const int ntiles = k >> 9;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int k512 = ntiles << 9;

    if (rows == 1) {
        tf_ds_fp8_gemv_pass<1, OutBf16, true>(wc, sc_row, x, y, k, col, ldx, ldy, accumulate, ntiles, t0, k512, 0, 1, lane);
    } else if (rows == 2) {
        tf_ds_fp8_gemv_pass<2, OutBf16, true>(wc, sc_row, x, y, k, col, ldx, ldy, accumulate, ntiles, t0, k512, 0, 2, lane);
    } else if (rows == 3) {
        tf_ds_fp8_gemv_pass<3, OutBf16, true>(wc, sc_row, x, y, k, col, ldx, ldy, accumulate, ntiles, t0, k512, 0, 3, lane);
    } else {
        for (int r0 = 0; r0 < rows; r0 += TF_DS_FP8_SCALAR_PASS) {
            const int rr = min(TF_DS_FP8_SCALAR_PASS, rows - r0);
            tf_ds_fp8_gemv_pass<TF_DS_FP8_SCALAR_PASS, OutBf16, false>(wc, sc_row, x, y, k, col, ldx, ldy, accumulate, ntiles, t0, k512, r0, rr, lane);
        }
    }
}

// y [rows, n] fp32 (rows ldy apart) = (y +) x [rows, k] bf16 (rows ldx apart) . w^T, w fp8 [n, k] + scales [n, k/32].
extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_gemv(const uint8_t* w, const uint8_t* scales,
                                                                 const uint16_t* x, float* y, int32_t k, int32_t n,
                                                                 int32_t rows, int64_t ldx, int64_t ldy, int32_t accumulate) {
    tf_ds_fp8_gemv_body<false>(w, scales, x, y, k, n, rows, ldx, ldy, accumulate);
}

// y [rows, n] bf16 (rows ldy apart) = x [rows, k] bf16 (rows ldx apart) . w^T, w fp8 [n, k] + scales [n, k/32].
extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_gemv_bf16(const uint8_t* w, const uint8_t* scales,
                                                                      const uint16_t* x, __hip_bfloat16* y, int32_t k,
                                                                      int32_t n, int32_t rows, int64_t ldx, int64_t ldy) {
    tf_ds_fp8_gemv_body<true>(w, scales, x, y, k, n, rows, ldx, ldy, 0);
}

template <int Pass, bool Exact = false>
static __device__ __forceinline__ void tf_ds_fp8_shared_swiglu_pass(
    const uint8_t* __restrict__ p1, const uint8_t* __restrict__ ps1,
    const uint8_t* __restrict__ p3, const uint8_t* __restrict__ ps3,
    const uint16_t* __restrict__ x, __hip_bfloat16* __restrict__ h,
    int k, int col, int64_t ldx, int64_t ldh, float limit,
    int ntiles, int t0, int shift, int k512, int r0, int rr, int lane) {
    float ag[Pass];
    float au[Pass];
#pragma unroll
    for (int r = 0; r < Pass; ++r) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }

    for (int step = 0; step < ntiles; ++step) {
        int ti1 = t0 + step;
        if (ti1 >= ntiles) ti1 -= ntiles;
        int ti3 = ti1 + shift;
        if (ti3 >= ntiles) ti3 -= ntiles;
        const int t1 = ti1 << 9;
        const int t3 = ti3 << 9;
        const uint4 v1 = *reinterpret_cast<const uint4*>(p1 + t1 + lane * 16);
        const float bs1 = __uint_as_float(static_cast<uint32_t>(ps1[(t1 >> 5) + (lane >> 1)]) << 23);
        const uint4 v3 = *reinterpret_cast<const uint4*>(p3 + t3 + lane * 16);
        const float bs3 = __uint_as_float(static_cast<uint32_t>(ps3[(t3 >> 5) + (lane >> 1)]) << 23);
        tf_ds_fp8_accum16<Pass, Exact>(v1, bs1, x, ldx, r0, rr, t1, lane, ag);
        tf_ds_fp8_accum16<Pass, Exact>(v3, bs3, x, ldx, r0, rr, t3, lane, au);
    }
    int rem = k - k512;
    int off = k512;
    if (rem >= 256) {
        tf_ds_fp8_tail8<Pass, Exact>(p1, ps1, x, ldx, r0, rr, off, lane, ag);
        tf_ds_fp8_tail8<Pass, Exact>(p3, ps3, x, ldx, r0, rr, off, lane, au);
        off += 256;
        rem -= 256;
    }
    if (rem >= 128) {
        tf_ds_fp8_tail4<Pass, Exact>(p1, ps1, x, ldx, r0, rr, off, lane, ag);
        tf_ds_fp8_tail4<Pass, Exact>(p3, ps3, x, ldx, r0, rr, off, lane, au);
    }
#pragma unroll
    for (int r = 0; r < Pass; ++r) {
        if (Exact || r < rr) {
            const float gv = tf_ds_wave_sum(ag[r]);
            const float uv = tf_ds_wave_sum(au[r]);
            if (lane == 0) {
                h[int64_t(r0 + r) * ldh + col] = __float2bfloat16(tf_ds_act_swiglu_clamp(gv, uv, limit));
            }
        }
    }
}

// Fused FP8 shared-expert gate (w1, s1) + staggered up (w3, s3) + SwiGLU -> h [rows, n] bf16 (8 cols/block).
extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_shared_swiglu(
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,
    const uint16_t* __restrict__ x, __hip_bfloat16* __restrict__ h,
    int32_t k, int32_t n, int32_t rows, int64_t ldx, int64_t ldh, float limit) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * TF_DS_FP8_WAVES + (threadIdx.x >> 5);
    if (col >= n) return;
    const int ks = k >> 5;
    const uint8_t* p1 = w1 + int64_t(col) * k;
    const uint8_t* ps1 = s1 + int64_t(col) * ks;
    const uint8_t* p3 = w3 + int64_t(col) * k;
    const uint8_t* ps3 = s3 + int64_t(col) * ks;
    const int ntiles = k >> 9;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int shift = (ntiles > 5) ? 5 : (ntiles >> 1);
    const int k512 = ntiles << 9;

    if (rows == 1) {
        tf_ds_fp8_shared_swiglu_pass<1, true>(p1, ps1, p3, ps3, x, h, k, col, ldx, ldh, limit, ntiles, t0, shift, k512, 0, 1, lane);
    } else if (rows == 2) {
        tf_ds_fp8_shared_swiglu_pass<2, true>(p1, ps1, p3, ps3, x, h, k, col, ldx, ldh, limit, ntiles, t0, shift, k512, 0, 2, lane);
    } else if (rows == 3) {
        tf_ds_fp8_shared_swiglu_pass<3, true>(p1, ps1, p3, ps3, x, h, k, col, ldx, ldh, limit, ntiles, t0, shift, k512, 0, 3, lane);
    } else {
        for (int r0 = 0; r0 < rows; r0 += TF_DS_FP8_SCALAR_PASS) {
            const int rr = min(TF_DS_FP8_SCALAR_PASS, rows - r0);
            tf_ds_fp8_shared_swiglu_pass<TF_DS_FP8_SCALAR_PASS, false>(p1, ps1, p3, ps3, x, h, k, col, ldx, ldh, limit, ntiles, t0, shift, k512, r0, rr, lane);
        }
    }
}

// Native gfx1151 WMMA vector types (BF16x16 operands -> FP32x8 accumulators).
using tf_ds_fp8_bf16x16_t = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using tf_ds_fp8_f32x8_t   = __attribute__((__vector_size__(8 * sizeof(float)))) float;

// Coalesced KSplit LDS-WMMA decode for FP8 GEMV / fused Shared SwiGLU (BN=16, 100% row-invariant).
// KSplit=8 (BK=256, 256 threads) requires k % 256 == 0; KSplit=4 (BK=128, 128 threads) requires k % 128 == 0.
// Every lane reads a 16-byte coalesced uint4 chunk along K, dequantizes to exact BF16 into bank-padded LDS,
// executes 2x WMMA_F32_16x16x16_BF16 per wave per K-step, and reduces across KSplit waves in fixed wave order.
template <int KSplit, bool SwiGLU, bool OutBf16, bool RuntimeDType = false>
static __device__ void tf_ds_fp8_wmma_dec_body(
    tf_ds_cgptr_t<uint8_t> w1, tf_ds_cgptr_t<uint8_t> s1,
    tf_ds_cgptr_t<uint8_t> w3, tf_ds_cgptr_t<uint8_t> s3,
    tf_ds_cgptr_t<uint16_t> x, tf_ds_gptr_t<uint8_t> out,
    int32_t k, int32_t n, int32_t rows, int64_t ldx, int64_t ldy,
    int32_t accumulate, float limit, int32_t blk_id = -1, bool rt_bf16 = false) {
    constexpr int Threads = KSplit * 32;
    constexpr int BN = 16;
    constexpr int BK = KSplit * 32;
    constexpr int StrideK = BK + 8;
    constexpr int LanesPerRow = BK / 16;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    const int eff_blk = (blk_id >= 0) ? blk_id : static_cast<int>(blockIdx.x);
    const int bn = eff_blk * BN;
    if (bn >= n) return;

    const int lr = tid / LanesPerRow;
    const int lc16 = (tid % LanesPerRow) * 16;
    const int lsc_off = lc16 >> 5;
    const int ks = k >> 5;
    const int n_steps = k / BK;
    if (n_steps <= 0) return;
    const int s0 = (eff_blk * 5) % n_steps;

    union SharedMem {
        struct {
            uint16_t sX[16][StrideK];
            uint16_t sW1[BN][StrideK];
            uint16_t sW3[SwiGLU ? BN : 1][SwiGLU ? StrideK : 1];
        } tile;
        struct {
            float g[KSplit][16][BN];
            float u[SwiGLU ? KSplit : 1][16][BN];
        } red;
    };
    __shared__ SharedMem sh;

    const int w_col = bn + lr;
    const bool vw = (w_col < n);
    tf_ds_cgptr_t<uint8_t> pw1 = vw ? (w1 + int64_t(w_col) * k + lc16) : w1;
    tf_ds_cgptr_t<uint8_t> ps1 = vw ? (s1 + int64_t(w_col) * ks + lsc_off) : s1;
    tf_ds_cgptr_t<uint8_t> pw3 = (SwiGLU && vw) ? (w3 + int64_t(w_col) * k + lc16) : w3;
    tf_ds_cgptr_t<uint8_t> ps3 = (SwiGLU && vw) ? (s3 + int64_t(w_col) * ks + lsc_off) : s3;

    for (int r0 = 0; r0 < rows; r0 += 16) {
        const int rr = min(16, rows - r0);
        const bool vx = (lr < rr);
        tf_ds_cgptr_t<uint16_t> px = vx ? (x + int64_t(r0 + lr) * ldx + lc16) : x;

        tf_ds_fp8_f32x8_t ag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        tf_ds_fp8_f32x8_t au = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        int st_idx = s0;
        const int k0 = st_idx * BK;
        const int ks0 = k0 >> 5;
        tf_ds_u32x4_t rx_a = tf_ds_u32x4_t{0, 0, 0, 0};
        tf_ds_u32x4_t rx_b = tf_ds_u32x4_t{0, 0, 0, 0};
        if (vx) {
            tf_ds_cgptr_t<tf_ds_u32x4_t> xp = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(px + k0);
            rx_a = xp[0];
            rx_b = xp[1];
        }
        tf_ds_u32x4_t rw1 = vw ? *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(pw1 + k0) : tf_ds_u32x4_t{0, 0, 0, 0};
        uint32_t rs1 = vw ? static_cast<uint32_t>(ps1[ks0]) : 127u;
        tf_ds_u32x4_t rw3 = tf_ds_u32x4_t{0, 0, 0, 0};
        uint32_t rs3 = 127u;
        if constexpr (SwiGLU) {
            if (vw) {
                rw3 = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(pw3 + k0);
                rs3 = static_cast<uint32_t>(ps3[ks0]);
            }
        }

        for (int step = 0; step < n_steps; ++step) {
            tf_ds_u32x4_t* sxp = reinterpret_cast<tf_ds_u32x4_t*>(&sh.tile.sX[lr][lc16]);
            sxp[0] = rx_a;
            sxp[1] = rx_b;
            const uint4 d1a = tf_ds_fp8_u2_to_bf16_u4(make_uint2(rw1.x, rw1.y), rs1);
            const uint4 d1b = tf_ds_fp8_u2_to_bf16_u4(make_uint2(rw1.z, rw1.w), rs1);
            tf_ds_u32x4_t* sw1p = reinterpret_cast<tf_ds_u32x4_t*>(&sh.tile.sW1[lr][lc16]);
            sw1p[0] = tf_ds_u32x4_t{d1a.x, d1a.y, d1a.z, d1a.w};
            sw1p[1] = tf_ds_u32x4_t{d1b.x, d1b.y, d1b.z, d1b.w};
            if constexpr (SwiGLU) {
                const uint4 d3a = tf_ds_fp8_u2_to_bf16_u4(make_uint2(rw3.x, rw3.y), rs3);
                const uint4 d3b = tf_ds_fp8_u2_to_bf16_u4(make_uint2(rw3.z, rw3.w), rs3);
                tf_ds_u32x4_t* sw3p = reinterpret_cast<tf_ds_u32x4_t*>(&sh.tile.sW3[lr][lc16]);
                sw3p[0] = tf_ds_u32x4_t{d3a.x, d3a.y, d3a.z, d3a.w};
                sw3p[1] = tf_ds_u32x4_t{d3b.x, d3b.y, d3b.z, d3b.w};
            }
            __syncthreads();

            if (step + 1 < n_steps) {
                st_idx += 1;
                if (st_idx >= n_steps) st_idx -= n_steps;
                const int kn = st_idx * BK;
                const int ksn = kn >> 5;
                if (vx) {
                    tf_ds_cgptr_t<tf_ds_u32x4_t> xp = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(px + kn);
                    rx_a = xp[0];
                    rx_b = xp[1];
                }
                if (vw) {
                    rw1 = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(pw1 + kn);
                    rs1 = static_cast<uint32_t>(ps1[ksn]);
                    if constexpr (SwiGLU) {
                        rw3 = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(pw3 + kn);
                        rs3 = static_cast<uint32_t>(ps3[ksn]);
                    }
                }
            }

            const tf_ds_fp8_bf16x16_t a0 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sX[l16][wave * 32 + 0]);
            const tf_ds_fp8_bf16x16_t a1 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sX[l16][wave * 32 + 16]);
            const tf_ds_fp8_bf16x16_t b0 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sW1[l16][wave * 32 + 0]);
            const tf_ds_fp8_bf16x16_t b1 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sW1[l16][wave * 32 + 16]);
            ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, ag);
            ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, ag);
            if constexpr (SwiGLU) {
                const tf_ds_fp8_bf16x16_t u0 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sW3[l16][wave * 32 + 0]);
                const tf_ds_fp8_bf16x16_t u1 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sW3[l16][wave * 32 + 16]);
                au = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, u0, au);
                au = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, u1, au);
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = i * 2 + half_id;
            sh.red.g[wave][r][l16] = ag[i];
            if constexpr (SwiGLU) sh.red.u[wave][r][l16] = au[i];
        }
        __syncthreads();

        for (int idx = tid; idx < rr * BN; idx += Threads) {
            const int r = idx >> 4;
            const int c_loc = idx & 15;
            const int col = bn + c_loc;
            if (col < n) {
                float vg = 0.0f;
                float vu = 0.0f;
#pragma unroll
                for (int w = 0; w < KSplit; ++w) {
                    vg += sh.red.g[w][r][c_loc];
                    if constexpr (SwiGLU) vu += sh.red.u[w][r][c_loc];
                }
                if constexpr (SwiGLU) {
                    reinterpret_cast<tf_ds_gptr_t<__hip_bfloat16>>(out)[int64_t(r0 + r) * ldy + col] =
                        __float2bfloat16(tf_ds_act_swiglu_clamp(vg, vu, limit));
                } else if constexpr (RuntimeDType) {
                    if (rt_bf16) {
                        reinterpret_cast<tf_ds_gptr_t<__hip_bfloat16>>(out)[int64_t(r0 + r) * ldy + col] = __float2bfloat16(vg);
                    } else {
                        reinterpret_cast<tf_ds_gptr_t<float>>(out)[int64_t(r0 + r) * ldy + col] = vg;
                    }
                } else if constexpr (OutBf16) {
                    reinterpret_cast<tf_ds_gptr_t<__hip_bfloat16>>(out)[int64_t(r0 + r) * ldy + col] =
                        __float2bfloat16(vg);
                } else {
                    tf_ds_gptr_t<float> dst = reinterpret_cast<tf_ds_gptr_t<float>>(out) + int64_t(r0 + r) * ldy + col;
                    *dst = accumulate ? (*dst + vg) : vg;
                }
            }
        }
        if (r0 + 16 < rows) __syncthreads();
    }
}

/* Phase 9B (D2.1): Multi-output FP8 WMMA decode (up to 4 outputs in 1 launch, exact per-output local block K-stagger).
 * Fuses wq_a+wkv(+comp_wkv+comp_wgate) (-46 launches/rnd, removes wkv 8/40 CU idle) and draft wo_a (-9 launches/pass). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_gemv_multi_wmma_ks8(tf_ds_fp8_multi_args a) {
    const uint32_t g = blockIdx.x;
    uint32_t oi = 0u;
    if (a.n_outs > 1u && g >= a.blk_off[1]) oi = 1u;
    if (a.n_outs > 2u && g >= a.blk_off[2]) oi = 2u;
    if (a.n_outs > 3u && g >= a.blk_off[3]) oi = 3u;
    const int32_t local_blk = static_cast<int32_t>(g - a.blk_off[oi]);
    const bool is_bf16 = ((a.bf16_mask >> oi) & 1u) != 0u;
    tf_ds_fp8_wmma_dec_body<8, false, false, true>(
        tf_ds_gconst<uint8_t>(a.w[oi]),
        tf_ds_gconst<uint8_t>(a.s[oi]),
        tf_ds_gconst<uint8_t>(0), tf_ds_gconst<uint8_t>(0),
        tf_ds_gconst<uint16_t>(a.x[oi]),
        tf_ds_gmut<uint8_t>(a.y[oi]),
        a.k, static_cast<int32_t>(a.n[oi]), a.rows,
        static_cast<int64_t>(a.ldx[oi]), static_cast<int64_t>(a.ldy[oi]),
        0, 0.0f, local_blk, is_bf16);
}

extern "C" __global__ void __launch_bounds__(128) tf_ds_fp8_gemv_wmma_ks4(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, float* y,
    int32_t k, int32_t n, int32_t rows, int64_t ldx, int64_t ldy, int32_t accumulate) {
    tf_ds_fp8_wmma_dec_body<4, false, false>(
        (tf_ds_cgptr_t<uint8_t>)w, (tf_ds_cgptr_t<uint8_t>)scales,
        tf_ds_gconst<uint8_t>(0), tf_ds_gconst<uint8_t>(0),
        (tf_ds_cgptr_t<uint16_t>)x, (tf_ds_gptr_t<uint8_t>)y,
        k, n, rows, ldx, ldy, accumulate, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_gemv_wmma_ks8(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, float* y,
    int32_t k, int32_t n, int32_t rows, int64_t ldx, int64_t ldy, int32_t accumulate) {
    tf_ds_fp8_wmma_dec_body<8, false, false>(
        (tf_ds_cgptr_t<uint8_t>)w, (tf_ds_cgptr_t<uint8_t>)scales,
        tf_ds_gconst<uint8_t>(0), tf_ds_gconst<uint8_t>(0),
        (tf_ds_cgptr_t<uint16_t>)x, (tf_ds_gptr_t<uint8_t>)y,
        k, n, rows, ldx, ldy, accumulate, 0.0f);
}

extern "C" __global__ void __launch_bounds__(128) tf_ds_fp8_gemv_bf16_wmma_ks4(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, __hip_bfloat16* y,
    int32_t k, int32_t n, int32_t rows, int64_t ldx, int64_t ldy) {
    tf_ds_fp8_wmma_dec_body<4, false, true>(
        (tf_ds_cgptr_t<uint8_t>)w, (tf_ds_cgptr_t<uint8_t>)scales,
        tf_ds_gconst<uint8_t>(0), tf_ds_gconst<uint8_t>(0),
        (tf_ds_cgptr_t<uint16_t>)x, (tf_ds_gptr_t<uint8_t>)y,
        k, n, rows, ldx, ldy, 0, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_gemv_bf16_wmma_ks8(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, __hip_bfloat16* y,
    int32_t k, int32_t n, int32_t rows, int64_t ldx, int64_t ldy) {
    tf_ds_fp8_wmma_dec_body<8, false, true>(
        (tf_ds_cgptr_t<uint8_t>)w, (tf_ds_cgptr_t<uint8_t>)scales,
        tf_ds_gconst<uint8_t>(0), tf_ds_gconst<uint8_t>(0),
        (tf_ds_cgptr_t<uint16_t>)x, (tf_ds_gptr_t<uint8_t>)y,
        k, n, rows, ldx, ldy, 0, 0.0f);
}

extern "C" __global__ void __launch_bounds__(128) tf_ds_fp8_shared_swiglu_wmma_ks4(
    const uint8_t* w1, const uint8_t* s1, const uint8_t* w3, const uint8_t* s3,
    const uint16_t* x, __hip_bfloat16* h, int32_t k, int32_t n, int32_t rows,
    int64_t ldx, int64_t ldh, float limit) {
    tf_ds_fp8_wmma_dec_body<4, true, true>(
        (tf_ds_cgptr_t<uint8_t>)w1, (tf_ds_cgptr_t<uint8_t>)s1,
        (tf_ds_cgptr_t<uint8_t>)w3, (tf_ds_cgptr_t<uint8_t>)s3,
        (tf_ds_cgptr_t<uint16_t>)x, (tf_ds_gptr_t<uint8_t>)h,
        k, n, rows, ldx, ldh, 0, limit);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_shared_swiglu_wmma_ks8(
    const uint8_t* w1, const uint8_t* s1, const uint8_t* w3, const uint8_t* s3,
    const uint16_t* x, __hip_bfloat16* h, int32_t k, int32_t n, int32_t rows,
    int64_t ldx, int64_t ldh, float limit) {
    tf_ds_fp8_wmma_dec_body<8, true, true>(
        (tf_ds_cgptr_t<uint8_t>)w1, (tf_ds_cgptr_t<uint8_t>)s1,
        (tf_ds_cgptr_t<uint8_t>)w3, (tf_ds_cgptr_t<uint8_t>)s3,
        (tf_ds_cgptr_t<uint16_t>)x, (tf_ds_gptr_t<uint8_t>)h,
        k, n, rows, ldx, ldh, 0, limit);
}

// Unified native gfx1151 WMMA FP8-E4M3-UE8M0 x BF16 -> FP32 / BF16 prefill GEMM template (Phase 7C).
// 16-byte global_load_b128 for both X and W (address_space(1), 0 flat_load), 4x4 waves (512t, <=102 VGPR) on 128x128
// and 2x4 waves (256t, <=78 VGPR) on 64x64 — 100% bit-exact with previous tiling, +10% to +68% faster, 0 spills.
// k must be a positive multiple of 32 (BK=64 main loop + optional 32-element tail when k % 64 == 32);
// w and x's rows 16-byte aligned (ldx multiple of 8).
template <int BM, int BN, int WavesM, int WavesN, int BK, bool OutBf16>
static __device__ void tf_ds_fp8_gemm_wmma_body(
    const uint8_t* __restrict__ w_raw, const uint8_t* __restrict__ scales_raw,
    const uint16_t* __restrict__ x_raw, void* __restrict__ y_raw,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    constexpr int Threads = WavesM * WavesN * 32;
    constexpr int WM_TILES = (BM / WavesM) / 16;
    constexpr int WN_TILES = (BN / WavesN) / 16;
    constexpr int StrideK = BK + 8;
    constexpr int LanesKX = BK / 8;
    constexpr int RowsStepX = Threads / LanesKX;
    constexpr int XPasses = BM / RowsStepX;
    constexpr int LanesKW = BK / 16;
    constexpr int RowsStepW = Threads / LanesKW;
    constexpr int WPasses = (BN + RowsStepW - 1) / RowsStepW;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave / WavesN;
    const int wn = wave % WavesN;

    const int num_m = (m + BM - 1) / BM;
    const int num_n = (n + BN - 1) / BN;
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

    const int bm = tile_m * BM;
    const int bn = tile_n * BN;

    tf_ds_cgptr_t<uint8_t> w = (tf_ds_cgptr_t<uint8_t>)w_raw;
    tf_ds_cgptr_t<uint8_t> scales = (tf_ds_cgptr_t<uint8_t>)scales_raw;
    tf_ds_cgptr_t<uint16_t> x = (tf_ds_cgptr_t<uint16_t>)x_raw;

    __shared__ __attribute__((aligned(16))) uint16_t sX[BM][StrideK];
    __shared__ __attribute__((aligned(16))) uint16_t sW[BN][StrideK];

    tf_ds_fp8_f32x8_t acc[WM_TILES][WN_TILES];
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i)
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j)
            acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int l16 = lane & 15;
    const int k_tiles = k / BK;
    const int ks = k >> 5;
    const int lrx = tid / LanesKX;
    const int lcx = (tid % LanesKX) * 8;
    const int lrw = tid / LanesKW;
    const int lcw = (tid % LanesKW) * 16;
    const int sc_sub_w = lcw >> 5;

    auto store_w_tile = [&](int wr, tf_ds_u32x4_t rw_v, uint32_t rs_v) {
        const uint4 d0 = tf_ds_fp8_u2_to_bf16_u4(make_uint2(rw_v.x, rw_v.y), rs_v);
        const uint4 d1 = tf_ds_fp8_u2_to_bf16_u4(make_uint2(rw_v.z, rw_v.w), rs_v);
        tf_ds_u32x4_t* dst = reinterpret_cast<tf_ds_u32x4_t*>(&sW[wr][lcw]);
        dst[0] = tf_ds_u32x4_t{d0.x, d0.y, d0.z, d0.w};
        dst[1] = tf_ds_u32x4_t{d1.x, d1.y, d1.z, d1.w};
    };

    if (k_tiles > 0) {
        int kt = (bid * 5) % k_tiles;
        tf_ds_u32x4_t rx[XPasses];
        tf_ds_u32x4_t rw[WPasses];
        uint32_t rs[WPasses];

        auto issue_loads = [&](int k_off) {
            const int ks_off = k_off >> 5;
#pragma unroll
            for (int p = 0; p < XPasses; ++p) {
                const int r = bm + lrx + p * RowsStepX;
                if (r < m) rx[p] = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(x + int64_t(r) * ldx + k_off + lcx);
                else rx[p] = tf_ds_u32x4_t{0, 0, 0, 0};
            }
#pragma unroll
            for (int p = 0; p < WPasses; ++p) {
                const int wr = lrw + p * RowsStepW;
                if (wr < BN) {
                    const int c = bn + wr;
                    if (c < n) {
                        rw[p] = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(w + int64_t(c) * k + k_off + lcw);
                        rs[p] = static_cast<uint32_t>(scales[int64_t(c) * ks + ks_off + sc_sub_w]);
                    } else {
                        rw[p] = tf_ds_u32x4_t{0, 0, 0, 0};
                        rs[p] = 127u;
                    }
                }
            }
        };

        issue_loads(kt * BK);

        for (int step = 0; step < k_tiles; ++step) {
#pragma unroll
            for (int p = 0; p < XPasses; ++p)
                *reinterpret_cast<tf_ds_u32x4_t*>(&sX[lrx + p * RowsStepX][lcx]) = rx[p];
#pragma unroll
            for (int p = 0; p < WPasses; ++p) {
                const int wr = lrw + p * RowsStepW;
                if (wr < BN) store_w_tile(wr, rw[p], rs[p]);
            }
            __syncthreads();

            if (step + 1 < k_tiles) {
                kt += 1;
                if (kt >= k_tiles) kt -= k_tiles;
                issue_loads(kt * BK);
            }

#pragma unroll
            for (int ksub = 0; ksub < BK / 16; ++ksub) {
                tf_ds_fp8_bf16x16_t bs[WN_TILES];
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni)
                    bs[ni] = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sW[wn * (WN_TILES * 16) + ni * 16 + l16][ksub * 16]);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const tf_ds_fp8_bf16x16_t a = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sX[wm * (WM_TILES * 16) + mi * 16 + l16][ksub * 16]);
#pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni)
                        acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bs[ni], acc[mi][ni]);
                }
            }
            __syncthreads();
        }
    }

    if constexpr (BK == 64) {
        const int k_main = k_tiles * 64;
        if (k - k_main >= 32) {
            const int ks_m = k_main >> 5;
            if (lcx < 32) {
#pragma unroll
                for (int p = 0; p < XPasses; ++p) {
                    const int r = bm + lrx + p * RowsStepX;
                    tf_ds_u32x4_t xv = tf_ds_u32x4_t{0, 0, 0, 0};
                    if (r < m) xv = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(x + int64_t(r) * ldx + k_main + lcx);
                    *reinterpret_cast<tf_ds_u32x4_t*>(&sX[lrx + p * RowsStepX][lcx]) = xv;
                }
            }
            if (lcw < 32) {
#pragma unroll
                for (int p = 0; p < WPasses; ++p) {
                    const int wr = lrw + p * RowsStepW;
                    if (wr < BN) {
                        const int c = bn + wr;
                        tf_ds_u32x4_t rw_t = tf_ds_u32x4_t{0, 0, 0, 0};
                        uint32_t rs_t = 127u;
                        if (c < n) {
                            rw_t = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(w + int64_t(c) * k + k_main + lcw);
                            rs_t = static_cast<uint32_t>(scales[int64_t(c) * ks + ks_m]);
                        }
                        store_w_tile(wr, rw_t, rs_t);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int ksub = 0; ksub < 2; ++ksub) {
                tf_ds_fp8_bf16x16_t bs[WN_TILES];
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni)
                    bs[ni] = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sW[wn * (WN_TILES * 16) + ni * 16 + l16][ksub * 16]);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const tf_ds_fp8_bf16x16_t a = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sX[wm * (WM_TILES * 16) + mi * 16 + l16][ksub * 16]);
#pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni)
                        acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, bs[ni], acc[mi][ni]);
                }
            }
            __syncthreads();
        }
    }

    const int l_hi = lane >> 4;
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            const int col = bn + wn * (WN_TILES * 16) + ni * 16 + l16;
            if (col >= n) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = bm + wm * (WM_TILES * 16) + mi * 16 + i * 2 + l_hi;
                if (row < m) {
                    if constexpr (OutBf16) {
                        ((tf_ds_gptr_t<__hip_bfloat16>)y_raw)[int64_t(row) * ldy + col] = __float2bfloat16(acc[mi][ni][i]);
                    } else {
                        tf_ds_gptr_t<float> dst = ((tf_ds_gptr_t<float>)y_raw) + int64_t(row) * ldy + col;
                        *dst = accumulate ? (*dst + acc[mi][ni][i]) : acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(512) tf_ds_fp8_gemm_wmma_128_f32(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, float* y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    tf_ds_fp8_gemm_wmma_body<128, 128, 4, 4, 64, false>(w, scales, x, y, m, n, k, ldx, ldy, accumulate);
}

extern "C" __global__ void __launch_bounds__(512) tf_ds_fp8_gemm_wmma_128_bf16(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, __hip_bfloat16* y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy) {
    tf_ds_fp8_gemm_wmma_body<128, 128, 4, 4, 64, true>(w, scales, x, y, m, n, k, ldx, ldy, 0);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_gemm_wmma_64_f32(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, float* y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    tf_ds_fp8_gemm_wmma_body<64, 64, 2, 4, 64, false>(w, scales, x, y, m, n, k, ldx, ldy, accumulate);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_gemm_wmma_64_bf16(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, __hip_bfloat16* y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy) {
    tf_ds_fp8_gemm_wmma_body<64, 64, 2, 4, 64, true>(w, scales, x, y, m, n, k, ldx, ldy, 0);
}

/* Block-32 symmetric INT4 (Q4_0: unsigned nibble [0..15] - 8, FP16 scale) grouped MoE kernels for DSpark (Phase 7C).
 * Hybrid BN=16, MaxGroup=16 architecture (0 spills):
 *   - rr <= 2 (or k not multiple of BK): zero-LDS, branch-free MConst scalar (2 cols/wave GU, 4 cols/wave DN).
 *   - rr >= 3 (up to 16 tokens sharing 1 expert weight read!): Coalesced KSplit LDS-WMMA (KSplit=8 GU, KSplit=4 DN).
 * Reuses tf_ds_fitq_moe_args (240 B) and fitq.moe.dec_route / fitq.moe.combine:
 *   gu_streams   = gu_q4     u8  [e_local, 2 * inter, d / 2]
 *   gu_s_row     = gu_scales f16 [e_local, 2 * inter, d / 32]
 *   down_streams = dn_q4     u8  [e_local, d, inter / 2]
 *   down_s_row   = dn_scales f16 [e_local, d, inter / 32] */

static __device__ __forceinline__ void tf_ds_q4_decode4(uint32_t packed16, float fw[4]) {
    fw[0] = static_cast<float>(static_cast<int>(packed16 & 0xFu) - 8);
    fw[1] = static_cast<float>(static_cast<int>((packed16 >> 4) & 0xFu) - 8);
    fw[2] = static_cast<float>(static_cast<int>((packed16 >> 8) & 0xFu) - 8);
    fw[3] = static_cast<float>(static_cast<int>((packed16 >> 12) & 0xFu) - 8);
}

static __device__ __forceinline__ uint32_t tf_ds_q4_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

static __device__ __forceinline__ tf_ds_u32x4_t tf_ds_q4_u32_to_bf16_u4(uint32_t packed32, float bs, float neg8_bs) {
    auto c2 = [&](uint32_t p) -> uint32_t {
        const float f0 = fmaf(static_cast<float>(p & 0xFu), bs, neg8_bs);
        const float f1 = fmaf(static_cast<float>((p >> 4) & 0xFu), bs, neg8_bs);
        return tf_ds_q4_bf16_rne(f0) | (tf_ds_q4_bf16_rne(f1) << 16);
    };
    return tf_ds_u32x4_t{c2(packed32), c2(packed32 >> 8), c2(packed32 >> 16), c2(packed32 >> 24)};
}

template <int M>
static __device__ __forceinline__ void tf_ds_q4_gu_scalar_m(
    tf_ds_cgptr_t<uint8_t> p1, tf_ds_cgptr_t<uint16_t> ps1,
    tf_ds_cgptr_t<uint8_t> p3, tf_ds_cgptr_t<uint16_t> ps3,
    tf_ds_cgptr_t<uint16_t> x_ptrs[M], tf_ds_gptr_t<uint16_t> mid,
    uint32_t pos_base, int col, int inter, int k, int lane, float limit) {
    const int ntiles = k >> 9;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int shift = (ntiles > 5) ? 5 : (ntiles >> 1);
    const int k512 = ntiles << 9;
    float ag[M], au[M];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }

    for (int step = 0; step < ntiles; ++step) {
        int ti1 = t0 + step;
        if (ti1 >= ntiles) ti1 -= ntiles;
        int ti3 = ti1 + shift;
        if (ti3 >= ntiles) ti3 -= ntiles;
        const int t1 = ti1 << 9;
        const int t3 = ti3 << 9;
        const tf_ds_u32x2_t v1 = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(p1 + (t1 >> 1) + lane * 8);
        const float bs1 = __half2float(__ushort_as_half(ps1[(t1 >> 5) + (lane >> 1)]));
        const tf_ds_u32x2_t v3 = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(p3 + (t3 >> 1) + lane * 8);
        const float bs3 = __half2float(__ushort_as_half(ps3[(t3 >> 5) + (lane >> 1)]));
        auto acc_m = [&](tf_ds_u32x2_t v, float bs, int t, float (&acc)[M]) {
            float fw0[4], fw1[4], fw2[4], fw3[4];
            tf_ds_q4_decode4(v.x, fw0);
            tf_ds_q4_decode4(v.x >> 16, fw1);
            tf_ds_q4_decode4(v.y, fw2);
            tf_ds_q4_decode4(v.y >> 16, fw3);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                tf_ds_cgptr_t<tf_ds_u32x4_t> xp = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(x_ptrs[r] + t + lane * 16);
                const tf_ds_u32x4_t xa = xp[0], xb = xp[1];
                float dd = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
                dd = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), dd);
                dd = tf_ds_fp8_dot4_bf16(fw2, make_uint2(xb.x, xb.y), dd);
                dd = tf_ds_fp8_dot4_bf16(fw3, make_uint2(xb.z, xb.w), dd);
                acc[r] = fmaf(dd, bs, acc[r]);
            }
        };
        acc_m(v1, bs1, t1, ag);
        acc_m(v3, bs3, t3, au);
    }
    int rem = k - k512, off = k512;
    if (rem >= 256) {
        const int sb = (off >> 5) + (lane >> 2);
        auto tail8 = [&](tf_ds_cgptr_t<uint8_t> pw, tf_ds_cgptr_t<uint16_t> ps, float (&acc)[M]) {
            const uint32_t v = *reinterpret_cast<tf_ds_cgptr_t<uint32_t>>(pw + (off >> 1) + lane * 4);
            const float bs = __half2float(__ushort_as_half(ps[sb]));
            float fw0[4], fw1[4];
            tf_ds_q4_decode4(v, fw0);
            tf_ds_q4_decode4(v >> 16, fw1);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const tf_ds_u32x4_t xa = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(x_ptrs[r] + off + lane * 8);
                float dd = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
                dd = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), dd);
                acc[r] = fmaf(dd, bs, acc[r]);
            }
        };
        tail8(p1, ps1, ag);
        tail8(p3, ps3, au);
        off += 256;
        rem -= 256;
    }
    if (rem >= 128) {
        const int sb = (off >> 5) + (lane >> 3);
        auto tail4 = [&](tf_ds_cgptr_t<uint8_t> pw, tf_ds_cgptr_t<uint16_t> ps, float (&acc)[M]) {
            const uint16_t v = *reinterpret_cast<tf_ds_cgptr_t<uint16_t>>(pw + (off >> 1) + lane * 2);
            const float bs = __half2float(__ushort_as_half(ps[sb]));
            float fw[4];
            tf_ds_q4_decode4(v, fw);
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const tf_ds_u32x2_t xa = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(x_ptrs[r] + off + lane * 4);
                acc[r] = fmaf(tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), 0.0f), bs, acc[r]);
            }
        };
        tail4(p1, ps1, ag);
        tail4(p3, ps3, au);
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        const float gv = tf_ds_wave_sum(ag[r]);
        const float uv = tf_ds_wave_sum(au[r]);
        if (lane == 0) {
            mid[int64_t(pos_base + static_cast<uint32_t>(r)) * inter + col] =
                static_cast<uint16_t>(tf_ds_q4_bf16_rne(tf_ds_act_swiglu_clamp(gv, uv, limit)));
        }
    }
}

template <int M>
static __device__ __forceinline__ void tf_ds_q4_dn_scalar_m(
    tf_ds_cgptr_t<uint8_t> wc, tf_ds_cgptr_t<uint16_t> scr,
    tf_ds_cgptr_t<uint16_t> mp, tf_ds_gptr_t<float> down_out,
    uint32_t pos_base, int col, int n, int k, int lane) {
    const int ntiles = k >> 9;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int k512 = ntiles << 9;
    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.0f;

    for (int step = 0; step < ntiles; ++step) {
        int ti = t0 + step;
        if (ti >= ntiles) ti -= ntiles;
        const int t = ti << 9;
        const tf_ds_u32x2_t wv = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(wc + (t >> 1) + lane * 8);
        const float bs = __half2float(__ushort_as_half(scr[(t >> 5) + (lane >> 1)]));
        float fw0[4], fw1[4], fw2[4], fw3[4];
        tf_ds_q4_decode4(wv.x, fw0);
        tf_ds_q4_decode4(wv.x >> 16, fw1);
        tf_ds_q4_decode4(wv.y, fw2);
        tf_ds_q4_decode4(wv.y >> 16, fw3);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            tf_ds_cgptr_t<tf_ds_u32x4_t> xp = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(mp + int64_t(r) * k + t + lane * 16);
            const tf_ds_u32x4_t xa = xp[0], xb = xp[1];
            float dd = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
            dd = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), dd);
            dd = tf_ds_fp8_dot4_bf16(fw2, make_uint2(xb.x, xb.y), dd);
            dd = tf_ds_fp8_dot4_bf16(fw3, make_uint2(xb.z, xb.w), dd);
            acc[r] = fmaf(dd, bs, acc[r]);
        }
    }
    int rem = k - k512, off = k512;
    if (rem >= 256) {
        const uint32_t wv = *reinterpret_cast<tf_ds_cgptr_t<uint32_t>>(wc + (off >> 1) + lane * 4);
        const float bs = __half2float(__ushort_as_half(scr[(off >> 5) + (lane >> 2)]));
        float fw0[4], fw1[4];
        tf_ds_q4_decode4(wv, fw0);
        tf_ds_q4_decode4(wv >> 16, fw1);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const tf_ds_u32x4_t xa = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(mp + int64_t(r) * k + off + lane * 8);
            float dd = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
            dd = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), dd);
            acc[r] = fmaf(dd, bs, acc[r]);
        }
        off += 256;
        rem -= 256;
    }
    if (rem >= 128) {
        const uint16_t wv = *reinterpret_cast<tf_ds_cgptr_t<uint16_t>>(wc + (off >> 1) + lane * 2);
        const float bs = __half2float(__ushort_as_half(scr[(off >> 5) + (lane >> 3)]));
        float fw[4];
        tf_ds_q4_decode4(wv, fw);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const tf_ds_u32x2_t xa = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(mp + int64_t(r) * k + off + lane * 4);
            acc[r] = fmaf(tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), 0.0f), bs, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        const float v = tf_ds_wave_sum(acc[r]);
        if (lane == 0) down_out[int64_t(pos_base + static_cast<uint32_t>(r)) * n + col] = v;
    }
}

template <int KSplit, bool IsGateUp>
static __device__ void tf_ds_q4_moe_hybrid16_body(const tf_ds_fitq_moe_args& a) {
    constexpr int Threads = KSplit * 32;
    constexpr int BN = 16;
    constexpr int BK = KSplit * 32;
    constexpr int StrideK = BK + 8;
    constexpr int LanesPerRow = BK / 16;
    constexpr int ColsPerWave = BN / KSplit;

    const uint32_t gidx = blockIdx.y;
    const uint32_t n_groups = __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0]);
    if (gidx >= n_groups) return;

    const int d = static_cast<int>(a.d);
    const int inter = static_cast<int>(a.inter);
    const int n = IsGateUp ? inter : d;
    const int k = IsGateUp ? d : inter;
    const int bn = static_cast<int>(blockIdx.x) * BN;
    if (bn >= n) return;

    const tf_ds_u32x2_t grp = tf_ds_gconst<tf_ds_u32x2_t>(a.groups)[gidx];
    const uint32_t le = __builtin_amdgcn_readfirstlane(grp.x & 0xFFFFu);
    const int rr = static_cast<int>(__builtin_amdgcn_readfirstlane(grp.x >> 16));
    const uint32_t pos0 = __builtin_amdgcn_readfirstlane(grp.y);
    if (rr <= 0) return;

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int kh = k >> 1;
    const int ks = k >> 5;
    const uint64_t exp_w_off = IsGateUp
        ? (static_cast<uint64_t>(le) * (2ULL * static_cast<uint64_t>(inter)) * static_cast<uint64_t>(kh))
        : (static_cast<uint64_t>(le) * static_cast<uint64_t>(d) * static_cast<uint64_t>(kh));
    const uint64_t exp_s_off = IsGateUp
        ? (static_cast<uint64_t>(le) * (2ULL * static_cast<uint64_t>(inter)) * static_cast<uint64_t>(ks))
        : (static_cast<uint64_t>(le) * static_cast<uint64_t>(d) * static_cast<uint64_t>(ks));

    tf_ds_cgptr_t<uint8_t> w_base = tf_ds_gconst<uint8_t>(IsGateUp ? a.gu_streams : a.down_streams);
    tf_ds_cgptr_t<uint16_t> s_base = tf_ds_gconst<uint16_t>(IsGateUp ? a.gu_s_row : a.down_s_row);
    tf_ds_cgptr_t<uint16_t> x_base = tf_ds_gconst<uint16_t>(IsGateUp ? a.x : a.mid);
    tf_ds_cgptr_t<int32_t> rows_token = tf_ds_gconst<int32_t>(a.rows_token);
    const int64_t x_stride = IsGateUp ? static_cast<int64_t>(a.ldx) : static_cast<int64_t>(inter);

    // Fast path for rr <= 2 (or non-BK-aligned k): zero LDS, zero barriers, branch-free MConst scalar.
    if (rr <= 2 || (k & (BK - 1)) != 0) {
        if constexpr (IsGateUp) {
            tf_ds_gptr_t<uint16_t> mid_out = tf_ds_gmut<uint16_t>(a.mid);
            for (int r0 = 0; r0 < rr; ) {
                if (rr - r0 >= 2) {
                    tf_ds_cgptr_t<uint16_t> xp[2] = {
                        x_base + int64_t(__builtin_amdgcn_readfirstlane(rows_token[pos0 + r0 + 0])) * x_stride,
                        x_base + int64_t(__builtin_amdgcn_readfirstlane(rows_token[pos0 + r0 + 1])) * x_stride
                    };
#pragma unroll
                    for (int ci = 0; ci < ColsPerWave; ++ci) {
                        const int col = bn + wave * ColsPerWave + ci;
                        if (col < n) tf_ds_q4_gu_scalar_m<2>(w_base + exp_w_off + uint64_t(col) * kh, s_base + exp_s_off + uint64_t(col) * ks,
                                                             w_base + exp_w_off + uint64_t(inter + col) * kh, s_base + exp_s_off + uint64_t(inter + col) * ks,
                                                             xp, mid_out, pos0 + static_cast<uint32_t>(r0), col, inter, k, lane, a.swiglu_limit);
                    }
                    r0 += 2;
                } else {
                    tf_ds_cgptr_t<uint16_t> xp[1] = {
                        x_base + int64_t(__builtin_amdgcn_readfirstlane(rows_token[pos0 + r0])) * x_stride
                    };
#pragma unroll
                    for (int ci = 0; ci < ColsPerWave; ++ci) {
                        const int col = bn + wave * ColsPerWave + ci;
                        if (col < n) tf_ds_q4_gu_scalar_m<1>(w_base + exp_w_off + uint64_t(col) * kh, s_base + exp_s_off + uint64_t(col) * ks,
                                                             w_base + exp_w_off + uint64_t(inter + col) * kh, s_base + exp_s_off + uint64_t(inter + col) * ks,
                                                             xp, mid_out, pos0 + static_cast<uint32_t>(r0), col, inter, k, lane, a.swiglu_limit);
                    }
                    r0 += 1;
                }
            }
        } else {
            tf_ds_gptr_t<float> dn_out = tf_ds_gmut<float>(a.down_out);
            for (int r0 = 0; r0 < rr; ) {
                tf_ds_cgptr_t<uint16_t> mp = x_base + int64_t(pos0 + static_cast<uint32_t>(r0)) * inter;
                if (rr - r0 >= 2) {
#pragma unroll
                    for (int ci = 0; ci < ColsPerWave; ++ci) {
                        const int col = bn + wave * ColsPerWave + ci;
                        if (col < n) tf_ds_q4_dn_scalar_m<2>(w_base + exp_w_off + uint64_t(col) * kh, s_base + exp_s_off + uint64_t(col) * ks,
                                                             mp, dn_out, pos0 + static_cast<uint32_t>(r0), col, n, k, lane);
                    }
                    r0 += 2;
                } else {
#pragma unroll
                    for (int ci = 0; ci < ColsPerWave; ++ci) {
                        const int col = bn + wave * ColsPerWave + ci;
                        if (col < n) tf_ds_q4_dn_scalar_m<1>(w_base + exp_w_off + uint64_t(col) * kh, s_base + exp_s_off + uint64_t(col) * ks,
                                                             mp, dn_out, pos0 + static_cast<uint32_t>(r0), col, n, k, lane);
                    }
                    r0 += 1;
                }
            }
        }
        return;
    }

    // rr >= 3 (up to 16!): Coalesced KSplit LDS-WMMA (reads expert weights ONCE for all rr tokens!).
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    const int lr = tid / LanesPerRow;
    const int lc16 = (tid % LanesPerRow) * 16;
    const int lsc_off = lc16 >> 5;
    const int n_steps = k / BK;
    const int s0 = (blockIdx.x * 5) % n_steps;

    union SharedMem {
        struct {
            uint16_t sX[16][StrideK];
            uint16_t sW1[BN][StrideK];
            uint16_t sW3[IsGateUp ? BN : 1][IsGateUp ? StrideK : 1];
        } tile;
        struct {
            float g[KSplit][16][BN];
            float u[IsGateUp ? KSplit : 1][16][BN];
        } red;
    };
    __shared__ __attribute__((aligned(16))) SharedMem sh;

    const int w_col = bn + lr;
    const bool vw = (w_col < n);
    tf_ds_cgptr_t<uint8_t> pw1 = vw ? (w_base + exp_w_off + uint64_t(w_col) * kh + (lc16 >> 1)) : w_base;
    tf_ds_cgptr_t<uint16_t> ps1 = vw ? (s_base + exp_s_off + uint64_t(w_col) * ks + lsc_off) : s_base;
    tf_ds_cgptr_t<uint8_t> pw3 = (IsGateUp && vw) ? (w_base + exp_w_off + uint64_t(inter + w_col) * kh + (lc16 >> 1)) : w_base;
    tf_ds_cgptr_t<uint16_t> ps3 = (IsGateUp && vw) ? (s_base + exp_s_off + uint64_t(inter + w_col) * ks + lsc_off) : s_base;

    const bool vx = (lr < rr);
    const int64_t x_row_idx = vx ? (IsGateUp ? int64_t(rows_token[pos0 + lr]) : int64_t(pos0 + lr)) : 0;
    tf_ds_cgptr_t<uint16_t> px = vx ? (x_base + x_row_idx * x_stride + lc16) : x_base;

    tf_ds_fp8_f32x8_t ag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    tf_ds_fp8_f32x8_t au = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int st_idx = s0;
    const int k0 = st_idx * BK, ks0 = k0 >> 5;
    tf_ds_u32x4_t rx_a = {0, 0, 0, 0}, rx_b = {0, 0, 0, 0};
    if (vx) {
        tf_ds_cgptr_t<tf_ds_u32x4_t> xp = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(px + k0);
        rx_a = xp[0];
        rx_b = xp[1];
    }
    tf_ds_u32x2_t rw1 = {0, 0}, rw3 = {0, 0};
    uint16_t rs1 = 0, rs3 = 0;
    if (vw) {
        rw1 = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(pw1 + (k0 >> 1));
        rs1 = ps1[ks0];
    }
    if constexpr (IsGateUp) {
        if (vw) {
            rw3 = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(pw3 + (k0 >> 1));
            rs3 = ps3[ks0];
        }
    }

    for (int step = 0; step < n_steps; ++step) {
        tf_ds_u32x4_t* sxp = reinterpret_cast<tf_ds_u32x4_t*>(&sh.tile.sX[lr][lc16]);
        sxp[0] = rx_a;
        sxp[1] = rx_b;
        {
            const float bs1 = __half2float(__ushort_as_half(rs1));
            const float n8 = -8.0f * bs1;
            tf_ds_u32x4_t* sw1p = reinterpret_cast<tf_ds_u32x4_t*>(&sh.tile.sW1[lr][lc16]);
            sw1p[0] = tf_ds_q4_u32_to_bf16_u4(rw1.x, bs1, n8);
            sw1p[1] = tf_ds_q4_u32_to_bf16_u4(rw1.y, bs1, n8);
        }
        if constexpr (IsGateUp) {
            const float bs3 = __half2float(__ushort_as_half(rs3));
            const float n8 = -8.0f * bs3;
            tf_ds_u32x4_t* sw3p = reinterpret_cast<tf_ds_u32x4_t*>(&sh.tile.sW3[lr][lc16]);
            sw3p[0] = tf_ds_q4_u32_to_bf16_u4(rw3.x, bs3, n8);
            sw3p[1] = tf_ds_q4_u32_to_bf16_u4(rw3.y, bs3, n8);
        }
        __syncthreads();

        if (step + 1 < n_steps) {
            st_idx += 1;
            if (st_idx >= n_steps) st_idx -= n_steps;
            const int kn = st_idx * BK, ksn = kn >> 5;
            if (vx) {
                tf_ds_cgptr_t<tf_ds_u32x4_t> xp = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x4_t>>(px + kn);
                rx_a = xp[0];
                rx_b = xp[1];
            }
            if (vw) {
                rw1 = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(pw1 + (kn >> 1));
                rs1 = ps1[ksn];
                if constexpr (IsGateUp) {
                    rw3 = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(pw3 + (kn >> 1));
                    rs3 = ps3[ksn];
                }
            }
        }

        const tf_ds_fp8_bf16x16_t a0 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sX[l16][wave * 32 + 0]);
        const tf_ds_fp8_bf16x16_t a1 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sX[l16][wave * 32 + 16]);
        const tf_ds_fp8_bf16x16_t b0 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sW1[l16][wave * 32 + 0]);
        const tf_ds_fp8_bf16x16_t b1 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sW1[l16][wave * 32 + 16]);
        ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, ag);
        ag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, ag);
        if constexpr (IsGateUp) {
            const tf_ds_fp8_bf16x16_t u0 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sW3[l16][wave * 32 + 0]);
            const tf_ds_fp8_bf16x16_t u1 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sh.tile.sW3[l16][wave * 32 + 16]);
            au = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, u0, au);
            au = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, u1, au);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = i * 2 + half_id;
        sh.red.g[wave][r][l16] = ag[i];
        if constexpr (IsGateUp) sh.red.u[wave][r][l16] = au[i];
    }
    __syncthreads();

    for (int idx = tid; idx < rr * BN; idx += Threads) {
        const int r = idx >> 4;
        const int c_loc = idx & 15;
        const int col = bn + c_loc;
        if (col < n) {
            float vg = 0.0f, vu = 0.0f;
#pragma unroll
            for (int w = 0; w < KSplit; ++w) {
                vg += sh.red.g[w][r][c_loc];
                if constexpr (IsGateUp) vu += sh.red.u[w][r][c_loc];
            }
            if constexpr (IsGateUp) {
                tf_ds_gmut<uint16_t>(a.mid)[int64_t(pos0 + static_cast<uint32_t>(r)) * inter + col] =
                    static_cast<uint16_t>(tf_ds_q4_bf16_rne(tf_ds_act_swiglu_clamp(vg, vu, a.swiglu_limit)));
            } else {
                tf_ds_gmut<float>(a.down_out)[int64_t(pos0 + static_cast<uint32_t>(r)) * d + col] = vg;
            }
        }
    }
}

// Grid: ((inter + 15) / 16, rows * top_k, 1), Block: 256 (KSplit=8, BN=16, MaxGroup=16).
extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_moe_q4_gateup(tf_ds_fitq_moe_args a) {
    tf_ds_q4_moe_hybrid16_body<8, true>(a);
}

// Grid: ((d + 15) / 16, rows * top_k, 1), Block: 128 (KSplit=4, BN=16, MaxGroup=16).
extern "C" __global__ void __launch_bounds__(128) tf_ds_fp8_moe_q4_down(tf_ds_fitq_moe_args a) {
    tf_ds_q4_moe_hybrid16_body<4, false>(a);
}
