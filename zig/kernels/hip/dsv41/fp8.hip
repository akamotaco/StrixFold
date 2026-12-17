/* Native 0-bit lossless FP8 E4M3fn + UE8M0 (block-32) projections for the dsv41 family on HIP
 * (registered in registry.json; dense.zig dispatches them when weights.Linear.fp8_scales != 0,
 * hip_load.zig binds them).
 *
 * Every protected linear in DeepSeek-V4.1-Flash-1214-FITQ (wq_a, wkv, shared_experts.{w1,w3,w2},
 * engram.wkv, indexer.wq_b) originates from the official FP8 E4M3fn + UE8M0 (block 32) checkpoint;
 * storing weights as u8 [N, K] E4M3fn + u8 [N, K/32] UE8M0 cuts decode weight bandwidth in half
 * with 0-bit mathematical loss (every E4M3fn * 2^(sc-127) value is exact in both FP32 and BF16).
 *
 * Decode / verify GEMV (100% row-invariant: every row sums the exact same K tiles in the exact
 * same order regardless of batch size; WCols=1, 8 cols/block, 256 threads, 0 spills):
 *   - tf_ds_fp8_gemv / tf_ds_fp8_gemv_bf16: K-staggered 512-elem uint4 main loop + 256/128 tails.
 *   - tf_ds_fp8_shared_swiglu: fused shared-expert gate (w1) + staggered up (w3) + FP32 SwiGLU -> BF16.
 *
 * Prefill GEMM (BF16 x in, FP8 E4M3 + UE8M0 w in, FP32 compute, FP32 or BF16 out):
 *   - tf_ds_fp8_gemm_wmma_128_f32 / tf_ds_fp8_gemm_wmma_128_bf16 (BM=128, BN=128, BK=32, 256 threads, 0 spills)
 *   - tf_ds_fp8_gemm_wmma_64_f32  / tf_ds_fp8_gemm_wmma_64_bf16  (BM=64,  BN=64,  BK=32, 128 threads, 0 spills)
 *   BK=32 aligns 1:1 with the UE8M0 block size; each tile dequantizes w directly to exact BF16 in LDS
 *   and executes native gfx1151 WMMA_F32_16x16x16_BF16. */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "abi.h"

#define TF_DS_FP8_WAVES 8
#define TF_DS_FP8_PASS 4

static __device__ __forceinline__ float tf_ds_fp8_wave_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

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

    for (int r0 = 0; r0 < rows; r0 += TF_DS_FP8_PASS) {
        const int rr = min(TF_DS_FP8_PASS, rows - r0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        if (rr == 1) {
            const uint16_t* xr = x + int64_t(r0) * ldx;
            for (int step = 0; step < ntiles; ++step) {
                int ti = t0 + step;
                if (ti >= ntiles) ti -= ntiles;
                const int t = ti << 9;
                const uint4 wv = *reinterpret_cast<const uint4*>(wc + t + lane * 16);
                const float bs = __uint_as_float(static_cast<uint32_t>(sc_row[(t >> 5) + (lane >> 1)]) << 23);
                const uint4* xp = reinterpret_cast<const uint4*>(xr + t + lane * 16);
                const uint4 xa = xp[0];
                const uint4 xb = xp[1];
                float d = 0.0f;
                float fw[4];
                tf_ds_fp8_decode4(wv.x, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), d);
                tf_ds_fp8_decode4(wv.y, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.z, xa.w), d);
                tf_ds_fp8_decode4(wv.z, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.x, xb.y), d);
                tf_ds_fp8_decode4(wv.w, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.z, xb.w), d);
                a0 = fmaf(d, bs, a0);
            }
        } else {
            for (int step = 0; step < ntiles; ++step) {
                int ti = t0 + step;
                if (ti >= ntiles) ti -= ntiles;
                const int t = ti << 9;
                const uint4 wv = *reinterpret_cast<const uint4*>(wc + t + lane * 16);
                const float bs = __uint_as_float(static_cast<uint32_t>(sc_row[(t >> 5) + (lane >> 1)]) << 23);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float fw[4];
                {
                    const uint4 xa0 = *reinterpret_cast<const uint4*>(x + int64_t(r0 + 0) * ldx + t + lane * 16);
                    const uint4 xa1 = (rr > 1) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 1) * ldx + t + lane * 16) : make_uint4(0, 0, 0, 0);
                    const uint4 xa2 = (rr > 2) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 2) * ldx + t + lane * 16) : make_uint4(0, 0, 0, 0);
                    const uint4 xa3 = (rr > 3) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 3) * ldx + t + lane * 16) : make_uint4(0, 0, 0, 0);
                    tf_ds_fp8_decode4(wv.x, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.x, xa0.y), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.x, xa1.y), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.x, xa2.y), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.x, xa3.y), d3);
                    tf_ds_fp8_decode4(wv.y, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.z, xa0.w), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.z, xa1.w), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.z, xa2.w), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.z, xa3.w), d3);
                }
                {
                    const uint4 xb0 = *reinterpret_cast<const uint4*>(x + int64_t(r0 + 0) * ldx + t + lane * 16 + 8);
                    const uint4 xb1 = (rr > 1) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 1) * ldx + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                    const uint4 xb2 = (rr > 2) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 2) * ldx + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                    const uint4 xb3 = (rr > 3) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 3) * ldx + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                    tf_ds_fp8_decode4(wv.z, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.x, xb0.y), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.x, xb1.y), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.x, xb2.y), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.x, xb3.y), d3);
                    tf_ds_fp8_decode4(wv.w, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.z, xb0.w), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.z, xb1.w), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.z, xb2.w), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.z, xb3.w), d3);
                }
                a0 = fmaf(d0, bs, a0);
                if (rr > 1) a1 = fmaf(d1, bs, a1);
                if (rr > 2) a2 = fmaf(d2, bs, a2);
                if (rr > 3) a3 = fmaf(d3, bs, a3);
            }
        }

        int rem = k - k512;
        int off = k512;
        if (rem >= 256) {
            const uint2 wv = *reinterpret_cast<const uint2*>(wc + off + lane * 8);
            const float bs = __uint_as_float(static_cast<uint32_t>(sc_row[(off >> 5) + (lane >> 2)]) << 23);
            float fw0[4], fw1[4];
            tf_ds_fp8_decode4(wv.x, fw0);
            tf_ds_fp8_decode4(wv.y, fw1);
            auto do_row = [&](int r, float a) -> float {
                const uint4 xa = *reinterpret_cast<const uint4*>(x + int64_t(r0 + r) * ldx + off + lane * 8);
                float d = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
                d = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), d);
                return fmaf(d, bs, a);
            };
            a0 = do_row(0, a0);
            if (rr > 1) a1 = do_row(1, a1);
            if (rr > 2) a2 = do_row(2, a2);
            if (rr > 3) a3 = do_row(3, a3);
            off += 256;
            rem -= 256;
        }
        if (rem >= 128) {
            const uint32_t wv = *reinterpret_cast<const uint32_t*>(wc + off + lane * 4);
            const float bs = __uint_as_float(static_cast<uint32_t>(sc_row[(off >> 5) + (lane >> 3)]) << 23);
            float fw[4];
            tf_ds_fp8_decode4(wv, fw);
            auto do_row = [&](int r, float a) -> float {
                const uint2 xa = *reinterpret_cast<const uint2*>(x + int64_t(r0 + r) * ldx + off + lane * 4);
                return fmaf(tf_ds_fp8_dot4_bf16(fw, xa, 0.0f), bs, a);
            };
            a0 = do_row(0, a0);
            if (rr > 1) a1 = do_row(1, a1);
            if (rr > 2) a2 = do_row(2, a2);
            if (rr > 3) a3 = do_row(3, a3);
        }

        const float as[4] = {a0, a1, a2, a3};
        for (int r = 0; r < rr; ++r) {
            const float v = tf_ds_fp8_wave_sum(as[r]);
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

    for (int r0 = 0; r0 < rows; r0 += TF_DS_FP8_PASS) {
        const int rr = min(TF_DS_FP8_PASS, rows - r0);
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

        if (rr == 1) {
            const uint16_t* xr = x + int64_t(r0) * ldx;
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
                {
                    const uint4* xp = reinterpret_cast<const uint4*>(xr + t1 + lane * 16);
                    const uint4 xa = xp[0], xb = xp[1];
                    float d = 0.0f, fw[4];
                    tf_ds_fp8_decode4(v1.x, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), d);
                    tf_ds_fp8_decode4(v1.y, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.z, xa.w), d);
                    tf_ds_fp8_decode4(v1.z, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.x, xb.y), d);
                    tf_ds_fp8_decode4(v1.w, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.z, xb.w), d);
                    ag0 = fmaf(d, bs1, ag0);
                }
                {
                    const uint4* xp = reinterpret_cast<const uint4*>(xr + t3 + lane * 16);
                    const uint4 xa = xp[0], xb = xp[1];
                    float d = 0.0f, fw[4];
                    tf_ds_fp8_decode4(v3.x, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), d);
                    tf_ds_fp8_decode4(v3.y, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.z, xa.w), d);
                    tf_ds_fp8_decode4(v3.z, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.x, xb.y), d);
                    tf_ds_fp8_decode4(v3.w, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.z, xb.w), d);
                    au0 = fmaf(d, bs3, au0);
                }
            }
        } else {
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
                auto accum_16 = [&](uint4 v, float bs, int t, float& a0, float& a1, float& a2, float& a3) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, fw[4];
                    {
                        const uint4 xa0 = *reinterpret_cast<const uint4*>(x + int64_t(r0 + 0) * ldx + t + lane * 16);
                        const uint4 xa1 = (rr > 1) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 1) * ldx + t + lane * 16) : make_uint4(0, 0, 0, 0);
                        const uint4 xa2 = (rr > 2) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 2) * ldx + t + lane * 16) : make_uint4(0, 0, 0, 0);
                        const uint4 xa3 = (rr > 3) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 3) * ldx + t + lane * 16) : make_uint4(0, 0, 0, 0);
                        tf_ds_fp8_decode4(v.x, fw);
                        d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.x, xa0.y), d0);
                        if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.x, xa1.y), d1);
                        if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.x, xa2.y), d2);
                        if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.x, xa3.y), d3);
                        tf_ds_fp8_decode4(v.y, fw);
                        d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.z, xa0.w), d0);
                        if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.z, xa1.w), d1);
                        if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.z, xa2.w), d2);
                        if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.z, xa3.w), d3);
                    }
                    {
                        const uint4 xb0 = *reinterpret_cast<const uint4*>(x + int64_t(r0 + 0) * ldx + t + lane * 16 + 8);
                        const uint4 xb1 = (rr > 1) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 1) * ldx + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                        const uint4 xb2 = (rr > 2) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 2) * ldx + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                        const uint4 xb3 = (rr > 3) ? *reinterpret_cast<const uint4*>(x + int64_t(r0 + 3) * ldx + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                        tf_ds_fp8_decode4(v.z, fw);
                        d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.x, xb0.y), d0);
                        if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.x, xb1.y), d1);
                        if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.x, xb2.y), d2);
                        if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.x, xb3.y), d3);
                        tf_ds_fp8_decode4(v.w, fw);
                        d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.z, xb0.w), d0);
                        if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.z, xb1.w), d1);
                        if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.z, xb2.w), d2);
                        if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.z, xb3.w), d3);
                    }
                    a0 = fmaf(d0, bs, a0);
                    if (rr > 1) a1 = fmaf(d1, bs, a1);
                    if (rr > 2) a2 = fmaf(d2, bs, a2);
                    if (rr > 3) a3 = fmaf(d3, bs, a3);
                };
                accum_16(v1, bs1, t1, ag0, ag1, ag2, ag3);
                accum_16(v3, bs3, t3, au0, au1, au2, au3);
            }
        }

        int rem = k - k512;
        int off = k512;
        if (rem >= 256) {
            const int sb = (off >> 5) + (lane >> 2);
            auto do_tail8 = [&](const uint8_t* pw, const uint8_t* ps, float& a0, float& a1, float& a2, float& a3) {
                const uint2 v = *reinterpret_cast<const uint2*>(pw + off + lane * 8);
                const float bs = __uint_as_float(static_cast<uint32_t>(ps[sb]) << 23);
                float fw0[4], fw1[4];
                tf_ds_fp8_decode4(v.x, fw0);
                tf_ds_fp8_decode4(v.y, fw1);
                auto row8 = [&](int r, float a) -> float {
                    const uint4 xa = *reinterpret_cast<const uint4*>(x + int64_t(r0 + r) * ldx + off + lane * 8);
                    float d = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
                    d = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), d);
                    return fmaf(d, bs, a);
                };
                a0 = row8(0, a0);
                if (rr > 1) a1 = row8(1, a1);
                if (rr > 2) a2 = row8(2, a2);
                if (rr > 3) a3 = row8(3, a3);
            };
            do_tail8(p1, ps1, ag0, ag1, ag2, ag3);
            do_tail8(p3, ps3, au0, au1, au2, au3);
            off += 256;
            rem -= 256;
        }
        if (rem >= 128) {
            const int sb = (off >> 5) + (lane >> 3);
            auto do_tail4 = [&](const uint8_t* pw, const uint8_t* ps, float& a0, float& a1, float& a2, float& a3) {
                const uint32_t v = *reinterpret_cast<const uint32_t*>(pw + off + lane * 4);
                const float bs = __uint_as_float(static_cast<uint32_t>(ps[sb]) << 23);
                float fw[4];
                tf_ds_fp8_decode4(v, fw);
                auto row4 = [&](int r, float a) -> float {
                    const uint2 xa = *reinterpret_cast<const uint2*>(x + int64_t(r0 + r) * ldx + off + lane * 4);
                    return fmaf(tf_ds_fp8_dot4_bf16(fw, xa, 0.0f), bs, a);
                };
                a0 = row4(0, a0);
                if (rr > 1) a1 = row4(1, a1);
                if (rr > 2) a2 = row4(2, a2);
                if (rr > 3) a3 = row4(3, a3);
            };
            do_tail4(p1, ps1, ag0, ag1, ag2, ag3);
            do_tail4(p3, ps3, au0, au1, au2, au3);
        }

        const float ags[4] = {ag0, ag1, ag2, ag3};
        const float aus[4] = {au0, au1, au2, au3};
        for (int r = 0; r < rr; ++r) {
            float gv = tf_ds_fp8_wave_sum(ags[r]);
            float uv = tf_ds_fp8_wave_sum(aus[r]);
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

// Native gfx1151 WMMA FP8-E4M3-UE8M0 x BF16 -> FP32 / BF16 prefill GEMM.
// k must be a positive multiple of 32; w and x's rows 16-byte aligned (ldx multiple of 8).
using tf_ds_fp8_bf16x16_t = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using tf_ds_fp8_f32x8_t   = __attribute__((__vector_size__(8 * sizeof(float)))) float;

template <bool OutBf16>
static __device__ void tf_ds_fp8_gemm_wmma_128_body(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const uint16_t* __restrict__ x, void* __restrict__ y,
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

    tf_ds_fp8_f32x8_t acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int l16 = lane & 15;
    const int k_tiles = k >> 5;
    const int k_start = (bid * 5) % k_tiles;
    const int lr = tid >> 2;
    const int lc = (tid & 3) * 8;
    const int ks = k >> 5;

    int kt0 = k_start;
    const int k0 = kt0 << 5;
    uint4 rx0 = (bm + lr      < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr)      * ldx + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rx1 = (bm + lr + 64 < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr + 64) * ldx + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint2 rw0 = (bn + lr      < n) ? *reinterpret_cast<const uint2*>(w + int64_t(bn + lr)      * k   + k0 + lc) : make_uint2(0, 0);
    uint2 rw1 = (bn + lr + 64 < n) ? *reinterpret_cast<const uint2*>(w + int64_t(bn + lr + 64) * k   + k0 + lc) : make_uint2(0, 0);
    uint32_t rs0 = (bn + lr      < n) ? static_cast<uint32_t>(scales[int64_t(bn + lr)      * ks + kt0]) : 127u;
    uint32_t rs1 = (bn + lr + 64 < n) ? static_cast<uint32_t>(scales[int64_t(bn + lr + 64) * ks + kt0]) : 127u;

    for (int step = 0; step < k_tiles; ++step) {
        *reinterpret_cast<uint4*>(&sX[lr][lc])      = rx0;
        *reinterpret_cast<uint4*>(&sX[lr + 64][lc]) = rx1;
        *reinterpret_cast<uint4*>(&sW[lr][lc])      = tf_ds_fp8_u2_to_bf16_u4(rw0, rs0);
        *reinterpret_cast<uint4*>(&sW[lr + 64][lc]) = tf_ds_fp8_u2_to_bf16_u4(rw1, rs1);
        __syncthreads();

        if (step + 1 < k_tiles) {
            int ktn = kt0 + 1;
            if (ktn >= k_tiles) ktn -= k_tiles;
            kt0 = ktn;
            const int kn = ktn << 5;
            rx0 = (bm + lr      < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr)      * ldx + kn + lc) : make_uint4(0, 0, 0, 0);
            rx1 = (bm + lr + 64 < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr + 64) * ldx + kn + lc) : make_uint4(0, 0, 0, 0);
            rw0 = (bn + lr      < n) ? *reinterpret_cast<const uint2*>(w + int64_t(bn + lr)      * k   + kn + lc) : make_uint2(0, 0);
            rw1 = (bn + lr + 64 < n) ? *reinterpret_cast<const uint2*>(w + int64_t(bn + lr + 64) * k   + kn + lc) : make_uint2(0, 0);
            rs0 = (bn + lr      < n) ? static_cast<uint32_t>(scales[int64_t(bn + lr)      * ks + ktn]) : 127u;
            rs1 = (bn + lr + 64 < n) ? static_cast<uint32_t>(scales[int64_t(bn + lr + 64) * ks + ktn]) : 127u;
        }

#pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            const tf_ds_fp8_bf16x16_t b0 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sW[wn * 32 + 0  + l16][ksub * 16]);
            const tf_ds_fp8_bf16x16_t b1 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sW[wn * 32 + 16 + l16][ksub * 16]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const tf_ds_fp8_bf16x16_t a = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sX[wm * 64 + mi * 16 + l16][ksub * 16]);
                acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, acc[mi][0]);
                acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, acc[mi][1]);
            }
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
                    if constexpr (OutBf16) {
                        reinterpret_cast<__hip_bfloat16*>(y)[int64_t(row) * ldy + col] = __float2bfloat16(acc[mi][ni][i]);
                    } else {
                        float* dst = reinterpret_cast<float*>(y) + int64_t(row) * ldy + col;
                        *dst = accumulate ? (*dst + acc[mi][ni][i]) : acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

template <bool OutBf16>
static __device__ void tf_ds_fp8_gemm_wmma_64_body(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const uint16_t* __restrict__ x, void* __restrict__ y,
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

    tf_ds_fp8_f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int l16 = lane & 15;
    const int k_tiles = k >> 5;
    const int k_start = (bid * 5) % k_tiles;
    const int lr = tid >> 2;
    const int lc = (tid & 3) * 8;
    const int ks = k >> 5;

    int kt0 = k_start;
    const int k0 = kt0 << 5;
    uint4 rx0 = (bm + lr      < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr)      * ldx + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint4 rx1 = (bm + lr + 32 < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr + 32) * ldx + k0 + lc) : make_uint4(0, 0, 0, 0);
    uint2 rw0 = (bn + lr      < n) ? *reinterpret_cast<const uint2*>(w + int64_t(bn + lr)      * k   + k0 + lc) : make_uint2(0, 0);
    uint2 rw1 = (bn + lr + 32 < n) ? *reinterpret_cast<const uint2*>(w + int64_t(bn + lr + 32) * k   + k0 + lc) : make_uint2(0, 0);
    uint32_t rs0 = (bn + lr      < n) ? static_cast<uint32_t>(scales[int64_t(bn + lr)      * ks + kt0]) : 127u;
    uint32_t rs1 = (bn + lr + 32 < n) ? static_cast<uint32_t>(scales[int64_t(bn + lr + 32) * ks + kt0]) : 127u;

    for (int step = 0; step < k_tiles; ++step) {
        *reinterpret_cast<uint4*>(&sX[lr][lc])      = rx0;
        *reinterpret_cast<uint4*>(&sX[lr + 32][lc]) = rx1;
        *reinterpret_cast<uint4*>(&sW[lr][lc])      = tf_ds_fp8_u2_to_bf16_u4(rw0, rs0);
        *reinterpret_cast<uint4*>(&sW[lr + 32][lc]) = tf_ds_fp8_u2_to_bf16_u4(rw1, rs1);
        __syncthreads();

        if (step + 1 < k_tiles) {
            int ktn = kt0 + 1;
            if (ktn >= k_tiles) ktn -= k_tiles;
            kt0 = ktn;
            const int kn = ktn << 5;
            rx0 = (bm + lr      < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr)      * ldx + kn + lc) : make_uint4(0, 0, 0, 0);
            rx1 = (bm + lr + 32 < m) ? *reinterpret_cast<const uint4*>(x + int64_t(bm + lr + 32) * ldx + kn + lc) : make_uint4(0, 0, 0, 0);
            rw0 = (bn + lr      < n) ? *reinterpret_cast<const uint2*>(w + int64_t(bn + lr)      * k   + kn + lc) : make_uint2(0, 0);
            rw1 = (bn + lr + 32 < n) ? *reinterpret_cast<const uint2*>(w + int64_t(bn + lr + 32) * k   + kn + lc) : make_uint2(0, 0);
            rs0 = (bn + lr      < n) ? static_cast<uint32_t>(scales[int64_t(bn + lr)      * ks + ktn]) : 127u;
            rs1 = (bn + lr + 32 < n) ? static_cast<uint32_t>(scales[int64_t(bn + lr + 32) * ks + ktn]) : 127u;
        }

#pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            const tf_ds_fp8_bf16x16_t b0 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sW[wn * 32 + 0  + l16][ksub * 16]);
            const tf_ds_fp8_bf16x16_t b1 = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sW[wn * 32 + 16 + l16][ksub * 16]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const tf_ds_fp8_bf16x16_t a = *reinterpret_cast<const tf_ds_fp8_bf16x16_t*>(&sX[wm * 32 + mi * 16 + l16][ksub * 16]);
                acc[mi][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, acc[mi][0]);
                acc[mi][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, acc[mi][1]);
            }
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
                    if constexpr (OutBf16) {
                        reinterpret_cast<__hip_bfloat16*>(y)[int64_t(row) * ldy + col] = __float2bfloat16(acc[mi][ni][i]);
                    } else {
                        float* dst = reinterpret_cast<float*>(y) + int64_t(row) * ldy + col;
                        *dst = accumulate ? (*dst + acc[mi][ni][i]) : acc[mi][ni][i];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_gemm_wmma_128_f32(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, float* y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    tf_ds_fp8_gemm_wmma_128_body<false>(w, scales, x, y, m, n, k, ldx, ldy, accumulate);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_gemm_wmma_128_bf16(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, __hip_bfloat16* y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy) {
    tf_ds_fp8_gemm_wmma_128_body<true>(w, scales, x, y, m, n, k, ldx, ldy, 0);
}

extern "C" __global__ void __launch_bounds__(128) tf_ds_fp8_gemm_wmma_64_f32(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, float* y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy, int32_t accumulate) {
    tf_ds_fp8_gemm_wmma_64_body<false>(w, scales, x, y, m, n, k, ldx, ldy, accumulate);
}

extern "C" __global__ void __launch_bounds__(128) tf_ds_fp8_gemm_wmma_64_bf16(
    const uint8_t* w, const uint8_t* scales, const uint16_t* x, __hip_bfloat16* y,
    int32_t m, int32_t n, int32_t k, int64_t ldx, int64_t ldy) {
    tf_ds_fp8_gemm_wmma_64_body<true>(w, scales, x, y, m, n, k, ldx, ldy, 0);
}

/* Native 0-bit lossless FP8 E4M3fn + UE8M0 grouped MoE kernels (for DSpark / FP8 routed experts).
 * Reuses tf_ds_fitq_moe_args (240 B) and fitq.moe.dec_route / fitq.moe.combine:
 *   gu_streams   = gu_data     u8 [e_local, 2 * inter, d]  (gate [0..inter), up [inter..2*inter))
 *   gu_s_row     = gu_scales   u8 [e_local, 2 * inter, d/32]
 *   down_streams = down_data   u8 [e_local, d, inter]
 *   down_s_row   = down_scales u8 [e_local, d, inter/32]
 *   mid          = bf16 [rows * top_k, inter]
 *   down_out     = fp32 [rows * top_k, d]
 * 100% row-invariant, HIP-graph capturable, zero host sync, max_group <= 4. */

// Grid: ((inter + 7) / 8, rows * top_k, 1), Block: 256 (8 waves, 1 col/wave).
extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_moe_gateup(tf_ds_fitq_moe_args a) {
    const uint32_t gidx = blockIdx.y;
    const uint32_t n_groups = reinterpret_cast<const uint32_t*>(a.counters)[0];
    if (gidx >= n_groups) return;

    const int lane = threadIdx.x & 31;
    const int col = static_cast<int>(blockIdx.x) * TF_DS_FP8_WAVES + (threadIdx.x >> 5);
    const int inter = static_cast<int>(a.inter);
    if (col >= inter) return;

    const uint2 grp = reinterpret_cast<const uint2*>(a.groups)[gidx];
    const uint32_t le = grp.x & 0xFFFFu;
    const int rr = static_cast<int>(grp.x >> 16);
    const uint32_t pos0 = grp.y;
    if (rr <= 0) return;

    const int32_t* rows_token = reinterpret_cast<const int32_t*>(a.rows_token);
    const uint16_t* x_base = reinterpret_cast<const uint16_t*>(a.x);
    const uint16_t* x0 = x_base + int64_t(rows_token[pos0 + 0]) * a.ldx;
    const uint16_t* x1 = (rr > 1) ? (x_base + int64_t(rows_token[pos0 + 1]) * a.ldx) : x0;
    const uint16_t* x2 = (rr > 2) ? (x_base + int64_t(rows_token[pos0 + 2]) * a.ldx) : x0;
    const uint16_t* x3 = (rr > 3) ? (x_base + int64_t(rows_token[pos0 + 3]) * a.ldx) : x0;

    const int k = static_cast<int>(a.d);
    const int ks = k >> 5;
    const uint64_t exp_w_off = static_cast<uint64_t>(le) * (2ULL * static_cast<uint64_t>(inter)) * static_cast<uint64_t>(k);
    const uint64_t exp_s_off = static_cast<uint64_t>(le) * (2ULL * static_cast<uint64_t>(inter)) * static_cast<uint64_t>(ks);
    const uint8_t* p1 = reinterpret_cast<const uint8_t*>(a.gu_streams) + exp_w_off + uint64_t(col) * k;
    const uint8_t* ps1 = reinterpret_cast<const uint8_t*>(a.gu_s_row) + exp_s_off + uint64_t(col) * ks;
    const uint8_t* p3 = reinterpret_cast<const uint8_t*>(a.gu_streams) + exp_w_off + uint64_t(inter + col) * k;
    const uint8_t* ps3 = reinterpret_cast<const uint8_t*>(a.gu_s_row) + exp_s_off + uint64_t(inter + col) * ks;

    const int ntiles = k >> 9;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int shift = (ntiles > 5) ? 5 : (ntiles >> 1);
    const int k512 = ntiles << 9;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    if (rr == 1) {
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
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0 + t1 + lane * 16);
                const uint4 xa = xp[0], xb = xp[1];
                float d = 0.0f, fw[4];
                tf_ds_fp8_decode4(v1.x, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), d);
                tf_ds_fp8_decode4(v1.y, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.z, xa.w), d);
                tf_ds_fp8_decode4(v1.z, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.x, xb.y), d);
                tf_ds_fp8_decode4(v1.w, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.z, xb.w), d);
                ag0 = fmaf(d, bs1, ag0);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0 + t3 + lane * 16);
                const uint4 xa = xp[0], xb = xp[1];
                float d = 0.0f, fw[4];
                tf_ds_fp8_decode4(v3.x, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), d);
                tf_ds_fp8_decode4(v3.y, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.z, xa.w), d);
                tf_ds_fp8_decode4(v3.z, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.x, xb.y), d);
                tf_ds_fp8_decode4(v3.w, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.z, xb.w), d);
                au0 = fmaf(d, bs3, au0);
            }
        }
    } else {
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
            auto accum_16 = [&](uint4 v, float bs, int t, float& a0, float& a1, float& a2, float& a3) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, fw[4];
                {
                    const uint4 xa0 = *reinterpret_cast<const uint4*>(x0 + t + lane * 16);
                    const uint4 xa1 = (rr > 1) ? *reinterpret_cast<const uint4*>(x1 + t + lane * 16) : make_uint4(0, 0, 0, 0);
                    const uint4 xa2 = (rr > 2) ? *reinterpret_cast<const uint4*>(x2 + t + lane * 16) : make_uint4(0, 0, 0, 0);
                    const uint4 xa3 = (rr > 3) ? *reinterpret_cast<const uint4*>(x3 + t + lane * 16) : make_uint4(0, 0, 0, 0);
                    tf_ds_fp8_decode4(v.x, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.x, xa0.y), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.x, xa1.y), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.x, xa2.y), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.x, xa3.y), d3);
                    tf_ds_fp8_decode4(v.y, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.z, xa0.w), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.z, xa1.w), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.z, xa2.w), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.z, xa3.w), d3);
                }
                {
                    const uint4 xb0 = *reinterpret_cast<const uint4*>(x0 + t + lane * 16 + 8);
                    const uint4 xb1 = (rr > 1) ? *reinterpret_cast<const uint4*>(x1 + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                    const uint4 xb2 = (rr > 2) ? *reinterpret_cast<const uint4*>(x2 + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                    const uint4 xb3 = (rr > 3) ? *reinterpret_cast<const uint4*>(x3 + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                    tf_ds_fp8_decode4(v.z, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.x, xb0.y), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.x, xb1.y), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.x, xb2.y), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.x, xb3.y), d3);
                    tf_ds_fp8_decode4(v.w, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.z, xb0.w), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.z, xb1.w), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.z, xb2.w), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.z, xb3.w), d3);
                }
                a0 = fmaf(d0, bs, a0);
                if (rr > 1) a1 = fmaf(d1, bs, a1);
                if (rr > 2) a2 = fmaf(d2, bs, a2);
                if (rr > 3) a3 = fmaf(d3, bs, a3);
            };
            accum_16(v1, bs1, t1, ag0, ag1, ag2, ag3);
            accum_16(v3, bs3, t3, au0, au1, au2, au3);
        }
    }

    int rem = k - k512;
    int off = k512;
    if (rem >= 256) {
        const int sb = (off >> 5) + (lane >> 2);
        auto do_tail8 = [&](const uint8_t* pw, const uint8_t* ps, float& a0, float& a1, float& a2, float& a3) {
            const uint2 v = *reinterpret_cast<const uint2*>(pw + off + lane * 8);
            const float bs = __uint_as_float(static_cast<uint32_t>(ps[sb]) << 23);
            float fw0[4], fw1[4];
            tf_ds_fp8_decode4(v.x, fw0);
            tf_ds_fp8_decode4(v.y, fw1);
            auto row8 = [&](const uint16_t* xr, float acc) -> float {
                const uint4 xa = *reinterpret_cast<const uint4*>(xr + off + lane * 8);
                float d = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
                d = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), d);
                return fmaf(d, bs, acc);
            };
            a0 = row8(x0, a0);
            if (rr > 1) a1 = row8(x1, a1);
            if (rr > 2) a2 = row8(x2, a2);
            if (rr > 3) a3 = row8(x3, a3);
        };
        do_tail8(p1, ps1, ag0, ag1, ag2, ag3);
        do_tail8(p3, ps3, au0, au1, au2, au3);
        off += 256;
        rem -= 256;
    }
    if (rem >= 128) {
        const int sb = (off >> 5) + (lane >> 3);
        auto do_tail4 = [&](const uint8_t* pw, const uint8_t* ps, float& a0, float& a1, float& a2, float& a3) {
            const uint32_t v = *reinterpret_cast<const uint32_t*>(pw + off + lane * 4);
            const float bs = __uint_as_float(static_cast<uint32_t>(ps[sb]) << 23);
            float fw[4];
            tf_ds_fp8_decode4(v, fw);
            auto row4 = [&](const uint16_t* xr, float acc) -> float {
                const uint2 xa = *reinterpret_cast<const uint2*>(xr + off + lane * 4);
                return fmaf(tf_ds_fp8_dot4_bf16(fw, xa, 0.0f), bs, acc);
            };
            a0 = row4(x0, a0);
            if (rr > 1) a1 = row4(x1, a1);
            if (rr > 2) a2 = row4(x2, a2);
            if (rr > 3) a3 = row4(x3, a3);
        };
        do_tail4(p1, ps1, ag0, ag1, ag2, ag3);
        do_tail4(p3, ps3, au0, au1, au2, au3);
    }

    __hip_bfloat16* mid = reinterpret_cast<__hip_bfloat16*>(a.mid);
    const float limit = a.swiglu_limit;
    const float ags[4] = {ag0, ag1, ag2, ag3};
    const float aus[4] = {au0, au1, au2, au3};
    for (int r = 0; r < rr; ++r) {
        float gv = tf_ds_fp8_wave_sum(ags[r]);
        float uv = tf_ds_fp8_wave_sum(aus[r]);
        if (lane == 0) {
            if (limit > 0.0f) {
                uv = uv < -limit ? -limit : (uv > limit ? limit : uv);
                gv = gv > limit ? limit : gv;
            }
            const float s = gv / (1.0f + expf(-gv));
            mid[int64_t(pos0 + static_cast<uint32_t>(r)) * inter + col] = __float2bfloat16(s * uv);
        }
    }
}

// Grid: ((d + 7) / 8, rows * top_k, 1), Block: 256 (8 waves, 1 col/wave).
extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_moe_down(tf_ds_fitq_moe_args a) {
    const uint32_t gidx = blockIdx.y;
    const uint32_t n_groups = reinterpret_cast<const uint32_t*>(a.counters)[0];
    if (gidx >= n_groups) return;

    const int lane = threadIdx.x & 31;
    const int col = static_cast<int>(blockIdx.x) * TF_DS_FP8_WAVES + (threadIdx.x >> 5);
    const int n = static_cast<int>(a.d);
    if (col >= n) return;

    const uint2 grp = reinterpret_cast<const uint2*>(a.groups)[gidx];
    const uint32_t le = grp.x & 0xFFFFu;
    const int rr = static_cast<int>(grp.x >> 16);
    const uint32_t pos0 = grp.y;
    if (rr <= 0) return;

    const int k = static_cast<int>(a.inter);
    const int ks = k >> 5;
    const uint64_t exp_w_off = static_cast<uint64_t>(le) * static_cast<uint64_t>(n) * static_cast<uint64_t>(k);
    const uint64_t exp_s_off = static_cast<uint64_t>(le) * static_cast<uint64_t>(n) * static_cast<uint64_t>(ks);
    const uint8_t* wc = reinterpret_cast<const uint8_t*>(a.down_streams) + exp_w_off + uint64_t(col) * k;
    const uint8_t* sc_row = reinterpret_cast<const uint8_t*>(a.down_s_row) + exp_s_off + uint64_t(col) * ks;
    const uint16_t* mid = reinterpret_cast<const uint16_t*>(a.mid) + int64_t(pos0) * k;

    const int ntiles = k >> 9;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int k512 = ntiles << 9;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (rr == 1) {
        for (int step = 0; step < ntiles; ++step) {
            int ti = t0 + step;
            if (ti >= ntiles) ti -= ntiles;
            const int t = ti << 9;
            const uint4 wv = *reinterpret_cast<const uint4*>(wc + t + lane * 16);
            const float bs = __uint_as_float(static_cast<uint32_t>(sc_row[(t >> 5) + (lane >> 1)]) << 23);
            const uint4* xp = reinterpret_cast<const uint4*>(mid + t + lane * 16);
            const uint4 xa = xp[0], xb = xp[1];
            float d = 0.0f, fw[4];
            tf_ds_fp8_decode4(wv.x, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), d);
            tf_ds_fp8_decode4(wv.y, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.z, xa.w), d);
            tf_ds_fp8_decode4(wv.z, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.x, xb.y), d);
            tf_ds_fp8_decode4(wv.w, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.z, xb.w), d);
            a0 = fmaf(d, bs, a0);
        }
    } else {
        for (int step = 0; step < ntiles; ++step) {
            int ti = t0 + step;
            if (ti >= ntiles) ti -= ntiles;
            const int t = ti << 9;
            const uint4 wv = *reinterpret_cast<const uint4*>(wc + t + lane * 16);
            const float bs = __uint_as_float(static_cast<uint32_t>(sc_row[(t >> 5) + (lane >> 1)]) << 23);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, fw[4];
            {
                const uint4 xa0 = *reinterpret_cast<const uint4*>(mid + int64_t(0) * k + t + lane * 16);
                const uint4 xa1 = (rr > 1) ? *reinterpret_cast<const uint4*>(mid + int64_t(1) * k + t + lane * 16) : make_uint4(0, 0, 0, 0);
                const uint4 xa2 = (rr > 2) ? *reinterpret_cast<const uint4*>(mid + int64_t(2) * k + t + lane * 16) : make_uint4(0, 0, 0, 0);
                const uint4 xa3 = (rr > 3) ? *reinterpret_cast<const uint4*>(mid + int64_t(3) * k + t + lane * 16) : make_uint4(0, 0, 0, 0);
                tf_ds_fp8_decode4(wv.x, fw);
                d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.x, xa0.y), d0);
                if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.x, xa1.y), d1);
                if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.x, xa2.y), d2);
                if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.x, xa3.y), d3);
                tf_ds_fp8_decode4(wv.y, fw);
                d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.z, xa0.w), d0);
                if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.z, xa1.w), d1);
                if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.z, xa2.w), d2);
                if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.z, xa3.w), d3);
            }
            {
                const uint4 xb0 = *reinterpret_cast<const uint4*>(mid + int64_t(0) * k + t + lane * 16 + 8);
                const uint4 xb1 = (rr > 1) ? *reinterpret_cast<const uint4*>(mid + int64_t(1) * k + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                const uint4 xb2 = (rr > 2) ? *reinterpret_cast<const uint4*>(mid + int64_t(2) * k + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                const uint4 xb3 = (rr > 3) ? *reinterpret_cast<const uint4*>(mid + int64_t(3) * k + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                tf_ds_fp8_decode4(wv.z, fw);
                d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.x, xb0.y), d0);
                if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.x, xb1.y), d1);
                if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.x, xb2.y), d2);
                if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.x, xb3.y), d3);
                tf_ds_fp8_decode4(wv.w, fw);
                d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.z, xb0.w), d0);
                if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.z, xb1.w), d1);
                if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.z, xb2.w), d2);
                if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.z, xb3.w), d3);
            }
            a0 = fmaf(d0, bs, a0);
            if (rr > 1) a1 = fmaf(d1, bs, a1);
            if (rr > 2) a2 = fmaf(d2, bs, a2);
            if (rr > 3) a3 = fmaf(d3, bs, a3);
        }
    }

    int rem = k - k512;
    int off = k512;
    if (rem >= 256) {
        const uint2 wv = *reinterpret_cast<const uint2*>(wc + off + lane * 8);
        const float bs = __uint_as_float(static_cast<uint32_t>(sc_row[(off >> 5) + (lane >> 2)]) << 23);
        float fw0[4], fw1[4];
        tf_ds_fp8_decode4(wv.x, fw0);
        tf_ds_fp8_decode4(wv.y, fw1);
        auto do_row = [&](int r, float acc) -> float {
            const uint4 xa = *reinterpret_cast<const uint4*>(mid + int64_t(r) * k + off + lane * 8);
            float d = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
            d = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), d);
            return fmaf(d, bs, acc);
        };
        a0 = do_row(0, a0);
        if (rr > 1) a1 = do_row(1, a1);
        if (rr > 2) a2 = do_row(2, a2);
        if (rr > 3) a3 = do_row(3, a3);
        off += 256;
        rem -= 256;
    }
    if (rem >= 128) {
        const uint32_t wv = *reinterpret_cast<const uint32_t*>(wc + off + lane * 4);
        const float bs = __uint_as_float(static_cast<uint32_t>(sc_row[(off >> 5) + (lane >> 3)]) << 23);
        float fw[4];
        tf_ds_fp8_decode4(wv, fw);
        auto do_row = [&](int r, float acc) -> float {
            const uint2 xa = *reinterpret_cast<const uint2*>(mid + int64_t(r) * k + off + lane * 4);
            return fmaf(tf_ds_fp8_dot4_bf16(fw, xa, 0.0f), bs, acc);
        };
        a0 = do_row(0, a0);
        if (rr > 1) a1 = do_row(1, a1);
        if (rr > 2) a2 = do_row(2, a2);
        if (rr > 3) a3 = do_row(3, a3);
    }

    float* down_out = reinterpret_cast<float*>(a.down_out);
    const float as[4] = {a0, a1, a2, a3};
    for (int r = 0; r < rr; ++r) {
        const float v = tf_ds_fp8_wave_sum(as[r]);
        if (lane == 0) {
            down_out[int64_t(pos0 + static_cast<uint32_t>(r)) * n + col] = v;
        }
    }
}

/* Block-32 symmetric INT4 (Q4_0: unsigned nibble [0..15] - 8, FP16 scale) grouped MoE kernels for DSpark.
 * Cuts DSpark routed experts by ~1.83x in memory (6.53 -> 3.56 GiB/rank, staying safely below the 104 GiB
 * weight / 108 GiB GTT ceiling on 128 GB Strix Halo) and nearly 2x in draft MoE bandwidth, with zero loss
 * to target model output (DSpark proposals are verified exactly by the target model).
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

// Grid: ((inter + 7) / 8, rows * top_k, 1), Block: 256 (8 waves, 1 col/wave).
extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_moe_q4_gateup(tf_ds_fitq_moe_args a) {
    const uint32_t gidx = blockIdx.y;
    const uint32_t n_groups = reinterpret_cast<const uint32_t*>(a.counters)[0];
    if (gidx >= n_groups) return;

    const int lane = threadIdx.x & 31;
    const int col = static_cast<int>(blockIdx.x) * TF_DS_FP8_WAVES + (threadIdx.x >> 5);
    const int inter = static_cast<int>(a.inter);
    if (col >= inter) return;

    const uint2 grp = reinterpret_cast<const uint2*>(a.groups)[gidx];
    const uint32_t le = grp.x & 0xFFFFu;
    const int rr = static_cast<int>(grp.x >> 16);
    const uint32_t pos0 = grp.y;
    if (rr <= 0) return;

    const int32_t* rows_token = reinterpret_cast<const int32_t*>(a.rows_token);
    const uint16_t* x_base = reinterpret_cast<const uint16_t*>(a.x);
    const uint16_t* x0 = x_base + int64_t(rows_token[pos0 + 0]) * a.ldx;
    const uint16_t* x1 = (rr > 1) ? (x_base + int64_t(rows_token[pos0 + 1]) * a.ldx) : x0;
    const uint16_t* x2 = (rr > 2) ? (x_base + int64_t(rows_token[pos0 + 2]) * a.ldx) : x0;
    const uint16_t* x3 = (rr > 3) ? (x_base + int64_t(rows_token[pos0 + 3]) * a.ldx) : x0;

    const int k = static_cast<int>(a.d);
    const int kh = k >> 1;
    const int ks = k >> 5;
    const uint64_t exp_w_off = static_cast<uint64_t>(le) * (2ULL * static_cast<uint64_t>(inter)) * static_cast<uint64_t>(kh);
    const uint64_t exp_s_off = static_cast<uint64_t>(le) * (2ULL * static_cast<uint64_t>(inter)) * static_cast<uint64_t>(ks);
    const uint8_t* p1 = reinterpret_cast<const uint8_t*>(a.gu_streams) + exp_w_off + uint64_t(col) * kh;
    const __half* ps1 = reinterpret_cast<const __half*>(a.gu_s_row) + exp_s_off + uint64_t(col) * ks;
    const uint8_t* p3 = reinterpret_cast<const uint8_t*>(a.gu_streams) + exp_w_off + uint64_t(inter + col) * kh;
    const __half* ps3 = reinterpret_cast<const __half*>(a.gu_s_row) + exp_s_off + uint64_t(inter + col) * ks;

    const int ntiles = k >> 9;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int shift = (ntiles > 5) ? 5 : (ntiles >> 1);
    const int k512 = ntiles << 9;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    if (rr == 1) {
        for (int step = 0; step < ntiles; ++step) {
            int ti1 = t0 + step;
            if (ti1 >= ntiles) ti1 -= ntiles;
            int ti3 = ti1 + shift;
            if (ti3 >= ntiles) ti3 -= ntiles;
            const int t1 = ti1 << 9;
            const int t3 = ti3 << 9;
            const uint2 v1 = *reinterpret_cast<const uint2*>(p1 + (t1 >> 1) + lane * 8);
            const float bs1 = __half2float(ps1[(t1 >> 5) + (lane >> 1)]);
            const uint2 v3 = *reinterpret_cast<const uint2*>(p3 + (t3 >> 1) + lane * 8);
            const float bs3 = __half2float(ps3[(t3 >> 5) + (lane >> 1)]);
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0 + t1 + lane * 16);
                const uint4 xa = xp[0], xb = xp[1];
                float d = 0.0f, fw[4];
                tf_ds_q4_decode4(v1.x, fw);       d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), d);
                tf_ds_q4_decode4(v1.x >> 16, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.z, xa.w), d);
                tf_ds_q4_decode4(v1.y, fw);       d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.x, xb.y), d);
                tf_ds_q4_decode4(v1.y >> 16, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.z, xb.w), d);
                ag0 = fmaf(d, bs1, ag0);
            }
            {
                const uint4* xp = reinterpret_cast<const uint4*>(x0 + t3 + lane * 16);
                const uint4 xa = xp[0], xb = xp[1];
                float d = 0.0f, fw[4];
                tf_ds_q4_decode4(v3.x, fw);       d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), d);
                tf_ds_q4_decode4(v3.x >> 16, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.z, xa.w), d);
                tf_ds_q4_decode4(v3.y, fw);       d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.x, xb.y), d);
                tf_ds_q4_decode4(v3.y >> 16, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.z, xb.w), d);
                au0 = fmaf(d, bs3, au0);
            }
        }
    } else {
        for (int step = 0; step < ntiles; ++step) {
            int ti1 = t0 + step;
            if (ti1 >= ntiles) ti1 -= ntiles;
            int ti3 = ti1 + shift;
            if (ti3 >= ntiles) ti3 -= ntiles;
            const int t1 = ti1 << 9;
            const int t3 = ti3 << 9;
            const uint2 v1 = *reinterpret_cast<const uint2*>(p1 + (t1 >> 1) + lane * 8);
            const float bs1 = __half2float(ps1[(t1 >> 5) + (lane >> 1)]);
            const uint2 v3 = *reinterpret_cast<const uint2*>(p3 + (t3 >> 1) + lane * 8);
            const float bs3 = __half2float(ps3[(t3 >> 5) + (lane >> 1)]);
            auto accum_16 = [&](uint2 v, float bs, int t, float& a0, float& a1, float& a2, float& a3) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, fw[4];
                {
                    const uint4 xa0 = *reinterpret_cast<const uint4*>(x0 + t + lane * 16);
                    const uint4 xa1 = (rr > 1) ? *reinterpret_cast<const uint4*>(x1 + t + lane * 16) : make_uint4(0, 0, 0, 0);
                    const uint4 xa2 = (rr > 2) ? *reinterpret_cast<const uint4*>(x2 + t + lane * 16) : make_uint4(0, 0, 0, 0);
                    const uint4 xa3 = (rr > 3) ? *reinterpret_cast<const uint4*>(x3 + t + lane * 16) : make_uint4(0, 0, 0, 0);
                    tf_ds_q4_decode4(v.x, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.x, xa0.y), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.x, xa1.y), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.x, xa2.y), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.x, xa3.y), d3);
                    tf_ds_q4_decode4(v.x >> 16, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.z, xa0.w), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.z, xa1.w), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.z, xa2.w), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.z, xa3.w), d3);
                }
                {
                    const uint4 xb0 = *reinterpret_cast<const uint4*>(x0 + t + lane * 16 + 8);
                    const uint4 xb1 = (rr > 1) ? *reinterpret_cast<const uint4*>(x1 + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                    const uint4 xb2 = (rr > 2) ? *reinterpret_cast<const uint4*>(x2 + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                    const uint4 xb3 = (rr > 3) ? *reinterpret_cast<const uint4*>(x3 + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                    tf_ds_q4_decode4(v.y, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.x, xb0.y), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.x, xb1.y), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.x, xb2.y), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.x, xb3.y), d3);
                    tf_ds_q4_decode4(v.y >> 16, fw);
                    d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.z, xb0.w), d0);
                    if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.z, xb1.w), d1);
                    if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.z, xb2.w), d2);
                    if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.z, xb3.w), d3);
                }
                a0 = fmaf(d0, bs, a0);
                if (rr > 1) a1 = fmaf(d1, bs, a1);
                if (rr > 2) a2 = fmaf(d2, bs, a2);
                if (rr > 3) a3 = fmaf(d3, bs, a3);
            };
            accum_16(v1, bs1, t1, ag0, ag1, ag2, ag3);
            accum_16(v3, bs3, t3, au0, au1, au2, au3);
        }
    }

    int rem = k - k512;
    int off = k512;
    if (rem >= 256) {
        const int sb = (off >> 5) + (lane >> 2);
        auto do_tail8 = [&](const uint8_t* pw, const __half* ps, float& a0, float& a1, float& a2, float& a3) {
            const uint32_t v = *reinterpret_cast<const uint32_t*>(pw + (off >> 1) + lane * 4);
            const float bs = __half2float(ps[sb]);
            float fw0[4], fw1[4];
            tf_ds_q4_decode4(v, fw0);
            tf_ds_q4_decode4(v >> 16, fw1);
            auto row8 = [&](const uint16_t* xr, float acc) -> float {
                const uint4 xa = *reinterpret_cast<const uint4*>(xr + off + lane * 8);
                float d = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
                d = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), d);
                return fmaf(d, bs, acc);
            };
            a0 = row8(x0, a0);
            if (rr > 1) a1 = row8(x1, a1);
            if (rr > 2) a2 = row8(x2, a2);
            if (rr > 3) a3 = row8(x3, a3);
        };
        do_tail8(p1, ps1, ag0, ag1, ag2, ag3);
        do_tail8(p3, ps3, au0, au1, au2, au3);
        off += 256;
        rem -= 256;
    }
    if (rem >= 128) {
        const int sb = (off >> 5) + (lane >> 3);
        auto do_tail4 = [&](const uint8_t* pw, const __half* ps, float& a0, float& a1, float& a2, float& a3) {
            const uint16_t v = *reinterpret_cast<const uint16_t*>(pw + (off >> 1) + lane * 2);
            const float bs = __half2float(ps[sb]);
            float fw[4];
            tf_ds_q4_decode4(v, fw);
            auto row4 = [&](const uint16_t* xr, float acc) -> float {
                const uint2 xa = *reinterpret_cast<const uint2*>(xr + off + lane * 4);
                return fmaf(tf_ds_fp8_dot4_bf16(fw, xa, 0.0f), bs, acc);
            };
            a0 = row4(x0, a0);
            if (rr > 1) a1 = row4(x1, a1);
            if (rr > 2) a2 = row4(x2, a2);
            if (rr > 3) a3 = row4(x3, a3);
        };
        do_tail4(p1, ps1, ag0, ag1, ag2, ag3);
        do_tail4(p3, ps3, au0, au1, au2, au3);
    }

    __hip_bfloat16* mid = reinterpret_cast<__hip_bfloat16*>(a.mid);
    const float limit = a.swiglu_limit;
    const float ags[4] = {ag0, ag1, ag2, ag3};
    const float aus[4] = {au0, au1, au2, au3};
    for (int r = 0; r < rr; ++r) {
        float gv = tf_ds_fp8_wave_sum(ags[r]);
        float uv = tf_ds_fp8_wave_sum(aus[r]);
        if (lane == 0) {
            if (limit > 0.0f) {
                uv = uv < -limit ? -limit : (uv > limit ? limit : uv);
                gv = gv > limit ? limit : gv;
            }
            const float s = gv / (1.0f + expf(-gv));
            mid[int64_t(pos0 + static_cast<uint32_t>(r)) * inter + col] = __float2bfloat16(s * uv);
        }
    }
}

// Grid: ((d + 7) / 8, rows * top_k, 1), Block: 256 (8 waves, 1 col/wave).
extern "C" __global__ void __launch_bounds__(256) tf_ds_fp8_moe_q4_down(tf_ds_fitq_moe_args a) {
    const uint32_t gidx = blockIdx.y;
    const uint32_t n_groups = reinterpret_cast<const uint32_t*>(a.counters)[0];
    if (gidx >= n_groups) return;

    const int lane = threadIdx.x & 31;
    const int col = static_cast<int>(blockIdx.x) * TF_DS_FP8_WAVES + (threadIdx.x >> 5);
    const int n = static_cast<int>(a.d);
    if (col >= n) return;

    const uint2 grp = reinterpret_cast<const uint2*>(a.groups)[gidx];
    const uint32_t le = grp.x & 0xFFFFu;
    const int rr = static_cast<int>(grp.x >> 16);
    const uint32_t pos0 = grp.y;
    if (rr <= 0) return;

    const int k = static_cast<int>(a.inter);
    const int kh = k >> 1;
    const int ks = k >> 5;
    const uint64_t exp_w_off = static_cast<uint64_t>(le) * static_cast<uint64_t>(n) * static_cast<uint64_t>(kh);
    const uint64_t exp_s_off = static_cast<uint64_t>(le) * static_cast<uint64_t>(n) * static_cast<uint64_t>(ks);
    const uint8_t* wc = reinterpret_cast<const uint8_t*>(a.down_streams) + exp_w_off + uint64_t(col) * kh;
    const __half* sc_row = reinterpret_cast<const __half*>(a.down_s_row) + exp_s_off + uint64_t(col) * ks;
    const uint16_t* mid = reinterpret_cast<const uint16_t*>(a.mid) + int64_t(pos0) * k;

    const int ntiles = k >> 9;
    const int t0 = (ntiles > 0) ? ((col * 3) % ntiles) : 0;
    const int k512 = ntiles << 9;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (rr == 1) {
        for (int step = 0; step < ntiles; ++step) {
            int ti = t0 + step;
            if (ti >= ntiles) ti -= ntiles;
            const int t = ti << 9;
            const uint2 wv = *reinterpret_cast<const uint2*>(wc + (t >> 1) + lane * 8);
            const float bs = __half2float(sc_row[(t >> 5) + (lane >> 1)]);
            const uint4* xp = reinterpret_cast<const uint4*>(mid + t + lane * 16);
            const uint4 xa = xp[0], xb = xp[1];
            float d = 0.0f, fw[4];
            tf_ds_q4_decode4(wv.x, fw);       d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.x, xa.y), d);
            tf_ds_q4_decode4(wv.x >> 16, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa.z, xa.w), d);
            tf_ds_q4_decode4(wv.y, fw);       d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.x, xb.y), d);
            tf_ds_q4_decode4(wv.y >> 16, fw); d = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb.z, xb.w), d);
            a0 = fmaf(d, bs, a0);
        }
    } else {
        for (int step = 0; step < ntiles; ++step) {
            int ti = t0 + step;
            if (ti >= ntiles) ti -= ntiles;
            const int t = ti << 9;
            const uint2 wv = *reinterpret_cast<const uint2*>(wc + (t >> 1) + lane * 8);
            const float bs = __half2float(sc_row[(t >> 5) + (lane >> 1)]);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, fw[4];
            {
                const uint4 xa0 = *reinterpret_cast<const uint4*>(mid + int64_t(0) * k + t + lane * 16);
                const uint4 xa1 = (rr > 1) ? *reinterpret_cast<const uint4*>(mid + int64_t(1) * k + t + lane * 16) : make_uint4(0, 0, 0, 0);
                const uint4 xa2 = (rr > 2) ? *reinterpret_cast<const uint4*>(mid + int64_t(2) * k + t + lane * 16) : make_uint4(0, 0, 0, 0);
                const uint4 xa3 = (rr > 3) ? *reinterpret_cast<const uint4*>(mid + int64_t(3) * k + t + lane * 16) : make_uint4(0, 0, 0, 0);
                tf_ds_q4_decode4(wv.x, fw);
                d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.x, xa0.y), d0);
                if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.x, xa1.y), d1);
                if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.x, xa2.y), d2);
                if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.x, xa3.y), d3);
                tf_ds_q4_decode4(wv.x >> 16, fw);
                d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa0.z, xa0.w), d0);
                if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa1.z, xa1.w), d1);
                if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa2.z, xa2.w), d2);
                if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xa3.z, xa3.w), d3);
            }
            {
                const uint4 xb0 = *reinterpret_cast<const uint4*>(mid + int64_t(0) * k + t + lane * 16 + 8);
                const uint4 xb1 = (rr > 1) ? *reinterpret_cast<const uint4*>(mid + int64_t(1) * k + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                const uint4 xb2 = (rr > 2) ? *reinterpret_cast<const uint4*>(mid + int64_t(2) * k + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                const uint4 xb3 = (rr > 3) ? *reinterpret_cast<const uint4*>(mid + int64_t(3) * k + t + lane * 16 + 8) : make_uint4(0, 0, 0, 0);
                tf_ds_q4_decode4(wv.y, fw);
                d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.x, xb0.y), d0);
                if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.x, xb1.y), d1);
                if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.x, xb2.y), d2);
                if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.x, xb3.y), d3);
                tf_ds_q4_decode4(wv.y >> 16, fw);
                d0 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb0.z, xb0.w), d0);
                if (rr > 1) d1 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb1.z, xb1.w), d1);
                if (rr > 2) d2 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb2.z, xb2.w), d2);
                if (rr > 3) d3 = tf_ds_fp8_dot4_bf16(fw, make_uint2(xb3.z, xb3.w), d3);
            }
            a0 = fmaf(d0, bs, a0);
            if (rr > 1) a1 = fmaf(d1, bs, a1);
            if (rr > 2) a2 = fmaf(d2, bs, a2);
            if (rr > 3) a3 = fmaf(d3, bs, a3);
        }
    }

    int rem = k - k512;
    int off = k512;
    if (rem >= 256) {
        const uint32_t wv = *reinterpret_cast<const uint32_t*>(wc + (off >> 1) + lane * 4);
        const float bs = __half2float(sc_row[(off >> 5) + (lane >> 2)]);
        float fw0[4], fw1[4];
        tf_ds_q4_decode4(wv, fw0);
        tf_ds_q4_decode4(wv >> 16, fw1);
        auto do_row = [&](int r, float acc) -> float {
            const uint4 xa = *reinterpret_cast<const uint4*>(mid + int64_t(r) * k + off + lane * 8);
            float d = tf_ds_fp8_dot4_bf16(fw0, make_uint2(xa.x, xa.y), 0.0f);
            d = tf_ds_fp8_dot4_bf16(fw1, make_uint2(xa.z, xa.w), d);
            return fmaf(d, bs, acc);
        };
        a0 = do_row(0, a0);
        if (rr > 1) a1 = do_row(1, a1);
        if (rr > 2) a2 = do_row(2, a2);
        if (rr > 3) a3 = do_row(3, a3);
        off += 256;
        rem -= 256;
    }
    if (rem >= 128) {
        const uint16_t wv = *reinterpret_cast<const uint16_t*>(wc + (off >> 1) + lane * 2);
        const float bs = __half2float(sc_row[(off >> 5) + (lane >> 3)]);
        float fw[4];
        tf_ds_q4_decode4(wv, fw);
        auto do_row = [&](int r, float acc) -> float {
            const uint2 xa = *reinterpret_cast<const uint2*>(mid + int64_t(r) * k + off + lane * 4);
            return fmaf(tf_ds_fp8_dot4_bf16(fw, xa, 0.0f), bs, acc);
        };
        a0 = do_row(0, a0);
        if (rr > 1) a1 = do_row(1, a1);
        if (rr > 2) a2 = do_row(2, a2);
        if (rr > 3) a3 = do_row(3, a3);
    }

    float* down_out = reinterpret_cast<float*>(a.down_out);
    const float as[4] = {a0, a1, a2, a3};
    for (int r = 0; r < rr; ++r) {
        const float v = tf_ds_fp8_wave_sum(as[r]);
        if (lane == 0) {
            down_out[int64_t(pos0 + static_cast<uint32_t>(r)) * n + col] = v;
        }
    }
}
