/* Native gfx1151 FITQ t4 (wq_b, wo_a, wo_b) and plain8 (head.weight) linear kernels for dsv41.
 * All kernels are wave32, zero register spills, 100% row-invariant for decode (Pass=4).
 *
 * Kernels:
 *   1. tf_ds_fitq_rot_q_128_bf16  : rot_in=128 BF16 -> A8 (wo_b: K=4096)
 *   2. tf_ds_fitq_rot_q_256_bf16  : rot_in=256 BF16 -> A8 (wq_b: K=1280)
 *   3. tf_ds_fitq_rot_q_1024_bf16 : rot_in=1024 BF16 -> A8, multi-group (wo_a: groups=4, K=4096)
 *   4. tf_ds_fitq_rot_f32_1024_bf16: rot_in=1024 BF16 -> exact FP32 (head: K=5120, zero A8 error)
 *   5. tf_ds_fitq_lin_dec_t4      : decode t4 GEMV (128 rows/blk, KSplit=4, K-staggered, BF16 or FP32 out)
 *   6. tf_ds_fitq_woa_dec_t4      : fused 4-group decode t4 GEMV -> BF16 (wo_a)
 *   7. tf_ds_fitq_lin_pre_t4      : prefill t4 INT8-WMMA GEMM (BM=64, BN=128, BK=128, 256 threads)
 *   8. tf_ds_fitq_head_plain8     : plain8 signed int8 x FP32 x_rot -> FP32 logits (WCols=2, K-staggered)
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"
#include "fitq_common.cuh"

__device__ __constant__ uint32_t kFqlK0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ __constant__ uint32_t kFqlK1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

/* Branchless t4 (Code=4) 16x16 tile decoder (32 u32 words/tile, 16 lanes = 1 half-wave).
 * Output q_out[0..3]: 4 packed u32s = 16 values in [0..57] (already positive signed int8, xor80=false). */
static __device__ __forceinline__ uint32_t FqlCoarseQ3(uint32_t x, int phase) {
    const uint32_t a = x * kFqlK0[phase];
    const uint32_t b = x * kFqlK1[phase];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ void FqlDecodeTileT4(
    uint32_t w0, uint32_t w1, int r, int half_base, uint32_t q_out[4]) {
    const uint32_t wm1 = __shfl(w0, half_base | ((r + 15) & 15), 32);
    const uint32_t xs[4] = {
        (wm1 << 8) | (w0 >> 24),
        (wm1 << 16) | (w0 >> 16),
        (wm1 << 24) | (w0 >> 8),
        w0};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t cv = FqlCoarseQ3(xs[s], s);
        const uint32_t fv = (w1 >> (2 * s)) & 0x03030303u;
        q_out[s] = cv + (fv << 2);
    }
}

static __device__ __forceinline__ uint32_t FqlBf16Rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

static __device__ __forceinline__ float FqlRoundBf16(float f) {
    return __uint_as_float(FqlBf16Rne(f) << 16);
}

/* Shared rot_in=256 quantize + sum reduction epilogue (used by rot_q_256 and rmsnorm_rot_q_256). */
static __device__ __forceinline__ void FqlRot256QuantTail(
    const float r_lo[2][4], const float r_hi[2][4], float local_max,
    float s_max[8], int32_t s_sum[8],
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    uint32_t row, int32_t k, uint32_t n_blocks, int wave, int lane) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_max[wave] = local_max;
    __syncthreads();
    if (wave == 0) {
        float wm = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_max[0] = fmaxf(wm, 1e-8f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(row) * k);
    int32_t local_sum = 0;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t b = static_cast<uint32_t>(it * 8 + wave);
        if (b < n_blocks) {
            uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q0 = max(-127, min(127, __float2int_rn(r_lo[it][i] * inv_s)));
                const int q1 = max(-127, min(127, __float2int_rn(r_hi[it][i] * inv_s)));
                local_sum += q0 + q1;
                p0 |= static_cast<uint32_t>(static_cast<uint8_t>(q0)) << (8 * i);
                p1 |= static_cast<uint32_t>(static_cast<uint8_t>(q1)) << (8 * i);
            }
            dst_u32[b * 64u + static_cast<uint32_t>(lane)] = p0;
            dst_u32[b * 64u + 32u + static_cast<uint32_t>(lane)] = p1;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor(local_sum, off, 32);
    if (lane == 0) s_sum[wave] = local_sum;
    __syncthreads();
    if (wave == 0) {
        int32_t ws = (lane < 8) ? s_sum[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            act_scale[row] = amax / 127.0f;
            act_sum[row] = ws;
        }
    }
}

/* Shared rot_in=1024 8-point WHT + A8 quantize epilogue (used by rot_q_1024 and attn_merge_rope_rot1024). */
template <class I8P, class FP, class I32P>
static __device__ __forceinline__ void FqlRot1024Epilogue(
    const float s_x[4096], float s_max[16], int32_t s_sum[16],
    I8P act_i8, FP act_scale, I32P act_sum,
    uint32_t row, uint32_t g, uint32_t rows, int wave, int lane, int blk4, int ltid) {
    const uint32_t b1024 = static_cast<uint32_t>(blk4) * 1024u;
    const uint32_t base = b1024 + static_cast<uint32_t>(ltid);
    const float p0 = s_x[base + 0u],   p1 = s_x[base + 128u];
    const float p2 = s_x[base + 256u], p3 = s_x[base + 384u];
    const float p4 = s_x[base + 512u], p5 = s_x[base + 640u];
    const float p6 = s_x[base + 768u], p7 = s_x[base + 896u];
    const float a0 = p0 + p1, a1 = p0 - p1, a2 = p2 + p3, a3 = p2 - p3;
    const float a4 = p4 + p5, a5 = p4 - p5, a6 = p6 + p7, a7 = p6 - p7;
    const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;

    constexpr float kInvSqrt1024 = 0.03125f;
    float o[8];
    o[0] = (b0 + b4) * kInvSqrt1024; o[4] = (b0 - b4) * kInvSqrt1024;
    o[1] = (b1 + b5) * kInvSqrt1024; o[5] = (b1 - b5) * kInvSqrt1024;
    o[2] = (b2 + b6) * kInvSqrt1024; o[6] = (b2 - b6) * kInvSqrt1024;
    o[3] = (b3 + b7) * kInvSqrt1024; o[7] = (b3 - b7) * kInvSqrt1024;

    float local_max = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(o[k]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_max[wave] = local_max;
    __syncthreads();
    if (wave == 0) {
        float wm = (lane < 16) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_max[0] = fmaxf(wm, 1e-8f);
    }
    __syncthreads();

    const uint32_t slot = g * rows + row;
    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    I8P dst = act_i8 + static_cast<uint64_t>(slot) * 4096ULL + base;
    int32_t local_sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q = max(-127, min(127, __float2int_rn(o[k] * inv_s)));
        dst[static_cast<uint32_t>(k) * 128u] = static_cast<int8_t>(q);
        local_sum += q;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor(local_sum, off, 32);
    if (lane == 0) s_sum[wave] = local_sum;
    __syncthreads();
    if (wave == 0) {
        int32_t ws = (lane < 16) ? s_sum[lane] : 0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            act_scale[slot] = amax / 127.0f;
            act_sum[slot] = ws;
        }
    }
}

/* ============================================================================
 * 1. Input Rotation + A8 Quantization: rot_in=128 (wo_b: K=4096 -> 32 blocks of 128)
 * Grid: (rows, 1, 1), Block: 256 (8 waves, 4 blocks/wave, zero WHT LDS).
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_rot_q_128_bf16(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t k, int64_t ldx) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t n_blocks = static_cast<uint32_t>(k) >> 7;
    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx;

    __shared__ float s_max[8];
    __shared__ int32_t s_sum[8];

    constexpr float kInvSqrt128 = 0.08838834764831844f;
    float r_v[4][4];
    float local_max = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const uint32_t b = static_cast<uint32_t>(it * 8 + wave);
        if (b < n_blocks) {
            const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
            float v[4];
            tf_ds_load_bf16x4(x_row + col0, v);
            const uint32_t sw = sign_in[col0 >> 5];
            const uint32_t sb = col0 & 31u;
            v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
            v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
            v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
            v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
            tf_ds_wht128(v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float r = v[i] * kInvSqrt128;
                r_v[it][i] = r;
                local_max = fmaxf(local_max, fabsf(r));
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_max[wave] = local_max;
    __syncthreads();
    if (wave == 0) {
        float wm = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_max[0] = fmaxf(wm, 1e-8f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(act_i8 + static_cast<uint64_t>(row) * k);
    int32_t local_sum = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const uint32_t b = static_cast<uint32_t>(it * 8 + wave);
        if (b < n_blocks) {
            uint32_t packed = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = max(-127, min(127, __float2int_rn(r_v[it][i] * inv_s)));
                local_sum += q;
                packed |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (8 * i);
            }
            dst_u32[b * 32u + static_cast<uint32_t>(lane)] = packed;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor(local_sum, off, 32);
    if (lane == 0) s_sum[wave] = local_sum;
    __syncthreads();
    if (wave == 0) {
        int32_t ws = (lane < 8) ? s_sum[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            act_scale[row] = amax / 127.0f;
            act_sum[row] = ws;
        }
    }
}

/* ============================================================================
 * 2. Input Rotation + A8 Quantization: rot_in=256 (wq_b: K=1280 -> 5 blocks of 256)
 * Grid: (rows, 1, 1), Block: 256 (8 waves, up to 16 blocks = K<=4096, zero WHT LDS).
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_rot_q_256_bf16(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t k, int64_t ldx) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t n_blocks = static_cast<uint32_t>(k) >> 8;
    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx;

    __shared__ float s_max[8];
    __shared__ int32_t s_sum[8];

    constexpr float kInvSqrt256 = 0.0625f;
    float r_lo[2][4], r_hi[2][4];
    float local_max = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t b = static_cast<uint32_t>(it * 8 + wave);
        if (b < n_blocks) {
            const uint32_t col_lo = b * 256u + static_cast<uint32_t>(lane) * 4u;
            const uint32_t col_hi = col_lo + 128u;
            float a[4], bv[4];
            tf_ds_load_bf16x4(x_row + col_lo, a);
            tf_ds_load_bf16x4(x_row + col_hi, bv);
            const uint32_t sw0 = sign_in[col_lo >> 5], sb0 = col_lo & 31u;
            const uint32_t sw1 = sign_in[col_hi >> 5], sb1 = col_hi & 31u;
            a[0] = ((sw0 >> (sb0 + 0u)) & 1u) ? -a[0] : a[0];
            a[1] = ((sw0 >> (sb0 + 1u)) & 1u) ? -a[1] : a[1];
            a[2] = ((sw0 >> (sb0 + 2u)) & 1u) ? -a[2] : a[2];
            a[3] = ((sw0 >> (sb0 + 3u)) & 1u) ? -a[3] : a[3];
            bv[0] = ((sw1 >> (sb1 + 0u)) & 1u) ? -bv[0] : bv[0];
            bv[1] = ((sw1 >> (sb1 + 1u)) & 1u) ? -bv[1] : bv[1];
            bv[2] = ((sw1 >> (sb1 + 2u)) & 1u) ? -bv[2] : bv[2];
            bv[3] = ((sw1 >> (sb1 + 3u)) & 1u) ? -bv[3] : bv[3];
            tf_ds_wht128(a);
            tf_ds_wht128(bv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float o0 = (a[i] + bv[i]) * kInvSqrt256;
                const float o1 = (a[i] - bv[i]) * kInvSqrt256;
                r_lo[it][i] = o0;
                r_hi[it][i] = o1;
                local_max = fmaxf(local_max, fmaxf(fabsf(o0), fabsf(o1)));
            }
        }
    }
    FqlRot256QuantTail(r_lo, r_hi, local_max, s_max, s_sum, act_i8, act_scale, act_sum, row, k, n_blocks, wave, lane);
}

/* ============================================================================
 * 2b. Phase 8B: Fused RMSNorm + rot_in=256 A8 Quantization (q_norm -> wq_b)
 * Writes exact BF16 RMSNorm output to out_norm (for idx_wq_b) AND rotated A8 to
 * (act_i8, act_scale, act_sum) in one pass, eliminating 40 Triton _rmsnorm launches/rnd.
 * Grid: (rows, 1, 1), Block: 256 (8 waves, K <= 4096, K % 256 == 0).
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_rmsnorm_rot_q_256_bf16(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w_norm,
    uint16_t* __restrict__ out_norm, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t k, int64_t ldx, int64_t ldo, float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t n_blocks = static_cast<uint32_t>(k) >> 8;
    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx;
    uint16_t* o_row = out_norm + static_cast<uint64_t>(row) * ldo;

    __shared__ float s_red[8];
    __shared__ int32_t s_sum[8];

    float a[2][4], bv[2][4];
    float local_sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t b = static_cast<uint32_t>(it * 8 + wave);
        if (b < n_blocks) {
            const uint32_t col_lo = b * 256u + static_cast<uint32_t>(lane) * 4u;
            const uint32_t col_hi = col_lo + 128u;
            tf_ds_load_bf16x4(x_row + col_lo, a[it]);
            tf_ds_load_bf16x4(x_row + col_hi, bv[it]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                local_sq = fmaf(a[it][i], a[it][i], local_sq);
                local_sq = fmaf(bv[it][i], bv[it][i], local_sq);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor(local_sq, off, 32);
    if (lane == 0) s_red[wave] = local_sq;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0) s_red[0] = 1.0f / sqrtf(t / static_cast<float>(k) + eps);
    }
    __syncthreads();

    const float rinv = s_red[0];
    constexpr float kInvSqrt256 = 0.0625f;
    float r_lo[2][4], r_hi[2][4];
    float local_max = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t b = static_cast<uint32_t>(it * 8 + wave);
        if (b < n_blocks) {
            const uint32_t col_lo = b * 256u + static_cast<uint32_t>(lane) * 4u;
            const uint32_t col_hi = col_lo + 128u;
            float wlo[4], whi[4];
            tf_ds_load_bf16x4(w_norm + col_lo, wlo);
            tf_ds_load_bf16x4(w_norm + col_hi, whi);
            uint32_t plo0 = 0u, plo1 = 0u, phi0 = 0u, phi1 = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t qlo = FqlBf16Rne(wlo[i] * (a[it][i] * rinv));
                const uint32_t qhi = FqlBf16Rne(whi[i] * (bv[it][i] * rinv));
                a[it][i] = __uint_as_float(qlo << 16);
                bv[it][i] = __uint_as_float(qhi << 16);
                if (i == 0) { plo0 = qlo; phi0 = qhi; }
                else if (i == 1) { plo0 |= qlo << 16; phi0 |= qhi << 16; }
                else if (i == 2) { plo1 = qlo; phi1 = qhi; }
                else { plo1 |= qlo << 16; phi1 |= qhi << 16; }
            }
            reinterpret_cast<uint2*>(o_row + col_lo)[0] = make_uint2(plo0, plo1);
            reinterpret_cast<uint2*>(o_row + col_hi)[0] = make_uint2(phi0, phi1);

            const uint32_t sw0 = sign_in[col_lo >> 5], sb0 = col_lo & 31u;
            const uint32_t sw1 = sign_in[col_hi >> 5], sb1 = col_hi & 31u;
            a[it][0] = ((sw0 >> (sb0 + 0u)) & 1u) ? -a[it][0] : a[it][0];
            a[it][1] = ((sw0 >> (sb0 + 1u)) & 1u) ? -a[it][1] : a[it][1];
            a[it][2] = ((sw0 >> (sb0 + 2u)) & 1u) ? -a[it][2] : a[it][2];
            a[it][3] = ((sw0 >> (sb0 + 3u)) & 1u) ? -a[it][3] : a[it][3];
            bv[it][0] = ((sw1 >> (sb1 + 0u)) & 1u) ? -bv[it][0] : bv[it][0];
            bv[it][1] = ((sw1 >> (sb1 + 1u)) & 1u) ? -bv[it][1] : bv[it][1];
            bv[it][2] = ((sw1 >> (sb1 + 2u)) & 1u) ? -bv[it][2] : bv[it][2];
            bv[it][3] = ((sw1 >> (sb1 + 3u)) & 1u) ? -bv[it][3] : bv[it][3];
            tf_ds_wht128(a[it]);
            tf_ds_wht128(bv[it]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float o0 = (a[it][i] + bv[it][i]) * kInvSqrt256;
                const float o1 = (a[it][i] - bv[it][i]) * kInvSqrt256;
                r_lo[it][i] = o0;
                r_hi[it][i] = o1;
                local_max = fmaxf(local_max, fmaxf(fabsf(o0), fabsf(o1)));
            }
        }
    }
    FqlRot256QuantTail(r_lo, r_hi, local_max, s_red, s_sum, act_i8, act_scale, act_sum, row, k, n_blocks, wave, lane);
}

/* ============================================================================
 * 3. Input Rotation + A8 Quantization: rot_in=1024, K=4096 (wo_a multi-group!)
 * Grid: (rows, groups, 1), Block: 512 (4 blocks of 1024 = 16 waves, 16 KB LDS).
 * Group g reads x[row, g*4096 .. (g+1)*4096) and writes slot = g * rows + row.
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_rot_q_1024_bf16(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t groups, int64_t ldx) {
    const uint32_t row = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (row >= static_cast<uint32_t>(rows) || g >= static_cast<uint32_t>(groups)) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk4 = tid >> 7;
    const int sub_wave = (tid >> 5) & 3;
    const int ltid = tid & 127;

    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx + static_cast<uint64_t>(g) * 4096ULL;
    __shared__ float s_x[4096];
    __shared__ float s_max[16];
    __shared__ int32_t s_sum[16];

    const uint32_t b1024 = static_cast<uint32_t>(blk4) * 1024u;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t s = static_cast<uint32_t>(it * 4 + sub_wave);
        const uint32_t col0 = b1024 + s * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        const uint32_t sw = sign_in[col0 >> 5];
        const uint32_t sb = col0 & 31u;
        v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
        v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
        v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
        v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
        tf_ds_wht128(v);
        reinterpret_cast<float4*>(s_x)[col0 >> 2] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();

    FqlRot1024Epilogue(s_x, s_max, s_sum, act_i8, act_scale, act_sum, row, g, static_cast<uint32_t>(rows), wave, lane, blk4, ltid);
}

/* ============================================================================
 * 3a. Phase 9B (P5.2): Fused Inverse RoPE + rot_in=1024 A8 Quantization (prefill wo_a)
 * Eliminates aux.rope_heads(inv) (~200-250 ms on 64K prefill) + ch.o read/write pass;
 * 0-ULP bit-exact to aux_rope_heads(inv) -> rot_q_1024 for hd=512, rd<=512.
 * Grid: (rows, groups, 1), Block: 512 (16 waves, 16 KB LDS).
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_rot_q_1024_rope_bf16(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ sign_in,
    const float* __restrict__ cos_t, const float* __restrict__ sin_t, const int64_t* __restrict__ pos,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale, int32_t* __restrict__ act_sum,
    int32_t rows, int32_t groups, int32_t rd, int64_t ldx) {
    const uint32_t row = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (row >= static_cast<uint32_t>(rows) || g >= static_cast<uint32_t>(groups)) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk4 = tid >> 7;
    const int sub_wave = (tid >> 5) & 3;
    const int ltid = tid & 127;

    tf_ds_cgptr_t<uint16_t> x_row = tf_ds_gconst<uint16_t>(reinterpret_cast<uintptr_t>(x)) +
                                    static_cast<uint64_t>(row) * ldx + static_cast<uint64_t>(g) * 4096ULL;
    tf_ds_cgptr_t<uint32_t> sig_g = tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(sign_in));
    tf_ds_cgptr_t<float> cos_g = tf_ds_gconst<float>(reinterpret_cast<uintptr_t>(cos_t));
    tf_ds_cgptr_t<float> sin_g = tf_ds_gconst<float>(reinterpret_cast<uintptr_t>(sin_t));
    const int64_t p_row = tf_ds_gconst<int64_t>(reinterpret_cast<uintptr_t>(pos))[row];
    const uint32_t rope_start = 512u - static_cast<uint32_t>(rd);
    const uint32_t d0 = static_cast<uint32_t>(sub_wave) * 128u + static_cast<uint32_t>(lane) * 4u;

    __shared__ float s_x[4096];
    __shared__ float s_max[16];
    __shared__ int32_t s_sum[16];

    float c0 = 0.0f, c1 = 0.0f, s0 = 0.0f, s1 = 0.0f;
    const bool do_rope = (d0 >= rope_start);
    if (do_rope) {
        const uint32_t pair0 = (d0 - rope_start) >> 1;
        const uint64_t roff = static_cast<uint64_t>(p_row) * static_cast<uint64_t>(rd >> 1) + pair0;
        c0 = cos_g[roff];      c1 = cos_g[roff + 1];
        s0 = -sin_g[roff];     s1 = -sin_g[roff + 1];
    }

    const uint32_t b1024 = static_cast<uint32_t>(blk4) * 1024u;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t s = static_cast<uint32_t>(it * 4 + sub_wave);
        const uint32_t col0 = b1024 + s * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        if (do_rope) {
            const float re0 = fmaf(v[0], c0, -(v[1] * s0));
            const float im0 = fmaf(v[1], c0, v[0] * s0);
            const float re1 = fmaf(v[2], c1, -(v[3] * s1));
            const float im1 = fmaf(v[3], c1, v[2] * s1);
            v[0] = FqlRoundBf16(re0);
            v[1] = FqlRoundBf16(im0);
            v[2] = FqlRoundBf16(re1);
            v[3] = FqlRoundBf16(im1);
        }
        const uint32_t sw = sig_g[col0 >> 5];
        const uint32_t sb = col0 & 31u;
        v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
        v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
        v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
        v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
        tf_ds_wht128(v);
        reinterpret_cast<float4*>(s_x)[col0 >> 2] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();

    FqlRot1024Epilogue(s_x, s_max, s_sum, act_i8, act_scale, act_sum, row, g, static_cast<uint32_t>(rows), wave, lane, blk4, ltid);
}

/* ============================================================================
 * 3b. Phase 8B: Fused Sparse-Attn Split Merge + Inverse RoPE + rot_in=1024 A8 Quant
 * Replaces _sparse_attn_merge (Triton) + aux_rope_heads(inv) + rot_q_1024 (3 launches -> 1,
 * 0 rd.o VRAM round-trips, 0-ULP bit-exact for H=32, HD=512, groups=4, splits=8).
 * Grid: (rows, groups, 1), Block: 512 (16 waves, 16.5 KB LDS).
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_attn_merge_rope_rot1024(
    const tf_ds_fitq_attn_rot1024_args a) {
    const uint32_t row = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (row >= static_cast<uint32_t>(a.rows) || g >= static_cast<uint32_t>(a.groups)) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk4 = tid >> 7;
    const int sub_wave = (tid >> 5) & 3;
    const int ltid = tid & 127;

    __shared__ float s_x[4096];
    __shared__ float s_w[8][8];
    __shared__ float s_gl[8];
    __shared__ float s_max[16];
    __shared__ int32_t s_sum[16];

    using f32_g = const __attribute__((address_space(1))) float;
    using f32x4_g = const __attribute__((address_space(1))) float4;
    using i64_g = const __attribute__((address_space(1))) int64_t;
    using u32_g = const __attribute__((address_space(1))) uint32_t;
    using i8_gm = __attribute__((address_space(1))) int8_t;
    using f32_gm = __attribute__((address_space(1))) float;
    using i32_gm = __attribute__((address_space(1))) int32_t;

    f32_g* pm = (f32_g*)(uintptr_t)a.pm;
    f32_g* pl = (f32_g*)(uintptr_t)a.pl;
    f32_g* po = (f32_g*)(uintptr_t)a.po;
    f32_g* sink = (f32_g*)(uintptr_t)a.sink;
    f32_g* cos_t = (f32_g*)(uintptr_t)a.cos_t;
    f32_g* sin_t = (f32_g*)(uintptr_t)a.sin_t;
    i64_g* pos = (i64_g*)(uintptr_t)a.pos;
    u32_g* sign_in = (u32_g*)(uintptr_t)a.sign_in;
    i8_gm* act_i8 = (i8_gm*)(uintptr_t)a.act_i8;
    f32_gm* act_scale = (f32_gm*)(uintptr_t)a.act_scale;
    i32_gm* act_sum = (i32_gm*)(uintptr_t)a.act_sum;

    const uint32_t splits = static_cast<uint32_t>(a.splits);
    // Compute the 8 heads' softmax merge weights and denominators ONCE in wave 0 (8 threads instead of 512)
    if (tid < 8) {
        const uint32_t h = g * 8u + static_cast<uint32_t>(tid);
        const uint32_t hb = h >> 4, hh = h & 15u;
        const uint32_t base0 = (row * 2u + hb) * splits;
        float pm_v[8], pl_v[8];
        float gm = -1e30f;
        for (uint32_t sp = 0; sp < splits; ++sp) {
            const uint32_t idx_s = (base0 + sp) * 16u + hh;
            pm_v[sp] = pm[idx_s];
            pl_v[sp] = pl[idx_s];
            gm = fmaxf(gm, pm_v[sp]);
        }
        float gl = 0.0f;
        for (uint32_t sp = 0; sp < splits; ++sp) {
            const float w = expf(pm_v[sp] - gm);
            s_w[tid][sp] = w;
            gl = fmaf(pl_v[sp], w, gl);
        }
        s_gl[tid] = gl + expf(sink[h] - gm);
    }
    __syncthreads();

    const int64_t p_row = pos[row];
    const uint32_t rope_start = 512u - static_cast<uint32_t>(a.rd);
    const uint32_t b1024 = static_cast<uint32_t>(blk4) * 1024u;
    const uint32_t d0 = static_cast<uint32_t>(sub_wave) * 128u + static_cast<uint32_t>(lane) * 4u;

#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t h_loc = static_cast<uint32_t>(blk4) * 2u + static_cast<uint32_t>(it);
        const uint32_t h = g * 8u + h_loc;
        const uint32_t hb = h >> 4, hh = h & 15u;
        const uint32_t base0 = (row * 2u + hb) * splits;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (splits == 8u) {
#pragma unroll
            for (uint32_t sp = 0; sp < 8u; ++sp) {
                const float w = s_w[h_loc][sp];
                const uint64_t po_off = (static_cast<uint64_t>((base0 + sp) * 16u + hh) << 9) + d0;
                const float4 pv = ((f32x4_g*)(po + po_off))[0];
                v[0] = fmaf(pv.x, w, v[0]);
                v[1] = fmaf(pv.y, w, v[1]);
                v[2] = fmaf(pv.z, w, v[2]);
                v[3] = fmaf(pv.w, w, v[3]);
            }
        } else {
            for (uint32_t sp = 0; sp < splits; ++sp) {
                const float w = s_w[h_loc][sp];
                const uint64_t po_off = (static_cast<uint64_t>((base0 + sp) * 16u + hh) << 9) + d0;
                const float4 pv = ((f32x4_g*)(po + po_off))[0];
                v[0] = fmaf(pv.x, w, v[0]);
                v[1] = fmaf(pv.y, w, v[1]);
                v[2] = fmaf(pv.z, w, v[2]);
                v[3] = fmaf(pv.w, w, v[3]);
            }
        }
        const float gl = s_gl[h_loc];
        v[0] = FqlRoundBf16(v[0] / gl);
        v[1] = FqlRoundBf16(v[1] / gl);
        v[2] = FqlRoundBf16(v[2] / gl);
        v[3] = FqlRoundBf16(v[3] / gl);

        if (d0 >= rope_start) {
            const uint32_t pair0 = (d0 - rope_start) >> 1;
            const uint64_t roff = static_cast<uint64_t>(p_row) * static_cast<uint64_t>(a.rd >> 1) + pair0;
            const float c0 = cos_t[roff],  c1 = cos_t[roff + 1];
            const float s0 = -sin_t[roff], s1 = -sin_t[roff + 1];
            const float re0 = fmaf(v[0], c0, -(v[1] * s0));
            const float im0 = fmaf(v[1], c0, v[0] * s0);
            const float re1 = fmaf(v[2], c1, -(v[3] * s1));
            const float im1 = fmaf(v[3], c1, v[2] * s1);
            v[0] = FqlRoundBf16(re0);
            v[1] = FqlRoundBf16(im0);
            v[2] = FqlRoundBf16(re1);
            v[3] = FqlRoundBf16(im1);
        }

        const uint32_t col0 = b1024 + (static_cast<uint32_t>(it) * 4u + static_cast<uint32_t>(sub_wave)) * 128u +
                              static_cast<uint32_t>(lane) * 4u;
        const uint32_t sw = sign_in[col0 >> 5], sb = col0 & 31u;
        v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
        v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
        v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
        v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
        tf_ds_wht128(v);
        reinterpret_cast<float4*>(s_x)[col0 >> 2] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    FqlRot1024Epilogue(s_x, s_max, s_sum, act_i8, act_scale, act_sum, row, g, static_cast<uint32_t>(a.rows), wave, lane, blk4, ltid);
}

/* ============================================================================
 * 4. Input Rotation to exact FP32: rot_in=1024, K=5120 (head.weight, ZERO A8 quant error!)
 * Grid: (rows, 1, 1), Block: 640 (5 blocks of 1024 = 20 waves).
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(640) tf_ds_fitq_rot_f32_1024_bf16(
    const uint16_t* __restrict__ x, const uint32_t* __restrict__ sign_in,
    float* __restrict__ x_rot, int32_t rows, int64_t ldx) {
    const uint32_t row = blockIdx.x;
    if (row >= static_cast<uint32_t>(rows)) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int blk5 = tid >> 7;
    const int sub_wave = (tid >> 5) & 3;
    const int ltid = tid & 127;

    const uint16_t* x_row = x + static_cast<uint64_t>(row) * ldx;
    __shared__ float s_x[5120];

    const uint32_t b1024 = static_cast<uint32_t>(blk5) * 1024u;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t s = static_cast<uint32_t>(it * 4 + sub_wave);
        const uint32_t col0 = b1024 + s * 128u + static_cast<uint32_t>(lane) * 4u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        const uint32_t sw = sign_in[col0 >> 5];
        const uint32_t sb = col0 & 31u;
        v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
        v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
        v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
        v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
        tf_ds_wht128(v);
        reinterpret_cast<float4*>(s_x)[col0 >> 2] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();

    const uint32_t base = b1024 + static_cast<uint32_t>(ltid);
    const float p0 = s_x[base + 0u],   p1 = s_x[base + 128u];
    const float p2 = s_x[base + 256u], p3 = s_x[base + 384u];
    const float p4 = s_x[base + 512u], p5 = s_x[base + 640u];
    const float p6 = s_x[base + 768u], p7 = s_x[base + 896u];
    const float a0 = p0 + p1, a1 = p0 - p1, a2 = p2 + p3, a3 = p2 - p3;
    const float a4 = p4 + p5, a5 = p4 - p5, a6 = p6 + p7, a7 = p6 - p7;
    const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;

    constexpr float kInvSqrt1024 = 0.03125f;
    float* dst = x_rot + static_cast<uint64_t>(row) * 5120ULL + base;
    dst[0u]   = (b0 + b4) * kInvSqrt1024;
    dst[128u] = (b1 + b5) * kInvSqrt1024;
    dst[256u] = (b2 + b6) * kInvSqrt1024;
    dst[384u] = (b3 + b7) * kInvSqrt1024;
    dst[512u] = (b0 - b4) * kInvSqrt1024;
    dst[640u] = (b1 - b5) * kInvSqrt1024;
    dst[768u] = (b2 - b6) * kInvSqrt1024;
    dst[896u] = (b3 - b7) * kInvSqrt1024;
}

/* ============================================================================
 * Shared fused WHT128 output unrotate + coalesced store (uint2 BF16 / float4 FP32).
 * Each wave owns one complete 128-element output row (32 lanes x 4 elements).
 * Eliminates the second LDS roundtrip + barrier and reduces global stores 4x.
 * ============================================================================ */
template <bool OutBf16, bool WithRope = false>
static __device__ __forceinline__ void FqlUnrotateStore(
    const float* __restrict__ epi_row, const uint32_t* __restrict__ out_signs,
    void* __restrict__ dst_row, uint32_t row_base, uint32_t out_col_base,
    int32_t accumulate, int lane,
    const float* __restrict__ cos_t = nullptr, const float* __restrict__ sin_t = nullptr,
    const int64_t* __restrict__ pos = nullptr, uint64_t row_idx = 0, int32_t rd = 0) {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    float v[4];
    const float4 fv = reinterpret_cast<const float4*>(epi_row)[lane];
    v[0] = fv.x;
    v[1] = fv.y;
    v[2] = fv.z;
    v[3] = fv.w;
    tf_ds_wht128(v);
    const uint32_t idx0 = row_base + static_cast<uint32_t>(lane) * 4u;
    const uint32_t sw = out_signs[idx0 >> 5];
    const uint32_t sb = idx0 & 31u;
    v[0] *= ((sw >> (sb + 0u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[1] *= ((sw >> (sb + 1u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[2] *= ((sw >> (sb + 2u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[3] *= ((sw >> (sb + 3u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    if constexpr (OutBf16) {
        if constexpr (WithRope) {
            const uint32_t col_in_head = (row_base & 511u) + static_cast<uint32_t>(lane) * 4u;
            const uint32_t rope_start = 512u - static_cast<uint32_t>(rd);
            if (col_in_head >= rope_start) {
                v[0] = FqlRoundBf16(v[0]);
                v[1] = FqlRoundBf16(v[1]);
                v[2] = FqlRoundBf16(v[2]);
                v[3] = FqlRoundBf16(v[3]);
                const uint32_t pair0 = (col_in_head - rope_start) >> 1;
                const int64_t p_row = tf_ds_gconst<int64_t>(reinterpret_cast<uintptr_t>(pos))[row_idx];
                const uint64_t roff = static_cast<uint64_t>(p_row) * static_cast<uint64_t>(rd >> 1) + pair0;
                tf_ds_cgptr_t<float> cg = tf_ds_gconst<float>(reinterpret_cast<uintptr_t>(cos_t));
                tf_ds_cgptr_t<float> sg = tf_ds_gconst<float>(reinterpret_cast<uintptr_t>(sin_t));
                const float c0 = cg[roff], c1 = cg[roff + 1];
                const float s0 = sg[roff], s1 = sg[roff + 1];
                const float re0 = fmaf(v[0], c0, -(v[1] * s0));
                const float im0 = fmaf(v[0], s0, v[1] * c0);
                const float re1 = fmaf(v[2], c1, -(v[3] * s1));
                const float im1 = fmaf(v[2], s1, v[3] * c1);
                v[0] = re0;
                v[1] = im0;
                v[2] = re1;
                v[3] = im1;
            }
        }
        uint2 packed;
        packed.x = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(v[0]))) |
                   (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(v[1]))) << 16);
        packed.y = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(v[2]))) |
                   (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(v[3]))) << 16);
        reinterpret_cast<uint2*>(
            reinterpret_cast<__hip_bfloat16*>(dst_row) + out_col_base + row_base)[lane] = packed;
    } else {
        float4* dst4 = reinterpret_cast<float4*>(
            reinterpret_cast<float*>(dst_row) + out_col_base + row_base) + lane;
        if (accumulate) {
            const float4 cur = *dst4;
            *dst4 = make_float4(cur.x + v[0], cur.y + v[1], cur.z + v[2], cur.w + v[3]);
        } else {
            *dst4 = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

/* ============================================================================
 * 5. Decode t4 Linear GEMV (128 rows/block, KSplit=4, Block=512, 1-Pass up to R=16!)
 * - Wave-uniform s_load_b128 for act_i8 (ZERO s_a LDS staging, ZERO pre-loop barrier!)
 * - 2x software-pipelined weight loads + K-stagger (breaks K=4096 32 KiB channel conflicts)
 * - 4 compile-time clamped buckets (MConst=1/4/8/16), 52 VGPR, 16 KiB LDS, 0 spills, 100% row-invariant!
 * Grid: (N / 128, 1, 1), Block: 512.
 * ============================================================================ */
template <int MConst>
static __device__ __forceinline__ void FqlDecDot4Loop(
    tf_ds_cgptr_t<uint32_t> row_tiles, tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    uint32_t nt_k, uint32_t ks_uni, uint32_t tj_start,
    int r_in_tile, int half_base, int r0, int rr, int32_t acc[16]) {
    uint64_t r_off[MConst];
#pragma unroll
    for (int i = 0; i < MConst; ++i) {
        acc[i] = 0;
        r_off[i] = static_cast<uint64_t>(r0 + (i < rr ? i : 0)) * nt_k;
    }
    const uint32_t n_steps = (nt_k + 3u - ks_uni) >> 2;
    const uint32_t n_even = n_steps & ~1u;

    auto get_tj = [&](uint32_t s) -> uint32_t {
        uint32_t t = tj_start + ks_uni + s * 4u;
        if (t >= nt_k) t -= nt_k;
        return t;
    };
    auto dot_one = [&](uint32_t w0, uint32_t w1, uint32_t tj_uni) {
        uint32_t q[4];
        FqlDecodeTileT4(w0, w1, r_in_tile, half_base, q);
        tf_ds_u32x4_t av[MConst];
#pragma unroll
        for (int i = 0; i < MConst; ++i) av[i] = act_v4[r_off[i] + tj_uni];
#pragma unroll
        for (int i = 0; i < MConst; ++i) acc[i] = tf_ds_sdot4(q[0], av[i].x, acc[i]);
#pragma unroll
        for (int i = 0; i < MConst; ++i) acc[i] = tf_ds_sdot4(q[1], av[i].y, acc[i]);
#pragma unroll
        for (int i = 0; i < MConst; ++i) acc[i] = tf_ds_sdot4(q[2], av[i].z, acc[i]);
#pragma unroll
        for (int i = 0; i < MConst; ++i) acc[i] = tf_ds_sdot4(q[3], av[i].w, acc[i]);
    };

    if (n_even >= 2u) {
        const uint32_t t0_0 = get_tj(0u);
        const uint32_t t0_1 = get_tj(1u);
        tf_ds_cgptr_t<uint32_t> p0 = row_tiles + static_cast<uint64_t>(t0_0) * 32ULL;
        tf_ds_cgptr_t<uint32_t> p1 = row_tiles + static_cast<uint64_t>(t0_1) * 32ULL;
        uint32_t c0_w0 = p0[r_in_tile], c0_w1 = p0[16 + r_in_tile];
        uint32_t c1_w0 = p1[r_in_tile], c1_w1 = p1[16 + r_in_tile];

#pragma clang loop unroll(disable)
        for (uint32_t s = 0; s < n_even; s += 2u) {
            const uint32_t tj0 = get_tj(s);
            const uint32_t tj1 = get_tj(s + 1u);
            const bool has_next = (s + 2u < n_even);
            const uint32_t tn0 = has_next ? get_tj(s + 2u) : tj0;
            const uint32_t tn1 = has_next ? get_tj(s + 3u) : tj1;
            tf_ds_cgptr_t<uint32_t> np0 = row_tiles + static_cast<uint64_t>(tn0) * 32ULL;
            const uint32_t n0_w0 = np0[r_in_tile], n0_w1 = np0[16 + r_in_tile];
            dot_one(c0_w0, c0_w1, tj0);
            tf_ds_cgptr_t<uint32_t> np1 = row_tiles + static_cast<uint64_t>(tn1) * 32ULL;
            const uint32_t n1_w0 = np1[r_in_tile], n1_w1 = np1[16 + r_in_tile];
            dot_one(c1_w0, c1_w1, tj1);
            c0_w0 = n0_w0;
            c0_w1 = n0_w1;
            c1_w0 = n1_w0;
            c1_w1 = n1_w1;
        }
    }
    if (n_steps & 1u) {
        const uint32_t tj = get_tj(n_even);
        tf_ds_cgptr_t<uint32_t> p = row_tiles + static_cast<uint64_t>(tj) * 32ULL;
        dot_one(p[r_in_tile], p[16 + r_in_tile], tj);
    }
}

template <bool OutBf16, bool WithRope = false>
static __device__ __forceinline__ void tf_ds_fitq_lin_dec_t4_body(
    const uint32_t* __restrict__ streams, const __half* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift, int32_t accumulate, uint32_t blk_id, uint32_t out_col_base,
    const float* __restrict__ cos_t = nullptr, const float* __restrict__ sin_t = nullptr,
    const int64_t* __restrict__ pos = nullptr, int32_t rd = 0) {
    (void)n;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7));  // 0..3
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const uint32_t ti = blk_id * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = tid & 16;

    // Epilogue-only LDS: 16,384 B (2 WGs/CU = 16 waves/SIMD, ZERO s_a activation staging!)
    __shared__ struct {
        int32_t tmp[3][8][128];
        float y[8][128];
    } ep;

    const float sr_v = __half2float(s_row[blk_id * 128u + static_cast<uint32_t>(row_local)]);
    tf_ds_cgptr_t<uint32_t> row_tiles =
        tf_ds_gconst<uint32_t>(reinterpret_cast<uintptr_t>(streams)) + static_cast<uint64_t>(ti) * nt_k * 32ULL;
    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 =
        tf_ds_gconst<tf_ds_u32x4_t>(reinterpret_cast<uintptr_t>(act_i8));
    // K-staggered start across blocks breaks 32 KB (K=4096) power-of-2 channel conflicts!
    const uint32_t tj_start = (blk_id * 3u) % nt_k;

    for (int r0 = 0; r0 < rows; r0 += 16) {
        const int rr = min(16, rows - r0);
        int32_t acc[16];
        if (rr == 1) {
            FqlDecDot4Loop<1>(row_tiles, act_v4, nt_k, ks, tj_start, r_in_tile, half_base, r0, rr, acc);
        } else if (rr <= 4) {
            FqlDecDot4Loop<4>(row_tiles, act_v4, nt_k, ks, tj_start, r_in_tile, half_base, r0, rr, acc);
        } else if (rr <= 8) {
            FqlDecDot4Loop<8>(row_tiles, act_v4, nt_k, ks, tj_start, r_in_tile, half_base, r0, rr, acc);
        } else {
            FqlDecDot4Loop<16>(row_tiles, act_v4, nt_k, ks, tj_start, r_in_tile, half_base, r0, rr, acc);
        }

        for (int sub = 0; sub < rr; sub += 8) {
            const int sr_n = min(8, rr - sub);
            if (ks > 0u) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < sr_n) ep.tmp[ks - 1u][i][row_local] = acc[sub + i];
                }
            }
            __syncthreads();
            if (ks == 0u) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < sr_n) {
                        const float tot = static_cast<float>(
                            acc[sub + i] + ep.tmp[0][i][row_local] + ep.tmp[1][i][row_local] + ep.tmp[2][i][row_local]);
                        const float sc = act_scale[r0 + sub + i] * unit;
                        const float ct = c_shift * static_cast<float>(act_sum[r0 + sub + i]);
                        ep.y[i][row_local] = (tot - ct) * sc * sr_v;
                    }
                }
            }
            __syncthreads();
            if (wave < sr_n) {
                const uint64_t row_idx = static_cast<uint64_t>(r0 + sub + wave);
                void* dst_row = OutBf16
                    ? static_cast<void*>(reinterpret_cast<__hip_bfloat16*>(y) + row_idx * ldy)
                    : static_cast<void*>(reinterpret_cast<float*>(y) + row_idx * ldy);
                FqlUnrotateStore<OutBf16, WithRope>(ep.y[wave], out_signs, dst_row, blk_id * 128u, out_col_base,
                                                    accumulate, lane, cos_t, sin_t, pos, row_idx, rd);
            }
            if (sub + 8 < rr || r0 + 16 < rows) __syncthreads();
        }
    }
}

extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_lin_dec_t4_f32(
    const uint32_t* streams, const __half* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift, int32_t accumulate) {
    tf_ds_fitq_lin_dec_t4_body<false>(streams, s_row, out_signs, act_i8, act_scale, act_sum,
                                      y, n, k, rows, ldy, unit, c_shift, accumulate, blockIdx.x, 0u);
}

extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_lin_dec_t4_bf16(
    const uint32_t* streams, const __half* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    __hip_bfloat16* y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift) {
    tf_ds_fitq_lin_dec_t4_body<true>(streams, s_row, out_signs, act_i8, act_scale, act_sum,
                                     y, n, k, rows, ldy, unit, c_shift, 0, blockIdx.x, 0u);
}

/* Phase 9B (D2.2): Fused wq_b decode t4 -> BF16 + forward RoPE on last rd dims of each 512-dim head (-40 launches/rnd). */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_lin_dec_t4_bf16_rope(
    const uint32_t* streams, const __half* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    __hip_bfloat16* y, const float* cos_t, const float* sin_t, const int64_t* pos,
    int32_t n, int32_t k, int32_t rows, int32_t rd, int64_t ldy,
    float unit, float c_shift) {
    tf_ds_fitq_lin_dec_t4_body<true, true>(streams, s_row, out_signs, act_i8, act_scale, act_sum,
                                           y, n, k, rows, ldy, unit, c_shift, 0, blockIdx.x, 0u,
                                           cos_t, sin_t, pos, rd);
}

/* ============================================================================
 * 6. Fused 4-group wo_a decode t4 -> BF16 (Grid: (n_group / 128, groups, 1), Block: 512)
 * ============================================================================ */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_woa_dec_t4_bf16(
    const uint32_t* st0, const uint32_t* st1, const uint32_t* st2, const uint32_t* st3,
    const __half* sr0, const __half* sr1, const __half* sr2, const __half* sr3,
    const uint32_t* os0, const uint32_t* os1, const uint32_t* os2, const uint32_t* os3,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    __hip_bfloat16* y, int32_t n_group, int32_t k, int32_t groups, int32_t rows,
    int64_t ldy, float unit, float c_shift) {
    const uint32_t g = blockIdx.y;
    if (g >= static_cast<uint32_t>(groups)) return;
    const uint32_t* st = (g == 0) ? st0 : (g == 1) ? st1 : (g == 2) ? st2 : st3;
    const __half* sr   = (g == 0) ? sr0 : (g == 1) ? sr1 : (g == 2) ? sr2 : sr3;
    const uint32_t* os = (g == 0) ? os0 : (g == 1) ? os1 : (g == 2) ? os2 : os3;
    const uint32_t slot_off = g * static_cast<uint32_t>(rows);
    tf_ds_fitq_lin_dec_t4_body<true>(
        st, sr, os,
        act_i8 + static_cast<uint64_t>(slot_off) * k,
        act_scale + slot_off,
        act_sum + slot_off,
        y, n_group, k, rows, ldy, unit, c_shift, 0, blockIdx.x, g * static_cast<uint32_t>(n_group));
}

/* ============================================================================
 * 7A. Short-Prefill t4 INT8-WMMA GEMM: BM=64, BN=128, BK=256 (16 tiles), Block=256 (8 waves)
 * - Dual-half-wave cooperative decode (dt += 2, permlanex16 swap) + dt+2 weight prefetch
 * - Zero inner branches (unconditional 4x WMMA -> 78 VGPR, 16 waves/SIMD, 0 spills!)
 * - XOR-swizzled sh.b (0 bank conflicts, exact 16,384 B LDS -> 4 WGs/CU = 16 waves/SIMD!)
 * - 3-barrier fused epilogue (epi[32][128] + FqlUnrotateStore). Handles any K % 16 == 0.
 * Grid: (((m + 63)/64) * (n / 128), 1, 1), Block: 256.
 * ============================================================================ */
template <bool OutBf16>
static __device__ __forceinline__ void tf_ds_fitq_lin_pre_t4_body(
    const uint32_t* __restrict__ streams, const __half* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift, int32_t accumulate, uint32_t out_col_base) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;       // 0..7 (16 output rows each)
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const int num_m = (m + 63) >> 6;
    const int num_n = n >> 7;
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

    const int row0 = tile_m * 64;
    const int m_rows = min(64, m - row0);
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    constexpr uint32_t BkTiles = 16u;

    __shared__ union {
        tf_ds_i32x4_t b[BkTiles][4][16];  // 16,384 B exact -> 4 WGs/CU = 16 wv/SIMD!
        float epi[32][128];               // 16,384 B exact -> 2 stages of 32 rows!
    } sh;

    const uint32_t ti = static_cast<uint32_t>(tile_n) * 8u + static_cast<uint32_t>(wave);
    const uint32_t* __restrict__ row_tiles = streams + static_cast<uint64_t>(ti) * nt_k * 32ULL;
    const tf_ds_i32x4_t* __restrict__ act_v4 = reinterpret_cast<const tf_ds_i32x4_t*>(act_i8);

    tf_ds_i32x8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t n_chunks = (nt_k + BkTiles - 1u) / BkTiles;
    const uint32_t chunk_start = (static_cast<uint32_t>(bid) * 5u) % n_chunks;

    for (uint32_t cs = 0; cs < n_chunks; ++cs) {
        uint32_t ci = chunk_start + cs;
        if (ci >= n_chunks) ci -= n_chunks;
        const uint32_t tj0 = ci * BkTiles;
        const uint32_t n_tj = min(BkTiles, nt_k - tj0);
#pragma unroll
        for (uint32_t pass = 0; pass < 4u; ++pass) {
            const uint32_t idx = pass * 256u + static_cast<uint32_t>(tid);
            const uint32_t rm = idx >> 4;   // 0..63
            const uint32_t dt = idx & 15u;  // 0..15
            if (dt < n_tj) {
                sh.b[dt][rm >> 4][(rm & 15u) ^ (dt & 7u)] =
                    (static_cast<int>(rm) < m_rows)
                        ? act_v4[static_cast<uint64_t>(row0 + static_cast<int>(rm)) * nt_k + tj0 + dt]
                        : tf_ds_i32x4_t{0, 0, 0, 0};
            }
        }
        __syncthreads();

        const uint32_t dt0_mine = (half_id == 0 || n_tj <= 1u) ? 0u : 1u;
        const uint32_t* wcur = row_tiles + static_cast<uint64_t>(tj0 + dt0_mine) * 32ULL;
        uint32_t cur_w0 = wcur[sub_lane];
        uint32_t cur_w1 = wcur[16 + sub_lane];

#pragma clang loop unroll(disable)
        for (uint32_t dt = 0; dt < n_tj; dt += 2u) {
            const bool has_pair = (dt + 1u < n_tj);
            uint32_t qm[4];
            FqlDecodeTileT4(cur_w0, cur_w1, sub_lane, half_base, qm);

            if (dt + 2u < n_tj) {
                const bool next_pair = (dt + 3u < n_tj);
                const uint32_t dt_next = (half_id == 0 || !next_pair) ? (dt + 2u) : (dt + 3u);
                const uint32_t* wnxt = row_tiles + static_cast<uint64_t>(tj0 + dt_next) * 32ULL;
                cur_w0 = wnxt[sub_lane];
                cur_w1 = wnxt[16 + sub_lane];
            }

            uint32_t qo[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) qo[c] = tf_ds_xor_lane16_u32(qm[c]);
            tf_ds_i32x4_t a0 = {
                static_cast<int>(half_id == 0 ? qm[0] : qo[0]),
                static_cast<int>(half_id == 0 ? qm[1] : qo[1]),
                static_cast<int>(half_id == 0 ? qm[2] : qo[2]),
                static_cast<int>(half_id == 0 ? qm[3] : qo[3])};
            tf_ds_i32x4_t a1 = {
                static_cast<int>(half_id == 0 ? qo[0] : qm[0]),
                static_cast<int>(half_id == 0 ? qo[1] : qm[1]),
                static_cast<int>(half_id == 0 ? qo[2] : qm[2]),
                static_cast<int>(half_id == 0 ? qo[3] : qm[3])};

            const uint32_t sl0 = static_cast<uint32_t>(sub_lane) ^ (dt & 7u);
            acc[0] = tf_ds_wmma_i8(a0, sh.b[dt][0][sl0], acc[0]);
            acc[1] = tf_ds_wmma_i8(a0, sh.b[dt][1][sl0], acc[1]);
            acc[2] = tf_ds_wmma_i8(a0, sh.b[dt][2][sl0], acc[2]);
            acc[3] = tf_ds_wmma_i8(a0, sh.b[dt][3][sl0], acc[3]);

            if (has_pair) {
                const uint32_t sl1 = static_cast<uint32_t>(sub_lane) ^ ((dt + 1u) & 7u);
                acc[0] = tf_ds_wmma_i8(a1, sh.b[dt + 1u][0][sl1], acc[0]);
                acc[1] = tf_ds_wmma_i8(a1, sh.b[dt + 1u][1][sl1], acc[1]);
                acc[2] = tf_ds_wmma_i8(a1, sh.b[dt + 1u][2][sl1], acc[2]);
                acc[3] = tf_ds_wmma_i8(a1, sh.b[dt + 1u][3][sl1], acc[3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    const __half* s_row_blk = s_row + static_cast<uint32_t>(tile_n) * 128u;
    float sr_reg[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) sr_reg[l] = __half2float(s_row_blk[wave * 16 + 2 * l + half_id]);

#pragma unroll
    for (int st = 0; st < 2; ++st) {
        const int base_m = st * 32;
        if (base_m >= m_rows) break;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = st * 2 + jj;
            const int ml = base_m + jj * 16 + sub_lane;
            if (ml < m_rows) {
                const float sc = act_scale[row0 + ml] * unit;
                const float ct = c_shift * static_cast<float>(act_sum[row0 + ml]);
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sh.epi[jj * 16 + sub_lane][wave * 16 + 2 * l + half_id] =
                        (static_cast<float>(acc[j][l]) - ct) * sc * sr_reg[l];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int epi_r = wave * 4 + u;
            const int out_ml = base_m + epi_r;
            if (out_ml < m_rows) {
                const uint64_t row_idx = static_cast<uint64_t>(row0 + out_ml);
                void* dst_row = OutBf16
                    ? static_cast<void*>(reinterpret_cast<__hip_bfloat16*>(y) + row_idx * ldy)
                    : static_cast<void*>(reinterpret_cast<float*>(y) + row_idx * ldy);
                FqlUnrotateStore<OutBf16>(
                    sh.epi[epi_r], out_signs, dst_row, static_cast<uint32_t>(tile_n) * 128u, out_col_base, accumulate, lane);
            }
        }
        if (st == 0 && 32 < m_rows) __syncthreads();
    }
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
tf_ds_fitq_lin_pre_t4_f32(
    const uint32_t* streams, const __half* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift, int32_t accumulate) {
    tf_ds_fitq_lin_pre_t4_body<false>(streams, s_row, out_signs, act_i8, act_scale, act_sum,
                                      y, m, n, k, ldy, unit, c_shift, accumulate, 0u);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
tf_ds_fitq_lin_pre_t4_bf16(
    const uint32_t* streams, const __half* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    __hip_bfloat16* y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift) {
    tf_ds_fitq_lin_pre_t4_body<true>(streams, s_row, out_signs, act_i8, act_scale, act_sum,
                                     y, m, n, k, ldy, unit, c_shift, 0, 0u);
}

/* Fused 4-group wo_a short-prefill INT8-WMMA t4 -> BF16 */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
tf_ds_fitq_woa_pre_t4_bf16(
    const uint32_t* st0, const uint32_t* st1, const uint32_t* st2, const uint32_t* st3,
    const __half* sr0, const __half* sr1, const __half* sr2, const __half* sr3,
    const uint32_t* os0, const uint32_t* os1, const uint32_t* os2, const uint32_t* os3,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    __hip_bfloat16* y, int32_t n_group, int32_t k, int32_t groups, int32_t rows,
    int64_t ldy, float unit, float c_shift) {
    const uint32_t g = blockIdx.y;
    if (g >= static_cast<uint32_t>(groups)) return;
    const uint32_t* st = (g == 0) ? st0 : (g == 1) ? st1 : (g == 2) ? st2 : st3;
    const __half* sr   = (g == 0) ? sr0 : (g == 1) ? sr1 : (g == 2) ? sr2 : sr3;
    const uint32_t* os = (g == 0) ? os0 : (g == 1) ? os1 : (g == 2) ? os2 : os3;
    const uint32_t slot_off = g * static_cast<uint32_t>(rows);
    tf_ds_fitq_lin_pre_t4_body<true>(
        st, sr, os,
        act_i8 + static_cast<uint64_t>(slot_off) * k,
        act_scale + slot_off,
        act_sum + slot_off,
        y, rows, n_group, k, ldy, unit, c_shift, 0, g * static_cast<uint32_t>(n_group));
}

/* ============================================================================
 * 7B. Long-Prefill t4 INT8-WMMA GEMM: BM=128, BN=128, BK=128 (8 tiles), Block=512 (16 waves = 4wm x 4wn)
 * - 32 half-waves cooperatively decode 64 tiles into sh.k.a[8][8][16] (8 WMMAs per decode!)
 * - 2x2 wave tiling (32x32/wave = 1.00 ds_load_b128/WMMA), XOR-swizzled sh.k.b, exact 32 KiB LDS (16 wv/SIMD!)
 * - 3-barrier fused epilogue (epi[64][128] + FqlUnrotateStore). Requires K % 128 == 0.
 * Grid: (((m + 127)/128) * (n / 128), 1, 1), Block: 512.
 * ============================================================================ */
template <bool OutBf16>
static __device__ __forceinline__ void tf_ds_fitq_lin_pre_t4_128_body(
    const uint32_t* __restrict__ streams, const __half* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift, int32_t accumulate, uint32_t out_col_base) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;       // 0..15
    const int wm = wave >> 2;        // 0..3 (32 tokens each -> 2 M-tiles)
    const int wn = wave & 3;         // 0..3 (32 rows each -> 2 N-tiles)
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const int num_m = (m + 127) >> 7;
    const int num_n = n >> 7;
    const int bid = blockIdx.x;
    constexpr int kGroupM = 4;
    const int tiles_per_grp = kGroupM * num_n;
    const int grp = bid / tiles_per_grp;
    const int first_m = grp * kGroupM;
    const int gm = min(num_m - first_m, kGroupM);
    const int rem = bid - grp * tiles_per_grp;
    const int tile_m = first_m + (rem % gm);
    const int tile_n = rem / gm;
    if (tile_m >= num_m || tile_n >= num_n) return;

    const int row0_blk = tile_m * 128;
    const int m_rows_blk = min(128, m - row0_blk);
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const int jb = wm * 2;
    const int nb = wn * 2;

    __shared__ union {
        struct {
            tf_ds_i32x4_t b[8][8][16];  // 16,384 B
            tf_ds_i32x4_t a[8][8][16];  // 16,384 B (Total = 32,768 B exact -> 2 WGs/CU = 16 wv/SIMD!)
        } k;
        float epi[64][128];             // 32,768 B exact -> 2 stages of 64 rows!
    } sh;

    const uint32_t hw = static_cast<uint32_t>(tid >> 4); // 0..31
    const uint32_t dec_ti_loc = hw & 7u;                 // 0..7
    const uint32_t dec_dt0 = hw >> 3;                    // 0..3
    const uint32_t dec_dt1 = dec_dt0 + 4u;               // 4..7
    const uint32_t* __restrict__ row_tiles =
        streams + static_cast<uint64_t>(static_cast<uint32_t>(tile_n) * 8u + dec_ti_loc) * nt_k * 32ULL;
    const tf_ds_i32x4_t* __restrict__ act_v4 = reinterpret_cast<const tf_ds_i32x4_t*>(act_i8);

    tf_ds_i32x8_t acc[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int in = 0; in < 2; ++in) acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t n_chunks = nt_k >> 3;
    const uint32_t chunk_start = (static_cast<uint32_t>(bid) * 5u) % n_chunks;

    for (uint32_t cs = 0; cs < n_chunks; ++cs) {
        uint32_t ci = chunk_start + cs;
        if (ci >= n_chunks) ci -= n_chunks;
        const uint32_t tj0 = ci * 8u;

        const uint32_t* wp0 = row_tiles + static_cast<uint64_t>(tj0 + dec_dt0) * 32ULL;
        const uint32_t* wp1 = row_tiles + static_cast<uint64_t>(tj0 + dec_dt1) * 32ULL;
        const uint32_t w0a = wp0[sub_lane], w1a = wp0[16 + sub_lane];
        const uint32_t w0b = wp1[sub_lane], w1b = wp1[16 + sub_lane];

#pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            const uint32_t idx = pass * 512u + static_cast<uint32_t>(tid);
            const uint32_t rm = idx >> 3;
            const uint32_t dt = idx & 7u;
            sh.k.b[dt][rm >> 4][(rm & 15u) ^ dt] =
                (static_cast<int>(rm) < m_rows_blk)
                    ? act_v4[static_cast<uint64_t>(row0_blk + static_cast<int>(rm)) * nt_k + tj0 + dt]
                    : tf_ds_i32x4_t{0, 0, 0, 0};
        }

        uint32_t qa[4], qb[4];
        FqlDecodeTileT4(w0a, w1a, sub_lane, half_base, qa);
        sh.k.a[dec_dt0][dec_ti_loc][sub_lane] = {
            static_cast<int>(qa[0]), static_cast<int>(qa[1]), static_cast<int>(qa[2]), static_cast<int>(qa[3])};
        FqlDecodeTileT4(w0b, w1b, sub_lane, half_base, qb);
        sh.k.a[dec_dt1][dec_ti_loc][sub_lane] = {
            static_cast<int>(qb[0]), static_cast<int>(qb[1]), static_cast<int>(qb[2]), static_cast<int>(qb[3])};
        __syncthreads();

#pragma unroll
        for (uint32_t d = 0; d < 8u; ++d) {
            const uint32_t sl = static_cast<uint32_t>(sub_lane) ^ d;
            const tf_ds_i32x4_t a0 = sh.k.a[d][nb + 0][sub_lane];
            const tf_ds_i32x4_t a1 = sh.k.a[d][nb + 1][sub_lane];
            const tf_ds_i32x4_t b0 = sh.k.b[d][jb + 0][sl];
            const tf_ds_i32x4_t b1 = sh.k.b[d][jb + 1][sl];
            acc[0][0] = tf_ds_wmma_i8(a0, b0, acc[0][0]);
            acc[0][1] = tf_ds_wmma_i8(a1, b0, acc[0][1]);
            acc[1][0] = tf_ds_wmma_i8(a0, b1, acc[1][0]);
            acc[1][1] = tf_ds_wmma_i8(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    const __half* s_row_blk = s_row + static_cast<uint32_t>(tile_n) * 128u;
    float sr_reg[2][8];
#pragma unroll
    for (int in = 0; in < 2; ++in) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            sr_reg[in][l] = __half2float(s_row_blk[(nb + in) * 16 + 2 * l + half_id]);
        }
    }

#pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int ml = wm * 32 + im * 16 + sub_lane;
        if (ml < m_rows_blk) {
            const float sc = act_scale[row0_blk + ml] * unit;
            const float ct = c_shift * static_cast<float>(act_sum[row0_blk + ml]);
            const int epi_r = wm * 16 + sub_lane;
#pragma unroll
            for (int in = 0; in < 2; ++in) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sh.epi[epi_r][(nb + in) * 16 + 2 * l + half_id] =
                        (static_cast<float>(acc[im][in][l]) - ct) * sc * sr_reg[in][l];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int epi_r = wave * 4 + u;
            const int out_ml = (epi_r >> 4) * 32 + im * 16 + (epi_r & 15);
            if (out_ml < m_rows_blk) {
                const uint64_t row_idx = static_cast<uint64_t>(row0_blk + out_ml);
                void* dst_row = OutBf16
                    ? static_cast<void*>(reinterpret_cast<__hip_bfloat16*>(y) + row_idx * ldy)
                    : static_cast<void*>(reinterpret_cast<float*>(y) + row_idx * ldy);
                FqlUnrotateStore<OutBf16>(
                    sh.epi[epi_r], out_signs, dst_row, static_cast<uint32_t>(tile_n) * 128u, out_col_base, accumulate, lane);
            }
        }
        if (im == 0) __syncthreads();
    }
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16)))
tf_ds_fitq_lin_pre_t4_128_f32(
    const uint32_t* streams, const __half* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift, int32_t accumulate) {
    tf_ds_fitq_lin_pre_t4_128_body<false>(streams, s_row, out_signs, act_i8, act_scale, act_sum,
                                          y, m, n, k, ldy, unit, c_shift, accumulate, 0u);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16)))
tf_ds_fitq_lin_pre_t4_128_bf16(
    const uint32_t* streams, const __half* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    __hip_bfloat16* y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift) {
    tf_ds_fitq_lin_pre_t4_128_body<true>(streams, s_row, out_signs, act_i8, act_scale, act_sum,
                                         y, m, n, k, ldy, unit, c_shift, 0, 0u);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16)))
tf_ds_fitq_woa_pre_t4_128_bf16(
    const uint32_t* st0, const uint32_t* st1, const uint32_t* st2, const uint32_t* st3,
    const __half* sr0, const __half* sr1, const __half* sr2, const __half* sr3,
    const uint32_t* os0, const uint32_t* os1, const uint32_t* os2, const uint32_t* os3,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    __hip_bfloat16* y, int32_t n_group, int32_t k, int32_t groups, int32_t rows,
    int64_t ldy, float unit, float c_shift) {
    const uint32_t g = blockIdx.y;
    if (g >= static_cast<uint32_t>(groups)) return;
    const uint32_t* st = (g == 0) ? st0 : (g == 1) ? st1 : (g == 2) ? st2 : st3;
    const __half* sr   = (g == 0) ? sr0 : (g == 1) ? sr1 : (g == 2) ? sr2 : sr3;
    const uint32_t* os = (g == 0) ? os0 : (g == 1) ? os1 : (g == 2) ? os2 : os3;
    const uint32_t slot_off = g * static_cast<uint32_t>(rows);
    tf_ds_fitq_lin_pre_t4_128_body<true>(
        st, sr, os,
        act_i8 + static_cast<uint64_t>(slot_off) * k,
        act_scale + slot_off,
        act_sum + slot_off,
        y, rows, n_group, k, ldy, unit, c_shift, 0, g * static_cast<uint32_t>(n_group));
}

/* ============================================================================
 * 8. Native plain8 LM Head GEMV: signed int8 q8 [N, 5120] x FP32 x_rot [rows, 5120] -> FP32 y [rows, N]
 * WCols=4 (32 cols/block, 32x x_rot reuse via 10 KiB LDS s_x[20][32]), BK=128 (40 tiles),
 * software-pipelined weight prefetch, 4 independent column accumulators per row (0 VALU_DEP_1 stalls),
 * 100% pure FP32, 0 spills, 100% bit-exact row-invariant across R=1..20!
 * Grid: ((N + 31) / 32, 1, 1), Block: 256.
 * ============================================================================ */
static __device__ __forceinline__ void FqlDecodeI8x4(uint32_t w4, float out[4]) {
    const int32_t s = static_cast<int32_t>(w4);
    out[0] = static_cast<float>((s << 24) >> 24);
    out[1] = static_cast<float>((s << 16) >> 24);
    out[2] = static_cast<float>((s << 8) >> 24);
    out[3] = static_cast<float>(s >> 24);
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(256, 256))) tf_ds_fitq_head_plain8(
    const int8_t* __restrict__ q8, const __half* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y,
    int32_t k, int32_t n, int32_t rows, int64_t ldy) {
    constexpr int WCols = 4;
    constexpr int MaxPass = 20;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int col0 = (blockIdx.x * 8 + wave) * WCols;

    const int8_t* wp[WCols];
    bool valid[WCols];
#pragma unroll
    for (int c = 0; c < WCols; ++c) {
        valid[c] = (col0 + c) < n;
        wp[c] = valid[c] ? (q8 + static_cast<int64_t>(col0 + c) * k) : q8;
    }

    const int ntiles = k >> 7;  // k / 128 (40 for 5120)
    const int t0 = (blockIdx.x * 3) % (ntiles > 0 ? ntiles : 1);
    __shared__ float4 s_x[MaxPass][32];  // 10,240 B

    for (int r0 = 0; r0 < rows; r0 += MaxPass) {
        const int rr = min(MaxPass, rows - r0);
        float a[WCols][MaxPass];
#pragma unroll
        for (int c = 0; c < WCols; ++c) {
#pragma unroll
            for (int r = 0; r < MaxPass; ++r) a[c][r] = 0.0f;
        }

        uint32_t w_cur[WCols];
        const int t_init = t0 << 7;
#pragma unroll
        for (int c = 0; c < WCols; ++c) {
            w_cur[c] = *reinterpret_cast<const uint32_t*>(wp[c] + t_init + lane * 4);
        }

#pragma clang loop unroll(disable)
        for (int step = 0; step < ntiles; ++step) {
            int ti = t0 + step;
            if (ti >= ntiles) ti -= ntiles;
            const int t = ti << 7;
            const int total_f4 = rr << 5;
            for (int idx = tid; idx < total_f4; idx += 256) {
                s_x[idx >> 5][idx & 31] =
                    reinterpret_cast<const float4*>(x_rot + static_cast<int64_t>(r0 + (idx >> 5)) * k + t)[idx & 31];
            }
            __syncthreads();

            float wf[WCols][4];
#pragma unroll
            for (int c = 0; c < WCols; ++c) FqlDecodeI8x4(w_cur[c], wf[c]);

            if (step + 1 < ntiles) {
                int ti_n = ti + 1;
                if (ti_n >= ntiles) ti_n -= ntiles;
                const int tn = ti_n << 7;
#pragma unroll
                for (int c = 0; c < WCols; ++c) {
                    w_cur[c] = *reinterpret_cast<const uint32_t*>(wp[c] + tn + lane * 4);
                }
            }

#pragma unroll
            for (int r = 0; r < MaxPass; ++r) {
                if (r < rr) {
                    const float4 xv = s_x[r][lane];
#pragma unroll
                    for (int c = 0; c < WCols; ++c) a[c][r] = fmaf(wf[c][0], xv.x, a[c][r]);
#pragma unroll
                    for (int c = 0; c < WCols; ++c) a[c][r] = fmaf(wf[c][1], xv.y, a[c][r]);
#pragma unroll
                    for (int c = 0; c < WCols; ++c) a[c][r] = fmaf(wf[c][2], xv.z, a[c][r]);
#pragma unroll
                    for (int c = 0; c < WCols; ++c) a[c][r] = fmaf(wf[c][3], xv.w, a[c][r]);
                }
            }
            __syncthreads();
        }

        float sr_v[WCols];
#pragma unroll
        for (int c = 0; c < WCols; ++c) sr_v[c] = valid[c] ? __half2float(s_row[col0 + c]) : 0.0f;
#pragma unroll
        for (int r = 0; r < MaxPass; ++r) {
            if (r < rr) {
                float vv[WCols];
#pragma unroll
                for (int c = 0; c < WCols; ++c) vv[c] = tf_ds_wave_sum(a[c][r]);
                if (lane == 0) {
                    float* dst = y + static_cast<int64_t>(r0 + r) * ldy + col0;
#pragma unroll
                    for (int c = 0; c < WCols; ++c) {
                        if (valid[c]) dst[c] = vv[c] * sr_v[c];
                    }
                }
            }
        }
    }
}
