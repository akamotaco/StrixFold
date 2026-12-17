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

#if defined(__HIP_DEVICE_COMPILE__)
#if (defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || \
    (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32))
#error "fitq_linear.hip requires wave32 execution (AMD gfx11)."
#endif
#endif

using fql_i32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using fql_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __constant__ uint32_t kFqlK0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ __constant__ uint32_t kFqlK1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

static __device__ __forceinline__ fql_i32x8_t FqlWmmaI8(fql_i32x4_t a, fql_i32x4_t b, fql_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

static __device__ __forceinline__ int32_t FqlSdot4(uint32_t q_s8, uint32_t a_s8, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(q_s8), true, static_cast<int32_t>(a_s8), acc, false);
}

template <int M>
static __device__ __forceinline__ float FqlXorLane(float v) {
    const int x = __float_as_int(v);
    if constexpr (M == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false));
    } else {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, x, 0x160 + M, 0xF, 0xF, false));
    }
}

template <int M>
static __device__ __forceinline__ void FqlWhtStage(float v[4], int lane) {
    const float sign = (lane & M) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = fmaf(v[i], sign, FqlXorLane<M>(v[i]));
}

static __device__ __forceinline__ void FqlWht128(float v[4]) {
    const int lane = threadIdx.x & 31;
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    FqlWhtStage<1>(v, lane);
    FqlWhtStage<2>(v, lane);
    FqlWhtStage<4>(v, lane);
    FqlWhtStage<8>(v, lane);
    FqlWhtStage<16>(v, lane);
}

static __device__ __forceinline__ void FqlUnrotateOut128Wave(
    float* __restrict__ y, const uint32_t* __restrict__ out_signs, uint32_t row_base, int lane) {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    float v[4];
    const float4 fv = reinterpret_cast<const float4*>(y)[lane];
    v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
    FqlWht128(v);
    const uint32_t idx0 = row_base + static_cast<uint32_t>(lane) * 4u;
    const uint32_t sw = out_signs[idx0 >> 5];
    const uint32_t sb = idx0 & 31u;
    v[0] *= ((sw >> (sb + 0u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[1] *= ((sw >> (sb + 1u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[2] *= ((sw >> (sb + 2u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[3] *= ((sw >> (sb + 3u)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    reinterpret_cast<float4*>(y)[lane] = make_float4(v[0], v[1], v[2], v[3]);
}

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

static __device__ __forceinline__ void FqlLoadBf16x4(const uint16_t* p, float out[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    out[0] = __uint_as_float(raw.x << 16);
    out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    out[2] = __uint_as_float(raw.y << 16);
    out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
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
            FqlLoadBf16x4(x_row + col0, v);
            const uint32_t sw = sign_in[col0 >> 5];
            const uint32_t sb = col0 & 31u;
            v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
            v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
            v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
            v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
            FqlWht128(v);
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
            FqlLoadBf16x4(x_row + col_lo, a);
            FqlLoadBf16x4(x_row + col_hi, bv);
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
            FqlWht128(a);
            FqlWht128(bv);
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
        FqlLoadBf16x4(x_row + col0, v);
        const uint32_t sw = sign_in[col0 >> 5];
        const uint32_t sb = col0 & 31u;
        v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
        v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
        v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
        v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
        FqlWht128(v);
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

    const uint32_t slot = g * static_cast<uint32_t>(rows) + row;
    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    int8_t* dst = act_i8 + static_cast<uint64_t>(slot) * 4096ULL + base;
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
        FqlLoadBf16x4(x_row + col0, v);
        const uint32_t sw = sign_in[col0 >> 5];
        const uint32_t sb = col0 & 31u;
        v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
        v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
        v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
        v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
        FqlWht128(v);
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
 * 5. Decode t4 Linear GEMV (128 rows/block, KSplit=4, Block=512, Pass=4, K-staggered!)
 * Supports K <= 4096 (MaxKWords=1024, 16 KB LDS for 4 rows), BF16 or FP32 out, row-invariant!
 * Grid: (N / 128, 1, 1), Block: 512.
 * ============================================================================ */
template <bool OutBf16>
static __device__ void tf_ds_fitq_lin_dec_t4_body(
    const uint32_t* __restrict__ streams, const __half* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t n, int32_t k, int32_t rows, int64_t ldy,
    float unit, float c_shift, int32_t accumulate, uint32_t blk_id, uint32_t out_col_base) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row_local = tid & 127;
    const uint32_t ks = static_cast<uint32_t>(tid >> 7);  // 0..3
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;
    const uint32_t k_words = static_cast<uint32_t>(k) >> 2;
    const uint32_t ti = blk_id * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = tid & 16;

    __shared__ union {
        uint32_t s_a[4][1024];
        struct {
            float y[4][128];
            int32_t tmp[3][4][128];
        } ep;
    } sh;

    const float sr_v = __half2float(s_row[blk_id * 128u + static_cast<uint32_t>(row_local)]);
    const uint32_t* row_tiles = streams + static_cast<uint64_t>(ti) * nt_k * 32ULL;
    // K-staggered start across blocks breaks 32 KB (K=4096) power-of-2 channel conflicts!
    const uint32_t tj_start = (blk_id * 3u) % nt_k;

    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int rr = min(4, rows - r0);
        for (int i = 0; i < rr; ++i) {
            const uint32_t* a_src = reinterpret_cast<const uint32_t*>(act_i8 + static_cast<uint64_t>(r0 + i) * k);
            for (uint32_t j = static_cast<uint32_t>(tid); j < k_words; j += 512u) sh.s_a[i][j] = a_src[j];
        }
        __syncthreads();

        int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        const uint32_t n_steps = (nt_k + 3u - ks) >> 2;
        for (uint32_t s = 0; s < n_steps; ++s) {
            uint32_t tj = tj_start + ks + s * 4u;
            if (tj >= nt_k) tj -= nt_k;
            const uint32_t* wptr = row_tiles + static_cast<uint64_t>(tj) * 32ULL;
            const uint32_t w0 = wptr[r_in_tile];
            const uint32_t w1 = wptr[16 + r_in_tile];
            uint32_t q[4];
            FqlDecodeTileT4(w0, w1, r_in_tile, half_base, q);
            {
                const uint4 a = reinterpret_cast<const uint4*>(sh.s_a[0])[tj];
                acc0 = FqlSdot4(q[0], a.x, acc0);
                acc0 = FqlSdot4(q[1], a.y, acc0);
                acc0 = FqlSdot4(q[2], a.z, acc0);
                acc0 = FqlSdot4(q[3], a.w, acc0);
            }
            if (rr > 1) {
                const uint4 a = reinterpret_cast<const uint4*>(sh.s_a[1])[tj];
                acc1 = FqlSdot4(q[0], a.x, acc1);
                acc1 = FqlSdot4(q[1], a.y, acc1);
                acc1 = FqlSdot4(q[2], a.z, acc1);
                acc1 = FqlSdot4(q[3], a.w, acc1);
            }
            if (rr > 2) {
                const uint4 a = reinterpret_cast<const uint4*>(sh.s_a[2])[tj];
                acc2 = FqlSdot4(q[0], a.x, acc2);
                acc2 = FqlSdot4(q[1], a.y, acc2);
                acc2 = FqlSdot4(q[2], a.z, acc2);
                acc2 = FqlSdot4(q[3], a.w, acc2);
            }
            if (rr > 3) {
                const uint4 a = reinterpret_cast<const uint4*>(sh.s_a[3])[tj];
                acc3 = FqlSdot4(q[0], a.x, acc3);
                acc3 = FqlSdot4(q[1], a.y, acc3);
                acc3 = FqlSdot4(q[2], a.z, acc3);
                acc3 = FqlSdot4(q[3], a.w, acc3);
            }
        }
        __syncthreads();

        const int32_t accs[4] = {acc0, acc1, acc2, acc3};
        if (ks > 0u) {
            for (int i = 0; i < rr; ++i) sh.ep.tmp[ks - 1u][i][row_local] = accs[i];
        }
        __syncthreads();
        if (ks == 0u) {
            for (int i = 0; i < rr; ++i) {
                const float tot = static_cast<float>(
                    accs[i] + sh.ep.tmp[0][i][row_local] + sh.ep.tmp[1][i][row_local] + sh.ep.tmp[2][i][row_local]);
                const float sc = act_scale[r0 + i] * unit;
                const float ct = c_shift * static_cast<float>(act_sum[r0 + i]);
                sh.ep.y[i][row_local] = (tot - ct) * sc * sr_v;
            }
        }
        __syncthreads();

        if (wave < rr) {
            FqlUnrotateOut128Wave(sh.ep.y[wave], out_signs, blk_id * 128u, lane);
        }
        __syncthreads();

        const int total_out = rr * 128;
        if (tid < total_out) {
            const int dmi = tid >> 7;
            const int r = tid & 127;
            const uint32_t col = out_col_base + blk_id * 128u + static_cast<uint32_t>(r);
            if (col < static_cast<uint32_t>(out_col_base + n)) {
                const float v = sh.ep.y[dmi][r];
                if constexpr (OutBf16) {
                    reinterpret_cast<__hip_bfloat16*>(y)[static_cast<uint64_t>(r0 + dmi) * ldy + col] = __float2bfloat16(v);
                } else {
                    float* dst = reinterpret_cast<float*>(y) + static_cast<uint64_t>(r0 + dmi) * ldy + col;
                    *dst = accumulate ? (*dst + v) : v;
                }
            }
        }
        if (r0 + 4 < rows) __syncthreads();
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
 * 7. Prefill t4 INT8-WMMA GEMM: BM=64 tokens, BN=128 rows, BK=128 (8 tiles), Block=256 (8 waves)
 * Grid: (((m + 63)/64) * (n / 128), 1, 1), Block: 256. 8 KB LDS, 0 register spills!
 * ============================================================================ */
static constexpr uint32_t kFqlPreBkTiles = 8u;

template <bool OutBf16>
static __device__ void tf_ds_fitq_lin_pre_t4_body(
    const uint32_t* __restrict__ streams, const __half* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale, const int32_t* __restrict__ act_sum,
    void* __restrict__ y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift, int32_t accumulate, uint32_t out_col_base) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;       // 0..7 (each wave owns 16 output rows)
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
    const int live_tok_tiles = (m_rows + 15) >> 4;
    const uint32_t nt_k = static_cast<uint32_t>(k) >> 4;

    union SharedPre {
        fql_i32x4_t b[kFqlPreBkTiles][4][16];  // 8 * 4 * 16 * 16 B = 8192 B
        float epi[8][128];                      // 4096 B
    };
    __shared__ SharedPre sh;
    __shared__ float s_sc[64];
    __shared__ float s_ct[64];
    __shared__ float s_sr[128];

    if (tid < 64) {
        if (tid < m_rows) {
            s_sc[tid] = act_scale[row0 + tid] * unit;
            s_ct[tid] = c_shift * static_cast<float>(act_sum[row0 + tid]);
        } else {
            s_sc[tid] = 0.0f;
            s_ct[tid] = 0.0f;
        }
    }
    if (tid < 128) {
        s_sr[tid] = __half2float(s_row[static_cast<uint32_t>(tile_n) * 128u + static_cast<uint32_t>(tid)]);
    }
    __syncthreads();

    const uint32_t ti = static_cast<uint32_t>(tile_n) * 8u + static_cast<uint32_t>(wave);
    const uint32_t* row_tiles = streams + static_cast<uint64_t>(ti) * nt_k * 32ULL;

    fql_i32x8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const fql_i32x4_t* act_v4 = reinterpret_cast<const fql_i32x4_t*>(act_i8);
    const uint32_t live_m_pad = static_cast<uint32_t>(live_tok_tiles) * 16u;
    const uint32_t n_chunks = (nt_k + kFqlPreBkTiles - 1u) / kFqlPreBkTiles;
    const uint32_t chunk_start = (static_cast<uint32_t>(bid) * 5u) % n_chunks;

    for (uint32_t cs = 0; cs < n_chunks; ++cs) {
        uint32_t ci = chunk_start + cs;
        if (ci >= n_chunks) ci -= n_chunks;
        const uint32_t tj0 = ci * kFqlPreBkTiles;
        const uint32_t n_tj = min(kFqlPreBkTiles, nt_k - tj0);
        // 256 threads load up to 64 * 8 = 512 int32x4_t (2 loads/thread)
#pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            const uint32_t idx = pass * 256u + static_cast<uint32_t>(tid);
            const uint32_t rm = idx >> 3;   // 0..63
            const uint32_t dt = idx & 7u;   // 0..7
            if (rm < live_m_pad && dt < n_tj) {
                sh.b[dt][rm >> 4][rm & 15u] =
                    (static_cast<int>(rm) < m_rows)
                        ? act_v4[static_cast<uint64_t>(row0 + static_cast<int>(rm)) * nt_k + tj0 + dt]
                        : fql_i32x4_t{0, 0, 0, 0};
            }
        }
        __syncthreads();

        for (uint32_t dt = 0; dt < n_tj; ++dt) {
            const uint32_t* wptr = row_tiles + static_cast<uint64_t>(tj0 + dt) * 32ULL;
            const uint32_t w0 = wptr[sub_lane];
            const uint32_t w1 = wptr[16 + sub_lane];
            uint32_t q[4];
            FqlDecodeTileT4(w0, w1, sub_lane, half_base, q);
            fql_i32x4_t a_frag = {
                static_cast<int>(q[0]), static_cast<int>(q[1]),
                static_cast<int>(q[2]), static_cast<int>(q[3])};
            if (live_tok_tiles >= 1) acc[0] = FqlWmmaI8(a_frag, sh.b[dt][0][sub_lane], acc[0]);
            if (live_tok_tiles >= 2) acc[1] = FqlWmmaI8(a_frag, sh.b[dt][1][sub_lane], acc[1]);
            if (live_tok_tiles >= 3) acc[2] = FqlWmmaI8(a_frag, sh.b[dt][2][sub_lane], acc[2]);
            if (live_tok_tiles >= 4) acc[3] = FqlWmmaI8(a_frag, sh.b[dt][3][sub_lane], acc[3]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= live_tok_tiles) break;
#pragma unroll
        for (int half_t = 0; half_t < 2; ++half_t) {
            const int tok_group = j * 16 + half_t * 8;
            if (tok_group >= m_rows) break;
            const int n_grp = min(8, m_rows - tok_group);
            const int dm = sub_lane - half_t * 8;
            if (dm >= 0 && dm < n_grp) {
                const float sc = s_sc[tok_group + dm];
                const float ct = s_ct[tok_group + dm];
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int rl = wave * 16 + 2 * l + half_id;
                    sh.epi[dm][rl] = (static_cast<float>(acc[j][l]) - ct) * sc * s_sr[rl];
                }
            }
            __syncthreads();
            if (wave < n_grp) {
                FqlUnrotateOut128Wave(sh.epi[wave], out_signs, static_cast<uint32_t>(tile_n) * 128u, lane);
            }
            __syncthreads();
            const int total_out = n_grp * 128;
            for (int idx = tid; idx < total_out; idx += 256) {
                const int dmi = idx >> 7;
                const int rl = idx & 127;
                const uint32_t col = out_col_base + static_cast<uint32_t>(tile_n) * 128u + static_cast<uint32_t>(rl);
                const float v = sh.epi[dmi][rl];
                if constexpr (OutBf16) {
                    reinterpret_cast<__hip_bfloat16*>(y)[static_cast<uint64_t>(row0 + tok_group + dmi) * ldy + col] =
                        __float2bfloat16(v);
                } else {
                    float* dst = reinterpret_cast<float*>(y) + static_cast<uint64_t>(row0 + tok_group + dmi) * ldy + col;
                    *dst = accumulate ? (*dst + v) : v;
                }
            }
            if (tok_group + 8 < m_rows) __syncthreads();
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_lin_pre_t4_f32(
    const uint32_t* streams, const __half* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    float* y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift, int32_t accumulate) {
    tf_ds_fitq_lin_pre_t4_body<false>(streams, s_row, out_signs, act_i8, act_scale, act_sum,
                                      y, m, n, k, ldy, unit, c_shift, accumulate, 0u);
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_lin_pre_t4_bf16(
    const uint32_t* streams, const __half* s_row, const uint32_t* out_signs,
    const int8_t* act_i8, const float* act_scale, const int32_t* act_sum,
    __hip_bfloat16* y, int32_t m, int32_t n, int32_t k, int64_t ldy,
    float unit, float c_shift) {
    tf_ds_fitq_lin_pre_t4_body<true>(streams, s_row, out_signs, act_i8, act_scale, act_sum,
                                     y, m, n, k, ldy, unit, c_shift, 0, 0u);
}

/* ============================================================================
 * 8. Native plain8 LM Head GEMV: signed int8 q8 [N, 5120] x FP32 x_rot [rows, 5120] -> FP32 y [rows, N]
 * WCols=2 (16 cols/block), Pass=4, K-staggered uint4 loads (16 i8/lane = 512 elem/tile, 10 tiles/row).
 * Grid: ((N + 15) / 16, 1, 1), Block: 256. Zero activation quantization error, ~2x faster than BF16!
 * ============================================================================ */
static __device__ __forceinline__ float FqlDotI8x4F32(uint32_t w4, float4 x4, float acc) {
    const int32_t s = static_cast<int32_t>(w4);
    const float w0 = static_cast<float>((s << 24) >> 24);
    const float w1 = static_cast<float>((s << 16) >> 24);
    const float w2 = static_cast<float>((s << 8) >> 24);
    const float w3 = static_cast<float>(s >> 24);
    acc = fmaf(w0, x4.x, acc);
    acc = fmaf(w1, x4.y, acc);
    acc = fmaf(w2, x4.z, acc);
    acc = fmaf(w3, x4.w, acc);
    return acc;
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_head_plain8(
    const int8_t* __restrict__ q8, const __half* __restrict__ s_row,
    const float* __restrict__ x_rot, float* __restrict__ y,
    int32_t k, int32_t n, int32_t rows, int64_t ldy) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int wid = blockIdx.x * 8 + wave;
    const int c0 = wid * 2;
    if (c0 >= n) return;
    const int c1 = min(c0 + 1, n - 1);
    const int8_t* wp0 = q8 + static_cast<int64_t>(c0) * k;
    const int8_t* wp1 = q8 + static_cast<int64_t>(c1) * k;
    const float sr0 = __half2float(s_row[c0]);
    const float sr1 = __half2float(s_row[c1]);

    const int ntiles = k >> 9;  // k / 512 (10 for 5120)
    const int t0 = (wid * 3) % (ntiles > 0 ? ntiles : 1);

    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int rr = min(4, rows - r0);
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int step = 0; step < ntiles; ++step) {
            int ti = t0 + step;
            if (ti >= ntiles) ti -= ntiles;
            const int t = ti << 9;  // ti * 512
            const uint4 wv0 = *reinterpret_cast<const uint4*>(wp0 + t + lane * 16);
            const uint4 wv1 = *reinterpret_cast<const uint4*>(wp1 + t + lane * 16);
            for (int r = 0; r < rr; ++r) {
                const float4* xp = reinterpret_cast<const float4*>(x_rot + static_cast<int64_t>(r0 + r) * k + t + lane * 16);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                a0[r] = FqlDotI8x4F32(wv0.x, x0, a0[r]);
                a0[r] = FqlDotI8x4F32(wv0.y, x1, a0[r]);
                a0[r] = FqlDotI8x4F32(wv0.z, x2, a0[r]);
                a0[r] = FqlDotI8x4F32(wv0.w, x3, a0[r]);
                a1[r] = FqlDotI8x4F32(wv1.x, x0, a1[r]);
                a1[r] = FqlDotI8x4F32(wv1.y, x1, a1[r]);
                a1[r] = FqlDotI8x4F32(wv1.z, x2, a1[r]);
                a1[r] = FqlDotI8x4F32(wv1.w, x3, a1[r]);
            }
        }
        for (int r = 0; r < rr; ++r) {
            float v0 = a0[r];
            v0 += __shfl_xor(v0, 16); v0 += __shfl_xor(v0, 8); v0 += __shfl_xor(v0, 4); v0 += __shfl_xor(v0, 2); v0 += __shfl_xor(v0, 1);
            float v1 = a1[r];
            v1 += __shfl_xor(v1, 16); v1 += __shfl_xor(v1, 8); v1 += __shfl_xor(v1, 4); v1 += __shfl_xor(v1, 2); v1 += __shfl_xor(v1, 1);
            if (lane == 0) {
                y[static_cast<int64_t>(r0 + r) * ldy + c0] = v0 * sr0;
                if (c0 + 1 < n) y[static_cast<int64_t>(r0 + r) * ldy + c0 + 1] = v1 * sr1;
            }
        }
    }
}
