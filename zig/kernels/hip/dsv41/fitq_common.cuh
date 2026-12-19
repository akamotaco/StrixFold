/* Shared gfx1151 (wave32) device primitives for FITQ, FP8, and dense HIP kernels.
 * Included by fitq_linear.hip, fitq_moe.hip, dense.hip, and fp8.hip.
 * Tracked as a build input in zig/build/hip_dsv41.zig. */
#ifndef TF_DS_HIP_FITQ_COMMON_CUH
#define TF_DS_HIP_FITQ_COMMON_CUH

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__)
#if (defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || \
    (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32))
#error "dsv41 FITQ/FP8/dense HIP kernels require wave32 execution (AMD gfx11)."
#endif
#endif

using tf_ds_i32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using tf_ds_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using tf_ds_u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using tf_ds_u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using tf_ds_f32x4_t = float __attribute__((ext_vector_type(4)));

#if defined(__HIP_DEVICE_COMPILE__)
template <typename T>
using tf_ds_gptr_t = T __attribute__((address_space(1)))*;
template <typename T>
using tf_ds_cgptr_t = const T __attribute__((address_space(1)))*;
#else
template <typename T>
using tf_ds_gptr_t = T*;
template <typename T>
using tf_ds_cgptr_t = const T*;
#endif

template <typename T>
static __device__ __forceinline__ tf_ds_cgptr_t<T> tf_ds_gconst(uint64_t addr) {
    return reinterpret_cast<tf_ds_cgptr_t<T>>(static_cast<uintptr_t>(addr));
}

template <typename T>
static __device__ __forceinline__ tf_ds_gptr_t<T> tf_ds_gmut(uint64_t addr) {
    return reinterpret_cast<tf_ds_gptr_t<T>>(static_cast<uintptr_t>(addr));
}

static __device__ __forceinline__ float tf_ds_readfirstlane_f32(float v) {
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
}

static __device__ __forceinline__ tf_ds_i32x8_t tf_ds_wmma_i8(
    tf_ds_i32x4_t a, tf_ds_i32x4_t b, tf_ds_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

static __device__ __forceinline__ int32_t tf_ds_sdot4(uint32_t q_s8, uint32_t a_s8, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(q_s8), true,
                                   static_cast<int32_t>(a_s8), acc, false);
}

static __device__ __forceinline__ uint32_t tf_ds_xor_lane16_u32(uint32_t v) {
    const int x = static_cast<int>(v);
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false));
}

template <int M>
static __device__ __forceinline__ float tf_ds_xor_lane_f32(float v) {
    const int x = __float_as_int(v);
    if constexpr (M == 16) {
        return __int_as_float(
            __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false));
    } else {
        return __int_as_float(
            __builtin_amdgcn_update_dpp(0, x, 0x160 + M, 0xF, 0xF, false));
    }
}

template <int M>
static __device__ __forceinline__ void tf_ds_wht_stage(float v[4], int lane) {
    const float sign = (lane & M) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = fmaf(v[i], sign, tf_ds_xor_lane_f32<M>(v[i]));
}

static __device__ __forceinline__ void tf_ds_wht64(float v[4]) {
    const int lane = threadIdx.x & 31;
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    tf_ds_wht_stage<1>(v, lane);
    tf_ds_wht_stage<2>(v, lane);
    tf_ds_wht_stage<4>(v, lane);
    tf_ds_wht_stage<8>(v, lane);
}

static __device__ __forceinline__ void tf_ds_wht128(float v[4]) {
    tf_ds_wht64(v);
    tf_ds_wht_stage<16>(v, threadIdx.x & 31);
}

template <typename SignsPtr>
static __device__ __forceinline__ void tf_ds_unrotate_out128_wave(
    float* __restrict__ y, SignsPtr out_signs, uint32_t row_base, int lane) {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    float v[4];
    const float4 fv = reinterpret_cast<const float4*>(y)[lane];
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
    reinterpret_cast<float4*>(y)[lane] = make_float4(v[0], v[1], v[2], v[3]);
}

static __device__ __forceinline__ void tf_ds_load_bf16x4(const uint16_t* p, float out[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    out[0] = __uint_as_float(raw.x << 16);
    out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    out[2] = __uint_as_float(raw.y << 16);
    out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
}

#if defined(__HIP_DEVICE_COMPILE__)
static __device__ __forceinline__ void tf_ds_load_bf16x4(tf_ds_cgptr_t<uint16_t> p, float out[4]) {
    const tf_ds_u32x2_t raw = *reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(p);
    out[0] = __uint_as_float(raw.x << 16);
    out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    out[2] = __uint_as_float(raw.y << 16);
    out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
}
#endif

static __device__ __forceinline__ float tf_ds_wave_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

static __device__ __forceinline__ float tf_ds_act_swiglu_clamp(float g, float u, float limit) {
    if (limit > 0.0f) {
        u = u < -limit ? -limit : (u > limit ? limit : u);
        g = g > limit ? limit : g;
    }
    return (g / (1.0f + expf(-g))) * u;
}

#endif
