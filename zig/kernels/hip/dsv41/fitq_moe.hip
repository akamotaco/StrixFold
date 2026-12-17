/* FITQ EP=2 routed MoE kernels for DeepSeek-V4.1 on AMD gfx1151 (wave32).
 * Ported from akamotaco/gufo_win (fitq_common/rocm/{trellis_gfx11,rotate_quant,moe_decode,moe_prefill}.cuh),
 * specialized for FITQ v1.0 t3 (Code=2, W=24, c_shift=-421/256), K_gu=5120 (rot_in=1024 shared),
 * K_down=2304 (rot_in=128 per-expert), rot_out=128, ActSwiGluClamp10 (swiglu_limit=10.0), and EP=2 local
 * expert compaction so both decode (HIP-graph capturable, zero host sync) and prefill (WMMA_I8) execute
 * exclusively on the local rank's expert slice [expert_lo, expert_lo + e_local).
 */
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include "abi.h"

#if defined(__HIP_DEVICE_COMPILE__)
#if (defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)) || \
    (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32))
#error "fitq_moe.hip requires wave32 execution (AMD gfx11)."
#endif
#endif

namespace {

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __constant__ uint32_t kSyavK[4] = {
    0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b, int32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

__device__ __forceinline__ int32_t Sdot4(uint32_t q_s8, uint32_t a_s8, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(q_s8), true,
                                   static_cast<int32_t>(a_s8), acc, false);
}

__device__ __forceinline__ uint32_t XorLane16U32(uint32_t v) {
    const int x = static_cast<int>(v);
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false));
}

template <int M>
__device__ __forceinline__ float XorLaneF32(float v) {
    const int x = __float_as_int(v);
    if constexpr (M == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(
            x, x, 0x76543210u, 0xFEDCBA98u, false, false));
    } else {
        return __int_as_float(
            __builtin_amdgcn_update_dpp(0, x, 0x160 + M, 0xF, 0xF, false));
    }
}

template <int M>
__device__ __forceinline__ void WhtStage(float v[4], int lane) {
    const float sign = (lane & M) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = fmaf(v[i], sign, XorLaneF32<M>(v[i]));
}

__device__ __forceinline__ void Wht64(float v[4]) {
    const int lane = threadIdx.x & 31;
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    WhtStage<1>(v, lane);
    WhtStage<2>(v, lane);
    WhtStage<4>(v, lane);
    WhtStage<8>(v, lane);
}

__device__ __forceinline__ void Wht128(float v[4]) {
    Wht64(v);
    WhtStage<16>(v, threadIdx.x & 31);
}

__device__ __forceinline__ void UnrotateOut128Wave(
    float* __restrict__ s_buf, const uint32_t* __restrict__ out_signs,
    uint32_t row_base, int lane) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = s_buf[lane * 4 + i];
    const float inv_sqrt = 0.08838834764831844f; // 1 / sqrt(128)
    Wht128(v);
    const uint32_t col0 = row_base + static_cast<uint32_t>(lane) * 4u;
    const uint32_t sw = out_signs[col0 >> 5];
    const uint32_t sb = col0 & 31u;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] *= ((sw >> (sb + static_cast<uint32_t>(i))) & 1u) ? -inv_sqrt : inv_sqrt;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        s_buf[lane * 4 + i] = v[i];
}

__device__ __forceinline__ float ActSwiGluClamp(float g, float u, float limit) {
    if (limit > 0.0f) {
        u = u < -limit ? -limit : (u > limit ? limit : u);
        g = g > limit ? limit : g;
    }
    return (g / (1.0f + expf(-g))) * u;
}

/* ---- FITQ t3 (Code=2, W=24) wave32 half-wave tile loader & decoder ---- */

struct TileWordsT3 {
    uint32_t w0;
    uint32_t w1;
};

__device__ __forceinline__ uint32_t ShflTile(uint32_t v, int src_r, int half_base) {
    return __shfl(v, half_base | src_r, 32);
}

__device__ __forceinline__ uint32_t Fetch24(uint32_t u0, uint32_t u1, int idx, int half_base) {
    const uint32_t v0 = ShflTile(u0, idx & 15, half_base);
    const uint32_t v1 = ShflTile(u1, idx & 7, half_base);
    return (idx < 16) ? v0 : v1;
}

__device__ __forceinline__ uint32_t DevSyav(uint32_t x, int phase) {
    const uint32_t r1 = x * kSyavK[phase];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4)) + r1;
}

__device__ __forceinline__ TileWordsT3 LoadTileT3(const uint32_t* __restrict__ w, int r) {
    TileWordsT3 t;
    t.w0 = w[r];
    t.w1 = (r < 8) ? w[16 + r] : 0u;
    return t;
}

__device__ __forceinline__ void DecodeTileT3(const TileWordsT3& t, int r, int half_base, uint32_t q_out[4]) {
    const int g = r >> 1;
    const bool odd = (r & 1) != 0;
    const int ia = odd ? (3 * g) : ((g == 0) ? 23 : (3 * g - 1));
    const int ib = odd ? (3 * g + 1) : (3 * g);
    const int ic = odd ? (3 * g + 2) : (3 * g + 1);
    const uint32_t a = Fetch24(t.w0, t.w1, ia, half_base);
    const uint32_t b = Fetch24(t.w0, t.w1, ib, half_base);
    const uint32_t c = Fetch24(t.w0, t.w1, ic, half_base);
    uint32_t xs[4];
    if (!odd) {
        xs[0] = (a << 12) | (b >> 20);
        xs[1] = (a << 24) | (b >> 8);
        xs[2] = (b << 4) | (c >> 28);
        xs[3] = (b << 16) | (c >> 16);
    } else {
        xs[0] = (a << 28) | (b >> 4);
        xs[1] = (b << 8) | (c >> 24);
        xs[2] = (b << 20) | (c >> 12);
        xs[3] = c;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
        q_out[s] = DevSyav(xs[s], s) ^ 0x80808080u;
}

template <int MaxGroup, int MaxKWords>
__device__ __forceinline__ void AccumulateRowGroupedT3(
    const uint32_t* __restrict__ expert_streams,
    const uint32_t s_a[MaxGroup][MaxKWords], int m, uint32_t ti,
    int r, int half_base, uint32_t nt_k, uint32_t tj_start,
    uint32_t tj_stride, int32_t acc[MaxGroup]) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) acc[i] = 0;
    if (tj_start >= nt_k) return;

    const auto dot_group = [&](const uint32_t q[4], uint32_t tj) {
        if (m == 1) {
            const uint4 a0 = reinterpret_cast<const uint4*>(s_a[0])[tj];
            acc[0] = Sdot4(q[0], a0.x, acc[0]);
            acc[0] = Sdot4(q[1], a0.y, acc[0]);
            acc[0] = Sdot4(q[2], a0.z, acc[0]);
            acc[0] = Sdot4(q[3], a0.w, acc[0]);
        } else if (m == 2) {
            const uint4 a0 = reinterpret_cast<const uint4*>(s_a[0])[tj];
            const uint4 a1 = reinterpret_cast<const uint4*>(s_a[1])[tj];
            acc[0] = Sdot4(q[0], a0.x, acc[0]);
            acc[1] = Sdot4(q[0], a1.x, acc[1]);
            acc[0] = Sdot4(q[1], a0.y, acc[0]);
            acc[1] = Sdot4(q[1], a1.y, acc[1]);
            acc[0] = Sdot4(q[2], a0.z, acc[0]);
            acc[1] = Sdot4(q[2], a1.z, acc[1]);
            acc[0] = Sdot4(q[3], a0.w, acc[0]);
            acc[1] = Sdot4(q[3], a1.w, acc[1]);
        } else {
            uint4 a0[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                a0[i] = reinterpret_cast<const uint4*>(s_a[i < m ? i : 0])[tj];
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = Sdot4(q[0], a0[i].x, acc[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = Sdot4(q[1], a0[i].y, acc[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = Sdot4(q[2], a0[i].z, acc[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = Sdot4(q[3], a0[i].w, acc[i]);
        }
    };

    constexpr uint64_t kW = 24ULL;
    const uint64_t row_tile_base = static_cast<uint64_t>(ti) * nt_k;
    const uint64_t stride_w = static_cast<uint64_t>(tj_stride) * kW;
    const uint32_t* tw = expert_streams + (row_tile_base + tj_start) * kW;
    TileWordsT3 cur = LoadTileT3(tw, r);
#pragma clang loop unroll(disable)
    for (uint32_t tj = tj_start; tj < nt_k; tj += tj_stride) {
        const uint32_t* tw_next = (tj + tj_stride < nt_k) ? (tw + stride_w) : tw;
        const TileWordsT3 nxt = LoadTileT3(tw_next, r);
        __builtin_amdgcn_sched_barrier(0);
        uint32_t q[4];
        DecodeTileT3(cur, r, half_base, q);
        dot_group(q, tj);
        tw = tw_next;
        cur = nxt;
    }
}

constexpr uint32_t kPrefillTileRows = 64u;
constexpr uint32_t kPrefillBkTiles = 16u;

__device__ __forceinline__ void WmmaChunkT3(
    const uint32_t* __restrict__ expert_streams,
    const int32x4_t (&s_b)[kPrefillBkTiles][4][16], uint32_t ti,
    int sub_lane, int half_id, int half_base, uint32_t nt_k,
    uint32_t tj0, uint32_t n_tj, int live_tok_tiles, int32x8_t acc[4]) {
    constexpr uint64_t kW = 24ULL;
    const uint64_t row_base = static_cast<uint64_t>(ti) * nt_k + tj0;
    const uint32_t dt0_mine = (half_id == 0 || n_tj <= 1u) ? 0u : 1u;
    TileWordsT3 cur = LoadTileT3(expert_streams + (row_base + dt0_mine) * kW, sub_lane);
#pragma clang loop unroll(disable)
    for (uint32_t dt = 0; dt < n_tj; dt += 2u) {
        const bool has_pair = (dt + 1u < n_tj);
        uint32_t qm[4];
        DecodeTileT3(cur, sub_lane, half_base, qm);
        if (dt + 2u < n_tj) {
            const bool next_pair = (dt + 3u < n_tj);
            const uint32_t dt_next = (half_id == 0 || !next_pair) ? (dt + 2u) : (dt + 3u);
            cur = LoadTileT3(expert_streams + (row_base + dt_next) * kW, sub_lane);
        }
        uint32_t qo[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) qo[k] = XorLane16U32(qm[k]);
        int32x4_t a0, a1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            a0[k] = static_cast<int>(half_id == 0 ? qm[k] : qo[k]);
            a1[k] = static_cast<int>(half_id == 0 ? qo[k] : qm[k]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < live_tok_tiles) {
                acc[j] = WmmaI8(a0, s_b[dt][j][sub_lane], acc[j]);
                if (has_pair)
                    acc[j] = WmmaI8(a1, s_b[dt + 1u][j][sub_lane], acc[j]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

} // namespace

/* 1. Input Hadamard rot_in=1024 + dynamic A8 quantize on BF16 x [rows, 5120] (shared sign_in).
 * Grid: (rows, 1, 1), Block: 640 (20 waves = 5 groups of 128 threads, 1 group per 1024-block). */
extern "C" __global__ void __launch_bounds__(640) tf_ds_fitq_rot_quant_in_bf16(tf_ds_fitq_moe_args a) {
    const uint32_t row = blockIdx.x;
    if (row >= a.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk5 = tid >> 7;
    const int sub_wave = (tid >> 5) & 3;
    const int ltid = tid & 127;

    const uint16_t* x_row = reinterpret_cast<const uint16_t*>(a.x) + static_cast<uint64_t>(row) * a.ldx;
    const uint32_t* sig = reinterpret_cast<const uint32_t*>(a.gu_sign_in);

    __shared__ float s_x[5120];
    __shared__ float s_max[20];
    __shared__ int32_t s_sum[20];

    const uint32_t b1024 = static_cast<uint32_t>(blk5) * 1024u;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t s = static_cast<uint32_t>(it * 4 + sub_wave);
        const uint32_t col0 = b1024 + s * 128u + static_cast<uint32_t>(lane) * 4u;
        const uint2 raw = *reinterpret_cast<const uint2*>(x_row + col0);
        const uint32_t sw = sig[col0 >> 5];
        const uint32_t sb = col0 & 31u;
        float v[4];
        v[0] = __uint_as_float(raw.x << 16);
        v[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        v[2] = __uint_as_float(raw.y << 16);
        v[3] = __uint_as_float(raw.y & 0xFFFF0000u);
        v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
        v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
        v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
        v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
        Wht128(v);
        reinterpret_cast<float4*>(s_x)[col0 >> 2] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();

    const uint32_t base = b1024 + static_cast<uint32_t>(ltid);
    const float p0 = s_x[base + 0u];
    const float p1 = s_x[base + 128u];
    const float p2 = s_x[base + 256u];
    const float p3 = s_x[base + 384u];
    const float p4 = s_x[base + 512u];
    const float p5 = s_x[base + 640u];
    const float p6 = s_x[base + 768u];
    const float p7 = s_x[base + 896u];

    const float a0 = p0 + p1, a1 = p0 - p1;
    const float a2 = p2 + p3, a3 = p2 - p3;
    const float a4 = p4 + p5, a5 = p4 - p5;
    const float a6 = p6 + p7, a7 = p6 - p7;

    const float b0 = a0 + a2, b2 = a0 - a2;
    const float b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6;
    const float b5 = a5 + a7, b7 = a5 - a7;

    constexpr float kInvSqrt1024 = 0.03125f;
    float o[8];
    o[0] = (b0 + b4) * kInvSqrt1024;
    o[4] = (b0 - b4) * kInvSqrt1024;
    o[1] = (b1 + b5) * kInvSqrt1024;
    o[5] = (b1 - b5) * kInvSqrt1024;
    o[2] = (b2 + b6) * kInvSqrt1024;
    o[6] = (b2 - b6) * kInvSqrt1024;
    o[3] = (b3 + b7) * kInvSqrt1024;
    o[7] = (b3 - b7) * kInvSqrt1024;

    float local_max = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(o[k]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_max[wave] = local_max;
    __syncthreads();
    if (wave == 0) {
        float wm = (lane < 20) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_max[0] = fmaxf(wm, 1e-8f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    int8_t* dst = reinterpret_cast<int8_t*>(a.act_i8) + static_cast<uint64_t>(row) * 5120ULL + base;
    int32_t local_sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q = max(-127, min(127, __float2int_rn(o[k] * inv_s)));
        dst[static_cast<uint32_t>(k) * 128u] = static_cast<int8_t>(q);
        local_sum += q;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_xor(local_sum, off, 32);
    if (lane == 0) s_sum[wave] = local_sum;
    __syncthreads();
    if (wave == 0) {
        int32_t ws = (lane < 20) ? s_sum[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            reinterpret_cast<float*>(a.act_scale)[row] = amax / 127.0f;
            reinterpret_cast<int32_t*>(a.act_sum)[row] = ws;
        }
    }
}

/* 2. Mid Hadamard rot_in=128 + dynamic A8 quantize on compacted FP32 mid [total_active, inter] (per-expert sign_in).
 * Grid: (max_slots, 1, 1), Block: 288 (9 waves; 1 iter for TP2 inter=1152, 2 iters for EP2 inter=2304, zero WHT LDS). */
extern "C" __global__ void __launch_bounds__(288) tf_ds_fitq_rot_quant_mid_f32(tf_ds_fitq_moe_args a) {
    const uint32_t total_active = reinterpret_cast<const uint32_t*>(a.counters)[1];
    const uint32_t pos = blockIdx.x;
    if (pos >= total_active) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t inter = a.inter;
    const uint32_t n_blocks = inter >> 7;        // 9 for 1152, 18 for 2304
    const int n_it = static_cast<int>((n_blocks + 8u) / 9u);
    const uint32_t sig_stride = inter >> 5;      // 36 for 1152, 72 for 2304

    const int32_t le = reinterpret_cast<const int32_t*>(a.rows_expert)[pos];
    const float* x_row = reinterpret_cast<const float*>(a.mid) + static_cast<uint64_t>(pos) * inter;
    const uint32_t* sig = reinterpret_cast<const uint32_t*>(a.down_sign_in) + static_cast<uint64_t>(le) * sig_stride;

    __shared__ float s_max[9];
    __shared__ int32_t s_sum[9];

    constexpr float kInvSqrt128 = 0.08838834764831844f;
    float r_v[2][4];
    float local_max = 0.0f;
    for (int it = 0; it < n_it; ++it) {
        const uint32_t b = static_cast<uint32_t>(wave * n_it + it);
        if (b < n_blocks) {
            const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
            const float4 f = reinterpret_cast<const float4*>(x_row)[col0 >> 2];
            const uint32_t sw = sig[col0 >> 5];
            const uint32_t sb = col0 & 31u;
            float v[4];
            v[0] = ((sw >> (sb + 0u)) & 1u) ? -f.x : f.x;
            v[1] = ((sw >> (sb + 1u)) & 1u) ? -f.y : f.y;
            v[2] = ((sw >> (sb + 2u)) & 1u) ? -f.z : f.z;
            v[3] = ((sw >> (sb + 3u)) & 1u) ? -f.w : f.w;
            Wht128(v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float r = v[i] * kInvSqrt128;
                r_v[it][i] = r;
                local_max = fmaxf(local_max, fabsf(r));
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_max[wave] = local_max;
    __syncthreads();
    if (wave == 0) {
        float wm = (lane < 9) ? s_max[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_max[0] = fmaxf(wm, 1e-8f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
        reinterpret_cast<int8_t*>(a.act_i8) + static_cast<uint64_t>(pos) * inter);
    int32_t local_sum = 0;
    for (int it = 0; it < n_it; ++it) {
        const uint32_t b = static_cast<uint32_t>(wave * n_it + it);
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
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_xor(local_sum, off, 32);
    if (lane == 0) s_sum[wave] = local_sum;
    __syncthreads();
    if (wave == 0) {
        int32_t ws = (lane < 9) ? s_sum[lane] : 0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            ws += __shfl_xor(ws, off, 32);
        if (lane == 0) {
            reinterpret_cast<float*>(a.act_scale)[pos] = amax / 127.0f;
            reinterpret_cast<int32_t*>(a.act_sum)[pos] = ws;
        }
    }
}

/* 3. Decode Routing & Compaction (max e_local <= 512: supports EP2=192 and TP2=384).
 * Grid: (1, 1, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_decode_route(tf_ds_fitq_moe_args a) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t total_slots = a.rows * a.top_k;
    const int32_t* pick = reinterpret_cast<const int32_t*>(a.pick);
    int32_t* rows_token = reinterpret_cast<int32_t*>(a.rows_token);
    int32_t* rows_expert = reinterpret_cast<int32_t*>(a.rows_expert);
    int32_t* slot_to_pos = reinterpret_cast<int32_t*>(a.slot_to_pos);
    uint2* groups = reinterpret_cast<uint2*>(a.groups);
    uint32_t* counters = reinterpret_cast<uint32_t*>(a.counters);

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_g[16];

    s_cnt[tid] = 0u;
    __syncthreads();

    for (uint32_t s = static_cast<uint32_t>(tid); s < total_slots; s += 512u) {
        slot_to_pos[s] = -1;
        const uint32_t r = s / a.top_k;
        const uint32_t k = s - r * a.top_k;
        const int32_t le = pick[r * a.pick_stride + k] - static_cast<int32_t>(a.expert_lo);
        if (le >= 0 && static_cast<uint32_t>(le) < a.e_local)
            atomicAdd(&s_cnt[le], 1u);
    }
    __syncthreads();

    const uint32_t cnt = (static_cast<uint32_t>(tid) < a.e_local) ? s_cnt[tid] : 0u;
    const uint32_t ng = (cnt > 0u) ? ((cnt + a.max_group - 1u) / a.max_group) : 0u;

    uint32_t scan_c = cnt;
    uint32_t scan_g = ng;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up_c = __shfl_up(scan_c, off, 32);
        const uint32_t up_g = __shfl_up(scan_g, off, 32);
        if (lane >= off) {
            scan_c += up_c;
            scan_g += up_g;
        }
    }
    if (lane == 31) {
        s_wave_c[wave] = scan_c;
        s_wave_g[wave] = scan_g;
    }
    __syncthreads();

    if (wave == 0) {
        uint32_t wc = (lane < 16) ? s_wave_c[lane] : 0u;
        uint32_t wg = (lane < 16) ? s_wave_g[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t up_c = __shfl_up(wc, off, 32);
            const uint32_t up_g = __shfl_up(wg, off, 32);
            if (lane >= off) {
                wc += up_c;
                wg += up_g;
            }
        }
        if (lane < 16) {
            s_wave_c[lane] = wc;
            s_wave_g[lane] = wg;
        }
    }
    __syncthreads();

    const uint32_t c_excl = ((wave > 0) ? s_wave_c[wave - 1] : 0u) + scan_c - cnt;
    const uint32_t g_excl = ((wave > 0) ? s_wave_g[wave - 1] : 0u) + scan_g - ng;
    s_off[tid] = c_excl;
    s_cnt[tid] = 0u;
    if (tid == 511) {
        counters[0] = s_wave_g[15];
        counters[1] = s_wave_c[15];
    }

    for (uint32_t k = 0; k < ng; ++k) {
        const uint32_t off = k * a.max_group;
        const uint32_t m = min(a.max_group, cnt - off);
        groups[g_excl + k] = make_uint2(static_cast<uint32_t>(tid) | (m << 16), c_excl + off);
    }
    __syncthreads();

    for (uint32_t s = static_cast<uint32_t>(tid); s < total_slots; s += 512u) {
        const uint32_t r = s / a.top_k;
        const uint32_t k = s - r * a.top_k;
        const int32_t le = pick[r * a.pick_stride + k] - static_cast<int32_t>(a.expert_lo);
        if (le >= 0 && static_cast<uint32_t>(le) < a.e_local) {
            const uint32_t pos = s_off[le] + atomicAdd(&s_cnt[le], 1u);
            rows_token[pos] = static_cast<int32_t>(r);
            rows_expert[pos] = le;
            slot_to_pos[s] = static_cast<int32_t>(pos);
        }
    }
}

/* 4. Prefill Routing, Bounds & 64-Row Tile Builder (max e_local <= 512: supports EP2=192 and TP2=384).
 * Grid: (1, 1, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_prefill_route(tf_ds_fitq_moe_args a) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t total_slots = a.rows * a.top_k;
    const int32_t* pick = reinterpret_cast<const int32_t*>(a.pick);
    int32_t* rows_token = reinterpret_cast<int32_t*>(a.rows_token);
    int32_t* rows_expert = reinterpret_cast<int32_t*>(a.rows_expert);
    int32_t* slot_to_pos = reinterpret_cast<int32_t*>(a.slot_to_pos);
    int32_t* tiles = reinterpret_cast<int32_t*>(a.groups);
    int32_t* bounds = reinterpret_cast<int32_t*>(a.bounds);
    uint32_t* counters = reinterpret_cast<uint32_t*>(a.counters);

    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_wave_c[16];
    __shared__ uint32_t s_wave_t[16];

    s_cnt[tid] = 0u;
    __syncthreads();

    for (uint32_t s = static_cast<uint32_t>(tid); s < total_slots; s += 512u) {
        slot_to_pos[s] = -1;
        const uint32_t r = s / a.top_k;
        const uint32_t k = s - r * a.top_k;
        const int32_t le = pick[r * a.pick_stride + k] - static_cast<int32_t>(a.expert_lo);
        if (le >= 0 && static_cast<uint32_t>(le) < a.e_local)
            atomicAdd(&s_cnt[le], 1u);
    }
    __syncthreads();

    const uint32_t cnt = (static_cast<uint32_t>(tid) < a.e_local) ? s_cnt[tid] : 0u;
    const uint32_t nt = (cnt > 0u) ? ((cnt + kPrefillTileRows - 1u) / kPrefillTileRows) : 0u;

    uint32_t scan_c = cnt;
    uint32_t scan_t = nt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up_c = __shfl_up(scan_c, off, 32);
        const uint32_t up_t = __shfl_up(scan_t, off, 32);
        if (lane >= off) {
            scan_c += up_c;
            scan_t += up_t;
        }
    }
    if (lane == 31) {
        s_wave_c[wave] = scan_c;
        s_wave_t[wave] = scan_t;
    }
    __syncthreads();

    if (wave == 0) {
        uint32_t wc = (lane < 16) ? s_wave_c[lane] : 0u;
        uint32_t wt = (lane < 16) ? s_wave_t[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t up_c = __shfl_up(wc, off, 32);
            const uint32_t up_t = __shfl_up(wt, off, 32);
            if (lane >= off) {
                wc += up_c;
                wt += up_t;
            }
        }
        if (lane < 16) {
            s_wave_c[lane] = wc;
            s_wave_t[lane] = wt;
        }
    }
    __syncthreads();

    const uint32_t c_excl = ((wave > 0) ? s_wave_c[wave - 1] : 0u) + scan_c - cnt;
    const uint32_t t_excl = ((wave > 0) ? s_wave_t[wave - 1] : 0u) + scan_t - nt;
    s_off[tid] = c_excl;
    s_cnt[tid] = 0u;
    if (static_cast<uint32_t>(tid) < a.e_local) {
        bounds[tid] = static_cast<int32_t>(c_excl);
    } else if (static_cast<uint32_t>(tid) == a.e_local) {
        bounds[a.e_local] = static_cast<int32_t>(s_wave_c[15]);
    }
    if (tid == 511) {
        counters[0] = s_wave_t[15];
        counters[1] = s_wave_c[15];
    }

    for (uint32_t k = 0; k < nt; ++k) {
        tiles[t_excl + k] = static_cast<int32_t>(static_cast<uint32_t>(tid) | (k << 16));
    }
    __syncthreads();

    for (uint32_t s = static_cast<uint32_t>(tid); s < total_slots; s += 512u) {
        const uint32_t r = s / a.top_k;
        const uint32_t k = s - r * a.top_k;
        const int32_t le = pick[r * a.pick_stride + k] - static_cast<int32_t>(a.expert_lo);
        if (le >= 0 && static_cast<uint32_t>(le) < a.e_local) {
            const uint32_t pos = s_off[le] + atomicAdd(&s_cnt[le], 1u);
            rows_token[pos] = static_cast<int32_t>(r);
            rows_expert[pos] = le;
            slot_to_pos[s] = static_cast<int32_t>(pos);
        }
    }
}

/* 5a. Grouped Decode Gate+Up 128-row WaveSplit (t3, MaxGroup=4, K=5120 -> MaxKWords=1280).
 * Grid: (inter / 128 = 18, max_slots, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_gateup_dec_t3(tf_ds_fitq_moe_args a) {
    const uint32_t gidx = blockIdx.y;
    if (gidx >= reinterpret_cast<const uint32_t*>(a.counters)[0]) return;

    const uint32_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint2 grp = reinterpret_cast<const uint2*>(a.groups)[gidx];
    const uint32_t le = grp.x & 0xFFFFu;
    const int m = static_cast<int>(grp.x >> 16);
    const uint32_t start = grp.y;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint32_t k_words = a.d >> 2;
    const uint64_t expert_stride_words = static_cast<uint64_t>(full_n >> 4) * nt_k * 24ULL;

    __shared__ union {
        uint32_t s_a[4][1280];
        float y[2][4][128];
    } sh;
    __shared__ int32_t s_tok[4];
    __shared__ float s_sc[4];
    __shared__ float s_ct[4];

    const int32_t* rows_token = reinterpret_cast<const int32_t*>(a.rows_token);
    const float* act_scale = reinterpret_cast<const float*>(a.act_scale);
    const int32_t* act_sum = reinterpret_cast<const int32_t*>(a.act_sum);
    if (tid < m) {
        const int32_t tok = rows_token[start + static_cast<uint32_t>(tid)];
        s_tok[tid] = tok;
        s_sc[tid] = act_scale[tok] * a.unit_gu;
        s_ct[tid] = a.c_shift * static_cast<float>(act_sum[tok]);
    }
    __syncthreads();

    const int8_t* act_i8 = reinterpret_cast<const int8_t*>(a.act_i8);
    for (int i = 0; i < m; ++i) {
        const uint32_t* a_src = reinterpret_cast<const uint32_t*>(
            act_i8 + static_cast<uint64_t>(s_tok[i]) * a.d);
        for (uint32_t j = static_cast<uint32_t>(tid); j < k_words; j += 512u)
            sh.s_a[i][j] = a_src[j];
    }
    __syncthreads();

    const uint32_t* e_streams = reinterpret_cast<const uint32_t*>(a.gu_streams) +
                                static_cast<uint64_t>(le) * expert_stride_words;
    const int is_up = tid >> 8;
    const int ks = (tid >> 7) & 1;
    const int row_local = tid & 127;
    const uint32_t ti = (is_up ? (half_n >> 4) : 0u) + blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = tid & 16;

    int32_t acc[4];
    AccumulateRowGroupedT3<4, 1280>(e_streams, sh.s_a, m, ti, r_in_tile, half_base, nt_k,
                                    static_cast<uint32_t>(ks), 2u, acc);
    __syncthreads();

    if (ks == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m) sh.y[is_up][i][row_local] = __int_as_float(acc[i]);
        }
    }
    __syncthreads();

    if (ks == 0) {
        const __half* sr_e = reinterpret_cast<const __half*>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
        const float sr_v = __half2float(sr_e[(is_up ? half_n : 0u) + blk * 128u + static_cast<uint32_t>(row_local)]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m) {
                const float tot = static_cast<float>(acc[i] + __float_as_int(sh.y[is_up][i][row_local]));
                sh.y[is_up][i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_v;
            }
        }
    }
    __syncthreads();

    const int tok_w = wave & 7;
    if (tok_w < m) {
        const uint32_t* os_e = reinterpret_cast<const uint32_t*>(a.gu_out_signs) +
                               static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
        UnrotateOut128Wave(sh.y[is_up][tok_w], os_e, (is_up ? half_n : 0u) + blk * 128u, lane);
    }
    __syncthreads();

    float* mid = reinterpret_cast<float*>(a.mid);
    const int total_out = m * 128;
    for (int idx = tid; idx < total_out; idx += 512) {
        const int dmi = idx >> 7;
        const int r = idx & 127;
        const uint64_t out_idx = static_cast<uint64_t>(start + static_cast<uint32_t>(dmi)) * half_n +
                                 blk * 128u + static_cast<uint32_t>(r);
        mid[out_idx] = ActSwiGluClamp(sh.y[0][dmi][r], sh.y[1][dmi][r], a.swiglu_limit);
    }
}

/* 5b. Grouped Decode Gate+Up 128-row KSplit4 2-Pass (t3, MaxGroup=4, K=5120 -> MaxKWords=1280).
 * Grid: (inter / 128 = 18, max_slots, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_gateup_dec_ks4_t3(tf_ds_fitq_moe_args a) {
    const uint32_t gidx = blockIdx.y;
    if (gidx >= reinterpret_cast<const uint32_t*>(a.counters)[0]) return;

    const uint32_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint2 grp = reinterpret_cast<const uint2*>(a.groups)[gidx];
    const uint32_t le = grp.x & 0xFFFFu;
    const int m = static_cast<int>(grp.x >> 16);
    const uint32_t start = grp.y;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint32_t k_words = a.d >> 2;
    const uint64_t expert_stride_words = static_cast<uint64_t>(full_n >> 4) * nt_k * 24ULL;

    __shared__ union {
        uint32_t s_a[4][1280];
        struct {
            float y[2][4][128];
            int32_t tmp[3][4][128];
        } ep;
    } sh;
    __shared__ int32_t s_tok[4];
    __shared__ float s_sc[4];
    __shared__ float s_ct[4];

    const int32_t* rows_token = reinterpret_cast<const int32_t*>(a.rows_token);
    const float* act_scale = reinterpret_cast<const float*>(a.act_scale);
    const int32_t* act_sum = reinterpret_cast<const int32_t*>(a.act_sum);
    if (tid < m) {
        const int32_t tok = rows_token[start + static_cast<uint32_t>(tid)];
        s_tok[tid] = tok;
        s_sc[tid] = act_scale[tok] * a.unit_gu;
        s_ct[tid] = a.c_shift * static_cast<float>(act_sum[tok]);
    }
    __syncthreads();

    const int8_t* act_i8 = reinterpret_cast<const int8_t*>(a.act_i8);
    for (int i = 0; i < m; ++i) {
        const uint32_t* a_src = reinterpret_cast<const uint32_t*>(
            act_i8 + static_cast<uint64_t>(s_tok[i]) * a.d);
        for (uint32_t j = static_cast<uint32_t>(tid); j < k_words; j += 512u)
            sh.s_a[i][j] = a_src[j];
    }
    __syncthreads();

    const uint32_t* e_streams = reinterpret_cast<const uint32_t*>(a.gu_streams) +
                                static_cast<uint64_t>(le) * expert_stride_words;
    const int row_local = tid & 127;
    const uint32_t ks = static_cast<uint32_t>(tid >> 7);
    const uint32_t ti_base = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = tid & 16;

    int32_t acc_g[4], acc_u[4];
#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t ti = (pass ? (half_n >> 4) : 0u) + ti_base;
        int32_t tmp_acc[4];
        AccumulateRowGroupedT3<4, 1280>(e_streams, sh.s_a, m, ti, r_in_tile, half_base, nt_k, ks, 4u, tmp_acc);
        if (pass == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc_g[i] = tmp_acc[i];
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc_u[i] = tmp_acc[i];
        }
    }
    __syncthreads();

    const __half* sr_e = reinterpret_cast<const __half*>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
    if (ks > 0u) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m) sh.ep.tmp[ks - 1u][i][row_local] = acc_g[i];
        }
    }
    __syncthreads();
    if (ks == 0u) {
        const float sr_g = __half2float(sr_e[blk * 128u + static_cast<uint32_t>(row_local)]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m) {
                const float tot = static_cast<float>(
                    acc_g[i] + sh.ep.tmp[0][i][row_local] + sh.ep.tmp[1][i][row_local] + sh.ep.tmp[2][i][row_local]);
                sh.ep.y[0][i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_g;
            }
        }
    }
    __syncthreads();

    if (ks > 0u) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m) sh.ep.tmp[ks - 1u][i][row_local] = acc_u[i];
        }
    }
    __syncthreads();
    if (ks == 0u) {
        const float sr_u = __half2float(sr_e[half_n + blk * 128u + static_cast<uint32_t>(row_local)]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m) {
                const float tot = static_cast<float>(
                    acc_u[i] + sh.ep.tmp[0][i][row_local] + sh.ep.tmp[1][i][row_local] + sh.ep.tmp[2][i][row_local]);
                sh.ep.y[1][i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_u;
            }
        }
    }
    __syncthreads();

    const int is_up = wave >> 3;
    const int tok_w = wave & 7;
    if (tok_w < m) {
        const uint32_t* os_e = reinterpret_cast<const uint32_t*>(a.gu_out_signs) +
                               static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
        UnrotateOut128Wave(sh.ep.y[is_up][tok_w], os_e, (is_up ? half_n : 0u) + blk * 128u, lane);
    }
    __syncthreads();

    float* mid = reinterpret_cast<float*>(a.mid);
    const int total_out = m * 128;
    for (int idx = tid; idx < total_out; idx += 512) {
        const int dmi = idx >> 7;
        const int r = idx & 127;
        const uint64_t out_idx = static_cast<uint64_t>(start + static_cast<uint32_t>(dmi)) * half_n +
                                 blk * 128u + static_cast<uint32_t>(r);
        mid[out_idx] = ActSwiGluClamp(sh.ep.y[0][dmi][r], sh.ep.y[1][dmi][r], a.swiglu_limit);
    }
}

/* 6. Grouped Decode Down 128-row (t3, MaxGroup=4, K=2304 -> MaxKWords=576).
 * Grid: (d / 128 = 40, max_slots, 1), Block: 256. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_down_dec_t3(tf_ds_fitq_moe_args a) {
    const uint32_t gidx = blockIdx.y;
    if (gidx >= reinterpret_cast<const uint32_t*>(a.counters)[0]) return;

    const uint32_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint2 grp = reinterpret_cast<const uint2*>(a.groups)[gidx];
    const uint32_t le = grp.x & 0xFFFFu;
    const int m = static_cast<int>(grp.x >> 16);
    const uint32_t start = grp.y;

    const uint32_t nt_k = a.inter >> 4;
    const uint32_t k_words = a.inter >> 2;
    const uint64_t expert_stride_words = static_cast<uint64_t>(a.d >> 4) * nt_k * 24ULL;

    __shared__ union {
        uint32_t s_a[4][576];
        float y[4][128];
    } sh;
    __shared__ float s_sc[4];
    __shared__ float s_ct[4];

    const float* act_scale = reinterpret_cast<const float*>(a.act_scale);
    const int32_t* act_sum = reinterpret_cast<const int32_t*>(a.act_sum);
    if (tid < m) {
        const uint32_t pos = start + static_cast<uint32_t>(tid);
        s_sc[tid] = act_scale[pos] * a.unit_down;
        s_ct[tid] = a.c_shift * static_cast<float>(act_sum[pos]);
    }
    __syncthreads();

    const int8_t* act_i8 = reinterpret_cast<const int8_t*>(a.act_i8);
    for (int i = 0; i < m; ++i) {
        const uint32_t* a_src = reinterpret_cast<const uint32_t*>(
            act_i8 + static_cast<uint64_t>(start + static_cast<uint32_t>(i)) * a.inter);
        for (uint32_t j = static_cast<uint32_t>(tid); j < k_words; j += 256u)
            sh.s_a[i][j] = a_src[j];
    }
    __syncthreads();

    const uint32_t* e_streams = reinterpret_cast<const uint32_t*>(a.down_streams) +
                                static_cast<uint64_t>(le) * expert_stride_words;
    const int row_local = tid & 127;
    const uint32_t ks = static_cast<uint32_t>(tid >> 7);
    const uint32_t ti = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;
    const int half_base = tid & 16;

    int32_t acc[4];
    AccumulateRowGroupedT3<4, 576>(e_streams, sh.s_a, m, ti, r_in_tile, half_base, nt_k, ks, 2u, acc);
    __syncthreads();

    if (ks == 1u) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m) sh.y[i][row_local] = __int_as_float(acc[i]);
        }
    }
    __syncthreads();

    if (ks == 0u) {
        const __half* sr_e = reinterpret_cast<const __half*>(a.down_s_row) + static_cast<uint64_t>(le) * a.d;
        const float sr_v = __half2float(sr_e[blk * 128u + static_cast<uint32_t>(row_local)]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m) {
                const float tot = static_cast<float>(acc[i] + __float_as_int(sh.y[i][row_local]));
                sh.y[i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_v;
            }
        }
    }
    __syncthreads();

    if (wave < m) {
        const uint32_t* os_e = reinterpret_cast<const uint32_t*>(a.down_out_signs) +
                               static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);
        UnrotateOut128Wave(sh.y[wave], os_e, blk * 128u, lane);
    }
    __syncthreads();

    float* down_out = reinterpret_cast<float*>(a.down_out);
    const int total_out = m * 128;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int dmi = idx >> 7;
        const int r = idx & 127;
        down_out[static_cast<uint64_t>(start + static_cast<uint32_t>(dmi)) * a.d + blk * 128u +
                 static_cast<uint32_t>(r)] = sh.y[dmi][r];
    }
}

/* 7. Prefill Compacted Gate+Up 128-row WMMA (t3, BN=64, BK=16) -> FP32 mid [total_active, 2304].
 * Grid: (inter / 128 = 18, max_tiles, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512, 2) tf_ds_fitq_gateup_pre_t3(tf_ds_fitq_moe_args a) {
    if (blockIdx.y >= reinterpret_cast<const uint32_t*>(a.counters)[0]) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = reinterpret_cast<const int32_t*>(a.groups)[blockIdx.y];
    const uint32_t le = static_cast<uint32_t>(tile_code & 0xFFFF);
    const uint32_t t_idx = static_cast<uint32_t>(tile_code >> 16);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int is_up = wave >> 3;
    const int r_wave = wave & 7;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const int32_t* bounds = reinterpret_cast<const int32_t*>(a.bounds);
    const int32_t b_start = bounds[le];
    const int32_t b_end = bounds[le + 1u];
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * kPrefillTileRows);
    const int m_rows = min(static_cast<int>(kPrefillTileRows), max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint64_t expert_stride_words = static_cast<uint64_t>(full_n >> 4) * nt_k * 24ULL;

    union SharedBuf {
        int32x4_t b[kPrefillBkTiles][4][16];
        struct {
            float g[8][128];
            float u[8][128];
        } epi;
    };
    __shared__ SharedBuf sh;
    __shared__ int32_t s_tok[64];
    __shared__ float s_sc[64];
    __shared__ float s_ct[64];
    __shared__ float s_srg[128];
    __shared__ float s_sru[128];

    if (tid < 64) {
        if (tid < m_rows) {
            const int32_t tok = reinterpret_cast<const int32_t*>(a.rows_token)[row0 + tid];
            s_tok[tid] = tok;
            s_sc[tid] = reinterpret_cast<const float*>(a.act_scale)[tok] * a.unit_gu;
            s_ct[tid] = a.c_shift * static_cast<float>(reinterpret_cast<const int32_t*>(a.act_sum)[tok]);
        } else {
            s_tok[tid] = -1;
            s_sc[tid] = 0.0f;
            s_ct[tid] = 0.0f;
        }
    }
    if (tid < 128) {
        const __half* sr_e = reinterpret_cast<const __half*>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
        const uint32_t rg = blk * 128u + static_cast<uint32_t>(tid);
        s_srg[tid] = __half2float(sr_e[rg]);
        s_sru[tid] = __half2float(sr_e[half_n + rg]);
    }
    __syncthreads();

    const int live_tok_tiles = (m_rows + 15) >> 4;
    const uint32_t* e_streams = reinterpret_cast<const uint32_t*>(a.gu_streams) +
                                static_cast<uint64_t>(le) * expert_stride_words;
    const uint32_t ti = (is_up ? (half_n >> 4) : 0u) + blk * 8u + static_cast<uint32_t>(r_wave);

    int32x8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int32x4_t* act_v4 = reinterpret_cast<const int32x4_t*>(a.act_i8);
    const uint32_t live_m_padded = static_cast<uint32_t>(live_tok_tiles) * 16u;
    for (uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
        const uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
        {
            const uint32_t m = static_cast<uint32_t>(tid) >> 4;
            const uint32_t dt = static_cast<uint32_t>(tid) & 15u;
            if (m < live_m_padded && dt < n_tj) {
                sh.b[dt][m >> 4][m & 15u] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
        }
        if (live_m_padded > 32u) {
            const uint32_t idx = 512u + static_cast<uint32_t>(tid);
            const uint32_t m = idx >> 4;
            const uint32_t dt = idx & 15u;
            if (m < live_m_padded && dt < n_tj) {
                sh.b[dt][m >> 4][m & 15u] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
        }
        __syncthreads();
        WmmaChunkT3(e_streams, sh.b, ti, sub_lane, half_id, half_base, nt_k, tj0, n_tj, live_tok_tiles, acc);
        __syncthreads();
    }

    const uint32_t* os_e = reinterpret_cast<const uint32_t*>(a.gu_out_signs) +
                           static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
    float* mid = reinterpret_cast<float*>(a.mid);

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
                if (is_up == 0) {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const int rl = r_wave * 16 + 2 * l + half_id;
                        sh.epi.g[dm][rl] = (static_cast<float>(acc[j][l]) - ct) * sc * s_srg[rl];
                    }
                } else {
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const int rl = r_wave * 16 + 2 * l + half_id;
                        sh.epi.u[dm][rl] = (static_cast<float>(acc[j][l]) - ct) * sc * s_sru[rl];
                    }
                }
            }
            __syncthreads();
            if (r_wave < n_grp) {
                if (is_up == 0) {
                    UnrotateOut128Wave(sh.epi.g[r_wave], os_e, blk * 128u, lane);
                } else {
                    UnrotateOut128Wave(sh.epi.u[r_wave], os_e, half_n + blk * 128u, lane);
                }
            }
            __syncthreads();
            const int total_v4 = n_grp * 32;
            if (tid < total_v4) {
                const int dmi = tid >> 5;
                const int r0 = (tid & 31) << 2;
                const float sw0 = ActSwiGluClamp(sh.epi.g[dmi][r0 + 0], sh.epi.u[dmi][r0 + 0], a.swiglu_limit);
                const float sw1 = ActSwiGluClamp(sh.epi.g[dmi][r0 + 1], sh.epi.u[dmi][r0 + 1], a.swiglu_limit);
                const float sw2 = ActSwiGluClamp(sh.epi.g[dmi][r0 + 2], sh.epi.u[dmi][r0 + 2], a.swiglu_limit);
                const float sw3 = ActSwiGluClamp(sh.epi.g[dmi][r0 + 3], sh.epi.u[dmi][r0 + 3], a.swiglu_limit);
                const uint64_t out_base = static_cast<uint64_t>(row0 + tok_group + dmi) * half_n + blk * 128u;
                reinterpret_cast<float4*>(mid + out_base)[r0 >> 2] = make_float4(sw0, sw1, sw2, sw3);
            }
            if (tok_group + 8 < m_rows) __syncthreads();
        }
    }
}

/* 8. Prefill Compacted Down 256-row WMMA (t3, BN=64, BK=16) -> FP32 down_out [total_active, 5120].
 * Grid: (d / 256 = 20, max_tiles, 1), Block: 512. */
extern "C" __global__ void __launch_bounds__(512, 2) tf_ds_fitq_down_pre_t3(tf_ds_fitq_moe_args a) {
    if (blockIdx.y >= reinterpret_cast<const uint32_t*>(a.counters)[0]) return;

    const uint32_t blk256 = blockIdx.x;
    const int32_t tile_code = reinterpret_cast<const int32_t*>(a.groups)[blockIdx.y];
    const uint32_t le = static_cast<uint32_t>(tile_code & 0xFFFF);
    const uint32_t t_idx = static_cast<uint32_t>(tile_code >> 16);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int half_blk = wave >> 3;
    const int r_wave = wave & 7;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int half_id = lane >> 4;
    const int half_base = lane & 16;

    const int32_t* bounds = reinterpret_cast<const int32_t*>(a.bounds);
    const int32_t b_start = bounds[le];
    const int32_t b_end = bounds[le + 1u];
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * kPrefillTileRows);
    const int m_rows = min(static_cast<int>(kPrefillTileRows), max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const uint32_t nt_k = a.inter >> 4;
    const uint64_t expert_stride_words = static_cast<uint64_t>(a.d >> 4) * nt_k * 24ULL;

    union SharedBuf {
        int32x4_t b[kPrefillBkTiles][4][16];
        float y[2][8][128];
    };
    __shared__ SharedBuf sh;
    __shared__ float s_sc[64];
    __shared__ float s_ct[64];
    __shared__ float s_sr[256];

    if (tid < 64) {
        if (tid < m_rows) {
            const int32_t pos = row0 + tid;
            s_sc[tid] = reinterpret_cast<const float*>(a.act_scale)[pos] * a.unit_down;
            s_ct[tid] = a.c_shift * static_cast<float>(reinterpret_cast<const int32_t*>(a.act_sum)[pos]);
        } else {
            s_sc[tid] = 0.0f;
            s_ct[tid] = 0.0f;
        }
    }
    if (tid < 256) {
        const __half* sr_e = reinterpret_cast<const __half*>(a.down_s_row) + static_cast<uint64_t>(le) * a.d;
        s_sr[tid] = __half2float(sr_e[blk256 * 256u + static_cast<uint32_t>(tid)]);
    }
    __syncthreads();

    const int live_tok_tiles = (m_rows + 15) >> 4;
    const uint32_t* e_streams = reinterpret_cast<const uint32_t*>(a.down_streams) +
                                static_cast<uint64_t>(le) * expert_stride_words;
    const uint32_t ti = blk256 * 16u + static_cast<uint32_t>(wave);

    int32x8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int32x4_t* act_v4 = reinterpret_cast<const int32x4_t*>(a.act_i8);
    const uint32_t live_m_padded = static_cast<uint32_t>(live_tok_tiles) * 16u;
    for (uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
        const uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
        {
            const uint32_t m = static_cast<uint32_t>(tid) >> 4;
            const uint32_t dt = static_cast<uint32_t>(tid) & 15u;
            if (m < live_m_padded && dt < n_tj) {
                sh.b[dt][m >> 4][m & 15u] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(m)) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
        }
        if (live_m_padded > 32u) {
            const uint32_t idx = 512u + static_cast<uint32_t>(tid);
            const uint32_t m = idx >> 4;
            const uint32_t dt = idx & 15u;
            if (m < live_m_padded && dt < n_tj) {
                sh.b[dt][m >> 4][m & 15u] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(row0 + static_cast<int32_t>(m)) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
        }
        __syncthreads();
        WmmaChunkT3(e_streams, sh.b, ti, sub_lane, half_id, half_base, nt_k, tj0, n_tj, live_tok_tiles, acc);
        __syncthreads();
    }

    const uint32_t* os_e = reinterpret_cast<const uint32_t*>(a.down_out_signs) +
                           static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);
    float* down_out = reinterpret_cast<float*>(a.down_out);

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
                const float* sr_half = s_sr + half_blk * 128;
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int rl = r_wave * 16 + 2 * l + half_id;
                    sh.y[half_blk][dm][rl] = (static_cast<float>(acc[j][l]) - ct) * sc * sr_half[rl];
                }
            }
            __syncthreads();
            if (r_wave < n_grp) {
                UnrotateOut128Wave(sh.y[half_blk][r_wave], os_e,
                                   blk256 * 256u + static_cast<uint32_t>(half_blk) * 128u, lane);
            }
            __syncthreads();
            const int total_v4 = n_grp * 64;
            if (tid < total_v4) {
                const int dmi = tid >> 6;
                const int r0 = (tid & 63) << 2;
                const int hb = r0 >> 7;
                const int ri = r0 & 127;
                const uint64_t out_base = static_cast<uint64_t>(row0 + tok_group + dmi) * a.d + blk256 * 256u;
                reinterpret_cast<float4*>(down_out + out_base)[r0 >> 2] = make_float4(
                    sh.y[hb][dmi][ri + 0], sh.y[hb][dmi][ri + 1],
                    sh.y[hb][dmi][ri + 2], sh.y[hb][dmi][ri + 3]);
            }
            if (tok_group + 8 < m_rows) __syncthreads();
        }
    }
}

/* 9. EP=2 Weighted Combine: out[r, col] = sum_{k=0..top_k-1, local} wts[r, k] * down_out[pos, col].
 * Writes 0.0f if no local experts were selected for token r.
 * Grid: ((d + 255) / 256 = 20, rows, 1), Block: 256. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_combine(tf_ds_fitq_moe_args a) {
    const uint32_t r = blockIdx.y;
    const uint32_t col = blockIdx.x * 256u + static_cast<uint32_t>(threadIdx.x);
    if (r >= a.rows || col >= a.d) return;

    const int32_t* slot_to_pos = reinterpret_cast<const int32_t*>(a.slot_to_pos);
    const float* wts = reinterpret_cast<const float*>(a.wts);
    const float* down_out = reinterpret_cast<const float*>(a.down_out);
    float* out = reinterpret_cast<float*>(a.out);

    float acc = 0.0f;
    for (uint32_t k = 0; k < a.top_k; ++k) {
        const int32_t pos = slot_to_pos[r * a.top_k + k];
        if (pos >= 0) {
            const float w = wts[r * a.pick_stride + k];
            acc = fmaf(w, down_out[static_cast<uint64_t>(pos) * a.d + col], acc);
        }
    }
    out[static_cast<uint64_t>(r) * a.ldo + col] = acc;
}
