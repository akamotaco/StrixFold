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
#include "fitq_common.cuh"

namespace {

using int32x4_t = tf_ds_i32x4_t;
using int32x8_t = tf_ds_i32x8_t;

/* ---- FITQ t3 (Code=2, W=24) wave32 tile loaders & decoders ----
 * - Prefill WMMA uses addrspace(1) coalesced 1x global_load_b64 (r < 12, 96 B/half-wave) + 4x ds_bpermute
 *   + 32-bit v_lshl_add_u32 DevSyavFast (0 flat_load, 0 v_mad_u64).
 * - Decode GEMV uses addrspace(1) direct 1x global_load_b64 + 1x global_load_b32 (0 ds_bpermute),
 *   branchless v_alignbit_b32, 32-bit v_lshl_add_u32 DevSyavFast, and uniform s_load_b128. */

struct TileWordsT3 {
    uint32_t w0;
    uint32_t w1;
};

struct ABCWordsT3 {
    uint32_t a;
    uint32_t b;
    uint32_t c;
};

__device__ __forceinline__ uint32_t ShflTile(uint32_t v, int src_r, int half_base) {
    return __shfl(v, half_base | src_r, 32);
}

__device__ __forceinline__ uint32_t DevSyavFast(uint32_t x, uint32_t k) {
    const uint32_t r1 = x * k;
    const uint32_t y = r1 & 0x87878787u;
    uint32_t tmp, out;
    asm("v_add_nc_u32 %0, %1, %2" : "=v"(tmp) : "v"(y), "v"(r1));
    asm("v_lshl_add_u32 %0, %1, 4, %2" : "=v"(out) : "v"(y), "v"(tmp));
    return out ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t AlignBit(uint32_t hi, uint32_t lo, uint32_t sh) {
    uint32_t res;
    asm("v_alignbit_b32 %0, %1, %2, %3" : "=v"(res) : "v"(hi), "v"(lo), "v"(sh));
    return res;
}

/* Prefill coalesced loader: 12 lanes x global_load_b64 = 96 B/half-wave in 1 load instruction. */
__device__ __forceinline__ TileWordsT3 LoadTileT3(tf_ds_cgptr_t<uint32_t> w, int r) {
    if (r < 12) {
        const tf_ds_u32x2_t v = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(w)[r];
        return {v.x, v.y};
    }
    return {0u, 0u};
}

/* Prefill 4-shuffle decoder using DevSyavFast (0 v_mad_u64; 16 waves/SIMD). */
__device__ __forceinline__ void DecodeTileT3(const TileWordsT3& t, int r, int half_base, uint32_t q_out[4]) {
    const int k = r >> 2;
    const int p = r & 3;
    const int ie0 = (p <= 1) ? (3 * k) : ((p == 2) ? (3 * k + 1) : (3 * k + 2));
    const int ie1 = (p == 1) ? (3 * k + 1) : ((p == 2) ? (3 * k + 2) : 0);
    const int io0 = (p == 0) ? ((k == 0) ? 11 : (3 * k - 1)) : ((p == 1) ? (3 * k) : (3 * k + 1));
    const int io1 = (p == 0) ? (3 * k) : ((p == 3) ? (3 * k + 2) : 0);
    const uint32_t e0 = ShflTile(t.w0, ie0, half_base);
    const uint32_t e1 = ShflTile(t.w0, ie1, half_base);
    const uint32_t o0 = ShflTile(t.w1, io0, half_base);
    const uint32_t o1 = ShflTile(t.w1, io1, half_base);
    const bool a_is_odd = (p == 0) || (p == 3);
    const uint32_t a = a_is_odd ? o0 : e0;
    const uint32_t b = a_is_odd ? e0 : o0;
    const uint32_t c = a_is_odd ? o1 : e1;
    const bool odd = (r & 1) != 0;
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
    q_out[0] = DevSyavFast(xs[0], 0x229C08B7u);
    q_out[1] = DevSyavFast(xs[1], 0x1721C301u);
    q_out[2] = DevSyavFast(xs[2], 0x1CBE79B1u);
    q_out[3] = DevSyavFast(xs[3], 0xEF93FDEDu);
}

/* Decode direct L1 loader: 1x aligned global_load_b64 + 1x global_load_b32, zero ds_bpermute. */
__device__ __forceinline__ ABCWordsT3 LoadTileT3DirectB64(tf_ds_cgptr_t<uint32_t> w, int r) {
    const int g = r >> 1;
    const bool odd = (r & 1) != 0;
    const int p = r & 3;
    const bool pair_ab = (p == 1 || p == 2);
    const int ia = odd ? (3 * g) : ((g == 0) ? 23 : (3 * g - 1));
    const int ib = odd ? (3 * g + 1) : (3 * g);
    const int ic = odd ? (3 * g + 2) : (3 * g + 1);
    const int pair_idx = (pair_ab ? ia : ib) >> 1;
    const int single_idx = pair_ab ? ic : ia;
    const tf_ds_u32x2_t pr = reinterpret_cast<tf_ds_cgptr_t<tf_ds_u32x2_t>>(w)[pair_idx];
    const uint32_t sg = w[single_idx];
    return {pair_ab ? pr.x : sg, pair_ab ? pr.y : pr.x, pair_ab ? sg : pr.y};
}

__device__ __forceinline__ void DecodeTileT3ABC(const ABCWordsT3& w, int r, uint32_t q_out[4]) {
    const bool odd = (r & 1) != 0;
    const uint32_t x0 = AlignBit(w.a, w.b, odd ? 4u : 20u);
    const uint32_t x1 = AlignBit(odd ? w.b : w.a, odd ? w.c : w.b, odd ? 24u : 8u);
    const uint32_t x2 = AlignBit(w.b, w.c, odd ? 12u : 28u);
    const uint32_t x3 = AlignBit(w.b, w.c, odd ? 0u : 16u);
    q_out[0] = DevSyavFast(x0, 0x229C08B7u);
    q_out[1] = DevSyavFast(x1, 0x1721C301u);
    q_out[2] = DevSyavFast(x2, 0x1CBE79B1u);
    q_out[3] = DevSyavFast(x3, 0xEF93FDEDu);
}

/* Decode 2x-pipelined grouped accumulator:
 * - true addrspace(1) global_load_b64 + global_load_b32 (2 tiles in flight, 0 ds_bpermute)
 * - wave-uniform s_load_b128 for act_i8 (zero LDS activation staging, zero pre-loop barrier)
 * - compile-time specialized MConst in 1..8 (MaxGroup=8; requires (nt_k / KSplit) % 2 == 0). */
template <int KSplit, int MConst, int MaxGroup, bool ContiguousRows>
__device__ __forceinline__ void AccumulateRowDirectT3(
    tf_ds_cgptr_t<uint32_t> e_streams, tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4,
    const int32_t r_tok[MaxGroup], uint32_t start_pos, uint32_t ti,
    int r, uint32_t nt_k, uint32_t ks_uni, int32_t acc[MaxGroup]) {
#pragma unroll
    for (int i = 0; i < MaxGroup; ++i) acc[i] = 0;
    constexpr uint64_t kW = 24ULL;
    tf_ds_cgptr_t<uint32_t> row_base = e_streams + static_cast<uint64_t>(ti) * nt_k * kW;
    const uint32_t n_steps = nt_k / static_cast<uint32_t>(KSplit);

    auto dot_one = [&](const ABCWordsT3& wv, uint32_t tj_uni) {
        uint32_t q[4];
        DecodeTileT3ABC(wv, r, q);
        tf_ds_u32x4_t av[MConst];
#pragma unroll
        for (int i = 0; i < MConst; ++i) {
            const uint64_t row_id = ContiguousRows
                ? static_cast<uint64_t>(start_pos + static_cast<uint32_t>(i))
                : static_cast<uint64_t>(r_tok[i]);
            av[i] = act_v4[row_id * nt_k + tj_uni];
        }
#pragma unroll
        for (int i = 0; i < MConst; ++i) acc[i] = tf_ds_sdot4(q[0], av[i].x, acc[i]);
#pragma unroll
        for (int i = 0; i < MConst; ++i) acc[i] = tf_ds_sdot4(q[1], av[i].y, acc[i]);
#pragma unroll
        for (int i = 0; i < MConst; ++i) acc[i] = tf_ds_sdot4(q[2], av[i].z, acc[i]);
#pragma unroll
        for (int i = 0; i < MConst; ++i) acc[i] = tf_ds_sdot4(q[3], av[i].w, acc[i]);
    };

    ABCWordsT3 c0 = LoadTileT3DirectB64(row_base + static_cast<uint64_t>(ks_uni) * kW, r);
    ABCWordsT3 c1 = LoadTileT3DirectB64(row_base + static_cast<uint64_t>(ks_uni + static_cast<uint32_t>(KSplit)) * kW, r);
#pragma clang loop unroll(disable)
    for (uint32_t s = 0; s < n_steps; s += 2u) {
        const uint32_t tj0 = ks_uni + s * static_cast<uint32_t>(KSplit);
        const uint32_t tj1 = tj0 + static_cast<uint32_t>(KSplit);
        const bool has_next = (s + 2u < n_steps);
        const uint32_t tn0 = has_next ? (tj0 + 2u * static_cast<uint32_t>(KSplit)) : tj0;
        const uint32_t tn1 = has_next ? (tj1 + 2u * static_cast<uint32_t>(KSplit)) : tj1;
        const ABCWordsT3 n0 = LoadTileT3DirectB64(row_base + static_cast<uint64_t>(tn0) * kW, r);
        dot_one(c0, tj0);
        const ABCWordsT3 n1 = LoadTileT3DirectB64(row_base + static_cast<uint64_t>(tn1) * kW, r);
        dot_one(c1, tj1);
        c0 = n0;
        c1 = n1;
    }
}

constexpr uint32_t kPrefillTileRows = 64u;
constexpr uint32_t kPrefillBkTiles = 16u;

__device__ __forceinline__ void WmmaChunkT3(
    tf_ds_cgptr_t<uint32_t> expert_streams,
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
        for (int k = 0; k < 4; ++k) qo[k] = tf_ds_xor_lane16_u32(qm[k]);
        int32x4_t a0, a1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            a0[k] = static_cast<int>(half_id == 0 ? qm[k] : qo[k]);
            a1[k] = static_cast<int>(half_id == 0 ? qo[k] : qm[k]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < live_tok_tiles) {
                acc[j] = tf_ds_wmma_i8(a0, s_b[dt][j][sub_lane], acc[j]);
                if (has_pair)
                    acc[j] = tf_ds_wmma_i8(a1, s_b[dt + 1u][j][sub_lane], acc[j]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

static __device__ __forceinline__ void UnrotateOut128Reg(
    const float* __restrict__ y, tf_ds_cgptr_t<uint32_t> out_signs,
    uint32_t row_base, int lane, float v[4]) {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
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
}

/* 2x-pipelined WideBK WMMA helper for live_tok_tiles == 1 (BK=64/48/24) and == 2 (BK=32/24).
 * Requires n_tj % 4 == 0; zero spills at 16 waves/SIMD because only LT (1 or 2) accumulators are live. */
template <int LT>
__device__ __forceinline__ void WmmaWidePipe2T3(
    tf_ds_cgptr_t<uint32_t> expert_streams, const int32x4_t* __restrict__ s_b_flat, uint32_t ti,
    int sub_lane, int half_id, int half_base, uint32_t nt_k, uint32_t tj0, uint32_t n_tj,
    int32x8_t acc[LT]) {
    constexpr uint64_t kW = 24ULL;
    const uint64_t row_base = static_cast<uint64_t>(ti) * nt_k + tj0;
    const uint32_t my_off = static_cast<uint32_t>(half_id);
    TileWordsT3 c0 = LoadTileT3(expert_streams + (row_base + my_off) * kW, sub_lane);
    TileWordsT3 c1 = LoadTileT3(expert_streams + (row_base + 2u + my_off) * kW, sub_lane);
    auto step_one = [&](const TileWordsT3& tw, uint32_t d) {
        uint32_t qm[4], qo[4];
        DecodeTileT3(tw, sub_lane, half_base, qm);
#pragma unroll
        for (int k = 0; k < 4; ++k) qo[k] = tf_ds_xor_lane16_u32(qm[k]);
        int32x4_t a0, a1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            a0[k] = static_cast<int>(half_id == 0 ? qm[k] : qo[k]);
            a1[k] = static_cast<int>(half_id == 0 ? qo[k] : qm[k]);
        }
#pragma unroll
        for (int j = 0; j < LT; ++j) {
            acc[j] = tf_ds_wmma_i8(a0, s_b_flat[(d * static_cast<uint32_t>(LT) + static_cast<uint32_t>(j)) * 16u + static_cast<uint32_t>(sub_lane)], acc[j]);
            acc[j] = tf_ds_wmma_i8(a1, s_b_flat[((d + 1u) * static_cast<uint32_t>(LT) + static_cast<uint32_t>(j)) * 16u + static_cast<uint32_t>(sub_lane)], acc[j]);
        }
    };
#pragma clang loop unroll(disable)
    for (uint32_t dt = 0; dt < n_tj; dt += 4u) {
        const bool has_next = (dt + 4u < n_tj);
        TileWordsT3 n0 = has_next ? LoadTileT3(expert_streams + (row_base + dt + 4u + my_off) * kW, sub_lane) : c0;
        step_one(c0, dt);
        TileWordsT3 n1 = has_next ? LoadTileT3(expert_streams + (row_base + dt + 6u + my_off) * kW, sub_lane) : c1;
        step_one(c1, dt + 2u);
        c0 = n0;
        c1 = n1;
        __builtin_amdgcn_sched_barrier(0);
    }
}

/* Unified zero-spill Adaptive-WideBK + K-Stagger + 1-barrier wave-fused epilogue prefill body.
 * - LT==1 (m_rows <= 16): BK=64 (GU, 5 chunks) / BK=48 (DN EP2, 3 chunks) / BK=24 (DN TP2) + 2x weight pipeline
 * - LT==2 (m_rows <= 32): BK=32 (GU, 10 chunks) / BK=24 (DN, 6/3 chunks) + 2x weight pipeline
 * - LT==3..4 (m_rows <= 64): BK=16 fallback (0 spills, 16 waves/SIMD)
 * - Epilogue: 16 rows/stage in exact 16 KiB sh.epi union, each of 16 waves unrotates in registers + direct float4 store. */
template <bool IsDown>
static __device__ __forceinline__ void FitqPrefillT3Body(tf_ds_fitq_moe_args a) {
    if (blockIdx.y >= __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0])) return;

    const uint32_t blk = blockIdx.x;
    const int32_t tile_code = __builtin_amdgcn_readfirstlane(tf_ds_gconst<int32_t>(a.groups)[blockIdx.y]);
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

    tf_ds_cgptr_t<int32_t> bounds = tf_ds_gconst<int32_t>(a.bounds);
    const int32_t b_start = __builtin_amdgcn_readfirstlane(bounds[le]);
    const int32_t b_end = __builtin_amdgcn_readfirstlane(bounds[le + 1u]);
    const int32_t row0 = b_start + static_cast<int32_t>(t_idx * kPrefillTileRows);
    const int m_rows = min(static_cast<int>(kPrefillTileRows), max(0, static_cast<int>(b_end - row0)));
    if (m_rows <= 0) return;

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = IsDown ? (a.inter >> 4) : (a.d >> 4);
    const uint64_t expert_stride_words = static_cast<uint64_t>((IsDown ? a.d : full_n) >> 4) * nt_k * 24ULL;

    __shared__ union {
        int32x4_t b16[kPrefillBkTiles][4][16];
        int32x4_t flat[1024];
        float epi[2][16][128];
    } sh;
    __shared__ int32_t s_tok[64];
    __shared__ float s_sc[64];
    __shared__ float s_ct[64];
    __shared__ float s_sr[256];

    if (tid < 64) {
        if (tid < m_rows) {
            const int32_t idx_r = IsDown ? (row0 + tid) : tf_ds_gconst<int32_t>(a.rows_token)[row0 + tid];
            s_tok[tid] = idx_r;
            s_sc[tid] = tf_ds_gconst<float>(a.act_scale)[idx_r] * (IsDown ? a.unit_down : a.unit_gu);
            s_ct[tid] = a.c_shift * static_cast<float>(tf_ds_gconst<int32_t>(a.act_sum)[idx_r]);
        } else {
            s_tok[tid] = -1;
            s_sc[tid] = 0.0f;
            s_ct[tid] = 0.0f;
        }
    }
    if constexpr (!IsDown) {
        if (tid < 128) {
            tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.gu_s_row) + static_cast<uint64_t>(le) * full_n;
            const uint32_t rg = blk * 128u + static_cast<uint32_t>(tid);
            s_sr[tid] = __half2float(__ushort_as_half(sr_e[rg]));
            s_sr[128 + tid] = __half2float(__ushort_as_half(sr_e[half_n + rg]));
        }
    } else {
        if (tid < 256) {
            tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.down_s_row) + static_cast<uint64_t>(le) * a.d;
            s_sr[tid] = __half2float(__ushort_as_half(sr_e[blk * 256u + static_cast<uint32_t>(tid)]));
        }
    }
    __syncthreads();

    const int live_tok_tiles = (m_rows + 15) >> 4;
    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(IsDown ? a.down_streams : a.gu_streams) +
                                        static_cast<uint64_t>(le) * expert_stride_words;
    const uint32_t ti = IsDown
        ? (blk * 16u + static_cast<uint32_t>(wave))
        : ((half_blk ? (half_n >> 4) : 0u) + blk * 8u + static_cast<uint32_t>(r_wave));
    tf_ds_cgptr_t<int32x4_t> act_v4 = tf_ds_gconst<int32x4_t>(a.act_i8);
    const float* sr_half = s_sr + half_blk * 128;

    auto emit_tile = [&](int j, const int32x8_t& acc_j) {
        const int base_m = j * 16;
        const int n_grp = min(16, m_rows - base_m);
        if (sub_lane < n_grp) {
            const float sc = s_sc[base_m + sub_lane];
            const float ct = s_ct[base_m + sub_lane];
            float* dst = sh.epi[half_blk][sub_lane];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int rl = r_wave * 16 + 2 * l + half_id;
                dst[rl] = (static_cast<float>(acc_j[l]) - ct) * sc * sr_half[rl];
            }
        }
        __syncthreads();
        if (wave < n_grp) {
            if constexpr (!IsDown) {
                tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                               static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
                tf_ds_gptr_t<float> mid = tf_ds_gmut<float>(a.mid);
                float vg[4], vu[4];
                UnrotateOut128Reg(sh.epi[0][wave], os_e, blk * 128u, lane, vg);
                UnrotateOut128Reg(sh.epi[1][wave], os_e, half_n + blk * 128u, lane, vu);
                const uint64_t out_base = static_cast<uint64_t>(row0 + base_m + wave) * half_n + blk * 128u;
                reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(mid + out_base)[lane] = tf_ds_f32x4_t{
                    tf_ds_act_swiglu_clamp(vg[0], vu[0], a.swiglu_limit),
                    tf_ds_act_swiglu_clamp(vg[1], vu[1], a.swiglu_limit),
                    tf_ds_act_swiglu_clamp(vg[2], vu[2], a.swiglu_limit),
                    tf_ds_act_swiglu_clamp(vg[3], vu[3], a.swiglu_limit)};
            } else {
                tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.down_out_signs) +
                                               static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);
                tf_ds_gptr_t<float> down_out = tf_ds_gmut<float>(a.down_out);
                const uint64_t out_base = static_cast<uint64_t>(row0 + base_m + wave) * a.d + blk * 256u;
                float v0[4], v1[4];
                UnrotateOut128Reg(sh.epi[0][wave], os_e, blk * 256u, lane, v0);
                reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(down_out + out_base)[lane] =
                    tf_ds_f32x4_t{v0[0], v0[1], v0[2], v0[3]};
                UnrotateOut128Reg(sh.epi[1][wave], os_e, blk * 256u + 128u, lane, v1);
                reinterpret_cast<tf_ds_gptr_t<tf_ds_f32x4_t>>(down_out + out_base + 128u)[lane] =
                    tf_ds_f32x4_t{v1[0], v1[1], v1[2], v1[3]};
            }
        }
    };

    const uint32_t bk1 = ((nt_k & 63u) == 0u) ? 64u : (((nt_k % 48u) == 0u) ? 48u : (((nt_k % 24u) == 0u) ? 24u : 0u));
    if (live_tok_tiles == 1 && bk1 != 0u) {
        const uint32_t n_chunks = nt_k / bk1;
        const uint32_t c0 = (blk * 3u + blockIdx.y) % n_chunks;
        int32x8_t acc1[1] = {{0, 0, 0, 0, 0, 0, 0, 0}};
        const uint32_t total_ld = bk1 * 16u;
        for (uint32_t cs = 0; cs < n_chunks; ++cs) {
            uint32_t ci = c0 + cs;
            if (ci >= n_chunks) ci -= n_chunks;
            const uint32_t tj0 = ci * bk1;
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_ld; idx += 512u) {
                const uint32_t m = idx / bk1;
                const uint32_t dt = idx - m * bk1;
                sh.flat[dt * 16u + m] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
            __syncthreads();
            WmmaWidePipe2T3<1>(e_streams, sh.flat, ti, sub_lane, half_id, half_base, nt_k, tj0, bk1, acc1);
            __syncthreads();
        }
        emit_tile(0, acc1[0]);
        return;
    }

    const uint32_t bk2 = ((nt_k & 31u) == 0u) ? 32u : (((nt_k % 24u) == 0u) ? 24u : 0u);
    if (live_tok_tiles == 2 && bk2 != 0u) {
        const uint32_t n_chunks = nt_k / bk2;
        const uint32_t c0 = (blk * 3u + blockIdx.y) % n_chunks;
        int32x8_t acc2[2] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
        const uint32_t total_ld = bk2 * 32u;
        for (uint32_t cs = 0; cs < n_chunks; ++cs) {
            uint32_t ci = c0 + cs;
            if (ci >= n_chunks) ci -= n_chunks;
            const uint32_t tj0 = ci * bk2;
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_ld; idx += 512u) {
                const uint32_t m = idx / bk2;
                const uint32_t dt = idx - m * bk2;
                sh.flat[(dt * 2u + (m >> 4)) * 16u + (m & 15u)] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
            __syncthreads();
            WmmaWidePipe2T3<2>(e_streams, sh.flat, ti, sub_lane, half_id, half_base, nt_k, tj0, bk2, acc2);
            __syncthreads();
        }
        emit_tile(0, acc2[0]);
        __syncthreads();
        emit_tile(1, acc2[1]);
        return;
    }

    int32x8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t live_m_padded = static_cast<uint32_t>(live_tok_tiles) * 16u;
    for (uint32_t tj0 = 0; tj0 < nt_k; tj0 += kPrefillBkTiles) {
        const uint32_t n_tj = min(kPrefillBkTiles, nt_k - tj0);
        {
            const uint32_t m = static_cast<uint32_t>(tid) >> 4;
            const uint32_t dt = static_cast<uint32_t>(tid) & 15u;
            if (m < live_m_padded && dt < n_tj) {
                sh.b16[dt][m >> 4][m & 15u] =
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
                sh.b16[dt][m >> 4][m & 15u] =
                    (static_cast<int>(m) < m_rows)
                        ? act_v4[static_cast<uint64_t>(s_tok[m]) * nt_k + tj0 + dt]
                        : int32x4_t{0, 0, 0, 0};
            }
        }
        __syncthreads();
        WmmaChunkT3(e_streams, sh.b16, ti, sub_lane, half_id, half_base, nt_k, tj0, n_tj, live_tok_tiles, acc);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= live_tok_tiles) break;
        emit_tile(j, acc[j]);
        if (j + 1 < live_tok_tiles) __syncthreads();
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

    tf_ds_cgptr_t<uint16_t> x_row = tf_ds_gconst<uint16_t>(a.x) + static_cast<uint64_t>(row) * a.ldx;
    tf_ds_cgptr_t<uint32_t> sig = tf_ds_gconst<uint32_t>(a.gu_sign_in);

    __shared__ float s_x[5120];
    __shared__ float s_max[20];
    __shared__ int32_t s_sum[20];

    const uint32_t b1024 = static_cast<uint32_t>(blk5) * 1024u;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const uint32_t s = static_cast<uint32_t>(it * 4 + sub_wave);
        const uint32_t col0 = b1024 + s * 128u + static_cast<uint32_t>(lane) * 4u;
        const uint32_t sw = sig[col0 >> 5];
        const uint32_t sb = col0 & 31u;
        float v[4];
        tf_ds_load_bf16x4(x_row + col0, v);
        v[0] = ((sw >> (sb + 0u)) & 1u) ? -v[0] : v[0];
        v[1] = ((sw >> (sb + 1u)) & 1u) ? -v[1] : v[1];
        v[2] = ((sw >> (sb + 2u)) & 1u) ? -v[2] : v[2];
        v[3] = ((sw >> (sb + 3u)) & 1u) ? -v[3] : v[3];
        tf_ds_wht128(v);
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
    tf_ds_gptr_t<int8_t> dst = tf_ds_gmut<int8_t>(a.act_i8) + static_cast<uint64_t>(row) * 5120ULL + base;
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
            tf_ds_gmut<float>(a.act_scale)[row] = amax / 127.0f;
            tf_ds_gmut<int32_t>(a.act_sum)[row] = ws;
        }
    }
}

/* 2. Mid Hadamard rot_in=128 + dynamic A8 quantize on compacted FP32 mid [total_active, inter] (per-expert sign_in).
 * Grid: (max_slots, 1, 1), Block: 288 (9 waves; 1 iter for TP2 inter=1152, 2 iters for EP2 inter=2304, zero WHT LDS). */
extern "C" __global__ void __launch_bounds__(288) tf_ds_fitq_rot_quant_mid_f32(tf_ds_fitq_moe_args a) {
    const uint32_t total_active = tf_ds_gconst<uint32_t>(a.counters)[1];
    const uint32_t pos = blockIdx.x;
    if (pos >= total_active) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t inter = a.inter;
    const uint32_t n_blocks = inter >> 7;        // 9 for 1152, 18 for 2304
    const int n_it = static_cast<int>((n_blocks + 8u) / 9u);
    const uint32_t sig_stride = inter >> 5;      // 36 for 1152, 72 for 2304

    const int32_t le = tf_ds_gconst<int32_t>(a.rows_expert)[pos];
    tf_ds_cgptr_t<tf_ds_f32x4_t> x_row4 = tf_ds_gconst<tf_ds_f32x4_t>(a.mid) +
                                          static_cast<uint64_t>(pos) * (inter >> 2);
    tf_ds_cgptr_t<uint32_t> sig = tf_ds_gconst<uint32_t>(a.down_sign_in) + static_cast<uint64_t>(le) * sig_stride;

    __shared__ float s_max[9];
    __shared__ int32_t s_sum[9];

    constexpr float kInvSqrt128 = 0.08838834764831844f;
    float r_v[2][4];
    float local_max = 0.0f;
    for (int it = 0; it < n_it; ++it) {
        const uint32_t b = static_cast<uint32_t>(wave * n_it + it);
        if (b < n_blocks) {
            const uint32_t col0 = b * 128u + static_cast<uint32_t>(lane) * 4u;
            const tf_ds_f32x4_t f = x_row4[col0 >> 2];
            const uint32_t sw = sig[col0 >> 5];
            const uint32_t sb = col0 & 31u;
            float v[4];
            v[0] = ((sw >> (sb + 0u)) & 1u) ? -f[0] : f[0];
            v[1] = ((sw >> (sb + 1u)) & 1u) ? -f[1] : f[1];
            v[2] = ((sw >> (sb + 2u)) & 1u) ? -f[2] : f[2];
            v[3] = ((sw >> (sb + 3u)) & 1u) ? -f[3] : f[3];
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
    tf_ds_gptr_t<uint32_t> dst_u32 = tf_ds_gmut<uint32_t>(a.act_i8) + static_cast<uint64_t>(pos) * (inter >> 2);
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
            tf_ds_gmut<float>(a.act_scale)[pos] = amax / 127.0f;
            tf_ds_gmut<int32_t>(a.act_sum)[pos] = ws;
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
    tf_ds_cgptr_t<int32_t> pick = tf_ds_gconst<int32_t>(a.pick);
    tf_ds_gptr_t<int32_t> rows_token = tf_ds_gmut<int32_t>(a.rows_token);
    tf_ds_gptr_t<int32_t> rows_expert = tf_ds_gmut<int32_t>(a.rows_expert);
    tf_ds_gptr_t<int32_t> slot_to_pos = tf_ds_gmut<int32_t>(a.slot_to_pos);
    tf_ds_gptr_t<tf_ds_u32x2_t> groups = tf_ds_gmut<tf_ds_u32x2_t>(a.groups);
    tf_ds_gptr_t<uint32_t> counters = tf_ds_gmut<uint32_t>(a.counters);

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
        groups[g_excl + k] = {static_cast<uint32_t>(tid) | (m << 16), c_excl + off};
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
    tf_ds_cgptr_t<int32_t> pick = tf_ds_gconst<int32_t>(a.pick);
    tf_ds_gptr_t<int32_t> rows_token = tf_ds_gmut<int32_t>(a.rows_token);
    tf_ds_gptr_t<int32_t> rows_expert = tf_ds_gmut<int32_t>(a.rows_expert);
    tf_ds_gptr_t<int32_t> slot_to_pos = tf_ds_gmut<int32_t>(a.slot_to_pos);
    tf_ds_gptr_t<int32_t> tiles = tf_ds_gmut<int32_t>(a.groups);
    tf_ds_gptr_t<int32_t> bounds = tf_ds_gmut<int32_t>(a.bounds);
    tf_ds_gptr_t<uint32_t> counters = tf_ds_gmut<uint32_t>(a.counters);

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

/* 5. Grouped Decode Gate+Up 128-row KSplit4 2-Pass (t3, MaxGroup=8, K=5120, DirectB64 + s_load_b128).
 * Grid: (inter / 128, max_slots, 1), Block: 512. 48 VGPRs, 0 spills, 20.5 KiB LDS. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_gateup_dec_ks4_t3(tf_ds_fitq_moe_args a) {
    constexpr int kMaxGroup = 8;
    const uint32_t gidx = blockIdx.y;
    const uint32_t n_groups = __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0]);
    if (gidx >= n_groups) return;

    const uint32_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const tf_ds_u32x2_t grp = tf_ds_gconst<tf_ds_u32x2_t>(a.groups)[gidx];
    const uint32_t le = __builtin_amdgcn_readfirstlane(grp.x & 0xFFFFu);
    const int m = static_cast<int>(__builtin_amdgcn_readfirstlane(grp.x >> 16));
    const uint32_t start = __builtin_amdgcn_readfirstlane(grp.y);

    const uint32_t half_n = a.inter;
    const uint32_t full_n = half_n * 2u;
    const uint32_t nt_k = a.d >> 4;
    const uint64_t expert_stride_words = static_cast<uint64_t>(full_n >> 4) * nt_k * 24ULL;

    __shared__ float s_y[2][kMaxGroup][128];
    __shared__ int32_t s_tmp[3][kMaxGroup][128];
    __shared__ int32_t s_tok[kMaxGroup];
    __shared__ float s_sc[kMaxGroup];
    __shared__ float s_ct[kMaxGroup];

    if (tid < m) {
        const int32_t tok = tf_ds_gconst<int32_t>(a.rows_token)[start + static_cast<uint32_t>(tid)];
        s_tok[tid] = tok;
        s_sc[tid] = tf_ds_gconst<float>(a.act_scale)[tok] * a.unit_gu;
        s_ct[tid] = a.c_shift * static_cast<float>(tf_ds_gconst<int32_t>(a.act_sum)[tok]);
    }
    __syncthreads();

    int32_t r_tok[kMaxGroup];
#pragma unroll
    for (int i = 0; i < kMaxGroup; ++i)
        r_tok[i] = (i < m) ? __builtin_amdgcn_readfirstlane(s_tok[i]) : 0;

    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 = tf_ds_gconst<tf_ds_u32x4_t>(a.act_i8);
    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.gu_streams) +
                                        static_cast<uint64_t>(le) * expert_stride_words;
    tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.gu_s_row) +
                                   static_cast<uint64_t>(le) * full_n;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7));
    const uint32_t ti_base = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;

#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t ti = (pass ? (half_n >> 4) : 0u) + ti_base;
        int32_t acc[kMaxGroup];
        if (m == 1)      AccumulateRowDirectT3<4, 1, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, acc);
        else if (m == 2) AccumulateRowDirectT3<4, 2, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, acc);
        else if (m == 3) AccumulateRowDirectT3<4, 3, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, acc);
        else if (m == 4) AccumulateRowDirectT3<4, 4, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, acc);
        else if (m == 5) AccumulateRowDirectT3<4, 5, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, acc);
        else if (m == 6) AccumulateRowDirectT3<4, 6, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, acc);
        else if (m == 7) AccumulateRowDirectT3<4, 7, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, acc);
        else             AccumulateRowDirectT3<4, 8, kMaxGroup, false>(e_streams, act_v4, r_tok, 0u, ti, r_in_tile, nt_k, ks, acc);

        if (ks > 0u) {
#pragma unroll
            for (int i = 0; i < kMaxGroup; ++i) {
                if (i < m) s_tmp[ks - 1u][i][row_local] = acc[i];
            }
        }
        __syncthreads();
        if (ks == 0u) {
            const float sr = __half2float(__ushort_as_half(
                sr_e[(pass ? half_n : 0u) + blk * 128u + static_cast<uint32_t>(row_local)]));
#pragma unroll
            for (int i = 0; i < kMaxGroup; ++i) {
                if (i < m) {
                    const float tot = static_cast<float>(
                        acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local] + s_tmp[2][i][row_local]);
                    s_y[pass][i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr;
                }
            }
        }
        __syncthreads();
    }

    const int is_up = wave >> 3;
    const int tok_w = wave & 7;
    if (tok_w < m) {
        tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.gu_out_signs) +
                                       static_cast<uint64_t>(le) * ((full_n + 31u) >> 5);
        tf_ds_unrotate_out128_wave(s_y[is_up][tok_w], os_e, (is_up ? half_n : 0u) + blk * 128u, lane);
    }
    __syncthreads();

    tf_ds_gptr_t<float> mid = tf_ds_gmut<float>(a.mid);
    const int total_out = m * 128;
    for (int idx = tid; idx < total_out; idx += 512) {
        const int dmi = idx >> 7;
        const int r = idx & 127;
        const uint64_t out_idx = static_cast<uint64_t>(start + static_cast<uint32_t>(dmi)) * half_n +
                                 blk * 128u + static_cast<uint32_t>(r);
        mid[out_idx] = tf_ds_act_swiglu_clamp(s_y[0][dmi][r], s_y[1][dmi][r], a.swiglu_limit);
    }
}

/* 6. Grouped Decode Down 128-row KSplit4 (t3, MaxGroup=8, K=1152/2304, DirectB64 + s_load_b128).
 * Grid: (d / 128 = 40, max_slots, 1), Block: 512. 48 VGPRs, 0 spills, 16.5 KiB LDS. */
extern "C" __global__ void __launch_bounds__(512) tf_ds_fitq_down_dec_t3(tf_ds_fitq_moe_args a) {
    constexpr int kMaxGroup = 8;
    const uint32_t gidx = blockIdx.y;
    const uint32_t n_groups = __builtin_amdgcn_readfirstlane(tf_ds_gconst<uint32_t>(a.counters)[0]);
    if (gidx >= n_groups) return;

    const uint32_t blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const tf_ds_u32x2_t grp = tf_ds_gconst<tf_ds_u32x2_t>(a.groups)[gidx];
    const uint32_t le = __builtin_amdgcn_readfirstlane(grp.x & 0xFFFFu);
    const int m = static_cast<int>(__builtin_amdgcn_readfirstlane(grp.x >> 16));
    const uint32_t start = __builtin_amdgcn_readfirstlane(grp.y);

    const uint32_t nt_k = a.inter >> 4;
    const uint64_t expert_stride_words = static_cast<uint64_t>(a.d >> 4) * nt_k * 24ULL;

    __shared__ float s_y[kMaxGroup][128];
    __shared__ int32_t s_tmp[3][kMaxGroup][128];
    __shared__ float s_sc[kMaxGroup];
    __shared__ float s_ct[kMaxGroup];

    if (tid < m) {
        const uint32_t pos = start + static_cast<uint32_t>(tid);
        s_sc[tid] = tf_ds_gconst<float>(a.act_scale)[pos] * a.unit_down;
        s_ct[tid] = a.c_shift * static_cast<float>(tf_ds_gconst<int32_t>(a.act_sum)[pos]);
    }
    __syncthreads();

    tf_ds_cgptr_t<tf_ds_u32x4_t> act_v4 = tf_ds_gconst<tf_ds_u32x4_t>(a.act_i8);
    tf_ds_cgptr_t<uint32_t> e_streams = tf_ds_gconst<uint32_t>(a.down_streams) +
                                        static_cast<uint64_t>(le) * expert_stride_words;
    const int row_local = tid & 127;
    const uint32_t ks = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tid >> 7));
    const uint32_t ti = blk * 8u + static_cast<uint32_t>(row_local >> 4);
    const int r_in_tile = row_local & 15;

    int32_t dummy_tok[kMaxGroup];
    int32_t acc[kMaxGroup];
    if (m == 1)      AccumulateRowDirectT3<4, 1, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, acc);
    else if (m == 2) AccumulateRowDirectT3<4, 2, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, acc);
    else if (m == 3) AccumulateRowDirectT3<4, 3, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, acc);
    else if (m == 4) AccumulateRowDirectT3<4, 4, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, acc);
    else if (m == 5) AccumulateRowDirectT3<4, 5, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, acc);
    else if (m == 6) AccumulateRowDirectT3<4, 6, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, acc);
    else if (m == 7) AccumulateRowDirectT3<4, 7, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, acc);
    else             AccumulateRowDirectT3<4, 8, kMaxGroup, true>(e_streams, act_v4, dummy_tok, start, ti, r_in_tile, nt_k, ks, acc);

    if (ks > 0u) {
#pragma unroll
        for (int i = 0; i < kMaxGroup; ++i) {
            if (i < m) s_tmp[ks - 1u][i][row_local] = acc[i];
        }
    }
    __syncthreads();

    if (ks == 0u) {
        tf_ds_cgptr_t<uint16_t> sr_e = tf_ds_gconst<uint16_t>(a.down_s_row) +
                                       static_cast<uint64_t>(le) * a.d;
        const float sr_v = __half2float(__ushort_as_half(
            sr_e[blk * 128u + static_cast<uint32_t>(row_local)]));
#pragma unroll
        for (int i = 0; i < kMaxGroup; ++i) {
            if (i < m) {
                const float tot = static_cast<float>(
                    acc[i] + s_tmp[0][i][row_local] + s_tmp[1][i][row_local] + s_tmp[2][i][row_local]);
                s_y[i][row_local] = (tot - s_ct[i]) * s_sc[i] * sr_v;
            }
        }
    }
    __syncthreads();

    if (wave < m) {
        tf_ds_cgptr_t<uint32_t> os_e = tf_ds_gconst<uint32_t>(a.down_out_signs) +
                                       static_cast<uint64_t>(le) * ((a.d + 31u) >> 5);
        tf_ds_unrotate_out128_wave(s_y[wave], os_e, blk * 128u, lane);
    }
    __syncthreads();

    tf_ds_gptr_t<float> down_out = tf_ds_gmut<float>(a.down_out);
    const int total_out = m * 128;
    for (int idx = tid; idx < total_out; idx += 512) {
        const int dmi = idx >> 7;
        const int r = idx & 127;
        down_out[static_cast<uint64_t>(start + static_cast<uint32_t>(dmi)) * a.d + blk * 128u +
                 static_cast<uint32_t>(r)] = s_y[dmi][r];
    }
}

/* 7. Prefill Compacted Gate+Up 128-row WMMA (t3, adaptive WideBK=64/32/16 + 2x weight pipeline + 1-barrier wave-fused epilogue).
 * Grid: (inter / 128, max_tiles, 1), Block: 512 (2 WGs/CU = 16 waves/SIMD via waves_per_eu(16, 16)). */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16))) tf_ds_fitq_gateup_pre_t3(tf_ds_fitq_moe_args a) {
    FitqPrefillT3Body<false>(a);
}

/* 8. Prefill Compacted Down 256-row WMMA (t3, adaptive WideBK=48/24/16 + 2x weight pipeline + 1-barrier wave-fused epilogue).
 * Grid: (d / 256 = 20, max_tiles, 1), Block: 512 (2 WGs/CU = 16 waves/SIMD via waves_per_eu(16, 16)). */
extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(16, 16))) tf_ds_fitq_down_pre_t3(tf_ds_fitq_moe_args a) {
    FitqPrefillT3Body<true>(a);
}

/* 9. EP=2/TP=2 Vectorized Weighted Combine: out[r, col] = sum_{k=0..top_k-1, local} wts[r, k] * down_out[pos, col].
 * Writes 0.0f if no local experts were selected for token r. Requires d % 4 == 0 and ldo % 4 == 0.
 * Grid: (((d / 4) + 255) / 256 = 5, rows, 1), Block: 256. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_fitq_combine(tf_ds_fitq_moe_args a) {
    const uint32_t r = blockIdx.y;
    const uint32_t col4 = blockIdx.x * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t d4 = a.d >> 2;
    if (r >= a.rows || col4 >= d4) return;

    tf_ds_cgptr_t<int32_t> slot_to_pos = tf_ds_gconst<int32_t>(a.slot_to_pos);
    tf_ds_cgptr_t<float> wts = tf_ds_gconst<float>(a.wts);
    tf_ds_cgptr_t<tf_ds_f32x4_t> down_out = tf_ds_gconst<tf_ds_f32x4_t>(a.down_out);
    tf_ds_gptr_t<tf_ds_f32x4_t> out = tf_ds_gmut<tf_ds_f32x4_t>(a.out);

    tf_ds_f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t tk = a.top_k;
    for (uint32_t k = 0; k < tk; ++k) {
        const int32_t pos = __builtin_amdgcn_readfirstlane(slot_to_pos[r * tk + k]);
        if (pos >= 0) {
            const float w = tf_ds_readfirstlane_f32(wts[r * a.pick_stride + k]);
            const tf_ds_f32x4_t v = down_out[static_cast<uint64_t>(pos) * d4 + col4];
            acc[0] = fmaf(w, v[0], acc[0]);
            acc[1] = fmaf(w, v[1], acc[1]);
            acc[2] = fmaf(w, v[2], acc[2]);
            acc[3] = fmaf(w, v[3], acc[3]);
        }
    }
    out[static_cast<uint64_t>(r) * (a.ldo >> 2) + col4] = acc;
}
