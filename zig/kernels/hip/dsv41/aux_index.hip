/* w-tri: the indexer's scores of a prompt chunk for gfx1151 (wave32 WMMA), replacing the Triton _index_score_rows
 * (kernels.py at 222a9c0b) on the prompt path. ADAPTER.md section 6: group "aux", one by-value struct
 * (tf_ds_aux_index_args, abi.h), registered in registry.json.
 *
 * What it computes, for each row r and key t < n (32 index heads of dimension 128):
 *   score[r, t] = sum_h relu(q[r, h] . k[t]) * w[r, h] in fp32 (the head sum in a fixed order: the 8 heads
 *   16 g + 2 i + j of a lane in i order for g = 0 then g = 1, then the lane pair j = 0, 1), -inf at t >= vis[r];
 *   k[t] from the FP4 cache (byte j: element j | element j + 64 << 4; an E8M0 scale per 32 elements), decoded
 *   exactly to bf16; q, w bf16. flags bit 0: the int64 top-k keys (the score's bits in total order above, ~t below,
 *   -0 as +0) instead of fp32 scores; bit 1 (with keys): each 64-key tile's largest key into tmax [rows, nt].
 *   A key tile wholly at or past every row's visible count is written without its dots (all -inf).
 * Work: a workgroup a group of 8 rows and a range of the key tiles (grid y splits the tiles: few rows still fill the
 * GPU), each tile of 64 in turn (read and decoded once for the 8 rows, staged into one of two LDS buffers while the
 * other is in use: one barrier per tile); wave w: row w, all 32 heads, its Q fragments in registers (two 16-head
 * halves sharing each key fragment); Q K^T by WMMA.
 * A row's results depend on its own inputs only (row invariance), never on the row group or the split. */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"

typedef __bf16 tf_bf16x16 __attribute__((ext_vector_type(16)));
typedef float tf_f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int IH = 32, ID = 128, RT = 8, NT = 64, KPAD = ID + 8;

template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

__device__ inline void lds_sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

__device__ inline float e2m1(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t bits = m >= 2u ? ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22)) : (m == 1u ? 0x3F000000u : 0u);
    return __uint_as_float(bits | ((c & 8u) << 28));
}

// bf16 bits of a float whose low 16 bits are zero (an E2M1 value times a power of two), by truncation
__device__ inline uint32_t bf16_exact(float v) { return __float_as_uint(v) >> 16; }

typedef unsigned short tf_u16x2 __attribute__((ext_vector_type(2)));

// Four E2M1 codes (the low nibbles of c's bytes, element k in byte k) times 2^(e - 127) for 2 <= e <= 252 (o2: the
// exponent offset (e - 127) << 7 in both 16-bit halves), as two words of bf16 pairs (elements 0, 1 and 2, 3): the
// unscaled bf16 bytes by byte-permute tables, the sign or-ed in, the offset added to every nonzero value's exponent
// (no carry into the sign: the exponent stays within 1..254). Bits equal to bf16(e2m1 * 2^(e - 127)).
__device__ inline void fp4x4_e8(uint32_t c, uint32_t o2, uint32_t& lo, uint32_t& hi) {
    const uint32_t m = c & 0x07070707u;
    const uint32_t hb = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, m) | ((c & 0x08080808u) << 4);
    const uint32_t lb = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, m);
    const uint32_t nz = __builtin_amdgcn_perm(0xFFFFFFFFu, 0xFFFFFF00u, m);      // 0xFF where the magnitude is nonzero
    const uint32_t p0 = __builtin_amdgcn_perm(hb, lb, 0x05010400u), p1 = __builtin_amdgcn_perm(hb, lb, 0x07030602u);
    const uint32_t n0 = __builtin_amdgcn_perm(nz, nz, 0x01010000u) & o2;
    const uint32_t n1 = __builtin_amdgcn_perm(nz, nz, 0x03030202u) & o2;
    tf_u16x2 a, b, x, y;
    __builtin_memcpy(&a, &p0, 4);
    __builtin_memcpy(&b, &p1, 4);
    __builtin_memcpy(&x, &n0, 4);
    __builtin_memcpy(&y, &n1, 4);
    a += x;
    b += y;
    __builtin_memcpy(&lo, &a, 4);
    __builtin_memcpy(&hi, &b, 4);
}

template <class P> __device__ inline tf_bf16x16 frag(const P* p) {
    const tf_u32x4 lo = *reinterpret_cast<const tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

__device__ inline tf_bf16x16 frag_g(const TF_GLOBAL __bf16* p) {
    const tf_u32x4 lo = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

// topk_indices' int64 key of score s at column t
__device__ inline int64_t score_key(float s, int64_t t) {
    uint32_t bits = __float_as_uint(s);
    if (s == 0.f) bits = 0u;                                   // -0 as +0 (score + 0.0)
    const int32_t sb = (int32_t)bits;
    const uint32_t ord = (uint32_t)(sb < 0 ? (sb ^ 0x7FFFFFFF) : sb);
    return (int64_t)(((uint64_t)ord << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)t));
}

// One staged key quarter of this thread: key t / 4, elements 32 (t % 4) .. + 32 (2 x 16 code bytes, one scale)
struct Quarter {
    tf_u32x4 c0, c1;
    uint32_t scale;
};

// Shared FP4 E2M1 + E8M0 quarter decoder into double-buffered LDS kc[b][sk][sq * 32] (used by index_rows & index_dec).
__device__ inline void stage_quarter(const Quarter& cur, __bf16 kc[2][NT][KPAD], int b, int sk, int sq) {
    const bool upper = sq >= 2;
    const uint32_t cw[8] = {cur.c0.x, cur.c0.y, cur.c0.z, cur.c0.w, cur.c1.x, cur.c1.y, cur.c1.z, cur.c1.w};
    uint32_t wd[16];
    const int e = (int)cur.scale;
    if (e >= 2 && e <= 252) {
        const uint32_t o16 = (uint32_t)((e - 127) << 7) & 0xFFFFu;
#pragma unroll
        for (int iw = 0; iw < 8; ++iw)
            fp4x4_e8(upper ? cw[iw] >> 4 : cw[iw], o16 | (o16 << 16), wd[2 * iw], wd[2 * iw + 1]);
    } else {
        const float sc = __uint_as_float(cur.scale << 23);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t word = cw[i >> 1];
            const uint32_t b0 = (word >> (16 * (i & 1))) & 0xFFu, b1 = (word >> (16 * (i & 1) + 8)) & 0xFFu;
            wd[i] = bf16_exact(e2m1(upper ? b0 >> 4 : b0 & 15u) * sc) |
                    (bf16_exact(e2m1(upper ? b1 >> 4 : b1 & 15u) * sc) << 16);
        }
    }
    tf_u32x4* dst = reinterpret_cast<tf_u32x4*>(&kc[b][sk][sq * 32]);
#pragma unroll
    for (int v = 0; v < 4; ++v) dst[v] = tf_u32x4{wd[4 * v], wd[4 * v + 1], wd[4 * v + 2], wd[4 * v + 3]};
}
}  // namespace

// 8 rows x 64 keys per step: 8 waves (row w = wave w), 32 lanes (l16: 16 keys, hi: heads 2 i + hi).
// POOLED = false keeps the unpooled kernel's ISA/VGPR/SGPR untouched (0% overhead);
// POOLED = true (Phase 9C P2) checks all 8 rows x 8 blocks in 2 coalesced u8 loads + 2 __ballots, skipping
// masked-out 64-key tiles (FP4 load + decode + barrier) and 16-key subtiles (16 WMMAs) with wave-uniform SGPR masks.
template <bool POOLED>
__device__ __forceinline__ void index_rows_body(tf_ds_aux_index_args a) {
    __shared__ __attribute__((aligned(32))) __bf16 kc[2][NT][KPAD];   // two key tiles, bf16, rows padded (2 x 17 KB)
    __shared__ float w_s[RT][IH];                                      // POOLED: head weights in LDS (-16 VGPRs, 1 KB)

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int r0 = blockIdx.x * RT, row = r0 + w;
    const bool live = row < a.rows;
    const bool keys = (a.flags & 1) != 0, tmax_on = (a.flags & 2) != 0;
    const int n = a.n, nt = a.nt, pool_ms = a.pool_ms, cb = a.cb;

    // this wave's Q fragments (row, head 16 g + l16, 8 k-steps) and head weights (head 16 g + 2 i + hi).
    // POOLED stages w into w_s[RT][IH] in LDS (-16 VGPRs, 0-bit exact, guarantees 0 spills).
    tf_bf16x16 qf[2][8];
    float wv[2][8];
    int64_t vis = 0;
    if constexpr (POOLED) {
        w_s[w][lane] = live ? __uint_as_float((uint32_t)gp<const uint16_t>(a.w)[(int64_t)row * IH + lane] << 16) : 0.f;
    }
    if (live) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const TF_GLOBAL __bf16* q = gp<const __bf16>(a.q) + ((int64_t)row * IH + g * 16 + l16) * ID;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) qf[g][ks] = frag_g(q + ks * 16);
            if constexpr (!POOLED) {
                const TF_GLOBAL uint16_t* wr = gp<const uint16_t>(a.w) + (int64_t)row * IH + g * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) wv[g][i] = __uint_as_float((uint32_t)wr[2 * i + hi] << 16);
            }
        }
        vis = gp<const int64_t>(a.vis)[row];
    }
    // the group's largest visible count: tiles at or past it hold -inf for every row of the group
    int64_t vmax = 0;
#pragma unroll
    for (int i = 0; i < RT; ++i)
        if (r0 + i < a.rows) {
            const int64_t v = gp<const int64_t>(a.vis)[r0 + i];
            vmax = v > vmax ? v : vmax;
        }
    const int live_tiles = (int)((vmax + NT - 1) / NT) < nt ? (int)((vmax + NT - 1) / NT) : nt;

    // Phase 9C (P2): Check all 8 rows x 8 blocks (64 keys) of tile kt in 2 coalesced u8 loads + 2 __ballots.
    // Every wave gets identical wave-uniform SGPRs (lo32 for rows 0..3, hi32 for rows 4..7). cb is a power of 2 >= 8.
    const int cb_sh = POOLED ? (__ffs(cb) - 1) : 3;
    auto load_tile_masks = [&](int kt, uint32_t& my_mask) -> bool {
        if constexpr (!POOLED) {
            my_mask = 0xFFu;
            return true;
        } else {
            const int r_sub = lane >> 3;
            const int blk = lane & 7;
            const int t_blk = kt * NT + blk * 8;
            const bool in_n = (t_blk < n);
            const int row0 = r0 + r_sub;
            const int row1 = r0 + r_sub + 4;
            const int b_idx = t_blk >> cb_sh;
            bool ok0 = false, ok1 = false;
            if (in_n && row0 < a.rows) ok0 = gp<const uint8_t>(a.pool)[(int64_t)row0 * pool_ms + b_idx] != 0;
            if (in_n && row1 < a.rows) ok1 = gp<const uint8_t>(a.pool)[(int64_t)row1 * pool_ms + b_idx] != 0;
            const uint32_t lo32 = (uint32_t)__ballot(ok0);
            const uint32_t hi32 = (uint32_t)__ballot(ok1);
            my_mask = ((w < 4 ? (lo32 >> (w * 8)) : (hi32 >> ((w - 4) * 8))) & 0xFFu);
            return (lo32 | hi32) != 0u;
        }
    };

    const int sk = tid >> 2, sq = tid & 3;                    // the staged key and quarter of this thread
    auto load = [&](int kt, Quarter& qd) {
        const int64_t t = (int64_t)kt * NT + sk;
        if (t >= n) {
            qd.c0 = qd.c1 = tf_u32x4{0, 0, 0, 0};
            qd.scale = 0;
            return;
        }
        const TF_GLOBAL tf_u32x4* cp = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(
            gp<const uint8_t>(a.k) + t * (ID / 2) + (sq & 1) * 32);
        qd.c0 = cp[0];
        qd.c1 = cp[1];
        qd.scale = gp<const uint8_t>(a.ks)[t * (ID / 32) + sq];
    };
    // decode a staged quarter exactly to bf16 into buffer b
    auto stage = [&](const Quarter& cur, int b) { stage_quarter(cur, kc, b, sk, sq); };

    Quarter nxt;
    // this workgroup's key tiles tb .. te - 1: split blockIdx.y of gridDim.y (a chunk of few rows spreads its keys over
    // more workgroups; a key's results do not depend on the split); tiles tb .. le - 1 hold visible keys
    const int per = (nt + (int)gridDim.y - 1) / (int)gridDim.y, tb = (int)blockIdx.y * per;
    const int te = tb + per < nt ? tb + per : nt, le = live_tiles < te ? live_tiles : te;

    if constexpr (!POOLED) {
        if (tb < le) {
            load(tb, nxt);
            stage(nxt, 0);
            if (tb + 1 < le) load(tb + 1, nxt);
        }
        lds_sync();

        for (int kt = tb; kt < te; ++kt) {
            const int64_t t0 = (int64_t)kt * NT;
            if (kt >= le) {
                if (live) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int64_t t = t0 + j * 16 + l16;
                        if (hi == 0 && t < n) {
                            if (keys) gp<int64_t>(a.out)[(int64_t)row * n + t] = score_key(-__builtin_inff(), t);
                            else gp<float>(a.out)[(int64_t)row * n + t] = -__builtin_inff();
                        }
                    }
                    if (keys && tmax_on && lane == 0)
                        gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = score_key(-__builtin_inff(), t0);
                }
                continue;
            }
            const int b = (kt - tb) & 1;
            if (live) {
                int64_t best = INT64_MIN;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    tf_f32x8 acc0 = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0}, acc1 = acc0;
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const tf_bf16x16 kf = frag(&kc[b][j * 16 + l16][ks * 16]);
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[0][ks], kf, acc0);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[1][ks], kf, acc1);
                    }
                    float s = 0.f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) s += fmaxf(acc0[i], 0.f) * wv[0][i];
#pragma unroll
                    for (int i = 0; i < 8; ++i) s += fmaxf(acc1[i], 0.f) * wv[1][i];
                    s += __shfl_xor(s, 16, 32);
                    const int64_t t = t0 + j * 16 + l16;
                    if (t >= vis) s = -__builtin_inff();
                    if (t < n) {
                        if (keys) {
                            const int64_t key = score_key(s, t);
                            if (hi == 0) gp<int64_t>(a.out)[(int64_t)row * n + t] = key;
                            best = key > best ? key : best;
                        } else if (hi == 0) {
                            gp<float>(a.out)[(int64_t)row * n + t] = s;
                        }
                    }
                }
                if (keys && tmax_on) {
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const int64_t other = __shfl_xor(best, o, 32);
                        best = other > best ? other : best;
                    }
                    if (lane == 0) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = best;
                }
            }
            if (kt + 1 < le) {
                stage(nxt, b ^ 1);
                if (kt + 2 < le) load(kt + 2, nxt);
            }
            lds_sync();
        }
        return;
    }

    auto next_active = [&](int from_kt, uint32_t& out_mask) -> int {
        for (int k = from_kt; k < le; ++k) {
            uint32_t m = 0u;
            if (load_tile_masks(k, m)) {
                out_mask = m;
                return k;
            }
        }
        out_mask = 0u;
        return le;
    };
    uint32_t act0_mask = 0u, act1_mask = 0u;
    int act0 = next_active(tb, act0_mask);
    int act1 = (act0 < le) ? next_active(act0 + 1, act1_mask) : le;
    int act_buf = 0;
    if (act0 < le) {
        load(act0, nxt);
        stage(nxt, 0);
        if (act1 < le) load(act1, nxt);
    }
    lds_sync();

    for (int kt = tb; kt < te; ++kt) {
        const int64_t t0 = (int64_t)kt * NT;
        if (kt != act0) {
            if (live) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int64_t t = t0 + j * 16 + l16;
                    if (hi == 0 && t < n) {
                        if (keys) gp<int64_t>(a.out)[(int64_t)row * n + t] = score_key(-__builtin_inff(), t);
                        else gp<float>(a.out)[(int64_t)row * n + t] = -__builtin_inff();
                    }
                }
                if (keys && tmax_on && lane == 0)
                    gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = score_key(-__builtin_inff(), t0);
            }
            continue;
        }
        const int b = act_buf;
        if (live) {
            const uint32_t rmask = act0_mask;
            int64_t best = INT64_MIN;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t t = t0 + j * 16 + l16;
                if ((rmask & (3u << (2 * j))) == 0u) {
                    if (t < n) {
                        if (keys) {
                            const int64_t key = score_key(-__builtin_inff(), t);
                            if (hi == 0) gp<int64_t>(a.out)[(int64_t)row * n + t] = key;
                            best = key > best ? key : best;
                        } else if (hi == 0) {
                            gp<float>(a.out)[(int64_t)row * n + t] = -__builtin_inff();
                        }
                    }
                    continue;
                }
                tf_f32x8 acc0 = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0}, acc1 = acc0;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const tf_bf16x16 kf = frag(&kc[b][j * 16 + l16][ks * 16]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[0][ks], kf, acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[1][ks], kf, acc1);
                }
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) s += fmaxf(acc0[i], 0.f) * w_s[w][2 * i + hi];
#pragma unroll
                for (int i = 0; i < 8; ++i) s += fmaxf(acc1[i], 0.f) * w_s[w][16 + 2 * i + hi];
                s += __shfl_xor(s, 16, 32);
                if (t >= vis || (((rmask >> (2 * j + (l16 >> 3))) & 1u) == 0u)) s = -__builtin_inff();
                if (t < n) {
                    if (keys) {
                        const int64_t key = score_key(s, t);
                        if (hi == 0) gp<int64_t>(a.out)[(int64_t)row * n + t] = key;
                        best = key > best ? key : best;
                    } else if (hi == 0) {
                        gp<float>(a.out)[(int64_t)row * n + t] = s;
                    }
                }
            }
            if (keys && tmax_on) {
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const int64_t other = __shfl_xor(best, o, 32);
                    best = other > best ? other : best;
                }
                if (lane == 0) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = best;
            }
        }
        if (act1 < le) {
            stage(nxt, act_buf ^ 1);
            uint32_t act2_mask = 0u;
            const int act2 = next_active(act1 + 1, act2_mask);
            if (act2 < le) load(act2, nxt);
            act0 = act1;
            act0_mask = act1_mask;
            act1 = act2;
            act1_mask = act2_mask;
            act_buf ^= 1;
        } else {
            act0 = le;
        }
        lds_sync();
    }
}

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_index_rows_h32_d128(tf_ds_aux_index_args a) {
    index_rows_body<false>(a);
}

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_index_rows_pooled_h32_d128(tf_ds_aux_index_args a) {
    index_rows_body<true>(a);
}

/* Phase 8C: Native HIP decode indexer for gfx1151 (wave32 WMMA, 0 scratch), reusing fp4x4_e8/score_key above.
 * Replaces Triton _index_score (base, cand mask, tmax, dead_pad) and _index_score_cand (flags bit 5).
 * 8 waves = 2 head-halves (g=0,1) x 4 key subtiles of 16 (64 keys/tile). Grid (rows, splits, 1), block 256. */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_index_dec_h32_d128(tf_ds_aux_index_dec_args a) {
    __shared__ __attribute__((aligned(32))) __bf16 kc[2][NT][KPAD];
    __shared__ float s_half[2][NT];
    __shared__ int64_t s_tmax[4];

    const int row = blockIdx.x;
    if (row >= a.rows) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int g = w >> 2;   // 0 or 1 (16 heads each)
    const int j = w & 3;    // 0..3 (16 keys each)
    const bool keys = (a.flags & 1) != 0, tmax_on = (a.flags & 2) != 0, has_base = (a.flags & 4) != 0;
    const bool has_cand = (a.flags & 8) != 0, dead_pad = (a.flags & 16) != 0, cand_blks = (a.flags & 32) != 0;

    const int n = a.n, nout = a.nout, nt = a.nt, cs = a.cs, cb = a.cb;
    const int64_t vis = gp<const int64_t>(a.vis)[row];
    const int64_t kb = has_base ? gp<const int64_t>(a.kb)[row] : 0;

    tf_bf16x16 qf[8];
    float wv[8];
    {
        const TF_GLOBAL __bf16* q = gp<const __bf16>(a.q) + ((int64_t)row * IH + g * 16 + l16) * ID;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) qf[ks] = frag_g(q + ks * 16);
        const TF_GLOBAL uint16_t* wr = gp<const uint16_t>(a.w) + (int64_t)row * IH + g * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = __uint_as_float((uint32_t)wr[2 * i + hi] << 16);
    }

    const int total_nt = cand_blks ? ((nout + NT - 1) / NT) : nt;
    const int per = (total_nt + (int)gridDim.y - 1) / (int)gridDim.y;
    const int tb = (int)blockIdx.y * per;
    const int te = (tb + per < total_nt) ? (tb + per) : total_nt;
    const int live_tiles = cand_blks ? total_nt : (vis <= 0 ? 0 : (int)((vis + NT - 1) / NT));
    const int le = (live_tiles < te) ? live_tiles : te;

    const int sk = tid >> 2, sq = tid & 3;
    auto load = [&](int kt, Quarter& qd) {
        const int64_t pos_j = (int64_t)kt * NT + sk;
        int64_t t = pos_j;
        bool ok = false;
        if (cand_blks) {
            if (pos_j < nout) {
                const int32_t blk = gp<const int32_t>(a.cand)[(int64_t)row * cs + (pos_j / cb)];
                if (blk >= 0) {
                    t = (int64_t)blk * cb + (pos_j % cb);
                    ok = (t < n) && (t < vis);
                }
            }
        } else {
            ok = (t < n) && (t < vis);
        }
        if (!ok) {
            qd.c0 = qd.c1 = tf_u32x4{0, 0, 0, 0};
            qd.scale = 0;
            return;
        }
        const int64_t phys = kb + t;
        const TF_GLOBAL tf_u32x4* cp = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(
            gp<const uint8_t>(a.k) + phys * (ID / 2) + (sq & 1) * 32);
        qd.c0 = cp[0];
        qd.c1 = cp[1];
        qd.scale = gp<const uint8_t>(a.ks)[phys * (ID / 32) + sq];
    };
    auto stage = [&](const Quarter& cur, int b) { stage_quarter(cur, kc, b, sk, sq); };

    Quarter nxt;
    if (tb < le) {
        load(tb, nxt);
        stage(nxt, 0);
        if (tb + 1 < le) load(tb + 1, nxt);
    }
    lds_sync();

    for (int kt = tb; kt < te; ++kt) {
        const int64_t t0 = (int64_t)kt * NT;
        if (!cand_blks && kt >= live_tiles) {
            if (keys) {
                if (dead_pad) {
                    if (tid == 0 && tmax_on) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = INT64_MIN;
                } else {
                    if (g == 0 && hi == 0) {
                        const int64_t t = t0 + j * 16 + l16;
                        if (t < n) gp<int64_t>(a.out)[(int64_t)row * n + t] = score_key(-__builtin_inff(), t);
                    }
                    if (tid == 0 && tmax_on) gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = score_key(-__builtin_inff(), t0);
                }
            } else if (g == 0 && hi == 0) {
                const int64_t t = t0 + j * 16 + l16;
                if (t < n) gp<float>(a.out)[(int64_t)row * n + t] = -__builtin_inff();
            }
            continue;
        }
        const int b = (kt - tb) & 1;
        tf_f32x8 acc = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const tf_bf16x16 kf = frag(&kc[b][j * 16 + l16][ks * 16]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf[ks], kf, acc);
        }
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += fmaxf(acc[i], 0.f) * wv[i];
        s += __shfl_xor(s, 16, 32);
        if (g == 1 && hi == 0) s_half[b][j * 16 + l16] = s;
        if (kt + 1 < le) {
            stage(nxt, b ^ 1);
            if (kt + 2 < le) load(kt + 2, nxt);
        }
        lds_sync();

        if (g == 0 && hi == 0) {
            float sc = s + s_half[b][j * 16 + l16];
            const int64_t pos_j = t0 + j * 16 + l16;
            if (cand_blks) {
                if (pos_j < nout) {
                    const int32_t blk = gp<const int32_t>(a.cand)[(int64_t)row * cs + (pos_j / cb)];
                    const int64_t t = (int64_t)blk * cb + (pos_j % cb);
                    const bool ok = (blk >= 0) && (t < n);
                    if (!ok) {
                        gp<int64_t>(a.out)[(int64_t)row * nout + pos_j] = INT64_MIN;
                    } else {
                        if (t >= vis) sc = -__builtin_inff();
                        gp<int64_t>(a.out)[(int64_t)row * nout + pos_j] = score_key(sc, t);
                    }
                }
            } else {
                const int64_t t = pos_j;
                if (t >= vis) sc = -__builtin_inff();
                if (has_cand && t < n) {
                    if (gp<const uint8_t>(a.cand)[(int64_t)row * cs + (t / cb)] == 0)
                        sc = -__builtin_inff();
                }
                if (keys) {
                    int64_t key = INT64_MIN;
                    if (t < n) {
                        key = score_key(sc, t);
                        gp<int64_t>(a.out)[(int64_t)row * n + t] = key;
                    }
                    if (tmax_on) {
                        int64_t best = key;
#pragma unroll
                        for (int o = 1; o < 16; o <<= 1) {
                            const int64_t oth = __shfl_xor(best, o, 32);
                            best = oth > best ? oth : best;
                        }
                        if (l16 == 0) s_tmax[j] = best;
                    }
                } else if (t < n) {
                    gp<float>(a.out)[(int64_t)row * n + t] = sc;
                }
            }
        }
        if (!cand_blks && keys && tmax_on) {
            lds_sync();
            if (tid == 0) {
                int64_t best = s_tmax[0];
#pragma unroll
                for (int q = 1; q < 4; ++q) best = s_tmax[q] > best ? s_tmax[q] : best;
                gp<int64_t>(a.tmax)[(int64_t)row * nt + kt] = best;
            }
        }
    }
}

/* Phase 9D: Native HIP pruned-topk tile gather for gfx1151 (BN = 64 int64s = 512 B = 1 wave32 per tile, 8 tiles/WG).
 * Replaces Triton _gather_tiles bit-for-bit (0-bit exact): each wave loads its wave-uniform tile position TPOS[r, j],
 * copies 64 int64 keys via one coalesced b128 load/store per lane (nontemporal store for rows > 32 to eliminate MALL
 * write-allocate traffic; cached store for small decode windows rows <= 32 so aux_topk_i64 hits MALL).
 * Grid (ceil(kk / 8), rows, 1), block 256 (9 VGPR, 0 LDS, 0 scratch, 0 flat). */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_gather_tiles(tf_ds_aux_gather_tiles_args a) {
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int r = blockIdx.y;
    const int j = blockIdx.x * 8 + wave;
    if (r >= a.rows || j >= a.kk) return;

    const TF_GLOBAL int64_t* tpos_row = gp<const int64_t>(a.tpos) + (int64_t)r * a.kk;
    const TF_GLOBAL int64_t* keys_row = gp<const int64_t>(a.keys) + (int64_t)r * a.ks;
    TF_GLOBAL int64_t* out_row = gp<int64_t>(a.out) + (int64_t)r * ((int64_t)a.kk * 64) + (int64_t)j * 64;

    const int64_t pos = tpos_row[j];
    const int64_t n = a.n;
    const tf_u32x4 pad_v = {0u, 0x80000000u, 0u, 0x80000000u};  // {INT64_MIN, INT64_MIN}
    static constexpr int64_t PAD_KEY = (-9223372036854775807LL - 1LL);

    tf_u32x4 val;
    if (pos >= 0) {
        const int64_t bt0 = pos & ~63LL;
        const bool aligned16 = ((((uint64_t)(uintptr_t)keys_row) & 15ull) == 0ull);
        if (bt0 + 64 <= n && aligned16) {
            val = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(keys_row + bt0 + lane * 2);
        } else {
            const int64_t bt = bt0 + lane * 2;
            const int64_t v0 = (bt < n) ? keys_row[bt] : PAD_KEY;
            const int64_t v1 = (bt + 1 < n) ? keys_row[bt + 1] : PAD_KEY;
            int64_t pair[2] = {v0, v1};
            __builtin_memcpy(&val, pair, 16);
        }
    } else {
        val = pad_v;
    }

    TF_GLOBAL tf_u32x4* dst = reinterpret_cast<TF_GLOBAL tf_u32x4*>(out_row + lane * 2);
    __builtin_nontemporal_store(val, dst);
}
