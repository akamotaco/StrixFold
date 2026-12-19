/* w-tri: the mHC posted streams and mixes of a prompt chunk for gfx1151, replacing the Triton _hc_mix_pf (kernels.py
 * at 222a9c0b) on the prompt path. ADAPTER.md section 6: group "aux", one by-value struct (tf_ds_aux_hc_mix_args,
 * abi.h), registered in registry.json.
 *
 * What it computes, for each row r < rows (4 streams of D = 5120 columns; 40 mix blocks of 512 columns, block
 * b = 10 s + c holding columns 512 c .. + 512 of stream s):
 *   flags bit 0 (posted): y = bf16(sum_q g[q, r] in q order, fp32); the new streams xo[r, s] = bf16(fma(post[r, s], y,
 *   fma(comb[r, 3, s], x3, fma(comb[r, 2, s], x2, fma(comb[r, 0, s], x0, comb[r, 1, s] x1))))) (_hc_post's
 *   contraction), and the mixes below of xo; without it the mixes of x itself (xo, g, post, comb unused).
 *   part[r, b, m] = sum over the block's columns k in order of fma(xs[r, k], fn[m, 5120 s + k], .) for m < 24;
 *   part[r, b, 24] = the same of fma(xs, xs, .) (slots 25..31 untouched).
 * Work: a workgroup 32 rows x one 512-column chunk c of all four streams (each row's x, g read once), in steps of 8
 * rows x the whole chunk, so a row's 1 KB of a stream is read in one piece (128-column steps of 32 rows read 256-byte
 * pieces and ran at ~60% of a streaming kernel's bandwidth): every thread computes part of the step's streams into LDS
 * (and xo); then thread (s, row, group g) accumulates stream s's mixes 3 g .. 3 g + 2 (and the sum of squares) of the
 * step's row over the chunk's columns in order, in eight 64-column halves whose weights are staged in LDS as
 * wl[s][col][m] (loaded into registers two halves ahead). The next step's inputs load one item at each even half, after
 * the weights of two halves on, so a half's weights never wait on them (loads complete in order). Workgroups run
 * chunk-major (the ten chunks of a row group side by side, for DRAM locality); x, g and xo are streamed
 * non-temporally. A row's results depend on its own inputs only (row invariance), and each sum adds its terms in the
 * same column order as the 128-column version (the same bits).
 * Measured (p-pre2, gfx1151 warmed to ~2.1 GHz, world 2): 1,024 rows 0.66 ms (0.91 for the 128-column version; a
 * streaming kernel moving the same 126 MB takes 0.55 ms), 640 rows 0.43 (0.63), 128 rows 0.10 (0.21). */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"

typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t tf_u32x2 __attribute__((ext_vector_type(2)));
typedef float tf_f32x4 __attribute__((ext_vector_type(4)));
#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int D = 5120, HC = 4, WIDE = HC * D, NC = 10, KB = 512, NB = HC * NC, RB = 32;
constexpr int RS = 8, NSTEP = RB / RS, PITCH = KB + 8; // HC_ROWSTEP: a step is 8 rows x the whole 512-column chunk
constexpr int NQ = KB / 4;                             // column quads of a row
constexpr int NI = RS * NQ / 256;                      // a thread's (row, quad) items of a step
constexpr int WP = 25;                                 // a column's 24 weights in wl, padded (bank spread of the stores)

template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

__device__ inline void lds_sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

// fp32 -> bf16 bits, round to nearest even; NaN stays NaN
__device__ inline uint32_t bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__device__ inline float lo_f(uint32_t w) { return __uint_as_float(w << 16); }
__device__ inline float hi_f(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// One (row, column quad) item of a step: the 4 streams' x and the ranks' partial sums of y
struct Item {
    tf_u32x2 x[HC];
    tf_f32x4 g0, g1;
};
}  // namespace

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_hc_mix_pf_d5120(tf_ds_aux_hc_mix_args a) {
    __shared__ __attribute__((aligned(16))) uint16_t xs[HC][RS][PITCH];   // a step's streams, bf16 (33 KB)
    __shared__ float pc[RB][20];                                         // comb [j][s] then post [s] of each row
    __shared__ float wl[HC][64][WP];                                     // a 64-column half's weights [s][col][m] (25 KB)

    const int tid = threadIdx.x;
    const int r0 = (blockIdx.x / NC) * RB, c = blockIdx.x % NC, rows = a.rows;
    const bool posted = a.flags & 1;
    const int nsteps = min(NSTEP, (rows - r0 + RS - 1) / RS);   // (uniform: the steps with rows)

    if (posted) {
        for (int i = tid; i < RB * 20; i += 256) {
            const int rl = i / 20, e = i % 20, row = r0 + rl;
            float v = 0.f;
            if (row < rows) v = e < 16 ? gp<const float>(a.comb)[(int64_t)row * 16 + e] : gp<const float>(a.post)[(int64_t)row * 4 + e - 16];
            pc[rl][e] = v;
        }
    }
    // a step's input item k: k * 256 + tid is row r0 + step RS + item / NQ, quad item % NQ (a wave: 128 columns of one
    // row); a row past the end reads the last row (never stored), so every wave issues the same loads (exact waits)
    auto load1 = [&](int step, int k, Item& it) {
        const int item = k * 256 + tid, rl = item / NQ, q = item % NQ, row = min(r0 + step * RS + rl, rows - 1);
        const int col = c * KB + 4 * q;
        const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)row * WIDE + col;
#pragma unroll
        for (int j = 0; j < HC; ++j) it.x[j] = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + j * D));
        if (posted) {
            const TF_GLOBAL float* gr = gp<const float>(a.g) + (int64_t)row * D + col;
            it.g0 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr));
            if (a.world > 1) it.g1 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr + a.rs));
        }
    };
    auto load = [&](int step, Item (&it)[NI]) {
#pragma unroll
        for (int k = 0; k < NI; ++k) load1(step, k, it[k]);
    };
    // the step's streams into LDS (posted: computed, and stored to xo)
    auto compute = [&](int step, const Item (&it)[NI]) {
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int item = k * 256 + tid, rl = item / NQ, q = item % NQ, rw = step * RS + rl, row = r0 + rw;
            if (row >= rows) continue;
            if (!posted) {
#pragma unroll
                for (int s = 0; s < HC; ++s) *reinterpret_cast<tf_u32x2*>(&xs[s][rl][4 * q]) = it[k].x[s];
                continue;
            }
            const int col = c * KB + 4 * q;
            float y[4] = {it[k].g0.x, it[k].g0.y, it[k].g0.z, it[k].g0.w};
            if (a.world > 1) {
                y[0] = y[0] + it[k].g1.x;
                y[1] = y[1] + it[k].g1.y;
                y[2] = y[2] + it[k].g1.z;
                y[3] = y[3] + it[k].g1.w;
            }
            float xv[HC][4];
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                xv[j][0] = lo_f(it[k].x[j].x);
                xv[j][1] = hi_f(it[k].x[j].x);
                xv[j][2] = lo_f(it[k].x[j].y);
                xv[j][3] = hi_f(it[k].x[j].y);
            }
            TF_GLOBAL uint16_t* xo = gp<uint16_t>(a.xo) + (int64_t)row * WIDE + col;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const float c0 = pc[rw][0 * 4 + s], c1 = pc[rw][1 * 4 + s], c2 = pc[rw][2 * 4 + s], c3 = pc[rw][3 * 4 + s];
                const float ps = pc[rw][16 + s];
                uint32_t ob[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float yb = __uint_as_float(bf16_rne(y[e]) << 16);
                    const float v = fmaf(ps, yb, fmaf(c3, xv[3][e], fmaf(c2, xv[2][e], fmaf(c0, xv[0][e], c1 * xv[1][e]))));
                    ob[e] = bf16_rne(v);
                }
                const tf_u32x2 packed = {ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16)};
                __builtin_nontemporal_store(packed, reinterpret_cast<TF_GLOBAL tf_u32x2*>(xo + s * D));
                *reinterpret_cast<tf_u32x2*>(&xs[s][rl][4 * q]) = packed;
            }
        }
    };

    // the mixes: thread (s, row rl, group mg) accumulates stream s's mixes 3 mg .. 3 mg + 2 (and its sum of squares) of
    // the step's row rl over the chunk's columns in order; a wave holds one stream's 4 rows x 8 groups
    const int s = tid >> 6, rl = (tid >> 3) & 7, mg = tid & 7;
    float acc[3], ss = 0.f;

    // the weights of one 64-column half (columns 64 hs .. + 64 of every stream), wl[s][col][m]: loaded into registers a
    // half ahead (6 x 16 bytes a thread), stored transposed when the previous half's mixes are done
    tf_f32x4 wr2[2][6];
    auto wload = [&](int hs, tf_f32x4 (&wr)[6]) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int i = tid + 256 * k, m = i >> 6, s4 = (i >> 4) & 3, j4 = i & 15;
            wr[k] = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gp<const float>(a.fn) + (int64_t)m * WIDE + s4 * D + c * KB +
                                                                hs * 64 + 4 * j4);
        }
    };
    auto wstore = [&](const tf_f32x4 (&wr)[6]) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int i = tid + 256 * k, m = i >> 6, s4 = (i >> 4) & 3, j4 = i & 15;
            wl[s4][4 * j4 + 0][m] = wr[k].x;
            wl[s4][4 * j4 + 1][m] = wr[k].y;
            wl[s4][4 * j4 + 2][m] = wr[k].z;
            wl[s4][4 * j4 + 3][m] = wr[k].w;
        }
    };
    // the mixes over the chunk's columns 64 h .. + 64 (columns in order)
    auto mix_half = [&](int h) {
        const uint16_t* xr = &xs[s][rl][h * 64];
#pragma unroll 2
        for (int d8 = 0; d8 < 8; ++d8) {
            const tf_u32x4 v = *reinterpret_cast<const tf_u32x4*>(xr + d8 * 8);
            const float xv[8] = {lo_f(v.x), hi_f(v.x), lo_f(v.y), hi_f(v.y), lo_f(v.z), hi_f(v.z), lo_f(v.w), hi_f(v.w)};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float* w = &wl[s][d8 * 8 + j][3 * mg];
                acc[0] = fmaf(xv[j], w[0], acc[0]);
                acc[1] = fmaf(xv[j], w[1], acc[1]);
                acc[2] = fmaf(xv[j], w[2], acc[2]);
                ss = fmaf(xv[j], xv[j], ss);
            }
        }
    };

    // HC_PIPE: the next step's inputs one item at the even halves, the weights two halves ahead (two register sets),
    // so a half's weights never wait on the streaming loads issued after them
    Item cur[NI];
    load(0, cur);
    wload(0, wr2[0]);
    wload(1, wr2[1]);
    lds_sync();
    for (int step = 0; step < nsteps; ++step) {
        compute(step, cur);
        const bool more = step + 1 < nsteps;
        acc[0] = acc[1] = acc[2] = 0.f;
        ss = 0.f;
#pragma unroll
        for (int h = 0; h < KB / 64; ++h) {
            wstore(wr2[h & 1]);
            wload((h + 2) & 7, wr2[h & 1]);   // (past the last step: two halves' weights read for nothing)
            if ((h & 1) == 0 && more) load1(step + 1, h >> 1, cur[h >> 1]);
            lds_sync();
            mix_half(h);
            lds_sync();
        }
        const int row = r0 + step * RS + rl;
        if (row < rows) {
            TF_GLOBAL float* pr = gp<float>(a.part) + ((int64_t)row * NB + s * NC + c) * 32;
            pr[3 * mg + 0] = acc[0];
            pr[3 * mg + 1] = acc[1];
            pr[3 * mg + 2] = acc[2];
            if (mg == 0) pr[24] = ss;
        }
    }
}

namespace {
__device__ inline float wave_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}
__device__ inline float bf16_round_f32(float f) { return __uint_as_float(bf16_rne(f) << 16); }
}  // namespace

/* Phase 7B: low-VGPR decode mHC mix (rows <= 16, d == 5120, nb == 40, world <= 2), replacing Triton _hc_mix_part.
 * Grid (40, 1, 1), block 384 (12 waves, 2 outputs m/wave): reads X/G/FN once for all rows and all 24 mixes (51 VGPR,
 * 16 KiB LDS, 0 scratch). Posted streams xo are bit-identical to _hc_mix_part. */
extern "C" __global__ __launch_bounds__(384) void tf_ds_aux_hc_mix_dec_d5120(tf_ds_aux_hc_mix_args a) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.x;
    const int s = b / NC;
    const int col0 = (b % NC) * KB;
    const int rows = a.rows;
    const bool posted = (a.flags & 1) != 0;

    __shared__ __attribute__((aligned(16))) uint16_t xs[16][KB];

    const int total_q = rows * NQ;
    for (int idx = tid; idx < total_q; idx += 384) {
        const int r = idx / NQ;
        const int q = idx % NQ;
        const int col = col0 + q * 4;
        tf_u32x2 packed;
        if (posted) {
            const float c0 = gp<const float>(a.comb)[(int64_t)r * 16 + 0 * 4 + s];
            const float c1 = gp<const float>(a.comb)[(int64_t)r * 16 + 1 * 4 + s];
            const float c2 = gp<const float>(a.comb)[(int64_t)r * 16 + 2 * 4 + s];
            const float c3 = gp<const float>(a.comb)[(int64_t)r * 16 + 3 * 4 + s];
            const float ps = gp<const float>(a.post)[(int64_t)r * 4 + s];
            const TF_GLOBAL float* gr = gp<const float>(a.g) + (int64_t)r * D + col;
            tf_f32x4 ya = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr);
            if (a.world > 1) {
                const tf_f32x4 gb = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr + a.rs);
                ya.x += gb.x;
                ya.y += gb.y;
                ya.z += gb.z;
                ya.w += gb.w;
            }
            const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)r * WIDE + col;
            const tf_u32x2 x0p = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 0 * D);
            const tf_u32x2 x1p = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 1 * D);
            const tf_u32x2 x2p = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 2 * D);
            const tf_u32x2 x3p = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 3 * D);
            auto mix1 = [&](float y_f, float v0, float v1, float v2, float v3) -> uint32_t {
                return bf16_rne(fmaf(ps, bf16_round_f32(y_f), fmaf(c3, v3, fmaf(c2, v2, fmaf(c0, v0, c1 * v1)))));
            };
            const uint32_t o0 = mix1(ya.x, lo_f(x0p.x), lo_f(x1p.x), lo_f(x2p.x), lo_f(x3p.x));
            const uint32_t o1 = mix1(ya.y, hi_f(x0p.x), hi_f(x1p.x), hi_f(x2p.x), hi_f(x3p.x));
            const uint32_t o2 = mix1(ya.z, lo_f(x0p.y), lo_f(x1p.y), lo_f(x2p.y), lo_f(x3p.y));
            const uint32_t o3 = mix1(ya.w, hi_f(x0p.y), hi_f(x1p.y), hi_f(x2p.y), hi_f(x3p.y));
            packed = {o0 | (o1 << 16), o2 | (o3 << 16)};
            *reinterpret_cast<TF_GLOBAL tf_u32x2*>(gp<uint16_t>(a.xo) + (int64_t)r * WIDE + s * D + col) = packed;
        } else {
            packed = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(gp<const uint16_t>(a.x) + (int64_t)r * WIDE + s * D + col);
        }
        *reinterpret_cast<tf_u32x2*>(&xs[r][q * 4]) = packed;
    }
    lds_sync();

    for (int ml = 0; ml < 2; ++ml) {
        const int m = wave + ml * 12;
        const TF_GLOBAL tf_f32x4* fn_m = reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gp<const float>(a.fn) + (int64_t)m * WIDE + b * KB);
        const tf_f32x4 w0 = fn_m[0 * 32 + lane];
        const tf_f32x4 w1 = fn_m[1 * 32 + lane];
        const tf_f32x4 w2 = fn_m[2 * 32 + lane];
        const tf_f32x4 w3 = fn_m[3 * 32 + lane];

        for (int r = 0; r < rows; ++r) {
            const tf_u32x2 x0 = *reinterpret_cast<const tf_u32x2*>(&xs[r][0 * 128 + lane * 4]);
            const tf_u32x2 x1 = *reinterpret_cast<const tf_u32x2*>(&xs[r][1 * 128 + lane * 4]);
            const tf_u32x2 x2 = *reinterpret_cast<const tf_u32x2*>(&xs[r][2 * 128 + lane * 4]);
            const tf_u32x2 x3 = *reinterpret_cast<const tf_u32x2*>(&xs[r][3 * 128 + lane * 4]);
            float acc = 0.0f;
            acc = fmaf(lo_f(x0.x), w0.x, acc);
            acc = fmaf(hi_f(x0.x), w0.y, acc);
            acc = fmaf(lo_f(x0.y), w0.z, acc);
            acc = fmaf(hi_f(x0.y), w0.w, acc);
            acc = fmaf(lo_f(x1.x), w1.x, acc);
            acc = fmaf(hi_f(x1.x), w1.y, acc);
            acc = fmaf(lo_f(x1.y), w1.z, acc);
            acc = fmaf(hi_f(x1.y), w1.w, acc);
            acc = fmaf(lo_f(x2.x), w2.x, acc);
            acc = fmaf(hi_f(x2.x), w2.y, acc);
            acc = fmaf(lo_f(x2.y), w2.z, acc);
            acc = fmaf(hi_f(x2.y), w2.w, acc);
            acc = fmaf(lo_f(x3.x), w3.x, acc);
            acc = fmaf(hi_f(x3.x), w3.y, acc);
            acc = fmaf(lo_f(x3.y), w3.z, acc);
            acc = fmaf(hi_f(x3.y), w3.w, acc);
            const float tot_m = wave_sum32(acc);
            if (lane == 0) gp<float>(a.part)[((int64_t)r * NB + b) * 32 + m] = tot_m;
            if (m == 0) {
                float ss = 0.0f;
                auto add_sq = [&](tf_u32x2 xp) {
                    const float a0 = lo_f(xp.x), a1 = hi_f(xp.x), a2 = lo_f(xp.y), a3 = hi_f(xp.y);
                    ss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss))));
                };
                add_sq(x0);
                add_sq(x1);
                add_sq(x2);
                add_sq(x3);
                const float tot_s = wave_sum32(ss);
                if (lane == 0) gp<float>(a.part)[((int64_t)r * NB + b) * 32 + 24] = tot_s;
            }
        }
    }
}

/* Phase 7B: single-pass non-temporal mHC finish for prefill (d == 5120, nb == 40), replacing Triton _hc_finish.
 * Reads X[r, 4, 5120] ONCE (16 cols/thread in registers, 320 threads = 10 waves exact), cutting memory traffic nearly
 * in half (37 VGPR, 148 B LDS, 0 scratch). Grid (rows, 1, 1), block 320. */
extern "C" __global__ __launch_bounds__(320) void tf_ds_aux_hc_finish_d5120(tf_ds_aux_hc_finish_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const TF_GLOBAL uint16_t* x = gp<const uint16_t>(a.x) + (int64_t)r * WIDE;
    const TF_GLOBAL float* pre_in = gp<const float>(a.pre_in) + (int64_t)r * 4;
    const TF_GLOBAL uint16_t* nw = gp<const uint16_t>(a.nw);
    TF_GLOBAL uint16_t* out = gp<uint16_t>(a.out) + (int64_t)r * D;

    __shared__ float s_wsum[10];
    __shared__ float s_mix[25];

    const bool cached = (a.flags & 1u) != 0u;
    const float p0 = pre_in[0], p1 = pre_in[1], p2 = pre_in[2], p3 = pre_in[3];
    float c[16];
    float ss_c = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int col = k * 2560 + tid * 8;
        const TF_GLOBAL tf_u32x4* xp0 = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(x + 0 * D + col);
        const TF_GLOBAL tf_u32x4* xp1 = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(x + 1 * D + col);
        const TF_GLOBAL tf_u32x4* xp2 = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(x + 2 * D + col);
        const TF_GLOBAL tf_u32x4* xp3 = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(x + 3 * D + col);
        const tf_u32x4 x0p = cached ? *xp0 : __builtin_nontemporal_load(xp0);
        const tf_u32x4 x1p = cached ? *xp1 : __builtin_nontemporal_load(xp1);
        const tf_u32x4 x2p = cached ? *xp2 : __builtin_nontemporal_load(xp2);
        const tf_u32x4 x3p = cached ? *xp3 : __builtin_nontemporal_load(xp3);
        const uint32_t a0[4] = {x0p.x, x0p.y, x0p.z, x0p.w};
        const uint32_t a1[4] = {x1p.x, x1p.y, x1p.z, x1p.w};
        const uint32_t a2[4] = {x2p.x, x2p.y, x2p.z, x2p.w};
        const uint32_t a3[4] = {x3p.x, x3p.y, x3p.z, x3p.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float vl = bf16_round_f32(((p0 * lo_f(a0[u]) + p1 * lo_f(a1[u])) + p2 * lo_f(a2[u])) + p3 * lo_f(a3[u]));
            const float vh = bf16_round_f32(((p0 * hi_f(a0[u]) + p1 * hi_f(a1[u])) + p2 * hi_f(a2[u])) + p3 * hi_f(a3[u]));
            c[k * 8 + u * 2 + 0] = vl;
            c[k * 8 + u * 2 + 1] = vh;
            ss_c = fmaf(vl, vl, fmaf(vh, vh, ss_c));
        }
    }
    const float w_ss = wave_sum32(ss_c);
    if (lane == 0) s_wsum[wave] = w_ss;
    if (tid < 25) {
        const TF_GLOBAL float* part = gp<const float>(a.part) + (int64_t)r * NB * 32;
        float acc = 0.0f;
#pragma unroll 4
        for (int b = 0; b < NB; ++b) acc += part[b * 32 + tid];
        s_mix[tid] = acc;
    }
    lds_sync();

    float total_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w) total_ss += s_wsum[w];
    const float rinv = 1.0f / sqrtf(total_ss / static_cast<float>(D) + a.eps);

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int col = k * 2560 + tid * 8;
        const tf_u32x4 wp = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(nw + col);
        const uint32_t ww[4] = {wp.x, wp.y, wp.z, wp.w};
        uint32_t ow[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t ol = bf16_rne(lo_f(ww[u]) * (c[k * 8 + u * 2 + 0] * rinv));
            const uint32_t oh = bf16_rne(hi_f(ww[u]) * (c[k * 8 + u * 2 + 1] * rinv));
            ow[u] = ol | (oh << 16);
        }
        const tf_u32x4 packed = tf_u32x4{ow[0], ow[1], ow[2], ow[3]};
        TF_GLOBAL tf_u32x4* op = reinterpret_cast<TF_GLOBAL tf_u32x4*>(out + col);
        if (cached) *op = packed;
        else __builtin_nontemporal_store(packed, op);
    }

    if (wave == 0) {
        const TF_GLOBAL float* base = gp<const float>(a.base);
        const TF_GLOBAL float* sc = gp<const float>(a.scale);
        const float inv_norm = 1.0f / sqrtf(s_mix[24] / static_cast<float>(WIDE) + a.eps);
        const float s0 = sc[0], s1 = sc[1], s2 = sc[2];
        const float hc_eps = a.hc_eps;
        if (lane < 4) {
            gp<float>(a.pre_out)[(int64_t)r * 4 + lane] = 1.0f / (1.0f + expf(-(s_mix[lane] * inv_norm * s0 + base[lane]))) + hc_eps;
            gp<float>(a.post)[(int64_t)r * 4 + lane] = 2.0f * (1.0f / (1.0f + expf(-(s_mix[4 + lane] * inv_norm * s1 + base[4 + lane]))));
        }
        float v = (lane < 16) ? (s_mix[8 + lane] * inv_norm * s2 + base[8 + lane]) : 0.0f;
        float rmax = fmaxf(v, __shfl_xor(v, 1, 32));
        rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
        float ce = expf(v - rmax);
        float rsum = ce + __shfl_xor(ce, 1, 32);
        rsum += __shfl_xor(rsum, 2, 32);
        float comb = ce / rsum + hc_eps;
        float csum = comb + __shfl_xor(comb, 4, 32);
        csum += __shfl_xor(csum, 8, 32);
        comb = comb / (csum + hc_eps);
        for (int it = 1; it < a.iters; ++it) {
            float rs = comb + __shfl_xor(comb, 1, 32);
            rs += __shfl_xor(rs, 2, 32);
            comb = comb / (rs + hc_eps);
            float cs = comb + __shfl_xor(comb, 4, 32);
            cs += __shfl_xor(cs, 8, 32);
            comb = comb / (cs + hc_eps);
        }
        if (lane < 16) gp<float>(a.comb)[(int64_t)r * 16 + lane] = comb;
    }
}
