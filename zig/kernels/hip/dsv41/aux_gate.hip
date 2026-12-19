/* w-tri: the MoE router gate's logits of a prompt chunk for gfx1151 (wave32 WMMA), replacing prompt.zig moe()'s
 * toF32(x) + f16ToF32(gate_w) + hipBLAS sgemm (torch: x.float() @ gate_w.float().t()). ADAPTER.md section 6: group
 * "aux", one by-value struct (tf_ds_aux_gate_args, abi.h), registered in registry.json.
 *
 * What it computes: out[r, e] = sum over k < 5120 of x[r, k] * w[e, k] in fp32, x bf16, w fp16. Each fp16 weight is
 * split exactly into two bf16 (hi: its top 8 significant bits by truncation, lo: the remaining 3 bits), so every
 * product of the bf16 WMMA is exact; the WMMA's fp32 accumulation (not IEEE round-to-nearest: see t_wmma.py) adds
 * 640 times a row, within gamma(5120) of the exact sum of |x w| (the contract torch's fp32 GEMM has too).
 * Work: a workgroup BM rows x BN outputs, k in steps of 32 through two LDS buffers (one barrier a step; the next
 * step's x and w loaded into registers during this one); waves of (BM / WM) x (BN / WN) accumulator tiles. Two
 * builds: the router gates (ne a multiple of 64: 128 x 64, 8 waves) and the indexer's head weights (weights_proj,
 * fp16 [32, 5120], ne = 32: 32 x 32, 4 waves). A row's results depend on its own x only (row invariance). */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"

typedef __bf16 tf_bf16x16 __attribute__((ext_vector_type(16)));
typedef float tf_f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 tf_h8 __attribute__((ext_vector_type(8)));
#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int D = 5120, BK = 32, PITCH = BK + 8;    // rows of 80 bytes: conflict-free fragments

template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

__device__ inline void lds_sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

// 16 consecutive bf16 of LDS (16-byte aligned) as a fragment
__device__ inline tf_bf16x16 frag(const __bf16* p) {
    const tf_u32x4 lo = *reinterpret_cast<const tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

// eight fp16 as eight bf16 high parts (truncated) and the exact remainders, packed in pairs
__device__ inline void split8(tf_u32x4 raw, tf_u32x4& hi, tf_u32x4& lo) {
    tf_h8 h;
    __builtin_memcpy(&h, &raw, 16);
    uint32_t hb[8], lb[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float f = (float)h[i];                            // exact
        const uint32_t t = __float_as_uint(f) & 0xFFFF0000u;    // its top 8 significant bits
        hb[i] = t >> 16;
        lb[i] = __float_as_uint(f - __uint_as_float(t)) >> 16;  // at most 3 significant bits: exact in bf16
    }
    hi = tf_u32x4{hb[0] | (hb[1] << 16), hb[2] | (hb[3] << 16), hb[4] | (hb[5] << 16), hb[6] | (hb[7] << 16)};
    lo = tf_u32x4{lb[0] | (lb[1] << 16), lb[2] | (lb[3] << 16), lb[4] | (lb[5] << 16), lb[6] | (lb[7] << 16)};
}
}  // namespace

// The gate GEMM: a workgroup BM rows x BN experts, WM x WN waves of (BM / WM) x (BN / WN) outputs each.
template <int BM, int BN, int WM, int WN>
__device__ inline void gate_logits(const tf_ds_aux_gate_args& a) {
    constexpr int NT = 32 * WM * WN, TM = BM / WM / 16, TN = BN / WN / 16;   // threads; a wave's 16 x 16 tiles
    constexpr int XC = BM * (BK / 8), WC = BN * (BK / 8);                  // 16-byte pieces of a step's x and w
    static_assert(XC % NT == 0 && WC % NT == 0, "staging pieces divide the threads");
    __shared__ __attribute__((aligned(16))) __bf16 xs[2][BM][PITCH];
    __shared__ __attribute__((aligned(16))) __bf16 wh[2][BN][PITCH];
    __shared__ __attribute__((aligned(16))) __bf16 wl[2][BN][PITCH];

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int r0 = blockIdx.x * BM, e0 = blockIdx.y * BN, rows = a.rows, ne = a.ne;
    const int wm = w % WM, wn = w / WM;

    // staging: piece p of x: row p / 4, k 8 (p % 4) .. + 8; piece p of w: expert p / 4, k 8 (p % 4) .. + 8
    tf_u32x4 rx[XC / NT], rw[WC / NT];
    auto load = [&](int st) {
#pragma unroll
        for (int i = 0; i < XC / NT; ++i) {
            const int p = tid + i * NT, r = p >> 2, k = (p & 3) * 8;
            const TF_GLOBAL uint16_t* src = gp<const uint16_t>(a.x) + (int64_t)(r0 + r) * D + st * BK + k;
            rx[i] = r0 + r < rows ? *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(src) : tf_u32x4{0, 0, 0, 0};
        }
#pragma unroll
        for (int i = 0; i < WC / NT; ++i) {
            const int p = tid + i * NT, e = p >> 2, k = (p & 3) * 8;
            const TF_GLOBAL uint16_t* src = gp<const uint16_t>(a.w) + (int64_t)(e0 + e) * D + st * BK + k;
            rw[i] = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(src);
        }
    };
    auto store = [&](int b) {
#pragma unroll
        for (int i = 0; i < XC / NT; ++i) {
            const int p = tid + i * NT;
            *reinterpret_cast<tf_u32x4*>(&xs[b][p >> 2][(p & 3) * 8]) = rx[i];
        }
#pragma unroll
        for (int i = 0; i < WC / NT; ++i) {
            const int p = tid + i * NT;
            tf_u32x4 h, l;
            split8(rw[i], h, l);
            *reinterpret_cast<tf_u32x4*>(&wh[b][p >> 2][(p & 3) * 8]) = h;
            *reinterpret_cast<tf_u32x4*>(&wl[b][p >> 2][(p & 3) * 8]) = l;
        }
    };

    tf_f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int NST = D / BK;
    load(0);
    store(0);
    load(1);
    lds_sync();
    for (int st = 0; st < NST; ++st) {
        const int b = st & 1;
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            tf_bf16x16 af[TM], bh[TN], bl[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = frag(&xs[b][16 * (TM * wm + i) + l16][16 * ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                bh[j] = frag(&wh[b][16 * (TN * wn + j) + l16][16 * ks]);
                bl[j] = frag(&wl[b][16 * (TN * wn + j) + l16][16 * ks]);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af[i], bh[j], acc[i][j]);
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af[i], bl[j], acc[i][j]);
                }
        }
        if (st + 1 < NST) {
            store(b ^ 1);
            if (st + 2 < NST) load(st + 2);
        }
        lds_sync();
    }
    // D layout: lane l holds expert 16 j + l % 16, rows 2 v + l / 16 of tile (i, j)
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r = r0 + 16 * (TM * wm + i) + 2 * v + hi;
            if (r >= rows) continue;
#pragma unroll
            for (int j = 0; j < TN; ++j)
                gp<float>(a.out)[(int64_t)r * ne + e0 + 16 * (TN * wn + j) + l16] = acc[i][j][v];
        }
}

// the router gates (ne a multiple of 64): 128 rows x 64 experts a workgroup, 4 x 2 waves of 32 x 32 (p-pre2: 96 / 48
// workgroups at 1,024 rows instead of 48 / 16 x 3: 0.31-0.33 ms vs 0.42, the same bits; every output's k order is the
// tiling's own, gatebench ~/tfp/ppre/bench/out/gate1)
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_gate_logits_d5120(tf_ds_aux_gate_args a) {
    gate_logits<128, 64, 4, 2>(a);
}

// the indexer's head weights (ne = 32): 32 rows x 32 heads a workgroup, 2 x 2 waves of 16 x 16
extern "C" __global__ __launch_bounds__(128) void tf_ds_aux_gate_logits_n32_d5120(tf_ds_aux_gate_args a) {
    gate_logits<32, 32, 2, 2>(a);
}

namespace {
__device__ inline float sqrt_softplus(float lg) {
    if (lg < -16.0f) return expf(0.5f * lg);
    const float sp = (lg > 20.0f) ? lg : log1pf(expf(lg));
    return sqrtf(sp);
}
}  // namespace

/* Phase 7B: 8-wave MoE router (ne <= 512, topk <= 16, slots <= 32), replacing Triton _route_parts (kc > 0) and _route
 * (kc == 0). Sums chunk partials S[r, t, e] in exact t = 0..kc-1 order (bit-identical to _route_parts) with 4-in-flight
 * loads and double-buffered wave argmax (2 barriers/topk step, 24 VGPR, 0 scratch). Grid (rows, 1, 1), block 256. */
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_route_parts_512(tf_ds_aux_route_args a) {
    const int r = blockIdx.x;
    if (r >= a.rows) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int ne = a.ne;
    const int kc = a.kc;
    const int topk = a.topk;
    const int slots = a.slots;

    const TF_GLOBAL float* s_g = gp<const float>(a.src);
    const TF_GLOBAL float* b_g = gp<const float>(a.bias);

    const bool ok0 = (tid < ne);
    const bool ok1 = (tid + 256 < ne);
    const float b0 = ok0 ? b_g[tid] : 0.0f;
    const float b1 = ok1 ? b_g[tid + 256] : 0.0f;

    float lg0 = 0.0f, lg1 = 0.0f;
    if (kc > 0) {
        const TF_GLOBAL float* base0 = s_g + (int64_t)r * kc * ne + tid;
        const TF_GLOBAL float* base1 = base0 + 256;
        int t = 0;
        for (; t + 3 < kc; t += 4) {
            const float a0 = ok0 ? base0[(int64_t)(t + 0) * ne] : 0.0f;
            const float a1 = ok0 ? base0[(int64_t)(t + 1) * ne] : 0.0f;
            const float a2 = ok0 ? base0[(int64_t)(t + 2) * ne] : 0.0f;
            const float a3 = ok0 ? base0[(int64_t)(t + 3) * ne] : 0.0f;
            const float c0 = ok1 ? base1[(int64_t)(t + 0) * ne] : 0.0f;
            const float c1 = ok1 ? base1[(int64_t)(t + 1) * ne] : 0.0f;
            const float c2 = ok1 ? base1[(int64_t)(t + 2) * ne] : 0.0f;
            const float c3 = ok1 ? base1[(int64_t)(t + 3) * ne] : 0.0f;
            lg0 = (((lg0 + a0) + a1) + a2) + a3;
            lg1 = (((lg1 + c0) + c1) + c2) + c3;
        }
        for (; t < kc; ++t) {
            if (ok0) lg0 += base0[(int64_t)t * ne];
            if (ok1) lg1 += base1[(int64_t)t * ne];
        }
    } else {
        if (ok0) lg0 = s_g[(int64_t)r * ne + tid];
        if (ok1) lg1 = s_g[(int64_t)r * ne + tid + 256];
    }

    const float sc0 = ok0 ? sqrt_softplus(lg0) : 0.0f;
    const float sc1 = ok1 ? sqrt_softplus(lg1) : 0.0f;
    float sel0 = ok0 ? (sc0 + b0) : -__builtin_inff();
    float sel1 = ok1 ? (sc1 + b1) : -__builtin_inff();

    __shared__ float s_wv[2][8];
    __shared__ int32_t s_we[2][8];
    __shared__ float s_wsc[2][8];
    __shared__ int32_t s_pick[16];
    __shared__ float s_wts[16];

    for (int k = 0; k < topk; ++k) {
        const int buf = k & 1;
        float bv = sel0;
        int be = tid;
        float bsc = sc0;
        if (sel1 > bv) {
            bv = sel1;
            be = tid + 256;
            bsc = sc1;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int oe = __shfl_xor(be, off, 32);
            const float osc = __shfl_xor(bsc, off, 32);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
                bsc = osc;
            }
        }
        if (lane == 0) {
            s_wv[buf][wave] = bv;
            s_we[buf][wave] = be;
            s_wsc[buf][wave] = bsc;
        }
        lds_sync();
        if (wave == 0) {
            float gv = (lane < 8) ? s_wv[buf][lane] : -__builtin_inff();
            int ge = (lane < 8) ? s_we[buf][lane] : ne;
            float gsc = (lane < 8) ? s_wsc[buf][lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor(gv, off, 32);
                const int oe = __shfl_xor(ge, off, 32);
                const float osc = __shfl_xor(gsc, off, 32);
                if (ov > gv || (ov == gv && oe < ge)) {
                    gv = ov;
                    ge = oe;
                    gsc = osc;
                }
            }
            if (lane == 0) {
                s_pick[k] = ge;
                s_wts[k] = gsc;
            }
        }
        lds_sync();
        const int win_e = s_pick[k];
        if (win_e == tid) sel0 = -__builtin_inff();
        else if (win_e == tid + 256) sel1 = -__builtin_inff();
    }

    if (tid < slots) {
        float tot = 0.0f;
        for (int k = 0; k < topk; ++k) tot += s_wts[k];
        TF_GLOBAL int32_t* pk_r = gp<int32_t>(a.pick) + (int64_t)r * slots;
        TF_GLOBAL float* wt_r = gp<float>(a.wts) + (int64_t)r * slots;
        pk_r[tid] = (tid < topk) ? s_pick[tid] : a.shared_id;
        wt_r[tid] = (tid < topk) ? (s_wts[tid] / (tot + 1e-20f) * a.scale) : 1.0f;
    }
}

/* Phase 9D: Native HIP MoE decode router partial matmul (aux.rowmm_parts), replacing Triton _rowmm_parts bit-for-bit
 * (0 ULP exact). Computes S[r, c, e] = sum_{k=0..255} fp32(W[e, 256*c + k]) * fp32(X[r, 256*c + k]) using the exact
 * in-lane FMA pairing and RDNA3 zero-LDS DPP reduction tree (row_shr:8,4,2,1 + permlanex16) as Triton _rowmm_parts,
 * with double-buffered 4-expert cached weight loads, zero-LDS rows==1 fast path, conflict-free 8 KiB LDS X staging
 * for rows 2..16, and 2-row unrolling (80 VGPR, 8 KiB LDS, 0 scratch, 0 flat).
 * Two builds sharing EWG = 32 experts/WG (grid (kc, ceil(n / 32), 1)):
 *   - tf_ds_aux_rowmm_parts_e32    (block  64, 2 waves x 16 epw): N > 128 (main 40L MoE router, N = 384)
 *   - tf_ds_aux_rowmm_parts_e32_w4 (block 128, 4 waves x  8 epw): N <= 128 (DSpark 3L drafter, N = 128) */
namespace {
__device__ __forceinline__ float lo_bf16_u(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_bf16_u(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

__device__ __forceinline__ float wave_red_dpp_triton(float v) {
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x118, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x114, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x112, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(v), 0x111, 0xf, 0xf, true));
    v = v + __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0xffffffffu, 0xffffffffu, false, false));
    return v;
}

__device__ __forceinline__ float dot8_triton_raw(const float w[8], tf_u32x4 xr) {
    const float p0 = fmaf(w[0], lo_bf16_u(xr.x), w[1] * hi_bf16_u(xr.x));
    const float p1 = fmaf(w[2], lo_bf16_u(xr.y), w[3] * hi_bf16_u(xr.y));
    const float p2 = fmaf(w[4], lo_bf16_u(xr.z), w[5] * hi_bf16_u(xr.z));
    const float p3 = fmaf(w[6], lo_bf16_u(xr.w), w[7] * hi_bf16_u(xr.w));
    return (p0 + p1) + (p2 + p3);
}

__device__ __forceinline__ void unpack_f16x8_rowmm(tf_u32x4 raw, float out[8]) {
    tf_h8 h;
    __builtin_memcpy(&h, &raw, 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = (float)h[i];
}

template <int NWAVES, int EPW>
__device__ inline void rowmm_parts_impl(const tf_ds_aux_rowmm_parts_args& a) {
    constexpr int EWG = NWAVES * EPW;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int c = blockIdx.x;
    const int nb = blockIdx.y;
    const int e_base = nb * EWG + wave * EPW;
    const int rows = a.rows;
    const int k_off = c * 256 + lane * 8;
    const int64_t k_stride = a.k;

    const TF_GLOBAL uint16_t* wb = gp<const uint16_t>(a.w) + k_off;
    const TF_GLOBAL uint16_t* xb = gp<const uint16_t>(a.x) + k_off;
    TF_GLOBAL float* sb = gp<float>(a.s) + (int64_t)c * a.n;
    const int64_t s_row_stride = (int64_t)a.kc * a.n;

    auto load4 = [&](int e, tf_u32x4 out[4]) {
        if (e + 3 < a.n) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                out[j] = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(wb + (int64_t)(e + j) * k_stride);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                out[j] = (e + j < a.n)
                    ? *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(wb + (int64_t)(e + j) * k_stride)
                    : tf_u32x4{0, 0, 0, 0};
        }
    };

    if (rows == 1) {
        if (e_base >= a.n) return;
        const tf_u32x4 xr = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xb);
        tf_u32x4 cur[4], nxt[4];
        load4(e_base, cur);
#pragma unroll
        for (int grp = 0; grp < EPW; grp += 4) {
            const int eg = e_base + grp;
            if (eg >= a.n) break;
            if (grp + 4 < EPW && eg + 4 < a.n) load4(eg + 4, nxt);
            float wf[4][8];
#pragma unroll
            for (int j = 0; j < 4; ++j) unpack_f16x8_rowmm(cur[j], wf[j]);
            float d0 = wave_red_dpp_triton(dot8_triton_raw(wf[0], xr));
            float d1 = wave_red_dpp_triton(dot8_triton_raw(wf[1], xr));
            float d2 = wave_red_dpp_triton(dot8_triton_raw(wf[2], xr));
            float d3 = wave_red_dpp_triton(dot8_triton_raw(wf[3], xr));
            if (lane == 31) {
                TF_GLOBAL float* dst = sb + eg;
                if (eg + 3 < a.n) {
                    *reinterpret_cast<TF_GLOBAL tf_u32x4*>(dst) = {__float_as_uint(d0), __float_as_uint(d1), __float_as_uint(d2), __float_as_uint(d3)};
                } else {
                    if (eg + 0 < a.n) dst[0] = d0;
                    if (eg + 1 < a.n) dst[1] = d1;
                    if (eg + 2 < a.n) dst[2] = d2;
                    if (eg + 3 < a.n) dst[3] = d3;
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) cur[j] = nxt[j];
        }
        return;
    }

    __shared__ uint32_t s_x[16][4][32];
    tf_u32x4 cur[4], nxt[4];
    if (e_base < a.n) load4(e_base, cur);
    for (int r = wave; r < rows; r += NWAVES) {
        const tf_u32x4 xr = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(xb + (int64_t)r * a.xs);
        s_x[r][0][lane] = xr.x;
        s_x[r][1][lane] = xr.y;
        s_x[r][2][lane] = xr.z;
        s_x[r][3][lane] = xr.w;
    }
    lds_sync();
    if (e_base >= a.n) return;

    for (int grp = 0; grp < EPW; grp += 4) {
        const int eg = e_base + grp;
        if (eg >= a.n) break;
        if (grp + 4 < EPW && eg + 4 < a.n) load4(eg + 4, nxt);
        float wf[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) unpack_f16x8_rowmm(cur[j], wf[j]);
        const bool full4 = (eg + 3 < a.n);

        int r = 0;
        for (; r + 2 <= rows; r += 2) {
            const tf_u32x4 xa = {s_x[r][0][lane], s_x[r][1][lane], s_x[r][2][lane], s_x[r][3][lane]};
            const tf_u32x4 xb_r = {s_x[r + 1][0][lane], s_x[r + 1][1][lane], s_x[r + 1][2][lane], s_x[r + 1][3][lane]};
            float a0 = dot8_triton_raw(wf[0], xa), a1 = dot8_triton_raw(wf[1], xa), a2 = dot8_triton_raw(wf[2], xa), a3 = dot8_triton_raw(wf[3], xa);
            float b0 = dot8_triton_raw(wf[0], xb_r), b1 = dot8_triton_raw(wf[1], xb_r), b2 = dot8_triton_raw(wf[2], xb_r), b3 = dot8_triton_raw(wf[3], xb_r);
            a0 = wave_red_dpp_triton(a0); a1 = wave_red_dpp_triton(a1); a2 = wave_red_dpp_triton(a2); a3 = wave_red_dpp_triton(a3);
            b0 = wave_red_dpp_triton(b0); b1 = wave_red_dpp_triton(b1); b2 = wave_red_dpp_triton(b2); b3 = wave_red_dpp_triton(b3);
            if (lane == 31) {
                TF_GLOBAL float* d0 = sb + (int64_t)r * s_row_stride + eg;
                TF_GLOBAL float* d1 = d0 + s_row_stride;
                if (full4) {
                    *reinterpret_cast<TF_GLOBAL tf_u32x4*>(d0) = {__float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2), __float_as_uint(a3)};
                    *reinterpret_cast<TF_GLOBAL tf_u32x4*>(d1) = {__float_as_uint(b0), __float_as_uint(b1), __float_as_uint(b2), __float_as_uint(b3)};
                } else {
                    if (eg + 0 < a.n) { d0[0] = a0; d1[0] = b0; }
                    if (eg + 1 < a.n) { d0[1] = a1; d1[1] = b1; }
                    if (eg + 2 < a.n) { d0[2] = a2; d1[2] = b2; }
                    if (eg + 3 < a.n) { d0[3] = a3; d1[3] = b3; }
                }
            }
        }
        if (r < rows) {
            const tf_u32x4 xa = {s_x[r][0][lane], s_x[r][1][lane], s_x[r][2][lane], s_x[r][3][lane]};
            float a0 = wave_red_dpp_triton(dot8_triton_raw(wf[0], xa));
            float a1 = wave_red_dpp_triton(dot8_triton_raw(wf[1], xa));
            float a2 = wave_red_dpp_triton(dot8_triton_raw(wf[2], xa));
            float a3 = wave_red_dpp_triton(dot8_triton_raw(wf[3], xa));
            if (lane == 31) {
                TF_GLOBAL float* d0 = sb + (int64_t)r * s_row_stride + eg;
                if (full4) {
                    *reinterpret_cast<TF_GLOBAL tf_u32x4*>(d0) = {__float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2), __float_as_uint(a3)};
                } else {
                    if (eg + 0 < a.n) d0[0] = a0;
                    if (eg + 1 < a.n) d0[1] = a1;
                    if (eg + 2 < a.n) d0[2] = a2;
                    if (eg + 3 < a.n) d0[3] = a3;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) cur[j] = nxt[j];
    }
}
}  // namespace

extern "C" __global__ __launch_bounds__(64) void tf_ds_aux_rowmm_parts_e32(tf_ds_aux_rowmm_parts_args a) {
    rowmm_parts_impl<2, 16>(a);
}

extern "C" __global__ __launch_bounds__(128) void tf_ds_aux_rowmm_parts_e32_w4(tf_ds_aux_rowmm_parts_args a) {
    rowmm_parts_impl<4, 8>(a);
}
