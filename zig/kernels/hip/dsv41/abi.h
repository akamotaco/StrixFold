/* The dsv41 HIP kernel ABI (tools/dsv41-hip/ADAPTER.md section 6): the version the kit and the binary must share, and
 * every struct a kernel takes by value. Included by every .hip file of the kit and translated for Zig by the build, so
 * each struct has one definition. Rules: fixed-width types only (uint64_t for device addresses), no bool, enum, long,
 * pointer or bitfield members, natural alignment, explicit padding, and a size + every-offset assertion per struct.
 * Bump TF_DS_HIP_ABI_VERSION on any change to a struct, a kernel's parameter list or its documented semantics. */
#ifndef TF_DS_HIP_ABI_H
#define TF_DS_HIP_ABI_H

#include <stddef.h>
#include <stdint.h>

#define TF_DS_HIP_ABI_VERSION 1

#ifdef __cplusplus
#define TF_DS_ASSERT(c, m) static_assert(c, m)
#else
#define TF_DS_ASSERT(c, m) _Static_assert(c, m)
#endif

/* ABI test (tf-dsv41-hip-abi-test): one of each member width, with padding the layout must reproduce. */
typedef struct {
    uint64_t addr;
    int32_t i32;
    float f32;
    uint64_t words[3];
    int64_t i64;
    uint16_t u16;
    uint8_t u8;
    uint8_t pad0;
    uint32_t u32;
    double f64;
} tf_ds_abi_mixed;
TF_DS_ASSERT(sizeof(tf_ds_abi_mixed) == 64, "tf_ds_abi_mixed size");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, addr) == 0, "addr");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, i32) == 8, "i32");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, f32) == 12, "f32");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, words) == 16, "words");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, i64) == 40, "i64");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, u16) == 48, "u16");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, u8) == 50, "u8");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, pad0) == 51, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, u32) == 52, "u32");
TF_DS_ASSERT(offsetof(tf_ds_abi_mixed, f64) == 56, "f64");

/* ABI test: a large 1424-byte by-value kernarg struct. */
typedef struct {
    uint64_t w[176];
    int32_t n;
    int32_t m;
    int32_t discard;
    int32_t pad0;
} tf_ds_abi_big;
TF_DS_ASSERT(sizeof(tf_ds_abi_big) == 1424, "tf_ds_abi_big size");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, n) == 1408, "n");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, m) == 1412, "m");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, discard) == 1416, "discard");
TF_DS_ASSERT(offsetof(tf_ds_abi_big, pad0) == 1420, "pad0");


/* w-tri: sparse attention with a sink (aux_attn.hip, tf_ds_aux_sparse_attn_h32_d512). Device addresses: q bf16
 * [rows, 32, 512]; wsrc bf16 window rows; wlo int64 [1] (a linear window's first position); comp bf16 [N, 512] or
 * FP4 codes u8 [N, 256] with csc E4M3 scales u8 [N, 32]; idx int64 [rows, n_idx] (-1 none); pos int64 [rows]; pm, pl,
 * po fp32: the split partials in the layout of the Triton _sparse_attn_part (merged by the Triton merge kernels), or
 * out bf16 [rows, 32, 512] (one pass); sink fp32 [32]; rbase / cbase int64 [rows] (per-row ring / compressed bases).
 * flags: 1 ring, 2 compressed keys, 4 packed FP4, 8 one pass, 16 per-row bases. Grid (rows, 1, splits), block 256. */
typedef struct {
    uint64_t q, wsrc, wlo, comp, csc, idx, pos, pm, pl, po, sink, out, rbase, cbase;
    int32_t ring_size, n_idx, rows, heads;
    int32_t win, splits, flags, pad0;
    float scale;
    int32_t pad1;
} tf_ds_aux_attn_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_attn_args) == 152, "tf_ds_aux_attn_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, wsrc) == 8, "wsrc");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, wlo) == 16, "wlo");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, comp) == 24, "comp");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, csc) == 32, "csc");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, idx) == 40, "idx");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pos) == 48, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pm) == 56, "pm");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pl) == 64, "pl");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, po) == 72, "po");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, sink) == 80, "sink");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, out) == 88, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, rbase) == 96, "rbase");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, cbase) == 104, "cbase");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, ring_size) == 112, "ring_size");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, n_idx) == 116, "n_idx");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, rows) == 120, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, heads) == 124, "heads");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, win) == 128, "win");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, splits) == 132, "splits");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, flags) == 136, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pad0) == 140, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, scale) == 144, "scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_attn_args, pad1) == 148, "pad1");

/* w-tri: the indexer's scores of a prompt chunk (aux_index.hip, tf_ds_aux_index_rows_h32_d128). Device addresses: q
 * bf16 [rows, 32, 128]; k FP4 codes u8 [>= n, 64] with ks E8M0 scales u8 [>= n, 4]; w bf16 [rows, 32]; vis int64
 * [rows]; out fp32 [rows, n] scores or (flags bit 0) int64 keys; tmax int64 [rows, nt] (flags bit 1, with keys), nt =
 * ceil(n / 64); pool u8 [rows, pool_ms] candidate block mask (Phase 9C P2, flags bit 2, block size cb, skips
 * masked-out key tiles & subtiles). Grid (ceil(rows / 8), splits, 1), block 256. */
typedef struct {
    uint64_t q, k, ks, w, vis, out, tmax, pool;
    int32_t rows, n, nt, flags, pool_ms, cb;
} tf_ds_aux_index_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_index_args) == 88, "tf_ds_aux_index_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, k) == 8, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, ks) == 16, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, w) == 24, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, vis) == 32, "vis");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, out) == 40, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, tmax) == 48, "tmax");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, pool) == 56, "pool");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, rows) == 64, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, n) == 68, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, nt) == 72, "nt");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, flags) == 76, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, pool_ms) == 80, "pool_ms");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_args, cb) == 84, "cb");

/* Phase 8C: Native HIP decode indexer (aux_index.hip, tf_ds_aux_index_dec_h32_d128), replacing Triton _index_score
 * (with per-row bases, candidate masks, dead_pad) and _index_score_cand. flags: 1 keys, 2 tmax, 4 has_base,
 * 8 has_cand, 16 dead_pad, 32 cand_blocks. Grid (rows, splits, 1), block 256. */
typedef struct {
    uint64_t q, k, ks, w, vis, kb, cand, out, tmax;
    int32_t rows, n, nout, nt, cs, cb, flags, pad0;
} tf_ds_aux_index_dec_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_index_dec_args) == 104, "tf_ds_aux_index_dec_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, q) == 0, "q");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, k) == 8, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, ks) == 16, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, w) == 24, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, vis) == 32, "vis");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, kb) == 40, "kb");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cand) == 48, "cand");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, out) == 56, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, tmax) == 64, "tmax");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, rows) == 72, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, n) == 76, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, nout) == 80, "nout");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, nt) == 84, "nt");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cs) == 88, "cs");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, cb) == 92, "cb");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, flags) == 96, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_index_dec_args, pad0) == 100, "pad0");

/* Phase 9D: Native HIP pruned-topk tile gather (aux_index.hip, tf_ds_aux_gather_tiles), replacing Triton _gather_tiles
 * (BN = 64 int64s = 512 B = 1 wave32 per tile, 8 tiles/WG, b128 loads/stores, 0-bit exact). Grid (ceil(kk/8), rows, 1),
 * block 256. */
typedef struct {
    uint64_t keys, tpos, out;
    int64_t ks;
    int32_t rows, n, kk, pad0;
} tf_ds_aux_gather_tiles_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_gather_tiles_args) == 48, "tf_ds_aux_gather_tiles_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_tiles_args, keys) == 0, "keys");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_tiles_args, tpos) == 8, "tpos");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_tiles_args, out) == 16, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_tiles_args, ks) == 24, "ks");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_tiles_args, rows) == 32, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_tiles_args, n) == 36, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_tiles_args, kk) == 40, "kk");
TF_DS_ASSERT(offsetof(tf_ds_aux_gather_tiles_args, pad0) == 44, "pad0");

/* Phase 8B: Fused FITQ attention split-merge + inverse RoPE + rot_in=1024 A8 quant (fitq_linear.hip).
 * Eliminates _sparse_attn_merge + aux_rope_heads(inv) + rot_q_1024 and two rd.o VRAM round-trips per layer.
 * Grid (rows, groups, 1), block 512. */
typedef struct {
    uint64_t pm, pl, po, sink, cos_t, sin_t, pos, sign_in, act_i8, act_scale, act_sum;
    int32_t rows, groups, splits, rd;
} tf_ds_fitq_attn_rot1024_args;
TF_DS_ASSERT(sizeof(tf_ds_fitq_attn_rot1024_args) == 104, "tf_ds_fitq_attn_rot1024_args size");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, pm) == 0, "pm");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, pl) == 8, "pl");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, po) == 16, "po");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, sink) == 24, "sink");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, cos_t) == 32, "cos_t");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, sin_t) == 40, "sin_t");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, pos) == 48, "pos");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, sign_in) == 56, "sign_in");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, act_i8) == 64, "act_i8");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, act_scale) == 72, "act_scale");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, act_sum) == 80, "act_sum");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, rows) == 88, "rows");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, groups) == 92, "groups");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, splits) == 96, "splits");
TF_DS_ASSERT(offsetof(tf_ds_fitq_attn_rot1024_args, rd) == 100, "rd");

/* w-tri: the mHC posted streams and mixes of a prompt chunk (aux_hc.hip, tf_ds_aux_hc_mix_pf_d5120). Device addresses:
 * x bf16 [rows, 4, 5120]; xo bf16 [rows, 4, 5120] (flags bit 0, posted); g fp32 [world, rows, 5120], rank q at
 * g + q rs elements; post fp32 [rows, 4]; comb fp32 [rows, 4, 4]; fn fp32 [24, 20480]; part fp32 [rows, 40, 32]
 * (slots 0..24 written). world 1 or 2. Grid (10 ceil(rows / 32), 1, 1), block 256. */
typedef struct {
    uint64_t x, xo, g, post, comb, fn, part;
    int64_t rs;
    int32_t rows, world, flags, pad0;
} tf_ds_aux_hc_mix_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_mix_args) == 80, "tf_ds_aux_hc_mix_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, xo) == 8, "xo");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, g) == 16, "g");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, post) == 24, "post");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, comb) == 32, "comb");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, fn) == 40, "fn");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, part) == 48, "part");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, rs) == 56, "rs");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, rows) == 64, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, world) == 68, "world");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, flags) == 72, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_mix_args, pad0) == 76, "pad0");

/* Phase 7B: single-pass non-temporal mHC finish (aux_hc.hip, tf_ds_aux_hc_finish_d5120), replacing _hc_finish on
 * prefill chunks (reads X once instead of twice). Grid (rows, 1, 1), block 320. flags: 0. */
typedef struct {
    uint64_t x, part, base, scale, pre_in, nw, out, pre_out, post, comb;
    float eps, hc_eps;
    int32_t rows, iters, flags, pad0;
} tf_ds_aux_hc_finish_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_hc_finish_args) == 104, "tf_ds_aux_hc_finish_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, part) == 8, "part");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, base) == 16, "base");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, scale) == 24, "scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, pre_in) == 32, "pre_in");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, nw) == 40, "nw");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, out) == 48, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, pre_out) == 56, "pre_out");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, post) == 64, "post");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, comb) == 72, "comb");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, eps) == 80, "eps");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, hc_eps) == 84, "hc_eps");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, rows) == 88, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, iters) == 92, "iters");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, flags) == 96, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_hc_finish_args, pad0) == 100, "pad0");

/* Phase 7B: 8-wave MoE router (aux_gate.hip, tf_ds_aux_route_parts_512), replacing Triton _route_parts (kc > 0) and
 * _route (kc == 0) for ne <= 512, topk <= 16, slots <= 32. Grid (rows, 1, 1), block 256. */
typedef struct {
    uint64_t src, bias, pick, wts;
    float scale;
    int32_t shared_id, ne, topk, slots, kc, rows, pad0;
} tf_ds_aux_route_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_route_args) == 64, "tf_ds_aux_route_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, src) == 0, "src");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, bias) == 8, "bias");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, pick) == 16, "pick");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, wts) == 24, "wts");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, scale) == 32, "scale");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, shared_id) == 36, "shared_id");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, ne) == 40, "ne");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, topk) == 44, "topk");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, slots) == 48, "slots");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, kc) == 52, "kc");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, rows) == 56, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_route_args, pad0) == 60, "pad0");

/* Phase 9D: Native HIP MoE decode router partial matmul (aux_gate.hip, tf_ds_aux_rowmm_parts_e32 / _e32_w4), replacing
 * Triton _rowmm_parts bit-for-bit (0 ULP via exact in-lane FMA + RDNA3 DPP row_shr:8,4,2,1 + permlanex16).
 * x bf16 [rows, k] (row stride xs); w fp16 [n, k]; s fp32 [rows, kc, n] where kc = k / 256.
 * Grid (kc, ceil(n / 32), 1), block 64 (epw=16, N>128) or block 128 (epw=8, N<=128). */
typedef struct {
    uint64_t x, w, s;
    int32_t xs, rows, k, n, kc, pad0;
} tf_ds_aux_rowmm_parts_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_rowmm_parts_args) == 48, "tf_ds_aux_rowmm_parts_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, w) == 8, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, s) == 16, "s");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, xs) == 24, "xs");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, rows) == 28, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, k) == 32, "k");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, n) == 36, "n");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, kc) == 40, "kc");
TF_DS_ASSERT(offsetof(tf_ds_aux_rowmm_parts_args, pad0) == 44, "pad0");

/* w-link: tcp_proxy's mapped coherent slab header (coll.hip; tcp_proxy.zig Shared/Slot). One slot per gather in flight:
 * ready/done/consumed are generations (the gather's sequence number), bytes and site describe the gather for the host
 * proxy thread. seq counts staged gathers (the stage kernel's last block advances it); staged/collected count the
 * blocks of the stage/collect in flight; abort non-zero ends every device wait. At most 16 slots. */
typedef struct {
    uint64_t ready, done, consumed, bytes, site, pad[3];
} tf_ds_coll_slot;
TF_DS_ASSERT(sizeof(tf_ds_coll_slot) == 64, "tf_ds_coll_slot size");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, ready) == 0, "ready");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, done) == 8, "done");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, consumed) == 16, "consumed");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, bytes) == 24, "bytes");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, site) == 32, "site");
TF_DS_ASSERT(offsetof(tf_ds_coll_slot, pad) == 40, "pad");

#define TF_DS_COLL_MAX_SLOTS 16
typedef struct {
    uint32_t abort, pad0;
    uint64_t seq;
    uint32_t staged, collected;
    uint64_t pad1[5];
    tf_ds_coll_slot slot[TF_DS_COLL_MAX_SLOTS];
} tf_ds_coll_shared;
TF_DS_ASSERT(sizeof(tf_ds_coll_shared) == 64 + TF_DS_COLL_MAX_SLOTS * 64, "tf_ds_coll_shared size");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, abort) == 0, "abort");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, pad0) == 4, "pad0");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, seq) == 8, "seq");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, staged) == 16, "staged");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, collected) == 20, "collected");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, pad1) == 24, "pad1");
TF_DS_ASSERT(offsetof(tf_ds_coll_shared, slot) == 64, "slot");

/* w-tri: the MoE router gate's logits of a prompt chunk (aux_gate.hip, tf_ds_aux_gate_logits_d5120). Device addresses:
 * x bf16 [rows, 5120]; w fp16 [ne, 5120] (the weight as stored); out fp32 [rows, ne] = x . w^T; flags 0. Two builds:
 * tf_ds_aux_gate_logits_d5120 for ne a multiple of 128 (384 routed experts, the drafter's 128): grid (ceil(rows / 64),
 * ne / 128, 1), block 256; tf_ds_aux_gate_logits_n32_d5120 for ne = 32 (the indexer's weights_proj): grid
 * (ceil(rows / 32), 1, 1), block 128. */
typedef struct {
    uint64_t x, w, out;
    int32_t rows, ne, flags, pad0;
} tf_ds_aux_gate_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_gate_args) == 40, "tf_ds_aux_gate_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, w) == 8, "w");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, out) == 16, "out");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, rows) == 24, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, ne) == 28, "ne");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, flags) == 32, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_gate_args, pad0) == 36, "pad0");

/* w-tri: the attention heads' RoPE (aux_rope.hip, tf_ds_aux_rope_heads), _rope_heads' bits. Device addresses: x bf16
 * [rows, h, hd] (rotated in place: the last rd dims of each head as pairs); cos, sin fp32 [positions, rd / 2]; pos
 * int64 [rows]. rd a multiple of 8 (64); flags bit 0: inverse. Grid (ceil(rows h rd / 8 / 256), 1, 1), block 256. */
typedef struct {
    uint64_t x, cos, sin, pos;
    int32_t rows, h, hd, rd, flags, pad0;
} tf_ds_aux_rope_heads_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_rope_heads_args) == 56, "tf_ds_aux_rope_heads_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, x) == 0, "x");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, cos) == 8, "cos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, sin) == 16, "sin");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, pos) == 24, "pos");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, rows) == 32, "rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, h) == 36, "h");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, hd) == 40, "hd");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, rd) == 44, "rd");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, flags) == 48, "flags");
TF_DS_ASSERT(offsetof(tf_ds_aux_rope_heads_args, pad0) == 52, "pad0");

/* glue.l2_prefetch's first parameter (ops.zig Prefetch): up to 16 device ranges, each
 * its first byte and length; the kernel's other two parameters are int64 delay_ns and wave_ns. */
typedef struct {
    uint64_t ptr[16];
    uint64_t bytes[16];
    int32_t n;
    int32_t pad0;
} tf_ds_prefetch;
TF_DS_ASSERT(sizeof(tf_ds_prefetch) == 264, "tf_ds_prefetch size");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, ptr) == 0, "ptr");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, bytes) == 128, "bytes");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, n) == 256, "n");
TF_DS_ASSERT(offsetof(tf_ds_prefetch, pad0) == 260, "pad0");

// tf_ds_markov_key (aux_markov.hip): a row's sampling seed, its first draft's position and 1 / its draft temperature
typedef struct {
    uint64_t seed, position;
    float inv_t;
    uint32_t pad0;
} tf_ds_markov_key;
TF_DS_ASSERT(sizeof(tf_ds_markov_key) == 24, "tf_ds_markov_key size");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, seed) == 0, "seed");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, position) == 8, "position");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, inv_t) == 16, "inv_t");
TF_DS_ASSERT(offsetof(tf_ds_markov_key, pad0) == 20, "pad0");

// tf_ds_aux_markov_race_args: the buffers and strides of tri_aux.MarkovRaceArgs; grid (n_rows, 1, 1), block 1024
typedef struct {
    uint64_t lg, tok, slot, cache, stage, keys, send;
    int64_t l_row, t_stride, c_row, s_row;
    int32_t n_rows, n_cols, id0, step;
} tf_ds_aux_markov_race_args;
TF_DS_ASSERT(sizeof(tf_ds_aux_markov_race_args) == 104, "tf_ds_aux_markov_race_args size");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, lg) == 0, "lg");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, tok) == 8, "tok");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, slot) == 16, "slot");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, cache) == 24, "cache");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, stage) == 32, "stage");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, keys) == 40, "keys");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, send) == 48, "send");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, l_row) == 56, "l_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, t_stride) == 64, "t_stride");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, c_row) == 72, "c_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, s_row) == 80, "s_row");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, n_rows) == 88, "n_rows");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, n_cols) == 92, "n_cols");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, id0) == 96, "id0");
TF_DS_ASSERT(offsetof(tf_ds_aux_markov_race_args, step) == 100, "step");

/* FITQ EP=2 routed MoE (fitq_moe.hip, t3 specialized for gfx1151 wave32).
 * Every fitq.moe.* kernel takes this single 240-byte by-value struct. */
typedef struct {
    uint64_t gu_streams;
    uint64_t gu_s_row;
    uint64_t gu_out_signs;
    uint64_t gu_sign_in;
    uint64_t down_streams;
    uint64_t down_s_row;
    uint64_t down_out_signs;
    uint64_t down_sign_in;
    uint64_t x;
    uint64_t pick;
    uint64_t wts;
    uint64_t out;
    uint64_t act_i8;
    uint64_t act_scale;
    uint64_t act_sum;
    uint64_t mid;
    uint64_t down_out;
    uint64_t rows_token;
    uint64_t rows_expert;
    uint64_t slot_to_pos;
    uint64_t groups;
    uint64_t bounds;
    uint64_t counters;
    uint32_t rows;
    uint32_t top_k;
    uint32_t pick_stride;
    uint32_t expert_lo;
    uint32_t e_local;
    uint32_t d;
    uint32_t inter;
    uint32_t ldx;
    uint32_t ldo;
    uint32_t max_group;
    float unit_gu;
    float unit_down;
    float c_shift;
    float swiglu_limit;
} tf_ds_fitq_moe_args;
TF_DS_ASSERT(sizeof(tf_ds_fitq_moe_args) == 240, "tf_ds_fitq_moe_args size");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, gu_streams) == 0, "gu_streams");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, gu_s_row) == 8, "gu_s_row");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, gu_out_signs) == 16, "gu_out_signs");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, gu_sign_in) == 24, "gu_sign_in");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, down_streams) == 32, "down_streams");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, down_s_row) == 40, "down_s_row");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, down_out_signs) == 48, "down_out_signs");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, down_sign_in) == 56, "down_sign_in");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, x) == 64, "x");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, pick) == 72, "pick");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, wts) == 80, "wts");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, out) == 88, "out");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, act_i8) == 96, "act_i8");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, act_scale) == 104, "act_scale");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, act_sum) == 112, "act_sum");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, mid) == 120, "mid");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, down_out) == 128, "down_out");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, rows_token) == 136, "rows_token");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, rows_expert) == 144, "rows_expert");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, slot_to_pos) == 152, "slot_to_pos");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, groups) == 160, "groups");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, bounds) == 168, "bounds");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, counters) == 176, "counters");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, rows) == 184, "rows");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, top_k) == 188, "top_k");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, pick_stride) == 192, "pick_stride");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, expert_lo) == 196, "expert_lo");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, e_local) == 200, "e_local");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, d) == 204, "d");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, inter) == 208, "inter");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, ldx) == 212, "ldx");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, ldo) == 216, "ldo");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, max_group) == 220, "max_group");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, unit_gu) == 224, "unit_gu");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, unit_down) == 228, "unit_down");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, c_shift) == 232, "c_shift");
TF_DS_ASSERT(offsetof(tf_ds_fitq_moe_args, swiglu_limit) == 236, "swiglu_limit");

/* Phase 9B (D2.1): Multi-output FP8 E4M3fn + UE8M0 WMMA decode args (up to 4 outputs in 1 launch). */
typedef struct {
    uint64_t w[4];
    uint64_t s[4];
    uint64_t x[4];
    uint64_t y[4];
    uint32_t ldx[4];
    uint32_t ldy[4];
    uint32_t n[4];
    uint32_t blk_off[4];
    int32_t k;
    int32_t rows;
    uint32_t n_outs;
    uint32_t bf16_mask;
} tf_ds_fp8_multi_args;
TF_DS_ASSERT(sizeof(tf_ds_fp8_multi_args) == 208, "tf_ds_fp8_multi_args size");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, w) == 0, "w");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, s) == 32, "s");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, x) == 64, "x");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, y) == 96, "y");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, ldx) == 128, "ldx");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, ldy) == 144, "ldy");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, n) == 160, "n");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, blk_off) == 176, "blk_off");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, k) == 192, "k");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, rows) == 196, "rows");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, n_outs) == 200, "n_outs");
TF_DS_ASSERT(offsetof(tf_ds_fp8_multi_args, bf16_mask) == 204, "bf16_mask");

#endif
