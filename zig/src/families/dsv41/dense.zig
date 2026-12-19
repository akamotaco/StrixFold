//! Dense BF16 and native FP8 E4M3fn + UE8M0 projections (weights.Linear.dense / fp8_scales): decode / verify windows
//! through row-invariant K-staggered GEMVs (WCols=1; fused fp8_shared_swiglu), prompt chunks through native gfx1151
//! WMMA GEMMs (replacing rocBLAS's scalar BSS fallback) or hipBLAS GemmEx.
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");
const blas = @import("blas.zig");

/// dense.hip / fp8.hip's kernels (hip_load.zig binds them; absent from a kit without the dense group).
pub const Kernels = struct {
    gemv: gpu.Function,
    swiglu: gpu.Function,
    edit: ?gpu.Function = null,
    gemv_bf16: ?gpu.Function = null,
    gemm_wmma_128_f32: ?gpu.Function = null,
    gemm_wmma_64_f32: ?gpu.Function = null,
    // fp8.hip's native FP8 E4M3fn + UE8M0 (block-32) and Q4_0 MoE kernels (dispatched when Linear.fp8_scales != 0).
    fp8_gemv: ?gpu.Function = null,
    fp8_gemv_bf16: ?gpu.Function = null,
    fp8_shared_swiglu: ?gpu.Function = null,
    fp8_gemv_wmma_ks4: ?gpu.Function = null,
    fp8_gemv_wmma_ks8: ?gpu.Function = null,
    fp8_gemv_bf16_wmma_ks4: ?gpu.Function = null,
    fp8_gemv_bf16_wmma_ks8: ?gpu.Function = null,
    fp8_gemv_multi_wmma_ks8: ?gpu.Function = null,
    fp8_shared_swiglu_wmma_ks4: ?gpu.Function = null,
    fp8_shared_swiglu_wmma_ks8: ?gpu.Function = null,
    fp8_gemm_wmma_128_f32: ?gpu.Function = null,
    fp8_gemm_wmma_128_bf16: ?gpu.Function = null,
    fp8_gemm_wmma_64_f32: ?gpu.Function = null,
    fp8_gemm_wmma_64_bf16: ?gpu.Function = null,
    fp8_moe_q4_gateup: ?gpu.Function = null,
    fp8_moe_q4_down: ?gpu.Function = null,
};

/// Output columns a WCols=1 GEMV block owns (8 waves of 1).
pub const block_cols_w1 = 8;
/// Output columns a coalesced KSplit LDS-WMMA decode block owns (BN=16).
pub const block_cols_wmma_dec = 16;

/// Phase 9B (D2.1): Multi-output FP8 E4M3fn + UE8M0 WMMA decode args (matches abi.h tf_ds_fp8_multi_args, 208 B).
pub const Fp8MultiArgs = extern struct {
    w: [4]u64 = .{ 0, 0, 0, 0 },
    s: [4]u64 = .{ 0, 0, 0, 0 },
    x: [4]u64 = .{ 0, 0, 0, 0 },
    y: [4]u64 = .{ 0, 0, 0, 0 },
    ldx: [4]u32 = .{ 0, 0, 0, 0 },
    ldy: [4]u32 = .{ 0, 0, 0, 0 },
    n: [4]u32 = .{ 0, 0, 0, 0 },
    blk_off: [4]u32 = .{ 0, 0, 0, 0 },
    k: i32 = 0,
    rows: i32 = 0,
    n_outs: u32 = 0,
    bf16_mask: u32 = 0,
};

/// Whether 2..4 FP8 projections with uniform K (K % 256 == 0) can fuse into one WMMA ks8 multi-output launch.
pub fn canGemvMulti(
    k: ?*const Kernels,
    ls: []const weights.Linear,
    xs: []const u64,
    ldxs: []const usize,
    ldos: []const usize,
    rows: usize,
) bool {
    const dk = k orelse return false;
    if (dk.fp8_gemv_multi_wmma_ks8 == null or rows == 0 or ls.len < 2 or ls.len > 4) return false;
    const k0 = ls[0].k;
    if (k0 == 0 or k0 % 256 != 0) return false;
    for (ls, 0..) |l, i| {
        if (l.fitq != null or l.dense == 0 or l.fp8_scales == 0 or l.k != k0 or l.n == 0) return false;
        if (l.dense % 16 != 0 or !wantFp8WmmaDec(xs[i]) or ldxs[i] < l.k or ldxs[i] % 8 != 0 or ldos[i] < l.n) return false;
    }
    return true;
}

/// Phase 9B (D2.1): Fused 2..4-output FP8 WMMA ks8 decode launch (exact per-output local block K-stagger, 0-ULP identical).
pub fn gemvMulti(
    k: *const Kernels,
    s: gpu.Stream,
    ls: []const weights.Linear,
    xs: []const u64,
    ldxs: []const usize,
    outs: []const u64,
    ldos: []const usize,
    out_bf16: []const bool,
    rows: usize,
) !void {
    const f = k.fp8_gemv_multi_wmma_ks8 orelse return error.MissingKernel;
    if (rows == 0) return;
    if (!canGemvMulti(k, ls, xs, ldxs, ldos, rows)) return error.UnsupportedShape;
    var ma: Fp8MultiArgs = .{
        .k = @intCast(ls[0].k),
        .rows = @intCast(rows),
        .n_outs = @intCast(ls.len),
    };
    var total_blks: u32 = 0;
    for (ls, 0..) |l, i| {
        ma.w[i] = l.dense;
        ma.s[i] = l.fp8_scales;
        ma.x[i] = xs[i];
        ma.y[i] = outs[i];
        ma.ldx[i] = @intCast(ldxs[i]);
        ma.ldy[i] = @intCast(ldos[i]);
        ma.n[i] = @intCast(l.n);
        ma.blk_off[i] = total_blks;
        if (out_bf16[i]) ma.bf16_mask |= (@as(u32, 1) << @intCast(i));
        total_blks += @intCast((l.n + block_cols_wmma_dec - 1) / block_cols_wmma_dec);
    }
    var a: gpu.Args = .{};
    a.add(ma);
    try gpu.launch.launch(f, .{ .grid = .{ .x = total_blks }, .block = .{ .x = 256 } }, s, &a);
}

/// Always route aligned FP8 decode/verify windows (R >= 1) through the coalesced KSplit LDS-WMMA
/// kernels so every batch size R=1..20 sums K tiles in the exact same hardware order (100% row-invariant).
fn wantFp8WmmaDec(x: u64) bool {
    return x % 16 == 0;
}

/// y [rows, l.n] fp32 (rows ldy floats apart) = x [rows, l.k] bf16 (rows ldx elements apart) . l^T, or y + that when
/// `accumulate` (one fp32 add a value).
pub fn gemv(k: *const Kernels, s: gpu.Stream, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool) !void {
    if (l.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (l.k % 128 != 0 or l.dense % 16 != 0 or ldx < l.k or ldy < l.n) return error.UnsupportedShape;
    if (l.fp8_scales != 0) {
        if (ldx % 8 != 0) return error.UnsupportedShape;
        var a: gpu.Args = .{};
        a.add(l.dense);
        a.add(l.fp8_scales);
        a.add(x);
        a.add(y);
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i64, @intCast(ldx)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(@as(i32, @intFromBool(accumulate)));
        if (wantFp8WmmaDec(x)) {
            if (l.k % 256 == 0) {
                if (k.fp8_gemv_wmma_ks8) |fw| {
                    return gpu.launch.launch(fw, .{ .grid = .{ .x = @intCast((l.n + block_cols_wmma_dec - 1) / block_cols_wmma_dec) }, .block = .{ .x = 256 } }, s, &a);
                }
            }
            if (k.fp8_gemv_wmma_ks4) |fw| {
                return gpu.launch.launch(fw, .{ .grid = .{ .x = @intCast((l.n + block_cols_wmma_dec - 1) / block_cols_wmma_dec) }, .block = .{ .x = 128 } }, s, &a);
            }
        }
        const f = k.fp8_gemv orelse return error.MissingKernel;
        return gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((l.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
    }
    var a: gpu.Args = .{};
    a.add(l.dense);
    a.add(x);
    a.add(y);
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i32, @intCast(l.n)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldy)));
    a.add(@as(i32, @intFromBool(accumulate)));
    try gpu.launch.launch(k.gemv, .{ .grid = .{ .x = @intCast((l.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
}

/// y [rows, l.n] bf16 (rows ldy elements apart) = x [rows, l.k] bf16 (rows ldx elements apart) . l^T.
pub fn gemvBf16(k: *const Kernels, s: gpu.Stream, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize) !void {
    if (l.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (l.k % 128 != 0 or l.dense % 16 != 0 or ldx < l.k or ldy < l.n) return error.UnsupportedShape;
    if (l.fp8_scales != 0) {
        if (ldx % 8 != 0) return error.UnsupportedShape;
        var a: gpu.Args = .{};
        a.add(l.dense);
        a.add(l.fp8_scales);
        a.add(x);
        a.add(y);
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i64, @intCast(ldx)));
        a.add(@as(i64, @intCast(ldy)));
        if (wantFp8WmmaDec(x)) {
            if (l.k % 256 == 0) {
                if (k.fp8_gemv_bf16_wmma_ks8) |fw| {
                    return gpu.launch.launch(fw, .{ .grid = .{ .x = @intCast((l.n + block_cols_wmma_dec - 1) / block_cols_wmma_dec) }, .block = .{ .x = 256 } }, s, &a);
                }
            }
            if (k.fp8_gemv_bf16_wmma_ks4) |fw| {
                return gpu.launch.launch(fw, .{ .grid = .{ .x = @intCast((l.n + block_cols_wmma_dec - 1) / block_cols_wmma_dec) }, .block = .{ .x = 128 } }, s, &a);
            }
        }
        const f = k.fp8_gemv_bf16 orelse return error.MissingKernel;
        return gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((l.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
    }
    var a: gpu.Args = .{};
    a.add(l.dense);
    a.add(x);
    a.add(y);
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i32, @intCast(l.n)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldy)));
    const f = k.gemv_bf16 orelse return error.MissingKernel;
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((l.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
}

/// Fused FP8 shared-expert gate (w1) + up (w3) + SwiGLU -> h [rows, w1.n] bf16 for decode windows.
pub fn sharedSwiglu(k: *const Kernels, s: gpu.Stream, w1: weights.Linear, w3: weights.Linear, x: u64, ldx: usize, h: u64, ldh: usize, rows: usize, limit: f32) !void {
    if (w1.dense == 0 or w3.dense == 0 or w1.fp8_scales == 0 or w3.fp8_scales == 0) return error.NotDense;
    if (rows == 0) return;
    if (w1.k != w3.k or w1.n != w3.n or w1.k % 128 != 0 or w1.dense % 16 != 0 or w3.dense % 16 != 0 or ldx < w1.k or ldh < w1.n or ldx % 8 != 0) return error.UnsupportedShape;
    var a: gpu.Args = .{};
    a.add(w1.dense);
    a.add(w1.fp8_scales);
    a.add(w3.dense);
    a.add(w3.fp8_scales);
    a.add(x);
    a.add(h);
    a.add(@as(i32, @intCast(w1.k)));
    a.add(@as(i32, @intCast(w1.n)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldh)));
    a.add(limit);
    if (wantFp8WmmaDec(x)) {
        if (w1.k % 256 == 0) {
            if (k.fp8_shared_swiglu_wmma_ks8) |fw| {
                return gpu.launch.launch(fw, .{ .grid = .{ .x = @intCast((w1.n + block_cols_wmma_dec - 1) / block_cols_wmma_dec) }, .block = .{ .x = 256 } }, s, &a);
            }
        }
        if (k.fp8_shared_swiglu_wmma_ks4) |fw| {
            return gpu.launch.launch(fw, .{ .grid = .{ .x = @intCast((w1.n + block_cols_wmma_dec - 1) / block_cols_wmma_dec) }, .block = .{ .x = 128 } }, s, &a);
        }
    }
    const f = k.fp8_shared_swiglu orelse return error.MissingKernel;
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((w1.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
}

/// Prompt-chunk dense GEMM: native gfx1151 WMMA BF16->FP32 when out_bf16 is false and aligned, else hipBLAS GemmEx.
pub fn gemmOut(dk: ?*const Kernels, s: gpu.Stream, b: *const blas.Blas, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool, out_bf16: bool) !void {
    if (l.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (comptime gpu.backend == .hip) {
        if (l.fp8_scales != 0) {
            if (l.k % 32 != 0 or ldx % 8 != 0 or l.dense % 16 != 0 or x % 16 != 0) return error.UnsupportedShape;
            if (out_bf16 and accumulate) return error.UnsupportedShape;
            const k = dk orelse return error.MissingKernel;
            const g128 = ((rows + 127) / 128) * ((l.n + 127) / 128);
            const want_64 = g128 < 32 or (rows <= 64 and l.n < 8192);
            var a: gpu.Args = .{};
            a.add(l.dense);
            a.add(l.fp8_scales);
            a.add(x);
            a.add(y);
            a.add(@as(i32, @intCast(rows)));
            a.add(@as(i32, @intCast(l.n)));
            a.add(@as(i32, @intCast(l.k)));
            a.add(@as(i64, @intCast(ldx)));
            a.add(@as(i64, @intCast(ldy)));
            if (!out_bf16) a.add(@as(i32, @intFromBool(accumulate)));
            if (want_64) {
                const fn64 = (if (out_bf16) k.fp8_gemm_wmma_64_bf16 else k.fp8_gemm_wmma_64_f32) orelse return error.MissingKernel;
                const g64 = ((rows + 63) / 64) * ((l.n + 63) / 64);
                return gpu.launch.launch(fn64, .{ .grid = .{ .x = @intCast(g64) }, .block = .{ .x = 256 } }, s, &a);
            }
            const fn128 = (if (out_bf16) k.fp8_gemm_wmma_128_bf16 else k.fp8_gemm_wmma_128_f32) orelse return error.MissingKernel;
            return gpu.launch.launch(fn128, .{ .grid = .{ .x = @intCast(g128) }, .block = .{ .x = 512 } }, s, &a);
        }
        if (!out_bf16 and l.k % 32 == 0 and ldx % 8 == 0 and l.dense % 16 == 0 and x % 16 == 0) {
            if (dk) |k| {
                const g128 = ((rows + 127) / 128) * ((l.n + 127) / 128);
                const want_64 = g128 < 32 or (rows <= 64 and l.n < 8192);
                if (want_64) {
                    if (k.gemm_wmma_64_f32) |fn64| {
                        var a: gpu.Args = .{};
                        a.add(l.dense);
                        a.add(x);
                        a.add(y);
                        a.add(@as(i32, @intCast(rows)));
                        a.add(@as(i32, @intCast(l.n)));
                        a.add(@as(i32, @intCast(l.k)));
                        a.add(@as(i64, @intCast(ldx)));
                        a.add(@as(i64, @intCast(ldy)));
                        a.add(@as(i32, @intFromBool(accumulate)));
                        const g64 = ((rows + 63) / 64) * ((l.n + 63) / 64);
                        return gpu.launch.launch(fn64, .{ .grid = .{ .x = @intCast(g64) }, .block = .{ .x = 128 } }, s, &a);
                    }
                }
                if (k.gemm_wmma_128_f32) |fn128| {
                    var a: gpu.Args = .{};
                    a.add(l.dense);
                    a.add(x);
                    a.add(y);
                    a.add(@as(i32, @intCast(rows)));
                    a.add(@as(i32, @intCast(l.n)));
                    a.add(@as(i32, @intCast(l.k)));
                    a.add(@as(i64, @intCast(ldx)));
                    a.add(@as(i64, @intCast(ldy)));
                    a.add(@as(i32, @intFromBool(accumulate)));
                    return gpu.launch.launch(fn128, .{ .grid = .{ .x = @intCast(g128) }, .block = .{ .x = 256 } }, s, &a);
                }
            }
        }
        try b.gemmBf16Out(l.dense, x, ldx, y, ldy, rows, l.k, l.n, accumulate, out_bf16);
    } else return error.NotPortedYet;
}

/// Prompt-chunk dense GEMM with FP32 output.
pub fn gemm(dk: ?*const Kernels, s: gpu.Stream, b: *const blas.Blas, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool) !void {
    return gemmOut(dk, s, b, l, x, ldx, y, ldy, rows, accumulate, false);
}

/// h [rows, width] bf16 (rows ldh apart) = silu(min(g, limit)) * clamp(u, -limit, limit) of g, u fp32 (rows ld apart).
pub fn swiglu(k: *const Kernels, s: gpu.Stream, g: u64, u: u64, ld: usize, h: u64, ldh: usize, rows: usize, width: usize, limit: f32) !void {
    if (rows == 0) return;
    var a: gpu.Args = .{};
    a.add(g);
    a.add(u);
    a.add(@as(i64, @intCast(ld)));
    a.add(h);
    a.add(@as(i64, @intCast(ldh)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(width)));
    a.add(limit);
    const total = rows * width;
    try gpu.launch.launch(k.swiglu, .{ .grid = .{ .x = @intCast(@min((total + 255) / 256, 4096)) }, .block = .{ .x = 256 } }, s, &a);
}

/// out (+)= g * (y - alpha r (r . y)) for each fp32 row of y (edit.zig); out may be y when not accumulating.
pub fn edit(k: *const Kernels, s: gpu.Stream, ed: weights.Edit, y: u64, ldy: usize, out: u64, ldo: usize, n: usize, rows: usize, accumulate: bool) !void {
    const f = k.edit orelse return error.NoEditKernel;
    if (rows == 0) return;
    if (ldy < n or ldo < n) return error.UnsupportedShape;
    var a: gpu.Args = .{};
    a.add(ed.r);
    a.add(ed.g);
    a.add(ed.alpha);
    a.add(y);
    a.add(@as(i64, @intCast(ldy)));
    a.add(out);
    a.add(@as(i64, @intCast(ldo)));
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intFromBool(accumulate)));
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
}
