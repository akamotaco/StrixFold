//! Dense bf16 projections (weights.Linear.dense): decode / verify windows through dense.hip's row-invariant K-staggered
//! GEMVs (WCols=2 for K >= 5120 && N >= 1024 or K >= 2048 && N >= 8192 [e.g. engram.wkv 25600x3072], else WCols=1;
//! fused shared_swiglu and woa_bf16), prompt chunks through native gfx1151 WMMA BF16->FP32 GEMMs (replacing rocBLAS's
//! scalar BSS fallback) or hipBLAS GemmEx (for BF16 outputs where rocBLAS already uses MI16x16x16 WMMA).
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");
const blas = @import("blas.zig");

/// dense.hip's kernels (hip_load.zig binds them; absent from a kit without the dense group).
pub const Kernels = struct {
    gemv: gpu.Function,
    swiglu: gpu.Function,
    edit: ?gpu.Function = null,
    gemv_bf16: ?gpu.Function = null,
    gemv_w2: ?gpu.Function = null,
    gemv_bf16_w2: ?gpu.Function = null,
    shared_swiglu: ?gpu.Function = null,
    woa_bf16: ?gpu.Function = null,
    gemm_wmma_128_f32: ?gpu.Function = null,
    gemm_wmma_64_f32: ?gpu.Function = null,
    // fp8.hip's native FP8 E4M3fn + UE8M0 (block-32) kernels (dispatched when Linear.fp8_scales != 0).
    fp8_gemv: ?gpu.Function = null,
    fp8_gemv_bf16: ?gpu.Function = null,
    fp8_shared_swiglu: ?gpu.Function = null,
    fp8_gemm_wmma_128_f32: ?gpu.Function = null,
    fp8_gemm_wmma_128_bf16: ?gpu.Function = null,
    fp8_gemm_wmma_64_f32: ?gpu.Function = null,
    fp8_gemm_wmma_64_bf16: ?gpu.Function = null,
    fp8_moe_gateup: ?gpu.Function = null,
    fp8_moe_down: ?gpu.Function = null,
    fp8_moe_q4_gateup: ?gpu.Function = null,
    fp8_moe_q4_down: ?gpu.Function = null,
};

/// Output columns a WCols=1 / WCols=2 GEMV block owns (8 waves of 1 or 2).
pub const block_cols_w1 = 8;
pub const block_cols_w2 = 16;

fn useW2(l: weights.Linear) bool {
    return (l.k >= 5120 and l.n >= 1024) or (l.k >= 2048 and l.n >= 8192);
}

/// y [rows, l.n] fp32 (rows ldy floats apart) = x [rows, l.k] bf16 (rows ldx elements apart) . l^T, or y + that when
/// `accumulate` (one fp32 add a value).
pub fn gemv(k: *const Kernels, s: gpu.Stream, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool) !void {
    if (l.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (l.k % 128 != 0 or l.dense % 16 != 0 or ldx < l.k or ldy < l.n) return error.UnsupportedShape;
    if (l.fp8_scales != 0) {
        const f = k.fp8_gemv orelse return error.MissingKernel;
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
    if (useW2(l)) if (k.gemv_w2) |f2| {
        return gpu.launch.launch(f2, .{ .grid = .{ .x = @intCast((l.n + block_cols_w2 - 1) / block_cols_w2) }, .block = .{ .x = 256 } }, s, &a);
    };
    try gpu.launch.launch(k.gemv, .{ .grid = .{ .x = @intCast((l.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
}

/// y [rows, l.n] bf16 (rows ldy elements apart) = x [rows, l.k] bf16 (rows ldx elements apart) . l^T.
pub fn gemvBf16(k: *const Kernels, s: gpu.Stream, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize) !void {
    if (l.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (l.k % 128 != 0 or l.dense % 16 != 0 or ldx < l.k or ldy < l.n) return error.UnsupportedShape;
    if (l.fp8_scales != 0) {
        const f = k.fp8_gemv_bf16 orelse return error.MissingKernel;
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
    if (useW2(l)) if (k.gemv_bf16_w2) |f2| {
        return gpu.launch.launch(f2, .{ .grid = .{ .x = @intCast((l.n + block_cols_w2 - 1) / block_cols_w2) }, .block = .{ .x = 256 } }, s, &a);
    };
    const f = k.gemv_bf16 orelse return error.MissingKernel;
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((l.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
}

/// Fused shared-expert gate (w1) + up (w3) + SwiGLU -> h [rows, w1.n] bf16 for decode windows.
pub fn sharedSwiglu(k: *const Kernels, s: gpu.Stream, w1: weights.Linear, w3: weights.Linear, x: u64, ldx: usize, h: u64, ldh: usize, rows: usize, limit: f32) !void {
    if (w1.dense == 0 or w3.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (w1.k != w3.k or w1.n != w3.n or w1.k % 128 != 0 or w1.dense % 16 != 0 or w3.dense % 16 != 0 or ldx < w1.k or ldh < w1.n) return error.UnsupportedShape;
    if (w1.fp8_scales != 0 or w3.fp8_scales != 0) {
        if (w1.fp8_scales == 0 or w3.fp8_scales == 0 or ldx % 8 != 0) return error.UnsupportedShape;
        const f = k.fp8_shared_swiglu orelse return error.MissingKernel;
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
        return gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((w1.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
    }
    const f = k.shared_swiglu orelse return error.MissingKernel;
    var a: gpu.Args = .{};
    a.add(w1.dense);
    a.add(w3.dense);
    a.add(x);
    a.add(h);
    a.add(@as(i32, @intCast(w1.k)));
    a.add(@as(i32, @intCast(w1.n)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldh)));
    a.add(limit);
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((w1.n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
}

/// Fused multi-group (1..4) wo_a BF16->BF16 GEMV for decode windows.
pub fn woaBf16(k: *const Kernels, s: gpu.Stream, ws: []const weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize) !void {
    const f = k.woa_bf16 orelse return error.MissingKernel;
    if (rows == 0 or ws.len == 0) return;
    if (ws.len > 4) return error.UnsupportedShape;
    const lk = ws[0].k;
    const ln = ws[0].n;
    if (lk % 128 != 0 or ldx < ws.len * lk or ldy < ws.len * ln) return error.UnsupportedShape;
    var ptrs: [4]u64 = .{ ws[0].dense, ws[0].dense, ws[0].dense, ws[0].dense };
    for (ws, 0..) |w, i| {
        if (w.dense == 0) return error.NotDense;
        if (w.k != lk or w.n != ln or w.dense % 16 != 0) return error.UnsupportedShape;
        ptrs[i] = w.dense;
    }
    var a: gpu.Args = .{};
    a.add(ptrs[0]);
    a.add(ptrs[1]);
    a.add(ptrs[2]);
    a.add(ptrs[3]);
    a.add(x);
    a.add(y);
    a.add(@as(i32, @intCast(lk)));
    a.add(@as(i32, @intCast(ln)));
    a.add(@as(i32, @intCast(ws.len)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldy)));
    const total_n = ws.len * ln;
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((total_n + block_cols_w1 - 1) / block_cols_w1) }, .block = .{ .x = 256 } }, s, &a);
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
                return gpu.launch.launch(fn64, .{ .grid = .{ .x = @intCast(g64) }, .block = .{ .x = 128 } }, s, &a);
            }
            const fn128 = (if (out_bf16) k.fp8_gemm_wmma_128_bf16 else k.fp8_gemm_wmma_128_f32) orelse return error.MissingKernel;
            return gpu.launch.launch(fn128, .{ .grid = .{ .x = @intCast(g128) }, .block = .{ .x = 256 } }, s, &a);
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
