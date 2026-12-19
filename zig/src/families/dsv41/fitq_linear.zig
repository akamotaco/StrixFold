//! Native FITQ t4 (wq_b, wo_a, wo_b) and plain8 (head.weight) linear launchers for AMD gfx1151 (fitq_linear.hip).
//! All decode kernels are 100% row-invariant and HIP-graph capturable with zero host synchronization.
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");

/// Matches `tf_ds_fitq_attn_rot1024_args` in `zig/kernels/hip/dsv41/abi.h` byte for byte (104 B).
pub const AttnRot1024Args = extern struct {
    pm: u64,
    pl: u64,
    po: u64,
    sink: u64,
    cos_t: u64,
    sin_t: u64,
    pos: u64,
    sign_in: u64,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    rows: i32,
    groups: i32,
    splits: i32,
    rd: i32,
};

pub const Kernels = struct {
    rot_q_128: gpu.Function,
    rot_q_256: gpu.Function,
    rmsnorm_rot_q_256: ?gpu.Function = null,
    rot_q_1024: gpu.Function,
    rot_q_1024_rope: ?gpu.Function = null,
    attn_merge_rope_rot1024: ?gpu.Function = null,
    rot_f32_1024: gpu.Function,
    dec_t4_f32: gpu.Function,
    dec_t4_bf16: gpu.Function,
    dec_t4_bf16_rope: ?gpu.Function = null,
    woa_dec_t4_bf16: gpu.Function,
    pre_t4_f32: gpu.Function,
    pre_t4_bf16: gpu.Function,
    woa_pre_t4_bf16: gpu.Function,
    pre_t4_128_f32: ?gpu.Function = null,
    pre_t4_128_bf16: ?gpu.Function = null,
    woa_pre_t4_128_bf16: ?gpu.Function = null,
    head_plain8: gpu.Function,
};

/// Scratch buffers for up to `cap` rows of t4 activation rotation/quantization (up to 4 groups)
/// and up to `x_rot_cap` rows of exact FP32 rotation for plain8 head.weight.
pub const Scratch = struct {
    cap: usize,
    x_rot_cap: usize,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    x_rot: u64,

    pub fn sizes(cap: usize, x_rot_cap: usize) [4]usize {
        const slots = 4 * cap;
        return .{
            slots * 4096, // act_i8 (4 groups x cap x 4096 B)
            slots * 4, // act_scale (fp32)
            slots * 4, // act_sum (i32)
            x_rot_cap * 5120 * 4, // x_rot (fp32 [x_rot_cap, 5120])
        };
    }
};

fn launchT4(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    fl: weights.FitqLinear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
    out_bf16: bool,
    accumulate: bool,
) !void {
    if (rows <= 16) {
        var a: gpu.Args = .{};
        a.add(fl.streams);
        a.add(fl.s_row);
        a.add(fl.out_signs);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(y);
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        if (out_bf16) {
            try gpu.launch.launch(k.dec_t4_bf16, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
        } else {
            a.add(@as(i32, @intFromBool(accumulate)));
            try gpu.launch.launch(k.dec_t4_f32, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
        }
    } else {
        const use_128 = rows > 64 and (l.k % 128 == 0) and
            (if (out_bf16) k.pre_t4_128_bf16 != null else k.pre_t4_128_f32 != null);
        var a: gpu.Args = .{};
        a.add(fl.streams);
        a.add(fl.s_row);
        a.add(fl.out_signs);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(y);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(l.n)));
        a.add(@as(i32, @intCast(l.k)));
        a.add(@as(i64, @intCast(ldy)));
        a.add(fl.unit);
        a.add(fl.c_shift);
        if (!out_bf16) a.add(@as(i32, @intFromBool(accumulate)));
        if (use_128) {
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (l.n / 128);
            const f = if (out_bf16) k.pre_t4_128_bf16.? else k.pre_t4_128_f32.?;
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 512 } }, s, &a);
        } else {
            const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (l.n / 128);
            const f = if (out_bf16) k.pre_t4_bf16 else k.pre_t4_f32;
            try gpu.launch.launch(f, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &a);
        }
    }
}

/// Whether `q_norm + wq_b` can use the fused RMSNorm + rot_in=256 A8 quant path (`rmsnormRot256` + `linearPreRotated`).
pub fn canFuseRmsnormRot256(k: ?*const Kernels, l: weights.Linear, d: usize) bool {
    const fql = k orelse return false;
    const fl = l.fitq orelse return false;
    return fql.rmsnorm_rot_q_256 != null and fl.kind == .t4 and fl.rot_in == 256 and
        l.k == d and d > 0 and d <= 4096 and d % 256 == 0;
}

/// Whether `sparseAttn(splits) + ropeHeads(inv) + wo_a` can fuse merge + inv-RoPE + rot_q_1024 (`woaFromAttnParts`).
pub fn canFuseWoaAttnParts(k: ?*const Kernels, ws: []const weights.Linear, rows: usize, h: usize, hd: usize, rd: usize) bool {
    const fql = k orelse return false;
    if (fql.attn_merge_rope_rot1024 == null or ws.len != 4 or rows == 0 or rows > 16 or h != 32 or hd != 512 or rd == 0 or rd > 512 or (rd & 7) != 0) {
        return false;
    }
    const fl0 = ws[0].fitq orelse return false;
    return fl0.kind == .t4 and ws[0].k == 4096 and fl0.rot_in == 1024 and fl0.rot_out == 128;
}

/// Whether `wq_b` decode (`rows <= 16`) can fuse forward RoPE into `dec_t4_bf16_rope`.
pub fn canFuseDecRope(k: ?*const Kernels, l: weights.Linear, rows: usize, hd: usize, rd: usize) bool {
    const fql = k orelse return false;
    const fl = l.fitq orelse return false;
    return fql.dec_t4_bf16_rope != null and fl.kind == .t4 and fl.rot_out == 128 and
        rows > 0 and rows <= 16 and hd == 512 and rd > 0 and rd <= 128 and (rd & 7) == 0 and
        l.n > 0 and l.n % 512 == 0 and l.k > 0 and l.k <= 4096 and l.k % 16 == 0;
}

/// Whether prefill `ropeHeads(inv) + wo_a` can fuse inverse RoPE into `rot_q_1024_rope`.
pub fn canFuseWoaInvRope(k: ?*const Kernels, ws: []const weights.Linear, hd: usize, rd: usize) bool {
    const fql = k orelse return false;
    if (fql.rot_q_1024_rope == null or ws.len == 0 or ws.len > 4 or hd != 512 or rd == 0 or rd > 512 or (rd & 7) != 0) {
        return false;
    }
    const fl0 = ws[0].fitq orelse return false;
    return fl0.kind == .t4 and ws[0].k == 4096 and fl0.rot_in == 1024 and fl0.rot_out == 128;
}

/// Phase 9B (D2.2): FITQ t4 decode (`rows <= 16`) -> BF16 with fused forward RoPE (assumes `sc.act_*` pre-rotated).
pub fn linearPreRotatedRope(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    cos_t: u64,
    sin_t: u64,
    pos: u64,
    rd: usize,
    rows: usize,
) !void {
    if (rows == 0) return;
    const f = k.dec_t4_bf16_rope orelse return error.MissingKernel;
    const fl = l.fitq orelse return error.NotFitqLinear;
    if (fl.kind != .t4 or rows > 16 or rows > sc.cap or l.k == 0 or l.k > 4096 or l.k % 16 != 0 or l.n == 0 or l.n % 512 != 0 or fl.rot_out != 128 or rd == 0 or rd > 128 or (rd & 7) != 0) {
        return error.UnsupportedShape;
    }
    var a: gpu.Args = .{};
    a.add(fl.streams);
    a.add(fl.s_row);
    a.add(fl.out_signs);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(y);
    a.add(cos_t);
    a.add(sin_t);
    a.add(pos);
    a.add(@as(i32, @intCast(l.n)));
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(rd)));
    a.add(@as(i64, @intCast(ldy)));
    a.add(fl.unit);
    a.add(fl.c_shift);
    try gpu.launch.launch(f, .{ .grid = .{ .x = l.n / 128 }, .block = .{ .x = 512 } }, s, &a);
}

/// Phase 8B: Fused RMSNorm + rot_in=256 A8 quantization (writes BF16 `out_norm` AND `sc.act_*`).
pub fn rmsnormRot256(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    w_norm: u64,
    out_norm: u64,
    ldo: usize,
    eps: f32,
    rows: usize,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    const f = k.rmsnorm_rot_q_256 orelse return error.MissingKernel;
    if (fl.kind != .t4 or fl.rot_in != 256 or rows > sc.cap or l.k == 0 or l.k > 4096 or l.k % 256 != 0) {
        return error.UnsupportedShape;
    }
    var a: gpu.Args = .{};
    a.add(x);
    a.add(w_norm);
    a.add(out_norm);
    a.add(fl.sign_in);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldo)));
    a.add(eps);
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
}

/// Runs a FITQ t4 linear assuming `sc.act_i8/scale/sum` was already populated (e.g. by `rmsnormRot256`).
pub fn linearPreRotated(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
    out_bf16: bool,
    accumulate: bool,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    if (fl.kind != .t4 or rows > sc.cap or l.k == 0 or l.k > 4096 or l.k % 16 != 0 or l.n == 0 or l.n % 128 != 0 or fl.rot_out != 128 or (out_bf16 and accumulate)) {
        return error.UnsupportedShape;
    }
    try launchT4(k, s, l, fl, sc, y, ldy, rows, out_bf16, accumulate);
}

/// Runs a single FITQ linear (`t4` packed or `plain8` head) on `rows` BF16 input rows.
pub fn linear(
    k: *const Kernels,
    s: gpu.Stream,
    l: weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    y: u64,
    ldy: usize,
    rows: usize,
    out_bf16: bool,
    accumulate: bool,
) !void {
    if (rows == 0) return;
    const fl = l.fitq orelse return error.NotFitqLinear;
    switch (fl.kind) {
        .plain8 => {
            if (out_bf16 or accumulate or l.k != 5120 or fl.rot_in != 1024 or fl.rot_out != 1 or sc.x_rot_cap == 0) {
                return error.UnsupportedShape;
            }
            var r0: usize = 0;
            while (r0 < rows) {
                const rr = @min(sc.x_rot_cap, rows - r0);
                const xr = x + r0 * ldx * 2;
                const yr = y + r0 * ldy * 4;
                {
                    var a: gpu.Args = .{};
                    a.add(xr);
                    a.add(fl.sign_in);
                    a.add(sc.x_rot);
                    a.add(@as(i32, @intCast(rr)));
                    a.add(@as(i64, @intCast(ldx)));
                    try gpu.launch.launch(k.rot_f32_1024, .{ .grid = .{ .x = @intCast(rr) }, .block = .{ .x = 640 } }, s, &a);
                }
                {
                    var a: gpu.Args = .{};
                    a.add(fl.streams);
                    a.add(fl.s_row);
                    a.add(sc.x_rot);
                    a.add(yr);
                    a.add(@as(i32, @intCast(l.k)));
                    a.add(@as(i32, @intCast(l.n)));
                    a.add(@as(i32, @intCast(rr)));
                    a.add(@as(i64, @intCast(ldy)));
                    try gpu.launch.launch(k.head_plain8, .{ .grid = .{ .x = (l.n + 31) / 32 }, .block = .{ .x = 256 } }, s, &a);
                }
                r0 += rr;
            }
        },
        .t4 => {
            if (rows > sc.cap or l.k == 0 or l.k > 4096 or l.k % 16 != 0 or l.n == 0 or l.n % 128 != 0 or fl.rot_out != 128 or (out_bf16 and accumulate)) {
                return error.UnsupportedShape;
            }
            if (fl.rot_in == 128) {
                var a: gpu.Args = .{};
                a.add(x);
                a.add(fl.sign_in);
                a.add(sc.act_i8);
                a.add(sc.act_scale);
                a.add(sc.act_sum);
                a.add(@as(i32, @intCast(rows)));
                a.add(@as(i32, @intCast(l.k)));
                a.add(@as(i64, @intCast(ldx)));
                try gpu.launch.launch(k.rot_q_128, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
            } else if (fl.rot_in == 256) {
                var a: gpu.Args = .{};
                a.add(x);
                a.add(fl.sign_in);
                a.add(sc.act_i8);
                a.add(sc.act_scale);
                a.add(sc.act_sum);
                a.add(@as(i32, @intCast(rows)));
                a.add(@as(i32, @intCast(l.k)));
                a.add(@as(i64, @intCast(ldx)));
                try gpu.launch.launch(k.rot_q_256, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
            } else if (fl.rot_in == 1024 and l.k == 4096) {
                var a: gpu.Args = .{};
                a.add(x);
                a.add(fl.sign_in);
                a.add(sc.act_i8);
                a.add(sc.act_scale);
                a.add(sc.act_sum);
                a.add(@as(i32, @intCast(rows)));
                a.add(@as(i32, 1));
                a.add(@as(i64, @intCast(ldx)));
                try gpu.launch.launch(k.rot_q_1024, .{ .grid = .{ .x = @intCast(rows), .y = 1 }, .block = .{ .x = 512 } }, s, &a);
            } else {
                return error.UnsupportedShape;
            }
            try launchT4(k, s, l, fl, sc, y, ldy, rows, out_bf16, accumulate);
        },
    }
}

fn launchWoaT4(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    fl0: weights.FitqLinear,
    sc: Scratch,
    y: u64,
    ldy: usize,
    rows: usize,
) !void {
    const n_group = ws[0].n;
    var st: [4]u64 = @splat(fl0.streams);
    var sr: [4]u64 = @splat(fl0.s_row);
    var os: [4]u64 = @splat(fl0.out_signs);
    for (ws, 0..) |w, g| {
        const fl = w.fitq.?;
        st[g] = fl.streams;
        sr[g] = fl.s_row;
        os[g] = fl.out_signs;
    }
    var a: gpu.Args = .{};
    for (st) |p| a.add(p);
    for (sr) |p| a.add(p);
    for (os) |p| a.add(p);
    a.add(sc.act_i8);
    a.add(sc.act_scale);
    a.add(sc.act_sum);
    a.add(y);
    a.add(@as(i32, @intCast(n_group)));
    a.add(@as(i32, 4096));
    a.add(@as(i32, @intCast(ws.len)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(ldy)));
    a.add(fl0.unit);
    a.add(fl0.c_shift);
    if (rows <= 16) {
        try gpu.launch.launch(k.woa_dec_t4_bf16, .{ .grid = .{ .x = n_group / 128, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    } else if (rows > 64 and k.woa_pre_t4_128_bf16 != null) {
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 127) / 128) * (n_group / 128);
        try gpu.launch.launch(k.woa_pre_t4_128_bf16.?, .{ .grid = .{ .x = blocks, .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    } else {
        const blocks: u32 = ((@as(u32, @intCast(rows)) + 63) / 64) * (n_group / 128);
        try gpu.launch.launch(k.woa_pre_t4_bf16, .{ .grid = .{ .x = blocks, .y = @intCast(ws.len) }, .block = .{ .x = 256 } }, s, &a);
    }
}

fn validateWoa(ws: []const weights.Linear, sc: Scratch, rows: usize) !weights.FitqLinear {
    if (ws.len > 4 or rows > sc.cap) return error.UnsupportedShape;
    const fl0 = ws[0].fitq orelse return error.NotFitqLinear;
    const n_group = ws[0].n;
    if (fl0.kind != .t4 or ws[0].k != 4096 or fl0.rot_in != 1024 or fl0.rot_out != 128 or n_group == 0 or n_group % 128 != 0) {
        return error.UnsupportedShape;
    }
    for (ws[1..]) |w| {
        const fl = w.fitq orelse return error.NotFitqLinear;
        if (fl.kind != .t4 or w.k != 4096 or w.n != n_group or fl.rot_in != 1024 or fl.rot_out != 128 or fl.unit != fl0.unit or fl.c_shift != fl0.c_shift) {
            return error.UnsupportedShape;
        }
    }
    return fl0;
}

/// Phase 8B: Fused sparse-attn split merge + inverse RoPE + rot_q_1024 + FITQ t4 wo_a decode projection.
pub fn woaFromAttnParts(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    sc: Scratch,
    pm: u64,
    pl: u64,
    po: u64,
    sink: u64,
    cos_t: u64,
    sin_t: u64,
    pos: u64,
    splits: usize,
    rd: usize,
    y: u64,
    ldy: usize,
    rows: usize,
) !void {
    if (rows == 0 or ws.len == 0) return;
    const f = k.attn_merge_rope_rot1024 orelse return error.MissingKernel;
    if (ws.len != 4 or splits == 0 or splits > 8 or rd == 0 or rd > 512 or (rd & 7) != 0) return error.UnsupportedShape;
    const fl0 = try validateWoa(ws, sc, rows);
    var a: gpu.Args = .{};
    a.add(AttnRot1024Args{
        .pm = pm, .pl = pl, .po = po, .sink = sink, .cos_t = cos_t, .sin_t = sin_t, .pos = pos,
        .sign_in = fl0.sign_in, .act_i8 = sc.act_i8, .act_scale = sc.act_scale, .act_sum = sc.act_sum,
        .rows = @intCast(rows), .groups = @intCast(ws.len), .splits = @intCast(splits), .rd = @intCast(rd),
    });
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    try launchWoaT4(k, s, ws, fl0, sc, y, ldy, rows);
}

/// Phase 9B (P5.2): Fused inverse RoPE + multi-group rot_q_1024 + FITQ t4 wo_a projection (prefill).
pub fn woaInvRope(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    cos_t: u64,
    sin_t: u64,
    pos: u64,
    rd: usize,
    y: u64,
    ldy: usize,
    rows: usize,
) !void {
    if (rows == 0 or ws.len == 0) return;
    const f = k.rot_q_1024_rope orelse return error.MissingKernel;
    if (rd == 0 or rd > 512 or (rd & 7) != 0) return error.UnsupportedShape;
    const fl0 = try validateWoa(ws, sc, rows);
    {
        var a: gpu.Args = .{};
        a.add(x);
        a.add(fl0.sign_in);
        a.add(cos_t);
        a.add(sin_t);
        a.add(pos);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(ws.len)));
        a.add(@as(i32, @intCast(rd)));
        a.add(@as(i64, @intCast(ldx)));
        try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    }
    try launchWoaT4(k, s, ws, fl0, sc, y, ldy, rows);
}

/// Fused multi-group FITQ t4 wo_a projection (groups <= 4, K=4096, rot_in=1024, rot_out=128) -> BF16.
pub fn woa(
    k: *const Kernels,
    s: gpu.Stream,
    ws: []const weights.Linear,
    sc: Scratch,
    x: u64,
    ldx: usize,
    y: u64,
    ldy: usize,
    rows: usize,
) !void {
    if (rows == 0 or ws.len == 0) return;
    const fl0 = try validateWoa(ws, sc, rows);
    // Single multi-group rotation + A8 quantization launch for all groups
    {
        var a: gpu.Args = .{};
        a.add(x);
        a.add(fl0.sign_in);
        a.add(sc.act_i8);
        a.add(sc.act_scale);
        a.add(sc.act_sum);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(ws.len)));
        a.add(@as(i64, @intCast(ldx)));
        try gpu.launch.launch(k.rot_q_1024, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(ws.len) }, .block = .{ .x = 512 } }, s, &a);
    }
    try launchWoaT4(k, s, ws, fl0, sc, y, ldy, rows);
}
