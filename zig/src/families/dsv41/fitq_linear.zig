//! Native FITQ t4 (wq_b, wo_a, wo_b) and plain8 (head.weight) linear launchers for AMD gfx1151 (fitq_linear.hip).
//! All decode kernels are 100% row-invariant and HIP-graph capturable with zero host synchronization.
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");

pub const Kernels = struct {
    rot_q_128: gpu.Function,
    rot_q_256: gpu.Function,
    rot_q_1024: gpu.Function,
    rot_f32_1024: gpu.Function,
    dec_t4_f32: gpu.Function,
    dec_t4_bf16: gpu.Function,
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
        },
    }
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
