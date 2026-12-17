//! FITQ t3 (3.0 bpw) EP=2 routed MoE launcher for AMD gfx1151 (fitq_moe.hip).
//! Zero host synchronization on both decode (WaveSplit / KSplit4) and prefill (WMMA_I8),
//! fully HIP-graph capturable, and handles tokens with 0 local experts on this rank cleanly.
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");
const dense = @import("dense.zig");

/// Threshold above which prompt chunks switch from decode group kernels to WMMA prefill tiles.
pub const prefill_min_rows: usize = 64;

/// Matches `tf_ds_fitq_moe_args` in `zig/kernels/hip/dsv41/abi.h` byte for byte (240 B).
pub const Args = extern struct {
    gu_streams: u64,
    gu_s_row: u64,
    gu_out_signs: u64,
    gu_sign_in: u64,
    down_streams: u64,
    down_s_row: u64,
    down_out_signs: u64,
    down_sign_in: u64,
    x: u64,
    pick: u64,
    wts: u64,
    out: u64,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    mid: u64,
    down_out: u64,
    rows_token: u64,
    rows_expert: u64,
    slot_to_pos: u64,
    groups: u64,
    bounds: u64,
    counters: u64,
    rows: u32,
    top_k: u32,
    pick_stride: u32,
    expert_lo: u32,
    e_local: u32,
    d: u32,
    inter: u32,
    ldx: u32,
    ldo: u32,
    max_group: u32,
    unit_gu: f32,
    unit_down: f32,
    c_shift: f32,
    swiglu_limit: f32,
};

pub const Kernels = struct {
    rot_quant_in: gpu.Function,
    rot_quant_mid: gpu.Function,
    decode_route: gpu.Function,
    prefill_route: gpu.Function,
    gateup_dec: gpu.Function,
    gateup_dec_ks4: gpu.Function,
    down_dec: gpu.Function,
    gateup_pre: gpu.Function,
    down_pre: gpu.Function,
    combine: gpu.Function,
};

/// Scratch buffers for up to `cap` rows (shared across decode rounds and prompt chunks).
pub const Scratch = struct {
    cap: usize,
    top_k: usize,
    e_local: usize,
    act_i8: u64,
    act_scale: u64,
    act_sum: u64,
    mid: u64,
    down_out: u64,
    rows_token: u64,
    rows_expert: u64,
    slot_to_pos: u64,
    groups: u64,
    bounds: u64,
    counters: u64,

    pub fn sizes(cap: usize, top_k: usize, d: usize, inter: usize, e_local: usize) [11]usize {
        const max_slots = cap * top_k;
        return .{
            @max(cap * d, max_slots * inter), // act_i8
            max_slots * 4, // act_scale
            max_slots * 4, // act_sum
            max_slots * inter * 4, // mid
            max_slots * d * 4, // down_out
            max_slots * 4, // rows_token
            max_slots * 4, // rows_expert
            max_slots * 4, // slot_to_pos
            @max(max_slots, e_local + (max_slots + 63) / 64) * 8, // groups (uint2 in decode, int32 tiles in prefill)
            (e_local + 1) * 4, // bounds
            16, // counters
        };
    }

    /// Compact scratch sizes for native FP8 grouped MoE (no A8 rotation buffers; BF16 mid).
    pub fn fp8Sizes(cap: usize, top_k: usize, d: usize, inter: usize, e_local: usize) [11]usize {
        const max_slots = cap * top_k;
        return .{
            0, // act_i8 (unused)
            0, // act_scale (unused)
            0, // act_sum (unused)
            max_slots * inter * 2, // mid (bf16 [max_slots, inter])
            max_slots * d * 4, // down_out (fp32 [max_slots, d])
            max_slots * 4, // rows_token
            max_slots * 4, // rows_expert
            max_slots * 4, // slot_to_pos
            @max(max_slots, e_local + (max_slots + 63) / 64) * 8, // groups
            0, // bounds (unused)
            16, // counters
        };
    }
};

fn useKs4Env() bool {
    const S = struct {
        var cached: ?bool = null;
    };
    if (S.cached == null) {
        // Default on: KS=4 (tf_ds_fitq_gateup_dec_ks4_t3) improves cold-LPDDR5X bandwidth on both R=1 (+5%) and R=4 (+4%)
        // with 0 register spills and identical math. Set TF_DS_FITQ_DEC_KS4=0 to force the legacy KS=2 kernel.
        S.cached = if (std.c.getenv("TF_DS_FITQ_DEC_KS4")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    }
    return S.cached.?;
}

fn launchOne(f: gpu.Function, s: gpu.Stream, gx: u32, gy: u32, bx: u32, args: Args) !void {
    var a: gpu.Args = .{};
    a.add(args);
    try gpu.launch.launch(f, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = bx } }, s, &a);
}

fn makeArgs(ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, max_group: u32, limit: f32) Args {
    return .{
        .gu_streams = ex.gu_streams,
        .gu_s_row = ex.gu_s_row,
        .gu_out_signs = ex.gu_out_signs,
        .gu_sign_in = ex.gu_sign_in,
        .down_streams = ex.down_streams,
        .down_s_row = ex.down_s_row,
        .down_out_signs = ex.down_out_signs,
        .down_sign_in = ex.down_sign_in,
        .x = x,
        .pick = pick,
        .wts = wts,
        .out = out,
        .act_i8 = sc.act_i8,
        .act_scale = sc.act_scale,
        .act_sum = sc.act_sum,
        .mid = sc.mid,
        .down_out = sc.down_out,
        .rows_token = sc.rows_token,
        .rows_expert = sc.rows_expert,
        .slot_to_pos = sc.slot_to_pos,
        .groups = sc.groups,
        .bounds = sc.bounds,
        .counters = sc.counters,
        .rows = @intCast(rows),
        .top_k = @intCast(top_k),
        .pick_stride = @intCast(pick_stride),
        .expert_lo = ex.expert_lo,
        .e_local = ex.e_local,
        .d = ex.d,
        .inter = ex.inter,
        .ldx = @intCast(ldx),
        .ldo = @intCast(ldo),
        .max_group = max_group,
        .unit_gu = ex.unit_gu,
        .unit_down = ex.unit_down,
        .c_shift = ex.c_shift,
        .swiglu_limit = limit,
    };
}

/// FITQ routed MoE decode path (1..63 rows; supports EP=2 and TP=2, graph-capturable, zero host sync).
pub fn decode(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    if (rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512) return error.UnsupportedShape;
    const args = makeArgs(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 4, limit);
    const slots: u32 = @intCast(rows * top_k);
    const gu_fn = if (useKs4Env()) k.gateup_dec_ks4 else k.gateup_dec;
    try launchOne(k.rot_quant_in, s, @intCast(rows), 1, 640, args);
    try launchOne(k.decode_route, s, 1, 1, 512, args);
    try launchOne(gu_fn, s, ex.inter / 128, slots, 512, args);
    try launchOne(k.rot_quant_mid, s, slots, 1, 288, args);
    try launchOne(k.down_dec, s, ex.d / 128, slots, 256, args);
    try launchOne(k.combine, s, (ex.d + 255) / 256, @intCast(rows), 256, args);
}

/// FITQ routed MoE prefill path (WMMA_I8, 64..cap rows; supports EP=2 and TP=2, zero host sync).
pub fn prompt(k: *const Kernels, s: gpu.Stream, ex: weights.FitqExperts, sc: Scratch, x: u64, ldx: usize, pick: u64, wts: u64, pick_stride: usize, out: u64, ldo: usize, rows: usize, top_k: usize, limit: f32) !void {
    if (rows == 0) return;
    if (rows > sc.cap or top_k > sc.top_k or ex.d != 5120 or (ex.inter != 1152 and ex.inter != 2304) or ex.e_local > 512) return error.UnsupportedShape;
    const args = makeArgs(ex, sc, x, ldx, pick, wts, pick_stride, out, ldo, rows, top_k, 64, limit);
    const slots: u32 = @intCast(rows * top_k);
    const max_tiles: u32 = @min(slots, ex.e_local + (slots + 63) / 64);
    try launchOne(k.rot_quant_in, s, @intCast(rows), 1, 640, args);
    try launchOne(k.prefill_route, s, 1, 1, 512, args);
    try launchOne(k.gateup_pre, s, ex.inter / 128, max_tiles, 512, args);
    try launchOne(k.rot_quant_mid, s, slots, 1, 288, args);
    try launchOne(k.down_pre, s, ex.d / 256, max_tiles, 512, args);
    try launchOne(k.combine, s, (ex.d + 255) / 256, @intCast(rows), 256, args);
}

/// Native 0-bit lossless FP8 E4M3fn + UE8M0 grouped MoE decode path (graph-capturable, zero host sync, row-invariant).
pub fn decodeFp8(
    dk: *const dense.Kernels,
    fk: *const Kernels,
    s: gpu.Stream,
    ex: weights.Fp8Experts,
    sc: Scratch,
    x: u64,
    ldx: usize,
    pick: u64,
    wts: u64,
    pick_stride: usize,
    out: u64,
    ldo: usize,
    rows: usize,
    top_k: usize,
    limit: f32,
) !void {
    if (rows == 0) return;
    if (rows > sc.cap or top_k > sc.top_k or ex.d % 128 != 0 or ex.inter % 128 != 0 or ex.e_local > 512) return error.UnsupportedShape;
    const gu_fn = (if (ex.is_q4) dk.fp8_moe_q4_gateup else dk.fp8_moe_gateup) orelse return error.MissingKernel;
    const dn_fn = (if (ex.is_q4) dk.fp8_moe_q4_down else dk.fp8_moe_down) orelse return error.MissingKernel;
    const args: Args = .{
        .gu_streams = ex.gu_data,
        .gu_s_row = ex.gu_scales,
        .gu_out_signs = 0,
        .gu_sign_in = 0,
        .down_streams = ex.down_data,
        .down_s_row = ex.down_scales,
        .down_out_signs = 0,
        .down_sign_in = 0,
        .x = x,
        .pick = pick,
        .wts = wts,
        .out = out,
        .act_i8 = 0,
        .act_scale = 0,
        .act_sum = 0,
        .mid = sc.mid,
        .down_out = sc.down_out,
        .rows_token = sc.rows_token,
        .rows_expert = sc.rows_expert,
        .slot_to_pos = sc.slot_to_pos,
        .groups = sc.groups,
        .bounds = 0,
        .counters = sc.counters,
        .rows = @intCast(rows),
        .top_k = @intCast(top_k),
        .pick_stride = @intCast(pick_stride),
        .expert_lo = ex.expert_lo,
        .e_local = ex.e_local,
        .d = ex.d,
        .inter = ex.inter,
        .ldx = @intCast(ldx),
        .ldo = @intCast(ldo),
        .max_group = 4,
        .unit_gu = 0.0,
        .unit_down = 0.0,
        .c_shift = 0.0,
        .swiglu_limit = limit,
    };
    const slots: u32 = @intCast(rows * top_k);
    try launchOne(fk.decode_route, s, 1, 1, 512, args);
    try launchOne(gu_fn, s, (ex.inter + 7) / 8, slots, 256, args);
    try launchOne(dn_fn, s, (ex.d + 7) / 8, slots, 256, args);
    try launchOne(fk.combine, s, (ex.d + 255) / 256, @intCast(rows), 256, args);
}
