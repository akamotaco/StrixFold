//! One rank's weights on the GPU in the served FITQ/FP8/BF16 layouts: native FITQ t4/plain8 linears, FITQ t3 EP=2
//! routed experts, Q4_0 DSpark routed experts, and FP8/BF16 dense projections. Every device tensor is listed by name.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const plan = @import("plan.zig");
const rank_cache = @import("rank_cache.zig");
const checkpoint = @import("checkpoint.zig");
const edit_mod = @import("edit.zig");
const dio = @import("core").direct_io;

/// The largest stretch of the rank cache read whole for one layer's experts.
const max_span = 4 << 30;
/// The size of one direct read within such a stretch.
const span_piece = 64 << 20;

pub const FitqLinearKind = enum(u8) { t4 = 0, plain8 = 1 };

/// A native FITQ linear projection (`t4` packed attention matrix or `plain8` LM head) run by fitq_linear.hip.
pub const FitqLinear = struct {
    kind: FitqLinearKind,
    streams: u64, // t4 packed u32 tiles or plain8 pre-XORed signed int8 [N, K]
    s_row: u64, // fp16 [N]
    out_signs: u64, // u32[(N+31)/32] for t4; 0 for plain8
    sign_in: u64, // u32[(K+31)/32]
    rot_in: u32,
    rot_out: u32,
    unit: f32,
    c_shift: f32,
    stream_bytes: u64, // bytes in `streams` (for paced L2 prefetch)
};

/// A linear projection:
/// - `fitq`: native FITQ `t4` or `plain8` projection (checkpoint part "fitq_meta_i32"); fitq_linear.zig runs it.
/// - `dense != 0` with `fp8_scales != 0`: FP8 E4M3fn [N, K] + UE8M0 block-32 scales [N, K/32]; dense.zig (fp8.hip) runs it.
/// - `dense != 0` with `fp8_scales == 0`: BF16 dense weight [N, K]; dense.zig (dense.hip) runs it.
pub const Linear = struct { k: u32, n: u32, dense: u64 = 0, fp8_scales: u64 = 0, fitq: ?FitqLinear = null };

/// A block's shared expert (run standalone beside the routed experts).
pub const SharedFfn = struct { w1: Linear, w3: Linear, w2: Linear, edit: ?Edit = null };

/// edit.zig's edit of one projection's output rows, on the device: r and g fp32 [D] (dense.zig's edit).
pub const Edit = struct { r: u64, g: u64, alpha: f32 };

/// A layer's EP=2 FITQ t3 (3.0 bpw) local routed experts (fitq_moe.hip / fitq_experts.zig).
pub const FitqExperts = struct {
    gu_streams: u64,
    gu_s_row: u64,
    gu_out_signs: u64,
    gu_sign_in: u64,
    down_streams: u64,
    down_s_row: u64,
    down_out_signs: u64,
    down_sign_in: u64,
    expert_lo: u32,
    e_local: u32,
    d: u32,
    inter: u32,
    unit_gu: f32,
    unit_down: f32,
    c_shift: f32,
};

/// A layer's TP=2 native FP8 E4M3fn + UE8M0 or block-32 INT4 (Q4_0) routed experts (fp8.hip / fitq_experts.zig).
pub const Fp8Experts = struct {
    gu_data: u64,
    gu_scales: u64,
    down_data: u64,
    down_scales: u64,
    expert_lo: u32,
    e_local: u32,
    d: u32,
    inter: u32,
    is_q4: bool = false,
};

pub const Layer = struct {
    idx: u32,
    ratio: u8,
    hc_attn: [3]u64 = .{ 0, 0, 0 }, // fn [24, hc * d] f32, scale [3], base [24]
    hc_ffn: [3]u64 = .{ 0, 0, 0 },
    attn_norm: u64 = 0,
    ffn_norm: u64 = 0,
    wq_a: Linear = undefined,
    q_norm: u64 = 0,
    wq_b: Linear = undefined, // this rank's heads' columns
    wkv: Linear = undefined,
    kv_norm: u64 = 0,
    sink: u64 = 0, // this rank's heads, f32
    wo_a: [4]Linear = undefined, // this rank's groups
    groups: u32 = 4, // wo_a's entries loaded: the rank's groups, its pair's half of them on a 2D node
    wo_b: Linear = undefined, // this rank's groups' input rows (a 2D node: its pair's output columns of them)
    wo_b_edit: ?Edit = null, // an edit of wo_b's output (edit.zig): on this rank's partial sum, before the gather
    comp_wkv: ?Linear = null,
    comp_wgate: ?Linear = null,
    comp_norm: u64 = 0,
    idx_wq_b: ?Linear = null,
    idx_proj: u64 = 0, // [idx_heads, d] f32
    idx_proj_h: u64 = 0, // the same in fp16 (Model.__init__)
    idx_wk: ?Linear = null,
    idx_k_norm: u64 = 0,
    gate_w: u64 = 0, // [E, d] f16
    gate_b: u64 = 0, // [E] f32
    gate_b_vl: u64 = 0, // [E] f32: the routing bias of image-span tokens (the checkpoint's extra gate_bias_vl)
    n_experts: u32 = 0, // total routed expert count (e.g. 384 main, 128 DSpark)
    fitq_experts: ?FitqExperts = null, // EP=2 FITQ t3 routed experts
    fp8_experts: ?Fp8Experts = null, // TP=2 native FP8 / Q4_0 routed experts (DSpark)
    shared: ?SharedFfn = null, // the shared expert run standalone
    engram_wkv: ?Linear = null, // this rank's hash columns' input rows
    engram_qk: u64 = 0, // q_weight * k_weight [hc, d] f32
};

pub const DSpark = struct { blocks: []Layer, main_proj: Linear, main_norm: u64, norm: u64, markov_embed: u64, markov_head: u64, conf: u64 };

/// A device tensor by the Python engine's dotted name.
pub const Named = struct { name: []u8, ptr: u64, len: usize };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: u64 = 0, // [V, d] bf16
    norm: u64 = 0,
    head: Linear = undefined, // this rank's vocabulary columns
    vocab_lo: usize = 0,
    vocab_hi: usize = 0,
    layers: []Layer = &.{},
    dspark: ?DSpark = null,
    buffers: std.ArrayList(gpu.DeviceBuffer) = .empty,
    named: std.ArrayList(Named) = .empty,
    bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        for (w.named.items) |n| w.gpa.free(n.name);
        w.buffers.deinit(w.gpa);
        w.named.deinit(w.gpa);
        if (w.dspark) |d| w.gpa.free(d.blocks);
        w.gpa.free(w.layers);
        w.* = undefined;
    }
};

/// Optional sidecar rank-cache file (TF_DS_WEIGHT_OVERRIDE) that replaces individual tensors
/// or sparse slices (`<key>|patch_ids` + `<key>|patch_data`) in-place on GPU with zero extra VRAM.
pub const OverrideCache = struct {
    file: std.Io.File,
    index: *const rank_cache.Index,
    io: std.Io,
};

/// Where entries come from: the lane's rank cache file, or the checkpoint read by the split.
pub const Source = union(enum) {
    cache: struct { file: std.Io.File, index: *const rank_cache.Index, io: std.Io, override: ?OverrideCache = null },
    shards: *const checkpoint.Shards,

    pub fn size(s: Source, key: []const u8) !usize {
        return switch (s) {
            .cache => |c| (c.index.get(key) orelse return error.MissingEntry).bytes,
            .shards => |sh| (try checkpoint.describe(sh, key)).bytes,
        };
    }

    pub fn read(s: Source, key: []const u8, out: []u8) !void {
        switch (s) {
            .cache => |c| {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.bytes != out.len) return error.BadSize;
                if (try c.file.readPositionalAll(c.io, out, e.offset) != out.len) return error.ShortRead;
            },
            .shards => |sh| try checkpoint.read(sh, key, out),
        }
    }
};

/// Fills `buf` from `f` at the aligned offset `base`, in direct reads of at most `piece` (aligned) bytes.
fn readWhole(f: dio.File, buf: dio.Buffer, base: u64, piece: usize) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = @min(buf.len - done, piece);
        _ = try f.read(@alignCast(buf[done..][0..n]), base + done, n);
        done += n;
    }
}

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    src: Source,
    w: *Weights,
    edits: ?*const edit_mod.File = null, // the blocks' edits (load's `edits`)
    host: std.ArrayList(u8) = .empty,
    aux: std.ArrayList(u8) = .empty,
    // A layer's expert entries read whole: experts() visits them out of file order, which defeats kernel readahead.
    span: []u8 = &.{},
    span_lo: u64 = 0,
    span_buf: ?dio.Buffer = null, // page_allocator's, so its pages go back to the system before the pool is sized
    direct: ?dio.File = null, // the cache reopened for direct reads (no page cache to fill and then reclaim)
    span_bytes: u64 = 0, // bytes read as spans and the time they took, for the load's log line
    span_ns: u64 = 0,
    override_entries: usize = 0,
    override_patches: usize = 0,
    override_keys_used: usize = 0,
    override_bytes: u64 = 0,

    fn overrideCache(L: *const Loader) ?OverrideCache {
        return switch (L.src) {
            .cache => |c| c.override,
            .shards => null,
        };
    }

    fn deinit(L: *Loader) void {
        L.host.deinit(L.gpa);
        L.aux.deinit(L.gpa);
        if (L.span_buf) |b| std.heap.page_allocator.free(b);
        if (L.direct) |*f| f.close();
    }

    /// Block `i`'s edit of `which` on the device, null when it has none.
    fn edit(L: *Loader, i: usize, which: edit_mod.Which, d: usize) !?Edit {
        const f = L.edits orelse return null;
        const v = (try f.get(i, which, d)) orelse return null;
        var nb: [96]u8 = undefined;
        const r = try L.upload(try std.fmt.bufPrint(&nb, "layers.{d}.{s}.edit.r", .{ i, @tagName(which) }), v.r);
        const g = try L.upload(try std.fmt.bufPrint(&nb, "layers.{d}.{s}.edit.g", .{ i, @tagName(which) }), v.g);
        return .{ .r = r, .g = g, .alpha = v.alpha };
    }

    fn upload(L: *Loader, name: []const u8, bytes: []const u8) !u64 {
        var b = try gpu.DeviceBuffer.alloc(L.d, bytes.len);
        errdefer b.free();
        try b.upload(0, bytes);
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = bytes.len });
        L.w.bytes += bytes.len;
        return b.ptr;
    }

    /// The entry's bytes, valid until the next entry() (a view into the span until endSpan).
    /// When a sidecar override holds `key`, its bytes replace the base cache entry transparently.
    fn entry(L: *Loader, key: []const u8) ![]u8 {
        if (L.overrideCache()) |ov| {
            if (ov.index.get(key)) |oe| {
                const want = try L.src.size(key);
                if (oe.bytes != want) return error.BadSize;
                try L.host.resize(L.gpa, @intCast(oe.bytes));
                if (try ov.file.readPositionalAll(ov.io, L.host.items, oe.offset) != oe.bytes) return error.ShortRead;
                L.override_entries += 1;
                L.override_keys_used += 1;
                L.override_bytes += oe.bytes;
                return L.host.items;
            }
        }
        if (L.spanned(key)) |bytes| return bytes;
        try L.host.resize(L.gpa, try L.src.size(key));
        try L.src.read(key, L.host.items);
        return L.host.items;
    }

    /// The entry's bytes in the span, when it lies inside it.
    fn spanned(L: *const Loader, key: []const u8) ?[]u8 {
        if (L.span.len == 0) return null;
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return null,
        };
        const e = c.index.get(key) orelse return null;
        if (e.offset < L.span_lo or e.offset + e.bytes > L.span_lo + L.span.len) return null;
        return L.span[@intCast(e.offset - L.span_lo)..][0..@intCast(e.bytes)];
    }

    /// Serves the entries in the cache bytes [lo, hi) from one whole read until endSpan; on failure each is read alone.
    fn beginSpan(L: *Loader, lo: u64, hi: u64) void {
        L.readSpan(lo, hi) catch |err| {
            std.log.warn("rank cache: reading bytes {d}..{d} whole failed ({t}); their entries are read one by one", .{ lo, hi, err });
            L.span = &.{};
        };
    }

    fn readSpan(L: *Loader, lo: u64, hi: u64) !void {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return,
        };
        if (hi <= lo or hi - lo > max_span) return;
        if (L.direct == null) {
            var path: [64]u8 = undefined;
            L.direct = try dio.File.open(try std.fmt.bufPrintSentinel(&path, "/proc/self/fd/{d}", .{c.file.handle}, 0));
        }
        const base = std.mem.alignBackward(u64, lo, dio.alignment);
        const need = dio.span(lo, @intCast(hi - lo));
        if (L.span_buf == null or L.span_buf.?.len < need) {
            if (L.span_buf) |b| std.heap.page_allocator.free(b);
            L.span_buf = null;
            L.span_buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), need);
        }
        const t0 = std.Io.Timestamp.now(c.io, .awake);
        try readWhole(L.direct.?, L.span_buf.?[0..need], base, span_piece);
        L.span_ns += @intCast(t0.durationTo(std.Io.Timestamp.now(c.io, .awake)).nanoseconds);
        L.span_bytes += need;
        L.span = L.span_buf.?[@intCast(lo - base)..][0..@intCast(hi - lo)];
        L.span_lo = lo;
    }

    fn endSpan(L: *Loader) void {
        L.span = &.{};
    }

    /// plain(name, dtype).cuda(): the entry as it is; streams >= 32 MiB entries (e.g. embed.weight 1.23 GiB) via O_DIRECT.
    fn plain(L: *Loader, tensor: []const u8, dtype: ?rank_cache.DType) !u64 {
        var kb: [256]u8 = undefined;
        const key = try plan.plainKey(&kb, tensor, dtype);
        if (L.src == .cache) {
            if (L.src.cache.index.get(key)) |e| {
                if (e.bytes >= (32 << 20)) return L.uploadLargeCache(tensor, key);
            }
        }
        return L.upload(tensor, try L.entry(key));
    }

    /// Uploads a large cache entry directly to GPU in 64 MiB O_DIRECT chunks (avoids page-cache pressure on unified memory).
    fn uploadLargeCache(L: *Loader, name: []const u8, key: []const u8) !u64 {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return L.upload(name, try L.entry(key)),
        };
        const e = c.index.get(key) orelse return error.MissingEntry;
        var b = try gpu.DeviceBuffer.alloc(L.d, @intCast(e.bytes));
        errdefer b.free();
        const whole_ov: ?rank_cache.Entry = if (c.override) |ov| ov.index.get(key) else null;
        if (whole_ov) |oe| {
            if (oe.bytes != e.bytes) return error.BadSize;
            const ov = c.override.?;
            const chunk_max: usize = span_piece;
            try L.host.resize(L.gpa, @intCast(@min(@as(u64, chunk_max), oe.bytes)));
            var done_ov: u64 = 0;
            while (done_ov < oe.bytes) {
                const want: usize = @intCast(@min(@as(u64, chunk_max), oe.bytes - done_ov));
                if (try ov.file.readPositionalAll(ov.io, L.host.items[0..want], oe.offset + done_ov) != want) return error.ShortRead;
                try b.upload(@intCast(done_ov), L.host.items[0..want]);
                done_ov += want;
            }
            L.override_entries += 1;
            L.override_keys_used += 1;
            L.override_bytes += oe.bytes;
        } else {
            if (L.direct == null) {
                var path: [64]u8 = undefined;
                L.direct = dio.File.open(try std.fmt.bufPrintSentinel(&path, "/proc/self/fd/{d}", .{c.file.handle}, 0)) catch null;
            }
            const chunk_max: usize = span_piece; // 64 MiB
            const buf_need = chunk_max + 2 * dio.alignment;
            if (L.span_buf == null or L.span_buf.?.len < buf_need) {
                if (L.span_buf) |old| std.heap.page_allocator.free(old);
                L.span_buf = null;
                L.span_buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), buf_need);
            }
            const buf = L.span_buf.?;
            const t0 = std.Io.Timestamp.now(c.io, .awake);
            var done: u64 = 0;
            while (done < e.bytes) {
                const want: usize = @intCast(@min(@as(u64, chunk_max), e.bytes - done));
                const file_off = e.offset + done;
                if (L.direct) |df| {
                    const base = std.mem.alignBackward(u64, file_off, dio.alignment);
                    const need = dio.span(file_off, want);
                    _ = try df.read(@alignCast(buf[0..need]), base, need);
                    const slice = buf[@intCast(file_off - base)..][0..want];
                    try b.upload(@intCast(done), slice);
                } else {
                    const slice = buf[0..want];
                    if (try c.file.readPositionalAll(c.io, slice, file_off) != want) return error.ShortRead;
                    try b.upload(@intCast(done), slice);
                }
                done += want;
            }
            L.span_ns += @intCast(t0.durationTo(std.Io.Timestamp.now(c.io, .awake)).nanoseconds);
            L.span_bytes += e.bytes;

            // Optional sparse slice patch: `<key>|patch_ids` (i32 [M]) + `<key>|patch_data` (u8 [M, stride])
            if (c.override) |ov| {
                var ikb: [320]u8 = undefined;
                var dkb: [320]u8 = undefined;
                const ik = std.fmt.bufPrint(&ikb, "{s}|patch_ids", .{key}) catch return error.NameTooLong;
                const dk = std.fmt.bufPrint(&dkb, "{s}|patch_data", .{key}) catch return error.NameTooLong;
                if (ov.index.get(ik)) |ie| {
                    const de = ov.index.get(dk) orelse return error.BadRankCache;
                    if (ie.dtype != .i32 or de.dtype != .u8 or de.rank != 2) return error.UnexpectedTensor;
                    const count = ie.numel();
                    if (de.shape[0] != count) return error.BadSize;
                    const stride: u64 = de.shape[1];
                    try L.aux.resize(L.gpa, @intCast(ie.bytes));
                    if (try ov.file.readPositionalAll(ov.io, L.aux.items, ie.offset) != ie.bytes) return error.ShortRead;
                    try L.host.resize(L.gpa, @intCast(stride));
                    for (0..count) |m| {
                        const id_i32 = std.mem.readInt(i32, L.aux.items[4 * m ..][0..4], .little);
                        if (id_i32 < 0) return error.BadRankCache;
                        const dst_off: u64 = @as(u64, @intCast(id_i32)) * stride;
                        if (dst_off + stride > e.bytes) return error.BadSize;
                        if (try ov.file.readPositionalAll(ov.io, L.host.items, de.offset + @as(u64, m) * stride) != stride) return error.ShortRead;
                        try b.upload(@intCast(dst_off), L.host.items);
                    }
                    L.override_patches += count;
                    L.override_keys_used += 2;
                    L.override_bytes += de.bytes;
                }
            }
        }
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = @intCast(e.bytes) });
        L.w.bytes += e.bytes;
        return b.ptr;
    }

    /// Loads a layer's EP=2 FITQ t3 routed experts from the rank cache.
    fn fitqExperts(L: *Loader, p: []const u8) !FitqExperts {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const mi_bytes = try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.meta_i32|None", .{p}));
        if (mi_bytes.len != 16) return error.UnexpectedTensor;
        const expert_lo: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[0..4], .little));
        const e_local: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[4..8], .little));
        const d: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[8..12], .little));
        const inter: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[12..16], .little));
        const mf_bytes = try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.meta_f32|None", .{p}));
        if (mf_bytes.len != 12) return error.UnexpectedTensor;
        const unit_gu: f32 = @bitCast(std.mem.readInt(u32, mf_bytes[0..4], .little));
        const unit_down: f32 = @bitCast(std.mem.readInt(u32, mf_bytes[4..8], .little));
        const c_shift: f32 = @bitCast(std.mem.readInt(u32, mf_bytes[8..12], .little));
        const gu_sign_in = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq.gu_sign_in", .{p}), try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.gu_sign_in|None", .{p})));
        const gu_s_row = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq.gu_s_row", .{p}), try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.gu_s_row|None", .{p})));
        const gu_out_signs = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq.gu_out_signs", .{p}), try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.gu_out_signs|None", .{p})));
        const gu_streams = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq.gu_streams", .{p}), try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.gu_streams|None", .{p}));
        const down_sign_in = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq.down_sign_in", .{p}), try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.down_sign_in|None", .{p})));
        const down_s_row = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq.down_s_row", .{p}), try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.down_s_row|None", .{p})));
        const down_out_signs = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq.down_out_signs", .{p}), try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.down_out_signs|None", .{p})));
        const down_streams = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.fitq.down_streams", .{p}), try std.fmt.bufPrint(&kb, "{s}.ffn.fitq.down_streams|None", .{p}));
        return .{
            .gu_streams = gu_streams,
            .gu_s_row = gu_s_row,
            .gu_out_signs = gu_out_signs,
            .gu_sign_in = gu_sign_in,
            .down_streams = down_streams,
            .down_s_row = down_s_row,
            .down_out_signs = down_out_signs,
            .down_sign_in = down_sign_in,
            .expert_lo = expert_lo,
            .e_local = e_local,
            .d = d,
            .inter = inter,
            .unit_gu = unit_gu,
            .unit_down = unit_down,
            .c_shift = c_shift,
        };
    }

    /// Loads a layer's TP=2 native FP8 E4M3fn + UE8M0 or block-32 INT4 (Q4_0) routed experts from the rank cache.
    fn fp8Experts(L: *Loader, p: []const u8, comptime tag: []const u8, is_q4: bool) !Fp8Experts {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const mi_bytes = try L.entry(try std.fmt.bufPrint(&kb, "{s}.ffn.{s}.meta_i32|None", .{ p, tag }));
        if (mi_bytes.len != 16) return error.UnexpectedTensor;
        const expert_lo: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[0..4], .little));
        const e_local: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[4..8], .little));
        const d: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[8..12], .little));
        const inter: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[12..16], .little));
        const gu_data = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.{s}.gu_data", .{ p, tag }), try std.fmt.bufPrint(&kb, "{s}.ffn.{s}.gu_data|None", .{ p, tag }));
        const gu_scales = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.{s}.gu_scales", .{ p, tag }), try std.fmt.bufPrint(&kb, "{s}.ffn.{s}.gu_scales|None", .{ p, tag }));
        const down_data = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.{s}.down_data", .{ p, tag }), try std.fmt.bufPrint(&kb, "{s}.ffn.{s}.down_data|None", .{ p, tag }));
        const down_scales = try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.ffn.{s}.down_scales", .{ p, tag }), try std.fmt.bufPrint(&kb, "{s}.ffn.{s}.down_scales|None", .{ p, tag }));
        return .{
            .gu_data = gu_data,
            .gu_scales = gu_scales,
            .down_data = down_data,
            .down_scales = down_scales,
            .expert_lo = expert_lo,
            .e_local = e_local,
            .d = d,
            .inter = inter,
            .is_q4 = is_q4,
        };
    }

    /// linear(prefix, cols, rows): native FP8 E4M3+UE8M0 when "fp8_data", dense bf16 when "dense", native FITQ when "fitq_meta_i32".
    fn linear(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        if (L.has(try plan.partKey(&kb, prefix, cols, rows, "fp8_data"))) return L.fp8(prefix, cols, rows);
        if (L.has(try plan.partKey(&kb, prefix, cols, rows, "dense"))) return L.dense(prefix, cols, rows);
        if (L.has(try plan.partKey(&kb, prefix, cols, rows, "fitq_meta_i32"))) return L.fitqLinear(prefix, cols, rows);
        return error.MissingEntry;
    }

    /// Whether the source holds `key`.
    fn has(L: *const Loader, key: []const u8) bool {
        return switch (L.src) {
            .cache => |c| c.index.get(key) != null,
            .shards => |sh| if (checkpoint.describe(sh, key)) |_| true else |_| false,
        };
    }

    /// A dense projection's slice (plan.zig Builder.dense: `prefix|cols|rows|dense`, bf16 [N, K]) as it is.
    fn dense(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const key = try plan.partKey(&kb, prefix, cols, rows, "dense");
        const nk: [2]usize = switch (L.src) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.rank != 2 or e.dtype != .bf16) return error.UnexpectedTensor;
                break :blk .{ e.shape[0], e.shape[1] };
            },
            .shards => |sh| blk: {
                const d = try checkpoint.describe(sh, key);
                if (d.rank != 2 or d.dtype != .bf16) return error.UnexpectedTensor;
                break :blk .{ d.shape[0], d.shape[1] };
            },
        };
        const ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.dense", .{prefix}), try L.entry(key));
        return .{ .k = @intCast(nk[1]), .n = @intCast(nk[0]), .dense = ptr };
    }

    /// A native FP8 E4M3fn + UE8M0 (block-32) projection: `prefix|cols|rows|fp8_data` (f8e4m3/u8 [N, K]) and `fp8_scales` (u8 [N, K/32]).
    fn fp8(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb_d: [256]u8 = undefined;
        var kb_s: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const dk = try plan.partKey(&kb_d, prefix, cols, rows, "fp8_data");
        const sk = try plan.partKey(&kb_s, prefix, cols, rows, "fp8_scales");
        const nk: [2]usize = switch (L.src) {
            .cache => |c| blk: {
                const ed = c.index.get(dk) orelse return error.MissingEntry;
                const es = c.index.get(sk) orelse return error.MissingEntry;
                if (ed.rank != 2 or (ed.dtype != .f8e4m3 and ed.dtype != .u8)) return error.UnexpectedTensor;
                if (es.rank != 2 or es.dtype != .u8) return error.UnexpectedTensor;
                if (ed.shape[1] % 32 != 0 or es.shape[0] != ed.shape[0] or es.shape[1] != ed.shape[1] / 32) return error.UnexpectedTensor;
                break :blk .{ ed.shape[0], ed.shape[1] };
            },
            .shards => |sh| blk: {
                const dd = try checkpoint.describe(sh, dk);
                const ds = try checkpoint.describe(sh, sk);
                if (dd.rank != 2 or (dd.dtype != .f8e4m3 and dd.dtype != .u8)) return error.UnexpectedTensor;
                if (ds.rank != 2 or ds.dtype != .u8) return error.UnexpectedTensor;
                if (dd.shape[1] % 32 != 0 or ds.shape[0] != dd.shape[0] or ds.shape[1] != dd.shape[1] / 32) return error.UnexpectedTensor;
                break :blk .{ dd.shape[0], dd.shape[1] };
            },
        };
        const d_bytes = try L.src.size(dk);
        const data_ptr = if (d_bytes >= (64 << 20))
            try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.fp8_data", .{prefix}), dk)
        else
            try L.upload(try std.fmt.bufPrint(&nb, "{s}.fp8_data", .{prefix}), try L.entry(dk));
        const sc_ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.fp8_scales", .{prefix}), try L.entry(sk));
        return .{ .k = @intCast(nk[1]), .n = @intCast(nk[0]), .dense = data_ptr, .fp8_scales = sc_ptr };
    }

    /// A native FITQ projection (`t4` packed or `plain8`): `prefix|cols|rows|fitq_*`.
    fn fitqLinear(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const mi_bytes = try L.entry(try plan.partKey(&kb, prefix, cols, rows, "fitq_meta_i32"));
        if (mi_bytes.len != 20) return error.UnexpectedTensor;
        const kind: FitqLinearKind = switch (std.mem.readInt(i32, mi_bytes[0..4], .little)) {
            0 => .t4,
            1 => .plain8,
            else => return error.UnexpectedTensor,
        };
        const n: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[4..8], .little));
        const k: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[8..12], .little));
        const rot_in: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[12..16], .little));
        const rot_out: u32 = @bitCast(std.mem.readInt(i32, mi_bytes[16..20], .little));
        const mf_bytes = try L.entry(try plan.partKey(&kb, prefix, cols, rows, "fitq_meta_f32"));
        if (mf_bytes.len != 8) return error.UnexpectedTensor;
        const unit: f32 = @bitCast(std.mem.readInt(u32, mf_bytes[0..4], .little));
        const c_shift: f32 = @bitCast(std.mem.readInt(u32, mf_bytes[4..8], .little));
        const st_key = try plan.partKey(&kb, prefix, cols, rows, "fitq_streams");
        const stream_bytes: u64 = @intCast(try L.src.size(st_key));
        const streams = if (stream_bytes >= (64 << 20))
            try L.uploadLargeCache(try std.fmt.bufPrint(&nb, "{s}.fitq_streams", .{prefix}), st_key)
        else
            try L.upload(try std.fmt.bufPrint(&nb, "{s}.fitq_streams", .{prefix}), try L.entry(st_key));
        const s_row = try L.upload(try std.fmt.bufPrint(&nb, "{s}.fitq_s_row", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "fitq_s_row")));
        const sign_in = try L.upload(try std.fmt.bufPrint(&nb, "{s}.fitq_sign_in", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "fitq_sign_in")));
        const out_signs: u64 = if (kind == .t4)
            try L.upload(try std.fmt.bufPrint(&nb, "{s}.fitq_out_signs", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "fitq_out_signs")))
        else
            0;
        return .{
            .k = k,
            .n = n,
            .dense = 0,
            .fitq = .{
                .kind = kind,
                .streams = streams,
                .s_row = s_row,
                .out_signs = out_signs,
                .sign_in = sign_in,
                .rot_in = rot_in,
                .rot_out = rot_out,
                .unit = unit,
                .c_shift = c_shift,
                .stream_bytes = stream_bytes,
            },
        };
    }

    fn block(L: *Loader, c: Config, s: plan.Split, p: []const u8, i: usize, n_experts: usize) !Layer {
        var nb: [256]u8 = undefined;
        const gl = s.groups(c);
        var lay: Layer = .{ .idx = @intCast(i), .ratio = c.ratios[i] };
        for ([_][]const u8{ "fn", "scale", "base" }, 0..) |part, k| {
            lay.hc_attn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_attn_{s}", .{ p, part }), .f32);
            lay.hc_ffn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_ffn_{s}", .{ p, part }), .f32);
        }
        lay.attn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn_norm.weight", .{p}), null);
        lay.ffn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn_norm.weight", .{p}), null);
        lay.wq_a = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_a", .{p}), null, null);
        lay.q_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.q_norm.weight", .{p}), null);
        lay.wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_b", .{p}), s.wqB(c), null);
        lay.wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wkv", .{p}), null, null);
        lay.kv_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.kv_norm.weight", .{p}), null);
        {
            var kb: [256]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.attn_sink", .{p});
            const all = try L.entry(try plan.plainKey(&kb, name, .f32));
            const hs = s.headSpan(c);
            lay.sink = try L.upload(name, all[hs[0] * 4 ..][0 .. hs[1] * 4]);
        }
        const ga = s.woAGroups(c);
        for (0..ga[1]) |g| lay.wo_a[g] = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_a.slice.{d}", .{ p, ga[0] + g }), null, null);
        lay.groups = @intCast(ga[1]);
        {
            const wp = try std.fmt.bufPrint(&nb, "{s}.attn.wo_b", .{p});
            var kb: [256]u8 = undefined;
            lay.wo_b = if (L.has(try plan.partKey(&kb, wp, s.woBCols(c), s.range(gl * c.o_lora), "dense")))
                try L.dense(wp, s.woBCols(c), s.range(gl * c.o_lora))
            else
                try L.linear(wp, s.woBCols(c), s.range(gl * c.o_lora));
            lay.wo_b_edit = if (i < c.layers) try L.edit(i, .wo_b, c.hidden) else null;
            if (lay.wo_b_edit != null and (lay.wo_b.dense != 0 or lay.wo_b.fitq != null)) return error.EditOfDenseProjection;
        }
        if (c.kv_sources.has(i)) {
            lay.comp_wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wkv", .{p}), null, null);
            lay.comp_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.norm.weight", .{p}), null);
            if (c.ratios[i] > 1) lay.comp_wgate = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wgate", .{p}), null, null);
        }
        if (c.index_sources.has(i)) {
            lay.idx_wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wq_b", .{p}), null, null);
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj.weight", .{p});
            var kb: [256]u8 = undefined;
            const f32s = try L.entry(try plan.plainKey(&kb, name, .f32));
            lay.idx_proj = try L.upload(name, f32s);
            // Model.__init__: idx_proj.to(float16), the stored f16 values back (the f32 copy widened them exactly)
            try L.aux.resize(L.gpa, f32s.len / 2);
            for (0..f32s.len / 4) |k| {
                const v: f32 = @bitCast(std.mem.readInt(u32, f32s[4 * k ..][0..4], .little));
                std.mem.writeInt(u16, L.aux.items[2 * k ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
            lay.idx_proj_h = try L.upload(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj_h", .{p}), L.aux.items);
            if (c.kv_sources.has(i)) {
                lay.idx_wk = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wk", .{p}), null, null);
                lay.idx_k_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.k_norm.weight", .{p}), null);
            }
        }
        lay.gate_w = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.weight", .{p}), .f16);
        lay.gate_b = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.bias", .{p}), .f32);
        const xp = s.expertParts(c);
        var kb2: [256]u8 = undefined;
        var sb: [256]u8 = undefined;
        const dense_w2 = L.has(try plan.partKey(&kb2, try std.fmt.bufPrint(&sb, "{s}.ffn.shared_experts.w2", .{p}), xp.dcols, xp.half, "dense"));
        const fp8_w2 = L.has(try plan.partKey(&kb2, try std.fmt.bufPrint(&sb, "{s}.ffn.shared_experts.w2", .{p}), xp.dcols, xp.half, "fp8_data"));
        const has_fitq = L.has(try std.fmt.bufPrint(&kb2, "{s}.ffn.fitq.meta_i32|None", .{p}));
        const has_q4_exp = L.has(try std.fmt.bufPrint(&kb2, "{s}.ffn.q4.meta_i32|None", .{p}));
        const w2_edit = if (i < c.layers) try L.edit(i, .shared_w2, c.hidden) else null;
        if (w2_edit != null and (dense_w2 or fp8_w2)) return error.EditOfDenseProjection;
        lay.n_experts = @intCast(n_experts);
        if (has_fitq) {
            lay.fitq_experts = try L.fitqExperts(p);
        } else if (has_q4_exp) {
            lay.fp8_experts = try L.fp8Experts(p, "q4", true);
        } else {
            return error.MissingEntry;
        }
        {
            var pb: [256]u8 = undefined;
            lay.shared = .{
                .w1 = try L.linear(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w1", .{p}), xp.gu, null),
                .w3 = try L.linear(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w3", .{p}), xp.gu, null),
                .w2 = if (dense_w2)
                    try L.dense(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w2", .{p}), xp.dcols, xp.half)
                else
                    try L.linear(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w2", .{p}), xp.dcols, xp.half),
                .edit = w2_edit,
            };
        }
        if (c.engram_layers.has(i)) {
            lay.engram_wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.engram.wkv", .{p}), s.engramCols(c), s.range(s.engramRows(c)));
            var kb: [256]u8 = undefined;
            const q = try L.gpa.dupe(u8, try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.q_weight", .{p}), .f32)));
            defer L.gpa.free(q);
            const k = try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.k_weight", .{p}), .f32));
            if (q.len != k.len) return error.UnexpectedTensor;
            // q * k on the GPU in f32: one rounding a product, the same on the host
            for (0..q.len / 4) |j| {
                const a: f32 = @bitCast(std.mem.readInt(u32, q[4 * j ..][0..4], .little));
                const b: f32 = @bitCast(std.mem.readInt(u32, k[4 * j ..][0..4], .little));
                std.mem.writeInt(u32, q[4 * j ..][0..4], @bitCast(a * b), .little);
            }
            lay.engram_qk = try L.upload(try std.fmt.bufPrint(&nb, "{s}.engram.qk", .{p}), q);
        }
        return lay;
    }
};

/// Every tensor of rank `s` on device `d`, from `src` (weights.py _load, in its order); `edits`: edit.zig's file.
pub fn load(gpa: std.mem.Allocator, d: *const gpu.Driver, src: Source, c: Config, s: plan.Split, dspark: bool, edits: ?*const edit_mod.File) !Weights {
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var L: Loader = .{ .gpa = gpa, .d = d, .src = src, .w = &w, .edits = edits };
    defer L.deinit();
    w.embed = try L.plain("embed.weight", null);
    w.norm = try L.plain("norm.weight", null);
    const vr = s.headCols(c);
    w.head = try L.linear("head", vr, null);
    w.vocab_lo = vr[0];
    w.vocab_hi = vr[1];
    w.layers = try gpa.alloc(Layer, c.layers);
    var nb: [64]u8 = undefined;
    for (0..c.layers) |i| w.layers[i] = try L.block(c, s, try std.fmt.bufPrint(&nb, "layers.{d}", .{i}), i, c.experts);
    if (dspark and c.dspark_block > 0) {
        const blocks = try gpa.alloc(Layer, c.draft_layers);
        errdefer gpa.free(blocks);
        // DSpark stays TP2 inside the pair on a 2D node (weights.py _load_2d)
        const tp2: plan.Split = .{ .rank = s.rank, .world = s.world };
        for (0..c.draft_layers) |j| blocks[j] = try L.block(c, tp2, try std.fmt.bufPrint(&nb, "mtp.{d}", .{j}), c.layers + j, c.draft_experts);
        var lb: [64]u8 = undefined;
        const last = try std.fmt.bufPrint(&lb, "mtp.{d}", .{c.draft_layers - 1});
        var tb: [128]u8 = undefined;
        w.dspark = .{
            .blocks = blocks,
            .main_proj = try L.linear("mtp.0.main_proj", null, null),
            .main_norm = try L.plain("mtp.0.main_norm.weight", null),
            .norm = try L.plain(try std.fmt.bufPrint(&tb, "{s}.norm.weight", .{last}), null),
            .markov_embed = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.embed.weight", .{last}), null),
            .markov_head = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.head.weight", .{last}), null),
            .conf = try L.plain(try std.fmt.bufPrint(&tb, "{s}.confidence_head.proj.weight", .{last}), null),
        };
    }
    if (L.span_bytes > 0) std.log.info("rank cache: {d:.1} GiB of expert entries read whole in {d:.1} s", .{ @as(f64, @floatFromInt(L.span_bytes)) / (1 << 30), @as(f64, @floatFromInt(L.span_ns)) / 1e9 });
    if (L.overrideCache()) |ov| {
        const total_keys = ov.index.entries.count();
        if (L.override_keys_used != total_keys) {
            std.log.err("weight override: key mismatch (used {d} of {d} entries — wrong rank or incompatible bundle?)", .{ L.override_keys_used, total_keys });
            return error.BadRankCache;
        }
        std.log.info("weight override: applied {d} whole tensors + {d} sparse slices ({d:.2} GiB, {d}/{d} entries)", .{
            L.override_entries,
            L.override_patches,
            @as(f64, @floatFromInt(L.override_bytes)) / (1 << 30),
            L.override_keys_used,
            total_keys,
        });
    }
    return w;
}

test "rank cache span: entries read whole come back byte for byte, the rest one by one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // every boundary off the 4 KiB grid; "after" keeps the aligned end of [first, last] inside the file
    const name = "rank0of1-span.bin";
    try rank_cache.writeFake(a, io, tmp.dir, name, &.{
        .{ .key = "before", .dtype = "uint8", .shape = &.{5000}, .fill = 1 },
        .{ .key = "first", .dtype = "uint8", .shape = &.{3000}, .fill = 2 },
        .{ .key = "middle", .dtype = "uint8", .shape = &.{70001}, .fill = 3 },
        .{ .key = "last", .dtype = "uint8", .shape = &.{4096}, .fill = 4 },
        .{ .key = "after", .dtype = "uint8", .shape = &.{9000}, .fill = 5 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, name);
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, name, .{});
    defer file.close(io);
    var L: Loader = .{ .gpa = std.testing.allocator, .d = undefined, .src = .{ .cache = .{ .file = file, .index = &ix, .io = io } }, .w = undefined };
    defer L.deinit();

    const first = ix.get("first").?;
    const last = ix.get("last").?;
    L.beginSpan(first.offset, last.offset + last.bytes);
    try std.testing.expect(L.span.len > 0);
    for ([_]struct { key: []const u8, len: usize, fill: u8 }{
        .{ .key = "first", .len = 3000, .fill = 2 },
        .{ .key = "middle", .len = 70001, .fill = 3 },
        .{ .key = "last", .len = 4096, .fill = 4 },
    }) |want| {
        const got = L.spanned(want.key).?;
        try std.testing.expectEqual(want.len, got.len);
        for (got) |b| try std.testing.expectEqual(want.fill, b);
    }
    try std.testing.expect(L.spanned("before") == null);
    try std.testing.expect(L.spanned("after") == null);
    const before = try L.entry("before");
    try std.testing.expectEqual(@as(usize, 5000), before.len);
    for (before) |b| try std.testing.expectEqual(@as(u8, 1), b);
    L.endSpan();
    try std.testing.expect(L.spanned("first") == null);

    // reads in pieces smaller than the span: the file's bytes, as a buffered read sees them
    const pieces = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), 12 * dio.alignment);
    defer std.heap.page_allocator.free(pieces);
    try readWhole(L.direct.?, pieces, 0, dio.alignment);
    var buffered: [12 * dio.alignment]u8 = undefined;
    try std.testing.expectEqual(@as(usize, buffered.len), try file.readPositionalAll(io, &buffered, 0));
    try std.testing.expectEqualSlices(u8, &buffered, pieces);

    // a span that runs past the end of the file is given up, and its entries are still read one by one
    const after = ix.get("after").?;
    L.beginSpan(after.offset, after.offset + after.bytes + (1 << 20));
    try std.testing.expectEqual(@as(usize, 0), L.span.len);
    const tail = try L.entry("after");
    try std.testing.expectEqual(@as(usize, 9000), tail.len);
    for (tail) |b| try std.testing.expectEqual(@as(u8, 5), b);
}
