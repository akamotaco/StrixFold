//! The TP split (DESIGN.md section 2) as the tensors a rank loads, in the Python loader's order and with its keys
//! (weights.py _load / load_block), so the Zig loader reads the lane's rank cache entry by entry.
//!
//! Heads 32 a rank (wq_b columns, wo_a groups, wo_b input rows, sinks), experts' intermediate 1152 a rank (gate and up
//! by output column, down by input row), the head's vocabulary halves, Engram wkv by hash column; the rest replicated.
//! On four nodes the exact 2D split (DESIGN-TP4.md 4.2, weights.py load_block_2d): a node is TP2 rank r inside pair p
//! and keeps pair p's whole 128-column blocks of each of its rank's split outputs; DSpark stays TP2 inside the pair.
const std = @import("std");
const Config = @import("config.zig").Config;
const DType = @import("rank_cache.zig").DType;

/// What a split means for one rank.
pub const Split = struct {
    rank: u32,
    world: u32,
    /// The 2D split's pair (node g = 2 p + r, `world` 2 inside the pair); null: plain TP over `world`.
    pair: ?u32 = null,
    /// TF_DS_2D_DOWN: pair 0's blocks of the experts' down outputs (hidden / 128 of them; 20 is even).
    down0: usize = 20,

    pub fn heads(s: Split, c: Config) usize {
        return c.heads / s.world;
    }
    pub fn groups(s: Split, c: Config) usize {
        return c.o_groups / s.world;
    }
    pub fn inter(s: Split, c: Config) usize {
        return c.expert_width / s.world;
    }
    pub fn vocab(s: Split, c: Config) usize {
        return c.vocab / s.world;
    }
    /// Engram wkv input rows a rank: its hash columns ((n-gram orders - 1) x heads over world) times the head width.
    pub fn engramRows(s: Split, c: Config) usize {
        return (c.engram_ngram - 1) * c.engram_heads / s.world * c.engram_head_dim;
    }
    pub fn range(s: Split, per: usize) [2]usize {
        return .{ s.rank * per, (s.rank + 1) * per };
    }
    /// The pair's part of `r` in whole 128-column blocks: the first `first` (default the larger half) are pair 0's.
    pub fn cut(s: Split, r: [2]usize, first: ?usize) [2]usize {
        const n = (r[1] - r[0]) / 128;
        const mid = r[0] + (first orelse (n + 1) / 2) * 128;
        return if (s.pair.? == 0) .{ r[0], mid } else .{ mid, r[1] };
    }
    /// The pair's part of `r` on a 2D split, else `r` (the plain TP slice).
    pub fn part(s: Split, r: [2]usize, first: ?usize) [2]usize {
        return if (s.pair != null) s.cut(r, first) else r;
    }

    // -- each split tensor's ranges here (the loader's and the key list's) ------------------------------------------

    /// wq_b's output columns: the rank's heads (a 2D node: its pair's half of them).
    pub fn wqB(s: Split, c: Config) [2]usize {
        return s.part(s.range(s.heads(c) * c.head_dim), null);
    }
    /// The heads here, (first, count): wq_b's columns in heads (the sinks' slice, the attention's heads).
    pub fn headSpan(s: Split, c: Config) [2]usize {
        const q = s.wqB(c);
        return .{ q[0] / c.head_dim, (q[1] - q[0]) / c.head_dim };
    }
    /// wo_a's groups here, (first, count) (split2d.py wo_a_groups: a 2D node holds its pair's half of the rank's).
    pub fn woAGroups(s: Split, c: Config) [2]usize {
        const gl = s.groups(c);
        return if (s.pair) |p| .{ s.rank * gl + p * (gl / 2), gl / 2 } else .{ s.rank * gl, gl };
    }
    /// wo_b's output columns (null: all of them; its input rows are the rank's groups either way).
    pub fn woBCols(s: Split, c: Config) ?[2]usize {
        return if (s.pair != null) s.cut(.{ 0, c.hidden }, null) else null;
    }
    /// The experts' parts: the rank's intermediate half, gate / up's columns of it here (TF_DS_2D_GU=first: whole
    /// 128-blocks, pair 0 the larger part), down's output columns (null: all; TF_DS_2D_DOWN = down0 blocks for pair 0).
    pub fn expertParts(s: Split, c: Config) ExpertParts {
        const half = s.range(s.inter(c));
        return .{ .half = half, .gu = s.part(half, null), .dcols = if (s.pair != null) s.cut(.{ 0, c.hidden }, s.down0) else null };
    }
    /// Engram wkv's output columns (null: all; its input rows are the rank's hash columns either way).
    pub fn engramCols(s: Split, c: Config) ?[2]usize {
        return if (s.pair != null) s.cut(.{ 0, (c.hc + 1) * c.hidden }, null) else null;
    }
    /// The head's vocabulary columns here.
    pub fn headCols(s: Split, c: Config) [2]usize {
        return s.part(s.range(s.vocab(c)), null);
    }
    /// The same split at pair `p` (a 2D node's partner in its column pair: the same TP2 rank, the other pair).
    pub fn atPair(s: Split, p: u32) Split {
        var o = s;
        o.pair = p;
        return o;
    }
};

pub const ExpertParts = struct { half: [2]usize, gu: [2]usize, dcols: ?[2]usize };

/// The blocks whose attn.wo_b and ffn.shared_experts.w2 are stored dense (a `.weight` tensor, bf16 [N, K]):
/// bit i for block i (a DSpark stage j is block layers + j).
pub const Dense = struct {
    wo_b: u64 = 0,
    shared_w2: u64 = 0,

    pub fn has(set: u64, i: usize) bool {
        return i < 64 and (set >> @intCast(i)) & 1 != 0;
    }
};

/// plain(name, dtype)'s key: f"{name}|{dtype}", the dtype as torch prints it.
pub fn plainKey(buf: []u8, tensor: []const u8, dtype: ?DType) ![]const u8 {
    const t = if (dtype) |d| switch (d) {
        .f32 => "torch.float32",
        .f16 => "torch.float16",
        else => return error.UnsupportedDType,
    } else "None";
    return std.fmt.bufPrint(buf, "{s}|{s}", .{ tensor, t });
}

/// Partitioned tensor key for one part (e.g. "dense", "fitq_q", "fitq_s", "fitq_sign"); a range prints as Python's tuple.
pub fn partKey(buf: []u8, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize, part: []const u8) ![]const u8 {
    var cb: [48]u8 = undefined;
    var rb: [48]u8 = undefined;
    const cs = if (cols) |c| try std.fmt.bufPrint(&cb, "({d}, {d})", .{ c[0], c[1] }) else "None";
    const rs = if (rows) |r| try std.fmt.bufPrint(&rb, "({d}, {d})", .{ r[0], r[1] }) else "None";
    return std.fmt.bufPrint(buf, "{s}|{s}|{s}|{s}", .{ prefix, cs, rs, part });
}

test "each split tensor's ranges: TP2's slices, a 2D node's pair parts of them" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: @import("config.zig").Why = .{};
    const c = try @import("config.zig").parse(arena.allocator(), @import("config.zig").test_config, &why);
    const eq = std.testing.expectEqual;
    // TP2 rank 1: the plain slices
    const t: Split = .{ .rank = 1, .world = 2 };
    try eq([2]usize{ 16384, 32768 }, t.wqB(c));
    try eq([2]usize{ 32, 32 }, t.headSpan(c));
    try eq([2]usize{ 4, 4 }, t.woAGroups(c));
    try eq(@as(?[2]usize, null), t.woBCols(c));
    try eq(ExpertParts{ .half = .{ 1152, 2304 }, .gu = .{ 1152, 2304 }, .dcols = null }, t.expertParts(c));
    try eq(@as(?[2]usize, null), t.engramCols(c));
    try eq([2]usize{ 64640, 129280 }, t.headCols(c));
    // node 3 = rank 1 of pair 1: the second part of each, pair 0 the larger one of an odd block count
    const n3: Split = .{ .rank = 1, .world = 2, .pair = 1 };
    try eq([2]usize{ 24576, 32768 }, n3.wqB(c));
    try eq([2]usize{ 48, 16 }, n3.headSpan(c));
    try eq([2]usize{ 6, 2 }, n3.woAGroups(c));
    try eq(@as(?[2]usize, .{ 2560, 5120 }), n3.woBCols(c));
    try eq(ExpertParts{ .half = .{ 1152, 2304 }, .gu = .{ 1792, 2304 }, .dcols = .{ 2560, 5120 } }, n3.expertParts(c));
    try eq(@as(?[2]usize, .{ 12800, 25600 }), n3.engramCols(c));
    try eq([2]usize{ 97024, 129280 }, n3.headCols(c));
    // its column partner, node 1
    try eq(ExpertParts{ .half = .{ 1152, 2304 }, .gu = .{ 1152, 1792 }, .dcols = .{ 0, 2560 } }, n3.atPair(0).expertParts(c));
    try eq([2]usize{ 4, 2 }, n3.atPair(0).woAGroups(c));
    const dn: Dense = .{ .wo_b = 1 << 3, .shared_w2 = 1 << 3 };
    try std.testing.expect(Dense.has(dn.wo_b, 3) and !Dense.has(dn.wo_b, 4) and !Dense.has(dn.wo_b, 70));
}
