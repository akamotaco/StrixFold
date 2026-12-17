//! The checkpoint's tensors as the split takes them, by the loader's keys (plan.zig): whole, by input rows or by
//! output columns, in the dtypes the Python loader keeps, so each entry's bytes equal the lane's rank cache entry.
//! A dense projection (part "dense": the `.weight` tensor, bf16 [N, K]) is sliced the same way: its input rows are the
//! weight's columns, its output columns the weight's rows.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const DType = @import("rank_cache.zig").DType;
const plan = @import("plan.zig");
const Config = @import("config.zig").Config;

/// One planned entry's layout once read.
pub const Slice = struct {
    dtype: DType,
    rank: u8,
    shape: [st.max_rank]usize,
    bytes: usize,
};

/// Every shard of a checkpoint folder, mapped read-only, with its tensors by name.
pub const Shards = struct {
    gpa: std.mem.Allocator,
    files: []st.File,
    names: std.StringHashMapUnmanaged(u32) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Shards {
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var paths: std.ArrayList([]const u8) = .empty;
        defer {
            for (paths.items) |p| gpa.free(p);
            paths.deinit(gpa);
        }
        var it = d.iterate();
        while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".safetensors")) {
            try paths.append(gpa, try std.fs.path.join(gpa, &.{ dir, e.name }));
        };
        std.mem.sort([]const u8, paths.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        var sh: Shards = .{ .gpa = gpa, .files = try gpa.alloc(st.File, paths.items.len) };
        var n: usize = 0;
        errdefer {
            for (sh.files[0..n]) |*f| f.close(io);
            gpa.free(sh.files);
            sh.names.deinit(gpa);
        }
        for (paths.items) |p| {
            sh.files[n] = try st.File.open(gpa, io, p);
            n += 1;
            var names = sh.files[n - 1].names.iterator();
            while (names.next()) |kv| try sh.names.put(gpa, kv.key_ptr.*, @intCast(n - 1));
        }
        return sh;
    }

    pub fn close(sh: *Shards, io: std.Io) void {
        for (sh.files) |*f| f.close(io);
        sh.gpa.free(sh.files);
        sh.names.deinit(sh.gpa);
        sh.* = undefined;
    }

    pub fn get(sh: *const Shards, name: []const u8) ?st.Tensor {
        const i = sh.names.get(name) orelse return null;
        return sh.files[i].get(name);
    }
};

/// The blocks whose wo_b and shared expert's w2 the shards hold dense (`.weight` in place of `.trellis`; plan.Dense),
/// the target layers' and, with `dspark`, the DSpark stages'.
pub fn denseOf(sh: *const Shards, c: Config, dspark: bool) !plan.Dense {
    var dn: plan.Dense = .{};
    const blocks = c.layers + if (dspark and c.dspark_block > 0) c.draft_layers else 0;
    if (blocks > 64) return error.TooManyBlocks;
    for (0..blocks) |i| {
        var pb: [32]u8 = undefined;
        const p = if (i < c.layers) try std.fmt.bufPrint(&pb, "layers.{d}", .{i}) else try std.fmt.bufPrint(&pb, "mtp.{d}", .{i - c.layers});
        var nb: [96]u8 = undefined;
        const bit = @as(u64, 1) << @intCast(i);
        if (sh.get(try std.fmt.bufPrint(&nb, "{s}.attn.wo_b.weight", .{p})) != null) dn.wo_b |= bit;
        if (sh.get(try std.fmt.bufPrint(&nb, "{s}.ffn.shared_experts.w2.weight", .{p})) != null) dn.shared_w2 |= bit;
    }
    return dn;
}

/// A loader key split into its fields: "name|dtype" (plain) or "prefix|cols|rows|dense" (dense bf16 weight slice).
const Key = struct {
    name: []const u8,
    dtype: ?DType = null,
    dense: bool = false,
    cols: ?[2]usize = null,
    rows: ?[2]usize = null,

    fn parse(key: []const u8) !Key {
        var f: [4][]const u8 = undefined;
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, key, '|');
        while (it.next()) |x| : (n += 1) {
            if (n == 4) return error.BadKey;
            f[n] = x;
        }
        if (n == 2) {
            const d: ?DType = if (std.mem.eql(u8, f[1], "None")) null else if (std.mem.eql(u8, f[1], "torch.float32")) .f32 else if (std.mem.eql(u8, f[1], "torch.float16")) .f16 else return error.BadKey;
            return .{ .name = f[0], .dtype = d };
        }
        if (n != 4 or !std.mem.eql(u8, f[3], "dense")) return error.BadKey;
        return .{ .name = f[0], .dense = true, .cols = try range(f[1]), .rows = try range(f[2]) };
    }

    /// "None" or Python's "(a, b)".
    fn range(text: []const u8) !?[2]usize {
        if (std.mem.eql(u8, text, "None")) return null;
        if (text.len < 5 or text[0] != '(' or text[text.len - 1] != ')') return error.BadKey;
        var it = std.mem.splitSequence(u8, text[1 .. text.len - 1], ", ");
        const a = try std.fmt.parseInt(usize, it.next() orelse return error.BadKey, 10);
        const b = try std.fmt.parseInt(usize, it.next() orelse return error.BadKey, 10);
        if (it.next() != null or b < a) return error.BadKey;
        return .{ a, b };
    }
};

fn dtypeOf(d: st.DType) !DType {
    return switch (d) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        .i16 => .i16,
        .i32 => .i32,
        .i64 => .i64,
        .u8 => .u8,
        else => error.UnsupportedDType,
    };
}

const Source = struct { t: st.Tensor, name: []const u8 };

fn source(sh: *const Shards, k: Key, buf: []u8) !Source {
    const name = if (!k.dense) k.name else try std.fmt.bufPrint(buf, "{s}.weight", .{k.name});
    return .{ .t = sh.get(name) orelse return error.MissingTensor, .name = name };
}

/// The layout `key` reads into.
pub fn describe(sh: *const Shards, key: []const u8) !Slice {
    const k = try Key.parse(key);
    var buf: [256]u8 = undefined;
    const s = try source(sh, k, &buf);
    var out: Slice = .{ .dtype = try dtypeOf(s.t.dtype), .rank = s.t.rank, .shape = s.t.shape, .bytes = 0 };
    if (k.dtype) |d| out.dtype = d;
    if (k.dense) {
        // [N, K]: output columns are the weight's rows, input rows its columns
        if (s.t.rank != 2) return error.UnexpectedTensor;
        if (k.cols) |c| out.shape[0] = c[1] - c[0];
        if (k.rows) |r| out.shape[1] = r[1] - r[0];
    }
    var n: usize = out.dtype.size();
    for (out.shape[0..out.rank]) |d| n *= d;
    out.bytes = n;
    return out;
}

/// Where `key`'s source tensor lies in its shard (a reader that takes the whole tensor in one read, then readFrom).
pub const Span = struct { file: *const st.File, offset: usize, len: usize };

pub fn span(sh: *const Shards, key: []const u8) !Span {
    const k = try Key.parse(key);
    var buf: [256]u8 = undefined;
    const s = try source(sh, k, &buf);
    const f = &sh.files[sh.names.get(s.name).?];
    return .{ .file = f, .offset = @intFromPtr(s.t.bytes.ptr) - @intFromPtr(f.map.memory.ptr), .len = s.t.bytes.len };
}

/// `key`'s bytes into `out` (describe(key).bytes long).
pub fn read(sh: *const Shards, key: []const u8, out: []u8) !void {
    return readFrom(sh, key, null, out);
}

/// read, the source tensor's bytes taken from `bytes` (its span, read by the caller) instead of the mapped shard: a
/// column slice touches every row of its tensor, which through the map is a disk read a row.
pub fn readFrom(sh: *const Shards, key: []const u8, bytes: ?[]const u8, out: []u8) !void {
    const k = try Key.parse(key);
    var buf: [256]u8 = undefined;
    const s = try source(sh, k, &buf);
    var t = s.t;
    if (bytes) |b| {
        if (b.len != t.bytes.len) return error.BadSize;
        t.bytes = b;
    }
    const want = try describe(sh, key);
    if (out.len != want.bytes) return error.BadSize;
    if (!k.dense) {
        const from = try dtypeOf(t.dtype);
        if (k.dtype == null or k.dtype.? == from) return @memcpy(out, t.bytes);
        if (from == .f16 and k.dtype.? == .f32) return widenHalf(t.bytes, out);
        return error.UnsupportedConversion;
    }
    const es = (try dtypeOf(t.dtype)).size();
    // weight [N, K]: rows n of the output columns, each its input rows' span
    const kk = t.dim(1);
    const n0 = if (k.cols) |c| c[0] else 0;
    const k0 = if (k.rows) |r| r[0] else 0;
    const w = want.shape[1] * es;
    if (n0 + want.shape[0] > t.dim(0) or k0 * es + w > kk * es) return error.BadSlice;
    for (0..want.shape[0]) |i| @memcpy(out[i * w ..][0..w], t.bytes[((n0 + i) * kk + k0) * es ..][0..w]);
}

/// f16 -> f32, exact (the loader's .to(torch.float32) of an f16 tensor).
fn widenHalf(src: []const u8, out: []u8) void {
    const n = src.len / 2;
    for (0..n) |i| {
        const h: f16 = @bitCast(std.mem.readInt(u16, src[2 * i ..][0..2], .little));
        std.mem.writeInt(u32, out[4 * i ..][0..4], @bitCast(@as(f32, h)), .little);
    }
}

test "loader keys parse plain and dense slices and reject legacy trellis parts" {
    const p = try Key.parse("layers.3.ffn.shared_experts.w2|None|(1152, 2304)|dense");
    try std.testing.expect(p.dense and p.cols == null and p.rows.?[0] == 1152 and p.rows.?[1] == 2304);
    const q = try Key.parse("layers.0.ffn.gate.bias|torch.float32");
    try std.testing.expect(!q.dense and q.dtype.? == .f32);
    try std.testing.expectError(error.BadKey, Key.parse("a|b|c"));
    try std.testing.expectError(error.BadKey, Key.parse("a|(2, 1)|None|dense"));
    try std.testing.expectError(error.BadKey, Key.parse("layers.0.attn.wq_b|(0, 16384)|None|tr"));
}

test "a dense weight's slices: input rows are its columns, output columns its rows" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // w.weight bf16 [4, 8] (N 4, K 8): value 8 n + k in the low byte of each element
    var body: [4 * 8 * 2]u8 = undefined;
    for (0..32) |i| std.mem.writeInt(u16, body[2 * i ..][0..2], @intCast(i), .little);
    const json = "{\"w.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[0,64]}}";
    var file: std.ArrayList(u8) = .empty;
    defer file.deinit(a);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json.len, .little);
    try file.appendSlice(a, &len);
    try file.appendSlice(a, json);
    try file.appendSlice(a, &body);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = file.items });
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var sh = try Shards.open(a, io, dir);
    defer sh.close(io);
    // input rows 4..8 of every output column: [4, 4], row n = 8 n + 4 .. 8 n + 8
    const d = try describe(&sh, "w|None|(4, 8)|dense");
    try std.testing.expectEqual(DType.bf16, d.dtype);
    try std.testing.expectEqual(@as(usize, 4), d.shape[0]);
    try std.testing.expectEqual(@as(usize, 4), d.shape[1]);
    var rows: [32]u8 = undefined;
    try read(&sh, "w|None|(4, 8)|dense", &rows);
    for (0..4) |n| for (0..4) |j| try std.testing.expectEqual(@as(u16, @intCast(8 * n + 4 + j)), std.mem.readInt(u16, rows[2 * (4 * n + j) ..][0..2], .little));
    // output columns 2..4 of input rows 0..4
    var both: [16]u8 = undefined;
    try read(&sh, "w|(2, 4)|(0, 4)|dense", &both);
    for (0..2) |n| for (0..4) |j| try std.testing.expectEqual(@as(u16, @intCast(8 * (n + 2) + j)), std.mem.readInt(u16, both[2 * (4 * n + j) ..][0..2], .little));
    // the whole weight
    var whole: [64]u8 = undefined;
    try read(&sh, "w|None|None|dense", &whole);
    try std.testing.expectEqualSlices(u8, &body, &whole);
}
