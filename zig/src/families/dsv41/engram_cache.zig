//! Bounded host-RAM acceleration for Engram NVMe reads:
//! 1. Rank-local pinned scale slice (`ScalePin`): for FITQ `int8row` (`row_s == 2`), pins only this rank's
//!    contiguous `[row_lo, row_hi)` scale rows via O_DIRECT sequential reads (0 page-cache bloat), eliminating
//!    50% of all NVMe IOPS even on 100% cold misses.
//! 2. 2-way exact-LRU host-RAM row cache (`LayerCache`): stores exact raw weight (and scale when unpinned) bytes
//!    in a fixed memory budget split evenly across Engram layers; zero heap allocations on the hot path.
//! 3. Generational in-batch deduplication (`BatchPlan`): coalesces repeated row IDs within a single decode round
//!    or 2,048-token prefill chunk before submitting NVMe I/O.
//! All bytes served are bit-for-bit identical to uncached reads from the immutable Engram table files.
const std = @import("std");
const dio = @import("core").direct_io;
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");

const empty_tag: u64 = std.math.maxInt(u64);

fn mix64(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn preadSlice(fd: std.c.fd_t, dst: []u8, file_off: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(file_off + done));
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.EndOfFile;
        done += @intCast(n);
    }
}

/// Sequential O_DIRECT read of `[file_off, file_off + dst.len)` through a 4 MiB aligned bounce buffer so the Linux
/// page cache is not polluted with a duplicate copy. Falls back to `fd_buf` if `fd_direct < 0` or direct read fails.
fn readSpanDirect(gpa: std.mem.Allocator, fd_direct: std.c.fd_t, fd_buf: std.c.fd_t, dst: []u8, file_off: u64) !void {
    if (dst.len == 0) return;
    if (fd_direct < 0) return preadSlice(fd_buf, dst, file_off);
    const blk: usize = dio.alignment;
    const chunk_bytes: usize = 4 << 20;
    const bounce = try gpa.alignedAlloc(u8, .fromByteUnits(blk), chunk_bytes);
    defer gpa.free(bounce);

    var cur_out: usize = 0;
    while (cur_out < dst.len) {
        const pos = file_off + cur_out;
        const aligned_pos = std.mem.alignBackward(u64, pos, blk);
        const lead: usize = @intCast(pos - aligned_pos);
        const rem = dst.len - cur_out;
        const want = @min(rem, chunk_bytes - lead);
        const req = std.mem.alignForward(usize, lead + want, blk);
        var got: usize = 0;
        var fell_back = false;
        while (got < lead + want) {
            const n = std.c.pread(fd_direct, bounce.ptr + got, req - got, @intCast(aligned_pos + got));
            if (n < 0) {
                if (std.c.errno(n) == .INTR) continue;
                fell_back = true;
                break;
            }
            if (n == 0) break;
            got += @intCast(n);
        }
        if (fell_back or got < lead + want) {
            // Fall back cleanly to buffered pread for the remainder (e.g. FS rejecting O_DIRECT on partial tail).
            return preadSlice(fd_buf, dst[cur_out..], file_off + cur_out);
        }
        @memcpy(dst[cur_out..][0..want], bounce[lead..][0..want]);
        cur_out += want;
    }
}

/// Immutable rank-local contiguous scale slice `[row_lo, row_hi)` of one Engram layer.
pub const ScalePin = struct {
    row_lo: u64 = 0,
    row_hi: u64 = 0,
    row_s: usize = 0,
    data: []u8 = &.{},

    pub fn load(gpa: std.mem.Allocator, t: engram_io.Table, row_lo: u64, row_hi: u64) !ScalePin {
        if (row_hi <= row_lo or row_hi > t.rows or t.row_s == 0) return .{};
        const count: usize = @intCast(row_hi - row_lo);
        const total = count * t.row_s;
        const data = try gpa.alloc(u8, total);
        errdefer gpa.free(data);
        try readSpanDirect(gpa, t.fd_sd, t.fd_s, data, t.base_s + row_lo * t.row_s);
        return .{ .row_lo = row_lo, .row_hi = row_hi, .row_s = t.row_s, .data = data };
    }

    pub fn deinit(p: *ScalePin, gpa: std.mem.Allocator) void {
        if (p.data.len > 0) gpa.free(p.data);
        p.* = .{};
    }

    pub inline fn active(p: *const ScalePin) bool {
        return p.data.len > 0;
    }

    pub inline fn get(p: *const ScalePin, row: u64) ?[]const u8 {
        if (row < p.row_lo or row >= p.row_hi) return null;
        const idx: usize = @intCast(row - p.row_lo);
        return p.data[idx * p.row_s ..][0..p.row_s];
    }
};

/// 2-way exact-LRU host-RAM cache for one Engram layer.
pub const LayerCache = struct {
    sets: usize = 0,
    row_w: usize = 0,
    row_s: usize = 0,
    store_s: bool = false,
    tags: []u64 = &.{},
    w_buf: []u8 = &.{},
    s_buf: []u8 = &.{},
    victim: []u8 = &.{},
    mutex: std.Io.Mutex = .init,

    pub fn init(gpa: std.mem.Allocator, budget_bytes: usize, row_w: usize, row_s: usize, store_s: bool) !LayerCache {
        if (budget_bytes == 0 or row_w == 0) return .{};
        // Per set (2 ways): 2 * (8 + row_w + (store_s ? row_s : 0)) + 1 victim byte.
        const per_way = @sizeOf(u64) + row_w + (if (store_s) row_s else 0);
        const per_set = 2 * per_way + 1;
        const sets = budget_bytes / per_set;
        if (sets == 0) return .{};
        const slots = 2 * sets;
        const tags = try gpa.alloc(u64, slots);
        errdefer gpa.free(tags);
        @memset(tags, empty_tag);
        const w_buf = try gpa.alloc(u8, slots * row_w);
        errdefer gpa.free(w_buf);
        const s_buf: []u8 = if (store_s) try gpa.alloc(u8, slots * row_s) else &.{};
        errdefer if (store_s) gpa.free(s_buf);
        const victim = try gpa.alloc(u8, sets);
        errdefer gpa.free(victim);
        @memset(victim, 0);
        return .{
            .sets = sets,
            .row_w = row_w,
            .row_s = row_s,
            .store_s = store_s,
            .tags = tags,
            .w_buf = w_buf,
            .s_buf = s_buf,
            .victim = victim,
        };
    }

    pub fn deinit(c: *LayerCache, gpa: std.mem.Allocator) void {
        if (c.sets > 0) {
            gpa.free(c.tags);
            gpa.free(c.w_buf);
            if (c.store_s) gpa.free(c.s_buf);
            gpa.free(c.victim);
        }
        c.* = .{};
    }

    pub fn bytesUsed(c: *const LayerCache) usize {
        if (c.sets == 0) return 0;
        return c.tags.len * @sizeOf(u64) + c.w_buf.len + c.s_buf.len + c.victim.len;
    }

    inline fn setOf(c: *const LayerCache, row: u64) usize {
        return @intCast((@as(u128, mix64(row)) * c.sets) >> 64);
    }

    /// Look up `row` (caller holds `c.mutex`). Copies weight (and scale if `c.store_s`) on hit.
    inline fn lookupLocked(c: *LayerCache, row: u64, dst_w: []u8, dst_s: ?[]u8) bool {
        const s = c.setOf(row);
        const base = s * 2;
        if (c.tags[base] == row) {
            c.victim[s] = 1;
            @memcpy(dst_w, c.w_buf[base * c.row_w ..][0..c.row_w]);
            if (c.store_s) if (dst_s) |ds| @memcpy(ds, c.s_buf[base * c.row_s ..][0..c.row_s]);
            return true;
        }
        if (c.tags[base + 1] == row) {
            c.victim[s] = 0;
            @memcpy(dst_w, c.w_buf[(base + 1) * c.row_w ..][0..c.row_w]);
            if (c.store_s) if (dst_s) |ds| @memcpy(ds, c.s_buf[(base + 1) * c.row_s ..][0..c.row_s]);
            return true;
        }
        return false;
    }

    /// Insert `row` (caller holds `c.mutex`). Exact 2-way LRU replacement.
    inline fn insertLocked(c: *LayerCache, row: u64, src_w: []const u8, src_s: ?[]const u8) void {
        const s = c.setOf(row);
        const base = s * 2;
        const way: usize = if (c.tags[base] == row)
            0
        else if (c.tags[base + 1] == row)
            1
        else if (c.tags[base] == empty_tag)
            0
        else if (c.tags[base + 1] == empty_tag)
            1
        else
            c.victim[s];
        const slot = base + way;
        c.tags[slot] = row;
        @memcpy(c.w_buf[slot * c.row_w ..][0..c.row_w], src_w);
        if (c.store_s) if (src_s) |ss| @memcpy(c.s_buf[slot * c.row_s ..][0..c.row_s], ss);
        c.victim[s] = @intCast(1 - way);
    }
};

pub const Dup = struct {
    dst_i: u32,
    miss_idx: u32,
};

/// Pre-allocated per-caller scratch for cache lookup, generational in-batch deduplication, and miss gather/scatter.
pub const BatchPlan = struct {
    cap: usize = 0,
    row_w: usize = 0,
    row_s: usize = 0,
    // Generational open-addressed hash table (size = power of 2 >= 2 * cap).
    ht_mask: usize = 0,
    ht_gen: u32 = 0,
    ht_stamps: []u32 = &.{},
    ht_keys: []u64 = &.{},
    ht_vals: []u32 = &.{},
    // Unique misses to read from NVMe.
    miss_ids: []i64 = &.{},
    miss_dst: []u32 = &.{},
    miss_w: []u8 = &.{},
    miss_s: []u8 = &.{},
    n_miss: usize = 0,
    // Duplicate misses resolved by copying from `miss_w[miss_idx]`.
    dups: []Dup = &.{},
    n_dups: usize = 0,
    need_scales: bool = true,

    pub fn init(gpa: std.mem.Allocator, cap: usize, row_w: usize, row_s: usize) !BatchPlan {
        if (cap == 0) return .{};
        var ht_sz: usize = 64;
        while (ht_sz < cap * 2) ht_sz <<= 1;
        const stamps = try gpa.alloc(u32, ht_sz);
        errdefer gpa.free(stamps);
        @memset(stamps, 0);
        const keys = try gpa.alloc(u64, ht_sz);
        errdefer gpa.free(keys);
        const vals = try gpa.alloc(u32, ht_sz);
        errdefer gpa.free(vals);
        const miss_ids = try gpa.alloc(i64, cap);
        errdefer gpa.free(miss_ids);
        const miss_dst = try gpa.alloc(u32, cap);
        errdefer gpa.free(miss_dst);
        const miss_w = try gpa.alloc(u8, cap * row_w);
        errdefer gpa.free(miss_w);
        const miss_s = try gpa.alloc(u8, cap * row_s);
        errdefer gpa.free(miss_s);
        const dups = try gpa.alloc(Dup, cap);
        errdefer gpa.free(dups);
        return .{
            .cap = cap,
            .row_w = row_w,
            .row_s = row_s,
            .ht_mask = ht_sz - 1,
            .ht_stamps = stamps,
            .ht_keys = keys,
            .ht_vals = vals,
            .miss_ids = miss_ids,
            .miss_dst = miss_dst,
            .miss_w = miss_w,
            .miss_s = miss_s,
            .dups = dups,
        };
    }

    pub fn deinit(p: *BatchPlan, gpa: std.mem.Allocator) void {
        if (p.cap > 0) {
            gpa.free(p.ht_stamps);
            gpa.free(p.ht_keys);
            gpa.free(p.ht_vals);
            gpa.free(p.miss_ids);
            gpa.free(p.miss_dst);
            gpa.free(p.miss_w);
            gpa.free(p.miss_s);
            gpa.free(p.dups);
        }
        p.* = .{};
    }

    fn reset(p: *BatchPlan) void {
        p.n_miss = 0;
        p.n_dups = 0;
        p.ht_gen +%= 1;
        if (p.ht_gen == 0) {
            @memset(p.ht_stamps, 0);
            p.ht_gen = 1;
        }
    }

    /// Look up or insert `row` -> `new_val` in the generational dedup table. Returns existing index on duplicate.
    inline fn dedupPut(p: *BatchPlan, row: u64, new_val: u32) ?u32 {
        var idx: usize = @intCast(mix64(row) & p.ht_mask);
        const gen = p.ht_gen;
        while (true) {
            if (p.ht_stamps[idx] != gen) {
                p.ht_stamps[idx] = gen;
                p.ht_keys[idx] = row;
                p.ht_vals[idx] = new_val;
                return null;
            }
            if (p.ht_keys[idx] == row) return p.ht_vals[idx];
            idx = (idx + 1) & p.ht_mask;
        }
    }

    pub fn missIds(p: *const BatchPlan) []const i64 {
        return p.miss_ids[0..p.n_miss];
    }

    pub fn missW(p: *BatchPlan) []u8 {
        return p.miss_w[0 .. p.n_miss * p.row_w];
    }

    pub fn missS(p: *BatchPlan) ?[]u8 {
        return if (p.need_scales) p.miss_s[0 .. p.n_miss * p.row_s] else null;
    }

    pub fn missSAlways(p: *BatchPlan) []u8 {
        return p.miss_s[0 .. p.n_miss * p.row_s];
    }
};

pub const Options = struct {
    row_cache_bytes: usize = 0,
    pin_scales: bool = false,
};

pub const Stats = struct {
    lookups: u64 = 0,
    cache_hits: u64 = 0,
    dedup_hits: u64 = 0,
    disk_rows: u64 = 0,
    pin_scale_hits: u64 = 0,
};

/// Multi-layer Engram acceleration state (pins, caches, reusable plans, and counters).
pub const EngramCache = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    n_layers: usize = 0,
    pins: [engram.max_layers]ScalePin = .{ .{}, .{} },
    caches: [engram.max_layers]LayerCache = .{ .{}, .{} },
    decode_plans: [engram.max_layers]BatchPlan = .{ .{}, .{} },
    prefill_plan: BatchPlan = .{},
    // Atomic counters (prefill ahead thread and decode thread may update concurrently).
    lookups: std.atomic.Value(u64) = .init(0),
    cache_hits: std.atomic.Value(u64) = .init(0),
    dedup_hits: std.atomic.Value(u64) = .init(0),
    disk_rows: std.atomic.Value(u64) = .init(0),
    pin_scale_hits: std.atomic.Value(u64) = .init(0),

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        engram_layers: []const u16,
        tables: *const engram_io.Tables,
        hasher: *const engram.Hasher,
        lo: usize,
        hi: usize,
        decode_cap: usize,
        prefill_cap: usize,
        opt: Options,
    ) !*EngramCache {
        const ec = try gpa.create(EngramCache);
        errdefer gpa.destroy(ec);
        ec.* = .{ .gpa = gpa, .io = io, .n_layers = @min(engram.max_layers, engram_layers.len) };
        errdefer ec.deinit();

        const cols = hasher.cols();
        var max_rw: usize = 0;
        var max_rs: usize = 0;
        const per_layer_cache = if (ec.n_layers > 0) opt.row_cache_bytes / ec.n_layers else 0;

        for (0..ec.n_layers) |j| {
            const li = engram_layers[j];
            const t = tables.layers.get(li) orelse return error.MissingEngramTable;
            max_rw = @max(max_rw, t.row_w);
            max_rs = @max(max_rs, t.row_s);

            if (opt.pin_scales and t.format == .int8row and t.row_s <= 4 and lo < hi and hi <= cols) {
                const row_lo: u64 = @intCast(hasher.offsets[j][lo]);
                const row_hi: u64 = if (hi < cols) @intCast(hasher.offsets[j][hi]) else t.rows;
                ec.pins[j] = try ScalePin.load(gpa, t, row_lo, row_hi);
            }
            const store_s = !ec.pins[j].active();
            if (per_layer_cache > 0) {
                ec.caches[j] = try LayerCache.init(gpa, per_layer_cache, t.row_w, t.row_s, store_s);
            }
        }
        if (max_rw > 0 and max_rs > 0) {
            for (0..ec.n_layers) |j| {
                ec.decode_plans[j] = try BatchPlan.init(gpa, decode_cap, max_rw, max_rs);
            }
            ec.prefill_plan = try BatchPlan.init(gpa, prefill_cap, max_rw, max_rs);
        }
        return ec;
    }

    pub fn deinit(ec: *EngramCache) void {
        for (0..engram.max_layers) |j| {
            ec.pins[j].deinit(ec.gpa);
            ec.caches[j].deinit(ec.gpa);
            ec.decode_plans[j].deinit(ec.gpa);
        }
        ec.prefill_plan.deinit(ec.gpa);
        ec.gpa.destroy(ec);
    }

    pub fn totalPinBytes(ec: *const EngramCache) usize {
        var b: usize = 0;
        for (0..ec.n_layers) |j| b += ec.pins[j].data.len;
        return b;
    }

    pub fn totalCacheBytes(ec: *const EngramCache) usize {
        var b: usize = 0;
        for (0..ec.n_layers) |j| b += ec.caches[j].bytesUsed();
        return b;
    }

    pub fn totalCacheSlots(ec: *const EngramCache) usize {
        var n: usize = 0;
        for (0..ec.n_layers) |j| n += ec.caches[j].sets * 2;
        return n;
    }

    pub fn stats(ec: *const EngramCache) Stats {
        return .{
            .lookups = ec.lookups.load(.monotonic),
            .cache_hits = ec.cache_hits.load(.monotonic),
            .dedup_hits = ec.dedup_hits.load(.monotonic),
            .disk_rows = ec.disk_rows.load(.monotonic),
            .pin_scale_hits = ec.pin_scale_hits.load(.monotonic),
        };
    }

    /// Resolve cache hits, pinned scales, and in-batch duplicates for `ids` into `out_w`/`out_s`.
    /// Populates `plan` with only the unique misses requiring NVMe I/O.
    pub fn prepare(ec: *EngramCache, j: usize, t: engram_io.Table, ids: []const i64, out_w: []u8, out_s: []u8, plan: *BatchPlan) !void {
        if (j >= ec.n_layers) return error.NotAnEngramLayer;
        if (ids.len > plan.cap) return error.TooManyRows;
        if (out_w.len < ids.len * t.row_w or out_s.len < ids.len * t.row_s) return error.BadSize;
        for (ids) |x| if (x < 0 or @as(u64, @intCast(x)) >= t.rows) return error.RowOutOfRange;

        plan.reset();
        plan.row_w = t.row_w;
        plan.row_s = t.row_s;
        const pin = &ec.pins[j];
        const has_pin = pin.active();
        const lc = &ec.caches[j];
        const has_cache = lc.sets > 0;
        var all_scales_pinned = has_pin;

        var c_hits: u64 = 0;
        var d_hits: u64 = 0;
        var p_hits: u64 = 0;

        if (has_cache) lc.mutex.lockUncancelable(ec.io);
        defer if (has_cache) lc.mutex.unlock(ec.io);

        for (ids, 0..) |raw_id, i| {
            const row: u64 = @intCast(raw_id);
            const dw = out_w[i * t.row_w ..][0..t.row_w];
            const ds = out_s[i * t.row_s ..][0..t.row_s];

            var got_pin_scale = false;
            if (has_pin) {
                if (pin.get(row)) |ps| {
                    @memcpy(ds, ps);
                    got_pin_scale = true;
                    p_hits += 1;
                } else {
                    all_scales_pinned = false;
                }
            }

            if (has_cache) {
                if (lc.lookupLocked(row, dw, if (got_pin_scale) null else ds)) {
                    c_hits += 1;
                    continue;
                }
            }

            const next_u: u32 = @intCast(plan.n_miss);
            if (plan.dedupPut(row, next_u)) |first_u| {
                plan.dups[plan.n_dups] = .{ .dst_i = @intCast(i), .miss_idx = first_u };
                plan.n_dups += 1;
                d_hits += 1;
            } else {
                plan.miss_ids[plan.n_miss] = raw_id;
                plan.miss_dst[plan.n_miss] = @intCast(i);
                plan.n_miss += 1;
            }
        }
        plan.need_scales = !all_scales_pinned;

        _ = ec.lookups.fetchAdd(ids.len, .monotonic);
        if (c_hits > 0) _ = ec.cache_hits.fetchAdd(c_hits, .monotonic);
        if (d_hits > 0) _ = ec.dedup_hits.fetchAdd(d_hits, .monotonic);
        if (plan.n_miss > 0) _ = ec.disk_rows.fetchAdd(plan.n_miss, .monotonic);
        if (p_hits > 0) _ = ec.pin_scale_hits.fetchAdd(p_hits, .monotonic);
    }

    /// Scatter completed miss reads from `plan` into `out_w`/`out_s` (including duplicates) and populate cache.
    pub fn finish(ec: *EngramCache, j: usize, t: engram_io.Table, out_w: []u8, out_s: []u8, plan: *const BatchPlan) void {
        if (plan.n_miss == 0) return;
        const rw = t.row_w;
        const rs = t.row_s;
        const copy_s = plan.need_scales;

        for (0..plan.n_miss) |u| {
            const dst_i: usize = plan.miss_dst[u];
            @memcpy(out_w[dst_i * rw ..][0..rw], plan.miss_w[u * rw ..][0..rw]);
            if (copy_s) @memcpy(out_s[dst_i * rs ..][0..rs], plan.miss_s[u * rs ..][0..rs]);
        }
        for (plan.dups[0..plan.n_dups]) |d| {
            const dst_i: usize = d.dst_i;
            const u: usize = d.miss_idx;
            @memcpy(out_w[dst_i * rw ..][0..rw], plan.miss_w[u * rw ..][0..rw]);
            if (copy_s) @memcpy(out_s[dst_i * rs ..][0..rs], plan.miss_s[u * rs ..][0..rs]);
        }

        const lc = &ec.caches[j];
        if (lc.sets > 0) {
            lc.mutex.lockUncancelable(ec.io);
            defer lc.mutex.unlock(ec.io);
            for (0..plan.n_miss) |u| {
                const row: u64 = @intCast(plan.miss_ids[u]);
                const sw = plan.miss_w[u * rw ..][0..rw];
                const ss: ?[]const u8 = if (lc.store_s) plan.miss_s[u * rs ..][0..rs] else null;
                lc.insertLocked(row, sw, ss);
            }
        }
    }
};

test "ScalePin O_DIRECT + RowCache + dedup are bit-identical to pool.gather (unaligned offsets & EOF)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // Build an int8row toy table with unaligned base_s (1280) and unaligned EOF (not multiple of 4096).
    const n_rows: usize = 3000;
    const row_w: usize = 256;
    const row_s: usize = 2;
    const base_s: usize = 1280;
    const base_w: usize = base_s + n_rows * row_s + 333; // also unaligned
    const total_len = base_w + n_rows * row_w + 17; // unaligned EOF
    const blob = try a.alloc(u8, total_len);
    defer a.free(blob);
    for (blob, 0..) |*b, i| b.* = @intCast((i * 131 + 17) & 0xff);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.fitq", .data = blob });

    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    const fitq_path = try std.fs.path.join(a, &.{ dir, "model.fitq" });
    defer a.free(fitq_path);

    var json_buf: [512]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf, "{{\"format\":\"int8row\",\"layers\":{{\"1\":{{\"path_w\":\"{s}\",\"base_w\":{d},\"row_w\":{d},\"path_s\":\"{s}\",\"base_s\":{d},\"row_s\":{d},\"rows\":{d}}}}}}}", .{ fitq_path, base_w, row_w, fitq_path, base_s, row_s, n_rows });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram_fitq.json", .data = json });

    var tables = try engram_io.Tables.open(a, io, dir);
    defer tables.close();
    const tab = tables.layers.get(1).?;
    const pool = try engram_io.Pool.init(a, io, 2);
    defer pool.deinit(a);

    // Construct a minimal Hasher covering [0, n_rows) split across 2 ranks.
    var hasher: engram.Hasher = .{
        .layers = 1,
        .ngram = 2,
        .heads = 2,
        .mult = @splat(@splat(1)),
        .map = &.{0},
        .pad = 0,
    };
    hasher.primes[0][0] = 1500;
    hasher.primes[0][1] = 1500;
    hasher.offsets[0][0] = 0;
    hasher.offsets[0][1] = 1500;

    // Rank 1 covers [1500, 3000): test both pinned-scales + small cache (forces evictions) and unpinned + cache.
    const layers = [_]u16{1};
    for ([_]bool{ true, false }) |pin_scales| {
        const ec = try EngramCache.init(a, io, &layers, &tables, &hasher, 1, 2, 128, 128, .{
            .row_cache_bytes = 64 * 1024, // ~240 slots -> forces evictions across 1500 rows
            .pin_scales = pin_scales,
        });
        defer ec.deinit();
        if (pin_scales) try std.testing.expectEqual(@as(usize, 1500 * row_s), ec.totalPinBytes());

        var prng = std.Random.DefaultPrng.init(42);
        for (0..8) |iter| {
            var ids: [64]i64 = undefined;
            for (&ids, 0..) |*id, k| {
                // Skewed mix: half hot [1500..1520), half random across [1500..3000) -> tests hits, dedups, misses, evictions.
                id.* = if (k % 2 == 0)
                    @intCast(1500 + (k + iter * 3) % 20)
                else
                    prng.random().intRangeLessThan(i64, 1500, n_rows);
            }
            var want_w: [64 * row_w]u8 = undefined;
            var want_s: [64 * row_s]u8 = undefined;
            try pool.gather(tab, &ids, &want_w, &want_s);

            var got_w: [64 * row_w]u8 = @splat(0);
            var got_s: [64 * row_s]u8 = @splat(0);
            const plan = &ec.decode_plans[0];
            try ec.prepare(0, tab, &ids, &got_w, &got_s, plan);
            if (plan.n_miss > 0) {
                try pool.gather(tab, plan.missIds(), plan.missW(), plan.missSAlways());
            }
            ec.finish(0, tab, &got_w, &got_s, plan);
            try std.testing.expectEqualSlices(u8, &want_w, &got_w);
            try std.testing.expectEqualSlices(u8, &want_s, &got_s);
        }
        const st = ec.stats();
        try std.testing.expect(st.cache_hits > 0);
        try std.testing.expect(st.dedup_hits > 0);
        try std.testing.expect(st.disk_rows < st.lookups);
    }
}
