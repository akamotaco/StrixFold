//! Linux /proc/meminfo parser shared by host-memory admission (native/cuda_memory.zig) and
//! dsv41 memory-headroom telemetry (families/dsv41/model.zig).
//! Linux 7.0 KHO (CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT=y) reserves MIGRATE_CMA pages counted
//! inside MemAvailable (and CmaFree) that unmovable amdgpu/TTM and kernel allocations cannot
//! use, so callers use `nonCma()` (`available -| cma_free`).
const std = @import("std");

/// Parsed /proc/meminfo counts in bytes.
pub const MemInfo = struct {
    total: u64,
    available: u64,
    cma_free: u64 = 0,

    /// Non-CMA available host RAM in bytes (`MemAvailable -| CmaFree`).
    pub fn nonCma(self: MemInfo) u64 {
        return self.available -| self.cma_free;
    }
};

/// Strictly parse `MemTotal`, `MemAvailable`, and optional `CmaFree` (all in `kB`) from
/// `/proc/meminfo` text. Returns `null` on missing required fields, duplicate keys, bad units,
/// overflow, `MemTotal == 0`, or `MemAvailable > MemTotal`.
pub fn parse(text: []const u8) ?MemInfo {
    var total: ?u64 = null;
    var available: ?u64 = null;
    var cma_free: ?u64 = null;
    var rows = std.mem.tokenizeScalar(u8, text, '\n');
    while (rows.next()) |row| {
        var words = std.mem.tokenizeAny(u8, row, ": \t");
        const key = words.next() orelse continue;
        const is_total = std.mem.eql(u8, key, "MemTotal");
        const is_avail = !is_total and std.mem.eql(u8, key, "MemAvailable");
        const is_cma = !is_total and !is_avail and std.mem.eql(u8, key, "CmaFree");
        if (!is_total and !is_avail and !is_cma) continue;
        const kib = std.fmt.parseInt(u64, words.next() orelse return null, 10) catch return null;
        if (!std.mem.eql(u8, words.next() orelse return null, "kB") or words.next() != null) return null;
        const bytes = std.math.mul(u64, kib, 1024) catch return null;
        if (is_total) {
            if (total != null) return null;
            total = bytes;
        } else if (is_avail) {
            if (available != null) return null;
            available = bytes;
        } else {
            if (cma_free != null) return null;
            cma_free = bytes;
        }
    }
    const t = total orelse return null;
    const a = available orelse return null;
    if (t == 0 or a > t) return null;
    return .{ .total = t, .available = a, .cma_free = cma_free orelse 0 };
}

/// Read and parse `/proc/meminfo` on Linux (returns `null` on non-Linux or read/parse error).
pub fn read(io: std.Io) ?MemInfo {
    if (comptime @import("builtin").os.tag != .linux) return null;
    var file = std.Io.Dir.cwd().openFile(io, "/proc/meminfo", .{}) catch return null;
    defer file.close(io);
    var rbuf: [4096]u8 = undefined;
    var r = file.readerStreaming(io, &rbuf);
    var text: [8192]u8 = undefined;
    const n = r.interface.readSliceShort(&text) catch return null;
    return parse(text[0..n]);
}

test "parse extracts total, available, cma_free, and nonCma" {
    const hm = parse("MemTotal: 128650908 kB\nMemAvailable: 13283328 kB\nCmaTotal: 0 kB\nCmaFree: 13152280 kB\n").?;
    try std.testing.expectEqual(@as(u64, 128650908 * 1024), hm.total);
    try std.testing.expectEqual(@as(u64, 13283328 * 1024), hm.available);
    try std.testing.expectEqual(@as(u64, 13152280 * 1024), hm.cma_free);
    try std.testing.expectEqual(@as(u64, (13283328 - 13152280) * 1024), hm.nonCma());

    const no_cma = parse("MemTotal: 131072 kB\nMemAvailable: 65536 kB\n").?;
    try std.testing.expectEqual(@as(u64, 0), no_cma.cma_free);
    try std.testing.expectEqual(@as(u64, 65536 * 1024), no_cma.nonCma());

    const sat = parse("MemTotal: 131072 kB\nMemAvailable: 8192 kB\nCmaFree: 16384 kB\n").?;
    try std.testing.expectEqual(@as(u64, 0), sat.nonCma());

    try std.testing.expect(parse("MemTotal: 131072 kB\nMemAvailable: 65536 kB\nCmaFree: 1 kB\nCmaFree: 2 kB\n") == null);
    try std.testing.expect(parse("MemTotal: 1024 kB\nMemAvailable: 2048 kB\n") == null);
    try std.testing.expect(parse("MemTotal: 5 kB\n") == null);
}
