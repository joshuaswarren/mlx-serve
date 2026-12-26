//! Token-stream scans, sixteen sites a compare: backward searches for a key, and shared prefixes.
const std = @import("std");

const lanes = 16;
const Lanes = @Vector(lanes, u32);

/// The latest `i < hi` where `hay[i..][0..key.len]` is `key` (`hi + key.len <= hay.len`, `key.len > 0`).
pub fn lastSite(hay: []const u32, hi: usize, key: []const u32) ?usize {
    var end = hi;
    while (lastLead(hay, end, key)) |i| : (end = i) {
        if (std.mem.eql(u32, hay[i + 2 ..][0..key.len -| 2], key[@min(2, key.len)..])) return i;
    }
    return null;
}

/// The latest `i < hi` where `hay[i..]` starts with `key`'s first two tokens (its one, when that is all it has):
/// on text one lead token matches every few dozen sites, two all but never.
fn lastLead(hay: []const u32, hi: usize, key: []const u32) ?usize {
    const a = key[0];
    const two = key.len > 1;
    const b = if (two) key[1] else 0;
    var end = hi;
    while (end >= lanes) {
        const base = end - lanes;
        const v0: Lanes = hay[base..][0..lanes].*;
        var m: u16 = @bitCast(v0 == @as(Lanes, @splat(a)));
        if (two) {
            const v1: Lanes = hay[base + 1 ..][0..lanes].*;
            m &= @bitCast(v1 == @as(Lanes, @splat(b)));
        }
        if (m != 0) return base + (lanes - 1 - @clz(m));
        end = base;
    }
    while (end > 0) {
        end -= 1;
        if (hay[end] == a and (!two or hay[end + 1] == b)) return end;
    }
    return null;
}

/// How many leading tokens `a` and `b` share, sixteen a compare.
pub fn commonPrefixLen(comptime T: type, a: []const T, b: []const T) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i + lanes <= n) : (i += lanes) {
        const va: @Vector(lanes, T) = a[i..][0..lanes].*;
        const vb: @Vector(lanes, T) = b[i..][0..lanes].*;
        const ne: u16 = @bitCast(va != vb);
        if (ne != 0) return i + @ctz(ne);
    }
    while (i < n and a[i] == b[i]) i += 1;
    return i;
}

test "lastSite: the latest site below the bound, across lane boundaries and the scalar tail" {
    var hay: [70]u32 = undefined;
    for (&hay, 0..) |*t, i| t.* = @intCast(i % 7);
    // [3,4,5] starts at 3, 10, ..., 66: the latest below each bound.
    try std.testing.expectEqual(@as(?usize, 59), lastSite(&hay, 66, &.{ 3, 4, 5 }));
    try std.testing.expectEqual(@as(?usize, 3), lastSite(&hay, 10, &.{ 3, 4, 5 }));
    try std.testing.expectEqual(@as(?usize, null), lastSite(&hay, 3, &.{ 3, 4, 5 }));
    // one-token and two-token keys; a key whose lead pair occurs but whose third token never follows it
    try std.testing.expectEqual(@as(?usize, 62), lastSite(&hay, 69, &.{6}));
    try std.testing.expectEqual(@as(?usize, 63), lastSite(&hay, 68, &.{ 0, 1 }));
    try std.testing.expectEqual(@as(?usize, null), lastSite(&hay, 67, &.{ 0, 1, 9 }));
}

test "commonPrefixLen: the same index the scalar diff walk's callers take" {
    // Bar: `std.mem.findDiff(a, b) orelse min(len)` — what every converted scan
    // used to compute — agrees on equal, prefix-strict, tail-differing and
    // diverging slices, u32 records and the llama sequence scan's i32.
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    var a: [300]u32 = undefined;
    var b: [300]u32 = undefined;
    for (&a) |*t| t.* = rng.int(u32);
    const lens = [_]usize{ 0, 1, 15, 16, 17, 100, 300 };
    for (lens) |la| for (lens) |lb| {
        b = a;
        const x = a[0..la];
        const y = b[0..lb];
        try std.testing.expectEqual(std.mem.findDiff(u32, x, y) orelse @min(la, lb), commonPrefixLen(u32, x, y));
        for ([_]usize{ 0, @min(la, lb) / 2, @min(la, lb) -| 1 }) |diff| {
            if (diff >= @min(la, lb)) continue;
            b[diff] +%= 1;
            try std.testing.expectEqual(std.mem.findDiff(u32, x, y) orelse @min(la, lb), commonPrefixLen(u32, x, y));
            b[diff] -%= 1;
        }
    };
    var ai: [40]i32 = undefined;
    var bi: [40]i32 = undefined;
    for (&ai) |*t| t.* = rng.int(i32);
    bi = ai;
    bi[20] +%= 1;
    try std.testing.expectEqual(@as(usize, 20), commonPrefixLen(i32, &ai, &bi));
    bi = ai;
    try std.testing.expectEqual(std.mem.findDiff(i32, &ai, &bi) orelse 40, commonPrefixLen(i32, &ai, &bi));
}

test "commonPrefixLen: the first differing index, across lane boundaries, the scalar tail and unequal lengths" {
    // Bar: the index a scalar walk stops at, for every split point and length.
    var a: [70]u32 = undefined;
    var b: [70]u32 = undefined;
    for (&a, 0..) |*t, i| t.* = @intCast(i * 7 + 1);
    for (0..a.len + 1) |la| for ([_]usize{ 0, 1, 15, 16, 17, 33, 69, 70 }) |lb| for (0..a.len + 1) |diff| {
        b = a;
        if (diff < b.len) b[diff] +%= 1;
        const x = a[0..la];
        const y = b[0..lb];
        var want: usize = 0;
        while (want < @min(x.len, y.len) and x[want] == y[want]) want += 1;
        try std.testing.expectEqual(want, commonPrefixLen(u32, x, y));
    };
}

//   PREFIX_SCAN_UBENCH=1 zig build test -Doptimize=ReleaseFast -Dtest-filter="prefix scans"

const env = @import("../../env.zig");
const io_util = @import("io_util.zig");

fn scanScalar(entries: []const u32, E: usize, stride: usize, len: usize, prompt: []const u32) usize {
    var sum: usize = 0;
    for (0..E) |k| sum +%= std.mem.findDiff(u32, entries[k * stride ..][0..len], prompt[0..len]) orelse len;
    return sum;
}

fn scanLanes(entries: []const u32, E: usize, stride: usize, len: usize, prompt: []const u32) usize {
    var sum: usize = 0;
    for (0..E) |k| sum +%= commonPrefixLen(u32, entries[k * stride ..][0..len], prompt[0..len]);
    return sum;
}

// The scan shape the prefix cache runs per request and per save: E records
// sharing a long prefix with the turn's tokens, walked to the first difference.
test "prefix scans: scalar diff walk vs the 16-lane comparator (PREFIX_SCAN_UBENCH=1)" {
    if (env.get(.PREFIX_SCAN_UBENCH) == null) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = std.testing.allocator;
    const E = 64;
    const STRIDE = 32768;
    const ROUNDS = 8;
    const shapes = [_]struct { len: usize, shared: usize }{
        .{ .len = 512, .shared = 480 }, // a claim/adopt prompt vs a resident sequence
        .{ .len = 8192, .shared = 8000 }, // a mid-length hot-cache record
        .{ .len = 32768, .shared = 32000 }, // a long conversation's record
    };
    var prng = std.Random.DefaultPrng.init(3);
    const rng = prng.random();
    const prompt = try a.alloc(u32, STRIDE);
    defer a.free(prompt);
    const entries = try a.alloc(u32, E * STRIDE);
    defer a.free(entries);
    for (prompt) |*t| t.* = rng.int(u32);
    for (0..E) |k| {
        @memcpy(entries[k * STRIDE ..][0..STRIDE], prompt);
        for (entries[k * STRIDE ..][0..STRIDE]) |*t| t.* = rng.int(u32);
    }
    for (shapes) |shape| {
        // every record shares `shape.shared` tokens with the prompt, then diverges
        for (0..E) |k| {
            @memcpy(entries[k * STRIDE ..][0..shape.shared], prompt[0..shape.shared]);
            entries[k * STRIDE + shape.shared] = prompt[shape.shared] +% 1;
        }
        var scalar: [ROUNDS]u64 = undefined;
        var lanes_t: [ROUNDS]u64 = undefined;
        for (0..ROUNDS) |r| {
            var sw = io_util.Stopwatch.init(io);
            var s: usize = 0;
            var v: usize = 0;
            if (r % 2 == 0) {
                s = scanScalar(entries, E, STRIDE, shape.len, prompt);
                scalar[r] = sw.read();
                sw.reset();
                v = scanLanes(entries, E, STRIDE, shape.len, prompt);
                lanes_t[r] = sw.read();
            } else {
                v = scanLanes(entries, E, STRIDE, shape.len, prompt);
                lanes_t[r] = sw.read();
                sw.reset();
                s = scanScalar(entries, E, STRIDE, shape.len, prompt);
                scalar[r] = sw.read();
            }
            try std.testing.expectEqual(s, v);
            std.mem.doNotOptimizeAway(&s);
            std.mem.doNotOptimizeAway(&v);
        }
        std.mem.sort(u64, &scalar, {}, std.sort.asc(u64));
        std.mem.sort(u64, &lanes_t, {}, std.sort.asc(u64));
        const mebs = @as(f64, @floatFromInt(E * shape.len * @sizeOf(u32))) / (1 << 20);
        std.debug.print("[prefix-scan] len {d:>6} shared {d:>6}: scalar {d:>8.1} us ({d:>5.0} MB/s) | lanes {d:>8.1} us ({d:>5.0} MB/s) | {d:.2}x\n", .{
            shape.len,
            shape.shared,
            @as(f64, @floatFromInt(scalar[ROUNDS / 2])) / 1e3,
            mebs / (@as(f64, @floatFromInt(scalar[ROUNDS / 2])) / 1e9),
            @as(f64, @floatFromInt(lanes_t[ROUNDS / 2])) / 1e3,
            mebs / (@as(f64, @floatFromInt(lanes_t[ROUNDS / 2])) / 1e9),
            @as(f64, @floatFromInt(scalar[ROUNDS / 2])) / @as(f64, @floatFromInt(lanes_t[ROUNDS / 2])),
        });
    }
}
