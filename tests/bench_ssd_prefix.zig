//! CPU-only SSD prefix lookup A/B; no model, MLX or filesystem IO in the timed region.
//! zig run -O ReleaseFast -fno-llvm -fno-lld --dep token_scan -Mroot=tests/bench_ssd_prefix.zig -Mtoken_scan=src/sdk/util/token_scan.zig
const std = @import("std");
const token_scan = @import("token_scan");

const width = 32768;
const count = 64;
const repeats = 16;
const Entry = struct { ids: []const u32, persisted: u32, ring_floor: u64 = 0 };
const Match = struct { idx: usize = 0, tokens: usize = 0 };
const Scenario = enum { siblings, ties, improving, early_fork, cold };

noinline fn baseline(entries: []const Entry, prompt: []const u32) Match {
    var best: Match = .{};
    for (entries, 0..) |e, i| {
        const shared = token_scan.commonPrefixLen(u32, e.ids, prompt);
        const usable = @min(shared, e.persisted);
        if (usable > best.tokens and usable > e.ring_floor) best = .{ .idx = i, .tokens = usable };
    }
    return best;
}

noinline fn bounded(entries: []const Entry, prompt: []const u32) Match {
    var best: Match = .{};
    for (entries, 0..) |e, i| {
        const limit = @min(e.ids.len, prompt.len, e.persisted);
        const incumbent = @max(best.tokens, e.ring_floor);
        if (limit <= incumbent) continue;
        const usable = token_scan.commonPrefixLenAbove(u32, e.ids[0..limit], prompt, @intCast(incumbent)) orelse continue;
        best = .{ .idx = i, .tokens = usable };
        if (usable == prompt.len) break;
    }
    return best;
}

fn time(io: std.Io, scan: *const fn ([]const Entry, []const u32) Match, entries: []const Entry, prompt: []const u32) f64 {
    const begin = std.Io.Clock.awake.now(io);
    for (0..repeats) |_| {
        std.mem.doNotOptimizeAway(entries);
        std.mem.doNotOptimizeAway(scan(entries, prompt));
    }
    const ns = begin.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    return @as(f64, @floatFromInt(ns)) / (1000 * repeats);
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const prompt = try a.alloc(u32, width);
    defer a.free(prompt);
    for (prompt, 0..) |*id, i| id.* = @intCast(i + 1);
    const bank = try a.alloc(u32, width * count);
    defer a.free(bank);
    for (std.enums.values(Scenario)) |scenario| {
        var entries: [count]Entry = undefined;
        for (&entries, 0..) |*entry, i| {
            const ids = bank[i * width ..][0..width];
            @memcpy(ids, prompt);
            const fork: usize = switch (scenario) {
                .siblings => if (i == 0) width / 2 + 1 else width / 2,
                .ties => width,
                .improving => width / 2 + i * 16,
                .early_fork => if (i == 0) width / 2 + 1 else width / 2 - 2048,
                .cold => 0,
            };
            if (fork < width) ids[fork] = 0;
            entry.* = .{ .ids = ids, .persisted = if (scenario == .ties) width / 2 else width - 1 };
        }
        const want = baseline(&entries, prompt);
        const got = bounded(&entries, prompt);
        if (!std.meta.eql(want, got)) return error.LookupMismatch;
        if ((scenario != .cold) != (got.tokens != 0)) return error.UnexercisedLookup;
        for ([_]bool{ false, true, true, false, false, true, true, false }) |candidate| {
            const us = time(init.io, if (candidate) bounded else baseline, &entries, prompt);
            std.debug.print("{s}\t{s}\t{d:.3} us/lookup\tentry={d}\tmatched={d}\n", .{ @tagName(scenario), if (candidate) "bounded" else "baseline", us, got.idx, got.tokens });
        }
    }
}
