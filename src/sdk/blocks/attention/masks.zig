//! sdk/blocks/attention/masks.
//! Owns encoderBandMask.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const testing = std.testing;

// ── Mask helpers ──

/// Additive symmetric band mask for bidirectional sliding-window layers:
/// [1, 1, L, L] bf16, 0 where |i-j| < window, -inf outside — the causal
/// sliding semantic (lookback window-1 + self) mirrored in both directions.
/// Broadcasts additively against a [B, 1, 1, L] key-pad mask.
pub fn encoderBandMask(allocator: std.mem.Allocator, seq_len: usize, window: u32, _: mlx.mlx_stream) !mlx.mlx_array {
    const buf = try allocator.alloc(u16, seq_len * seq_len);
    defer allocator.free(buf);
    const neg_inf: u16 = 0xff80; // bf16 -inf
    if (window == 0) {
        @memset(buf, neg_inf);
    } else if (window >= seq_len) {
        @memset(buf, 0);
    } else {
        const width: usize = window;
        for (0..seq_len) |i| {
            const row = buf[i * seq_len ..][0..seq_len];
            const start = i -| (width - 1);
            const end = @min(seq_len, i + width);
            @memset(row[0..start], neg_inf);
            @memset(row[start..end], 0);
            @memset(row[end..], neg_inf);
        }
    }
    const shape = [_]c_int{ 1, 1, @intCast(seq_len), @intCast(seq_len) };
    const mask = mlx.mlx_array_new_data(buf.ptr, &shape, 4, .bfloat16);
    if (mask.ctx == null) return error.MlxError;
    return mask;
}

// ── tests ──

test "encoderBandMask: exact bits with only bf16-sized staging" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const n = 7;
    for ([_]u32{ 0, 1, 3, n, n + 2 }) |window| {
        var scratch: [n * n * @sizeOf(u16)]u8 align(@alignOf(u16)) = undefined;
        var fixed = std.heap.FixedBufferAllocator.init(&scratch);
        const mask = try encoderBandMask(fixed.allocator(), n, window, s);
        defer _ = mlx.mlx_array_free(mask);
        try testing.expectEqualSlices(c_int, &.{ 1, 1, n, n }, mlx.getShape(mask));
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(mask));
        try mlx.check(mlx.mlx_array_eval(mask));
        const bits = mlx.mlx_array_data_bfloat16(mask) orelse return error.NoMaskData;
        for (0..n) |row| {
            for (0..n) |col| {
                const dist = @max(row, col) - @min(row, col);
                try testing.expectEqual(@as(u16, if (dist < window) 0 else 0xff80), bits[row * n + col]);
            }
        }
    }
}

test "encoderBandMask: symmetric |i-j| < window band, -inf outside" {
    const s = mlx.gpuStream();
    const mask = try encoderBandMask(testing.allocator, 4, 2, s);
    defer _ = mlx.mlx_array_free(mask);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, mask, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const vals = mlx.mlx_array_data_float32(f).?;
    // Row 0: [0, 0, -inf, -inf]; row 2: [-inf, 0, 0, 0].
    try testing.expectEqual(@as(f32, 0), vals[0]);
    try testing.expectEqual(@as(f32, 0), vals[1]);
    try testing.expect(std.math.isNegativeInf(vals[2]));
    try testing.expect(std.math.isNegativeInf(vals[3]));
    try testing.expect(std.math.isNegativeInf(vals[2 * 4 + 0]));
    try testing.expectEqual(@as(f32, 0), vals[2 * 4 + 1]);
    try testing.expectEqual(@as(f32, 0), vals[2 * 4 + 2]);
    try testing.expectEqual(@as(f32, 0), vals[2 * 4 + 3]);
    const shape = mlx.getShape(mask);
    try testing.expectEqual(@as(c_int, 1), shape[0]);
    try testing.expectEqual(@as(c_int, 1), shape[1]);
    try testing.expectEqual(@as(c_int, 4), shape[2]);
    try testing.expectEqual(@as(c_int, 4), shape[3]);
}
