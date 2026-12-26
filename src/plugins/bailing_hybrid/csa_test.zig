const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const abi = @import("../../abi/plugin.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const Config = @import("../../sdk/bases/kda_hybrid/config.zig").Config;
const test_cache = @import("../../sdk/testing/cache_ops.zig");
const csa = @import("csa.zig");

const Array = mlx.mlx_array;
const testing = std.testing;

fn rand(g: *Graph, r: std.Random, shape: []const c_int) !Array {
    var len: usize = 1;
    for (shape) |d| len *= @intCast(d);
    const data = try testing.allocator.alloc(f32, len);
    defer testing.allocator.free(data);
    for (data) |*x| x.* = 0.6 * r.float(f32) - 0.3;
    return g.adopt(mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32));
}

fn linear(g: *Graph, r: std.Random, in: c_int, out: c_int) !trunk.Linear {
    return .{ .w = try rand(g, r, &.{ in, out }) };
}

fn run(m: *trunk.Model, w: *const trunk.Csa, cache: *test_cache.TestCache, offset: u32, input: Array) !Array {
    const handles = [_]abi.Handle{cache.handle()};
    const positions = [_]u32{offset};
    return csa.csaAttn(m, .{ .ops = &test_cache.ops, .caches = &handles, .positions = &positions }, input, w, 0, @intCast(offset), 1, mlx.getShape(input)[1]);
}

fn expectClose(a: Array, b: Array) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    try mlx.check(mlx.mlx_array_eval(a));
    try mlx.check(mlx.mlx_array_eval(b));
    const n = mlx.mlx_array_size(a);
    const left = (mlx.mlx_array_data_float32(a) orelse return error.NoData)[0..n];
    const right = (mlx.mlx_array_data_float32(b) orelse return error.NoData)[0..n];
    for (left, right) |x, y| try testing.expectApproxEqAbs(x, y, 0.0005);
}

test "Ling 3.3 CSA preserves dense and sparse rows across a restored partial pool" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(0x33ca);
    const r = prng.random();
    const c: Config = .{
        .model_type = "bailing_moe_v3_vl",
        .hidden_size = 16,
        .num_attention_heads = 2,
        .mla_q_lora_rank = 8,
        .mla_kv_lora_rank = 8,
        .mla_qk_nope_head_dim = 4,
        .mla_qk_rope_head_dim = 4,
        .mla_v_head_dim = 8,
        .query_pre_attn_scalar = 8,
        .rope_theta = 20_000_000,
        .rope_interleaved_pairs = true,
        .dsa_index_heads = 2,
        .dsa_index_head_dim = 8,
        .dsa_index_topk = 8,
        .dsa_index_kpool = 4,
        .csa_index_rope_interleaved = true,
    };
    var m: trunk.Model = .{ .c = &c, .s = s, .caps = .{}, .embed = .{}, .head = .{}, .final_norm = .{} };
    const one = try g.full(&.{8}, try g.scalar(1, .float32), .float32);
    const zero = try g.full(&.{8}, try g.scalar(0, .float32), .float32);
    const w: trunk.Csa = .{
        .q_a = try linear(&g, r, 16, 8),
        .q_a_norm = one,
        .q_b = try linear(&g, r, 8, 16),
        .kv_a = try linear(&g, r, 16, 12),
        .kv_a_norm = one,
        .w_kc = try rand(&g, r, &.{ 2, 4, 8 }),
        .w_vc = try rand(&g, r, &.{ 2, 8, 8 }),
        .idx_wq_b = try linear(&g, r, 8, 16),
        .idx_wk = try linear(&g, r, 16, 8),
        .idx_gate = try linear(&g, r, 16, 8),
        .idx_ape = try rand(&g, r, &.{ 4, 8 }),
        .idx_k_norm_w = one,
        .idx_k_norm_b = zero,
        .idx_wproj = try linear(&g, r, 16, 2),
        .g = try linear(&g, r, 16, 2),
        .o = try linear(&g, r, 16, 16),
    };
    const input = try rand(&g, r, &.{ 1, 13, 16 });
    var cold = try test_cache.TestCache.init(testing.allocator, 1);
    defer cold.deinit();
    const want = try g.adopt(try run(&m, &w, &cold, 0, input));

    var prefix = try test_cache.TestCache.init(testing.allocator, 1);
    defer prefix.deinit();
    const first = try g.adopt(try run(&m, &w, &prefix, 0, try g.sliceAxis(input, 1, 0, 3)));
    const middle = try g.adopt(try run(&m, &w, &prefix, 3, try g.sliceAxis(input, 1, 3, 7)));
    var restored = try test_cache.TestCache.init(testing.allocator, 1);
    defer restored.deinit();
    var saved: abi.KvView = .{};
    try testing.expect(test_cache.ops.view(prefix.handle(), 0, .{ .ctx = s.ctx }, &saved).isOk());
    defer test_cache.ops.release(&saved);
    var adopted: abi.KvView = .{};
    try testing.expect(test_cache.ops.append(restored.handle(), 0, saved.k, saved.v, 0, .{ .ctx = s.ctx }, &adopted).isOk());
    test_cache.ops.release(&adopted);
    const tail = try g.adopt(try run(&m, &w, &restored, 7, try g.sliceAxis(input, 1, 7, 13)));
    try expectClose(try g.astype(want, .float32), try g.astype(try g.concat(&.{ first, middle, tail }, 1), .float32));
}
