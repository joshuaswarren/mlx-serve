//! Ling 3.3's weighted pooled indexer and attention over the selected original MLA latents.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Graph = @import("../../mlx/ops.zig").Graph;
const glm = @import("../glm5_next/glm5_next.zig");
const trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
const Slots = @import("../../sdk/bases/kda_hybrid/slots.zig").Slots;
const Array = mlx.mlx_array;

fn rope(g: *Graph, x: Array, dims: c_int, interleaved: bool, theta: f32, offset: c_int) !Array {
    return g.call(mlx.mlx_fast_rope, .{ x, dims, interleaved, mlx.mlx_optional_float.some(theta), 1.0, offset, Array{} });
}

/// The closing row's gate lanes store the completed pool key for `selectTokens`. Earlier rows in an open pool
/// retain their raw key and gate, so restoring a prefix partway through a pool does not lose its inputs.
fn indexRows(g: *Graph, m: *const trunk.Model, slots: Slots, x: Array, w: *const trunk.Csa, layer: u32, offset: c_int, rows: c_int) !Array {
    const c = m.c;
    const dim: c_int = @intCast(c.dsa_index_head_dim);
    const ratio: c_int = @intCast(c.dsa_index_kpool);
    const rot: c_int = @intCast(c.mla_qk_rope_head_dim);
    const keys = try g.adopt(try m.mm(&w.idx_wk, x));
    const gates = try g.adopt(try m.mm(&w.idx_gate, x));
    const raw = try g.concat(&.{ keys, gates }, 2);
    const prefix = @mod(offset, ratio);
    const complete = @divTrunc(prefix + rows, ratio);
    if (complete == 0) return g.reshape(raw, &.{ 1, 1, rows, 2 * dim });

    const history = if (prefix > 0) blk: {
        var old = try slots.view(0, layer, m.s);
        defer old.deinit();
        const recent = try g.sliceAxis(old.v, 2, offset - prefix, offset);
        const tail = try g.reshape(recent, &.{ 1, prefix, 2 * dim });
        break :blk try g.concat(&.{ tail, raw }, 1);
    } else raw;
    const ready = try g.sliceAxis(history, 1, 0, complete * ratio);
    const blocks = try g.reshape(ready, &.{ 1, complete, ratio, 2 * dim });
    const key_block = try g.astype(try g.sliceAxis(blocks, 3, 0, dim), .float32);
    const gate_block = try g.astype(try g.sliceAxis(blocks, 3, dim, 2 * dim), .float32);
    const biased = try g.add(gate_block, try g.astype(w.idx_ape, .float32));
    const pooled = try g.sum(try g.mul(key_block, try g.softmax(biased, 2, false)), 2, false);
    const normed = try g.call(mlx.mlx_fast_layer_norm, .{
        try g.astype(pooled, mlx.mlx_array_dtype(keys)), w.idx_k_norm_w, w.idx_k_norm_b, c.csa_index_eps,
    });
    const first_pos = offset - prefix;
    const pos = try g.arange(@floatFromInt(first_pos), @floatFromInt(first_pos + complete * ratio), @floatFromInt(ratio), .int32);
    const anchored = try g.call(mlx.mlx_fast_rope_dynamic, .{
        try g.reshape(normed, &.{ complete, 1, dim }), rot,         c.csa_index_rope_interleaved,
        mlx.mlx_optional_float.some(c.rope_theta),     @as(f32, 1), pos,
        Array{},
    });
    const first_close = ratio - 1 - prefix;
    const stop = first_close + (complete - 1) * ratio + 1;
    const indexed = try g.call(mlx.mlx_slice_update, .{
        raw,                           try g.reshape(anchored, &.{ 1, complete, dim }), &[_]c_int{ 0, first_close, dim }, @as(usize, 3),
        &[_]c_int{ 1, stop, 2 * dim }, @as(usize, 3),                                   &[_]c_int{ 1, ratio, 1 },         @as(usize, 3),
    });
    return g.reshape(indexed, &.{ 1, 1, rows, 2 * dim });
}

pub fn csaAttn(m: *trunk.Model, slots: Slots, x: Array, w: *const trunk.Csa, layer: u32, offset: c_int, batch: c_int, seq_len: c_int) !Array {
    if (batch != 1) return error.LingCsaNeedsOneUnpaddedSlot;
    const c = m.c;
    const heads: c_int = @intCast(c.num_attention_heads);
    const nope: c_int = @intCast(c.mla_qk_nope_head_dim);
    const rot: c_int = @intCast(c.mla_qk_rope_head_dim);
    const rank: c_int = @intCast(c.mla_kv_lora_rank);
    const ix = glm.Indexer{
        .topk = @intCast(c.dsa_index_topk),
        .kpool = @intCast(c.dsa_index_kpool),
        .heads = @intCast(c.dsa_index_heads),
        .head_dim = @intCast(c.dsa_index_head_dim),
    };
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const q_small = try g.adopt(try m.rmsNorm(try g.adopt(try m.mm(&w.q_a, x)), w.q_a_norm));
    const q_flat = try g.adopt(try m.mm(&w.q_b, q_small));
    const q = try g.transpose(try g.reshape(q_flat, &.{ 1, seq_len, heads, nope + rot }), &.{ 0, 2, 1, 3 });
    const q_pass = try g.matmul(try g.sliceAxis(q, 3, 0, nope), w.w_kc);
    const q_rope = try rope(&g, try g.sliceAxis(q, 3, nope, nope + rot), rot, c.rope_interleaved_pairs, c.rope_theta, offset);
    const query = try g.concat(&.{ q_pass, q_rope }, 3);
    const kv = try g.adopt(try m.mm(&w.kv_a, x));
    const latent = try g.adopt(try m.rmsNorm(try g.sliceAxis(kv, 2, 0, rank), w.kv_a_norm));
    const k_rope = try rope(&g, try g.reshape(try g.sliceAxis(kv, 2, rank, rank + rot), &.{ 1, 1, seq_len, rot }), rot, c.rope_interleaved_pairs, c.rope_theta, offset);
    const key = try g.concat(&.{ try g.reshape(latent, &.{ 1, 1, seq_len, rank }), k_rope }, 3);
    const idx_new = try indexRows(&g, m, slots, x, w, layer, offset, seq_len);
    var cache = try slots.append(0, layer, key, idx_new, m.s);
    defer cache.deinit();

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(nope + rot)));
    const total = offset + seq_len;
    const sparse = !glm.selectsAll(total, ix);
    const idx_q = if (sparse) blk: {
        const flat = try g.adopt(try m.mm(&w.idx_wq_b, q_small));
        const by_head = try g.transpose(try g.reshape(flat, &.{ 1, seq_len, ix.heads, ix.head_dim }), &.{ 0, 2, 1, 3 });
        const rotated = try rope(&g, by_head, rot, c.csa_index_rope_interleaved, c.rope_theta, offset);
        // The selector's fused launches do not serve Ling's f32 score path.
        break :blk try g.astype(try g.transpose(rotated, &.{ 0, 2, 1, 3 }), .float32);
    } else Array{};
    const idx_weights = if (sparse) try g.astype(try g.adopt(try m.mm(&w.idx_wproj, x)), .float32) else Array{};
    var pieces: std.ArrayList(Array) = .empty;
    defer pieces.deinit(g.a);
    // Limit the per-head pool score tensor and the gather of original MLA rows.
    const per_row = ix.heads * @max(1, @divTrunc(total, ix.kpool));
    const chunk = @max(1, @min(16, @divTrunc(@as(c_int, 1 << 21), per_row)));
    var start: c_int = 0;
    while (start < seq_len) {
        var part = g.scope();
        defer part.deinit();
        const count = @min(chunk, seq_len - start);
        const end = start + count;
        const visible = offset + end;
        const q_part = try part.sliceAxis(query, 2, start, end);
        const keys = try part.sliceAxis(cache.k, 2, 0, visible);
        const ctx = if (glm.selectsAll(visible, ix)) blk: {
            const values = try part.sliceAxis(keys, 3, 0, rank);
            break :blk try part.sdpa(q_part, keys, values, scale, if (count == 1) .none else .causal);
        } else blk: {
            const features = try part.reshape(try part.sliceAxis(cache.v, 2, 0, visible), &.{ 1, visible, 2 * ix.head_dim });
            const ids = try part.adopt(try glm.selectTokens(m.s, try part.sliceAxis(idx_q, 1, start, end), try part.sliceAxis(idx_weights, 1, start, end), features, ix));
            const full = try part.adopt(try glm.sparseLatentAttention(m.s, q_part, keys, ids, scale, count));
            break :blk try part.sliceAxis(full, 3, 0, rank);
        };
        const values = try part.matmul(ctx, w.w_vc);
        try mlx.check(mlx.mlx_array_eval(values));
        try pieces.append(g.a, try g.keep(values));
        start = end;
    }
    const merged = if (pieces.items.len == 1) pieces.items[0] else try g.concat(pieces.items, 2);
    const transposed = try g.transpose(merged, &.{ 0, 2, 1, 3 });
    const logits = try g.astype(try g.adopt(try m.mm(&w.g, x)), .float32);
    const gate = try g.astype(try g.sigmoid(logits), mlx.mlx_array_dtype(transposed));
    const gated = try g.mul(transposed, try g.reshape(gate, &.{ 1, seq_len, heads, 1 }));
    return m.mm(&w.o, try g.reshape(gated, &.{ 1, seq_len, heads * @as(c_int, @intCast(c.mla_v_head_dim)) }));
}
