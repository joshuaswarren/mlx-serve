//! Hy4.1-Flash (tencent/Hy4.1-flash, `model_type: "hy_v4_flash"`) config contract.
//!
//! Gated MLA + sliding-window/compressed-indexer attention, 4-stream iHC,
//! LatentMoE, Engram tables on one-based layer ids {2,12,22,32}, DFly2.1 MTP
//! head. This module is the parse + validation contract ONLY — there is no
//! forward yet; model.zig refuses the load with a named error after the
//! contract checks so a divergent checkpoint reports the rule it broke.
//! The released config.json (src/fixtures/hy4_flash-config.json) is the
//! source of truth, NOT the TensorFold family fixture (they diverge on the
//! dfly/engram fields).

const std = @import("std");

pub const model_type_name = "hy_v4_flash";
pub const text_architecture = "HYV4FlashForCausalLM";

pub const AttentionKind = enum {
    deepseek_sparse_attention,
    sliding_attention,

    fn fromString(s: []const u8) !AttentionKind {
        if (std.mem.eql(u8, s, "deepseek_sparse_attention")) return .deepseek_sparse_attention;
        if (std.mem.eql(u8, s, "sliding_attention")) return .sliding_attention;
        return error.UnknownHy4LayerType;
    }
};

pub const MlpKind = enum {
    dense,
    sparse,

    fn fromString(s: []const u8) !MlpKind {
        if (std.mem.eql(u8, s, "dense")) return .dense;
        if (std.mem.eql(u8, s, "sparse")) return .sparse;
        return error.UnknownHy4MlpType;
    }
};

pub const IndexerKind = enum {
    full,

    fn fromString(s: []const u8) !IndexerKind {
        if (std.mem.eql(u8, s, "full")) return .full;
        return error.UnknownHy4IndexerType;
    }
};

/// The released config's only fusion spelling; refuse others rather than
/// guess at the draft-weight layout.
pub const MtpFusion = enum { fuse012 };
pub const GatingType = enum { elementwise };
pub const DflyMlpType = enum { dense };

pub const RopeParameters = struct {
    rope_theta: f32,
    mrope_section: [3]u32,
    mrope_interleaved: bool,
};

pub const HeadShape = struct {
    heads: u32,
    non_rotary: u32,
    rotary: u32,
    value: u32,
};

/// One engram layer's EngramHashSpec::init arguments — the omarchy-mlx
/// engram_hash.h contract this config must feed.
pub const EngramSpec = struct {
    vocab_size: u64,
    ngram_size: u32,
    ngram_heads: u32,
    heads_per_ngram: u32,
    ple_seed: u64,
    /// Engram-layer ordinal (position in engram_layer_ids), NOT the
    /// transformer layer id — init's layer_seed and prime-chain skip key on it.
    layer_index: u32,
    ngram_vocab_size_base: u64,
};

/// Published per-head prime table for one engram layer, orders-major flat.
const VocabTable = struct {
    layer_id: u32,
    primes: []u64,
};

pub const Hy4FlashConfig = struct {
    // ── text_config ──
    hidden_size: u32,
    intermediate_size: u32,
    moe_intermediate_size: u32,
    routed_expert_hidden_size: u32,
    num_hidden_layers: u32,
    vocab_size: u64,
    max_position_embeddings: u64,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    num_attention_heads: u32,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
    swa_num_attention_heads: u32,
    swa_qk_nope_head_dim: u32,
    swa_qk_rope_head_dim: u32,
    swa_v_head_dim: u32,
    sliding_window: u32,
    indexer_compress_ratio: u32,
    indexer_num_attention_heads: u32,
    indexer_head_dim: u32,
    indexer_group_topk: u32,
    indexer_candidate_topk: u32,
    n_routed_experts: u32,
    num_experts_per_tok: u32,
    n_shared_experts: u32,
    first_k_dense_replace: u32,
    n_group: u32,
    topk_group: u32,
    norm_topk_prob: bool,
    moe_router_use_sigmoid: bool,
    moe_router_enable_expert_bias: bool,
    swiglu_limit: f32,
    routed_scaling_factor: f32,
    gated_mla: bool,
    gating_type: GatingType,
    enable_ihc: bool,
    hc_mult: u32,
    hc_eps: f32,
    hc_magnitude: f32,
    rms_norm_eps: f32,
    rope_sliding: RopeParameters,
    rope_dsa: RopeParameters,
    layer_types: []AttentionKind,
    mlp_layer_types: []MlpKind,
    indexer_types: []IndexerKind,
    engram_layer_ids: []u32,
    engram_max_ngram_size: u32,
    engram_n_head_per_ngram: u32,
    engram_n_embed_per_ngram: u32,
    engram_pad_id: u64,
    engram_seed: u64,
    engram_vocab_size: []u64,
    engram_fp8_embedding: bool,
    engram_vocab_tables: []VocabTable,
    pad_token_id: u64,
    eos_token_id: u64,
    bos_token_id: u64,
    learnable_sink: bool,
    sandwich_norm: bool,
    qk_norm: bool,
    attention_bias: bool,
    tie_word_embeddings: bool,
    use_mla: bool,
    use_dsa: bool,
    use_compressed_indexer: bool,
    // ── vision_config ──
    vision_out_hidden_size: u32,
    // ── dfly_* root keys ──
    dfly_num_hidden_layers: u32,
    dfly_block_size: u32,
    dfly_intermediate_size: u32,
    dfly_mlp_type: DflyMlpType,
    dfly_target_index_topk: u32,
    dfly_target_index_layer: []u32,
    dfly_target_kv_layers: []u32,
    dfly_mask_token_id: u64,
    dfly_mtp_fusion: MtpFusion,
    dfly_use_mtp_fuse012: bool,
    dfly_enable_hidden_correction: bool,
    dfly_enable_logit_correction: bool,
    dfly_logit_correction_rank: u32,
    dfly_logit_correction_num_slots: u32,
    dfly_enable_confidence_head: bool,
    dfly_has_own_lm_head: bool,
    dfly_attn_causal: bool,
    dfly_sample_from_anchor: bool,
    image_token_id: u64,
    video_token_id: u64,

    pub fn deinit(self: *Hy4FlashConfig, allocator: std.mem.Allocator) void {
        allocator.free(self.layer_types);
        allocator.free(self.mlp_layer_types);
        allocator.free(self.indexer_types);
        allocator.free(self.engram_layer_ids);
        allocator.free(self.engram_vocab_size);
        for (self.engram_vocab_tables) |t| allocator.free(t.primes);
        allocator.free(self.engram_vocab_tables);
        allocator.free(self.dfly_target_index_layer);
        allocator.free(self.dfly_target_kv_layers);
    }

    pub fn headShape(self: *const Hy4FlashConfig, layer: usize) HeadShape {
        if (self.layer_types[layer] == .sliding_attention) {
            return .{ .heads = self.swa_num_attention_heads, .non_rotary = self.swa_qk_nope_head_dim, .rotary = self.swa_qk_rope_head_dim, .value = self.swa_v_head_dim };
        }
        return .{ .heads = self.num_attention_heads, .non_rotary = self.qk_nope_head_dim, .rotary = self.qk_rope_head_dim, .value = self.v_head_dim };
    }

    /// layer is zero-based; engram_layer_ids are one-based.
    pub fn isEngramLayer(self: *const Hy4FlashConfig, layer: u32) bool {
        for (self.engram_layer_ids) |id| {
            if (id == layer + 1) return true;
        }
        return false;
    }

    /// One-based layer id -> position in engram_layer_ids.
    pub fn engramOrdinal(self: *const Hy4FlashConfig, layer_id: u32) !u32 {
        for (self.engram_layer_ids, 0..) |id, i| {
            if (id == layer_id) return @intCast(i);
        }
        return error.NotAnEngramLayer;
    }

    pub fn engramSpec(self: *const Hy4FlashConfig, layer_id: u32) !EngramSpec {
        return .{
            .vocab_size = self.vocab_size,
            .ngram_size = self.engram_max_ngram_size,
            .ngram_heads = (self.engram_max_ngram_size - 1) * self.engram_n_head_per_ngram,
            .heads_per_ngram = self.engram_n_head_per_ngram,
            .ple_seed = self.engram_seed,
            .layer_index = try self.engramOrdinal(layer_id),
            .ngram_vocab_size_base = self.engram_vocab_size[0],
        };
    }

    /// The nth_prime_after chain EngramHashSpec::init produces for this
    /// layer: skip ordinal * ngram_heads primes from (base - 1), take
    /// ngram_heads more. Caller owns the returned slice.
    pub fn expectedEngramHeadVocabs(self: *const Hy4FlashConfig, allocator: std.mem.Allocator, layer_id: u32) ![]u64 {
        const spec = try self.engramSpec(layer_id);
        var p: u64 = if (spec.ngram_vocab_size_base > 0) spec.ngram_vocab_size_base - 1 else 0;
        if (spec.layer_index * spec.ngram_heads > 0) p = nthPrimeAfter(p, spec.layer_index * spec.ngram_heads);
        const out = try allocator.alloc(u64, spec.ngram_heads);
        errdefer allocator.free(out);
        for (out) |*v| {
            p = nthPrimeAfter(p, 1);
            v.* = p;
        }
        return out;
    }

    fn publishedVocabs(self: *const Hy4FlashConfig, layer_id: u32) ![]const u64 {
        for (self.engram_vocab_tables) |t| {
            if (t.layer_id == layer_id) return t.primes;
        }
        return error.MissingEngramVocabTable;
    }

    pub fn engramRows(self: *const Hy4FlashConfig, layer_id: u32) !u64 {
        var rows: u64 = 0;
        for (try self.publishedVocabs(layer_id)) |p| rows += p;
        return rows;
    }

    pub fn engramHeadWidth(self: *const Hy4FlashConfig) u32 {
        return self.engram_n_embed_per_ngram / self.engram_n_head_per_ngram;
    }

    /// Contract validation. Every rule names its error — a divergent
    /// checkpoint must refuse to load, not run silently wrong.
    pub fn validate(self: *const Hy4FlashConfig) !void {
        if (self.num_hidden_layers == 0 or self.hidden_size == 0 or self.vocab_size == 0 or
            self.layer_types.len != self.num_hidden_layers or
            self.mlp_layer_types.len != self.num_hidden_layers or
            self.indexer_types.len != self.num_hidden_layers or
            self.q_lora_rank == 0 or self.kv_lora_rank == 0 or
            self.sliding_window == 0 or self.hc_mult == 0)
            return error.BadHy4TrunkGeometry;

        if (!self.use_mla or !self.use_dsa or !self.use_compressed_indexer or
            !self.gated_mla or !self.enable_ihc or
            !self.learnable_sink or !self.sandwich_norm or !self.qk_norm or
            self.attention_bias or self.tie_word_embeddings)
            return error.UnsupportedHy4Variant;

        if (self.num_experts_per_tok == 0 or self.num_experts_per_tok > self.n_routed_experts or
            self.routed_expert_hidden_size == 0 or self.moe_intermediate_size == 0 or
            self.n_group != 1 or self.topk_group != 1 or
            !self.norm_topk_prob or
            !self.moe_router_use_sigmoid or !self.moe_router_enable_expert_bias or
            !std.math.isFinite(self.swiglu_limit) or self.swiglu_limit <= 0 or
            !std.math.isFinite(self.routed_scaling_factor) or self.routed_scaling_factor <= 0)
            return error.BadHy4ExpertGeometry;

        if (self.indexer_compress_ratio == 0 or self.indexer_group_topk == 0 or
            self.indexer_head_dim == 0 or self.indexer_num_attention_heads == 0 or
            self.indexer_compress_ratio * self.indexer_group_topk != self.indexer_candidate_topk)
            return error.BadHy4IndexerGeometry;

        if (self.first_k_dense_replace > self.num_hidden_layers)
            return error.BadHy4MlpTable;
        for (self.mlp_layer_types[0..self.first_k_dense_replace]) |k| {
            if (k != .dense) return error.BadHy4MlpTable;
        }
        for (self.mlp_layer_types[self.first_k_dense_replace..]) |k| {
            if (k != .sparse) return error.BadHy4MlpTable;
        }

        if (self.engram_max_ngram_size < 2 or self.engram_n_head_per_ngram == 0 or
            self.engram_n_embed_per_ngram == 0 or
            self.engram_n_embed_per_ngram % self.engram_n_head_per_ngram != 0 or
            self.engram_pad_id >= self.vocab_size or self.engram_vocab_size.len == 0)
            return error.BadHy4EngramGeometry;
        var previous: u32 = 0;
        for (self.engram_layer_ids) |id| {
            if (id <= previous or id > self.num_hidden_layers)
                return error.BadHy4EngramGeometry;
            previous = id;
        }

        if (self.vision_out_hidden_size != self.hidden_size)
            return error.BadHy4VisionGeometry;

        if (self.dfly_num_hidden_layers == 0 or
            self.dfly_target_kv_layers.len != self.dfly_num_hidden_layers or
            self.dfly_target_index_layer.len != self.dfly_num_hidden_layers or
            self.dfly_target_index_topk != self.indexer_candidate_topk or
            self.dfly_mask_token_id >= self.vocab_size or
            self.dfly_intermediate_size == 0)
            return error.BadHy4DraftGeometry;
        for (self.dfly_target_index_layer, self.dfly_target_kv_layers) |index_layer, kv_layer| {
            if (index_layer >= self.num_hidden_layers or kv_layer >= self.num_hidden_layers)
                return error.BadHy4DraftGeometry;
            if (self.layer_types[index_layer] != .deepseek_sparse_attention)
                return error.BadHy4DraftGeometry;
        }
    }

    /// The published per-head primes must equal the nth_prime_after chain
    /// EngramHashSpec::init derives — needs the allocator for the derived
    /// table, so it stays out of validate().
    pub fn validateEngramVocabTables(self: *const Hy4FlashConfig, allocator: std.mem.Allocator) !void {
        const n_heads: usize = (self.engram_max_ngram_size - 1) * self.engram_n_head_per_ngram;
        for (self.engram_layer_ids) |layer_id| {
            const published = try self.publishedVocabs(layer_id);
            if (published.len != n_heads) return error.BadHy4EngramVocabTable;
            for (published) |p| {
                if (!isPrime(p)) return error.BadHy4EngramVocabTable;
            }
            const derived = try self.expectedEngramHeadVocabs(allocator, layer_id);
            defer allocator.free(derived);
            if (!std.mem.eql(u64, published, derived)) return error.BadHy4EngramVocabTable;
        }
    }
};

pub fn isPrime(v: u64) bool {
    if (v < 2) return false;
    if (v == 2) return true;
    if (v % 2 == 0) return false;
    var d: u64 = 3;
    while (d * d <= v) : (d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

pub fn nthPrimeAfter(start: u64, count: u64) u64 {
    var p = start;
    for (0..count) |_| {
        p += 1;
        while (!isPrime(p)) p += 1;
    }
    return p;
}

fn jsonU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else error.BadHy4ConfigValue,
        else => error.BadHy4ConfigValue,
    };
}

fn jsonU64(v: std.json.Value) !u64 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else error.BadHy4ConfigValue,
        else => error.BadHy4ConfigValue,
    };
}

fn jsonFloat(v: std.json.Value) f32 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        else => 0.0,
    };
}

fn jsonBool(v: std.json.Value) !bool {
    return switch (v) {
        .bool => |b| b,
        else => error.BadHy4ConfigValue,
    };
}

fn optU32(obj: std.json.ObjectMap, key: []const u8) !u32 {
    const v = obj.get(key) orelse return error.IncompleteHy4Config;
    return jsonU32(v);
}

fn optU64(obj: std.json.ObjectMap, key: []const u8) !u64 {
    const v = obj.get(key) orelse return error.IncompleteHy4Config;
    return jsonU64(v);
}

fn optBool(obj: std.json.ObjectMap, key: []const u8) !bool {
    const v = obj.get(key) orelse return error.IncompleteHy4Config;
    return jsonBool(v);
}

fn optF32(obj: std.json.ObjectMap, key: []const u8) !f32 {
    return jsonFloat(obj.get(key) orelse return error.IncompleteHy4Config);
}

fn parseU32List(allocator: std.mem.Allocator, v: std.json.Value) ![]u32 {
    if (v != .array) return error.BadHy4ConfigValue;
    const out = try allocator.alloc(u32, v.array.items.len);
    errdefer allocator.free(out);
    for (v.array.items, 0..) |item, i| out[i] = try jsonU32(item);
    return out;
}

fn parseU64List(allocator: std.mem.Allocator, v: std.json.Value) ![]u64 {
    if (v != .array) return error.BadHy4ConfigValue;
    const out = try allocator.alloc(u64, v.array.items.len);
    errdefer allocator.free(out);
    for (v.array.items, 0..) |item, i| out[i] = try jsonU64(item);
    return out;
}

fn parseRope(d: std.json.ObjectMap, which: []const u8) !RopeParameters {
    const rp_val = d.get("rope_parameters") orelse return error.IncompleteHy4Config;
    if (rp_val != .object) return error.IncompleteHy4Config;
    const sub = rp_val.object.get(which) orelse return error.IncompleteHy4Config;
    if (sub != .object) return error.IncompleteHy4Config;
    const section_val = sub.object.get("mrope_section") orelse return error.BadHy4ConfigValue;
    if (section_val != .array or section_val.array.items.len != 3) return error.BadHy4ConfigValue;
    var section: [3]u32 = undefined;
    for (section_val.array.items, 0..) |item, i| section[i] = try jsonU32(item);
    return .{
        .rope_theta = optF32(sub.object, "rope_theta") catch return error.IncompleteHy4Config,
        .mrope_section = section,
        .mrope_interleaved = try optBool(sub.object, "mrope_interleaved"),
    };
}

/// Parse + validate the released contract shape. Returns an owned config;
/// contract violations and incompleteness arrive as named errors.
pub fn parseConfigFromJson(allocator: std.mem.Allocator, content: []const u8) !Hy4FlashConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.NotHy4FlashConfig;
    const root = parsed.value.object;

    const mt = root.get("model_type") orelse return error.NotHy4FlashConfig;
    if (mt != .string or !std.mem.eql(u8, mt.string, model_type_name)) return error.NotHy4FlashConfig;
    if (root.get("architectures")) |archs| {
        if (archs == .array) {
            var family = false;
            for (archs.array.items) |a| {
                if (a == .string and std.mem.indexOf(u8, a.string, "HYV4Flash") != null) family = true;
            }
            if (!family) return error.NotHy4FlashConfig;
        }
    }

    const tc_val = root.get("text_config") orelse return error.IncompleteHy4Config;
    if (tc_val != .object) return error.IncompleteHy4Config;
    const tc = tc_val.object;
    const vis_val = root.get("vision_config") orelse return error.IncompleteHy4Config;
    if (vis_val != .object) return error.IncompleteHy4Config;
    const vis = vis_val.object;

    // Owned lists first: an IncompleteHy4Config partway through the struct
    // literal must still free what the literal already allocated.
    const engram_layer_ids = try parseU32List(allocator, tc.get("engram_layer_ids") orelse return error.IncompleteHy4Config);
    errdefer allocator.free(engram_layer_ids);
    const engram_vocab_size = try parseU64List(allocator, tc.get("engram_vocab_size") orelse return error.IncompleteHy4Config);
    errdefer allocator.free(engram_vocab_size);
    const dfly_target_index_layer = try parseU32List(allocator, root.get("dfly_target_index_layer") orelse return error.IncompleteHy4Config);
    errdefer allocator.free(dfly_target_index_layer);
    const dfly_target_kv_layers = try parseU32List(allocator, root.get("dfly_target_kv_layers") orelse return error.IncompleteHy4Config);
    errdefer allocator.free(dfly_target_kv_layers);

    var cfg = Hy4FlashConfig{
        .hidden_size = try optU32(tc, "hidden_size"),
        .intermediate_size = try optU32(tc, "intermediate_size"),
        .moe_intermediate_size = try optU32(tc, "moe_intermediate_size"),
        .routed_expert_hidden_size = try optU32(tc, "routed_expert_hidden_size"),
        .num_hidden_layers = try optU32(tc, "num_hidden_layers"),
        .vocab_size = try optU64(tc, "vocab_size"),
        .max_position_embeddings = try optU64(tc, "max_position_embeddings"),
        .q_lora_rank = try optU32(tc, "q_lora_rank"),
        .kv_lora_rank = try optU32(tc, "kv_lora_rank"),
        .num_attention_heads = try optU32(tc, "num_attention_heads"),
        .qk_nope_head_dim = try optU32(tc, "qk_nope_head_dim"),
        .qk_rope_head_dim = try optU32(tc, "qk_rope_head_dim"),
        .v_head_dim = try optU32(tc, "v_head_dim"),
        .swa_num_attention_heads = try optU32(tc, "swa_num_attention_heads"),
        .swa_qk_nope_head_dim = try optU32(tc, "swa_qk_nope_head_dim"),
        .swa_qk_rope_head_dim = try optU32(tc, "swa_qk_rope_head_dim"),
        .swa_v_head_dim = try optU32(tc, "swa_v_head_dim"),
        .sliding_window = try optU32(tc, "sliding_window"),
        .indexer_compress_ratio = try optU32(tc, "compressed_indexer_compress_ratio"),
        .indexer_num_attention_heads = try optU32(tc, "compressed_indexer_num_attention_heads"),
        .indexer_head_dim = try optU32(tc, "compressed_indexer_head_dim"),
        .indexer_group_topk = try optU32(tc, "compressed_indexer_group_topk"),
        .indexer_candidate_topk = try optU32(tc, "compressed_indexer_candidate_topk"),
        .n_routed_experts = try optU32(tc, "n_routed_experts"),
        .num_experts_per_tok = try optU32(tc, "num_experts_per_tok"),
        .n_shared_experts = try optU32(tc, "n_shared_experts"),
        .first_k_dense_replace = try optU32(tc, "first_k_dense_replace"),
        .n_group = try optU32(tc, "n_group"),
        .topk_group = try optU32(tc, "topk_group"),
        .norm_topk_prob = try optBool(tc, "norm_topk_prob"),
        .moe_router_use_sigmoid = try optBool(tc, "moe_router_use_sigmoid"),
        .moe_router_enable_expert_bias = try optBool(tc, "moe_router_enable_expert_bias"),
        .swiglu_limit = optF32(tc, "swiglu_limit") catch return error.IncompleteHy4Config,
        .routed_scaling_factor = optF32(tc, "routed_scaling_factor") catch return error.IncompleteHy4Config,
        .gating_type = blk: {
            const v = try optBoolString(tc, "gating_type");
            if (!std.mem.eql(u8, v, "elementwise")) return error.UnsupportedHy4Variant;
            break :blk .elementwise;
        },
        .gated_mla = try optBool(tc, "gated_mla"),
        .enable_ihc = try optBool(tc, "enable_ihc"),
        .hc_mult = try optU32(tc, "hc_mult"),
        .hc_eps = optF32(tc, "hc_eps") catch return error.IncompleteHy4Config,
        .hc_magnitude = optF32(tc, "hc_magnitude") catch return error.IncompleteHy4Config,
        .rms_norm_eps = optF32(tc, "rms_norm_eps") catch return error.IncompleteHy4Config,
        .rope_sliding = try parseRope(tc, "sliding_attention"),
        .rope_dsa = try parseRope(tc, "deepseek_sparse_attention"),
        .layer_types = undefined,
        .mlp_layer_types = undefined,
        .indexer_types = undefined,
        .engram_layer_ids = engram_layer_ids,
        .engram_max_ngram_size = try optU32(tc, "engram_max_ngram_size"),
        .engram_n_head_per_ngram = try optU32(tc, "engram_n_head_per_ngram"),
        .engram_n_embed_per_ngram = try optU32(tc, "engram_n_embed_per_ngram"),
        .engram_pad_id = try optU64(tc, "engram_pad_id"),
        .engram_seed = try optU64(tc, "engram_seed"),
        .engram_vocab_size = engram_vocab_size,
        .engram_fp8_embedding = try optBool(tc, "engram_fp8_embedding"),
        .engram_vocab_tables = undefined,
        .pad_token_id = try optU64(tc, "pad_token_id"),
        .eos_token_id = try optU64(tc, "eos_token_id"),
        .bos_token_id = try optU64(tc, "bos_token_id"),
        .learnable_sink = try optBool(tc, "learnable_sink"),
        .sandwich_norm = try optBool(tc, "sandwich_norm"),
        .qk_norm = try optBool(tc, "qk_norm"),
        .attention_bias = try optBool(tc, "attention_bias"),
        .tie_word_embeddings = try optBool(tc, "tie_word_embeddings"),
        .use_mla = try optBool(tc, "use_mla"),
        .use_dsa = try optBool(tc, "use_dsa"),
        .use_compressed_indexer = try optBool(tc, "use_compressed_indexer"),
        .vision_out_hidden_size = try optU32(vis, "out_hidden_size"),
        .dfly_num_hidden_layers = try optU32(root, "dfly_num_hidden_layers"),
        .dfly_block_size = try optU32(root, "dfly_block_size"),
        .dfly_intermediate_size = try optU32(root, "dfly_intermediate_size"),
        .dfly_mlp_type = blk: {
            const v = try optBoolString(root, "dfly_mlp_type");
            if (!std.mem.eql(u8, v, "dense")) return error.UnsupportedHy4Variant;
            break :blk .dense;
        },
        .dfly_target_index_topk = try optU32(root, "dfly_target_index_topk"),
        .dfly_target_index_layer = dfly_target_index_layer,
        .dfly_target_kv_layers = dfly_target_kv_layers,
        .dfly_mask_token_id = try optU64(root, "dfly_mask_token_id"),
        .dfly_mtp_fusion = blk: {
            const v = try optBoolString(root, "dfly_mtp_fusion");
            if (!std.mem.eql(u8, v, "fuse012")) return error.UnsupportedHy4Variant;
            break :blk .fuse012;
        },
        .dfly_use_mtp_fuse012 = try optBool(root, "dfly_use_mtp_fuse012"),
        .dfly_enable_hidden_correction = try optBool(root, "dfly_enable_hidden_correction"),
        .dfly_enable_logit_correction = try optBool(root, "dfly_enable_logit_correction"),
        .dfly_logit_correction_rank = if (root.get("dfly_logit_correction_rank")) |v| try jsonU32(v) else 0,
        .dfly_logit_correction_num_slots = if (root.get("dfly_logit_correction_num_slots")) |v| try jsonU32(v) else 0,
        .dfly_enable_confidence_head = try optBool(root, "dfly_enable_confidence_head"),
        .dfly_has_own_lm_head = try optBool(root, "dfly_has_own_lm_head"),
        .dfly_attn_causal = try optBool(root, "dfly_attn_causal"),
        .dfly_sample_from_anchor = try optBool(root, "dfly_sample_from_anchor"),
        .image_token_id = try optU64(root, "image_token_id"),
        .video_token_id = try optU64(root, "video_token_id"),
    };
    const n_layers: usize = cfg.num_hidden_layers;
    cfg.layer_types = try allocator.alloc(AttentionKind, n_layers);
    errdefer allocator.free(cfg.layer_types);
    cfg.mlp_layer_types = try allocator.alloc(MlpKind, n_layers);
    errdefer allocator.free(cfg.mlp_layer_types);
    cfg.indexer_types = try allocator.alloc(IndexerKind, n_layers);
    errdefer allocator.free(cfg.indexer_types);
    try fillKinds(tc, "layer_types", cfg.layer_types);
    try fillKinds(tc, "mlp_layer_types", cfg.mlp_layer_types);
    try fillKinds(tc, "indexer_types", cfg.indexer_types);

    // engram_layer_head_vocab_sizes: {"2": [[order0 heads], [order1 heads]], ...}
    const hv_val = tc.get("engram_layer_head_vocab_sizes") orelse return error.IncompleteHy4Config;
    if (hv_val != .object) return error.IncompleteHy4Config;
    cfg.engram_vocab_tables = try allocator.alloc(VocabTable, hv_val.object.count());
    errdefer allocator.free(cfg.engram_vocab_tables);
    var ti: usize = 0;
    errdefer for (cfg.engram_vocab_tables[0..ti]) |t| allocator.free(t.primes);
    var it = hv_val.object.iterator();
    while (it.next()) |e| : (ti += 1) {
        const layer_id = std.fmt.parseInt(u32, e.key_ptr.*, 10) catch return error.BadHy4EngramVocabTable;
        if (e.value_ptr.* != .array) return error.BadHy4EngramVocabTable;
        var count: usize = 0;
        for (e.value_ptr.array.items) |order| {
            if (order != .array) return error.BadHy4EngramVocabTable;
            count += order.array.items.len;
        }
        const primes = try allocator.alloc(u64, count);
        errdefer allocator.free(primes);
        var pi: usize = 0;
        for (e.value_ptr.array.items) |order| {
            for (order.array.items) |p| {
                primes[pi] = try jsonU64(p);
                pi += 1;
            }
        }
        cfg.engram_vocab_tables[ti] = .{ .layer_id = layer_id, .primes = primes };
    }

    return cfg;
}

fn optBoolString(obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const v = obj.get(key) orelse return error.IncompleteHy4Config;
    if (v != .string) return error.BadHy4ConfigValue;
    return v.string;
}

fn fillKinds(tc: std.json.ObjectMap, comptime key: []const u8, out: anytype) !void {
    const K = @TypeOf(out[0]);
    const v = tc.get(key) orelse return error.IncompleteHy4Config;
    if (v != .array or v.array.items.len != out.len) return error.BadHy4ConfigValue;
    for (v.array.items, 0..) |item, i| {
        if (item != .string) return error.BadHy4ConfigValue;
        out[i] = try K.fromString(item.string);
    }
}

// ─────────────────────────────── tests ───────────────────────────────

const testing = std.testing;

/// The released tencent/Hy4.1-flash config.json, verbatim.
const RELEASED_CONFIG = @embedFile("fixtures/hy4_flash-config.json");

fn parseReleased(allocator: std.mem.Allocator) !Hy4FlashConfig {
    var cfg = try parseConfigFromJson(allocator, RELEASED_CONFIG);
    errdefer cfg.deinit(allocator);
    try cfg.validate();
    try cfg.validateEngramVocabTables(allocator);
    return cfg;
}

/// Splice needle -> replacement in the released config; the needle must occur
/// exactly `expected` times so a test can't silently no-op on a drifted fixture.
fn mutate(allocator: std.mem.Allocator, comptime needle: []const u8, comptime replacement: []const u8, comptime expected: usize) ![]u8 {
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, RELEASED_CONFIG, pos, needle)) |hit| {
        count += 1;
        pos = hit + needle.len;
    }
    try testing.expectEqual(expected, count);
    return try std.mem.replaceOwned(u8, allocator, RELEASED_CONFIG, needle, replacement);
}

fn expectContractError(allocator: std.mem.Allocator, content: []const u8, expected: anyerror) !void {
    var cfg = parseConfigFromJson(allocator, content) catch |err| {
        try testing.expectEqual(expected, err);
        return;
    };
    defer cfg.deinit(allocator);
    cfg.validate() catch |err| {
        try testing.expectEqual(expected, err);
        return;
    };
    cfg.validateEngramVocabTables(allocator) catch |err| {
        try testing.expectEqual(expected, err);
        return;
    };
    return error.TestExpectedError;
}

test "hy4: the released config parses and satisfies the contract" {
    var cfg = try parseReleased(testing.allocator);
    defer cfg.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, 42), cfg.num_hidden_layers);
    try testing.expectEqual(@as(u32, 3072), cfg.hidden_size);
    try testing.expectEqual(@as(u64, 120832), cfg.vocab_size);
    try testing.expectEqual(@as(u64, 1048576), cfg.max_position_embeddings);

    // 12 DSA + 30 sliding: DSA at layer 0, 1, then every 4th.
    var dsa: usize = 0;
    for (cfg.layer_types, 0..) |k, i| {
        if (k == .deepseek_sparse_attention) {
            dsa += 1;
            try testing.expect(i < 2 or i % 4 == 1);
        }
    }
    try testing.expectEqual(@as(usize, 12), dsa);
    for (cfg.indexer_types) |k| try testing.expectEqual(IndexerKind.full, k);

    // Dense MLP only on layer 0 (first_k_dense_replace = 1).
    try testing.expectEqual(@as(u32, 1), cfg.first_k_dense_replace);
    try testing.expectEqual(MlpKind.dense, cfg.mlp_layer_types[0]);
    for (cfg.mlp_layer_types[1..]) |k| try testing.expectEqual(MlpKind.sparse, k);

    // Gated-MLA head shapes per layer kind.
    const dsa_shape = cfg.headShape(0);
    try testing.expectEqual(@as(u32, 32), dsa_shape.heads);
    try testing.expectEqual(@as(u32, 192), dsa_shape.non_rotary);
    try testing.expectEqual(@as(u32, 64), dsa_shape.rotary);
    try testing.expectEqual(@as(u32, 256), dsa_shape.value);
    const swa_shape = cfg.headShape(2);
    try testing.expectEqual(@as(u32, 64), swa_shape.heads);
    try testing.expectEqual(@as(u32, 512), cfg.sliding_window);

    // Compressed indexer: 4 x 512 = 2048 candidates.
    try testing.expectEqual(@as(u32, 4), cfg.indexer_compress_ratio);
    try testing.expectEqual(@as(u32, 512), cfg.indexer_group_topk);
    try testing.expectEqual(@as(u32, 2048), cfg.indexer_candidate_topk);

    // LatentMoE + iHC.
    try testing.expectEqual(@as(u32, 512), cfg.n_routed_experts);
    try testing.expectEqual(@as(u32, 16), cfg.num_experts_per_tok);
    try testing.expectEqual(@as(u32, 1), cfg.n_shared_experts);
    try testing.expectEqual(@as(u32, 1536), cfg.routed_expert_hidden_size);
    try testing.expectEqual(@as(u32, 4), cfg.hc_mult);

    // Engram on one-based layer ids {2,12,22,32} = zero-based {1,11,21,31}.
    try testing.expect(cfg.isEngramLayer(1));
    try testing.expect(cfg.isEngramLayer(11));
    try testing.expect(cfg.isEngramLayer(21));
    try testing.expect(cfg.isEngramLayer(31));
    try testing.expect(!cfg.isEngramLayer(0));
    try testing.expectEqual(@as(u32, 96), cfg.engramHeadWidth());
    try testing.expectEqual(@as(u32, 0), try cfg.engramOrdinal(2));
    try testing.expectEqual(@as(u32, 3), try cfg.engramOrdinal(32));
    try testing.expectError(error.NotAnEngramLayer, cfg.engramOrdinal(1));
    for (cfg.engram_layer_ids) |id| {
        const derived = try cfg.expectedEngramHeadVocabs(testing.allocator, id);
        defer testing.allocator.free(derived);
        var want: u64 = 0;
        for (derived) |p| want += p;
        try testing.expectEqual(want, try cfg.engramRows(id));
    }

    // DFly2.1: 5 draft layers sourcing the last five DSA layers.
    try testing.expectEqual(@as(u32, 5), cfg.dfly_num_hidden_layers);
    try testing.expectEqual(@as(u32, 8), cfg.dfly_block_size);
    try testing.expectEqual(@as(u32, 2048), cfg.dfly_target_index_topk);
    try testing.expectEqualSlices(u32, &.{ 25, 29, 33, 37, 41 }, cfg.dfly_target_index_layer);
    try testing.expectEqual(MtpFusion.fuse012, cfg.dfly_mtp_fusion);
    try testing.expect(cfg.dfly_use_mtp_fuse012);
    try testing.expect(!cfg.dfly_enable_hidden_correction);
    try testing.expect(cfg.dfly_enable_logit_correction);
    try testing.expectEqual(@as(u32, 128), cfg.dfly_logit_correction_rank);
    try testing.expectEqual(@as(u32, 7), cfg.dfly_logit_correction_num_slots);
    try testing.expect(!cfg.dfly_has_own_lm_head);

    try testing.expectEqual(@as(u64, 120120), cfg.image_token_id);
    try testing.expectEqual(@as(u32, 3072), cfg.vision_out_hidden_size);

    // Engram spec feeds EngramHashSpec::init verbatim.
    const spec = try cfg.engramSpec(2);
    try testing.expectEqual(@as(u64, 120832), spec.vocab_size);
    try testing.expectEqual(@as(u32, 3), spec.ngram_size);
    try testing.expectEqual(@as(u32, 16), spec.ngram_heads);
    try testing.expectEqual(@as(u32, 8), spec.heads_per_ngram);
    try testing.expectEqual(@as(u64, 0), spec.ple_seed);
    try testing.expectEqual(@as(u64, 10312000), spec.ngram_vocab_size_base);
}

test "hy4: published engram vocab tables equal the nth_prime_after chain" {
    var cfg = try parseReleased(testing.allocator);
    defer cfg.deinit(testing.allocator);
    // Layer id 2 is ordinal 0: the first 16 primes after base 10312000.
    const derived = try cfg.expectedEngramHeadVocabs(testing.allocator, 2);
    defer testing.allocator.free(derived);
    try testing.expectEqual(@as(u64, 10312007), derived[0]);
    try testing.expectEqual(@as(u64, 10312259), derived[15]);
}

test "hy4: model_type and architectures gate the family" {
    const a = try mutate(testing.allocator, "\"model_type\": \"hy_v4_flash\",\n  \"processor_class\"", "\"model_type\": \"hy_v4\",\n  \"processor_class\"", 1);
    defer testing.allocator.free(a);
    try expectContractError(testing.allocator, a, error.NotHy4FlashConfig);

    const b = try mutate(testing.allocator, "\"HYV4FlashForConditionalGeneration\"", "\"LlamaForCausalLM\"", 1);
    defer testing.allocator.free(b);
    try expectContractError(testing.allocator, b, error.NotHy4FlashConfig);
}

test "hy4: divergent checkpoints refuse by name" {
    // dense/sparse boundary disagrees with first_k_dense_replace
    const mlp = try mutate(testing.allocator, "\"first_k_dense_replace\": 1", "\"first_k_dense_replace\": 2", 1);
    defer testing.allocator.free(mlp);
    try expectContractError(testing.allocator, mlp, error.BadHy4MlpTable);

    // unknown indexer kind
    const idx = try mutate(testing.allocator, "\"indexer_types\": [\n      \"full\",", "\"indexer_types\": [\n      \"partial\",", 1);
    defer testing.allocator.free(idx);
    try expectContractError(testing.allocator, idx, error.UnknownHy4IndexerType);

    // dfly index source must be a DSA layer; 26 is sliding
    const dfly = try mutate(testing.allocator, "\"dfly_target_index_layer\": [\n    25,", "\"dfly_target_index_layer\": [\n    26,", 1);
    defer testing.allocator.free(dfly);
    try expectContractError(testing.allocator, dfly, error.BadHy4DraftGeometry);

    // one-based engram ids must stay within the trunk
    const engram = try mutate(testing.allocator, "      22,\n      32\n    ],\n    \"engram_max_ngram_size\"", "      22,\n      43\n    ],\n    \"engram_max_ngram_size\"", 1);
    defer testing.allocator.free(engram);
    try expectContractError(testing.allocator, engram, error.BadHy4EngramGeometry);

    // a tampered prime (10312007 -> 10312008 is composite) breaks the chain check
    const vocab = try mutate(testing.allocator, "          10312007,", "          10312008,", 1);
    defer testing.allocator.free(vocab);
    try expectContractError(testing.allocator, vocab, error.BadHy4EngramVocabTable);

    // a valid prime in the wrong slot still breaks the chain check
    const swap = try mutate(testing.allocator, "          10312007,", "          10312021,", 1);
    defer testing.allocator.free(swap);
    try expectContractError(testing.allocator, swap, error.BadHy4EngramVocabTable);

    // the released flags are load-bearing: tied embeddings refuse by name
    const tie = try mutate(testing.allocator, "\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true", 1);
    defer testing.allocator.free(tie);
    try expectContractError(testing.allocator, tie, error.UnsupportedHy4Variant);
}

test "hy4: a missing contract field is IncompleteHy4Config, not a crash" {
    const j = try mutate(testing.allocator, "    \"engram_max_ngram_size\": 3,\n", "", 1);
    defer testing.allocator.free(j);
    var cfg = parseConfigFromJson(testing.allocator, j) catch |err| {
        try testing.expectEqual(error.IncompleteHy4Config, err);
        return;
    };
    cfg.deinit(testing.allocator);
    return error.TestExpectedError;
}

test "hy4: nth_prime_after reproduces the published chain" {
    try testing.expect(isPrime(10312007));
    try testing.expect(!isPrime(10312008));
    try testing.expectEqual(@as(u64, 10312007), nthPrimeAfter(10311999, 1));
    // ordinal 3's first head = 49th prime after the base (48 skipped + 1).
    try testing.expectEqual(@as(u64, 10312909), nthPrimeAfter(10311999, 49));
}
