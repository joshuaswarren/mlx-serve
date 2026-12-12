//! CPU-side load state (config, tokenizer, chat config) built off the inference thread.

const std = @import("std");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const gen_mod = @import("../media_jobs/gen.zig");
const model_mod = @import("../../sdk/config/model.zig");
const chat_mod = @import("../chat/chat.zig");
const model_discovery = @import("discovery.zig");
const gguf_meta = @import("../../sdk/quant/gguf/engine_pick.zig");
const gguf_core = @import("../../sdk/quant/gguf/gguf.zig");
const gguf_doc = @import("../../sdk/quant/gguf/meta.zig");
const tokenizer_load = @import("../../sdk/tokenizer/load.zig");
const mlx_gguf = @import("../../sdk/quant/gguf/claim.zig");
const log = @import("../../sdk/util/log.zig");
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;

const GgufRoute = @import("../../sdk/quant/gguf/engine_pick.zig").Route;

/// Plan 05 Phase D: pre-loaded CPU state bundle. Built by the conn thread
/// (CPU only — file I/O + parse, no mlx) ahead of posting a LoadRequest.
/// Ownership transfers to the entry on successful load; on failure the
/// conn thread frees via `freeCpuState`. `gguf` (when set) stays owned by
/// the conn thread either way.
pub const CpuState = struct {
    config: *ModelConfig,
    tok: *Tokenizer,
    chat_config: *ChatConfig,
    /// Non-null when the model is a GGUF served by an embedded engine
    /// (issue #59: discovered/pulled GGUF dirs cold-load on demand).
    gguf: ?GgufRoute = null,
    /// A GGUF's host tokenizer, rebuilt from the file's own metadata: the
    /// stub in `tok` stays untouched, while `encodeText` prefers this —
    /// ~40x llama.cpp's C tokenizer. Null when the metadata doesn't carry
    /// one the SDK reads.
    tok_fast: ?*Tokenizer = null,
};

/// Phase D: parse config.json, tokenizer, and chat config from `model_dir`
/// into heap pointers ready to hand off to `LoadRequest`. Mirrors the
/// pre-load that main.zig does for the startup model in serve mode.
///
/// Errdefer pattern: for each `try ... else error`, the `deinit` errdefer
/// is registered AFTER the successful init so a downstream failure doesn't
/// call deinit on uninitialized memory. `ModelConfig.deinit` frees the config's
/// one owned field; `allocator.destroy` alone would leak it.
/// `gguf_engine` (the model's engine setting) forces a GGUF's embedded engine over its header and src/sdk/quant/gguf.
pub fn preloadCpuState(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, gguf_ctx_size: u32, gguf_engine: ?gguf_meta.Engine) !CpuState {
    // GGUF first — mirrors `--model` routing in main.zig, where isGgufPath
    // is checked before any config.json read ("GGUF files bypass the MLX
    // dispatch entirely"). The embedded engine owns the real tokenizer +
    // chat template, so the CPU state is a stub, like the media path below.
    const mlx_gguf_path = if (gguf_engine == null) mlx_gguf.servablePath(io, allocator, model_dir) else null;
    defer if (mlx_gguf_path) |p| allocator.free(p);
    if (mlx_gguf_path == null and model_discovery.isGgufModelPath(io, model_dir)) {
        return preloadGgufCpuState(allocator, io, model_dir, gguf_ctx_size, gguf_engine);
    }

    // Media model (image/audio/video): the engine owns the real tokenizer +
    // forward path, so we hand the inference thread a minimal stub instead of
    // parsing a transformer-shaped config (which would fail on a flux2/
    // qwen3_tts/AudioVideo config.json). The gen load arm dispatches off the
    // stub's `model_type`.
    if (gen_mod.detectModality(io, allocator, model_dir)) |modality| {
        const stub = try gen_mod.buildStubCpuState(allocator, modality);
        return .{ .config = stub.config, .tok = stub.tok, .chat_config = stub.chat_config };
    }
    // A media-typed dir that FAILED its marker check must not fall through to
    // the text path below: it would glob whatever safetensors are present and
    // die on the first missing weight. Refuse by name instead (#144 flow).
    if (gen_mod.incompleteMediaDir(io, allocator, model_dir)) {
        return error.IncompleteMediaPack;
    }
    return preloadTextCpuState(allocator, io, model_dir);
}

fn preloadTextCpuState(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !CpuState {
    const config = try allocator.create(ModelConfig);
    errdefer allocator.destroy(config);
    // An engine plugin's model is never a built-in plugin's to refuse.
    config.* = if (@import("../plugins/loader.zig").engineServes(model_dir)) try model_mod.parseConfigLegacy(io, allocator, model_dir) else try model_mod.parseConfig(io, allocator, model_dir);

    const tok = try allocator.create(Tokenizer);
    errdefer allocator.destroy(tok);
    tok.* = try tokenizer_mod.loadTokenizerAny(io, allocator, model_dir);
    errdefer tok.deinit();

    const cc = try allocator.create(ChatConfig);
    errdefer allocator.destroy(cc);
    cc.* = try chat_mod.loadChatConfig(io, allocator, model_dir);
    errdefer cc.deinit();

    config.applyTokenizer(tok, cc.eos_token);
    if (config.radio_vision) cc.video_placeholder = "<img>";
    cc.media_ids = config.mediaPlaceholderIds();

    return .{ .config = config, .tok = tok, .chat_config = cc };
}

/// Frees the three CPU-state pointers. Does NOT free `s.gguf` — the
/// resolved .gguf path is borrowed by the LoadRequest until `done` and is
/// freed by ensureLoaded's own defer on both success and failure paths
/// (on success the three pointers transfer to the entry, so this function
/// is skipped, but the path must still be released).
pub fn freeCpuState(allocator: std.mem.Allocator, s: *CpuState) void {
    s.config.deinit(allocator);
    allocator.destroy(s.config);
    s.tok.deinit();
    allocator.destroy(s.tok);
    if (s.tok_fast) |t| {
        t.deinit();
        allocator.destroy(t);
    }
    s.chat_config.deinit();
    allocator.destroy(s.chat_config);
}

/// GGUF cold-load preload: resolve the actual .gguf file and build the stub CPU state.
fn preloadGgufCpuState(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, ctx_size: u32, forced: ?gguf_meta.Engine) !CpuState {
    const gguf_path = model_discovery.resolveGgufFile(io, allocator, model_dir) catch |err| {
        model_discovery.logResolveGgufError(model_dir, err);
        return err;
    };
    errdefer allocator.free(gguf_path);

    const engine = forced orelse .llama;
    var state = try buildGgufStubCpuState(allocator, engine, ctx_size);
    state.gguf = .{ .path = gguf_path, .engine = engine };
    state.tok_fast = ggufHostTokenizer(allocator, io, gguf_path);
    return state;
}

/// The host tokenizer a GGUF's `tokenizer.ggml.*` metadata rebuilds — the
/// same document `claim.zig`'s `.tokenizer` sidecar synthesizes. Any failure
/// (no vocab keys, a kind the SDK doesn't read) keeps the engine path: null.
pub fn ggufHostTokenizer(allocator: std.mem.Allocator, io: std.Io, gguf_path: []const u8) ?*Tokenizer {
    var f = gguf_core.File.open(allocator, gguf_path) catch return null;
    defer f.deinit();
    const json = gguf_doc.tokenizerJson(allocator, &f) catch return null;
    defer allocator.free(json);
    const tok = tokenizer_load.parseTokenizerContent(io, allocator, json) catch return null;
    const owned = allocator.create(Tokenizer) catch return null;
    owned.* = tok;
    return owned;
}

/// Stub CPU state for a GGUF: the engine owns the real tokenizer and template (llama.cpp's is adopted at load), so
/// only `model_type` (echoed in /v1/models) and the context matter. `ctx_size` is the one asked for (0 = the
/// engine's own); the engine's answer replaces it at load.
pub fn buildGgufStubCpuState(allocator: std.mem.Allocator, engine: gguf_meta.Engine, ctx_size: u32) !CpuState {
    const config = try allocator.create(ModelConfig);
    errdefer allocator.destroy(config);
    config.* = switch (engine) {
        .llama => ModelConfig{
            .model_type = "gguf",
            .weight_prefix = "model",
            .head_dim = 128,
            .max_position_embeddings = ctx_size,
            .is_encoder_only = false,
        },
    };

    const tok = try allocator.create(Tokenizer);
    errdefer allocator.destroy(tok);
    var byte_map: [256]u21 = undefined;
    for (0..256) |b| byte_map[b] = @intCast(b);
    tok.* = .{
        .vocab = std.StringHashMap(u32).init(allocator),
        .id_to_token = std.AutoHashMap(u32, []const u8).init(allocator),
        .merge_ranks = @TypeOf(tok.merge_ranks).init(allocator),
        .allocator = allocator,
        .special_tokens = std.StringHashMap(u32).init(allocator),
        .tok_type = .byte_level_bpe,
        .byte_to_unicode = byte_map,
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
        .bos_id = null,
        .eos_id = null,
        .string_slab = null,
    };
    errdefer tok.deinit();

    const cc = try allocator.create(ChatConfig);
    errdefer allocator.destroy(cc);
    cc.* = .{
        .chat_template = try allocator.dupe(u8, ""),
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = allocator,
    };

    return .{ .config = config, .tok = tok, .chat_config = cc };
}

test "buildGgufStubCpuState: the stub names its model_type and carries the context asked for" {
    const a = std.testing.allocator;
    var s = try buildGgufStubCpuState(a, .llama, 0);
    defer freeCpuState(a, &s);
    try std.testing.expectEqualStrings("gguf", s.config.model_type);
    try std.testing.expectEqual(@as(u32, 0), s.config.max_position_embeddings);
    try std.testing.expect(s.gguf == null); // the route is attached by preloadGgufCpuState
    try std.testing.expectEqual(@as(usize, 0), s.chat_config.chat_template.len);
}


test "preloadGgufCpuState: the host tokenizer comes from the GGUF's own metadata; the stub stays the stub" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const engine_pick = @import("../../sdk/quant/gguf/engine_pick.zig");

    // A minimal GGUF with a complete `tokenizer.ggml.*` set: two CONTROL
    // specials (ids 0-1) over a byte-level-BPE vocab in Inkling's shape
    // (`ignore_merges`: a pretokenized word looks itself up whole).
    const tokens = [_][]const u8{ "<s>", "</s>", "t", "he", "the", "x" };
    const types = [_]i32{ 3, 3, 1, 1, 1, 1 };
    const bytes = try engine_pick.buildHeader(a, &.{
        .{ .key = "general.architecture", .value = .{ .str = "inkling2_loop" } },
        .{ .key = "inkling2_loop.context_length", .value = .{ .u32_v = 4096 } },
        .{ .key = "tokenizer.ggml.model", .value = .{ .str = "gpt2" } },
        .{ .key = "tokenizer.ggml.pre", .value = .{ .str = "inkling2" } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .str_array = &tokens } },
        .{ .key = "tokenizer.ggml.merges", .value = .{ .str_array = &[_][]const u8{"t he"} } },
        .{ .key = "tokenizer.ggml.token_type", .value = .{ .i32_array = &types } },
        .{ .key = "tokenizer.ggml.bos_token_id", .value = .{ .u32_v = 0 } },
        .{ .key = "tokenizer.ggml.eos_token_id", .value = .{ .u32_v = 1 } },
    });
    defer a.free(bytes);
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/m.gguf", .data = bytes });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const dir = try std.fmt.allocPrint(a, "{s}/pack", .{path_buf[0..root_len]});
    defer a.free(dir);

    var s = try preloadGgufCpuState(a, io, dir, 0, null);
    defer {
        a.free(s.gguf.?.path);
        freeCpuState(a, &s);
    }
    try std.testing.expect(s.gguf != null);

    // `tok` stays the stub — every reader that predates the fast path keeps
    // its semantics.
    try std.testing.expectEqual(@as(usize, 0), s.tok.vocab.count());
    // `tok_fast` is the real vocabulary, rebuilt from the file's metadata.
    const fast = s.tok_fast orelse return error.MissingHostTokenizer;
    const ids = try fast.encode(a, "the");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{4}, ids);
    // The specials came over as added_tokens, marked in special_tokens.
    try std.testing.expectEqual(@as(u32, 0), fast.special_tokens.get("<s>").?);
}
