// armlfm3.cpp - GGUF -> AF3 converter
// SPDX-License-Identifier: MIT
//
// Usage: armlfm-convert -i model.gguf -o model.af3 [options]
#include "../src/common.h"
#include "../src/gguf.h"
#include "../src/quant.h"
#include "../src/format.h"
#include "../src/json.h"
#include "../src/tokenizer.h"

#include <map>
#include <unordered_map>

using namespace af3;

static void usage(const char * prog) {
    fprintf(stderr,
        "armlfm-convert - convert a GGUF LFM3 model to the AF3 format\n"
        "\n"
        "Usage: %s -i INPUT.gguf -o OUTPUT.af3 [options]\n"
        "\n"
        "Options:\n"
        "  -i, --input PATH        source GGUF file (QAD Q4_0 recommended)\n"
        "  -o, --output PATH       destination AF3 file\n"
        "  --linear-type TYPE      dtype for 2D linear weights: q4g (default), q8g, f32\n"
        "  --embd-type TYPE        dtype for token_embd.weight: q8g (default), q4g, f32\n"
        "  --head-type TYPE        dtype for a separate output.weight (default = embd type)\n"
        "  --all-type TYPE         force this dtype for every 2D weight tensor\n"
        "  --list                  list source tensors and exit\n"
        "  --dry-run               convert and report stats without writing\n"
        "  -q, --quiet             less output\n"
        "  -v, --verbose           more output\n"
        "  -h, --help              show this help\n",
        prog);
}

// ---------------------------------------------------------------------------
// GPT-2 byte <-> unicode mapping (used by the byte-level BPE vocab)
// ---------------------------------------------------------------------------
struct ByteUnicode {
    std::unordered_map<u32, u8> cp_to_byte;

    ByteUnicode() {
        // same algorithm as GPT-2 bytes_to_unicode()
        std::vector<int> printable;
        for (int b = 33; b <= 126; b++) printable.push_back(b);
        for (int b = 161; b <= 172; b++) printable.push_back(b);
        for (int b = 174; b <= 255; b++) printable.push_back(b);
        std::vector<int> bs = printable;
        std::vector<int> cs = printable;
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            if (std::find(printable.begin(), printable.end(), b) == printable.end()) {
                bs.push_back(b);
                cs.push_back(256 + extra);
                extra++;
            }
        }
        for (size_t i = 0; i < bs.size(); i++) cp_to_byte[(u32)cs[i]] = (u8)bs[i];
    }

    // decode a GPT-2 byte-unicode string into raw bytes
    std::string decode(const std::string & s) const {
        std::string out;
        size_t i = 0;
        while (i < s.size()) {
            u8 c = (u8)s[i];
            u32 cp = c;
            int len = 1;
            if (c >= 0xF0) { len = 4; cp = c & 0x07; }
            else if (c >= 0xE0) { len = 3; cp = c & 0x0F; }
            else if (c >= 0xC0) { len = 2; cp = c & 0x1F; }
            for (int k = 1; k < len; k++) cp = (cp << 6) | ((u8)s[i + k] & 0x3F);
            auto it = cp_to_byte.find(cp);
            if (it != cp_to_byte.end()) {
                out.push_back((char)it->second);
            } else {
                // pass through as UTF-8 (should not happen for valid byte-level vocabs)
                out.append(s, i, len);
            }
            i += len;
        }
        return out;
    }
};

static GgufKV * find_kv(GgufReader & g, const std::string & key) {
    for (auto & kv : const_cast<std::vector<std::pair<std::string, GgufKV>> &>(g.kvs())) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

static u64 get_u64(GgufReader & g, const std::string & key, u64 def, bool required = true) {
    GgufKV * v = find_kv(g, key);
    if (!v) {
        AF3_CHECK(!required, "missing required key '%s'", key.c_str());
        return def;
    }
    return v->as_u64();
}

static double get_f64(GgufReader & g, const std::string & key, double def, bool required = true) {
    GgufKV * v = find_kv(g, key);
    if (!v) {
        AF3_CHECK(!required, "missing required key '%s'", key.c_str());
        return def;
    }
    return v->as_f64();
}

static std::string get_str(GgufReader & g, const std::string & key, const std::string & def, bool required = true) {
    GgufKV * v = find_kv(g, key);
    if (!v) {
        AF3_CHECK(!required, "missing required key '%s'", key.c_str());
        return def;
    }
    return v->as_str();
}

int main(int argc, char ** argv) {
    std::string in_path, out_path;
    std::string linear_type = "q4g", embd_type = "q8g", head_type = "";
    bool do_list = false, dry_run = false, force_all = false;
    std::string all_type;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            AF3_CHECK(i + 1 < argc, "missing argument for %s", a.c_str());
            return argv[++i];
        };
        try {
            if (a == "-i" || a == "--input") in_path = next();
            else if (a == "-o" || a == "--output") out_path = next();
            else if (a == "--linear-type") linear_type = next();
            else if (a == "--embd-type") embd_type = next();
            else if (a == "--head-type") head_type = next();
            else if (a == "--all-type") { all_type = next(); force_all = true; }
            else if (a == "--list") do_list = true;
            else if (a == "--dry-run") dry_run = true;
            else if (a == "-q" || a == "--quiet") g_log_level = 0;
            else if (a == "-v" || a == "--verbose") g_log_level = 2;
            else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
            else { fprintf(stderr, "unknown argument: %s\n", a.c_str()); usage(argv[0]); return 1; }
        } catch (const std::exception & e) {
            fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
    }
    if (in_path.empty() || (out_path.empty() && !do_list && !dry_run)) {
        usage(argv[0]);
        return 1;
    }
    if (head_type.empty()) head_type = embd_type;

    try {
        Af3Dtype dt_linear, dt_embd, dt_head, dt_all;
        AF3_CHECK(af3_dtype_from_name(linear_type, dt_linear), "bad --linear-type '%s'", linear_type.c_str());
        AF3_CHECK(af3_dtype_from_name(embd_type, dt_embd), "bad --embd-type '%s'", embd_type.c_str());
        AF3_CHECK(af3_dtype_from_name(head_type, dt_head), "bad --head-type '%s'", head_type.c_str());
        if (force_all) AF3_CHECK(af3_dtype_from_name(all_type, dt_all), "bad --all-type '%s'", all_type.c_str());
        AF3_CHECK(dt_linear != Af3Dtype::F16 && dt_embd != Af3Dtype::F16, "f16 weights are not supported");

        GgufReader g;
        g.open(in_path);
        AF3_LOG_INFO("gguf: %s (%u, %zu tensors, %zu kv)\n", in_path.c_str(), g.version(),
                     g.tensors().size(), g.kvs().size());

        if (do_list) {
            for (auto & t : g.tensors()) {
                printf("%-40s %-6s [", t.name.c_str(), ggml_type_name(t.type));
                for (size_t d = 0; d < t.dims.size(); d++) printf("%s%llu", d ? ", " : "", (unsigned long long)t.dims[d]);
                printf("] %llu bytes\n", (unsigned long long)t.n_bytes);
            }
            return 0;
        }

        std::string arch = get_str(g, "general.architecture", "");
        AF3_CHECK(arch == "lfm3", "unsupported architecture '%s' (expected 'lfm3')", arch.c_str());

        // ---- architecture parameters ----
        u64 n_layers = get_u64(g, "lfm3.block_count", 0);
        u64 n_embd = get_u64(g, "lfm3.embedding_length", 0);
        u64 n_ff = get_u64(g, "lfm3.feed_forward_length", 0);
        u64 n_head = get_u64(g, "lfm3.attention.head_count", 0);
        u64 head_dim = get_u64(g, "lfm3.attention.key_length", 0, false);
        if (head_dim == 0) head_dim = n_embd / n_head;
        u64 n_vocab = 0;
        {
            GgufKV * toks = find_kv(g, "tokenizer.ggml.tokens");
            AF3_CHECK(toks && toks->kind == GgufKV::ARR, "missing tokenizer.ggml.tokens");
            n_vocab = toks->sarr.size();
        }
        double rms_eps = get_f64(g, "lfm3.attention.layer_norm_rms_epsilon", 1e-5);
        double rope_theta = get_f64(g, "lfm3.rope.freq_base", 1000000.0);
        double rope_theta_swa = get_f64(g, "lfm3.rope.freq_base_swa", rope_theta, false);
        u64 swa_window = get_u64(g, "lfm3.attention.sliding_window", 0, false);
        u64 ctx_len = get_u64(g, "lfm3.context_length", 0, false);
        u64 l_cache = get_u64(g, "lfm3.shortconv.l_cache", 0, false);

        GgufKV * kv_heads = find_kv(g, "lfm3.attention.head_count_kv");
        AF3_CHECK(kv_heads && kv_heads->kind == GgufKV::ARR, "missing lfm3.attention.head_count_kv");
        std::vector<u64> layer_kv;
        for (i64 v : kv_heads->int_array()) layer_kv.push_back((u64)v);
        AF3_CHECK(layer_kv.size() == n_layers, "head_count_kv has %zu entries, expected %llu",
                  layer_kv.size(), (unsigned long long)n_layers);

        GgufKV * kv_swa = find_kv(g, "lfm3.attention.sliding_window_pattern");
        std::vector<u64> layer_swa(n_layers, 0);
        if (kv_swa) {
            std::vector<i64> swa_ints = kv_swa->int_array();
            AF3_CHECK(kv_swa->kind == GgufKV::ARR && swa_ints.size() == n_layers,
                      "bad sliding_window_pattern");
            for (u64 i = 0; i < n_layers; i++) layer_swa[i] = (u64)(swa_ints[i] != 0);
        }

        AF3_LOG_INFO("arch: lfm3 layers=%llu embd=%llu ff=%llu heads=%llu head_dim=%llu vocab=%llu\n",
                     (unsigned long long)n_layers, (unsigned long long)n_embd, (unsigned long long)n_ff,
                     (unsigned long long)n_head, (unsigned long long)head_dim, (unsigned long long)n_vocab);
        AF3_LOG_INFO("      eps=%g rope=%g swa_rope=%g window=%llu l_cache=%llu\n",
                     rms_eps, rope_theta, rope_theta_swa, (unsigned long long)swa_window,
                     (unsigned long long)l_cache);

        // ---- tokenizer ----
        ByteUnicode bu;
        TokenizerData tok;
        {
            GgufKV * toks = find_kv(g, "tokenizer.ggml.tokens");
            GgufKV * types = find_kv(g, "tokenizer.ggml.token_type");
            GgufKV * merges = find_kv(g, "tokenizer.ggml.merges");
            std::vector<i64> type_ints;
            if (types) type_ints = types->int_array();
            AF3_CHECK(types && types->kind == GgufKV::ARR && type_ints.size() == n_vocab, "bad token_type");
            AF3_CHECK(merges && merges->kind == GgufKV::ARR, "missing merges");
            tok.tokens.resize(n_vocab);
            tok.types.resize(n_vocab);
            std::unordered_map<std::string, u32> tok_ids;
            tok_ids.reserve(n_vocab * 2);
            for (u64 i = 0; i < n_vocab; i++) {
                tok.tokens[i] = bu.decode(toks->sarr[i]);
                tok.types[i] = (u8)type_ints[i];
                tok_ids.emplace(tok.tokens[i], (u32)i);
            }
            AF3_LOG_INFO("tokenizer: %llu tokens, %zu merges\n", (unsigned long long)n_vocab, merges->sarr.size());
            u32 prev_rank_ok = 0;
            for (const auto & m : merges->sarr) {
                size_t sp = m.find(' ');
                AF3_CHECK(sp != std::string::npos && sp > 0 && sp + 1 < m.size(), "bad merge string");
                std::string a = bu.decode(m.substr(0, sp));
                std::string b = bu.decode(m.substr(sp + 1));
                auto ia = tok_ids.find(a);
                auto ib = tok_ids.find(b);
                AF3_CHECK(ia != tok_ids.end(), "merge piece not in vocab");
                AF3_CHECK(ib != tok_ids.end(), "merge piece not in vocab");
                AF3_CHECK(tok_ids.count(a + b) != 0, "merge result not in vocab");
                tok.merges.push_back(ia->second);
                tok.merges.push_back(ib->second);
                prev_rank_ok++;
            }
            (void)prev_rank_ok;
            tok.bos = (u32)get_u64(g, "tokenizer.ggml.bos_token_id", 0, false);
            tok.eos = (u32)get_u64(g, "tokenizer.ggml.eos_token_id", 0, false);
            tok.pad = (u32)get_u64(g, "tokenizer.ggml.padding_token_id", 0, false);
            tok.add_bos = get_u64(g, "tokenizer.ggml.add_bos_token", 0, false) != 0;
        }

        // ---- tensors ----
        struct ConvJob {
            const GgufTensorInfo * info;
            Af3Dtype dtype;
            bool transpose = false;  // shortconv depthwise kernel: gguf [n_embd][l_cache] -> af3 [l_cache][n_embd]
        };
        std::vector<ConvJob> jobs;
        bool have_output = g.find_tensor("output.weight") != nullptr;
        bool has_rope_freqs = false;
        for (const auto & t : g.tensors()) {
            // rope_freqs.weight (per-pair RoPE frequency divisors) is kept as F32:
            // LFM3 uses 1.0 for the first half of the pairs and 1e30 to disable the rest.
            ConvJob j;
            j.info = &t;
            bool is_2d = t.dims.size() == 2;
            bool is_shortconv_kernel = t.name.find(".shortconv.conv.weight") != std::string::npos;
            if (is_shortconv_kernel) {
                j.dtype = Af3Dtype::F32;
                j.transpose = true;
            } else if (force_all && is_2d && t.name.find("shortconv.conv") == std::string::npos) {
                j.dtype = dt_all;
            } else if (t.name == "token_embd.weight") {
                j.dtype = dt_embd;
            } else if (t.name == "output.weight") {
                j.dtype = dt_head;
            } else if (is_2d) {
                j.dtype = dt_linear;
            } else {
                j.dtype = Af3Dtype::F32;
            }
            if (j.dtype == Af3Dtype::Q4G || j.dtype == Af3Dtype::Q8G) {
                AF3_CHECK(t.dims.size() == 2, "tensor '%s' must be 2D for quantization", t.name.c_str());
                AF3_CHECK(t.dims[0] % AF3_GROUP == 0, "tensor '%s' inner dim %llu not a multiple of %llu",
                          t.name.c_str(), (unsigned long long)t.dims[0], (unsigned long long)AF3_GROUP);
                AF3_CHECK(t.dims[0] >= 256, "tensor '%s' inner dim %llu too small for AF3 row layout",
                          t.name.c_str(), (unsigned long long)t.dims[0]);
            }
            if (j.dtype == Af3Dtype::F32 || j.dtype == Af3Dtype::Q4G || j.dtype == Af3Dtype::Q8G) {
                AF3_CHECK(t.type == GgmlType::Q4_0 || t.type == GgmlType::Q5_0 || t.type == GgmlType::Q8_0 ||
                          t.type == GgmlType::Q6_K || t.type == GgmlType::F32 || t.type == GgmlType::F16 ||
                          t.type == GgmlType::BF16,
                          "unsupported source tensor type %s for '%s'", ggml_type_name(t.type), t.name.c_str());
            }
            jobs.push_back(j);
            (void)have_output;
        }

        // ---- config JSON ----
        Json cfg = Json::object();
        cfg.set("format", "af3");
        cfg.set("version", (int)AF3_VERSION);
        cfg.set("arch", arch);
        cfg.set("name", get_str(g, "general.name", "LFM3", false));
        cfg.set("n_layers", (i64)n_layers);
        cfg.set("n_embd", (i64)n_embd);
        cfg.set("n_ff", (i64)n_ff);
        cfg.set("n_head", (i64)n_head);
        cfg.set("head_dim", (i64)head_dim);
        cfg.set("n_vocab", (i64)n_vocab);
        cfg.set("rms_eps", rms_eps);
        cfg.set("rope_theta", rope_theta);
        cfg.set("rope_theta_swa", rope_theta_swa);
        cfg.set("sliding_window", (i64)swa_window);
        cfg.set("context_length", (i64)ctx_len);
        cfg.set("shortconv_l_cache", (i64)l_cache);
        cfg.set("tied_embeddings", !have_output);
        cfg.set("bos_token_id", (i64)tok.bos);
        cfg.set("eos_token_id", (i64)tok.eos);
        cfg.set("pad_token_id", (i64)tok.pad);
        cfg.set("add_bos_token", tok.add_bos);
        Json jkv = Json::array();
        for (u64 v : layer_kv) jkv.push((i64)v);
        cfg.set("layer_kv_heads", jkv);
        Json jswa = Json::array();
        for (u64 v : layer_swa) jswa.push((i64)v);
        cfg.set("layer_swa", jswa);
        cfg.set("quant", [&]() { Json q = Json::object(); q.set("linear", af3_dtype_name(dt_linear));
                                 q.set("embd", af3_dtype_name(dt_embd)); q.set("head", af3_dtype_name(dt_head)); return q; }());
        (void)has_rope_freqs;

        Af3Writer writer;
        if (!dry_run) {
            writer.begin(out_path);
            writer.set_config(cfg);
            writer.set_tokenizer(tok.serialize());
        }

        // ---- conversion ----
        // stats
        u64 src_bytes_total = 0, dst_bytes_total = 0;
        u64 elems_by_dtype[4] = {0, 0, 0, 0};
        std::map<std::string, u64> dst_size_by_dtype;
        std::vector<float> row_f, row_q;
        std::vector<u8> out_buf;
        u64 n_done = 0;

        for (const auto & j : jobs) {
            const GgufTensorInfo & t = *j.info;
            u64 inner = t.dims[0];
            u64 outer = t.dims.size() >= 2 ? t.dims[1] : 1;
            u64 total_elems = inner * outer;
            dst_bytes_total += 0; // filled below

            // source row format
            u64 src_block_elems = 1, src_block_bytes = 0;
            ggml_type_block(t.type, src_block_elems, src_block_bytes);

            std::vector<u64> dst_dims;
            if (j.transpose) {
                // gguf ne = [taps, channels] -> af3 dims = [rows=taps, cols=channels]
                dst_dims = {t.dims[0], t.dims[1]};
            } else if (t.dims.size() == 2) {
                // gguf ne = [cols(input), rows(output)] -> af3 dims = [rows, cols]
                dst_dims = {t.dims[1], t.dims[0]};
            } else {
                dst_dims = t.dims;
            }

            u64 out_bytes;
            if (j.transpose) {
                // F32: read as [inner=taps][outer=channels] element (tap, ch) at ch*inner + tap
                // write as [outer? ] -> we want af3 [dims: taps, channels] with channels contiguous per tap:
                // af3 layout row = tap, cols = channel  => data[tap * channels + ch]
                out_bytes = total_elems * 4;
                out_buf.resize(out_bytes);
                row_f.resize(total_elems);
                if (t.type == GgmlType::F32) {
                    memcpy(row_f.data(), g.tensor_data(t), total_elems * 4);
                } else {
                    AF3_CHECK(false, "expected F32 shortconv kernel for '%s'", t.name.c_str());
                }
                float * dst = (float *)out_buf.data();
                u64 taps = t.dims[0], ch = t.dims[1];
                for (u64 tap = 0; tap < taps; tap++)
                    for (u64 c = 0; c < ch; c++)
                        dst[tap * ch + c] = row_f[c * taps + tap];
            } else if (j.dtype == Af3Dtype::F32) {
                out_bytes = total_elems * 4;
                out_buf.resize(out_bytes);
                float * dst = (float *)out_buf.data();
                if (t.type == GgmlType::F32) {
                    memcpy(dst, g.tensor_data(t), out_bytes);
                } else if (t.type == GgmlType::F16) {
                    dequant_row_f16(g.tensor_data(t), total_elems, dst);
                } else if (t.type == GgmlType::BF16) {
                    dequant_row_bf16(g.tensor_data(t), total_elems, dst);
                } else {
                    // dequantize quantized rows
                    const u8 * src = (const u8 *)g.tensor_data(t);
                    row_f.resize(inner);
                    for (u64 r = 0; r < outer; r++) {
                        const u8 * srow = src + r * (inner / src_block_elems) * src_block_bytes;
                        switch (t.type) {
                            case GgmlType::Q4_0: dequant_row_q4_0(srow, inner, row_f.data()); break;
                            case GgmlType::Q5_0: dequant_row_q5_0(srow, inner, row_f.data()); break;
                            case GgmlType::Q8_0: dequant_row_q8_0(srow, inner, row_f.data()); break;
                            case GgmlType::Q6_K: dequant_row_q6_K(srow, inner, row_f.data()); break;
                            default: AF3_CHECK(false, "unsupported dequant type");
                        }
                        memcpy(dst + r * inner, row_f.data(), inner * 4);
                    }
                }
            } else {
                // quantized target: rows = outer (dims[1]), cols = inner (dims[0])
                u64 row_bytes = af3_row_bytes(j.dtype, inner);
                out_bytes = outer * row_bytes;
                out_buf.resize(out_bytes);
                const u8 * src = (const u8 *)g.tensor_data(t);

                // fast path: Q4_0 -> Q4G is a bit-exact remap of the block layout
                if (t.type == GgmlType::Q4_0 && j.dtype == Af3Dtype::Q4G) {
                    u64 n_blocks = inner / AF3_GROUP;
                    u64 sb = af3_scale_bytes(inner);
                    for (u64 r = 0; r < outer; r++) {
                        const u8 * srow = src + r * n_blocks * 18;
                        u8 * drow = out_buf.data() + r * row_bytes;
                        u16 * dscales = (u16 *)drow;
                        u8 * dquants = drow + sb;
                        for (u64 b = 0; b < n_blocks; b++) {
                            u16 d;
                            memcpy(&d, srow + b * 18, 2);
                            dscales[b] = d;
                            // Q4_0 nibbles are offset-8; Q4G stores two's complement int4 (xor 0x8 per nibble)
                            const u8 * qs = srow + b * 18 + 2;
                            u8 * dq = dquants + b * 16;
                            for (int j = 0; j < 16; j++) dq[j] = (u8)(qs[j] ^ 0x88);
                        }
                    }
                } else {
                    row_f.resize(inner);
                    u64 sb = af3_scale_bytes(inner);
                    for (u64 r = 0; r < outer; r++) {
                        const u8 * srow = src + r * (inner / src_block_elems) * src_block_bytes;
                        switch (t.type) {
                            case GgmlType::Q4_0: dequant_row_q4_0(srow, inner, row_f.data()); break;
                            case GgmlType::Q5_0: dequant_row_q5_0(srow, inner, row_f.data()); break;
                            case GgmlType::Q8_0: dequant_row_q8_0(srow, inner, row_f.data()); break;
                            case GgmlType::Q6_K: dequant_row_q6_K(srow, inner, row_f.data()); break;
                            case GgmlType::F32:  dequant_row_f32(srow, inner, row_f.data()); break;
                            case GgmlType::F16:  dequant_row_f16(srow, inner, row_f.data()); break;
                            case GgmlType::BF16: dequant_row_bf16(srow, inner, row_f.data()); break;
                            default: AF3_CHECK(false, "unsupported dequant type %s", ggml_type_name(t.type));
                        }
                        u8 * drow = out_buf.data() + r * row_bytes;
                        if (j.dtype == Af3Dtype::Q4G) quantize_row_q4g(row_f.data(), inner, drow);
                        else quantize_row_q8g(row_f.data(), inner, drow);
                        (void)sb;
                    }
                }
            }

            src_bytes_total += t.n_bytes;
            dst_bytes_total += out_bytes;
            u64 elems = total_elems;
            elems_by_dtype[(int)j.dtype] += elems;
            dst_size_by_dtype[af3_dtype_name(j.dtype)] += out_bytes;

            AF3_LOG_DEBUG("  %-40s %-5s -> %-3s (%llu -> %llu bytes)\n", t.name.c_str(),
                          ggml_type_name(t.type), af3_dtype_name(j.dtype),
                          (unsigned long long)t.n_bytes, (unsigned long long)out_bytes);

            if (!dry_run) {
                writer.add_tensor(t.name, j.dtype, dst_dims, out_buf.data(), out_bytes);
            }
            n_done++;
            if (g_log_level >= 1 && (n_done % 32 == 0 || n_done == jobs.size())) {
                fprintf(stderr, "\rconverting: %llu/%zu tensors", (unsigned long long)n_done, jobs.size());
                fflush(stderr);
                if (n_done == jobs.size()) fprintf(stderr, "\n");
            }
        }

        // ---- stats ----
        printf("\nAF3 conversion summary (%s)\n", in_path.c_str());
        printf("  source gguf   : %.2f MiB (%.3f bpw over %llu params)\n",
               src_bytes_total / (1024.0 * 1024.0),
               8.0 * (double)src_bytes_total / (double)(elems_by_dtype[0] + elems_by_dtype[1] + elems_by_dtype[2] + elems_by_dtype[3]),
               (unsigned long long)(elems_by_dtype[0] + elems_by_dtype[1] + elems_by_dtype[2] + elems_by_dtype[3]));
        printf("  af3 weights   : %.2f MiB (%.3f bpw)\n",
               dst_bytes_total / (1024.0 * 1024.0),
               8.0 * (double)dst_bytes_total / (double)(elems_by_dtype[0] + elems_by_dtype[1] + elems_by_dtype[2] + elems_by_dtype[3]));
        for (auto & kv : dst_size_by_dtype) {
            int di = 0;
            for (int k = 0; k < 4; k++) if (std::string(af3_dtype_name((Af3Dtype)k)) == kv.first) di = k;
            printf("    %-4s : %10llu params  %8.2f MiB  (%.3f bpw)\n", kv.first.c_str(),
                   (unsigned long long)elems_by_dtype[di], kv.second / (1024.0 * 1024.0),
                   elems_by_dtype[di] ? 8.0 * (double)kv.second / (double)elems_by_dtype[di] : 0.0);
        }

        if (!dry_run) {
            writer.finish();
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
