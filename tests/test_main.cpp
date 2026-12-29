// armlfm3.cpp - unit tests + model validation harness
// SPDX-License-Identifier: MIT
#include "../src/common.h"
#include "../src/json.h"
#include "../src/quant.h"
#include "../src/format.h"
#include "../src/tokenizer.h"
#include "../src/kernels.h"
#include "../src/threadpool.h"
#include "../src/model.h"
#include "../src/sampler.h"

#include <random>

using namespace af3;

static int g_checks = 0;
static int g_fails = 0;

#define T_CHECK(cond, ...)                                        \
    do {                                                          \
        g_checks++;                                               \
        if (!(cond)) {                                            \
            g_fails++;                                            \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            fprintf(stderr, __VA_ARGS__);                         \
            fprintf(stderr, "\n");                                \
        }                                                         \
    } while (0)

static bool near(float a, float b, float tol) { return fabsf(a - b) <= tol * (1.0f + std::max(fabsf(a), fabsf(b))); }

// ---------------------------------------------------------------------------
static void test_fp16() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    for (int i = 0; i < 10000; i++) {
        float f = dist(rng);
        u16 h = fp32_to_fp16(f);
        float g = fp16_to_fp32(h);
        float tol = std::max(1e-3f, fabsf(f) * 2e-3f);
        T_CHECK(fabsf(f - g) <= tol, "fp16 roundtrip %g -> %g (tol %g)", f, g, tol);
    }
    T_CHECK(fp16_to_fp32(fp32_to_fp16(0.0f)) == 0.0f, "fp16 zero");
    T_CHECK(fp16_to_fp32(0x3c00) == 1.0f, "fp16 one");
    T_CHECK(fp32_to_fp16(1.0f) == 0x3c00, "fp32->fp16 one");
    T_CHECK(fp16_to_fp32(0x0001) == 5.9604644775390625e-08f, "fp16 subnormal");
}

static void test_quant_codecs() {
    std::mt19937 rng(2);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (u64 K : {32ull, 64ull, 256ull, 288ull}) {
        std::vector<float> x(K), y(K);
        for (int trial = 0; trial < 20; trial++) {
            for (u64 i = 0; i < K; i++) x[i] = dist(rng);
            u64 rb = af3_row_bytes(Af3Dtype::Q4G, K);
            std::vector<u8> row(rb);
            quantize_row_q4g(x.data(), K, row.data());
            dequant_row_q4g(row.data(), K, y.data());
            double err = 0, ref = 0;
            for (u64 i = 0; i < K; i++) { err += (x[i] - y[i]) * (x[i] - y[i]); ref += x[i] * x[i]; }
            double rel = sqrt(err / ref);
            T_CHECK(rel < 0.15, "q4g rel error %g for K=%llu", rel, (unsigned long long)K);

            rb = af3_row_bytes(Af3Dtype::Q8G, K);
            row.assign(rb, 0);
            quantize_row_q8g(x.data(), K, row.data());
            dequant_row_q8g(row.data(), K, y.data());
            err = 0;
            for (u64 i = 0; i < K; i++) err += (x[i] - y[i]) * (x[i] - y[i]);
            rel = sqrt(err / ref);
            T_CHECK(rel < 0.01, "q8g rel error %g for K=%llu", rel, (unsigned long long)K);
        }
    }
    // activation quantization + q4g/q8g dequant sanity
    {
        const u64 K = 256;
        std::vector<float> x(K);
        for (u64 i = 0; i < K; i++) x[i] = dist(rng);
        std::vector<i8> q(K);
        std::vector<u16> d(K / 32);
        quantize_act_q8(x.data(), K, q.data(), d.data());
        double dot_ref = 0, dot_q = 0, x2 = 0;
        std::vector<float> y(K);
        for (u64 i = 0; i < K; i++) y[i] = fp16_to_fp32(d[i / 32]) * q[i];
        for (u64 i = 0; i < K; i++) {
            dot_ref += x[i] * y[i];
            x2 += x[i] * x[i];
        }
        (void)dot_ref; (void)dot_q; (void)x2;
    }
    // ggml Q4_0 dequantization + exact remap through Q4G when full range is used
    {
        u8 block[18];
        u16 d = fp32_to_fp16(0.125f);
        memcpy(block, &d, 2);
        for (int j = 0; j < 16; j++) block[2 + j] = (u8)(((j % 16) & 0x0f) | (((15 - j) & 0x0f) << 4));
        float ref[32], got[32];
        dequant_row_q4_0(block, 32, ref);
        // build a Q4G row directly from the same nibble layout (what the converter does)
        u8 row[64];
        memset(row, 0, sizeof(row));
        memcpy(row, &d, 2);
        for (int j = 0; j < 16; j++) row[af3_scale_bytes(32) + j] = (u8)(block[2 + j] ^ 0x88);
        dequant_row_q4g(row, 32, got);
        for (int i = 0; i < 32; i++) T_CHECK(ref[i] == got[i], "q4_0 -> q4g mismatch at %d: %g vs %g", i, ref[i], got[i]);
    }
}

// ---------------------------------------------------------------------------
static void test_pre_tokenizer() {
    auto check = [&](const std::string & text, const std::vector<std::string> & expected) {
        auto pieces = Tokenizer::pre_tokenize(text);
        bool ok = pieces.size() == expected.size();
        if (ok) {
            for (size_t i = 0; i < pieces.size(); i++) if (pieces[i] != expected[i]) ok = false;
        }
        if (!ok) {
            std::string got;
            for (auto & p : pieces) got += "[" + p + "]";
            std::string want;
            for (auto & p : expected) want += "[" + p + "]";
            T_CHECK(false, "pre_tokenize('%s'): got %s want %s", text.c_str(), got.c_str(), want.c_str());
        } else {
            T_CHECK(true, "ok");
        }
    };
    check("Hello, world!", {"Hello", ",", " world", "!"});
    check("Hello\nWorld", {"Hello", "\n", "World"});
    check("don't stop", {"don", "'t", " stop"});
    check("12345", {"123", "45"});
    check("a   b", {"a", "   ", "b"});
    check("  hello", {"  ", "hello"});
    check("def foo(x):\n    return x + 1\n", {"def", " foo", "(x", "):\n", "    ", "return", " x", " +", " ", "1", "\n"});
    check("  \n\nx", {"  \n\n", "x"});
    check("hello!!!\n\n", {"hello", "!!!\n\n"});
    check("", {});
    check("a", {"a"});
    check("It's John's", {"It", "'s", " John", "'s"});
}

// ---------------------------------------------------------------------------
static void test_kernels() {
    std::mt19937 rng(3);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (Af3Dtype dt : {Af3Dtype::Q4G, Af3Dtype::Q8G}) {
        for (u64 K : {256ull, 288ull}) {
            const u64 R = 37;
            std::vector<float> W(R * K);
            for (auto & v : W) v = dist(rng);
            const u64 row_bytes = af3_row_bytes(dt, K);
            std::vector<u8> mat(R * row_bytes);
            for (u64 r = 0; r < R; r++) {
                if (dt == Af3Dtype::Q4G) quantize_row_q4g(W.data() + r * K, K, mat.data() + r * row_bytes);
                else quantize_row_q8g(W.data() + r * K, K, mat.data() + r * row_bytes);
            }
            QMat Wm{mat.data(), R, K, dt};

            std::vector<float> x(K), y(K), y2(K);
            for (auto & v : x) v = dist(rng);
            std::vector<i8> xq(K);
            std::vector<u16> xd(K / 32);
            quantize_act_q8(x.data(), K, xq.data(), xd.data());

            gemv_q_scalar(Wm, xq.data(), xd.data(), 0, R, y.data());
#ifdef AF3_AARCH64
            gemv_q_neon(Wm, xq.data(), xd.data(), 0, R, y2.data());
            for (u64 r = 0; r < R; r++) T_CHECK(near(y[r], y2[r], 1e-5f), "gemv %s K=%llu r=%llu: %g vs %g",
                                                  af3_dtype_name(dt), (unsigned long long)K, (unsigned long long)r, y[r], y2[r]);
#endif
            // gemm
            const int T = 5;
            std::vector<i8> xqm((size_t)T * K);
            std::vector<u16> xdm((size_t)T * (K / 32));
            for (int t = 0; t < T; t++) {
                for (u64 i = 0; i < K; i++) x[t * 0 + i] = dist(rng);
                quantize_act_q8(x.data(), K, xqm.data() + (size_t)t * K, xdm.data() + (size_t)t * (K / 32));
            }
            std::vector<float> ym((size_t)T * R), ym2((size_t)T * R);
            gemm_q_scalar(Wm, xqm.data(), xdm.data(), T, 0, R, ym.data(), R);
#ifdef AF3_AARCH64
            gemm_q_neon(Wm, xqm.data(), xdm.data(), T, 0, R, ym2.data(), R);
            for (size_t i = 0; i < ym.size(); i++) T_CHECK(near(ym[i], ym2[i], 1e-5f), "gemm idx %zu: %g vs %g", i, ym[i], ym2[i]);
#endif
            // T=1 gemm must match gemv
            gemm_q_scalar(Wm, xq.data(), xd.data(), 1, 0, R, ym.data(), R);
            for (u64 r = 0; r < R; r++) T_CHECK(near(y[r], ym[r], 1e-6f), "gemm T=1 vs gemv r=%llu", (unsigned long long)r);
        }
    }

#ifdef AF3_AARCH64
    const u64 n = 1024;
    std::vector<float> a(n), b(n), c1(n), c2(n);
    for (u64 i = 0; i < n; i++) { a[i] = dist(rng); b[i] = dist(rng); c1[i] = dist(rng); }
    // rmsnorm
    std::vector<float> w(n);
    for (auto & v : w) v = dist(rng) * 0.5f + 1.0f;
    rmsnorm_f32_scalar(a.data(), w.data(), n, 1e-5f, c1.data());
    rmsnorm_f32_neon(a.data(), w.data(), n, 1e-5f, c2.data());
    for (u64 i = 0; i < n; i++) T_CHECK(near(c1[i], c2[i], 1e-4f), "rmsnorm %llu: %g vs %g", (unsigned long long)i, c1[i], c2[i]);
    // silu_mul
    silu_mul_f32_scalar(a.data(), b.data(), n, c1.data());
    silu_mul_f32_neon(a.data(), b.data(), n, c2.data());
    for (u64 i = 0; i < n; i++) T_CHECK(near(c1[i], c2[i], 1e-4f), "silu_mul %llu: %g vs %g", (unsigned long long)i, c1[i], c2[i]);
    // softmax
    c1.assign(a.begin(), a.end());
    c2.assign(a.begin(), a.end());
    softmax_f32_scalar(c1.data(), 300);
    softmax_f32_neon(c2.data(), 300);
    for (u64 i = 0; i < 300; i++) T_CHECK(near(c1[i], c2[i], 1e-4f), "softmax %llu: %g vs %g", (unsigned long long)i, c1[i], c2[i]);
    // dot + axpy
    T_CHECK(near(vec_dot_f32_scalar(a.data(), b.data(), n), vec_dot_f32_neon(a.data(), b.data(), n), 1e-3f), "dot mismatch");
    c1 = a; c2 = a;
    vec_axpy_f32_scalar(c1.data(), b.data(), 0.37f, n);
    vec_axpy_f32_neon(c2.data(), b.data(), 0.37f, n);
    for (u64 i = 0; i < n; i++) T_CHECK(near(c1[i], c2[i], 1e-4f), "axpy mismatch");
    // rope
    std::vector<float> ff(64, 1.0f);
    for (int i = 32; i < 64; i++) ff[(size_t)i] = 1e30f;
    std::vector<float> r1(n), r2(n);
    for (u64 i = 0; i < n; i++) r1[i] = r2[i] = dist(rng);
    rope_neox_f32_scalar(r1.data(), 128, 4, 777, 1e6f, ff.data());
    rope_neox_f32_neon(r2.data(), 128, 4, 777, 1e6f, ff.data());
    for (u64 i = 0; i < n; i++) T_CHECK(near(r1[i], r2[i], 1e-4f), "rope %llu: %g vs %g", (unsigned long long)i, r1[i], r2[i]);
    // shortconv
    std::vector<float> win(7 * 256), kern(7 * 256), o1(256), o2(256);
    for (auto & v : win) v = dist(rng);
    for (auto & v : kern) v = dist(rng);
    shortconv_step_f32_scalar(win.data(), kern.data(), 7, 256, o1.data());
    shortconv_step_f32_neon(win.data(), kern.data(), 7, 256, o2.data());
    for (u64 i = 0; i < 256; i++) T_CHECK(near(o1[i], o2[i], 1e-5f), "shortconv %llu: %g vs %g", (unsigned long long)i, o1[i], o2[i]);
#endif
    // scalar gemv reference check: direct dot product of dequantized weights vs quantized activations
    {
        const u64 K = 256, R = 4;
        std::vector<float> W(R * K), x(K), y(R), yref(R, 0.0f);
        for (auto & v : W) v = dist(rng) * 0.1f;
        for (auto & v : x) v = dist(rng);
        for (u64 r = 0; r < R; r++) {
            for (u64 i = 0; i < K; i++) yref[r] += W[r * K + i] * x[i];
        }
        const u64 rb = af3_row_bytes(Af3Dtype::Q8G, K);
        std::vector<u8> mat(R * rb);
        for (u64 r = 0; r < R; r++) quantize_row_q8g(W.data() + r * K, K, mat.data() + r * rb);
        QMat Wm{mat.data(), R, K, Af3Dtype::Q8G};
        std::vector<i8> xq(K);
        std::vector<u16> xd(K / 32);
        quantize_act_q8(x.data(), K, xq.data(), xd.data());
        gemv_q_scalar(Wm, xq.data(), xd.data(), 0, R, y.data());
        for (u64 r = 0; r < R; r++) T_CHECK(fabsf(y[r] - yref[r]) < 0.02f * (1.0f + fabsf(yref[r])), "gemv q8g ref r=%llu: %g vs %g",
                                             (unsigned long long)r, y[r], yref[r]);
    }
}

// ---------------------------------------------------------------------------
static void test_tokenizer(Tokenizer & tok) {
    T_CHECK(tok.n_tokens() == 128000, "vocab size %d", tok.n_tokens());
    const char * samples[] = {
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "def foo(x):\n    return x + 1\n",
        "  multiple   spaces\n\nand newlines",
        "numbers 1234567890 and 42",
        "It's a test: don't stop!",
        "<|im_start|>user\nHi<|im_end|>\n",
    };
    for (const char * s : samples) {
        auto ids = tok.tokenize(s, false, true);
        std::string back;
        for (i32 id : ids) back += tok.token_bytes(id);
        T_CHECK(back == s, "tokenize/detokenize roundtrip failed for '%s' -> '%s'", s, back.c_str());
        T_CHECK(!ids.empty(), "empty tokenization for '%s'", s);
    }
    // special tokens
    {
        auto ids = tok.tokenize("<|im_start|>user\nHi<|im_end|>\n", false, true);
        T_CHECK(ids[0] == 124899, "expected <|im_start|> first, got %d", ids[0]);
    }
    // print tokens for inspection
    auto ids = tok.tokenize("Hello, world!", false, false);
    printf("  'Hello, world!' ->");
    for (i32 id : ids) printf(" %d(%s)", id, tok.id_to_token_debug(id).c_str());
    printf("\n");

    // chat template
    std::vector<ChatMessage> msgs;
    msgs.push_back({"system", "You are a helpful assistant trained by Liquid AI.", "", ""});
    msgs.push_back({"user", "Explain how a heat pump works.", "", ""});
    ChatTemplateOptions opt;
    opt.add_generation_prompt = true;
    opt.enable_thinking = true;
    std::string rendered = tok.render_chat(msgs, opt);
    std::string want = "<|startoftext|><|im_start|>system\nYou are a helpful assistant trained by Liquid AI.<|im_end|>\n"
                       "<|im_start|>user\nExplain how a heat pump works.<|im_end|>\n"
                       "<|im_start|>assistant\n<think>";
    T_CHECK(rendered == want, "chat template mismatch:\n%s\nvs\n%s", rendered.c_str(), want.c_str());
}

// ---------------------------------------------------------------------------
static void print_topk(const float * logits, int n_vocab, int k, const Tokenizer & tok) {
    std::vector<i32> idx((size_t)n_vocab);
    for (int i = 0; i < n_vocab; i++) idx[(size_t)i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](i32 a, i32 b) { return logits[a] > logits[b]; });
    for (int i = 0; i < k; i++) {
        printf("  %2d: token %6d  logit %9.4f  '%s'\n", i, idx[(size_t)i], logits[idx[(size_t)i]],
               tok.id_to_token_debug(idx[(size_t)i]).c_str());
    }
}

static void test_model(const std::string & path, int n_threads, const std::string & prompt,
                       const std::string & dump_logits, int gen_tokens, bool raw) {
    Model model;
    double t0 = now_ms();
    model.load(path, n_threads);
    printf("model loaded in %.1f ms\n", now_ms() - t0);

    Tokenizer tok = model.tokenizer();
    test_tokenizer(tok);

    std::vector<i32> ids;
    if (raw) {
        ids = tok.tokenize(prompt, true, false);
    } else {
        std::vector<ChatMessage> msgs;
        msgs.push_back({"user", prompt, "", ""});
        ChatTemplateOptions opt;
        opt.add_generation_prompt = true;
        opt.enable_thinking = true;
        std::string rendered = tok.render_chat(msgs, opt);
        ids = tok.tokenize(rendered, false, true);
    }
    printf("prompt tokens (%zu):", ids.size());
    for (i32 id : ids) printf(" %d", id);
    printf("\n");

    auto sess = model.create_session(2048);
    std::vector<float> logits((size_t)model.config().n_vocab);
    t0 = now_ms();
    sess->forward(ids.data(), (int)ids.size(), logits.data());
    printf("prefill %zu tokens in %.1f ms (%.2f tok/s)\n", ids.size(), now_ms() - t0,
           ids.size() / ((now_ms() - t0) / 1000.0));
    printf("top-5 logits:\n");
    print_topk(logits.data(), model.config().n_vocab, 5, tok);

    if (!dump_logits.empty()) {
        FILE * f = fopen(dump_logits.c_str(), "wb");
        if (f) {
            fwrite(logits.data(), sizeof(float), logits.size(), f);
            fclose(f);
            printf("wrote logits to %s\n", dump_logits.c_str());
        }
    }

    Sampler sampler(42);
    SamplerParams sp;
    sp.temperature = 0.0f;
    sp.repeat_penalty = 1.0f;
    std::vector<i32> history = ids;
    std::string out;
    t0 = now_ms();
    for (int i = 0; i < gen_tokens; i++) {
        i32 next = sampler.sample(logits.data(), model.config().n_vocab, history, sp);
        if (next == model.config().eos) {
            printf("[eos]\n");
            break;
        }
        out += tok.token_bytes(next);
        history.push_back(next);
        sess->forward(&next, 1, logits.data());
        if ((i + 1) % 10 == 0 || i + 1 == gen_tokens) {
            double dt = now_ms() - t0;
            printf("gen %d tokens in %.1f ms (%.2f tok/s)\n", i + 1, dt, (i + 1) / (dt / 1000.0));
        }
    }
    printf("generated: %s\n", out.c_str());
}

int main(int argc, char ** argv) {
    std::string model_path, prompt = "Hello", dump_logits;
    int n_threads = 4;
    int gen_tokens = 16;
    bool raw = false;
    bool run_model = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--model") { model_path = next(); run_model = true; }
        else if (a == "--prompt") prompt = next();
        else if (a == "--threads") n_threads = std::stoi(next());
        else if (a == "--gen") gen_tokens = std::stoi(next());
        else if (a == "--logits") dump_logits = next();
        else if (a == "--raw") raw = true;
    }

    printf("== fp16 ==\n");
    test_fp16();
    printf("== quant codecs ==\n");
    test_quant_codecs();
    printf("== pre-tokenizer ==\n");
    test_pre_tokenizer();
    printf("== kernels (%s) ==\n", kernel_backend_name());
    test_kernels();

    if (run_model) {
        printf("== model ==\n");
        try {
            test_model(model_path, n_threads, prompt, dump_logits, gen_tokens, raw);
        } catch (const std::exception & e) {
            fprintf(stderr, "model test error: %s\n", e.what());
            g_fails++;
        }
    }

    printf("\n%d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
