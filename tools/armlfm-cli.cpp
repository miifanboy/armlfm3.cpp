// armlfm3.cpp - armlfm-cli: command line inference for LFM3 on AArch64
// SPDX-License-Identifier: MIT
#include "../src/common.h"
#include "../src/model.h"
#include "../src/sampler.h"
#include "../src/tokenizer.h"

#include <thread>
#include <signal.h>
#include <iostream>

using namespace af3;

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int) { g_stop = 1; }

static void usage(const char * prog) {
    printf(
        "armlfm-cli - LFM3 inference (optimized for AArch64 / RK3399)\n"
        "\n"
        "Usage: %s -m MODEL.af3 [options]\n"
        "\n"
        "Model / context:\n"
        "  -m, --model PATH           AF3 model created by armlfm-convert (required)\n"
        "  -c, --ctx-size N           context size (default: 2048)\n"
        "  -t, --threads N            worker threads (default: all cores up to 6)\n"
        "  -b, --batch-size N         logical batch size for prompt processing (default: 64, max 64)\n"
        "  --no-warmup                skip warmup pass\n"
        "\n"
        "Prompt and generation:\n"
        "  -p, --prompt TEXT          prompt / user message\n"
        "  -f, --file PATH            read prompt from file\n"
        "  -s, --system TEXT          system prompt (chat mode)\n"
        "  -n, --n-predict N          tokens to predict (default: 128, -1 = until EOS/ctx)\n"
        "  --raw                      do not apply the chat template\n"
        "  --enable-thinking          keep <think> reasoning enabled (default in chat mode)\n"
        "  --no-thinking              disable <think> block in chat mode\n"
        "  -i, --interactive          conversation mode: read messages from stdin\n"
        "  --ignore-eos               ignore the end-of-text token\n"
        "  --tokenize                 print prompt token ids and exit\n"
        "  --dump-logits PATH         write the prompt's final logits (float32) to PATH\n"
        "  --top-logits N             print the N highest prompt logits (default 0)\n"
        "\n"
        "Sampling:\n"
        "  --temp T                   temperature (default 0.1, 0 = greedy)\n"
        "  --top-k N                  top-k filtering (default 50, <=0 disables)\n"
        "  --top-p P                  nucleus sampling (default 1.0)\n"
        "  --min-p P                  min-p sampling (default 0.0)\n"
        "  --repeat-penalty P         repetition penalty (default 1.1)\n"
        "  --repeat-last-n N          penalty window (default 64)\n"
        "  --frequency-penalty P      OpenAI-style frequency penalty (default 0)\n"
        "  --presence-penalty P       OpenAI-style presence penalty (default 0)\n"
        "  -s2, --seed N              RNG seed (default 42)\n"
        "\n"
        "Benchmark:\n"
        "  --bench N                  benchmark: prefill prompt, generate N tokens, report tok/s\n"
        "\n"
        "Misc:\n"
        "  -v, --verbose              verbose logging\n"
        "  -h, --help                 show this help\n"
        "  --version                  show version\n",
        prog);
}

struct Args {
    std::string model, prompt, prompt_file, system;
    int n_predict = 128;
    int ctx = 2048;
    int threads = 0;
    int batch = 64;
    bool raw = false;
    bool interactive = false;
    bool enable_thinking = true;
    bool ignore_eos = false;
    bool no_warmup = false;
    bool tokenize_only = false;
    bool bench_mode = false;
    int bench_tokens = 64;
    bool has_prompt = false;
    std::string dump_logits;
    int top_logits = 0;
    SamplerParams sp;
    u64 seed = 42;
};

static bool parse_args(int argc, char ** argv, Args & a) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw Error("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "-m" || arg == "--model") a.model = next();
        else if (arg == "-p" || arg == "--prompt") { a.prompt = next(); a.has_prompt = true; }
        else if (arg == "-f" || arg == "--file") { a.prompt_file = next(); a.has_prompt = true; }
        else if (arg == "-s" || arg == "--system") a.system = next();
        else if (arg == "-n" || arg == "--n-predict" || arg == "--predict") a.n_predict = std::stoi(next());
        else if (arg == "-c" || arg == "--ctx-size" || arg == "--ctx") a.ctx = std::stoi(next());
        else if (arg == "-t" || arg == "--threads") a.threads = std::stoi(next());
        else if (arg == "-b" || arg == "--batch-size") a.batch = std::stoi(next());
        else if (arg == "--raw") a.raw = true;
        else if (arg == "--enable-thinking") a.enable_thinking = true;
        else if (arg == "--no-thinking") a.enable_thinking = false;
        else if (arg == "-i" || arg == "--interactive") a.interactive = true;
        else if (arg == "--ignore-eos") a.ignore_eos = true;
        else if (arg == "--no-warmup") a.no_warmup = true;
        else if (arg == "--tokenize") a.tokenize_only = true;
        else if (arg == "--dump-logits") a.dump_logits = next();
        else if (arg == "--top-logits") a.top_logits = std::stoi(next());
        else if (arg == "--temp" || arg == "--temperature") a.sp.temperature = std::stof(next());
        else if (arg == "--top-k") a.sp.top_k = std::stoi(next());
        else if (arg == "--top-p") a.sp.top_p = std::stof(next());
        else if (arg == "--min-p") a.sp.min_p = std::stof(next());
        else if (arg == "--repeat-penalty") a.sp.repeat_penalty = std::stof(next());
        else if (arg == "--repeat-last-n") a.sp.repeat_last_n = std::stoi(next());
        else if (arg == "--frequency-penalty") a.sp.frequency_penalty = std::stof(next());
        else if (arg == "--presence-penalty") a.sp.presence_penalty = std::stof(next());
        else if (arg == "--seed") a.seed = std::stoull(next());
        else if (arg == "--bench") { a.bench_mode = true; if (i + 1 < argc && argv[i + 1][0] != '-') a.bench_tokens = std::stoi(next()); }
        else if (arg == "-v" || arg == "--verbose") g_log_level = 2;
        else if (arg == "-q" || arg == "--quiet") g_log_level = 0;
        else if (arg == "-h" || arg == "--help" || arg == "--usage") { usage(argv[0]); exit(0); }
        else if (arg == "--version") { printf("armlfm-cli 0.1.0 (kernel: %s)\n", kernel_backend_name()); exit(0); }
        else throw Error("unknown argument: " + arg);
    }
    return true;
}

static std::string read_file(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    AF3_CHECK(f != nullptr, "cannot open %s", path.c_str());
    std::string out;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    fclose(f);
    return out;
}

static void print_top_logits(const float * logits, int n_vocab, int k, const Tokenizer & tok) {
    std::vector<i32> idx((size_t)n_vocab);
    for (int i = 0; i < n_vocab; i++) idx[(size_t)i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](i32 x, i32 y) { return logits[x] > logits[y]; });
    printf("\ntop-%d logits:\n", k);
    for (int i = 0; i < k; i++) {
        printf("  %2d: token %6d  logit %9.4f  '%s'\n", i, idx[(size_t)i], logits[idx[(size_t)i]],
               tok.id_to_token_debug(idx[(size_t)i]).c_str());
    }
}

int main(int argc, char ** argv) {
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    Args a;
    try {
        parse_args(argc, argv, a);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        usage(argv[0]);
        return 1;
    }
    if (a.model.empty()) {
        usage(argv[0]);
        return 1;
    }
    if (a.prompt_file.size()) {
        try {
            a.prompt = read_file(a.prompt_file);
            a.has_prompt = true;
        } catch (const std::exception & e) {
            fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
    }
    if (a.threads <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        a.threads = (int)(hc == 0 ? 4 : std::min(hc, 6u));
    }
    if (a.batch > 64) a.batch = 64;
    if (a.batch < 1) a.batch = 1;

    try {
        Model model;
        model.load(a.model, a.threads);
        const ModelConfig & cfg = model.config();
        const Tokenizer & tok = model.tokenizer();

        if (a.ctx <= 0) a.ctx = std::min(cfg.context_length > 0 ? cfg.context_length : 2048, 2048);
        if (a.ctx > cfg.context_length && cfg.context_length > 0) {
            AF3_LOG_INFO("warning: ctx %d exceeds model context %d, clamping\n", a.ctx, cfg.context_length);
            a.ctx = cfg.context_length;
        }

        bool chat = !a.raw;
        auto format_prompt = [&](const std::string & user_text, bool add_gen_prompt) {
            if (a.raw) return user_text;
            std::vector<ChatMessage> msgs;
            if (!a.system.empty()) msgs.push_back({"system", a.system, "", ""});
            msgs.push_back({"user", user_text, "", ""});
            ChatTemplateOptions opt;
            opt.add_generation_prompt = add_gen_prompt;
            opt.enable_thinking = a.enable_thinking;
            return tok.render_chat(msgs, opt);
        };

        if (a.tokenize_only) {
            std::string text = format_prompt(a.prompt, true);
            auto ids = tok.tokenize(text, false, true);
            printf("%zu tokens:\n", ids.size());
            for (i32 id : ids) printf("%d -> '%s'\n", id, tok.id_to_token_debug(id).c_str());
            return 0;
        }

        auto sess = model.create_session(a.ctx, a.batch);
        std::vector<float> logits((size_t)cfg.n_vocab);
        Sampler sampler(a.seed);
        if (a.sp.repeat_penalty == 1.1f) {
            // keep model card defaults unless overridden
        }

        if (!a.no_warmup && !a.bench_mode) {
            // warm up caches and thread pool with a short dummy pass
            std::vector<i32> warm = {cfg.bos};
            sess->forward(warm.data(), 1, logits.data());
            sess->reset();
        }

        if (a.bench_mode) {
            std::string text = a.has_prompt ? format_prompt(a.prompt, true) : "The quick brown fox";
            auto ids = tok.tokenize(text, !chat && cfg.add_bos, true);
            // cap prompt to ctx - bench_tokens
            int max_prompt = std::max(1, a.ctx - a.bench_tokens);
            if ((int)ids.size() > max_prompt) ids.resize((size_t)max_prompt);
            double t0 = now_ms();
            sess->forward(ids.data(), (int)ids.size(), logits.data());
            double t1 = now_ms();
            double pp_ms = t1 - t0;
            printf("prompt: %zu tokens, prefill %.1f ms (%.2f tok/s)\n", ids.size(), pp_ms,
                   ids.size() / (pp_ms / 1000.0));
            std::vector<i32> history = ids;
            SamplerParams gp;
            gp.temperature = 0.0f;
            double tg_start = now_ms();
            double t2 = now_ms();
            int generated = 0;
            for (int i = 0; i < a.bench_tokens; i++) {
                i32 next = sampler.sample(logits.data(), cfg.n_vocab, history, gp);
                history.push_back(next);
                sess->forward(&next, 1, logits.data());
                generated++;
                if (i == 0) t2 = now_ms();
            }
            double total = now_ms() - tg_start;
            printf("generate: %d tokens, %.1f ms total (%.2f tok/s, first eval %.1f ms)\n", generated,
                   total, generated / (total / 1000.0), t2 - tg_start);
            return 0;
        }

        // ---- single generation (and optional interactive loop) ----
        std::string first_text = a.has_prompt ? a.prompt : (a.interactive ? "" : "");
        if (!a.interactive && !a.has_prompt) {
            fprintf(stderr, "error: no prompt given (-p) and not interactive (-i)\n");
            return 1;
        }

        std::vector<i32> history;
        bool first_turn = true;
        std::string pending_input = first_text;

        while (true) {
            if (a.interactive) {
                if (first_turn && a.has_prompt) {
                    pending_input = a.prompt;
                } else {
                    printf("\n> ");
                    fflush(stdout);
                    std::string line;
                    if (!std::getline(std::cin, line)) break;
                    if (line.empty()) continue;
                    pending_input = line;
                }
            }
            // build prompt tokens
            std::vector<i32> ids;
            if (a.raw && !a.interactive) {
                ids = tok.tokenize(pending_input, cfg.add_bos, false);
            } else if (first_turn) {
                std::string text = format_prompt(pending_input, true);
                ids = tok.tokenize(text, false, true);
            } else {
                // continue conversation using the existing KV cache
                std::string piece = "<|im_start|>user\n" + pending_input + "<|im_end|>\n<|im_start|>assistant\n" +
                                    (a.enable_thinking ? "<think>" : "<think></think>");
                ids = tok.tokenize(piece, false, true);
            }

            if (first_turn) {
                if (a.ctx - (int)ids.size() < 16) {
                    AF3_LOG_INFO("error: prompt too long for context (%zu tokens, ctx %d)\n", ids.size(), a.ctx);
                    return 1;
                }
                double t0 = now_ms();
                sess->forward(ids.data(), (int)ids.size(), logits.data());
                double t1 = now_ms();
                if (g_log_level >= 1) {
                    fprintf(stderr, "\n[prompt: %zu tokens, %.1f ms, %.2f tok/s]\n", ids.size(), t1 - t0,
                            ids.size() / ((t1 - t0) / 1000.0));
                }
                if (!a.dump_logits.empty()) {
                    FILE * f = fopen(a.dump_logits.c_str(), "wb");
                    if (f) {
                        fwrite(logits.data(), sizeof(float), logits.size(), f);
                        fclose(f);
                    }
                }
                if (a.top_logits > 0) print_top_logits(logits.data(), cfg.n_vocab, a.top_logits, tok);
                history = ids;
            } else {
                if (sess->pos() + (int)ids.size() + 16 > a.ctx) {
                    // context exhausted: reset and re-render whole conversation is not tracked here
                    fprintf(stderr, "\nerror: context full (%d tokens), restarting is required\n", sess->pos());
                    break;
                }
                sess->forward(ids.data(), (int)ids.size(), logits.data());
                history.insert(history.end(), ids.begin(), ids.end());
            }
            first_turn = false;

            int n_gen = a.n_predict < 0 ? (a.ctx - sess->pos()) : a.n_predict;
            double t_gen0 = now_ms();
            int produced = 0;
            std::string out_text;
            for (int i = 0; i < n_gen; i++) {
                if (g_stop) break;
                if (sess->pos() + 1 > a.ctx) break;
                i32 next = sampler.sample(logits.data(), cfg.n_vocab, history, a.sp);
                if (g_log_level >= 2) {
                    // report top-2 margin to debug greedy tie sensitivity
                    i32 first = 0, second = 1;
                    if (logits[1] > logits[0]) { first = 1; second = 0; }
                    for (i32 v = 2; v < cfg.n_vocab; v++) {
                        if (logits[v] > logits[first]) { second = first; first = v; }
                        else if (logits[v] > logits[second]) second = v;
                    }
                    fprintf(stderr, "[tok %d: id=%d len=%zu margin=%.4f]\n", i, next,
                            tok.token_bytes(next).size(), logits[first] - logits[second]);
                }
                if (next == cfg.eos && !a.ignore_eos) break;
                history.push_back(next);
                const std::string & bytes = tok.token_bytes(next);
                out_text += bytes;
                fwrite(bytes.data(), 1, bytes.size(), stdout);
                fflush(stdout);
                produced++;
                if (i + 1 < n_gen) {
                    sess->forward(&next, 1, logits.data());
                } else {
                    // keep KV cache consistent for interactive continuation
                    sess->forward(&next, 1, nullptr);
                }
            }
            double t_gen1 = now_ms();
            if (g_log_level >= 1) {
                double dt = t_gen1 - t_gen0;
                fprintf(stderr, "\n[generated %d tokens in %.1f ms, %.2f tok/s, ctx %d/%d]\n", produced, dt,
                        produced > 0 ? produced / (dt / 1000.0) : 0.0, sess->pos(), a.ctx);
            }
            printf("\n");
            if (!a.interactive) break;
            // add the assistant's turn end to the KV cache so the next user turn can follow
            std::vector<i32> end_tokens = tok.tokenize("<|im_end|>\n", false, true);
            if (sess->pos() + (int)end_tokens.size() + 8 > a.ctx) {
                fprintf(stderr, "error: context full, stopping\n");
                break;
            }
            sess->forward(end_tokens.data(), (int)end_tokens.size(), nullptr);
            history.insert(history.end(), end_tokens.begin(), end_tokens.end());
            (void)chat;
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
