// armlfm3.cpp - armlfm-server: OpenAI-compatible HTTP inference server
// SPDX-License-Identifier: MIT
#include "../src/common.h"
#include "../src/model.h"
#include "../src/sampler.h"
#include "../src/tokenizer.h"
#include "../src/json.h"
#include "http.h"

#include <mutex>
#include <atomic>
#include <ctime>
#include <thread>
#include <signal.h>

using namespace af3;

struct ServerArgs {
    std::string model_path;
    std::string host = "0.0.0.0";
    int port = 8080;
    int ctx = 2048;
    int threads = 0;
    u64 seed = 42;
    std::string system_prompt;
    std::string api_key;
    bool enable_thinking = true;
    int n_predict = -1;
    SamplerParams sp;
    bool verbose = false;
};

static void usage(const char * prog) {
    printf(
        "armlfm-server - OpenAI-compatible HTTP server for LFM3 (AArch64 optimized)\n"
        "\n"
        "Usage: %s -m MODEL.af3 [options]\n"
        "\n"
        "Server:\n"
        "  -m, --model PATH           AF3 model (required)\n"
        "  --host HOST                bind address (default 0.0.0.0)\n"
        "  --port PORT                listen port (default 8080)\n"
        "  --api-key KEY              require 'Authorization: Bearer KEY'\n"
        "  -c, --ctx-size N           context size (default 2048)\n"
        "  -t, --threads N            worker threads (default: all cores up to 6)\n"
        "  -s, --system TEXT          default system prompt for chat requests\n"
        "  --enable-thinking          default enable <think> (default)\n"
        "  --no-thinking              default disable <think>\n"
        "  -n, --n-predict N          default max tokens (-1 = until EOS/ctx)\n"
        "\n"
        "Default sampling parameters (can be overridden per request):\n"
        "  --temp T                   temperature (default 0.1)\n"
        "  --top-k N                  top-k (default 50)\n"
        "  --top-p P                  top-p (default 1.0)\n"
        "  --min-p P                  min-p (default 0.0)\n"
        "  --repeat-penalty P         repetition penalty (default 1.1)\n"
        "  --repeat-last-n N          penalty window (default 64)\n"
        "  --seed N                   seed (default 42)\n"
        "\n"
        "Endpoints:\n"
        "  GET  /health\n"
        "  GET  /props\n"
        "  GET  /v1/models\n"
        "  POST /v1/chat/completions   (stream + non-stream)\n"
        "  POST /v1/completions        (stream + non-stream)\n"
        "  POST /tokenize\n"
        "\n"
        "Misc:\n"
        "  -v, --verbose              verbose logging\n"
        "  -h, --help                 show this help\n"
        "  --version                  show version\n",
        prog);
}

// ---------------------------------------------------------------------------
// shared server state
// ---------------------------------------------------------------------------
struct ServerState {
    Model model;
    const Tokenizer * tok = nullptr;
    std::unique_ptr<Session> session;
    std::mutex mu;  // serializes generation (single KV cache)
    ServerArgs args;
    SamplerParams default_sp;
    std::string model_id;
    time_t started = 0;
    std::atomic<u64> request_counter{0};
};

// ---------------------------------------------------------------------------
// thinking-tag splitter for streaming and non-streaming responses
// ---------------------------------------------------------------------------
struct ThinkSplitter {
    std::string full;
    bool decided = false;
    bool in_think = false;
    size_t r_emitted = 0;
    size_t c_emitted = 0;

    // when the generation prompt already opened a <think> block, all text up to the
    // first </think> tag is reasoning
    explicit ThinkSplitter(bool starts_in_think = false) {
        if (starts_in_think) {
            decided = true;
            in_think = true;
            r_emitted = 0;
        }
    }

    void feed(const std::string & add, std::string & rd, std::string & cd) {
        rd.clear();
        cd.clear();
        full += add;
        if (!decided) {
            if (full.size() < 7) {
                if (std::string("<think>").compare(0, full.size(), full) == 0) return;  // still ambiguous
                decided = true;
                in_think = false;
            } else if (full.compare(0, 7, "<think>") == 0) {
                decided = true;
                in_think = true;
                r_emitted = 7;
            } else {
                decided = true;
                in_think = false;
            }
        }
        if (in_think) {
            size_t p = full.find("</think>", r_emitted >= 7 ? r_emitted : 7);
            if (p != std::string::npos) {
                if (p > r_emitted) rd = full.substr(r_emitted, p - r_emitted);
                r_emitted = p;
                in_think = false;
                size_t content_start = p + 8;
                if (c_emitted < content_start) c_emitted = content_start;
                if (full.size() > c_emitted) {
                    cd = full.substr(c_emitted);
                    c_emitted = full.size();
                }
                return;
            }
            // hold back a partial </think> at the end
            size_t safe = full.size();
            size_t maxk = std::min<size_t>(7, full.size() - r_emitted);
            for (size_t k = maxk; k >= 1; k--) {
                if (full.compare(full.size() - k, k, "</think>", 0, k) == 0) { safe = full.size() - k; break; }
            }
            if (safe > r_emitted) {
                rd = full.substr(r_emitted, safe - r_emitted);
                r_emitted = safe;
            }
            return;
        }
        if (full.size() > c_emitted) {
            cd = full.substr(c_emitted);
            c_emitted = full.size();
        }
    }

    void flush(std::string & rd, std::string & cd) {
        rd.clear();
        cd.clear();
        if (!decided) {
            // output was a short prefix of "<think>" (or empty)
            if (full.compare(0, full.size(), "<think>", 0, full.size()) == 0) {
                if (full.size() > r_emitted) rd = full.substr(r_emitted);
                r_emitted = full.size();
            } else if (full.size() > c_emitted) {
                cd = full.substr(c_emitted);
                c_emitted = full.size();
            }
            decided = true;
            return;
        }
        if (in_think) {
            if (full.size() > r_emitted) {
                rd = full.substr(r_emitted);
                r_emitted = full.size();
            }
        } else if (full.size() > c_emitted) {
            cd = full.substr(c_emitted);
            c_emitted = full.size();
        }
    }
};

// ---------------------------------------------------------------------------
// generation core
// ---------------------------------------------------------------------------
struct GenParams {
    std::vector<i32> prompt_ids;
    SamplerParams sp;
    int max_tokens = -1;  // -1 => until eos / ctx
    std::vector<std::string> stop;
    bool ignore_eos = false;
    bool extract_thinking = true;
    bool starts_in_think = false;
};

struct GenResult {
    std::string text;
    std::string reasoning;
    std::string content;
    std::string finish_reason = "stop";
    int prompt_tokens = 0;
    int completion_tokens = 0;
};

static GenResult run_generation(ServerState & st, const GenParams & gp,
                                const std::function<void(const std::string &, bool)> & on_delta,
                                const std::function<bool()> & cancelled) {
    const ModelConfig & cfg = st.model.config();
    GenResult res;
    res.prompt_tokens = (int)gp.prompt_ids.size();
    Session & sess = *st.session;

    AF3_CHECK((int)gp.prompt_ids.size() + 1 <= st.args.ctx, "prompt (%zu tokens) exceeds context (%d)",
              gp.prompt_ids.size(), st.args.ctx);
    sess.reset();
    std::vector<float> logits((size_t)cfg.n_vocab);
    sess.forward(gp.prompt_ids.data(), (int)gp.prompt_ids.size(), logits.data());

    Sampler sampler(gp.sp.seed ? gp.sp.seed : st.args.seed);
    std::vector<i32> history = gp.prompt_ids;

    int n_max = gp.max_tokens >= 0 ? gp.max_tokens : (st.args.n_predict >= 0 ? st.args.n_predict : (st.args.ctx - sess.pos()));
    n_max = std::min(n_max, st.args.ctx - sess.pos());
    if (n_max < 0) n_max = 0;

    size_t max_stop_len = 0;
    for (const auto & s : gp.stop) max_stop_len = std::max(max_stop_len, s.size());

    ThinkSplitter splitter(gp.starts_in_think);
    std::string pending;  // unemitted content, held back by max_stop_len for stop detection
    bool hit_stop = false, hit_eos = false, hit_cancel = false;

    auto emit = [&](const std::string & text, bool is_reasoning) {
        if (on_delta && !text.empty()) on_delta(text, is_reasoning);
    };

    for (int i = 0; i < n_max; i++) {
        if (cancelled && cancelled()) { hit_cancel = true; break; }
        if (sess.pos() + 1 > st.args.ctx) break;
        i32 next = sampler.sample(logits.data(), cfg.n_vocab, history, gp.sp);
        if (next == cfg.eos && !gp.ignore_eos) { hit_eos = true; break; }
        history.push_back(next);
        const std::string & bytes = st.tok->token_bytes(next);
        res.text += bytes;
        res.completion_tokens++;

        if (gp.extract_thinking) {
            std::string rd, cd;
            splitter.feed(bytes, rd, cd);
            if (!rd.empty()) {
                res.reasoning += rd;
                emit(rd, true);
            }
            if (!cd.empty()) pending += cd;
            bool matched = false;
            for (const auto & s : gp.stop) {
                size_t p = pending.find(s);
                if (p != std::string::npos) { pending.resize(p); matched = true; break; }
            }
            if (matched) {
                res.content += pending;
                emit(pending, false);
                pending.clear();
                hit_stop = true;
                break;
            }
            if (on_delta && pending.size() > max_stop_len) {
                size_t n = pending.size() - max_stop_len;
                std::string out = pending.substr(0, n);
                res.content += out;
                emit(out, false);
                pending.erase(0, n);
            }
        } else {
            res.content += bytes;
            emit(bytes, false);
        }
        if (i + 1 < n_max) sess.forward(&next, 1, logits.data());
    }

    if (gp.extract_thinking) {
        if (!hit_stop) {
            std::string rd, cd;
            splitter.flush(rd, cd);
            if (!rd.empty()) {
                res.reasoning += rd;
                emit(rd, true);
            }
            if (!cd.empty()) pending += cd;
        }
        // final stop-string check on the held-back tail
        for (const auto & s : gp.stop) {
            size_t p = pending.find(s);
            if (p != std::string::npos) { pending.resize(p); hit_stop = true; break; }
        }
        if (!pending.empty()) {
            res.content += pending;
            emit(pending, false);
            pending.clear();
        }
    }

    if (hit_cancel) res.finish_reason = "cancelled";
    else if (hit_stop || hit_eos) res.finish_reason = "stop";
    else res.finish_reason = "length";
    return res;
}

// ---------------------------------------------------------------------------
// helpers for request/response JSON
// ---------------------------------------------------------------------------
static Json error_json(int code, const std::string & message, const std::string & type = "invalid_request_error") {
    Json root = Json::object();
    Json err = Json::object();
    err.set("message", message);
    err.set("type", type);
    err.set("code", code);
    root.set("error", err);
    return root;
}

static std::string new_id(const char * prefix, ServerState & st) {
    u64 n = st.request_counter.fetch_add(1);
    char buf[96];
    snprintf(buf, sizeof(buf), "%s-%ld-%llu", prefix, (long)time(nullptr), (unsigned long long)n);
    return buf;
}

static bool msg_content_to_string(const Json & content, std::string & out) {
    if (content.is_str()) { out = content.as_str(); return true; }
    if (content.is_null()) { out.clear(); return true; }
    if (content.is_arr()) {
        out.clear();
        for (const Json & part : content.items()) {
            if (part.is_str()) out += part.as_str();
            else if (part.is_obj() && part.get_str("type", "") == "text") out += part.get_str("text", "");
        }
        return true;
    }
    return false;
}

static SamplerParams merge_sampling(const Json & body, const SamplerParams & def) {
    SamplerParams sp = def;
    if (body.has("temperature")) sp.temperature = (float)body.get_num("temperature", sp.temperature);
    if (body.has("top_k")) sp.top_k = body.get_int("top_k", sp.top_k);
    if (body.has("top_p")) sp.top_p = (float)body.get_num("top_p", sp.top_p);
    if (body.has("min_p")) sp.min_p = (float)body.get_num("min_p", sp.min_p);
    if (body.has("repeat_penalty")) sp.repeat_penalty = (float)body.get_num("repeat_penalty", sp.repeat_penalty);
    if (body.has("repeat_last_n")) sp.repeat_last_n = body.get_int("repeat_last_n", sp.repeat_last_n);
    if (body.has("frequency_penalty")) sp.frequency_penalty = (float)body.get_num("frequency_penalty", sp.frequency_penalty);
    if (body.has("presence_penalty")) sp.presence_penalty = (float)body.get_num("presence_penalty", sp.presence_penalty);
    if (body.has("seed")) sp.seed = (u64)body.get_i64("seed", (i64)sp.seed);
    return sp;
}

static void parse_stop(const Json & body, std::vector<std::string> & stop) {
    const Json & j = body.get("stop");
    if (j.is_str()) { if (!j.as_str().empty()) stop.push_back(j.as_str()); }
    else if (j.is_arr()) {
        for (const Json & s : j.items()) if (s.is_str() && !s.as_str().empty()) stop.push_back(s.as_str());
    }
}

static bool check_auth(const HttpRequest & req, ServerState & st, HttpResponder & resp) {
    if (st.args.api_key.empty()) return true;
    std::string auth = req.header("authorization");
    std::string want = "Bearer " + st.args.api_key;
    if (auth != want) {
        resp.send(401, "application/json", error_json(401, "invalid api key", "authentication_error").dump());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// endpoints
// ---------------------------------------------------------------------------
static void handle_chat_completions(ServerState & st, const HttpRequest & req, HttpResponder & resp) {
    if (!check_auth(req, st, resp)) return;
    Json body;
    if (!Json::try_parse(req.body, body) || !body.is_obj()) {
        resp.send(400, "application/json", error_json(400, "invalid JSON body").dump());
        return;
    }
    const Json & messages = body.get("messages");
    if (!messages.is_arr() || messages.size() == 0) {
        resp.send(400, "application/json", error_json(400, "'messages' must be a non-empty array").dump());
        return;
    }
    std::vector<ChatMessage> msgs;
    bool has_system = false;
    for (const Json & m : messages.items()) {
        if (!m.is_obj()) continue;
        ChatMessage cm;
        cm.role = m.get_str("role", "user");
        msg_content_to_string(m.get("content"), cm.content);
        if (m.has("reasoning_content")) cm.thinking = m.get_str("reasoning_content", "");
        else if (m.has("thinking")) cm.thinking = m.get_str("thinking", "");
        else if (m.has("reasoning")) cm.thinking = m.get_str("reasoning", "");
        if (cm.role == "system") has_system = true;
        msgs.push_back(std::move(cm));
    }
    if (!has_system && !st.args.system_prompt.empty()) {
        msgs.insert(msgs.begin(), ChatMessage{"system", st.args.system_prompt, "", ""});
    }

    bool enable_thinking = st.args.enable_thinking;
    if (body.has("enable_thinking")) enable_thinking = body.get_bool("enable_thinking", enable_thinking);
    if (body.has("chat_template_kwargs")) {
        const Json & kw = body.get("chat_template_kwargs");
        if (kw.is_obj() && kw.has("enable_thinking")) {
            enable_thinking = kw.get_bool("enable_thinking", enable_thinking);
        }
    }
    bool preserve_thinking = body.get_bool("preserve_thinking", false);

    ChatTemplateOptions topt;
    topt.add_generation_prompt = true;
    topt.enable_thinking = enable_thinking;
    topt.preserve_thinking = preserve_thinking;
    if (body.has("tools")) topt.tools_json = body.get("tools").dump(-1);

    std::string prompt_text = st.tok->render_chat(msgs, topt);
    GenParams gp;
    gp.prompt_ids = st.tok->tokenize(prompt_text, false, true);
    gp.sp = merge_sampling(body, st.default_sp);
    gp.max_tokens = body.has("max_completion_tokens") ? body.get_int("max_completion_tokens", -1) :
                    body.get_int("max_tokens", -1);
    gp.ignore_eos = body.get_bool("ignore_eos", false);
    gp.starts_in_think = enable_thinking;
    parse_stop(body, gp.stop);
    bool stream = body.get_bool("stream", false);
    bool include_usage = false;
    if (body.has("stream_options") && body.get("stream_options").is_obj()) {
        include_usage = body.get("stream_options").get_bool("include_usage", false);
    }
    std::string id = new_id("chatcmpl", st);
    std::string model_id = body.get_str("model", st.model_id);
    i64 created = (i64)time(nullptr);

    std::lock_guard<std::mutex> lock(st.mu);

    if (!stream) {
        GenResult r = run_generation(st, gp, nullptr, nullptr);
        Json out = Json::object();
        out.set("id", id);
        out.set("object", "chat.completion");
        out.set("created", created);
        out.set("model", model_id);
        Json choices = Json::array();
        Json ch = Json::object();
        ch.set("index", 0);
        Json msg = Json::object();
        msg.set("role", "assistant");
        msg.set("content", r.content);
        if (!r.reasoning.empty()) msg.set("reasoning_content", r.reasoning);
        ch.set("message", msg);
        ch.set("finish_reason", r.finish_reason);
        choices.push(ch);
        out.set("choices", choices);
        Json usage = Json::object();
        usage.set("prompt_tokens", r.prompt_tokens);
        usage.set("completion_tokens", r.completion_tokens);
        usage.set("total_tokens", r.prompt_tokens + r.completion_tokens);
        out.set("usage", usage);
        resp.send(200, "application/json", out.dump());
        return;
    }

    // streaming (SSE, chunked)
    resp.begin_stream(200, "text/event-stream");
    auto emit_chunk = [&](const Json & delta, const char * finish_reason) {
        Json chunk = Json::object();
        chunk.set("id", id);
        chunk.set("object", "chat.completion.chunk");
        chunk.set("created", created);
        chunk.set("model", model_id);
        Json choices = Json::array();
        Json ch = Json::object();
        ch.set("index", 0);
        ch.set("delta", delta);
        if (finish_reason) ch.set("finish_reason", finish_reason);
        else ch.set("finish_reason", nullptr);
        choices.push(ch);
        chunk.set("choices", choices);
        resp.write_chunk("data: " + chunk.dump() + "\n\n");
    };
    Json first_delta = Json::object();
    first_delta.set("role", "assistant");
    emit_chunk(first_delta, nullptr);

    GenResult r = run_generation(st, gp, [&](const std::string & delta, bool is_reasoning) {
        Json d = Json::object();
        d.set(is_reasoning ? "reasoning_content" : "content", delta);
        emit_chunk(d, nullptr);
    }, [&]() { return resp.client_closed(); });

    emit_chunk(Json::object(), r.finish_reason.c_str());
    if (include_usage) {
        Json chunk = Json::object();
        chunk.set("id", id);
        chunk.set("object", "chat.completion.chunk");
        chunk.set("created", created);
        chunk.set("model", model_id);
        chunk.set("choices", Json::array());
        Json usage = Json::object();
        usage.set("prompt_tokens", r.prompt_tokens);
        usage.set("completion_tokens", r.completion_tokens);
        usage.set("total_tokens", r.prompt_tokens + r.completion_tokens);
        chunk.set("usage", usage);
        resp.write_chunk("data: " + chunk.dump() + "\n\n");
    }
    resp.write_chunk("data: [DONE]\n\n");
    resp.end_stream();
}

static void handle_completions(ServerState & st, const HttpRequest & req, HttpResponder & resp) {
    if (!check_auth(req, st, resp)) return;
    Json body;
    if (!Json::try_parse(req.body, body) || !body.is_obj()) {
        resp.send(400, "application/json", error_json(400, "invalid JSON body").dump());
        return;
    }
    const Json & jprompt = body.get("prompt");
    std::string prompt;
    if (jprompt.is_str()) prompt = jprompt.as_str();
    else if (jprompt.is_arr() && jprompt.size() > 0 && jprompt.items()[0].is_str()) prompt = jprompt.items()[0].as_str();
    else {
        resp.send(400, "application/json", error_json(400, "'prompt' must be a string or array of strings").dump());
        return;
    }
    GenParams gp;
    gp.prompt_ids = st.tok->tokenize(prompt, st.model.config().add_bos, false);
    gp.sp = merge_sampling(body, st.default_sp);
    gp.max_tokens = body.get_int("max_tokens", -1);
    gp.ignore_eos = body.get_bool("ignore_eos", false);
    parse_stop(body, gp.stop);
    bool stream = body.get_bool("stream", false);
    std::string id = new_id("cmpl", st);
    std::string model_id = body.get_str("model", st.model_id);
    i64 created = (i64)time(nullptr);

    std::lock_guard<std::mutex> lock(st.mu);

    if (!stream) {
        GenResult r = run_generation(st, gp, nullptr, nullptr);
        Json out = Json::object();
        out.set("id", id);
        out.set("object", "text_completion");
        out.set("created", created);
        out.set("model", model_id);
        Json choices = Json::array();
        Json ch = Json::object();
        ch.set("index", 0);
        ch.set("text", r.content);
        ch.set("finish_reason", r.finish_reason);
        choices.push(ch);
        out.set("choices", choices);
        Json usage = Json::object();
        usage.set("prompt_tokens", r.prompt_tokens);
        usage.set("completion_tokens", r.completion_tokens);
        usage.set("total_tokens", r.prompt_tokens + r.completion_tokens);
        out.set("usage", usage);
        resp.send(200, "application/json", out.dump());
        return;
    }

    resp.begin_stream(200, "text/event-stream");
    auto emit_chunk = [&](const std::string & text, const char * finish_reason) {
        Json chunk = Json::object();
        chunk.set("id", id);
        chunk.set("object", "text_completion");
        chunk.set("created", created);
        chunk.set("model", model_id);
        Json choices = Json::array();
        Json ch = Json::object();
        ch.set("index", 0);
        ch.set("text", text);
        if (finish_reason) ch.set("finish_reason", finish_reason);
        else ch.set("finish_reason", nullptr);
        choices.push(ch);
        chunk.set("choices", choices);
        resp.write_chunk("data: " + chunk.dump() + "\n\n");
    };
    GenResult r = run_generation(st, gp, [&](const std::string & delta, bool) {
        emit_chunk(delta, nullptr);
    }, [&]() { return resp.client_closed(); });
    emit_chunk("", r.finish_reason.c_str());
    resp.write_chunk("data: [DONE]\n\n");
    resp.end_stream();
}

static void handle_props(ServerState & st, HttpResponder & resp) {
    const ModelConfig & c = st.model.config();
    Json out = Json::object();
    out.set("model_path", st.args.model_path);
    out.set("model_name", c.name);
    out.set("model_id", st.model_id);
    out.set("arch", c.arch);
    out.set("n_ctx", st.args.ctx);
    out.set("n_layers", c.n_layers);
    out.set("n_embd", c.n_embd);
    out.set("n_ff", c.n_ff);
    out.set("n_head", c.n_head);
    out.set("head_dim", c.head_dim);
    out.set("n_vocab", c.n_vocab);
    out.set("n_threads", st.args.threads);
    out.set("kernel", kernel_backend_name());
    out.set("total_weights_mib", (double)st.model.file().total_weight_bytes() / (1024.0 * 1024.0));
    Json dsp = Json::object();
    dsp.set("temperature", st.default_sp.temperature);
    dsp.set("top_k", st.default_sp.top_k);
    dsp.set("top_p", st.default_sp.top_p);
    dsp.set("min_p", st.default_sp.min_p);
    dsp.set("repeat_penalty", st.default_sp.repeat_penalty);
    dsp.set("repeat_last_n", st.default_sp.repeat_last_n);
    out.set("default_generation_settings", dsp);
    resp.send(200, "application/json", out.dump());
}

static void handle_models(ServerState & st, HttpResponder & resp) {
    Json out = Json::object();
    out.set("object", "list");
    Json data = Json::array();
    Json m = Json::object();
    m.set("id", st.model_id);
    m.set("object", "model");
    m.set("created", (i64)st.started);
    m.set("owned_by", "armlfm3");
    data.push(m);
    out.set("data", data);
    resp.send(200, "application/json", out.dump());
}

static void handle_tokenize(ServerState & st, const HttpRequest & req, HttpResponder & resp) {
    Json body;
    if (!Json::try_parse(req.body, body) || !body.is_obj()) {
        resp.send(400, "application/json", error_json(400, "invalid JSON body").dump());
        return;
    }
    std::string content = body.get_str("content", "");
    auto ids = st.tok->tokenize(content, false, true);
    Json out = Json::object();
    Json toks = Json::array();
    for (i32 id : ids) toks.push(id);
    out.set("tokens", toks);
    resp.send(200, "application/json", out.dump());
}

// ---------------------------------------------------------------------------
int main(int argc, char ** argv) {
    ServerArgs a;
    bool verbose = false;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw Error("missing value for " + arg);
            return argv[++i];
        };
        try {
            if (arg == "-m" || arg == "--model") a.model_path = next();
            else if (arg == "--host") a.host = next();
            else if (arg == "--port") a.port = std::stoi(next());
            else if (arg == "--api-key") a.api_key = next();
            else if (arg == "-c" || arg == "--ctx-size" || arg == "--ctx") a.ctx = std::stoi(next());
            else if (arg == "-t" || arg == "--threads") a.threads = std::stoi(next());
            else if (arg == "-s" || arg == "--system") a.system_prompt = next();
            else if (arg == "--enable-thinking") a.enable_thinking = true;
            else if (arg == "--no-thinking") a.enable_thinking = false;
            else if (arg == "-n" || arg == "--n-predict") a.n_predict = std::stoi(next());
            else if (arg == "--temp" || arg == "--temperature") a.sp.temperature = std::stof(next());
            else if (arg == "--top-k") a.sp.top_k = std::stoi(next());
            else if (arg == "--top-p") a.sp.top_p = std::stof(next());
            else if (arg == "--min-p") a.sp.min_p = std::stof(next());
            else if (arg == "--repeat-penalty") a.sp.repeat_penalty = std::stof(next());
            else if (arg == "--repeat-last-n") a.sp.repeat_last_n = std::stoi(next());
            else if (arg == "--seed") a.seed = std::stoull(next());
            else if (arg == "-v" || arg == "--verbose") { verbose = true; g_log_level = 2; }
            else if (arg == "-q" || arg == "--quiet") g_log_level = 0;
            else if (arg == "-h" || arg == "--help" || arg == "--usage") { usage(argv[0]); return 0; }
            else if (arg == "--version") { printf("armlfm-server 0.1.0 (kernel: %s)\n", kernel_backend_name()); return 0; }
            else throw Error("unknown argument: " + arg);
        } catch (const std::exception & e) {
            fprintf(stderr, "error: %s\n", e.what());
            usage(argv[0]);
            return 1;
        }
    }
    if (a.model_path.empty()) {
        usage(argv[0]);
        return 1;
    }
    if (a.threads <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        a.threads = (int)(hc == 0 ? 4 : std::min(hc, 6u));
    }
    (void)verbose;

    try {
        ServerState st;
        st.args = a;
        st.default_sp = a.sp;
        st.default_sp.seed = a.seed;
        st.model.load(a.model_path, a.threads);
        st.tok = &st.model.tokenizer();
        const ModelConfig & cfg = st.model.config();
        if (a.ctx <= 0) a.ctx = std::min(cfg.context_length > 0 ? cfg.context_length : 2048, 2048);
        if (cfg.context_length > 0 && a.ctx > cfg.context_length) a.ctx = cfg.context_length;
        st.args.ctx = a.ctx;
        st.session = st.model.create_session(a.ctx);
        st.model_id = cfg.name.empty() ? "lfm3" : cfg.name;
        for (auto & ch : st.model_id) if (ch == ' ') ch = '-';
        st.started = time(nullptr);

        HttpServer server;
        server.run(a.host, a.port, [&](const HttpRequest & req, HttpResponder & resp) {
            AF3_LOG_DEBUG("%s %s\n", req.method.c_str(), req.path.c_str());
            if (req.method == "OPTIONS") {
                resp.send(204, "text/plain", "");
                return;
            }
            if (req.method == "GET" && req.path == "/health") {
                resp.send(200, "application/json", "{\"status\":\"ok\"}");
                return;
            }
            if (req.method == "GET" && (req.path == "/props" || req.path == "/v1/props")) {
                handle_props(st, resp);
                return;
            }
            if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
                handle_models(st, resp);
                return;
            }
            if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
                handle_chat_completions(st, req, resp);
                return;
            }
            if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
                handle_completions(st, req, resp);
                return;
            }
            if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
                handle_tokenize(st, req, resp);
                return;
            }
            resp.send(404, "application/json", error_json(404, "unknown endpoint: " + req.path, "not_found_error").dump());
        });
    } catch (const std::exception & e) {
        fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
    return 0;
}
