// armlfm3.cpp - LFM3 hybrid model inference engine
// SPDX-License-Identifier: MIT
#include "model.h"

namespace af3 {

// ---------------------------------------------------------------------------
// Model loading
// ---------------------------------------------------------------------------
static const float * bind_f32_1d(const Af3File & f, const std::string & name, u64 n, bool required = true) {
    const Af3TensorEntry * e = f.find(name);
    if (!e) {
        AF3_CHECK(!required, "af3: missing tensor '%s'", name.c_str());
        return nullptr;
    }
    return (const float *)f.tensor_data(name, Af3Dtype::F32, {n});
}

static QMat bind_qmat(const Af3File & f, const std::string & name, u64 rows, u64 cols, bool required = true) {
    QMat q;
    const Af3TensorEntry * e = f.find(name);
    if (!e) {
        AF3_CHECK(!required, "af3: missing tensor '%s'", name.c_str());
        return q;
    }
    AF3_CHECK(e->dtype == Af3Dtype::Q4G || e->dtype == Af3Dtype::Q8G,
              "af3: tensor '%s' must be q4g/q8g, got %s", name.c_str(), af3_dtype_name(e->dtype));
    f.tensor_data(name, e->dtype, {rows, cols});
    q.data = f.tensor_ptr(*e);
    q.rows = rows;
    q.cols = cols;
    q.dtype = e->dtype;
    return q;
}

void Model::load(const std::string & path, int n_threads) {
    file_.open(path);
    const Json & cfg = file_.config();

    cfg_.name = cfg.get_str("name", "LFM3");
    cfg_.arch = cfg.get_str("arch", "lfm3");
    AF3_CHECK(cfg_.arch == "lfm3", "unsupported arch '%s'", cfg_.arch.c_str());
    cfg_.n_layers = cfg.get_int("n_layers", 0);
    cfg_.n_embd = cfg.get_int("n_embd", 0);
    cfg_.n_ff = cfg.get_int("n_ff", 0);
    cfg_.n_head = cfg.get_int("n_head", 0);
    cfg_.head_dim = cfg.get_int("head_dim", 0);
    cfg_.n_vocab = cfg.get_int("n_vocab", 0);
    cfg_.rms_eps = (float)cfg.get_num("rms_eps", 1e-5);
    cfg_.rope_theta = (float)cfg.get_num("rope_theta", 1e6);
    cfg_.rope_theta_swa = (float)cfg.get_num("rope_theta_swa", 1e4);
    cfg_.sliding_window = cfg.get_int("sliding_window", 0);
    cfg_.context_length = cfg.get_int("context_length", 0);
    cfg_.shortconv_l_cache = cfg.get_int("shortconv_l_cache", 0);
    cfg_.tied_embeddings = cfg.get_bool("tied_embeddings", true);
    cfg_.bos = cfg.get_int("bos_token_id", 0);
    cfg_.eos = cfg.get_int("eos_token_id", 0);
    cfg_.pad = cfg.get_int("pad_token_id", 0);
    cfg_.add_bos = cfg.get_bool("add_bos_token", false);

    const Json & jkv = cfg.get("layer_kv_heads");
    const Json & jswa = cfg.get("layer_swa");
    AF3_CHECK(jkv.is_arr() && (int)jkv.size() == cfg_.n_layers, "bad layer_kv_heads");
    AF3_CHECK(jswa.is_arr() && (int)jswa.size() == cfg_.n_layers, "bad layer_swa");
    cfg_.layer_kv_heads.resize((size_t)cfg_.n_layers);
    cfg_.layer_swa.resize((size_t)cfg_.n_layers);
    for (int i = 0; i < cfg_.n_layers; i++) {
        cfg_.layer_kv_heads[(size_t)i] = jkv.items()[(size_t)i].as_int();
        cfg_.layer_swa[(size_t)i] = jswa.items()[(size_t)i].as_int();
    }

    AF3_CHECK(cfg_.n_embd % cfg_.n_head == 0 || cfg_.head_dim * cfg_.n_head == cfg_.n_embd,
              "bad n_head/head_dim");
    if (cfg_.rms_eps <= 0) cfg_.rms_eps = 1e-5f;
    if (cfg_.sliding_window <= 0) cfg_.sliding_window = 256;

    // tokenizer
    u64 tok_size = 0;
    const u8 * tok_blob = file_.tokenizer_blob(tok_size);
    tok_.load(tok_blob, tok_size);

    // embedding + output
    tok_embd_ = bind_qmat(file_, "token_embd.weight", (u64)cfg_.n_vocab, (u64)cfg_.n_embd);
    if (cfg_.tied_embeddings) {
        output_ = tok_embd_;
    } else {
        output_ = bind_qmat(file_, "output.weight", (u64)cfg_.n_vocab, (u64)cfg_.n_embd);
    }
    output_norm_ = bind_f32_1d(file_, "output_norm.weight", (u64)cfg_.n_embd);

    const float * rope_freqs = nullptr;
    if (const Af3TensorEntry * e = file_.find("rope_freqs.weight")) {
        AF3_CHECK(e->dtype == Af3Dtype::F32 && e->rank == 1 && e->dims[0] == (u64)cfg_.head_dim / 2,
                  "bad rope_freqs.weight");
        rope_freqs = (const float *)file_.tensor_ptr(*e);
    }

    layers_.assign((size_t)cfg_.n_layers, LayerWeights{});
    for (int i = 0; i < cfg_.n_layers; i++) {
        LayerWeights & L = layers_[(size_t)i];
        std::string pfx = "blk." + std::to_string(i) + ".";
        u64 ne = (u64)cfg_.n_embd;
        u64 nff = (u64)cfg_.n_ff;
        L.n_head_kv = cfg_.layer_kv_heads[(size_t)i];
        L.is_conv = L.n_head_kv == 0;
        L.is_swa = cfg_.layer_swa[(size_t)i] != 0;

        L.attn_norm = bind_f32_1d(file_, pfx + "attn_norm.weight", ne);
        L.ffn_norm = bind_f32_1d(file_, pfx + "ffn_norm.weight", ne);
        L.post_attn_norm = bind_f32_1d(file_, pfx + "post_attention_norm.weight", ne, false);
        L.post_ffn_norm = bind_f32_1d(file_, pfx + "post_ffw_norm.weight", ne, false);

        L.ffn_gate = bind_qmat(file_, pfx + "ffn_gate.weight", nff, ne);
        L.ffn_up = bind_qmat(file_, pfx + "ffn_up.weight", nff, ne);
        L.ffn_down = bind_qmat(file_, pfx + "ffn_down.weight", ne, nff);

        if (L.is_conv) {
            AF3_CHECK(cfg_.shortconv_l_cache >= 2, "shortconv_l_cache must be >= 2");
            L.conv_kernel = (const float *)file_.tensor_data(
                pfx + "shortconv.conv.weight", Af3Dtype::F32,
                {(u64)cfg_.shortconv_l_cache, ne});
            L.conv_in = bind_qmat(file_, pfx + "shortconv.in_proj.weight", 3 * ne, ne);
            L.conv_out = bind_qmat(file_, pfx + "shortconv.out_proj.weight", ne, ne);
        } else {
            u64 kv_dim = (u64)L.n_head_kv * (u64)cfg_.head_dim;
            u64 q_dim = (u64)cfg_.n_head * (u64)cfg_.head_dim;
            L.wq = bind_qmat(file_, pfx + "attn_q.weight", q_dim, ne);
            L.wk = bind_qmat(file_, pfx + "attn_k.weight", kv_dim, ne);
            L.wv = bind_qmat(file_, pfx + "attn_v.weight", kv_dim, ne);
            L.wo = bind_qmat(file_, pfx + "attn_output.weight", ne, q_dim);
            L.w_gate = bind_qmat(file_, pfx + "attn_gate.weight", (u64)cfg_.n_head, ne);
            L.q_norm = bind_f32_1d(file_, pfx + "attn_q_norm.weight", (u64)cfg_.head_dim);
            L.k_norm = bind_f32_1d(file_, pfx + "attn_k_norm.weight", (u64)cfg_.head_dim);
            L.rope_freqs = L.is_swa ? nullptr : rope_freqs;
            AF3_CHECK(cfg_.n_head % L.n_head_kv == 0, "n_head not divisible by n_head_kv");
        }
    }

    pool_ = std::make_unique<ThreadPool>(n_threads);
    AF3_LOG_INFO("model: %s | arch %s | %d layers | %d embd | %d ff | %d heads | ctx %d | kernel %s | threads %d\n",
                 cfg_.name.c_str(), cfg_.arch.c_str(), cfg_.n_layers, cfg_.n_embd, cfg_.n_ff,
                 cfg_.n_head, cfg_.context_length, kernel_backend_name(), n_threads);
}

std::unique_ptr<Session> Model::create_session(int max_ctx, int chunk) const {
    if (max_ctx <= 0) max_ctx = cfg_.context_length > 0 ? cfg_.context_length : 2048;
    return std::make_unique<Session>(*this, max_ctx, chunk);
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------
Session::Session(const Model & m, int max_ctx, int chunk) : m_(m), max_ctx_(max_ctx) {
    const ModelConfig & c = m_.config();
    kv_dim_ = 0;
    for (int i = 0; i < c.n_layers; i++) {
        if (c.layer_kv_heads[(size_t)i] > 0) kv_dim_ = c.layer_kv_heads[(size_t)i] * c.head_dim;
    }
    AF3_CHECK(kv_dim_ > 0, "model has no attention layers");
    Kmax_ = std::max(c.n_embd, c.n_ff);
    n_threads_ = m_.n_threads();
    chunk_ = std::min(64, std::max(1, chunk));
    alloc_buffers();
    reset();
}

void Session::alloc_buffers() {
    const ModelConfig & c = m_.config();
    const u64 ne = (u64)c.n_embd;
    const u64 nff = (u64)c.n_ff;
    const u64 T = (u64)chunk_;

    // KV caches
    kv_.resize((size_t)c.n_layers);
    conv_win_.resize((size_t)c.n_layers);
    for (int i = 0; i < c.n_layers; i++) {
        if (c.layer_kv_heads[(size_t)i] > 0) {
            LayerCache & lc = kv_[(size_t)i];
            // SWA layers use a ring buffer large enough to hold the window plus the whole
            // prefill chunk, so writing a chunk's K/V never overwrites keys still needed
            // by earlier queries of the same chunk.
            if (c.layer_swa[(size_t)i]) {
                lc.cache_len = c.sliding_window + chunk_;
            } else {
                lc.cache_len = max_ctx_;
            }
            lc.k.resize((size_t)lc.cache_len * (size_t)kv_dim_);
            lc.v.resize((size_t)lc.cache_len * (size_t)kv_dim_);
        } else {
            conv_win_[(size_t)i].resize((size_t)c.shortconv_l_cache * (size_t)c.n_embd);
        }
    }

    size_t n_floats = 0;
    auto add = [&](u64 count) { size_t off = n_floats; n_floats = align_up(n_floats + (size_t)count, (size_t)16); return off; };
    size_t off_x = add(T * ne);
    size_t off_xn = add(T * ne);
    size_t off_h = add(T * ne);
    size_t off_tmp = add(T * ne);
    size_t off_proj = add(T * 3 * ne);
    size_t off_q = add(T * (u64)c.n_head * (u64)c.head_dim);
    size_t off_k = add(T * (u64)kv_dim_);
    size_t off_v = add(T * (u64)kv_dim_);
    size_t off_gate = add(T * (u64)c.n_head);
    size_t off_ffg = add(T * nff);
    size_t off_ffu = add(T * nff);
    size_t off_ffa = add(T * nff);

    buf_size_ = n_floats * sizeof(float);
    buf_ = (float *)af3_alloc(buf_size_);
    x_ = buf_ + off_x;
    xn_ = buf_ + off_xn;
    h_ = buf_ + off_h;
    tmp_ = buf_ + off_tmp;
    proj_ = buf_ + off_proj;
    q_ = buf_ + off_q;
    k_ = buf_ + off_k;
    v_ = buf_ + off_v;
    gate_ = buf_ + off_gate;
    ff_gate_ = buf_ + off_ffg;
    ff_up_ = buf_ + off_ffu;
    ff_act_ = buf_ + off_ffa;

    act_q_ = (i8 *)af3_alloc((size_t)T * (size_t)Kmax_);
    act_d_ = (u16 *)af3_alloc((size_t)T * (size_t)(Kmax_ / AF3_GROUP) * sizeof(u16));
    int max_seq = std::max(max_ctx_, c.sliding_window);
    scores_ = (float *)af3_alloc((size_t)n_threads_ * (size_t)max_seq * sizeof(float));
}

void Session::reset() {
    pos_ = 0;
    for (auto & lc : kv_) {
        std::fill(lc.k.begin(), lc.k.end(), 0.0f);
        std::fill(lc.v.begin(), lc.v.end(), 0.0f);
    }
    for (auto & w : conv_win_) std::fill(w.begin(), w.end(), 0.0f);
}

void Session::quantize_rows(const float * src, int T, u64 cols, u64 src_stride, i8 * dq, u16 * dd) {
    const u64 nb = cols / AF3_GROUP;
    m_.pool().parallel_for((i64)T, [&](int, i64 t0, i64 t1) {
        for (i64 t = t0; t < t1; t++) {
            quantize_act_q8(src + (size_t)t * src_stride, cols, dq + (size_t)t * cols, dd + (size_t)t * nb);
        }
    });
}

void Session::forward(const i32 * tokens, int n, float * logits_out, bool logits_all) {
    const ModelConfig & c = m_.config();
    AF3_CHECK(pos_ + n <= max_ctx_, "context length exceeded: %d + %d > %d", pos_, n, max_ctx_);
    int done = 0;
    while (done < n) {
        int tc = std::min(chunk_, n - done);
        bool is_last = (done + tc == n);
        float * lo = nullptr;
        bool la = false;
        if (logits_out) {
            if (logits_all) {
                lo = logits_out + (size_t)done * (size_t)c.n_vocab;
                la = true;
            } else if (is_last) {
                lo = logits_out;
                la = false;
            }
        }
        forward_chunk(tokens + done, tc, (u64)(pos_ + done), lo, la);
        done += tc;
    }
    pos_ += n;
}

void Session::forward_chunk(const i32 * tokens, int T, u64 start_pos, float * logits_out, bool logits_all) {
    const ModelConfig & c = m_.config();
    ThreadPool & pool = m_.pool();
    const u64 ne = (u64)c.n_embd;
    const u64 nff = (u64)c.n_ff;
    const u64 n_head = (u64)c.n_head;
    const u64 head_dim = (u64)c.head_dim;
    const u64 kv_dim = (u64)kv_dim_;
    const float eps = c.rms_eps;

    // embeddings
    for (int t = 0; t < T; t++) {
        i32 tok = tokens[t];
        AF3_CHECK(tok >= 0 && tok < c.n_vocab, "token id %d out of range", tok);
        dequant_row(m_.tok_embd(), (u64)tok, x_ + (size_t)t * ne);
    }

    for (int il = 0; il < c.n_layers; il++) {
        const LayerWeights & L = m_.layer(il);

        // pre-attention norm
        for (int t = 0; t < T; t++) {
            rmsnorm_f32(x_ + (size_t)t * ne, L.attn_norm, ne, eps, xn_ + (size_t)t * ne);
        }

        float * block_out = tmp_;

        if (L.is_conv) {
            quantize_rows(xn_, T, ne, ne, act_q_, act_d_);
            gemm_q(pool, L.conv_in, act_q_, act_d_, T, proj_, 3 * ne);
            const u64 l_cache = (u64)c.shortconv_l_cache;
            auto & win = conv_win_[(size_t)il];
            for (int t = 0; t < T; t++) {
                const float * b = proj_ + (size_t)t * 3 * ne;
                const float * cc = b + ne;
                const float * xx = b + 2 * ne;
                float * bx = tmp_ + (size_t)t * ne;
                vec_mul_f32(bx, b, xx, ne);
                if (l_cache > 1) {
                    memmove(win.data(), win.data() + ne, (size_t)(l_cache - 1) * ne * sizeof(float));
                }
                memcpy(win.data() + (l_cache - 1) * ne, bx, ne * sizeof(float));
                float * y = h_ + (size_t)t * ne;
                shortconv_step_f32(win.data(), L.conv_kernel, l_cache, ne, y);
                vec_mul_f32(y, y, cc, ne);
            }
            quantize_rows(h_, T, ne, ne, act_q_, act_d_);
            gemm_q(pool, L.conv_out, act_q_, act_d_, T, block_out, ne);
        } else {
            const u64 n_head_kv = (u64)L.n_head_kv;
            const u64 q_dim = n_head * head_dim;
            const bool is_swa = L.is_swa;
            const float theta = is_swa ? c.rope_theta_swa : c.rope_theta;
            LayerCache & lc = kv_[(size_t)il];

            quantize_rows(xn_, T, ne, ne, act_q_, act_d_);
            gemm_q(pool, L.wq, act_q_, act_d_, T, q_, q_dim);
            gemm_q(pool, L.wk, act_q_, act_d_, T, k_, kv_dim);
            gemm_q(pool, L.wv, act_q_, act_d_, T, v_, kv_dim);
            gemm_q(pool, L.w_gate, act_q_, act_d_, T, gate_, n_head);

            for (int t = 0; t < T; t++) {
                u64 pos = start_pos + (u64)t;
                float * qt = q_ + (size_t)t * q_dim;
                float * kt = k_ + (size_t)t * kv_dim;
                for (u64 h = 0; h < n_head; h++) {
                    rmsnorm_f32(qt + h * head_dim, L.q_norm, head_dim, eps, qt + h * head_dim);
                }
                for (u64 h = 0; h < n_head_kv; h++) {
                    rmsnorm_f32(kt + h * head_dim, L.k_norm, head_dim, eps, kt + h * head_dim);
                }
                rope_neox_f32(qt, head_dim, n_head, pos, theta, L.rope_freqs);
                rope_neox_f32(kt, head_dim, n_head_kv, pos, theta, L.rope_freqs);

                u64 slot = is_swa ? (pos % (u64)lc.cache_len) : pos;
                memcpy(lc.k.data() + slot * kv_dim, kt, kv_dim * sizeof(float));
                memcpy(lc.v.data() + slot * kv_dim, v_ + (size_t)t * kv_dim, kv_dim * sizeof(float));
            }

            // attention
            const float attn_scale = 1.0f / sqrtf((float)head_dim);
            const u64 group = n_head / n_head_kv;
            const int max_seq = std::max(max_ctx_, c.sliding_window);
            pool.parallel_for((i64)(T * (int)n_head), [&](int tid, i64 t0, i64 t1) {
                float * sbuf = scores_ + (size_t)tid * (size_t)max_seq;
                for (i64 task = t0; task < t1; task++) {
                    int t = (int)(task / (i64)n_head);
                    u64 h = (u64)(task % (i64)n_head);
                    u64 pos = start_pos + (u64)t;
                    u64 kstart = 0;
                    if (is_swa) {
                        u64 w = (u64)c.sliding_window;
                        kstart = (pos + 1 > w) ? (pos + 1 - w) : 0;
                    }
                    u64 n_keys = pos - kstart + 1;
                    u64 kvh = h / group;
                    const float * qvec = q_ + (size_t)t * q_dim + h * head_dim;
                    for (u64 i = 0; i < n_keys; i++) {
                        u64 p = kstart + i;
                        u64 slot = is_swa ? (p % (u64)lc.cache_len) : p;
                        const float * kvec = lc.k.data() + slot * kv_dim + kvh * head_dim;
                        sbuf[i] = vec_dot_f32(qvec, kvec, head_dim) * attn_scale;
                    }
                    softmax_f32(sbuf, n_keys);
                    float * o = h_ + (size_t)t * q_dim + h * head_dim;
                    memset(o, 0, head_dim * sizeof(float));
                    for (u64 i = 0; i < n_keys; i++) {
                        u64 p = kstart + i;
                        u64 slot = is_swa ? (p % (u64)lc.cache_len) : p;
                        const float * vvec = lc.v.data() + slot * kv_dim + kvh * head_dim;
                        vec_axpy_f32(o, vvec, sbuf[i], head_dim);
                    }
                    float g = 1.0f / (1.0f + expf(-gate_[(size_t)t * n_head + h]));
                    for (u64 d = 0; d < head_dim; d++) o[d] *= g;
                }
            });
            quantize_rows(h_, T, ne, ne, act_q_, act_d_);
            gemm_q(pool, L.wo, act_q_, act_d_, T, block_out, ne);
        }

        // residual + post-attention norm
        for (int t = 0; t < T; t++) {
            float * bo = block_out + (size_t)t * ne;
            if (L.post_attn_norm) rmsnorm_f32(bo, L.post_attn_norm, ne, eps, bo);
            vec_add_f32(x_ + (size_t)t * ne, x_ + (size_t)t * ne, bo, ne);
        }

        // FFN block
        for (int t = 0; t < T; t++) {
            rmsnorm_f32(x_ + (size_t)t * ne, L.ffn_norm, ne, eps, xn_ + (size_t)t * ne);
        }
        quantize_rows(xn_, T, ne, ne, act_q_, act_d_);
        gemm_q(pool, L.ffn_gate, act_q_, act_d_, T, ff_gate_, nff);
        gemm_q(pool, L.ffn_up, act_q_, act_d_, T, ff_up_, nff);
        for (int t = 0; t < T; t++) {
            silu_mul_f32(ff_gate_ + (size_t)t * nff, ff_up_ + (size_t)t * nff, nff,
                         ff_act_ + (size_t)t * nff);
        }
        quantize_rows(ff_act_, T, nff, nff, act_q_, act_d_);
        gemm_q(pool, L.ffn_down, act_q_, act_d_, T, tmp_, ne);
        for (int t = 0; t < T; t++) {
            float * fo = tmp_ + (size_t)t * ne;
            if (L.post_ffn_norm) rmsnorm_f32(fo, L.post_ffn_norm, ne, eps, fo);
            vec_add_f32(x_ + (size_t)t * ne, x_ + (size_t)t * ne, fo, ne);
        }
    }

    if (logits_out) {
        if (logits_all) {
            for (int t = 0; t < T; t++) {
                rmsnorm_f32(x_ + (size_t)t * ne, m_.output_norm(), ne, eps, xn_ + (size_t)t * ne);
            }
            quantize_rows(xn_, T, ne, ne, act_q_, act_d_);
            gemm_q(pool, m_.lm_head(), act_q_, act_d_, T, logits_out, (u64)c.n_vocab);
        } else {
            rmsnorm_f32(x_ + (size_t)(T - 1) * ne, m_.output_norm(), ne, eps, xn_);
            quantize_rows(xn_, 1, ne, ne, act_q_, act_d_);
            gemv_q(pool, m_.lm_head(), act_q_, act_d_, logits_out);
        }
    }
}

} // namespace af3
