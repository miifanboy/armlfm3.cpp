// armlfm3.cpp - LFM3 hybrid model (conv + SWA/global attention) inference engine
// SPDX-License-Identifier: MIT
#pragma once

#include "common.h"
#include "format.h"
#include "kernels.h"
#include "threadpool.h"
#include "tokenizer.h"

namespace af3 {

struct ModelConfig {
    std::string name;
    std::string arch = "lfm3";
    int n_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int head_dim = 0;
    int n_vocab = 0;
    float rms_eps = 1e-5f;
    float rope_theta = 1e6f;
    float rope_theta_swa = 1e4f;
    int sliding_window = 0;
    int context_length = 0;
    int shortconv_l_cache = 0;
    bool tied_embeddings = true;
    int bos = 0, eos = 0, pad = 0;
    bool add_bos = false;
    std::vector<int> layer_kv_heads;  // 0 => conv layer, >0 => attention layer
    std::vector<int> layer_swa;       // 1 => sliding window attention
};

struct LayerWeights {
    bool is_conv = false;
    bool is_swa = false;
    int n_head_kv = 0;

    const float * attn_norm = nullptr;
    const float * ffn_norm = nullptr;
    const float * post_attn_norm = nullptr;   // optional
    const float * post_ffn_norm = nullptr;    // optional

    QMat ffn_gate, ffn_up, ffn_down;

    // shortconv layer
    QMat conv_in, conv_out;
    const float * conv_kernel = nullptr;      // [l_cache][n_embd]

    // attention layer
    QMat wq, wk, wv, wo, w_gate;              // w_gate: [n_head][n_embd]
    const float * q_norm = nullptr;           // [head_dim]
    const float * k_norm = nullptr;           // [head_dim]
    const float * rope_freqs = nullptr;       // optional [head_dim/2]
};

class Session;

class Model {
public:
    void load(const std::string & path, int n_threads);

    const ModelConfig & config() const { return cfg_; }
    const Tokenizer & tokenizer() const { return tok_; }
    const Af3File & file() const { return file_; }
    const LayerWeights & layer(int i) const { return layers_[(size_t)i]; }
    const QMat & tok_embd() const { return tok_embd_; }
    const QMat & lm_head() const { return output_; }
    const float * output_norm() const { return output_norm_; }
    ThreadPool & pool() const { return *pool_; }
    int n_threads() const { return pool_->n_threads(); }
    int n_ctx_train() const { return cfg_.context_length; }

    std::unique_ptr<Session> create_session(int max_ctx = 0, int chunk = 64) const;

private:
    Af3File file_;
    ModelConfig cfg_;
    Tokenizer tok_;
    QMat tok_embd_, output_;
    const float * output_norm_ = nullptr;
    std::vector<LayerWeights> layers_;
    std::unique_ptr<ThreadPool> pool_;
};

class Session {
public:
    Session(const Model & m, int max_ctx, int chunk = 64);

    void reset();
    int pos() const { return pos_; }
    int max_ctx() const { return max_ctx_; }
    const Model & model() const { return m_; }

    // Process n tokens starting at the current position. When logits_out != nullptr:
    //   logits_all == false: logits_out[n_vocab] receives the logits of the last token.
    //   logits_all == true : logits_out[n * n_vocab] receives logits of every token.
    void forward(const i32 * tokens, int n, float * logits_out, bool logits_all = false);

private:
    const Model & m_;
    int max_ctx_;
    int pos_ = 0;
    int chunk_ = 64;
    int kv_dim_ = 0;
    int Kmax_ = 0;
    int n_threads_ = 1;

    struct LayerCache {
        int cache_len = 0;
        std::vector<float> k;  // [cache_len][kv_dim]
        std::vector<float> v;  // [cache_len][kv_dim]
    };
    std::vector<LayerCache> kv_;
    std::vector<std::vector<float>> conv_win_;  // per conv layer: [l_cache][n_embd]

    // scratch buffers (sized for chunk_ tokens)
    float * buf_ = nullptr;
    size_t buf_size_ = 0;
    i8 * act_q_ = nullptr;
    u16 * act_d_ = nullptr;
    float * scores_ = nullptr;

    // buffer slices (all [chunk_][...])
    float * x_ = nullptr;
    float * xn_ = nullptr;
    float * h_ = nullptr;
    float * tmp_ = nullptr;
    float * proj_ = nullptr;
    float * q_ = nullptr;
    float * k_ = nullptr;
    float * v_ = nullptr;
    float * gate_ = nullptr;
    float * ff_gate_ = nullptr;
    float * ff_up_ = nullptr;
    float * ff_act_ = nullptr;

    void alloc_buffers();
    void forward_chunk(const i32 * tokens, int T, u64 start_pos, float * logits_out, bool logits_all);
    void quantize_rows(const float * src, int T, u64 cols, u64 src_stride, i8 * dq, u16 * dd);
};

} // namespace af3
