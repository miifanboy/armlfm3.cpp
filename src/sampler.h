// armlfm3.cpp - token sampler (temperature, top-k, top-p, min-p, penalties, seed)
// SPDX-License-Identifier: MIT
#pragma once

#include "common.h"
#include <random>

namespace af3 {

struct SamplerParams {
    float temperature = 0.1f;
    int top_k = 50;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repeat_penalty = 1.1f;
    int repeat_last_n = 64;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    u64 seed = 0;  // 0 = use sampler default
};

class Sampler {
public:
    explicit Sampler(u64 seed = 0x1234567ull);

    void set_seed(u64 seed);
    u64 seed() const { return seed_; }

    // Sample a token id from logits. `history` holds generated+prompt tokens for penalties.
    i32 sample(const float * logits, int n_vocab, const std::vector<i32> & history,
               const SamplerParams & params);

    // argmax over logits (no sampling)
    static i32 argmax(const float * logits, int n_vocab);

private:
    u64 seed_ = 0;
    std::mt19937_64 rng_;
    std::vector<float> buf_;
    std::vector<std::pair<float, i32>> cand_;
};

} // namespace af3
