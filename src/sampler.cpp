// armlfm3.cpp - token sampler
// SPDX-License-Identifier: MIT
#include "sampler.h"
#include <unordered_map>

namespace af3 {

Sampler::Sampler(u64 seed) : seed_(seed), rng_(seed) {}

void Sampler::set_seed(u64 seed) {
    seed_ = seed;
    rng_.seed(seed);
}

i32 Sampler::argmax(const float * logits, int n_vocab) {
    i32 best = 0;
    float bv = logits[0];
    for (i32 i = 1; i < n_vocab; i++) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return best;
}

i32 Sampler::sample(const float * logits, int n_vocab, const std::vector<i32> & history,
                    const SamplerParams & p) {
    if (p.temperature <= 0.0f) {
        // greedy: still apply penalties for consistency with llama.cpp
        if (p.repeat_penalty == 1.0f && p.frequency_penalty == 0.0f && p.presence_penalty == 0.0f) {
            return argmax(logits, n_vocab);
        }
        buf_.assign(logits, logits + n_vocab);
        // fallthrough into penalty application below, then argmax
        std::unordered_map<i32, int> counts;
        int start = (int)history.size() - p.repeat_last_n;
        if (start < 0) start = 0;
        for (int i = start; i < (int)history.size(); i++) {
            i32 t = history[(size_t)i];
            if (t >= 0 && t < n_vocab) counts[t]++;
        }
        for (auto & kv : counts) {
            float & v = buf_[(size_t)kv.first];
            if (p.repeat_penalty != 1.0f) {
                v = v > 0 ? v / p.repeat_penalty : v * p.repeat_penalty;
            }
            v -= p.frequency_penalty * (float)kv.second;
            v -= p.presence_penalty;
        }
        return argmax(buf_.data(), n_vocab);
    }

    buf_.assign(logits, logits + n_vocab);

    // repetition / frequency / presence penalties on the last repeat_last_n tokens
    if (p.repeat_penalty != 1.0f || p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f) {
        std::unordered_map<i32, int> counts;
        int start = (int)history.size() - p.repeat_last_n;
        if (start < 0) start = 0;
        for (int i = start; i < (int)history.size(); i++) {
            i32 t = history[(size_t)i];
            if (t >= 0 && t < n_vocab) counts[t]++;
        }
        for (auto & kv : counts) {
            float & v = buf_[(size_t)kv.first];
            if (p.repeat_penalty != 1.0f) {
                v = v > 0 ? v / p.repeat_penalty : v * p.repeat_penalty;
            }
            v -= p.frequency_penalty * (float)kv.second;
            v -= p.presence_penalty;
        }
    }

    const float inv_temp = 1.0f / p.temperature;
    for (int i = 0; i < n_vocab; i++) buf_[(size_t)i] *= inv_temp;

    // top-k candidates
    int k = p.top_k > 0 ? std::min(p.top_k, n_vocab) : n_vocab;
    cand_.resize(cand_.size() < (size_t)k ? (size_t)k : cand_.size());
    if (k < n_vocab) {
        std::vector<i32> idx((size_t)n_vocab);
        for (i32 i = 0; i < n_vocab; i++) idx[(size_t)i] = i;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](i32 a, i32 b) { return buf_[(size_t)a] > buf_[(size_t)b]; });
        for (int i = 0; i < k; i++) cand_[(size_t)i] = {buf_[(size_t)idx[(size_t)i]], idx[(size_t)i]};
    } else {
        for (i32 i = 0; i < n_vocab; i++) cand_[(size_t)i] = {buf_[(size_t)i], i};
        std::sort(cand_.begin(), cand_.begin() + k,
                  [](const std::pair<float, i32> & a, const std::pair<float, i32> & b) {
                      return a.first > b.first;
                  });
    }

    // softmax over candidates
    float maxv = cand_[0].first;
    double sum = 0.0;
    for (int i = 0; i < k; i++) {
        float pr = expf(cand_[(size_t)i].first - maxv);
        cand_[(size_t)i].first = pr;
        sum += pr;
    }
    for (int i = 0; i < k; i++) cand_[(size_t)i].first = (float)(cand_[(size_t)i].first / sum);

    // top-p (nucleus)
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        double cum = 0.0;
        int keep = k;
        for (int i = 0; i < k; i++) {
            cum += cand_[(size_t)i].first;
            if (cum >= p.top_p) { keep = i + 1; break; }
        }
        k = std::max(1, keep);
    }

    // min-p: keep tokens with prob >= min_p * max_prob
    if (p.min_p > 0.0f) {
        float thresh = p.min_p * cand_[0].first;
        int keep = 0;
        for (int i = 0; i < k; i++) {
            if (cand_[(size_t)i].first >= thresh) keep = i + 1;
            else break;
        }
        k = std::max(1, keep);
    }

    // renormalize over the kept set
    double total = 0.0;
    for (int i = 0; i < k; i++) total += cand_[(size_t)i].first;
    std::uniform_real_distribution<double> dist(0.0, total);
    double r = dist(rng_);
    double acc = 0.0;
    for (int i = 0; i < k; i++) {
        acc += cand_[(size_t)i].first;
        if (r < acc) return cand_[(size_t)i].second;
    }
    return cand_[(size_t)k - 1].second;
}

} // namespace af3
