// armlfm3.cpp - byte-level BPE tokenizer (GPT-2 vocab + llama3/lfm2 pre-tokenizer)
// SPDX-License-Identifier: MIT
#pragma once

#include "common.h"
#include <unordered_map>
#include <array>

namespace af3 {

// Serialized tokenizer blob stored inside AF3 files.
struct TokenizerData {
    std::vector<std::string> tokens;   // decoded raw bytes for each token id
    std::vector<u8> types;             // gguf token_type: 1 normal, 2 unknown, 3 control, 4 user_defined, 5 unused, 6 byte
    std::vector<u32> merges;           // pairs (left_id, right_id) in ascending rank order
    u32 bos = 0, eos = 0, pad = 0;
    bool add_bos = false;

    std::vector<u8> serialize() const;
    static TokenizerData deserialize(const u8 * data, u64 size);
};

struct ChatMessage {
    std::string role;       // "system", "user", "assistant", "tool"
    std::string content;
    std::string thinking;   // optional reasoning content for assistant messages
    std::string tool_calls_json; // optional: rendered tool call XML (already formatted)
};

struct ChatTemplateOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = true;
    bool preserve_thinking = false;
    std::string tools_json;   // optional: raw JSON array of tool definitions (compact rendering)
};

class Tokenizer {
public:
    static constexpr u32 BLOB_MAGIC = 0x33544641; // "AFT3"

    void load(const u8 * data, u64 size);

    i32 n_tokens() const { return (i32)data_.tokens.size(); }
    i32 bos_id() const { return (i32)data_.bos; }
    i32 eos_id() const { return (i32)data_.eos; }
    i32 pad_id() const { return (i32)data_.pad; }
    bool add_bos_default() const { return data_.add_bos; }
    const TokenizerData & data() const { return data_; }

    const std::string & token_bytes(i32 id) const { return data_.tokens[(size_t)id]; }
    bool is_special(i32 id) const {
        u8 t = data_.types[(size_t)id];
        return t == 3 || t == 4;
    }
    bool is_unused(i32 id) const { return data_.types[(size_t)id] == 5; }

    std::vector<i32> tokenize(const std::string & text, bool add_bos, bool parse_special = true) const;
    std::string detokenize(const std::vector<i32> & ids, bool skip_special = true) const;
    std::string detokenize_one(i32 id, bool skip_special = true) const;
    std::string id_to_token_debug(i32 id) const;

    // chat template (ChatML / LFM3)
    std::string render_chat(const std::vector<ChatMessage> & messages, const ChatTemplateOptions & opt) const;

    // pre-tokenizer exposed for tests: split text into pieces (UTF-8 substrings)
    static std::vector<std::string> pre_tokenize(const std::string & text);

    struct MergeEntry { i32 rank; i32 id; };

private:
    TokenizerData data_;
    std::unordered_map<std::string, i32> token_to_id_;
    std::unordered_map<u64, MergeEntry> merge_map_;
    i32 byte_token_id_[256];
    // special token matching index: first byte -> list of (bytes, id), longest first
    std::array<std::vector<std::pair<std::string, i32>>, 256> specials_by_first_;
};

} // namespace af3
