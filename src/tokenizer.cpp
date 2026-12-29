// armlfm3.cpp - byte-level BPE tokenizer + LFM3 ChatML template
// SPDX-License-Identifier: MIT
#include "tokenizer.h"
#include "unicode_tables.h"
#include "json.h"
#include <queue>

namespace af3 {

// ---------------------------------------------------------------------------
// TokenizerData (de)serialization
// ---------------------------------------------------------------------------
static void put_u32(std::vector<u8> & b, u32 v) {
    u8 t[4];
    memcpy(t, &v, 4);
    b.insert(b.end(), t, t + 4);
}
static void put_u16(std::vector<u8> & b, u16 v) {
    u8 t[2];
    memcpy(t, &v, 2);
    b.insert(b.end(), t, t + 2);
}
static u32 get_u32(const u8 * p, u64 & pos, u64 size) {
    AF3_CHECK(pos + 4 <= size, "tokenizer blob: truncated");
    u32 v;
    memcpy(&v, p + pos, 4);
    pos += 4;
    return v;
}
static u16 get_u16(const u8 * p, u64 & pos, u64 size) {
    AF3_CHECK(pos + 2 <= size, "tokenizer blob: truncated");
    u16 v;
    memcpy(&v, p + pos, 2);
    pos += 2;
    return v;
}

std::vector<u8> TokenizerData::serialize() const {
    std::vector<u8> b;
    put_u32(b, Tokenizer::BLOB_MAGIC);
    put_u32(b, 1); // version
    put_u32(b, (u32)tokens.size());
    put_u32(b, (u32)(merges.size() / 2));
    put_u32(b, bos);
    put_u32(b, eos);
    put_u32(b, pad);
    put_u32(b, add_bos ? 1 : 0);
    for (const auto & t : tokens) {
        AF3_CHECK(t.size() <= 0xffff, "tokenizer: token too long");
        put_u16(b, (u16)t.size());
        b.insert(b.end(), t.begin(), t.end());
    }
    AF3_CHECK(types.size() == tokens.size(), "tokenizer: types size mismatch");
    b.insert(b.end(), types.begin(), types.end());
    for (u32 v : merges) put_u32(b, v);
    return b;
}

TokenizerData TokenizerData::deserialize(const u8 * data, u64 size) {
    TokenizerData d;
    u64 pos = 0;
    u32 magic = get_u32(data, pos, size);
    AF3_CHECK(magic == Tokenizer::BLOB_MAGIC, "tokenizer blob: bad magic");
    u32 ver = get_u32(data, pos, size);
    AF3_CHECK(ver == 1, "tokenizer blob: unsupported version %u", ver);
    u32 n_tokens = get_u32(data, pos, size);
    u32 n_merges = get_u32(data, pos, size);
    d.bos = get_u32(data, pos, size);
    d.eos = get_u32(data, pos, size);
    d.pad = get_u32(data, pos, size);
    d.add_bos = get_u32(data, pos, size) != 0;
    d.tokens.resize(n_tokens);
    for (u32 i = 0; i < n_tokens; i++) {
        u16 len = get_u16(data, pos, size);
        AF3_CHECK(pos + len <= size, "tokenizer blob: truncated token");
        d.tokens[i].assign((const char *)data + pos, len);
        pos += len;
    }
    AF3_CHECK(pos + n_tokens <= size, "tokenizer blob: truncated types");
    d.types.assign(data + pos, data + pos + n_tokens);
    pos += n_tokens;
    d.merges.resize((size_t)n_merges * 2);
    for (u32 i = 0; i < n_merges * 2; i++) d.merges[i] = get_u32(data, pos, size);
    return d;
}

// ---------------------------------------------------------------------------
// character class tables
// ---------------------------------------------------------------------------
static inline bool cp_in_ranges(u32 cp, const UnicodeRange * r, int count) {
    int lo = 0, hi = count - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (cp < r[mid].lo) hi = mid - 1;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

static inline bool cp_is_letter(u32 cp) {
    if (cp < 128) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    return cp_in_ranges(cp, kLetterRanges, kLetterRanges_count);
}
static inline bool cp_is_number(u32 cp) {
    if (cp < 128) return cp >= '0' && cp <= '9';
    return cp_in_ranges(cp, kNumberRanges, kNumberRanges_count);
}
static inline bool cp_is_space(u32 cp) {
    if (cp < 128) return cp == ' ' || (cp >= '\t' && cp <= '\r');
    return cp_in_ranges(cp, kSpaceRanges, kSpaceRanges_count);
}

struct Cp {
    u32 cp;
    int len;
};

static inline Cp decode_cp(const char * s, size_t n, size_t pos) {
    u8 c = (u8)s[pos];
    if (c < 0x80) return {c, 1};
    int len = 1;
    u32 cp = c;
    if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
    else return {c, 1}; // invalid lead byte -> treat as single byte punct
    if (pos + len > n) return {c, 1};
    for (int i = 1; i < len; i++) {
        u8 cc = (u8)s[pos + i];
        if ((cc & 0xC0) != 0x80) return {c, 1};
        cp = (cp << 6) | (cc & 0x3F);
    }
    return {cp, len};
}

// ---------------------------------------------------------------------------
// llama3 / lfm2 pre-tokenizer
// ---------------------------------------------------------------------------
static int match_contraction(const char * s, size_t n, size_t i) {
    if (s[i] != '\'') return 0;
    if (i + 1 >= n) return 0;
    auto lower = [](char c) { return (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c; };
    char c1 = lower(s[i + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (i + 2 < n) {
        char c2 = lower(s[i + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

// returns the length in bytes of the next pre-tokenized piece starting at i (always > 0)
static int match_piece(const char * s, size_t n, size_t i) {
    // A: contractions (case-insensitive)
    int cl = match_contraction(s, n, i);
    if (cl > 0) return cl;

    Cp c = decode_cp(s, n, i);

    // B: [^\r\n\p{L}\p{N}]?\p{L}+
    {
        size_t p = i;
        Cp p0 = c;
        if (!cp_is_letter(p0.cp)) {
            bool eligible_prefix = !(p0.cp == '\r' || p0.cp == '\n' || cp_is_number(p0.cp));
            if (eligible_prefix && p + p0.len < n) {
                Cp p1 = decode_cp(s, n, p + p0.len);
                if (cp_is_letter(p1.cp)) p += p0.len;
            }
        }
        if (p < n) {
            Cp cur = decode_cp(s, n, p);
            if (cp_is_letter(cur.cp)) {
                p += cur.len;
                while (p < n) {
                    Cp nx = decode_cp(s, n, p);
                    if (!cp_is_letter(nx.cp)) break;
                    p += nx.len;
                }
                return (int)(p - i);
            }
        }
    }

    // C: \p{N}{1,3}
    if (cp_is_number(c.cp)) {
        size_t p = i;
        int cnt = 0;
        while (p < n && cnt < 3) {
            Cp nx = decode_cp(s, n, p);
            if (!cp_is_number(nx.cp)) break;
            p += nx.len;
            cnt++;
        }
        return (int)(p - i);
    }

    // D: ' '? [^\s\p{L}\p{N}]+ [\r\n]*
    {
        size_t p = i;
        if (s[p] == ' ') p++;
        size_t punct_start = p;
        while (p < n) {
            Cp nx = decode_cp(s, n, p);
            if (cp_is_space(nx.cp) || cp_is_letter(nx.cp) || cp_is_number(nx.cp)) break;
            p += nx.len;
        }
        if (p > punct_start) {
            while (p < n && (s[p] == '\r' || s[p] == '\n')) p++;
            return (int)(p - i);
        }
    }

    // E: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (cp_is_space(c.cp)) {
        size_t p = i;
        size_t last_newline_end = 0;
        while (p < n) {
            Cp nx = decode_cp(s, n, p);
            if (!cp_is_space(nx.cp)) break;
            p += nx.len;
            if (nx.cp == '\r' || nx.cp == '\n') last_newline_end = p;
        }
        if (last_newline_end > i) return (int)(last_newline_end - i);
        return (int)(p - i);
    }

    // Fallback: single codepoint
    return c.len;
}

std::vector<std::string> Tokenizer::pre_tokenize(const std::string & text) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < text.size()) {
        int len = match_piece(text.data(), text.size(), i);
        if (len <= 0) len = 1;
        out.emplace_back(text.data() + i, (size_t)len);
        i += (size_t)len;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------
static inline u64 pair_key(i32 a, i32 b) { return ((u64)(u32)a << 32) | (u32)b; }

void Tokenizer::load(const u8 * data, u64 size) {
    data_ = TokenizerData::deserialize(data, size);
    token_to_id_.clear();
    token_to_id_.reserve(data_.tokens.size() * 2);
    for (size_t i = 0; i < data_.tokens.size(); i++) {
        token_to_id_.emplace(data_.tokens[i], (i32)i);
    }
    merge_map_.clear();
    u32 n_merges = (u32)(data_.merges.size() / 2);
    merge_map_.reserve(n_merges * 2);
    for (u32 r = 0; r < n_merges; r++) {
        i32 left = (i32)data_.merges[(size_t)r * 2];
        i32 right = (i32)data_.merges[(size_t)r * 2 + 1];
        std::string merged = data_.tokens[(size_t)left] + data_.tokens[(size_t)right];
        auto it = token_to_id_.find(merged);
        AF3_CHECK(it != token_to_id_.end(), "tokenizer: merge %u result missing from vocab", r);
        merge_map_[pair_key(left, right)] = MergeEntry{(i32)r, it->second};
    }
    for (int b = 0; b < 256; b++) {
        byte_token_id_[b] = -1;
        std::string s(1, (char)(u8)b);
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) byte_token_id_[b] = it->second;
    }
    for (int b = 0; b < 256; b++) specials_by_first_[b].clear();
    for (size_t i = 0; i < data_.tokens.size(); i++) {
        u8 t = data_.types[i];
        if (t == 3 || t == 4) {
            const std::string & s = data_.tokens[i];
            if (!s.empty()) specials_by_first_[(u8)s[0]].emplace_back(s, (i32)i);
        }
    }
    for (int b = 0; b < 256; b++) {
        auto & v = specials_by_first_[b];
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b2) {
            return a.first.size() > b2.first.size();
        });
    }
}

static int match_special_at(const std::string & text, size_t pos,
                            const std::array<std::vector<std::pair<std::string, i32>>, 256> & buckets, i32 & id) {
    const auto & cand = buckets[(u8)text[pos]];
    for (const auto & c : cand) {
        if (c.first.size() <= text.size() - pos &&
            memcmp(text.data() + pos, c.first.data(), c.first.size()) == 0) {
            id = c.second;
            return (int)c.first.size();
        }
    }
    return 0;
}

static bool has_special_at(const std::string & text, size_t pos,
                           const std::array<std::vector<std::pair<std::string, i32>>, 256> & buckets) {
    const auto & cand = buckets[(u8)text[pos]];
    for (const auto & c : cand) {
        if (c.first.size() <= text.size() - pos &&
            memcmp(text.data() + pos, c.first.data(), c.first.size()) == 0) return true;
    }
    return false;
}

// BPE encode one pre-tokenized piece
static void bpe_encode_piece(const std::string & piece,
                             const std::unordered_map<u64, Tokenizer::MergeEntry> & merge_map,
                             const i32 byte_ids[256],
                             std::vector<i32> & out) {
    const int n = (int)piece.size();
    std::vector<i32> ids(n);
    for (int i = 0; i < n; i++) ids[i] = byte_ids[(u8)piece[(size_t)i]];
    if (n == 1) {
        out.push_back(ids[0]);
        return;
    }
    std::vector<int> prev(n), next(n);
    std::vector<u8> alive(n, 1);
    for (int i = 0; i < n; i++) { prev[i] = i - 1; next[i] = (i + 1 < n) ? i + 1 : -1; }

    struct Item {
        i32 rank;
        int l;
        int r;
        u64 key;
        bool operator>(const Item & o) const { return rank > o.rank; }
    };
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;

    auto push_pair = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        u64 key = pair_key(ids[l], ids[r]);
        auto it = merge_map.find(key);
        if (it != merge_map.end()) pq.push(Item{it->second.rank, l, r, key});
    };
    for (int i = 0; i + 1 < n; i++) push_pair(i, i + 1);

    while (!pq.empty()) {
        Item it = pq.top();
        pq.pop();
        int l = it.l, r = it.r;
        if (!alive[l] || !alive[r] || next[l] != r) continue;
        if (pair_key(ids[l], ids[r]) != it.key) continue;
        ids[l] = merge_map.at(it.key).id;
        alive[r] = 0;
        next[l] = next[r];
        if (next[r] != -1) prev[next[r]] = l;
        push_pair(prev[l], l);
        push_pair(l, next[l]);
    }

    for (int i = 0; i != -1; i = next[i]) out.push_back(ids[i]);
}

std::vector<i32> Tokenizer::tokenize(const std::string & text, bool add_bos, bool parse_special) const {
    std::vector<i32> out;
    if (add_bos) out.push_back(bos_id());
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        if (parse_special) {
            i32 sid = -1;
            int sl = match_special_at(text, i, specials_by_first_, sid);
            if (sl > 0) {
                out.push_back(sid);
                i += (size_t)sl;
                continue;
            }
        }
        // plain segment until next special token (or end)
        size_t seg_end = n;
        if (parse_special) {
            for (size_t j = i + 1; j < n; j++) {
                if (!specials_by_first_[(u8)text[j]].empty() && has_special_at(text, j, specials_by_first_)) {
                    seg_end = j;
                    break;
                }
            }
        }
        while (i < seg_end) {
            int len = match_piece(text.data(), seg_end, i);
            if (len <= 0) len = 1;
            if (i + (size_t)len > seg_end) len = (int)(seg_end - i);
            std::string piece(text.data() + i, (size_t)len);
            auto it = token_to_id_.find(piece);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                bpe_encode_piece(piece, merge_map_, byte_token_id_, out);
            }
            i += (size_t)len;
        }
    }
    return out;
}

std::string Tokenizer::detokenize_one(i32 id, bool skip_special) const {
    if (id < 0 || (size_t)id >= data_.tokens.size()) return "";
    if (skip_special && is_special(id)) return "";
    return data_.tokens[(size_t)id];
}

std::string Tokenizer::detokenize(const std::vector<i32> & ids, bool skip_special) const {
    std::string out;
    for (i32 id : ids) out += detokenize_one(id, skip_special);
    return out;
}

std::string Tokenizer::id_to_token_debug(i32 id) const {
    if (id < 0 || (size_t)id >= data_.tokens.size()) return "<invalid>";
    std::string out;
    for (unsigned char c : data_.tokens[(size_t)id]) {
        if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c == '\r') out += "\\r";
        else if (c < 0x20 || c >= 0x7f) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\x%02x", c);
            out += buf;
        } else out.push_back((char)c);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Chat template (ChatML as used by LFM3)
// ---------------------------------------------------------------------------
static std::string trim_ws(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\t' || s[a] == '\r')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\t' || s[b - 1] == '\r')) b--;
    return s.substr(a, b - a);
}

std::string Tokenizer::render_chat(const std::vector<ChatMessage> & messages, const ChatTemplateOptions & opt) const {
    std::string out;
    out += token_bytes(bos_id());

    size_t start = 0;
    std::string system_prompt;
    if (!messages.empty() && messages[0].role == "system") {
        system_prompt = messages[0].content;
        start = 1;
    }

    // tools are appended to the system prompt inside <tools>...</tools>, one JSON object per line
    if (!opt.tools_json.empty()) {
        Json tools;
        if (Json::try_parse(opt.tools_json, tools) && tools.is_arr()) {
            std::string lines;
            for (const Json & tool : tools.items()) {
                const Json * fn = nullptr;
                if (tool.is_obj() && tool.has("function")) fn = &tool.get("function");
                else fn = &tool;
                if (!fn->is_obj()) continue;
                if (fn->get_bool("defer_loading", false) || tool.get_bool("defer_loading", false)) continue;
                Json obj = Json::object();
                for (const auto & kv : fn->members()) {
                    if (kv.first == "defer_loading") continue;
                    obj.set(kv.first, kv.second);
                }
                if (!lines.empty()) lines += "\n";
                lines += obj.dump(-1);
            }
            if (!lines.empty()) {
                if (!system_prompt.empty()) system_prompt += "\n\n";
                system_prompt += "<tools>\n" + lines + "\n</tools>";
            }
        }
    }

    if (!system_prompt.empty()) {
        out += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
    }

    int last_user = -1;
    for (size_t i = start; i < messages.size(); i++) {
        if (messages[i].role == "user") last_user = (int)i;
    }

    for (size_t i = start; i < messages.size(); i++) {
        const ChatMessage & m = messages[i];
        if (m.role == "assistant") {
            out += "<|im_start|>assistant\n";
            bool keep_thinking = opt.preserve_thinking || (int)i > last_user;
            bool has_thinking = !m.thinking.empty();
            if (has_thinking && keep_thinking) {
                out += "<think>" + m.thinking + "</think>";
            } else if (keep_thinking && m.content.find("</think>") == std::string::npos) {
                out += "<think></think>";
            }
            std::string content = m.content;
            if (!keep_thinking) {
                size_t p = content.rfind("</think>");
                if (p != std::string::npos) content = trim_ws(content.substr(p + 8));
                content = "<think></think>" + content;
            }
            out += content;
            out += m.tool_calls_json;
            out += "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + m.role + "\n";
            out += m.content;
            out += "<|im_end|>\n";
        }
    }

    if (opt.add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        out += opt.enable_thinking ? "<think>" : "<think></think>";
    }
    return out;
}

} // namespace af3
