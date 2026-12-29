// armlfm3.cpp - minimal JSON parser/serializer
// SPDX-License-Identifier: MIT
#include "json.h"
#include <cctype>

namespace af3 {

void Json::set(const std::string & key, Json v) {
    if (type_ != OBJ) { type_ = OBJ; obj_.clear(); }
    for (auto & kv : obj_) {
        if (kv.first == key) { kv.second = std::move(v); return; }
    }
    obj_.emplace_back(key, std::move(v));
}

bool Json::has(const std::string & key) const {
    if (type_ != OBJ) return false;
    for (auto & kv : obj_) if (kv.first == key) return true;
    return false;
}

const Json & Json::at(const std::string & key) const {
    if (type_ == OBJ) {
        for (auto & kv : obj_) if (kv.first == key) return kv.second;
    }
    throw Error("json: missing key '" + key + "'");
}

Json & Json::at(const std::string & key) {
    if (type_ != OBJ) { type_ = OBJ; obj_.clear(); }
    for (auto & kv : obj_) if (kv.first == key) return kv.second;
    obj_.emplace_back(key, Json());
    return obj_.back().second;
}

const Json & Json::get(const std::string & key) const {
    static const Json null_json;
    if (type_ == OBJ) {
        for (auto & kv : obj_) if (kv.first == key) return kv.second;
    }
    return null_json;
}

i64 Json::get_i64(const std::string & k, i64 def) const { const Json & j = get(k); return j.is_num() ? j.as_i64() : def; }
int Json::get_int(const std::string & k, int def) const { const Json & j = get(k); return j.is_num() ? j.as_int() : def; }
double Json::get_num(const std::string & k, double def) const { const Json & j = get(k); return j.is_num() ? j.as_num() : def; }
bool Json::get_bool(const std::string & k, bool def) const { const Json & j = get(k); return j.is_bool() ? j.as_bool() : def; }
std::string Json::get_str(const std::string & k, const std::string & def) const {
    const Json & j = get(k);
    return j.is_str() ? j.as_str() : def;
}

// ---------------------------------------------------------------------------
// serializer
// ---------------------------------------------------------------------------
static void dump_str(std::string & out, const std::string & s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
}

static void dump_num(std::string & out, double v) {
    if (std::isnan(v) || std::isinf(v)) { out += "null"; return; }
    double r = round(v);
    if (r == v && std::fabs(v) < 1e15) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%lld", (long long)r);
        out += buf;
    } else {
        char buf[40];
        snprintf(buf, sizeof(buf), "%.17g", v);
        out += buf;
    }
}

void Json::dump_to(std::string & out, int indent, int depth) const {
    auto nl = [&](int d) {
        if (indent >= 0) {
            out.push_back('\n');
            out.append((size_t)(indent * d), ' ');
        }
    };
    switch (type_) {
        case NUL: out += "null"; break;
        case BOOL: out += bool_ ? "true" : "false"; break;
        case NUM: dump_num(out, num_); break;
        case STR: dump_str(out, str_); break;
        case ARR: {
            out.push_back('[');
            for (size_t i = 0; i < arr_.size(); i++) {
                if (i) out.push_back(',');
                nl(depth + 1);
                arr_[i].dump_to(out, indent, depth + 1);
            }
            if (!arr_.empty()) nl(depth);
            out.push_back(']');
            break;
        }
        case OBJ: {
            out.push_back('{');
            for (size_t i = 0; i < obj_.size(); i++) {
                if (i) out.push_back(',');
                nl(depth + 1);
                dump_str(out, obj_[i].first);
                out.push_back(':');
                if (indent >= 0) out.push_back(' ');
                obj_[i].second.dump_to(out, indent, depth + 1);
            }
            if (!obj_.empty()) nl(depth);
            out.push_back('}');
            break;
        }
    }
}

std::string Json::dump(int indent) const {
    std::string out;
    dump_to(out, indent, 0);
    return out;
}

// ---------------------------------------------------------------------------
// parser
// ---------------------------------------------------------------------------
namespace {

struct Parser {
    const char * s;
    size_t n;
    size_t pos = 0;
    int depth = 0;

    void ws() {
        while (pos < n && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) pos++;
    }
    [[noreturn]] void fail(const std::string & msg) {
        throw Error("json parse error at " + std::to_string(pos) + ": " + msg);
    }
    Json parse_value() {
        if (++depth > 200) fail("nesting too deep");
        ws();
        if (pos >= n) fail("unexpected end");
        char c = s[pos];
        Json v;
        if (c == '{') v = parse_obj();
        else if (c == '[') v = parse_arr();
        else if (c == '"') v = Json(parse_string());
        else if (c == 't') { expect("true"); v = Json(true); }
        else if (c == 'f') { expect("false"); v = Json(false); }
        else if (c == 'n') { expect("null"); v = Json(nullptr); }
        else v = parse_number();
        depth--;
        return v;
    }
    void expect(const char * lit) {
        size_t l = strlen(lit);
        if (pos + l > n || memcmp(s + pos, lit, l) != 0) fail(std::string("expected ") + lit);
        pos += l;
    }
    std::string parse_string() {
        if (s[pos] != '"') fail("expected string");
        pos++;
        std::string out;
        while (pos < n) {
            char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= n) fail("bad escape");
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > n) fail("bad \\u escape");
                        unsigned cp = 0;
                        for (int i = 0; i < 4; i++) {
                            char h = s[pos++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                            else fail("bad hex");
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= n && s[pos] == '\\' && s[pos + 1] == 'u') {
                            pos += 2;
                            unsigned lo = 0;
                            for (int i = 0; i < 4; i++) {
                                char h = s[pos++];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= (unsigned)(h - '0');
                                else if (h >= 'a' && h <= 'f') lo |= (unsigned)(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') lo |= (unsigned)(h - 'A' + 10);
                                else fail("bad hex");
                            }
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        // encode utf8
                        if (cp < 0x80) out.push_back((char)cp);
                        else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else if (cp < 0x10000) {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xF0 | (cp >> 18)));
                            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: fail("unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        fail("unterminated string");
    }
    Json parse_number() {
        size_t start = pos;
        if (pos < n && (s[pos] == '-' || s[pos] == '+')) pos++;
        while (pos < n && (std::isdigit((unsigned char)s[pos]) || s[pos] == '.' || s[pos] == 'e' ||
                           s[pos] == 'E' || s[pos] == '+' || s[pos] == '-')) pos++;
        if (pos == start) fail("unexpected character");
        std::string num(s + start, pos - start);
        char * end = nullptr;
        double v = strtod(num.c_str(), &end);
        if (end == nullptr || *end != '\0') fail("bad number");
        return Json(v);
    }
    Json parse_arr() {
        pos++; // [
        Json arr = Json::array();
        ws();
        if (pos < n && s[pos] == ']') { pos++; return arr; }
        while (true) {
            arr.push(parse_value());
            ws();
            if (pos >= n) fail("unterminated array");
            if (s[pos] == ',') { pos++; continue; }
            if (s[pos] == ']') { pos++; break; }
            fail("expected , or ]");
        }
        return arr;
    }
    Json parse_obj() {
        pos++; // {
        Json obj = Json::object();
        ws();
        if (pos < n && s[pos] == '}') { pos++; return obj; }
        while (true) {
            ws();
            if (pos >= n || s[pos] != '"') fail("expected object key");
            std::string key = parse_string();
            ws();
            if (pos >= n || s[pos] != ':') fail("expected :");
            pos++;
            obj.set(key, parse_value());
            ws();
            if (pos >= n) fail("unterminated object");
            if (s[pos] == ',') { pos++; continue; }
            if (s[pos] == '}') { pos++; break; }
            fail("expected , or }");
        }
        return obj;
    }
};

} // namespace

Json Json::parse(const std::string & text) {
    Parser p{text.c_str(), text.size()};
    Json v = p.parse_value();
    p.ws();
    if (p.pos != p.n) p.fail("trailing data");
    return v;
}

bool Json::try_parse(const std::string & text, Json & out) {
    try {
        out = parse(text);
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace af3
