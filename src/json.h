// armlfm3.cpp - minimal JSON parser/serializer (no external dependencies)
// SPDX-License-Identifier: MIT
#pragma once

#include "common.h"

namespace af3 {

class Json {
public:
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ };

    Json() : type_(NUL), num_(0), bool_(false) {}
    Json(std::nullptr_t) : type_(NUL), num_(0), bool_(false) {}
    Json(bool b) : type_(BOOL), num_(0), bool_(b) {}
    Json(int v) : type_(NUM), num_((double)v), bool_(false) {}
    Json(i64 v) : type_(NUM), num_((double)v), bool_(false) {}
    Json(u64 v) : type_(NUM), num_((double)v), bool_(false) {}
    Json(u32 v) : type_(NUM), num_((double)v), bool_(false) {}
    Json(float v) : type_(NUM), num_((double)v), bool_(false) {}
    Json(double v) : type_(NUM), num_(v), bool_(false) {}
    Json(const char * s) : type_(STR), num_(0), bool_(false), str_(s) {}
    Json(const std::string & s) : type_(STR), num_(0), bool_(false), str_(s) {}

    static Json array() { Json j; j.type_ = ARR; return j; }
    static Json object() { Json j; j.type_ = OBJ; return j; }

    Type type() const { return type_; }
    bool is_null() const { return type_ == NUL; }
    bool is_bool() const { return type_ == BOOL; }
    bool is_num()  const { return type_ == NUM; }
    bool is_str()  const { return type_ == STR; }
    bool is_arr()  const { return type_ == ARR; }
    bool is_obj()  const { return type_ == OBJ; }

    bool as_bool(bool def = false) const { return is_bool() ? bool_ : def; }
    double as_num(double def = 0) const { return is_num() ? num_ : def; }
    i64 as_i64(i64 def = 0) const { return is_num() ? (i64)llround(num_) : def; }
    int as_int(int def = 0) const { return is_num() ? (int)llround(num_) : def; }
    const std::string & as_str() const { return str_; }

    // array / object access
    void push(Json v) { type_ = ARR; arr_.push_back(std::move(v)); }
    void set(const std::string & key, Json v);
    bool has(const std::string & key) const;
    const Json & at(const std::string & key) const;      // throws if missing
    Json & at(const std::string & key);
    const Json & get(const std::string & key) const;      // returns null json if missing
    const std::vector<Json> & items() const { return arr_; }
    const std::vector<std::pair<std::string, Json>> & members() const { return obj_; }
    size_t size() const { return type_ == ARR ? arr_.size() : (type_ == OBJ ? obj_.size() : 0); }

    // typed convenience
    i64 get_i64(const std::string & k, i64 def) const;
    int get_int(const std::string & k, int def) const;
    double get_num(const std::string & k, double def) const;
    bool get_bool(const std::string & k, bool def) const;
    std::string get_str(const std::string & k, const std::string & def) const;

    std::string dump(int indent = -1) const;

    static Json parse(const std::string & text);
    static bool try_parse(const std::string & text, Json & out);

private:
    Type type_;
    double num_;
    bool bool_;
    std::string str_;
    std::vector<Json> arr_;
    std::vector<std::pair<std::string, Json>> obj_;

    void dump_to(std::string & out, int indent, int depth) const;
};

} // namespace af3
