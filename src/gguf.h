// armlfm3.cpp - GGUF (v2/v3) read-only reader used by the converter
// SPDX-License-Identifier: MIT
#pragma once

#include "common.h"

namespace af3 {

enum class GgmlType : u32 {
    F32    = 0,
    F16    = 1,
    Q4_0   = 2,
    Q4_1   = 3,
    Q5_0   = 6,
    Q5_1   = 7,
    Q8_0   = 8,
    Q8_1   = 9,
    Q2_K   = 10,
    Q3_K   = 11,
    Q4_K   = 12,
    Q5_K   = 13,
    Q6_K   = 14,
    Q8_K   = 15,
    I8     = 24,
    I16    = 25,
    I32    = 26,
    I64    = 27,
    F64    = 28,
    BF16   = 30,
};

const char * ggml_type_name(GgmlType t);
// block (element count, byte size) for ggml quantized types; returns false if unknown
bool ggml_type_block(GgmlType t, u64 & block_elems, u64 & block_bytes);

struct GgufTensorInfo {
    std::string name;
    GgmlType type;
    std::vector<u64> dims;   // ggml order: dims[0] = ne[0] = contiguous (input) dim
    u64 offset = 0;          // relative to data section
    u64 n_bytes = 0;
};

struct GgufKV {
    enum Kind { U8, I8, U16, I16, U32, I32, F32, BOOL, STR, U64, I64, F64, ARR } kind = U8;
    u64 u = 0;
    i64 i = 0;
    double f = 0;
    bool b = false;
    std::string s;
    // array payloads (only the one matching elem_type is filled)
    Kind arr_elem = U8;
    std::vector<u64> uarr;
    std::vector<i64> iarr;
    std::vector<double> farr;
    std::vector<std::string> sarr;

    u64 as_u64() const {
        switch (kind) {
            case BOOL: return b ? 1 : 0;
            case F32: case F64: return (u64)f;
            case I8: case I16: case I32: case I64: return (u64)i;
            default: return u;
        }
    }
    i64 as_i64() const {
        switch (kind) {
            case BOOL: return b ? 1 : 0;
            case F32: case F64: return (i64)f;
            case U8: case U16: case U32: case U64: return (i64)u;
            default: return i;
        }
    }
    double as_f64() const {
        switch (kind) {
            case F32: case F64: return f;
            case U8: case U16: case U32: case U64: return (double)u;
            case I8: case I16: case I32: case I64: return (double)i;
            case BOOL: return b ? 1.0 : 0.0;
            default: return 0.0;
        }
    }
    bool as_bool() const { return as_i64() != 0; }
    const std::string & as_str() const { return s; }
    // integer array contents regardless of source element signedness
    std::vector<i64> int_array() const {
        if (!iarr.empty() || arr_elem == I64) return iarr;
        return std::vector<i64>(uarr.begin(), uarr.end());
    }
};

class GgufReader {
public:
    GgufReader() = default;
    ~GgufReader();
    GgufReader(const GgufReader &) = delete;
    GgufReader & operator=(const GgufReader &) = delete;

    void open(const std::string & path);

    u32 version() const { return version_; }
    const std::vector<GgufTensorInfo> & tensors() const { return tensors_; }
    const std::vector<std::pair<std::string, GgufKV>> & kvs() const { return kvs_; }

    bool has(const std::string & key) const;
    const GgufKV & kv(const std::string & key) const;      // throws when missing
    const GgufTensorInfo * find_tensor(const std::string & name) const;
    const void * tensor_data(const GgufTensorInfo & t) const { return base_ + data_offset_ + t.offset; }

    u64 file_size() const { return size_; }
    u64 data_offset() const { return data_offset_; }

private:
    const u8 * base_ = nullptr;
    u64 size_ = 0;
    u32 version_ = 0;
    u64 data_offset_ = 0;
    std::vector<std::pair<std::string, GgufKV>> kvs_;
    std::vector<GgufTensorInfo> tensors_;
};

} // namespace af3
