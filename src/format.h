// armlfm3.cpp - AF3 model file format (reader with mmap + writer)
// SPDX-License-Identifier: MIT
//
// File layout (all little-endian):
//   [0   .. 128)                    header
//   config JSON                     utf-8
//   tokenizer blob                  (see tokenizer.h)
//   padding to 64 bytes
//   tensor data                     each tensor 64-byte aligned, offsets relative to data_off
//   tensor index                    n_tensors * 120 bytes
#pragma once

#include "common.h"
#include "json.h"
#include "quant.h"

namespace af3 {

constexpr u32 AF3_VERSION = 1;
constexpr u32 AF3_HEADER_BYTES = 128;
constexpr u32 AF3_INDEX_ENTRY_BYTES = 120;

struct Af3TensorEntry {
    std::string name;
    Af3Dtype dtype = Af3Dtype::F32;
    u32 rank = 0;
    u64 dims[4] = {0, 0, 0, 0};   // row-major: dims[0] = outer (output rows), dims[rank-1] = contiguous
    u64 offset = 0;               // relative to data_off
    u64 n_bytes = 0;
};

class Af3File {
public:
    Af3File() = default;
    ~Af3File();
    Af3File(const Af3File &) = delete;
    Af3File & operator=(const Af3File &) = delete;

    void open(const std::string & path);

    const Json & config() const { return config_; }
    const u8 * tokenizer_blob(u64 & size) const { size = tok_size_; return tok_ptr_; }
    const std::vector<Af3TensorEntry> & tensors() const { return tensors_; }
    const Af3TensorEntry * find(const std::string & name) const;
    const Af3TensorEntry & require(const std::string & name) const;
    const u8 * tensor_ptr(const Af3TensorEntry & e) const { return base_ + data_off_ + e.offset; }
    const void * tensor_data(const std::string & name, Af3Dtype expected_dtype, const std::vector<u64> & expected_dims) const;

    u64 file_size() const { return file_size_; }
    u64 total_weight_bytes() const;

private:
    const u8 * base_ = nullptr;
    u64 file_size_ = 0;
    u64 data_off_ = 0;
    Json config_;
    const u8 * tok_ptr_ = nullptr;
    u64 tok_size_ = 0;
    std::vector<Af3TensorEntry> tensors_;
};

class Af3Writer {
public:
    void begin(const std::string & path);
    void set_config(const Json & config);
    void set_tokenizer(const std::vector<u8> & blob);
    void add_tensor(const std::string & name, Af3Dtype dtype, const std::vector<u64> & dims,
                    const void * data, u64 n_bytes);
    void finish();
    u64 tensor_count() const { return tensors_.size(); }

private:
    FILE * fp_ = nullptr;
    std::string path_;
    u64 pos_ = 0;
    u64 config_off_ = 0, config_size_ = 0;
    u64 tok_off_ = 0, tok_size_ = 0;
    u64 data_off_ = 0, data_size_ = 0;
    bool data_started_ = false;
    std::vector<Af3TensorEntry> tensors_;

    void write_raw(const void * data, u64 n);
    void pad_to(u64 alignment);
};

} // namespace af3
