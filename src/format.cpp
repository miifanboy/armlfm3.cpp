// armlfm3.cpp - AF3 model file format
// SPDX-License-Identifier: MIT
#include "format.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace af3 {

Af3File::~Af3File() {
    if (base_ && base_ != MAP_FAILED) munmap((void *)base_, file_size_);
}

static inline u32 rd_u32(const u8 * p) { u32 v; memcpy(&v, p, 4); return v; }
static inline u64 rd_u64(const u8 * p) { u64 v; memcpy(&v, p, 8); return v; }
static inline void wr_u32(u8 * p, u32 v) { memcpy(p, &v, 4); }
static inline void wr_u64(u8 * p, u64 v) { memcpy(p, &v, 8); }

void Af3File::open(const std::string & path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    AF3_CHECK(fd >= 0, "af3: cannot open %s", path.c_str());
    struct stat st;
    AF3_CHECK(fstat(fd, &st) == 0, "af3: fstat failed");
    file_size_ = (u64)st.st_size;
    void * p = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    AF3_CHECK(p != MAP_FAILED, "af3: mmap failed");
    base_ = (const u8 *)p;
#ifdef MADV_SEQUENTIAL
    // weights are streamed sequentially during matvec/matmul
    madvise(p, file_size_, MADV_SEQUENTIAL);
#endif

    AF3_CHECK(file_size_ >= AF3_HEADER_BYTES, "af3: file too small");
    AF3_CHECK(memcmp(base_, "AF3MODEL", 8) == 0, "af3: bad magic (not an AF3 model)");
    u32 version = rd_u32(base_ + 8);
    AF3_CHECK(version == AF3_VERSION, "af3: unsupported version %u", version);
    u64 flags = rd_u64(base_ + 16);
    (void)flags;
    u64 config_off = rd_u64(base_ + 24);
    u64 config_size = rd_u64(base_ + 32);
    u64 tok_off = rd_u64(base_ + 40);
    u64 tok_size = rd_u64(base_ + 48);
    u64 index_off = rd_u64(base_ + 56);
    u64 n_tensors = rd_u64(base_ + 64);
    data_off_ = rd_u64(base_ + 72);
    u64 data_size = rd_u64(base_ + 80);

    AF3_CHECK(config_off + config_size <= file_size_, "af3: config out of bounds");
    AF3_CHECK(tok_off + tok_size <= file_size_, "af3: tokenizer out of bounds");
    AF3_CHECK(data_off_ + data_size <= file_size_, "af3: data out of bounds");

    config_ = Json::parse(std::string((const char *)base_ + config_off, config_size));
    tok_ptr_ = base_ + tok_off;
    tok_size_ = tok_size;

    AF3_CHECK(index_off + n_tensors * AF3_INDEX_ENTRY_BYTES <= file_size_, "af3: index out of bounds");
    tensors_.reserve(n_tensors);
    for (u64 i = 0; i < n_tensors; i++) {
        const u8 * e = base_ + index_off + i * AF3_INDEX_ENTRY_BYTES;
        Af3TensorEntry t;
        char name[65];
        memcpy(name, e, 64);
        name[64] = 0;
        t.name = name;
        t.dtype = (Af3Dtype)rd_u32(e + 64);
        t.rank = rd_u32(e + 68);
        for (int d = 0; d < 4; d++) t.dims[d] = rd_u64(e + 72 + d * 8);
        t.offset = rd_u64(e + 104);
        t.n_bytes = rd_u64(e + 112);
        AF3_CHECK(t.offset + t.n_bytes <= data_size, "af3: tensor '%s' out of bounds", t.name.c_str());
        tensors_.push_back(std::move(t));
    }
}

const Af3TensorEntry * Af3File::find(const std::string & name) const {
    for (auto & t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

const Af3TensorEntry & Af3File::require(const std::string & name) const {
    const Af3TensorEntry * e = find(name);
    AF3_CHECK(e != nullptr, "af3: missing tensor '%s'", name.c_str());
    return *e;
}

const void * Af3File::tensor_data(const std::string & name, Af3Dtype expected_dtype,
                                  const std::vector<u64> & expected_dims) const {
    const Af3TensorEntry & e = require(name);
    AF3_CHECK(e.dtype == expected_dtype, "af3: tensor '%s' dtype %s, expected %s", name.c_str(),
              af3_dtype_name(e.dtype), af3_dtype_name(expected_dtype));
    AF3_CHECK(e.rank == expected_dims.size(), "af3: tensor '%s' rank %u, expected %u", name.c_str(),
              e.rank, (u32)expected_dims.size());
    for (size_t i = 0; i < expected_dims.size(); i++) {
        AF3_CHECK(e.dims[i] == expected_dims[i], "af3: tensor '%s' dim[%u]=%llu, expected %llu", name.c_str(),
                  (u32)i, (unsigned long long)e.dims[i], (unsigned long long)expected_dims[i]);
    }
    return tensor_ptr(e);
}

u64 Af3File::total_weight_bytes() const {
    u64 total = 0;
    for (auto & t : tensors_) total += t.n_bytes;
    return total;
}

// ---------------------------------------------------------------------------
// writer
// ---------------------------------------------------------------------------
void Af3Writer::write_raw(const void * data, u64 n) {
    if (n == 0) return;
    AF3_CHECK(fwrite(data, 1, n, fp_) == n, "af3: write failed");
    pos_ += n;
}

void Af3Writer::pad_to(u64 alignment) {
    u64 p = align_up(pos_, alignment);
    while (pos_ < p) {
        u8 z = 0;
        write_raw(&z, 1);
    }
}

void Af3Writer::begin(const std::string & path) {
    path_ = path;
    fp_ = fopen(path.c_str(), "wb+");
    AF3_CHECK(fp_ != nullptr, "af3: cannot create %s", path.c_str());
    std::vector<u8> zeros(AF3_HEADER_BYTES, 0);
    write_raw(zeros.data(), zeros.size());
    pos_ = AF3_HEADER_BYTES;
}

void Af3Writer::set_config(const Json & config) {
    AF3_CHECK(config_off_ == 0, "af3: config already set");
    std::string s = config.dump(2);
    config_off_ = pos_;
    config_size_ = s.size();
    write_raw(s.data(), s.size());
}

void Af3Writer::set_tokenizer(const std::vector<u8> & blob) {
    AF3_CHECK(tok_off_ == 0, "af3: tokenizer already set");
    pad_to(64);
    tok_off_ = pos_;
    tok_size_ = blob.size();
    write_raw(blob.data(), blob.size());
}

void Af3Writer::add_tensor(const std::string & name, Af3Dtype dtype, const std::vector<u64> & dims,
                           const void * data, u64 n_bytes) {
    AF3_CHECK(config_off_ != 0 && tok_off_ != 0, "af3: set_config/set_tokenizer must be called before add_tensor");
    AF3_CHECK(name.size() < 64, "af3: tensor name too long: %s", name.c_str());
    AF3_CHECK(dims.size() >= 1 && dims.size() <= 4, "af3: bad rank for tensor '%s'", name.c_str());
    if (!data_started_) {
        pad_to(64);
        data_off_ = pos_;
        data_started_ = true;
    }
    pad_to(64);
    Af3TensorEntry e;
    e.name = name;
    e.dtype = dtype;
    e.rank = (u32)dims.size();
    for (size_t i = 0; i < dims.size(); i++) e.dims[i] = dims[i];
    e.offset = pos_ - data_off_;
    e.n_bytes = n_bytes;
    write_raw(data, n_bytes);
    tensors_.push_back(std::move(e));
    data_size_ = pos_ - data_off_;
}

void Af3Writer::finish() {
    AF3_CHECK(data_started_, "af3: no tensors added");
    pad_to(64);
    u64 index_off = pos_;
    for (auto & t : tensors_) {
        u8 e[AF3_INDEX_ENTRY_BYTES];
        memset(e, 0, sizeof(e));
        memcpy(e, t.name.c_str(), std::min<size_t>(t.name.size(), 63));
        wr_u32(e + 64, (u32)t.dtype);
        wr_u32(e + 68, t.rank);
        for (int d = 0; d < 4; d++) wr_u64(e + 72 + d * 8, t.dims[d]);
        wr_u64(e + 104, t.offset);
        wr_u64(e + 112, t.n_bytes);
        write_raw(e, sizeof(e));
    }
    // header
    std::vector<u8> h(AF3_HEADER_BYTES, 0);
    memcpy(h.data(), "AF3MODEL", 8);
    wr_u32(h.data() + 8, AF3_VERSION);
    wr_u32(h.data() + 12, AF3_HEADER_BYTES);
    wr_u64(h.data() + 16, 0); // flags
    wr_u64(h.data() + 24, config_off_);
    wr_u64(h.data() + 32, config_size_);
    wr_u64(h.data() + 40, tok_off_);
    wr_u64(h.data() + 48, tok_size_);
    wr_u64(h.data() + 56, index_off);
    wr_u64(h.data() + 64, tensors_.size());
    wr_u64(h.data() + 72, data_off_);
    wr_u64(h.data() + 80, data_size_);
    wr_u64(h.data() + 88, pos_);
    fseek(fp_, 0, SEEK_SET);
    write_raw(h.data(), h.size());
    fclose(fp_);
    fp_ = nullptr;
    AF3_LOG_INFO("af3: wrote %s (%llu tensors, %.2f MiB weights)\n", path_.c_str(),
                 (unsigned long long)tensors_.size(), data_size_ / (1024.0 * 1024.0));
}

} // namespace af3
