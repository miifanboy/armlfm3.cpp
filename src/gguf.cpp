// armlfm3.cpp - GGUF (v2/v3) read-only reader
// SPDX-License-Identifier: MIT
#include "gguf.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace af3 {

const char * ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:  return "F32";
        case GgmlType::F16:  return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";
        case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";
        case GgmlType::I8:   return "I8";
        case GgmlType::I16:  return "I16";
        case GgmlType::I32:  return "I32";
        case GgmlType::I64:  return "I64";
        case GgmlType::F64:  return "F64";
        case GgmlType::BF16: return "BF16";
    }
    return "?";
}

bool ggml_type_block(GgmlType t, u64 & elems, u64 & bytes) {
    switch (t) {
        case GgmlType::F32:  elems = 1;   bytes = 4;   return true;
        case GgmlType::F16:  elems = 1;   bytes = 2;   return true;
        case GgmlType::BF16: elems = 1;   bytes = 2;   return true;
        case GgmlType::I8:   elems = 1;   bytes = 1;   return true;
        case GgmlType::I16:  elems = 1;   bytes = 2;   return true;
        case GgmlType::I32:  elems = 1;   bytes = 4;   return true;
        case GgmlType::I64:  elems = 1;   bytes = 8;   return true;
        case GgmlType::F64:  elems = 1;   bytes = 8;   return true;
        case GgmlType::Q4_0: elems = 32;  bytes = 18;  return true;
        case GgmlType::Q4_1: elems = 32;  bytes = 20;  return true;
        case GgmlType::Q5_0: elems = 32;  bytes = 22;  return true;
        case GgmlType::Q5_1: elems = 32;  bytes = 24;  return true;
        case GgmlType::Q8_0: elems = 32;  bytes = 34;  return true;
        case GgmlType::Q8_1: elems = 32;  bytes = 36;  return true;
        case GgmlType::Q2_K: elems = 256; bytes = 84;  return true;
        case GgmlType::Q3_K: elems = 256; bytes = 110; return true;
        case GgmlType::Q4_K: elems = 256; bytes = 144; return true;
        case GgmlType::Q5_K: elems = 256; bytes = 176; return true;
        case GgmlType::Q6_K: elems = 256; bytes = 210; return true;
        case GgmlType::Q8_K: elems = 256; bytes = 292; return true;
    }
    return false;
}

GgufReader::~GgufReader() {
    if (base_ && base_ != MAP_FAILED) munmap((void *)base_, size_);
}

void GgufReader::open(const std::string & path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    AF3_CHECK(fd >= 0, "gguf: cannot open %s", path.c_str());
    struct stat st;
    AF3_CHECK(fstat(fd, &st) == 0, "gguf: fstat failed");
    size_ = (u64)st.st_size;
    void * p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    AF3_CHECK(p != MAP_FAILED, "gguf: mmap failed");
    base_ = (const u8 *)p;

    struct Cursor {
        const u8 * p;
        const u8 * end;
        void need(u64 n) { AF3_CHECK((u64)(end - p) >= n, "gguf: unexpected end of file"); }
        u8 r8()   { need(1); return *p++; }
        u16 r16() { need(2); u16 v; memcpy(&v, p, 2); p += 2; return v; }
        u32 r32() { need(4); u32 v; memcpy(&v, p, 4); p += 4; return v; }
        u64 r64() { need(8); u64 v; memcpy(&v, p, 8); p += 8; return v; }
        i8 ri8()   { return (i8)r8(); }
        i16 ri16() { return (i16)r16(); }
        i32 ri32() { return (i32)r32(); }
        i64 ri64() { return (i64)r64(); }
        float rf32() { need(4); float v; memcpy(&v, p, 4); p += 4; return v; }
        double rf64() { need(8); double v; memcpy(&v, p, 8); p += 8; return v; }
        std::string rstr() {
            u64 n = r64();
            need(n);
            std::string s((const char *)p, n);
            p += n;
            return s;
        }
    } c{base_, base_ + size_};

    char magic[4];
    memcpy(magic, c.p, 4);
    c.p += 4;
    AF3_CHECK(memcmp(magic, "GGUF", 4) == 0, "gguf: bad magic");
    version_ = c.r32();
    AF3_CHECK(version_ == 2 || version_ == 3, "gguf: unsupported version %u", version_);
    u64 n_tensors = c.r64();
    u64 n_kv = c.r64();

    auto read_value = [&](u32 type, GgufKV & out, auto && self) -> void {
        switch (type) {
            case 0: out.kind = GgufKV::U8;  out.u = c.r8();  break;
            case 1: out.kind = GgufKV::I8;  out.i = c.ri8(); break;
            case 2: out.kind = GgufKV::U16; out.u = c.r16(); break;
            case 3: out.kind = GgufKV::I16; out.i = c.ri16(); break;
            case 4: out.kind = GgufKV::U32; out.u = c.r32(); break;
            case 5: out.kind = GgufKV::I32; out.i = c.ri32(); break;
            case 6: out.kind = GgufKV::F32; out.f = c.rf32(); break;
            case 7: out.kind = GgufKV::BOOL; out.b = c.r8() != 0; break;
            case 8: out.kind = GgufKV::STR; out.s = c.rstr(); break;
            case 9: {
                u32 etype = c.r32();
                u64 n = c.r64();
                out.kind = GgufKV::ARR;
                // canonical element kind: unsigned ints -> U64, signed -> I64, float -> F64, string -> STR
                if (etype == 0 || etype == 2 || etype == 4 || etype == 7) out.arr_elem = GgufKV::U64;
                else if (etype == 1 || etype == 3 || etype == 5) out.arr_elem = GgufKV::I64;
                else if (etype == 6 || etype == 12) out.arr_elem = GgufKV::F64;
                else if (etype == 8) out.arr_elem = GgufKV::STR;
                else if (etype == 10 || etype == 11) out.arr_elem = GgufKV::I64;
                else out.arr_elem = (GgufKV::Kind)etype;
                auto push_elem = [&](u32 t, GgufKV & e) { self(t, e, self); };
                switch (etype) {
                    case 0: case 2: case 4: case 7: {
                        out.uarr.reserve(n);
                        for (u64 i = 0; i < n; i++) { GgufKV e; push_elem(etype, e); out.uarr.push_back(e.as_u64()); }
                        break;
                    }
                    case 1: case 3: case 5: {
                        out.iarr.reserve(n);
                        for (u64 i = 0; i < n; i++) { GgufKV e; push_elem(etype, e); out.iarr.push_back(e.as_i64()); }
                        break;
                    }
                    case 6: {
                        out.farr.reserve(n);
                        for (u64 i = 0; i < n; i++) { GgufKV e; push_elem(etype, e); out.farr.push_back(e.as_f64()); }
                        break;
                    }
                    case 8: {
                        out.sarr.reserve(n);
                        for (u64 i = 0; i < n; i++) out.sarr.push_back(c.rstr());
                        break;
                    }
                    default:
                        // fall back to skipping elements via recursion
                        for (u64 i = 0; i < n; i++) { GgufKV e; push_elem(etype, e); }
                        break;
                }
                break;
            }
            case 10: out.kind = GgufKV::U64; out.u = c.r64(); break;
            case 11: out.kind = GgufKV::I64; out.i = c.ri64(); break;
            case 12: out.kind = GgufKV::F64; out.f = c.rf64(); break;
            default: AF3_CHECK(false, "gguf: unknown value type %u", type);
        }
    };

    kvs_.reserve(n_kv);
    for (u64 i = 0; i < n_kv; i++) {
        std::string key = c.rstr();
        u32 vtype = c.r32();
        GgufKV v;
        read_value(vtype, v, read_value);
        kvs_.emplace_back(std::move(key), std::move(v));
    }

    tensors_.reserve(n_tensors);
    for (u64 i = 0; i < n_tensors; i++) {
        GgufTensorInfo t;
        t.name = c.rstr();
        u32 nd = c.r32();
        AF3_CHECK(nd <= 4, "gguf: tensor '%s' has rank %u", t.name.c_str(), nd);
        t.dims.resize(nd);
        u64 n_elems = 1;
        for (u32 d = 0; d < nd; d++) { t.dims[d] = c.r64(); n_elems *= t.dims[d]; }
        t.type = (GgmlType)c.r32();
        t.offset = c.r64();
        u64 be, bb;
        AF3_CHECK(ggml_type_block(t.type, be, bb), "gguf: unsupported tensor type %u for '%s'", (u32)t.type, t.name.c_str());
        AF3_CHECK(n_elems % be == 0, "gguf: tensor '%s' elem count %llu not a multiple of block %llu",
                  t.name.c_str(), (unsigned long long)n_elems, (unsigned long long)be);
        t.n_bytes = n_elems / be * bb;
        tensors_.push_back(std::move(t));
    }

    // data section alignment: general.alignment (default 32)
    u64 alignment = 32;
    for (auto & kv : kvs_) {
        if (kv.first == "general.alignment") alignment = kv.second.as_u64();
    }
    u64 pos = (u64)(c.p - base_);
    data_offset_ = align_up(pos, alignment);
    AF3_CHECK(data_offset_ <= size_, "gguf: data offset beyond file");
    for (auto & t : tensors_) {
        AF3_CHECK(data_offset_ + t.offset + t.n_bytes <= size_, "gguf: tensor '%s' out of bounds", t.name.c_str());
    }
}

bool GgufReader::has(const std::string & key) const {
    for (auto & kv : kvs_) if (kv.first == key) return true;
    return false;
}

const GgufKV & GgufReader::kv(const std::string & key) const {
    for (auto & kv : kvs_) if (kv.first == key) return kv.second;
    throw Error("gguf: missing key '" + key + "'");
}

const GgufTensorInfo * GgufReader::find_tensor(const std::string & name) const {
    for (auto & t : tensors_) if (t.name == name) return &t;
    return nullptr;
}

} // namespace af3
