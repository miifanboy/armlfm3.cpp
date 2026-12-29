// armlfm3.cpp - AF3 quantization codecs + GGUF dequantizers
// SPDX-License-Identifier: MIT
#pragma once

#include "common.h"

namespace af3 {

// AF3 tensor dtypes
enum class Af3Dtype : u32 {
    F32 = 0,   // plain float32
    F16 = 1,   // plain float16
    Q4G = 2,   // group-32 symmetric int4 (nibble-8), fp16 scale per group
    Q8G = 3,   // group-32 symmetric int8, fp16 scale per group
};

const char * af3_dtype_name(Af3Dtype t);
bool af3_dtype_from_name(const std::string & name, Af3Dtype & out);

// Group size for quantized AF3 types.
constexpr u64 AF3_GROUP = 32;

// Per-row layout of a quantized (Q4G/Q8G) matrix row with K columns:
//   [ fp16 scales ] padded to 16 bytes so that the payload is 16-byte aligned
//   [ payload ]
inline u64 af3_scale_bytes(u64 K) { return align_up((K / AF3_GROUP) * 2, 16); }
inline u64 af3_payload_bytes(Af3Dtype t, u64 K) {
    switch (t) {
        case Af3Dtype::Q4G: return (K / AF3_GROUP) * 16;
        case Af3Dtype::Q8G: return (K / AF3_GROUP) * 32;
        default: return 0;
    }
}
inline u64 af3_row_bytes(Af3Dtype t, u64 K) {
    switch (t) {
        case Af3Dtype::F32: return K * 4;
        case Af3Dtype::F16: return K * 2;
        default: return af3_scale_bytes(K) + af3_payload_bytes(t, K);
    }
}
inline u64 af3_tensor_bytes(Af3Dtype t, u64 rows, u64 K) { return rows * af3_row_bytes(t, K); }

// ---------------------------------------------------------------------------
// GGUF dequantizers (scalar; used by the converter and reference paths)
// ---------------------------------------------------------------------------
void dequant_row_q4_0(const void * src, u64 n, float * dst);
void dequant_row_q5_0(const void * src, u64 n, float * dst);
void dequant_row_q8_0(const void * src, u64 n, float * dst);
void dequant_row_q6_K(const void * src, u64 n, float * dst);
void dequant_row_f16(const void * src, u64 n, float * dst);
void dequant_row_f32(const void * src, u64 n, float * dst);
void dequant_row_bf16(const void * src, u64 n, float * dst);

// ---------------------------------------------------------------------------
// AF3 row codecs
// ---------------------------------------------------------------------------
void quantize_row_q4g(const float * x, u64 K, u8 * row);
void quantize_row_q8g(const float * x, u64 K, u8 * row);
void dequant_row_q4g(const u8 * row, u64 K, float * dst);
void dequant_row_q8g(const u8 * row, u64 K, float * dst);

// ---------------------------------------------------------------------------
// Runtime activation quantization (symmetric int8, one fp16 scale per 32 vals)
// Layout matches what the matvec/matmul kernels consume:
//   q: K int8 values, 64-byte aligned
//   d: K/32 fp16 scales, 64-byte aligned
// ---------------------------------------------------------------------------
void quantize_act_q8(const float * x, u64 K, i8 * q, u16 * d);

inline void * af3_alloc(size_t bytes, size_t align = 64) {
    void * p = nullptr;
    if (bytes == 0) bytes = 64;
    if (posix_memalign(&p, align, align_up(bytes, align)) != 0) throw Error("out of memory");
    return p;
}
inline void af3_free(void * p) { free(p); }

} // namespace af3
