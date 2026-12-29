// armlfm3.cpp - compute kernel interface (scalar reference + AArch64 NEON)
// SPDX-License-Identifier: MIT
#pragma once

#include "common.h"
#include "quant.h"

namespace af3 {

class ThreadPool;

// View of a quantized AF3 matrix (rows x cols, row-major).
struct QMat {
    const u8 * data = nullptr;
    u64 rows = 0;
    u64 cols = 0;
    Af3Dtype dtype = Af3Dtype::Q4G;

    inline u64 n_blocks() const { return cols / AF3_GROUP; }
    inline u64 scale_bytes() const { return af3_scale_bytes(cols); }
    inline u64 row_bytes() const { return af3_row_bytes(dtype, cols); }
    inline const u8 * row(u64 r) const { return data + r * row_bytes(); }
    inline bool valid() const { return data != nullptr && rows > 0 && cols > 0; }
};

// ---------------------------------------------------------------------------
// Quantized matrix kernels (row-range variants so callers can parallelize)
//   xq: [T][cols] int8 activations, row stride = cols
//   xd: [T][cols/32] fp16 activation scales, row stride = cols/32
//   y : [T][y_stride] fp32 outputs
// ---------------------------------------------------------------------------
void gemv_q_scalar(const QMat & w, const i8 * xq, const u16 * xd, u64 r0, u64 r1, float * y);
void gemm_q_scalar(const QMat & w, const i8 * xq, const u16 * xd, int T, u64 r0, u64 r1,
                   float * y, u64 y_stride);

void gemv_q_neon(const QMat & w, const i8 * xq, const u16 * xd, u64 r0, u64 r1, float * y);
void gemm_q_neon(const QMat & w, const i8 * xq, const u16 * xd, int T, u64 r0, u64 r1,
                 float * y, u64 y_stride);

// Dispatchers (choose NEON on aarch64, scalar otherwise), parallelized over rows
void gemv_q(const ThreadPool & tp, const QMat & w, const i8 * xq, const u16 * xd, float * y);
void gemm_q(const ThreadPool & tp, const QMat & w, const i8 * xq, const u16 * xd, int T,
            float * y, u64 y_stride);

// Dequantize a full row of a QMat into fp32 (used for embeddings and tests)
void dequant_row(const QMat & w, u64 row_idx, float * dst);

// ---------------------------------------------------------------------------
// Vector / elementwise kernels (scalar + neon)
// ---------------------------------------------------------------------------
void vec_add_f32_scalar(float * dst, const float * a, const float * b, u64 n);
void vec_mul_f32_scalar(float * dst, const float * a, const float * b, u64 n);
void rmsnorm_f32_scalar(const float * x, const float * w, u64 n, float eps, float * out);
void silu_mul_f32_scalar(const float * gate, const float * up, u64 n, float * out);
void softmax_f32_scalar(float * x, u64 n);
float vec_dot_f32_scalar(const float * a, const float * b, u64 n);
void vec_axpy_f32_scalar(float * y, const float * x, float a, u64 n);
void rope_neox_f32_scalar(float * x, u64 head_dim, u64 n_heads, u64 pos, float theta_base,
                          const float * freq_factors);
void shortconv_step_f32_scalar(const float * window, const float * kernel, u64 l_cache, u64 n_embd,
                               float * out);

void vec_add_f32_neon(float * dst, const float * a, const float * b, u64 n);
void vec_mul_f32_neon(float * dst, const float * a, const float * b, u64 n);
void rmsnorm_f32_neon(const float * x, const float * w, u64 n, float eps, float * out);
void silu_mul_f32_neon(const float * gate, const float * up, u64 n, float * out);
void softmax_f32_neon(float * x, u64 n);
float vec_dot_f32_neon(const float * a, const float * b, u64 n);
void vec_axpy_f32_neon(float * y, const float * x, float a, u64 n);
void rope_neox_f32_neon(float * x, u64 head_dim, u64 n_heads, u64 pos, float theta_base,
                        const float * freq_factors);
void shortconv_step_f32_neon(const float * window, const float * kernel, u64 l_cache, u64 n_embd,
                             float * out);

// Dispatched elementwise API
void vec_add_f32(float * dst, const float * a, const float * b, u64 n);
void vec_mul_f32(float * dst, const float * a, const float * b, u64 n);
void rmsnorm_f32(const float * x, const float * w, u64 n, float eps, float * out);
void silu_mul_f32(const float * gate, const float * up, u64 n, float * out);
void softmax_f32(float * x, u64 n);
float vec_dot_f32(const float * a, const float * b, u64 n);
void vec_axpy_f32(float * y, const float * x, float a, u64 n);
void rope_neox_f32(float * x, u64 head_dim, u64 n_heads, u64 pos, float theta_base,
                   const float * freq_factors);
void shortconv_step_f32(const float * window, const float * kernel, u64 l_cache, u64 n_embd,
                        float * out);

const char * kernel_backend_name();

} // namespace af3
