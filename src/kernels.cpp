// armlfm3.cpp - kernel dispatch (NEON on AArch64, scalar reference elsewhere)
// SPDX-License-Identifier: MIT
#include "kernels.h"
#include "threadpool.h"

namespace af3 {

const char * kernel_backend_name() {
#ifdef AF3_AARCH64
    return "neon";
#else
    return "scalar";
#endif
}

void gemv_q(const ThreadPool & tp, const QMat & w, const i8 * xq, const u16 * xd, float * y) {
    tp.parallel_for((i64)w.rows, [&](int, i64 r0, i64 r1) {
#ifdef AF3_AARCH64
        gemv_q_neon(w, xq, xd, (u64)r0, (u64)r1, y);
#else
        gemv_q_scalar(w, xq, xd, (u64)r0, (u64)r1, y);
#endif
    });
}

void gemm_q(const ThreadPool & tp, const QMat & w, const i8 * xq, const u16 * xd, int T,
            float * y, u64 y_stride) {
    tp.parallel_for((i64)w.rows, [&](int, i64 r0, i64 r1) {
#ifdef AF3_AARCH64
        gemm_q_neon(w, xq, xd, T, (u64)r0, (u64)r1, y, y_stride);
#else
        gemm_q_scalar(w, xq, xd, T, (u64)r0, (u64)r1, y, y_stride);
#endif
    });
}

void dequant_row(const QMat & w, u64 row_idx, float * dst) {
    const u8 * row = w.row(row_idx);
    switch (w.dtype) {
        case Af3Dtype::Q4G: dequant_row_q4g(row, w.cols, dst); break;
        case Af3Dtype::Q8G: dequant_row_q8g(row, w.cols, dst); break;
        case Af3Dtype::F32: memcpy(dst, row, w.cols * sizeof(float)); break;
        case Af3Dtype::F16: dequant_row_f16(row, w.cols, dst); break;
    }
}

// ---------------------------------------------------------------------------
// elementwise dispatch
// ---------------------------------------------------------------------------
#ifdef AF3_AARCH64
#define AF3_DISPATCH(name) void name(float * dst, const float * a, const float * b, u64 n) { name##_neon(dst, a, b, n); }
#else
#define AF3_DISPATCH(name) void name(float * dst, const float * a, const float * b, u64 n) { name##_scalar(dst, a, b, n); }
#endif

AF3_DISPATCH(vec_add_f32)
AF3_DISPATCH(vec_mul_f32)

#ifdef AF3_AARCH64
void rmsnorm_f32(const float * x, const float * w, u64 n, float eps, float * out) { rmsnorm_f32_neon(x, w, n, eps, out); }
void silu_mul_f32(const float * gate, const float * up, u64 n, float * out) { silu_mul_f32_neon(gate, up, n, out); }
void softmax_f32(float * x, u64 n) { softmax_f32_neon(x, n); }
float vec_dot_f32(const float * a, const float * b, u64 n) { return vec_dot_f32_neon(a, b, n); }
void vec_axpy_f32(float * y, const float * x, float a, u64 n) { vec_axpy_f32_neon(y, x, a, n); }
void rope_neox_f32(float * x, u64 head_dim, u64 n_heads, u64 pos, float theta_base, const float * ff) { rope_neox_f32_neon(x, head_dim, n_heads, pos, theta_base, ff); }
void shortconv_step_f32(const float * window, const float * kernel, u64 l_cache, u64 n_embd, float * out) { shortconv_step_f32_neon(window, kernel, l_cache, n_embd, out); }
#else
void rmsnorm_f32(const float * x, const float * w, u64 n, float eps, float * out) { rmsnorm_f32_scalar(x, w, n, eps, out); }
void silu_mul_f32(const float * gate, const float * up, u64 n, float * out) { silu_mul_f32_scalar(gate, up, n, out); }
void softmax_f32(float * x, u64 n) { softmax_f32_scalar(x, n); }
float vec_dot_f32(const float * a, const float * b, u64 n) { return vec_dot_f32_scalar(a, b, n); }
void vec_axpy_f32(float * y, const float * x, float a, u64 n) { vec_axpy_f32_scalar(y, x, a, n); }
void rope_neox_f32(float * x, u64 head_dim, u64 n_heads, u64 pos, float theta_base, const float * ff) { rope_neox_f32_scalar(x, head_dim, n_heads, pos, theta_base, ff); }
void shortconv_step_f32(const float * window, const float * kernel, u64 l_cache, u64 n_embd, float * out) { shortconv_step_f32_scalar(window, kernel, l_cache, n_embd, out); }
#endif

} // namespace af3
