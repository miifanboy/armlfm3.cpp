// armlfm3.cpp - portable scalar reference kernels
// SPDX-License-Identifier: MIT
#include "kernels.h"

namespace af3 {

void gemv_q_scalar(const QMat & w, const i8 * xq, const u16 * xd, u64 r0, u64 r1, float * y) {
    const u64 nb = w.n_blocks();
    const u64 sb = w.scale_bytes();
    for (u64 r = r0; r < r1; r++) {
        const u8 * row = w.row(r);
        const u16 * sc = (const u16 *)row;
        float acc = 0.0f;
        if (w.dtype == Af3Dtype::Q4G) {
            const u8 * qs = row + sb;
            for (u64 b = 0; b < nb; b++) {
                float d = fp16_to_fp32(sc[b]) * fp16_to_fp32(xd[b]);
                const i8 * xb = xq + b * 32;
                const u8 * qb = qs + b * 16;
                int sum = 0;
                for (int j = 0; j < 16; j++) {
                    sum += (((int)(qb[j] & 0x0f) ^ 8) - 8) * xb[j];
                    sum += (((int)(qb[j] >> 4) ^ 8) - 8) * xb[j + 16];
                }
                acc += d * (float)sum;
            }
        } else {
            const i8 * qs = (const i8 *)(row + sb);
            for (u64 b = 0; b < nb; b++) {
                float d = fp16_to_fp32(sc[b]) * fp16_to_fp32(xd[b]);
                const i8 * xb = xq + b * 32;
                const i8 * qb = qs + b * 32;
                int sum = 0;
                for (int j = 0; j < 32; j++) sum += (int)qb[j] * xb[j];
                acc += d * (float)sum;
            }
        }
        y[r] = acc;
    }
}

void gemm_q_scalar(const QMat & w, const i8 * xq, const u16 * xd, int T, u64 r0, u64 r1,
                   float * y, u64 y_stride) {
    const u64 cols = w.cols;
    const u64 nb = w.n_blocks();
    const u64 sb = w.scale_bytes();
    for (u64 r = r0; r < r1; r++) {
        const u8 * row = w.row(r);
        const u16 * sc = (const u16 *)row;
        float acc[16];
        int t = 0;
        while (t < T) {
            int tc = std::min(T - t, 16);
            for (int i = 0; i < tc; i++) acc[i] = 0.0f;
            for (u64 b = 0; b < nb; b++) {
                float dw = fp16_to_fp32(sc[b]);
                if (w.dtype == Af3Dtype::Q4G) {
                    const u8 * qb = row + sb + b * 16;
                    int8_t wv[32];
                    for (int j = 0; j < 16; j++) {
                        wv[j] = (i8)(((int)(qb[j] & 0x0f) ^ 8) - 8);
                        wv[j + 16] = (i8)(((int)(qb[j] >> 4) ^ 8) - 8);
                    }
                    for (int i = 0; i < tc; i++) {
                        const i8 * xb = xq + (size_t)(t + i) * cols + b * 32;
                        int sum = 0;
                        for (int j = 0; j < 32; j++) sum += (int)wv[j] * xb[j];
                        acc[i] += dw * fp16_to_fp32(xd[(size_t)(t + i) * nb + b]) * (float)sum;
                    }
                } else {
                    const i8 * qb = (const i8 *)(row + sb + b * 32);
                    for (int i = 0; i < tc; i++) {
                        const i8 * xb = xq + (size_t)(t + i) * cols + b * 32;
                        int sum = 0;
                        for (int j = 0; j < 32; j++) sum += (int)qb[j] * xb[j];
                        acc[i] += dw * fp16_to_fp32(xd[(size_t)(t + i) * nb + b]) * (float)sum;
                    }
                }
            }
            for (int i = 0; i < tc; i++) y[(size_t)(t + i) * y_stride + r] = acc[i];
            t += tc;
        }
    }
}

// ---------------------------------------------------------------------------
// elementwise scalar kernels
// ---------------------------------------------------------------------------
void vec_add_f32_scalar(float * dst, const float * a, const float * b, u64 n) {
    for (u64 i = 0; i < n; i++) dst[i] = a[i] + b[i];
}

void vec_mul_f32_scalar(float * dst, const float * a, const float * b, u64 n) {
    for (u64 i = 0; i < n; i++) dst[i] = a[i] * b[i];
}

void rmsnorm_f32_scalar(const float * x, const float * w, u64 n, float eps, float * out) {
    double ss = 0.0;
    for (u64 i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float scale = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    if (w) {
        for (u64 i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
    } else {
        for (u64 i = 0; i < n; i++) out[i] = x[i] * scale;
    }
}

void silu_mul_f32_scalar(const float * gate, const float * up, u64 n, float * out) {
    for (u64 i = 0; i < n; i++) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        out[i] = s * up[i];
    }
}

void softmax_f32_scalar(float * x, u64 n) {
    float mx = -INFINITY;
    for (u64 i = 0; i < n; i++) mx = std::max(mx, x[i]);
    double sum = 0.0;
    for (u64 i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    float inv = (float)(1.0 / sum);
    for (u64 i = 0; i < n; i++) x[i] *= inv;
}

float vec_dot_f32_scalar(const float * a, const float * b, u64 n) {
    double sum = 0.0;
    for (u64 i = 0; i < n; i++) sum += (double)a[i] * (double)b[i];
    return (float)sum;
}

void vec_axpy_f32_scalar(float * y, const float * x, float a, u64 n) {
    for (u64 i = 0; i < n; i++) y[i] += a * x[i];
}

void rope_neox_f32_scalar(float * x, u64 head_dim, u64 n_heads, u64 pos, float theta_base,
                          const float * freq_factors) {
    const u64 half = head_dim / 2;
    for (u64 h = 0; h < n_heads; h++) {
        float * v = x + h * head_dim;
        for (u64 i = 0; i < half; i++) {
            float ff = freq_factors ? freq_factors[i] : 1.0f;
            float theta = (float)pos * powf(theta_base, -2.0f * (float)i / (float)head_dim) / ff;
            float c = cosf(theta), s = sinf(theta);
            float x0 = v[i], x1 = v[i + half];
            v[i] = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
}

// window: [l_cache][n_embd] (oldest first, newest last)
// kernel: [l_cache][n_embd]
void shortconv_step_f32_scalar(const float * window, const float * kernel, u64 l_cache, u64 n_embd,
                               float * out) {
    for (u64 c = 0; c < n_embd; c++) {
        float sum = 0.0f;
        for (u64 k = 0; k < l_cache; k++) sum += window[k * n_embd + c] * kernel[k * n_embd + c];
        out[c] = sum;
    }
}

} // namespace af3
