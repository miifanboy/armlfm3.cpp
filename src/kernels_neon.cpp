// armlfm3.cpp - AArch64 NEON kernels (ARMv8.0: no dotprod, no FP16 arithmetic)
// SPDX-License-Identifier: MIT
//
// Design notes (RK3399 = 2x Cortex-A72 + 4x Cortex-A53):
//  - weights stream from memory (4.5 bits/weight for Q4G); decode leans on
//    vmull_s8 -> vpadalq_s16 int8 dot products (2x 8-lane multiply per 16 bytes)
//  - Q4G nibbles are two's complement int4, so sign extension is
//    vshl+vshr (low nibble) and vshr (high nibble)
//  - activation scales (fp16) are converted in bulk (FCVTL) and multiplied
//    into the weight scales once per block chunk
//  - 4 output rows are computed together in gemv to reuse activation loads
#include <arm_neon.h>
#include "kernels.h"

namespace af3 {

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
static inline void cvt_f16_to_f32(const u16 * src, u64 n, float * dst) {
    u64 i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vld1q_f16((const __fp16 *)(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; i < n; i++) dst[i] = fp16_to_fp32(src[i]);
}

// vectorized expf approximation (~1e-6 relative accuracy on the valid range)
static inline float32x4_t vexpq_f32(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    x = vminq_f32(x, vdupq_n_f32(88.0f));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    float32x4_t k = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmaq_f32(x, k, vnegq_f32(ln2_hi));
    r = vfmaq_f32(r, k, vnegq_f32(ln2_lo));
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t ki = vcvtq_s32_f32(k);
    int32x4_t pow2 = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2));
}

// dot product of one 32-value Q4G block with 32 int8 activations (two's complement int4)
static inline int32_t dot_q4_block(const u8 * qp, int8x16_t x0, int8x16_t x1) {
    uint8x16_t q = vld1q_u8(qp);
    int8x16_t qs = vreinterpretq_s8_u8(q);
    int8x16_t lo = vshrq_n_s8(vshlq_n_s8(qs, 4), 4);   // sign-extended low nibbles (weights 0..15)
    int8x16_t hi = vshrq_n_s8(qs, 4);                 // sign-extended high nibbles (weights 16..31)
    int32x4_t s = vpaddlq_s16(vmull_s8(vget_low_s8(lo), vget_low_s8(x0)));
    s = vpadalq_s16(s, vmull_s8(vget_high_s8(lo), vget_high_s8(x0)));
    s = vpadalq_s16(s, vmull_s8(vget_low_s8(hi), vget_low_s8(x1)));
    s = vpadalq_s16(s, vmull_s8(vget_high_s8(hi), vget_high_s8(x1)));
    return vaddvq_s32(s);
}

// dot product of one 32-value Q8G block with 32 int8 activations
static inline int32_t dot_q8_block(const i8 * wp, int8x16_t x0, int8x16_t x1) {
    int8x16_t w0 = vld1q_s8(wp);
    int8x16_t w1 = vld1q_s8(wp + 16);
    int32x4_t s = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
    s = vpadalq_s16(s, vmull_s8(vget_high_s8(w0), vget_high_s8(x0)));
    s = vpadalq_s16(s, vmull_s8(vget_low_s8(w1), vget_low_s8(x1)));
    s = vpadalq_s16(s, vmull_s8(vget_high_s8(w1), vget_high_s8(x1)));
    return vaddvq_s32(s);
}

// ---------------------------------------------------------------------------
// GEMV: y[r] = dot(W[r], x) for r in [r0, r1)
// ---------------------------------------------------------------------------
static constexpr u64 GEMV_CHUNK = 128;  // blocks per scale-conversion chunk

template <bool IS_Q4>
static void gemv_q_neon_impl(const QMat & w, const i8 * xq, const u16 * xd, u64 r0, u64 r1, float * y) {
    const u64 nb = w.n_blocks();
    const u64 sb = w.scale_bytes();
    const u64 rb = w.row_bytes();
    const u8 * base = w.data;

    float dxb[GEMV_CHUNK];
    float dwb[4][GEMV_CHUNK];

    u64 r = r0;
    for (; r + 4 <= r1; r += 4) {
        const u8 * rows[4] = { base + (r + 0) * rb, base + (r + 1) * rb, base + (r + 2) * rb, base + (r + 3) * rb };
        const u8 * qptr[4];
        const u16 * scptr[4];
        for (int i = 0; i < 4; i++) {
            scptr[i] = (const u16 *)rows[i];
            qptr[i] = rows[i] + sb;
        }
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (u64 b0 = 0; b0 < nb; b0 += GEMV_CHUNK) {
            u64 c = std::min(GEMV_CHUNK, nb - b0);
            cvt_f16_to_f32(xd + b0, c, dxb);
            for (int i = 0; i < 4; i++) {
                cvt_f16_to_f32(scptr[i] + b0, c, dwb[i]);
                u64 j = 0;
                for (; j + 4 <= c; j += 4) {
                    vst1q_f32(dwb[i] + j, vmulq_f32(vld1q_f32(dwb[i] + j), vld1q_f32(dxb + j)));
                }
                for (; j < c; j++) dwb[i][j] *= dxb[j];
            }

            float a0 = acc0, a1 = acc1, a2 = acc2, a3 = acc3;
            const u64 pf = 8;  // prefetch distance in blocks
            if (IS_Q4) {
                for (u64 j = 0; j < c; j++) {
                    u64 b = b0 + j;
                    if (j + pf < c) {
                        __builtin_prefetch(qptr[0] + (b + pf) * 16, 0, 0);
                        __builtin_prefetch(qptr[1] + (b + pf) * 16, 0, 0);
                        __builtin_prefetch(qptr[2] + (b + pf) * 16, 0, 0);
                        __builtin_prefetch(qptr[3] + (b + pf) * 16, 0, 0);
                    }
                    int8x16_t x0 = vld1q_s8(xq + b * 32);
                    int8x16_t x1 = vld1q_s8(xq + b * 32 + 16);
                    a0 += dwb[0][j] * (float)dot_q4_block(qptr[0] + b * 16, x0, x1);
                    a1 += dwb[1][j] * (float)dot_q4_block(qptr[1] + b * 16, x0, x1);
                    a2 += dwb[2][j] * (float)dot_q4_block(qptr[2] + b * 16, x0, x1);
                    a3 += dwb[3][j] * (float)dot_q4_block(qptr[3] + b * 16, x0, x1);
                }
            } else {
                for (u64 j = 0; j < c; j++) {
                    u64 b = b0 + j;
                    if (j + pf < c) {
                        __builtin_prefetch(qptr[0] + (b + pf) * 32, 0, 0);
                        __builtin_prefetch(qptr[1] + (b + pf) * 32, 0, 0);
                        __builtin_prefetch(qptr[2] + (b + pf) * 32, 0, 0);
                        __builtin_prefetch(qptr[3] + (b + pf) * 32, 0, 0);
                    }
                    int8x16_t x0 = vld1q_s8(xq + b * 32);
                    int8x16_t x1 = vld1q_s8(xq + b * 32 + 16);
                    a0 += dwb[0][j] * (float)dot_q8_block((const i8 *)(qptr[0] + b * 32), x0, x1);
                    a1 += dwb[1][j] * (float)dot_q8_block((const i8 *)(qptr[1] + b * 32), x0, x1);
                    a2 += dwb[2][j] * (float)dot_q8_block((const i8 *)(qptr[2] + b * 32), x0, x1);
                    a3 += dwb[3][j] * (float)dot_q8_block((const i8 *)(qptr[3] + b * 32), x0, x1);
                }
            }
            acc0 = a0; acc1 = a1; acc2 = a2; acc3 = a3;
        }
        y[r + 0] = acc0;
        y[r + 1] = acc1;
        y[r + 2] = acc2;
        y[r + 3] = acc3;
    }

    // tail rows (1..3)
    for (; r < r1; r++) {
        const u8 * row = base + r * rb;
        const u16 * sc = (const u16 *)row;
        const u8 * q = row + sb;
        float acc = 0.0f;
        for (u64 b0 = 0; b0 < nb; b0 += GEMV_CHUNK) {
            u64 c = std::min(GEMV_CHUNK, nb - b0);
            cvt_f16_to_f32(xd + b0, c, dxb);
            cvt_f16_to_f32(sc + b0, c, dwb[0]);
            for (u64 j = 0; j < c; j++) dwb[0][j] *= dxb[j];
            if (IS_Q4) {
                for (u64 j = 0; j < c; j++) {
                    u64 b = b0 + j;
                    int8x16_t x0 = vld1q_s8(xq + b * 32);
                    int8x16_t x1 = vld1q_s8(xq + b * 32 + 16);
                    acc += dwb[0][j] * (float)dot_q4_block(q + b * 16, x0, x1);
                }
            } else {
                for (u64 j = 0; j < c; j++) {
                    u64 b = b0 + j;
                    int8x16_t x0 = vld1q_s8(xq + b * 32);
                    int8x16_t x1 = vld1q_s8(xq + b * 32 + 16);
                    acc += dwb[0][j] * (float)dot_q8_block((const i8 *)(q + b * 32), x0, x1);
                }
            }
        }
        y[r] = acc;
    }
}

void gemv_q_neon(const QMat & w, const i8 * xq, const u16 * xd, u64 r0, u64 r1, float * y) {
    if (w.dtype == Af3Dtype::Q4G) gemv_q_neon_impl<true>(w, xq, xd, r0, r1, y);
    else gemv_q_neon_impl<false>(w, xq, xd, r0, r1, y);
}

// ---------------------------------------------------------------------------
// GEMM: Y[t][r] = dot(W[r], X[t]) for r in [r0, r1), t in [0, T)
// Weights are decoded once per block and reused across up to 8 tokens.
// ---------------------------------------------------------------------------
static constexpr int GEMM_TBLOCK = 8;
static constexpr u64 GEMM_CHUNK = 64;

template <bool IS_Q4>
static void gemm_q_neon_impl(const QMat & w, const i8 * xq, const u16 * xd, int T, u64 r0, u64 r1,
                             float * y, u64 y_stride) {
    const u64 nb = w.n_blocks();
    const u64 cols = w.cols;
    const u64 sb = w.scale_bytes();
    const u64 rb = w.row_bytes();

    float dwb[GEMM_CHUNK];
    float dxb[GEMM_TBLOCK][GEMM_CHUNK];

    for (u64 r = r0; r < r1; r++) {
        const u8 * row = w.data + r * rb;
        const u16 * sc = (const u16 *)row;
        const u8 * q = row + sb;

        for (int t0 = 0; t0 < T; t0 += GEMM_TBLOCK) {
            int tc = std::min(GEMM_TBLOCK, T - t0);
            float acc[GEMM_TBLOCK];
            for (int j = 0; j < tc; j++) acc[j] = 0.0f;

            for (u64 b0 = 0; b0 < nb; b0 += GEMM_CHUNK) {
                u64 c = std::min(GEMM_CHUNK, nb - b0);
                cvt_f16_to_f32(sc + b0, c, dwb);
                for (int j = 0; j < tc; j++) {
                    const u16 * xdj = xd + (size_t)(t0 + j) * nb + b0;
                    cvt_f16_to_f32(xdj, c, dxb[j]);
                    u64 k = 0;
                    for (; k + 4 <= c; k += 4) {
                        vst1q_f32(dxb[j] + k, vmulq_f32(vld1q_f32(dxb[j] + k), vld1q_f32(dwb + k)));
                    }
                    for (; k < c; k++) dxb[j][k] *= dwb[k];
                }

                if (IS_Q4) {
                    for (u64 bj = 0; bj < c; bj++) {
                        u64 b = b0 + bj;
                        uint8x16_t qv = vld1q_u8(q + b * 16);
                        int8x16_t qs = vreinterpretq_s8_u8(qv);
                        int8x16_t lo = vshrq_n_s8(vshlq_n_s8(qs, 4), 4);
                        int8x16_t hi = vshrq_n_s8(qs, 4);
                        int8x8_t lo_l = vget_low_s8(lo), lo_h = vget_high_s8(lo);
                        int8x8_t hi_l = vget_low_s8(hi), hi_h = vget_high_s8(hi);
                        for (int j = 0; j < tc; j++) {
                            const i8 * xb = xq + (size_t)(t0 + j) * cols + b * 32;
                            int8x16_t x0 = vld1q_s8(xb);
                            int8x16_t x1 = vld1q_s8(xb + 16);
                            int32x4_t s = vpaddlq_s16(vmull_s8(lo_l, vget_low_s8(x0)));
                            s = vpadalq_s16(s, vmull_s8(lo_h, vget_high_s8(x0)));
                            s = vpadalq_s16(s, vmull_s8(hi_l, vget_low_s8(x1)));
                            s = vpadalq_s16(s, vmull_s8(hi_h, vget_high_s8(x1)));
                            acc[j] += dxb[j][bj] * (float)vaddvq_s32(s);
                        }
                    }
                } else {
                    for (u64 bj = 0; bj < c; bj++) {
                        u64 b = b0 + bj;
                        int8x16_t w0 = vld1q_s8((const i8 *)(q + b * 32));
                        int8x16_t w1 = vld1q_s8((const i8 *)(q + b * 32 + 16));
                        int8x8_t w0l = vget_low_s8(w0), w0h = vget_high_s8(w0);
                        int8x8_t w1l = vget_low_s8(w1), w1h = vget_high_s8(w1);
                        for (int j = 0; j < tc; j++) {
                            const i8 * xb = xq + (size_t)(t0 + j) * cols + b * 32;
                            int8x16_t x0 = vld1q_s8(xb);
                            int8x16_t x1 = vld1q_s8(xb + 16);
                            int32x4_t s = vpaddlq_s16(vmull_s8(w0l, vget_low_s8(x0)));
                            s = vpadalq_s16(s, vmull_s8(w0h, vget_high_s8(x0)));
                            s = vpadalq_s16(s, vmull_s8(w1l, vget_low_s8(x1)));
                            s = vpadalq_s16(s, vmull_s8(w1h, vget_high_s8(x1)));
                            acc[j] += dxb[j][bj] * (float)vaddvq_s32(s);
                        }
                    }
                }
            }
            for (int j = 0; j < tc; j++) y[(size_t)(t0 + j) * y_stride + r] = acc[j];
        }
    }
}

void gemm_q_neon(const QMat & w, const i8 * xq, const u16 * xd, int T, u64 r0, u64 r1,
                 float * y, u64 y_stride) {
    if (w.dtype == Af3Dtype::Q4G) gemm_q_neon_impl<true>(w, xq, xd, T, r0, r1, y, y_stride);
    else gemm_q_neon_impl<false>(w, xq, xd, T, r0, r1, y, y_stride);
}

// ---------------------------------------------------------------------------
// elementwise kernels
// ---------------------------------------------------------------------------
void vec_add_f32_neon(float * dst, const float * a, const float * b, u64 n) {
    u64 i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    for (; i < n; i++) dst[i] = a[i] + b[i];
}

void vec_mul_f32_neon(float * dst, const float * a, const float * b, u64 n) {
    u64 i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    for (; i < n; i++) dst[i] = a[i] * b[i];
}

void rmsnorm_f32_neon(const float * x, const float * w, u64 n, float eps, float * out) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    u64 i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        s0 = vfmaq_f32(s0, x0, x0);
        s1 = vfmaq_f32(s1, x1, x1);
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) sum += x[i] * x[i];
    float inv = 1.0f / sqrtf(sum / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    if (w) {
        for (; i + 4 <= n; i += 4) {
            float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
            vst1q_f32(out + i, v);
        }
        for (; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vinv));
        for (; i < n; i++) out[i] = x[i] * inv;
    }
}

void silu_mul_f32_neon(const float * gate, const float * up, u64 n, float * out) {
    u64 i = 0;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t g = vld1q_f32(gate + i);
        float32x4_t u = vld1q_f32(up + i);
        float32x4_t e = vexpq_f32(vnegq_f32(g));
        float32x4_t denom = vaddq_f32(one, e);
        float32x4_t silu = vdivq_f32(g, denom);
        vst1q_f32(out + i, vmulq_f32(silu, u));
    }
    for (; i < n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

void softmax_f32_neon(float * x, u64 n) {
    if (n == 0) return;
    u64 i = 0;
    float32x4_t mx = vdupq_n_f32(-INFINITY);
    for (; i + 4 <= n; i += 4) mx = vmaxq_f32(mx, vld1q_f32(x + i));
    float maxv = vmaxvq_f32(mx);
    for (; i < n; i++) maxv = std::max(maxv, x[i]);
    float32x4_t vmax = vdupq_n_f32(maxv);

    float32x4_t sumv = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t e = vexpq_f32(vsubq_f32(vld1q_f32(x + i), vmax));
        vst1q_f32(x + i, e);
        sumv = vaddq_f32(sumv, e);
    }
    float sum = vaddvq_f32(sumv);
    for (; i < n; i++) {
        float e = expf(x[i] - maxv);
        x[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    for (; i < n; i++) x[i] *= inv;
}

float vec_dot_f32_neon(const float * a, const float * b, u64 n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f), s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    u64 i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

void vec_axpy_f32_neon(float * y, const float * x, float a, u64 n) {
    float32x4_t va = vdupq_n_f32(a);
    u64 i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    for (; i < n; i++) y[i] += a * x[i];
}

void rope_neox_f32_neon(float * x, u64 head_dim, u64 n_heads, u64 pos, float theta_base,
                        const float * freq_factors) {
    const u64 half = head_dim / 2;
    if (half > 512) {
        rope_neox_f32_scalar(x, head_dim, n_heads, pos, theta_base, freq_factors);
        return;
    }
    float cos_t[512], sin_t[512];
    for (u64 i = 0; i < half; i++) {
        float ff = freq_factors ? freq_factors[i] : 1.0f;
        float theta = (float)pos * powf(theta_base, -2.0f * (float)i / (float)head_dim) / ff;
        cos_t[i] = cosf(theta);
        sin_t[i] = sinf(theta);
    }
    for (u64 h = 0; h < n_heads; h++) {
        float * v = x + h * head_dim;
        float * v2 = v + half;
        u64 i = 0;
        for (; i + 4 <= half; i += 4) {
            float32x4_t x0 = vld1q_f32(v + i);
            float32x4_t x1 = vld1q_f32(v2 + i);
            float32x4_t c = vld1q_f32(cos_t + i);
            float32x4_t s = vld1q_f32(sin_t + i);
            float32x4_t o0 = vsubq_f32(vmulq_f32(x0, c), vmulq_f32(x1, s));
            float32x4_t o1 = vaddq_f32(vmulq_f32(x0, s), vmulq_f32(x1, c));
            vst1q_f32(v + i, o0);
            vst1q_f32(v2 + i, o1);
        }
        for (; i < half; i++) {
            float x0 = v[i], x1 = v2[i];
            v[i] = x0 * cos_t[i] - x1 * sin_t[i];
            v2[i] = x0 * sin_t[i] + x1 * cos_t[i];
        }
    }
}

void shortconv_step_f32_neon(const float * window, const float * kernel, u64 l_cache, u64 n_embd,
                             float * out) {
    u64 c = 0;
    for (; c + 4 <= n_embd; c += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (u64 k = 0; k < l_cache; k++) {
            acc = vfmaq_f32(acc, vld1q_f32(window + k * n_embd + c), vld1q_f32(kernel + k * n_embd + c));
        }
        vst1q_f32(out + c, acc);
    }
    for (; c < n_embd; c++) {
        float sum = 0.0f;
        for (u64 k = 0; k < l_cache; k++) sum += window[k * n_embd + c] * kernel[k * n_embd + c];
        out[c] = sum;
    }
}

} // namespace af3
