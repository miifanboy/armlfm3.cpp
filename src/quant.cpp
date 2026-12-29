// armlfm3.cpp - AF3 quantization codecs + GGUF dequantizers
// SPDX-License-Identifier: MIT
#include "quant.h"

namespace af3 {

const char * af3_dtype_name(Af3Dtype t) {
    switch (t) {
        case Af3Dtype::F32: return "f32";
        case Af3Dtype::F16: return "f16";
        case Af3Dtype::Q4G: return "q4g";
        case Af3Dtype::Q8G: return "q8g";
    }
    return "?";
}

bool af3_dtype_from_name(const std::string & name, Af3Dtype & out) {
    if (name == "f32") { out = Af3Dtype::F32; return true; }
    if (name == "f16") { out = Af3Dtype::F16; return true; }
    if (name == "q4g" || name == "q4") { out = Af3Dtype::Q4G; return true; }
    if (name == "q8g" || name == "q8") { out = Af3Dtype::Q8G; return true; }
    return false;
}

// ---------------------------------------------------------------------------
// GGUF dequantizers
// ---------------------------------------------------------------------------

// ggml Q4_0: block = { fp16 d; u8 qs[16]; } -> 32 values, value = (nibble - 8) * d
void dequant_row_q4_0(const void * src, u64 n, float * dst) {
    const u8 * p = (const u8 *)src;
    for (u64 i = 0; i < n; i += 32) {
        u16 dh;
        memcpy(&dh, p, 2);
        float d = fp16_to_fp32(dh);
        const u8 * qs = p + 2;
        for (int j = 0; j < 16; j++) {
            dst[i + j]      = (float)((int)(qs[j] & 0x0f) - 8) * d;
            dst[i + j + 16] = (float)((int)(qs[j] >> 4) - 8) * d;
        }
        p += 18;
    }
}

// ggml Q5_0: block = { fp16 d; u8 qh[4]; u8 qs[16]; } -> 32 values
void dequant_row_q5_0(const void * src, u64 n, float * dst) {
    const u8 * p = (const u8 *)src;
    for (u64 i = 0; i < n; i += 32) {
        u16 dh;
        memcpy(&dh, p, 2);
        float d = fp16_to_fp32(dh);
        u32 qh;
        memcpy(&qh, p + 2, 4);
        const u8 * qs = p + 6;
        for (int j = 0; j < 16; j++) {
            int xh0 = (int)((qh >> j) & 1);
            int xh1 = (int)((qh >> (j + 16)) & 1);
            int x0 = (int)(qs[j] & 0x0f) + (xh0 << 4) - 16;
            int x1 = (int)(qs[j] >> 4) + (xh1 << 4) - 16;
            dst[i + j]      = (float)x0 * d;
            dst[i + j + 16] = (float)x1 * d;
        }
        p += 22;
    }
}

// ggml Q8_0: block = { fp16 d; i8 qs[32]; }
void dequant_row_q8_0(const void * src, u64 n, float * dst) {
    const u8 * p = (const u8 *)src;
    for (u64 i = 0; i < n; i += 32) {
        u16 dh;
        memcpy(&dh, p, 2);
        float d = fp16_to_fp32(dh);
        const i8 * qs = (const i8 *)(p + 2);
        for (int j = 0; j < 32; j++) dst[i + j] = (float)qs[j] * d;
        p += 34;
    }
}

// ggml Q6_K: block = { u8 ql[128]; u8 qh[64]; i8 scales[16]; fp16 d; } -> 256 values
void dequant_row_q6_K(const void * src, u64 n, float * dst) {
    const u8 * p = (const u8 *)src;
    for (u64 i = 0; i < n; i += 256) {
        const u8 * ql = p;
        const u8 * qh = p + 128;
        const i8 * sc = (const i8 *)(p + 192);
        u16 dh;
        memcpy(&dh, p + 208, 2);
        float d = fp16_to_fp32(dh);
        for (int half = 0; half < 2; half++) {
            float * y = dst + i + half * 128;
            const u8 * ql_h = ql + half * 64;
            const u8 * qh_h = qh + half * 32;
            const i8 * sc_h = sc + half * 8;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql_h[l] & 0xF) | (((qh_h[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) - 32;
                y[l + 0]  = d * (float)sc_h[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc_h[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc_h[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc_h[is + 6] * (float)q4;
            }
        }
        p += 210;
    }
}

void dequant_row_f16(const void * src, u64 n, float * dst) {
    const u16 * p = (const u16 *)src;
    for (u64 i = 0; i < n; i++) dst[i] = fp16_to_fp32(p[i]);
}

void dequant_row_f32(const void * src, u64 n, float * dst) {
    memcpy(dst, src, n * sizeof(float));
}

void dequant_row_bf16(const void * src, u64 n, float * dst) {
    const u16 * p = (const u16 *)src;
    for (u64 i = 0; i < n; i++) {
        u32 bits = (u32)p[i] << 16;
        memcpy(&dst[i], &bits, 4);
    }
}

// ---------------------------------------------------------------------------
// AF3 row codecs
// ---------------------------------------------------------------------------

// Q4G: symmetric int4 in [-8, 7] stored as two's complement nibbles (so NEON can
// sign-extend with shift pairs), one fp16 scale per group of 32:
//   value = sign_extend_int4(nibble) * scale
// low nibble holds weights 0..15, high nibble holds weights 16..31 (Q4_0 order).
void quantize_row_q4g(const float * x, u64 K, u8 * row) {
    const u64 nb = K / AF3_GROUP;
    u16 * scales = (u16 *)row;
    u8 * qs = row + af3_scale_bytes(K);
    for (u64 b = 0; b < nb; b++) {
        const float * xb = x + b * AF3_GROUP;
        float amax = 0.0f;
        for (u64 i = 0; i < AF3_GROUP; i++) amax = std::max(amax, fabsf(xb[i]));
        float d = amax / 8.0f;
        float inv = d > 0.0f ? 1.0f / d : 0.0f;
        scales[b] = fp32_to_fp16(d);
        u8 * q = qs + b * 16;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)lrintf(xb[j] * inv);
            int q1 = (int)lrintf(xb[j + 16] * inv);
            q0 = std::min(7, std::max(-8, q0));
            q1 = std::min(7, std::max(-8, q1));
            q[j] = (u8)((q0 & 0xf) | ((q1 & 0xf) << 4));
        }
    }
}

void dequant_row_q4g(const u8 * row, u64 K, float * dst) {
    const u64 nb = K / AF3_GROUP;
    const u16 * scales = (const u16 *)row;
    const u8 * qs = row + af3_scale_bytes(K);
    for (u64 b = 0; b < nb; b++) {
        float d = fp16_to_fp32(scales[b]);
        const u8 * q = qs + b * 16;
        float * y = dst + b * AF3_GROUP;
        for (int j = 0; j < 16; j++) {
            y[j]      = (float)(((int)(q[j] & 0x0f) ^ 8) - 8) * d;
            y[j + 16] = (float)(((int)(q[j] >> 4) ^ 8) - 8) * d;
        }
    }
}

void quantize_row_q8g(const float * x, u64 K, u8 * row) {
    const u64 nb = K / AF3_GROUP;
    u16 * scales = (u16 *)row;
    i8 * qs = (i8 *)(row + af3_scale_bytes(K));
    for (u64 b = 0; b < nb; b++) {
        const float * xb = x + b * AF3_GROUP;
        float amax = 0.0f;
        for (u64 i = 0; i < AF3_GROUP; i++) amax = std::max(amax, fabsf(xb[i]));
        float d = amax / 127.0f;
        float inv = d > 0.0f ? 1.0f / d : 0.0f;
        scales[b] = fp32_to_fp16(d);
        for (u64 i = 0; i < AF3_GROUP; i++) {
            int q = (int)lrintf(xb[i] * inv);
            q = std::min(127, std::max(-127, q));
            qs[b * AF3_GROUP + i] = (i8)q;
        }
    }
}

void dequant_row_q8g(const u8 * row, u64 K, float * dst) {
    const u64 nb = K / AF3_GROUP;
    const u16 * scales = (const u16 *)row;
    const i8 * qs = (const i8 *)(row + af3_scale_bytes(K));
    for (u64 b = 0; b < nb; b++) {
        float d = fp16_to_fp32(scales[b]);
        for (u64 i = 0; i < AF3_GROUP; i++) dst[b * AF3_GROUP + i] = (float)qs[b * AF3_GROUP + i] * d;
    }
}

// ---------------------------------------------------------------------------
// Runtime activation quantization
// ---------------------------------------------------------------------------
void quantize_act_q8(const float * x, u64 K, i8 * q, u16 * d) {
    const u64 nb = K / AF3_GROUP;
    for (u64 b = 0; b < nb; b++) {
        const float * xb = x + b * AF3_GROUP;
        float amax = 0.0f;
        for (u64 i = 0; i < AF3_GROUP; i++) amax = std::max(amax, fabsf(xb[i]));
        float scale = amax / 127.0f;
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        d[b] = fp32_to_fp16(scale);
        i8 * qb = q + b * AF3_GROUP;
        for (u64 i = 0; i < AF3_GROUP; i++) {
            int v = (int)lrintf(xb[i] * inv);
            v = std::min(127, std::max(-127, v));
            qb[i] = (i8)v;
        }
    }
}

} // namespace af3
