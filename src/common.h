// armlfm3.cpp - common definitions
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <chrono>

namespace af3 {

using i8  = int8_t;
using u8  = uint8_t;
using i16 = int16_t;
using u16 = uint16_t;
using i32 = int32_t;
using u32 = uint32_t;
using i64 = int64_t;
using u64 = uint64_t;

struct Error : std::runtime_error {
    explicit Error(const std::string & msg) : std::runtime_error(msg) {}
};

#define AF3_CHECK(cond, ...)                                              \
    do {                                                                  \
        if (!(cond)) {                                                    \
            char _af3_buf[512];                                           \
            snprintf(_af3_buf, sizeof(_af3_buf), __VA_ARGS__);            \
            throw af3::Error(std::string(_af3_buf));                      \
        }                                                                 \
    } while (0)

template <typename T, typename U>
inline T align_up(T v, U a) { return (v + (T)a - 1) / (T)a * (T)a; }

// ---------------------------------------------------------------------------
// global log level (0 = error only, 1 = info, 2 = debug)
// ---------------------------------------------------------------------------
extern int g_log_level;

#define AF3_LOG(level, ...)                                               \
    do {                                                                  \
        if (af3::g_log_level >= (level)) {                                \
            fprintf(stderr, __VA_ARGS__);                                 \
            fflush(stderr);                                               \
        }                                                                 \
    } while (0)

#define AF3_LOG_INFO(...)  AF3_LOG(1, __VA_ARGS__)
#define AF3_LOG_DEBUG(...) AF3_LOG(2, __VA_ARGS__)

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// IEEE 754 half <-> single conversion (portable bit twiddling)
// ---------------------------------------------------------------------------
inline float fp16_to_fp32(u16 h) {
    u32 sign = (u32)(h & 0x8000u) << 16;
    u32 exp  = (h >> 10) & 0x1f;
    u32 mant = h & 0x3ff;
    u32 bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

inline u16 fp32_to_fp16(float f) {
    u32 bits;
    memcpy(&bits, &f, sizeof(bits));
    u32 sign = (bits >> 16) & 0x8000u;
    i32  exp  = (i32)((bits >> 23) & 0xff) - 127 + 15;
    u32 mant = bits & 0x7fffffu;
    if (((bits >> 23) & 0xff) == 0xff) {
        // inf / nan
        return (u16)(sign | 0x7c00 | (mant ? 0x200 : 0));
    }
    if (exp <= 0) {
        if (exp < -10) return (u16)sign;
        mant |= 0x800000u;
        int shift = 14 - exp;
        u32 m = mant >> shift;
        // round to nearest
        if ((mant >> (shift - 1)) & 1) m++;
        return (u16)(sign | m);
    }
    if (exp >= 31) {
        return (u16)(sign | 0x7c00);
    }
    u32 m = mant >> 13;
    u32 round_bit = (mant >> 12) & 1;
    u16 h = (u16)(sign | ((u32)exp << 10) | m);
    if (round_bit) h++;
    return h;
}

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------
inline std::string fmt(const char * format, ...) {
    char buf[1024];
    va_list args;
    va_start(args, format);
    vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    return std::string(buf);
}

} // namespace af3
