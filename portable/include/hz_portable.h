/*
 * hz_portable.h - Portable C99 base library for libhz (HZ Audio + HZ Video)
 *
 * Strictly C99, scalar, zero SIMD/thread/OS requirements, endian-safe,
 * alignment-safe, free of signed integer overflow UB, and software-defined
 * IEEE-754 binary32 <-> binary16 and round-half-to-even conversions.
 *
 * License: Apache-2.0
 */
#ifndef HZ_PORTABLE_H
#define HZ_PORTABLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Version
 * ============================================================================ */

#define HZ_VERSION_MAJOR 2
#define HZ_VERSION_MINOR 0
#define HZ_VERSION_PATCH 0
#define HZ_VERSION_STR   "2.0.0-portable"

/* ============================================================================
 * Error codes (negative on failure, 0 on success)
 * ============================================================================ */

#define HZ_OK              0
#define HZ_ERR_PARAM      -1
#define HZ_ERR_CRC        -2
#define HZ_ERR_FORMAT     -3
#define HZ_ERR_TRUNC      -4
#define HZ_ERR_NOMEM      -5
#define HZ_ERR_UNSUPPORTED -6
#define HZ_ERR_IO         -7

const char *hz_strerror(int err);

/* C99 compile-time assertion helper */
#define HZ_STATIC_ASSERT(cond, name) typedef char hz_static_assert_##name[(cond) ? 1 : -1]

/* Ensure 8-bit bytes and expected fixed widths */
HZ_STATIC_ASSERT(sizeof(uint8_t) == 1, u8_size);
HZ_STATIC_ASSERT(sizeof(uint16_t) == 2, u16_size);
HZ_STATIC_ASSERT(sizeof(uint32_t) == 4, u32_size);
HZ_STATIC_ASSERT(sizeof(uint64_t) == 8, u64_size);
HZ_STATIC_ASSERT(sizeof(float) == 4, f32_size);

/* ============================================================================
 * Little-endian byte-by-byte readers/writers (no casts, no unaligned access)
 * ============================================================================ */

static inline uint16_t hz_rd_u16le(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t hz_rd_u24le(const uint8_t *p)
{
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16);
}

static inline uint32_t hz_rd_u32le(const uint8_t *p)
{
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint64_t hz_rd_u64le(const uint8_t *p)
{
    return (uint64_t)p[0]
         | ((uint64_t)p[1] << 8)
         | ((uint64_t)p[2] << 16)
         | ((uint64_t)p[3] << 24)
         | ((uint64_t)p[4] << 32)
         | ((uint64_t)p[5] << 40)
         | ((uint64_t)p[6] << 48)
         | ((uint64_t)p[7] << 56);
}

static inline int16_t hz_rd_i16le(const uint8_t *p)
{
    uint16_t u = hz_rd_u16le(p);
    return (int16_t)u;
}

static inline int32_t hz_rd_i24le(const uint8_t *p)
{
    uint32_t u = hz_rd_u24le(p);
    if (u & 0x00800000u) {
        u |= 0xFF000000u;
    }
    return (int32_t)u;
}

static inline int32_t hz_rd_i32le(const uint8_t *p)
{
    uint32_t u = hz_rd_u32le(p);
    return (int32_t)u;
}

static inline void hz_wr_u16le(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void hz_wr_u24le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
}

static inline void hz_wr_u32le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void hz_wr_u64le(uint8_t *p, uint64_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
    p[4] = (uint8_t)((v >> 32) & 0xFFu);
    p[5] = (uint8_t)((v >> 40) & 0xFFu);
    p[6] = (uint8_t)((v >> 48) & 0xFFu);
    p[7] = (uint8_t)((v >> 56) & 0xFFu);
}

/* ============================================================================
 * Portable arithmetic right shifts, bit helpers, and clamping
 * ============================================================================ */

/* Arithmetic right shift (floor division by 2^s), safe for all s >= 0 */
static inline int32_t hz_asr32(int32_t x, unsigned int s)
{
    if (s == 0u) {
        return x;
    }
    if (s >= 32u) {
        return (x < 0) ? (int32_t)(-1) : (int32_t)0;
    }
    {
        uint32_t u = (uint32_t)x;
        uint32_t r = u >> s;
        if (x < 0) {
            r |= (~0u) << (32u - s);
        }
        return (int32_t)r;
    }
}

static inline int64_t hz_asr64(int64_t x, unsigned int s)
{
    if (s == 0u) {
        return x;
    }
    if (s >= 64u) {
        return (x < 0) ? (int64_t)(-1) : (int64_t)0;
    }
    {
        uint64_t u = (uint64_t)x;
        uint64_t r = u >> s;
        if (x < 0) {
            r |= (~(uint64_t)0) << (64u - s);
        }
        return (int64_t)r;
    }
}

static inline int hz_clz32(uint32_t x)
{
    int n = 0;
    if (x == 0u) {
        return 32;
    }
    if ((x & 0xFFFF0000u) == 0u) { n += 16; x <<= 16; }
    if ((x & 0xFF000000u) == 0u) { n += 8;  x <<= 8;  }
    if ((x & 0xF0000000u) == 0u) { n += 4;  x <<= 4;  }
    if ((x & 0xC0000000u) == 0u) { n += 2;  x <<= 2;  }
    if ((x & 0x80000000u) == 0u) { n += 1; }
    return n;
}

static inline int32_t hz_clamp_i32(int32_t v, int32_t lo, int32_t hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline int64_t hz_clamp_i64(int64_t v, int64_t lo, int64_t hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline uint8_t hz_clamp_u8(int32_t v)
{
    return (uint8_t)((v < 0) ? 0 : ((v > 255) ? 255 : v));
}

static inline uint16_t hz_clamp_u16(int32_t v, int32_t max_val)
{
    return (uint16_t)((v < 0) ? 0 : ((v > max_val) ? max_val : v));
}

/* ============================================================================
 * IEEE-754 binary32 bit-casting and software FP16 / RNE conversions
 * ============================================================================ */

static inline uint32_t hz_f32_bits(float f)
{
    union {
        float f;
        uint32_t u;
    } conv;
    conv.f = f;
    return conv.u;
}

static inline float hz_bits_f32(uint32_t u)
{
    union {
        float f;
        uint32_t u;
    } conv;
    conv.u = u;
    return conv.f;
}

/*
 * Software IEEE-754 binary32 -> binary16 (round-to-nearest-even).
 * Matches src/hzv_cpu_v20.c f32_to_fp16_rn / CUDA __float2half bit-for-bit.
 */
uint16_t hz_f32_to_f16_rne(float f);

/*
 * Software IEEE-754 binary16 -> binary32 (exact).
 * Matches src/hzv_cpu_v20.c fp16_to_f32 / CUDA __half2float bit-for-bit.
 */
float hz_f16_to_f32(uint16_t h);

/*
 * Software IEEE-754 binary32 -> int32 (round-to-nearest-even, no x87/libm).
 * NaN -> 0, overflow saturates to [INT32_MIN, INT32_MAX].
 */
int32_t hz_rint_f32_to_i32(float x);

/* ============================================================================
 * IEEE 802.3 CRC-32 (poly 0xEDB88320, "123456789" -> 0xCBF43926)
 *
 * Streaming API uses standard zlib-style running CRC (initial value = 0):
 *   uint32_t crc = 0u;
 *   crc = hz_crc32_update(crc, chunk1, len1);
 *   crc = hz_crc32_update(crc, chunk2, len2);
 * ============================================================================ */

uint32_t hz_crc32_update(uint32_t crc, const uint8_t *data, size_t len);
uint32_t hz_crc32(const uint8_t *data, size_t len);

/* ============================================================================
 * Generic MSB-first Bitstream Reader / Writer (bounds-checked, no UB)
 * ============================================================================ */

typedef struct {
    const uint8_t *data;
    size_t size;
    size_t pos;
    uint64_t buf;
    int nbits;
    int error;
} hz_br_t;

typedef struct {
    uint8_t *data;
    size_t cap;
    size_t pos;
    uint64_t buf;
    int nbits;
    int error;
} hz_bw_t;

static inline void hz_br_init(hz_br_t *br, const uint8_t *data, size_t size)
{
    br->data = data;
    br->size = size;
    br->pos = 0u;
    br->buf = 0u;
    br->nbits = 0;
    br->error = HZ_OK;
}

static inline void hz_br_refill(hz_br_t *br)
{
    while (br->nbits <= 56 && br->pos < br->size) {
        br->buf = (br->buf << 8) | (uint64_t)br->data[br->pos++];
        br->nbits += 8;
    }
}

static inline uint64_t hz_br_bits_left(const hz_br_t *br)
{
    uint64_t bytes_left = (br->pos <= br->size) ? (uint64_t)(br->size - br->pos) : 0u;
    return (bytes_left * 8u) + (uint64_t)((br->nbits > 0) ? br->nbits : 0);
}

static inline uint32_t hz_br_peek(hz_br_t *br, unsigned int n)
{
    if (n == 0u) {
        return 0u;
    }
    if (n > 32u) {
        br->error = HZ_ERR_PARAM;
        return 0u;
    }
    if (br->nbits < (int)n) {
        hz_br_refill(br);
    }
    if (br->nbits < (int)n) {
        br->error = HZ_ERR_TRUNC;
        return 0u;
    }
    {
        uint64_t mask = (n == 32u) ? 0xFFFFFFFFu : (((uint64_t)1u << n) - 1u);
        return (uint32_t)((br->buf >> (unsigned int)(br->nbits - (int)n)) & mask);
    }
}

static inline void hz_br_skip(hz_br_t *br, unsigned int n)
{
    while (n > 0u) {
        unsigned int chunk;
        if (br->nbits == 0) {
            hz_br_refill(br);
            if (br->nbits == 0) {
                br->error = HZ_ERR_TRUNC;
                return;
            }
        }
        chunk = (n < (unsigned int)br->nbits) ? n : (unsigned int)br->nbits;
        br->nbits -= (int)chunk;
        n -= chunk;
    }
    if (br->nbits == 0) {
        br->buf = 0u;
    } else if (br->nbits < 64) {
        br->buf &= (((uint64_t)1u << (unsigned int)br->nbits) - 1u);
    }
}

static inline uint32_t hz_br_read(hz_br_t *br, unsigned int n)
{
    uint32_t v;
    if (n == 0u) {
        return 0u;
    }
    if (n > 32u) {
        br->error = HZ_ERR_PARAM;
        return 0u;
    }
    if (br->nbits < (int)n) {
        hz_br_refill(br);
    }
    if (br->nbits < (int)n) {
        br->error = HZ_ERR_TRUNC;
        return 0u;
    }
    v = hz_br_peek(br, n);
    br->nbits -= (int)n;
    if (br->nbits == 0) {
        br->buf = 0u;
    } else {
        br->buf &= (((uint64_t)1u << (unsigned int)br->nbits) - 1u);
    }
    return v;
}

static inline void hz_br_align_byte(hz_br_t *br)
{
    int rem = br->nbits & 7;
    if (rem > 0) {
        br->nbits -= rem;
        if (br->nbits == 0) {
            br->buf = 0u;
        } else {
            br->buf &= (((uint64_t)1u << (unsigned int)br->nbits) - 1u);
        }
    }
}

static inline void hz_bw_init(hz_bw_t *bw, uint8_t *data, size_t cap)
{
    bw->data = data;
    bw->cap = cap;
    bw->pos = 0u;
    bw->buf = 0u;
    bw->nbits = 0;
    bw->error = HZ_OK;
}

static inline int hz_bw_write(hz_bw_t *bw, uint32_t val, unsigned int n)
{
    if (bw->error != HZ_OK) {
        return bw->error;
    }
    if (n == 0u) {
        return HZ_OK;
    }
    if (n > 32u) {
        bw->error = HZ_ERR_PARAM;
        return bw->error;
    }
    {
        uint64_t mask = (n == 32u) ? 0xFFFFFFFFu : (((uint64_t)1u << n) - 1u);
        bw->buf = (bw->buf << n) | ((uint64_t)val & mask);
        bw->nbits += (int)n;
    }
    while (bw->nbits >= 8) {
        if (bw->pos >= bw->cap) {
            bw->error = HZ_ERR_TRUNC;
            return bw->error;
        }
        bw->nbits -= 8;
        bw->data[bw->pos++] = (uint8_t)((bw->buf >> (unsigned int)bw->nbits) & 0xFFu);
    }
    if (bw->nbits == 0) {
        bw->buf = 0u;
    } else {
        bw->buf &= (((uint64_t)1u << (unsigned int)bw->nbits) - 1u);
    }
    return HZ_OK;
}

static inline int hz_bw_flush(hz_bw_t *bw)
{
    if (bw->error != HZ_OK) {
        return bw->error;
    }
    if (bw->nbits > 0) {
        if (bw->pos >= bw->cap) {
            bw->error = HZ_ERR_TRUNC;
            return bw->error;
        }
        bw->data[bw->pos++] = (uint8_t)((bw->buf << (unsigned int)(8 - bw->nbits)) & 0xFFu);
        bw->buf = 0u;
        bw->nbits = 0;
    }
    return HZ_OK;
}

static inline size_t hz_bw_bytes_written(const hz_bw_t *bw)
{
    return bw->pos + (size_t)((bw->nbits + 7) / 8);
}

/* Built-in portable base self-test (returns HZ_OK on pass) */
int hz_portable_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* HZ_PORTABLE_H */
