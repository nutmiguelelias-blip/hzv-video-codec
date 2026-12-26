/*
 * hza_codec.c - Portable C99 HZA0 Block Codec (Bit-Exact with hza_universal.c)
 *
 * Strictly C99, scalar, endian-safe, bounded sub-block memory, zero signed UB.
 * Decode path is 100% pure integer (including IEEE-754 Float32 F1 & F2).
 *
 * Part of libhz (Co-Creator & Orchestrator: Miguel Elias Flores).
 * License: Apache-2.0.
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hza.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Wire Constants
 * ============================================================================ */

#define HZA_BLK_MAGIC0 'H'
#define HZA_BLK_MAGIC1 'Z'
#define HZA_BLK_MAGIC2 'A'
#define HZA_BLK_MAGIC3 '0'
#define HZA_BLK_HDR_BYTES 16u

#define HZA_BMODE_RAW      0u
#define HZA_BMODE_INT_LPC  1u
#define HZA_BMODE_FLOAT_F1 2u
#define HZA_BMODE_FLOAT_F2 3u

#define HZA_CH_CONST       0u
#define HZA_CH_FIXED       1u
#define HZA_CH_LPC         2u

#define HZA_SUBBLOCK_FRAMES 4096u
#define HZA_MAX_LPC_ORDER   12
#define HZA_PART_SIZE       256u
#define HZA_RICE_Q_LIMIT    31u
#define HZA_RICE_PARAM_ZERO 0u
#define HZA_RICE_PARAM_RAW  63u

/* ============================================================================
 * Public Basic Helpers
 * ============================================================================ */

size_t hza_bytes_per_sample(uint8_t sample_fmt)
{
    switch (sample_fmt) {
        case HZA_FMT_PCM16:   return 2u;
        case HZA_FMT_PCM24:   return 3u;
        case HZA_FMT_PCM32:   return 4u;
        case HZA_FMT_FLOAT32: return 4u;
        default:              return 0u;
    }
}

const char *hza_fmt_name(uint8_t sample_fmt)
{
    switch (sample_fmt) {
        case HZA_FMT_PCM16:   return "pcm16";
        case HZA_FMT_PCM24:   return "pcm24";
        case HZA_FMT_PCM32:   return "pcm32";
        case HZA_FMT_FLOAT32: return "float32";
        default:              return "unknown";
    }
}

static int hza_strieq(const char *a, const char *b)
{
    if (!a || !b) {
        return 0;
    }
    while (*a && *b) {
        int ca = tolower((unsigned char)*a);
        int cb = tolower((unsigned char)*b);
        if (ca != cb) {
            return 0;
        }
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0');
}

uint8_t hza_fmt_from_name(const char *name)
{
    if (!name) {
        return 0u;
    }
    if (hza_strieq(name, "pcm16") || hza_strieq(name, "s16le") || hza_strieq(name, "16")) {
        return HZA_FMT_PCM16;
    }
    if (hza_strieq(name, "pcm24") || hza_strieq(name, "s24le") || hza_strieq(name, "24")) {
        return HZA_FMT_PCM24;
    }
    if (hza_strieq(name, "pcm32") || hza_strieq(name, "s32le") || hza_strieq(name, "32")) {
        return HZA_FMT_PCM32;
    }
    if (hza_strieq(name, "float32") || hza_strieq(name, "f32le") || hza_strieq(name, "float")) {
        return HZA_FMT_FLOAT32;
    }
    return 0u;
}

uint64_t hza_default_channel_mask(uint16_t channels)
{
    switch (channels) {
        case 1u: return 0x04ULL;
        case 2u: return 0x03ULL;
        case 3u: return 0x0BULL;
        case 4u: return 0x33ULL;
        case 5u: return 0x37ULL;
        case 6u: return 0x3FULL;
        case 8u: return 0x63FULL;
        default: {
            unsigned int bits = (channels < 63u) ? (unsigned int)channels : 63u;
            return (bits == 0u) ? 0ULL : (((uint64_t)1ULL << bits) - 1ULL);
        }
    }
}

size_t hza_max_block_compressed_size(
    uint32_t n_frames,
    uint16_t channels,
    uint8_t sample_fmt
)
{
    size_t bps = hza_bytes_per_sample(sample_fmt);
    size_t frame_bytes;
    size_t raw_bytes;
    if (bps == 0u || channels == 0u || channels > HZA_MAX_CHANNELS) {
        return 0u;
    }
    frame_bytes = (size_t)channels * bps;
    if ((size_t)n_frames > ((SIZE_MAX - HZA_BLK_HDR_BYTES - 64u) / frame_bytes)) {
        return 0u;
    }
    raw_bytes = (size_t)n_frames * frame_bytes;
    return HZA_BLK_HDR_BYTES + raw_bytes + 64u;
}

void hza_free(void *ptr)
{
    free(ptr);
}

/* ============================================================================
 * Portable Pure-C99 Bitwise & Wrapping Arithmetic Helpers (Zero UB)
 * ============================================================================ */

static inline int64_t hza_add_wrap(int64_t a, int64_t b)
{
    return (int64_t)((uint64_t)a + (uint64_t)b);
}

static inline int64_t hza_sub_wrap(int64_t a, int64_t b)
{
    return (int64_t)((uint64_t)a - (uint64_t)b);
}

static inline int64_t hza_mul_wrap(int64_t a, int64_t b)
{
    return (int64_t)((uint64_t)a * (uint64_t)b);
}

static inline uint64_t hza_uabs_i64(int64_t x)
{
    if (x < 0) {
        return (uint64_t)(-(x + 1)) + 1ULL;
    }
    return (uint64_t)x;
}

static inline int64_t hza_asr1_i64(int64_t x)
{
    uint64_t u = (uint64_t)x;
    return (int64_t)((u >> 1) | (u & (1ULL << 63)));
}

static inline uint64_t hza_zigzag_enc(int64_t r)
{
    if (r >= 0) {
        return ((uint64_t)r) << 1;
    }
    return (((uint64_t)(-(r + 1))) << 1) | 1ULL;
}

static inline int64_t hza_zigzag_dec(uint64_t u)
{
    if (u & 1ULL) {
        return (int64_t)(0ULL - (u >> 1) - 1ULL);
    }
    return (int64_t)(u >> 1);
}

static inline unsigned int hza_bitlen_u64(uint64_t v)
{
    uint32_t hi;
    if (v == 0ULL) {
        return 0u;
    }
    hi = (uint32_t)(v >> 32);
    if (hi != 0u) {
        return (unsigned int)(64 - hz_clz32(hi));
    }
    return (unsigned int)(32 - hz_clz32((uint32_t)v));
}

static inline unsigned int hza_ctz_u64(uint64_t v)
{
    unsigned int n = 0u;
    if (v == 0ULL) {
        return 64u;
    }
    if ((v & 0xFFFFFFFFULL) == 0ULL) { n += 32u; v >>= 32; }
    if ((v & 0x0000FFFFULL) == 0ULL) { n += 16u; v >>= 16; }
    if ((v & 0x000000FFULL) == 0ULL) { n += 8u;  v >>= 8;  }
    if ((v & 0x0000000FULL) == 0ULL) { n += 4u;  v >>= 4;  }
    if ((v & 0x00000003ULL) == 0ULL) { n += 2u;  v >>= 2;  }
    if ((v & 0x00000001ULL) == 0ULL) { n += 1u; }
    return n;
}

/* Order-preserving bijection between IEEE-754 uint32_t and int32_t */
static inline int32_t hza_f32_to_ordered_i32(uint32_t u)
{
    if (u & 0x80000000u) {
        return (int32_t)(~(u & 0x7FFFFFFFu));
    }
    return (int32_t)u;
}

static inline uint32_t hza_ordered_i32_to_f32(int32_t s)
{
    if (s < 0) {
        return 0x80000000u | ((~(uint32_t)s) & 0x7FFFFFFFu);
    }
    return (uint32_t)s;
}

/* Software round-half-to-even for LPC quantized coefficients in [-32768, 32767] */
static int16_t hza_rint_f64_to_i16(double x)
{
    double f;
    double frac;
    int64_t fi;
    if (!(x == x)) {
        return 0;
    }
    if (x >= 32767.0) {
        return 32767;
    }
    if (x <= -32768.0) {
        return -32768;
    }
    f = floor(x);
    frac = x - f;
    fi = (int64_t)f;
    if (frac > 0.5) {
        fi += 1;
    } else if (frac == 0.5) {
        if ((fi % 2) != 0) {
            fi += 1;
        }
    }
    if (fi > 32767) {
        fi = 32767;
    }
    if (fi < -32768) {
        fi = -32768;
    }
    return (int16_t)fi;
}

/* ============================================================================
 * Bounds-Checked MSB-First Bitstream Writer / Reader (up to 63 bits)
 * ============================================================================ */

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t pos;
    uint64_t acc;
    int bits;
    int overflow;
} HzaBitWriter;

static inline void bw_init(HzaBitWriter *bw, uint8_t *buf, size_t cap)
{
    bw->buf = buf;
    bw->cap = cap;
    bw->pos = 0u;
    bw->acc = 0u;
    bw->bits = 0;
    bw->overflow = 0;
}

static inline void bw_flush_bytes(HzaBitWriter *bw)
{
    while (bw->bits >= 8) {
        bw->bits -= 8;
        if (bw->pos < bw->cap) {
            bw->buf[bw->pos++] = (uint8_t)((bw->acc >> (unsigned int)bw->bits) & 0xFFu);
        } else {
            bw->overflow = 1;
        }
    }
    if (bw->bits == 0) {
        bw->acc = 0u;
    } else {
        bw->acc &= ((1ULL << (unsigned int)bw->bits) - 1ULL);
    }
}

static inline void bw_put(HzaBitWriter *bw, uint64_t val, int nbits)
{
    uint64_t mask;
    if (nbits <= 0 || bw->overflow) {
        return;
    }
    if (nbits > 32) {
        int hi = nbits - 32;
        bw_put(bw, val >> 32, hi);
        bw_put(bw, val & 0xFFFFFFFFULL, 32);
        return;
    }
    mask = (nbits == 32) ? 0xFFFFFFFFULL : ((1ULL << (unsigned int)nbits) - 1ULL);
    bw->acc = (bw->acc << (unsigned int)nbits) | (val & mask);
    bw->bits += nbits;
    if (bw->bits >= 32) {
        bw_flush_bytes(bw);
    }
}

static inline void bw_put_unary_zeros_then_one(HzaBitWriter *bw, unsigned int q)
{
    if (bw->overflow) {
        return;
    }
    if (q < 32u) {
        bw_put(bw, 1ULL, (int)(q + 1u));
    } else {
        while (q >= 32u) {
            bw_put(bw, 0ULL, 32);
            q -= 32u;
        }
        bw_put(bw, 1ULL, (int)(q + 1u));
    }
}

static inline void bw_put_u32_varint(HzaBitWriter *bw, uint32_t v)
{
    do {
        uint8_t b = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v != 0u) {
            b |= 0x80u;
        }
        bw_put(bw, (uint64_t)b, 8);
    } while (v != 0u);
}

static inline size_t bw_finish(HzaBitWriter *bw)
{
    bw_flush_bytes(bw);
    if (bw->bits > 0) {
        if (bw->pos < bw->cap) {
            bw->buf[bw->pos++] = (uint8_t)((bw->acc << (unsigned int)(8 - bw->bits)) & 0xFFu);
        } else {
            bw->overflow = 1;
        }
        bw->bits = 0;
        bw->acc = 0u;
    }
    return bw->pos;
}

typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t pos;
    uint64_t acc;
    int bits;
    int err;
} HzaBitReader;

static inline void br_init(HzaBitReader *br, const uint8_t *buf, size_t len)
{
    br->buf = buf;
    br->len = len;
    br->pos = 0u;
    br->acc = 0u;
    br->bits = 0;
    br->err = 0;
}

static inline void br_refill(HzaBitReader *br)
{
    while (br->bits <= 56 && br->pos < br->len) {
        br->acc = (br->acc << 8) | (uint64_t)br->buf[br->pos++];
        br->bits += 8;
    }
}

static inline uint64_t br_get(HzaBitReader *br, int nbits)
{
    uint64_t mask;
    if (nbits <= 0 || br->err) {
        return 0u;
    }
    if (nbits > 32) {
        int hi = nbits - 32;
        uint64_t a = br_get(br, hi);
        uint64_t b = br_get(br, 32);
        return (a << 32) | b;
    }
    if (br->bits < nbits) {
        br_refill(br);
        if (br->bits < nbits) {
            br->err = 1;
            return 0u;
        }
    }
    br->bits -= nbits;
    mask = (nbits == 32) ? 0xFFFFFFFFULL : ((1ULL << (unsigned int)nbits) - 1ULL);
    return (br->acc >> (unsigned int)br->bits) & mask;
}

static inline unsigned int br_get_unary_zeros(HzaBitReader *br, unsigned int max_q)
{
    unsigned int q = 0u;
    while (!br->err) {
        if (br->bits == 0) {
            br_refill(br);
            if (br->bits == 0) {
                br->err = 1;
                return 0u;
            }
        }
        br->bits--;
        if ((br->acc >> (unsigned int)br->bits) & 1ULL) {
            return q;
        }
        q++;
        if (q > max_q) {
            br->err = 1;
            return 0u;
        }
    }
    return 0u;
}

static inline uint32_t br_get_u32_varint(HzaBitReader *br)
{
    uint32_t v = 0u;
    unsigned int shift = 0u;
    int i;
    for (i = 0; i < 5; i++) {
        uint32_t b = (uint32_t)br_get(br, 8);
        if (br->err) {
            return 0u;
        }
        v |= (b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            return v;
        }
        shift += 7u;
    }
    br->err = 1;
    return 0u;
}

/* ============================================================================
 * Channel Pairing & Adaptive Mid/Side Lifting
 * ============================================================================ */

typedef struct {
    uint16_t n_pairs;
    uint16_t pair_l[HZA_MAX_CHANNELS / 2];
    uint16_t pair_r[HZA_MAX_CHANNELS / 2];
} HzaChannelPairs;

static void build_channel_pairs(uint16_t channels, HzaChannelPairs *cp)
{
    uint16_t c;
    cp->n_pairs = 0u;
    if (channels == 6u) {
        cp->pair_l[0] = 0u; cp->pair_r[0] = 1u;
        cp->pair_l[1] = 4u; cp->pair_r[1] = 5u;
        cp->n_pairs = 2u;
    } else if (channels == 8u) {
        cp->pair_l[0] = 0u; cp->pair_r[0] = 1u;
        cp->pair_l[1] = 4u; cp->pair_r[1] = 5u;
        cp->pair_l[2] = 6u; cp->pair_r[2] = 7u;
        cp->n_pairs = 3u;
    } else {
        for (c = 0u; c + 1u < channels; c = (uint16_t)(c + 2u)) {
            cp->pair_l[cp->n_pairs] = c;
            cp->pair_r[cp->n_pairs] = (uint16_t)(c + 1u);
            cp->n_pairs++;
        }
    }
}

static uint32_t apply_adaptive_ms(int64_t **ch_bufs, uint16_t channels, uint32_t n_frames)
{
    HzaChannelPairs cp;
    uint32_t ms_mask = 0u;
    uint16_t p;

    build_channel_pairs(channels, &cp);
    if (n_frames < 2u || cp.n_pairs == 0u) {
        return 0u;
    }

    for (p = 0u; p < cp.n_pairs; p++) {
        int64_t *L = ch_bufs[cp.pair_l[p]];
        int64_t *R = ch_bufs[cp.pair_r[p]];
        uint64_t e_lr = 0u;
        uint64_t e_ms = 0u;
        int64_t prev_l = L[0];
        int64_t prev_r = R[0];
        int64_t prev_s = hza_sub_wrap(prev_l, prev_r);
        int64_t prev_m = hza_add_wrap(prev_r, hza_asr1_i64(prev_s));
        uint32_t i;

        for (i = 1u; i < n_frames; i++) {
            int64_t cl = L[i];
            int64_t cr = R[i];
            int64_t cs = hza_sub_wrap(cl, cr);
            int64_t cm = hza_add_wrap(cr, hza_asr1_i64(cs));

            e_lr += hza_uabs_i64(hza_sub_wrap(cl, prev_l))
                  + hza_uabs_i64(hza_sub_wrap(cr, prev_r));
            e_ms += hza_uabs_i64(hza_sub_wrap(cm, prev_m))
                  + hza_uabs_i64(hza_sub_wrap(cs, prev_s));

            prev_l = cl;
            prev_r = cr;
            prev_m = cm;
            prev_s = cs;
        }

        if (e_ms < e_lr) {
            ms_mask |= (1u << p);
            for (i = 0u; i < n_frames; i++) {
                int64_t cl = L[i];
                int64_t cr = R[i];
                int64_t cs = hza_sub_wrap(cl, cr);
                int64_t cm = hza_add_wrap(cr, hza_asr1_i64(cs));
                L[i] = cm;
                R[i] = cs;
            }
        }
    }
    return ms_mask;
}

static void undo_adaptive_ms(int64_t **ch_bufs, uint16_t channels, uint32_t n_frames, uint32_t ms_mask)
{
    HzaChannelPairs cp;
    uint16_t p;

    build_channel_pairs(channels, &cp);
    for (p = 0u; p < cp.n_pairs; p++) {
        int64_t *M;
        int64_t *S;
        uint32_t i;
        if ((ms_mask & (1u << p)) == 0u) {
            continue;
        }
        M = ch_bufs[cp.pair_l[p]];
        S = ch_bufs[cp.pair_r[p]];
        for (i = 0u; i < n_frames; i++) {
            int64_t cm = M[i];
            int64_t cs = S[i];
            int64_t cr = hza_sub_wrap(cm, hza_asr1_i64(cs));
            int64_t cl = hza_add_wrap(cr, cs);
            M[i] = cl;
            S[i] = cr;
        }
    }
}

/* ============================================================================
 * Partitioned Golomb-Rice Coder
 * ============================================================================ */

static uint64_t rice_partition_cost(const uint64_t *u, uint32_t cnt, unsigned int k)
{
    uint64_t bits = 6u;
    uint32_t i;
    for (i = 0u; i < cnt; i++) {
        uint64_t val = u[i];
        uint64_t q = val >> k;
        if (q < HZA_RICE_Q_LIMIT) {
            bits += q + 1u + (uint64_t)k;
        } else {
            unsigned int bw = hza_bitlen_u64(val);
            if (bw == 0u) {
                bw = 1u;
            }
            bits += (uint64_t)HZA_RICE_Q_LIMIT + 1u + 6u + (uint64_t)bw;
        }
    }
    return bits;
}

static uint64_t estimate_rice_stream_bits(const uint64_t *u, uint32_t n)
{
    uint64_t total_bits = 0u;
    uint32_t off;
    for (off = 0u; off < n; off += HZA_PART_SIZE) {
        uint32_t cnt = (n - off < HZA_PART_SIZE) ? (n - off) : HZA_PART_SIZE;
        uint64_t sum = 0u;
        uint64_t maxv = 0u;
        uint32_t i;
        unsigned int raw_bw;
        uint64_t best_bits;
        uint64_t mean;
        unsigned int k_est, k_lo, k_hi, k;

        for (i = 0u; i < cnt; i++) {
            uint64_t v = u[off + i];
            sum += v;
            if (v > maxv) {
                maxv = v;
            }
        }
        if (maxv == 0u) {
            total_bits += 6u;
            continue;
        }
        raw_bw = hza_bitlen_u64(maxv);
        best_bits = 6u + 6u + (uint64_t)cnt * (uint64_t)raw_bw;
        mean = sum / (uint64_t)cnt;
        k_est = (mean > 0u) ? (hza_bitlen_u64(mean) - 1u) : 0u;
        if (k_est > 30u) {
            k_est = 30u;
        }
        k_lo = (k_est > 0u) ? (k_est - 1u) : 0u;
        k_hi = (k_est < 30u) ? (k_est + 1u) : 30u;
        for (k = k_lo; k <= k_hi; k++) {
            uint64_t c = rice_partition_cost(u + off, cnt, k);
            if (c < best_bits) {
                best_bits = c;
            }
        }
        total_bits += best_bits;
    }
    return total_bits;
}

static void encode_rice_stream(HzaBitWriter *bw, const uint64_t *u, uint32_t n)
{
    uint32_t off;
    for (off = 0u; off < n; off += HZA_PART_SIZE) {
        uint32_t cnt;
        uint64_t sum = 0u;
        uint64_t maxv = 0u;
        uint32_t i;
        unsigned int raw_bw;
        uint64_t best_bits;
        unsigned int best_param;
        uint64_t mean;
        unsigned int k_est, k_lo, k_hi, k;

        if (bw->overflow) {
            return;
        }
        cnt = (n - off < HZA_PART_SIZE) ? (n - off) : HZA_PART_SIZE;
        for (i = 0u; i < cnt; i++) {
            uint64_t v = u[off + i];
            sum += v;
            if (v > maxv) {
                maxv = v;
            }
        }
        if (maxv == 0u) {
            bw_put(bw, HZA_RICE_PARAM_ZERO, 6);
            continue;
        }

        raw_bw = hza_bitlen_u64(maxv);
        if (raw_bw > 63u) {
            raw_bw = 63u;
        }
        best_bits = 6u + 6u + (uint64_t)cnt * (uint64_t)raw_bw;
        best_param = HZA_RICE_PARAM_RAW;

        mean = sum / (uint64_t)cnt;
        k_est = (mean > 0u) ? (hza_bitlen_u64(mean) - 1u) : 0u;
        if (k_est > 30u) {
            k_est = 30u;
        }
        k_lo = (k_est > 0u) ? (k_est - 1u) : 0u;
        k_hi = (k_est < 30u) ? (k_est + 1u) : 30u;
        for (k = k_lo; k <= k_hi; k++) {
            uint64_t c = rice_partition_cost(u + off, cnt, k);
            if (c < best_bits) {
                best_bits = c;
                best_param = k + 1u;
            }
        }

        bw_put(bw, (uint64_t)best_param, 6);
        if (best_param == HZA_RICE_PARAM_RAW) {
            bw_put(bw, (uint64_t)raw_bw, 6);
            for (i = 0u; i < cnt; i++) {
                bw_put(bw, u[off + i], (int)raw_bw);
            }
        } else {
            unsigned int rk = best_param - 1u;
            uint64_t k_mask = (rk == 0u) ? 0u : ((1ULL << rk) - 1ULL);
            for (i = 0u; i < cnt; i++) {
                uint64_t val = u[off + i];
                uint64_t q = val >> rk;
                if (q < HZA_RICE_Q_LIMIT) {
                    bw_put_unary_zeros_then_one(bw, (unsigned int)q);
                    if (rk > 0u) {
                        bw_put(bw, val & k_mask, (int)rk);
                    }
                } else {
                    unsigned int bw_esc = hza_bitlen_u64(val);
                    if (bw_esc == 0u) {
                        bw_esc = 1u;
                    }
                    bw_put_unary_zeros_then_one(bw, HZA_RICE_Q_LIMIT);
                    bw_put(bw, (uint64_t)bw_esc, 6);
                    bw_put(bw, val, (int)bw_esc);
                }
            }
        }
    }
}

static int decode_rice_stream(HzaBitReader *br, uint64_t *u, uint32_t n)
{
    uint32_t off;
    for (off = 0u; off < n; off += HZA_PART_SIZE) {
        uint32_t cnt = (n - off < HZA_PART_SIZE) ? (n - off) : HZA_PART_SIZE;
        unsigned int param = (unsigned int)br_get(br, 6);
        if (br->err) {
            return HZ_ERR_FORMAT;
        }
        if (param == HZA_RICE_PARAM_ZERO) {
            memset(u + off, 0, (size_t)cnt * sizeof(uint64_t));
        } else if (param == HZA_RICE_PARAM_RAW) {
            unsigned int raw_bw = (unsigned int)br_get(br, 6);
            uint32_t i;
            if (br->err || raw_bw == 0u || raw_bw > 63u) {
                return HZ_ERR_FORMAT;
            }
            for (i = 0u; i < cnt; i++) {
                u[off + i] = br_get(br, (int)raw_bw);
                if (br->err) {
                    return HZ_ERR_FORMAT;
                }
            }
        } else if (param >= 1u && param <= 31u) {
            unsigned int k = param - 1u;
            uint32_t i;
            for (i = 0u; i < cnt; i++) {
                unsigned int q = br_get_unary_zeros(br, HZA_RICE_Q_LIMIT);
                if (br->err) {
                    return HZ_ERR_FORMAT;
                }
                if (q < HZA_RICE_Q_LIMIT) {
                    uint64_t rem = (k > 0u) ? br_get(br, (int)k) : 0u;
                    if (br->err) {
                        return HZ_ERR_FORMAT;
                    }
                    u[off + i] = ((uint64_t)q << k) | rem;
                } else {
                    unsigned int bw_esc = (unsigned int)br_get(br, 6);
                    if (br->err || bw_esc == 0u || bw_esc > 63u) {
                        return HZ_ERR_FORMAT;
                    }
                    u[off + i] = br_get(br, (int)bw_esc);
                    if (br->err) {
                        return HZ_ERR_FORMAT;
                    }
                }
            }
        } else {
            return HZ_ERR_FORMAT;
        }
    }
    return HZ_OK;
}

/* ============================================================================
 * Fixed & Levinson-Durbin LPC-12 Channel Encoder / Decoder
 * ============================================================================ */

static int screen_best_fixed_order(const int64_t *x, uint32_t n)
{
    uint64_t e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u, e4 = 0u;
    int64_t p1 = 0, p2 = 0, p3 = 0;
    uint32_t i;
    uint64_t best;
    int best_ord;

    if (n <= 4u) {
        return 0;
    }
    for (i = 0u; i < n; i++) {
        int64_t d0 = x[i];
        int64_t d1 = (i >= 1u) ? hza_sub_wrap(d0, x[i - 1u]) : 0;
        int64_t d2 = (i >= 2u) ? hza_sub_wrap(d1, p1) : 0;
        int64_t d3 = (i >= 3u) ? hza_sub_wrap(d2, p2) : 0;
        int64_t d4 = (i >= 4u) ? hza_sub_wrap(d3, p3) : 0;
        if (i >= 4u) {
            e0 += hza_uabs_i64(d0);
            e1 += hza_uabs_i64(d1);
            e2 += hza_uabs_i64(d2);
            e3 += hza_uabs_i64(d3);
            e4 += hza_uabs_i64(d4);
        }
        p3 = d3;
        p2 = d2;
        p1 = d1;
    }
    best = e0;
    best_ord = 0;
    if (e1 < best) { best = e1; best_ord = 1; }
    if (e2 < best) { best = e2; best_ord = 2; }
    if (e3 < best) { best = e3; best_ord = 3; }
    if (e4 < best) { best_ord = 4; }
    return best_ord;
}

static void compute_fixed_residuals(const int64_t *x, uint32_t n, int order, uint64_t *u_out)
{
    uint32_t i;
    if (order == 0) {
        for (i = 0u; i < n; i++) {
            u_out[i] = hza_zigzag_enc(x[i]);
        }
    } else if (order == 1) {
        for (i = 1u; i < n; i++) {
            u_out[i - 1u] = hza_zigzag_enc(hza_sub_wrap(x[i], x[i - 1u]));
        }
    } else if (order == 2) {
        for (i = 2u; i < n; i++) {
            int64_t pred = hza_sub_wrap(hza_mul_wrap(2, x[i - 1u]), x[i - 2u]);
            u_out[i - 2u] = hza_zigzag_enc(hza_sub_wrap(x[i], pred));
        }
    } else if (order == 3) {
        for (i = 3u; i < n; i++) {
            int64_t pred = hza_add_wrap(
                hza_sub_wrap(hza_mul_wrap(3, x[i - 1u]), hza_mul_wrap(3, x[i - 2u])),
                x[i - 3u]
            );
            u_out[i - 3u] = hza_zigzag_enc(hza_sub_wrap(x[i], pred));
        }
    } else {
        for (i = 4u; i < n; i++) {
            int64_t pred = hza_sub_wrap(
                hza_add_wrap(
                    hza_sub_wrap(hza_mul_wrap(4, x[i - 1u]), hza_mul_wrap(6, x[i - 2u])),
                    hza_mul_wrap(4, x[i - 3u])
                ),
                x[i - 4u]
            );
            u_out[i - 4u] = hza_zigzag_enc(hza_sub_wrap(x[i], pred));
        }
    }
}

static int compute_lpc_coeffs(
    const int64_t *x,
    uint32_t n,
    int max_order,
    double *wx_buf,
    int *out_order,
    int *out_shift,
    int16_t out_q[HZA_MAX_LPC_ORDER]
)
{
    double R[HZA_MAX_LPC_ORDER + 1];
    double a[HZA_MAX_LPC_ORDER + 1];
    double a_prev[HZA_MAX_LPC_ORDER + 1];
    double best_a[HZA_MAX_LPC_ORDER + 1];
    uint32_t edge;
    const double pi = 3.14159265358979323846;
    uint32_t i;
    int k, p, j;
    double err;
    int best_p = 0;
    double best_score = 1e300;
    double max_abs = 0.0;
    int shift;
    double scale;

    if (n <= (uint32_t)(max_order + 8) || max_order < 1) {
        return 0;
    }

    for (k = 0; k <= max_order; k++) {
        R[k] = 0.0;
    }

    edge = n / 8u;
    for (i = 0u; i < n; i++) {
        double w = 1.0;
        if (edge > 0u) {
            if (i < edge) {
                w = 0.5 * (1.0 - cos(pi * (double)i / (double)edge));
            } else if (i >= n - edge) {
                w = 0.5 * (1.0 - cos(pi * (double)(n - 1u - i) / (double)edge));
            }
        }
        wx_buf[i] = w * (double)x[i];
    }

    for (k = 0; k <= max_order; k++) {
        double acc = 0.0;
        uint32_t lim = n - (uint32_t)k;
        for (i = 0u; i < lim; i++) {
            acc += wx_buf[i] * wx_buf[i + (uint32_t)k];
        }
        R[k] = acc;
    }

    if (R[0] <= 1e-12) {
        return 0;
    }
    R[0] *= (1.0 + 1e-7);

    memset(a, 0, sizeof(a));
    memset(a_prev, 0, sizeof(a_prev));
    memset(best_a, 0, sizeof(best_a));

    err = R[0];
    for (p = 1; p <= max_order; p++) {
        double num = R[p];
        double k_ref;
        double score;
        for (j = 1; j < p; j++) {
            num -= a_prev[j] * R[p - j];
        }
        if (err <= 1e-12) {
            break;
        }
        k_ref = num / err;
        if (k_ref > 0.9999 || k_ref < -0.9999) {
            break;
        }
        a[p] = k_ref;
        for (j = 1; j < p; j++) {
            a[j] = a_prev[j] - k_ref * a_prev[p - j];
        }
        err *= (1.0 - k_ref * k_ref);
        if (err <= 1e-12) {
            err = 1e-12;
        }
        for (j = 1; j <= p; j++) {
            a_prev[j] = a[j];
        }

        score = 0.5 * (double)n * log2(err / (double)n + 1e-12) + 18.0 * (double)p;
        if (score < best_score) {
            best_score = score;
            best_p = p;
            for (j = 1; j <= p; j++) {
                best_a[j] = a[j];
            }
        }
    }

    if (best_p <= 0) {
        return 0;
    }

    for (j = 1; j <= best_p; j++) {
        double v = fabs(best_a[j]);
        if (v > max_abs) {
            max_abs = v;
        }
    }
    shift = 11;
    while (shift > 7 && max_abs * (double)(1 << shift) > 30000.0) {
        shift--;
    }

    scale = (double)(1 << shift);
    for (j = 0; j < best_p; j++) {
        out_q[j] = hza_rint_f64_to_i16(best_a[j + 1] * scale);
    }

    *out_order = best_p;
    *out_shift = shift;
    return 1;
}

static void compute_lpc_residuals(
    const int64_t *x,
    uint32_t n,
    int order,
    int shift,
    const int16_t *q,
    uint64_t *u_out
)
{
    uint32_t i;
    for (i = (uint32_t)order; i < n; i++) {
        int64_t sum = 0;
        int k;
        int64_t pred;
        for (k = 0; k < order; k++) {
            sum = hza_add_wrap(sum, hza_mul_wrap((int64_t)q[k], x[i - 1u - (uint32_t)k]));
        }
        pred = hz_asr64(sum, (unsigned int)shift);
        u_out[i - (uint32_t)order] = hza_zigzag_enc(hza_sub_wrap(x[i], pred));
    }
}

static void write_warmup(HzaBitWriter *bw, const int64_t *x, int order)
{
    uint64_t max_u = 0u;
    uint64_t wu[HZA_MAX_LPC_ORDER];
    unsigned int w_bits;
    int i;
    if (order <= 0) {
        return;
    }
    for (i = 0; i < order; i++) {
        wu[i] = hza_zigzag_enc(x[i]);
        if (wu[i] > max_u) {
            max_u = wu[i];
        }
    }
    w_bits = hza_bitlen_u64(max_u);
    if (w_bits > 63u) {
        w_bits = 63u;
    }
    bw_put(bw, (uint64_t)w_bits, 6);
    if (w_bits > 0u) {
        for (i = 0; i < order; i++) {
            bw_put(bw, wu[i], (int)w_bits);
        }
    }
}

static int read_warmup(HzaBitReader *br, int64_t *x, int order)
{
    unsigned int w_bits;
    int i;
    if (order <= 0) {
        return HZ_OK;
    }
    w_bits = (unsigned int)br_get(br, 6);
    if (br->err || w_bits > 63u) {
        return HZ_ERR_FORMAT;
    }
    for (i = 0; i < order; i++) {
        uint64_t u = (w_bits > 0u) ? br_get(br, (int)w_bits) : 0u;
        if (br->err) {
            return HZ_ERR_FORMAT;
        }
        x[i] = hza_zigzag_dec(u);
    }
    return HZ_OK;
}

static int encode_channel_int64(
    HzaBitWriter *bw,
    int64_t *x,
    uint32_t n,
    double *wx_buf,
    uint64_t *scratch_u,
    uint64_t *best_u
)
{
    int is_const = 1;
    int64_t c0;
    uint32_t i;
    uint64_t or_all = 0u;
    unsigned int wasted;
    int best_mode;
    int best_order;
    int best_shift = 11;
    int16_t best_q[HZA_MAX_LPC_ORDER];
    uint64_t best_cost;
    int k;

    if (n == 0u) {
        return HZ_OK;
    }

    c0 = x[0];
    for (i = 1u; i < n; i++) {
        if (x[i] != c0) {
            is_const = 0;
            break;
        }
    }
    if (is_const) {
        uint64_t u0 = hza_zigzag_enc(c0);
        unsigned int wb = hza_bitlen_u64(u0);
        bw_put(bw, HZA_CH_CONST, 2);
        bw_put(bw, (uint64_t)wb, 6);
        if (wb > 0u) {
            bw_put(bw, u0, (int)wb);
        }
        return bw->overflow ? HZ_ERR_TRUNC : HZ_OK;
    }

    for (i = 0u; i < n; i++) {
        or_all |= (uint64_t)x[i];
    }
    wasted = (or_all != 0u) ? hza_ctz_u64(or_all) : 0u;
    if (wasted > 31u) {
        wasted = 31u;
    }
    if (wasted > 0u) {
        for (i = 0u; i < n; i++) {
            x[i] = hz_asr64(x[i], wasted);
        }
    }

    best_mode = HZA_CH_FIXED;
    best_order = screen_best_fixed_order(x, n);
    memset(best_q, 0, sizeof(best_q));

    compute_fixed_residuals(x, n, best_order, best_u);
    best_cost = estimate_rice_stream_bits(best_u, n - (uint32_t)best_order)
              + (uint64_t)best_order * 24u;

    if (n > (uint32_t)(HZA_MAX_LPC_ORDER + 16)) {
        int lpc_ord = 0;
        int lpc_shift = 11;
        int16_t lpc_q[HZA_MAX_LPC_ORDER];
        if (compute_lpc_coeffs(x, n, HZA_MAX_LPC_ORDER, wx_buf, &lpc_ord, &lpc_shift, lpc_q)) {
            uint64_t c;
            compute_lpc_residuals(x, n, lpc_ord, lpc_shift, lpc_q, scratch_u);
            c = estimate_rice_stream_bits(scratch_u, n - (uint32_t)lpc_ord)
              + (uint64_t)lpc_ord * (16u + 24u) + 8u;
            if (c < best_cost) {
                best_cost = c;
                best_mode = HZA_CH_LPC;
                best_order = lpc_ord;
                best_shift = lpc_shift;
                memcpy(best_q, lpc_q, sizeof(best_q));
                memcpy(best_u, scratch_u, (size_t)(n - (uint32_t)lpc_ord) * sizeof(uint64_t));
            }
        }
    }

    bw_put(bw, (uint64_t)best_mode, 2);
    bw_put(bw, (uint64_t)wasted, 5);
    if (best_mode == HZA_CH_FIXED) {
        bw_put(bw, (uint64_t)best_order, 3);
        write_warmup(bw, x, best_order);
        encode_rice_stream(bw, best_u, n - (uint32_t)best_order);
    } else {
        bw_put(bw, (uint64_t)(best_order - 1), 4);
        bw_put(bw, (uint64_t)best_shift, 4);
        for (k = 0; k < best_order; k++) {
            bw_put(bw, (uint64_t)(uint16_t)best_q[k], 16);
        }
        write_warmup(bw, x, best_order);
        encode_rice_stream(bw, best_u, n - (uint32_t)best_order);
    }

    return bw->overflow ? HZ_ERR_TRUNC : HZ_OK;
}

static int decode_channel_int64(
    HzaBitReader *br,
    int64_t *x,
    uint32_t n,
    uint64_t *scratch_u
)
{
    unsigned int ch_mode;
    unsigned int wasted;
    uint32_t i;

    if (n == 0u) {
        return HZ_OK;
    }
    ch_mode = (unsigned int)br_get(br, 2);
    if (br->err) {
        return HZ_ERR_FORMAT;
    }

    if (ch_mode == HZA_CH_CONST) {
        unsigned int wb = (unsigned int)br_get(br, 6);
        uint64_t u0;
        int64_t c0;
        if (br->err || wb > 63u) {
            return HZ_ERR_FORMAT;
        }
        u0 = (wb > 0u) ? br_get(br, (int)wb) : 0u;
        if (br->err) {
            return HZ_ERR_FORMAT;
        }
        c0 = hza_zigzag_dec(u0);
        for (i = 0u; i < n; i++) {
            x[i] = c0;
        }
        return HZ_OK;
    }

    wasted = (unsigned int)br_get(br, 5);
    if (br->err) {
        return HZ_ERR_FORMAT;
    }

    if (ch_mode == HZA_CH_FIXED) {
        int order = (int)br_get(br, 3);
        int rc;
        uint32_t rem;
        if (br->err || order > 4 || (uint32_t)order > n) {
            return HZ_ERR_FORMAT;
        }
        rc = read_warmup(br, x, order);
        if (rc != HZ_OK) {
            return rc;
        }
        rem = n - (uint32_t)order;
        rc = decode_rice_stream(br, scratch_u, rem);
        if (rc != HZ_OK) {
            return rc;
        }
        if (order == 0) {
            for (i = 0u; i < n; i++) {
                x[i] = hza_zigzag_dec(scratch_u[i]);
            }
        } else if (order == 1) {
            for (i = 1u; i < n; i++) {
                x[i] = hza_add_wrap(hza_zigzag_dec(scratch_u[i - 1u]), x[i - 1u]);
            }
        } else if (order == 2) {
            for (i = 2u; i < n; i++) {
                int64_t pred = hza_sub_wrap(hza_mul_wrap(2, x[i - 1u]), x[i - 2u]);
                x[i] = hza_add_wrap(hza_zigzag_dec(scratch_u[i - 2u]), pred);
            }
        } else if (order == 3) {
            for (i = 3u; i < n; i++) {
                int64_t pred = hza_add_wrap(
                    hza_sub_wrap(hza_mul_wrap(3, x[i - 1u]), hza_mul_wrap(3, x[i - 2u])),
                    x[i - 3u]
                );
                x[i] = hza_add_wrap(hza_zigzag_dec(scratch_u[i - 3u]), pred);
            }
        } else {
            for (i = 4u; i < n; i++) {
                int64_t pred = hza_sub_wrap(
                    hza_add_wrap(
                        hza_sub_wrap(hza_mul_wrap(4, x[i - 1u]), hza_mul_wrap(6, x[i - 2u])),
                        hza_mul_wrap(4, x[i - 3u])
                    ),
                    x[i - 4u]
                );
                x[i] = hza_add_wrap(hza_zigzag_dec(scratch_u[i - 4u]), pred);
            }
        }
    } else if (ch_mode == HZA_CH_LPC) {
        int order = (int)br_get(br, 4) + 1;
        int shift = (int)br_get(br, 4);
        int16_t q[HZA_MAX_LPC_ORDER];
        int k;
        int rc;
        uint32_t rem;
        if (br->err || order < 1 || order > HZA_MAX_LPC_ORDER || (uint32_t)order > n) {
            return HZ_ERR_FORMAT;
        }
        for (k = 0; k < order; k++) {
            q[k] = (int16_t)(uint16_t)br_get(br, 16);
        }
        if (br->err) {
            return HZ_ERR_FORMAT;
        }
        rc = read_warmup(br, x, order);
        if (rc != HZ_OK) {
            return rc;
        }
        rem = n - (uint32_t)order;
        rc = decode_rice_stream(br, scratch_u, rem);
        if (rc != HZ_OK) {
            return rc;
        }
        for (i = (uint32_t)order; i < n; i++) {
            int64_t sum = 0;
            for (k = 0; k < order; k++) {
                sum = hza_add_wrap(sum, hza_mul_wrap((int64_t)q[k], x[i - 1u - (uint32_t)k]));
            }
            x[i] = hza_add_wrap(hza_zigzag_dec(scratch_u[i - (uint32_t)order]), hz_asr64(sum, (unsigned int)shift));
        }
    } else {
        return HZ_ERR_FORMAT;
    }

    if (wasted > 0u) {
        for (i = 0u; i < n; i++) {
            x[i] = (int64_t)((uint64_t)x[i] << wasted);
        }
    }
    return HZ_OK;
}

/* ============================================================================
 * Bounded-Memory Sub-Blocked Integer / F2 Payload Encode & Decode
 * ============================================================================ */

static void unpack_subblock_samples(
    const uint8_t *raw_sub,
    uint32_t sub_n,
    uint16_t channels,
    uint8_t sample_fmt,
    int is_float_f2,
    int64_t **sub_ptrs
)
{
    uint32_t f;
    uint16_t c;
    if (is_float_f2) {
        for (f = 0u; f < sub_n; f++) {
            const uint8_t *fp = raw_sub + (size_t)f * (size_t)channels * 4u;
            for (c = 0u; c < channels; c++) {
                uint32_t u = hz_rd_u32le(fp + (size_t)c * 4u);
                sub_ptrs[c][f] = (int64_t)hza_f32_to_ordered_i32(u);
            }
        }
    } else if (sample_fmt == HZA_FMT_PCM16) {
        for (f = 0u; f < sub_n; f++) {
            const uint8_t *fp = raw_sub + (size_t)f * (size_t)channels * 2u;
            for (c = 0u; c < channels; c++) {
                sub_ptrs[c][f] = (int64_t)hz_rd_i16le(fp + (size_t)c * 2u);
            }
        }
    } else if (sample_fmt == HZA_FMT_PCM24) {
        for (f = 0u; f < sub_n; f++) {
            const uint8_t *fp = raw_sub + (size_t)f * (size_t)channels * 3u;
            for (c = 0u; c < channels; c++) {
                sub_ptrs[c][f] = (int64_t)hz_rd_i24le(fp + (size_t)c * 3u);
            }
        }
    } else {
        for (f = 0u; f < sub_n; f++) {
            const uint8_t *fp = raw_sub + (size_t)f * (size_t)channels * 4u;
            for (c = 0u; c < channels; c++) {
                sub_ptrs[c][f] = (int64_t)hz_rd_i32le(fp + (size_t)c * 4u);
            }
        }
    }
}

static int pack_subblock_samples(
    int64_t **sub_ptrs,
    uint32_t sub_n,
    uint16_t channels,
    uint8_t sample_fmt,
    int is_float_f2,
    uint8_t *out_sub
)
{
    uint32_t f;
    uint16_t c;
    if (is_float_f2) {
        for (f = 0u; f < sub_n; f++) {
            uint8_t *fp = out_sub + (size_t)f * (size_t)channels * 4u;
            for (c = 0u; c < channels; c++) {
                int64_t v = sub_ptrs[c][f];
                if (v < (int64_t)INT32_MIN || v > (int64_t)INT32_MAX) {
                    return HZ_ERR_FORMAT;
                }
                hz_wr_u32le(fp + (size_t)c * 4u, hza_ordered_i32_to_f32((int32_t)v));
            }
        }
    } else if (sample_fmt == HZA_FMT_PCM16) {
        for (f = 0u; f < sub_n; f++) {
            uint8_t *fp = out_sub + (size_t)f * (size_t)channels * 2u;
            for (c = 0u; c < channels; c++) {
                int64_t v = sub_ptrs[c][f];
                if (v < -32768 || v > 32767) {
                    return HZ_ERR_FORMAT;
                }
                hz_wr_u16le(fp + (size_t)c * 2u, (uint16_t)(int16_t)v);
            }
        }
    } else if (sample_fmt == HZA_FMT_PCM24) {
        for (f = 0u; f < sub_n; f++) {
            uint8_t *fp = out_sub + (size_t)f * (size_t)channels * 3u;
            for (c = 0u; c < channels; c++) {
                int64_t v = sub_ptrs[c][f];
                if (v < -8388608 || v > 8388607) {
                    return HZ_ERR_FORMAT;
                }
                hz_wr_u24le(fp + (size_t)c * 3u, (uint32_t)(int32_t)v);
            }
        }
    } else {
        for (f = 0u; f < sub_n; f++) {
            uint8_t *fp = out_sub + (size_t)f * (size_t)channels * 4u;
            for (c = 0u; c < channels; c++) {
                int64_t v = sub_ptrs[c][f];
                if (v < (int64_t)INT32_MIN || v > (int64_t)INT32_MAX) {
                    return HZ_ERR_FORMAT;
                }
                hz_wr_u32le(fp + (size_t)c * 4u, (uint32_t)(int32_t)v);
            }
        }
    }
    return HZ_OK;
}

static int encode_int_subblocked_payload(
    const uint8_t *raw_bytes,
    uint16_t channels,
    uint32_t n_frames,
    uint8_t sample_fmt,
    int is_float_f2,
    uint8_t *payload_out,
    size_t payload_cap,
    size_t *payload_len,
    int64_t **sub_ptrs,
    double *wx_buf,
    uint64_t *scratch_u,
    uint64_t *best_u
)
{
    HzaBitWriter bw;
    size_t frame_bytes = (size_t)channels * hza_bytes_per_sample(sample_fmt);
    uint32_t off;

    bw_init(&bw, payload_out, payload_cap);

    for (off = 0u; off < n_frames; off += HZA_SUBBLOCK_FRAMES) {
        uint32_t sub_n = (n_frames - off < HZA_SUBBLOCK_FRAMES) ? (n_frames - off) : HZA_SUBBLOCK_FRAMES;
        const uint8_t *raw_sub = raw_bytes + (size_t)off * frame_bytes;
        uint32_t ms_mask;
        uint16_t c;

        unpack_subblock_samples(raw_sub, sub_n, channels, sample_fmt, is_float_f2, sub_ptrs);
        ms_mask = apply_adaptive_ms(sub_ptrs, channels, sub_n);
        bw_put(&bw, (uint64_t)ms_mask, 32);

        for (c = 0u; c < channels; c++) {
            int rc = encode_channel_int64(&bw, sub_ptrs[c], sub_n, wx_buf, scratch_u, best_u);
            if (rc != HZ_OK) {
                return rc;
            }
        }
    }

    *payload_len = bw_finish(&bw);
    return bw.overflow ? HZ_ERR_TRUNC : HZ_OK;
}

static int decode_int_subblocked_payload(
    const uint8_t *payload,
    size_t payload_len,
    uint16_t channels,
    uint32_t n_frames,
    uint8_t sample_fmt,
    int is_float_f2,
    int64_t **sub_ptrs,
    uint64_t *scratch_u,
    uint8_t *out_raw_bytes
)
{
    HzaBitReader br;
    size_t frame_bytes = (size_t)channels * hza_bytes_per_sample(sample_fmt);
    uint32_t off;

    br_init(&br, payload, payload_len);

    for (off = 0u; off < n_frames; off += HZA_SUBBLOCK_FRAMES) {
        uint32_t sub_n = (n_frames - off < HZA_SUBBLOCK_FRAMES) ? (n_frames - off) : HZA_SUBBLOCK_FRAMES;
        uint32_t ms_mask = (uint32_t)br_get(&br, 32);
        uint16_t c;
        int rc;

        if (br.err) {
            return HZ_ERR_FORMAT;
        }
        for (c = 0u; c < channels; c++) {
            rc = decode_channel_int64(&br, sub_ptrs[c], sub_n, scratch_u);
            if (rc != HZ_OK) {
                return rc;
            }
        }
        undo_adaptive_ms(sub_ptrs, channels, sub_n, ms_mask);
        rc = pack_subblock_samples(
            sub_ptrs, sub_n, channels, sample_fmt, is_float_f2,
            out_raw_bytes + (size_t)off * frame_bytes
        );
        if (rc != HZ_OK) {
            return rc;
        }
    }
    return HZ_OK;
}

/* ============================================================================
 * Mode F1: Float32 Sub-Blocked 24-bit Integer Grid + Exact d-bit Tails
 * ============================================================================ */

typedef struct {
    uint32_t local_idx;
    uint32_t orig_bits;
} HzaFloatExc;

static int encode_float_f1_payload(
    const uint8_t *raw_bytes,
    uint32_t n_frames,
    uint16_t channels,
    uint8_t *payload_out,
    size_t payload_cap,
    size_t *payload_len,
    int64_t **q_sub,
    double *wx_buf,
    uint64_t *scratch_u,
    uint64_t *best_u
)
{
    size_t max_sub_samples = (size_t)HZA_SUBBLOCK_FRAMES * (size_t)channels;
    uint32_t *tails = (uint32_t *)malloc(max_sub_samples * sizeof(uint32_t));
    uint8_t *tail_bits = (uint8_t *)malloc(max_sub_samples * sizeof(uint8_t));
    size_t max_exc = max_sub_samples / 4u + 64u;
    HzaFloatExc *excs = (HzaFloatExc *)malloc(max_exc * sizeof(HzaFloatExc));
    HzaBitWriter bw;
    uint32_t off;

    if (!tails || !tail_bits || !excs) {
        free(tails);
        free(tail_bits);
        free(excs);
        return HZ_ERR_NOMEM;
    }

    bw_init(&bw, payload_out, payload_cap);

    for (off = 0u; off < n_frames; off += HZA_SUBBLOCK_FRAMES) {
        uint32_t sub_n = (n_frames - off < HZA_SUBBLOCK_FRAMES) ? (n_frames - off) : HZA_SUBBLOCK_FRAMES;
        const uint8_t *sub_raw = raw_bytes + (size_t)off * (size_t)channels * 4u;
        size_t sub_samples = (size_t)sub_n * (size_t)channels;
        int max_exp = -1;
        uint8_t max_exp_u8;
        size_t i;
        size_t n_exc = 0u;
        int has_tails = 0;
        uint32_t f;
        uint16_t c;
        uint32_t ms_mask;
        uint32_t prev_idx = 0u;
        size_t e;

        for (i = 0u; i < sub_samples; i++) {
            uint32_t u = hz_rd_u32le(sub_raw + i * 4u);
            uint32_t exp = (u >> 23) & 0xFFu;
            if (exp >= 1u && exp <= 254u) {
                if ((int)exp > max_exp) {
                    max_exp = (int)exp;
                }
            }
        }
        max_exp_u8 = (max_exp < 0) ? 127u : (uint8_t)max_exp;

        for (f = 0u; f < sub_n; f++) {
            const uint8_t *fp = sub_raw + (size_t)f * (size_t)channels * 4u;
            for (c = 0u; c < channels; c++) {
                uint32_t local_idx = f * (uint32_t)channels + (uint32_t)c;
                uint32_t u = hz_rd_u32le(fp + (size_t)c * 4u);
                uint32_t exp = (u >> 23) & 0xFFu;
                uint32_t mant = u & 0x7FFFFFu;

                if (u == 0x00000000u) {
                    q_sub[c][f] = 0;
                    tails[local_idx] = 0u;
                    tail_bits[local_idx] = 0u;
                } else if (exp == 0u || exp == 0xFFu || max_exp < 0) {
                    if (n_exc >= max_exc) {
                        free(tails); free(tail_bits); free(excs);
                        return HZ_ERR_TRUNC;
                    }
                    excs[n_exc].local_idx = local_idx;
                    excs[n_exc].orig_bits = u;
                    n_exc++;
                    q_sub[c][f] = 0;
                    tails[local_idx] = 0u;
                    tail_bits[local_idx] = 0u;
                } else {
                    int d = (int)max_exp_u8 - (int)exp;
                    if (d < 0 || d > 23) {
                        if (n_exc >= max_exc) {
                            free(tails); free(tail_bits); free(excs);
                            return HZ_ERR_TRUNC;
                        }
                        excs[n_exc].local_idx = local_idx;
                        excs[n_exc].orig_bits = u;
                        n_exc++;
                        q_sub[c][f] = 0;
                        tails[local_idx] = 0u;
                        tail_bits[local_idx] = 0u;
                    } else {
                        uint32_t full_m = 0x800000u | mant;
                        uint32_t mag = full_m >> (unsigned int)d;
                        int32_t q = (u & 0x80000000u) ? -(int32_t)mag : (int32_t)mag;
                        uint32_t t = (d > 0) ? (mant & ((1u << (unsigned int)d) - 1u)) : 0u;
                        q_sub[c][f] = (int64_t)q;
                        tails[local_idx] = t;
                        tail_bits[local_idx] = (uint8_t)d;
                        if (t != 0u) {
                            has_tails = 1;
                        }
                    }
                }
            }
        }

        ms_mask = apply_adaptive_ms(q_sub, channels, sub_n);

        bw_put(&bw, (uint64_t)max_exp_u8, 8);
        bw_put(&bw, (uint64_t)has_tails, 1);
        bw_put(&bw, (uint64_t)ms_mask, 32);
        bw_put_u32_varint(&bw, (uint32_t)n_exc);

        for (e = 0u; e < n_exc; e++) {
            uint32_t delta = (e == 0u) ? excs[e].local_idx : (excs[e].local_idx - prev_idx);
            prev_idx = excs[e].local_idx;
            bw_put_u32_varint(&bw, delta);
            bw_put(&bw, (uint64_t)excs[e].orig_bits, 32);
            if (bw.overflow) {
                free(tails); free(tail_bits); free(excs);
                return HZ_ERR_TRUNC;
            }
        }

        for (c = 0u; c < channels; c++) {
            int rc = encode_channel_int64(&bw, q_sub[c], sub_n, wx_buf, scratch_u, best_u);
            if (rc != HZ_OK) {
                free(tails); free(tail_bits); free(excs);
                return rc;
            }
        }

        if (has_tails) {
            for (i = 0u; i < sub_samples; i++) {
                uint8_t d = tail_bits[i];
                if (d > 0u) {
                    bw_put(&bw, (uint64_t)tails[i], (int)d);
                    if (bw.overflow) {
                        free(tails); free(tail_bits); free(excs);
                        return HZ_ERR_TRUNC;
                    }
                }
            }
        }
    }

    free(tails);
    free(tail_bits);
    free(excs);
    *payload_len = bw_finish(&bw);
    return bw.overflow ? HZ_ERR_TRUNC : HZ_OK;
}

static int decode_float_f1_payload(
    const uint8_t *payload,
    size_t payload_len,
    uint32_t n_frames,
    uint16_t channels,
    int64_t **q_sub,
    uint64_t *scratch_u,
    uint8_t *out_raw_bytes
)
{
    HzaBitReader br;
    uint32_t off;

    br_init(&br, payload, payload_len);

    for (off = 0u; off < n_frames; off += HZA_SUBBLOCK_FRAMES) {
        uint32_t sub_n = (n_frames - off < HZA_SUBBLOCK_FRAMES) ? (n_frames - off) : HZA_SUBBLOCK_FRAMES;
        uint8_t *sub_out = out_raw_bytes + (size_t)off * (size_t)channels * 4u;
        size_t sub_samples = (size_t)sub_n * (size_t)channels;
        uint8_t max_exp_u8 = (uint8_t)br_get(&br, 8);
        unsigned int has_tails = (unsigned int)br_get(&br, 1);
        uint32_t ms_mask = (uint32_t)br_get(&br, 32);
        uint32_t n_exc = br_get_u32_varint(&br);
        HzaFloatExc *excs = NULL;
        uint32_t e;
        uint16_t c;
        uint32_t f;

        if (br.err || (size_t)n_exc > sub_samples) {
            return HZ_ERR_FORMAT;
        }

        if (n_exc > 0u) {
            uint32_t cur_idx = 0u;
            excs = (HzaFloatExc *)malloc((size_t)n_exc * sizeof(HzaFloatExc));
            if (!excs) {
                return HZ_ERR_NOMEM;
            }
            for (e = 0u; e < n_exc; e++) {
                uint32_t delta = br_get_u32_varint(&br);
                uint32_t bits = (uint32_t)br_get(&br, 32);
                if (br.err) {
                    free(excs);
                    return HZ_ERR_FORMAT;
                }
                if (e == 0u) {
                    cur_idx = delta;
                } else {
                    if (delta == 0u || (size_t)cur_idx + (size_t)delta >= sub_samples) {
                        free(excs);
                        return HZ_ERR_FORMAT;
                    }
                    cur_idx += delta;
                }
                if ((size_t)cur_idx >= sub_samples) {
                    free(excs);
                    return HZ_ERR_FORMAT;
                }
                excs[e].local_idx = cur_idx;
                excs[e].orig_bits = bits;
            }
        }

        for (c = 0u; c < channels; c++) {
            int rc = decode_channel_int64(&br, q_sub[c], sub_n, scratch_u);
            if (rc != HZ_OK) {
                free(excs);
                return rc;
            }
        }
        undo_adaptive_ms(q_sub, channels, sub_n, ms_mask);

        for (f = 0u; f < sub_n; f++) {
            uint8_t *fp = sub_out + (size_t)f * (size_t)channels * 4u;
            for (c = 0u; c < channels; c++) {
                int64_t qv = q_sub[c][f];
                uint32_t sign, mag, tail, mant, u_exact;
                unsigned int msb, d;
                int exp;

                if (qv == 0) {
                    hz_wr_u32le(fp + (size_t)c * 4u, 0x00000000u);
                    continue;
                }
                if (qv > 16777215 || qv < -16777215) {
                    free(excs);
                    return HZ_ERR_FORMAT;
                }
                sign = (qv < 0) ? 0x80000000u : 0u;
                mag = (qv < 0) ? (uint32_t)(-qv) : (uint32_t)qv;
                msb = hza_bitlen_u64((uint64_t)mag) - 1u;
                d = 23u - msb;
                exp = (int)max_exp_u8 - (int)d;
                if (exp < 1 || exp > 254) {
                    free(excs);
                    return HZ_ERR_FORMAT;
                }
                tail = 0u;
                if (has_tails && d > 0u) {
                    tail = (uint32_t)br_get(&br, (int)d);
                    if (br.err) {
                        free(excs);
                        return HZ_ERR_FORMAT;
                    }
                }
                mant = ((mag << d) & 0x7FFFFFu) | tail;
                u_exact = sign | ((uint32_t)exp << 23) | mant;
                hz_wr_u32le(fp + (size_t)c * 4u, u_exact);
            }
        }

        for (e = 0u; e < n_exc; e++) {
            hz_wr_u32le(sub_out + (size_t)excs[e].local_idx * 4u, excs[e].orig_bits);
        }
        free(excs);
    }

    return HZ_OK;
}

/* ============================================================================
 * Public Block Encode / Decode Functions
 * ============================================================================ */

static void write_block_header(
    uint8_t *out,
    uint8_t sample_fmt,
    uint8_t block_mode,
    uint16_t channels,
    uint32_t n_frames,
    uint32_t sample_rate
)
{
    out[0] = (uint8_t)HZA_BLK_MAGIC0;
    out[1] = (uint8_t)HZA_BLK_MAGIC1;
    out[2] = (uint8_t)HZA_BLK_MAGIC2;
    out[3] = (uint8_t)HZA_BLK_MAGIC3;
    out[4] = sample_fmt;
    out[5] = block_mode;
    hz_wr_u16le(out + 6, channels);
    hz_wr_u32le(out + 8, n_frames);
    hz_wr_u32le(out + 12, sample_rate);
}

int hza_encode_block(
    const uint8_t *raw_bytes,
    uint32_t n_frames,
    uint16_t channels,
    uint8_t sample_fmt,
    uint32_t sample_rate,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
)
{
    size_t bps;
    size_t frame_bytes;
    size_t raw_size;
    uint32_t max_sub;
    double *wx_buf;
    uint64_t *scratch_u;
    uint64_t *best_u;
    int64_t *sub_data;
    int64_t *sub_ptrs[HZA_MAX_CHANNELS];
    uint16_t c;

    if (!out_buf || !out_len || channels == 0u || channels > HZA_MAX_CHANNELS) {
        return HZ_ERR_PARAM;
    }
    bps = hza_bytes_per_sample(sample_fmt);
    if (bps == 0u) {
        return HZ_ERR_UNSUPPORTED;
    }
    if (n_frames > 0u && !raw_bytes) {
        return HZ_ERR_PARAM;
    }
    frame_bytes = (size_t)channels * bps;
    if ((size_t)n_frames > ((SIZE_MAX - HZA_BLK_HDR_BYTES) / frame_bytes)) {
        return HZ_ERR_PARAM;
    }
    raw_size = (size_t)n_frames * frame_bytes;
    if (out_cap < HZA_BLK_HDR_BYTES + raw_size) {
        return HZ_ERR_TRUNC;
    }

    if (n_frames == 0u) {
        write_block_header(out_buf, sample_fmt, HZA_BMODE_RAW, channels, 0u, sample_rate);
        *out_len = HZA_BLK_HDR_BYTES;
        return HZ_OK;
    }

    max_sub = (n_frames < HZA_SUBBLOCK_FRAMES) ? n_frames : HZA_SUBBLOCK_FRAMES;
    wx_buf = (double *)malloc((size_t)max_sub * sizeof(double));
    scratch_u = (uint64_t *)malloc((size_t)max_sub * sizeof(uint64_t));
    best_u = (uint64_t *)malloc((size_t)max_sub * sizeof(uint64_t));
    sub_data = (int64_t *)malloc((size_t)channels * (size_t)max_sub * sizeof(int64_t));
    if (!wx_buf || !scratch_u || !best_u || !sub_data) {
        free(wx_buf);
        free(scratch_u);
        free(best_u);
        free(sub_data);
        return HZ_ERR_NOMEM;
    }
    for (c = 0u; c < channels; c++) {
        sub_ptrs[c] = sub_data + (size_t)c * (size_t)max_sub;
    }

    if (sample_fmt != HZA_FMT_FLOAT32) {
        size_t comp_len = 0u;
        int rc = encode_int_subblocked_payload(
            raw_bytes, channels, n_frames, sample_fmt, 0,
            out_buf + HZA_BLK_HDR_BYTES, raw_size, &comp_len,
            sub_ptrs, wx_buf, scratch_u, best_u
        );

        free(sub_data);
        free(wx_buf);
        free(scratch_u);
        free(best_u);

        if (rc == HZ_OK && comp_len < raw_size) {
            write_block_header(out_buf, sample_fmt, HZA_BMODE_INT_LPC, channels, n_frames, sample_rate);
            *out_len = HZA_BLK_HDR_BYTES + comp_len;
        } else {
            write_block_header(out_buf, sample_fmt, HZA_BMODE_RAW, channels, n_frames, sample_rate);
            memcpy(out_buf + HZA_BLK_HDR_BYTES, raw_bytes, raw_size);
            *out_len = HZA_BLK_HDR_BYTES + raw_size;
        }
        return HZ_OK;
    }

    /* HZA_FMT_FLOAT32: Compete Mode F1 vs Mode F2 vs RAW */
    {
        uint8_t *f1_buf = (uint8_t *)malloc(raw_size);
        uint8_t *f2_buf = NULL;
        size_t f1_len = raw_size;
        int f1_rc;
        uint8_t win_mode = HZA_BMODE_RAW;
        size_t win_len = raw_size;
        const uint8_t *win_src = raw_bytes;

        if (!f1_buf) {
            free(sub_data);
            free(wx_buf);
            free(scratch_u);
            free(best_u);
            return HZ_ERR_NOMEM;
        }

        f1_rc = encode_float_f1_payload(
            raw_bytes, n_frames, channels,
            f1_buf, raw_size, &f1_len,
            sub_ptrs, wx_buf, scratch_u, best_u
        );

        if (f1_rc == HZ_OK && f1_len < win_len) {
            win_mode = HZA_BMODE_FLOAT_F1;
            win_len = f1_len;
            win_src = f1_buf;
        }

        if (f1_rc != HZ_OK || f1_len > (raw_size * 65u) / 100u) {
            f2_buf = (uint8_t *)malloc(raw_size);
            if (f2_buf) {
                size_t f2_len = raw_size;
                int f2_rc = encode_int_subblocked_payload(
                    raw_bytes, channels, n_frames, HZA_FMT_FLOAT32, 1,
                    f2_buf, raw_size, &f2_len,
                    sub_ptrs, wx_buf, scratch_u, best_u
                );
                if (f2_rc == HZ_OK && f2_len < win_len) {
                    win_mode = HZA_BMODE_FLOAT_F2;
                    win_len = f2_len;
                    win_src = f2_buf;
                }
            }
        }

        write_block_header(out_buf, sample_fmt, win_mode, channels, n_frames, sample_rate);
        memcpy(out_buf + HZA_BLK_HDR_BYTES, win_src, win_len);
        *out_len = HZA_BLK_HDR_BYTES + win_len;

        free(f1_buf);
        free(f2_buf);
        free(sub_data);
        free(wx_buf);
        free(scratch_u);
        free(best_u);
        return HZ_OK;
    }
}

int hza_decode_block(
    const uint8_t *in_buf,
    size_t in_len,
    uint32_t *out_frames,
    uint16_t *out_channels,
    uint8_t *out_sample_fmt,
    uint8_t *out_raw_bytes,
    size_t out_raw_cap,
    size_t *out_raw_len
)
{
    uint8_t sample_fmt;
    uint8_t block_mode;
    uint16_t channels;
    uint32_t n_frames;
    size_t bps;
    size_t raw_size;
    const uint8_t *payload;
    size_t payload_len;
    uint32_t max_sub;
    uint64_t *scratch_u;
    int64_t *sub_data;
    int64_t *sub_ptrs[HZA_MAX_CHANNELS];
    uint16_t c;
    int rc;

    if (!in_buf || !out_frames || !out_channels || !out_sample_fmt || !out_raw_len) {
        return HZ_ERR_PARAM;
    }
    if (in_len < HZA_BLK_HDR_BYTES) {
        return HZ_ERR_TRUNC;
    }
    if (in_buf[0] != (uint8_t)HZA_BLK_MAGIC0 || in_buf[1] != (uint8_t)HZA_BLK_MAGIC1 ||
        in_buf[2] != (uint8_t)HZA_BLK_MAGIC2 || in_buf[3] != (uint8_t)HZA_BLK_MAGIC3) {
        return HZ_ERR_FORMAT;
    }

    sample_fmt = in_buf[4];
    block_mode = in_buf[5];
    channels = hz_rd_u16le(in_buf + 6);
    n_frames = hz_rd_u32le(in_buf + 8);

    bps = hza_bytes_per_sample(sample_fmt);
    if (bps == 0u || channels == 0u || channels > HZA_MAX_CHANNELS) {
        return HZ_ERR_FORMAT;
    }
    if (n_frames > 0u && (size_t)n_frames > (SIZE_MAX / ((size_t)channels * bps))) {
        return HZ_ERR_FORMAT;
    }
    raw_size = (size_t)n_frames * (size_t)channels * bps;

    *out_frames = n_frames;
    *out_channels = channels;
    *out_sample_fmt = sample_fmt;
    *out_raw_len = raw_size;

    if (n_frames == 0u) {
        return HZ_OK;
    }
    if (!out_raw_bytes || out_raw_cap < raw_size) {
        return HZ_ERR_TRUNC;
    }

    payload = in_buf + HZA_BLK_HDR_BYTES;
    payload_len = in_len - HZA_BLK_HDR_BYTES;

    if (block_mode == HZA_BMODE_RAW) {
        if (payload_len != raw_size) {
            return HZ_ERR_FORMAT;
        }
        memcpy(out_raw_bytes, payload, raw_size);
        return HZ_OK;
    }

    max_sub = (n_frames < HZA_SUBBLOCK_FRAMES) ? n_frames : HZA_SUBBLOCK_FRAMES;
    scratch_u = (uint64_t *)malloc((size_t)max_sub * sizeof(uint64_t));
    sub_data = (int64_t *)malloc((size_t)channels * (size_t)max_sub * sizeof(int64_t));
    if (!scratch_u || !sub_data) {
        free(scratch_u);
        free(sub_data);
        return HZ_ERR_NOMEM;
    }
    for (c = 0u; c < channels; c++) {
        sub_ptrs[c] = sub_data + (size_t)c * (size_t)max_sub;
    }

    if (block_mode == HZA_BMODE_FLOAT_F1) {
        if (sample_fmt != HZA_FMT_FLOAT32) {
            rc = HZ_ERR_FORMAT;
        } else {
            rc = decode_float_f1_payload(
                payload, payload_len, n_frames, channels,
                sub_ptrs, scratch_u, out_raw_bytes
            );
        }
    } else if (block_mode == HZA_BMODE_INT_LPC) {
        if (sample_fmt == HZA_FMT_FLOAT32) {
            rc = HZ_ERR_FORMAT;
        } else {
            rc = decode_int_subblocked_payload(
                payload, payload_len, channels, n_frames, sample_fmt, 0,
                sub_ptrs, scratch_u, out_raw_bytes
            );
        }
    } else if (block_mode == HZA_BMODE_FLOAT_F2) {
        if (sample_fmt != HZA_FMT_FLOAT32) {
            rc = HZ_ERR_FORMAT;
        } else {
            rc = decode_int_subblocked_payload(
                payload, payload_len, channels, n_frames, HZA_FMT_FLOAT32, 1,
                sub_ptrs, scratch_u, out_raw_bytes
            );
        }
    } else {
        rc = HZ_ERR_FORMAT;
    }

    free(sub_data);
    free(scratch_u);
    return rc;
}
