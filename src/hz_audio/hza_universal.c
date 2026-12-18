/*
 * hza_universal.c - HZA2 Universal Lossless Audio Codec (Pure C11, CPU-only)
 *
 * Zero OS-specific headers (<windows.h> / <pthread.h> not required).
 * Compiles cleanly with -std=c11 -O3 -Wall -Wextra -Werror -ffp-contract=off
 * on Windows (clang/mingw), Linux (clang/gcc), and macOS (clang).
 */
#pragma STDC FP_CONTRACT OFF

#include "hza_universal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Constants & Wire Format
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
 * Static Thread-Safe IEEE 802.3 CRC-32 Table
 * ============================================================================ */

static const uint32_t k_crc32_tab[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu,
    0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
    0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u,
    0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
    0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu,
    0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu,
    0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
    0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u,
    0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
    0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u,
    0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u,
    0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u,
    0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
    0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au,
    0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u,
    0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
    0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu,
    0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
    0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu,
    0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u,
    0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
    0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u,
    0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u,
    0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u,
    0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
    0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au,
    0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
    0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u,
    0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu,
    0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
    0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu,
    0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
    0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u,
    0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u,
    0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
    0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u,
    0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
    0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u,
    0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au,
    0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
    0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u,
    0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
    0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu,
    0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu,
    0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u,
    0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
    0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u,
    0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u,
    0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
    0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u,
    0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du
};

HZA_EXPORT uint32_t hza_crc32_c11(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    if (!data && len > 0u) {
        return 0u;
    }
    for (size_t i = 0; i < len; i++) {
        crc = (crc >> 8) ^ k_crc32_tab[(crc ^ (uint32_t)data[i]) & 0xFFu];
    }
    return crc ^ 0xFFFFFFFFu;
}

HZA_EXPORT size_t hza_bytes_per_sample(uint8_t sample_fmt)
{
    switch (sample_fmt) {
        case HZA_FMT_PCM16:   return 2u;
        case HZA_FMT_PCM24:   return 3u;
        case HZA_FMT_PCM32:   return 4u;
        case HZA_FMT_FLOAT32: return 4u;
        default:              return 0u;
    }
}

HZA_EXPORT size_t hza_max_block_compressed_size(
    uint32_t n_frames,
    uint16_t channels,
    uint8_t sample_fmt
)
{
    size_t bps = hza_bytes_per_sample(sample_fmt);
    if (bps == 0u || channels == 0u || channels > HZA_MAX_CHANNELS) {
        return 0u;
    }
    size_t raw_bytes = (size_t)n_frames * (size_t)channels * bps;
    return HZA_BLK_HDR_BYTES + raw_bytes + 64u;
}

/* ============================================================================
 * Portable Little-Endian & Bitwise Helpers
 * ============================================================================ */

static inline uint16_t rd_le16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_le32(const uint8_t *p)
{
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline void wr_le16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void wr_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline int64_t asr_i64(int64_t x, int shift)
{
    if (shift <= 0) {
        return x;
    }
    uint64_t u = (uint64_t)x;
    if (x < 0) {
        uint64_t mask = ~((uint64_t)0xFFFFFFFFFFFFFFFFULL >> shift);
        return (int64_t)((u >> shift) | mask);
    }
    return (int64_t)(u >> shift);
}

static inline int64_t asr1_i64(int64_t x)
{
    uint64_t u = (uint64_t)x;
    return (int64_t)((u >> 1) | (u & (1ULL << 63)));
}

static inline int64_t abs_i64(int64_t x)
{
    return (x < 0) ? -x : x;
}

static inline uint64_t zigzag_enc(int64_t r)
{
    if (r >= 0) {
        return ((uint64_t)r) << 1;
    }
    return (((uint64_t)(-(r + 1))) << 1) | 1ULL;
}

static inline int64_t zigzag_dec(uint64_t u)
{
    if (u & 1ULL) {
        return -(int64_t)(u >> 1) - 1;
    }
    return (int64_t)(u >> 1);
}

static inline unsigned bitlen_u64(uint64_t v)
{
    if (v == 0u) {
        return 0u;
    }
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)(64 - __builtin_clzll(v));
#else
    unsigned n = 0u;
    while (v != 0u) {
        v >>= 1;
        n++;
    }
    return n;
#endif
}

static inline unsigned ctz_u64(uint64_t v)
{
    if (v == 0u) {
        return 64u;
    }
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_ctzll(v);
#else
    unsigned n = 0u;
    while ((v & 1ULL) == 0u) {
        v >>= 1;
        n++;
    }
    return n;
#endif
}

/* Order-preserving bijection between IEEE-754 uint32_t and int32_t (bit-exact for all 2^32 values) */
static inline int32_t f32_to_ordered_i32(uint32_t u)
{
    if (u & 0x80000000u) {
        return (int32_t)(~(u & 0x7FFFFFFFu));
    }
    return (int32_t)u;
}

static inline uint32_t ordered_i32_to_f32(int32_t s)
{
    if (s < 0) {
        return 0x80000000u | ((~(uint32_t)s) & 0x7FFFFFFFu);
    }
    return (uint32_t)s;
}

/* ============================================================================
 * Fast Bounds-Checked Bitstream Writer / Reader (MSB-first)
 * ============================================================================ */

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t pos;
    uint64_t acc;
    int bits;
    int overflow;
} BitWriter;

static inline void bw_init(BitWriter *bw, uint8_t *buf, size_t cap)
{
    bw->buf = buf;
    bw->cap = cap;
    bw->pos = 0u;
    bw->acc = 0u;
    bw->bits = 0;
    bw->overflow = 0;
}

static inline void bw_flush_bytes(BitWriter *bw)
{
    while (bw->bits >= 8) {
        bw->bits -= 8;
        if (bw->pos < bw->cap) {
            bw->buf[bw->pos++] = (uint8_t)((bw->acc >> bw->bits) & 0xFFu);
        } else {
            bw->overflow = 1;
        }
    }
    if (bw->bits == 0) {
        bw->acc = 0u;
    } else {
        bw->acc &= ((1ULL << bw->bits) - 1ULL);
    }
}

static inline void bw_put(BitWriter *bw, uint64_t val, int nbits)
{
    if (nbits <= 0 || bw->overflow) {
        return;
    }
    if (nbits > 32) {
        int hi = nbits - 32;
        bw_put(bw, val >> 32, hi);
        bw_put(bw, val & 0xFFFFFFFFULL, 32);
        return;
    }
    uint64_t mask = (nbits == 32) ? 0xFFFFFFFFULL : ((1ULL << nbits) - 1ULL);
    bw->acc = (bw->acc << nbits) | (val & mask);
    bw->bits += nbits;
    if (bw->bits >= 32) {
        bw_flush_bytes(bw);
    }
}

static inline void bw_put_unary_zeros_then_one(BitWriter *bw, unsigned q)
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

static inline void bw_put_u32_varint(BitWriter *bw, uint32_t v)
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

static inline size_t bw_finish(BitWriter *bw)
{
    bw_flush_bytes(bw);
    if (bw->bits > 0) {
        if (bw->pos < bw->cap) {
            bw->buf[bw->pos++] = (uint8_t)((bw->acc << (8 - bw->bits)) & 0xFFu);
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
} BitReader;

static inline void br_init(BitReader *br, const uint8_t *buf, size_t len)
{
    br->buf = buf;
    br->len = len;
    br->pos = 0u;
    br->acc = 0u;
    br->bits = 0;
    br->err = 0;
}

static inline void br_refill(BitReader *br)
{
    while (br->bits <= 56 && br->pos < br->len) {
        br->acc = (br->acc << 8) | (uint64_t)br->buf[br->pos++];
        br->bits += 8;
    }
}

static inline uint64_t br_get(BitReader *br, int nbits)
{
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
    uint64_t mask = (nbits == 32) ? 0xFFFFFFFFULL : ((1ULL << nbits) - 1ULL);
    return (br->acc >> br->bits) & mask;
}

static inline unsigned br_get_unary_zeros(BitReader *br, unsigned max_q)
{
    unsigned q = 0u;
    while (!br->err) {
        if (br->bits == 0) {
            br_refill(br);
            if (br->bits == 0) {
                br->err = 1;
                return 0u;
            }
        }
        br->bits--;
        if ((br->acc >> br->bits) & 1ULL) {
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

static inline uint32_t br_get_u32_varint(BitReader *br)
{
    uint32_t v = 0u;
    unsigned shift = 0u;
    for (int i = 0; i < 5; i++) {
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
 * Channel Pairing Table (1..64 channels)
 * ============================================================================ */

typedef struct {
    uint16_t n_pairs;
    uint16_t pair_l[HZA_MAX_CHANNELS / 2];
    uint16_t pair_r[HZA_MAX_CHANNELS / 2];
} ChannelPairs;

static void build_channel_pairs(uint16_t channels, ChannelPairs *cp)
{
    cp->n_pairs = 0u;
    if (channels == 6u) {
        /* 5.1: (0,1) FL/FR, 2 FC indep, 3 LFE indep, (4,5) BL/BR */
        cp->pair_l[0] = 0u; cp->pair_r[0] = 1u;
        cp->pair_l[1] = 4u; cp->pair_r[1] = 5u;
        cp->n_pairs = 2u;
    } else if (channels == 8u) {
        /* 7.1: (0,1), 2 FC indep, 3 LFE indep, (4,5), (6,7) */
        cp->pair_l[0] = 0u; cp->pair_r[0] = 1u;
        cp->pair_l[1] = 4u; cp->pair_r[1] = 5u;
        cp->pair_l[2] = 6u; cp->pair_r[2] = 7u;
        cp->n_pairs = 3u;
    } else {
        for (uint16_t c = 0u; c + 1u < channels; c += 2u) {
            cp->pair_l[cp->n_pairs] = c;
            cp->pair_r[cp->n_pairs] = (uint16_t)(c + 1u);
            cp->n_pairs++;
        }
    }
}

/* Choose MS vs LR per pair based on first-order difference L1 residual energy */
static uint32_t apply_adaptive_ms(int64_t **ch_bufs, uint16_t channels, uint32_t n_frames)
{
    ChannelPairs cp;
    build_channel_pairs(channels, &cp);
    uint32_t ms_mask = 0u;
    if (n_frames < 2u || cp.n_pairs == 0u) {
        return 0u;
    }

    for (uint16_t p = 0u; p < cp.n_pairs; p++) {
        int64_t *L = ch_bufs[cp.pair_l[p]];
        int64_t *R = ch_bufs[cp.pair_r[p]];

        uint64_t e_lr = 0u;
        uint64_t e_ms = 0u;
        int64_t prev_l = L[0];
        int64_t prev_r = R[0];
        int64_t prev_s = prev_l - prev_r;
        int64_t prev_m = prev_r + asr1_i64(prev_s);

        for (uint32_t i = 1u; i < n_frames; i++) {
            int64_t cl = L[i];
            int64_t cr = R[i];
            int64_t cs = cl - cr;
            int64_t cm = cr + asr1_i64(cs);

            e_lr += (uint64_t)abs_i64(cl - prev_l) + (uint64_t)abs_i64(cr - prev_r);
            e_ms += (uint64_t)abs_i64(cm - prev_m) + (uint64_t)abs_i64(cs - prev_s);

            prev_l = cl;
            prev_r = cr;
            prev_m = cm;
            prev_s = cs;
        }

        if (e_ms < e_lr) {
            ms_mask |= (1u << p);
            for (uint32_t i = 0u; i < n_frames; i++) {
                int64_t cl = L[i];
                int64_t cr = R[i];
                int64_t cs = cl - cr;
                int64_t cm = cr + asr1_i64(cs);
                L[i] = cm;
                R[i] = cs;
            }
        }
    }
    return ms_mask;
}

static void undo_adaptive_ms(int64_t **ch_bufs, uint16_t channels, uint32_t n_frames, uint32_t ms_mask)
{
    ChannelPairs cp;
    build_channel_pairs(channels, &cp);
    for (uint16_t p = 0u; p < cp.n_pairs; p++) {
        if ((ms_mask & (1u << p)) == 0u) {
            continue;
        }
        int64_t *M = ch_bufs[cp.pair_l[p]];
        int64_t *S = ch_bufs[cp.pair_r[p]];
        for (uint32_t i = 0u; i < n_frames; i++) {
            int64_t cm = M[i];
            int64_t cs = S[i];
            int64_t cr = cm - asr1_i64(cs);
            int64_t cl = cr + cs;
            M[i] = cl;
            S[i] = cr;
        }
    }
}

/* ============================================================================
 * Partitioned Golomb-Rice Coder (for uint64_t zigzagged residuals)
 * ============================================================================ */

static uint64_t rice_partition_cost(const uint64_t *u, uint32_t cnt, unsigned k)
{
    uint64_t bits = 6u;
    for (uint32_t i = 0u; i < cnt; i++) {
        uint64_t val = u[i];
        uint64_t q = val >> k;
        if (q < HZA_RICE_Q_LIMIT) {
            bits += q + 1u + (uint64_t)k;
        } else {
            unsigned bw = bitlen_u64(val);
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
    for (uint32_t off = 0u; off < n; off += HZA_PART_SIZE) {
        uint32_t cnt = (n - off < HZA_PART_SIZE) ? (n - off) : HZA_PART_SIZE;
        uint64_t sum = 0u;
        uint64_t maxv = 0u;
        for (uint32_t i = 0u; i < cnt; i++) {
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
        unsigned raw_bw = bitlen_u64(maxv);
        uint64_t best_bits = 6u + 6u + (uint64_t)cnt * (uint64_t)raw_bw;
        uint64_t mean = sum / (uint64_t)cnt;
        unsigned k_est = (mean > 0u) ? (bitlen_u64(mean) - 1u) : 0u;
        if (k_est > 30u) {
            k_est = 30u;
        }
        unsigned k_lo = (k_est > 0u) ? (k_est - 1u) : 0u;
        unsigned k_hi = (k_est < 30u) ? (k_est + 1u) : 30u;
        for (unsigned k = k_lo; k <= k_hi; k++) {
            uint64_t c = rice_partition_cost(u + off, cnt, k);
            if (c < best_bits) {
                best_bits = c;
            }
        }
        total_bits += best_bits;
    }
    return total_bits;
}

static void encode_rice_stream(BitWriter *bw, const uint64_t *u, uint32_t n)
{
    for (uint32_t off = 0u; off < n; off += HZA_PART_SIZE) {
        if (bw->overflow) {
            return;
        }
        uint32_t cnt = (n - off < HZA_PART_SIZE) ? (n - off) : HZA_PART_SIZE;
        uint64_t sum = 0u;
        uint64_t maxv = 0u;
        for (uint32_t i = 0u; i < cnt; i++) {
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

        unsigned raw_bw = bitlen_u64(maxv);
        if (raw_bw > 63u) {
            raw_bw = 63u;
        }
        uint64_t best_bits = 6u + 6u + (uint64_t)cnt * (uint64_t)raw_bw;
        unsigned best_param = HZA_RICE_PARAM_RAW;

        uint64_t mean = sum / (uint64_t)cnt;
        unsigned k_est = (mean > 0u) ? (bitlen_u64(mean) - 1u) : 0u;
        if (k_est > 30u) {
            k_est = 30u;
        }
        unsigned k_lo = (k_est > 0u) ? (k_est - 1u) : 0u;
        unsigned k_hi = (k_est < 30u) ? (k_est + 1u) : 30u;
        for (unsigned k = k_lo; k <= k_hi; k++) {
            uint64_t c = rice_partition_cost(u + off, cnt, k);
            if (c < best_bits) {
                best_bits = c;
                best_param = k + 1u;
            }
        }

        bw_put(bw, (uint64_t)best_param, 6);
        if (best_param == HZA_RICE_PARAM_RAW) {
            bw_put(bw, (uint64_t)raw_bw, 6);
            for (uint32_t i = 0u; i < cnt; i++) {
                bw_put(bw, u[off + i], (int)raw_bw);
            }
        } else {
            unsigned k = best_param - 1u;
            uint64_t k_mask = (k == 0u) ? 0u : ((1ULL << k) - 1ULL);
            for (uint32_t i = 0u; i < cnt; i++) {
                uint64_t val = u[off + i];
                uint64_t q = val >> k;
                if (q < HZA_RICE_Q_LIMIT) {
                    bw_put_unary_zeros_then_one(bw, (unsigned)q);
                    if (k > 0u) {
                        bw_put(bw, val & k_mask, (int)k);
                    }
                } else {
                    unsigned bw_esc = bitlen_u64(val);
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

static int decode_rice_stream(BitReader *br, uint64_t *u, uint32_t n)
{
    for (uint32_t off = 0u; off < n; off += HZA_PART_SIZE) {
        uint32_t cnt = (n - off < HZA_PART_SIZE) ? (n - off) : HZA_PART_SIZE;
        unsigned param = (unsigned)br_get(br, 6);
        if (br->err) {
            return HZA_ERR_CORRUPT;
        }
        if (param == HZA_RICE_PARAM_ZERO) {
            memset(u + off, 0, (size_t)cnt * sizeof(uint64_t));
        } else if (param == HZA_RICE_PARAM_RAW) {
            unsigned raw_bw = (unsigned)br_get(br, 6);
            if (br->err || raw_bw == 0u || raw_bw > 63u) {
                return HZA_ERR_CORRUPT;
            }
            for (uint32_t i = 0u; i < cnt; i++) {
                u[off + i] = br_get(br, (int)raw_bw);
                if (br->err) {
                    return HZA_ERR_CORRUPT;
                }
            }
        } else if (param >= 1u && param <= 31u) {
            unsigned k = param - 1u;
            for (uint32_t i = 0u; i < cnt; i++) {
                unsigned q = br_get_unary_zeros(br, HZA_RICE_Q_LIMIT);
                if (br->err) {
                    return HZA_ERR_CORRUPT;
                }
                if (q < HZA_RICE_Q_LIMIT) {
                    uint64_t rem = (k > 0u) ? br_get(br, (int)k) : 0u;
                    if (br->err) {
                        return HZA_ERR_CORRUPT;
                    }
                    u[off + i] = ((uint64_t)q << k) | rem;
                } else {
                    unsigned bw_esc = (unsigned)br_get(br, 6);
                    if (br->err || bw_esc == 0u || bw_esc > 63u) {
                        return HZA_ERR_CORRUPT;
                    }
                    u[off + i] = br_get(br, (int)bw_esc);
                    if (br->err) {
                        return HZA_ERR_CORRUPT;
                    }
                }
            }
        } else {
            return HZA_ERR_CORRUPT;
        }
    }
    return HZA_OK;
}

/* ============================================================================
 * Fixed & Levinson-Durbin LPC-12 Channel Encoder / Decoder (int64_t exact)
 * ============================================================================ */

/* Fast 1-pass L1 screen across Fixed orders 0..4 (returns best order) */
static int screen_best_fixed_order(const int64_t *x, uint32_t n)
{
    if (n <= 4u) {
        return 0;
    }
    uint64_t e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u, e4 = 0u;
    int64_t p1 = 0, p2 = 0, p3 = 0;
    for (uint32_t i = 0u; i < n; i++) {
        int64_t d0 = x[i];
        int64_t d1 = (i >= 1u) ? (d0 - x[i - 1u]) : 0;
        int64_t d2 = (i >= 2u) ? (d1 - p1) : 0;
        int64_t d3 = (i >= 3u) ? (d2 - p2) : 0;
        int64_t d4 = (i >= 4u) ? (d3 - p3) : 0;
        if (i >= 4u) {
            e0 += (uint64_t)abs_i64(d0);
            e1 += (uint64_t)abs_i64(d1);
            e2 += (uint64_t)abs_i64(d2);
            e3 += (uint64_t)abs_i64(d3);
            e4 += (uint64_t)abs_i64(d4);
        }
        p3 = d3;
        p2 = d2;
        p1 = d1;
    }
    uint64_t best = e0;
    int best_ord = 0;
    if (e1 < best) { best = e1; best_ord = 1; }
    if (e2 < best) { best = e2; best_ord = 2; }
    if (e3 < best) { best = e3; best_ord = 3; }
    if (e4 < best) { best_ord = 4; }
    return best_ord;
}

static void compute_fixed_residuals(const int64_t *x, uint32_t n, int order, uint64_t *u_out)
{
    if (order == 0) {
        for (uint32_t i = 0u; i < n; i++) {
            u_out[i] = zigzag_enc(x[i]);
        }
    } else if (order == 1) {
        for (uint32_t i = 1u; i < n; i++) {
            u_out[i - 1u] = zigzag_enc(x[i] - x[i - 1u]);
        }
    } else if (order == 2) {
        for (uint32_t i = 2u; i < n; i++) {
            int64_t pred = 2 * x[i - 1u] - x[i - 2u];
            u_out[i - 2u] = zigzag_enc(x[i] - pred);
        }
    } else if (order == 3) {
        for (uint32_t i = 3u; i < n; i++) {
            int64_t pred = 3 * x[i - 1u] - 3 * x[i - 2u] + x[i - 3u];
            u_out[i - 3u] = zigzag_enc(x[i] - pred);
        }
    } else {
        for (uint32_t i = 4u; i < n; i++) {
            int64_t pred = 4 * x[i - 1u] - 6 * x[i - 2u] + 4 * x[i - 3u] - x[i - 4u];
            u_out[i - 4u] = zigzag_enc(x[i] - pred);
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
    if (n <= (uint32_t)(max_order + 8) || max_order < 1) {
        return 0;
    }

    double R[HZA_MAX_LPC_ORDER + 1];
    for (int k = 0; k <= max_order; k++) {
        R[k] = 0.0;
    }

    /* Tukey(0.25) window */
    uint32_t edge = n / 8u;
    const double pi = 3.14159265358979323846;
    for (uint32_t i = 0u; i < n; i++) {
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

    for (int k = 0; k <= max_order; k++) {
        double acc = 0.0;
        uint32_t lim = n - (uint32_t)k;
        for (uint32_t i = 0u; i < lim; i++) {
            acc += wx_buf[i] * wx_buf[i + (uint32_t)k];
        }
        R[k] = acc;
    }

    if (R[0] <= 1e-12) {
        return 0;
    }
    R[0] *= (1.0 + 1e-7);

    double a[HZA_MAX_LPC_ORDER + 1];
    double a_prev[HZA_MAX_LPC_ORDER + 1];
    double best_a[HZA_MAX_LPC_ORDER + 1];
    memset(a, 0, sizeof(a));
    memset(a_prev, 0, sizeof(a_prev));
    memset(best_a, 0, sizeof(best_a));

    double err = R[0];
    int best_p = 0;
    double best_score = 1e300;

    for (int p = 1; p <= max_order; p++) {
        double num = R[p];
        for (int j = 1; j < p; j++) {
            num -= a_prev[j] * R[p - j];
        }
        if (err <= 1e-12) {
            break;
        }
        double k_ref = num / err;
        if (k_ref > 0.9999 || k_ref < -0.9999) {
            break;
        }
        a[p] = k_ref;
        for (int j = 1; j < p; j++) {
            a[j] = a_prev[j] - k_ref * a_prev[p - j];
        }
        err *= (1.0 - k_ref * k_ref);
        if (err <= 1e-12) {
            err = 1e-12;
        }
        for (int j = 1; j <= p; j++) {
            a_prev[j] = a[j];
        }

        double score = 0.5 * (double)n * log2(err / (double)n + 1e-12) + 18.0 * (double)p;
        if (score < best_score) {
            best_score = score;
            best_p = p;
            for (int j = 1; j <= p; j++) {
                best_a[j] = a[j];
            }
        }
    }

    if (best_p <= 0) {
        return 0;
    }

    double max_abs = 0.0;
    for (int j = 1; j <= best_p; j++) {
        double v = fabs(best_a[j]);
        if (v > max_abs) {
            max_abs = v;
        }
    }
    int shift = 11;
    while (shift > 7 && max_abs * (double)(1 << shift) > 30000.0) {
        shift--;
    }

    double scale = (double)(1 << shift);
    for (int j = 0; j < best_p; j++) {
        long qv = lrint(best_a[j + 1] * scale);
        if (qv > 32767L) qv = 32767L;
        if (qv < -32768L) qv = -32768L;
        out_q[j] = (int16_t)qv;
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
    for (uint32_t i = (uint32_t)order; i < n; i++) {
        int64_t sum = 0;
        for (int k = 0; k < order; k++) {
            sum += (int64_t)q[k] * x[i - 1u - (uint32_t)k];
        }
        int64_t pred = asr_i64(sum, shift);
        u_out[i - (uint32_t)order] = zigzag_enc(x[i] - pred);
    }
}

static void write_warmup(BitWriter *bw, const int64_t *x, int order)
{
    if (order <= 0) {
        return;
    }
    uint64_t max_u = 0u;
    uint64_t wu[HZA_MAX_LPC_ORDER];
    for (int i = 0; i < order; i++) {
        wu[i] = zigzag_enc(x[i]);
        if (wu[i] > max_u) {
            max_u = wu[i];
        }
    }
    unsigned w_bits = bitlen_u64(max_u);
    if (w_bits > 63u) {
        w_bits = 63u;
    }
    bw_put(bw, (uint64_t)w_bits, 6);
    if (w_bits > 0u) {
        for (int i = 0; i < order; i++) {
            bw_put(bw, wu[i], (int)w_bits);
        }
    }
}

static int read_warmup(BitReader *br, int64_t *x, int order)
{
    if (order <= 0) {
        return HZA_OK;
    }
    unsigned w_bits = (unsigned)br_get(br, 6);
    if (br->err || w_bits > 63u) {
        return HZA_ERR_CORRUPT;
    }
    for (int i = 0; i < order; i++) {
        uint64_t u = (w_bits > 0u) ? br_get(br, (int)w_bits) : 0u;
        if (br->err) {
            return HZA_ERR_CORRUPT;
        }
        x[i] = zigzag_dec(u);
    }
    return HZA_OK;
}

static int encode_channel_int64(
    BitWriter *bw,
    int64_t *x,
    uint32_t n,
    double *wx_buf,
    uint64_t *scratch_u,
    uint64_t *best_u
)
{
    if (n == 0u) {
        return HZA_OK;
    }

    /* 1. Check constant channel */
    int is_const = 1;
    int64_t c0 = x[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (x[i] != c0) {
            is_const = 0;
            break;
        }
    }
    if (is_const) {
        bw_put(bw, HZA_CH_CONST, 2);
        uint64_t u0 = zigzag_enc(c0);
        unsigned wb = bitlen_u64(u0);
        bw_put(bw, (uint64_t)wb, 6);
        if (wb > 0u) {
            bw_put(bw, u0, (int)wb);
        }
        return HZA_OK;
    }

    /* 2. Detect wasted trailing zero bits */
    uint64_t or_all = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        or_all |= (uint64_t)x[i];
    }
    unsigned wasted = (or_all != 0u) ? ctz_u64(or_all) : 0u;
    if (wasted > 31u) {
        wasted = 31u;
    }
    if (wasted > 0u) {
        for (uint32_t i = 0u; i < n; i++) {
            x[i] = asr_i64(x[i], (int)wasted);
        }
    }

    /* 3. Fast screen Fixed order 0..4, then compare winning Fixed vs LPC-12 */
    int best_mode = HZA_CH_FIXED;
    int best_order = screen_best_fixed_order(x, n);
    int best_shift = 11;
    int16_t best_q[HZA_MAX_LPC_ORDER];
    memset(best_q, 0, sizeof(best_q));

    compute_fixed_residuals(x, n, best_order, best_u);
    uint64_t best_cost = estimate_rice_stream_bits(best_u, n - (uint32_t)best_order)
                       + (uint64_t)best_order * 24u;

    /* 4. Evaluate Levinson-Durbin LPC (order 1..12) */
    if (n > (uint32_t)(HZA_MAX_LPC_ORDER + 16)) {
        int lpc_ord = 0;
        int lpc_shift = 11;
        int16_t lpc_q[HZA_MAX_LPC_ORDER];
        if (compute_lpc_coeffs(x, n, HZA_MAX_LPC_ORDER, wx_buf, &lpc_ord, &lpc_shift, lpc_q)) {
            compute_lpc_residuals(x, n, lpc_ord, lpc_shift, lpc_q, scratch_u);
            uint64_t c = estimate_rice_stream_bits(scratch_u, n - (uint32_t)lpc_ord)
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

    /* 5. Emit channel bitstream */
    bw_put(bw, (uint64_t)best_mode, 2);
    bw_put(bw, (uint64_t)wasted, 5);
    if (best_mode == HZA_CH_FIXED) {
        bw_put(bw, (uint64_t)best_order, 3);
        write_warmup(bw, x, best_order);
        encode_rice_stream(bw, best_u, n - (uint32_t)best_order);
    } else {
        bw_put(bw, (uint64_t)(best_order - 1), 4);
        bw_put(bw, (uint64_t)best_shift, 4);
        for (int k = 0; k < best_order; k++) {
            bw_put(bw, (uint64_t)(uint16_t)best_q[k], 16);
        }
        write_warmup(bw, x, best_order);
        encode_rice_stream(bw, best_u, n - (uint32_t)best_order);
    }

    return bw->overflow ? HZA_ERR_CAP : HZA_OK;
}

static int decode_channel_int64(
    BitReader *br,
    int64_t *x,
    uint32_t n,
    uint64_t *scratch_u
)
{
    if (n == 0u) {
        return HZA_OK;
    }
    unsigned ch_mode = (unsigned)br_get(br, 2);
    if (br->err) {
        return HZA_ERR_CORRUPT;
    }

    if (ch_mode == HZA_CH_CONST) {
        unsigned wb = (unsigned)br_get(br, 6);
        if (br->err || wb > 63u) {
            return HZA_ERR_CORRUPT;
        }
        uint64_t u0 = (wb > 0u) ? br_get(br, (int)wb) : 0u;
        if (br->err) {
            return HZA_ERR_CORRUPT;
        }
        int64_t c0 = zigzag_dec(u0);
        for (uint32_t i = 0u; i < n; i++) {
            x[i] = c0;
        }
        return HZA_OK;
    }

    unsigned wasted = (unsigned)br_get(br, 5);
    if (br->err) {
        return HZA_ERR_CORRUPT;
    }

    if (ch_mode == HZA_CH_FIXED) {
        int order = (int)br_get(br, 3);
        if (br->err || order > 4 || (uint32_t)order > n) {
            return HZA_ERR_CORRUPT;
        }
        int rc = read_warmup(br, x, order);
        if (rc != HZA_OK) {
            return rc;
        }
        uint32_t rem = n - (uint32_t)order;
        rc = decode_rice_stream(br, scratch_u, rem);
        if (rc != HZA_OK) {
            return rc;
        }
        if (order == 0) {
            for (uint32_t i = 0u; i < n; i++) {
                x[i] = zigzag_dec(scratch_u[i]);
            }
        } else if (order == 1) {
            for (uint32_t i = 1u; i < n; i++) {
                x[i] = zigzag_dec(scratch_u[i - 1u]) + x[i - 1u];
            }
        } else if (order == 2) {
            for (uint32_t i = 2u; i < n; i++) {
                int64_t pred = 2 * x[i - 1u] - x[i - 2u];
                x[i] = zigzag_dec(scratch_u[i - 2u]) + pred;
            }
        } else if (order == 3) {
            for (uint32_t i = 3u; i < n; i++) {
                int64_t pred = 3 * x[i - 1u] - 3 * x[i - 2u] + x[i - 3u];
                x[i] = zigzag_dec(scratch_u[i - 3u]) + pred;
            }
        } else {
            for (uint32_t i = 4u; i < n; i++) {
                int64_t pred = 4 * x[i - 1u] - 6 * x[i - 2u] + 4 * x[i - 3u] - x[i - 4u];
                x[i] = zigzag_dec(scratch_u[i - 4u]) + pred;
            }
        }
    } else if (ch_mode == HZA_CH_LPC) {
        int order = (int)br_get(br, 4) + 1;
        int shift = (int)br_get(br, 4);
        if (br->err || order < 1 || order > HZA_MAX_LPC_ORDER || (uint32_t)order > n) {
            return HZA_ERR_CORRUPT;
        }
        int16_t q[HZA_MAX_LPC_ORDER];
        for (int k = 0; k < order; k++) {
            q[k] = (int16_t)(uint16_t)br_get(br, 16);
        }
        if (br->err) {
            return HZA_ERR_CORRUPT;
        }
        int rc = read_warmup(br, x, order);
        if (rc != HZA_OK) {
            return rc;
        }
        uint32_t rem = n - (uint32_t)order;
        rc = decode_rice_stream(br, scratch_u, rem);
        if (rc != HZA_OK) {
            return rc;
        }
        for (uint32_t i = (uint32_t)order; i < n; i++) {
            int64_t sum = 0;
            for (int k = 0; k < order; k++) {
                sum += (int64_t)q[k] * x[i - 1u - (uint32_t)k];
            }
            x[i] = zigzag_dec(scratch_u[i - (uint32_t)order]) + asr_i64(sum, shift);
        }
    } else {
        return HZA_ERR_CORRUPT;
    }

    if (wasted > 0u) {
        for (uint32_t i = 0u; i < n; i++) {
            x[i] = (int64_t)((uint64_t)x[i] << wasted);
        }
    }
    return HZA_OK;
}

/* ============================================================================
 * Sub-blocked Integer Payload (4096-frame adaptive MS + LPC-12 sub-blocks)
 * ============================================================================ */

static int encode_int_subblocked_payload(
    int64_t **ch_full,
    uint16_t channels,
    uint32_t n_frames,
    uint8_t *payload_out,
    size_t payload_cap,
    size_t *payload_len,
    double *wx_buf,
    uint64_t *scratch_u,
    uint64_t *best_u
)
{
    BitWriter bw;
    bw_init(&bw, payload_out, payload_cap);

    int64_t *sub_ptrs[HZA_MAX_CHANNELS];
    for (uint32_t off = 0u; off < n_frames; off += HZA_SUBBLOCK_FRAMES) {
        uint32_t sub_n = (n_frames - off < HZA_SUBBLOCK_FRAMES) ? (n_frames - off) : HZA_SUBBLOCK_FRAMES;
        for (uint16_t c = 0u; c < channels; c++) {
            sub_ptrs[c] = ch_full[c] + off;
        }
        uint32_t ms_mask = apply_adaptive_ms(sub_ptrs, channels, sub_n);
        bw_put(&bw, (uint64_t)ms_mask, 32);

        for (uint16_t c = 0u; c < channels; c++) {
            int rc = encode_channel_int64(&bw, sub_ptrs[c], sub_n, wx_buf, scratch_u, best_u);
            if (rc != HZA_OK) {
                return rc;
            }
        }
    }

    *payload_len = bw_finish(&bw);
    return bw.overflow ? HZA_ERR_CAP : HZA_OK;
}

static int decode_int_subblocked_payload(
    const uint8_t *payload,
    size_t payload_len,
    uint16_t channels,
    uint32_t n_frames,
    int64_t **ch_full,
    uint64_t *scratch_u
)
{
    BitReader br;
    br_init(&br, payload, payload_len);

    int64_t *sub_ptrs[HZA_MAX_CHANNELS];
    for (uint32_t off = 0u; off < n_frames; off += HZA_SUBBLOCK_FRAMES) {
        uint32_t sub_n = (n_frames - off < HZA_SUBBLOCK_FRAMES) ? (n_frames - off) : HZA_SUBBLOCK_FRAMES;
        uint32_t ms_mask = (uint32_t)br_get(&br, 32);
        if (br.err) {
            return HZA_ERR_CORRUPT;
        }
        for (uint16_t c = 0u; c < channels; c++) {
            sub_ptrs[c] = ch_full[c] + off;
            int rc = decode_channel_int64(&br, sub_ptrs[c], sub_n, scratch_u);
            if (rc != HZA_OK) {
                return rc;
            }
        }
        undo_adaptive_ms(sub_ptrs, channels, sub_n, ms_mask);
    }
    return HZA_OK;
}

/* ============================================================================
 * WavPack-Float Style Mode F1 (Sub-blocked 24-bit Grid + Exact d-bit Tails)
 *
 * For each 4096-frame sub-block:
 *   1. Find max normal IEEE-754 exponent `max_exp` (1..254).
 *   2. Exact bit-shift decomposition (zero FPU rounding drift across platforms!):
 *      For each normal float `u = (sign, exp, mant)` with `d = max_exp - exp`:
 *        - If `d <= 23`:
 *            mag = (0x800000u | mant) >> d   (in [1, 16777215], msb(mag) == 23 - d)
 *            q   = sign ? -(int32_t)mag : (int32_t)mag
 *            tail = mant & ((1u << d) - 1u)  (EXACT `d` bits, 0 when PCM16/24-sourced!)
 *        - Else (`d >= 24`, or `-0.0f`, subnormal, `+-Inf`, `NaN`):
 *            recorded in sparse exception table with exact 32-bit pattern, `q = 0`.
 *   3. Compress `q` channels via adaptive Mid/Side + LPC-12 Q11 + partitioned Rice.
 *   4. Emit 1-bit `has_tails` flag:
 *        - If 0 (PCM16/24-in-float32): 0 bits written!
 *        - If 1 (true DSP float32): emit exact `d = 23 - msb(|q|)` bits per non-zero `q`!
 *   5. Reconstruction on decode is 100% pure integer bit-assembly -> SHA-256 bit-exact!
 * ============================================================================ */

typedef struct {
    uint32_t local_idx; /* f * channels + c inside sub-block */
    uint32_t orig_bits;
} FloatExc;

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
    FloatExc *excs = (FloatExc *)malloc(max_exc * sizeof(FloatExc));
    if (!tails || !tail_bits || !excs) {
        free(tails);
        free(tail_bits);
        free(excs);
        return HZA_ERR_MEM;
    }

    BitWriter bw;
    bw_init(&bw, payload_out, payload_cap);

    for (uint32_t off = 0u; off < n_frames; off += HZA_SUBBLOCK_FRAMES) {
        uint32_t sub_n = (n_frames - off < HZA_SUBBLOCK_FRAMES) ? (n_frames - off) : HZA_SUBBLOCK_FRAMES;
        const uint8_t *sub_raw = raw_bytes + (size_t)off * (size_t)channels * 4u;
        size_t sub_samples = (size_t)sub_n * (size_t)channels;

        /* 1. Scan max normal exponent in sub-block */
        int max_exp = -1;
        for (size_t i = 0u; i < sub_samples; i++) {
            uint32_t u = rd_le32(sub_raw + i * 4u);
            uint32_t exp = (u >> 23) & 0xFFu;
            if (exp >= 1u && exp <= 254u) {
                if ((int)exp > max_exp) {
                    max_exp = (int)exp;
                }
            }
        }
        uint8_t max_exp_u8 = (max_exp < 0) ? 127u : (uint8_t)max_exp;

        /* 2. Decompose into 24-bit integer grid q_sub, exact d-bit mantissa tails, and sparse exceptions */
        size_t n_exc = 0u;
        int has_tails = 0;

        for (uint32_t f = 0u; f < sub_n; f++) {
            const uint8_t *fp = sub_raw + (size_t)f * (size_t)channels * 4u;
            for (uint16_t c = 0u; c < channels; c++) {
                uint32_t local_idx = f * (uint32_t)channels + (uint32_t)c;
                uint32_t u = rd_le32(fp + (size_t)c * 4u);
                uint32_t exp = (u >> 23) & 0xFFu;
                uint32_t mant = u & 0x7FFFFFu;

                if (u == 0x00000000u) {
                    q_sub[c][f] = 0;
                    tails[local_idx] = 0u;
                    tail_bits[local_idx] = 0u;
                } else if (exp == 0u || exp == 0xFFu || max_exp < 0) {
                    /* -0.0f, subnormal, +-Inf, NaN */
                    if (n_exc >= max_exc) {
                        free(tails); free(tail_bits); free(excs);
                        return HZA_ERR_CAP;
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
                        /* Tiny normal below 24-bit grid floor -> exception */
                        if (n_exc >= max_exc) {
                            free(tails); free(tail_bits); free(excs);
                            return HZA_ERR_CAP;
                        }
                        excs[n_exc].local_idx = local_idx;
                        excs[n_exc].orig_bits = u;
                        n_exc++;
                        q_sub[c][f] = 0;
                        tails[local_idx] = 0u;
                        tail_bits[local_idx] = 0u;
                    } else {
                        uint32_t full_m = 0x800000u | mant;
                        uint32_t mag = full_m >> (unsigned)d;
                        int32_t q = (u & 0x80000000u) ? -(int32_t)mag : (int32_t)mag;
                        uint32_t t = (d > 0) ? (mant & ((1u << (unsigned)d) - 1u)) : 0u;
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

        /* 3. Adaptive Mid/Side + LPC-12 + partitioned Rice on integer grid */
        uint32_t ms_mask = apply_adaptive_ms(q_sub, channels, sub_n);

        bw_put(&bw, (uint64_t)max_exp_u8, 8);
        bw_put(&bw, (uint64_t)has_tails, 1);
        bw_put(&bw, (uint64_t)ms_mask, 32);
        bw_put_u32_varint(&bw, (uint32_t)n_exc);

        uint32_t prev_idx = 0u;
        for (size_t e = 0u; e < n_exc; e++) {
            uint32_t delta = (e == 0u) ? excs[e].local_idx : (excs[e].local_idx - prev_idx);
            prev_idx = excs[e].local_idx;
            bw_put_u32_varint(&bw, delta);
            bw_put(&bw, (uint64_t)excs[e].orig_bits, 32);
            if (bw.overflow) {
                free(tails); free(tail_bits); free(excs);
                return HZA_ERR_CAP;
            }
        }

        for (uint16_t c = 0u; c < channels; c++) {
            int rc = encode_channel_int64(&bw, q_sub[c], sub_n, wx_buf, scratch_u, best_u);
            if (rc != HZA_OK) {
                free(tails); free(tail_bits); free(excs);
                return rc;
            }
        }

        /* 4. Emit exact d-bit mantissa tails only if non-zero (0 bits for PCM16/24-in-float32!) */
        if (has_tails) {
            for (size_t i = 0u; i < sub_samples; i++) {
                uint8_t d = tail_bits[i];
                if (d > 0u) {
                    bw_put(&bw, (uint64_t)tails[i], (int)d);
                    if (bw.overflow) {
                        free(tails); free(tail_bits); free(excs);
                        return HZA_ERR_CAP;
                    }
                }
            }
        }
    }

    free(tails);
    free(tail_bits);
    free(excs);
    *payload_len = bw_finish(&bw);
    return bw.overflow ? HZA_ERR_CAP : HZA_OK;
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
    BitReader br;
    br_init(&br, payload, payload_len);

    for (uint32_t off = 0u; off < n_frames; off += HZA_SUBBLOCK_FRAMES) {
        uint32_t sub_n = (n_frames - off < HZA_SUBBLOCK_FRAMES) ? (n_frames - off) : HZA_SUBBLOCK_FRAMES;
        uint8_t *sub_out = out_raw_bytes + (size_t)off * (size_t)channels * 4u;
        size_t sub_samples = (size_t)sub_n * (size_t)channels;

        uint8_t max_exp_u8 = (uint8_t)br_get(&br, 8);
        unsigned has_tails = (unsigned)br_get(&br, 1);
        uint32_t ms_mask = (uint32_t)br_get(&br, 32);
        uint32_t n_exc = br_get_u32_varint(&br);
        if (br.err || (size_t)n_exc > sub_samples) {
            return HZA_ERR_CORRUPT;
        }

        FloatExc *excs = NULL;
        if (n_exc > 0u) {
            excs = (FloatExc *)malloc((size_t)n_exc * sizeof(FloatExc));
            if (!excs) {
                return HZA_ERR_MEM;
            }
            uint32_t cur_idx = 0u;
            for (uint32_t e = 0u; e < n_exc; e++) {
                uint32_t delta = br_get_u32_varint(&br);
                uint32_t bits = (uint32_t)br_get(&br, 32);
                if (br.err) {
                    free(excs);
                    return HZA_ERR_CORRUPT;
                }
                if (e == 0u) {
                    cur_idx = delta;
                } else {
                    if (delta == 0u || (size_t)cur_idx + (size_t)delta >= sub_samples) {
                        free(excs);
                        return HZA_ERR_CORRUPT;
                    }
                    cur_idx += delta;
                }
                if ((size_t)cur_idx >= sub_samples) {
                    free(excs);
                    return HZA_ERR_CORRUPT;
                }
                excs[e].local_idx = cur_idx;
                excs[e].orig_bits = bits;
            }
        }

        for (uint16_t c = 0u; c < channels; c++) {
            int rc = decode_channel_int64(&br, q_sub[c], sub_n, scratch_u);
            if (rc != HZA_OK) {
                free(excs);
                return rc;
            }
        }
        undo_adaptive_ms(q_sub, channels, sub_n, ms_mask);

        /* Reconstruct exact IEEE-754 float32 bits with pure integer bit-assembly */
        for (uint32_t f = 0u; f < sub_n; f++) {
            uint8_t *fp = sub_out + (size_t)f * (size_t)channels * 4u;
            for (uint16_t c = 0u; c < channels; c++) {
                int64_t qv = q_sub[c][f];
                if (qv == 0) {
                    wr_le32(fp + (size_t)c * 4u, 0x00000000u);
                    continue;
                }
                if (qv > 16777215 || qv < -16777215) {
                    free(excs);
                    return HZA_ERR_CORRUPT;
                }
                uint32_t sign = (qv < 0) ? 0x80000000u : 0u;
                uint32_t mag = (qv < 0) ? (uint32_t)(-qv) : (uint32_t)qv;
                unsigned msb = bitlen_u64((uint64_t)mag) - 1u; /* 0..23 */
                unsigned d = 23u - msb;
                int exp = (int)max_exp_u8 - (int)d;
                if (exp < 1 || exp > 254) {
                    free(excs);
                    return HZA_ERR_CORRUPT;
                }
                uint32_t tail = 0u;
                if (has_tails && d > 0u) {
                    tail = (uint32_t)br_get(&br, (int)d);
                    if (br.err) {
                        free(excs);
                        return HZA_ERR_CORRUPT;
                    }
                }
                uint32_t mant = ((mag << d) & 0x7FFFFFu) | tail;
                uint32_t u_exact = sign | ((uint32_t)exp << 23) | mant;
                wr_le32(fp + (size_t)c * 4u, u_exact);
            }
        }

        /* Restore sparse exceptions (NaN, +-Inf, -0.0f, subnormals, tiny normals) */
        for (uint32_t e = 0u; e < n_exc; e++) {
            wr_le32(sub_out + (size_t)excs[e].local_idx * 4u, excs[e].orig_bits);
        }
        free(excs);
    }

    return HZA_OK;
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
    out[0] = HZA_BLK_MAGIC0;
    out[1] = HZA_BLK_MAGIC1;
    out[2] = HZA_BLK_MAGIC2;
    out[3] = HZA_BLK_MAGIC3;
    out[4] = sample_fmt;
    out[5] = block_mode;
    wr_le16(out + 6, channels);
    wr_le32(out + 8, n_frames);
    wr_le32(out + 12, sample_rate);
}

HZA_EXPORT int hza_encode_block_c11(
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
    if (!out_buf || !out_len || channels == 0u || channels > HZA_MAX_CHANNELS) {
        return HZA_ERR_PARAM;
    }
    size_t bps = hza_bytes_per_sample(sample_fmt);
    if (bps == 0u) {
        return HZA_ERR_UNSUP;
    }
    if (n_frames > 0u && !raw_bytes) {
        return HZA_ERR_PARAM;
    }
    size_t raw_size = (size_t)n_frames * (size_t)channels * bps;
    if (out_cap < HZA_BLK_HDR_BYTES + raw_size) {
        return HZA_ERR_CAP;
    }

    if (n_frames == 0u) {
        write_block_header(out_buf, sample_fmt, HZA_BMODE_RAW, channels, 0u, sample_rate);
        *out_len = HZA_BLK_HDR_BYTES;
        return HZA_OK;
    }

    uint32_t max_sub = (n_frames < HZA_SUBBLOCK_FRAMES) ? n_frames : HZA_SUBBLOCK_FRAMES;
    double *wx_buf = (double *)malloc((size_t)max_sub * sizeof(double));
    uint64_t *scratch_u = (uint64_t *)malloc((size_t)max_sub * sizeof(uint64_t));
    uint64_t *best_u = (uint64_t *)malloc((size_t)max_sub * sizeof(uint64_t));
    if (!wx_buf || !scratch_u || !best_u) {
        free(wx_buf);
        free(scratch_u);
        free(best_u);
        return HZA_ERR_MEM;
    }

    if (sample_fmt != HZA_FMT_FLOAT32) {
        int64_t *ch_data = (int64_t *)malloc((size_t)channels * (size_t)n_frames * sizeof(int64_t));
        if (!ch_data) {
            free(wx_buf); free(scratch_u); free(best_u);
            return HZA_ERR_MEM;
        }
        int64_t *ch_bufs[HZA_MAX_CHANNELS];
        for (uint16_t c = 0u; c < channels; c++) {
            ch_bufs[c] = ch_data + (size_t)c * (size_t)n_frames;
        }

        if (sample_fmt == HZA_FMT_PCM16) {
            for (uint32_t f = 0u; f < n_frames; f++) {
                const uint8_t *fp = raw_bytes + (size_t)f * (size_t)channels * 2u;
                for (uint16_t c = 0u; c < channels; c++) {
                    ch_bufs[c][f] = (int64_t)(int16_t)rd_le16(fp + (size_t)c * 2u);
                }
            }
        } else if (sample_fmt == HZA_FMT_PCM24) {
            for (uint32_t f = 0u; f < n_frames; f++) {
                const uint8_t *fp = raw_bytes + (size_t)f * (size_t)channels * 3u;
                for (uint16_t c = 0u; c < channels; c++) {
                    const uint8_t *p = fp + (size_t)c * 3u;
                    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
                    if (v & 0x00800000u) {
                        v |= 0xFF000000u;
                    }
                    ch_bufs[c][f] = (int64_t)(int32_t)v;
                }
            }
        } else { /* HZA_FMT_PCM32 */
            for (uint32_t f = 0u; f < n_frames; f++) {
                const uint8_t *fp = raw_bytes + (size_t)f * (size_t)channels * 4u;
                for (uint16_t c = 0u; c < channels; c++) {
                    ch_bufs[c][f] = (int64_t)(int32_t)rd_le32(fp + (size_t)c * 4u);
                }
            }
        }

        size_t comp_len = 0u;
        int rc = encode_int_subblocked_payload(
            ch_bufs, channels, n_frames,
            out_buf + HZA_BLK_HDR_BYTES, raw_size, &comp_len,
            wx_buf, scratch_u, best_u
        );

        free(ch_data);
        free(wx_buf);
        free(scratch_u);
        free(best_u);

        if (rc == HZA_OK && comp_len < raw_size) {
            write_block_header(out_buf, sample_fmt, HZA_BMODE_INT_LPC, channels, n_frames, sample_rate);
            *out_len = HZA_BLK_HDR_BYTES + comp_len;
        } else {
            write_block_header(out_buf, sample_fmt, HZA_BMODE_RAW, channels, n_frames, sample_rate);
            memcpy(out_buf + HZA_BLK_HDR_BYTES, raw_bytes, raw_size);
            *out_len = HZA_BLK_HDR_BYTES + raw_size;
        }
        return HZA_OK;
    }

    /* HZA_FMT_FLOAT32: Compete Mode F1 (WavPack-Float style) vs Mode F2 vs RAW */
    int64_t *q_sub_data = (int64_t *)malloc((size_t)channels * (size_t)max_sub * sizeof(int64_t));
    uint8_t *f1_buf = (uint8_t *)malloc(raw_size);
    if (!q_sub_data || !f1_buf) {
        free(q_sub_data);
        free(f1_buf);
        free(wx_buf);
        free(scratch_u);
        free(best_u);
        return HZA_ERR_MEM;
    }

    int64_t *q_sub[HZA_MAX_CHANNELS];
    for (uint16_t c = 0u; c < channels; c++) {
        q_sub[c] = q_sub_data + (size_t)c * (size_t)max_sub;
    }

    size_t f1_len = raw_size;
    int f1_rc = encode_float_f1_payload(
        raw_bytes, n_frames, channels,
        f1_buf, raw_size, &f1_len,
        q_sub, wx_buf, scratch_u, best_u
    );
    free(q_sub_data);

    uint8_t win_mode = HZA_BMODE_RAW;
    size_t win_len = raw_size;
    const uint8_t *win_src = raw_bytes;
    uint8_t *f2_buf = NULL;

    if (f1_rc == HZA_OK && f1_len < win_len) {
        win_mode = HZA_BMODE_FLOAT_F1;
        win_len = f1_len;
        win_src = f1_buf;
    }

    /* Try Mode F2 (order-preserving float32->int32 bijection) whenever F1 did not already crush it (<65%) */
    if (f1_rc != HZA_OK || f1_len > (raw_size * 65u) / 100u) {
        int64_t *ch_data = (int64_t *)malloc((size_t)channels * (size_t)n_frames * sizeof(int64_t));
        f2_buf = (uint8_t *)malloc(raw_size);
        if (ch_data && f2_buf) {
            int64_t *ch_bufs[HZA_MAX_CHANNELS];
            for (uint16_t c = 0u; c < channels; c++) {
                ch_bufs[c] = ch_data + (size_t)c * (size_t)n_frames;
            }
            for (uint32_t f = 0u; f < n_frames; f++) {
                const uint8_t *fp = raw_bytes + (size_t)f * (size_t)channels * 4u;
                for (uint16_t c = 0u; c < channels; c++) {
                    uint32_t u = rd_le32(fp + (size_t)c * 4u);
                    ch_bufs[c][f] = (int64_t)f32_to_ordered_i32(u);
                }
            }
            size_t f2_len = raw_size;
            int f2_rc = encode_int_subblocked_payload(
                ch_bufs, channels, n_frames,
                f2_buf, raw_size, &f2_len,
                wx_buf, scratch_u, best_u
            );
            if (f2_rc == HZA_OK && f2_len < win_len) {
                win_mode = HZA_BMODE_FLOAT_F2;
                win_len = f2_len;
                win_src = f2_buf;
            }
        }
        free(ch_data);
    }

    write_block_header(out_buf, sample_fmt, win_mode, channels, n_frames, sample_rate);
    memcpy(out_buf + HZA_BLK_HDR_BYTES, win_src, win_len);
    *out_len = HZA_BLK_HDR_BYTES + win_len;

    free(f1_buf);
    free(f2_buf);
    free(wx_buf);
    free(scratch_u);
    free(best_u);
    return HZA_OK;
}

HZA_EXPORT int hza_decode_block_c11(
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
    if (!in_buf || !out_frames || !out_channels || !out_sample_fmt || !out_raw_len) {
        return HZA_ERR_PARAM;
    }
    if (in_len < HZA_BLK_HDR_BYTES) {
        return HZA_ERR_CORRUPT;
    }
    if (in_buf[0] != HZA_BLK_MAGIC0 || in_buf[1] != HZA_BLK_MAGIC1 ||
        in_buf[2] != HZA_BLK_MAGIC2 || in_buf[3] != HZA_BLK_MAGIC3) {
        return HZA_ERR_CORRUPT;
    }

    uint8_t sample_fmt = in_buf[4];
    uint8_t block_mode = in_buf[5];
    uint16_t channels = rd_le16(in_buf + 6);
    uint32_t n_frames = rd_le32(in_buf + 8);

    size_t bps = hza_bytes_per_sample(sample_fmt);
    if (bps == 0u || channels == 0u || channels > HZA_MAX_CHANNELS) {
        return HZA_ERR_CORRUPT;
    }

    if (n_frames > 0u && (size_t)n_frames > (SIZE_MAX / ((size_t)channels * bps))) {
        return HZA_ERR_CORRUPT;
    }
    size_t raw_size = (size_t)n_frames * (size_t)channels * bps;

    *out_frames = n_frames;
    *out_channels = channels;
    *out_sample_fmt = sample_fmt;
    *out_raw_len = raw_size;

    if (n_frames == 0u) {
        return HZA_OK;
    }
    if (!out_raw_bytes || out_raw_cap < raw_size) {
        return HZA_ERR_CAP;
    }

    const uint8_t *payload = in_buf + HZA_BLK_HDR_BYTES;
    size_t payload_len = in_len - HZA_BLK_HDR_BYTES;

    if (block_mode == HZA_BMODE_RAW) {
        if (payload_len != raw_size) {
            return HZA_ERR_CORRUPT;
        }
        memcpy(out_raw_bytes, payload, raw_size);
        return HZA_OK;
    }

    uint32_t max_sub = (n_frames < HZA_SUBBLOCK_FRAMES) ? n_frames : HZA_SUBBLOCK_FRAMES;
    uint64_t *scratch_u = (uint64_t *)malloc((size_t)max_sub * sizeof(uint64_t));
    if (!scratch_u) {
        return HZA_ERR_MEM;
    }

    if (block_mode == HZA_BMODE_FLOAT_F1) {
        if (sample_fmt != HZA_FMT_FLOAT32) {
            free(scratch_u);
            return HZA_ERR_CORRUPT;
        }
        int64_t *q_sub_data = (int64_t *)malloc((size_t)channels * (size_t)max_sub * sizeof(int64_t));
        if (!q_sub_data) {
            free(scratch_u);
            return HZA_ERR_MEM;
        }
        int64_t *q_sub[HZA_MAX_CHANNELS];
        for (uint16_t c = 0u; c < channels; c++) {
            q_sub[c] = q_sub_data + (size_t)c * (size_t)max_sub;
        }
        int rc = decode_float_f1_payload(
            payload, payload_len, n_frames, channels,
            q_sub, scratch_u, out_raw_bytes
        );
        free(q_sub_data);
        free(scratch_u);
        return rc;
    }

    int64_t *ch_data = (int64_t *)malloc((size_t)channels * (size_t)n_frames * sizeof(int64_t));
    if (!ch_data) {
        free(scratch_u);
        return HZA_ERR_MEM;
    }
    int64_t *ch_bufs[HZA_MAX_CHANNELS];
    for (uint16_t c = 0u; c < channels; c++) {
        ch_bufs[c] = ch_data + (size_t)c * (size_t)n_frames;
    }

    if (block_mode == HZA_BMODE_INT_LPC) {
        if (sample_fmt == HZA_FMT_FLOAT32) {
            free(ch_data); free(scratch_u);
            return HZA_ERR_CORRUPT;
        }
        int rc = decode_int_subblocked_payload(payload, payload_len, channels, n_frames, ch_bufs, scratch_u);
        if (rc == HZA_OK) {
            if (sample_fmt == HZA_FMT_PCM16) {
                for (uint32_t f = 0u; f < n_frames; f++) {
                    uint8_t *fp = out_raw_bytes + (size_t)f * (size_t)channels * 2u;
                    for (uint16_t c = 0u; c < channels; c++) {
                        int64_t v = ch_bufs[c][f];
                        if (v < -32768 || v > 32767) { rc = HZA_ERR_CORRUPT; break; }
                        wr_le16(fp + (size_t)c * 2u, (uint16_t)(int16_t)v);
                    }
                    if (rc != HZA_OK) break;
                }
            } else if (sample_fmt == HZA_FMT_PCM24) {
                for (uint32_t f = 0u; f < n_frames; f++) {
                    uint8_t *fp = out_raw_bytes + (size_t)f * (size_t)channels * 3u;
                    for (uint16_t c = 0u; c < channels; c++) {
                        int64_t v = ch_bufs[c][f];
                        if (v < -8388608 || v > 8388607) { rc = HZA_ERR_CORRUPT; break; }
                        uint32_t u = (uint32_t)(int32_t)v;
                        uint8_t *p = fp + (size_t)c * 3u;
                        p[0] = (uint8_t)(u & 0xFFu);
                        p[1] = (uint8_t)((u >> 8) & 0xFFu);
                        p[2] = (uint8_t)((u >> 16) & 0xFFu);
                    }
                    if (rc != HZA_OK) break;
                }
            } else { /* HZA_FMT_PCM32 */
                for (uint32_t f = 0u; f < n_frames; f++) {
                    uint8_t *fp = out_raw_bytes + (size_t)f * (size_t)channels * 4u;
                    for (uint16_t c = 0u; c < channels; c++) {
                        int64_t v = ch_bufs[c][f];
                        if (v < (int64_t)INT32_MIN || v > (int64_t)INT32_MAX) { rc = HZA_ERR_CORRUPT; break; }
                        wr_le32(fp + (size_t)c * 4u, (uint32_t)(int32_t)v);
                    }
                    if (rc != HZA_OK) break;
                }
            }
        }
        free(ch_data);
        free(scratch_u);
        return rc;
    }

    if (block_mode == HZA_BMODE_FLOAT_F2) {
        if (sample_fmt != HZA_FMT_FLOAT32) {
            free(ch_data); free(scratch_u);
            return HZA_ERR_CORRUPT;
        }
        int rc = decode_int_subblocked_payload(payload, payload_len, channels, n_frames, ch_bufs, scratch_u);
        if (rc == HZA_OK) {
            for (uint32_t f = 0u; f < n_frames; f++) {
                uint8_t *fp = out_raw_bytes + (size_t)f * (size_t)channels * 4u;
                for (uint16_t c = 0u; c < channels; c++) {
                    int64_t v = ch_bufs[c][f];
                    if (v < (int64_t)INT32_MIN || v > (int64_t)INT32_MAX) { rc = HZA_ERR_CORRUPT; break; }
                    wr_le32(fp + (size_t)c * 4u, ordered_i32_to_f32((int32_t)v));
                }
                if (rc != HZA_OK) break;
            }
        }
        free(ch_data);
        free(scratch_u);
        return rc;
    }

    free(ch_data);
    free(scratch_u);
    return HZA_ERR_CORRUPT;
}
