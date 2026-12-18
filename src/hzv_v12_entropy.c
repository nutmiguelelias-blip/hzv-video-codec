/*
 * hzv_v12_entropy.c - Lossless C11 Range Coder + CRC-32 + Band Compactor for HZV v1.2.0 (HZV2).
 *
 * Implements:
 *  - Division-free 32-bit binary range coder (12-bit adaptive probabilities, carry-safe)
 *  - 6-tier coding (T0..T5) with spatio-temporal context
 *  - MV coding ([-16,+15]^2) with deduplicated {(0,0), W, N, T} candidates + median3 residual
 *  - DC coding with auto-selected MED 2D (I-frames) vs temporal is_eq_T + residual (P-frames)
 *  - 4-subband active mask + FP16 scale MTF-32 / delta coding
 *  - 9-level deadzone AC coding (mag in {0..4}, sign emitted ONLY when mag > 0)
 *    with hierarchical 8x8 quadrant + 4x4 subblock zero skipping
 *  - IEEE 802.3 CRC-32 verification (first check on decode)
 */
#pragma STDC FP_CONTRACT OFF

#include "hzv_v12_entropy.h"
#include "hzv_bitpack_med.h"

#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Little-endian & integer helpers
 * ============================================================================ */

static inline void v12_put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t v12_get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline int32_t v12_iabs32(int32_t x) { return x < 0 ? -x : x; }
static inline int32_t v12_imin32(int32_t a, int32_t b) { return a < b ? a : b; }
static inline int32_t v12_imax32(int32_t a, int32_t b) { return a > b ? a : b; }

static inline int32_t v12_median3(int32_t a, int32_t b, int32_t c) {
    int32_t mn = v12_imin32(a, b);
    int32_t mx = v12_imax32(a, b);
    if (c < mn) return mn;
    if (c > mx) return mx;
    return c;
}

static inline int32_t v12_med2d(int32_t w, int32_t n, int32_t nw) {
    int32_t mn = v12_imin32(w, n);
    int32_t mx = v12_imax32(w, n);
    if (nw >= mx) return mn;
    if (nw <= mn) return mx;
    return w + n - nw;
}

static inline uint32_t v12_floor_log2_u32(uint32_t v) {
#if defined(__clang__) || defined(__GNUC__)
    return 31u - (uint32_t)__builtin_clz(v);
#else
    uint32_t r = 0u;
    while (v >>= 1) r++;
    return r;
#endif
}

/* ============================================================================
 * 2. Exact 2D-FWHT_256 sequency <-> natural index tables for 4 dyadic sub-bands
 * ============================================================================ */

static const uint32_t V12_SB_SZ[4] = { 3u, 12u, 48u, 192u };

static uint8_t  g_inv_seq16[16];
static uint8_t  g_b0_nat[3];
static uint8_t  g_b1_nat[12];
static uint8_t  g_b2_nat[48];
static uint8_t  g_b3_nat[192];
static uint32_t g_recip2_q16[18]; /* ((sum * g_recip2_q16[i]) >> 16) ~= (sum * 2) / (i + 2) */
static int      g_v12_tables_ready = 0;

static void v12_init_tables(void) {
    if (g_v12_tables_ready) return;
    hzv_crc32_init();

    /* Inverse of GPU seq_4b(u) = bitrev4(u) ^ (bitrev4(u) >> 1) */
    for (uint32_t u = 0u; u < 16u; u++) {
        uint32_t r = ((u & 1u) << 3) | ((u & 2u) << 1) | ((u & 4u) >> 1) | ((u & 8u) >> 3);
        uint32_t s = r ^ (r >> 1);
        g_inv_seq16[s] = (uint8_t)u;
    }

    /* B0: (0,1), (1,0), (1,1) -> 3 coeffs */
    g_b0_nat[0] = (uint8_t)(g_inv_seq16[0] * 16u + g_inv_seq16[1]);
    g_b0_nat[1] = (uint8_t)(g_inv_seq16[1] * 16u + g_inv_seq16[0]);
    g_b0_nat[2] = (uint8_t)(g_inv_seq16[1] * 16u + g_inv_seq16[1]);

    /* B1: 4x4 \ 2x2 -> 12 coeffs in raster (su, sv) order */
    uint32_t p1 = 0u;
    for (uint32_t su = 0u; su < 4u; su++) {
        for (uint32_t sv = 0u; sv < 4u; sv++) {
            if (su < 2u && sv < 2u) continue;
            g_b1_nat[p1++] = (uint8_t)(g_inv_seq16[su] * 16u + g_inv_seq16[sv]);
        }
    }

    /* B2: 3 directional 4x4 sub-blocks (LH, HL, HH) -> 48 coeffs */
    static const uint32_t b2_u0[3] = { 0u, 4u, 4u };
    static const uint32_t b2_v0[3] = { 4u, 0u, 4u };
    uint32_t p2 = 0u;
    for (uint32_t d = 0u; d < 3u; d++) {
        for (uint32_t r = 0u; r < 4u; r++) {
            for (uint32_t c = 0u; c < 4u; c++) {
                uint32_t su = b2_u0[d] + r;
                uint32_t sv = b2_v0[d] + c;
                g_b2_nat[p2++] = (uint8_t)(g_inv_seq16[su] * 16u + g_inv_seq16[sv]);
            }
        }
    }

    /* B3: 3 directional 8x8 quadrants (LH, HL, HH), each as 4 4x4 sub-blocks -> 192 coeffs */
    static const uint32_t b3_u0[3] = { 0u, 8u, 8u };
    static const uint32_t b3_v0[3] = { 8u, 0u, 8u };
    uint32_t p3 = 0u;
    for (uint32_t q = 0u; q < 3u; q++) {
        for (uint32_t sb = 0u; sb < 4u; sb++) {
            uint32_t sbu = b3_u0[q] + ((sb >> 1) * 4u);
            uint32_t sbv = b3_v0[q] + ((sb & 1u) * 4u);
            for (uint32_t r = 0u; r < 4u; r++) {
                for (uint32_t c = 0u; c < 4u; c++) {
                    uint32_t su = sbu + r;
                    uint32_t sv = sbv + c;
                    g_b3_nat[p3++] = (uint8_t)(g_inv_seq16[su] * 16u + g_inv_seq16[sv]);
                }
            }
        }
    }

    for (uint32_t i = 0u; i < 18u; i++) {
        g_recip2_q16[i] = (2u * 65536u + (i + 2u) / 2u) / (i + 2u);
    }

    g_v12_tables_ready = 1;
}

/* ============================================================================
 * 3. Scene-cut 64-bin normalized L1 histogram distance (Y_orig[t] vs Y_orig[t-1])
 * ============================================================================ */

HZV_V12_EXPORT float hzv_v12_hist64_l1(
    const uint8_t *y_cur,
    const uint8_t *y_prev,
    size_t n_pixels
) {
    if (!y_cur || !y_prev || n_pixels == 0u) return 0.0f;
    uint32_t hc[64];
    uint32_t hp[64];
    memset(hc, 0, sizeof(hc));
    memset(hp, 0, sizeof(hp));

    for (size_t i = 0u; i < n_pixels; i++) {
        hc[y_cur[i] >> 2]++;
        hp[y_prev[i] >> 2]++;
    }

    uint64_t l1 = 0u;
    for (int b = 0; b < 64; b++) {
        int64_t d = (int64_t)hc[b] - (int64_t)hp[b];
        l1 += (uint64_t)(d < 0 ? -d : d);
    }
    return (float)((double)l1 / (double)n_pixels);
}

/* ============================================================================
 * 4. Frame compact / expand helpers (GPU dense buffers <-> band-compacted arrays)
 * ============================================================================ */

HZV_V12_EXPORT int32_t hzv_v12_compact_frame(
    uint32_t nt,
    const uint8_t  *sb_mask,
    const uint16_t *scales_fp16,
    const uint8_t  *ac_sym,
    uint16_t *b0_scales, uint8_t *b0_syms,
    uint16_t *b1_scales, uint8_t *b1_syms,
    uint16_t *b2_scales, uint8_t *b2_syms,
    uint16_t *b3_scales, uint8_t *b3_syms,
    uint32_t out_counts[4]
) {
    if (!sb_mask || !scales_fp16 || !ac_sym || !out_counts) return HZV_V12_ERR_PARAM;
    v12_init_tables();

    uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
    for (uint32_t t = 0u; t < nt; t++) {
        uint8_t m = sb_mask[t];
        if (m == 0u) continue;
        const uint16_t *sc = scales_fp16 + (size_t)t * 4u;
        const uint8_t  *sy = ac_sym + (size_t)t * 256u;

        if (m & 1u) {
            b0_scales[c0] = sc[0];
            uint8_t *dst = b0_syms + (size_t)c0 * 3u;
            for (uint32_t j = 0u; j < 3u; j++) dst[j] = sy[g_b0_nat[j]];
            c0++;
        }
        if (m & 2u) {
            b1_scales[c1] = sc[1];
            uint8_t *dst = b1_syms + (size_t)c1 * 12u;
            for (uint32_t j = 0u; j < 12u; j++) dst[j] = sy[g_b1_nat[j]];
            c1++;
        }
        if (m & 4u) {
            b2_scales[c2] = sc[2];
            uint8_t *dst = b2_syms + (size_t)c2 * 48u;
            for (uint32_t j = 0u; j < 48u; j++) dst[j] = sy[g_b2_nat[j]];
            c2++;
        }
        if (m & 8u) {
            b3_scales[c3] = sc[3];
            uint8_t *dst = b3_syms + (size_t)c3 * 192u;
            for (uint32_t j = 0u; j < 192u; j++) dst[j] = sy[g_b3_nat[j]];
            c3++;
        }
    }

    out_counts[0] = c0;
    out_counts[1] = c1;
    out_counts[2] = c2;
    out_counts[3] = c3;
    return HZV_V12_OK;
}

HZV_V12_EXPORT int32_t hzv_v12_expand_frame(
    uint32_t nt,
    const uint8_t  *sb_mask,
    const uint16_t *b0_scales, const uint8_t *b0_syms,
    const uint16_t *b1_scales, const uint8_t *b1_syms,
    const uint16_t *b2_scales, const uint8_t *b2_syms,
    const uint16_t *b3_scales, const uint8_t *b3_syms,
    uint32_t io_offsets[4],
    uint16_t *scales_fp16_out,
    uint8_t  *ac_sym_out
) {
    if (!sb_mask || !io_offsets || !scales_fp16_out || !ac_sym_out) return HZV_V12_ERR_PARAM;
    v12_init_tables();

    uint32_t o0 = io_offsets[0];
    uint32_t o1 = io_offsets[1];
    uint32_t o2 = io_offsets[2];
    uint32_t o3 = io_offsets[3];

    for (uint32_t t = 0u; t < nt; t++) {
        uint8_t m = sb_mask[t];
        uint16_t *sc = scales_fp16_out + (size_t)t * 4u;
        if (m == 0u) {
            sc[0] = 0u; sc[1] = 0u; sc[2] = 0u; sc[3] = 0u;
            continue;
        }
        uint8_t *sy = ac_sym_out + (size_t)t * 256u;
        sc[0] = 0u; sc[1] = 0u; sc[2] = 0u; sc[3] = 0u;

        if (m & 1u) {
            sc[0] = b0_scales[o0];
            const uint8_t *src = b0_syms + (size_t)o0 * 3u;
            for (uint32_t j = 0u; j < 3u; j++) sy[g_b0_nat[j]] = src[j];
            o0++;
        }
        if (m & 2u) {
            sc[1] = b1_scales[o1];
            const uint8_t *src = b1_syms + (size_t)o1 * 12u;
            for (uint32_t j = 0u; j < 12u; j++) sy[g_b1_nat[j]] = src[j];
            o1++;
        }
        if (m & 4u) {
            sc[2] = b2_scales[o2];
            const uint8_t *src = b2_syms + (size_t)o2 * 48u;
            for (uint32_t j = 0u; j < 48u; j++) sy[g_b2_nat[j]] = src[j];
            o2++;
        }
        if (m & 8u) {
            sc[3] = b3_scales[o3];
            const uint8_t *src = b3_syms + (size_t)o3 * 192u;
            for (uint32_t j = 0u; j < 192u; j++) sy[g_b3_nat[j]] = src[j];
            o3++;
        }
    }

    io_offsets[0] = o0;
    io_offsets[1] = o1;
    io_offsets[2] = o2;
    io_offsets[3] = o3;
    return HZV_V12_OK;
}

/* ============================================================================
 * 5. Binary Range Coder 32-bit (division-free, 12-bit probs, carry-safe)
 * ============================================================================ */

#define RC_PROB_BITS 12u
#define RC_PROB_INIT 2048u
#define RC_TOP       (1u << 24)

typedef struct {
    uint8_t *buf;
    uint32_t pos;
    uint32_t cap;
    uint64_t low;
    uint32_t range;
    uint32_t cache_size;
    uint8_t  cache;
    int      overflow;
} RcEnc;

typedef struct {
    const uint8_t *buf;
    uint32_t pos;
    uint32_t len;
    uint32_t range;
    uint32_t code;
} RcDec;

static inline void rc_enc_init(RcEnc *rc, uint8_t *buf, uint32_t cap) {
    rc->buf = buf;
    rc->pos = 0u;
    rc->cap = cap;
    rc->low = 0u;
    rc->range = 0xFFFFFFFFu;
    rc->cache_size = 1u;
    rc->cache = 0u;
    rc->overflow = 0;
}

static inline void rc_enc_shift_low(RcEnc *rc) {
    if ((uint32_t)rc->low < 0xFF000000u || (rc->low >> 32) != 0u) {
        uint8_t temp = rc->cache;
        uint8_t carry = (uint8_t)(rc->low >> 32);
        do {
            if (rc->pos < rc->cap) {
                rc->buf[rc->pos] = (uint8_t)(temp + carry);
            } else {
                rc->overflow = 1;
            }
            rc->pos++;
            temp = 0xFFu;
        } while (--rc->cache_size != 0u);
        rc->cache = (uint8_t)((uint32_t)rc->low >> 24);
    }
    rc->cache_size++;
    rc->low = (uint64_t)((uint32_t)rc->low << 8);
}

static inline void rc_enc_bit(RcEnc *rc, uint16_t *prob, uint32_t bit, uint32_t shift) {
    uint32_t p = *prob;
    uint32_t bound = (rc->range >> RC_PROB_BITS) * p;
    if (bit == 0u) {
        rc->range = bound;
        *prob = (uint16_t)(p + ((4096u - p + (1u << (shift - 1u)) - 1u) >> shift));
    } else {
        rc->low += bound;
        rc->range -= bound;
        *prob = (uint16_t)(p - ((p + (1u << (shift - 1u)) - 1u) >> shift));
    }
    if (rc->range < RC_TOP) {
        rc->range <<= 8;
        rc_enc_shift_low(rc);
    }
}

static inline void rc_enc_bypass(RcEnc *rc, uint32_t bit) {
    rc->range >>= 1;
    if (bit) rc->low += rc->range;
    if (rc->range < RC_TOP) {
        rc->range <<= 8;
        rc_enc_shift_low(rc);
    }
}

static inline void rc_enc_bypass_bits(RcEnc *rc, uint32_t val, uint32_t nbits) {
    for (int i = (int)nbits - 1; i >= 0; i--) {
        rc_enc_bypass(rc, (val >> i) & 1u);
    }
}

static inline uint32_t rc_enc_finish(RcEnc *rc) {
    for (int i = 0; i < 5; i++) rc_enc_shift_low(rc);
    return rc->pos;
}

static inline int rc_dec_init(RcDec *rc, const uint8_t *buf, uint32_t len) {
    if (len < 5u) return -1;
    rc->buf = buf;
    rc->len = len;
    rc->range = 0xFFFFFFFFu;
    rc->code = ((uint32_t)buf[1] << 24)
             | ((uint32_t)buf[2] << 16)
             | ((uint32_t)buf[3] << 8)
             | ((uint32_t)buf[4]);
    rc->pos = 5u;
    return 0;
}

static inline uint32_t rc_dec_bit(RcDec *rc, uint16_t *prob, uint32_t shift) {
    uint32_t p = *prob;
    uint32_t bound = (rc->range >> RC_PROB_BITS) * p;
    uint32_t bit;
    if (rc->code < bound) {
        rc->range = bound;
        *prob = (uint16_t)(p + ((4096u - p + (1u << (shift - 1u)) - 1u) >> shift));
        bit = 0u;
    } else {
        rc->code -= bound;
        rc->range -= bound;
        *prob = (uint16_t)(p - ((p + (1u << (shift - 1u)) - 1u) >> shift));
        bit = 1u;
    }
    if (rc->range < RC_TOP) {
        rc->range <<= 8;
        rc->code = (rc->code << 8) | (rc->pos < rc->len ? (uint32_t)rc->buf[rc->pos++] : 0u);
    }
    return bit;
}

static inline uint32_t rc_dec_bypass(RcDec *rc) {
    rc->range >>= 1;
    uint32_t bit = 0u;
    if (rc->code >= rc->range) {
        rc->code -= rc->range;
        bit = 1u;
    }
    if (rc->range < RC_TOP) {
        rc->range <<= 8;
        rc->code = (rc->code << 8) | (rc->pos < rc->len ? (uint32_t)rc->buf[rc->pos++] : 0u);
    }
    return bit;
}

static inline uint32_t rc_dec_bypass_bits(RcDec *rc, uint32_t nbits) {
    uint32_t v = 0u;
    for (uint32_t i = 0u; i < nbits; i++) v = (v << 1) | rc_dec_bypass(rc);
    return v;
}

static inline void probs_init(uint16_t *p, size_t n) {
    for (size_t i = 0u; i < n; i++) p[i] = RC_PROB_INIT;
}

static inline void rc_enc_tree(RcEnc *rc, uint16_t *probs, uint32_t nbits, uint32_t sym, uint32_t shift) {
    uint32_t m = 1u;
    for (int i = (int)nbits - 1; i >= 0; i--) {
        uint32_t bit = (sym >> i) & 1u;
        rc_enc_bit(rc, &probs[m], bit, shift);
        m = (m << 1) | bit;
    }
}

static inline uint32_t rc_dec_tree(RcDec *rc, uint16_t *probs, uint32_t nbits, uint32_t shift) {
    uint32_t m = 1u;
    for (uint32_t i = 0u; i < nbits; i++) {
        uint32_t bit = rc_dec_bit(rc, &probs[m], shift);
        m = (m << 1) | bit;
    }
    return m - (1u << nbits);
}

/* ============================================================================
 * 6. Signed integer coder (exact 0..7 + exp classes 8..20)
 * ============================================================================ */

#define INT_MAX_SYM 20u

typedef struct {
    uint16_t sym_p[INT_MAX_SYM];
    uint16_t msb_p[13];
    uint16_t lsb_p;
} IntCtx;

static void int_ctx_init(IntCtx *c, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        probs_init(c[i].sym_p, INT_MAX_SYM);
        probs_init(c[i].msb_p, 13u);
        c[i].lsb_p = RC_PROB_INIT;
    }
}

static inline void rc_enc_signed_int(RcEnc *rc, IntCtx *ctx, uint16_t *sgn_prob, int32_t val, uint32_t shift) {
    uint32_t av = (uint32_t)v12_iabs32(val);
    uint32_t sym;
    if (av < 8u) {
        sym = av;
    } else {
        uint32_t b = v12_floor_log2_u32(av);
        sym = 8u + (b - 3u);
        if (sym > INT_MAX_SYM) sym = INT_MAX_SYM;
    }
    for (uint32_t k = 0u; k < sym; k++) rc_enc_bit(rc, &ctx->sym_p[k], 1u, shift);
    if (sym < INT_MAX_SYM) rc_enc_bit(rc, &ctx->sym_p[sym], 0u, shift);

    if (av > 0u) {
        uint32_t neg = (val < 0) ? 1u : 0u;
        if (sgn_prob) rc_enc_bit(rc, sgn_prob, neg, shift);
        else          rc_enc_bypass(rc, neg);

        if (sym >= 8u) {
            uint32_t nbits = sym - 5u;
            uint32_t rem = av - (1u << nbits);
            uint32_t top_bit = (rem >> (nbits - 1u)) & 1u;
            rc_enc_bit(rc, &ctx->msb_p[sym - 8u], top_bit, shift);
            if (nbits > 2u) rc_enc_bypass_bits(rc, rem >> 1, nbits - 2u);
            rc_enc_bit(rc, &ctx->lsb_p, rem & 1u, shift);
        }
    }
}

static inline int32_t rc_dec_signed_int(RcDec *rc, IntCtx *ctx, uint16_t *sgn_prob, uint32_t shift) {
    uint32_t sym = 0u;
    while (sym < INT_MAX_SYM && rc_dec_bit(rc, &ctx->sym_p[sym], shift) != 0u) sym++;
    if (sym == 0u) return 0;
    uint32_t neg = sgn_prob ? rc_dec_bit(rc, sgn_prob, shift) : rc_dec_bypass(rc);
    uint32_t av;
    if (sym < 8u) {
        av = sym;
    } else {
        uint32_t nbits = sym - 5u;
        uint32_t top_bit = rc_dec_bit(rc, &ctx->msb_p[sym - 8u], shift);
        uint32_t mid = (nbits > 2u) ? rc_dec_bypass_bits(rc, nbits - 2u) : 0u;
        uint32_t lsb = rc_dec_bit(rc, &ctx->lsb_p, shift);
        av = (1u << nbits) | (top_bit << (nbits - 1u)) | (mid << 1) | lsb;
    }
    return neg ? -(int32_t)av : (int32_t)av;
}

/* ============================================================================
 * 7. Sub-stream 0: TIERS (0..5) with (W, N, T_bin, is_iframe) context
 * ============================================================================ */

static inline uint32_t tier_tbin(uint32_t t) {
    return (t == 0u) ? 0u : ((t <= 2u) ? 1u : 2u);
}

static int encode_tiers_v12(
    uint32_t n_frames, uint32_t ny, uint32_t nx,
    const uint8_t *tiers,
    uint8_t *out, uint32_t cap,
    uint32_t *out_bytes
) {
    RcEnc rc;
    rc_enc_init(&rc, out, cap);
    uint16_t probs[216][5];
    probs_init(&probs[0][0], 216u * 5u);

    uint32_t fstride = ny * nx;
    for (uint32_t f = 0u; f < n_frames; f++) {
        const uint8_t *cur_f = tiers + (size_t)f * fstride;
        const uint8_t *prv_f = (f > 0u) ? (tiers + (size_t)(f - 1u) * fstride) : NULL;
        uint32_t is_i = (f == 0u) ? 1u : 0u;
        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t row = y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t t = cur_f[row + x];
                if (t > 5u) return HZV_V12_ERR_PARAM;

                uint32_t w  = (x > 0u) ? cur_f[row + x - 1u] : 0u;
                uint32_t n  = (y > 0u) ? cur_f[row - nx + x] : 0u;
                uint32_t tb = prv_f ? tier_tbin(prv_f[row + x]) : 0u;
                uint32_t ctx = ((w * 6u + n) * 3u + tb) * 2u + is_i;

                for (uint32_t k = 0u; k < 5u; k++) {
                    if (t == k) {
                        rc_enc_bit(&rc, &probs[ctx][k], 0u, 5u);
                        break;
                    }
                    rc_enc_bit(&rc, &probs[ctx][k], 1u, 5u);
                }
            }
        }
    }

    *out_bytes = rc_enc_finish(&rc);
    return rc.overflow ? HZV_V12_ERR_BUFFER : HZV_V12_OK;
}

static int decode_tiers_v12(
    uint32_t n_frames, uint32_t ny, uint32_t nx,
    const uint8_t *in, uint32_t in_len,
    uint8_t *tiers
) {
    RcDec rc;
    if (rc_dec_init(&rc, in, in_len) != 0) return HZV_V12_ERR_FORMAT;
    uint16_t probs[216][5];
    probs_init(&probs[0][0], 216u * 5u);

    uint32_t fstride = ny * nx;
    for (uint32_t f = 0u; f < n_frames; f++) {
        uint8_t *cur_f = tiers + (size_t)f * fstride;
        const uint8_t *prv_f = (f > 0u) ? (tiers + (size_t)(f - 1u) * fstride) : NULL;
        uint32_t is_i = (f == 0u) ? 1u : 0u;
        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t row = y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t w  = (x > 0u) ? cur_f[row + x - 1u] : 0u;
                uint32_t n  = (y > 0u) ? cur_f[row - nx + x] : 0u;
                uint32_t tb = prv_f ? tier_tbin(prv_f[row + x]) : 0u;
                uint32_t ctx = ((w * 6u + n) * 3u + tb) * 2u + is_i;

                uint32_t t = 0u;
                while (t < 5u && rc_dec_bit(&rc, &probs[ctx][t], 5u) != 0u) t++;
                cur_f[row + x] = (uint8_t)t;
            }
        }
    }
    return HZV_V12_OK;
}

/* ============================================================================
 * 8. Sub-stream 1: MVs (mv_dx, mv_dy in [-16, +15])
 * ============================================================================ */

static int encode_mvs_v12(
    uint32_t n_frames, uint32_t ny, uint32_t nx,
    const uint8_t *tiers,
    const int8_t *mv_dx, const int8_t *mv_dy,
    uint8_t *out, uint32_t cap,
    uint32_t *out_bytes
) {
    RcEnc rc;
    rc_enc_init(&rc, out, cap);

    uint16_t p_frame_mv = RC_PROB_INIT;
    uint16_t p_mode[32][4];
    probs_init(&p_mode[0][0], 32u * 4u);

    IntCtx ctx_dx[4], ctx_dy[4];
    uint16_t sgn_dx[4], sgn_dy[4];
    int_ctx_init(ctx_dx, 4u);
    int_ctx_init(ctx_dy, 4u);
    probs_init(sgn_dx, 4u);
    probs_init(sgn_dy, 4u);

    uint32_t fstride = ny * nx;
    for (uint32_t f = 0u; f < n_frames; f++) {
        const uint8_t *tf  = tiers + (size_t)f * fstride;
        const int8_t  *xf  = mv_dx + (size_t)f * fstride;
        const int8_t  *yf  = mv_dy + (size_t)f * fstride;
        const int8_t  *pxf = (f > 0u) ? (mv_dx + (size_t)(f - 1u) * fstride) : NULL;
        const int8_t  *pyf = (f > 0u) ? (mv_dy + (size_t)(f - 1u) * fstride) : NULL;

        uint32_t has_mv = 0u;
        for (uint32_t i = 0u; i < fstride; i++) {
            if (xf[i] != 0 || yf[i] != 0) { has_mv = 1u; break; }
        }
        rc_enc_bit(&rc, &p_frame_mv, has_mv, 4u);
        if (!has_mv) continue;

        uint32_t any_t0 = 0u;
        for (uint32_t i = 0u; i < fstride; i++) {
            if (tf[i] == 0u && (xf[i] != 0 || yf[i] != 0)) { any_t0 = 1u; break; }
        }
        rc_enc_bypass(&rc, any_t0);

        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t row = y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t t = tf[row + x];
                if (t == 0u && !any_t0) continue;

                int32_t dx = xf[row + x];
                int32_t dy = yf[row + x];
                int32_t wx = (x > 0u) ? xf[row + x - 1u] : 0;
                int32_t wy = (x > 0u) ? yf[row + x - 1u] : 0;
                int32_t nxv = (y > 0u) ? xf[row - nx + x] : 0;
                int32_t nyv = (y > 0u) ? yf[row - nx + x] : 0;
                int32_t tx = pxf ? pxf[row + x] : 0;
                int32_t ty = pyf ? pyf[row + x] : 0;

                uint32_t wz = (wx == 0 && wy == 0) ? 1u : 0u;
                uint32_t nz = (nxv == 0 && nyv == 0) ? 1u : 0u;
                uint32_t tz = (tx == 0 && ty == 0) ? 1u : 0u;
                uint32_t t_idx = (t == 0u) ? 0u : ((t <= 4u) ? (t - 1u) : 3u);
                uint32_t mctx = ((wz << 2) | (nz << 1) | tz) * 4u + t_idx;

                if (dx == 0 && dy == 0) {
                    rc_enc_bit(&rc, &p_mode[mctx][0], 0u, 5u);
                    continue;
                }
                rc_enc_bit(&rc, &p_mode[mctx][0], 1u, 5u);

                if (!wz) {
                    if (dx == wx && dy == wy) {
                        rc_enc_bit(&rc, &p_mode[mctx][1], 0u, 5u);
                        continue;
                    }
                    rc_enc_bit(&rc, &p_mode[mctx][1], 1u, 5u);
                }

                if ((!nz) && !(nxv == wx && nyv == wy)) {
                    if (dx == nxv && dy == nyv) {
                        rc_enc_bit(&rc, &p_mode[mctx][2], 0u, 5u);
                        continue;
                    }
                    rc_enc_bit(&rc, &p_mode[mctx][2], 1u, 5u);
                }

                if ((!tz) && !(tx == wx && ty == wy) && !(tx == nxv && ty == nyv)) {
                    if (dx == tx && dy == ty) {
                        rc_enc_bit(&rc, &p_mode[mctx][3], 0u, 5u);
                        continue;
                    }
                    rc_enc_bit(&rc, &p_mode[mctx][3], 1u, 5u);
                }

                int32_t pred_x = v12_median3(wx, nxv, tx);
                int32_t pred_y = v12_median3(wy, nyv, ty);
                uint32_t rctx_x = ((wx == nxv) ? 2u : 0u) | ((wx == tx) ? 1u : 0u);
                uint32_t rctx_y = ((wy == nyv) ? 2u : 0u) | ((wy == ty) ? 1u : 0u);
                rc_enc_signed_int(&rc, &ctx_dx[rctx_x], &sgn_dx[rctx_x], dx - pred_x, 5u);
                rc_enc_signed_int(&rc, &ctx_dy[rctx_y], &sgn_dy[rctx_y], dy - pred_y, 5u);
            }
        }
    }

    *out_bytes = rc_enc_finish(&rc);
    return rc.overflow ? HZV_V12_ERR_BUFFER : HZV_V12_OK;
}

static int decode_mvs_v12(
    uint32_t n_frames, uint32_t ny, uint32_t nx,
    const uint8_t *tiers,
    const uint8_t *in, uint32_t in_len,
    int8_t *mv_dx, int8_t *mv_dy
) {
    RcDec rc;
    if (rc_dec_init(&rc, in, in_len) != 0) return HZV_V12_ERR_FORMAT;

    uint16_t p_frame_mv = RC_PROB_INIT;
    uint16_t p_mode[32][4];
    probs_init(&p_mode[0][0], 32u * 4u);

    IntCtx ctx_dx[4], ctx_dy[4];
    uint16_t sgn_dx[4], sgn_dy[4];
    int_ctx_init(ctx_dx, 4u);
    int_ctx_init(ctx_dy, 4u);
    probs_init(sgn_dx, 4u);
    probs_init(sgn_dy, 4u);

    uint32_t fstride = ny * nx;
    for (uint32_t f = 0u; f < n_frames; f++) {
        const uint8_t *tf  = tiers + (size_t)f * fstride;
        int8_t *xf = mv_dx + (size_t)f * fstride;
        int8_t *yf = mv_dy + (size_t)f * fstride;
        const int8_t *pxf = (f > 0u) ? (mv_dx + (size_t)(f - 1u) * fstride) : NULL;
        const int8_t *pyf = (f > 0u) ? (mv_dy + (size_t)(f - 1u) * fstride) : NULL;

        uint32_t has_mv = rc_dec_bit(&rc, &p_frame_mv, 4u);
        if (!has_mv) {
            memset(xf, 0, fstride);
            memset(yf, 0, fstride);
            continue;
        }
        uint32_t any_t0 = rc_dec_bypass(&rc);

        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t row = y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t t = tf[row + x];
                if (t == 0u && !any_t0) {
                    xf[row + x] = 0;
                    yf[row + x] = 0;
                    continue;
                }

                int32_t wx = (x > 0u) ? xf[row + x - 1u] : 0;
                int32_t wy = (x > 0u) ? yf[row + x - 1u] : 0;
                int32_t nxv = (y > 0u) ? xf[row - nx + x] : 0;
                int32_t nyv = (y > 0u) ? yf[row - nx + x] : 0;
                int32_t tx = pxf ? pxf[row + x] : 0;
                int32_t ty = pyf ? pyf[row + x] : 0;

                uint32_t wz = (wx == 0 && wy == 0) ? 1u : 0u;
                uint32_t nz = (nxv == 0 && nyv == 0) ? 1u : 0u;
                uint32_t tz = (tx == 0 && ty == 0) ? 1u : 0u;
                uint32_t t_idx = (t == 0u) ? 0u : ((t <= 4u) ? (t - 1u) : 3u);
                uint32_t mctx = ((wz << 2) | (nz << 1) | tz) * 4u + t_idx;

                if (rc_dec_bit(&rc, &p_mode[mctx][0], 5u) == 0u) {
                    xf[row + x] = 0; yf[row + x] = 0; continue;
                }
                if (!wz && rc_dec_bit(&rc, &p_mode[mctx][1], 5u) == 0u) {
                    xf[row + x] = (int8_t)wx; yf[row + x] = (int8_t)wy; continue;
                }
                if ((!nz) && !(nxv == wx && nyv == wy) && rc_dec_bit(&rc, &p_mode[mctx][2], 5u) == 0u) {
                    xf[row + x] = (int8_t)nxv; yf[row + x] = (int8_t)nyv; continue;
                }
                if ((!tz) && !(tx == wx && ty == wy) && !(tx == nxv && ty == nyv)
                    && rc_dec_bit(&rc, &p_mode[mctx][3], 5u) == 0u) {
                    xf[row + x] = (int8_t)tx; yf[row + x] = (int8_t)ty; continue;
                }

                int32_t pred_x = v12_median3(wx, nxv, tx);
                int32_t pred_y = v12_median3(wy, nyv, ty);
                uint32_t rctx_x = ((wx == nxv) ? 2u : 0u) | ((wx == tx) ? 1u : 0u);
                uint32_t rctx_y = ((wy == nyv) ? 2u : 0u) | ((wy == ty) ? 1u : 0u);
                int32_t rdx = rc_dec_signed_int(&rc, &ctx_dx[rctx_x], &sgn_dx[rctx_x], 5u);
                int32_t rdy = rc_dec_signed_int(&rc, &ctx_dy[rctx_y], &sgn_dy[rctx_y], 5u);
                xf[row + x] = (int8_t)(pred_x + rdx);
                yf[row + x] = (int8_t)(pred_y + rdy);
            }
        }
    }
    return HZV_V12_OK;
}

/* ============================================================================
 * 9. Sub-stream 2: DC_Q (int16) - MED 2D in I-frames, is_eq_T + residual in P
 * ============================================================================ */

static inline uint32_t dc_act_wn_bin(int32_t a) {
    if (a == 0)   return 0u;
    if (a < 4)    return 1u;
    if (a < 12)   return 2u;
    if (a < 32)   return 3u;
    if (a < 80)   return 4u;
    if (a < 200)  return 5u;
    return 6u;
}

static inline uint32_t dc_act_t_bin(int32_t a) {
    if (a == 0)  return 0u;
    if (a < 4)   return 1u;
    if (a < 16)  return 2u;
    if (a < 64)  return 3u;
    return 4u;
}

static inline uint32_t dc_sgn_state(int32_t v) {
    return (v < 0) ? 0u : ((v == 0) ? 1u : 2u);
}

static int encode_dc_v12(
    uint32_t n_frames, uint32_t ny, uint32_t nx,
    const uint8_t *tiers,
    const int8_t *mv_dx, const int8_t *mv_dy,
    const int16_t *dc_q,
    uint8_t *out, uint32_t cap,
    uint32_t *out_bytes
) {
    RcEnc rc;
    rc_enc_init(&rc, out, cap);

    IntCtx p_ctx[70];
    IntCtx i_ctx[6];
    uint16_t p_eq_t[16];
    uint16_t p_sgn[9];
    uint16_t i_sgn = RC_PROB_INIT;
    int_ctx_init(p_ctx, 70u);
    int_ctx_init(i_ctx, 6u);
    probs_init(p_eq_t, 16u);
    probs_init(p_sgn, 9u);

    uint32_t fstride = ny * nx;
    uint8_t *eq_row_prev = (uint8_t *)calloc(nx, 1u);
    uint8_t *eq_row_curr = (uint8_t *)calloc(nx, 1u);
    if (!eq_row_prev || !eq_row_curr) {
        free(eq_row_prev); free(eq_row_curr);
        return HZV_V12_ERR_BUFFER;
    }

    for (uint32_t f = 0u; f < n_frames; f++) {
        const uint8_t *tf  = tiers + (size_t)f * fstride;
        const uint8_t *ptf = (f > 0u) ? (tiers + (size_t)(f - 1u) * fstride) : NULL;
        const int8_t  *xf  = mv_dx + (size_t)f * fstride;
        const int8_t  *yf  = mv_dy + (size_t)f * fstride;
        const int16_t *df  = dc_q  + (size_t)f * fstride;
        const int16_t *pdf = (f > 0u) ? (dc_q + (size_t)(f - 1u) * fstride) : NULL;

        uint64_t sum_raw = 0u, sum_med = 0u;
        uint32_t any_t01 = 0u;
        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t row = y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                int32_t v = df[row + x];
                if (tf[row + x] < 2u) {
                    if (v != 0) any_t01 = 1u;
                    continue;
                }
                int32_t w  = (x > 0u) ? df[row + x - 1u] : 0;
                int32_t n  = (y > 0u) ? df[row - nx + x] : 0;
                int32_t nw = (x > 0u && y > 0u) ? df[row - nx + x - 1u] : 0;
                int32_t pr = (x == 0u && y == 0u) ? 0 : ((y == 0u) ? w : ((x == 0u) ? n : v12_med2d(w, n, nw)));
                sum_raw += (uint64_t)v12_iabs32(v);
                sum_med += (uint64_t)v12_iabs32(v - pr);
            }
        }
        uint32_t use_med = (sum_med * 10u < sum_raw * 9u) ? 1u : 0u;
        rc_enc_bypass(&rc, use_med);
        rc_enc_bypass(&rc, any_t01);

        memset(eq_row_prev, 0, nx);
        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t row = y * nx;
            uint32_t w_eq = 0u;
            for (uint32_t x = 0u; x < nx; x++) {
                if (tf[row + x] < 2u && !any_t01) {
                    eq_row_curr[x] = 0u;
                    w_eq = 0u;
                    continue;
                }
                int32_t v  = df[row + x];
                int32_t w  = (x > 0u) ? df[row + x - 1u] : 0;
                int32_t n  = (y > 0u) ? df[row - nx + x] : 0;
                int32_t nw = (x > 0u && y > 0u) ? df[row - nx + x - 1u] : 0;

                if (use_med) {
                    int32_t pr = (x == 0u && y == 0u) ? 0 : ((y == 0u) ? w : ((x == 0u) ? n : v12_med2d(w, n, nw)));
                    uint32_t ic = dc_act_wn_bin(v12_iabs32(w - n));
                    if (ic > 5u) ic = 5u;
                    rc_enc_signed_int(&rc, &i_ctx[ic], &i_sgn, v - pr, 4u);
                } else {
                    int32_t tprev = pdf ? pdf[row + x] : 0;
                    uint32_t t_act = (ptf && ptf[row + x] >= 2u) ? 1u : 0u;
                    uint32_t mv0 = (xf[row + x] == 0 && yf[row + x] == 0) ? 1u : 0u;
                    uint32_t n_eq = eq_row_prev[x];
                    uint32_t eq_ctx = (w_eq << 3) | (n_eq << 2) | (mv0 << 1) | t_act;
                    uint32_t is_eq = (v == tprev) ? 1u : 0u;
                    rc_enc_bit(&rc, &p_eq_t[eq_ctx], is_eq, 5u);
                    eq_row_curr[x] = (uint8_t)is_eq;
                    w_eq = is_eq;
                    if (is_eq) continue;

                    uint32_t awn = dc_act_wn_bin(v12_iabs32(w) + v12_iabs32(n));
                    uint32_t at  = dc_act_t_bin(v12_iabs32(tprev));
                    uint32_t pc  = (awn * 5u + at) * 2u + mv0;
                    uint32_t sc  = dc_sgn_state(w) * 3u + dc_sgn_state(n);
                    rc_enc_signed_int(&rc, &p_ctx[pc], &p_sgn[sc], v, 5u);
                }
            }
            uint8_t *tmp = eq_row_prev; eq_row_prev = eq_row_curr; eq_row_curr = tmp;
        }
    }

    free(eq_row_prev);
    free(eq_row_curr);
    *out_bytes = rc_enc_finish(&rc);
    return rc.overflow ? HZV_V12_ERR_BUFFER : HZV_V12_OK;
}

static int decode_dc_v12(
    uint32_t n_frames, uint32_t ny, uint32_t nx,
    const uint8_t *tiers,
    const int8_t *mv_dx, const int8_t *mv_dy,
    const uint8_t *in, uint32_t in_len,
    int16_t *dc_q
) {
    RcDec rc;
    if (rc_dec_init(&rc, in, in_len) != 0) return HZV_V12_ERR_FORMAT;

    IntCtx p_ctx[70];
    IntCtx i_ctx[6];
    uint16_t p_eq_t[16];
    uint16_t p_sgn[9];
    uint16_t i_sgn = RC_PROB_INIT;
    int_ctx_init(p_ctx, 70u);
    int_ctx_init(i_ctx, 6u);
    probs_init(p_eq_t, 16u);
    probs_init(p_sgn, 9u);

    uint32_t fstride = ny * nx;
    uint8_t *eq_row_prev = (uint8_t *)calloc(nx, 1u);
    uint8_t *eq_row_curr = (uint8_t *)calloc(nx, 1u);
    if (!eq_row_prev || !eq_row_curr) {
        free(eq_row_prev); free(eq_row_curr);
        return HZV_V12_ERR_BUFFER;
    }

    for (uint32_t f = 0u; f < n_frames; f++) {
        const uint8_t *tf  = tiers + (size_t)f * fstride;
        const uint8_t *ptf = (f > 0u) ? (tiers + (size_t)(f - 1u) * fstride) : NULL;
        const int8_t  *xf  = mv_dx + (size_t)f * fstride;
        const int8_t  *yf  = mv_dy + (size_t)f * fstride;
        int16_t *df = dc_q + (size_t)f * fstride;
        const int16_t *pdf = (f > 0u) ? (dc_q + (size_t)(f - 1u) * fstride) : NULL;

        uint32_t use_med = rc_dec_bypass(&rc);
        uint32_t any_t01 = rc_dec_bypass(&rc);

        memset(eq_row_prev, 0, nx);
        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t row = y * nx;
            uint32_t w_eq = 0u;
            for (uint32_t x = 0u; x < nx; x++) {
                if (tf[row + x] < 2u && !any_t01) {
                    df[row + x] = 0;
                    eq_row_curr[x] = 0u;
                    w_eq = 0u;
                    continue;
                }
                int32_t w  = (x > 0u) ? df[row + x - 1u] : 0;
                int32_t n  = (y > 0u) ? df[row - nx + x] : 0;
                int32_t nw = (x > 0u && y > 0u) ? df[row - nx + x - 1u] : 0;

                if (use_med) {
                    int32_t pr = (x == 0u && y == 0u) ? 0 : ((y == 0u) ? w : ((x == 0u) ? n : v12_med2d(w, n, nw)));
                    uint32_t ic = dc_act_wn_bin(v12_iabs32(w - n));
                    if (ic > 5u) ic = 5u;
                    int32_t r = rc_dec_signed_int(&rc, &i_ctx[ic], &i_sgn, 4u);
                    df[row + x] = (int16_t)(pr + r);
                } else {
                    int32_t tprev = pdf ? pdf[row + x] : 0;
                    uint32_t t_act = (ptf && ptf[row + x] >= 2u) ? 1u : 0u;
                    uint32_t mv0 = (xf[row + x] == 0 && yf[row + x] == 0) ? 1u : 0u;
                    uint32_t n_eq = eq_row_prev[x];
                    uint32_t eq_ctx = (w_eq << 3) | (n_eq << 2) | (mv0 << 1) | t_act;
                    uint32_t is_eq = rc_dec_bit(&rc, &p_eq_t[eq_ctx], 5u);
                    eq_row_curr[x] = (uint8_t)is_eq;
                    w_eq = is_eq;
                    if (is_eq) {
                        df[row + x] = (int16_t)tprev;
                        continue;
                    }
                    uint32_t awn = dc_act_wn_bin(v12_iabs32(w) + v12_iabs32(n));
                    uint32_t at  = dc_act_t_bin(v12_iabs32(tprev));
                    uint32_t pc  = (awn * 5u + at) * 2u + mv0;
                    uint32_t sc  = dc_sgn_state(w) * 3u + dc_sgn_state(n);
                    int32_t v = rc_dec_signed_int(&rc, &p_ctx[pc], &p_sgn[sc], 5u);
                    df[row + x] = (int16_t)v;
                }
            }
            uint8_t *tmp = eq_row_prev; eq_row_prev = eq_row_curr; eq_row_curr = tmp;
        }
    }

    free(eq_row_prev);
    free(eq_row_curr);
    return HZV_V12_OK;
}

/* ============================================================================
 * 10. Sub-stream 3: SB_MASK + SCALES_FP16 (4 sub-bands, MTF-32 + hi/lo split)
 * ============================================================================ */

typedef struct {
    IntCtx   dhi_ctx[2];
    uint16_t dhi_sgn[2];
    uint16_t mtf_hit_p[4];
    uint16_t mtf_idx_p[32];
    uint16_t lo_tree[256][128];
    uint16_t mtf[32];
    uint32_t mtf_len;
    uint32_t last_hit;
    uint32_t last_hi;
} ScaleModelV12;

static void scale_model_v12_init(ScaleModelV12 *m) {
    int_ctx_init(m->dhi_ctx, 2u);
    probs_init(m->dhi_sgn, 2u);
    probs_init(m->mtf_hit_p, 4u);
    probs_init(m->mtf_idx_p, 32u);
    probs_init(&m->lo_tree[0][0], 256u * 128u);
    m->mtf_len = 0u;
    m->last_hit = 0u;
    m->last_hi = 136u;
}

static inline int mtf32_find_promote(ScaleModelV12 *m, uint16_t sc) {
    for (uint32_t i = 0u; i < m->mtf_len; i++) {
        if (m->mtf[i] == sc) {
            for (uint32_t j = i; j > 0u; j--) m->mtf[j] = m->mtf[j - 1u];
            m->mtf[0] = sc;
            return (int)i;
        }
    }
    uint32_t lim = (m->mtf_len < 32u) ? m->mtf_len : 31u;
    for (uint32_t j = lim; j > 0u; j--) m->mtf[j] = m->mtf[j - 1u];
    m->mtf[0] = sc;
    if (m->mtf_len < 32u) m->mtf_len++;
    return -1;
}

static inline uint16_t mtf32_get_promote(ScaleModelV12 *m, uint32_t idx) {
    if (idx >= m->mtf_len) return 0u;
    uint16_t sc = m->mtf[idx];
    for (uint32_t j = idx; j > 0u; j--) m->mtf[j] = m->mtf[j - 1u];
    m->mtf[0] = sc;
    return sc;
}

static inline void mtf32_push(ScaleModelV12 *m, uint16_t sc) {
    uint32_t lim = (m->mtf_len < 32u) ? m->mtf_len : 31u;
    for (uint32_t j = lim; j > 0u; j--) m->mtf[j] = m->mtf[j - 1u];
    m->mtf[0] = sc;
    if (m->mtf_len < 32u) m->mtf_len++;
}

static int encode_sb_scales_v12(
    uint32_t n_frames, uint32_t ny, uint32_t nx,
    const uint8_t *tiers,
    const uint8_t *sb_mask,
    const uint32_t n_b[4],
    const uint16_t *b_scales[4],
    uint8_t *out, uint32_t cap,
    uint32_t *out_bytes
) {
    ScaleModelV12 *models = (ScaleModelV12 *)malloc(4u * sizeof(ScaleModelV12));
    uint32_t fstride = ny * nx;
    uint16_t *sgrid = (uint16_t *)calloc((size_t)n_frames * fstride * 4u, sizeof(uint16_t));
    if (!models || !sgrid) {
        free(models); free(sgrid);
        return HZV_V12_ERR_BUFFER;
    }
    for (int b = 0; b < 4; b++) scale_model_v12_init(&models[b]);

    RcEnc rc;
    rc_enc_init(&rc, out, cap);

    /* Probabilities for sub-band active bits: [tier_idx 0..2][band 0..2][wn_ctx 0..3] */
    uint16_t p_sb[3][3][4];
    probs_init(&p_sb[0][0][0], 3u * 3u * 4u);

    uint32_t idx_b[4] = {0u, 0u, 0u, 0u};

    for (uint32_t f = 0u; f < n_frames; f++) {
        const uint8_t *tf  = tiers + (size_t)f * fstride;
        const uint8_t *mf  = sb_mask + (size_t)f * fstride;
        const uint8_t *pmf = (f > 0u) ? (sb_mask + (size_t)(f - 1u) * fstride) : NULL;
        uint16_t *gf       = sgrid + (size_t)f * fstride * 4u;
        const uint16_t *pgf = (f > 0u) ? (sgrid + (size_t)(f - 1u) * fstride * 4u) : NULL;

        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t row = y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t t = tf[row + x];
                uint8_t  m = mf[row + x];
                if (t < 3u) {
                    if (m != 0u) { free(models); free(sgrid); return HZV_V12_ERR_PARAM; }
                    continue;
                }
                uint8_t wm = (x > 0u) ? mf[row + x - 1u] : 0u;
                uint8_t nm = (y > 0u) ? mf[row - nx + x] : 0u;
                uint32_t ti = t - 3u;

                if (t == 3u) {
                    if ((m & 12u) != 0u || (m & 3u) == 0u) { free(models); free(sgrid); return HZV_V12_ERR_PARAM; }
                    uint32_t c0 = ((wm & 1u) << 1) | (nm & 1u);
                    uint32_t b0 = m & 1u;
                    rc_enc_bit(&rc, &p_sb[0][0][c0], b0, 5u);
                    if (b0) {
                        uint32_t c1 = (((wm >> 1) & 1u) << 1) | ((nm >> 1) & 1u);
                        rc_enc_bit(&rc, &p_sb[0][1][c1], (m >> 1) & 1u, 5u);
                    }
                } else if (t == 4u) {
                    if ((m & 8u) != 0u || (m & 4u) == 0u) { free(models); free(sgrid); return HZV_V12_ERR_PARAM; }
                    for (uint32_t b = 0u; b < 2u; b++) {
                        uint32_t cb = (((wm >> b) & 1u) << 1) | ((nm >> b) & 1u);
                        rc_enc_bit(&rc, &p_sb[1][b][cb], (m >> b) & 1u, 5u);
                    }
                } else {
                    if ((m & 8u) == 0u) { free(models); free(sgrid); return HZV_V12_ERR_PARAM; }
                    for (uint32_t b = 0u; b < 3u; b++) {
                        uint32_t cb = (((wm >> b) & 1u) << 1) | ((nm >> b) & 1u);
                        rc_enc_bit(&rc, &p_sb[2][b][cb], (m >> b) & 1u, 5u);
                    }
                }
                (void)ti;

                for (uint32_t b = 0u; b < 4u; b++) {
                    if (!((m >> b) & 1u)) continue;
                    if (idx_b[b] >= n_b[b]) { free(models); free(sgrid); return HZV_V12_ERR_COUNT; }
                    uint16_t sc = b_scales[b][idx_b[b]++];
                    gf[(size_t)(row + x) * 4u + b] = sc;

                    uint32_t cnt = 0u, sum_hi = 0u;
                    if (x > 0u && ((wm >> b) & 1u)) { sum_hi += (gf[(size_t)(row + x - 1u) * 4u + b] >> 7); cnt++; }
                    if (y > 0u && ((nm >> b) & 1u)) { sum_hi += (gf[(size_t)(row - nx + x) * 4u + b] >> 7); cnt++; }
                    if (pmf && ((pmf[row + x] >> b) & 1u)) { sum_hi += (pgf[(size_t)(row + x) * 4u + b] >> 7); cnt++; }

                    uint32_t has_nb = (cnt > 0u) ? 1u : 0u;
                    ScaleModelV12 *sm = &models[b];
                    uint32_t hctx = (sm->last_hit << 1) | has_nb;
                    int mpos = mtf32_find_promote(sm, sc);
                    if (mpos >= 0) {
                        rc_enc_bit(&rc, &sm->mtf_hit_p[hctx], 1u, 4u);
                        rc_enc_tree(&rc, sm->mtf_idx_p, 5u, (uint32_t)mpos, 5u);
                        sm->last_hit = 1u;
                        sm->last_hi = sc >> 7;
                    } else {
                        rc_enc_bit(&rc, &sm->mtf_hit_p[hctx], 0u, 4u);
                        sm->last_hit = 0u;
                        uint32_t hi = sc >> 7;
                        uint32_t lo = sc & 127u;
                        int32_t pred_hi = (cnt > 0u) ? (int32_t)((sum_hi + (cnt >> 1)) / cnt) : (int32_t)sm->last_hi;
                        rc_enc_signed_int(&rc, &sm->dhi_ctx[has_nb], &sm->dhi_sgn[has_nb], (int32_t)hi - pred_hi, 4u);
                        rc_enc_tree(&rc, sm->lo_tree[hi & 255u], 7u, lo, 3u);
                        sm->last_hi = hi;
                    }
                }
            }
        }
    }

    *out_bytes = rc_enc_finish(&rc);
    int ov = rc.overflow;
    free(models);
    free(sgrid);
    for (int b = 0; b < 4; b++) {
        if (idx_b[b] != n_b[b]) return HZV_V12_ERR_COUNT;
    }
    return ov ? HZV_V12_ERR_BUFFER : HZV_V12_OK;
}

static int decode_sb_scales_v12(
    uint32_t n_frames, uint32_t ny, uint32_t nx,
    const uint8_t *tiers,
    const uint8_t *in, uint32_t in_len,
    uint8_t *sb_mask,
    const uint32_t n_b[4],
    uint16_t *b_scales[4]
) {
    RcDec rc;
    if (rc_dec_init(&rc, in, in_len) != 0) return HZV_V12_ERR_FORMAT;

    ScaleModelV12 *models = (ScaleModelV12 *)malloc(4u * sizeof(ScaleModelV12));
    uint32_t fstride = ny * nx;
    uint16_t *sgrid = (uint16_t *)calloc((size_t)n_frames * fstride * 4u, sizeof(uint16_t));
    if (!models || !sgrid) {
        free(models); free(sgrid);
        return HZV_V12_ERR_BUFFER;
    }
    for (int b = 0; b < 4; b++) scale_model_v12_init(&models[b]);

    uint16_t p_sb[3][3][4];
    probs_init(&p_sb[0][0][0], 3u * 3u * 4u);

    uint32_t idx_b[4] = {0u, 0u, 0u, 0u};

    for (uint32_t f = 0u; f < n_frames; f++) {
        const uint8_t *tf  = tiers + (size_t)f * fstride;
        uint8_t *mf        = sb_mask + (size_t)f * fstride;
        const uint8_t *pmf = (f > 0u) ? (sb_mask + (size_t)(f - 1u) * fstride) : NULL;
        uint16_t *gf       = sgrid + (size_t)f * fstride * 4u;
        const uint16_t *pgf = (f > 0u) ? (sgrid + (size_t)(f - 1u) * fstride * 4u) : NULL;

        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t row = y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t t = tf[row + x];
                if (t < 3u) {
                    mf[row + x] = 0u;
                    continue;
                }
                uint8_t wm = (x > 0u) ? mf[row + x - 1u] : 0u;
                uint8_t nm = (y > 0u) ? mf[row - nx + x] : 0u;
                uint8_t m = 0u;

                if (t == 3u) {
                    uint32_t c0 = ((wm & 1u) << 1) | (nm & 1u);
                    uint32_t b0 = rc_dec_bit(&rc, &p_sb[0][0][c0], 5u);
                    if (b0) {
                        uint32_t c1 = (((wm >> 1) & 1u) << 1) | ((nm >> 1) & 1u);
                        uint32_t b1 = rc_dec_bit(&rc, &p_sb[0][1][c1], 5u);
                        m = (uint8_t)(1u | (b1 << 1));
                    } else {
                        m = 2u;
                    }
                } else if (t == 4u) {
                    m = 4u;
                    for (uint32_t b = 0u; b < 2u; b++) {
                        uint32_t cb = (((wm >> b) & 1u) << 1) | ((nm >> b) & 1u);
                        if (rc_dec_bit(&rc, &p_sb[1][b][cb], 5u)) m |= (uint8_t)(1u << b);
                    }
                } else {
                    m = 8u;
                    for (uint32_t b = 0u; b < 3u; b++) {
                        uint32_t cb = (((wm >> b) & 1u) << 1) | ((nm >> b) & 1u);
                        if (rc_dec_bit(&rc, &p_sb[2][b][cb], 5u)) m |= (uint8_t)(1u << b);
                    }
                }
                mf[row + x] = m;

                for (uint32_t b = 0u; b < 4u; b++) {
                    if (!((m >> b) & 1u)) continue;
                    if (idx_b[b] >= n_b[b]) { free(models); free(sgrid); return HZV_V12_ERR_COUNT; }

                    uint32_t cnt = 0u, sum_hi = 0u;
                    if (x > 0u && ((wm >> b) & 1u)) { sum_hi += (gf[(size_t)(row + x - 1u) * 4u + b] >> 7); cnt++; }
                    if (y > 0u && ((nm >> b) & 1u)) { sum_hi += (gf[(size_t)(row - nx + x) * 4u + b] >> 7); cnt++; }
                    if (pmf && ((pmf[row + x] >> b) & 1u)) { sum_hi += (pgf[(size_t)(row + x) * 4u + b] >> 7); cnt++; }

                    uint32_t has_nb = (cnt > 0u) ? 1u : 0u;
                    ScaleModelV12 *sm = &models[b];
                    uint32_t hctx = (sm->last_hit << 1) | has_nb;
                    uint16_t sc;
                    if (rc_dec_bit(&rc, &sm->mtf_hit_p[hctx], 4u)) {
                        uint32_t mpos = rc_dec_tree(&rc, sm->mtf_idx_p, 5u, 5u);
                        sc = mtf32_get_promote(sm, mpos);
                        sm->last_hit = 1u;
                        sm->last_hi = sc >> 7;
                    } else {
                        sm->last_hit = 0u;
                        int32_t pred_hi = (cnt > 0u) ? (int32_t)((sum_hi + (cnt >> 1)) / cnt) : (int32_t)sm->last_hi;
                        int32_t d_hi = rc_dec_signed_int(&rc, &sm->dhi_ctx[has_nb], &sm->dhi_sgn[has_nb], 4u);
                        uint32_t hi = (uint32_t)(pred_hi + d_hi) & 511u;
                        uint32_t lo = rc_dec_tree(&rc, sm->lo_tree[hi & 255u], 7u, 3u);
                        sc = (uint16_t)((hi << 7) | lo);
                        mtf32_push(sm, sc);
                        sm->last_hi = hi;
                    }
                    gf[(size_t)(row + x) * 4u + b] = sc;
                    b_scales[b][idx_b[b]++] = sc;
                }
            }
        }
    }

    free(models);
    free(sgrid);
    for (int b = 0; b < 4; b++) {
        if (idx_b[b] != n_b[b]) return HZV_V12_ERR_COUNT;
    }
    return HZV_V12_OK;
}

/* ============================================================================
 * 11. Sub-stream 4: AC 9-level deadzone (mag in 0..4, sign ONLY when mag > 0)
 * ============================================================================ */

static const uint8_t ZZ4X4[16] = {
    0u, 1u, 4u, 8u, 5u, 2u, 3u, 6u,
    9u, 12u, 13u, 10u, 7u, 11u, 14u, 15u
};

static inline void rc_enc_mag4_nz(RcEnc *rc, uint16_t p[4], uint32_t mag) {
    /* Encode mag in {1, 2, 3, 4} when mag > 0 is already known (skips p[0]!) */
    if (mag == 1u) {
        rc_enc_bit(rc, &p[1], 0u, 5u);
    } else {
        rc_enc_bit(rc, &p[1], 1u, 5u);
        if (mag == 2u) {
            rc_enc_bit(rc, &p[2], 0u, 5u);
        } else {
            rc_enc_bit(rc, &p[2], 1u, 5u);
            rc_enc_bit(rc, &p[3], (mag == 3u) ? 0u : 1u, 5u);
        }
    }
}

static inline uint32_t rc_dec_mag4_nz(RcDec *rc, uint16_t p[4]) {
    if (rc_dec_bit(rc, &p[1], 5u) == 0u) return 1u;
    if (rc_dec_bit(rc, &p[2], 5u) == 0u) return 2u;
    return 3u + rc_dec_bit(rc, &p[3], 5u);
}

static inline void rc_enc_mag5(RcEnc *rc, uint16_t p[4], uint32_t mag) {
    if (mag == 0u) {
        rc_enc_bit(rc, &p[0], 0u, 5u);
    } else {
        rc_enc_bit(rc, &p[0], 1u, 5u);
        if (mag == 1u) {
            rc_enc_bit(rc, &p[1], 0u, 5u);
        } else {
            rc_enc_bit(rc, &p[1], 1u, 5u);
            if (mag == 2u) {
                rc_enc_bit(rc, &p[2], 0u, 5u);
            } else {
                rc_enc_bit(rc, &p[2], 1u, 5u);
                rc_enc_bit(rc, &p[3], (mag == 3u) ? 0u : 1u, 5u);
            }
        }
    }
}

static inline uint32_t rc_dec_mag5(RcDec *rc, uint16_t p[4]) {
    if (rc_dec_bit(rc, &p[0], 5u) == 0u) return 0u;
    if (rc_dec_bit(rc, &p[1], 5u) == 0u) return 1u;
    if (rc_dec_bit(rc, &p[2], 5u) == 0u) return 2u;
    return 3u + rc_dec_bit(rc, &p[3], 5u);
}

static inline uint32_t fp16_sc_bin4(uint16_t sc) {
    int32_t e = (int32_t)((sc >> 10) & 31u) - 13;
    if (e < 0) return 0u;
    if (e < 2) return 1u;
    if (e < 4) return 2u;
    return 3u;
}

static int encode_ac_v12(
    const uint32_t n_b[4],
    const uint16_t *b_scales[4],
    const uint8_t  *b_syms[4],
    uint8_t *out, uint32_t cap,
    uint32_t *out_bytes
) {
    RcEnc rc;
    rc_enc_init(&rc, out, cap);

    uint16_t p_b0[48][4];      /* 3 pos * 4 prev_nz * 4 sc_bin */
    uint16_t p_b1[72][4];      /* 4 pos_bin * 3 nz_bin * 6 ravg */
    uint16_t p_b2_sbnz[3][16]; /* 3 dir * (prev_mask 0..3 * 4 sc_bin) */
    uint16_t p_b2_lp[3][16];   /* 3 dir * 4-bit tree for last_pos 0..15 */
    uint16_t p_b2[108][4];     /* 3 dir * 6 ravg * 6 wn */
    uint16_t p_b3_qnz[3][16];  /* 3 quad * (prev_qmask 0..3 * 4 sc_bin) */
    uint16_t p_b3_sbnz[3][16]; /* 3 quad * (sb 0..3 * 4 sc_bin) */
    uint16_t p_b3_lp[3][16];   /* 3 quad * 4-bit tree for last_pos 0..15 */
    uint16_t p_b3[108][4];     /* 3 quad * 6 ravg * 6 wn */

    probs_init(&p_b0[0][0], 48u * 4u);
    probs_init(&p_b1[0][0], 72u * 4u);
    probs_init(&p_b2_sbnz[0][0], 3u * 16u);
    probs_init(&p_b2_lp[0][0], 3u * 16u);
    probs_init(&p_b2[0][0], 108u * 4u);
    probs_init(&p_b3_qnz[0][0], 3u * 16u);
    probs_init(&p_b3_sbnz[0][0], 3u * 16u);
    probs_init(&p_b3_lp[0][0], 3u * 16u);
    probs_init(&p_b3[0][0], 108u * 4u);

    /* --- Band B0 (3 coeffs) --- */
    for (uint32_t k = 0u; k < n_b[0]; k++) {
        const uint8_t *sy = b_syms[0] + (size_t)k * 3u;
        uint32_t scb = fp16_sc_bin4(b_scales[0][k]);
        uint32_t psum = 0u;
        for (uint32_t i = 0u; i < 3u; i++) {
            uint8_t s = sy[i];
            uint32_t mag = s & 7u;
            if (mag > 4u) return HZV_V12_ERR_PARAM;
            uint32_t pb = (psum > 3u) ? 3u : psum;
            uint32_t ctx = (i * 4u + pb) * 4u + scb;
            rc_enc_mag5(&rc, p_b0[ctx], mag);
            if (mag > 0u) rc_enc_bypass(&rc, (s >> 3) & 1u);
            psum += mag;
        }
    }

    /* --- Band B1 (12 coeffs) --- */
    for (uint32_t k = 0u; k < n_b[1]; k++) {
        const uint8_t *sy = b_syms[1] + (size_t)k * 12u;
        uint32_t psum = 0u, pnz = 0u;
        for (uint32_t i = 0u; i < 12u; i++) {
            uint8_t s = sy[i];
            uint32_t mag = s & 7u;
            if (mag > 4u) return HZV_V12_ERR_PARAM;
            uint32_t pos_b = i / 3u; /* 0..3 */
            uint32_t nz_b  = (pnz == 0u) ? 0u : ((pnz <= 2u) ? 1u : 2u);
            uint32_t ravg  = (psum * g_recip2_q16[i]) >> 16;
            if (ravg > 5u) ravg = 5u;
            uint32_t ctx = (pos_b * 3u + nz_b) * 6u + ravg;
            rc_enc_mag5(&rc, p_b1[ctx], mag);
            if (mag > 0u) {
                rc_enc_bypass(&rc, (s >> 3) & 1u);
                pnz++;
            }
            psum += mag;
        }
    }

    /* --- Band B2 (48 coeffs = 3 directional 4x4 sub-blocks, zig-zag + last_pos) --- */
    uint8_t m4[16];
    for (uint32_t k = 0u; k < n_b[2]; k++) {
        const uint8_t *sy = b_syms[2] + (size_t)k * 48u;
        uint32_t scb = fp16_sc_bin4(b_scales[2][k]);
        uint32_t pmask = 0u;
        for (uint32_t d = 0u; d < 3u; d++) {
            const uint8_t *sb = sy + d * 16u;
            int last_z = -1;
            for (int z = 15; z >= 0; z--) {
                if ((sb[ZZ4X4[z]] & 7u) != 0u) { last_z = z; break; }
            }
            uint32_t is_nz = (last_z >= 0) ? 1u : 0u;
            rc_enc_bit(&rc, &p_b2_sbnz[d][(pmask & 3u) * 4u + scb], is_nz, 5u);
            pmask = (pmask << 1) | is_nz;
            if (!is_nz) continue;

            rc_enc_tree(&rc, p_b2_lp[d], 4u, (uint32_t)last_z, 5u);
            memset(m4, 0, 16u);
            uint32_t psum = 0u;
            for (uint32_t z = 0u; z <= (uint32_t)last_z; z++) {
                uint32_t i = ZZ4X4[z];
                uint8_t s = sb[i];
                uint32_t mag = s & 7u;
                if (mag > 4u) return HZV_V12_ERR_PARAM;
                uint32_t r = i >> 2;
                uint32_t c = i & 3u;
                uint32_t w = (c > 0u) ? m4[i - 1u] : 0u;
                uint32_t n = (r > 0u) ? m4[i - 4u] : 0u;
                if (w > 2u) w = 2u;
                uint32_t wn = w * 2u + (n > 0u ? 1u : 0u);
                uint32_t ravg = (psum * g_recip2_q16[z]) >> 16;
                if (ravg > 5u) ravg = 5u;
                uint32_t ctx = (d * 6u + ravg) * 6u + wn;
                if (z == (uint32_t)last_z) rc_enc_mag4_nz(&rc, p_b2[ctx], mag);
                else                       rc_enc_mag5(&rc, p_b2[ctx], mag);
                if (mag > 0u) rc_enc_bypass(&rc, (s >> 3) & 1u);
                m4[i] = (uint8_t)mag;
                psum += mag;
            }
        }
    }

    /* --- Band B3 (192 coeffs = 3 quadrants x 4 4x4 sub-blocks, zig-zag + last_pos) --- */
    for (uint32_t k = 0u; k < n_b[3]; k++) {
        const uint8_t *sy = b_syms[3] + (size_t)k * 192u;
        uint32_t scb = fp16_sc_bin4(b_scales[3][k]);
        uint32_t qmask = 0u;
        for (uint32_t q = 0u; q < 3u; q++) {
            const uint8_t *qp = sy + q * 64u;
            uint32_t qany = 0u;
            for (uint32_t i = 0u; i < 64u; i++) qany |= (qp[i] & 7u);
            uint32_t q_nz = (qany != 0u) ? 1u : 0u;
            rc_enc_bit(&rc, &p_b3_qnz[q][(qmask & 3u) * 4u + scb], q_nz, 5u);
            qmask = (qmask << 1) | q_nz;
            if (!q_nz) continue;

            for (uint32_t sb_i = 0u; sb_i < 4u; sb_i++) {
                const uint8_t *sb = qp + sb_i * 16u;
                int last_z = -1;
                for (int z = 15; z >= 0; z--) {
                    if ((sb[ZZ4X4[z]] & 7u) != 0u) { last_z = z; break; }
                }
                uint32_t sb_nz = (last_z >= 0) ? 1u : 0u;
                rc_enc_bit(&rc, &p_b3_sbnz[q][sb_i * 4u + scb], sb_nz, 5u);
                if (!sb_nz) continue;

                rc_enc_tree(&rc, p_b3_lp[q], 4u, (uint32_t)last_z, 5u);
                memset(m4, 0, 16u);
                uint32_t psum = 0u;
                for (uint32_t z = 0u; z <= (uint32_t)last_z; z++) {
                    uint32_t i = ZZ4X4[z];
                    uint8_t s = sb[i];
                    uint32_t mag = s & 7u;
                    if (mag > 4u) return HZV_V12_ERR_PARAM;
                    uint32_t r = i >> 2;
                    uint32_t c = i & 3u;
                    uint32_t w = (c > 0u) ? m4[i - 1u] : 0u;
                    uint32_t n = (r > 0u) ? m4[i - 4u] : 0u;
                    if (w > 2u) w = 2u;
                    uint32_t wn = w * 2u + (n > 0u ? 1u : 0u);
                    uint32_t ravg = (psum * g_recip2_q16[z]) >> 16;
                    if (ravg > 5u) ravg = 5u;
                    uint32_t ctx = (q * 6u + ravg) * 6u + wn;
                    if (z == (uint32_t)last_z) rc_enc_mag4_nz(&rc, p_b3[ctx], mag);
                    else                       rc_enc_mag5(&rc, p_b3[ctx], mag);
                    if (mag > 0u) rc_enc_bypass(&rc, (s >> 3) & 1u);
                    m4[i] = (uint8_t)mag;
                    psum += mag;
                }
            }
        }
    }

    *out_bytes = rc_enc_finish(&rc);
    return rc.overflow ? HZV_V12_ERR_BUFFER : HZV_V12_OK;
}

static int decode_ac_v12(
    const uint32_t n_b[4],
    const uint16_t *b_scales[4],
    const uint8_t *in, uint32_t in_len,
    uint8_t *b_syms[4]
) {
    RcDec rc;
    if (rc_dec_init(&rc, in, in_len) != 0) return HZV_V12_ERR_FORMAT;

    uint16_t p_b0[48][4];
    uint16_t p_b1[72][4];
    uint16_t p_b2_sbnz[3][16];
    uint16_t p_b2_lp[3][16];
    uint16_t p_b2[108][4];
    uint16_t p_b3_qnz[3][16];
    uint16_t p_b3_sbnz[3][16];
    uint16_t p_b3_lp[3][16];
    uint16_t p_b3[108][4];

    probs_init(&p_b0[0][0], 48u * 4u);
    probs_init(&p_b1[0][0], 72u * 4u);
    probs_init(&p_b2_sbnz[0][0], 3u * 16u);
    probs_init(&p_b2_lp[0][0], 3u * 16u);
    probs_init(&p_b2[0][0], 108u * 4u);
    probs_init(&p_b3_qnz[0][0], 3u * 16u);
    probs_init(&p_b3_sbnz[0][0], 3u * 16u);
    probs_init(&p_b3_lp[0][0], 3u * 16u);
    probs_init(&p_b3[0][0], 108u * 4u);

    /* --- B0 --- */
    for (uint32_t k = 0u; k < n_b[0]; k++) {
        uint8_t *sy = b_syms[0] + (size_t)k * 3u;
        uint32_t scb = fp16_sc_bin4(b_scales[0][k]);
        uint32_t psum = 0u;
        for (uint32_t i = 0u; i < 3u; i++) {
            uint32_t pb = (psum > 3u) ? 3u : psum;
            uint32_t ctx = (i * 4u + pb) * 4u + scb;
            uint32_t mag = rc_dec_mag5(&rc, p_b0[ctx]);
            if (mag == 0u) {
                sy[i] = 0u;
            } else {
                uint32_t sgn = rc_dec_bypass(&rc);
                sy[i] = (uint8_t)(mag | (sgn << 3));
            }
            psum += mag;
        }
    }

    /* --- B1 --- */
    for (uint32_t k = 0u; k < n_b[1]; k++) {
        uint8_t *sy = b_syms[1] + (size_t)k * 12u;
        uint32_t psum = 0u, pnz = 0u;
        for (uint32_t i = 0u; i < 12u; i++) {
            uint32_t pos_b = i / 3u;
            uint32_t nz_b  = (pnz == 0u) ? 0u : ((pnz <= 2u) ? 1u : 2u);
            uint32_t ravg  = (psum * g_recip2_q16[i]) >> 16;
            if (ravg > 5u) ravg = 5u;
            uint32_t ctx = (pos_b * 3u + nz_b) * 6u + ravg;
            uint32_t mag = rc_dec_mag5(&rc, p_b1[ctx]);
            if (mag == 0u) {
                sy[i] = 0u;
            } else {
                uint32_t sgn = rc_dec_bypass(&rc);
                sy[i] = (uint8_t)(mag | (sgn << 3));
                pnz++;
            }
            psum += mag;
        }
    }

    /* --- B2 --- */
    uint8_t m4[16];
    for (uint32_t k = 0u; k < n_b[2]; k++) {
        uint8_t *sy = b_syms[2] + (size_t)k * 48u;
        uint32_t scb = fp16_sc_bin4(b_scales[2][k]);
        uint32_t pmask = 0u;
        for (uint32_t d = 0u; d < 3u; d++) {
            uint8_t *sb = sy + d * 16u;
            uint32_t is_nz = rc_dec_bit(&rc, &p_b2_sbnz[d][(pmask & 3u) * 4u + scb], 5u);
            pmask = (pmask << 1) | is_nz;
            memset(sb, 0, 16u);
            if (!is_nz) continue;

            uint32_t last_z = rc_dec_tree(&rc, p_b2_lp[d], 4u, 5u);
            memset(m4, 0, 16u);
            uint32_t psum = 0u;
            for (uint32_t z = 0u; z <= last_z; z++) {
                uint32_t i = ZZ4X4[z];
                uint32_t r = i >> 2;
                uint32_t c = i & 3u;
                uint32_t w = (c > 0u) ? m4[i - 1u] : 0u;
                uint32_t n = (r > 0u) ? m4[i - 4u] : 0u;
                if (w > 2u) w = 2u;
                uint32_t wn = w * 2u + (n > 0u ? 1u : 0u);
                uint32_t ravg = (psum * g_recip2_q16[z]) >> 16;
                if (ravg > 5u) ravg = 5u;
                uint32_t ctx = (d * 6u + ravg) * 6u + wn;
                uint32_t mag = (z == last_z) ? rc_dec_mag4_nz(&rc, p_b2[ctx]) : rc_dec_mag5(&rc, p_b2[ctx]);
                m4[i] = (uint8_t)mag;
                if (mag > 0u) {
                    uint32_t sgn = rc_dec_bypass(&rc);
                    sb[i] = (uint8_t)(mag | (sgn << 3));
                }
                psum += mag;
            }
        }
    }

    /* --- B3 --- */
    for (uint32_t k = 0u; k < n_b[3]; k++) {
        uint8_t *sy = b_syms[3] + (size_t)k * 192u;
        uint32_t scb = fp16_sc_bin4(b_scales[3][k]);
        uint32_t qmask = 0u;
        for (uint32_t q = 0u; q < 3u; q++) {
            uint8_t *qp = sy + q * 64u;
            uint32_t q_nz = rc_dec_bit(&rc, &p_b3_qnz[q][(qmask & 3u) * 4u + scb], 5u);
            qmask = (qmask << 1) | q_nz;
            if (!q_nz) {
                memset(qp, 0, 64u);
                continue;
            }
            for (uint32_t sb_i = 0u; sb_i < 4u; sb_i++) {
                uint8_t *sb = qp + sb_i * 16u;
                uint32_t sb_nz = rc_dec_bit(&rc, &p_b3_sbnz[q][sb_i * 4u + scb], 5u);
                memset(sb, 0, 16u);
                if (!sb_nz) continue;

                uint32_t last_z = rc_dec_tree(&rc, p_b3_lp[q], 4u, 5u);
                memset(m4, 0, 16u);
                uint32_t psum = 0u;
                for (uint32_t z = 0u; z <= last_z; z++) {
                    uint32_t i = ZZ4X4[z];
                    uint32_t r = i >> 2;
                    uint32_t c = i & 3u;
                    uint32_t w = (c > 0u) ? m4[i - 1u] : 0u;
                    uint32_t n = (r > 0u) ? m4[i - 4u] : 0u;
                    if (w > 2u) w = 2u;
                    uint32_t wn = w * 2u + (n > 0u ? 1u : 0u);
                    uint32_t ravg = (psum * g_recip2_q16[z]) >> 16;
                    if (ravg > 5u) ravg = 5u;
                    uint32_t ctx = (q * 6u + ravg) * 6u + wn;
                    uint32_t mag = (z == last_z) ? rc_dec_mag4_nz(&rc, p_b3[ctx]) : rc_dec_mag5(&rc, p_b3[ctx]);
                    m4[i] = (uint8_t)mag;
                    if (mag > 0u) {
                        uint32_t sgn = rc_dec_bypass(&rc);
                        sb[i] = (uint8_t)(mag | (sgn << 3));
                    }
                    psum += mag;
                }
            }
        }
    }

    return HZV_V12_OK;
}

/* ============================================================================
 * 12. Plane-GOP Container ("H2PL", 56 B header + 5 sub-streams + 4 B CRC-32)
 * ============================================================================ */

#define H2PL_HEADER_BYTES 56u
#define H2PL_CRC_BYTES     4u
#define H2PL_VERSION       2u

HZV_V12_EXPORT int32_t hzv_v12_encode_plane_gop(
    uint32_t n_frames,
    uint32_t ny,
    uint32_t nx,
    const uint8_t  *tiers,
    const int8_t   *mv_dx,
    const int8_t   *mv_dy,
    const int16_t  *dc_q,
    const uint8_t  *sb_mask,
    const uint32_t  n_b[4],
    const uint16_t *b0_scales, const uint8_t *b0_syms,
    const uint16_t *b1_scales, const uint8_t *b1_syms,
    const uint16_t *b2_scales, const uint8_t *b2_syms,
    const uint16_t *b3_scales, const uint8_t *b3_syms,
    uint8_t  *out_buf,
    uint32_t  out_cap,
    HzvV12SubSizes *out_sizes
) {
    if (!tiers || !mv_dx || !mv_dy || !dc_q || !sb_mask || !n_b || !out_buf) return HZV_V12_ERR_PARAM;
    if (n_frames == 0u || ny == 0u || nx == 0u) return HZV_V12_ERR_PARAM;
    if (out_cap < H2PL_HEADER_BYTES + H2PL_CRC_BYTES + 64u) return HZV_V12_ERR_BUFFER;

    const uint16_t *b_scales[4] = { b0_scales, b1_scales, b2_scales, b3_scales };
    const uint8_t  *b_syms[4]   = { b0_syms,   b1_syms,   b2_syms,   b3_syms };
    for (int b = 0; b < 4; b++) {
        if (n_b[b] > 0u && (!b_scales[b] || !b_syms[b])) return HZV_V12_ERR_PARAM;
    }

    v12_init_tables();

    uint32_t pos = H2PL_HEADER_BYTES;
    uint32_t avail = out_cap - H2PL_CRC_BYTES;
    uint32_t sb[5] = {0u, 0u, 0u, 0u, 0u};
    int rc;

    rc = encode_tiers_v12(n_frames, ny, nx, tiers, out_buf + pos, avail - pos, &sb[0]);
    if (rc != HZV_V12_OK) return rc;
    pos += sb[0];

    rc = encode_mvs_v12(n_frames, ny, nx, tiers, mv_dx, mv_dy, out_buf + pos, avail - pos, &sb[1]);
    if (rc != HZV_V12_OK) return rc;
    pos += sb[1];

    rc = encode_dc_v12(n_frames, ny, nx, tiers, mv_dx, mv_dy, dc_q, out_buf + pos, avail - pos, &sb[2]);
    if (rc != HZV_V12_OK) return rc;
    pos += sb[2];

    rc = encode_sb_scales_v12(n_frames, ny, nx, tiers, sb_mask, n_b, b_scales, out_buf + pos, avail - pos, &sb[3]);
    if (rc != HZV_V12_OK) return rc;
    pos += sb[3];

    rc = encode_ac_v12(n_b, b_scales, b_syms, out_buf + pos, avail - pos, &sb[4]);
    if (rc != HZV_V12_OK) return rc;
    pos += sb[4];

    if (pos + H2PL_CRC_BYTES > out_cap) return HZV_V12_ERR_BUFFER;

    out_buf[0] = 'H'; out_buf[1] = '2'; out_buf[2] = 'P'; out_buf[3] = 'L';
    v12_put_u32_le(out_buf + 4,  H2PL_VERSION);
    v12_put_u32_le(out_buf + 8,  n_frames);
    v12_put_u32_le(out_buf + 12, ny);
    v12_put_u32_le(out_buf + 16, nx);
    for (int b = 0; b < 4; b++) v12_put_u32_le(out_buf + 20 + b * 4, n_b[b]);
    for (int s = 0; s < 5; s++) v12_put_u32_le(out_buf + 36 + s * 4, sb[s]);

    uint32_t crc = hzv_crc32(out_buf, pos);
    v12_put_u32_le(out_buf + pos, crc);
    uint32_t total = pos + H2PL_CRC_BYTES;

    if (out_sizes) {
        out_sizes->header_crc_bytes = H2PL_HEADER_BYTES + H2PL_CRC_BYTES;
        out_sizes->tiers_bytes      = sb[0];
        out_sizes->mv_bytes         = sb[1];
        out_sizes->dc_bytes         = sb[2];
        out_sizes->sb_scales_bytes  = sb[3];
        out_sizes->ac_bytes         = sb[4];
        out_sizes->total_bytes      = total;
    }

    return (int32_t)total;
}

HZV_V12_EXPORT int32_t hzv_v12_peek_plane_gop(
    const uint8_t *in_buf,
    uint32_t in_len,
    uint32_t *out_n_frames,
    uint32_t *out_ny,
    uint32_t *out_nx,
    uint32_t  out_n_b[4]
) {
    if (!in_buf || in_len < H2PL_HEADER_BYTES + H2PL_CRC_BYTES) return HZV_V12_ERR_FORMAT;
    v12_init_tables();

    uint32_t stored_crc = v12_get_u32_le(in_buf + in_len - H2PL_CRC_BYTES);
    if (hzv_crc32(in_buf, in_len - H2PL_CRC_BYTES) != stored_crc) return HZV_V12_ERR_CRC;

    if (in_buf[0] != 'H' || in_buf[1] != '2' || in_buf[2] != 'P' || in_buf[3] != 'L') return HZV_V12_ERR_FORMAT;
    if (v12_get_u32_le(in_buf + 4) != H2PL_VERSION) return HZV_V12_ERR_FORMAT;

    if (out_n_frames) *out_n_frames = v12_get_u32_le(in_buf + 8);
    if (out_ny)       *out_ny       = v12_get_u32_le(in_buf + 12);
    if (out_nx)       *out_nx       = v12_get_u32_le(in_buf + 16);
    if (out_n_b) {
        for (int b = 0; b < 4; b++) out_n_b[b] = v12_get_u32_le(in_buf + 20 + b * 4);
    }
    return HZV_V12_OK;
}

HZV_V12_EXPORT int32_t hzv_v12_decode_plane_gop(
    const uint8_t *in_buf,
    uint32_t in_len,
    uint32_t n_frames,
    uint32_t ny,
    uint32_t nx,
    uint8_t  *tiers,
    int8_t   *mv_dx,
    int8_t   *mv_dy,
    int16_t  *dc_q,
    uint8_t  *sb_mask,
    const uint32_t n_b[4],
    uint16_t *b0_scales, uint8_t *b0_syms,
    uint16_t *b1_scales, uint8_t *b1_syms,
    uint16_t *b2_scales, uint8_t *b2_syms,
    uint16_t *b3_scales, uint8_t *b3_syms,
    HzvV12SubSizes *out_sizes
) {
    if (!in_buf || !tiers || !mv_dx || !mv_dy || !dc_q || !sb_mask || !n_b) return HZV_V12_ERR_PARAM;
    if (in_len < H2PL_HEADER_BYTES + H2PL_CRC_BYTES) return HZV_V12_ERR_FORMAT;

    uint16_t *b_scales[4] = { b0_scales, b1_scales, b2_scales, b3_scales };
    uint8_t  *b_syms[4]   = { b0_syms,   b1_syms,   b2_syms,   b3_syms };
    for (int b = 0; b < 4; b++) {
        if (n_b[b] > 0u && (!b_scales[b] || !b_syms[b])) return HZV_V12_ERR_PARAM;
    }

    v12_init_tables();

    /* 1. Verify CRC-32 FIRST */
    uint32_t stored_crc = v12_get_u32_le(in_buf + in_len - H2PL_CRC_BYTES);
    if (hzv_crc32(in_buf, in_len - H2PL_CRC_BYTES) != stored_crc) return HZV_V12_ERR_CRC;

    /* 2. Validate header */
    if (in_buf[0] != 'H' || in_buf[1] != '2' || in_buf[2] != 'P' || in_buf[3] != 'L') return HZV_V12_ERR_FORMAT;
    if (v12_get_u32_le(in_buf + 4)  != H2PL_VERSION) return HZV_V12_ERR_FORMAT;
    if (v12_get_u32_le(in_buf + 8)  != n_frames)     return HZV_V12_ERR_COUNT;
    if (v12_get_u32_le(in_buf + 12) != ny)           return HZV_V12_ERR_COUNT;
    if (v12_get_u32_le(in_buf + 16) != nx)           return HZV_V12_ERR_COUNT;
    for (int b = 0; b < 4; b++) {
        if (v12_get_u32_le(in_buf + 20 + b * 4) != n_b[b]) return HZV_V12_ERR_COUNT;
    }

    uint32_t sb[5];
    uint64_t sum_sb = 0u;
    for (int s = 0; s < 5; s++) {
        sb[s] = v12_get_u32_le(in_buf + 36 + s * 4);
        sum_sb += sb[s];
    }
    if ((uint64_t)H2PL_HEADER_BYTES + sum_sb + (uint64_t)H2PL_CRC_BYTES != (uint64_t)in_len) {
        return HZV_V12_ERR_FORMAT;
    }

    uint32_t pos = H2PL_HEADER_BYTES;
    int rc;

    rc = decode_tiers_v12(n_frames, ny, nx, in_buf + pos, sb[0], tiers);
    if (rc != HZV_V12_OK) return rc;
    pos += sb[0];

    rc = decode_mvs_v12(n_frames, ny, nx, tiers, in_buf + pos, sb[1], mv_dx, mv_dy);
    if (rc != HZV_V12_OK) return rc;
    pos += sb[1];

    rc = decode_dc_v12(n_frames, ny, nx, tiers, mv_dx, mv_dy, in_buf + pos, sb[2], dc_q);
    if (rc != HZV_V12_OK) return rc;
    pos += sb[2];

    rc = decode_sb_scales_v12(n_frames, ny, nx, tiers, in_buf + pos, sb[3], sb_mask, n_b, b_scales);
    if (rc != HZV_V12_OK) return rc;
    pos += sb[3];

    const uint16_t *cb_scales[4] = { b0_scales, b1_scales, b2_scales, b3_scales };
    rc = decode_ac_v12(n_b, cb_scales, in_buf + pos, sb[4], b_syms);
    if (rc != HZV_V12_OK) return rc;

    if (out_sizes) {
        out_sizes->header_crc_bytes = H2PL_HEADER_BYTES + H2PL_CRC_BYTES;
        out_sizes->tiers_bytes      = sb[0];
        out_sizes->mv_bytes         = sb[1];
        out_sizes->dc_bytes         = sb[2];
        out_sizes->sb_scales_bytes  = sb[3];
        out_sizes->ac_bytes         = sb[4];
        out_sizes->total_bytes      = in_len;
    }
    return HZV_V12_OK;
}
