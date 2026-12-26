/*
 * hzv_model.c - Portable C99 Mode L (HZLG v1.1 + HZL2 v2.0 8/10-bit) + Mode V v1.1 unpack
 *
 * Pure C99, scalar, endian-safe, alignment-safe, bounds-checked, zero UB.
 * Matches src/hzv_bitpack_med.c and src/hzv_native.c byte-for-byte.
 *
 * License: Apache-2.0
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hzv_internal.h"

#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Geometry & endian-safe edge padding / cropping
 * ============================================================================ */

int hzv_pick_tile_shape(uint32_t w, uint32_t h, uint32_t *tw, uint32_t *th)
{
    if (w == 0u || h == 0u || !tw || !th) {
        return HZ_ERR_PARAM;
    }
    if ((w % 16u) == 0u && (h % 16u) == 0u) {
        *tw = 16u;
        *th = 16u;
        return HZ_OK;
    }
    if ((w % 8u) == 0u && (h % 32u) == 0u) {
        *tw = 8u;
        *th = 32u;
        return HZ_OK;
    }
    if ((w % 32u) == 0u && (h % 8u) == 0u) {
        *tw = 32u;
        *th = 8u;
        return HZ_OK;
    }
    return HZ_ERR_FORMAT;
}

int hzv_modev11_padded_dims(uint32_t w, uint32_t h, uint32_t *pad_w, uint32_t *pad_h)
{
    uint32_t pw, ph;
    if (w == 0u || h == 0u || (w & 1u) != 0u || (h & 1u) != 0u || !pad_w || !pad_h) {
        return HZ_ERR_FORMAT;
    }
    if (w > 0xFFFF0000u || h > 0xFFFF0000u) {
        return HZ_ERR_FORMAT;
    }
    pw = (w + 15u) & ~15u;
    if (((pw / 2u) % 16u) == 0u) {
        ph = (h + 31u) & ~31u;
    } else {
        ph = (h + 63u) & ~63u;
    }
    *pad_w = pw;
    *pad_h = ph;
    return HZ_OK;
}

int hzv_modev12_padded_dims(uint32_t w, uint32_t h, uint32_t *pad_w, uint32_t *pad_h)
{
    if (w == 0u || h == 0u || (w & 1u) != 0u || (h & 1u) != 0u || !pad_w || !pad_h) {
        return HZ_ERR_FORMAT;
    }
    if (w > 0xFFFF0000u || h > 0xFFFF0000u) {
        return HZ_ERR_FORMAT;
    }
    *pad_w = (w + 31u) & ~31u;
    *pad_h = (h + 31u) & ~31u;
    return HZ_OK;
}

void hzv_pad_plane_u8_edge(const uint8_t *src, uint32_t w, uint32_t h,
                           uint8_t *dst, uint32_t pw, uint32_t ph)
{
    uint32_t y, x;
    const uint8_t *last_row;
    for (y = 0u; y < h; ++y) {
        const uint8_t *sr = src + (size_t)y * (size_t)w;
        uint8_t *dr = dst + (size_t)y * (size_t)pw;
        uint8_t last = sr[w - 1u];
        memcpy(dr, sr, (size_t)w);
        for (x = w; x < pw; ++x) {
            dr[x] = last;
        }
    }
    last_row = dst + (size_t)(h - 1u) * (size_t)pw;
    for (y = h; y < ph; ++y) {
        memcpy(dst + (size_t)y * (size_t)pw, last_row, (size_t)pw);
    }
}

void hzv_crop_plane_u8(const uint8_t *src, uint32_t pw,
                       uint8_t *dst, uint32_t w, uint32_t h)
{
    uint32_t y;
    for (y = 0u; y < h; ++y) {
        memcpy(dst + (size_t)y * (size_t)w, src + (size_t)y * (size_t)pw, (size_t)w);
    }
}

void hzv_pad_plane_u16le_edge(const uint8_t *src_le, uint32_t w, uint32_t h,
                              uint16_t *dst, uint32_t pw, uint32_t ph)
{
    uint32_t y, x;
    const uint16_t *last_row;
    for (y = 0u; y < h; ++y) {
        const uint8_t *sr = src_le + (size_t)y * (size_t)w * 2u;
        uint16_t *dr = dst + (size_t)y * (size_t)pw;
        uint16_t last = 0u;
        for (x = 0u; x < w; ++x) {
            last = hz_rd_u16le(sr + (size_t)x * 2u);
            dr[x] = last;
        }
        for (x = w; x < pw; ++x) {
            dr[x] = last;
        }
    }
    last_row = dst + (size_t)(h - 1u) * (size_t)pw;
    for (y = h; y < ph; ++y) {
        memcpy(dst + (size_t)y * (size_t)pw, last_row, (size_t)pw * sizeof(uint16_t));
    }
}

void hzv_crop_plane_u16le(const uint16_t *src, uint32_t pw,
                          uint8_t *dst_le, uint32_t w, uint32_t h)
{
    uint32_t y, x;
    for (y = 0u; y < h; ++y) {
        const uint16_t *sr = src + (size_t)y * (size_t)pw;
        uint8_t *dr = dst_le + (size_t)y * (size_t)w * 2u;
        for (x = 0u; x < w; ++x) {
            hz_wr_u16le(dr + (size_t)x * 2u, sr[x]);
        }
    }
}

void hzv_u16_from_le_bytes(const uint8_t *src_le, uint16_t *dst, size_t count)
{
    size_t i;
    for (i = 0u; i < count; ++i) {
        dst[i] = hz_rd_u16le(src_le + i * 2u);
    }
}

/* ============================================================================
 * Strict bit reader finish check (matches hzv_bitpack_med.c hzv_br_finish)
 * ============================================================================ */

static int br_check_finish(const hz_br_t *br)
{
    if (!br || br->error != HZ_OK) {
        return HZ_ERR_FORMAT;
    }
    if (br->pos != br->size) {
        return HZ_ERR_FORMAT;
    }
    if (br->nbits >= 8) {
        return HZ_ERR_FORMAT;
    }
    if (br->buf != 0u) {
        return HZ_ERR_FORMAT;
    }
    return HZ_OK;
}

static int br_get_checked(hz_br_t *br, unsigned int nbits, uint32_t *out)
{
    uint32_t v;
    if (br->error != HZ_OK) {
        return br->error;
    }
    v = hz_br_read(br, nbits);
    if (br->error != HZ_OK) {
        return br->error;
    }
    *out = v;
    return HZ_OK;
}

/* ============================================================================
 * Mode L 8-bit plane encoder / decoder (MED + ZigZag + Rice/escape)
 * ============================================================================ */

static int32_t iabs32(int32_t v)
{
    return (v < 0) ? -v : v;
}

static int32_t med_predict_u8(const uint8_t *img, uint32_t width, uint32_t x, uint32_t y)
{
    size_t w = (size_t)width;
    size_t row = (size_t)y * w;
    int32_t a = (x > 0u) ? (int32_t)img[row + (size_t)x - 1u] : 128;
    int32_t b = (y > 0u) ? (int32_t)img[row - w + (size_t)x] : 128;
    int32_t c = (x > 0u && y > 0u) ? (int32_t)img[row - w + (size_t)x - 1u] : 128;
    int32_t mx = (a > b) ? a : b;
    int32_t mn = (a < b) ? a : b;
    int32_t pred;

    if (c >= mx) {
        pred = mn;
    } else if (c <= mn) {
        pred = mx;
    } else {
        pred = a + b - c;
    }

    if (pred < 0) {
        pred = 0;
    }
    if (pred > 255) {
        pred = 255;
    }
    return pred;
}

static uint16_t zz_u8_enc(int32_t e)
{
    return (uint16_t)((e >= 0) ? (2 * e) : (-2 * e - 1));
}

static int32_t zz_u8_dec(uint16_t z)
{
    return (z & 1u) ? (-(int32_t)(z >> 1) - 1) : (int32_t)(z >> 1);
}

static int tile_equal_u8(const uint8_t *cur, const uint8_t *prev, size_t stride,
                         uint32_t x0, uint32_t y0, uint32_t tw, uint32_t th)
{
    uint32_t r;
    for (r = 0u; r < th; ++r) {
        size_t base = (size_t)(y0 + r) * stride + (size_t)x0;
        if (memcmp(cur + base, prev + base, (size_t)tw) != 0) {
            return 0;
        }
    }
    return 1;
}

static unsigned int select_group_u8(const uint16_t *zg, uint32_t *out_cost)
{
    unsigned int best_k = 7u;
    uint32_t best_cost = 3u + 16u * 9u;
    unsigned int k, i;

    for (k = 0u; k <= 6u; ++k) {
        uint32_t cost = 3u;
        int ok = 1;
        for (i = 0u; i < 16u; ++i) {
            uint32_t q = (uint32_t)zg[i] >> k;
            if (q > 24u) {
                ok = 0;
                break;
            }
            cost += q + 1u + k;
        }
        if (ok && cost < best_cost) {
            best_cost = cost;
            best_k = k;
        }
    }

    *out_cost = best_cost;
    return best_k;
}

static int encode_group_u8(hz_bw_t *bw, const uint16_t *zg)
{
    uint32_t cost;
    unsigned int i, best_k = select_group_u8(zg, &cost);
    (void)cost;

    if (hz_bw_write(bw, best_k, 3u) != HZ_OK) {
        return HZ_ERR_TRUNC;
    }

    if (best_k == 7u) {
        for (i = 0u; i < 16u; ++i) {
            if (hz_bw_write(bw, (uint32_t)zg[i], 9u) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
        }
        return HZ_OK;
    }

    for (i = 0u; i < 16u; ++i) {
        uint32_t z = (uint32_t)zg[i];
        uint32_t q = z >> best_k;
        uint32_t low = z & ((1u << best_k) - 1u);
        uint32_t code = (((1u << q) - 1u) << (best_k + 1u)) | low;
        if (hz_bw_write(bw, code, q + 1u + best_k) != HZ_OK) {
            return HZ_ERR_TRUNC;
        }
    }
    return HZ_OK;
}

static int decode_group_u8(hz_br_t *br, uint16_t *zg)
{
    uint32_t h = 0u;
    unsigned int i;

    if (br_get_checked(br, 3u, &h) != HZ_OK) {
        return HZ_ERR_TRUNC;
    }

    if (h == 7u) {
        for (i = 0u; i < 16u; ++i) {
            uint32_t v = 0u;
            if (br_get_checked(br, 9u, &v) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
            if (v > 510u) {
                return HZ_ERR_FORMAT;
            }
            zg[i] = (uint16_t)v;
        }
        return HZ_OK;
    }

    for (i = 0u; i < 16u; ++i) {
        uint32_t q = 0u, bit = 0u, low = 0u, v;
        for (;;) {
            if (br_get_checked(br, 1u, &bit) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
            if (bit == 0u) {
                break;
            }
            q++;
            if (q > 24u) {
                return HZ_ERR_FORMAT;
            }
        }
        if (h > 0u && br_get_checked(br, h, &low) != HZ_OK) {
            return HZ_ERR_TRUNC;
        }
        v = (q << h) | low;
        if (v > 510u) {
            return HZ_ERR_FORMAT;
        }
        zg[i] = (uint16_t)v;
    }
    return HZ_OK;
}

static int encode_plane_u8(const uint8_t *cur, const uint8_t *prev,
                           uint32_t width, uint32_t height, uint32_t tile_w, uint32_t tile_h,
                           int is_pframe, uint8_t *out_buf, size_t out_cap, size_t *out_len)
{
    hz_bw_t bw;
    uint32_t tiles_x, tiles_y, ty, tx, r, c, g;
    size_t stride = (size_t)width;

    if (!cur || !out_buf || !out_len) {
        return HZ_ERR_PARAM;
    }
    if (is_pframe && !prev) {
        return HZ_ERR_PARAM;
    }
    if (width == 0u || height == 0u || tile_w == 0u || tile_h == 0u ||
        tile_w > 256u || tile_h > 256u || tile_w * tile_h != 256u ||
        (width % tile_w) != 0u || (height % tile_h) != 0u) {
        return HZ_ERR_PARAM;
    }

    tiles_x = width / tile_w;
    tiles_y = height / tile_h;
    hz_bw_init(&bw, out_buf, out_cap);

    for (ty = 0u; ty < tiles_y; ++ty) {
        for (tx = 0u; tx < tiles_x; ++tx) {
            uint32_t x0 = tx * tile_w;
            uint32_t y0 = ty * tile_h;
            uint16_t z[256];
            int use_temporal = 0;

            if (is_pframe && tile_equal_u8(cur, prev, stride, x0, y0, tile_w, tile_h)) {
                if (hz_bw_write(&bw, 1u, 1u) != HZ_OK) {
                    return HZ_ERR_TRUNC;
                }
                continue;
            }
            if (hz_bw_write(&bw, 0u, 1u) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }

#if HZ_EXPERIMENT_RICE_COST
            if (is_pframe) {
                uint16_t z_spatial[256], z_temporal[256];
                uint32_t sad_t = 0u, sad_s = 0u, bits_t = 0u, bits_s = 0u;
                for (r = 0u; r < tile_h; ++r) {
                    for (c = 0u; c < tile_w; ++c) {
                        uint32_t x = x0 + c, y = y0 + r;
                        size_t idx = (size_t)y * stride + (size_t)x;
                        int32_t v = (int32_t)cur[idx];
                        int32_t dt = v - (int32_t)prev[idx];
                        int32_t ds = v - med_predict_u8(cur, width, x, y);
                        z_temporal[r * tile_w + c] = zz_u8_enc(dt);
                        z_spatial[r * tile_w + c] = zz_u8_enc(ds);
                        sad_t += (uint32_t)iabs32(dt);
                        sad_s += (uint32_t)iabs32(ds);
                    }
                }
                for (g = 0u; g < 16u; ++g) {
                    uint32_t ct, cs;
                    (void)select_group_u8(z_temporal + g * 16u, &ct);
                    (void)select_group_u8(z_spatial + g * 16u, &cs);
                    bits_t += ct;
                    bits_s += cs;
                }
                use_temporal = (bits_t < bits_s) || (bits_t == bits_s && sad_t < sad_s);
                if (hz_bw_write(&bw, use_temporal ? 1u : 0u, 1u) != HZ_OK) return HZ_ERR_TRUNC;
                memcpy(z, use_temporal ? z_temporal : z_spatial, sizeof(z));
            } else {
                for (r = 0u; r < tile_h; ++r) {
                    for (c = 0u; c < tile_w; ++c) {
                        uint32_t x = x0 + c, y = y0 + r;
                        size_t idx = (size_t)y * stride + (size_t)x;
                        z[r * tile_w + c] = zz_u8_enc((int32_t)cur[idx] - med_predict_u8(cur, width, x, y));
                    }
                }
            }
#else
            if (is_pframe) {
                uint32_t sad_t = 0u, sad_s = 0u;
                for (r = 0u; r < tile_h; ++r) {
                    for (c = 0u; c < tile_w; ++c) {
                        uint32_t x = x0 + c;
                        uint32_t y = y0 + r;
                        size_t idx = (size_t)y * stride + (size_t)x;
                        int32_t v = (int32_t)cur[idx];
                        sad_t += (uint32_t)iabs32(v - (int32_t)prev[idx]);
                        sad_s += (uint32_t)iabs32(v - med_predict_u8(cur, width, x, y));
                    }
                }
                use_temporal = (sad_t < sad_s);
                if (hz_bw_write(&bw, use_temporal ? 1u : 0u, 1u) != HZ_OK) {
                    return HZ_ERR_TRUNC;
                }
            }

            for (r = 0u; r < tile_h; ++r) {
                for (c = 0u; c < tile_w; ++c) {
                    uint32_t x = x0 + c;
                    uint32_t y = y0 + r;
                    size_t idx = (size_t)y * stride + (size_t)x;
                    int32_t base = use_temporal ? (int32_t)prev[idx]
                                                : med_predict_u8(cur, width, x, y);
                    z[r * tile_w + c] = zz_u8_enc((int32_t)cur[idx] - base);
                }
            }

#endif

            for (g = 0u; g < 16u; ++g) {
                int rc = encode_group_u8(&bw, &z[g * 16u]);
                if (rc != HZ_OK) {
                    return rc;
                }
            }
        }
    }

    if (hz_bw_flush(&bw) != HZ_OK) {
        return HZ_ERR_TRUNC;
    }
    *out_len = hz_bw_bytes_written(&bw);
    return HZ_OK;
}

static int decode_plane_u8(const uint8_t *in_buf, size_t in_len,
                           const uint8_t *prev, uint32_t width, uint32_t height,
                           uint32_t tile_w, uint32_t tile_h, int is_pframe,
                           uint8_t *out_cur)
{
    hz_br_t br;
    uint32_t tiles_x, tiles_y, ty, tx, r, c, g;
    size_t stride = (size_t)width;

    if (!in_buf || !out_cur) {
        return HZ_ERR_PARAM;
    }
    if (is_pframe && !prev) {
        return HZ_ERR_PARAM;
    }
    if (width == 0u || height == 0u || tile_w == 0u || tile_h == 0u ||
        tile_w > 256u || tile_h > 256u || tile_w * tile_h != 256u ||
        (width % tile_w) != 0u || (height % tile_h) != 0u) {
        return HZ_ERR_FORMAT;
    }

    tiles_x = width / tile_w;
    tiles_y = height / tile_h;
    hz_br_init(&br, in_buf, in_len);

    for (ty = 0u; ty < tiles_y; ++ty) {
        for (tx = 0u; tx < tiles_x; ++tx) {
            uint32_t x0 = tx * tile_w;
            uint32_t y0 = ty * tile_h;
            uint32_t skip_bit = 0u, mode_bit = 0u;
            uint16_t z[256];
            int use_temporal = 0;

            if (br_get_checked(&br, 1u, &skip_bit) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
            if (skip_bit != 0u) {
                if (!is_pframe) {
                    return HZ_ERR_FORMAT;
                }
                for (r = 0u; r < tile_h; ++r) {
                    size_t base = (size_t)(y0 + r) * stride + (size_t)x0;
                    memcpy(out_cur + base, prev + base, (size_t)tile_w);
                }
                continue;
            }

            if (is_pframe) {
                if (br_get_checked(&br, 1u, &mode_bit) != HZ_OK) {
                    return HZ_ERR_TRUNC;
                }
                use_temporal = (mode_bit != 0u);
            }

            for (g = 0u; g < 16u; ++g) {
                int rc = decode_group_u8(&br, &z[g * 16u]);
                if (rc != HZ_OK) {
                    return rc;
                }
            }

            for (r = 0u; r < tile_h; ++r) {
                for (c = 0u; c < tile_w; ++c) {
                    uint32_t x = x0 + c;
                    uint32_t y = y0 + r;
                    size_t idx = (size_t)y * stride + (size_t)x;
                    int32_t base = use_temporal ? (int32_t)prev[idx]
                                                : med_predict_u8(out_cur, width, x, y);
                    int32_t v = base + zz_u8_dec(z[r * tile_w + c]);
                    if (v < 0 || v > 255) {
                        return HZ_ERR_FORMAT;
                    }
                    out_cur[idx] = (uint8_t)v;
                }
            }
        }
    }

    return br_check_finish(&br);
}

/* ============================================================================
 * Mode L 10-bit (uint16_t) plane encoder / decoder (HZL2)
 * ============================================================================ */

static int32_t med_predict_u16(const uint16_t *img, uint32_t width, uint32_t x, uint32_t y,
                               int32_t max_val, int32_t mid_val)
{
    size_t w = (size_t)width;
    size_t row = (size_t)y * w;
    int32_t a = (x > 0u) ? (int32_t)img[row + (size_t)x - 1u] : mid_val;
    int32_t b = (y > 0u) ? (int32_t)img[row - w + (size_t)x] : mid_val;
    int32_t c = (x > 0u && y > 0u) ? (int32_t)img[row - w + (size_t)x - 1u] : mid_val;
    int32_t mx = (a > b) ? a : b;
    int32_t mn = (a < b) ? a : b;
    int32_t pred;
    if (c >= mx) {
        pred = mn;
    } else if (c <= mn) {
        pred = mx;
    } else {
        pred = a + b - c;
    }
    if (pred < 0) {
        pred = 0;
    }
    if (pred > max_val) {
        pred = max_val;
    }
    return pred;
}

static uint32_t zz_u16_enc(int32_t e)
{
    return (e >= 0) ? (uint32_t)(e * 2) : (uint32_t)(-e * 2 - 1);
}

static int32_t zz_u16_dec(uint32_t z)
{
    return (z & 1u) ? (-(int32_t)(z >> 1) - 1) : (int32_t)(z >> 1);
}

static int tile_equal_u16(const uint16_t *cur, const uint16_t *prev, size_t stride,
                          uint32_t x0, uint32_t y0)
{
    uint32_t r;
    for (r = 0u; r < 16u; ++r) {
        size_t base = (size_t)(y0 + r) * stride + (size_t)x0;
        if (memcmp(cur + base, prev + base, 16u * sizeof(uint16_t)) != 0) {
            return 0;
        }
    }
    return 1;
}

static unsigned int select_group16_u16(const uint32_t *zg, unsigned int raw_bits, uint32_t *out_cost)
{
    unsigned int best_k = 15u;
    uint32_t best_cost = 4u + 16u * raw_bits;
    unsigned int k, i;

    for (k = 0u; k <= 14u; ++k) {
        uint32_t cost = 4u;
        int ok = 1;
        for (i = 0u; i < 16u; ++i) {
            uint32_t q = zg[i] >> k;
            if (q > 16u) {
                ok = 0;
                break;
            }
            cost += q + 1u + k;
        }
        if (ok && cost < best_cost) {
            best_cost = cost;
            best_k = k;
        }
    }

    *out_cost = best_cost;
    return best_k;
}

static int encode_group16_u16(hz_bw_t *bw, const uint32_t *zg, unsigned int raw_bits)
{
    uint32_t cost;
    unsigned int i, best_k = select_group16_u16(zg, raw_bits, &cost);
    (void)cost;

    if (hz_bw_write(bw, best_k, 4u) != HZ_OK) {
        return HZ_ERR_TRUNC;
    }
    if (best_k == 15u) {
        for (i = 0u; i < 16u; ++i) {
            if (hz_bw_write(bw, zg[i], raw_bits) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
        }
        return HZ_OK;
    }

    for (i = 0u; i < 16u; ++i) {
        uint32_t z = zg[i];
        uint32_t q = z >> best_k;
        uint32_t low = z & ((1u << best_k) - 1u);
        uint32_t code = (((1u << q) - 1u) << (best_k + 1u)) | low;
        if (hz_bw_write(bw, code, q + 1u + best_k) != HZ_OK) {
            return HZ_ERR_TRUNC;
        }
    }
    return HZ_OK;
}

static int decode_group16_u16(hz_br_t *br, uint32_t *zg, unsigned int raw_bits, uint32_t max_z)
{
    uint32_t h = 0u;
    unsigned int i;

    if (br_get_checked(br, 4u, &h) != HZ_OK) {
        return HZ_ERR_TRUNC;
    }
    if (h == 15u) {
        for (i = 0u; i < 16u; ++i) {
            uint32_t v = 0u;
            if (br_get_checked(br, raw_bits, &v) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
            if (v > max_z) {
                return HZ_ERR_FORMAT;
            }
            zg[i] = v;
        }
        return HZ_OK;
    }

    for (i = 0u; i < 16u; ++i) {
        uint32_t q = 0u, bit = 0u, low = 0u, v;
        for (;;) {
            if (br_get_checked(br, 1u, &bit) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
            if (bit == 0u) {
                break;
            }
            q++;
            if (q > 16u) {
                return HZ_ERR_FORMAT;
            }
        }
        if (h > 0u && br_get_checked(br, h, &low) != HZ_OK) {
            return HZ_ERR_TRUNC;
        }
        v = (q << h) | low;
        if (v > max_z) {
            return HZ_ERR_FORMAT;
        }
        zg[i] = v;
    }
    return HZ_OK;
}

static int encode_plane_u16(const uint16_t *cur, const uint16_t *prev,
                            uint32_t pad_w, uint32_t pad_h, uint32_t bit_depth, int is_pframe,
                            uint8_t *out_buf, size_t out_cap, size_t *out_len)
{
    hz_bw_t bw;
    int32_t max_val = (1 << bit_depth) - 1;
    int32_t mid_val = 1 << (bit_depth - 1u);
    unsigned int raw_bits = (unsigned int)(bit_depth + 1u);
    uint32_t tiles_x, tiles_y, ty, tx, r, c, g;
    size_t stride = (size_t)pad_w;

    if (!cur || !out_buf || !out_len || pad_w == 0u || pad_h == 0u ||
        (pad_w & 15u) != 0u || (pad_h & 15u) != 0u) {
        return HZ_ERR_PARAM;
    }
    if (is_pframe && !prev) {
        return HZ_ERR_PARAM;
    }

    tiles_x = pad_w >> 4;
    tiles_y = pad_h >> 4;
    hz_bw_init(&bw, out_buf, out_cap);

    for (ty = 0u; ty < tiles_y; ++ty) {
        for (tx = 0u; tx < tiles_x; ++tx) {
            uint32_t x0 = tx << 4;
            uint32_t y0 = ty << 4;
            uint32_t z[256];
            int use_temporal = 0;

            if (is_pframe && tile_equal_u16(cur, prev, stride, x0, y0)) {
                if (hz_bw_write(&bw, 1u, 1u) != HZ_OK) {
                    return HZ_ERR_TRUNC;
                }
                continue;
            }
            if (hz_bw_write(&bw, 0u, 1u) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }

#if HZ_EXPERIMENT_RICE_COST
            if (is_pframe) {
                uint32_t z_spatial[256], z_temporal[256];
                uint64_t sad_t = 0u, sad_s = 0u;
                uint32_t bits_t = 0u, bits_s = 0u;
                for (r = 0u; r < 16u; ++r) {
                    for (c = 0u; c < 16u; ++c) {
                        uint32_t x = x0 + c, y = y0 + r;
                        size_t idx = (size_t)y * stride + (size_t)x;
                        int32_t v = (int32_t)cur[idx];
                        int32_t dt = v - (int32_t)prev[idx];
                        int32_t ds = v - med_predict_u16(cur, pad_w, x, y, max_val, mid_val);
                        z_temporal[r * 16u + c] = zz_u16_enc(dt);
                        z_spatial[r * 16u + c] = zz_u16_enc(ds);
                        sad_t += (uint64_t)iabs32(dt);
                        sad_s += (uint64_t)iabs32(ds);
                    }
                }
                for (g = 0u; g < 16u; ++g) {
                    uint32_t ct, cs;
                    (void)select_group16_u16(z_temporal + g * 16u, raw_bits, &ct);
                    (void)select_group16_u16(z_spatial + g * 16u, raw_bits, &cs);
                    bits_t += ct;
                    bits_s += cs;
                }
                use_temporal = (bits_t < bits_s) || (bits_t == bits_s && sad_t < sad_s);
                if (hz_bw_write(&bw, use_temporal ? 1u : 0u, 1u) != HZ_OK) return HZ_ERR_TRUNC;
                memcpy(z, use_temporal ? z_temporal : z_spatial, sizeof(z));
            } else {
                for (r = 0u; r < 16u; ++r) {
                    for (c = 0u; c < 16u; ++c) {
                        uint32_t x = x0 + c, y = y0 + r;
                        size_t idx = (size_t)y * stride + (size_t)x;
                        z[r * 16u + c] = zz_u16_enc((int32_t)cur[idx] - med_predict_u16(cur, pad_w, x, y, max_val, mid_val));
                    }
                }
            }
#else
            if (is_pframe) {
                uint64_t sad_t = 0u, sad_s = 0u;
                for (r = 0u; r < 16u; ++r) {
                    for (c = 0u; c < 16u; ++c) {
                        uint32_t x = x0 + c, y = y0 + r;
                        size_t idx = (size_t)y * stride + (size_t)x;
                        int32_t v = (int32_t)cur[idx];
                        int32_t dt = v - (int32_t)prev[idx];
                        int32_t ds = v - med_predict_u16(cur, pad_w, x, y, max_val, mid_val);
                        sad_t += (uint64_t)(dt < 0 ? -dt : dt);
                        sad_s += (uint64_t)(ds < 0 ? -ds : ds);
                    }
                }
                use_temporal = (sad_t < sad_s);
                if (hz_bw_write(&bw, use_temporal ? 1u : 0u, 1u) != HZ_OK) {
                    return HZ_ERR_TRUNC;
                }
            }

            for (r = 0u; r < 16u; ++r) {
                for (c = 0u; c < 16u; ++c) {
                    uint32_t x = x0 + c, y = y0 + r;
                    size_t idx = (size_t)y * stride + (size_t)x;
                    int32_t base = use_temporal ? (int32_t)prev[idx]
                                                : med_predict_u16(cur, pad_w, x, y, max_val, mid_val);
                    z[r * 16u + c] = zz_u16_enc((int32_t)cur[idx] - base);
                }
            }

#endif

            for (g = 0u; g < 16u; ++g) {
                int rc = encode_group16_u16(&bw, &z[g * 16u], raw_bits);
                if (rc != HZ_OK) {
                    return rc;
                }
            }
        }
    }

    if (hz_bw_flush(&bw) != HZ_OK) {
        return HZ_ERR_TRUNC;
    }
    *out_len = hz_bw_bytes_written(&bw);
    return HZ_OK;
}

static int decode_plane_u16(const uint8_t *in_buf, size_t in_len,
                            const uint16_t *prev, uint32_t pad_w, uint32_t pad_h,
                            uint32_t bit_depth, int is_pframe, uint16_t *out_cur)
{
    hz_br_t br;
    int32_t max_val = (1 << bit_depth) - 1;
    int32_t mid_val = 1 << (bit_depth - 1u);
    unsigned int raw_bits = (unsigned int)(bit_depth + 1u);
    uint32_t max_z = (uint32_t)(max_val * 2);
    uint32_t tiles_x, tiles_y, ty, tx, r, c, g;
    size_t stride = (size_t)pad_w;

    if (!in_buf || !out_cur || pad_w == 0u || pad_h == 0u ||
        (pad_w & 15u) != 0u || (pad_h & 15u) != 0u) {
        return HZ_ERR_FORMAT;
    }
    if (is_pframe && !prev) {
        return HZ_ERR_PARAM;
    }

    tiles_x = pad_w >> 4;
    tiles_y = pad_h >> 4;
    hz_br_init(&br, in_buf, in_len);

    for (ty = 0u; ty < tiles_y; ++ty) {
        for (tx = 0u; tx < tiles_x; ++tx) {
            uint32_t x0 = tx << 4;
            uint32_t y0 = ty << 4;
            uint32_t skip_bit = 0u, mode_bit = 0u;
            uint32_t z[256];
            int use_temporal = 0;

            if (br_get_checked(&br, 1u, &skip_bit) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
            if (skip_bit != 0u) {
                if (!is_pframe) {
                    return HZ_ERR_FORMAT;
                }
                for (r = 0u; r < 16u; ++r) {
                    size_t base = (size_t)(y0 + r) * stride + (size_t)x0;
                    memcpy(out_cur + base, prev + base, 16u * sizeof(uint16_t));
                }
                continue;
            }

            if (is_pframe) {
                if (br_get_checked(&br, 1u, &mode_bit) != HZ_OK) {
                    return HZ_ERR_TRUNC;
                }
                use_temporal = (mode_bit != 0u);
            }

            for (g = 0u; g < 16u; ++g) {
                int rc = decode_group16_u16(&br, &z[g * 16u], raw_bits, max_z);
                if (rc != HZ_OK) {
                    return rc;
                }
            }

            for (r = 0u; r < 16u; ++r) {
                for (c = 0u; c < 16u; ++c) {
                    uint32_t x = x0 + c, y = y0 + r;
                    size_t idx = (size_t)y * stride + (size_t)x;
                    int32_t base = use_temporal ? (int32_t)prev[idx]
                                                : med_predict_u16(out_cur, pad_w, x, y, max_val, mid_val);
                    int32_t v = base + zz_u16_dec(z[r * 16u + c]);
                    if (v < 0 || v > max_val) {
                        return HZ_ERR_FORMAT;
                    }
                    out_cur[idx] = (uint16_t)v;
                }
            }
        }
    }

    return br_check_finish(&br);
}

/* ============================================================================
 * Mode L v1.1 Batch ("HZLB") Encode & Decode
 * ============================================================================ */

static int encode_lossless_frame_v11(
    const uint8_t *cur_yuv, const uint8_t *prev_yuv,
    uint32_t width, uint32_t height, int is_pframe,
    uint8_t *out_buf, size_t out_cap, size_t *out_len)
{
    uint32_t tw_y, th_y, tw_c, th_c, cw, ch;
    size_t y_bytes, uv_bytes, frame_bytes, pos, len_y = 0u, len_u = 0u, len_v = 0u;
    const uint8_t *cur_y, *cur_u, *cur_v, *prev_y, *prev_u, *prev_v;
    uint32_t raw_crc;
    int rc;

    if (!cur_yuv || !out_buf || !out_len || width == 0u || height == 0u ||
        (width & 1u) != 0u || (height & 1u) != 0u || out_cap < 16u) {
        return HZ_ERR_PARAM;
    }
    if (is_pframe && !prev_yuv) {
        return HZ_ERR_PARAM;
    }
    if (hzv_pick_tile_shape(width, height, &tw_y, &th_y) != HZ_OK) {
        return HZ_ERR_FORMAT;
    }
    cw = width / 2u;
    ch = height / 2u;
    if (hzv_pick_tile_shape(cw, ch, &tw_c, &th_c) != HZ_OK) {
        return HZ_ERR_FORMAT;
    }

    y_bytes = (size_t)width * (size_t)height;
    uv_bytes = (size_t)cw * (size_t)ch;
    frame_bytes = y_bytes + 2u * uv_bytes;

    cur_y = cur_yuv;
    cur_u = cur_y + y_bytes;
    cur_v = cur_u + uv_bytes;
    prev_y = is_pframe ? prev_yuv : NULL;
    prev_u = is_pframe ? (prev_yuv + y_bytes) : NULL;
    prev_v = is_pframe ? (prev_u + uv_bytes) : NULL;

    pos = 16u;
    rc = encode_plane_u8(cur_y, prev_y, width, height, tw_y, th_y, is_pframe,
                         out_buf + pos, out_cap - pos, &len_y);
    if (rc != HZ_OK) {
        return rc;
    }
    pos += len_y;

    rc = encode_plane_u8(cur_u, prev_u, cw, ch, tw_c, th_c, is_pframe,
                         out_buf + pos, out_cap - pos, &len_u);
    if (rc != HZ_OK) {
        return rc;
    }
    pos += len_u;

    rc = encode_plane_u8(cur_v, prev_v, cw, ch, tw_c, th_c, is_pframe,
                         out_buf + pos, out_cap - pos, &len_v);
    if (rc != HZ_OK) {
        return rc;
    }
    pos += len_v;

    raw_crc = hz_crc32(cur_yuv, frame_bytes);
    hz_wr_u32le(out_buf + 0u, (uint32_t)len_y);
    hz_wr_u32le(out_buf + 4u, (uint32_t)len_u);
    hz_wr_u32le(out_buf + 8u, (uint32_t)len_v);
    hz_wr_u32le(out_buf + 12u, raw_crc);
    *out_len = pos;
    return HZ_OK;
}

static int decode_lossless_frame_v11(
    const uint8_t *in_buf, size_t in_len, const uint8_t *prev_yuv,
    uint32_t width, uint32_t height, int is_pframe, uint8_t *out_yuv)
{
    uint32_t tw_y, th_y, tw_c, th_c, cw, ch;
    uint32_t len_y, len_u, len_v, raw_crc;
    size_t y_bytes, uv_bytes, frame_bytes, pos;
    uint8_t *out_y, *out_u, *out_v;
    const uint8_t *prev_y, *prev_u, *prev_v;
    int rc;

    if (!in_buf || !out_yuv || in_len < 16u || width == 0u || height == 0u ||
        (width & 1u) != 0u || (height & 1u) != 0u) {
        return HZ_ERR_FORMAT;
    }
    if (is_pframe && !prev_yuv) {
        return HZ_ERR_PARAM;
    }
    if (hzv_pick_tile_shape(width, height, &tw_y, &th_y) != HZ_OK) {
        return HZ_ERR_FORMAT;
    }
    cw = width / 2u;
    ch = height / 2u;
    if (hzv_pick_tile_shape(cw, ch, &tw_c, &th_c) != HZ_OK) {
        return HZ_ERR_FORMAT;
    }

    len_y = hz_rd_u32le(in_buf + 0u);
    len_u = hz_rd_u32le(in_buf + 4u);
    len_v = hz_rd_u32le(in_buf + 8u);
    raw_crc = hz_rd_u32le(in_buf + 12u);
    if ((uint64_t)16u + (uint64_t)len_y + (uint64_t)len_u + (uint64_t)len_v != (uint64_t)in_len) {
        return HZ_ERR_FORMAT;
    }

    y_bytes = (size_t)width * (size_t)height;
    uv_bytes = (size_t)cw * (size_t)ch;
    frame_bytes = y_bytes + 2u * uv_bytes;

    out_y = out_yuv;
    out_u = out_y + y_bytes;
    out_v = out_u + uv_bytes;
    prev_y = is_pframe ? prev_yuv : NULL;
    prev_u = is_pframe ? (prev_yuv + y_bytes) : NULL;
    prev_v = is_pframe ? (prev_u + uv_bytes) : NULL;

    pos = 16u;
    rc = decode_plane_u8(in_buf + pos, len_y, prev_y, width, height, tw_y, th_y, is_pframe, out_y);
    if (rc != HZ_OK) {
        return rc;
    }
    pos += len_y;

    rc = decode_plane_u8(in_buf + pos, len_u, prev_u, cw, ch, tw_c, th_c, is_pframe, out_u);
    if (rc != HZ_OK) {
        return rc;
    }
    pos += len_u;

    rc = decode_plane_u8(in_buf + pos, len_v, prev_v, cw, ch, tw_c, th_c, is_pframe, out_v);
    if (rc != HZ_OK) {
        return rc;
    }

    if (hz_crc32(out_yuv, frame_bytes) != raw_crc) {
        return HZ_ERR_CRC;
    }
    return HZ_OK;
}

int hzv_model_encode_hzlb_batch(
    const uint8_t *frames_yuv, uint32_t n_frames, uint32_t width, uint32_t height,
    uint32_t gop_size, uint8_t **out_blob, size_t *out_len)
{
    uint32_t n_gops, g;
    size_t frame_bytes, max_frame_cap, hdr_sz, tot_sz, pos;
    uint8_t **gop_bufs = NULL;
    size_t *gop_lens = NULL;
    uint8_t *tmp_frame = NULL;
    uint8_t *blob = NULL;
    int rc = HZ_OK;

    if (!frames_yuv || !out_blob || !out_len || n_frames == 0u || gop_size == 0u ||
        width == 0u || height == 0u || (width & 1u) != 0u || (height & 1u) != 0u) {
        return HZ_ERR_PARAM;
    }
    *out_blob = NULL;
    *out_len = 0u;

    frame_bytes = (size_t)width * (size_t)height * 3u / 2u;
    max_frame_cap = frame_bytes + (frame_bytes >> 2) + 4096u;
    n_gops = (n_frames + gop_size - 1u) / gop_size;

    gop_bufs = (uint8_t **)calloc((size_t)n_gops, sizeof(uint8_t *));
    gop_lens = (size_t *)calloc((size_t)n_gops, sizeof(size_t));
    tmp_frame = (uint8_t *)malloc(max_frame_cap);
    if (!gop_bufs || !gop_lens || !tmp_frame) {
        rc = HZ_ERR_NOMEM;
        goto cleanup;
    }

    for (g = 0u; g < n_gops; ++g) {
        uint32_t f0 = g * gop_size;
        uint32_t f1 = f0 + gop_size;
        uint32_t nf, i;
        size_t cap, gpos;
        uint8_t *buf;
        if (f1 > n_frames) {
            f1 = n_frames;
        }
        nf = f1 - f0;
        cap = 16u + (size_t)nf * (frame_bytes + 512u);
        buf = (uint8_t *)malloc(cap);
        if (!buf) {
            rc = HZ_ERR_NOMEM;
            goto cleanup;
        }
        hz_wr_u32le(buf, nf);
        gpos = 4u;

        for (i = 0u; i < nf; ++i) {
            uint32_t fi = f0 + i;
            const uint8_t *cur = frames_yuv + (size_t)fi * frame_bytes;
            const uint8_t *prev = (i == 0u) ? NULL : (cur - frame_bytes);
            size_t flen = 0u;
            rc = encode_lossless_frame_v11(cur, prev, width, height, i != 0u,
                                           tmp_frame, max_frame_cap, &flen);
            if (rc != HZ_OK) {
                free(buf);
                goto cleanup;
            }
            if (gpos + 4u + flen > cap) {
                size_t new_cap = (gpos + 4u + flen) * 2u;
                uint8_t *nb = (uint8_t *)realloc(buf, new_cap);
                if (!nb) {
                    free(buf);
                    rc = HZ_ERR_NOMEM;
                    goto cleanup;
                }
                buf = nb;
                cap = new_cap;
            }
            hz_wr_u32le(buf + gpos, (uint32_t)flen);
            gpos += 4u;
            memcpy(buf + gpos, tmp_frame, flen);
            gpos += flen;
        }
        gop_bufs[g] = buf;
        gop_lens[g] = gpos;
    }

    hdr_sz = 16u + 4u * (size_t)n_gops;
    tot_sz = hdr_sz + 4u;
    for (g = 0u; g < n_gops; ++g) {
        tot_sz += gop_lens[g];
    }

    blob = (uint8_t *)malloc(tot_sz);
    if (!blob) {
        rc = HZ_ERR_NOMEM;
        goto cleanup;
    }
    blob[0] = 'H'; blob[1] = 'Z'; blob[2] = 'L'; blob[3] = 'B';
    hz_wr_u32le(blob + 4u, n_frames);
    hz_wr_u32le(blob + 8u, gop_size);
    hz_wr_u32le(blob + 12u, n_gops);

    pos = hdr_sz;
    for (g = 0u; g < n_gops; ++g) {
        hz_wr_u32le(blob + 16u + 4u * (size_t)g, (uint32_t)gop_lens[g]);
        memcpy(blob + pos, gop_bufs[g], gop_lens[g]);
        pos += gop_lens[g];
    }
    hz_wr_u32le(blob + pos, hz_crc32(blob, pos));
    *out_blob = blob;
    *out_len = tot_sz;

cleanup:
    if (gop_bufs) {
        for (g = 0u; g < n_gops; ++g) {
            free(gop_bufs[g]);
        }
        free(gop_bufs);
    }
    free(gop_lens);
    free(tmp_frame);
    return rc;
}

int hzv_model_decode_hzlb_batch(
    const uint8_t *blob, size_t blob_len, uint32_t width, uint32_t height,
    uint8_t *out_yuv, uint32_t max_frames, uint32_t *out_frames)
{
    uint32_t stored_crc, n_frames, gop_size, n_gops, g;
    size_t hdr_sz, frame_bytes, pos;

    if (!blob || !out_yuv || !out_frames || blob_len < 20u) {
        return HZ_ERR_FORMAT;
    }
    if (blob[0] != 'H' || blob[1] != 'Z' || blob[2] != 'L' || blob[3] != 'B') {
        return HZ_ERR_FORMAT;
    }

    stored_crc = hz_rd_u32le(blob + blob_len - 4u);
    if (hz_crc32(blob, blob_len - 4u) != stored_crc) {
        return HZ_ERR_CRC;
    }

    n_frames = hz_rd_u32le(blob + 4u);
    gop_size = hz_rd_u32le(blob + 8u);
    n_gops   = hz_rd_u32le(blob + 12u);
    if (n_frames == 0u || gop_size == 0u || n_frames > max_frames ||
        n_gops != (n_frames + gop_size - 1u) / gop_size) {
        return HZ_ERR_FORMAT;
    }

    if ((uint64_t)n_gops > ((uint64_t)blob_len - 20u) / 4u) {
        return HZ_ERR_FORMAT;
    }
    hdr_sz = 16u + 4u * (size_t)n_gops;
    if (hdr_sz + 4u > blob_len) {
        return HZ_ERR_TRUNC;
    }

    frame_bytes = (size_t)width * (size_t)height * 3u / 2u;
    pos = hdr_sz;
    for (g = 0u; g < n_gops; ++g) {
        uint32_t gl = hz_rd_u32le(blob + 16u + 4u * (size_t)g);
        uint32_t f0 = g * gop_size;
        uint32_t f1 = f0 + gop_size;
        uint32_t nf, i;
        const uint8_t *gb;
        size_t gpos;

        if (f1 > n_frames) {
            f1 = n_frames;
        }
        nf = f1 - f0;
        if ((uint64_t)pos + (uint64_t)gl > (uint64_t)(blob_len - 4u)) {
            return HZ_ERR_TRUNC;
        }
        gb = blob + pos;
        pos += (size_t)gl;

        if (gl < 4u || hz_rd_u32le(gb) != nf) {
            return HZ_ERR_FORMAT;
        }
        gpos = 4u;
        for (i = 0u; i < nf; ++i) {
            uint32_t flen;
            uint8_t *dst;
            const uint8_t *prev;
            int rc;
            if (gpos + 4u > (size_t)gl) {
                return HZ_ERR_TRUNC;
            }
            flen = hz_rd_u32le(gb + gpos);
            gpos += 4u;
            if ((uint64_t)gpos + (uint64_t)flen > (uint64_t)gl) {
                return HZ_ERR_TRUNC;
            }
            dst = out_yuv + (size_t)(f0 + i) * frame_bytes;
            prev = (i == 0u) ? NULL : (dst - frame_bytes);
            rc = decode_lossless_frame_v11(gb + gpos, (size_t)flen, prev,
                                           width, height, i != 0u, dst);
            if (rc != HZ_OK) {
                return rc;
            }
            gpos += (size_t)flen;
        }
        if (gpos != (size_t)gl) {
            return HZ_ERR_FORMAT;
        }
    }

    if (pos != blob_len - 4u) {
        return HZ_ERR_FORMAT;
    }
    *out_frames = n_frames;
    return HZ_OK;
}

/* ============================================================================
 * Mode L v2.0 Universal Batch ("HZL2", 8/10-bit, any WxH, 420/422/444)
 * ============================================================================ */

int hzv_model_encode_hzl2_batch(
    const uint8_t *frames_raw, uint32_t n_frames,
    uint32_t width, uint32_t height, uint32_t chroma_w, uint32_t chroma_h,
    uint32_t bit_depth, uint32_t gop_size, uint8_t **out_blob, size_t *out_len)
{
    uint32_t pad_wy, pad_hy, pad_wc, pad_hc, n_gops, g;
    size_t bps, y_bytes, uv_bytes, frame_bytes;
    size_t py_elems, pc_elems, py_bytes, pc_bytes, pad_frame_bytes, max_frame_cap;
    uint8_t **gop_bufs = NULL;
    size_t *gop_lens = NULL;
    uint8_t *cur_pad_u8 = NULL, *prev_pad_u8 = NULL;
    uint16_t *cur_pad_u16 = NULL, *prev_pad_u16 = NULL;
    uint8_t *tmp_frame = NULL;
    uint8_t *blob = NULL;
    size_t hdr_sz, tot_sz, pos;
    int rc = HZ_OK;

    if (!frames_raw || !out_blob || !out_len || n_frames == 0u || gop_size == 0u ||
        width == 0u || height == 0u || chroma_w == 0u || chroma_h == 0u ||
        (bit_depth != 8u && bit_depth != 10u)) {
        return HZ_ERR_PARAM;
    }
    *out_blob = NULL;
    *out_len = 0u;

    bps = (bit_depth > 8u) ? 2u : 1u;
    y_bytes = (size_t)width * (size_t)height * bps;
    uv_bytes = (size_t)chroma_w * (size_t)chroma_h * bps;
    frame_bytes = y_bytes + 2u * uv_bytes;

    pad_wy = (width + 15u) & ~15u;
    pad_hy = (height + 15u) & ~15u;
    pad_wc = (chroma_w + 15u) & ~15u;
    pad_hc = (chroma_h + 15u) & ~15u;

    py_elems = (size_t)pad_wy * (size_t)pad_hy;
    pc_elems = (size_t)pad_wc * (size_t)pad_hc;
    py_bytes = py_elems * bps;
    pc_bytes = pc_elems * bps;
    pad_frame_bytes = py_bytes + 2u * pc_bytes;
    max_frame_cap = pad_frame_bytes + (pad_frame_bytes >> 1) + 8192u;
    n_gops = (n_frames + gop_size - 1u) / gop_size;

    gop_bufs = (uint8_t **)calloc((size_t)n_gops, sizeof(uint8_t *));
    gop_lens = (size_t *)calloc((size_t)n_gops, sizeof(size_t));
    tmp_frame = (uint8_t *)malloc(max_frame_cap);
    if (!gop_bufs || !gop_lens || !tmp_frame) {
        rc = HZ_ERR_NOMEM;
        goto cleanup;
    }

    if (bit_depth == 8u) {
        cur_pad_u8 = (uint8_t *)malloc(pad_frame_bytes);
        prev_pad_u8 = (uint8_t *)malloc(pad_frame_bytes);
        if (!cur_pad_u8 || !prev_pad_u8) {
            rc = HZ_ERR_NOMEM;
            goto cleanup;
        }
    } else {
        size_t tot_elems = py_elems + 2u * pc_elems;
        cur_pad_u16 = (uint16_t *)malloc(tot_elems * sizeof(uint16_t));
        prev_pad_u16 = (uint16_t *)malloc(tot_elems * sizeof(uint16_t));
        if (!cur_pad_u16 || !prev_pad_u16) {
            rc = HZ_ERR_NOMEM;
            goto cleanup;
        }
    }

    for (g = 0u; g < n_gops; ++g) {
        uint32_t f0 = g * gop_size;
        uint32_t f1 = f0 + gop_size;
        uint32_t nf, i;
        size_t cap, gpos;
        uint8_t *buf;
        if (f1 > n_frames) {
            f1 = n_frames;
        }
        nf = f1 - f0;
        cap = 16u + (size_t)nf * (frame_bytes + 1024u);
        buf = (uint8_t *)malloc(cap);
        if (!buf) {
            rc = HZ_ERR_NOMEM;
            goto cleanup;
        }
        hz_wr_u32le(buf, nf);
        gpos = 4u;

        for (i = 0u; i < nf; ++i) {
            uint32_t fi = f0 + i;
            const uint8_t *raw = frames_raw + (size_t)fi * frame_bytes;
            const uint8_t *ry = raw;
            const uint8_t *ru = ry + y_bytes;
            const uint8_t *rv = ru + uv_bytes;
            size_t fpos = 16u, len_y = 0u, len_u = 0u, len_v = 0u;
            uint32_t raw_crc;

            if (bit_depth == 8u) {
                uint8_t *cy = cur_pad_u8;
                uint8_t *cu = cy + py_elems;
                uint8_t *cv = cu + pc_elems;
                const uint8_t *py = (i == 0u) ? NULL : prev_pad_u8;
                const uint8_t *pu = (i == 0u) ? NULL : (prev_pad_u8 + py_elems);
                const uint8_t *pv = (i == 0u) ? NULL : (prev_pad_u8 + py_elems + pc_elems);
                uint8_t *swp;

                hzv_pad_plane_u8_edge(ry, width, height, cy, pad_wy, pad_hy);
                hzv_pad_plane_u8_edge(ru, chroma_w, chroma_h, cu, pad_wc, pad_hc);
                hzv_pad_plane_u8_edge(rv, chroma_w, chroma_h, cv, pad_wc, pad_hc);

                rc = encode_plane_u8(cy, py, pad_wy, pad_hy, 16u, 16u, i != 0u,
                                     tmp_frame + fpos, max_frame_cap - fpos, &len_y);
                if (rc == HZ_OK) {
                    fpos += len_y;
                    rc = encode_plane_u8(cu, pu, pad_wc, pad_hc, 16u, 16u, i != 0u,
                                         tmp_frame + fpos, max_frame_cap - fpos, &len_u);
                }
                if (rc == HZ_OK) {
                    fpos += len_u;
                    rc = encode_plane_u8(cv, pv, pad_wc, pad_hc, 16u, 16u, i != 0u,
                                         tmp_frame + fpos, max_frame_cap - fpos, &len_v);
                }
                swp = prev_pad_u8; prev_pad_u8 = cur_pad_u8; cur_pad_u8 = swp;
            } else {
                uint16_t *cy = cur_pad_u16;
                uint16_t *cu = cy + py_elems;
                uint16_t *cv = cu + pc_elems;
                const uint16_t *py = (i == 0u) ? NULL : prev_pad_u16;
                const uint16_t *pu = (i == 0u) ? NULL : (prev_pad_u16 + py_elems);
                const uint16_t *pv = (i == 0u) ? NULL : (prev_pad_u16 + py_elems + pc_elems);
                uint16_t *swp;

                hzv_pad_plane_u16le_edge(ry, width, height, cy, pad_wy, pad_hy);
                hzv_pad_plane_u16le_edge(ru, chroma_w, chroma_h, cu, pad_wc, pad_hc);
                hzv_pad_plane_u16le_edge(rv, chroma_w, chroma_h, cv, pad_wc, pad_hc);

                rc = encode_plane_u16(cy, py, pad_wy, pad_hy, bit_depth, i != 0u,
                                      tmp_frame + fpos, max_frame_cap - fpos, &len_y);
                if (rc == HZ_OK) {
                    fpos += len_y;
                    rc = encode_plane_u16(cu, pu, pad_wc, pad_hc, bit_depth, i != 0u,
                                          tmp_frame + fpos, max_frame_cap - fpos, &len_u);
                }
                if (rc == HZ_OK) {
                    fpos += len_u;
                    rc = encode_plane_u16(cv, pv, pad_wc, pad_hc, bit_depth, i != 0u,
                                          tmp_frame + fpos, max_frame_cap - fpos, &len_v);
                }
                swp = prev_pad_u16; prev_pad_u16 = cur_pad_u16; cur_pad_u16 = swp;
            }

            if (rc != HZ_OK) {
                free(buf);
                goto cleanup;
            }
            fpos += len_v;

            raw_crc = hz_crc32(raw, frame_bytes);
            hz_wr_u32le(tmp_frame + 0u, (uint32_t)len_y);
            hz_wr_u32le(tmp_frame + 4u, (uint32_t)len_u);
            hz_wr_u32le(tmp_frame + 8u, (uint32_t)len_v);
            hz_wr_u32le(tmp_frame + 12u, raw_crc);

            if (gpos + 4u + fpos > cap) {
                size_t new_cap = (gpos + 4u + fpos) * 2u;
                uint8_t *nb = (uint8_t *)realloc(buf, new_cap);
                if (!nb) {
                    free(buf);
                    rc = HZ_ERR_NOMEM;
                    goto cleanup;
                }
                buf = nb;
                cap = new_cap;
            }
            hz_wr_u32le(buf + gpos, (uint32_t)fpos);
            gpos += 4u;
            memcpy(buf + gpos, tmp_frame, fpos);
            gpos += fpos;
        }
        gop_bufs[g] = buf;
        gop_lens[g] = gpos;
    }

    hdr_sz = 36u + 4u * (size_t)n_gops;
    tot_sz = hdr_sz + 4u;
    for (g = 0u; g < n_gops; ++g) {
        tot_sz += gop_lens[g];
    }

    blob = (uint8_t *)malloc(tot_sz);
    if (!blob) {
        rc = HZ_ERR_NOMEM;
        goto cleanup;
    }
    blob[0] = 'H'; blob[1] = 'Z'; blob[2] = 'L'; blob[3] = '2';
    hz_wr_u32le(blob + 4u,  n_frames);
    hz_wr_u32le(blob + 8u,  gop_size);
    hz_wr_u32le(blob + 12u, n_gops);
    hz_wr_u32le(blob + 16u, width);
    hz_wr_u32le(blob + 20u, height);
    hz_wr_u32le(blob + 24u, chroma_w);
    hz_wr_u32le(blob + 28u, chroma_h);
    hz_wr_u32le(blob + 32u, bit_depth);

    pos = hdr_sz;
    for (g = 0u; g < n_gops; ++g) {
        hz_wr_u32le(blob + 36u + 4u * (size_t)g, (uint32_t)gop_lens[g]);
        memcpy(blob + pos, gop_bufs[g], gop_lens[g]);
        pos += gop_lens[g];
    }
    hz_wr_u32le(blob + pos, hz_crc32(blob, pos));
    *out_blob = blob;
    *out_len = tot_sz;

cleanup:
    if (gop_bufs) {
        for (g = 0u; g < n_gops; ++g) {
            free(gop_bufs[g]);
        }
        free(gop_bufs);
    }
    free(gop_lens);
    free(cur_pad_u8);
    free(prev_pad_u8);
    free(cur_pad_u16);
    free(prev_pad_u16);
    free(tmp_frame);
    return rc;
}

int hzv_model_decode_hzl2_batch(
    const uint8_t *blob, size_t blob_len,
    uint32_t width, uint32_t height, uint32_t chroma_w, uint32_t chroma_h,
    uint32_t bit_depth, uint8_t *out_raw, uint32_t max_frames, uint32_t *out_frames)
{
    uint32_t stored_crc, n_frames, gop_size, n_gops, bw, bh, bcw, bch, bbd, g;
    uint32_t pad_wy, pad_hy, pad_wc, pad_hc;
    size_t hdr_sz, bps, y_bytes, uv_bytes, frame_bytes, py_elems, pc_elems, pos;
    uint8_t *cur_pad_u8 = NULL, *prev_pad_u8 = NULL;
    uint16_t *cur_pad_u16 = NULL, *prev_pad_u16 = NULL;
    int rc = HZ_OK;

    if (!blob || !out_raw || !out_frames || blob_len < 40u) {
        return HZ_ERR_FORMAT;
    }
    if (blob[0] != 'H' || blob[1] != 'Z' || blob[2] != 'L' || blob[3] != '2') {
        return HZ_ERR_FORMAT;
    }

    stored_crc = hz_rd_u32le(blob + blob_len - 4u);
    if (hz_crc32(blob, blob_len - 4u) != stored_crc) {
        return HZ_ERR_CRC;
    }

    n_frames = hz_rd_u32le(blob + 4u);
    gop_size = hz_rd_u32le(blob + 8u);
    n_gops   = hz_rd_u32le(blob + 12u);
    bw       = hz_rd_u32le(blob + 16u);
    bh       = hz_rd_u32le(blob + 20u);
    bcw      = hz_rd_u32le(blob + 24u);
    bch      = hz_rd_u32le(blob + 28u);
    bbd      = hz_rd_u32le(blob + 32u);

    if (n_frames == 0u || gop_size == 0u || n_frames > max_frames ||
        n_gops != (n_frames + gop_size - 1u) / gop_size) {
        return HZ_ERR_FORMAT;
    }
    if (bw != width || bh != height || bcw != chroma_w || bch != chroma_h || bbd != bit_depth) {
        return HZ_ERR_FORMAT;
    }
    if (bit_depth != 8u && bit_depth != 10u) {
        return HZ_ERR_UNSUPPORTED;
    }

    if ((uint64_t)n_gops > ((uint64_t)blob_len - 40u) / 4u) {
        return HZ_ERR_FORMAT;
    }
    hdr_sz = 36u + 4u * (size_t)n_gops;
    if (hdr_sz + 4u > blob_len) {
        return HZ_ERR_TRUNC;
    }

    bps = (bit_depth > 8u) ? 2u : 1u;
    y_bytes = (size_t)width * (size_t)height * bps;
    uv_bytes = (size_t)chroma_w * (size_t)chroma_h * bps;
    frame_bytes = y_bytes + 2u * uv_bytes;

    pad_wy = (width + 15u) & ~15u;
    pad_hy = (height + 15u) & ~15u;
    pad_wc = (chroma_w + 15u) & ~15u;
    pad_hc = (chroma_h + 15u) & ~15u;
    py_elems = (size_t)pad_wy * (size_t)pad_hy;
    pc_elems = (size_t)pad_wc * (size_t)pad_hc;

    if (bit_depth == 8u) {
        size_t sz = py_elems + 2u * pc_elems;
        cur_pad_u8 = (uint8_t *)malloc(sz);
        prev_pad_u8 = (uint8_t *)malloc(sz);
        if (!cur_pad_u8 || !prev_pad_u8) {
            rc = HZ_ERR_NOMEM;
            goto cleanup;
        }
    } else {
        size_t sz = (py_elems + 2u * pc_elems) * sizeof(uint16_t);
        cur_pad_u16 = (uint16_t *)malloc(sz);
        prev_pad_u16 = (uint16_t *)malloc(sz);
        if (!cur_pad_u16 || !prev_pad_u16) {
            rc = HZ_ERR_NOMEM;
            goto cleanup;
        }
    }

    pos = hdr_sz;
    for (g = 0u; g < n_gops; ++g) {
        uint32_t gl = hz_rd_u32le(blob + 36u + 4u * (size_t)g);
        uint32_t f0 = g * gop_size;
        uint32_t f1 = f0 + gop_size;
        uint32_t nf, i;
        const uint8_t *gb;
        size_t gpos;

        if (f1 > n_frames) {
            f1 = n_frames;
        }
        nf = f1 - f0;
        if ((uint64_t)pos + (uint64_t)gl > (uint64_t)(blob_len - 4u)) {
            rc = HZ_ERR_TRUNC;
            goto cleanup;
        }
        gb = blob + pos;
        pos += (size_t)gl;

        if (gl < 4u || hz_rd_u32le(gb) != nf) {
            rc = HZ_ERR_FORMAT;
            goto cleanup;
        }
        gpos = 4u;
        for (i = 0u; i < nf; ++i) {
            uint32_t flen, len_y, len_u, len_v, raw_crc;
            const uint8_t *fb;
            uint8_t *dst, *dy, *du, *dv;
            size_t fpos;

            if (gpos + 4u > (size_t)gl) {
                rc = HZ_ERR_TRUNC;
                goto cleanup;
            }
            flen = hz_rd_u32le(gb + gpos);
            gpos += 4u;
            if (flen < 16u || (uint64_t)gpos + (uint64_t)flen > (uint64_t)gl) {
                rc = HZ_ERR_TRUNC;
                goto cleanup;
            }

            fb = gb + gpos;
            len_y = hz_rd_u32le(fb + 0u);
            len_u = hz_rd_u32le(fb + 4u);
            len_v = hz_rd_u32le(fb + 8u);
            raw_crc = hz_rd_u32le(fb + 12u);
            if ((uint64_t)16u + (uint64_t)len_y + (uint64_t)len_u + (uint64_t)len_v != (uint64_t)flen) {
                rc = HZ_ERR_FORMAT;
                goto cleanup;
            }

            dst = out_raw + (size_t)(f0 + i) * frame_bytes;
            dy = dst;
            du = dy + y_bytes;
            dv = du + uv_bytes;
            fpos = 16u;

            if (bit_depth == 8u) {
                uint8_t *cy = cur_pad_u8;
                uint8_t *cu = cy + py_elems;
                uint8_t *cv = cu + pc_elems;
                const uint8_t *py = (i == 0u) ? NULL : prev_pad_u8;
                const uint8_t *pu = (i == 0u) ? NULL : (prev_pad_u8 + py_elems);
                const uint8_t *pv = (i == 0u) ? NULL : (prev_pad_u8 + py_elems + pc_elems);
                uint8_t *swp;

                rc = decode_plane_u8(fb + fpos, len_y, py, pad_wy, pad_hy, 16u, 16u, i != 0u, cy);
                if (rc == HZ_OK) {
                    fpos += len_y;
                    rc = decode_plane_u8(fb + fpos, len_u, pu, pad_wc, pad_hc, 16u, 16u, i != 0u, cu);
                }
                if (rc == HZ_OK) {
                    fpos += len_u;
                    rc = decode_plane_u8(fb + fpos, len_v, pv, pad_wc, pad_hc, 16u, 16u, i != 0u, cv);
                }
                if (rc != HZ_OK) {
                    goto cleanup;
                }
                hzv_crop_plane_u8(cy, pad_wy, dy, width, height);
                hzv_crop_plane_u8(cu, pad_wc, du, chroma_w, chroma_h);
                hzv_crop_plane_u8(cv, pad_wc, dv, chroma_w, chroma_h);
                swp = prev_pad_u8; prev_pad_u8 = cur_pad_u8; cur_pad_u8 = swp;
            } else {
                uint16_t *cy = cur_pad_u16;
                uint16_t *cu = cy + py_elems;
                uint16_t *cv = cu + pc_elems;
                const uint16_t *py = (i == 0u) ? NULL : prev_pad_u16;
                const uint16_t *pu = (i == 0u) ? NULL : (prev_pad_u16 + py_elems);
                const uint16_t *pv = (i == 0u) ? NULL : (prev_pad_u16 + py_elems + pc_elems);
                uint16_t *swp;

                rc = decode_plane_u16(fb + fpos, len_y, py, pad_wy, pad_hy, bit_depth, i != 0u, cy);
                if (rc == HZ_OK) {
                    fpos += len_y;
                    rc = decode_plane_u16(fb + fpos, len_u, pu, pad_wc, pad_hc, bit_depth, i != 0u, cu);
                }
                if (rc == HZ_OK) {
                    fpos += len_u;
                    rc = decode_plane_u16(fb + fpos, len_v, pv, pad_wc, pad_hc, bit_depth, i != 0u, cv);
                }
                if (rc != HZ_OK) {
                    goto cleanup;
                }
                hzv_crop_plane_u16le(cy, pad_wy, dy, width, height);
                hzv_crop_plane_u16le(cu, pad_wc, du, chroma_w, chroma_h);
                hzv_crop_plane_u16le(cv, pad_wc, dv, chroma_w, chroma_h);
                swp = prev_pad_u16; prev_pad_u16 = cur_pad_u16; cur_pad_u16 = swp;
            }

            if (hz_crc32(dst, frame_bytes) != raw_crc) {
                rc = HZ_ERR_CRC;
                goto cleanup;
            }
            gpos += (size_t)flen;
        }
        if (gpos != (size_t)gl) {
            rc = HZ_ERR_FORMAT;
            goto cleanup;
        }
    }

    if (pos != blob_len - 4u) {
        rc = HZ_ERR_FORMAT;
        goto cleanup;
    }
    *out_frames = n_frames;

cleanup:
    free(cur_pad_u8);
    free(prev_pad_u8);
    free(cur_pad_u16);
    free(prev_pad_u16);
    return rc;
}

/* ============================================================================
 * Mode V v1.1 (HZVG) Plane Unpacker
 * ============================================================================ */

static int16_t zz16_dec(uint32_t z)
{
    int32_t v = (z & 1u) ? (-(int32_t)(z >> 1) - 1) : (int32_t)(z >> 1);
    return (int16_t)v;
}

static int decode_dc_group16_v11(hz_br_t *br, uint32_t *zvals, uint32_t count)
{
    uint32_t h = 0u, i;
    if (br_get_checked(br, 4u, &h) != HZ_OK) {
        return HZ_ERR_TRUNC;
    }
    if (h == 15u) {
        for (i = 0u; i < count; ++i) {
            if (br_get_checked(br, 16u, &zvals[i]) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
        }
        return HZ_OK;
    }
    for (i = 0u; i < count; ++i) {
        uint32_t q = 0u, bit = 0u, low = 0u, v;
        for (;;) {
            if (br_get_checked(br, 1u, &bit) != HZ_OK) {
                return HZ_ERR_TRUNC;
            }
            if (bit == 0u) {
                break;
            }
            q++;
            if (q > 20u) {
                return HZ_ERR_FORMAT;
            }
        }
        if (h > 0u && br_get_checked(br, h, &low) != HZ_OK) {
            return HZ_ERR_TRUNC;
        }
        v = (q << h) | low;
        if (v > 65535u) {
            return HZ_ERR_FORMAT;
        }
        zvals[i] = v;
    }
    return HZ_OK;
}

int hzv_modev11_unpack_plane(
    const uint8_t *in_buf, size_t in_len, uint32_t n_tiles,
    uint8_t *tiers_out, int16_t *dc_q_out,
    uint16_t *low64_scale_fp16_out, uint16_t *low64_q12_out,
    uint32_t *e2b_tile_sel_out, uint32_t *e2b_meta_y_out, uint32_t *e2b_q24_out)
{
    uint32_t stored_crc, s_tiles, n_dc, n_low64, n_e2b;
    uint64_t need_bulk64;
    size_t need_bulk, bit_bytes_avail, pos;
    hz_br_t br;
    uint32_t c_dc = 0u, c_low64 = 0u, c_e2b = 0u, i;

    if (!in_buf || !tiers_out || !dc_q_out || !low64_scale_fp16_out || !low64_q12_out ||
        !e2b_tile_sel_out || !e2b_meta_y_out || !e2b_q24_out || in_len < 20u || n_tiles == 0u) {
        return HZ_ERR_FORMAT;
    }

    stored_crc = hz_rd_u32le(in_buf + in_len - 4u);
    if (hz_crc32(in_buf, in_len - 4u) != stored_crc) {
        return HZ_ERR_CRC;
    }

    s_tiles = hz_rd_u32le(in_buf + 0u);
    n_dc    = hz_rd_u32le(in_buf + 4u);
    n_low64 = hz_rd_u32le(in_buf + 8u);
    n_e2b   = hz_rd_u32le(in_buf + 12u);
    if (s_tiles != n_tiles) {
        return HZ_ERR_FORMAT;
    }

    need_bulk64 = (uint64_t)n_low64 * 26u + (uint64_t)n_e2b * 104u;
    if (need_bulk64 > (uint64_t)(in_len - 20u)) {
        return HZ_ERR_TRUNC;
    }
    need_bulk = (size_t)need_bulk64;
    bit_bytes_avail = in_len - 20u - need_bulk;

    hz_br_init(&br, in_buf + 16u, bit_bytes_avail);
    for (i = 0u; i < n_tiles; ++i) {
        uint32_t tv = 0u;
        if (br_get_checked(&br, 2u, &tv) != HZ_OK) {
            return HZ_ERR_TRUNC;
        }
        tiers_out[i] = (uint8_t)tv;
        dc_q_out[i] = 0;
        if (tv > 0u) {
            c_dc++;
        }
        if (tv == 2u) {
            c_low64++;
        }
        if (tv == 3u) {
            c_e2b++;
        }
    }
    if (c_dc != n_dc || c_low64 != n_low64 || c_e2b != n_e2b) {
        return HZ_ERR_FORMAT;
    }

    if (n_dc > 0u) {
        uint32_t grp[16];
        uint32_t cur_idx[16];
        uint32_t gpos = 0u, k;
        for (i = 0u; i < n_tiles; ++i) {
            if (tiers_out[i] != 0u) {
                cur_idx[gpos++] = i;
                if (gpos == 16u) {
                    int rc = decode_dc_group16_v11(&br, grp, 16u);
                    if (rc != HZ_OK) {
                        return rc;
                    }
                    for (k = 0u; k < 16u; ++k) {
                        dc_q_out[cur_idx[k]] = zz16_dec(grp[k]);
                    }
                    gpos = 0u;
                }
            }
        }
        if (gpos > 0u) {
            int rc = decode_dc_group16_v11(&br, grp, gpos);
            if (rc != HZ_OK) {
                return rc;
            }
            for (k = 0u; k < gpos; ++k) {
                dc_q_out[cur_idx[k]] = zz16_dec(grp[k]);
            }
        }
    }
    if (br_check_finish(&br) != HZ_OK) {
        return HZ_ERR_FORMAT;
    }

    pos = 16u + bit_bytes_avail;
    for (i = 0u; i < n_tiles; ++i) {
        if (tiers_out[i] == 2u) {
            uint16_t *q12 = low64_q12_out + (size_t)i * 16u;
            uint32_t p;
            low64_scale_fp16_out[i] = hz_rd_u16le(in_buf + pos);
            pos += 2u;
            for (p = 0u; p < 16u; p += 2u) {
                uint32_t b0 = (uint32_t)in_buf[pos++];
                uint32_t b1 = (uint32_t)in_buf[pos++];
                uint32_t b2 = (uint32_t)in_buf[pos++];
                q12[p]      = (uint16_t)(b0 | ((b1 & 0x0Fu) << 8));
                q12[p + 1u] = (uint16_t)((b1 >> 4) | (b2 << 4));
            }
        }
    }

    for (i = 0u; i < n_tiles; ++i) {
        if (tiers_out[i] == 3u) {
            uint32_t *q24 = e2b_q24_out + (size_t)i * 32u;
            uint32_t l;
            e2b_tile_sel_out[i] = hz_rd_u32le(in_buf + pos);
            e2b_meta_y_out[i]   = hz_rd_u32le(in_buf + pos + 4u);
            pos += 8u;
            for (l = 0u; l < 32u; ++l) {
                q24[l] = hz_rd_u24le(in_buf + pos);
                pos += 3u;
            }
        }
    }

    if (pos != in_len - 4u) {
        return HZ_ERR_FORMAT;
    }
    return HZ_OK;
}
