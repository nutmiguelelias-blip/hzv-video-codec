/*
 * hzv_container.c - Portable C99 .hzv Container, Streaming Decoder/Encoder,
 *                   HZVI/HZVF Seek Index, HZVM Metadata, SHA-256 & High-Level Pipelines
 *
 * Pure C99, scalar, endian-safe, alignment-safe, bounds-checked, zero UB.
 * Supports:
 *   - Decode: Mode L v1.1 (HZLG), Mode L v2.0 (HZL2 8/10-bit),
 *             Mode V v1.1 (HZVG), Mode V v1.2 (HZV2), Mode V v2.0 (HZV3 8/10-bit)
 *   - Encode: Mode L v2.0 (HZL2), Mode L v1.1 (HZLG),
 *             Mode V v2.0 (HZV3 8/10-bit), Mode V v1.2 (HZV2)
 *   - Embedded audio extraction via hza.h (unless HZV_NO_AUDIO is defined)
 *
 * License: Apache-2.0
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hzv_internal.h"

#ifndef HZV_NO_AUDIO
#  include "hza.h"
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  include <fcntl.h>
#  include <io.h>
#endif

#define HZV_MAX_CHUNK_BYTES (512u * 1024u * 1024u)
#define HZV_MAX_DIM         16384u

/* ============================================================================
 * 1. Geometry & format name helpers
 * ============================================================================ */

int hzv_plane_geometry(uint32_t width, uint32_t height, uint8_t pix_fmt_id, hzv_geom_t *out_geom)
{
    uint32_t sub_x, sub_y, bd, bps, cw, ch;
    uint64_t y_elems, c_elems, y_bytes, c_bytes, f_bytes;

    if (!out_geom || width == 0u || height == 0u || width > HZV_MAX_DIM || height > HZV_MAX_DIM) {
        return HZ_ERR_PARAM;
    }

    switch (pix_fmt_id) {
        case HZV_PIX_YUV420P:     sub_x = 2u; sub_y = 2u; bd = 8u;  bps = 1u; break;
        case HZV_PIX_YUV422P:     sub_x = 2u; sub_y = 1u; bd = 8u;  bps = 1u; break;
        case HZV_PIX_YUV444P:     sub_x = 1u; sub_y = 1u; bd = 8u;  bps = 1u; break;
        case HZV_PIX_YUV420P10LE: sub_x = 2u; sub_y = 2u; bd = 10u; bps = 2u; break;
        default:                  return HZ_ERR_UNSUPPORTED;
    }

    cw = (width + sub_x - 1u) / sub_x;
    ch = (height + sub_y - 1u) / sub_y;
    y_elems = (uint64_t)width * (uint64_t)height;
    c_elems = (uint64_t)cw * (uint64_t)ch;
    y_bytes = y_elems * (uint64_t)bps;
    c_bytes = c_elems * (uint64_t)bps;
    f_bytes = y_bytes + 2u * c_bytes;
    if (f_bytes > (uint64_t)((size_t)-1) / 2u) {
        return HZ_ERR_NOMEM;
    }

    out_geom->width       = width;
    out_geom->height      = height;
    out_geom->chroma_w    = cw;
    out_geom->chroma_h    = ch;
    out_geom->pad_wy      = (width + 15u) & ~15u;
    out_geom->pad_hy      = (height + 15u) & ~15u;
    out_geom->pad_wc      = (cw + 15u) & ~15u;
    out_geom->pad_hc      = (ch + 15u) & ~15u;
    out_geom->bit_depth   = bd;
    out_geom->bps         = bps;
    out_geom->y_bytes     = (size_t)y_bytes;
    out_geom->uv_bytes    = (size_t)c_bytes;
    out_geom->frame_bytes = (size_t)f_bytes;
    return HZ_OK;
}

const char *hzv_mode_name(uint8_t mode)
{
    switch (mode) {
        case HZV_MODE_L11: return "lossless-v11";
        case HZV_MODE_V11: return "vida-v11";
        case HZV_MODE_V12: return "vida-v12";
        case HZV_MODE_V20: return "vida";
        case HZV_MODE_L20: return "lossless";
        case HZV_MODE_VHALF: return "vhalf";
        default:           return "unknown";
    }
}

/* HZVH shares the indexed v2.0 layout and entropy coding, but its motion
 * units are different. Both the mode and the GOP tag must agree. */
static int indexed_mode(uint8_t mode)
{
    return mode == HZV_MODE_V20 || mode == HZV_MODE_L20 || mode == HZV_MODE_VHALF;
}

static int predictive_mode(uint8_t mode)
{
    return mode == HZV_MODE_V12 || mode == HZV_MODE_V20 || mode == HZV_MODE_VHALF;
}

static const char *predictive_magic(uint8_t mode)
{
    if (mode == HZV_MODE_V12) return "HZV2";
    return mode == HZV_MODE_VHALF ? "HZVH" : "HZV3";
}

const char *hzv_pix_fmt_name(uint8_t pix_fmt_id)
{
    switch (pix_fmt_id) {
        case HZV_PIX_YUV420P:     return "yuv420p";
        case HZV_PIX_YUV422P:     return "yuv422p";
        case HZV_PIX_YUV444P:     return "yuv444p";
        case HZV_PIX_YUV420P10LE: return "yuv420p10le";
        default:                  return "unknown";
    }
}

/* ============================================================================
 * 2. Portable C99 SHA-256 (FIPS 180-4)
 * ============================================================================ */

static const uint32_t g_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t sha_rotr(uint32_t x, unsigned int n)
{
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(uint32_t st[8], const uint8_t blk[64])
{
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    int i;

    for (i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)blk[i * 4 + 0] << 24)
             | ((uint32_t)blk[i * 4 + 1] << 16)
             | ((uint32_t)blk[i * 4 + 2] << 8)
             | ((uint32_t)blk[i * 4 + 3]);
    }
    for (i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(w[i - 15], 7u) ^ sha_rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17u) ^ sha_rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    a = st[0]; b = st[1]; c = st[2]; d = st[3];
    e = st[4]; f = st[5]; g = st[6]; h = st[7];

    for (i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e, 6u) ^ sha_rotr(e, 11u) ^ sha_rotr(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + g_sha256_k[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2u) ^ sha_rotr(a, 13u) ^ sha_rotr(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

void hzv_sha256_init(hzv_sha256_t *ctx)
{
    if (!ctx) return;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitcount = 0u;
    ctx->buflen = 0u;
}

void hzv_sha256_update(hzv_sha256_t *ctx, const uint8_t *data, size_t len)
{
    size_t pos = 0u;
    if (!ctx || (!data && len > 0u)) return;
    ctx->bitcount += (uint64_t)len * 8u;

    if (ctx->buflen > 0u) {
        size_t take = 64u - ctx->buflen;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buflen, data, take);
        ctx->buflen += take;
        pos += take;
        if (ctx->buflen == 64u) {
            sha256_transform(ctx->state, ctx->buf);
            ctx->buflen = 0u;
        }
    }
    while (pos + 64u <= len) {
        sha256_transform(ctx->state, data + pos);
        pos += 64u;
    }
    if (pos < len) {
        ctx->buflen = len - pos;
        memcpy(ctx->buf, data + pos, ctx->buflen);
    }
}

void hzv_sha256_final(hzv_sha256_t *ctx, uint8_t out_digest[32])
{
    uint64_t bc;
    int i;
    if (!ctx || !out_digest) return;
    bc = ctx->bitcount;
    ctx->buf[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56u) {
        memset(ctx->buf + ctx->buflen, 0, 64u - ctx->buflen);
        sha256_transform(ctx->state, ctx->buf);
        ctx->buflen = 0u;
    }
    memset(ctx->buf + ctx->buflen, 0, 56u - ctx->buflen);
    for (i = 0; i < 8; ++i) {
        ctx->buf[56 + i] = (uint8_t)((bc >> (unsigned int)(56 - i * 8)) & 0xFFu);
    }
    sha256_transform(ctx->state, ctx->buf);
    for (i = 0; i < 8; ++i) {
        uint32_t v = ctx->state[i];
        out_digest[i * 4 + 0] = (uint8_t)((v >> 24) & 0xFFu);
        out_digest[i * 4 + 1] = (uint8_t)((v >> 16) & 0xFFu);
        out_digest[i * 4 + 2] = (uint8_t)((v >> 8) & 0xFFu);
        out_digest[i * 4 + 3] = (uint8_t)(v & 0xFFu);
    }
}

void hzv_sha256_hex(const uint8_t digest[32], char out_hex[65])
{
    static const char hex[] = "0123456789abcdef";
    int i;
    if (!digest || !out_hex) return;
    for (i = 0; i < 32; ++i) {
        out_hex[i * 2 + 0] = hex[(digest[i] >> 4) & 0x0Fu];
        out_hex[i * 2 + 1] = hex[digest[i] & 0x0Fu];
    }
    out_hex[64] = '\0';
}

/* ============================================================================
 * 3. Portable 64-bit FILE* I/O wrapper
 * ============================================================================ */

typedef struct {
    FILE *fp;
    int   close_on_free;
} HzvFileCtx;

static void set_bin_mode(FILE *fp)
{
#ifdef _WIN32
    if (fp) {
        int fd = _fileno(fp);
        if (fd >= 0) (void)_setmode(fd, _O_BINARY);
    }
#else
    (void)fp;
#endif
}

static size_t file_io_read(void *ctx, uint8_t *buf, size_t nbytes)
{
    HzvFileCtx *fc = (HzvFileCtx *)ctx;
    return fread(buf, 1u, nbytes, fc->fp);
}

static size_t file_io_write(void *ctx, const uint8_t *buf, size_t nbytes)
{
    HzvFileCtx *fc = (HzvFileCtx *)ctx;
    return fwrite(buf, 1u, nbytes, fc->fp);
}

static int file_io_seek(void *ctx, int64_t offset, int whence)
{
    HzvFileCtx *fc = (HzvFileCtx *)ctx;
    int w = SEEK_SET;
    if (whence == HZV_SEEK_CUR) w = SEEK_CUR;
    else if (whence == HZV_SEEK_END) w = SEEK_END;
#ifdef _WIN32
    return _fseeki64(fc->fp, (int64_t)offset, w);
#else
    return fseeko(fc->fp, (off_t)offset, w);
#endif
}

static int64_t file_io_tell(void *ctx)
{
    HzvFileCtx *fc = (HzvFileCtx *)ctx;
#ifdef _WIN32
    return (int64_t)_ftelli64(fc->fp);
#else
    return (int64_t)ftello(fc->fp);
#endif
}

static int io_read_exact(const hzv_io_t *io, uint8_t *buf, size_t nbytes, size_t *out_got)
{
    size_t tot = 0u;
    while (tot < nbytes) {
        size_t r = io->read(io->ctx, buf + tot, nbytes - tot);
        if (r == 0u) break;
        tot += r;
    }
    if (out_got) *out_got = tot;
    return (tot == nbytes) ? HZ_OK : HZ_ERR_TRUNC;
}

static int io_write_exact(const hzv_io_t *io, const uint8_t *buf, size_t nbytes)
{
    size_t tot = 0u;
    while (tot < nbytes) {
        size_t w = io->write(io->ctx, buf + tot, nbytes - tot);
        if (w == 0u) return HZ_ERR_IO;
        tot += w;
    }
    return HZ_OK;
}

/* ============================================================================
 * 4. HZV1 Header, CRC-32 Chunks, HZVI/HZVF Index, HZVM Metadata helpers
 * ============================================================================ */

static int64_t calc_cfr_pts_us(uint64_t fidx, uint32_t fps_num, uint32_t fps_den)
{
    uint64_t fn = (fps_num > 0u) ? (uint64_t)fps_num : 30u;
    uint64_t fd = (fps_den > 0u) ? (uint64_t)fps_den : 1u;
    uint64_t num = fidx * UINT64_C(1000000) * fd;
    uint64_t q = num / fn;
    uint64_t r = num % fn;
    if (r * 2u > fn || (r * 2u == fn && (q & 1u) != 0u)) {
        q++;
    }
    return (int64_t)q;
}

static void pack_hzv_header(const hzv_info_t *info, uint8_t out[HZV_HEADER_BYTES])
{
    out[0] = 'H'; out[1] = 'Z'; out[2] = 'V'; out[3] = '1';
    out[4] = 1u;
    out[5] = info->mode;
    out[6] = info->pix_fmt_id;
    out[7] = info->flags;
    hz_wr_u32le(out + 8u,  info->width);
    hz_wr_u32le(out + 12u, info->height);
    hz_wr_u32le(out + 16u, info->fps_num);
    hz_wr_u32le(out + 20u, info->fps_den);
    hz_wr_u32le(out + 24u, info->total_frames);
    hz_wr_u32le(out + 28u, info->gop_size);
    hz_wr_u16le(out + 32u, info->sample_rate);
    hz_wr_u16le(out + 34u, info->channels);
    hz_wr_u32le(out + 36u, info->vida_quality);
    hz_wr_u64le(out + 40u, info->audio_offset);
    hz_wr_u32le(out + 48u, hz_crc32(out, 48u));
}

static int unpack_hzv_header(const uint8_t in[HZV_HEADER_BYTES], hzv_info_t *out)
{
    uint32_t stored_crc;
    if (in[0] != 'H' || in[1] != 'Z' || in[2] != 'V' || in[3] != '1') {
        return HZ_ERR_FORMAT;
    }
    stored_crc = hz_rd_u32le(in + 48u);
    if (hz_crc32(in, 48u) != stored_crc) {
        return HZ_ERR_CRC;
    }
    if (in[4] != 1u) {
        return HZ_ERR_UNSUPPORTED;
    }
    memset(out, 0, sizeof(*out));
    out->version      = in[4];
    out->mode         = in[5];
    out->pix_fmt_id   = in[6];
    out->flags        = in[7];
    out->width        = hz_rd_u32le(in + 8u);
    out->height       = hz_rd_u32le(in + 12u);
    out->fps_num      = hz_rd_u32le(in + 16u);
    out->fps_den      = hz_rd_u32le(in + 20u);
    out->total_frames = hz_rd_u32le(in + 24u);
    out->gop_size     = hz_rd_u32le(in + 28u);
    out->sample_rate  = hz_rd_u16le(in + 32u);
    out->channels     = hz_rd_u16le(in + 34u);
    out->vida_quality = hz_rd_u32le(in + 36u);
    out->audio_offset = hz_rd_u64le(in + 40u);

    if (out->mode == HZV_MODE_VHALF) {
        if (out->pix_fmt_id != HZV_PIX_YUV420P) return HZ_ERR_UNSUPPORTED;
    } else if (out->mode < HZV_MODE_L11 || out->mode > HZV_MODE_L20) {
        return HZ_ERR_UNSUPPORTED;
    }
    if (out->pix_fmt_id > HZV_PIX_YUV420P10LE) {
        return HZ_ERR_UNSUPPORTED;
    }
    if (out->width == 0u || out->height == 0u || out->width > HZV_MAX_DIM || out->height > HZV_MAX_DIM) {
        return HZ_ERR_FORMAT;
    }
    if (out->fps_den == 0u) {
        out->fps_den = 1u;
    }
    if (out->fps_num == 0u) {
        out->fps_num = 30u;
    }
    return HZ_OK;
}

static int write_crc_chunk(const hzv_io_t *io, const char magic[4], const uint8_t *payload, uint32_t plen, uint64_t *io_written)
{
    uint8_t hdr[8];
    uint8_t crc_b[4];
    uint32_t crc;
    int rc;

    hdr[0] = (uint8_t)magic[0];
    hdr[1] = (uint8_t)magic[1];
    hdr[2] = (uint8_t)magic[2];
    hdr[3] = (uint8_t)magic[3];
    hz_wr_u32le(hdr + 4u, plen);

    crc = hz_crc32_update(0u, hdr, 8u);
    if (plen > 0u) {
        crc = hz_crc32_update(crc, payload, (size_t)plen);
    }
    hz_wr_u32le(crc_b, crc);

    rc = io_write_exact(io, hdr, 8u);
    if (rc != HZ_OK) return rc;
    if (plen > 0u) {
        rc = io_write_exact(io, payload, (size_t)plen);
        if (rc != HZ_OK) return rc;
    }
    rc = io_write_exact(io, crc_b, 4u);
    if (rc != HZ_OK) return rc;
    if (io_written) *io_written += (uint64_t)12u + (uint64_t)plen;
    return HZ_OK;
}

/* Returns 1 if chunk read, 0 on clean EOF, < 0 on error. Caller must free(*out_payload). */
static int read_crc_chunk(const hzv_io_t *io, int64_t file_size,
                          char out_magic[4], uint8_t **out_payload, uint32_t *out_len)
{
    uint8_t hdr[8], crc_b[4];
    size_t got = 0u;
    uint32_t plen, crc, stored_crc;
    uint8_t *payload = NULL;
    int rc;

    *out_payload = NULL;
    *out_len = 0u;

    rc = io_read_exact(io, hdr, 8u, &got);
    if (got == 0u) {
        return 0; /* clean EOF */
    }
    if (rc != HZ_OK) {
        return HZ_ERR_TRUNC;
    }

    out_magic[0] = (char)hdr[0];
    out_magic[1] = (char)hdr[1];
    out_magic[2] = (char)hdr[2];
    out_magic[3] = (char)hdr[3];
    plen = hz_rd_u32le(hdr + 4u);

    if (plen > HZV_MAX_CHUNK_BYTES) {
        return HZ_ERR_FORMAT;
    }
    if (io->seekable && file_size > 0 && io->tell) {
        int64_t cur = io->tell(io->ctx);
        if (cur < 0 || cur + (int64_t)plen + 4 > file_size) {
            return HZ_ERR_TRUNC;
        }
    }

    if (plen > 0u) {
        payload = (uint8_t *)malloc((size_t)plen);
        if (!payload) {
            return HZ_ERR_NOMEM;
        }
        rc = io_read_exact(io, payload, (size_t)plen, &got);
        if (rc != HZ_OK) {
            free(payload);
            return HZ_ERR_TRUNC;
        }
    }

    rc = io_read_exact(io, crc_b, 4u, &got);
    if (rc != HZ_OK) {
        free(payload);
        return HZ_ERR_TRUNC;
    }

    crc = hz_crc32_update(0u, hdr, 8u);
    if (plen > 0u) {
        crc = hz_crc32_update(crc, payload, (size_t)plen);
    }
    stored_crc = hz_rd_u32le(crc_b);
    if (crc != stored_crc) {
        free(payload);
        return HZ_ERR_CRC;
    }

    *out_payload = payload;
    *out_len = plen;
    return 1;
}

static int unpack_hzvi_index(
    const uint8_t *payload, uint32_t plen,
    hzv_gop_index_entry_t **out_gops, uint32_t *out_n_gops,
    hzv_aux_index_entry_t **out_aux, uint32_t *out_n_aux)
{
    uint32_t ng, na, i;
    uint64_t need;
    size_t pos;
    hzv_gop_index_entry_t *gops = NULL;
    hzv_aux_index_entry_t *aux = NULL;

    if (!payload || plen < 8u) return HZ_ERR_TRUNC;
    ng = hz_rd_u32le(payload + 0u);
    na = hz_rd_u32le(payload + 4u);
    need = UINT64_C(8) + (uint64_t)ng * UINT64_C(32) + (uint64_t)na * UINT64_C(16);
    if (need != (uint64_t)plen) return HZ_ERR_FORMAT;

    if (ng > 0u) {
        gops = (hzv_gop_index_entry_t *)malloc((size_t)ng * sizeof(hzv_gop_index_entry_t));
        if (!gops) return HZ_ERR_NOMEM;
    }
    if (na > 0u) {
        aux = (hzv_aux_index_entry_t *)malloc((size_t)na * sizeof(hzv_aux_index_entry_t));
        if (!aux) { free(gops); return HZ_ERR_NOMEM; }
    }

    pos = 8u;
    for (i = 0u; i < ng; ++i) {
        gops[i].offset       = hz_rd_u64le(payload + pos + 0u);
        gops[i].first_pts_us = hz_rd_u64le(payload + pos + 8u);
        gops[i].duration_us  = hz_rd_u64le(payload + pos + 16u);
        gops[i].first_frame  = hz_rd_u32le(payload + pos + 24u);
        gops[i].n_frames     = hz_rd_u32le(payload + pos + 28u);
        pos += 32u;
    }
    for (i = 0u; i < na; ++i) {
        aux[i].kind     = hz_rd_u32le(payload + pos + 0u);
        aux[i].track_id = hz_rd_u32le(payload + pos + 4u);
        aux[i].offset   = hz_rd_u64le(payload + pos + 8u);
        pos += 16u;
    }

    *out_gops = gops;
    *out_n_gops = ng;
    *out_aux = aux;
    *out_n_aux = na;
    return HZ_OK;
}

static void parse_hzvm_fields(const char *json, size_t len, hzv_info_t *info)
{
    const char *p;
    if (!json || len == 0u || !info) return;
    /* Check pix_fmt override */
    if (strstr(json, "\"yuv420p10le\"")) {
        info->pix_fmt_id = HZV_PIX_YUV420P10LE;
    } else if (strstr(json, "\"yuv444p\"")) {
        info->pix_fmt_id = HZV_PIX_YUV444P;
    } else if (strstr(json, "\"yuv422p\"")) {
        info->pix_fmt_id = HZV_PIX_YUV422P;
    } else if (strstr(json, "\"yuv420p\"")) {
        info->pix_fmt_id = HZV_PIX_YUV420P;
    }
    /* Check is_vfr */
    p = strstr(json, "\"is_vfr\"");
    if (p) {
        p += 8;
        while (*p == ' ' || *p == '\t' || *p == ':') p++;
        if (strncmp(p, "true", 4u) == 0) {
            info->is_vfr = 1;
        }
    }
}

/* ============================================================================
 * 5. Streaming HZV Decoder (Mode L v1.1/v2.0 + Mode V v1.1/v1.2/v2.0)
 * ============================================================================ */

typedef struct {
    uint8_t  *tiers;
    int8_t   *mv_dx;
    int8_t   *mv_dy;
    int16_t  *dc_q;
    uint8_t  *sb_mask;
    uint16_t *b_sc[4];
    uint8_t  *b_sy[4];
    uint32_t  n_b[4];
    uint32_t  offs[4];
} DecV20PlaneGop;

struct hzv_decoder {
    hzv_io_t   io;
    HzvFileCtx *owned_file;
    int64_t    file_size;
    int64_t    video_start_off;

    hzv_info_t info;
    hzv_geom_t geom;
    uint32_t   pad_wy, pad_hy, pad_wc, pad_hc;
    uint32_t   tw_y, th_y, tw_c, th_c; /* for Mode V11 */
    int        need_crop;

    char      *meta_json;
    size_t     meta_len;

    hzv_gop_index_entry_t *hzvi_gops;
    uint32_t               n_hzvi_gops;
    hzv_aux_index_entry_t *hzvi_aux;
    uint32_t               n_hzvi_aux;

    /* Peeked chunk (if first chunk after header wasn't HZVM) */
    int       has_peek_chunk;
    char      peek_magic[4];
    uint8_t  *peek_payload;
    uint32_t  peek_len;

    /* Seeking window */
    int       seek_active;
    int64_t   start_us;
    int64_t   end_us;
    uint64_t  frame_counter;
    uint64_t  emitted_frames;
    int       eof_reached;

    /* Active GOP buffer state */
    uint32_t  gop_nf;
    uint32_t  gop_fi;
    int64_t  *gop_pts;

    /* Mode L batch frame buffer */
    uint8_t  *l_batch_buf;
    uint32_t  l_batch_cap_frames;

    /* Mode V11 chunk buffer & working state */
    uint8_t  *v11_chunk_buf;
    uint32_t  v11_chunk_len;
    uint32_t  v11_chunk_pos;
    uint8_t  *v11_prev[3];
    uint8_t  *v11_curr[3];
    uint8_t  *v11_tiers;
    int16_t  *v11_dc_q;
    uint16_t *v11_low_sc;
    uint16_t *v11_low_q12;
    uint32_t *v11_e2b_sel;
    uint32_t *v11_e2b_meta;
    uint32_t *v11_e2b_q24;

    /* Mode V12 / V20 GOP & working state */
    DecV20PlaneGop v20_planes[3];
    uint8_t  *v20_prev_u8[3];
    uint8_t  *v20_curr_u8[3];
    uint16_t *v20_prev_u16[3];
    uint16_t *v20_curr_u16[3];
    uint16_t *v20_scales_tmp;
    uint8_t  *v20_ac_sym_tmp;
};

static void dec_free_v20_gop(hzv_decoder_t *d)
{
    int p, b;
    for (p = 0; p < 3; ++p) {
        free(d->v20_planes[p].tiers);
        free(d->v20_planes[p].mv_dx);
        free(d->v20_planes[p].mv_dy);
        free(d->v20_planes[p].dc_q);
        free(d->v20_planes[p].sb_mask);
        for (b = 0; b < 4; ++b) {
            free(d->v20_planes[p].b_sc[b]);
            free(d->v20_planes[p].b_sy[b]);
        }
        memset(&d->v20_planes[p], 0, sizeof(DecV20PlaneGop));
    }
    free(d->gop_pts);
    d->gop_pts = NULL;
    free(d->v11_chunk_buf);
    d->v11_chunk_buf = NULL;
    d->v11_chunk_len = 0u;
    d->v11_chunk_pos = 0u;
    d->gop_nf = 0u;
    d->gop_fi = 0u;
}

static int dec_next_chunk(hzv_decoder_t *d, char out_magic[4], uint8_t **out_payload, uint32_t *out_len)
{
    if (d->has_peek_chunk) {
        memcpy(out_magic, d->peek_magic, 4u);
        *out_payload = d->peek_payload;
        *out_len = d->peek_len;
        d->has_peek_chunk = 0;
        d->peek_payload = NULL;
        d->peek_len = 0u;
        return 1;
    }
    return read_crc_chunk(&d->io, d->file_size, out_magic, out_payload, out_len);
}

static int dec_try_read_hzvi_footer(hzv_decoder_t *d)
{
    int64_t saved;
    char magic[4];
    uint8_t *pl = NULL;
    uint32_t plen = 0u;
    uint64_t idx_off;
    int rc;

    if (!d->io.seekable || !d->io.seek || !d->io.tell || d->file_size < (int64_t)(HZV_HEADER_BYTES + 20u)) {
        return HZ_OK;
    }
    saved = d->io.tell(d->io.ctx);
    if (saved < 0) return HZ_OK;

    if (d->io.seek(d->io.ctx, d->file_size - 20, HZV_SEEK_SET) != 0) {
        (void)d->io.seek(d->io.ctx, saved, HZV_SEEK_SET);
        return HZ_OK;
    }
    rc = read_crc_chunk(&d->io, d->file_size, magic, &pl, &plen);
    if (rc <= 0 || memcmp(magic, "HZVF", 4u) != 0 || plen != 8u) {
        free(pl);
        (void)d->io.seek(d->io.ctx, saved, HZV_SEEK_SET);
        return (rc == HZ_ERR_CRC && (d->info.flags & HZV_FLAG_HAS_INDEX)) ? HZ_ERR_CRC : HZ_OK;
    }
    idx_off = hz_rd_u64le(pl);
    free(pl);
    pl = NULL;

    if (idx_off < (uint64_t)HZV_HEADER_BYTES || (int64_t)idx_off >= d->file_size - 20) {
        (void)d->io.seek(d->io.ctx, saved, HZV_SEEK_SET);
        return HZ_OK;
    }
    if (d->io.seek(d->io.ctx, (int64_t)idx_off, HZV_SEEK_SET) != 0) {
        (void)d->io.seek(d->io.ctx, saved, HZV_SEEK_SET);
        return HZ_OK;
    }
    rc = read_crc_chunk(&d->io, d->file_size, magic, &pl, &plen);
    if (rc <= 0 || memcmp(magic, "HZVI", 4u) != 0) {
        free(pl);
        (void)d->io.seek(d->io.ctx, saved, HZV_SEEK_SET);
        return (rc == HZ_ERR_CRC) ? HZ_ERR_CRC : HZ_OK;
    }

    rc = unpack_hzvi_index(pl, plen, &d->hzvi_gops, &d->n_hzvi_gops, &d->hzvi_aux, &d->n_hzvi_aux);
    free(pl);
    (void)d->io.seek(d->io.ctx, saved, HZV_SEEK_SET);
    if (rc != HZ_OK) return rc;

    d->info.has_index = 1;
    d->info.n_gops_indexed = d->n_hzvi_gops;
    d->info.n_aux_indexed = d->n_hzvi_aux;
    return HZ_OK;
}

int hzv_decoder_open_io(const hzv_io_t *io, hzv_decoder_t **out_dec)
{
    uint8_t hdr_raw[HZV_HEADER_BYTES];
    size_t got = 0u;
    hzv_decoder_t *d = NULL;
    int rc, is_v20;

    if (!io || !io->read || !out_dec) {
        return HZ_ERR_PARAM;
    }
    *out_dec = NULL;

    d = (hzv_decoder_t *)calloc(1u, sizeof(hzv_decoder_t));
    if (!d) return HZ_ERR_NOMEM;
    d->io = *io;
    d->start_us = -1;
    d->end_us = -1;

    if (d->io.seekable && d->io.seek && d->io.tell) {
        if (d->io.seek(d->io.ctx, 0, HZV_SEEK_END) == 0) {
            d->file_size = d->io.tell(d->io.ctx);
            (void)d->io.seek(d->io.ctx, 0, HZV_SEEK_SET);
        }
    }

    rc = io_read_exact(&d->io, hdr_raw, HZV_HEADER_BYTES, &got);
    if (rc != HZ_OK) {
        hzv_decoder_close(d);
        return HZ_ERR_TRUNC;
    }
    rc = unpack_hzv_header(hdr_raw, &d->info);
    if (rc != HZ_OK) {
        hzv_decoder_close(d);
        return rc;
    }

    is_v20 = indexed_mode(d->info.mode);
    if (is_v20) {
        char magic[4];
        uint8_t *pl = NULL;
        uint32_t plen = 0u;
        int cr = read_crc_chunk(&d->io, d->file_size, magic, &pl, &plen);
        if (cr < 0) {
            hzv_decoder_close(d);
            return cr;
        }
        if (cr == 1) {
            if (memcmp(magic, "HZVM", 4u) == 0) {
                d->meta_json = (char *)malloc((size_t)plen + 1u);
                if (!d->meta_json) {
                    free(pl);
                    hzv_decoder_close(d);
                    return HZ_ERR_NOMEM;
                }
                if (plen > 0u) memcpy(d->meta_json, pl, (size_t)plen);
                d->meta_json[plen] = '\0';
                d->meta_len = (size_t)plen;
                free(pl);
                parse_hzvm_fields(d->meta_json, d->meta_len, &d->info);
                if (d->info.mode == HZV_MODE_VHALF && d->info.pix_fmt_id != HZV_PIX_YUV420P) {
                    hzv_decoder_close(d);
                    return HZ_ERR_FORMAT;
                }
            } else {
                d->has_peek_chunk = 1;
                memcpy(d->peek_magic, magic, 4u);
                d->peek_payload = pl;
                d->peek_len = plen;
            }
        }
    }

    if (d->io.seekable && d->io.tell) {
        d->video_start_off = d->io.tell(d->io.ctx);
    }

    rc = hzv_plane_geometry(d->info.width, d->info.height, d->info.pix_fmt_id, &d->geom);
    if (rc != HZ_OK) {
        hzv_decoder_close(d);
        return rc;
    }
    d->info.chroma_w    = d->geom.chroma_w;
    d->info.chroma_h    = d->geom.chroma_h;
    d->info.bit_depth   = d->geom.bit_depth;
    d->info.frame_bytes = d->geom.frame_bytes;

    if (d->info.mode == HZV_MODE_V11) {
        if (hzv_modev11_padded_dims(d->info.width, d->info.height, &d->pad_wy, &d->pad_hy) != HZ_OK) {
            hzv_decoder_close(d);
            return HZ_ERR_FORMAT;
        }
        d->pad_wc = d->pad_wy / 2u;
        d->pad_hc = d->pad_hy / 2u;
        if (hzv_pick_tile_shape(d->pad_wy, d->pad_hy, &d->tw_y, &d->th_y) != HZ_OK ||
            hzv_pick_tile_shape(d->pad_wc, d->pad_hc, &d->tw_c, &d->th_c) != HZ_OK) {
            hzv_decoder_close(d);
            return HZ_ERR_FORMAT;
        }
        {
            uint32_t nt_y = (d->pad_wy / d->tw_y) * (d->pad_hy / d->th_y);
            uint32_t nt_c = (d->pad_wc / d->tw_c) * (d->pad_hc / d->th_c);
            uint32_t max_nt = (nt_y > nt_c) ? nt_y : nt_c;
            size_t py = (size_t)d->pad_wy * (size_t)d->pad_hy;
            size_t pc = (size_t)d->pad_wc * (size_t)d->pad_hc;
            d->v11_prev[0] = (uint8_t *)malloc(py);
            d->v11_prev[1] = (uint8_t *)malloc(pc);
            d->v11_prev[2] = (uint8_t *)malloc(pc);
            d->v11_curr[0] = (uint8_t *)malloc(py);
            d->v11_curr[1] = (uint8_t *)malloc(pc);
            d->v11_curr[2] = (uint8_t *)malloc(pc);
            d->v11_tiers   = (uint8_t *)malloc((size_t)max_nt);
            d->v11_dc_q    = (int16_t *)malloc((size_t)max_nt * sizeof(int16_t));
            d->v11_low_sc  = (uint16_t *)malloc((size_t)max_nt * sizeof(uint16_t));
            d->v11_low_q12 = (uint16_t *)malloc((size_t)max_nt * 16u * sizeof(uint16_t));
            d->v11_e2b_sel = (uint32_t *)malloc((size_t)max_nt * sizeof(uint32_t));
            d->v11_e2b_meta= (uint32_t *)malloc((size_t)max_nt * sizeof(uint32_t));
            d->v11_e2b_q24 = (uint32_t *)malloc((size_t)max_nt * 32u * sizeof(uint32_t));
            if (!d->v11_prev[0] || !d->v11_prev[1] || !d->v11_prev[2] ||
                !d->v11_curr[0] || !d->v11_curr[1] || !d->v11_curr[2] ||
                !d->v11_tiers || !d->v11_dc_q || !d->v11_low_sc || !d->v11_low_q12 ||
                !d->v11_e2b_sel || !d->v11_e2b_meta || !d->v11_e2b_q24) {
                hzv_decoder_close(d);
                return HZ_ERR_NOMEM;
            }
            memset(d->v11_prev[0], 128, py);
            memset(d->v11_prev[1], 128, pc);
            memset(d->v11_prev[2], 128, pc);
        }
    } else if (predictive_mode(d->info.mode)) {
        uint32_t nt_y, nt_c, max_nt;
        size_t py, pc;
        if (d->info.mode == HZV_MODE_V12) {
            if (hzv_modev12_padded_dims(d->info.width, d->info.height, &d->pad_wy, &d->pad_hy) != HZ_OK) {
                hzv_decoder_close(d);
                return HZ_ERR_FORMAT;
            }
            d->pad_wc = d->pad_wy / 2u;
            d->pad_hc = d->pad_hy / 2u;
        } else {
            d->pad_wy = d->geom.pad_wy;
            d->pad_hy = d->geom.pad_hy;
            d->pad_wc = d->geom.pad_wc;
            d->pad_hc = d->geom.pad_hc;
        }
        nt_y = (d->pad_wy >> 4) * (d->pad_hy >> 4);
        nt_c = (d->pad_wc >> 4) * (d->pad_hc >> 4);
        max_nt = (nt_y > nt_c) ? nt_y : nt_c;
        py = (size_t)d->pad_wy * (size_t)d->pad_hy;
        pc = (size_t)d->pad_wc * (size_t)d->pad_hc;

        d->v20_scales_tmp = (uint16_t *)malloc((size_t)max_nt * 4u * sizeof(uint16_t));
        d->v20_ac_sym_tmp = (uint8_t *)malloc((size_t)max_nt * 256u);
        if (!d->v20_scales_tmp || !d->v20_ac_sym_tmp) {
            hzv_decoder_close(d);
            return HZ_ERR_NOMEM;
        }
        if (d->geom.bit_depth == 8u) {
            d->v20_prev_u8[0] = (uint8_t *)malloc(py);
            d->v20_prev_u8[1] = (uint8_t *)malloc(pc);
            d->v20_prev_u8[2] = (uint8_t *)malloc(pc);
            d->v20_curr_u8[0] = (uint8_t *)malloc(py);
            d->v20_curr_u8[1] = (uint8_t *)malloc(pc);
            d->v20_curr_u8[2] = (uint8_t *)malloc(pc);
            if (!d->v20_prev_u8[0] || !d->v20_prev_u8[1] || !d->v20_prev_u8[2] ||
                !d->v20_curr_u8[0] || !d->v20_curr_u8[1] || !d->v20_curr_u8[2]) {
                hzv_decoder_close(d);
                return HZ_ERR_NOMEM;
            }
            memset(d->v20_prev_u8[0], 128, py);
            memset(d->v20_prev_u8[1], 128, pc);
            memset(d->v20_prev_u8[2], 128, pc);
        } else {
            size_t i;
            uint16_t mid = (uint16_t)(1u << (d->geom.bit_depth - 1u));
            d->v20_prev_u16[0] = (uint16_t *)malloc(py * sizeof(uint16_t));
            d->v20_prev_u16[1] = (uint16_t *)malloc(pc * sizeof(uint16_t));
            d->v20_prev_u16[2] = (uint16_t *)malloc(pc * sizeof(uint16_t));
            d->v20_curr_u16[0] = (uint16_t *)malloc(py * sizeof(uint16_t));
            d->v20_curr_u16[1] = (uint16_t *)malloc(pc * sizeof(uint16_t));
            d->v20_curr_u16[2] = (uint16_t *)malloc(pc * sizeof(uint16_t));
            if (!d->v20_prev_u16[0] || !d->v20_prev_u16[1] || !d->v20_prev_u16[2] ||
                !d->v20_curr_u16[0] || !d->v20_curr_u16[1] || !d->v20_curr_u16[2]) {
                hzv_decoder_close(d);
                return HZ_ERR_NOMEM;
            }
            for (i = 0u; i < py; ++i) d->v20_prev_u16[0][i] = mid;
            for (i = 0u; i < pc; ++i) { d->v20_prev_u16[1][i] = mid; d->v20_prev_u16[2][i] = mid; }
        }
    } else {
        d->pad_wy = d->geom.pad_wy;
        d->pad_hy = d->geom.pad_hy;
        d->pad_wc = d->geom.pad_wc;
        d->pad_hc = d->geom.pad_hc;
    }

    d->need_crop = (d->pad_wy != d->info.width) || (d->pad_hy != d->info.height) ||
                   (d->pad_wc != d->geom.chroma_w) || (d->pad_hc != d->geom.chroma_h);

    if (is_v20) {
        rc = dec_try_read_hzvi_footer(d);
        if (rc != HZ_OK) {
            hzv_decoder_close(d);
            return rc;
        }
    }

    *out_dec = d;
    return HZ_OK;
}

int hzv_decoder_open_file(const char *path, hzv_decoder_t **out_dec)
{
    FILE *fp;
    int close_on_free = 1;
    int seekable = 1;
    HzvFileCtx *fc;
    hzv_io_t io;
    int rc;

    if (!path || !out_dec) return HZ_ERR_PARAM;
    *out_dec = NULL;

    if (strcmp(path, "-") == 0) {
        fp = stdin;
        close_on_free = 0;
        seekable = 0;
        set_bin_mode(fp);
    } else {
        fp = fopen(path, "rb");
        if (!fp) return HZ_ERR_IO;
    }

    fc = (HzvFileCtx *)malloc(sizeof(HzvFileCtx));
    if (!fc) {
        if (close_on_free) fclose(fp);
        return HZ_ERR_NOMEM;
    }
    fc->fp = fp;
    fc->close_on_free = close_on_free;

    io.ctx = fc;
    io.read = file_io_read;
    io.write = NULL;
    io.seek = seekable ? file_io_seek : NULL;
    io.tell = seekable ? file_io_tell : NULL;
    io.seekable = seekable;

    rc = hzv_decoder_open_io(&io, out_dec);
    if (rc != HZ_OK) {
        if (close_on_free) fclose(fp);
        free(fc);
        return rc;
    }
    (*out_dec)->owned_file = fc;
    return HZ_OK;
}

int hzv_decoder_get_info(const hzv_decoder_t *dec, hzv_info_t *out_info)
{
    if (!dec || !out_info) return HZ_ERR_PARAM;
    *out_info = dec->info;
    return HZ_OK;
}

int hzv_decoder_get_meta_json(const hzv_decoder_t *dec, const char **out_json, size_t *out_len)
{
    if (!dec || !out_json || !out_len) return HZ_ERR_PARAM;
    *out_json = dec->meta_json;
    *out_len = dec->meta_len;
    return HZ_OK;
}

int hzv_decoder_seek_us(hzv_decoder_t *dec, int64_t start_us, int64_t end_us)
{
    if (!dec) return HZ_ERR_PARAM;

    dec->start_us = start_us;
    dec->end_us = end_us;
    dec->seek_active = (start_us >= 0 || end_us >= 0) ? 1 : 0;
    dec->eof_reached = 0;
    dec->emitted_frames = 0u;

    dec_free_v20_gop(dec);

    if (dec->io.seekable && dec->io.seek) {
        if (start_us >= 0 && dec->n_hzvi_gops > 0u) {
            uint32_t chosen = 0u, gi;
            for (gi = 0u; gi < dec->n_hzvi_gops; ++gi) {
                if ((int64_t)dec->hzvi_gops[gi].first_pts_us <= start_us) {
                    chosen = gi;
                } else {
                    break;
                }
            }
            if (dec->io.seek(dec->io.ctx, (int64_t)dec->hzvi_gops[chosen].offset, HZV_SEEK_SET) != 0) {
                return HZ_ERR_IO;
            }
            free(dec->peek_payload);
            dec->peek_payload = NULL;
            dec->has_peek_chunk = 0;
            dec->frame_counter = dec->hzvi_gops[chosen].first_frame;
        } else {
            if (dec->io.seek(dec->io.ctx, dec->video_start_off, HZV_SEEK_SET) != 0) {
                return HZ_ERR_IO;
            }
            dec->frame_counter = 0u;
        }
    }
    return HZ_OK;
}

static int dec_load_next_v20_gop(hzv_decoder_t *d, const uint8_t *payload, uint32_t plen, int is_v3)
{
    static const uint32_t SB_SZ[4] = { 3u, 12u, 48u, 192u };
    uint32_t nf, ly, lu, lv, flags = 0u;
    size_t base_off;
    uint32_t offs[3], lens[3];
    int p, b, rc;

    dec_free_v20_gop(d);

    if (is_v3) {
        if (plen < 20u) return HZ_ERR_TRUNC;
        nf    = hz_rd_u32le(payload + 0u);
        ly    = hz_rd_u32le(payload + 4u);
        lu    = hz_rd_u32le(payload + 8u);
        lv    = hz_rd_u32le(payload + 12u);
        flags = hz_rd_u32le(payload + 16u);
        if (nf == 0u || nf > 65536u) return HZ_ERR_FORMAT;
        base_off = 20u + ((flags & 1u) ? ((size_t)nf * 8u) : 0u);
        if ((uint64_t)base_off + (uint64_t)ly + (uint64_t)lu + (uint64_t)lv != (uint64_t)plen) {
            return HZ_ERR_FORMAT;
        }
        if (flags & 1u) {
            uint32_t i;
            d->gop_pts = (int64_t *)malloc((size_t)nf * sizeof(int64_t));
            if (!d->gop_pts) return HZ_ERR_NOMEM;
            for (i = 0u; i < nf; ++i) {
                d->gop_pts[i] = (int64_t)hz_rd_u64le(payload + 20u + (size_t)i * 8u);
            }
        }
    } else {
        if (plen < 16u) return HZ_ERR_TRUNC;
        nf = hz_rd_u32le(payload + 0u);
        ly = hz_rd_u32le(payload + 4u);
        lu = hz_rd_u32le(payload + 8u);
        lv = hz_rd_u32le(payload + 12u);
        if (nf == 0u || nf > 65536u) return HZ_ERR_FORMAT;
        base_off = 16u;
        if ((uint64_t)base_off + (uint64_t)ly + (uint64_t)lu + (uint64_t)lv != (uint64_t)plen) {
            return HZ_ERR_FORMAT;
        }
    }

    offs[0] = (uint32_t)base_off;
    offs[1] = offs[0] + ly;
    offs[2] = offs[1] + lu;
    lens[0] = ly;
    lens[1] = lu;
    lens[2] = lv;

    for (p = 0; p < 3; ++p) {
        uint32_t pw = (p == 0) ? d->pad_wy : d->pad_wc;
        uint32_t ph = (p == 0) ? d->pad_hy : d->pad_hc;
        uint32_t nx = pw >> 4;
        uint32_t ny = ph >> 4;
        uint32_t nt = nx * ny;
        uint32_t p_nf = 0u, p_ny = 0u, p_nx = 0u;
        uint32_t n_b[4] = { 0u, 0u, 0u, 0u };
        uint64_t tot_tiles64;
        size_t tot_tiles;
        DecV20PlaneGop *gp = &d->v20_planes[p];

        rc = hzv_ent_peek_plane_gop(payload + offs[p], lens[p], &p_nf, &p_ny, &p_nx, n_b);
        if (rc != HZ_OK) {
            dec_free_v20_gop(d);
            return rc;
        }
        if (p_nf != nf || p_ny != ny || p_nx != nx) {
            dec_free_v20_gop(d);
            return HZ_ERR_FORMAT;
        }
        tot_tiles64 = (uint64_t)nf * (uint64_t)nt;
        if (tot_tiles64 == 0u || tot_tiles64 > UINT64_C(64000000)) {
            dec_free_v20_gop(d);
            return HZ_ERR_FORMAT;
        }
        tot_tiles = (size_t)tot_tiles64;

        gp->tiers   = (uint8_t *)malloc(tot_tiles);
        gp->mv_dx   = (int8_t *)malloc(tot_tiles);
        gp->mv_dy   = (int8_t *)malloc(tot_tiles);
        gp->dc_q    = (int16_t *)malloc(tot_tiles * sizeof(int16_t));
        gp->sb_mask = (uint8_t *)malloc(tot_tiles);
        if (!gp->tiers || !gp->mv_dx || !gp->mv_dy || !gp->dc_q || !gp->sb_mask) {
            dec_free_v20_gop(d);
            return HZ_ERR_NOMEM;
        }

        for (b = 0; b < 4; ++b) {
            gp->n_b[b] = n_b[b];
            gp->offs[b] = 0u;
            if (n_b[b] > tot_tiles) {
                dec_free_v20_gop(d);
                return HZ_ERR_FORMAT;
            }
            if (n_b[b] > 0u) {
                gp->b_sc[b] = (uint16_t *)malloc((size_t)n_b[b] * sizeof(uint16_t));
                gp->b_sy[b] = (uint8_t *)malloc((size_t)n_b[b] * (size_t)SB_SZ[b]);
                if (!gp->b_sc[b] || !gp->b_sy[b]) {
                    dec_free_v20_gop(d);
                    return HZ_ERR_NOMEM;
                }
            }
        }

        rc = hzv_ent_decode_plane_gop(
            payload + offs[p], lens[p], nf, ny, nx,
            gp->tiers, gp->mv_dx, gp->mv_dy, gp->dc_q, gp->sb_mask, gp->n_b,
            gp->b_sc[0], gp->b_sy[0], gp->b_sc[1], gp->b_sy[1],
            gp->b_sc[2], gp->b_sy[2], gp->b_sc[3], gp->b_sy[3], NULL);
        if (rc != HZ_OK) {
            dec_free_v20_gop(d);
            return rc;
        }
    }

    d->gop_nf = nf;
    d->gop_fi = 0u;
    return HZ_OK;
}

static int dec_load_next_gop(hzv_decoder_t *d)
{
    for (;;) {
        char magic[4];
        uint8_t *pl = NULL;
        uint32_t plen = 0u;
        int cr = dec_next_chunk(d, magic, &pl, &plen);
        if (cr < 0) return cr;
        if (cr == 0) {
            d->eof_reached = 1;
            if (!d->seek_active && d->info.total_frames > 0u && d->emitted_frames != d->info.total_frames) {
                return HZ_ERR_TRUNC;
            }
            return 0;
        }

        /* Skip non-video chunks (CRC was already verified by read_crc_chunk!) */
        if (memcmp(magic, "HZAU", 4u) == 0 || memcmp(magic, "HZAT", 4u) == 0 ||
            memcmp(magic, "HZVS", 4u) == 0 || memcmp(magic, "HZVI", 4u) == 0 ||
            memcmp(magic, "HZVF", 4u) == 0 || memcmp(magic, "HZVM", 4u) == 0) {
            free(pl);
            continue;
        }

        if (d->info.mode == HZV_MODE_L11) {
            uint32_t nf, decoded = 0u;
            int rc;
            if (memcmp(magic, "HZLG", 4u) != 0 || plen < 20u) {
                free(pl);
                return HZ_ERR_FORMAT;
            }
            nf = hz_rd_u32le(pl + 4u);
            if (nf == 0u || nf > 65536u) {
                free(pl);
                return HZ_ERR_FORMAT;
            }
            if (nf > d->l_batch_cap_frames) {
                uint8_t *nb = (uint8_t *)malloc((size_t)nf * d->geom.frame_bytes);
                if (!nb) { free(pl); return HZ_ERR_NOMEM; }
                free(d->l_batch_buf);
                d->l_batch_buf = nb;
                d->l_batch_cap_frames = nf;
            }
            rc = hzv_model_decode_hzlb_batch(pl, (size_t)plen, d->info.width, d->info.height,
                                             d->l_batch_buf, nf, &decoded);
            free(pl);
            if (rc != HZ_OK || decoded != nf) return (rc != HZ_OK) ? rc : HZ_ERR_FORMAT;
            free(d->gop_pts);
            d->gop_pts = NULL;
            d->gop_nf = nf;
            d->gop_fi = 0u;
            return 1;
        }

        if (d->info.mode == HZV_MODE_L20) {
            uint32_t nf, blen, flags, decoded = 0u;
            size_t blob_off;
            int rc;
            if (memcmp(magic, "HZL2", 4u) != 0 || plen < 12u) {
                free(pl);
                return HZ_ERR_FORMAT;
            }
            nf    = hz_rd_u32le(pl + 0u);
            blen  = hz_rd_u32le(pl + 4u);
            flags = hz_rd_u32le(pl + 8u);
            if (nf == 0u || nf > 65536u) {
                free(pl);
                return HZ_ERR_FORMAT;
            }
            blob_off = 12u + ((flags & 1u) ? ((size_t)nf * 8u) : 0u);
            if ((uint64_t)blob_off + (uint64_t)blen != (uint64_t)plen) {
                free(pl);
                return HZ_ERR_FORMAT;
            }
            if (nf > d->l_batch_cap_frames) {
                uint8_t *nb = (uint8_t *)malloc((size_t)nf * d->geom.frame_bytes);
                if (!nb) { free(pl); return HZ_ERR_NOMEM; }
                free(d->l_batch_buf);
                d->l_batch_buf = nb;
                d->l_batch_cap_frames = nf;
            }
            free(d->gop_pts);
            d->gop_pts = NULL;
            if (flags & 1u) {
                uint32_t i;
                d->gop_pts = (int64_t *)malloc((size_t)nf * sizeof(int64_t));
                if (!d->gop_pts) { free(pl); return HZ_ERR_NOMEM; }
                for (i = 0u; i < nf; ++i) {
                    d->gop_pts[i] = (int64_t)hz_rd_u64le(pl + 12u + (size_t)i * 8u);
                }
            }
            rc = hzv_model_decode_hzl2_batch(pl + blob_off, (size_t)blen,
                                             d->info.width, d->info.height,
                                             d->geom.chroma_w, d->geom.chroma_h,
                                             d->geom.bit_depth,
                                             d->l_batch_buf, nf, &decoded);
            free(pl);
            if (rc != HZ_OK || decoded != nf) return (rc != HZ_OK) ? rc : HZ_ERR_FORMAT;
            d->gop_nf = nf;
            d->gop_fi = 0u;
            return 1;
        }

        if (d->info.mode == HZV_MODE_V11) {
            uint32_t nf;
            if (memcmp(magic, "HZVG", 4u) != 0 || plen < 4u) {
                free(pl);
                return HZ_ERR_FORMAT;
            }
            nf = hz_rd_u32le(pl);
            if (nf == 0u || nf > 65536u) {
                free(pl);
                return HZ_ERR_FORMAT;
            }
            free(d->v11_chunk_buf);
            d->v11_chunk_buf = pl;
            d->v11_chunk_len = plen;
            d->v11_chunk_pos = 4u;
            d->gop_nf = nf;
            d->gop_fi = 0u;
            return 1;
        }

        if (predictive_mode(d->info.mode)) {
            int is_v3 = (d->info.mode != HZV_MODE_V12);
            int rc;
            if (memcmp(magic, predictive_magic(d->info.mode), 4u) != 0) {
                free(pl);
                return HZ_ERR_FORMAT;
            }
            rc = dec_load_next_v20_gop(d, pl, plen, is_v3);
            free(pl);
            if (rc != HZ_OK) return rc;
            return 1;
        }

        free(pl);
        return HZ_ERR_UNSUPPORTED;
    }
}

static int dec_decode_current_v11_frame(hzv_decoder_t *d, uint8_t *out_raw)
{
    uint32_t flen, fpos = 0u;
    const uint8_t *fblob;
    int is_pf = (d->gop_fi == 0u) ? 0 : 1;
    int p;

    if (d->v11_chunk_pos + 4u > d->v11_chunk_len) return HZ_ERR_TRUNC;
    flen = hz_rd_u32le(d->v11_chunk_buf + d->v11_chunk_pos);
    d->v11_chunk_pos += 4u;
    if ((uint64_t)d->v11_chunk_pos + (uint64_t)flen > (uint64_t)d->v11_chunk_len) return HZ_ERR_TRUNC;
    fblob = d->v11_chunk_buf + d->v11_chunk_pos;
    d->v11_chunk_pos += flen;

    for (p = 0; p < 3; ++p) {
        uint32_t pw = (p == 0) ? d->pad_wy : d->pad_wc;
        uint32_t ph = (p == 0) ? d->pad_hy : d->pad_hc;
        uint32_t tw = (p == 0) ? d->tw_y : d->tw_c;
        uint32_t th = (p == 0) ? d->th_y : d->th_c;
        uint32_t nt = (pw / tw) * (ph / th);
        uint32_t plen;
        uint8_t *swp;
        int rc;

        if (fpos + 4u > flen) return HZ_ERR_TRUNC;
        plen = hz_rd_u32le(fblob + fpos);
        fpos += 4u;
        if ((uint64_t)fpos + (uint64_t)plen > (uint64_t)flen) return HZ_ERR_TRUNC;

        rc = hzv_modev11_unpack_plane(
            fblob + fpos, (size_t)plen, nt,
            d->v11_tiers, d->v11_dc_q, d->v11_low_sc, d->v11_low_q12,
            d->v11_e2b_sel, d->v11_e2b_meta, d->v11_e2b_q24);
        if (rc != HZ_OK) return rc;
        fpos += plen;

        rc = hzv_mv11_decode_plane_u8(
            d->v11_tiers, d->v11_prev[p], d->v11_dc_q,
            d->v11_low_sc, d->v11_low_q12,
            d->v11_e2b_sel, d->v11_e2b_meta, d->v11_e2b_q24,
            d->v11_curr[p], pw, ph, tw, th, is_pf, 1);
        if (rc != HZ_OK) return rc;

        swp = d->v11_prev[p]; d->v11_prev[p] = d->v11_curr[p]; d->v11_curr[p] = swp;
    }
    if (fpos != flen) return HZ_ERR_FORMAT;

    if (out_raw) {
        uint8_t *dy = out_raw;
        uint8_t *du = dy + d->geom.y_bytes;
        uint8_t *dv = du + d->geom.uv_bytes;
        hzv_crop_plane_u8(d->v11_prev[0], d->pad_wy, dy, d->info.width, d->info.height);
        hzv_crop_plane_u8(d->v11_prev[1], d->pad_wc, du, d->geom.chroma_w, d->geom.chroma_h);
        hzv_crop_plane_u8(d->v11_prev[2], d->pad_wc, dv, d->geom.chroma_w, d->geom.chroma_h);
    }
    return HZ_OK;
}

static int dec_decode_current_v20_frame(hzv_decoder_t *d, uint8_t *out_raw)
{
    int is_pf = (d->gop_fi == 0u) ? 0 : 1;
    int p;

    for (p = 0; p < 3; ++p) {
        uint32_t pw = (p == 0) ? d->pad_wy : d->pad_wc;
        uint32_t ph = (p == 0) ? d->pad_hy : d->pad_hc;
        uint32_t nt = (pw >> 4) * (ph >> 4);
        size_t s0 = (size_t)d->gop_fi * (size_t)nt;
        DecV20PlaneGop *gp = &d->v20_planes[p];
        const uint8_t *tiers_f = gp->tiers + s0;
        const int8_t  *mvx_f   = gp->mv_dx + s0;
        const int8_t  *mvy_f   = gp->mv_dy + s0;
        const int16_t *dc_f    = gp->dc_q + s0;
        const uint8_t *sbm_f   = gp->sb_mask + s0;
        int has_sb = 0, rc;
        uint32_t t;

        for (t = 0u; t < nt; ++t) {
            if (sbm_f[t] != 0u) { has_sb = 1; break; }
        }
        if (has_sb) {
            rc = hzv_ent_expand_frame(
                nt, sbm_f,
                gp->b_sc[0], gp->b_sy[0], gp->b_sc[1], gp->b_sy[1],
                gp->b_sc[2], gp->b_sy[2], gp->b_sc[3], gp->b_sy[3],
                gp->n_b, gp->offs, d->v20_scales_tmp, d->v20_ac_sym_tmp);
            if (rc != HZ_OK) return rc;
        }

        if (d->geom.bit_depth == 8u) {
            uint8_t *swp;
            rc = (d->info.mode == HZV_MODE_VHALF ? hzv_mv_half_decode_plane_u8 : hzv_mv12_decode_plane_u8)(
                tiers_f, mvx_f, mvy_f, dc_f, sbm_f,
                d->v20_scales_tmp, d->v20_ac_sym_tmp,
                d->v20_prev_u8[p], d->v20_curr_u8[p], pw, ph, is_pf, 1);
            if (rc != HZ_OK) return rc;
            swp = d->v20_prev_u8[p]; d->v20_prev_u8[p] = d->v20_curr_u8[p]; d->v20_curr_u8[p] = swp;
        } else {
            uint16_t *swp;
            rc = hzv_mv20_decode_plane_u16(
                tiers_f, mvx_f, mvy_f, dc_f, sbm_f,
                d->v20_scales_tmp, d->v20_ac_sym_tmp,
                d->v20_prev_u16[p], d->v20_curr_u16[p], pw, ph, is_pf, d->geom.bit_depth, 1);
            if (rc != HZ_OK) return rc;
            swp = d->v20_prev_u16[p]; d->v20_prev_u16[p] = d->v20_curr_u16[p]; d->v20_curr_u16[p] = swp;
        }
    }

    if (out_raw) {
        uint8_t *dy = out_raw;
        uint8_t *du = dy + d->geom.y_bytes;
        uint8_t *dv = du + d->geom.uv_bytes;
        if (d->geom.bit_depth == 8u) {
            hzv_crop_plane_u8(d->v20_prev_u8[0], d->pad_wy, dy, d->info.width, d->info.height);
            hzv_crop_plane_u8(d->v20_prev_u8[1], d->pad_wc, du, d->geom.chroma_w, d->geom.chroma_h);
            hzv_crop_plane_u8(d->v20_prev_u8[2], d->pad_wc, dv, d->geom.chroma_w, d->geom.chroma_h);
        } else {
            hzv_crop_plane_u16le(d->v20_prev_u16[0], d->pad_wy, dy, d->info.width, d->info.height);
            hzv_crop_plane_u16le(d->v20_prev_u16[1], d->pad_wc, du, d->geom.chroma_w, d->geom.chroma_h);
            hzv_crop_plane_u16le(d->v20_prev_u16[2], d->pad_wc, dv, d->geom.chroma_w, d->geom.chroma_h);
        }
    }
    return HZ_OK;
}

int hzv_decoder_read_frame(hzv_decoder_t *dec, uint8_t *out_raw_frame, size_t out_cap, int64_t *out_pts_us)
{
    if (!dec || !out_raw_frame || out_cap < dec->geom.frame_bytes) {
        return HZ_ERR_PARAM;
    }
    if (dec->eof_reached) {
        return 0;
    }

    for (;;) {
        int64_t f_pts;
        int skip_frame, rc;

        while (dec->gop_fi >= dec->gop_nf) {
            rc = dec_load_next_gop(dec);
            if (rc <= 0) return rc;
        }

        if (dec->gop_pts) {
            f_pts = dec->gop_pts[dec->gop_fi];
        } else {
            f_pts = calc_cfr_pts_us(dec->frame_counter, dec->info.fps_num, dec->info.fps_den);
        }
        dec->frame_counter++;

        if (dec->end_us >= 0 && f_pts >= dec->end_us) {
            dec->eof_reached = 1;
            return 0;
        }
        skip_frame = (dec->start_us >= 0 && f_pts < dec->start_us) ? 1 : 0;

        if (dec->info.mode == HZV_MODE_L11 || dec->info.mode == HZV_MODE_L20) {
            if (!skip_frame) {
                memcpy(out_raw_frame,
                       dec->l_batch_buf + (size_t)dec->gop_fi * dec->geom.frame_bytes,
                       dec->geom.frame_bytes);
            }
            dec->gop_fi++;
        } else if (dec->info.mode == HZV_MODE_V11) {
            rc = dec_decode_current_v11_frame(dec, skip_frame ? NULL : out_raw_frame);
            if (rc != HZ_OK) return rc;
            dec->gop_fi++;
            if (dec->gop_fi == dec->gop_nf && dec->v11_chunk_pos != dec->v11_chunk_len) {
                return HZ_ERR_FORMAT;
            }
        } else {
            rc = dec_decode_current_v20_frame(dec, skip_frame ? NULL : out_raw_frame);
            if (rc != HZ_OK) return rc;
            dec->gop_fi++;
        }

        if (skip_frame) {
            continue;
        }
        dec->emitted_frames++;
        if (out_pts_us) *out_pts_us = f_pts;
        return 1;
    }
}

int hzv_decoder_read_audio_track(
    hzv_decoder_t *dec, uint32_t track_index,
    uint8_t **out_blob, size_t *out_len, int *out_is_hza2)
{
    int64_t saved, target_off = -1;
    char magic[4];
    uint8_t *pl = NULL;
    uint32_t plen = 0u, found = 0u, i;
    int rc;

    if (!dec || !out_blob || !out_len || !out_is_hza2) return HZ_ERR_PARAM;
    *out_blob = NULL;
    *out_len = 0u;
    *out_is_hza2 = 0;

    if (!dec->io.seekable || !dec->io.seek || !dec->io.tell) {
        return HZ_ERR_UNSUPPORTED;
    }

    if (dec->n_hzvi_aux > 0u) {
        for (i = 0u; i < dec->n_hzvi_aux; ++i) {
            if (dec->hzvi_aux[i].kind == 1u || dec->hzvi_aux[i].kind == 2u) {
                if (found == track_index) {
                    target_off = (int64_t)dec->hzvi_aux[i].offset;
                    break;
                }
                found++;
            }
        }
    } else if ((dec->info.flags & HZV_FLAG_HAS_AUDIO) && dec->info.audio_offset > 0u && track_index == 0u) {
        target_off = (int64_t)dec->info.audio_offset;
    }

    if (target_off < (int64_t)HZV_HEADER_BYTES) {
        return HZ_ERR_FORMAT;
    }

    saved = dec->io.tell(dec->io.ctx);
    if (dec->io.seek(dec->io.ctx, target_off, HZV_SEEK_SET) != 0) {
        return HZ_ERR_IO;
    }
    rc = read_crc_chunk(&dec->io, dec->file_size, magic, &pl, &plen);
    if (saved >= 0) (void)dec->io.seek(dec->io.ctx, saved, HZV_SEEK_SET);
    if (rc <= 0) {
        free(pl);
        return (rc < 0) ? rc : HZ_ERR_TRUNC;
    }

    if (memcmp(magic, "HZAU", 4u) == 0) {
        *out_blob = pl;
        *out_len = (size_t)plen;
        *out_is_hza2 = 0;
        return HZ_OK;
    }
    if (memcmp(magic, "HZAT", 4u) == 0) {
        uint32_t mlen;
        size_t pay_len;
        uint8_t *copy;
        if (plen < 8u) { free(pl); return HZ_ERR_TRUNC; }
        mlen = hz_rd_u32le(pl + 4u);
        if ((uint64_t)8u + (uint64_t)mlen > (uint64_t)plen) { free(pl); return HZ_ERR_FORMAT; }
        pay_len = (size_t)plen - (8u + (size_t)mlen);
        copy = (uint8_t *)malloc(pay_len > 0u ? pay_len : 1u);
        if (!copy) { free(pl); return HZ_ERR_NOMEM; }
        if (pay_len > 0u) memcpy(copy, pl + 8u + (size_t)mlen, pay_len);
        free(pl);
        *out_blob = copy;
        *out_len = pay_len;
        *out_is_hza2 = 1;
        return HZ_OK;
    }

    free(pl);
    return HZ_ERR_FORMAT;
}

void hzv_decoder_close(hzv_decoder_t *dec)
{
    int p;
    if (!dec) return;
    dec_free_v20_gop(dec);
    free(dec->meta_json);
    free(dec->hzvi_gops);
    free(dec->hzvi_aux);
    free(dec->peek_payload);
    free(dec->l_batch_buf);
    for (p = 0; p < 3; ++p) {
        free(dec->v11_prev[p]);
        free(dec->v11_curr[p]);
        free(dec->v20_prev_u8[p]);
        free(dec->v20_curr_u8[p]);
        free(dec->v20_prev_u16[p]);
        free(dec->v20_curr_u16[p]);
    }
    free(dec->v11_tiers);
    free(dec->v11_dc_q);
    free(dec->v11_low_sc);
    free(dec->v11_low_q12);
    free(dec->v11_e2b_sel);
    free(dec->v11_e2b_meta);
    free(dec->v11_e2b_q24);
    free(dec->v20_scales_tmp);
    free(dec->v20_ac_sym_tmp);
    if (dec->owned_file) {
        if (dec->owned_file->close_on_free && dec->owned_file->fp) {
            fclose(dec->owned_file->fp);
        }
        free(dec->owned_file);
    }
    free(dec);
}

/* ============================================================================
 * 6. Streaming HZV Encoder (Mode L HZL2/HZLG + Mode V HZV3/HZV2)
 * ============================================================================ */

typedef struct {
    uint8_t  *tiers;
    int8_t   *mv_dx;
    int8_t   *mv_dy;
    int16_t  *dc_q;
    uint8_t  *sb_mask;
    uint32_t  cap_frames;

    uint16_t *b_sc[4];
    uint8_t  *b_sy[4];
    uint32_t  n_b[4];
    uint32_t  cap_b[4];
} EncV20PlaneGop;

struct hzv_encoder {
    hzv_io_t         io;
    HzvFileCtx      *owned_file;
    hzv_enc_params_t params;
    hzv_geom_t       geom;
    uint32_t         pad_wy, pad_hy, pad_wc, pad_hc;
    uint64_t         bytes_written;
    uint32_t         total_frames;
    int              finished;

    /* HZVI index entries accumulated */
    hzv_gop_index_entry_t *gops;
    uint32_t               n_gops;
    uint32_t               cap_gops;

    /* Mode L frame accumulator */
    uint8_t *l_buf;
    int64_t *l_pts;
    uint32_t l_count;
    uint32_t l_cap;
    uint32_t l_first_frame;

    /* Mode V20 / V12 encoder state */
    uint8_t  *v_prev_u8[3];
    uint8_t  *v_curr_u8[3];
    uint8_t  *v_in_u8[3];
    uint16_t *v_prev_u16[3];
    uint16_t *v_curr_u16[3];
    uint16_t *v_in_u16[3];
    uint8_t  *prev_y_orig; /* raw unpadded Y for hist64_l1 */
    int       has_prev_y_orig;

    int8_t   *prev_mvx[3];
    int8_t   *prev_mvy[3];
    int8_t   *me_mvx[3];
    int8_t   *me_mvy[3];
    int       has_prev_mv[3];

    uint32_t *mc_sad;
    uint8_t  *h_tiers;
    int8_t   *h_mvx;
    int8_t   *h_mvy;
    int16_t  *h_dc_q;
    uint8_t  *h_sbm;
    uint16_t *h_scales;
    uint8_t  *h_ac_sym;
    uint16_t *h_b_sc[4];
    uint8_t  *h_b_sy[4];

    EncV20PlaneGop gop_planes[3];
    int64_t       *gop_pts;
    uint32_t       gop_count;
    uint32_t       gop_first_frame;
};

void hzv_enc_params_default(hzv_enc_params_t *p)
{
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->mode = HZV_MODE_V20;
    p->pix_fmt_id = HZV_PIX_YUV420P;
    /* Zero lets the Y4M adapter inherit its source rate. Raw encoder-open
     * continues to apply the 30/1 fallback when no rate is supplied. */
    p->fps_num = 0u;
    p->fps_den = 1u;
    p->gop_size = 0u;
    p->sub_gop = 15u;
    p->vida_quality = 80u;
    p->is_vfr = 0;
    p->n_threads = 1;
    p->meta_json = NULL;
}

static int enc_push_gop_index(hzv_encoder_t *e, uint64_t off, int64_t pts0, int64_t dur_us, uint32_t f0, uint32_t nf)
{
    if (e->n_gops >= e->cap_gops) {
        uint32_t ncap = (e->cap_gops == 0u) ? 32u : (e->cap_gops * 2u);
        hzv_gop_index_entry_t *ng = (hzv_gop_index_entry_t *)realloc(e->gops, (size_t)ncap * sizeof(hzv_gop_index_entry_t));
        if (!ng) return HZ_ERR_NOMEM;
        e->gops = ng;
        e->cap_gops = ncap;
    }
    e->gops[e->n_gops].offset       = off;
    e->gops[e->n_gops].first_pts_us = (pts0 > 0) ? (uint64_t)pts0 : 0u;
    e->gops[e->n_gops].duration_us  = (dur_us > 0) ? (uint64_t)dur_us : 0u;
    e->gops[e->n_gops].first_frame  = f0;
    e->gops[e->n_gops].n_frames     = nf;
    e->n_gops++;
    return HZ_OK;
}

static uint64_t enc_cur_offset(const hzv_encoder_t *e)
{
    if (e->io.seekable && e->io.tell) {
        int64_t t = e->io.tell(e->io.ctx);
        if (t >= 0) return (uint64_t)t;
    }
    return e->bytes_written;
}

static int enc_flush_l_batch(hzv_encoder_t *e)
{
    uint32_t nf = e->l_count;
    uint8_t *blob = NULL;
    size_t blen = 0u;
    uint64_t chunk_off;
    int rc;

    if (nf == 0u) return HZ_OK;
    chunk_off = enc_cur_offset(e);

    if (e->params.mode == HZV_MODE_L11) {
        uint32_t sg = (e->params.sub_gop > 0u) ? e->params.sub_gop : 15u;
        rc = hzv_model_encode_hzlb_batch(e->l_buf, nf, e->params.width, e->params.height, sg, &blob, &blen);
        if (rc != HZ_OK) return rc;
        rc = write_crc_chunk(&e->io, "HZLG", blob, (uint32_t)blen, &e->bytes_written);
        free(blob);
        if (rc != HZ_OK) return rc;
    } else {
        uint32_t sg = (e->params.sub_gop > 0u) ? e->params.sub_gop : 15u;
        size_t pay_len;
        uint8_t *pay;
        uint32_t i;
        int64_t dur_us;

        if (sg > nf) sg = nf;
        rc = hzv_model_encode_hzl2_batch(
            e->l_buf, nf, e->params.width, e->params.height,
            e->geom.chroma_w, e->geom.chroma_h, e->geom.bit_depth, sg, &blob, &blen);
        if (rc != HZ_OK) return rc;

        pay_len = 12u + (size_t)nf * 8u + blen;
        pay = (uint8_t *)malloc(pay_len);
        if (!pay) { free(blob); return HZ_ERR_NOMEM; }
        hz_wr_u32le(pay + 0u, nf);
        hz_wr_u32le(pay + 4u, (uint32_t)blen);
        hz_wr_u32le(pay + 8u, 1u); /* flags: has_pts */
        for (i = 0u; i < nf; ++i) {
            hz_wr_u64le(pay + 12u + (size_t)i * 8u, (uint64_t)e->l_pts[i]);
        }
        memcpy(pay + 12u + (size_t)nf * 8u, blob, blen);
        free(blob);

        rc = write_crc_chunk(&e->io, "HZL2", pay, (uint32_t)pay_len, &e->bytes_written);
        free(pay);
        if (rc != HZ_OK) return rc;

        if (nf > 1u) {
            dur_us = e->l_pts[nf - 1u] - e->l_pts[0];
        } else {
            dur_us = calc_cfr_pts_us(1u, e->params.fps_num, e->params.fps_den);
        }
        rc = enc_push_gop_index(e, chunk_off, e->l_pts[0], dur_us, e->l_first_frame, nf);
        if (rc != HZ_OK) return rc;
    }

    e->l_count = 0u;
    return HZ_OK;
}

static int enc_v20_append_band(EncV20PlaneGop *gp, int b, uint32_t nb, const uint16_t *sc, const uint8_t *sy)
{
    static const uint32_t SB_SZ[4] = { 3u, 12u, 48u, 192u };
    uint32_t need = gp->n_b[b] + nb;
    if (nb == 0u) return HZ_OK;
    if (need > gp->cap_b[b]) {
        uint32_t ncap = (gp->cap_b[b] == 0u) ? 256u : gp->cap_b[b];
        uint16_t *nsc;
        uint8_t *nsy;
        while (ncap < need) ncap *= 2u;
        nsc = (uint16_t *)realloc(gp->b_sc[b], (size_t)ncap * sizeof(uint16_t));
        if (!nsc) return HZ_ERR_NOMEM;
        gp->b_sc[b] = nsc;
        nsy = (uint8_t *)realloc(gp->b_sy[b], (size_t)ncap * (size_t)SB_SZ[b]);
        if (!nsy) return HZ_ERR_NOMEM;
        gp->b_sy[b] = nsy;
        gp->cap_b[b] = ncap;
    }
    memcpy(gp->b_sc[b] + gp->n_b[b], sc, (size_t)nb * sizeof(uint16_t));
    memcpy(gp->b_sy[b] + (size_t)gp->n_b[b] * (size_t)SB_SZ[b], sy, (size_t)nb * (size_t)SB_SZ[b]);
    gp->n_b[b] = need;
    return HZ_OK;
}

static int enc_flush_v_gop(hzv_encoder_t *e)
{
    static const uint32_t SB_SZ[4] = { 3u, 12u, 48u, 192u };
    uint32_t nf = e->gop_count;
    uint8_t *pblobs[3] = { NULL, NULL, NULL };
    uint32_t plens[3] = { 0u, 0u, 0u };
    uint64_t chunk_off;
    int p, b, rc = HZ_OK;

    if (nf == 0u) return HZ_OK;
    chunk_off = enc_cur_offset(e);

    for (p = 0; p < 3; ++p) {
        uint32_t pw = (p == 0) ? e->pad_wy : e->pad_wc;
        uint32_t ph = (p == 0) ? e->pad_hy : e->pad_hc;
        uint32_t nx = pw >> 4;
        uint32_t ny = ph >> 4;
        uint32_t nt = nx * ny;
        EncV20PlaneGop *gp = &e->gop_planes[p];
        uint64_t raw_est = (uint64_t)nf * (uint64_t)nt * 8u;
        uint32_t out_cap;
        for (b = 0; b < 4; ++b) {
            raw_est += (uint64_t)gp->n_b[b] * (uint64_t)(4u + SB_SZ[b]);
        }
        out_cap = (uint32_t)((raw_est * 8u) / 5u + 8192u);
        if (out_cap < 4096u) out_cap = 4096u;
        pblobs[p] = (uint8_t *)malloc((size_t)out_cap);
        if (!pblobs[p]) { rc = HZ_ERR_NOMEM; goto cleanup; }

        rc = hzv_ent_encode_plane_gop(
            nf, ny, nx,
            gp->tiers, gp->mv_dx, gp->mv_dy, gp->dc_q, gp->sb_mask, gp->n_b,
            gp->b_sc[0], gp->b_sy[0], gp->b_sc[1], gp->b_sy[1],
            gp->b_sc[2], gp->b_sy[2], gp->b_sc[3], gp->b_sy[3],
            pblobs[p], out_cap, &plens[p], NULL);
        if (rc != HZ_OK) goto cleanup;
    }

    if (e->params.mode == HZV_MODE_V12) {
        size_t tot = 16u + (size_t)plens[0] + (size_t)plens[1] + (size_t)plens[2];
        uint8_t *pay = (uint8_t *)malloc(tot);
        if (!pay) { rc = HZ_ERR_NOMEM; goto cleanup; }
        hz_wr_u32le(pay + 0u, nf);
        hz_wr_u32le(pay + 4u, plens[0]);
        hz_wr_u32le(pay + 8u, plens[1]);
        hz_wr_u32le(pay + 12u, plens[2]);
        memcpy(pay + 16u, pblobs[0], plens[0]);
        memcpy(pay + 16u + plens[0], pblobs[1], plens[1]);
        memcpy(pay + 16u + plens[0] + plens[1], pblobs[2], plens[2]);
        rc = write_crc_chunk(&e->io, "HZV2", pay, (uint32_t)tot, &e->bytes_written);
        free(pay);
        if (rc != HZ_OK) goto cleanup;
    } else {
        size_t pts_bytes = (size_t)nf * 8u;
        size_t hdr_tot = 20u + pts_bytes;
        size_t tot = hdr_tot + (size_t)plens[0] + (size_t)plens[1] + (size_t)plens[2];
        uint8_t *pay = (uint8_t *)malloc(tot);
        uint32_t i;
        int64_t dur_us;
        if (!pay) { rc = HZ_ERR_NOMEM; goto cleanup; }
        hz_wr_u32le(pay + 0u, nf);
        hz_wr_u32le(pay + 4u, plens[0]);
        hz_wr_u32le(pay + 8u, plens[1]);
        hz_wr_u32le(pay + 12u, plens[2]);
        hz_wr_u32le(pay + 16u, 1u); /* flags: has_pts */
        for (i = 0u; i < nf; ++i) {
            hz_wr_u64le(pay + 20u + (size_t)i * 8u, (uint64_t)e->gop_pts[i]);
        }
        memcpy(pay + hdr_tot, pblobs[0], plens[0]);
        memcpy(pay + hdr_tot + plens[0], pblobs[1], plens[1]);
        memcpy(pay + hdr_tot + plens[0] + plens[1], pblobs[2], plens[2]);
        rc = write_crc_chunk(&e->io, predictive_magic(e->params.mode), pay, (uint32_t)tot, &e->bytes_written);
        free(pay);
        if (rc != HZ_OK) goto cleanup;

        if (nf > 1u) {
            dur_us = e->gop_pts[nf - 1u] - e->gop_pts[0];
        } else {
            dur_us = calc_cfr_pts_us(1u, e->params.fps_num, e->params.fps_den);
        }
        rc = enc_push_gop_index(e, chunk_off, e->gop_pts[0], dur_us, e->gop_first_frame, nf);
        if (rc != HZ_OK) goto cleanup;
    }

    for (p = 0; p < 3; ++p) {
        for (b = 0; b < 4; ++b) e->gop_planes[p].n_b[b] = 0u;
    }
    e->gop_count = 0u;

cleanup:
    free(pblobs[0]);
    free(pblobs[1]);
    free(pblobs[2]);
    return rc;
}

int hzv_encoder_open_io(const hzv_io_t *io, const hzv_enc_params_t *params, hzv_encoder_t **out_enc)
{
    hzv_encoder_t *e;
    hzv_info_t hdr_info;
    uint8_t hdr_raw[HZV_HEADER_BYTES];
    int is_v20, rc;

    if (!io || !io->write || !params || !out_enc) return HZ_ERR_PARAM;
    *out_enc = NULL;

    if (!predictive_mode(params->mode) && params->mode != HZV_MODE_L20 && params->mode != HZV_MODE_L11) {
        return HZ_ERR_UNSUPPORTED;
    }
    if (params->mode == HZV_MODE_VHALF && params->pix_fmt_id != HZV_PIX_YUV420P)
        return HZ_ERR_UNSUPPORTED;

    e = (hzv_encoder_t *)calloc(1u, sizeof(hzv_encoder_t));
    if (!e) return HZ_ERR_NOMEM;
    e->io = *io;
    e->params = *params;
    if (e->params.fps_num == 0u) e->params.fps_num = 30u;
    if (e->params.fps_den == 0u) e->params.fps_den = 1u;
    if (e->params.gop_size == 0u) {
        e->params.gop_size = predictive_mode(e->params.mode) ? 150u : 30u;
    }
    if (e->params.sub_gop == 0u) e->params.sub_gop = 15u;
    if (e->params.vida_quality == 0u) e->params.vida_quality = 80u;
    if (e->params.vida_quality < 10u) e->params.vida_quality = 10u;
    if (e->params.vida_quality > 100u) e->params.vida_quality = 100u;

    rc = hzv_plane_geometry(e->params.width, e->params.height, e->params.pix_fmt_id, &e->geom);
    if (rc != HZ_OK) { hzv_encoder_close(e); return rc; }

    if (e->params.mode == HZV_MODE_V12) {
        if (e->params.pix_fmt_id != HZV_PIX_YUV420P) { hzv_encoder_close(e); return HZ_ERR_PARAM; }
        if (hzv_modev12_padded_dims(e->params.width, e->params.height, &e->pad_wy, &e->pad_hy) != HZ_OK) {
            hzv_encoder_close(e); return HZ_ERR_PARAM;
        }
        e->pad_wc = e->pad_wy / 2u;
        e->pad_hc = e->pad_hy / 2u;
    } else {
        e->pad_wy = e->geom.pad_wy;
        e->pad_hy = e->geom.pad_hy;
        e->pad_wc = e->geom.pad_wc;
        e->pad_hc = e->geom.pad_hc;
    }

    if (e->params.mode == HZV_MODE_L11 || e->params.mode == HZV_MODE_L20) {
        uint32_t blim = (e->params.mode == HZV_MODE_L11 && e->params.gop_size < 32u) ? 32u : e->params.gop_size;
        e->l_cap = blim;
        e->l_buf = (uint8_t *)malloc((size_t)blim * e->geom.frame_bytes);
        e->l_pts = (int64_t *)malloc((size_t)blim * sizeof(int64_t));
        if (!e->l_buf || !e->l_pts) { hzv_encoder_close(e); return HZ_ERR_NOMEM; }
    } else {
        static const uint32_t SB_SZ[4] = { 3u, 12u, 48u, 192u };
        uint32_t nt_y = (e->pad_wy >> 4) * (e->pad_hy >> 4);
        uint32_t nt_c = (e->pad_wc >> 4) * (e->pad_hc >> 4);
        uint32_t max_nt = (nt_y > nt_c) ? nt_y : nt_c;
        size_t py = (size_t)e->pad_wy * (size_t)e->pad_hy;
        size_t pc = (size_t)e->pad_wc * (size_t)e->pad_hc;
        int p, b;

        e->prev_y_orig = (uint8_t *)malloc(e->geom.y_bytes);
        e->mc_sad   = (uint32_t *)malloc((size_t)max_nt * sizeof(uint32_t));
        e->h_tiers  = (uint8_t *)malloc((size_t)max_nt);
        e->h_mvx    = (int8_t *)malloc((size_t)max_nt);
        e->h_mvy    = (int8_t *)malloc((size_t)max_nt);
        e->h_dc_q   = (int16_t *)malloc((size_t)max_nt * sizeof(int16_t));
        e->h_sbm    = (uint8_t *)malloc((size_t)max_nt);
        e->h_scales = (uint16_t *)malloc((size_t)max_nt * 4u * sizeof(uint16_t));
        e->h_ac_sym = (uint8_t *)malloc((size_t)max_nt * 256u);
        e->gop_pts  = (int64_t *)malloc((size_t)e->params.gop_size * sizeof(int64_t));
        if (!e->prev_y_orig || !e->mc_sad || !e->h_tiers || !e->h_mvx || !e->h_mvy ||
            !e->h_dc_q || !e->h_sbm || !e->h_scales || !e->h_ac_sym || !e->gop_pts) {
            hzv_encoder_close(e); return HZ_ERR_NOMEM;
        }
        for (b = 0; b < 4; ++b) {
            e->h_b_sc[b] = (uint16_t *)malloc((size_t)max_nt * sizeof(uint16_t));
            e->h_b_sy[b] = (uint8_t *)malloc((size_t)max_nt * (size_t)SB_SZ[b]);
            if (!e->h_b_sc[b] || !e->h_b_sy[b]) { hzv_encoder_close(e); return HZ_ERR_NOMEM; }
        }
        for (p = 0; p < 3; ++p) {
            uint32_t nt = (p == 0) ? nt_y : nt_c;
            size_t tot_t = (size_t)e->params.gop_size * (size_t)nt;
            size_t pel = (p == 0) ? py : pc;
            e->prev_mvx[p] = (int8_t *)calloc((size_t)nt, 1u);
            e->prev_mvy[p] = (int8_t *)calloc((size_t)nt, 1u);
            e->me_mvx[p]   = (int8_t *)calloc((size_t)nt, 1u);
            e->me_mvy[p]   = (int8_t *)calloc((size_t)nt, 1u);
            e->gop_planes[p].tiers   = (uint8_t *)malloc(tot_t);
            e->gop_planes[p].mv_dx   = (int8_t *)malloc(tot_t);
            e->gop_planes[p].mv_dy   = (int8_t *)malloc(tot_t);
            e->gop_planes[p].dc_q    = (int16_t *)malloc(tot_t * sizeof(int16_t));
            e->gop_planes[p].sb_mask = (uint8_t *)malloc(tot_t);
            e->gop_planes[p].cap_frames = e->params.gop_size;
            if (!e->prev_mvx[p] || !e->prev_mvy[p] || !e->me_mvx[p] || !e->me_mvy[p] ||
                !e->gop_planes[p].tiers || !e->gop_planes[p].mv_dx || !e->gop_planes[p].mv_dy ||
                !e->gop_planes[p].dc_q || !e->gop_planes[p].sb_mask) {
                hzv_encoder_close(e); return HZ_ERR_NOMEM;
            }
            if (e->geom.bit_depth == 8u) {
                e->v_prev_u8[p] = (uint8_t *)malloc(pel);
                e->v_curr_u8[p] = (uint8_t *)malloc(pel);
                e->v_in_u8[p]   = (uint8_t *)malloc(pel);
                if (!e->v_prev_u8[p] || !e->v_curr_u8[p] || !e->v_in_u8[p]) {
                    hzv_encoder_close(e); return HZ_ERR_NOMEM;
                }
                memset(e->v_prev_u8[p], 128, pel);
            } else {
                size_t i;
                uint16_t mid = (uint16_t)(1u << (e->geom.bit_depth - 1u));
                e->v_prev_u16[p] = (uint16_t *)malloc(pel * sizeof(uint16_t));
                e->v_curr_u16[p] = (uint16_t *)malloc(pel * sizeof(uint16_t));
                e->v_in_u16[p]   = (uint16_t *)malloc(pel * sizeof(uint16_t));
                if (!e->v_prev_u16[p] || !e->v_curr_u16[p] || !e->v_in_u16[p]) {
                    hzv_encoder_close(e); return HZ_ERR_NOMEM;
                }
                for (i = 0u; i < pel; ++i) e->v_prev_u16[p][i] = mid;
            }
        }
    }

    is_v20 = indexed_mode(e->params.mode);
    memset(&hdr_info, 0, sizeof(hdr_info));
    hdr_info.mode         = e->params.mode;
    hdr_info.pix_fmt_id   = e->params.pix_fmt_id;
    hdr_info.flags        = (uint8_t)((is_v20 ? HZV_FLAG_HAS_META : 0u) |
                                      ((is_v20 && e->io.seekable) ? HZV_FLAG_HAS_INDEX : 0u));
    hdr_info.width        = e->params.width;
    hdr_info.height       = e->params.height;
    hdr_info.fps_num      = e->params.fps_num;
    hdr_info.fps_den      = e->params.fps_den;
    hdr_info.total_frames = 0u;
    hdr_info.gop_size     = e->params.gop_size;
    hdr_info.vida_quality = predictive_mode(e->params.mode)
                          ? e->params.vida_quality : 0u;
    pack_hzv_header(&hdr_info, hdr_raw);

    rc = io_write_exact(&e->io, hdr_raw, HZV_HEADER_BYTES);
    if (rc != HZ_OK) { hzv_encoder_close(e); return rc; }
    e->bytes_written += HZV_HEADER_BYTES;

    if (is_v20) {
        char json_buf[1024];
        const char *jptr = e->params.meta_json;
        size_t jlen;
        if (!jptr) {
            int n = snprintf(
                json_buf, sizeof(json_buf),
                "{\"hzv_version\": \"2.0.0\", \"pix_fmt\": \"%s\", \"bit_depth\": %u, "
                "\"width\": %u, \"height\": %u, \"chroma_w\": %u, \"chroma_h\": %u, "
                "\"pad_w_y\": %u, \"pad_h_y\": %u, \"pad_w_c\": %u, \"pad_h_c\": %u, "
                "\"color_primaries\": \"unknown\", \"color_trc\": \"unknown\", "
                "\"colorspace\": \"unknown\", \"color_range\": \"unknown\", "
                "\"sar\": \"1:1\", \"rotation\": 0, \"is_vfr\": %s, "
                "\"time_base_num\": 1, \"time_base_den\": 1000000, "
                "\"fps_num\": %u, \"fps_den\": %u, \"audio_tracks\": [], \"subtitle_tracks\": []}",
                hzv_pix_fmt_name(e->params.pix_fmt_id),
                (unsigned int)e->geom.bit_depth,
                (unsigned int)e->params.width, (unsigned int)e->params.height,
                (unsigned int)e->geom.chroma_w, (unsigned int)e->geom.chroma_h,
                (unsigned int)e->pad_wy, (unsigned int)e->pad_hy,
                (unsigned int)e->pad_wc, (unsigned int)e->pad_hc,
                e->params.is_vfr ? "true" : "false",
                (unsigned int)e->params.fps_num, (unsigned int)e->params.fps_den);
            if (n < 0 || (size_t)n >= sizeof(json_buf)) {
                hzv_encoder_close(e); return HZ_ERR_FORMAT;
            }
            jptr = json_buf;
            jlen = (size_t)n;
        } else {
            jlen = strlen(jptr);
        }
        rc = write_crc_chunk(&e->io, "HZVM", (const uint8_t *)jptr, (uint32_t)jlen, &e->bytes_written);
        if (rc != HZ_OK) { hzv_encoder_close(e); return rc; }
    }

    *out_enc = e;
    return HZ_OK;
}

int hzv_encoder_open_file(const char *path, const hzv_enc_params_t *params, hzv_encoder_t **out_enc)
{
    FILE *fp;
    int close_on_free = 1;
    int seekable = 1;
    HzvFileCtx *fc;
    hzv_io_t io;
    int rc;

    if (!path || !params || !out_enc) return HZ_ERR_PARAM;
    *out_enc = NULL;

    if (strcmp(path, "-") == 0) {
        fp = stdout;
        close_on_free = 0;
        seekable = 0;
        set_bin_mode(fp);
    } else {
        fp = fopen(path, "wb");
        if (!fp) return HZ_ERR_IO;
    }

    fc = (HzvFileCtx *)malloc(sizeof(HzvFileCtx));
    if (!fc) {
        if (close_on_free) fclose(fp);
        return HZ_ERR_NOMEM;
    }
    fc->fp = fp;
    fc->close_on_free = close_on_free;

    io.ctx = fc;
    io.read = NULL;
    io.write = file_io_write;
    io.seek = seekable ? file_io_seek : NULL;
    io.tell = seekable ? file_io_tell : NULL;
    io.seekable = seekable;

    rc = hzv_encoder_open_io(&io, params, out_enc);
    if (rc != HZ_OK) {
        if (close_on_free) fclose(fp);
        free(fc);
        return rc;
    }
    (*out_enc)->owned_file = fc;
    return HZ_OK;
}

int hzv_encoder_write_frame(hzv_encoder_t *enc, const uint8_t *raw_frame, size_t frame_bytes, int64_t pts_us)
{
    int64_t eff_pts;
    int rc;

    if (!enc || !raw_frame || frame_bytes != enc->geom.frame_bytes || enc->finished) {
        return HZ_ERR_PARAM;
    }

    eff_pts = (pts_us >= 0) ? pts_us
                            : calc_cfr_pts_us(enc->total_frames, enc->params.fps_num, enc->params.fps_den);

    if (enc->params.mode == HZV_MODE_L11 || enc->params.mode == HZV_MODE_L20) {
        if (enc->l_count == 0u) {
            enc->l_first_frame = enc->total_frames;
        }
        memcpy(enc->l_buf + (size_t)enc->l_count * enc->geom.frame_bytes, raw_frame, frame_bytes);
        enc->l_pts[enc->l_count] = eff_pts;
        enc->l_count++;
        enc->total_frames++;
        if (enc->l_count >= enc->l_cap) {
            return enc_flush_l_batch(enc);
        }
        return HZ_OK;
    }

    /* Mode V12 / V20 */
    {
        const uint8_t *ry = raw_frame;
        const uint8_t *ru = ry + enc->geom.y_bytes;
        const uint8_t *rv = ru + enc->geom.uv_bytes;
        double lam_scale = (enc->geom.bit_depth == 10u) ? 16.0 : 1.0;
        double lam_base = hzv_vida_q_to_lambda_f64(enc->params.vida_quality) * lam_scale;
        const int half = enc->params.mode == HZV_MODE_VHALF;
        int y_me_ready = 0, is_pf, p;

        if (enc->geom.bit_depth == 8u) {
            hzv_pad_plane_u8_edge(ry, enc->params.width, enc->params.height, enc->v_in_u8[0], enc->pad_wy, enc->pad_hy);
            hzv_pad_plane_u8_edge(ru, enc->geom.chroma_w, enc->geom.chroma_h, enc->v_in_u8[1], enc->pad_wc, enc->pad_hc);
            hzv_pad_plane_u8_edge(rv, enc->geom.chroma_w, enc->geom.chroma_h, enc->v_in_u8[2], enc->pad_wc, enc->pad_hc);
        } else {
            hzv_pad_plane_u16le_edge(ry, enc->params.width, enc->params.height, enc->v_in_u16[0], enc->pad_wy, enc->pad_hy);
            hzv_pad_plane_u16le_edge(ru, enc->geom.chroma_w, enc->geom.chroma_h, enc->v_in_u16[1], enc->pad_wc, enc->pad_hc);
            hzv_pad_plane_u16le_edge(rv, enc->geom.chroma_w, enc->geom.chroma_h, enc->v_in_u16[2], enc->pad_wc, enc->pad_hc);
        }

        if (enc->gop_count >= enc->params.gop_size) {
            rc = enc_flush_v_gop(enc);
            if (rc != HZ_OK) return rc;
        } else if (enc->gop_count > 0u && enc->has_prev_y_orig) {
            size_t y_pix = (size_t)enc->params.width * (size_t)enc->params.height;
            float hist_l1 = (enc->geom.bit_depth == 8u)
                          ? hzv_ent_hist64_l1_u8(ry, enc->prev_y_orig, y_pix)
                          : hzv_ent_hist64_l1_u16le(ry, enc->prev_y_orig, y_pix, enc->geom.bit_depth);
            uint32_t nt_y = (enc->pad_wy >> 4) * (enc->pad_hy >> 4);
            uint64_t sum_sad = 0u;
            uint32_t i;
            double amp_div = (enc->geom.bit_depth == 10u) ? 4.0 : 1.0;
            double mc_mad;
            int is_cut;

            if (enc->geom.bit_depth == 8u) {
                rc = (half ? hzv_mv_half_me_plane_u8 : hzv_mv12_me_plane_u8)(
                    enc->v_in_u8[0], enc->v_prev_u8[0],
                    enc->prev_mvx[0], enc->prev_mvy[0],
                    enc->me_mvx[0], enc->me_mvy[0], enc->mc_sad,
                    enc->pad_wy, enc->pad_hy, (float)(lam_base * 1.15),
                    enc->has_prev_mv[0], enc->params.n_threads);
            } else {
                rc = hzv_mv20_me_plane_u16(
                    enc->v_in_u16[0], enc->v_prev_u16[0],
                    enc->prev_mvx[0], enc->prev_mvy[0],
                    enc->me_mvx[0], enc->me_mvy[0], enc->mc_sad,
                    enc->pad_wy, enc->pad_hy, (float)(lam_base * 1.15),
                    enc->has_prev_mv[0], enc->params.n_threads);
            }
            if (rc != HZ_OK) return rc;

            for (i = 0u; i < nt_y; ++i) sum_sad += enc->mc_sad[i];
            mc_mad = (double)sum_sad / (double)((size_t)enc->pad_wy * (size_t)enc->pad_hy) / amp_div;
            is_cut = ((mc_mad > 15.0 && (double)hist_l1 > 0.25) ||
                      (mc_mad > 26.0) ||
                      ((double)hist_l1 > 0.50 && mc_mad > 10.0));
            if (is_cut) {
                rc = enc_flush_v_gop(enc);
                if (rc != HZ_OK) return rc;
            } else {
                y_me_ready = 1;
            }
        }

        if (enc->gop_count == 0u) {
            enc->gop_first_frame = enc->total_frames;
        }
        is_pf = (enc->gop_count == 0u) ? 0 : 1;

        for (p = 0; p < 3; ++p) {
            uint32_t pw = (p == 0) ? enc->pad_wy : enc->pad_wc;
            uint32_t ph = (p == 0) ? enc->pad_hy : enc->pad_hc;
            uint32_t nt = (pw >> 4) * (ph >> 4);
            double eff_lam = (p == 0)
                           ? (is_pf ? lam_base : lam_base * 0.45)
                           : (is_pf ? lam_base * 1.45 : lam_base * 0.70);
            size_t dst_off = (size_t)enc->gop_count * (size_t)nt;
            EncV20PlaneGop *gp = &enc->gop_planes[p];
#if HZ_EXPERIMENT_COPY_ELISION
            /* These slices already have GOP capacity and are disjoint from
             * previous-frame motion vectors. No borrowed input lifetimes. */
            uint8_t *out_tiers = gp->tiers + dst_off;
            int8_t *out_mvx = gp->mv_dx + dst_off;
            int8_t *out_mvy = gp->mv_dy + dst_off;
            int16_t *out_dc = gp->dc_q + dst_off;
            uint8_t *out_sbm = gp->sb_mask + dst_off;
#else
            uint8_t *out_tiers = enc->h_tiers;
            int8_t *out_mvx = enc->h_mvx;
            int8_t *out_mvy = enc->h_mvy;
            int16_t *out_dc = enc->h_dc_q;
            uint8_t *out_sbm = enc->h_sbm;
#endif
            int any_sb = 0;
            uint32_t t;

            if (is_pf) {
                if (!(p == 0 && y_me_ready)) {
                    if (enc->geom.bit_depth == 8u) {
                        rc = (half ? hzv_mv_half_me_plane_u8 : hzv_mv12_me_plane_u8)(
                            enc->v_in_u8[p], enc->v_prev_u8[p],
                            enc->prev_mvx[p], enc->prev_mvy[p],
                            enc->me_mvx[p], enc->me_mvy[p], enc->mc_sad,
                            pw, ph, (float)(eff_lam * 1.15),
                            enc->has_prev_mv[p], enc->params.n_threads);
                    } else {
                        rc = hzv_mv20_me_plane_u16(
                            enc->v_in_u16[p], enc->v_prev_u16[p],
                            enc->prev_mvx[p], enc->prev_mvy[p],
                            enc->me_mvx[p], enc->me_mvy[p], enc->mc_sad,
                            pw, ph, (float)(eff_lam * 1.15),
                            enc->has_prev_mv[p], enc->params.n_threads);
                    }
                    if (rc != HZ_OK) return rc;
                }
            } else {
                enc->has_prev_mv[p] = 0;
            }

            if (enc->geom.bit_depth == 8u) {
                uint8_t *swp;
                rc = (half ? hzv_mv_half_encode_plane_u8 : hzv_mv12_encode_plane_u8)(
                    enc->v_in_u8[p], enc->v_prev_u8[p],
                    enc->me_mvx[p], enc->me_mvy[p],
                    enc->prev_mvx[p], enc->prev_mvy[p],
                    out_tiers, out_mvx, out_mvy,
                    out_dc, out_sbm, enc->h_scales, enc->h_ac_sym,
                    enc->v_curr_u8[p], pw, ph, (float)eff_lam, is_pf,
                    enc->has_prev_mv[p], enc->params.n_threads);
                if (rc != HZ_OK) return rc;
                swp = enc->v_prev_u8[p]; enc->v_prev_u8[p] = enc->v_curr_u8[p]; enc->v_curr_u8[p] = swp;
            } else {
                uint16_t *swp;
                rc = hzv_mv20_encode_plane_u16(
                    enc->v_in_u16[p], enc->v_prev_u16[p],
                    enc->me_mvx[p], enc->me_mvy[p],
                    enc->prev_mvx[p], enc->prev_mvy[p],
                    out_tiers, out_mvx, out_mvy,
                    out_dc, out_sbm, enc->h_scales, enc->h_ac_sym,
                    enc->v_curr_u16[p], pw, ph, (float)eff_lam, is_pf,
                    enc->has_prev_mv[p], enc->geom.bit_depth, enc->params.n_threads);
                if (rc != HZ_OK) return rc;
                swp = enc->v_prev_u16[p]; enc->v_prev_u16[p] = enc->v_curr_u16[p]; enc->v_curr_u16[p] = swp;
            }

            memcpy(enc->prev_mvx[p], out_mvx, (size_t)nt);
            memcpy(enc->prev_mvy[p], out_mvy, (size_t)nt);
#if !HZ_EXPERIMENT_COPY_ELISION
            memcpy(gp->tiers   + dst_off, enc->h_tiers, (size_t)nt);
            memcpy(gp->mv_dx   + dst_off, enc->h_mvx,   (size_t)nt);
            memcpy(gp->mv_dy   + dst_off, enc->h_mvy,   (size_t)nt);
            memcpy(gp->dc_q    + dst_off, enc->h_dc_q,  (size_t)nt * sizeof(int16_t));
            memcpy(gp->sb_mask + dst_off, enc->h_sbm,   (size_t)nt);
#endif

            for (t = 0u; t < nt; ++t) {
                if (out_sbm[t] != 0u) { any_sb = 1; break; }
            }
            if (any_sb) {
                uint32_t out_cnt[4] = { 0u, 0u, 0u, 0u };
                int b;
                rc = hzv_ent_compact_frame(
                    nt, out_sbm, enc->h_scales, enc->h_ac_sym,
                    enc->h_b_sc[0], enc->h_b_sy[0], enc->h_b_sc[1], enc->h_b_sy[1],
                    enc->h_b_sc[2], enc->h_b_sy[2], enc->h_b_sc[3], enc->h_b_sy[3],
                    out_cnt);
                if (rc != HZ_OK) return rc;
                for (b = 0; b < 4; ++b) {
                    rc = enc_v20_append_band(gp, b, out_cnt[b], enc->h_b_sc[b], enc->h_b_sy[b]);
                    if (rc != HZ_OK) return rc;
                }
            }
            enc->has_prev_mv[p] = is_pf ? 1 : 0;
        }

        memcpy(enc->prev_y_orig, ry, enc->geom.y_bytes);
        enc->has_prev_y_orig = 1;
        enc->gop_pts[enc->gop_count] = eff_pts;
        enc->gop_count++;
        enc->total_frames++;
        return HZ_OK;
    }
}

int hzv_encoder_finish(hzv_encoder_t *enc)
{
    int is_v20, rc;
    if (!enc) return HZ_ERR_PARAM;
    if (enc->finished) return HZ_OK;

    if (enc->params.mode == HZV_MODE_L11 || enc->params.mode == HZV_MODE_L20) {
        rc = enc_flush_l_batch(enc);
    } else {
        rc = enc_flush_v_gop(enc);
    }
    if (rc != HZ_OK) return rc;

    is_v20 = indexed_mode(enc->params.mode);
    if (is_v20 && enc->io.seekable) {
        uint64_t idx_off = enc_cur_offset(enc);
        size_t idx_sz = 8u + (size_t)enc->n_gops * 32u;
        uint8_t *idx_buf = (uint8_t *)malloc(idx_sz);
        uint8_t ftr[8];
        uint32_t i;
        size_t pos = 8u;
        if (!idx_buf) return HZ_ERR_NOMEM;
        hz_wr_u32le(idx_buf + 0u, enc->n_gops);
        hz_wr_u32le(idx_buf + 4u, 0u);
        for (i = 0u; i < enc->n_gops; ++i) {
            hz_wr_u64le(idx_buf + pos + 0u,  enc->gops[i].offset);
            hz_wr_u64le(idx_buf + pos + 8u,  enc->gops[i].first_pts_us);
            hz_wr_u64le(idx_buf + pos + 16u, enc->gops[i].duration_us);
            hz_wr_u32le(idx_buf + pos + 24u, enc->gops[i].first_frame);
            hz_wr_u32le(idx_buf + pos + 28u, enc->gops[i].n_frames);
            pos += 32u;
        }
        rc = write_crc_chunk(&enc->io, "HZVI", idx_buf, (uint32_t)idx_sz, &enc->bytes_written);
        free(idx_buf);
        if (rc != HZ_OK) return rc;

        hz_wr_u64le(ftr, idx_off);
        rc = write_crc_chunk(&enc->io, "HZVF", ftr, 8u, &enc->bytes_written);
        if (rc != HZ_OK) return rc;
    }

    if (enc->io.seekable && enc->io.seek) {
        hzv_info_t hdr_info;
        uint8_t hdr_raw[HZV_HEADER_BYTES];
        memset(&hdr_info, 0, sizeof(hdr_info));
        hdr_info.mode         = enc->params.mode;
        hdr_info.pix_fmt_id   = enc->params.pix_fmt_id;
        hdr_info.flags        = (uint8_t)((is_v20 ? HZV_FLAG_HAS_META : 0u) |
                                          (is_v20 ? HZV_FLAG_HAS_INDEX : 0u));
        hdr_info.width        = enc->params.width;
        hdr_info.height       = enc->params.height;
        hdr_info.fps_num      = enc->params.fps_num;
        hdr_info.fps_den      = enc->params.fps_den;
        hdr_info.total_frames = enc->total_frames;
        hdr_info.gop_size     = enc->params.gop_size;
        hdr_info.vida_quality = predictive_mode(enc->params.mode)
                              ? enc->params.vida_quality : 0u;
        pack_hzv_header(&hdr_info, hdr_raw);
        if (enc->io.seek(enc->io.ctx, 0, HZV_SEEK_SET) != 0) return HZ_ERR_IO;
        rc = io_write_exact(&enc->io, hdr_raw, HZV_HEADER_BYTES);
        if (rc != HZ_OK) return rc;
    }

    enc->finished = 1;
    return HZ_OK;
}

void hzv_encoder_close(hzv_encoder_t *enc)
{
    int p, b;
    if (!enc) return;
    free(enc->gops);
    free(enc->l_buf);
    free(enc->l_pts);
    free(enc->prev_y_orig);
    free(enc->mc_sad);
    free(enc->h_tiers);
    free(enc->h_mvx);
    free(enc->h_mvy);
    free(enc->h_dc_q);
    free(enc->h_sbm);
    free(enc->h_scales);
    free(enc->h_ac_sym);
    free(enc->gop_pts);
    for (b = 0; b < 4; ++b) {
        free(enc->h_b_sc[b]);
        free(enc->h_b_sy[b]);
    }
    for (p = 0; p < 3; ++p) {
        free(enc->v_prev_u8[p]);
        free(enc->v_curr_u8[p]);
        free(enc->v_in_u8[p]);
        free(enc->v_prev_u16[p]);
        free(enc->v_curr_u16[p]);
        free(enc->v_in_u16[p]);
        free(enc->prev_mvx[p]);
        free(enc->prev_mvy[p]);
        free(enc->me_mvx[p]);
        free(enc->me_mvy[p]);
        free(enc->gop_planes[p].tiers);
        free(enc->gop_planes[p].mv_dx);
        free(enc->gop_planes[p].mv_dy);
        free(enc->gop_planes[p].dc_q);
        free(enc->gop_planes[p].sb_mask);
        for (b = 0; b < 4; ++b) {
            free(enc->gop_planes[p].b_sc[b]);
            free(enc->gop_planes[p].b_sy[b]);
        }
    }
    if (enc->owned_file) {
        if (enc->owned_file->fp) {
            fflush(enc->owned_file->fp);
            if (enc->owned_file->close_on_free) {
                fclose(enc->owned_file->fp);
            }
        }
        free(enc->owned_file);
    }
    free(enc);
}

/* ============================================================================
 * 7. High-level convenience pipelines for CLI (`hz video ...`)
 * ============================================================================ */

int hzv_file_info(const char *hzv_path, hzv_info_t *out_info)
{
    hzv_decoder_t *dec = NULL;
    int rc;
    if (!hzv_path || !out_info) return HZ_ERR_PARAM;
    rc = hzv_decoder_open_file(hzv_path, &dec);
    if (rc != HZ_OK) return rc;
    rc = hzv_decoder_get_info(dec, out_info);
    hzv_decoder_close(dec);
    return rc;
}

int hzv_decode_to_y4m(
    const char *in_hzv, const char *out_y4m,
    double ss_sec, double dur_sec, int has_ss, int has_dur,
    uint8_t out_yuv_sha256[32], uint64_t *out_frames)
{
    hzv_decoder_t *dec = NULL;
    hzv_y4m_writer_t *yw = NULL;
    hzv_info_t info;
    uint8_t *frame_buf = NULL;
    hzv_sha256_t sha;
    uint64_t frames = 0u;
    int rc;

    if (!in_hzv) return HZ_ERR_PARAM;
    rc = hzv_decoder_open_file(in_hzv, &dec);
    if (rc != HZ_OK) return rc;

    rc = hzv_decoder_get_info(dec, &info);
    if (rc != HZ_OK) goto cleanup;
    if (has_ss || has_dur) {
        int64_t start_us = has_ss ? (int64_t)floor(ss_sec * 1000000.0 + 0.5) : -1;
        int64_t end_us = has_dur ? (int64_t)floor(((has_ss ? ss_sec : 0.0) + dur_sec) * 1000000.0 + 0.5) : -1;
        rc = hzv_decoder_seek_us(dec, start_us, end_us);
        if (rc != HZ_OK) goto cleanup;
    }

    if (out_y4m) {
        hzv_y4m_info_t yi;
        yi.width       = info.width;
        yi.height      = info.height;
        yi.fps_num     = info.fps_num;
        yi.fps_den     = info.fps_den;
        yi.pix_fmt_id  = info.pix_fmt_id;
        yi.frame_bytes = info.frame_bytes;
        rc = hzv_y4m_writer_open_file(out_y4m, &yi, &yw);
        if (rc != HZ_OK) goto cleanup;
    }

    frame_buf = (uint8_t *)malloc(info.frame_bytes);
    if (!frame_buf) { rc = HZ_ERR_NOMEM; goto cleanup; }

    if (out_yuv_sha256) hzv_sha256_init(&sha);

    for (;;) {
        int64_t pts = 0;
        rc = hzv_decoder_read_frame(dec, frame_buf, info.frame_bytes, &pts);
        if (rc < 0) goto cleanup;
        if (rc == 0) { rc = HZ_OK; break; }
        if (out_yuv_sha256) hzv_sha256_update(&sha, frame_buf, info.frame_bytes);
        if (yw) {
            rc = hzv_y4m_writer_write_frame(yw, frame_buf, info.frame_bytes);
            if (rc != HZ_OK) goto cleanup;
        }
        frames++;
    }

    if (out_yuv_sha256) hzv_sha256_final(&sha, out_yuv_sha256);
    if (out_frames) *out_frames = frames;

cleanup:
    free(frame_buf);
    hzv_y4m_writer_close(yw);
    hzv_decoder_close(dec);
    return rc;
}

int hzv_encode_from_y4m(
    const char *in_y4m, const char *out_hzv,
    const hzv_enc_params_t *params, uint64_t *out_frames)
{
    hzv_y4m_reader_t *yr = NULL;
    hzv_y4m_info_t yi;
    hzv_enc_params_t p;
    hzv_encoder_t *enc = NULL;
    uint8_t *frame_buf = NULL;
    uint64_t frames = 0u;
    int rc;

    if (!in_y4m || !out_hzv) return HZ_ERR_PARAM;
    rc = hzv_y4m_reader_open_file(in_y4m, &yi, &yr);
    if (rc != HZ_OK) return rc;

    if (params) {
        p = *params;
    } else {
        hzv_enc_params_default(&p);
    }
    if (p.width == 0u)  p.width  = yi.width;
    if (p.height == 0u) p.height = yi.height;
    if (p.fps_num == 0u) { p.fps_num = yi.fps_num; p.fps_den = yi.fps_den; }
    if (params == NULL || (params->width == 0u && params->height == 0u)) {
        p.pix_fmt_id = yi.pix_fmt_id;
    }

    rc = hzv_encoder_open_file(out_hzv, &p, &enc);
    if (rc != HZ_OK) goto cleanup;

    frame_buf = (uint8_t *)malloc(yi.frame_bytes);
    if (!frame_buf) { rc = HZ_ERR_NOMEM; goto cleanup; }

    for (;;) {
        rc = hzv_y4m_reader_read_frame(yr, frame_buf, yi.frame_bytes);
        if (rc < 0) goto cleanup;
        if (rc == 0) break;
        rc = hzv_encoder_write_frame(enc, frame_buf, yi.frame_bytes, -1);
        if (rc != HZ_OK) goto cleanup;
        frames++;
    }

    rc = hzv_encoder_finish(enc);
    if (rc == HZ_OK && out_frames) *out_frames = frames;

cleanup:
    free(frame_buf);
    hzv_encoder_close(enc);
    hzv_y4m_reader_close(yr);
    return rc;
}

int hzv_verify_file(const char *hzv_path, uint8_t out_yuv_sha256[32], uint64_t *out_frames)
{
    return hzv_decode_to_y4m(hzv_path, NULL, 0.0, 0.0, 0, 0, out_yuv_sha256, out_frames);
}

int hzv_extract_audio_to_wav(const char *in_hzv, uint32_t track_index, const char *out_wav)
{
#ifdef HZV_NO_AUDIO
    (void)in_hzv;
    (void)track_index;
    (void)out_wav;
    return HZ_ERR_UNSUPPORTED;
#else
    hzv_decoder_t *dec = NULL;
    uint8_t *blob = NULL;
    size_t blen = 0u;
    int is_hza2 = 0;
    hza_mem_reader_t mr;
    hza_io_t in_io, out_io;
    FILE *fp_out = NULL;
    int close_out = 1;
    int rc;

    if (!in_hzv || !out_wav) return HZ_ERR_PARAM;
    rc = hzv_decoder_open_file(in_hzv, &dec);
    if (rc != HZ_OK) return rc;

    rc = hzv_decoder_read_audio_track(dec, track_index, &blob, &blen, &is_hza2);
    hzv_decoder_close(dec);
    if (rc != HZ_OK) return rc;
    (void)is_hza2;

    if (strcmp(out_wav, "-") == 0) {
        fp_out = stdout;
        close_out = 0;
        set_bin_mode(fp_out);
    } else {
        fp_out = fopen(out_wav, "wb");
        if (!fp_out) { free(blob); return HZ_ERR_IO; }
    }

    hza_io_from_mem_ro(&in_io, &mr, blob, blen);
    hza_io_from_file(&out_io, fp_out, close_out);
    rc = hza_decode_hza_to_wav(&in_io, &out_io, 0.0, -1.0, NULL, NULL);

    if (close_out) fclose(fp_out);
    free(blob);
    return rc;
#endif
}
