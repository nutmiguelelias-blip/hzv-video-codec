/*
 * hzv_native.c - Biblioteca nativa C11 + multihilo Win32 + bit-packing HZV1 (Modo L y Modo V).
 * Integra hzv_bitpack_med (MED/Rice/CRC32) y hz2_mem (HZ2 lossless audio).
 */
#pragma STDC FP_CONTRACT OFF

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  define HZV_EXPORT __declspec(dllexport)
#else
#  define HZV_EXPORT
#endif

#include "hzv_bitpack_med.h"
#include "hzv_native.h"
#include "hz_audio/hechizo.h"

static void put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t get_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static void put_u16_le(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static uint16_t get_u16_le(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static int choose_tile_shape(int w, int h, int *tw, int *th)
{
    if (w <= 0 || h <= 0) return -1;
    if ((w % 16) == 0 && (h % 16) == 0) {
        *tw = 16; *th = 16; return 0;
    }
    if ((w % 8) == 0 && (h % 32) == 0) {
        *tw = 8; *th = 32; return 0;
    }
    if ((w % 32) == 0 && (h % 8) == 0) {
        *tw = 32; *th = 8; return 0;
    }
    return -1;
}

HZV_EXPORT int hzv_native_init(void)
{
    hzv_crc32_init();
    if (!filtros_autoprueba())
        return -1;
    rango_iniciar_tablas();
    filtros_iniciar();
    return 0;
}

HZV_EXPORT uint32_t hzv_crc32_mem(const uint8_t *data, size_t len)
{
    return hzv_crc32(data, len);
}

HZV_EXPORT void hzv_native_free(void *ptr)
{
    free(ptr);
}

/* ============================================================================
 * 1. Modo L (100 % lossless YUV420p: Y 16x16, U/V adaptativo 16x16/8x32/32x8 + CRC-32)
 *    Formato frame: [u32 y_len][u32 u_len][u32 v_len][u32 crc32_raw_yuv] + y_blob + u_blob + v_blob
 * ============================================================================ */

HZV_EXPORT int hzv_encode_lossless_frame(
    const uint8_t *cur_yuv,
    const uint8_t *prev_yuv,
    int width,
    int height,
    int is_pframe,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
)
{
    int tw_y, th_y, tw_c, th_c;
    if (!cur_yuv || !out_buf || !out_len || width <= 0 || height <= 0 || (width & 1) || (height & 1))
        return -1;
    if (is_pframe && !prev_yuv)
        return -1;
    if (choose_tile_shape(width, height, &tw_y, &th_y) != 0)
        return -1;
    int cw = width / 2, ch = height / 2;
    if (choose_tile_shape(cw, ch, &tw_c, &th_c) != 0)
        return -1;
    if (out_cap < 16u)
        return -1;

    size_t y_bytes = (size_t)width * (size_t)height;
    size_t uv_bytes = (size_t)cw * (size_t)ch;
    size_t frame_bytes = y_bytes + 2u * uv_bytes;

    const uint8_t *cur_y = cur_yuv;
    const uint8_t *cur_u = cur_yuv + y_bytes;
    const uint8_t *cur_v = cur_u + uv_bytes;
    const uint8_t *prev_y = is_pframe ? prev_yuv : NULL;
    const uint8_t *prev_u = is_pframe ? (prev_yuv + y_bytes) : NULL;
    const uint8_t *prev_v = is_pframe ? (prev_u + uv_bytes) : NULL;

    size_t pos = 16u;
    size_t len_y = 0u, len_u = 0u, len_v = 0u;
    if (hzv_lossless_encode_plane(cur_y, prev_y, width, height, tw_y, th_y, is_pframe,
                                  out_buf + pos, out_cap - pos, &len_y) != 0)
        return -1;
    pos += len_y;
    if (hzv_lossless_encode_plane(cur_u, prev_u, cw, ch, tw_c, th_c, is_pframe,
                                  out_buf + pos, out_cap - pos, &len_u) != 0)
        return -1;
    pos += len_u;
    if (hzv_lossless_encode_plane(cur_v, prev_v, cw, ch, tw_c, th_c, is_pframe,
                                  out_buf + pos, out_cap - pos, &len_v) != 0)
        return -1;
    pos += len_v;

    uint32_t raw_crc = hzv_crc32(cur_yuv, frame_bytes);
    put_u32_le(out_buf + 0, (uint32_t)len_y);
    put_u32_le(out_buf + 4, (uint32_t)len_u);
    put_u32_le(out_buf + 8, (uint32_t)len_v);
    put_u32_le(out_buf + 12, raw_crc);
    *out_len = pos;
    return 0;
}

HZV_EXPORT int hzv_decode_lossless_frame(
    const uint8_t *in_buf,
    size_t in_len,
    const uint8_t *prev_yuv,
    int width,
    int height,
    int is_pframe,
    uint8_t *out_yuv
)
{
    int tw_y, th_y, tw_c, th_c;
    if (!in_buf || !out_yuv || in_len < 16u || width <= 0 || height <= 0 || (width & 1) || (height & 1))
        return -1;
    if (is_pframe && !prev_yuv)
        return -1;
    if (choose_tile_shape(width, height, &tw_y, &th_y) != 0)
        return -1;
    int cw = width / 2, ch = height / 2;
    if (choose_tile_shape(cw, ch, &tw_c, &th_c) != 0)
        return -1;

    uint32_t len_y = get_u32_le(in_buf + 0);
    uint32_t len_u = get_u32_le(in_buf + 4);
    uint32_t len_v = get_u32_le(in_buf + 8);
    uint32_t raw_crc = get_u32_le(in_buf + 12);
    if (16u + (size_t)len_y + (size_t)len_u + (size_t)len_v != in_len)
        return -1;

    size_t y_bytes = (size_t)width * (size_t)height;
    size_t uv_bytes = (size_t)cw * (size_t)ch;
    size_t frame_bytes = y_bytes + 2u * uv_bytes;

    uint8_t *out_y = out_yuv;
    uint8_t *out_u = out_yuv + y_bytes;
    uint8_t *out_v = out_u + uv_bytes;
    const uint8_t *prev_y = is_pframe ? prev_yuv : NULL;
    const uint8_t *prev_u = is_pframe ? (prev_yuv + y_bytes) : NULL;
    const uint8_t *prev_v = is_pframe ? (prev_u + uv_bytes) : NULL;

    size_t pos = 16u;
    if (hzv_lossless_decode_plane(in_buf + pos, len_y, prev_y, width, height, tw_y, th_y, is_pframe, out_y) != 0)
        return -1;
    pos += len_y;
    if (hzv_lossless_decode_plane(in_buf + pos, len_u, prev_u, cw, ch, tw_c, th_c, is_pframe, out_u) != 0)
        return -1;
    pos += len_u;
    if (hzv_lossless_decode_plane(in_buf + pos, len_v, prev_v, cw, ch, tw_c, th_c, is_pframe, out_v) != 0)
        return -1;

    if (hzv_crc32(out_yuv, frame_bytes) != raw_crc)
        return -2; /* CRC-32 mismatch */
    return 0;
}

/* Multihilo Win32 por GOPs para lote lossless Modo L */
typedef struct {
    const uint8_t *frames_yuv;
    uint8_t *out_yuv;
    int n_frames;
    int width;
    int height;
    int gop_size;
    int n_gops;
    size_t frame_bytes;
    volatile LONG next_gop;
    uint8_t **gop_bufs;
    size_t *gop_lens;
    const uint8_t *in_blob;
    const size_t *gop_offs;
    int err;
} GopBatchCtx;

static int process_one_gop_enc(GopBatchCtx *ctx, int g)
{
    int f0 = g * ctx->gop_size;
    int f1 = f0 + ctx->gop_size;
    if (f1 > ctx->n_frames) f1 = ctx->n_frames;
    int nf = f1 - f0;

    /* Cota superior por frame: frame_bytes * 5 / 4 + 4096 B */
    size_t max_frame_cap = ctx->frame_bytes + (ctx->frame_bytes >> 2) + 4096u;
    uint8_t *tmp_frame = (uint8_t *)malloc(max_frame_cap);
    size_t cap = 16u + (size_t)nf * (ctx->frame_bytes + 512u);
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!tmp_frame || !buf) {
        free(tmp_frame);
        free(buf);
        return -1;
    }

    put_u32_le(buf + 0, (uint32_t)nf);
    size_t pos = 4u;
    for (int i = 0; i < nf; i++) {
        int fi = f0 + i;
        const uint8_t *cur = ctx->frames_yuv + (size_t)fi * ctx->frame_bytes;
        const uint8_t *prev = (i == 0) ? NULL : (cur - ctx->frame_bytes);
        size_t flen = 0u;
        if (hzv_encode_lossless_frame(cur, prev, ctx->width, ctx->height, i != 0,
                                      tmp_frame, max_frame_cap, &flen) != 0) {
            free(tmp_frame);
            free(buf);
            return -1;
        }
        if (pos + 4u + flen > cap) {
            size_t new_cap = (pos + 4u + flen) * 2u;
            uint8_t *nb = (uint8_t *)realloc(buf, new_cap);
            if (!nb) {
                free(tmp_frame);
                free(buf);
                return -1;
            }
            buf = nb;
            cap = new_cap;
        }
        put_u32_le(buf + pos, (uint32_t)flen);
        pos += 4u;
        memcpy(buf + pos, tmp_frame, flen);
        pos += flen;
    }

    free(tmp_frame);
    ctx->gop_bufs[g] = buf;
    ctx->gop_lens[g] = pos;
    return 0;
}

static int process_one_gop_dec(GopBatchCtx *ctx, int g)
{
    int f0 = g * ctx->gop_size;
    int f1 = f0 + ctx->gop_size;
    if (f1 > ctx->n_frames) f1 = ctx->n_frames;
    int nf = f1 - f0;

    const uint8_t *gb = ctx->in_blob + ctx->gop_offs[g];
    size_t gl = ctx->gop_lens[g];
    if (gl < 4u) return -1;
    uint32_t stored_nf = get_u32_le(gb);
    if ((int)stored_nf != nf) return -1;

    size_t pos = 4u;
    for (int i = 0; i < nf; i++) {
        if (pos + 4u > gl) return -1;
        uint32_t flen = get_u32_le(gb + pos);
        pos += 4u;
        if (pos + (size_t)flen > gl) return -1;
        int fi = f0 + i;
        uint8_t *dst = ctx->out_yuv + (size_t)fi * ctx->frame_bytes;
        const uint8_t *prev = (i == 0) ? NULL : (dst - ctx->frame_bytes);
        int rc = hzv_decode_lossless_frame(gb + pos, flen, prev, ctx->width, ctx->height, i != 0, dst);
        if (rc != 0) return rc;
        pos += flen;
    }
    if (pos != gl) return -1;
    return 0;
}

#ifdef _WIN32
static DWORD WINAPI worker_enc_gops(LPVOID p)
{
    GopBatchCtx *ctx = (GopBatchCtx *)p;
    for (;;) {
        LONG g = InterlockedIncrement(&ctx->next_gop) - 1;
        if (g >= ctx->n_gops) break;
        int rc = process_one_gop_enc(ctx, (int)g);
        if (rc != 0) {
            ctx->err = rc;
            break;
        }
    }
    return 0;
}

static DWORD WINAPI worker_dec_gops(LPVOID p)
{
    GopBatchCtx *ctx = (GopBatchCtx *)p;
    for (;;) {
        LONG g = InterlockedIncrement(&ctx->next_gop) - 1;
        if (g >= ctx->n_gops) break;
        int rc = process_one_gop_dec(ctx, (int)g);
        if (rc != 0) {
            ctx->err = rc;
            break;
        }
    }
    return 0;
}
#endif

HZV_EXPORT int hzv_encode_lossless_batch_mt(
    const uint8_t *frames_yuv,
    int n_frames,
    int width,
    int height,
    int gop_size,
    int n_threads,
    uint8_t **out_blob,
    size_t *out_len
)
{
    if (!frames_yuv || !out_blob || !out_len || n_frames <= 0 || gop_size <= 0)
        return -1;
    *out_blob = NULL;
    *out_len = 0u;
    hzv_crc32_init();

    size_t frame_bytes = (size_t)width * (size_t)height * 3u / 2u;
    int n_gops = (n_frames + gop_size - 1) / gop_size;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_gops) n_threads = n_gops;
    if (n_threads > 16) n_threads = 16;

    GopBatchCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.frames_yuv = frames_yuv;
    ctx.n_frames = n_frames;
    ctx.width = width;
    ctx.height = height;
    ctx.gop_size = gop_size;
    ctx.n_gops = n_gops;
    ctx.frame_bytes = frame_bytes;
    ctx.next_gop = 0;
    ctx.gop_bufs = (uint8_t **)calloc((size_t)n_gops, sizeof(uint8_t *));
    ctx.gop_lens = (size_t *)calloc((size_t)n_gops, sizeof(size_t));
    if (!ctx.gop_bufs || !ctx.gop_lens) {
        free(ctx.gop_bufs);
        free(ctx.gop_lens);
        return -1;
    }

#ifdef _WIN32
    if (n_threads > 1) {
        HANDLE hs[16];
        int created = 0;
        for (int t = 0; t < n_threads; t++) {
            hs[t] = CreateThread(NULL, 256u * 1024u, worker_enc_gops, &ctx, 0, NULL);
            if (!hs[t]) break;
            created++;
        }
        if (created == 0) {
            worker_enc_gops(&ctx);
        } else {
            WaitForMultipleObjects((DWORD)created, hs, TRUE, INFINITE);
            for (int t = 0; t < created; t++) CloseHandle(hs[t]);
        }
    } else {
        worker_enc_gops(&ctx);
    }
#else
    for (int g = 0; g < n_gops; g++) {
        if ((ctx.err = process_one_gop_enc(&ctx, g)) != 0) break;
    }
#endif

    if (ctx.err != 0) {
        for (int g = 0; g < n_gops; g++) free(ctx.gop_bufs[g]);
        free(ctx.gop_bufs);
        free(ctx.gop_lens);
        return ctx.err;
    }

    /* Serializar batch container:
       [4B "HZLB"][4B n_frames][4B gop_size][4B n_gops][4B*n_gops gop_lens] + gops + [4B CRC32] */
    size_t hdr_sz = 16u + 4u * (size_t)n_gops;
    size_t tot_sz = hdr_sz + 4u;
    for (int g = 0; g < n_gops; g++) tot_sz += ctx.gop_lens[g];

    uint8_t *blob = (uint8_t *)malloc(tot_sz);
    if (!blob) {
        for (int g = 0; g < n_gops; g++) free(ctx.gop_bufs[g]);
        free(ctx.gop_bufs);
        free(ctx.gop_lens);
        return -1;
    }

    memcpy(blob + 0, "HZLB", 4);
    put_u32_le(blob + 4, (uint32_t)n_frames);
    put_u32_le(blob + 8, (uint32_t)gop_size);
    put_u32_le(blob + 12, (uint32_t)n_gops);
    size_t pos = hdr_sz;
    for (int g = 0; g < n_gops; g++) {
        put_u32_le(blob + 16u + 4u * (size_t)g, (uint32_t)ctx.gop_lens[g]);
        memcpy(blob + pos, ctx.gop_bufs[g], ctx.gop_lens[g]);
        pos += ctx.gop_lens[g];
        free(ctx.gop_bufs[g]);
    }
    uint32_t crc = hzv_crc32(blob, pos);
    put_u32_le(blob + pos, crc);

    free(ctx.gop_bufs);
    free(ctx.gop_lens);
    *out_blob = blob;
    *out_len = tot_sz;
    return 0;
}

HZV_EXPORT int hzv_decode_lossless_batch_mt(
    const uint8_t *blob,
    size_t blob_len,
    int width,
    int height,
    int n_threads,
    uint8_t *out_yuv,
    int *out_frames
)
{
    if (!blob || !out_yuv || !out_frames || blob_len < 20u)
        return -1;
    hzv_crc32_init();
    if (memcmp(blob, "HZLB", 4) != 0)
        return -1;

    uint32_t stored_crc = get_u32_le(blob + blob_len - 4u);
    if (hzv_crc32(blob, blob_len - 4u) != stored_crc)
        return -2; /* CRC-32 mismatch */

    int n_frames = (int)get_u32_le(blob + 4);
    int gop_size = (int)get_u32_le(blob + 8);
    int n_gops   = (int)get_u32_le(blob + 12);
    if (n_frames <= 0 || gop_size <= 0 || n_gops != (n_frames + gop_size - 1) / gop_size)
        return -1;
    size_t hdr_sz = 16u + 4u * (size_t)n_gops;
    if (hdr_sz + 4u > blob_len)
        return -1;

    size_t *gop_lens = (size_t *)malloc((size_t)n_gops * sizeof(size_t));
    size_t *gop_offs = (size_t *)malloc((size_t)n_gops * sizeof(size_t));
    if (!gop_lens || !gop_offs) {
        free(gop_lens);
        free(gop_offs);
        return -1;
    }

    size_t pos = hdr_sz;
    for (int g = 0; g < n_gops; g++) {
        uint32_t gl = get_u32_le(blob + 16u + 4u * (size_t)g);
        gop_offs[g] = pos;
        gop_lens[g] = (size_t)gl;
        pos += (size_t)gl;
        if (pos > blob_len - 4u) {
            free(gop_lens);
            free(gop_offs);
            return -1;
        }
    }
    if (pos != blob_len - 4u) {
        free(gop_lens);
        free(gop_offs);
        return -1;
    }

    size_t frame_bytes = (size_t)width * (size_t)height * 3u / 2u;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_gops) n_threads = n_gops;
    if (n_threads > 16) n_threads = 16;

    GopBatchCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.out_yuv = out_yuv;
    ctx.n_frames = n_frames;
    ctx.width = width;
    ctx.height = height;
    ctx.gop_size = gop_size;
    ctx.n_gops = n_gops;
    ctx.frame_bytes = frame_bytes;
    ctx.next_gop = 0;
    ctx.in_blob = blob;
    ctx.gop_offs = gop_offs;
    ctx.gop_lens = gop_lens;

#ifdef _WIN32
    if (n_threads > 1) {
        HANDLE hs[16];
        int created = 0;
        for (int t = 0; t < n_threads; t++) {
            hs[t] = CreateThread(NULL, 256u * 1024u, worker_dec_gops, &ctx, 0, NULL);
            if (!hs[t]) break;
            created++;
        }
        if (created == 0) {
            worker_dec_gops(&ctx);
        } else {
            WaitForMultipleObjects((DWORD)created, hs, TRUE, INFINITE);
            for (int t = 0; t < created; t++) CloseHandle(hs[t]);
        }
    } else {
        worker_dec_gops(&ctx);
    }
#else
    for (int g = 0; g < n_gops; g++) {
        if ((ctx.err = process_one_gop_dec(&ctx, g)) != 0) break;
    }
#endif

    free(gop_lens);
    free(gop_offs);
    if (ctx.err != 0)
        return ctx.err;
    *out_frames = n_frames;
    return 0;
}

/* ============================================================================
 * 2. Modo V (AskLargest Minimax + bit-packing C11 + CRC-32)
 * ============================================================================ */

typedef struct {
    float risk;
    int   idx;
} RiskItem;

static int cmp_risk_desc(const void *a, const void *b)
{
    const RiskItem *ra = (const RiskItem *)a;
    const RiskItem *rb = (const RiskItem *)b;
    if (ra->risk > rb->risk) return -1;
    if (ra->risk < rb->risk) return 1;
    return (ra->idx < rb->idx) ? -1 : ((ra->idx > rb->idx) ? 1 : 0);
}

HZV_EXPORT int hzv_modev_asklargest_assign(
    const float *ac_energy,
    const int16_t *dc_q,
    int n_tiles,
    int is_pframe,
    float skip_ac_thr,
    int skip_dc_thr,
    int k_e2b,
    int k_low64,
    uint8_t *tiers_out
)
{
    if (!ac_energy || !dc_q || !tiers_out || n_tiles <= 0)
        return -1;

    RiskItem *cands = (RiskItem *)malloc((size_t)n_tiles * sizeof(RiskItem));
    if (!cands) return -1;

    int n_active = 0;
    for (int i = 0; i < n_tiles; i++) {
        float e = ac_energy[i];
        int dc = (int)dc_q[i];
        int adc = dc < 0 ? -dc : dc;
        if (is_pframe && e <= skip_ac_thr && adc <= skip_dc_thr) {
            tiers_out[i] = 0u; /* SKIP */
        } else {
            tiers_out[i] = 1u; /* DC_ONLY baseline */
            cands[n_active].risk = e;
            cands[n_active].idx  = i;
            n_active++;
        }
    }

    if (n_active > 0 && (k_e2b > 0 || k_low64 > 0)) {
        qsort(cands, (size_t)n_active, sizeof(RiskItem), cmp_risk_desc);
        int lim_e2b = k_e2b < n_active ? k_e2b : n_active;
        for (int r = 0; r < lim_e2b; r++) {
            tiers_out[cands[r].idx] = 3u; /* VIDA_E2B_256 */
        }
        int lim_low = lim_e2b + k_low64;
        if (lim_low > n_active) lim_low = n_active;
        for (int r = lim_e2b; r < lim_low; r++) {
            if (cands[r].risk > 16.0f) {
                tiers_out[cands[r].idx] = 2u; /* VIDA_LOW64 */
            }
        }
    }

    free(cands);
    return 0;
}

static uint32_t zz16_enc(int16_t v)
{
    int32_t x = (int32_t)v;
    return (x >= 0) ? (uint32_t)(x * 2) : (uint32_t)(-x * 2 - 1);
}

static int16_t zz16_dec(uint32_t z)
{
    int32_t v = (z & 1u) ? (-(int32_t)(z >> 1) - 1) : (int32_t)(z >> 1);
    return (int16_t)v;
}

static int encode_dc_group16(HzvBitWriter *bw, const uint32_t *zvals, int count)
{
    unsigned best_k = 15u;
    uint32_t best_cost = 4u + (uint32_t)count * 16u;
    for (unsigned k = 0u; k <= 14u; k++) {
        uint32_t cost = 4u;
        int ok = 1;
        for (int i = 0; i < count; i++) {
            uint32_t q = zvals[i] >> k;
            if (q > 20u) {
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
    if (hzv_bw_put(bw, best_k, 4u) != 0) return -1;
    if (best_k == 15u) {
        for (int i = 0; i < count; i++) {
            if (hzv_bw_put(bw, zvals[i] & 0xFFFFu, 16u) != 0) return -1;
        }
        return 0;
    }
    for (int i = 0; i < count; i++) {
        uint32_t z = zvals[i];
        uint32_t q = z >> best_k;
        uint32_t low = z & ((1u << best_k) - 1u);
        uint32_t code = (((1u << q) - 1u) << (best_k + 1u)) | low;
        if (hzv_bw_put(bw, code, q + 1u + best_k) != 0) return -1;
    }
    return 0;
}

static int decode_dc_group16(HzvBitReader *br, uint32_t *zvals, int count)
{
    uint32_t h = 0u;
    if (hzv_br_get(br, 4u, &h) != 0) return -1;
    if (h == 15u) {
        for (int i = 0; i < count; i++) {
            if (hzv_br_get(br, 16u, &zvals[i]) != 0) return -1;
        }
        return 0;
    }
    for (int i = 0; i < count; i++) {
        uint32_t q = 0u, bit = 0u, low = 0u;
        for (;;) {
            if (hzv_br_get(br, 1u, &bit) != 0) return -1;
            if (bit == 0u) break;
            if (++q > 20u) return -1;
        }
        if (h > 0u && hzv_br_get(br, h, &low) != 0) return -1;
        uint32_t v = (q << h) | low;
        if (v > 65535u) return -1;
        zvals[i] = v;
    }
    return 0;
}

HZV_EXPORT int hzv_modev_pack_plane(
    const uint8_t *tiers,
    const int16_t *dc_q,
    const uint16_t *low64_scale_fp16,
    const uint16_t *low64_q12,
    const uint32_t *e2b_tile_sel,
    const uint32_t *e2b_meta_y,
    const uint32_t *e2b_q24,
    int n_tiles,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
)
{
    if (!tiers || !dc_q || !out_buf || !out_len || n_tiles <= 0 || out_cap < 20u)
        return -1;
    hzv_crc32_init();

    uint32_t n_dc = 0u, n_low64 = 0u, n_e2b = 0u;
    for (int i = 0; i < n_tiles; i++) {
        uint8_t t = tiers[i] & 3u;
        if (t > 0u) n_dc++;
        if (t == 2u) n_low64++;
        if (t == 3u) n_e2b++;
    }
    if (n_low64 > 0u && (!low64_scale_fp16 || !low64_q12)) return -1;
    if (n_e2b > 0u && (!e2b_tile_sel || !e2b_meta_y || !e2b_q24)) return -1;

    put_u32_le(out_buf + 0, (uint32_t)n_tiles);
    put_u32_le(out_buf + 4, n_dc);
    put_u32_le(out_buf + 8, n_low64);
    put_u32_le(out_buf + 12, n_e2b);

    HzvBitWriter bw;
    hzv_bw_init(&bw, out_buf + 16u, out_cap - 20u);
    for (int i = 0; i < n_tiles; i++) {
        if (hzv_bw_put(&bw, (uint32_t)(tiers[i] & 3u), 2u) != 0) return -1;
    }

    if (n_dc > 0u) {
        uint32_t grp[16];
        int gpos = 0;
        for (int i = 0; i < n_tiles; i++) {
            if ((tiers[i] & 3u) != 0u) {
                grp[gpos++] = zz16_enc(dc_q[i]);
                if (gpos == 16) {
                    if (encode_dc_group16(&bw, grp, 16) != 0) return -1;
                    gpos = 0;
                }
            }
        }
        if (gpos > 0) {
            if (encode_dc_group16(&bw, grp, gpos) != 0) return -1;
        }
    }
    if (hzv_bw_flush(&bw) != 0) return -1;

    size_t pos = 16u + hzv_bw_bytes(&bw);
    size_t need_bulk = (size_t)n_low64 * 26u + (size_t)n_e2b * 104u;
    if (pos + need_bulk + 4u > out_cap) return -1;

    for (int i = 0; i < n_tiles; i++) {
        uint8_t t = tiers[i] & 3u;
        if (t == 2u) {
            put_u16_le(out_buf + pos, low64_scale_fp16[i]);
            pos += 2u;
            const uint16_t *q12 = low64_q12 + (size_t)i * 16u;
            for (int p = 0; p < 16; p += 2) {
                uint16_t a = q12[p] & 0x0FFFu;
                uint16_t b = q12[p + 1] & 0x0FFFu;
                out_buf[pos++] = (uint8_t)(a & 0xFFu);
                out_buf[pos++] = (uint8_t)(((a >> 8) & 0x0Fu) | ((b & 0x0Fu) << 4));
                out_buf[pos++] = (uint8_t)((b >> 4) & 0xFFu);
            }
        }
    }

    for (int i = 0; i < n_tiles; i++) {
        uint8_t t = tiers[i] & 3u;
        if (t == 3u) {
            put_u32_le(out_buf + pos, e2b_tile_sel[i]);
            put_u32_le(out_buf + pos + 4u, e2b_meta_y[i]);
            pos += 8u;
            const uint32_t *q24 = e2b_q24 + (size_t)i * 32u;
            for (int l = 0; l < 32; l++) {
                uint32_t w = q24[l];
                out_buf[pos++] = (uint8_t)(w & 0xFFu);
                out_buf[pos++] = (uint8_t)((w >> 8) & 0xFFu);
                out_buf[pos++] = (uint8_t)((w >> 16) & 0xFFu);
            }
        }
    }

    uint32_t crc = hzv_crc32(out_buf, pos);
    put_u32_le(out_buf + pos, crc);
    *out_len = pos + 4u;
    return 0;
}

HZV_EXPORT int hzv_modev_unpack_plane(
    const uint8_t *in_buf,
    size_t in_len,
    int n_tiles,
    uint8_t *tiers_out,
    int16_t *dc_q_out,
    uint16_t *low64_scale_fp16_out,
    uint16_t *low64_q12_out,
    uint32_t *e2b_tile_sel_out,
    uint32_t *e2b_meta_y_out,
    uint32_t *e2b_q24_out
)
{
    if (!in_buf || !tiers_out || !dc_q_out || !low64_scale_fp16_out || !low64_q12_out
        || !e2b_tile_sel_out || !e2b_meta_y_out || !e2b_q24_out || in_len < 20u || n_tiles <= 0)
        return -1;
    hzv_crc32_init();

    uint32_t stored_crc = get_u32_le(in_buf + in_len - 4u);
    if (hzv_crc32(in_buf, in_len - 4u) != stored_crc)
        return -2;

    uint32_t s_tiles = get_u32_le(in_buf + 0);
    uint32_t n_dc    = get_u32_le(in_buf + 4);
    uint32_t n_low64 = get_u32_le(in_buf + 8);
    uint32_t n_e2b   = get_u32_le(in_buf + 12);
    if ((int)s_tiles != n_tiles) return -1;

    size_t need_bulk = (size_t)n_low64 * 26u + (size_t)n_e2b * 104u;
    if (16u + need_bulk + 4u > in_len) return -1;
    size_t bit_bytes_avail = in_len - 20u - need_bulk;

    HzvBitReader br;
    hzv_br_init(&br, in_buf + 16u, bit_bytes_avail);
    uint32_t c_dc = 0u, c_low64 = 0u, c_e2b = 0u;
    for (int i = 0; i < n_tiles; i++) {
        uint32_t tv = 0u;
        if (hzv_br_get(&br, 2u, &tv) != 0) return -1;
        tiers_out[i] = (uint8_t)tv;
        dc_q_out[i] = 0;
        if (tv > 0u) c_dc++;
        if (tv == 2u) c_low64++;
        if (tv == 3u) c_e2b++;
    }
    if (c_dc != n_dc || c_low64 != n_low64 || c_e2b != n_e2b) return -1;

    if (n_dc > 0u) {
        uint32_t grp[16];
        int gpos = 0;
        int cur_idx[16];
        for (int i = 0; i < n_tiles; i++) {
            if (tiers_out[i] != 0u) {
                cur_idx[gpos++] = i;
                if (gpos == 16) {
                    if (decode_dc_group16(&br, grp, 16) != 0) return -1;
                    for (int k = 0; k < 16; k++) dc_q_out[cur_idx[k]] = zz16_dec(grp[k]);
                    gpos = 0;
                }
            }
        }
        if (gpos > 0) {
            if (decode_dc_group16(&br, grp, gpos) != 0) return -1;
            for (int k = 0; k < gpos; k++) dc_q_out[cur_idx[k]] = zz16_dec(grp[k]);
        }
    }
    if (hzv_br_finish(&br) != 0) return -1;

    size_t pos = 16u + bit_bytes_avail;
    for (int i = 0; i < n_tiles; i++) {
        if (tiers_out[i] == 2u) {
            low64_scale_fp16_out[i] = get_u16_le(in_buf + pos);
            pos += 2u;
            uint16_t *q12 = low64_q12_out + (size_t)i * 16u;
            for (int p = 0; p < 16; p += 2) {
                uint32_t b0 = in_buf[pos++];
                uint32_t b1 = in_buf[pos++];
                uint32_t b2 = in_buf[pos++];
                q12[p]     = (uint16_t)(b0 | ((b1 & 0x0Fu) << 8));
                q12[p + 1] = (uint16_t)((b1 >> 4) | (b2 << 4));
            }
        }
    }

    for (int i = 0; i < n_tiles; i++) {
        if (tiers_out[i] == 3u) {
            e2b_tile_sel_out[i] = get_u32_le(in_buf + pos);
            e2b_meta_y_out[i]   = get_u32_le(in_buf + pos + 4u);
            pos += 8u;
            uint32_t *q24 = e2b_q24_out + (size_t)i * 32u;
            for (int l = 0; l < 32; l++) {
                uint32_t w = (uint32_t)in_buf[pos]
                           | ((uint32_t)in_buf[pos + 1u] << 8)
                           | ((uint32_t)in_buf[pos + 2u] << 16);
                pos += 3u;
                q24[l] = w;
            }
        }
    }

    if (pos != in_len - 4u) return -1;
    return 0;
}
