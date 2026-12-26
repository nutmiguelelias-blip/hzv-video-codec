/*
 * test_video_portable.c - Standalone C99 verification harness for portable HZ Video
 *
 * Subcommands:
 *   verify <file.hzv> [expected_sha256]
 *   decode <file.hzv> <out.y4m|null> [ss_sec] [dur_sec]
 *   encode <in.y4m> <out.hzv> <l20|l11|v20|v12> [quality] [gop] [sub_gop]
 *   info <file.hzv>
 *   bitflips <file.hzv>
 *   fuzz [base.hzv]
 *
 * License: Apache-2.0
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hz_portable.h"
#include "hzv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const uint8_t *data;
    size_t         size;
    size_t         pos;
} MemIoCtx;

static size_t mem_read(void *ctx, uint8_t *buf, size_t nbytes)
{
    MemIoCtx *m = (MemIoCtx *)ctx;
    size_t rem = (m->pos <= m->size) ? (m->size - m->pos) : 0u;
    size_t take = (nbytes < rem) ? nbytes : rem;
    if (take > 0u) {
        memcpy(buf, m->data + m->pos, take);
        m->pos += take;
    }
    return take;
}

static int mem_seek(void *ctx, int64_t off, int whence)
{
    MemIoCtx *m = (MemIoCtx *)ctx;
    int64_t np = 0;
    if (whence == HZV_SEEK_SET) np = off;
    else if (whence == HZV_SEEK_CUR) np = (int64_t)m->pos + off;
    else if (whence == HZV_SEEK_END) np = (int64_t)m->size + off;
    else return -1;
    if (np < 0 || (uint64_t)np > (uint64_t)m->size) return -1;
    m->pos = (size_t)np;
    return 0;
}

static int64_t mem_tell(void *ctx)
{
    MemIoCtx *m = (MemIoCtx *)ctx;
    return (int64_t)m->pos;
}

static int decode_mem_all(const uint8_t *buf, size_t len, uint64_t *out_frames)
{
    MemIoCtx mc;
    hzv_io_t io;
    hzv_decoder_t *dec = NULL;
    hzv_info_t info;
    uint8_t *fbuf = NULL;
    uint64_t frames = 0u;
    int rc;

    mc.data = buf;
    mc.size = len;
    mc.pos = 0u;
    io.ctx = &mc;
    io.read = mem_read;
    io.write = NULL;
    io.seek = mem_seek;
    io.tell = mem_tell;
    io.seekable = 1;

    rc = hzv_decoder_open_io(&io, &dec);
    if (rc != HZ_OK) return rc;
    (void)hzv_decoder_get_info(dec, &info);
    if (info.frame_bytes == 0u || info.frame_bytes > 64u * 1024u * 1024u) {
        hzv_decoder_close(dec);
        return HZ_ERR_FORMAT;
    }
    fbuf = (uint8_t *)malloc(info.frame_bytes);
    if (!fbuf) {
        hzv_decoder_close(dec);
        return HZ_ERR_NOMEM;
    }
    for (;;) {
        int64_t pts = 0;
        rc = hzv_decoder_read_frame(dec, fbuf, info.frame_bytes, &pts);
        if (rc < 0) break;
        if (rc == 0) { rc = HZ_OK; break; }
        frames++;
    }
    free(fbuf);
    hzv_decoder_close(dec);
    if (out_frames) *out_frames = frames;
    return rc;
}

static uint8_t *slurp_file(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    uint8_t *buf;
    size_t sz, got;
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    {
        long lsz = ftell(fp);
        if (lsz <= 0) { fclose(fp); return NULL; }
        sz = (size_t)lsz;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    buf = (uint8_t *)malloc(sz);
    if (!buf) { fclose(fp); return NULL; }
    got = fread(buf, 1u, sz, fp);
    fclose(fp);
    if (got != sz) { free(buf); return NULL; }
    *out_len = sz;
    return buf;
}

static uint32_t xorshift32(uint32_t *st)
{
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static double now_sec(void)
{
#ifdef __wasi__
    return 0.0;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static int cmd_verify(int argc, char **argv)
{
    const char *path;
    const char *expected = NULL;
    hzv_info_t info;
    uint8_t sha[32];
    char hex[65];
    uint64_t frames = 0u;
    double t0, t1, secs, fps;
    int rc;

    if (argc < 3) return 2;
    path = argv[2];
    if (argc >= 4) expected = argv[3];

    rc = hzv_file_info(path, &info);
    if (rc != HZ_OK) {
        fprintf(stderr, "ERROR info %s: %d (%s)\n", path, rc, hz_strerror(rc));
        return 1;
    }

    t0 = now_sec();
    rc = hzv_verify_file(path, sha, &frames);
    t1 = now_sec();
    if (rc != HZ_OK) {
        fprintf(stderr, "ERROR verify %s: %d (%s)\n", path, rc, hz_strerror(rc));
        return 1;
    }
    hzv_sha256_hex(sha, hex);
    secs = t1 - t0;
    fps = (secs > 0.0) ? ((double)frames / secs) : 0.0;

    printf("OK file=%s mode=%s pix_fmt=%s size=%ux%u frames=%u sha256=%s sec=%.3f fps=%.2f\n",
           path, hzv_mode_name(info.mode), hzv_pix_fmt_name(info.pix_fmt_id),
           (unsigned int)info.width, (unsigned int)info.height,
           (unsigned int)frames, hex, secs, fps);

    if (expected && strcmp(hex, expected) != 0) {
        fprintf(stderr, "SHA256 MISMATCH! expected=%s got=%s\n", expected, hex);
        return 1;
    }
    return 0;
}

static int cmd_decode(int argc, char **argv)
{
    const char *in_hzv;
    const char *out_y4m;
    double ss = 0.0, dur = 0.0;
    int has_ss = 0, has_dur = 0;
    uint8_t sha[32];
    char hex[65];
    uint64_t frames = 0u;
    int rc;

    if (argc < 4) return 2;
    in_hzv = argv[2];
    out_y4m = (strcmp(argv[3], "null") == 0) ? NULL : argv[3];
    if (argc >= 5 && strcmp(argv[4], "-") != 0) {
        ss = atof(argv[4]);
        has_ss = 1;
    }
    if (argc >= 6 && strcmp(argv[5], "-") != 0) {
        dur = atof(argv[5]);
        has_dur = 1;
    }

    rc = hzv_decode_to_y4m(in_hzv, out_y4m, ss, dur, has_ss, has_dur, sha, &frames);
    if (rc != HZ_OK) {
        fprintf(stderr, "ERROR decode %s: %d (%s)\n", in_hzv, rc, hz_strerror(rc));
        return 1;
    }
    hzv_sha256_hex(sha, hex);
    printf("OK frames=%u sha256=%s\n", (unsigned int)frames, hex);
    return 0;
}

static int cmd_encode(int argc, char **argv)
{
    hzv_enc_params_t p;
    const char *in_y4m, *out_hzv, *mode_s;
    uint64_t frames = 0u;
    int rc;

    if (argc < 5) return 2;
    in_y4m = argv[2];
    out_hzv = argv[3];
    mode_s = argv[4];

    hzv_enc_params_default(&p);
    if (strcmp(mode_s, "l20") == 0) p.mode = HZV_MODE_L20;
    else if (strcmp(mode_s, "l11") == 0) p.mode = HZV_MODE_L11;
    else if (strcmp(mode_s, "v20") == 0) p.mode = HZV_MODE_V20;
    else if (strcmp(mode_s, "v12") == 0) p.mode = HZV_MODE_V12;
    else { fprintf(stderr, "Unknown mode %s\n", mode_s); return 2; }

    if (argc >= 6) p.vida_quality = (uint32_t)atoi(argv[5]);
    if (argc >= 7) p.gop_size = (uint32_t)atoi(argv[6]);
    if (argc >= 8) p.sub_gop = (uint32_t)atoi(argv[7]);

    rc = hzv_encode_from_y4m(in_y4m, out_hzv, &p, &frames);
    if (rc != HZ_OK) {
        fprintf(stderr, "ERROR encode %s -> %s: %d (%s)\n", in_y4m, out_hzv, rc, hz_strerror(rc));
        return 1;
    }
    printf("OK encoded frames=%u out=%s\n", (unsigned int)frames, out_hzv);
    return 0;
}

static int cmd_info(int argc, char **argv)
{
    hzv_info_t info;
    int rc;
    if (argc < 3) return 2;
    rc = hzv_file_info(argv[2], &info);
    if (rc != HZ_OK) {
        fprintf(stderr, "ERROR info: %d (%s)\n", rc, hz_strerror(rc));
        return 1;
    }
    printf("mode=%s(%u) pix=%s(%u) %ux%u fps=%u/%u frames=%u gop=%u q=%u vfr=%d idx=%d(%u gops,%u aux)\n",
           hzv_mode_name(info.mode), (unsigned int)info.mode,
           hzv_pix_fmt_name(info.pix_fmt_id), (unsigned int)info.pix_fmt_id,
           (unsigned int)info.width, (unsigned int)info.height,
           (unsigned int)info.fps_num, (unsigned int)info.fps_den,
           (unsigned int)info.total_frames, (unsigned int)info.gop_size,
           (unsigned int)info.vida_quality, info.is_vfr, info.has_index,
           (unsigned int)info.n_gops_indexed, (unsigned int)info.n_aux_indexed);
    return 0;
}

static int cmd_bitflips(int argc, char **argv)
{
    size_t sz = 0u;
    uint8_t *orig;
    uint8_t *copy;
    int rejected = 0, i;
    int total = 24;

    if (argc < 3) return 2;
    orig = slurp_file(argv[2], &sz);
    if (!orig || sz < HZV_HEADER_BYTES + 12u) {
        free(orig);
        fprintf(stderr, "ERROR slurp %s\n", argv[2]);
        return 1;
    }
    copy = (uint8_t *)malloc(sz);
    if (!copy) { free(orig); return 1; }

    /* First verify pristine buffer passes */
    if (decode_mem_all(orig, sz, NULL) != HZ_OK) {
        fprintf(stderr, "ERROR pristine file failed decode!\n");
        free(copy); free(orig);
        return 1;
    }

    for (i = 0; i < total; ++i) {
        size_t pos = ((size_t)i * (sz - 1u)) / (size_t)(total - 1);
        uint8_t bit = (uint8_t)(1u << (unsigned int)(i & 7));
        int rc;
        memcpy(copy, orig, sz);
        copy[pos] ^= bit;
        rc = decode_mem_all(copy, sz, NULL);
        if (rc < 0) {
            rejected++;
        } else {
            fprintf(stderr, "BITFLIP %d at offset %u NOT REJECTED!\n", i, (unsigned int)pos);
        }
    }

    free(copy);
    free(orig);
    printf("BITFLIPS %d/%d rejected (%s)\n", rejected, total, argv[2]);
    return (rejected == total) ? 0 : 1;
}

static int cmd_fuzz(int argc, char **argv)
{
    uint32_t rng = 0x12345678u;
    uint8_t *base = NULL;
    size_t base_sz = 0u;
    uint8_t buf[2048];
    int i;

    if (argc >= 3) {
        base = slurp_file(argv[2], &base_sz);
    }

    /* 1. Truncated prefixes of valid file */
    if (base && base_sz > 0u) {
        size_t step = (base_sz > 200u) ? (base_sz / 200u) : 1u;
        size_t len;
        for (len = 0u; len < base_sz; len += step) {
            int rc = decode_mem_all(base, len, NULL);
            if (rc == HZ_OK) {
                fprintf(stderr, "FUZZ WARNING: truncated len=%u succeeded!\n", (unsigned int)len);
                free(base);
                return 1;
            }
        }
    }

    /* 2. Random bytes & mutated HZV1 headers */
    for (i = 0; i < 400; ++i) {
        size_t n = (size_t)(xorshift32(&rng) % sizeof(buf));
        size_t j;
        for (j = 0u; j < n; ++j) {
            buf[j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
        }
        if (i >= 200 && n >= HZV_HEADER_BYTES) {
            /* Craft valid header CRC with wild fields to stress chunk parser */
            buf[0] = 'H'; buf[1] = 'Z'; buf[2] = 'V'; buf[3] = '1';
            buf[4] = 1u;
            buf[5] = (uint8_t)(1u + (xorshift32(&rng) % 5u));
            buf[6] = (uint8_t)(xorshift32(&rng) % 4u);
            hz_wr_u32le(buf + 48u, hz_crc32(buf, 48u));
        }
        (void)decode_mem_all(buf, n, NULL);
    }

    free(base);
    printf("FUZZ OK (0 crashes)\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (hz_portable_selftest() != HZ_OK) {
        fprintf(stderr, "hz_portable_selftest failed!\n");
        return 1;
    }
    if (argc < 2) {
        fprintf(stderr, "Usage: test_video_portable <verify|decode|encode|info|bitflips|fuzz> ...\n");
        return 2;
    }
    if (strcmp(argv[1], "verify") == 0)   return cmd_verify(argc, argv);
    if (strcmp(argv[1], "decode") == 0)   return cmd_decode(argc, argv);
    if (strcmp(argv[1], "encode") == 0)   return cmd_encode(argc, argv);
    if (strcmp(argv[1], "info") == 0)     return cmd_info(argc, argv);
    if (strcmp(argv[1], "bitflips") == 0) return cmd_bitflips(argc, argv);
    if (strcmp(argv[1], "fuzz") == 0)     return cmd_fuzz(argc, argv);
    fprintf(stderr, "Unknown command: %s\n", argv[1]);
    return 2;
}
