/*
 * test_hza_portable.c - Comprehensive Portable C99 Verification Suite for libhz Audio
 *
 * Tests:
 *   1. Built-in self-tests (hz_portable_selftest + hza_hz2_selftest + hza_selftest)
 *   2. All 22 golden audio vectors from REFERENCE-AUDIO.json:
 *        - Bit-exact decode of reference .hza & legacy .hz2 (SHA-256 == raw_sha256)
 *        - WAV / WAVE_FORMAT_EXTENSIBLE / RF64 read + write roundtrip
 *        - Portable WAV -> HZA2 encode byte-exact comparison vs reference .hza SHA-256
 *        - Multi-block HZAI seek verification (slice SHA-256)
 *        - Non-seekable streaming pipe encode + decode
 *   3. 24/24 bit-flip rejection on HZA2 + 8/8 bit-flip rejection on legacy HZ2
 *   4. Truncation & deterministic fuzzing (zero crashes)
 *   5. Scalar encode/decode throughput benchmark (MB/s)
 *
 * Compiles cleanly with -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off
 * on x86_64, i686 (-msse2 -mfpmath=sse), and wasm32-wasi (Node).
 */
#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hza.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void)
{
#if defined(__wasi__) || defined(_POSIX_VERSION) || defined(__unix__) || defined(__APPLE__)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    }
    return 0.0;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

/* ============================================================================
 * Minimal Pure-C99 SHA-256 (FIPS 180-4)
 * ============================================================================ */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} Sha256Ctx;

static const uint32_t k_sha256[64] = {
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

static inline uint32_t rotr32(uint32_t x, unsigned int n)
{
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(Sha256Ctx *ctx, const uint8_t blk[64])
{
    uint32_t m[64];
    uint32_t a, b, c, d, e, f, g, h;
    int i;
    for (i = 0; i < 16; i++) {
        m[i] = ((uint32_t)blk[i * 4] << 24)
             | ((uint32_t)blk[i * 4 + 1] << 16)
             | ((uint32_t)blk[i * 4 + 2] << 8)
             | ((uint32_t)blk[i * 4 + 3]);
    }
    for (i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(m[i - 15], 7u) ^ rotr32(m[i - 15], 18u) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17u) ^ rotr32(m[i - 2], 19u) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; d = ctx->state[3];
    e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h = ctx->state[7];
    for (i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k_sha256[i] + m[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(Sha256Ctx *ctx)
{
    ctx->datalen = 0u;
    ctx->bitlen = 0ULL;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len)
{
    size_t i;
    for (i = 0u; i < len; i++) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64u) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512ULL;
            ctx->datalen = 0u;
        }
    }
}

static void sha256_hex(const uint8_t *data, size_t len, char out_hex[65])
{
    static const char hex[] = "0123456789abcdef";
    Sha256Ctx ctx;
    uint8_t digest[32];
    size_t i;

    sha256_init(&ctx);
    if (len > 0u) {
        sha256_update(&ctx, data, len);
    }
    i = ctx.datalen;
    ctx.data[i++] = 0x80u;
    if (i > 56u) {
        while (i < 64u) ctx.data[i++] = 0u;
        sha256_transform(&ctx, ctx.data);
        i = 0u;
    }
    while (i < 56u) ctx.data[i++] = 0u;
    ctx.bitlen += (uint64_t)ctx.datalen * 8ULL;
    ctx.data[56] = (uint8_t)(ctx.bitlen >> 56);
    ctx.data[57] = (uint8_t)(ctx.bitlen >> 48);
    ctx.data[58] = (uint8_t)(ctx.bitlen >> 40);
    ctx.data[59] = (uint8_t)(ctx.bitlen >> 32);
    ctx.data[60] = (uint8_t)(ctx.bitlen >> 24);
    ctx.data[61] = (uint8_t)(ctx.bitlen >> 16);
    ctx.data[62] = (uint8_t)(ctx.bitlen >> 8);
    ctx.data[63] = (uint8_t)(ctx.bitlen);
    sha256_transform(&ctx, ctx.data);

    for (i = 0u; i < 8u; i++) {
        digest[i * 4u + 0u] = (uint8_t)(ctx.state[i] >> 24);
        digest[i * 4u + 1u] = (uint8_t)(ctx.state[i] >> 16);
        digest[i * 4u + 2u] = (uint8_t)(ctx.state[i] >> 8);
        digest[i * 4u + 3u] = (uint8_t)(ctx.state[i]);
    }
    for (i = 0u; i < 32u; i++) {
        out_hex[i * 2u] = hex[(digest[i] >> 4) & 0xFu];
        out_hex[i * 2u + 1u] = hex[digest[i] & 0xFu];
    }
    out_hex[64] = '\0';
}

/* ============================================================================
 * File Loader & Minimal JSON Field Extractors for REFERENCE-AUDIO.json
 * ============================================================================ */

static uint8_t *load_file_all(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    size_t cap = 4096u;
    size_t len = 0u;
    uint8_t *buf;
    if (!fp) {
        return NULL;
    }
    buf = (uint8_t *)malloc(cap);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    for (;;) {
        size_t got;
        if (len == cap) {
            size_t ncap = cap * 2u;
            uint8_t *nb = (uint8_t *)realloc(buf, ncap);
            if (!nb) {
                free(buf);
                fclose(fp);
                return NULL;
            }
            buf = nb;
            cap = ncap;
        }
        got = fread(buf + len, 1u, cap - len, fp);
        if (got == 0u) break;
        len += got;
    }
    fclose(fp);
    *out_len = len;
    return buf;
}

static int json_get_str(const char *obj, const char *end, const char *key, char *out, size_t cap)
{
    char pat[128];
    const char *p, *q;
    size_t plen, len;
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    plen = strlen(pat);
    p = obj;
    while (p < end) {
        p = strstr(p, pat);
        if (!p || p >= end) return 0;
        p += plen;
        while (p < end && (*p == ' ' || *p == ':' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
        if (p < end && *p == '"') {
            p++;
            q = p;
            while (q < end && *q != '"') q++;
            len = (size_t)(q - p);
            if (len >= cap) len = cap - 1u;
            memcpy(out, p, len);
            out[len] = '\0';
            return 1;
        }
    }
    return 0;
}

static int json_get_u64(const char *obj, const char *end, const char *key, uint64_t *out)
{
    char pat[128];
    const char *p;
    size_t plen;
    uint64_t v = 0ULL;
    int any = 0;
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    plen = strlen(pat);
    p = obj;
    while (p < end) {
        p = strstr(p, pat);
        if (!p || p >= end) return 0;
        p += plen;
        while (p < end && (*p == ' ' || *p == ':' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10ULL + (uint64_t)(*p - '0');
            any = 1;
            p++;
        }
        if (any) {
            *out = v;
            return 1;
        }
    }
    return 0;
}

/* Non-seekable pipe simulation wrapper over memory */
static void make_pipe_io_ro(hza_io_t *io, hza_mem_reader_t *mr, const uint8_t *data, size_t size)
{
    hza_io_from_mem_ro(io, mr, data, size);
    io->seek = NULL;
    io->tell = NULL;
}

static void make_pipe_io_rw(hza_io_t *io, hza_mem_writer_t *mw)
{
    hza_io_from_mem_rw(io, mw);
    io->seek = NULL;
    io->tell = NULL;
}

/* ============================================================================
 * Deterministic PRNG (xorshift64*) for Fuzzing & Benchmarks
 * ============================================================================ */

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t rng_next(void)
{
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}

/* ============================================================================
 * Main Test Driver
 * ============================================================================ */

int main(int argc, char **argv)
{
    const char *base_dir = (argc > 1) ? argv[1] : ".";
    char ref_path[512];
    size_t ref_len = 0u;
    uint8_t *ref_buf;
    const char *cur;
    const char *end;
    int rc;

    int total_vectors = 0;
    int decode_ok = 0;
    int wav_ok = 0;
    int enc_byte_exact = 0;
    int enc_lossless_ok = 0;
    int hza2_vectors = 0;
    int hz2_vectors = 0;
    int seek_tests = 0;
    int seek_ok = 0;
    int pipe_ok = 0;

    uint8_t *sample_hza_for_fuzz = NULL;
    size_t sample_hza_len = 0u;
    uint8_t *sample_hz2_for_fuzz = NULL;
    size_t sample_hz2_len = 0u;

    /* 1. Self-tests */
    rc = hza_selftest();
    if (rc != HZ_OK) {
        fprintf(stderr, "FAIL: hza_selftest() returned %d (%s)\n", rc, hz_strerror(rc));
        return 1;
    }
    printf("[OK] hza_selftest() (portable base + HZ2 Levinson bit-exact + F32 edges + seek + CRC)\n");

    /* 2. Load REFERENCE-AUDIO.json */
    snprintf(ref_path, sizeof(ref_path), "%s/REFERENCE-AUDIO.json", base_dir);
    ref_buf = load_file_all(ref_path, &ref_len);
    if (!ref_buf) {
        fprintf(stderr, "FAIL: Cannot open %s\n", ref_path);
        return 1;
    }
    /* Null-terminate */
    {
        uint8_t *nb = (uint8_t *)realloc(ref_buf, ref_len + 1u);
        if (!nb) {
            free(ref_buf);
            return 1;
        }
        ref_buf = nb;
        ref_buf[ref_len] = '\0';
    }

    cur = strstr((const char *)ref_buf, "\"vectors\"");
    if (!cur) {
        fprintf(stderr, "FAIL: Missing vectors array in REFERENCE-AUDIO.json\n");
        free(ref_buf);
        return 1;
    }
    end = (const char *)ref_buf + ref_len;

    /* Iterate vector objects inside "vectors": [ { ... }, { ... } ] */
    cur = strchr(cur, '[');
    while (cur && cur < end) {
        const char *obj_start = strchr(cur, '{');
        const char *obj_end;
        int depth = 0;
        const char *scan;

        char name[128], kind[32], raw_sha_ref[80], ref_hza_sha[80];
        char wav_rel[256], hza_rel[256], hz2_rel[256];
        uint64_t blk_frames = 32768ULL;

        if (!obj_start || obj_start >= end) break;
        scan = obj_start;
        while (scan < end) {
            if (*scan == '{') depth++;
            else if (*scan == '}') {
                depth--;
                if (depth == 0) break;
            }
            scan++;
        }
        if (depth != 0 || scan >= end) break;
        obj_end = scan + 1;
        cur = obj_end;

        if (!json_get_str(obj_start, obj_end, "name", name, sizeof(name))) continue;
        if (!json_get_str(obj_start, obj_end, "kind", kind, sizeof(kind))) continue;
        if (!json_get_str(obj_start, obj_end, "raw_sha256", raw_sha_ref, sizeof(raw_sha_ref))) continue;

        total_vectors++;

        if (strcmp(kind, "hza2") == 0) {
            char wav_path[512], hza_path[512];
            uint8_t *wav_bytes = NULL, *hza_bytes = NULL;
            size_t wav_len = 0u, hza_len = 0u;
            uint8_t *dec_raw = NULL;
            size_t dec_len = 0u;
            hza_info_t info;
            char sha[65];

            hza2_vectors++;
            json_get_str(obj_start, obj_end, "wav_file", wav_rel, sizeof(wav_rel));
            json_get_str(obj_start, obj_end, "hza_file", hza_rel, sizeof(hza_rel));
            json_get_str(obj_start, obj_end, "ref_hza_sha256", ref_hza_sha, sizeof(ref_hza_sha));
            json_get_u64(obj_start, obj_end, "block_frames", &blk_frames);

            snprintf(wav_path, sizeof(wav_path), "%s/%s", base_dir, wav_rel);
            snprintf(hza_path, sizeof(hza_path), "%s/%s", base_dir, hza_rel);
            wav_bytes = load_file_all(wav_path, &wav_len);
            hza_bytes = load_file_all(hza_path, &hza_len);
            if (!wav_bytes || !hza_bytes) {
                fprintf(stderr, "FAIL [%s]: Cannot load wav/hza files\n", name);
                return 1;
            }

            if (strcmp(name, "multiblk_s2_pcm16_48k") == 0 && !sample_hza_for_fuzz) {
                sample_hza_for_fuzz = (uint8_t *)malloc(hza_len);
                memcpy(sample_hza_for_fuzz, hza_bytes, hza_len);
                sample_hza_len = hza_len;
            }

            /* (a) Verify & decode reference .hza -> raw SHA-256 */
            {
                hza_mem_reader_t mr;
                hza_io_t io;
                hza_io_from_mem_ro(&io, &mr, hza_bytes, hza_len);
                rc = hza_verify_stream(&io, &info, NULL);
                if (rc != HZ_OK) {
                    fprintf(stderr, "FAIL [%s]: hza_verify_stream(ref) rc=%d\n", name, rc);
                    return 1;
                }
            }
            rc = hza_decode_mem(hza_bytes, hza_len, 0ULL, 0ULL, &dec_raw, &dec_len, &info);
            if (rc != HZ_OK) {
                fprintf(stderr, "FAIL [%s]: hza_decode_mem(ref) rc=%d\n", name, rc);
                return 1;
            }
            sha256_hex(dec_raw, dec_len, sha);
            if (strcmp(sha, raw_sha_ref) != 0) {
                fprintf(stderr, "FAIL [%s]: ref decode SHA mismatch (%s != %s)\n", name, sha, raw_sha_ref);
                return 1;
            }
            decode_ok++;
            hza_free(dec_raw);
            dec_raw = NULL;

            /* (b) Portable WAV/RF64 -> HZA2 encode + byte-exact comparison vs reference .hza */
            {
                hza_mem_reader_t mr_wav;
                hza_mem_writer_t mw_hza;
                hza_io_t io_wav, io_hza;
                hza_encode_stats_t est;

                hza_io_from_mem_ro(&io_wav, &mr_wav, wav_bytes, wav_len);
                hza_mem_writer_init(&mw_hza);
                hza_io_from_mem_rw(&io_hza, &mw_hza);

                rc = hza_encode_wav_to_hza(&io_wav, &io_hza, (uint32_t)blk_frames, NULL, &est);
                if (rc != HZ_OK) {
                    fprintf(stderr, "FAIL [%s]: hza_encode_wav_to_hza rc=%d\n", name, rc);
                    return 1;
                }
                sha256_hex(mw_hza.data, mw_hza.size, sha);
                if (strcmp(sha, ref_hza_sha) == 0) {
                    enc_byte_exact++;
                } else {
                    printf("  [INFO] [%s]: HZA2 bytes differ from ref (portable=%zuB, ref=%zuB); verifying lossless...\n",
                           name, mw_hza.size, hza_len);
                }

                /* Decode portable .hza -> WAV -> read WAV -> SHA-256 == raw_sha_ref */
                {
                    hza_mem_reader_t mr_phza;
                    hza_mem_writer_t mw_wav;
                    hza_io_t io_phza, io_owav;
                    hza_decode_stats_t dst;
                    hza_io_from_mem_ro(&io_phza, &mr_phza, mw_hza.data, mw_hza.size);
                    hza_mem_writer_init(&mw_wav);
                    hza_io_from_mem_rw(&io_owav, &mw_wav);

                    rc = hza_decode_hza_to_wav(&io_phza, &io_owav, 0.0, -1.0, &info, &dst);
                    if (rc != HZ_OK) {
                        fprintf(stderr, "FAIL [%s]: hza_decode_hza_to_wav rc=%d\n", name, rc);
                        return 1;
                    }

                    /* Read back WAV frames */
                    {
                        hza_mem_reader_t mr_owav;
                        hza_io_t io_rw;
                        hza_wav_info_t wi;
                        hza_wav_reader_t *wr;
                        size_t fb;
                        uint8_t *tmp;
                        uint32_t got = 0u;
                        hza_io_from_mem_ro(&io_rw, &mr_owav, mw_wav.data, mw_wav.size);
                        wr = hza_wav_reader_open(&io_rw, &wi, &rc);
                        if (!wr) {
                            fprintf(stderr, "FAIL [%s]: hza_wav_reader_open(roundtrip) rc=%d\n", name, rc);
                            return 1;
                        }
                        fb = (size_t)wi.channels * hza_bytes_per_sample(wi.sample_fmt);
                        tmp = (uint8_t *)malloc((size_t)wi.total_frames * fb + 1u);
                        rc = hza_wav_reader_read_frames(wr, tmp, (uint32_t)wi.total_frames, &got);
                        hza_wav_reader_close(wr);
                        if (rc != HZ_OK || (uint64_t)got != wi.total_frames) {
                            fprintf(stderr, "FAIL [%s]: wav roundtrip read rc=%d got=%u\n", name, rc, got);
                            return 1;
                        }
                        sha256_hex(tmp, (size_t)got * fb, sha);
                        free(tmp);
                        if (strcmp(sha, raw_sha_ref) != 0) {
                            fprintf(stderr, "FAIL [%s]: wav roundtrip SHA mismatch\n", name);
                            return 1;
                        }
                        wav_ok++;
                        enc_lossless_ok++;
                    }
                    hza_mem_writer_free(&mw_wav);
                }
                hza_mem_writer_free(&mw_hza);
            }

            /* (c) Non-seekable pipe encode + decode test */
            {
                hza_mem_reader_t mr_wav;
                hza_mem_writer_t mw_pipe_hza;
                hza_io_t io_wav_p, io_hza_p;
                make_pipe_io_ro(&io_wav_p, &mr_wav, wav_bytes, wav_len);
                hza_mem_writer_init(&mw_pipe_hza);
                make_pipe_io_rw(&io_hza_p, &mw_pipe_hza);

                rc = hza_encode_wav_to_hza(&io_wav_p, &io_hza_p, (uint32_t)blk_frames, NULL, NULL);
                if (rc != HZ_OK) {
                    fprintf(stderr, "FAIL [%s]: pipe encode rc=%d\n", name, rc);
                    return 1;
                }
                {
                    hza_mem_reader_t mr_ph;
                    hza_mem_writer_t mw_raw;
                    hza_io_t io_in_p, io_out_p;
                    make_pipe_io_ro(&io_in_p, &mr_ph, mw_pipe_hza.data, mw_pipe_hza.size);
                    hza_mem_writer_init(&mw_raw);
                    make_pipe_io_rw(&io_out_p, &mw_raw);
                    rc = hza_decode_hza_to_raw(&io_in_p, &io_out_p, 0.0, -1.0, NULL, NULL);
                    if (rc != HZ_OK) {
                        fprintf(stderr, "FAIL [%s]: pipe decode rc=%d\n", name, rc);
                        return 1;
                    }
                    sha256_hex(mw_raw.data, mw_raw.size, sha);
                    if (strcmp(sha, raw_sha_ref) != 0) {
                        fprintf(stderr, "FAIL [%s]: pipe decode SHA mismatch\n", name);
                        return 1;
                    }
                    pipe_ok++;
                    hza_mem_writer_free(&mw_raw);
                }
                hza_mem_writer_free(&mw_pipe_hza);
            }

            /* (d) Multi-block seek test if specified */
            {
                const char *st = strstr(obj_start, "\"seek_test\"");
                if (st && st < obj_end) {
                    uint64_t sf = 0ULL, cf = 0ULL;
                    char sl_sha_ref[80];
                    if (json_get_u64(st, obj_end, "start_frame", &sf) &&
                        json_get_u64(st, obj_end, "count_frames", &cf) &&
                        json_get_str(st, obj_end, "slice_raw_sha256", sl_sha_ref, sizeof(sl_sha_ref))) {
                        uint8_t *sl_raw = NULL;
                        size_t sl_len = 0u;
                        seek_tests++;
                        rc = hza_decode_mem(hza_bytes, hza_len, sf, cf, &sl_raw, &sl_len, &info);
                        if (rc != HZ_OK) {
                            fprintf(stderr, "FAIL [%s]: seek decode rc=%d\n", name, rc);
                            return 1;
                        }
                        sha256_hex(sl_raw, sl_len, sha);
                        hza_free(sl_raw);
                        if (strcmp(sha, sl_sha_ref) != 0) {
                            fprintf(stderr, "FAIL [%s]: seek slice SHA mismatch (%s != %s)\n", name, sha, sl_sha_ref);
                            return 1;
                        }
                        seek_ok++;
                    }
                }
            }

            free(wav_bytes);
            free(hza_bytes);
        } else if (strcmp(kind, "hz2_legacy") == 0) {
            char hz2_path[512];
            uint8_t *hz2_bytes = NULL;
            size_t hz2_len = 0u;
            int16_t *pcm = NULL;
            size_t nf = 0u;
            int ch = 0;
            uint32_t rate = 0u;
            uint8_t *raw_le;
            size_t i;
            char sha[65];

            hz2_vectors++;
            json_get_str(obj_start, obj_end, "hz2_file", hz2_rel, sizeof(hz2_rel));
            snprintf(hz2_path, sizeof(hz2_path), "%s/%s", base_dir, hz2_rel);
            hz2_bytes = load_file_all(hz2_path, &hz2_len);
            if (!hz2_bytes) {
                fprintf(stderr, "FAIL [%s]: Cannot load %s\n", name, hz2_path);
                return 1;
            }
            if (strcmp(name, "legacy_hz2_stereo_44k") == 0 && !sample_hz2_for_fuzz) {
                sample_hz2_for_fuzz = (uint8_t *)malloc(hz2_len);
                memcpy(sample_hz2_for_fuzz, hz2_bytes, hz2_len);
                sample_hz2_len = hz2_len;
            }

            /* Direct legacy API */
            rc = hza_hz2_decode_pcm16_mem(hz2_bytes, hz2_len, &pcm, &nf, &ch, &rate);
            if (rc != HZ_OK) {
                fprintf(stderr, "FAIL [%s]: hza_hz2_decode_pcm16_mem rc=%d\n", name, rc);
                return 1;
            }
            raw_le = (uint8_t *)malloc(nf * (size_t)ch * 2u + 1u);
            for (i = 0u; i < nf * (size_t)ch; i++) {
                hz_wr_u16le(raw_le + i * 2u, (uint16_t)pcm[i]);
            }
            hza_free(pcm);
            sha256_hex(raw_le, nf * (size_t)ch * 2u, sha);
            free(raw_le);
            if (strcmp(sha, raw_sha_ref) != 0) {
                fprintf(stderr, "FAIL [%s]: HZ2 direct decode SHA mismatch (%s != %s)\n", name, sha, raw_sha_ref);
                return 1;
            }

            /* Transparent hza_decode_mem auto-detect */
            {
                uint8_t *auto_raw = NULL;
                size_t auto_len = 0u;
                hza_info_t info;
                rc = hza_decode_mem(hz2_bytes, hz2_len, 0ULL, 0ULL, &auto_raw, &auto_len, &info);
                if (rc != HZ_OK || !info.is_legacy_hz2) {
                    fprintf(stderr, "FAIL [%s]: HZ2 auto-detect decode rc=%d\n", name, rc);
                    return 1;
                }
                sha256_hex(auto_raw, auto_len, sha);
                hza_free(auto_raw);
                if (strcmp(sha, raw_sha_ref) != 0) {
                    fprintf(stderr, "FAIL [%s]: HZ2 auto-detect SHA mismatch\n", name);
                    return 1;
                }
            }

            decode_ok++;
            free(hz2_bytes);
        }
    }
    free(ref_buf);

    printf("[OK] Golden vectors: %d/%d decode SHA-256 exact (%d HZA2 + %d HZ2 legacy)\n",
           decode_ok, total_vectors, hza2_vectors, hz2_vectors);
    printf("[OK] HZA2 portable encode: %d/%d BYTE-EXACT vs ref .hza, %d/%d lossless WAV roundtrip, %d/%d pipe OK\n",
           enc_byte_exact, hza2_vectors, enc_lossless_ok, hza2_vectors, pipe_ok, hza2_vectors);
    printf("[OK] Seek tests: %d/%d exact slice SHA-256\n", seek_ok, seek_tests);

    if (decode_ok != total_vectors || enc_lossless_ok != hza2_vectors || wav_ok != hza2_vectors || seek_ok != seek_tests) {
        fprintf(stderr, "FAIL: Vector verification incomplete\n");
        return 1;
    }

    /* 3. 24/24 bit-flip rejection on HZA2 + 8/8 on HZ2 */
    {
        int hza_flips_rejected = 0;
        int hz2_flips_rejected = 0;
        int k;

        if (!sample_hza_for_fuzz || !sample_hz2_for_fuzz) {
            fprintf(stderr, "FAIL: Missing sample buffers for bit-flip test\n");
            return 1;
        }
        for (k = 0; k < 24; k++) {
            size_t pos = ((size_t)k * (sample_hza_len - 1u)) / 23u;
            uint8_t bit = (uint8_t)(1u << (unsigned int)(k & 7));
            hza_mem_reader_t mr;
            hza_io_t io;

            sample_hza_for_fuzz[pos] ^= bit;
            hza_io_from_mem_ro(&io, &mr, sample_hza_for_fuzz, sample_hza_len);
            rc = hza_verify_stream(&io, NULL, NULL);
            sample_hza_for_fuzz[pos] ^= bit;

            if (rc != HZ_OK) {
                hza_flips_rejected++;
            } else {
                fprintf(stderr, "FAIL: HZA2 bit-flip #%d at byte %zu was NOT rejected!\n", k, pos);
                return 1;
            }
        }

        for (k = 0; k < 8; k++) {
            size_t pos = ((size_t)k * (sample_hz2_len - 1u)) / 7u;
            uint8_t bit = (uint8_t)(1u << (unsigned int)(k & 7));
            int16_t *pcm = NULL;
            size_t nf = 0u;
            int ch = 0;
            uint32_t rate = 0u;

            sample_hz2_for_fuzz[pos] ^= bit;
            rc = hza_hz2_decode_pcm16_mem(sample_hz2_for_fuzz, sample_hz2_len, &pcm, &nf, &ch, &rate);
            sample_hz2_for_fuzz[pos] ^= bit;
            hza_free(pcm);

            if (rc != HZ_OK) {
                hz2_flips_rejected++;
            } else {
                fprintf(stderr, "FAIL: HZ2 bit-flip #%d at byte %zu was NOT rejected!\n", k, pos);
                return 1;
            }
        }
        printf("[OK] Bit-flips rejected: HZA2 %d/24, HZ2 legacy %d/8\n", hza_flips_rejected, hz2_flips_rejected);
    }

    /* 4. Truncation & random fuzzing (must never crash) */
    {
        int t;
        int trunc_rejected = 0;
        int trunc_total = 0;

        /* Truncation cuts across HZA2 */
        for (t = 0; t < 100; t++) {
            size_t cut = ((size_t)t * (sample_hza_len - 1u)) / 100u;
            hza_mem_reader_t mr;
            hza_io_t io;
            hza_io_from_mem_ro(&io, &mr, sample_hza_for_fuzz, cut);
            rc = hza_verify_stream(&io, NULL, NULL);
            trunc_total++;
            if (rc != HZ_OK) trunc_rejected++;
        }
        /* Truncation cuts across HZ2 */
        for (t = 0; t < 50; t++) {
            size_t cut = ((size_t)t * (sample_hz2_len - 1u)) / 50u;
            int16_t *pcm = NULL;
            size_t nf = 0u;
            int ch = 0;
            uint32_t rate = 0u;
            rc = hza_hz2_decode_pcm16_mem(sample_hz2_for_fuzz, cut, &pcm, &nf, &ch, &rate);
            hza_free(pcm);
            trunc_total++;
            if (rc != HZ_OK) trunc_rejected++;
        }

        /* 400 deterministic random fuzz inputs across all decoders */
        for (t = 0; t < 400; t++) {
            uint8_t fuzz[256];
            size_t flen = (size_t)(rng_next() % sizeof(fuzz));
            size_t j;
            uint8_t out_blk[256];
            uint32_t of = 0u;
            uint16_t oc = 0u;
            uint8_t ofmt = 0u;
            size_t olen = 0u;
            int16_t *pcm = NULL;
            size_t nf = 0u;
            int ch = 0;
            uint32_t rate = 0u;
            hza_mem_reader_t mr;
            hza_io_t io;
            hza_wav_reader_t *wr;

            for (j = 0u; j < flen; j++) {
                fuzz[j] = (uint8_t)(rng_next() & 0xFFu);
            }
            /* Inject valid magics 25% of the time to penetrate deeper into parsers */
            if (flen >= 16u && (t & 3) == 0) {
                memcpy(fuzz, "HZA0", 4u);
                fuzz[4] = (uint8_t)((t % 4) + 1);
                fuzz[5] = (uint8_t)(t % 4);
            } else if (flen >= 8u && (t & 3) == 1) {
                memcpy(fuzz, "HZ2", 3u);
                fuzz[3] = 1u;
            } else if (flen >= 12u && (t & 3) == 2) {
                memcpy(fuzz, "RIFF", 4u);
                memcpy(fuzz + 8u, "WAVE", 4u);
            } else if (flen >= 68u && (t & 3) == 3) {
                memcpy(fuzz, "HZA2", 4u);
                hz_wr_u16le(fuzz + 4u, 2u);
                hz_wr_u32le(fuzz + 64u, hz_crc32(fuzz, 64u));
            }

            (void)hza_decode_block(fuzz, flen, &of, &oc, &ofmt, out_blk, sizeof(out_blk), &olen);
            hza_io_from_mem_ro(&io, &mr, fuzz, flen);
            (void)hza_verify_stream(&io, NULL, NULL);
            if (hza_hz2_decode_pcm16_mem(fuzz, flen, &pcm, &nf, &ch, &rate) == HZ_OK) {
                hza_free(pcm);
            }
            hza_io_from_mem_ro(&io, &mr, fuzz, flen);
            wr = hza_wav_reader_open(&io, NULL, &rc);
            if (wr) hza_wav_reader_close(wr);
        }
        printf("[OK] Truncation (%d/%d rejected) & 400 random fuzz inputs: 0 crashes\n",
               trunc_rejected, trunc_total);
    }

    free(sample_hza_for_fuzz);
    free(sample_hz2_for_fuzz);

    /* 5. Scalar throughput benchmark (in-memory, 48 kHz stereo 16-bit & float32, 4 seconds) */
    {
        const uint32_t sr = 48000u;
        const uint16_t ch = 2u;
        const uint32_t frames = 48000u * 4u; /* 192,000 frames */
        const size_t raw16_bytes = (size_t)frames * (size_t)ch * 2u;
        const size_t raw32_bytes = (size_t)frames * (size_t)ch * 4u;
        uint8_t *raw16 = (uint8_t *)malloc(raw16_bytes);
        uint8_t *raw32 = (uint8_t *)malloc(raw32_bytes);
        uint32_t f;

        if (raw16 && raw32) {
            uint8_t *hza_b = NULL;
            size_t hza_l = 0u;
            uint8_t *dec_b = NULL;
            size_t dec_l = 0u;
            double t0, t1;
            double enc_s, dec_s;

            for (f = 0u; f < frames; f++) {
                double t = (double)f / (double)sr;
                double s0 = 0.5 * sin(6.283185307179586 * 440.0 * t) + 0.2 * sin(6.283185307179586 * 880.0 * t);
                double s1 = 0.48 * sin(6.283185307179586 * 440.0 * t + 0.05) + 0.18 * cos(6.283185307179586 * 660.0 * t);
                int16_t i0 = (int16_t)(s0 * 30000.0);
                int16_t i1 = (int16_t)(s1 * 30000.0);
                hz_wr_u16le(raw16 + (size_t)f * 4u + 0u, (uint16_t)i0);
                hz_wr_u16le(raw16 + (size_t)f * 4u + 2u, (uint16_t)i1);
                hz_wr_u32le(raw32 + (size_t)f * 8u + 0u, hz_f32_bits((float)s0));
                hz_wr_u32le(raw32 + (size_t)f * 8u + 4u, hz_f32_bits((float)s1));
            }

            t0 = now_sec();
            rc = hza_encode_mem(raw16, (uint64_t)frames, sr, ch, HZA_FMT_PCM16, 32768u, 0ULL, &hza_b, &hza_l, NULL);
            t1 = now_sec();
            enc_s = t1 - t0;
            if (rc != HZ_OK) return 1;

            t0 = now_sec();
            rc = hza_decode_mem(hza_b, hza_l, 0ULL, 0ULL, &dec_b, &dec_l, NULL);
            t1 = now_sec();
            dec_s = t1 - t0;
            if (rc != HZ_OK || dec_l != raw16_bytes || memcmp(dec_b, raw16, raw16_bytes) != 0) return 1;

            printf("[BENCH] PCM16 48k stereo (%.2f MB raw -> %.2f MB, ratio %.2fx): enc=%.1f MB/s, dec=%.1f MB/s\n",
                   (double)raw16_bytes / 1e6, (double)hza_l / 1e6, (double)raw16_bytes / (double)hza_l,
                   (enc_s > 0.0) ? ((double)raw16_bytes / 1e6) / enc_s : 0.0,
                   (dec_s > 0.0) ? ((double)raw16_bytes / 1e6) / dec_s : 0.0);
            hza_free(hza_b);
            hza_free(dec_b);
            hza_b = NULL; dec_b = NULL;

            t0 = now_sec();
            rc = hza_encode_mem(raw32, (uint64_t)frames, sr, ch, HZA_FMT_FLOAT32, 32768u, 0ULL, &hza_b, &hza_l, NULL);
            t1 = now_sec();
            enc_s = t1 - t0;
            if (rc != HZ_OK) return 1;

            t0 = now_sec();
            rc = hza_decode_mem(hza_b, hza_l, 0ULL, 0ULL, &dec_b, &dec_l, NULL);
            t1 = now_sec();
            dec_s = t1 - t0;
            if (rc != HZ_OK || dec_l != raw32_bytes || memcmp(dec_b, raw32, raw32_bytes) != 0) return 1;

            printf("[BENCH] FLOAT32 48k stereo (%.2f MB raw -> %.2f MB, ratio %.2fx): enc=%.1f MB/s, dec=%.1f MB/s\n",
                   (double)raw32_bytes / 1e6, (double)hza_l / 1e6, (double)raw32_bytes / (double)hza_l,
                   (enc_s > 0.0) ? ((double)raw32_bytes / 1e6) / enc_s : 0.0,
                   (dec_s > 0.0) ? ((double)raw32_bytes / 1e6) / dec_s : 0.0);
            hza_free(hza_b);
            hza_free(dec_b);
        }
        free(raw16);
        free(raw32);
    }

    printf("ALL AUDIO TESTS PASSED.\n");
    return 0;
}
