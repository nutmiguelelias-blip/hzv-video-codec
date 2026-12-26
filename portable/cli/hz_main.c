/*
 * hz_main.c - Portable C99 CLI for libhz (HZ Audio + HZ Video)
 *
 * Subcommands:
 *   hz version
 *   hz selftest
 *   hz audio encode <in.wav|-> <out.hza|-> [--block-frames N] [--tags <json>]
 *   hz audio decode <in.hza|in.hz2|-> <out.wav|-> [--raw] [--ss S] [--duration D]
 *   hz audio verify <in.hza|in.hz2|->
 *   hz audio info   <in.hza|in.hz2|->
 *   hz video encode <in.y4m|-> <out.hzv|-> [--mode l20|v20|l11|v12|vhalf] [--quality Q]
 *                   [--gop N] [--sub-gop N] [--vfr] [--threads N]
 *   hz video decode <in.hzv|-> <out.y4m|-> [--ss S] [--duration D] [--sha256-only]
 *   hz video verify <in.hzv>
 *   hz video info   <in.hzv>
 *   hz video extract-audio <in.hzv> <out.wav> [--track N]
 *
 * Compile with -DHZ_HAVE_HZA when linking hza_*.c (portable/include/hza.h).
 * Compile with -DHZ_HAVE_HZV when linking hzv_*.c (portable/include/hzv.h).
 *
 * License: Apache-2.0
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hz_portable.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HZ_HAVE_HZA
#include "hza.h"
#endif

#ifdef HZ_HAVE_HZV
#include "hzv.h"
#endif

#if defined(HZ_HAVE_HZA) || defined(HZ_HAVE_HZV)
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

static void hz_set_binary_stdio(void)
{
#if defined(_WIN32)
    (void)_setmode(_fileno(stdin), _O_BINARY);
    (void)_setmode(_fileno(stdout), _O_BINARY);
#endif
}

static int parse_u32(const char *s, uint32_t *out)
{
    char *end = NULL;
    unsigned long v;
    if (!s || s[0] == '\0' || s[0] == '-') {
        return -1;
    }
    v = strtoul(s, &end, 10);
    if (!end || *end != '\0' || v > 0xFFFFFFFFul) {
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int parse_double(const char *s, double *out)
{
    char *end = NULL;
    double v;
    if (!s || s[0] == '\0') {
        return -1;
    }
    v = strtod(s, &end);
    if (!end || *end != '\0') {
        return -1;
    }
    *out = v;
    return 0;
}
#endif

static void print_usage(FILE *out)
{
    fprintf(out,
        "hz %s - Portable C99 CLI for libhz (HZA2 / HZV)\n"
        "\n"
        "Usage:\n"
        "  hz version\n"
        "  hz selftest\n"
        "  hz audio encode <input.wav|-> <output.hza|-> [--block-frames N] [--tags JSON]\n"
        "  hz audio decode <input.hza|input.hz2|-> <output.wav|-> [--raw] [--ss S] [--duration D]\n"
        "  hz audio verify <input.hza|input.hz2|->\n"
        "  hz audio info   <input.hza|input.hz2|->\n"
        "  hz video encode <input.y4m|-> <output.hzv|-> [--mode l20|v20|l11|v12|vhalf] [--quality Q] [--gop N] [--sub-gop N] [--vfr] [--threads N]\n"
        "      vhalf: experimental 8-bit 4:2:0 only, requires the HZVH decoder.\n"
        "  hz video decode <input.hzv|-> <output.y4m|-> [--ss S] [--duration D] [--sha256-only]\n"
        "  hz video verify <input.hzv>\n"
        "  hz video info   <input.hzv>\n"
        "  hz video extract-audio <input.hzv> <output.wav> [--track N]\n"
        "\n"
        "Build features:\n"
        "  audio (HZA2/HZ2): %s\n"
        "  video (HZV):      %s\n"
        "  threads:          %s\n",
        HZ_VERSION_STR,
#ifdef HZ_HAVE_HZA
        "enabled",
#else
        "stub",
#endif
#ifdef HZ_HAVE_HZV
        "enabled",
#else
        "stub",
#endif
#ifdef HZ_NO_THREADS
        "disabled (single-thread)"
#else
        "optional (default single-thread portable)"
#endif
    );
}

static int cmd_version(void)
{
    const char *endian = "unknown";
    const char *arch = "unknown";
    {
        uint8_t b[4] = { 1u, 2u, 3u, 4u };
        if (hz_rd_u32le(b) == 0x04030201u) {
            endian = "le-safe";
        }
    }
#if defined(__x86_64__) || defined(_M_X64)
    arch = "x86_64";
#elif defined(__i386__) || defined(_M_IX86)
    arch = "x86";
#elif defined(__aarch64__) || defined(_M_ARM64)
    arch = "aarch64";
#elif defined(__arm__) || defined(_M_ARM)
    arch = "arm";
#elif defined(__riscv)
    arch = "riscv";
#elif defined(__powerpc64__) || defined(__ppc64__)
    arch = "powerpc64";
#elif defined(__s390x__)
    arch = "s390x";
#elif defined(__wasm32__)
    arch = "wasm32";
#elif defined(__wasm64__)
    arch = "wasm64";
#endif
    printf("libhz %s (arch=%s, ptr=%u-bit, codec_io=%s, hza=%d, hzv=%d)\n",
           HZ_VERSION_STR,
           arch,
           (unsigned int)(sizeof(void *) * 8u),
           endian,
#ifdef HZ_HAVE_HZA
           1,
#else
           0,
#endif
#ifdef HZ_HAVE_HZV
           1
#else
           0
#endif
    );
    return 0;
}

static int cmd_selftest(void)
{
    int rc = hz_portable_selftest();
    if (rc != HZ_OK) {
        fprintf(stderr, "hz selftest: base FAIL (%d)\n", rc);
        return 1;
    }
    printf("hz selftest: base OK (crc32, endian, asr, fp16-65536, rint, bitstream)\n");
#ifdef HZ_HAVE_HZA
    rc = hza_selftest();
    if (rc != HZ_OK) {
        fprintf(stderr, "hz selftest: audio FAIL (%d: %s)\n", rc, hz_strerror(rc));
        return 1;
    }
    printf("hz selftest: audio OK\n");
#endif
#ifdef HZ_HAVE_HZV
    printf("hz selftest: video linked\n");
#endif
    return 0;
}

static int cmd_audio(int argc, char **argv)
{
    const char *sub;
    if (argc < 1) {
        fprintf(stderr, "error: missing audio subcommand (encode|decode|verify|info)\n");
        return 2;
    }
    sub = argv[0];
#ifdef HZ_HAVE_HZA
    hz_set_binary_stdio();

    if (strcmp(sub, "encode") == 0) {
        const char *in_path;
        const char *out_path;
        const char *tags_json = NULL;
        uint32_t block_frames = 0u;
        FILE *fp_in = NULL;
        FILE *fp_out = NULL;
        hza_io_t io_in;
        hza_io_t io_out;
        hza_encode_stats_t stats;
        int in_is_stdin;
        int out_is_stdout;
        int rc;
        int i;

        if (argc < 3) {
            fprintf(stderr, "usage: hz audio encode <input.wav|-> <output.hza|-> [--block-frames N] [--tags JSON]\n");
            return 2;
        }
        in_path = argv[1];
        out_path = argv[2];
        for (i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--block-frames") == 0 && i + 1 < argc) {
                if (parse_u32(argv[++i], &block_frames) != 0) {
                    fprintf(stderr, "error: invalid --block-frames value\n");
                    return 2;
                }
            } else if (strcmp(argv[i], "--tags") == 0 && i + 1 < argc) {
                tags_json = argv[++i];
            } else {
                fprintf(stderr, "error: unknown audio encode option '%s'\n", argv[i]);
                return 2;
            }
        }

        in_is_stdin = (strcmp(in_path, "-") == 0);
        out_is_stdout = (strcmp(out_path, "-") == 0);
        fp_in = in_is_stdin ? stdin : fopen(in_path, "rb");
        if (!fp_in) {
            fprintf(stderr, "error: cannot open input '%s'\n", in_path);
            return 1;
        }
        fp_out = out_is_stdout ? stdout : fopen(out_path, "wb");
        if (!fp_out) {
            fprintf(stderr, "error: cannot open output '%s'\n", out_path);
            if (!in_is_stdin) fclose(fp_in);
            return 1;
        }

        hza_io_from_file(&io_in, fp_in, in_is_stdin ? 0 : 1);
        hza_io_from_file(&io_out, fp_out, out_is_stdout ? 0 : 1);
        memset(&stats, 0, sizeof(stats));
        rc = hza_encode_wav_to_hza(&io_in, &io_out, block_frames, tags_json, &stats);
        if (!in_is_stdin) fclose(fp_in);
        if (!out_is_stdout) {
            if (fclose(fp_out) != 0 && rc == HZ_OK) rc = HZ_ERR_IO;
        } else {
            fflush(fp_out);
        }
        if (rc != HZ_OK) {
            fprintf(stderr, "error: audio encode failed (%d: %s)\n", rc, hz_strerror(rc));
            return 1;
        }
        if (!out_is_stdout) {
            printf("ok frames=%" PRIu64 " blocks=%" PRIu64 " raw_bytes=%" PRIu64 " compressed_bytes=%" PRIu64 "\n",
                   stats.total_frames, stats.blocks, stats.raw_bytes, stats.compressed_bytes);
        }
        return 0;
    }

    if (strcmp(sub, "decode") == 0) {
        const char *in_path;
        const char *out_path;
        int as_raw = 0;
        double ss_sec = 0.0;
        double dur_sec = -1.0;
        FILE *fp_in = NULL;
        FILE *fp_out = NULL;
        hza_io_t io_in;
        hza_io_t io_out;
        hza_info_t info;
        hza_decode_stats_t stats;
        int in_is_stdin;
        int out_is_stdout;
        int rc;
        int i;

        if (argc < 3) {
            fprintf(stderr, "usage: hz audio decode <input.hza|input.hz2|-> <output.wav|-> [--raw] [--ss S] [--duration D]\n");
            return 2;
        }
        in_path = argv[1];
        out_path = argv[2];
        for (i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--raw") == 0) {
                as_raw = 1;
            } else if (strcmp(argv[i], "--ss") == 0 && i + 1 < argc) {
                if (parse_double(argv[++i], &ss_sec) != 0 || ss_sec < 0.0) {
                    fprintf(stderr, "error: invalid --ss value\n");
                    return 2;
                }
            } else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
                if (parse_double(argv[++i], &dur_sec) != 0 || dur_sec < 0.0) {
                    fprintf(stderr, "error: invalid --duration value\n");
                    return 2;
                }
            } else {
                fprintf(stderr, "error: unknown audio decode option '%s'\n", argv[i]);
                return 2;
            }
        }

        in_is_stdin = (strcmp(in_path, "-") == 0);
        out_is_stdout = (strcmp(out_path, "-") == 0);
        fp_in = in_is_stdin ? stdin : fopen(in_path, "rb");
        if (!fp_in) {
            fprintf(stderr, "error: cannot open input '%s'\n", in_path);
            return 1;
        }
        fp_out = out_is_stdout ? stdout : fopen(out_path, "wb");
        if (!fp_out) {
            fprintf(stderr, "error: cannot open output '%s'\n", out_path);
            if (!in_is_stdin) fclose(fp_in);
            return 1;
        }

        hza_io_from_file(&io_in, fp_in, in_is_stdin ? 0 : 1);
        hza_io_from_file(&io_out, fp_out, out_is_stdout ? 0 : 1);
        memset(&info, 0, sizeof(info));
        memset(&stats, 0, sizeof(stats));
        if (as_raw) {
            rc = hza_decode_hza_to_raw(&io_in, &io_out, ss_sec, dur_sec, &info, &stats);
        } else {
            rc = hza_decode_hza_to_wav(&io_in, &io_out, ss_sec, dur_sec, &info, &stats);
        }
        if (!in_is_stdin) fclose(fp_in);
        if (!out_is_stdout) {
            if (fclose(fp_out) != 0 && rc == HZ_OK) rc = HZ_ERR_IO;
        } else {
            fflush(fp_out);
        }
        if (rc != HZ_OK) {
            fprintf(stderr, "error: audio decode failed (%d: %s)\n", rc, hz_strerror(rc));
            return 1;
        }
        if (!out_is_stdout) {
            printf("ok fmt=%s rate=%u ch=%u frames=%" PRIu64 " bytes=%" PRIu64 " skipped=%" PRIu64 "\n",
                   hza_fmt_name(info.sample_fmt), info.sample_rate, (unsigned int)info.channels,
                   stats.decoded_frames, stats.decoded_bytes, stats.blocks_skipped);
        }
        return 0;
    }

    if (strcmp(sub, "verify") == 0) {
        const char *in_path;
        int in_is_stdin;
        FILE *fp_in;
        hza_io_t io_in;
        hza_info_t info;
        hza_decode_stats_t stats;
        int rc;

        if (argc < 2) {
            fprintf(stderr, "usage: hz audio verify <input.hza|input.hz2|->\n");
            return 2;
        }
        in_path = argv[1];
        in_is_stdin = (strcmp(in_path, "-") == 0);
        fp_in = in_is_stdin ? stdin : fopen(in_path, "rb");
        if (!fp_in) {
            fprintf(stderr, "error: cannot open input '%s'\n", in_path);
            return 1;
        }
        hza_io_from_file(&io_in, fp_in, in_is_stdin ? 0 : 1);
        memset(&info, 0, sizeof(info));
        memset(&stats, 0, sizeof(stats));
        rc = hza_verify_stream(&io_in, &info, &stats);
        if (!in_is_stdin) fclose(fp_in);
        if (rc != HZ_OK) {
            fprintf(stderr, "verify FAIL (%d: %s)\n", rc, hz_strerror(rc));
            return 1;
        }
        printf("verify OK container=%s fmt=%s rate=%u ch=%u frames=%" PRIu64 " blocks=%" PRIu64 " bytes=%" PRIu64 "\n",
               info.is_legacy_hz2 ? "hz2" : "hza2",
               hza_fmt_name(info.sample_fmt),
               info.sample_rate,
               (unsigned int)info.channels,
               stats.decoded_frames,
               stats.blocks_decoded,
               stats.decoded_bytes);
        return 0;
    }

    if (strcmp(sub, "info") == 0) {
        const char *in_path;
        int in_is_stdin;
        FILE *fp_in;
        hza_io_t io_in;
        hza_info_t info;
        hza_reader_t *r;
        const hza_seek_entry_t *entries = NULL;
        size_t n_entries = 0u;
        int err = HZ_OK;

        if (argc < 2) {
            fprintf(stderr, "usage: hz audio info <input.hza|input.hz2|->\n");
            return 2;
        }
        in_path = argv[1];
        in_is_stdin = (strcmp(in_path, "-") == 0);
        fp_in = in_is_stdin ? stdin : fopen(in_path, "rb");
        if (!fp_in) {
            fprintf(stderr, "error: cannot open input '%s'\n", in_path);
            return 1;
        }
        hza_io_from_file(&io_in, fp_in, in_is_stdin ? 0 : 1);
        memset(&info, 0, sizeof(info));
        r = hza_reader_open(&io_in, &info, &err);
        if (!r) {
            if (!in_is_stdin) fclose(fp_in);
            fprintf(stderr, "error: audio info failed (%d: %s)\n", err, hz_strerror(err));
            return 1;
        }
        (void)hza_reader_get_seek_table(r, &entries, &n_entries);
        printf("container=%s version=%u fmt=%s sample_rate=%u channels=%u channel_mask=0x%" PRIx64
               " total_frames=%" PRIu64 " block_frames=%u seek_entries=%lu flags=0x%x\n",
               info.is_legacy_hz2 ? "hz2" : "hza2",
               (unsigned int)info.version,
               hza_fmt_name(info.sample_fmt),
               info.sample_rate,
               (unsigned int)info.channels,
               info.channel_mask,
               info.total_frames,
               info.block_frames,
               (unsigned long)n_entries,
               (unsigned int)info.flags);
        hza_reader_close(r);
        if (!in_is_stdin) fclose(fp_in);
        return 0;
    }

    fprintf(stderr, "error: unknown audio subcommand '%s'\n", sub);
    return 2;
#else
    (void)argc;
    (void)argv;
    fprintf(stderr, "error: audio subcommand '%s' not built in (compile with -DHZ_HAVE_HZA)\n", sub);
    return 3;
#endif
}

static int cmd_video(int argc, char **argv)
{
    const char *sub;
    if (argc < 1) {
        fprintf(stderr, "error: missing video subcommand (encode|decode|verify|info|extract-audio)\n");
        return 2;
    }
    sub = argv[0];
#ifdef HZ_HAVE_HZV
    hz_set_binary_stdio();

    if (strcmp(sub, "info") == 0) {
        hzv_info_t info;
        int rc;
        if (argc < 2) {
            fprintf(stderr, "usage: hz video info <input.hzv>\n");
            return 2;
        }
        memset(&info, 0, sizeof(info));
        rc = hzv_file_info(argv[1], &info);
        if (rc != HZ_OK) {
            fprintf(stderr, "error: video info failed (%d: %s)\n", rc, hz_strerror(rc));
            return 1;
        }
        printf("version=%u mode=%s(%u) pix_fmt=%s(%u) width=%u height=%u bit_depth=%u"
               " fps=%u/%u total_frames=%u gop_size=%u quality=%u vfr=%d has_index=%d"
               " gops_indexed=%u aux_indexed=%u sample_rate=%u channels=%u flags=0x%x\n",
               (unsigned int)info.version,
               hzv_mode_name(info.mode), (unsigned int)info.mode,
               hzv_pix_fmt_name(info.pix_fmt_id), (unsigned int)info.pix_fmt_id,
               info.width, info.height, info.bit_depth,
               info.fps_num, info.fps_den,
               info.total_frames, info.gop_size, info.vida_quality,
               info.is_vfr, info.has_index,
               info.n_gops_indexed, info.n_aux_indexed,
               (unsigned int)info.sample_rate, (unsigned int)info.channels,
               (unsigned int)info.flags);
        return 0;
    }

    if (strcmp(sub, "verify") == 0) {
        uint8_t digest[32];
        char hex[65];
        uint64_t frames = 0u;
        int rc;
        if (argc < 2) {
            fprintf(stderr, "usage: hz video verify <input.hzv>\n");
            return 2;
        }
        rc = hzv_verify_file(argv[1], digest, &frames);
        if (rc != HZ_OK) {
            fprintf(stderr, "verify FAIL (%d: %s)\n", rc, hz_strerror(rc));
            return 1;
        }
        hzv_sha256_hex(digest, hex);
        printf("verify OK frames=%" PRIu64 " yuv_sha256=%s\n", frames, hex);
        return 0;
    }

    if (strcmp(sub, "decode") == 0) {
        const char *in_path;
        const char *out_path;
        double ss_sec = 0.0;
        double dur_sec = 0.0;
        int has_ss = 0;
        int has_dur = 0;
        int sha_only = 0;
        uint8_t digest[32];
        char hex[65];
        uint64_t frames = 0u;
        int rc;
        int i;

        if (argc < 3) {
            fprintf(stderr, "usage: hz video decode <input.hzv|-> <output.y4m|-> [--ss S] [--duration D] [--sha256-only]\n");
            return 2;
        }
        in_path = argv[1];
        out_path = argv[2];
        for (i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--ss") == 0 && i + 1 < argc) {
                if (parse_double(argv[++i], &ss_sec) != 0 || ss_sec < 0.0) {
                    fprintf(stderr, "error: invalid --ss value\n");
                    return 2;
                }
                has_ss = 1;
            } else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
                if (parse_double(argv[++i], &dur_sec) != 0 || dur_sec < 0.0) {
                    fprintf(stderr, "error: invalid --duration value\n");
                    return 2;
                }
                has_dur = 1;
            } else if (strcmp(argv[i], "--sha256-only") == 0) {
                sha_only = 1;
            } else {
                fprintf(stderr, "error: unknown video decode option '%s'\n", argv[i]);
                return 2;
            }
        }
        if (sha_only) {
            out_path = NULL;
        }
        rc = hzv_decode_to_y4m(in_path, out_path, ss_sec, dur_sec, has_ss, has_dur, digest, &frames);
        if (rc != HZ_OK) {
            fprintf(stderr, "error: video decode failed (%d: %s)\n", rc, hz_strerror(rc));
            return 1;
        }
        hzv_sha256_hex(digest, hex);
        if (!out_path || strcmp(out_path, "-") != 0) {
            printf("ok frames=%" PRIu64 " yuv_sha256=%s\n", frames, hex);
        }
        return 0;
    }

    if (strcmp(sub, "encode") == 0) {
        const char *in_path;
        const char *out_path;
        hzv_enc_params_t params;
        uint64_t frames = 0u;
        int rc;
        int i;

        if (argc < 3) {
            fprintf(stderr, "usage: hz video encode <input.y4m|-> <output.hzv|-> [--mode l20|v20|l11|v12|vhalf] [--quality Q] [--gop N] [--sub-gop N] [--vfr] [--threads N]\n");
            return 2;
        }
        in_path = argv[1];
        out_path = argv[2];
        hzv_enc_params_default(&params);
        for (i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
                const char *m = argv[++i];
                if (strcmp(m, "l20") == 0) params.mode = HZV_MODE_L20;
                else if (strcmp(m, "v20") == 0) params.mode = HZV_MODE_V20;
                else if (strcmp(m, "vhalf") == 0) params.mode = HZV_MODE_VHALF;
                else if (strcmp(m, "l11") == 0) params.mode = HZV_MODE_L11;
                else if (strcmp(m, "v12") == 0) params.mode = HZV_MODE_V12;
                else {
                    fprintf(stderr, "error: unknown mode '%s' (expected l20|v20|l11|v12|vhalf)\n", m);
                    return 2;
                }
            } else if (strcmp(argv[i], "--quality") == 0 && i + 1 < argc) {
                if (parse_u32(argv[++i], &params.vida_quality) != 0) {
                    fprintf(stderr, "error: invalid --quality value\n");
                    return 2;
                }
            } else if (strcmp(argv[i], "--gop") == 0 && i + 1 < argc) {
                if (parse_u32(argv[++i], &params.gop_size) != 0) {
                    fprintf(stderr, "error: invalid --gop value\n");
                    return 2;
                }
            } else if (strcmp(argv[i], "--sub-gop") == 0 && i + 1 < argc) {
                if (parse_u32(argv[++i], &params.sub_gop) != 0) {
                    fprintf(stderr, "error: invalid --sub-gop value\n");
                    return 2;
                }
            } else if (strcmp(argv[i], "--vfr") == 0) {
                params.is_vfr = 1;
            } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
                uint32_t nt = 1u;
                if (parse_u32(argv[++i], &nt) != 0) {
                    fprintf(stderr, "error: invalid --threads value\n");
                    return 2;
                }
                params.n_threads = (int)nt;
            } else {
                fprintf(stderr, "error: unknown video encode option '%s'\n", argv[i]);
                return 2;
            }
        }
        rc = hzv_encode_from_y4m(in_path, out_path, &params, &frames);
        if (rc != HZ_OK) {
            fprintf(stderr, "error: video encode failed (%d: %s)\n", rc, hz_strerror(rc));
            return 1;
        }
        if (strcmp(out_path, "-") != 0) {
            printf("ok frames=%" PRIu64 " mode=%s\n", frames, hzv_mode_name(params.mode));
        }
        return 0;
    }

    if (strcmp(sub, "extract-audio") == 0) {
        uint32_t track = 0u;
        int rc;
        int i;
        if (argc < 3) {
            fprintf(stderr, "usage: hz video extract-audio <input.hzv> <output.wav> [--track N]\n");
            return 2;
        }
        for (i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--track") == 0 && i + 1 < argc) {
                if (parse_u32(argv[++i], &track) != 0) {
                    fprintf(stderr, "error: invalid --track value\n");
                    return 2;
                }
            } else {
                fprintf(stderr, "error: unknown extract-audio option '%s'\n", argv[i]);
                return 2;
            }
        }
        rc = hzv_extract_audio_to_wav(argv[1], track, argv[2]);
        if (rc != HZ_OK) {
            fprintf(stderr, "error: extract-audio failed (%d: %s)\n", rc, hz_strerror(rc));
            return 1;
        }
        printf("ok track=%u out=%s\n", track, argv[2]);
        return 0;
    }

    fprintf(stderr, "error: unknown video subcommand '%s'\n", sub);
    return 2;
#else
    (void)argc;
    (void)argv;
    fprintf(stderr, "error: video subcommand '%s' not built in (compile with -DHZ_HAVE_HZV)\n", sub);
    return 3;
#endif
}

int main(int argc, char **argv)
{
    const char *cmd;
    if (argc < 2) {
        print_usage(stderr);
        return 2;
    }
    cmd = argv[1];
    if (strcmp(cmd, "version") == 0 || strcmp(cmd, "--version") == 0 || strcmp(cmd, "-V") == 0) {
        return cmd_version();
    }
    if (strcmp(cmd, "help") == 0 || strcmp(cmd, "--help") == 0 || strcmp(cmd, "-h") == 0) {
        print_usage(stdout);
        return 0;
    }
    if (strcmp(cmd, "selftest") == 0) {
        return cmd_selftest();
    }
    if (strcmp(cmd, "audio") == 0) {
        return cmd_audio(argc - 2, argv + 2);
    }
    if (strcmp(cmd, "video") == 0) {
        return cmd_video(argc - 2, argv + 2);
    }
    fprintf(stderr, "error: unknown command '%s'\n", cmd);
    print_usage(stderr);
    return 2;
}
