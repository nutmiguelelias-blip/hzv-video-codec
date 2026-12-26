/*
 * hzv_y4m.c - Portable C99 YUV4MPEG2 (.y4m) Reader & Writer
 *
 * Supports C420 (420/420jpeg/420mpeg2/420paldv), C422, C444, C420p10,
 * arbitrary even or odd WxH dimensions, and stdin/stdout ("-").
 *
 * License: Apache-2.0
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hzv_internal.h"

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  include <fcntl.h>
#  include <io.h>
#endif

static void set_binary_stream(FILE *fp)
{
#ifdef _WIN32
    if (fp) {
        int fd = _fileno(fp);
        if (fd >= 0) {
            (void)_setmode(fd, _O_BINARY);
        }
    }
#else
    (void)fp;
#endif
}

static int read_line_capped(FILE *fp, char *buf, size_t cap, size_t *out_len)
{
    size_t n = 0u;
    int ch;
    if (!fp || !buf || cap < 2u) {
        return HZ_ERR_PARAM;
    }
    for (;;) {
        ch = fgetc(fp);
        if (ch == EOF) {
            if (n == 0u) {
                return 0; /* clean EOF */
            }
            buf[n] = '\0';
            if (out_len) *out_len = n;
            return 1;
        }
        if (ch == '\n') {
            buf[n] = '\0';
            if (out_len) *out_len = n;
            return 1;
        }
        if (ch == '\r') {
            continue;
        }
        if (n + 1u >= cap) {
            return HZ_ERR_FORMAT;
        }
        buf[n++] = (char)ch;
    }
}

static int parse_u32_str(const char *s, const char **end_out, uint32_t *val_out)
{
    uint64_t acc = 0u;
    int any = 0;
    while (*s >= '0' && *s <= '9') {
        acc = acc * 10u + (uint64_t)(*s - '0');
        if (acc > 0xFFFFFFFFu) {
            return HZ_ERR_FORMAT;
        }
        s++;
        any = 1;
    }
    if (!any) {
        return HZ_ERR_FORMAT;
    }
    *val_out = (uint32_t)acc;
    if (end_out) *end_out = s;
    return HZ_OK;
}

struct hzv_y4m_reader {
    FILE          *fp;
    int            close_on_free;
    hzv_y4m_info_t info;
};

int hzv_y4m_reader_open_fp(FILE *fp, int close_on_free, hzv_y4m_info_t *out_info, hzv_y4m_reader_t **out_r)
{
    char line[1024];
    size_t len = 0u;
    int rc;
    uint32_t w = 0u, h = 0u, fps_num = 30u, fps_den = 1u;
    uint8_t pix_fmt_id = HZV_PIX_YUV420P;
    const char *p;
    hzv_geom_t geom;
    hzv_y4m_reader_t *r;

    if (!fp || !out_r) {
        return HZ_ERR_PARAM;
    }
    *out_r = NULL;
    set_binary_stream(fp);

    rc = read_line_capped(fp, line, sizeof(line), &len);
    if (rc <= 0) {
        return (rc == 0) ? HZ_ERR_TRUNC : rc;
    }
    if (len < 9u || memcmp(line, "YUV4MPEG2", 9u) != 0) {
        return HZ_ERR_FORMAT;
    }

    p = line + 9u;
    while (*p != '\0') {
        const char *tok_start;
        size_t tok_len;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0') break;
        tok_start = p;
        while (*p != '\0' && *p != ' ' && *p != '\t') p++;
        tok_len = (size_t)(p - tok_start);
        if (tok_len < 2u) continue;

        if (tok_start[0] == 'W') {
            const char *endp = NULL;
            if (parse_u32_str(tok_start + 1, &endp, &w) != HZ_OK || endp != p) {
                return HZ_ERR_FORMAT;
            }
        } else if (tok_start[0] == 'H') {
            const char *endp = NULL;
            if (parse_u32_str(tok_start + 1, &endp, &h) != HZ_OK || endp != p) {
                return HZ_ERR_FORMAT;
            }
        } else if (tok_start[0] == 'F') {
            const char *end1 = NULL, *end2 = NULL;
            uint32_t fn = 0u, fd = 0u;
            if (parse_u32_str(tok_start + 1, &end1, &fn) == HZ_OK &&
                end1 < p && *end1 == ':' &&
                parse_u32_str(end1 + 1, &end2, &fd) == HZ_OK &&
                end2 == p && fn > 0u && fd > 0u) {
                fps_num = fn;
                fps_den = fd;
            }
        } else if (tok_start[0] == 'C') {
            const char *cs = tok_start + 1;
            size_t clen = tok_len - 1u;
            if ((clen == 3u && memcmp(cs, "420", 3u) == 0) ||
                (clen == 7u && memcmp(cs, "420jpeg", 7u) == 0) ||
                (clen == 8u && memcmp(cs, "420mpeg2", 8u) == 0) ||
                (clen == 8u && memcmp(cs, "420paldv", 8u) == 0)) {
                pix_fmt_id = HZV_PIX_YUV420P;
            } else if ((clen == 3u && memcmp(cs, "422", 3u) == 0) ||
                       (clen == 7u && memcmp(cs, "422jpeg", 7u) == 0)) {
                pix_fmt_id = HZV_PIX_YUV422P;
            } else if ((clen == 3u && memcmp(cs, "444", 3u) == 0) ||
                       (clen == 7u && memcmp(cs, "444jpeg", 7u) == 0)) {
                pix_fmt_id = HZV_PIX_YUV444P;
            } else if (clen == 6u && memcmp(cs, "420p10", 6u) == 0) {
                pix_fmt_id = HZV_PIX_YUV420P10LE;
            } else {
                return HZ_ERR_UNSUPPORTED;
            }
        }
    }

    if (w == 0u || h == 0u) {
        return HZ_ERR_FORMAT;
    }
    rc = hzv_plane_geometry(w, h, pix_fmt_id, &geom);
    if (rc != HZ_OK) {
        return rc;
    }

    r = (hzv_y4m_reader_t *)calloc(1u, sizeof(hzv_y4m_reader_t));
    if (!r) {
        return HZ_ERR_NOMEM;
    }
    r->fp = fp;
    r->close_on_free = close_on_free;
    r->info.width = w;
    r->info.height = h;
    r->info.fps_num = fps_num;
    r->info.fps_den = fps_den;
    r->info.pix_fmt_id = pix_fmt_id;
    r->info.frame_bytes = geom.frame_bytes;

    if (out_info) {
        *out_info = r->info;
    }
    *out_r = r;
    return HZ_OK;
}

int hzv_y4m_reader_open_file(const char *path, hzv_y4m_info_t *out_info, hzv_y4m_reader_t **out_r)
{
    FILE *fp;
    int close_on_free = 1;
    int rc;

    if (!path || !out_r) {
        return HZ_ERR_PARAM;
    }
    if (strcmp(path, "-") == 0) {
        fp = stdin;
        close_on_free = 0;
    } else {
        fp = fopen(path, "rb");
        if (!fp) {
            return HZ_ERR_IO;
        }
    }

    rc = hzv_y4m_reader_open_fp(fp, close_on_free, out_info, out_r);
    if (rc != HZ_OK && close_on_free) {
        fclose(fp);
    }
    return rc;
}

int hzv_y4m_reader_read_frame(hzv_y4m_reader_t *r, uint8_t *out_raw_frame, size_t out_cap)
{
    char line[512];
    size_t len = 0u, got;
    int rc;

    if (!r || !out_raw_frame || out_cap < r->info.frame_bytes) {
        return HZ_ERR_PARAM;
    }

    rc = read_line_capped(r->fp, line, sizeof(line), &len);
    if (rc == 0) {
        return 0; /* clean EOF */
    }
    if (rc < 0) {
        return rc;
    }
    if (len < 5u || memcmp(line, "FRAME", 5u) != 0) {
        return HZ_ERR_FORMAT;
    }
    if (len > 5u && line[5] != ' ' && line[5] != '\t') {
        return HZ_ERR_FORMAT;
    }

    got = fread(out_raw_frame, 1u, r->info.frame_bytes, r->fp);
    if (got != r->info.frame_bytes) {
        return HZ_ERR_TRUNC;
    }
    return 1;
}

void hzv_y4m_reader_close(hzv_y4m_reader_t *r)
{
    if (!r) return;
    if (r->close_on_free && r->fp) {
        fclose(r->fp);
    }
    free(r);
}

struct hzv_y4m_writer {
    FILE          *fp;
    int            close_on_free;
    hzv_y4m_info_t info;
};

static const char *y4m_c_tag(uint8_t pix_fmt_id)
{
    switch (pix_fmt_id) {
        case HZV_PIX_YUV420P:     return "420";
        case HZV_PIX_YUV422P:     return "422";
        case HZV_PIX_YUV444P:     return "444";
        case HZV_PIX_YUV420P10LE: return "420p10";
        default:                  return NULL;
    }
}

int hzv_y4m_writer_open_fp(FILE *fp, int close_on_free, const hzv_y4m_info_t *info, hzv_y4m_writer_t **out_w)
{
    const char *ctag;
    hzv_geom_t geom;
    hzv_y4m_writer_t *w;
    uint32_t fn, fd;
    int rc;

    if (!fp || !info || !out_w) {
        return HZ_ERR_PARAM;
    }
    *out_w = NULL;
    ctag = y4m_c_tag(info->pix_fmt_id);
    if (!ctag) {
        return HZ_ERR_UNSUPPORTED;
    }
    rc = hzv_plane_geometry(info->width, info->height, info->pix_fmt_id, &geom);
    if (rc != HZ_OK) {
        return rc;
    }
    set_binary_stream(fp);

    fn = (info->fps_num > 0u) ? info->fps_num : 30u;
    fd = (info->fps_den > 0u) ? info->fps_den : 1u;

    if (fprintf(fp, "YUV4MPEG2 W%u H%u F%u:%u Ip A0:0 C%s\n",
                (unsigned int)info->width, (unsigned int)info->height,
                (unsigned int)fn, (unsigned int)fd, ctag) < 0) {
        return HZ_ERR_IO;
    }

    w = (hzv_y4m_writer_t *)calloc(1u, sizeof(hzv_y4m_writer_t));
    if (!w) {
        return HZ_ERR_NOMEM;
    }
    w->fp = fp;
    w->close_on_free = close_on_free;
    w->info = *info;
    w->info.fps_num = fn;
    w->info.fps_den = fd;
    w->info.frame_bytes = geom.frame_bytes;
    *out_w = w;
    return HZ_OK;
}

int hzv_y4m_writer_open_file(const char *path, const hzv_y4m_info_t *info, hzv_y4m_writer_t **out_w)
{
    FILE *fp;
    int close_on_free = 1;
    int rc;

    if (!path || !info || !out_w) {
        return HZ_ERR_PARAM;
    }
    if (strcmp(path, "-") == 0) {
        fp = stdout;
        close_on_free = 0;
    } else {
        fp = fopen(path, "wb");
        if (!fp) {
            return HZ_ERR_IO;
        }
    }

    rc = hzv_y4m_writer_open_fp(fp, close_on_free, info, out_w);
    if (rc != HZ_OK && close_on_free) {
        fclose(fp);
    }
    return rc;
}

int hzv_y4m_writer_write_frame(hzv_y4m_writer_t *w, const uint8_t *raw_frame, size_t frame_bytes)
{
    if (!w || !raw_frame || frame_bytes != w->info.frame_bytes) {
        return HZ_ERR_PARAM;
    }
    if (fwrite("FRAME\n", 1u, 6u, w->fp) != 6u) {
        return HZ_ERR_IO;
    }
    if (fwrite(raw_frame, 1u, frame_bytes, w->fp) != frame_bytes) {
        return HZ_ERR_IO;
    }
    return HZ_OK;
}

void hzv_y4m_writer_close(hzv_y4m_writer_t *w)
{
    if (!w) return;
    if (w->fp) {
        fflush(w->fp);
        if (w->close_on_free) {
            fclose(w->fp);
        }
    }
    free(w);
}
