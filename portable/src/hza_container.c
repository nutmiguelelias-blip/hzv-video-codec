/*
 * hza_container.c - Portable C99 HZA2 Streaming Container + High-Level Pipelines
 *
 * Wire-compatible (byte-for-byte) with src/hzv_audio_cli.py HZA2/HZAB/HZAI/HZAM.
 * Supports 64-bit frame counts/offsets (>4 GB), CRC-32 on every chunk, instant HZAI seek,
 * HZAM JSON + loudness/ReplayGain metadata, transparent legacy HZ1/HZ2 decode, and streaming pipes.
 *
 * Part of libhz (Co-Creator & Orchestrator: Miguel Elias Flores).
 * License: Apache-2.0.
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hza.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define HZA_HDR_BODY_BYTES     64u
#define HZA_BLK_CHUNK_HDR      20u
#define HZA_SEEK_ENTRY_BYTES   24u

#define HZA_MAX_META_BYTES     (64u * 1024u * 1024u)
#define HZA_MAX_SEEK_ENTRIES   (4u * 1024u * 1024u)
#define HZA_MAX_BLOCK_COMP     (256u * 1024u * 1024u)

/* ============================================================================
 * Internal Exact I/O & Formatting Helpers (No %llu Format Warnings)
 * ============================================================================ */

static int hza_read_exact(const hza_io_t *io, uint8_t *dst, size_t n)
{
    size_t got = 0u;
    while (got < n) {
        size_t r = io->read(io->ctx, dst + got, n - got);
        if (r == 0u) {
            return HZ_ERR_TRUNC;
        }
        got += r;
    }
    return HZ_OK;
}

static size_t hza_read_up_to(const hza_io_t *io, uint8_t *dst, size_t n)
{
    size_t got = 0u;
    while (got < n) {
        size_t r = io->read(io->ctx, dst + got, n - got);
        if (r == 0u) {
            break;
        }
        got += r;
    }
    return got;
}

static int hza_write_exact(const hza_io_t *io, const uint8_t *src, size_t n)
{
    size_t put = 0u;
    while (put < n) {
        size_t w = io->write(io->ctx, src + put, n - put);
        if (w == 0u) {
            return HZ_ERR_IO;
        }
        put += w;
    }
    return HZ_OK;
}

static size_t hza_fmt_u64(char *buf, uint64_t v)
{
    char tmp[24];
    size_t n = 0u;
    size_t i;
    if (v == 0ULL) {
        buf[0] = '0';
        buf[1] = '\0';
        return 1u;
    }
    while (v > 0ULL) {
        tmp[n++] = (char)('0' + (v % 10ULL));
        v /= 10ULL;
    }
    for (i = 0u; i < n; i++) {
        buf[i] = tmp[n - 1u - i];
    }
    buf[n] = '\0';
    return n;
}

/* Round double to ndigits (banker's round-half-to-even) matching Python json.dumps(round(x, ndigits)) */
static double hza_py_round_ndigits(double val, int ndigits)
{
    double scale = 1.0;
    double scaled;
    double fl;
    double frac;
    double res;
    int i;

    if (!isfinite(val)) {
        return 0.0;
    }
    for (i = 0; i < ndigits; i++) {
        scale *= 10.0;
    }
    scaled = val * scale;
    fl = floor(scaled);
    frac = scaled - fl;
    if (frac > 0.5) {
        res = fl + 1.0;
    } else if (frac < 0.5) {
        res = fl;
    } else {
        /* tie: round to nearest even integer */
        double half = fl * 0.5;
        if (floor(half) == half) {
            res = fl;
        } else {
            res = fl + 1.0;
        }
    }
    if (res == 0.0) {
        return 0.0;
    }
    return res / scale;
}

static size_t hza_fmt_py_float(char *buf, size_t cap, double val, int ndigits)
{
    double r = hza_py_round_ndigits(val, ndigits);
    int n;
    size_t len;
    char *dot;

    if (r == 0.0) {
        r = 0.0; /* eliminate -0.0 */
    }
    n = snprintf(buf, cap, "%.*f", ndigits, r);
    if (n < 0 || (size_t)n >= cap) {
        if (cap > 0u) buf[0] = '\0';
        return 0u;
    }
    len = (size_t)n;
    dot = strchr(buf, '.');
    if (dot) {
        while (len > (size_t)(dot - buf) + 2u && buf[len - 1u] == '0') {
            buf[--len] = '\0';
        }
    }
    return len;
}

/* Dynamic byte/string builder */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
    int err;
} HzaStrBuf;

static void sb_append(HzaStrBuf *sb, const char *s, size_t n)
{
    if (sb->err || n == 0u) {
        return;
    }
    if (n > SIZE_MAX - sb->len - 1u) {
        sb->err = 1;
        return;
    }
    if (sb->len + n + 1u > sb->cap) {
        size_t ncap = sb->cap ? sb->cap : 512u;
        char *nb;
        while (ncap < sb->len + n + 1u) {
            if (ncap > SIZE_MAX / 2u) {
                ncap = sb->len + n + 1u;
                break;
            }
            ncap *= 2u;
        }
        nb = (char *)realloc(sb->data, ncap);
        if (!nb) {
            sb->err = 1;
            return;
        }
        sb->data = nb;
        sb->cap = ncap;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_append_cstr(HzaStrBuf *sb, const char *s)
{
    sb_append(sb, s, strlen(s));
}

/* ============================================================================
 * Streaming Loudness & ReplayGain Tracker (Matches hzv_audio_cli.py)
 * ============================================================================ */

typedef struct {
    uint16_t channels;
    uint8_t sample_fmt;
    double sum_sq;
    uint64_t n_samples_total;
    double peak_abs;
} HzaLoudnessTracker;

static void loudness_init(HzaLoudnessTracker *lt, uint16_t channels, uint8_t sample_fmt)
{
    lt->channels = channels;
    lt->sample_fmt = sample_fmt;
    lt->sum_sq = 0.0;
    lt->n_samples_total = 0ULL;
    lt->peak_abs = 0.0;
}

static void loudness_update(HzaLoudnessTracker *lt, const uint8_t *raw, uint32_t n_frames)
{
    size_t n_samp = (size_t)n_frames * (size_t)lt->channels;
    size_t i;
    double ssq = 0.0;
    double pk = lt->peak_abs;

    if (n_samp == 0u) {
        return;
    }
    if (lt->sample_fmt == HZA_FMT_PCM16) {
        const double inv = 1.0 / 32768.0;
        for (i = 0u; i < n_samp; i++) {
            double v = (double)hz_rd_i16le(raw + i * 2u) * inv;
            double av = fabs(v);
            ssq += v * v;
            if (av > pk) pk = av;
        }
    } else if (lt->sample_fmt == HZA_FMT_PCM24) {
        const double inv = 1.0 / 8388608.0;
        for (i = 0u; i < n_samp; i++) {
            double v = (double)hz_rd_i24le(raw + i * 3u) * inv;
            double av = fabs(v);
            ssq += v * v;
            if (av > pk) pk = av;
        }
    } else if (lt->sample_fmt == HZA_FMT_PCM32) {
        const double inv = 1.0 / 2147483648.0;
        for (i = 0u; i < n_samp; i++) {
            double v = (double)hz_rd_i32le(raw + i * 4u) * inv;
            double av = fabs(v);
            ssq += v * v;
            if (av > pk) pk = av;
        }
    } else {
        for (i = 0u; i < n_samp; i++) {
            uint32_t u = hz_rd_u32le(raw + i * 4u);
            float f = hz_bits_f32(u);
            double v = (double)f;
            double av;
            if (!isfinite(v)) {
                if (isnan(v)) {
                    v = 0.0;
                } else {
                    v = (v > 0.0) ? 1.0 : -1.0;
                }
            }
            av = fabs(v);
            ssq += v * v;
            if (av > pk) pk = av;
        }
    }
    lt->sum_sq += ssq;
    lt->n_samples_total += (uint64_t)n_samp;
    lt->peak_abs = pk;
}

static void loudness_finalize(const HzaLoudnessTracker *lt, hza_loudness_t *out)
{
    if (lt->n_samples_total == 0ULL) {
        out->integrated_rms_dbfs = -120.0;
        out->true_peak_dbfs = -120.0;
        out->replaygain_track_gain_db = 0.0;
        return;
    }
    {
        double rms = sqrt(lt->sum_sq / (double)lt->n_samples_total);
        double rms_clamped = (rms > 1e-6) ? rms : 1e-6;
        double pk_clamped = (lt->peak_abs > 1e-6) ? lt->peak_abs : 1e-6;
        double rms_db = 20.0 * log10(rms_clamped);
        double peak_db = 20.0 * log10(pk_clamped);
        double rg = (rms > 1e-6) ? (-18.0 - rms_db) : 0.0;
        out->integrated_rms_dbfs = hza_py_round_ndigits(rms_db, 4);
        out->true_peak_dbfs = hza_py_round_ndigits(peak_db, 4);
        out->replaygain_track_gain_db = hza_py_round_ndigits(rg, 4);
    }
}

/* ============================================================================
 * HZA2 Header Pack / Unpack (64B Body + 4B CRC-32 = 68B)
 * ============================================================================ */

static void pack_hza2_header(
    uint8_t out[HZA_HEADER_BYTES],
    uint8_t sample_fmt,
    uint8_t flags,
    uint64_t total_frames,
    uint32_t sample_rate,
    uint16_t channels,
    uint32_t block_frames,
    uint64_t channel_mask,
    uint64_t seek_offset,
    uint64_t meta_offset
)
{
    uint32_t crc;
    out[0] = 'H';
    out[1] = 'Z';
    out[2] = 'A';
    out[3] = '2';
    hz_wr_u16le(out + 4u, 2u);
    out[6] = sample_fmt;
    out[7] = flags;
    hz_wr_u64le(out + 8u, total_frames);
    hz_wr_u32le(out + 16u, sample_rate);
    hz_wr_u16le(out + 20u, channels);
    hz_wr_u16le(out + 22u, 0u);
    hz_wr_u32le(out + 24u, block_frames);
    hz_wr_u32le(out + 28u, 0u);
    hz_wr_u64le(out + 32u, channel_mask);
    hz_wr_u64le(out + 40u, seek_offset);
    hz_wr_u64le(out + 48u, meta_offset);
    hz_wr_u64le(out + 56u, 0ULL);
    crc = hz_crc32(out, HZA_HDR_BODY_BYTES);
    hz_wr_u32le(out + 64u, crc);
}

static int unpack_hza2_header(const uint8_t hdr[HZA_HEADER_BYTES], hza_info_t *info)
{
    uint32_t crc_stored = hz_rd_u32le(hdr + 64u);
    uint32_t crc_calc = hz_crc32(hdr, HZA_HDR_BODY_BYTES);
    uint16_t ver;
    uint8_t sfmt;
    uint16_t ch;
    uint32_t sr;

    if (crc_stored != crc_calc) {
        return HZ_ERR_CRC;
    }
    if (memcmp(hdr, "HZA2", 4u) != 0) {
        return HZ_ERR_FORMAT;
    }
    ver = hz_rd_u16le(hdr + 4u);
    sfmt = hdr[6];
    sr = hz_rd_u32le(hdr + 16u);
    ch = hz_rd_u16le(hdr + 20u);
    if (ver != 2u || hza_bytes_per_sample(sfmt) == 0u || ch == 0u || ch > HZA_MAX_CHANNELS || sr == 0u) {
        return HZ_ERR_FORMAT;
    }

    info->version = ver;
    info->sample_fmt = sfmt;
    info->flags = hdr[7];
    info->total_frames = hz_rd_u64le(hdr + 8u);
    info->sample_rate = sr;
    info->channels = ch;
    info->block_frames = hz_rd_u32le(hdr + 24u);
    info->channel_mask = hz_rd_u64le(hdr + 32u);
    info->seek_offset = hz_rd_u64le(hdr + 40u);
    info->meta_offset = hz_rd_u64le(hdr + 48u);
    info->is_legacy_hz2 = 0;
    return HZ_OK;
}

/* ============================================================================
 * Streaming HZA2 Writer
 * ============================================================================ */

struct hza_writer {
    hza_io_t io;
    uint32_t sample_rate;
    uint16_t channels;
    uint8_t sample_fmt;
    uint32_t block_frames;
    uint64_t channel_mask;
    size_t frame_bytes;
    int seekable;
    uint64_t start_offset;
    uint64_t cur_offset;

    uint8_t *blk_raw;
    uint32_t blk_fill_frames;
    uint8_t *blk_comp;
    size_t blk_comp_cap;

    HzaLoudnessTracker loudness;
    hza_seek_entry_t *seek_entries;
    size_t seek_count;
    size_t seek_cap;

    uint64_t total_frames;
    uint64_t total_raw_bytes;
    uint64_t total_comp_payload;

    char *tags_json;
    char *source_info_json;
    int finished;
};

static char *hza_strdup(const char *s)
{
    size_t n;
    char *copy;
    if (!s) {
        return NULL;
    }
    n = strlen(s);
    copy = (char *)malloc(n + 1u);
    if (!copy) {
        return NULL;
    }
    memcpy(copy, s, n + 1u);
    return copy;
}

static int writer_append_seek_entry(
    hza_writer_t *w,
    uint64_t start_frame,
    uint64_t file_offset,
    uint32_t block_frames,
    uint32_t comp_bytes
)
{
    if (w->seek_count >= w->seek_cap) {
        size_t ncap = (w->seek_cap > 0u) ? (w->seek_cap * 2u) : 64u;
        hza_seek_entry_t *na = (hza_seek_entry_t *)realloc(w->seek_entries, ncap * sizeof(hza_seek_entry_t));
        if (!na) {
            return HZ_ERR_NOMEM;
        }
        w->seek_entries = na;
        w->seek_cap = ncap;
    }
    w->seek_entries[w->seek_count].start_frame = start_frame;
    w->seek_entries[w->seek_count].file_offset = file_offset;
    w->seek_entries[w->seek_count].block_frames = block_frames;
    w->seek_entries[w->seek_count].comp_bytes = comp_bytes;
    w->seek_count++;
    return HZ_OK;
}

static int writer_flush_block(hza_writer_t *w)
{
    uint32_t nf = w->blk_fill_frames;
    size_t raw_bytes;
    size_t comp_len = 0u;
    uint8_t blk_hdr[HZA_BLK_CHUNK_HDR];
    uint8_t crc_buf[4];
    uint32_t crc;
    int rc;

    if (nf == 0u) {
        return HZ_OK;
    }
    raw_bytes = (size_t)nf * w->frame_bytes;
    loudness_update(&w->loudness, w->blk_raw, nf);

    rc = hza_encode_block(
        w->blk_raw, nf, w->channels, w->sample_fmt, w->sample_rate,
        w->blk_comp, w->blk_comp_cap, &comp_len
    );
    if (rc != HZ_OK) {
        return rc;
    }
    if (comp_len > 0xFFFFFFFFu) {
        return HZ_ERR_UNSUPPORTED;
    }

    blk_hdr[0] = 'H';
    blk_hdr[1] = 'Z';
    blk_hdr[2] = 'A';
    blk_hdr[3] = 'B';
    hz_wr_u32le(blk_hdr + 4u, (uint32_t)comp_len);
    hz_wr_u64le(blk_hdr + 8u, w->total_frames);
    hz_wr_u32le(blk_hdr + 16u, nf);

    crc = hz_crc32_update(0u, blk_hdr, HZA_BLK_CHUNK_HDR);
    crc = hz_crc32_update(crc, w->blk_comp, comp_len);
    hz_wr_u32le(crc_buf, crc);

    rc = writer_append_seek_entry(w, w->total_frames, w->cur_offset, nf, (uint32_t)comp_len);
    if (rc != HZ_OK) {
        return rc;
    }

    rc = hza_write_exact(&w->io, blk_hdr, HZA_BLK_CHUNK_HDR);
    if (rc != HZ_OK) return rc;
    rc = hza_write_exact(&w->io, w->blk_comp, comp_len);
    if (rc != HZ_OK) return rc;
    rc = hza_write_exact(&w->io, crc_buf, 4u);
    if (rc != HZ_OK) return rc;

    w->cur_offset += (uint64_t)HZA_BLK_CHUNK_HDR + (uint64_t)comp_len + 4ULL;
    w->total_frames += (uint64_t)nf;
    w->total_raw_bytes += (uint64_t)raw_bytes;
    w->total_comp_payload += (uint64_t)comp_len;
    w->blk_fill_frames = 0u;
    return HZ_OK;
}

hza_writer_t *hza_writer_open(
    const hza_io_t *io,
    uint32_t sample_rate,
    uint16_t channels,
    uint8_t sample_fmt,
    uint32_t block_frames,
    uint64_t channel_mask,
    int *err_out
)
{
    size_t bps;
    size_t frame_bytes;
    size_t comp_cap;
    hza_writer_t *w;
    uint8_t hdr0[HZA_HEADER_BYTES];
    uint8_t init_flags;
    int rc;

    if (err_out) *err_out = HZ_OK;
    bps = hza_bytes_per_sample(sample_fmt);
    if (!io || !io->write || bps == 0u || channels == 0u || channels > HZA_MAX_CHANNELS || sample_rate == 0u) {
        if (err_out) *err_out = HZ_ERR_PARAM;
        return NULL;
    }
    if (block_frames == 0u) {
        block_frames = HZA_DEFAULT_BLOCK_FRAMES;
    }
    frame_bytes = (size_t)channels * bps;
    comp_cap = hza_max_block_compressed_size(block_frames, channels, sample_fmt);
    if (comp_cap == 0u || (size_t)block_frames > (SIZE_MAX / frame_bytes)) {
        if (err_out) *err_out = HZ_ERR_PARAM;
        return NULL;
    }

    w = (hza_writer_t *)calloc(1u, sizeof(hza_writer_t));
    if (!w) {
        if (err_out) *err_out = HZ_ERR_NOMEM;
        return NULL;
    }
    w->io = *io;
    w->sample_rate = sample_rate;
    w->channels = channels;
    w->sample_fmt = sample_fmt;
    w->block_frames = block_frames;
    w->channel_mask = (channel_mask != 0ULL) ? channel_mask : hza_default_channel_mask(channels);
    w->frame_bytes = frame_bytes;
    w->seekable = (io->seek != NULL && io->tell != NULL);
    w->start_offset = 0ULL;
    if (w->seekable) {
        if (io->tell(io->ctx, &w->start_offset) != HZ_OK) {
            w->seekable = 0;
            w->start_offset = 0ULL;
        }
    }

    w->blk_raw = (uint8_t *)malloc((size_t)block_frames * frame_bytes);
    w->blk_comp = (uint8_t *)malloc(comp_cap);
    w->blk_comp_cap = comp_cap;
    if (!w->blk_raw || !w->blk_comp) {
        hza_writer_close(w);
        if (err_out) *err_out = HZ_ERR_NOMEM;
        return NULL;
    }

    loudness_init(&w->loudness, channels, sample_fmt);

    init_flags = (uint8_t)(HZA_FLAG_HAS_META | (w->seekable ? HZA_FLAG_HAS_SEEK : HZA_FLAG_STREAMING));
    pack_hza2_header(
        hdr0, sample_fmt, init_flags, HZA_UNKNOWN_FRAMES,
        sample_rate, channels, block_frames, w->channel_mask, 0ULL, 0ULL
    );
    rc = hza_write_exact(&w->io, hdr0, HZA_HEADER_BYTES);
    if (rc != HZ_OK) {
        hza_writer_close(w);
        if (err_out) *err_out = rc;
        return NULL;
    }
    w->cur_offset = HZA_HEADER_BYTES;
    return w;
}

int hza_writer_set_tags_json(hza_writer_t *w, const char *tags_json_obj)
{
    if (!w || w->finished) {
        return HZ_ERR_PARAM;
    }
    free(w->tags_json);
    w->tags_json = NULL;
    if (tags_json_obj && tags_json_obj[0] != '\0') {
        w->tags_json = hza_strdup(tags_json_obj);
        if (!w->tags_json) {
            return HZ_ERR_NOMEM;
        }
    }
    return HZ_OK;
}

int hza_writer_set_source_info_json(hza_writer_t *w, const char *source_info_json_obj)
{
    if (!w || w->finished) {
        return HZ_ERR_PARAM;
    }
    free(w->source_info_json);
    w->source_info_json = NULL;
    if (source_info_json_obj && source_info_json_obj[0] != '\0') {
        w->source_info_json = hza_strdup(source_info_json_obj);
        if (!w->source_info_json) {
            return HZ_ERR_NOMEM;
        }
    }
    return HZ_OK;
}

int hza_writer_write_frames(
    hza_writer_t *w,
    const uint8_t *raw_bytes,
    uint64_t n_frames
)
{
    const uint8_t *p = raw_bytes;
    uint64_t rem = n_frames;

    if (!w || w->finished || (n_frames > 0ULL && !raw_bytes)) {
        return HZ_ERR_PARAM;
    }
    while (rem > 0ULL) {
        uint32_t space = w->block_frames - w->blk_fill_frames;
        uint32_t take = (rem < (uint64_t)space) ? (uint32_t)rem : space;
        size_t copy_bytes = (size_t)take * w->frame_bytes;
        memcpy(w->blk_raw + (size_t)w->blk_fill_frames * w->frame_bytes, p, copy_bytes);
        w->blk_fill_frames += take;
        p += copy_bytes;
        rem -= (uint64_t)take;
        if (w->blk_fill_frames == w->block_frames) {
            int rc = writer_flush_block(w);
            if (rc != HZ_OK) {
                return rc;
            }
        }
    }
    return HZ_OK;
}

int hza_writer_finish(hza_writer_t *w, hza_encode_stats_t *stats_out)
{
    hza_loudness_t loud;
    HzaStrBuf sb = {NULL, 0u, 0u, 0};
    char num_buf[64];
    uint64_t meta_offset;
    uint64_t seek_offset;
    uint8_t meta_hdr[8];
    uint8_t seek_hdr[8];
    uint8_t crc_buf[4];
    uint32_t crc;
    size_t i;
    int rc;

    if (!w) {
        return HZ_ERR_PARAM;
    }
    if (w->finished) {
        return HZ_OK;
    }
    w->finished = 1;

    rc = writer_flush_block(w);
    if (rc != HZ_OK) {
        return rc;
    }

    loudness_finalize(&w->loudness, &loud);

    /* Build HZAM JSON matching src/hzv_audio_cli.py separators=(",", ":") */
    sb_append_cstr(&sb, "{\"codec\":\"HZA2\",\"version\":\"2.0.0\",\"sample_rate\":");
    hza_fmt_u64(num_buf, (uint64_t)w->sample_rate);
    sb_append_cstr(&sb, num_buf);
    sb_append_cstr(&sb, ",\"channels\":");
    hza_fmt_u64(num_buf, (uint64_t)w->channels);
    sb_append_cstr(&sb, num_buf);
    sb_append_cstr(&sb, ",\"sample_fmt\":\"");
    sb_append_cstr(&sb, hza_fmt_name(w->sample_fmt));
    sb_append_cstr(&sb, "\",\"total_frames\":");
    hza_fmt_u64(num_buf, w->total_frames);
    sb_append_cstr(&sb, num_buf);
    sb_append_cstr(&sb, ",\"duration_s\":");
    hza_fmt_py_float(num_buf, sizeof(num_buf), (double)w->total_frames / (double)w->sample_rate, 6);
    sb_append_cstr(&sb, num_buf);
    sb_append_cstr(&sb, ",\"tags\":");
    sb_append_cstr(&sb, w->tags_json ? w->tags_json : "{}");
    sb_append_cstr(&sb, ",\"loudness\":{\"integrated_rms_dbfs\":");
    hza_fmt_py_float(num_buf, sizeof(num_buf), loud.integrated_rms_dbfs, 4);
    sb_append_cstr(&sb, num_buf);
    sb_append_cstr(&sb, ",\"true_peak_dbfs\":");
    hza_fmt_py_float(num_buf, sizeof(num_buf), loud.true_peak_dbfs, 4);
    sb_append_cstr(&sb, num_buf);
    sb_append_cstr(&sb, ",\"replaygain_track_gain_db\":");
    hza_fmt_py_float(num_buf, sizeof(num_buf), loud.replaygain_track_gain_db, 4);
    sb_append_cstr(&sb, num_buf);
    sb_append_cstr(&sb, "}");
    if (w->source_info_json) {
        sb_append_cstr(&sb, ",\"source_info\":");
        sb_append_cstr(&sb, w->source_info_json);
    }
    sb_append_cstr(&sb, "}");

    if (sb.err || !sb.data || sb.len > 0xFFFFFFFFu) {
        free(sb.data);
        return HZ_ERR_NOMEM;
    }

    /* Emit HZAM chunk */
    meta_offset = w->cur_offset;
    meta_hdr[0] = 'H'; meta_hdr[1] = 'Z'; meta_hdr[2] = 'A'; meta_hdr[3] = 'M';
    hz_wr_u32le(meta_hdr + 4u, (uint32_t)sb.len);
    crc = hz_crc32_update(0u, meta_hdr, 8u);
    crc = hz_crc32_update(crc, (const uint8_t *)sb.data, sb.len);
    hz_wr_u32le(crc_buf, crc);

    rc = hza_write_exact(&w->io, meta_hdr, 8u);
    if (rc == HZ_OK) rc = hza_write_exact(&w->io, (const uint8_t *)sb.data, sb.len);
    if (rc == HZ_OK) rc = hza_write_exact(&w->io, crc_buf, 4u);
    free(sb.data);
    if (rc != HZ_OK) {
        return rc;
    }
    w->cur_offset += 8ULL + (uint64_t)sb.len + 4ULL;

    /* Emit HZAI seek table chunk */
    seek_offset = w->cur_offset;
    seek_hdr[0] = 'H'; seek_hdr[1] = 'Z'; seek_hdr[2] = 'A'; seek_hdr[3] = 'I';
    hz_wr_u32le(seek_hdr + 4u, (uint32_t)w->seek_count);
    crc = hz_crc32_update(0u, seek_hdr, 8u);

    rc = hza_write_exact(&w->io, seek_hdr, 8u);
    if (rc != HZ_OK) return rc;
    for (i = 0u; i < w->seek_count; i++) {
        uint8_t ent[HZA_SEEK_ENTRY_BYTES];
        hz_wr_u64le(ent + 0u, w->seek_entries[i].start_frame);
        hz_wr_u64le(ent + 8u, w->seek_entries[i].file_offset);
        hz_wr_u32le(ent + 16u, w->seek_entries[i].block_frames);
        hz_wr_u32le(ent + 20u, w->seek_entries[i].comp_bytes);
        crc = hz_crc32_update(crc, ent, HZA_SEEK_ENTRY_BYTES);
        rc = hza_write_exact(&w->io, ent, HZA_SEEK_ENTRY_BYTES);
        if (rc != HZ_OK) return rc;
    }
    hz_wr_u32le(crc_buf, crc);
    rc = hza_write_exact(&w->io, crc_buf, 4u);
    if (rc != HZ_OK) return rc;
    w->cur_offset += 8ULL + (uint64_t)w->seek_count * (uint64_t)HZA_SEEK_ENTRY_BYTES + 4ULL;

    if (w->seekable) {
        uint64_t end_pos = 0ULL;
        uint8_t hdr_final[HZA_HEADER_BYTES];
        if (w->io.tell(w->io.ctx, &end_pos) != HZ_OK) {
            return HZ_ERR_IO;
        }
        pack_hza2_header(
            hdr_final, w->sample_fmt, (uint8_t)(HZA_FLAG_HAS_SEEK | HZA_FLAG_HAS_META),
            w->total_frames, w->sample_rate, w->channels, w->block_frames,
            w->channel_mask, seek_offset, meta_offset
        );
        rc = w->io.seek(w->io.ctx, w->start_offset);
        if (rc != HZ_OK) return rc;
        rc = hza_write_exact(&w->io, hdr_final, HZA_HEADER_BYTES);
        if (rc != HZ_OK) return rc;
        (void)w->io.seek(w->io.ctx, end_pos);
    }

    if (stats_out) {
        stats_out->total_frames = w->total_frames;
        stats_out->blocks = (uint64_t)w->seek_count;
        stats_out->raw_bytes = w->total_raw_bytes;
        stats_out->compressed_bytes = w->cur_offset;
        stats_out->payload_bytes = w->total_comp_payload;
        stats_out->loudness = loud;
    }
    return HZ_OK;
}

void hza_writer_close(hza_writer_t *w)
{
    if (!w) {
        return;
    }
    free(w->blk_raw);
    free(w->blk_comp);
    free(w->seek_entries);
    free(w->tags_json);
    free(w->source_info_json);
    free(w);
}

/* ============================================================================
 * Streaming HZA2 / Legacy HZ1/HZ2 Reader
 * ============================================================================ */

struct hza_reader {
    hza_io_t io;
    hza_info_t info;
    size_t frame_bytes;
    int seekable;
    uint64_t start_offset;

    /* HZAM metadata */
    char *meta_json;
    size_t meta_len;
    int meta_loaded;

    /* HZAI seek table */
    hza_seek_entry_t *seek_entries;
    size_t seek_count;
    int seek_loaded;

    /* Reading cursor state */
    int use_seek_index;
    size_t seek_idx;
    uint64_t cur_frame;
    uint64_t target_frame;
    int eof;

    /* Reusable compressed block buffer */
    uint8_t *comp_buf;
    size_t comp_cap;

    /* Frame-level staging buffer for hza_reader_read_frames */
    uint8_t *stage_raw;
    size_t stage_cap;
    uint64_t stage_start_frame;
    uint32_t stage_frames;
    uint32_t stage_pos;

    /* Legacy HZ1/HZ2 decoded PCM16 buffer */
    uint8_t *legacy_pcm_bytes;
    uint64_t legacy_total_frames;
    uint64_t legacy_block_cursor;

    /* Statistics */
    uint64_t blocks_decoded;
    uint64_t blocks_skipped;
    int seek_used;
};

static int reader_load_meta_from_offset(hza_reader_t *r)
{
    uint64_t saved_pos = 0ULL;
    uint8_t hdr[8];
    uint32_t jlen;
    char *jbuf;
    uint8_t crc_b[4];
    uint32_t crc_stored, crc_calc;
    int rc;

    if (r->meta_loaded) {
        return HZ_OK;
    }
    if (!r->seekable || r->info.meta_offset == 0ULL) {
        return HZ_OK;
    }
    if (r->io.tell(r->io.ctx, &saved_pos) != HZ_OK) {
        return HZ_ERR_IO;
    }
    rc = r->io.seek(r->io.ctx, r->start_offset + r->info.meta_offset);
    if (rc != HZ_OK) {
        return rc;
    }
    rc = hza_read_exact(&r->io, hdr, 8u);
    if (rc != HZ_OK) {
        (void)r->io.seek(r->io.ctx, saved_pos);
        return rc;
    }
    if (memcmp(hdr, "HZAM", 4u) != 0) {
        (void)r->io.seek(r->io.ctx, saved_pos);
        return HZ_ERR_FORMAT;
    }
    jlen = hz_rd_u32le(hdr + 4u);
    if (jlen > HZA_MAX_META_BYTES) {
        (void)r->io.seek(r->io.ctx, saved_pos);
        return HZ_ERR_FORMAT;
    }
    jbuf = (char *)malloc((size_t)jlen + 1u);
    if (!jbuf) {
        (void)r->io.seek(r->io.ctx, saved_pos);
        return HZ_ERR_NOMEM;
    }
    rc = hza_read_exact(&r->io, (uint8_t *)jbuf, (size_t)jlen);
    if (rc == HZ_OK) {
        rc = hza_read_exact(&r->io, crc_b, 4u);
    }
    (void)r->io.seek(r->io.ctx, saved_pos);
    if (rc != HZ_OK) {
        free(jbuf);
        return rc;
    }
    crc_stored = hz_rd_u32le(crc_b);
    crc_calc = hz_crc32_update(0u, hdr, 8u);
    crc_calc = hz_crc32_update(crc_calc, (const uint8_t *)jbuf, (size_t)jlen);
    if (crc_stored != crc_calc) {
        free(jbuf);
        return HZ_ERR_CRC;
    }
    jbuf[jlen] = '\0';
    free(r->meta_json);
    r->meta_json = jbuf;
    r->meta_len = (size_t)jlen;
    r->meta_loaded = 1;
    return HZ_OK;
}

static int reader_load_seek_from_offset(hza_reader_t *r)
{
    uint64_t saved_pos = 0ULL;
    uint8_t hdr[8];
    uint32_t n_ent;
    size_t body_len;
    uint8_t *raw;
    uint8_t crc_b[4];
    uint32_t crc_stored, crc_calc;
    hza_seek_entry_t *entries = NULL;
    uint32_t i;
    int rc;

    if (r->seek_loaded) {
        return HZ_OK;
    }
    if (!r->seekable || r->info.seek_offset == 0ULL) {
        return HZ_OK;
    }
    if (r->io.tell(r->io.ctx, &saved_pos) != HZ_OK) {
        return HZ_ERR_IO;
    }
    rc = r->io.seek(r->io.ctx, r->start_offset + r->info.seek_offset);
    if (rc != HZ_OK) {
        return rc;
    }
    rc = hza_read_exact(&r->io, hdr, 8u);
    if (rc != HZ_OK) {
        (void)r->io.seek(r->io.ctx, saved_pos);
        return rc;
    }
    if (memcmp(hdr, "HZAI", 4u) != 0) {
        (void)r->io.seek(r->io.ctx, saved_pos);
        return HZ_ERR_FORMAT;
    }
    n_ent = hz_rd_u32le(hdr + 4u);
    if (n_ent > HZA_MAX_SEEK_ENTRIES
#if SIZE_MAX <= UINT32_MAX
        || (uint64_t)n_ent > (uint64_t)(SIZE_MAX / HZA_SEEK_ENTRY_BYTES)
#endif
    ) {
        (void)r->io.seek(r->io.ctx, saved_pos);
        return HZ_ERR_FORMAT;
    }
    body_len = (size_t)n_ent * HZA_SEEK_ENTRY_BYTES;
    raw = (uint8_t *)malloc(body_len ? body_len : 1u);
    if (!raw) {
        (void)r->io.seek(r->io.ctx, saved_pos);
        return HZ_ERR_NOMEM;
    }
    rc = hza_read_exact(&r->io, raw, body_len);
    if (rc == HZ_OK) {
        rc = hza_read_exact(&r->io, crc_b, 4u);
    }
    (void)r->io.seek(r->io.ctx, saved_pos);
    if (rc != HZ_OK) {
        free(raw);
        return rc;
    }
    crc_stored = hz_rd_u32le(crc_b);
    crc_calc = hz_crc32_update(0u, hdr, 8u);
    crc_calc = hz_crc32_update(crc_calc, raw, body_len);
    if (crc_stored != crc_calc) {
        free(raw);
        return HZ_ERR_CRC;
    }
    if (n_ent > 0u) {
        entries = (hza_seek_entry_t *)malloc((size_t)n_ent * sizeof(hza_seek_entry_t));
        if (!entries) {
            free(raw);
            return HZ_ERR_NOMEM;
        }
        for (i = 0u; i < n_ent; i++) {
            const uint8_t *e = raw + (size_t)i * HZA_SEEK_ENTRY_BYTES;
            entries[i].start_frame = hz_rd_u64le(e + 0u);
            entries[i].file_offset = hz_rd_u64le(e + 8u);
            entries[i].block_frames = hz_rd_u32le(e + 16u);
            entries[i].comp_bytes = hz_rd_u32le(e + 20u);
        }
    }
    free(raw);
    free(r->seek_entries);
    r->seek_entries = entries;
    r->seek_count = (size_t)n_ent;
    r->seek_loaded = 1;
    return HZ_OK;
}

static int reader_read_all_legacy(
    const hza_io_t *io,
    const uint8_t prefix[4],
    size_t prefix_len,
    uint8_t **out_buf,
    size_t *out_len
)
{
    size_t cap = 4096u;
    size_t len = prefix_len;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) {
        return HZ_ERR_NOMEM;
    }
    memcpy(buf, prefix, prefix_len);
    for (;;) {
        size_t got;
        if (len == cap) {
            size_t ncap;
            uint8_t *nb;
            if (cap > (256u * 1024u * 1024u)) {
                free(buf);
                return HZ_ERR_NOMEM;
            }
            ncap = cap * 2u;
            nb = (uint8_t *)realloc(buf, ncap);
            if (!nb) {
                free(buf);
                return HZ_ERR_NOMEM;
            }
            buf = nb;
            cap = ncap;
        }
        got = io->read(io->ctx, buf + len, cap - len);
        if (got == 0u) {
            break;
        }
        len += got;
    }
    *out_buf = buf;
    *out_len = len;
    return HZ_OK;
}

hza_reader_t *hza_reader_open(
    const hza_io_t *io,
    hza_info_t *info_out,
    int *err_out
)
{
    uint8_t prefix[4];
    size_t got;
    uint64_t start_off = 0ULL;
    int seekable;
    hza_reader_t *r;

    if (err_out) *err_out = HZ_OK;
    if (!io || !io->read) {
        if (err_out) *err_out = HZ_ERR_PARAM;
        return NULL;
    }

    seekable = (io->seek != NULL && io->tell != NULL);
    if (seekable) {
        if (io->tell(io->ctx, &start_off) != HZ_OK) {
            seekable = 0;
            start_off = 0ULL;
        }
    }

    got = hza_read_up_to(io, prefix, 4u);
    if (got < 3u) {
        if (err_out) *err_out = HZ_ERR_TRUNC;
        return NULL;
    }

    r = (hza_reader_t *)calloc(1u, sizeof(hza_reader_t));
    if (!r) {
        if (err_out) *err_out = HZ_ERR_NOMEM;
        return NULL;
    }
    r->io = *io;
    r->seekable = seekable;
    r->start_offset = start_off;

    /* Detect legacy HZ1 / HZ2 */
    if (memcmp(prefix, "HZ2", 3u) == 0 || memcmp(prefix, "HZ1", 3u) == 0) {
        uint8_t *hz_all = NULL;
        size_t hz_len = 0u;
        int16_t *pcm = NULL;
        size_t n_frames = 0u;
        int channels = 0;
        uint32_t rate = 0u;
        size_t n_bytes;
        uint8_t *raw_le;
        size_t i;
        int rc;

        rc = reader_read_all_legacy(io, prefix, got, &hz_all, &hz_len);
        if (rc != HZ_OK) {
            hza_reader_close(r);
            if (err_out) *err_out = rc;
            return NULL;
        }
        rc = hza_hz2_decode_pcm16_mem(hz_all, hz_len, &pcm, &n_frames, &channels, &rate);
        free(hz_all);
        if (rc != HZ_OK) {
            hza_reader_close(r);
            if (err_out) *err_out = rc;
            return NULL;
        }

        n_bytes = n_frames * (size_t)channels * 2u;
        raw_le = (uint8_t *)malloc(n_bytes ? n_bytes : 1u);
        if (!raw_le) {
            hza_free(pcm);
            hza_reader_close(r);
            if (err_out) *err_out = HZ_ERR_NOMEM;
            return NULL;
        }
        for (i = 0u; i < n_frames * (size_t)channels; i++) {
            hz_wr_u16le(raw_le + i * 2u, (uint16_t)pcm[i]);
        }
        hza_free(pcm);

        r->info.version = (prefix[2] == '2') ? 2u : 1u;
        r->info.sample_fmt = HZA_FMT_PCM16;
        r->info.flags = 0u;
        r->info.total_frames = (uint64_t)n_frames;
        r->info.sample_rate = rate;
        r->info.channels = (uint16_t)channels;
        r->info.block_frames = HZA_DEFAULT_BLOCK_FRAMES;
        r->info.channel_mask = hza_default_channel_mask((uint16_t)channels);
        r->info.seek_offset = 0ULL;
        r->info.meta_offset = 0ULL;
        r->info.is_legacy_hz2 = 1;
        r->frame_bytes = (size_t)channels * 2u;
        r->legacy_pcm_bytes = raw_le;
        r->legacy_total_frames = (uint64_t)n_frames;
        r->legacy_block_cursor = 0ULL;

        if (info_out) *info_out = r->info;
        return r;
    }

    if (got < 4u) {
        hza_reader_close(r);
        if (err_out) *err_out = HZ_ERR_TRUNC;
        return NULL;
    }

    {
        uint8_t hdr[HZA_HEADER_BYTES];
        int rc;
        memcpy(hdr, prefix, 4u);
        rc = hza_read_exact(io, hdr + 4u, HZA_HEADER_BYTES - 4u);
        if (rc != HZ_OK) {
            hza_reader_close(r);
            if (err_out) *err_out = rc;
            return NULL;
        }
        rc = unpack_hza2_header(hdr, &r->info);
        if (rc != HZ_OK) {
            hza_reader_close(r);
            if (err_out) *err_out = rc;
            return NULL;
        }
    }

    r->frame_bytes = (size_t)r->info.channels * hza_bytes_per_sample(r->info.sample_fmt);
    if (info_out) *info_out = r->info;
    return r;
}

int hza_reader_get_info(const hza_reader_t *r, hza_info_t *info_out)
{
    if (!r || !info_out) {
        return HZ_ERR_PARAM;
    }
    *info_out = r->info;
    return HZ_OK;
}

int hza_reader_get_meta_json(const hza_reader_t *r, const char **json_out, size_t *len_out)
{
    hza_reader_t *mut = (hza_reader_t *)r;
    int rc;
    if (!r || !json_out || !len_out) {
        return HZ_ERR_PARAM;
    }
    if (!mut->meta_loaded && !mut->info.is_legacy_hz2) {
        rc = reader_load_meta_from_offset(mut);
        if (rc != HZ_OK) {
            return rc;
        }
    }
    *json_out = r->meta_json;
    *len_out = r->meta_len;
    return HZ_OK;
}

int hza_reader_get_seek_table(
    const hza_reader_t *r,
    const hza_seek_entry_t **entries_out,
    size_t *count_out
)
{
    hza_reader_t *mut = (hza_reader_t *)r;
    int rc;
    if (!r || !entries_out || !count_out) {
        return HZ_ERR_PARAM;
    }
    if (!mut->seek_loaded && !mut->info.is_legacy_hz2) {
        rc = reader_load_seek_from_offset(mut);
        if (rc != HZ_OK) {
            return rc;
        }
    }
    *entries_out = r->seek_entries;
    *count_out = r->seek_count;
    return HZ_OK;
}

int hza_reader_seek_frame(hza_reader_t *r, uint64_t target_frame)
{
    int rc;
    if (!r) {
        return HZ_ERR_PARAM;
    }
    r->stage_frames = 0u;
    r->stage_pos = 0u;
    r->eof = 0;
    r->target_frame = target_frame;
    r->cur_frame = target_frame;

    if (r->info.is_legacy_hz2) {
        r->legacy_block_cursor = (target_frame < r->legacy_total_frames) ? target_frame : r->legacy_total_frames;
        return HZ_OK;
    }

    if (r->seekable && r->info.seek_offset > 0ULL) {
        size_t lo = 0u;
        size_t hi;
        rc = reader_load_seek_from_offset(r);
        if (rc != HZ_OK) {
            return rc;
        }
        hi = r->seek_count;
        /* Binary search for first block with start_frame + block_frames > target_frame */
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2u;
            uint64_t blk_end = r->seek_entries[mid].start_frame + (uint64_t)r->seek_entries[mid].block_frames;
            if (blk_end <= target_frame) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        r->blocks_skipped += (uint64_t)lo;
        r->use_seek_index = 1;
        r->seek_idx = lo;
        r->seek_used = 1;
        if (lo >= r->seek_count) {
            r->eof = 1;
        }
        return HZ_OK;
    }

    /* Non-seekable stream: only forward seek allowed by skipping blocks during read */
    if (r->seekable) {
        rc = r->io.seek(r->io.ctx, r->start_offset + HZA_HEADER_BYTES);
        if (rc != HZ_OK) {
            return rc;
        }
    }
    r->use_seek_index = 0;
    return HZ_OK;
}

static int reader_ensure_comp_buf(hza_reader_t *r, size_t need)
{
    uint8_t *nb;
    if (need <= r->comp_cap) {
        return HZ_OK;
    }
    nb = (uint8_t *)realloc(r->comp_buf, need);
    if (!nb) {
        return HZ_ERR_NOMEM;
    }
    r->comp_buf = nb;
    r->comp_cap = need;
    return HZ_OK;
}

static int reader_decode_hzab_at_current(
    hza_reader_t *r,
    const uint8_t blk_hdr[HZA_BLK_CHUNK_HDR],
    uint8_t *out_raw,
    size_t out_cap,
    uint64_t *out_start_frame,
    uint32_t *out_frames,
    size_t *out_bytes
)
{
    uint32_t comp_len = hz_rd_u32le(blk_hdr + 4u);
    uint64_t sf = hz_rd_u64le(blk_hdr + 8u);
    uint32_t nf = hz_rd_u32le(blk_hdr + 16u);
    size_t need_raw;
    uint8_t crc_b[4];
    uint32_t crc_stored, crc_calc;
    uint32_t d_nf = 0u;
    uint16_t d_ch = 0u;
    uint8_t d_fmt = 0u;
    size_t d_len = 0u;
    int rc;

    if (comp_len > HZA_MAX_BLOCK_COMP) {
        return HZ_ERR_FORMAT;
    }
    if ((size_t)nf > SIZE_MAX / r->frame_bytes) {
        return HZ_ERR_FORMAT;
    }
    need_raw = (size_t)nf * r->frame_bytes;
    if (out_start_frame) *out_start_frame = sf;
    if (out_frames) *out_frames = nf;
    if (out_bytes) *out_bytes = need_raw;

    if (!out_raw || out_cap < need_raw) {
        /* Note: if caller wants size query, caller must not call without enough cap unless seekable */
        return HZ_ERR_TRUNC;
    }

    rc = reader_ensure_comp_buf(r, comp_len ? (size_t)comp_len : 1u);
    if (rc != HZ_OK) {
        return rc;
    }
    rc = hza_read_exact(&r->io, r->comp_buf, (size_t)comp_len);
    if (rc != HZ_OK) {
        return rc;
    }
    rc = hza_read_exact(&r->io, crc_b, 4u);
    if (rc != HZ_OK) {
        return rc;
    }

    crc_stored = hz_rd_u32le(crc_b);
    crc_calc = hz_crc32_update(0u, blk_hdr, HZA_BLK_CHUNK_HDR);
    crc_calc = hz_crc32_update(crc_calc, r->comp_buf, (size_t)comp_len);
    if (crc_stored != crc_calc) {
        return HZ_ERR_CRC;
    }

    rc = hza_decode_block(
        r->comp_buf, (size_t)comp_len,
        &d_nf, &d_ch, &d_fmt,
        out_raw, out_cap, &d_len
    );
    if (rc != HZ_OK) {
        return rc;
    }
    if (d_nf != nf || d_ch != r->info.channels || d_fmt != r->info.sample_fmt || d_len != need_raw) {
        return HZ_ERR_FORMAT;
    }
    r->blocks_decoded++;
    return HZ_OK;
}

int hza_reader_read_block(
    hza_reader_t *r,
    uint8_t *out_raw,
    size_t out_cap,
    uint64_t *out_start_frame,
    uint32_t *out_frames,
    size_t *out_bytes
)
{
    if (!r || !out_frames || !out_bytes) {
        return HZ_ERR_PARAM;
    }
    *out_frames = 0u;
    *out_bytes = 0u;
    if (out_start_frame) *out_start_frame = 0ULL;

    if (r->eof) {
        return HZ_OK;
    }

    /* Legacy HZ1/HZ2 path */
    if (r->info.is_legacy_hz2) {
        uint64_t rem;
        uint32_t take;
        size_t need;
        if (r->legacy_block_cursor >= r->legacy_total_frames) {
            r->eof = 1;
            return HZ_OK;
        }
        rem = r->legacy_total_frames - r->legacy_block_cursor;
        take = (rem < (uint64_t)r->info.block_frames) ? (uint32_t)rem : r->info.block_frames;
        need = (size_t)take * r->frame_bytes;
        if (out_start_frame) *out_start_frame = r->legacy_block_cursor;
        *out_frames = take;
        *out_bytes = need;
        if (!out_raw || out_cap < need) {
            return HZ_ERR_TRUNC;
        }
        memcpy(out_raw, r->legacy_pcm_bytes + (size_t)r->legacy_block_cursor * r->frame_bytes, need);
        r->legacy_block_cursor += (uint64_t)take;
        r->blocks_decoded++;
        return HZ_OK;
    }

    /* Indexed seek path */
    if (r->use_seek_index) {
        const hza_seek_entry_t *ent;
        uint8_t blk_hdr[HZA_BLK_CHUNK_HDR];
        uint32_t comp_len, b_nf;
        uint64_t b_sf;
        int rc;

        if (r->seek_idx >= r->seek_count) {
            r->eof = 1;
            return HZ_OK;
        }
        ent = &r->seek_entries[r->seek_idx];
        {
            size_t need_raw = (size_t)ent->block_frames * r->frame_bytes;
            if (!out_raw || out_cap < need_raw) {
                if (out_start_frame) *out_start_frame = ent->start_frame;
                *out_frames = ent->block_frames;
                *out_bytes = need_raw;
                return HZ_ERR_TRUNC;
            }
        }
        rc = r->io.seek(r->io.ctx, r->start_offset + ent->file_offset);
        if (rc != HZ_OK) {
            return rc;
        }
        rc = hza_read_exact(&r->io, blk_hdr, HZA_BLK_CHUNK_HDR);
        if (rc != HZ_OK) {
            return rc;
        }
        comp_len = hz_rd_u32le(blk_hdr + 4u);
        b_sf = hz_rd_u64le(blk_hdr + 8u);
        b_nf = hz_rd_u32le(blk_hdr + 16u);
        if (memcmp(blk_hdr, "HZAB", 4u) != 0 ||
            b_sf != ent->start_frame || b_nf != ent->block_frames || comp_len != ent->comp_bytes) {
            return HZ_ERR_FORMAT;
        }
        rc = reader_decode_hzab_at_current(r, blk_hdr, out_raw, out_cap, out_start_frame, out_frames, out_bytes);
        if (rc != HZ_OK) {
            return rc;
        }
        r->seek_idx++;
        return HZ_OK;
    }

    /* Sequential streaming path */
    for (;;) {
        uint8_t magic[4];
        size_t got = hza_read_up_to(&r->io, magic, 4u);
        if (got == 0u) {
            r->eof = 1;
            return HZ_OK;
        }
        if (got < 4u) {
            return HZ_ERR_TRUNC;
        }

        if (memcmp(magic, "HZAB", 4u) == 0) {
            uint8_t blk_hdr[HZA_BLK_CHUNK_HDR];
            int rc;
            memcpy(blk_hdr, magic, 4u);
            rc = hza_read_exact(&r->io, blk_hdr + 4u, HZA_BLK_CHUNK_HDR - 4u);
            if (rc != HZ_OK) {
                return rc;
            }
            return reader_decode_hzab_at_current(r, blk_hdr, out_raw, out_cap, out_start_frame, out_frames, out_bytes);
        } else if (memcmp(magic, "HZAM", 4u) == 0) {
            uint8_t sz_b[4];
            uint32_t jlen;
            char *jbuf;
            uint8_t crc_b[4];
            uint32_t crc_stored, crc_calc;
            int rc = hza_read_exact(&r->io, sz_b, 4u);
            if (rc != HZ_OK) return rc;
            jlen = hz_rd_u32le(sz_b);
            if (jlen > HZA_MAX_META_BYTES) return HZ_ERR_FORMAT;
            jbuf = (char *)malloc((size_t)jlen + 1u);
            if (!jbuf) return HZ_ERR_NOMEM;
            rc = hza_read_exact(&r->io, (uint8_t *)jbuf, (size_t)jlen);
            if (rc == HZ_OK) rc = hza_read_exact(&r->io, crc_b, 4u);
            if (rc != HZ_OK) {
                free(jbuf);
                return rc;
            }
            crc_stored = hz_rd_u32le(crc_b);
            crc_calc = hz_crc32_update(0u, magic, 4u);
            crc_calc = hz_crc32_update(crc_calc, sz_b, 4u);
            crc_calc = hz_crc32_update(crc_calc, (const uint8_t *)jbuf, (size_t)jlen);
            if (crc_stored != crc_calc) {
                free(jbuf);
                return HZ_ERR_CRC;
            }
            jbuf[jlen] = '\0';
            free(r->meta_json);
            r->meta_json = jbuf;
            r->meta_len = (size_t)jlen;
            r->meta_loaded = 1;
        } else if (memcmp(magic, "HZAI", 4u) == 0) {
            uint8_t cnt_b[4];
            uint32_t n_ent;
            size_t body_len;
            uint8_t *raw;
            uint8_t crc_b[4];
            uint32_t crc_stored, crc_calc;
            hza_seek_entry_t *entries = NULL;
            uint32_t i;
            int rc = hza_read_exact(&r->io, cnt_b, 4u);
            if (rc != HZ_OK) return rc;
            n_ent = hz_rd_u32le(cnt_b);
            if (n_ent > HZA_MAX_SEEK_ENTRIES
#if SIZE_MAX <= UINT32_MAX
                || (uint64_t)n_ent > (uint64_t)(SIZE_MAX / HZA_SEEK_ENTRY_BYTES)
#endif
            ) {
                return HZ_ERR_FORMAT;
            }
            body_len = (size_t)n_ent * HZA_SEEK_ENTRY_BYTES;
            raw = (uint8_t *)malloc(body_len ? body_len : 1u);
            if (!raw) return HZ_ERR_NOMEM;
            rc = hza_read_exact(&r->io, raw, body_len);
            if (rc == HZ_OK) rc = hza_read_exact(&r->io, crc_b, 4u);
            if (rc != HZ_OK) {
                free(raw);
                return rc;
            }
            crc_stored = hz_rd_u32le(crc_b);
            crc_calc = hz_crc32_update(0u, magic, 4u);
            crc_calc = hz_crc32_update(crc_calc, cnt_b, 4u);
            crc_calc = hz_crc32_update(crc_calc, raw, body_len);
            if (crc_stored != crc_calc) {
                free(raw);
                return HZ_ERR_CRC;
            }
            if (n_ent > 0u) {
                entries = (hza_seek_entry_t *)malloc((size_t)n_ent * sizeof(hza_seek_entry_t));
                if (!entries) {
                    free(raw);
                    return HZ_ERR_NOMEM;
                }
                for (i = 0u; i < n_ent; i++) {
                    const uint8_t *e = raw + (size_t)i * HZA_SEEK_ENTRY_BYTES;
                    entries[i].start_frame = hz_rd_u64le(e + 0u);
                    entries[i].file_offset = hz_rd_u64le(e + 8u);
                    entries[i].block_frames = hz_rd_u32le(e + 16u);
                    entries[i].comp_bytes = hz_rd_u32le(e + 20u);
                }
            }
            free(raw);
            free(r->seek_entries);
            r->seek_entries = entries;
            r->seek_count = (size_t)n_ent;
            r->seek_loaded = 1;
        } else {
            return HZ_ERR_FORMAT;
        }
    }
}

static int reader_ensure_stage_buf(hza_reader_t *r, size_t need)
{
    uint8_t *nb;
    if (need <= r->stage_cap) {
        return HZ_OK;
    }
    nb = (uint8_t *)realloc(r->stage_raw, need);
    if (!nb) {
        return HZ_ERR_NOMEM;
    }
    r->stage_raw = nb;
    r->stage_cap = need;
    return HZ_OK;
}

int hza_reader_read_frames(
    hza_reader_t *r,
    uint8_t *out_raw,
    uint32_t max_frames,
    uint32_t *out_frames
)
{
    uint32_t written = 0u;
    if (!r || !out_frames || (max_frames > 0u && !out_raw)) {
        return HZ_ERR_PARAM;
    }
    *out_frames = 0u;
    if (max_frames == 0u) {
        return HZ_OK;
    }

    /* Fast path for legacy HZ1/HZ2 */
    if (r->info.is_legacy_hz2) {
        uint64_t avail;
        uint32_t take;
        if (r->cur_frame >= r->legacy_total_frames) {
            r->eof = 1;
            return HZ_OK;
        }
        avail = r->legacy_total_frames - r->cur_frame;
        take = ((uint64_t)max_frames < avail) ? max_frames : (uint32_t)avail;
        memcpy(out_raw, r->legacy_pcm_bytes + (size_t)r->cur_frame * r->frame_bytes, (size_t)take * r->frame_bytes);
        r->cur_frame += (uint64_t)take;
        *out_frames = take;
        return HZ_OK;
    }

    /* Ensure initial stage capacity for at least one nominal block */
    if (r->stage_cap == 0u) {
        uint32_t init_f = (r->info.block_frames > 0u) ? r->info.block_frames : HZA_DEFAULT_BLOCK_FRAMES;
        if ((size_t)init_f <= SIZE_MAX / r->frame_bytes) {
            int rc = reader_ensure_stage_buf(r, (size_t)init_f * r->frame_bytes);
            if (rc != HZ_OK) return rc;
        }
    }

    while (written < max_frames) {
        if (r->stage_pos < r->stage_frames) {
            uint32_t avail = r->stage_frames - r->stage_pos;
            uint32_t need = max_frames - written;
            uint32_t take = (avail < need) ? avail : need;
            memcpy(
                out_raw + (size_t)written * r->frame_bytes,
                r->stage_raw + (size_t)r->stage_pos * r->frame_bytes,
                (size_t)take * r->frame_bytes
            );
            r->stage_pos += take;
            r->cur_frame += (uint64_t)take;
            written += take;
            continue;
        }

        /* Refill stage buffer with next block */
        {
            uint64_t sf = 0ULL;
            uint32_t nf = 0u;
            size_t nb = 0u;
            int rc;

            if (r->use_seek_index && r->seek_idx < r->seek_count) {
                size_t req = (size_t)r->seek_entries[r->seek_idx].block_frames * r->frame_bytes;
                rc = reader_ensure_stage_buf(r, req ? req : 1u);
                if (rc != HZ_OK) return rc;
            } else if (!r->use_seek_index && r->seekable) {
                /* Peek upcoming block size if larger than stage_cap? Handled below via retry if seekable */
            }

            {
                uint64_t pre_pos = 0ULL;
                int can_retry = (r->seekable && r->io.tell(r->io.ctx, &pre_pos) == HZ_OK);
                rc = hza_reader_read_block(r, r->stage_raw, r->stage_cap, &sf, &nf, &nb);
                if (rc == HZ_ERR_TRUNC && nb > r->stage_cap && can_retry) {
                    rc = reader_ensure_stage_buf(r, nb);
                    if (rc != HZ_OK) return rc;
                    rc = r->io.seek(r->io.ctx, pre_pos);
                    if (rc != HZ_OK) return rc;
                    rc = hza_reader_read_block(r, r->stage_raw, r->stage_cap, &sf, &nf, &nb);
                }
                if (rc != HZ_OK) {
                    return rc;
                }
            }

            if (nf == 0u) {
                break;
            }
            if (sf + (uint64_t)nf <= r->cur_frame) {
                r->blocks_skipped++;
                continue;
            }
            r->stage_start_frame = sf;
            r->stage_frames = nf;
            r->stage_pos = (r->cur_frame > sf) ? (uint32_t)(r->cur_frame - sf) : 0u;
        }
    }

    *out_frames = written;
    return HZ_OK;
}

int hza_reader_verify_all(hza_reader_t *r, hza_decode_stats_t *stats_out)
{
    uint64_t dec_frames = 0ULL;
    uint64_t dec_bytes = 0ULL;
    uint64_t blks = 0ULL;

    if (!r) {
        return HZ_ERR_PARAM;
    }

    if (r->info.is_legacy_hz2) {
        if (stats_out) {
            stats_out->decoded_frames = r->legacy_total_frames;
            stats_out->decoded_bytes = r->legacy_total_frames * (uint64_t)r->frame_bytes;
            stats_out->blocks_decoded = 1ULL;
            stats_out->blocks_skipped = 0ULL;
            stats_out->seek_used = 0;
        }
        return HZ_OK;
    }

    if (r->seekable) {
        int rc = r->io.seek(r->io.ctx, r->start_offset + HZA_HEADER_BYTES);
        if (rc != HZ_OK) {
            return rc;
        }
    }
    r->use_seek_index = 0;
    r->eof = 0;
    r->stage_frames = 0u;
    r->stage_pos = 0u;

    if (r->stage_cap == 0u) {
        uint32_t init_f = (r->info.block_frames > 0u) ? r->info.block_frames : HZA_DEFAULT_BLOCK_FRAMES;
        if ((size_t)init_f <= SIZE_MAX / r->frame_bytes) {
            int rc = reader_ensure_stage_buf(r, (size_t)init_f * r->frame_bytes);
            if (rc != HZ_OK) return rc;
        }
    }

    for (;;) {
        uint64_t sf = 0ULL;
        uint32_t nf = 0u;
        size_t nb = 0u;
        uint64_t pre_pos = 0ULL;
        int can_retry = (r->seekable && r->io.tell(r->io.ctx, &pre_pos) == HZ_OK);
        int rc = hza_reader_read_block(r, r->stage_raw, r->stage_cap, &sf, &nf, &nb);
        if (rc == HZ_ERR_TRUNC && nb > r->stage_cap && can_retry) {
            rc = reader_ensure_stage_buf(r, nb);
            if (rc != HZ_OK) return rc;
            rc = r->io.seek(r->io.ctx, pre_pos);
            if (rc != HZ_OK) return rc;
            rc = hza_reader_read_block(r, r->stage_raw, r->stage_cap, &sf, &nf, &nb);
        }
        if (rc != HZ_OK) {
            return rc;
        }
        if (nf == 0u) {
            break;
        }
        dec_frames += (uint64_t)nf;
        dec_bytes += (uint64_t)nb;
        blks++;
    }

    if (r->info.total_frames != HZA_UNKNOWN_FRAMES && dec_frames != r->info.total_frames) {
        return HZ_ERR_FORMAT;
    }

    if (stats_out) {
        stats_out->decoded_frames = dec_frames;
        stats_out->decoded_bytes = dec_bytes;
        stats_out->blocks_decoded = blks;
        stats_out->blocks_skipped = 0ULL;
        stats_out->seek_used = 0;
    }
    return HZ_OK;
}

void hza_reader_close(hza_reader_t *r)
{
    if (!r) {
        return;
    }
    free(r->meta_json);
    free(r->seek_entries);
    free(r->comp_buf);
    free(r->stage_raw);
    free(r->legacy_pcm_bytes);
    free(r);
}

/* ============================================================================
 * One-Shot Memory Helpers (for Embedded HZAT/HZAU Tracks in .hzv)
 * ============================================================================ */

int hza_encode_mem(
    const uint8_t *raw_bytes,
    uint64_t n_frames,
    uint32_t sample_rate,
    uint16_t channels,
    uint8_t sample_fmt,
    uint32_t block_frames,
    uint64_t channel_mask,
    uint8_t **out_hza,
    size_t *out_len,
    hza_encode_stats_t *stats_out
)
{
    hza_mem_writer_t mw;
    hza_io_t io;
    hza_writer_t *w;
    int rc = HZ_OK;

    if (!out_hza || !out_len || (n_frames > 0ULL && !raw_bytes)) {
        return HZ_ERR_PARAM;
    }
    *out_hza = NULL;
    *out_len = 0u;

    hza_mem_writer_init(&mw);
    hza_io_from_mem_rw(&io, &mw);

    w = hza_writer_open(&io, sample_rate, channels, sample_fmt, block_frames, channel_mask, &rc);
    if (!w) {
        hza_mem_writer_free(&mw);
        return rc;
    }
    if (n_frames > 0ULL) {
        rc = hza_writer_write_frames(w, raw_bytes, n_frames);
    }
    if (rc == HZ_OK) {
        rc = hza_writer_finish(w, stats_out);
    }
    hza_writer_close(w);

    if (rc != HZ_OK || mw.err != HZ_OK) {
        int err = (rc != HZ_OK) ? rc : mw.err;
        hza_mem_writer_free(&mw);
        return err;
    }

    *out_hza = mw.data;
    *out_len = mw.size;
    return HZ_OK;
}

int hza_decode_mem(
    const uint8_t *hza_bytes,
    size_t hza_len,
    uint64_t start_frame,
    uint64_t max_frames,
    uint8_t **out_raw,
    size_t *out_raw_len,
    hza_info_t *info_out
)
{
    hza_mem_reader_t mr;
    hza_mem_writer_t mw;
    hza_io_t in_io, out_io;
    hza_reader_t *r;
    hza_info_t info;
    size_t frame_bytes;
    uint8_t *chunk_buf;
    uint32_t chunk_frames = 8192u;
    uint64_t remain = max_frames;
    int limited = (max_frames > 0ULL);
    int rc = HZ_OK;

    if (!hza_bytes || !out_raw || !out_raw_len) {
        return HZ_ERR_PARAM;
    }
    *out_raw = NULL;
    *out_raw_len = 0u;

    hza_io_from_mem_ro(&in_io, &mr, hza_bytes, hza_len);
    r = hza_reader_open(&in_io, &info, &rc);
    if (!r) {
        return rc;
    }
    if (info_out) {
        *info_out = info;
    }

    if (start_frame > 0ULL) {
        rc = hza_reader_seek_frame(r, start_frame);
        if (rc != HZ_OK) {
            hza_reader_close(r);
            return rc;
        }
    }

    frame_bytes = (size_t)info.channels * hza_bytes_per_sample(info.sample_fmt);
    chunk_buf = (uint8_t *)malloc((size_t)chunk_frames * frame_bytes);
    if (!chunk_buf) {
        hza_reader_close(r);
        return HZ_ERR_NOMEM;
    }

    hza_mem_writer_init(&mw);
    hza_io_from_mem_rw(&out_io, &mw);

    for (;;) {
        uint32_t want = chunk_frames;
        uint32_t got = 0u;
        if (limited) {
            if (remain == 0ULL) break;
            if (remain < (uint64_t)want) want = (uint32_t)remain;
        }
        rc = hza_reader_read_frames(r, chunk_buf, want, &got);
        if (rc != HZ_OK) {
            break;
        }
        if (got == 0u) {
            break;
        }
        rc = hza_write_exact(&out_io, chunk_buf, (size_t)got * frame_bytes);
        if (rc != HZ_OK) {
            break;
        }
        if (limited) {
            remain -= (uint64_t)got;
        }
    }

    free(chunk_buf);
    hza_reader_close(r);

    if (rc != HZ_OK || mw.err != HZ_OK) {
        int err = (rc != HZ_OK) ? rc : mw.err;
        hza_mem_writer_free(&mw);
        return err;
    }

    *out_raw = mw.data;
    *out_raw_len = mw.size;
    return HZ_OK;
}

/* ============================================================================
 * High-Level Streaming Pipelines (WAV <-> HZA2, HZA2 -> RAW, Verify, Selftest)
 * ============================================================================ */

int hza_encode_wav_to_hza(
    const hza_io_t *wav_in,
    const hza_io_t *hza_out,
    uint32_t block_frames,
    const char *tags_json,
    hza_encode_stats_t *stats_out
)
{
    hza_wav_info_t winfo;
    hza_wav_reader_t *wr;
    hza_writer_t *hw;
    size_t frame_bytes;
    uint32_t io_frames;
    uint8_t *buf;
    int rc = HZ_OK;

    if (!wav_in || !hza_out) {
        return HZ_ERR_PARAM;
    }
    if (block_frames == 0u) {
        block_frames = HZA_DEFAULT_BLOCK_FRAMES;
    }

    wr = hza_wav_reader_open(wav_in, &winfo, &rc);
    if (!wr) {
        return rc;
    }

    hw = hza_writer_open(
        hza_out, winfo.sample_rate, winfo.channels, winfo.sample_fmt,
        block_frames, winfo.channel_mask, &rc
    );
    if (!hw) {
        hza_wav_reader_close(wr);
        return rc;
    }

    if (tags_json && tags_json[0] != '\0') {
        rc = hza_writer_set_tags_json(hw, tags_json);
        if (rc != HZ_OK) {
            hza_writer_close(hw);
            hza_wav_reader_close(wr);
            return rc;
        }
    }

    frame_bytes = (size_t)winfo.channels * hza_bytes_per_sample(winfo.sample_fmt);
    io_frames = (block_frames < 32768u) ? block_frames : 32768u;
    buf = (uint8_t *)malloc((size_t)io_frames * frame_bytes);
    if (!buf) {
        hza_writer_close(hw);
        hza_wav_reader_close(wr);
        return HZ_ERR_NOMEM;
    }

    for (;;) {
        uint32_t got = 0u;
        rc = hza_wav_reader_read_frames(wr, buf, io_frames, &got);
        if (rc != HZ_OK) {
            break;
        }
        if (got == 0u) {
            break;
        }
        rc = hza_writer_write_frames(hw, buf, (uint64_t)got);
        if (rc != HZ_OK) {
            break;
        }
    }

    free(buf);
    hza_wav_reader_close(wr);

    if (rc == HZ_OK) {
        rc = hza_writer_finish(hw, stats_out);
    }
    hza_writer_close(hw);
    return rc;
}

static uint64_t sec_to_frames(double sec, uint32_t sr)
{
    double v;
    if (sec <= 0.0 || !isfinite(sec)) {
        return 0ULL;
    }
    v = hza_py_round_ndigits(sec * (double)sr, 0);
    if (v <= 0.0) {
        return 0ULL;
    }
    return (uint64_t)v;
}

int hza_decode_hza_to_wav(
    const hza_io_t *hza_in,
    const hza_io_t *wav_out,
    double ss_sec,
    double duration_sec,
    hza_info_t *info_out,
    hza_decode_stats_t *stats_out
)
{
    hza_reader_t *r;
    hza_info_t info;
    hza_wav_writer_t *ww;
    uint64_t start_frame;
    uint64_t max_frames = 0ULL;
    int limited = (duration_sec >= 0.0);
    uint64_t expected_frames = HZA_UNKNOWN_FRAMES;
    size_t frame_bytes;
    uint32_t io_frames = 8192u;
    uint8_t *buf;
    uint64_t decoded_frames = 0ULL;
    int rc = HZ_OK;

    if (!hza_in || !wav_out) {
        return HZ_ERR_PARAM;
    }

    r = hza_reader_open(hza_in, &info, &rc);
    if (!r) {
        return rc;
    }
    if (info_out) {
        *info_out = info;
    }

    start_frame = sec_to_frames(ss_sec, info.sample_rate);
    if (limited) {
        max_frames = sec_to_frames(duration_sec, info.sample_rate);
    }

    if (start_frame > 0ULL) {
        rc = hza_reader_seek_frame(r, start_frame);
        if (rc != HZ_OK) {
            hza_reader_close(r);
            return rc;
        }
    }

    if (info.total_frames != HZA_UNKNOWN_FRAMES) {
        uint64_t avail = (start_frame < info.total_frames) ? (info.total_frames - start_frame) : 0ULL;
        expected_frames = (limited && max_frames < avail) ? max_frames : avail;
    } else if (limited) {
        expected_frames = max_frames;
    }

    ww = hza_wav_writer_open(
        wav_out, info.sample_rate, info.channels, info.sample_fmt,
        expected_frames, info.channel_mask, &rc
    );
    if (!ww) {
        hza_reader_close(r);
        return rc;
    }

    frame_bytes = (size_t)info.channels * hza_bytes_per_sample(info.sample_fmt);
    buf = (uint8_t *)malloc((size_t)io_frames * frame_bytes);
    if (!buf) {
        hza_wav_writer_close(ww);
        hza_reader_close(r);
        return HZ_ERR_NOMEM;
    }

    for (;;) {
        uint32_t want = io_frames;
        uint32_t got = 0u;
        if (limited) {
            if (decoded_frames >= max_frames) break;
            if (max_frames - decoded_frames < (uint64_t)want) {
                want = (uint32_t)(max_frames - decoded_frames);
            }
        }
        rc = hza_reader_read_frames(r, buf, want, &got);
        if (rc != HZ_OK) {
            break;
        }
        if (got == 0u) {
            break;
        }
        rc = hza_wav_writer_write_frames(ww, buf, got);
        if (rc != HZ_OK) {
            break;
        }
        decoded_frames += (uint64_t)got;
    }

    free(buf);
    if (rc == HZ_OK) {
        rc = hza_wav_writer_finish(ww);
    }
    hza_wav_writer_close(ww);

    if (stats_out) {
        stats_out->decoded_frames = decoded_frames;
        stats_out->decoded_bytes = decoded_frames * (uint64_t)frame_bytes;
        stats_out->blocks_decoded = r->blocks_decoded;
        stats_out->blocks_skipped = r->blocks_skipped;
        stats_out->seek_used = r->seek_used;
    }
    hza_reader_close(r);
    return rc;
}

int hza_decode_hza_to_raw(
    const hza_io_t *hza_in,
    const hza_io_t *raw_out,
    double ss_sec,
    double duration_sec,
    hza_info_t *info_out,
    hza_decode_stats_t *stats_out
)
{
    hza_reader_t *r;
    hza_info_t info;
    uint64_t start_frame;
    uint64_t max_frames = 0ULL;
    int limited = (duration_sec >= 0.0);
    size_t frame_bytes;
    uint32_t io_frames = 8192u;
    uint8_t *buf;
    uint64_t decoded_frames = 0ULL;
    int rc = HZ_OK;

    if (!hza_in) {
        return HZ_ERR_PARAM;
    }

    r = hza_reader_open(hza_in, &info, &rc);
    if (!r) {
        return rc;
    }
    if (info_out) {
        *info_out = info;
    }

    start_frame = sec_to_frames(ss_sec, info.sample_rate);
    if (limited) {
        max_frames = sec_to_frames(duration_sec, info.sample_rate);
    }

    if (start_frame > 0ULL) {
        rc = hza_reader_seek_frame(r, start_frame);
        if (rc != HZ_OK) {
            hza_reader_close(r);
            return rc;
        }
    }

    frame_bytes = (size_t)info.channels * hza_bytes_per_sample(info.sample_fmt);
    buf = (uint8_t *)malloc((size_t)io_frames * frame_bytes);
    if (!buf) {
        hza_reader_close(r);
        return HZ_ERR_NOMEM;
    }

    for (;;) {
        uint32_t want = io_frames;
        uint32_t got = 0u;
        if (limited) {
            if (decoded_frames >= max_frames) break;
            if (max_frames - decoded_frames < (uint64_t)want) {
                want = (uint32_t)(max_frames - decoded_frames);
            }
        }
        rc = hza_reader_read_frames(r, buf, want, &got);
        if (rc != HZ_OK) {
            break;
        }
        if (got == 0u) {
            break;
        }
        if (raw_out && raw_out->write) {
            rc = hza_write_exact(raw_out, buf, (size_t)got * frame_bytes);
            if (rc != HZ_OK) {
                break;
            }
        }
        decoded_frames += (uint64_t)got;
    }

    free(buf);
    if (stats_out) {
        stats_out->decoded_frames = decoded_frames;
        stats_out->decoded_bytes = decoded_frames * (uint64_t)frame_bytes;
        stats_out->blocks_decoded = r->blocks_decoded;
        stats_out->blocks_skipped = r->blocks_skipped;
        stats_out->seek_used = r->seek_used;
    }
    hza_reader_close(r);
    return rc;
}

int hza_verify_stream(
    const hza_io_t *hza_in,
    hza_info_t *info_out,
    hza_decode_stats_t *stats_out
)
{
    hza_reader_t *r;
    hza_info_t info;
    int rc = HZ_OK;

    if (!hza_in) {
        return HZ_ERR_PARAM;
    }
    r = hza_reader_open(hza_in, &info, &rc);
    if (!r) {
        return rc;
    }
    if (info_out) {
        *info_out = info;
    }
    rc = hza_reader_verify_all(r, stats_out);
    hza_reader_close(r);
    return rc;
}

/* ============================================================================
 * Built-In Audio Subsystem Self-Test
 * ============================================================================ */

int hza_selftest(void)
{
    int rc;
    uint8_t raw_f32[64 * 4];
    uint8_t *hza_buf = NULL;
    size_t hza_len = 0u;
    uint8_t *dec_buf = NULL;
    size_t dec_len = 0u;
    hza_info_t info;
    uint32_t i;

    rc = hz_portable_selftest();
    if (rc != HZ_OK) {
        return rc;
    }
    rc = hza_hz2_selftest();
    if (rc != HZ_OK) {
        return rc;
    }

    /* Float32 edge cases: +0.0, -0.0, +Inf, -Inf, NaN with custom payloads, subnormals, normal ramp */
    for (i = 0u; i < 64u; i++) {
        uint32_t bits;
        switch (i) {
            case 0u: bits = 0x00000000u; break; /* +0.0 */
            case 1u: bits = 0x80000000u; break; /* -0.0 */
            case 2u: bits = 0x7F800000u; break; /* +Inf */
            case 3u: bits = 0xFF800000u; break; /* -Inf */
            case 4u: bits = 0x7FC12345u; break; /* qNaN payload */
            case 5u: bits = 0xFF800001u; break; /* sNaN payload */
            case 6u: bits = 0x00000001u; break; /* min +subnormal */
            case 7u: bits = 0x807FFFFFu; break; /* max -subnormal */
            default: bits = hz_f32_bits(((float)(int)(i - 32u)) * 0.03125f); break;
        }
        hz_wr_u32le(raw_f32 + i * 4u, bits);
    }

    rc = hza_encode_mem(raw_f32, 32ULL, 48000u, 2u, HZA_FMT_FLOAT32, 16u, 0ULL, &hza_buf, &hza_len, NULL);
    if (rc != HZ_OK) {
        return rc;
    }
    rc = hza_decode_mem(hza_buf, hza_len, 0ULL, 0ULL, &dec_buf, &dec_len, &info);
    if (rc != HZ_OK || dec_len != sizeof(raw_f32) || memcmp(dec_buf, raw_f32, sizeof(raw_f32)) != 0) {
        hza_free(hza_buf);
        hza_free(dec_buf);
        return HZ_ERR_FORMAT;
    }
    hza_free(dec_buf);
    dec_buf = NULL;

    /* Seek test to second block (frame 16, 16 frames) */
    rc = hza_decode_mem(hza_buf, hza_len, 16ULL, 16ULL, &dec_buf, &dec_len, &info);
    if (rc != HZ_OK || dec_len != 16u * 8u || memcmp(dec_buf, raw_f32 + 16u * 8u, 16u * 8u) != 0) {
        hza_free(hza_buf);
        hza_free(dec_buf);
        return HZ_ERR_FORMAT;
    }
    hza_free(dec_buf);

    /* Bit-flip CRC rejection test */
    hza_buf[hza_len / 2u] ^= 0x01u;
    {
        hza_mem_reader_t mr;
        hza_io_t io;
        hza_io_from_mem_ro(&io, &mr, hza_buf, hza_len);
        rc = hza_verify_stream(&io, NULL, NULL);
    }
    hza_free(hza_buf);
    if (rc == HZ_OK) {
        return HZ_ERR_CRC;
    }

    return HZ_OK;
}
