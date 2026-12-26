/*
 * hza_wav.c - Portable C99 64-bit Stream I/O + WAV / WAVE_FORMAT_EXTENSIBLE / RF64
 *
 * Supports PCM16, PCM24, PCM32, FLOAT32, 1..64 channels, channel masks,
 * streaming pipes (stdin/stdout), and >4 GB files via RF64 (ds64 chunk).
 *
 * Part of libhz (Co-Creator & Orchestrator: Miguel Elias Flores).
 * License: Apache-2.0.
 */
#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  ifndef _FILE_OFFSET_BITS
#    define _FILE_OFFSET_BITS 64
#  endif
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hza.h"

#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Generic 64-bit Stream I/O Wrappers (FILE*, Read-Only Mem, Growable Mem)
 * ============================================================================ */

static size_t hza_file_read(void *ctx, uint8_t *dst, size_t n)
{
    FILE *fp = (FILE *)ctx;
    if (!fp || (!dst && n > 0u)) {
        return 0u;
    }
    return fread(dst, 1u, n, fp);
}

static size_t hza_file_write(void *ctx, const uint8_t *src, size_t n)
{
    FILE *fp = (FILE *)ctx;
    if (!fp || (!src && n > 0u)) {
        return 0u;
    }
    return fwrite(src, 1u, n, fp);
}

static int hza_file_seek(void *ctx, uint64_t offset)
{
    FILE *fp = (FILE *)ctx;
    if (!fp) {
        return HZ_ERR_PARAM;
    }
#if defined(_WIN32)
    if (offset > (uint64_t)INT64_MAX) {
        return HZ_ERR_IO;
    }
    return (_fseeki64(fp, (int64_t)offset, SEEK_SET) == 0) ? HZ_OK : HZ_ERR_IO;
#elif defined(_POSIX_VERSION) || defined(__unix__) || defined(__APPLE__) || defined(__wasi__)
    if (offset > (uint64_t)INT64_MAX) {
        return HZ_ERR_IO;
    }
    return (fseeko(fp, (off_t)offset, SEEK_SET) == 0) ? HZ_OK : HZ_ERR_IO;
#else
    if (offset > (uint64_t)0x7FFFFFFFu) {
        return HZ_ERR_IO;
    }
    return (fseek(fp, (int)offset, SEEK_SET) == 0) ? HZ_OK : HZ_ERR_IO;
#endif
}

static int hza_file_tell(void *ctx, uint64_t *out_offset)
{
    FILE *fp = (FILE *)ctx;
    if (!fp || !out_offset) {
        return HZ_ERR_PARAM;
    }
#if defined(_WIN32)
    {
        int64_t pos = _ftelli64(fp);
        if (pos < 0) {
            return HZ_ERR_IO;
        }
        *out_offset = (uint64_t)pos;
        return HZ_OK;
    }
#elif defined(_POSIX_VERSION) || defined(__unix__) || defined(__APPLE__) || defined(__wasi__)
    {
        off_t pos = ftello(fp);
        if (pos < 0) {
            return HZ_ERR_IO;
        }
        *out_offset = (uint64_t)pos;
        return HZ_OK;
    }
#else
    {
        int64_t pos = (int64_t)ftell(fp);
        if (pos < 0) {
            return HZ_ERR_IO;
        }
        *out_offset = (uint64_t)pos;
        return HZ_OK;
    }
#endif
}

void hza_io_from_file(hza_io_t *io, FILE *fp, int seekable)
{
    if (!io) {
        return;
    }
    io->ctx = fp;
    io->read = hza_file_read;
    io->write = hza_file_write;
    io->seek = seekable ? hza_file_seek : NULL;
    io->tell = seekable ? hza_file_tell : NULL;
}

static size_t hza_mem_ro_read(void *ctx, uint8_t *dst, size_t n)
{
    hza_mem_reader_t *mr = (hza_mem_reader_t *)ctx;
    size_t avail;
    size_t take;
    if (!mr || mr->pos >= mr->size) {
        return 0u;
    }
    avail = mr->size - mr->pos;
    take = (n < avail) ? n : avail;
    if (take > 0u) {
        memcpy(dst, mr->data + mr->pos, take);
        mr->pos += take;
    }
    return take;
}

static int hza_mem_ro_seek(void *ctx, uint64_t offset)
{
    hza_mem_reader_t *mr = (hza_mem_reader_t *)ctx;
    if (!mr || offset > (uint64_t)mr->size) {
        return HZ_ERR_IO;
    }
    mr->pos = (size_t)offset;
    return HZ_OK;
}

static int hza_mem_ro_tell(void *ctx, uint64_t *out_offset)
{
    hza_mem_reader_t *mr = (hza_mem_reader_t *)ctx;
    if (!mr || !out_offset) {
        return HZ_ERR_PARAM;
    }
    *out_offset = (uint64_t)mr->pos;
    return HZ_OK;
}

void hza_io_from_mem_ro(hza_io_t *io, hza_mem_reader_t *mr, const uint8_t *data, size_t size)
{
    if (!io || !mr) {
        return;
    }
    mr->data = data;
    mr->size = size;
    mr->pos = 0u;
    io->ctx = mr;
    io->read = hza_mem_ro_read;
    io->write = NULL;
    io->seek = hza_mem_ro_seek;
    io->tell = hza_mem_ro_tell;
}

void hza_mem_writer_init(hza_mem_writer_t *mw)
{
    if (!mw) {
        return;
    }
    mw->data = NULL;
    mw->size = 0u;
    mw->cap = 0u;
    mw->pos = 0u;
    mw->err = HZ_OK;
}

void hza_mem_writer_free(hza_mem_writer_t *mw)
{
    if (!mw) {
        return;
    }
    free(mw->data);
    mw->data = NULL;
    mw->size = 0u;
    mw->cap = 0u;
    mw->pos = 0u;
    mw->err = HZ_OK;
}

static size_t hza_mem_rw_write(void *ctx, const uint8_t *src, size_t n)
{
    hza_mem_writer_t *mw = (hza_mem_writer_t *)ctx;
    size_t need;
    if (!mw || mw->err != HZ_OK) {
        return 0u;
    }
    if (n == 0u) {
        return 0u;
    }
    if (n > SIZE_MAX - mw->pos) {
        mw->err = HZ_ERR_NOMEM;
        return 0u;
    }
    need = mw->pos + n;
    if (need > mw->cap) {
        size_t new_cap = (mw->cap > 0u) ? mw->cap : 4096u;
        uint8_t *nb;
        while (new_cap < need) {
            if (new_cap > SIZE_MAX / 2u) {
                new_cap = need;
                break;
            }
            new_cap *= 2u;
        }
        nb = (uint8_t *)realloc(mw->data, new_cap);
        if (!nb) {
            mw->err = HZ_ERR_NOMEM;
            return 0u;
        }
        mw->data = nb;
        mw->cap = new_cap;
    }
    memcpy(mw->data + mw->pos, src, n);
    mw->pos += n;
    if (mw->pos > mw->size) {
        mw->size = mw->pos;
    }
    return n;
}

static int hza_mem_rw_seek(void *ctx, uint64_t offset)
{
    hza_mem_writer_t *mw = (hza_mem_writer_t *)ctx;
    if (!mw || offset > (uint64_t)mw->size) {
        return HZ_ERR_IO;
    }
    mw->pos = (size_t)offset;
    return HZ_OK;
}

static int hza_mem_rw_tell(void *ctx, uint64_t *out_offset)
{
    hza_mem_writer_t *mw = (hza_mem_writer_t *)ctx;
    if (!mw || !out_offset) {
        return HZ_ERR_PARAM;
    }
    *out_offset = (uint64_t)mw->pos;
    return HZ_OK;
}

void hza_io_from_mem_rw(hza_io_t *io, hza_mem_writer_t *mw)
{
    if (!io || !mw) {
        return;
    }
    io->ctx = mw;
    io->read = NULL;
    io->write = hza_mem_rw_write;
    io->seek = hza_mem_rw_seek;
    io->tell = hza_mem_rw_tell;
}

/* ============================================================================
 * Internal Exact Read / Write / Skip Helpers
 * ============================================================================ */

static int wav_read_exact(const hza_io_t *io, uint8_t *dst, size_t n)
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

static int wav_write_exact(const hza_io_t *io, const uint8_t *src, size_t n)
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

static int wav_skip_bytes(const hza_io_t *io, uint64_t n)
{
    uint8_t scratch[512];
    if (n == 0ULL) {
        return HZ_OK;
    }
    if (io->seek && io->tell) {
        uint64_t cur = 0ULL;
        if (io->tell(io->ctx, &cur) == HZ_OK && cur <= UINT64_MAX - n) {
            if (io->seek(io->ctx, cur + n) == HZ_OK) {
                return HZ_OK;
            }
        }
    }
    while (n > 0ULL) {
        size_t chunk = (n < (uint64_t)sizeof(scratch)) ? (size_t)n : sizeof(scratch);
        int rc = wav_read_exact(io, scratch, chunk);
        if (rc != HZ_OK) {
            return rc;
        }
        n -= (uint64_t)chunk;
    }
    return HZ_OK;
}

/* ============================================================================
 * WAV / WAVE_FORMAT_EXTENSIBLE / RF64 Constants
 * ============================================================================ */

static const uint8_t k_guid_pcm[16] = {
    0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u,
    0x80u, 0x00u, 0x00u, 0xAAu, 0x00u, 0x38u, 0x9Bu, 0x71u
};

static const uint8_t k_guid_ieee_float[16] = {
    0x03u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u,
    0x80u, 0x00u, 0x00u, 0xAAu, 0x00u, 0x38u, 0x9Bu, 0x71u
};

#define WAV_TAG_PCM        1u
#define WAV_TAG_IEEE_FLOAT 3u
#define WAV_TAG_EXTENSIBLE 0xFFFEu

/* ============================================================================
 * WAV / RF64 Streaming Reader
 * ============================================================================ */

struct hza_wav_reader {
    hza_io_t io;
    hza_wav_info_t info;
    size_t frame_bytes;
    uint64_t frames_read;
};

hza_wav_reader_t *hza_wav_reader_open(
    const hza_io_t *io,
    hza_wav_info_t *info_out,
    int *err_out
)
{
    uint8_t riff_hdr[12];
    int is_rf64 = 0;
    int has_ds64 = 0;
    int has_fmt = 0;
    uint64_t ds64_data_size = 0ULL;
    hza_wav_info_t info;
    hza_wav_reader_t *r;
    int rc;

    if (err_out) {
        *err_out = HZ_OK;
    }
    if (!io || !io->read) {
        if (err_out) *err_out = HZ_ERR_PARAM;
        return NULL;
    }

    memset(&info, 0, sizeof(info));
    rc = wav_read_exact(io, riff_hdr, 12u);
    if (rc != HZ_OK) {
        if (err_out) *err_out = rc;
        return NULL;
    }

    if (memcmp(riff_hdr, "RIFF", 4u) == 0) {
        is_rf64 = 0;
    } else if (memcmp(riff_hdr, "RF64", 4u) == 0) {
        is_rf64 = 1;
    } else {
        if (err_out) *err_out = HZ_ERR_FORMAT;
        return NULL;
    }
    if (memcmp(riff_hdr + 8u, "WAVE", 4u) != 0) {
        if (err_out) *err_out = HZ_ERR_FORMAT;
        return NULL;
    }
    info.is_rf64 = is_rf64;

    for (;;) {
        uint8_t ck_hdr[8];
        uint32_t ck_size;
        uint64_t pad;

        rc = wav_read_exact(io, ck_hdr, 8u);
        if (rc != HZ_OK) {
            if (err_out) *err_out = rc;
            return NULL;
        }
        ck_size = hz_rd_u32le(ck_hdr + 4u);
        pad = (uint64_t)(ck_size & 1u);

        if (memcmp(ck_hdr, "ds64", 4u) == 0) {
            uint8_t ds[28];
            if (ck_size < 28u) {
                if (err_out) *err_out = HZ_ERR_FORMAT;
                return NULL;
            }
            rc = wav_read_exact(io, ds, 28u);
            if (rc != HZ_OK) {
                if (err_out) *err_out = rc;
                return NULL;
            }
            ds64_data_size = hz_rd_u64le(ds + 8u);
            has_ds64 = 1;
            rc = wav_skip_bytes(io, (uint64_t)(ck_size - 28u) + pad);
            if (rc != HZ_OK) {
                if (err_out) *err_out = rc;
                return NULL;
            }
        } else if (memcmp(ck_hdr, "fmt ", 4u) == 0) {
            uint8_t fmt_buf[64];
            size_t to_read = (ck_size < 40u) ? (size_t)ck_size : 40u;
            uint16_t tag, channels, block_align, bits;
            uint32_t sample_rate;
            uint8_t sfmt = 0u;
            size_t bps;

            if (ck_size < 16u) {
                if (err_out) *err_out = HZ_ERR_FORMAT;
                return NULL;
            }
            rc = wav_read_exact(io, fmt_buf, to_read);
            if (rc != HZ_OK) {
                if (err_out) *err_out = rc;
                return NULL;
            }
            if ((uint64_t)ck_size > (uint64_t)to_read) {
                rc = wav_skip_bytes(io, (uint64_t)ck_size - (uint64_t)to_read + pad);
                if (rc != HZ_OK) {
                    if (err_out) *err_out = rc;
                    return NULL;
                }
            } else if (pad != 0ULL) {
                rc = wav_skip_bytes(io, pad);
                if (rc != HZ_OK) {
                    if (err_out) *err_out = rc;
                    return NULL;
                }
            }

            tag = hz_rd_u16le(fmt_buf + 0u);
            channels = hz_rd_u16le(fmt_buf + 2u);
            sample_rate = hz_rd_u32le(fmt_buf + 4u);
            block_align = hz_rd_u16le(fmt_buf + 12u);
            bits = hz_rd_u16le(fmt_buf + 14u);

            if (channels == 0u || channels > HZA_MAX_CHANNELS || sample_rate == 0u) {
                if (err_out) *err_out = HZ_ERR_UNSUPPORTED;
                return NULL;
            }

            info.is_extensible = 0;
            info.channel_mask = hza_default_channel_mask(channels);

            if (tag == WAV_TAG_PCM) {
                if (bits == 16u) sfmt = HZA_FMT_PCM16;
                else if (bits == 24u) sfmt = HZA_FMT_PCM24;
                else if (bits == 32u) sfmt = HZA_FMT_PCM32;
                else {
                    if (err_out) *err_out = HZ_ERR_UNSUPPORTED;
                    return NULL;
                }
            } else if (tag == WAV_TAG_IEEE_FLOAT) {
                if (bits == 32u) sfmt = HZA_FMT_FLOAT32;
                else {
                    if (err_out) *err_out = HZ_ERR_UNSUPPORTED;
                    return NULL;
                }
            } else if (tag == WAV_TAG_EXTENSIBLE) {
                uint16_t cb_size;
                uint32_t ch_mask32;
                const uint8_t *guid;
                if (to_read < 40u) {
                    if (err_out) *err_out = HZ_ERR_FORMAT;
                    return NULL;
                }
                cb_size = hz_rd_u16le(fmt_buf + 16u);
                if (cb_size < 22u) {
                    if (err_out) *err_out = HZ_ERR_FORMAT;
                    return NULL;
                }
                ch_mask32 = hz_rd_u32le(fmt_buf + 20u);
                guid = fmt_buf + 24u;
                info.is_extensible = 1;
                if (ch_mask32 != 0u) {
                    info.channel_mask = (uint64_t)ch_mask32;
                }
                if (memcmp(guid, k_guid_pcm, 16u) == 0) {
                    if (bits == 16u) sfmt = HZA_FMT_PCM16;
                    else if (bits == 24u) sfmt = HZA_FMT_PCM24;
                    else if (bits == 32u) sfmt = HZA_FMT_PCM32;
                    else {
                        if (err_out) *err_out = HZ_ERR_UNSUPPORTED;
                        return NULL;
                    }
                } else if (memcmp(guid, k_guid_ieee_float, 16u) == 0) {
                    if (bits == 32u) sfmt = HZA_FMT_FLOAT32;
                    else {
                        if (err_out) *err_out = HZ_ERR_UNSUPPORTED;
                        return NULL;
                    }
                } else {
                    if (err_out) *err_out = HZ_ERR_UNSUPPORTED;
                    return NULL;
                }
            } else {
                if (err_out) *err_out = HZ_ERR_UNSUPPORTED;
                return NULL;
            }

            bps = hza_bytes_per_sample(sfmt);
            if ((size_t)block_align != (size_t)channels * bps) {
                if (err_out) *err_out = HZ_ERR_FORMAT;
                return NULL;
            }

            info.sample_rate = sample_rate;
            info.channels = channels;
            info.sample_fmt = sfmt;
            has_fmt = 1;
        } else if (memcmp(ck_hdr, "data", 4u) == 0) {
            size_t frame_bytes;
            if (!has_fmt) {
                if (err_out) *err_out = HZ_ERR_FORMAT;
                return NULL;
            }
            frame_bytes = (size_t)info.channels * hza_bytes_per_sample(info.sample_fmt);
            if (is_rf64 && ck_size == 0xFFFFFFFFu) {
                if (!has_ds64) {
                    if (err_out) *err_out = HZ_ERR_FORMAT;
                    return NULL;
                }
                info.total_frames = ds64_data_size / (uint64_t)frame_bytes;
            } else if (ck_size == 0xFFFFFFFFu) {
                info.total_frames = HZA_UNKNOWN_FRAMES;
            } else {
                info.total_frames = (uint64_t)ck_size / (uint64_t)frame_bytes;
            }

            r = (hza_wav_reader_t *)calloc(1u, sizeof(hza_wav_reader_t));
            if (!r) {
                if (err_out) *err_out = HZ_ERR_NOMEM;
                return NULL;
            }
            r->io = *io;
            r->info = info;
            r->frame_bytes = frame_bytes;
            r->frames_read = 0ULL;
            if (info_out) {
                *info_out = info;
            }
            return r;
        } else {
            rc = wav_skip_bytes(io, (uint64_t)ck_size + pad);
            if (rc != HZ_OK) {
                if (err_out) *err_out = rc;
                return NULL;
            }
        }
    }
}

int hza_wav_reader_read_frames(
    hza_wav_reader_t *r,
    uint8_t *out_raw,
    uint32_t max_frames,
    uint32_t *out_frames
)
{
    uint64_t want_frames;
    size_t want_bytes;
    size_t got = 0u;

    if (!r || !out_frames || (max_frames > 0u && !out_raw)) {
        return HZ_ERR_PARAM;
    }
    *out_frames = 0u;
    if (max_frames == 0u) {
        return HZ_OK;
    }

    want_frames = (uint64_t)max_frames;
    if (r->info.total_frames != HZA_UNKNOWN_FRAMES) {
        if (r->frames_read >= r->info.total_frames) {
            return HZ_OK;
        }
        if (want_frames > r->info.total_frames - r->frames_read) {
            want_frames = r->info.total_frames - r->frames_read;
        }
    }

    if (want_frames > (uint64_t)(SIZE_MAX / r->frame_bytes)) {
        want_frames = (uint64_t)(SIZE_MAX / r->frame_bytes);
    }
    want_bytes = (size_t)want_frames * r->frame_bytes;

    while (got < want_bytes) {
        size_t n = r->io.read(r->io.ctx, out_raw + got, want_bytes - got);
        if (n == 0u) {
            break;
        }
        got += n;
    }

    {
        uint32_t complete_frames = (uint32_t)(got / r->frame_bytes);
        r->frames_read += (uint64_t)complete_frames;
        *out_frames = complete_frames;
    }
    return HZ_OK;
}

void hza_wav_reader_close(hza_wav_reader_t *r)
{
    free(r);
}

/* ============================================================================
 * WAV / WAVE_FORMAT_EXTENSIBLE / RF64 Streaming Writer
 * ============================================================================ */

struct hza_wav_writer {
    hza_io_t io;
    uint32_t sample_rate;
    uint16_t channels;
    uint8_t sample_fmt;
    uint64_t channel_mask;
    size_t frame_bytes;
    uint64_t start_offset;
    uint64_t ds64_offset; /* offset of JUNK/ds64 chunk if present */
    uint64_t data_hdr_offset;
    uint64_t header_total_bytes;
    uint64_t frames_written;
    int seekable;
    int has_junk_or_ds64;
    int is_rf64;
    int is_extensible;
    int finished;
};

static void wav_build_fmt_chunk(
    uint8_t *dst,
    uint32_t sample_rate,
    uint16_t channels,
    uint8_t sample_fmt,
    uint64_t channel_mask,
    int is_extensible,
    size_t *out_len
)
{
    size_t bps = hza_bytes_per_sample(sample_fmt);
    uint16_t block_align = (uint16_t)((size_t)channels * bps);
    uint32_t byte_rate = sample_rate * (uint32_t)block_align;
    uint16_t bits = (uint16_t)(bps * 8u);

    memcpy(dst, "fmt ", 4u);
    if (!is_extensible) {
        uint16_t tag = (sample_fmt == HZA_FMT_FLOAT32) ? WAV_TAG_IEEE_FLOAT : WAV_TAG_PCM;
        hz_wr_u32le(dst + 4u, 16u);
        hz_wr_u16le(dst + 8u, tag);
        hz_wr_u16le(dst + 10u, channels);
        hz_wr_u32le(dst + 12u, sample_rate);
        hz_wr_u32le(dst + 16u, byte_rate);
        hz_wr_u16le(dst + 20u, block_align);
        hz_wr_u16le(dst + 22u, bits);
        *out_len = 24u;
    } else {
        const uint8_t *guid = (sample_fmt == HZA_FMT_FLOAT32) ? k_guid_ieee_float : k_guid_pcm;
        hz_wr_u32le(dst + 4u, 40u);
        hz_wr_u16le(dst + 8u, WAV_TAG_EXTENSIBLE);
        hz_wr_u16le(dst + 10u, channels);
        hz_wr_u32le(dst + 12u, sample_rate);
        hz_wr_u32le(dst + 16u, byte_rate);
        hz_wr_u16le(dst + 20u, block_align);
        hz_wr_u16le(dst + 22u, bits);
        hz_wr_u16le(dst + 24u, 22u);
        hz_wr_u16le(dst + 26u, bits);
        hz_wr_u32le(dst + 28u, (uint32_t)(channel_mask & 0xFFFFFFFFULL));
        memcpy(dst + 32u, guid, 16u);
        *out_len = 48u;
    }
}

hza_wav_writer_t *hza_wav_writer_open(
    const hza_io_t *io,
    uint32_t sample_rate,
    uint16_t channels,
    uint8_t sample_fmt,
    uint64_t expected_frames,
    uint64_t channel_mask,
    int *err_out
)
{
    size_t bps;
    size_t frame_bytes;
    int seekable;
    uint64_t start_off = 0ULL;
    uint64_t expected_data_bytes = 0ULL;
    int use_rf64 = 0;
    int use_junk = 0;
    int is_extensible;
    uint8_t hdr[128];
    size_t pos = 0u;
    size_t fmt_len = 0u;
    uint64_t ds64_off = 0ULL;
    uint64_t data_hdr_off;
    hza_wav_writer_t *w;
    int rc;

    if (err_out) {
        *err_out = HZ_OK;
    }
    bps = hza_bytes_per_sample(sample_fmt);
    if (!io || !io->write || bps == 0u || channels == 0u || channels > HZA_MAX_CHANNELS || sample_rate == 0u) {
        if (err_out) *err_out = HZ_ERR_PARAM;
        return NULL;
    }
    frame_bytes = (size_t)channels * bps;
    seekable = (io->seek != NULL && io->tell != NULL);
    if (seekable) {
        if (io->tell(io->ctx, &start_off) != HZ_OK) {
            seekable = 0;
            start_off = 0ULL;
        }
    }

    if (channel_mask == 0ULL) {
        channel_mask = hza_default_channel_mask(channels);
    }
    is_extensible = (channels > 2u);

    if (expected_frames != HZA_UNKNOWN_FRAMES) {
        if (expected_frames <= (UINT64_MAX / (uint64_t)frame_bytes)) {
            expected_data_bytes = expected_frames * (uint64_t)frame_bytes;
        } else {
            if (err_out) *err_out = HZ_ERR_PARAM;
            return NULL;
        }
        if (expected_data_bytes > 0xFFFFFF00ULL) {
            use_rf64 = 1;
        }
    } else if (seekable) {
        /* Reserve a 28-byte JUNK chunk so we can upgrade to RF64+ds64 if >4 GB */
        use_junk = 1;
    }

    /* 1. RIFF / RF64 header (12 bytes) */
    memcpy(hdr + pos, use_rf64 ? "RF64" : "RIFF", 4u);
    pos += 4u;
    hz_wr_u32le(hdr + pos, 0xFFFFFFFFu); /* patched below if known & <= 4 GB */
    pos += 4u;
    memcpy(hdr + pos, "WAVE", 4u);
    pos += 4u;

    /* 2. Optional ds64 / JUNK chunk (36 bytes = 8 header + 28 body) */
    if (use_rf64 || use_junk) {
        ds64_off = start_off + (uint64_t)pos;
        memcpy(hdr + pos, use_rf64 ? "ds64" : "JUNK", 4u);
        pos += 4u;
        hz_wr_u32le(hdr + pos, 28u);
        pos += 4u;
        memset(hdr + pos, 0, 28u);
        if (use_rf64) {
            uint64_t riff_body;
            uint64_t pad_byte = expected_data_bytes & 1ULL;
            /* Total bytes after 8B RF64 header: 4(WAVE) + 36(ds64) + fmt_len + 8(data) + data + pad */
            size_t tmp_fmt = is_extensible ? 48u : 24u;
            riff_body = 4ULL + 36ULL + (uint64_t)tmp_fmt + 8ULL + expected_data_bytes + pad_byte;
            hz_wr_u64le(hdr + pos + 0u, riff_body);
            hz_wr_u64le(hdr + pos + 8u, expected_data_bytes);
            hz_wr_u64le(hdr + pos + 16u, expected_frames);
            hz_wr_u32le(hdr + pos + 24u, 0u);
        }
        pos += 28u;
    }

    /* 3. fmt chunk (24 or 48 bytes) */
    wav_build_fmt_chunk(hdr + pos, sample_rate, channels, sample_fmt, channel_mask, is_extensible, &fmt_len);
    pos += fmt_len;

    /* 4. data chunk header (8 bytes) */
    data_hdr_off = start_off + (uint64_t)pos;
    memcpy(hdr + pos, "data", 4u);
    pos += 4u;
    if (!use_rf64 && expected_frames != HZA_UNKNOWN_FRAMES) {
        uint64_t pad_byte = expected_data_bytes & 1ULL;
        uint64_t riff_sz = (uint64_t)(pos + 4u - 8u) + expected_data_bytes + pad_byte;
        hz_wr_u32le(hdr + 4u, (uint32_t)riff_sz);
        hz_wr_u32le(hdr + pos, (uint32_t)expected_data_bytes);
    } else {
        hz_wr_u32le(hdr + pos, 0xFFFFFFFFu);
    }
    pos += 4u;

    rc = wav_write_exact(io, hdr, pos);
    if (rc != HZ_OK) {
        if (err_out) *err_out = rc;
        return NULL;
    }

    w = (hza_wav_writer_t *)calloc(1u, sizeof(hza_wav_writer_t));
    if (!w) {
        if (err_out) *err_out = HZ_ERR_NOMEM;
        return NULL;
    }
    w->io = *io;
    w->sample_rate = sample_rate;
    w->channels = channels;
    w->sample_fmt = sample_fmt;
    w->channel_mask = channel_mask;
    w->frame_bytes = frame_bytes;
    w->start_offset = start_off;
    w->ds64_offset = ds64_off;
    w->data_hdr_offset = data_hdr_off;
    w->header_total_bytes = (uint64_t)pos;
    w->frames_written = 0ULL;
    w->seekable = seekable;
    w->has_junk_or_ds64 = (use_rf64 || use_junk);
    w->is_rf64 = use_rf64;
    w->is_extensible = is_extensible;
    w->finished = 0;
    return w;
}

int hza_wav_writer_write_frames(
    hza_wav_writer_t *w,
    const uint8_t *raw_bytes,
    uint32_t n_frames
)
{
    size_t n_bytes;
    int rc;
    if (!w || w->finished || (n_frames > 0u && !raw_bytes)) {
        return HZ_ERR_PARAM;
    }
    if (n_frames == 0u) {
        return HZ_OK;
    }
    if ((size_t)n_frames > SIZE_MAX / w->frame_bytes) {
        return HZ_ERR_PARAM;
    }
    n_bytes = (size_t)n_frames * w->frame_bytes;
    rc = wav_write_exact(&w->io, raw_bytes, n_bytes);
    if (rc != HZ_OK) {
        return rc;
    }
    w->frames_written += (uint64_t)n_frames;
    return HZ_OK;
}

int hza_wav_writer_finish(hza_wav_writer_t *w)
{
    uint64_t data_bytes;
    uint64_t pad_byte;
    int rc = HZ_OK;

    if (!w) {
        return HZ_ERR_PARAM;
    }
    if (w->finished) {
        return HZ_OK;
    }
    w->finished = 1;

    data_bytes = w->frames_written * (uint64_t)w->frame_bytes;
    pad_byte = data_bytes & 1ULL;
    if (pad_byte != 0ULL) {
        uint8_t zero = 0u;
        rc = wav_write_exact(&w->io, &zero, 1u);
        if (rc != HZ_OK) {
            return rc;
        }
    }

    if (!w->seekable) {
        return HZ_OK;
    }

    {
        uint64_t end_off = 0ULL;
        uint64_t riff_body = (w->header_total_bytes - 8ULL) + data_bytes + pad_byte;
        int need_rf64 = (w->is_rf64 || data_bytes > 0xFFFFFF00ULL || riff_body > 0xFFFFFF00ULL);

        if (w->io.tell(w->io.ctx, &end_off) != HZ_OK) {
            return HZ_ERR_IO;
        }

        if (need_rf64) {
            uint8_t top[8];
            uint8_t ds[36];
            uint8_t dsz[4];
            if (!w->has_junk_or_ds64) {
                return HZ_ERR_UNSUPPORTED;
            }
            memcpy(top, "RF64", 4u);
            hz_wr_u32le(top + 4u, 0xFFFFFFFFu);
            rc = w->io.seek(w->io.ctx, w->start_offset);
            if (rc != HZ_OK) return rc;
            rc = wav_write_exact(&w->io, top, 8u);
            if (rc != HZ_OK) return rc;

            memcpy(ds, "ds64", 4u);
            hz_wr_u32le(ds + 4u, 28u);
            hz_wr_u64le(ds + 8u, riff_body);
            hz_wr_u64le(ds + 16u, data_bytes);
            hz_wr_u64le(ds + 24u, w->frames_written);
            hz_wr_u32le(ds + 32u, 0u);
            rc = w->io.seek(w->io.ctx, w->ds64_offset);
            if (rc != HZ_OK) return rc;
            rc = wav_write_exact(&w->io, ds, 36u);
            if (rc != HZ_OK) return rc;

            hz_wr_u32le(dsz, 0xFFFFFFFFu);
            rc = w->io.seek(w->io.ctx, w->data_hdr_offset + 4ULL);
            if (rc != HZ_OK) return rc;
            rc = wav_write_exact(&w->io, dsz, 4u);
            if (rc != HZ_OK) return rc;
        } else {
            uint8_t sz4[4];
            hz_wr_u32le(sz4, (uint32_t)riff_body);
            rc = w->io.seek(w->io.ctx, w->start_offset + 4ULL);
            if (rc != HZ_OK) return rc;
            rc = wav_write_exact(&w->io, sz4, 4u);
            if (rc != HZ_OK) return rc;

            hz_wr_u32le(sz4, (uint32_t)data_bytes);
            rc = w->io.seek(w->io.ctx, w->data_hdr_offset + 4ULL);
            if (rc != HZ_OK) return rc;
            rc = wav_write_exact(&w->io, sz4, 4u);
            if (rc != HZ_OK) return rc;
        }

        (void)w->io.seek(w->io.ctx, end_off);
    }

    return HZ_OK;
}

void hza_wav_writer_close(hza_wav_writer_t *w)
{
    free(w);
}
