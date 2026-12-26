/*
 * hzv.h - Portable C99 public API for HZ Video (.hzv container + Mode L + Mode V + Y4M)
 *
 * Pure C99, scalar, bit-exact across architectures, endian-safe, zero mandatory
 * SIMD/threads/GPU/ffmpeg dependencies.
 *
 * License: Apache-2.0
 */
#ifndef HZV_H
#define HZV_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "hz_portable.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Container constants, modes, pixel formats, flags
 * ============================================================================ */

#define HZV_HEADER_BYTES 52u

/* Codec modes stored in HZV1 header byte 5 */
#define HZV_MODE_L11 1u /* v1.1 lossless YUV420p (chunk HZLG) */
#define HZV_MODE_V11 2u /* v1.1 VIDA lossy (chunk HZVG) */
#define HZV_MODE_V12 3u /* v1.2 VIDA lossy 6-tier range coder (chunk HZV2) */
#define HZV_MODE_V20 4u /* v2.0 VIDA universal 8/10-bit 420/422/444 (chunk HZV3) */
#define HZV_MODE_L20 5u /* v2.0 lossless universal 8/10-bit 420/422/444 (chunk HZL2) */
#define HZV_MODE_VHALF 128u /* Experimental 8-bit 4:2:0, half-sample MVs (HZVH) */

/* Pixel format IDs stored in HZV1 header byte 6 */
#define HZV_PIX_YUV420P     0u
#define HZV_PIX_YUV422P     1u
#define HZV_PIX_YUV444P     2u
#define HZV_PIX_YUV420P10LE 3u

/* Header flags stored in HZV1 header byte 7 */
#define HZV_FLAG_HAS_AUDIO     1u
#define HZV_FLAG_HAS_META      2u
#define HZV_FLAG_HAS_INDEX     4u
#define HZV_FLAG_HAS_SUBTITLES 8u

/* Seek origin constants matching standard SEEK_SET/SEEK_CUR/SEEK_END */
#define HZV_SEEK_SET 0
#define HZV_SEEK_CUR 1
#define HZV_SEEK_END 2

/* ============================================================================
 * Geometry & container info
 * ============================================================================ */

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t chroma_w;
    uint32_t chroma_h;
    uint32_t pad_wy;
    uint32_t pad_hy;
    uint32_t pad_wc;
    uint32_t pad_hc;
    uint32_t bit_depth;    /* 8 or 10 */
    uint32_t bps;          /* 1 or 2 bytes per sample */
    size_t   y_bytes;
    size_t   uv_bytes;
    size_t   frame_bytes;
} hzv_geom_t;

typedef struct {
    uint64_t offset;
    uint64_t first_pts_us;
    uint64_t duration_us;
    uint32_t first_frame;
    uint32_t n_frames;
} hzv_gop_index_entry_t;

typedef struct {
    uint32_t kind;     /* 1=HZAT, 2=HZAU, 3=HZVS */
    uint32_t track_id;
    uint64_t offset;
} hzv_aux_index_entry_t;

typedef struct {
    uint8_t  version;
    uint8_t  mode;
    uint8_t  pix_fmt_id;
    uint8_t  flags;
    uint32_t width;
    uint32_t height;
    uint32_t chroma_w;
    uint32_t chroma_h;
    uint32_t bit_depth;
    uint32_t fps_num;
    uint32_t fps_den;
    uint32_t total_frames;
    uint32_t gop_size;
    uint16_t sample_rate;
    uint16_t channels;
    uint32_t vida_quality;
    uint64_t audio_offset;
    int      is_vfr;
    int      has_index;
    uint32_t n_gops_indexed;
    uint32_t n_aux_indexed;
    size_t   frame_bytes;
} hzv_info_t;

/* Compute exact plane sizes and padded dimensions for a given format. */
int hzv_plane_geometry(uint32_t width, uint32_t height, uint8_t pix_fmt_id, hzv_geom_t *out_geom);

/* Human-readable mode and pix_fmt names. */
const char *hzv_mode_name(uint8_t mode);
const char *hzv_pix_fmt_name(uint8_t pix_fmt_id);

/* ============================================================================
 * Streaming I/O callbacks (FILE*, memory, pipes, wasm32-wasi)
 * ============================================================================ */

typedef size_t  (*hzv_read_fn)(void *ctx, uint8_t *buf, size_t nbytes);
typedef size_t  (*hzv_write_fn)(void *ctx, const uint8_t *buf, size_t nbytes);
typedef int     (*hzv_seek_fn)(void *ctx, int64_t offset, int whence);
typedef int64_t (*hzv_tell_fn)(void *ctx);

typedef struct {
    void        *ctx;
    hzv_read_fn  read;
    hzv_write_fn write;
    hzv_seek_fn  seek;
    hzv_tell_fn  tell;
    int          seekable;
} hzv_io_t;

/* ============================================================================
 * Streaming SHA-256 helper (portable C99, for bit-exact verification)
 * ============================================================================ */

typedef struct {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t  buf[64];
    size_t   buflen;
} hzv_sha256_t;

void hzv_sha256_init(hzv_sha256_t *ctx);
void hzv_sha256_update(hzv_sha256_t *ctx, const uint8_t *data, size_t len);
void hzv_sha256_final(hzv_sha256_t *ctx, uint8_t out_digest[32]);
void hzv_sha256_hex(const uint8_t digest[32], char out_hex[65]);

/* ============================================================================
 * YUV4MPEG2 (.y4m) Reader / Writer (C420, C422, C444, C420p10, any WxH)
 * ============================================================================ */

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t fps_num;
    uint32_t fps_den;
    uint8_t  pix_fmt_id;
    size_t   frame_bytes;
} hzv_y4m_info_t;

typedef struct hzv_y4m_reader hzv_y4m_reader_t;
typedef struct hzv_y4m_writer hzv_y4m_writer_t;

int  hzv_y4m_reader_open_fp(FILE *fp, int close_on_free, hzv_y4m_info_t *out_info, hzv_y4m_reader_t **out_r);
int  hzv_y4m_reader_open_file(const char *path, hzv_y4m_info_t *out_info, hzv_y4m_reader_t **out_r);
/* Returns 1 if a frame was read, 0 on clean EOF, < 0 on error. */
int  hzv_y4m_reader_read_frame(hzv_y4m_reader_t *r, uint8_t *out_raw_frame, size_t out_cap);
void hzv_y4m_reader_close(hzv_y4m_reader_t *r);

int  hzv_y4m_writer_open_fp(FILE *fp, int close_on_free, const hzv_y4m_info_t *info, hzv_y4m_writer_t **out_w);
int  hzv_y4m_writer_open_file(const char *path, const hzv_y4m_info_t *info, hzv_y4m_writer_t **out_w);
int  hzv_y4m_writer_write_frame(hzv_y4m_writer_t *w, const uint8_t *raw_frame, size_t frame_bytes);
void hzv_y4m_writer_close(hzv_y4m_writer_t *w);

/* ============================================================================
 * Streaming HZV Decoder
 * ============================================================================ */

typedef struct hzv_decoder hzv_decoder_t;

int  hzv_decoder_open_io(const hzv_io_t *io, hzv_decoder_t **out_dec);
int  hzv_decoder_open_file(const char *path, hzv_decoder_t **out_dec);
int  hzv_decoder_get_info(const hzv_decoder_t *dec, hzv_info_t *out_info);
int  hzv_decoder_get_meta_json(const hzv_decoder_t *dec, const char **out_json, size_t *out_len);

/* Set time window in microseconds. start_us < 0 means from beginning; end_us < 0 means to EOF.
 * Uses HZVI/HZVF index when seekable and present. */
int  hzv_decoder_seek_us(hzv_decoder_t *dec, int64_t start_us, int64_t end_us);

/* Decode next frame in canonical planar raw byte order (LE for 10-bit).
 * Returns 1 if frame produced, 0 on clean EOF, < 0 on error (CRC/format/trunc). */
int  hzv_decoder_read_frame(hzv_decoder_t *dec, uint8_t *out_raw_frame, size_t out_cap, int64_t *out_pts_us);

/* Read an embedded audio track raw chunk payload (HZAT -> HZA2 blob, HZAU -> HZ2 blob).
 * Caller must free(*out_blob). out_is_hza2 receives 1 for HZAT/HZA2, 0 for HZAU/HZ2. */
int  hzv_decoder_read_audio_track(
    hzv_decoder_t *dec,
    uint32_t track_index,
    uint8_t **out_blob,
    size_t *out_len,
    int *out_is_hza2
);

void hzv_decoder_close(hzv_decoder_t *dec);

/* ============================================================================
 * Streaming HZV Encoder (Mode L HZL2/HZLG and Mode V HZV3/HZV2)
 * ============================================================================ */

typedef struct {
    uint8_t  mode;         /* L20, V20 (default), L11, V12 or experimental VHALF */
    uint8_t  pix_fmt_id;   /* HZV_PIX_YUV420P..HZV_PIX_YUV420P10LE */
    uint32_t width;
    uint32_t height;
    uint32_t fps_num;      /* 0 (default): inherit Y4M rate; raw encoder uses 30 */
    uint32_t fps_den;      /* default 1; inherited with fps_num for Y4M */
    uint32_t gop_size;     /* 0 -> default (150 for Mode V, 30 for Mode L) */
    uint32_t sub_gop;      /* 0 -> default (15, Mode L internal sub-GOP) */
    uint32_t vida_quality; /* 10..100, 0 -> default (80) */
    int      is_vfr;
    int      n_threads;    /* 0 or 1 -> scalar single-thread; ignored if HZ_NO_THREADS */
    const char *meta_json; /* optional custom HZVM JSON; NULL -> auto-generated */
} hzv_enc_params_t;

typedef struct hzv_encoder hzv_encoder_t;

void hzv_enc_params_default(hzv_enc_params_t *p);
int  hzv_encoder_open_io(const hzv_io_t *io, const hzv_enc_params_t *params, hzv_encoder_t **out_enc);
int  hzv_encoder_open_file(const char *path, const hzv_enc_params_t *params, hzv_encoder_t **out_enc);

/* Feed one raw planar frame (LE for 10-bit). Pass pts_us < 0 for automatic CFR PTS. */
int  hzv_encoder_write_frame(hzv_encoder_t *enc, const uint8_t *raw_frame, size_t frame_bytes, int64_t pts_us);

/* Flush final GOP, write HZVI/HZVF index and patch HZV1 header (when seekable). */
int  hzv_encoder_finish(hzv_encoder_t *enc);
void hzv_encoder_close(hzv_encoder_t *enc);

/* ============================================================================
 * High-level convenience functions for CLI (`hz video ...`)
 * ============================================================================ */

int hzv_file_info(const char *hzv_path, hzv_info_t *out_info);

/* Decode .hzv to .y4m (or "-" for stdout, or NULL to hash-only in streaming).
 * Computes exact SHA-256 over raw planar YUV frames if out_yuv_sha256 != NULL. */
int hzv_decode_to_y4m(
    const char *in_hzv,
    const char *out_y4m,
    double ss_sec,
    double dur_sec,
    int has_ss,
    int has_dur,
    uint8_t out_yuv_sha256[32],
    uint64_t *out_frames
);

/* Encode .y4m (or "-" for stdin) to .hzv (or "-" for stdout).
 * params->width/height/fps/pix_fmt_id are populated from Y4M header if left 0. */
int hzv_encode_from_y4m(
    const char *in_y4m,
    const char *out_hzv,
    const hzv_enc_params_t *params,
    uint64_t *out_frames
);

/* Verify all CRCs and decode every frame in streaming (zero disk output). */
int hzv_verify_file(const char *hzv_path, uint8_t out_yuv_sha256[32], uint64_t *out_frames);

/* Decode embedded audio track from .hzv into a WAV file (requires hza.h when HZV_ENABLE_HZA is set). */
int hzv_extract_audio_to_wav(const char *in_hzv, uint32_t track_index, const char *out_wav);

#ifdef __cplusplus
}
#endif

#endif /* HZV_H */
