/*
 * hza.h - Portable C99 HZ Audio Library (HZA2 universal lossless + HZ1/HZ2 legacy + WAV/RF64)
 *
 * Strictly C99, scalar, zero SIMD/thread/OS requirements, endian-safe,
 * alignment-safe, bounded streaming memory, and bit-exact with reference HZA2/HZ2.
 *
 * Part of libhz (Co-Creator & Orchestrator: Miguel Elias Flores).
 * License: Apache-2.0.
 */
#ifndef HZA_H
#define HZA_H

#include "hz_portable.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Format Constants & Basic Helpers
 * ============================================================================ */

#define HZA_FMT_PCM16   1u
#define HZA_FMT_PCM24   2u
#define HZA_FMT_PCM32   3u
#define HZA_FMT_FLOAT32 4u

#define HZA_MAX_CHANNELS          64u
#define HZA_DEFAULT_BLOCK_FRAMES  32768u
#define HZA_HEADER_BYTES          68u
#define HZA_UNKNOWN_FRAMES        ((uint64_t)0xFFFFFFFFFFFFFFFFULL)

#define HZA_FLAG_HAS_SEEK   (1u << 0)
#define HZA_FLAG_HAS_META   (1u << 1)
#define HZA_FLAG_STREAMING  (1u << 2)

/* Bytes per sample for HZA_FMT_* (0 if invalid). */
size_t hza_bytes_per_sample(uint8_t sample_fmt);

/* Canonical lowercase format name ("pcm16", "pcm24", "pcm32", "float32", or "unknown"). */
const char *hza_fmt_name(uint8_t sample_fmt);

/* Parse format name ("pcm16", "s16le", "pcm24", "s24le", "pcm32", "s32le", "float32", "f32le", "float"). Returns 0 if invalid. */
uint8_t hza_fmt_from_name(const char *name);

/* Default channel mask matching reference HZA2 for 1..64 channels. */
uint64_t hza_default_channel_mask(uint16_t channels);

/* Safe upper bound for compressed HZA0 block buffer capacity (0 on invalid/overflow). */
size_t hza_max_block_compressed_size(
    uint32_t n_frames,
    uint16_t channels,
    uint8_t sample_fmt
);

/* Free memory allocated by hza_*_mem() / hza_hz2_decode_*() functions. */
void hza_free(void *ptr);

/* ============================================================================
 * Block-Level HZA0 Codec API (Bit-Exact Lossless)
 * ============================================================================ */

/* Encode one interleaved audio block into an HZA0 block payload. */
int hza_encode_block(
    const uint8_t *raw_bytes,
    uint32_t n_frames,
    uint16_t channels,
    uint8_t sample_fmt,
    uint32_t sample_rate,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);

/* Decode one HZA0 block payload into interleaved raw little-endian bytes. */
int hza_decode_block(
    const uint8_t *in_buf,
    size_t in_len,
    uint32_t *out_frames,
    uint16_t *out_channels,
    uint8_t *out_sample_fmt,
    uint8_t *out_raw_bytes,
    size_t out_raw_cap,
    size_t *out_raw_len
);

/* ============================================================================
 * Generic 64-bit Stream I/O Abstraction (FILE*, memory, pipes, custom)
 * ============================================================================ */

typedef size_t (*hza_read_fn)(void *ctx, uint8_t *dst, size_t n);
typedef size_t (*hza_write_fn)(void *ctx, const uint8_t *src, size_t n);
typedef int    (*hza_seek_fn)(void *ctx, uint64_t offset);
typedef int    (*hza_tell_fn)(void *ctx, uint64_t *out_offset);

typedef struct {
    void *ctx;
    hza_read_fn  read;
    hza_write_fn write;
    hza_seek_fn  seek; /* NULL if non-seekable (pipes/stdin/stdout) */
    hza_tell_fn  tell; /* NULL if non-seekable */
} hza_io_t;

typedef struct {
    const uint8_t *data;
    size_t size;
    size_t pos;
} hza_mem_reader_t;

typedef struct {
    uint8_t *data;
    size_t size;
    size_t cap;
    size_t pos;
    int err;
} hza_mem_writer_t;

/* Wrap a FILE* stream. Pass seekable=0 for stdin/stdout/pipes, seekable=1 for regular files. */
void hza_io_from_file(hza_io_t *io, FILE *fp, int seekable);

/* Wrap a read-only memory buffer (seekable). */
void hza_io_from_mem_ro(hza_io_t *io, hza_mem_reader_t *mr, const uint8_t *data, size_t size);

/* Dynamic growable memory buffer writer (seekable). */
void hza_mem_writer_init(hza_mem_writer_t *mw);
void hza_mem_writer_free(hza_mem_writer_t *mw);
void hza_io_from_mem_rw(hza_io_t *io, hza_mem_writer_t *mw);

/* ============================================================================
 * HZA2 Container Types, Streaming Writer & Reader (64-bit, Seekable, CRC-32)
 * ============================================================================ */

typedef struct {
    uint16_t version;
    uint8_t  sample_fmt;
    uint8_t  flags;
    uint64_t total_frames;
    uint32_t sample_rate;
    uint16_t channels;
    uint32_t block_frames;
    uint64_t channel_mask;
    uint64_t seek_offset;
    uint64_t meta_offset;
    int      is_legacy_hz2;
} hza_info_t;

typedef struct {
    uint64_t start_frame;
    uint64_t file_offset;
    uint32_t block_frames;
    uint32_t comp_bytes;
} hza_seek_entry_t;

typedef struct {
    double integrated_rms_dbfs;
    double true_peak_dbfs;
    double replaygain_track_gain_db;
} hza_loudness_t;

typedef struct {
    uint64_t total_frames;
    uint64_t blocks;
    uint64_t raw_bytes;
    uint64_t compressed_bytes;
    uint64_t payload_bytes;
    hza_loudness_t loudness;
} hza_encode_stats_t;

typedef struct {
    uint64_t decoded_frames;
    uint64_t decoded_bytes;
    uint64_t blocks_decoded;
    uint64_t blocks_skipped;
    int      seek_used;
} hza_decode_stats_t;

typedef struct hza_writer hza_writer_t;
typedef struct hza_reader hza_reader_t;

/* Streaming HZA2 Writer (bounded memory: buffers 1 block at a time). */
hza_writer_t *hza_writer_open(
    const hza_io_t *io,
    uint32_t sample_rate,
    uint16_t channels,
    uint8_t sample_fmt,
    uint32_t block_frames,
    uint64_t channel_mask,
    int *err_out
);

/* Optional raw JSON object string for HZAM "tags" (e.g. "{\"title\":\"Song\"}"). */
int hza_writer_set_tags_json(hza_writer_t *w, const char *tags_json_obj);

/* Optional raw JSON object string for HZAM "source_info". */
int hza_writer_set_source_info_json(hza_writer_t *w, const char *source_info_json_obj);

/* Feed interleaved raw PCM/float32 frames into the HZA2 stream. */
int hza_writer_write_frames(
    hza_writer_t *w,
    const uint8_t *raw_bytes,
    uint64_t n_frames
);

/* Flush final partial block, emit HZAM + HZAI chunks, and patch header if seekable. */
int hza_writer_finish(hza_writer_t *w, hza_encode_stats_t *stats_out);

/* Free writer resources (safe to pass NULL). */
void hza_writer_close(hza_writer_t *w);

/* Streaming HZA2 / legacy HZ1/HZ2 Reader (auto-detects magic). */
hza_reader_t *hza_reader_open(
    const hza_io_t *io,
    hza_info_t *info_out,
    int *err_out
);

int hza_reader_get_info(const hza_reader_t *r, hza_info_t *info_out);

/* Return pointer to HZAM UTF-8 JSON bytes (owned by reader; NULL/0 if absent). */
int hza_reader_get_meta_json(const hza_reader_t *r, const char **json_out, size_t *len_out);

/* Return pointer to HZAI seek table entries (owned by reader; NULL/0 if absent). */
int hza_reader_get_seek_table(
    const hza_reader_t *r,
    const hza_seek_entry_t **entries_out,
    size_t *count_out
);

/* Seek to target_frame (uses HZAI seek table on seekable HZA2 streams). */
int hza_reader_seek_frame(hza_reader_t *r, uint64_t target_frame);

/*
 * Iterate decoded blocks one by one.
 * On EOF, returns HZ_OK with *out_frames = 0 and *out_bytes = 0.
 * If out_raw == NULL or out_cap is too small, returns HZ_ERR_TRUNC and sets *out_bytes to required size.
 */
int hza_reader_read_block(
    hza_reader_t *r,
    uint8_t *out_raw,
    size_t out_cap,
    uint64_t *out_start_frame,
    uint32_t *out_frames,
    size_t *out_bytes
);

/* Read up to max_frames decoded interleaved frames starting from current frame position. */
int hza_reader_read_frames(
    hza_reader_t *r,
    uint8_t *out_raw,
    uint32_t max_frames,
    uint32_t *out_frames
);

/* Verify strict CRC-32 and lossless decoding of every chunk in the stream. */
int hza_reader_verify_all(hza_reader_t *r, hza_decode_stats_t *stats_out);

/* Free reader resources (safe to pass NULL). */
void hza_reader_close(hza_reader_t *r);

/* ============================================================================
 * One-Shot Memory Helpers (for embedded HZAT/HZAU tracks in .hzv)
 * ============================================================================ */

/* Encode raw interleaved bytes in memory to a complete HZA2 stream. Free *out_hza with hza_free(). */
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
);

/*
 * Decode an HZA2 or legacy HZ1/HZ2 stream in memory to raw interleaved bytes.
 * Pass start_frame=0, max_frames=0 to decode the entire stream.
 * Free *out_raw with hza_free().
 */
int hza_decode_mem(
    const uint8_t *hza_bytes,
    size_t hza_len,
    uint64_t start_frame,
    uint64_t max_frames,
    uint8_t **out_raw,
    size_t *out_raw_len,
    hza_info_t *info_out
);

/* ============================================================================
 * Legacy HZ1 / HZ2 Bit-Exact Decoder API (Pure Scalar C99)
 * ============================================================================ */

/* Verify bit-exact IEEE-754 double Levinson-Durbin arithmetic (returns HZ_OK on pass). */
int hza_hz2_selftest(void);

/* Decode legacy HZ1/HZ2 buffer to interleaved int16_t PCM. Free *out_pcm with hza_free(). */
int hza_hz2_decode_pcm16_mem(
    const uint8_t *hz_buf,
    size_t hz_len,
    int16_t **out_pcm,
    size_t *out_frames,
    int *out_channels,
    uint32_t *out_rate
);

/* Decode legacy HZ1/HZ2 buffer to exact original WAV bytes (verifies HZ2 CRC-32). Free with hza_free(). */
int hza_hz2_decode_wav_mem(
    const uint8_t *hz_buf,
    size_t hz_len,
    uint8_t **out_wav,
    size_t *out_wav_len
);

/* ============================================================================
 * WAV / WAVE_FORMAT_EXTENSIBLE / RF64 (>4 GB) Streaming Reader & Writer
 * ============================================================================ */

typedef struct {
    uint32_t sample_rate;
    uint16_t channels;
    uint8_t  sample_fmt;
    uint64_t total_frames;
    uint64_t channel_mask;
    int      is_rf64;
    int      is_extensible;
} hza_wav_info_t;

typedef struct hza_wav_reader hza_wav_reader_t;
typedef struct hza_wav_writer hza_wav_writer_t;

hza_wav_reader_t *hza_wav_reader_open(
    const hza_io_t *io,
    hza_wav_info_t *info_out,
    int *err_out
);

int hza_wav_reader_read_frames(
    hza_wav_reader_t *r,
    uint8_t *out_raw,
    uint32_t max_frames,
    uint32_t *out_frames
);

void hza_wav_reader_close(hza_wav_reader_t *r);

/*
 * Open WAV/RF64 streaming writer.
 * Pass expected_frames = HZA_UNKNOWN_FRAMES if unknown (will patch on finish if seekable,
 * automatically upgrading RIFF+JUNK to RF64+ds64 if data exceeds 4 GB).
 */
hza_wav_writer_t *hza_wav_writer_open(
    const hza_io_t *io,
    uint32_t sample_rate,
    uint16_t channels,
    uint8_t sample_fmt,
    uint64_t expected_frames,
    uint64_t channel_mask,
    int *err_out
);

int hza_wav_writer_write_frames(
    hza_wav_writer_t *w,
    const uint8_t *raw_bytes,
    uint32_t n_frames
);

int hza_wav_writer_finish(hza_wav_writer_t *w);
void hza_wav_writer_close(hza_wav_writer_t *w);

/* ============================================================================
 * High-Level Streaming Pipelines (for CLI `hz audio encode|decode|verify|info`)
 * ============================================================================ */

/* Stream WAV/RF64 -> HZA2 with bounded memory. Pass block_frames=0 for default (32768). */
int hza_encode_wav_to_hza(
    const hza_io_t *wav_in,
    const hza_io_t *hza_out,
    uint32_t block_frames,
    const char *tags_json,
    hza_encode_stats_t *stats_out
);

/* Stream HZA2/HZ2 -> WAV/RF64 with optional ss_sec >= 0 and duration_sec (<0 = full). */
int hza_decode_hza_to_wav(
    const hza_io_t *hza_in,
    const hza_io_t *wav_out,
    double ss_sec,
    double duration_sec,
    hza_info_t *info_out,
    hza_decode_stats_t *stats_out
);

/* Stream HZA2/HZ2 -> raw interleaved bytes (or NULL raw_out for verify/hash). */
int hza_decode_hza_to_raw(
    const hza_io_t *hza_in,
    const hza_io_t *raw_out,
    double ss_sec,
    double duration_sec,
    hza_info_t *info_out,
    hza_decode_stats_t *stats_out
);

/* Verify all chunks (CRC-32 + lossless decode) of an HZA2 or legacy HZ2 stream. */
int hza_verify_stream(
    const hza_io_t *hza_in,
    hza_info_t *info_out,
    hza_decode_stats_t *stats_out
);

/* Built-in audio subsystem self-test (returns HZ_OK on pass). */
int hza_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* HZA_H */
