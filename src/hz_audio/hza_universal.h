/*
 * hza_universal.h - HZA2 Universal Lossless Audio Codec (C11, CPU-only, Portable)
 *
 * Part of HZV v2.0 (Co-Creator & Orchestrator: Miguel Elias Flores).
 * License: Apache-2.0.
 *
 * Supports bit-exact (SHA-256 identical) compression and decompression for:
 *   - Sample formats: PCM16 (s16le), PCM24 (s24le), PCM32 (s32le), FLOAT32 (f32le)
 *   - Channels: 1..64 (mono, stereo, 2.1, 5.1, 7.1, arbitrary N-channel)
 *   - Adaptive reversible Mid/Side lifting in int64_t
 *   - Wasted LSB detection, Fixed (0..4) + Levinson-Durbin LPC (1..12) predictors
 *   - Partitioned Golomb-Rice entropy coding with escape + WavPack-style Float32 F1/F2
 *   - IEEE 802.3 CRC-32
 */
#ifndef HZA_UNIVERSAL_H
#define HZA_UNIVERSAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  define HZA_EXPORT __declspec(dllexport)
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define HZA_EXPORT __attribute__((visibility("default")))
#  else
#    define HZA_EXPORT
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HZA_FMT_PCM16   1u
#define HZA_FMT_PCM24   2u
#define HZA_FMT_PCM32   3u
#define HZA_FMT_FLOAT32 4u

#define HZA_MAX_CHANNELS 64u

#define HZA_OK            0
#define HZA_ERR_PARAM    -1
#define HZA_ERR_MEM      -2
#define HZA_ERR_CORRUPT  -3
#define HZA_ERR_CAP      -4
#define HZA_ERR_CRC      -5
#define HZA_ERR_UNSUP    -6

/* IEEE 802.3 CRC-32 (polynomial 0xEDB88320, thread-safe static table). */
HZA_EXPORT uint32_t hza_crc32_c11(const uint8_t *data, size_t len);

/* Bytes per sample for HZA_FMT_* (0 if invalid). */
HZA_EXPORT size_t hza_bytes_per_sample(uint8_t sample_fmt);

/* Safe upper bound for compressed block output buffer capacity. */
HZA_EXPORT size_t hza_max_block_compressed_size(
    uint32_t n_frames,
    uint16_t channels,
    uint8_t sample_fmt
);

/* Compress one interleaved audio block losslessly (bit-exact). */
HZA_EXPORT int hza_encode_block_c11(
    const uint8_t *raw_bytes,
    uint32_t n_frames,
    uint16_t channels,
    uint8_t sample_fmt,
    uint32_t sample_rate,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);

/* Decompress one HZA block to interleaved raw bytes (bit-exact). */
HZA_EXPORT int hza_decode_block_c11(
    const uint8_t *in_buf,
    size_t in_len,
    uint32_t *out_frames,
    uint16_t *out_channels,
    uint8_t *out_sample_fmt,
    uint8_t *out_raw_bytes,
    size_t out_raw_cap,
    size_t *out_raw_len
);

#ifdef __cplusplus
}
#endif

#endif /* HZA_UNIVERSAL_H */
