#ifndef HZ2_MEM_H
#define HZ2_MEM_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  define HZ2_EXPORT __declspec(dllexport)
#else
#  define HZ2_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Codifica PCM16 intercalado en memoria usando HZ2 lossless (con CRC-32 IEEE 802.3).
   Devuelve 0 (HZ_OK) si tuvo exito. Liberar *out_buf con hz2_free(). */
HZ2_EXPORT int hz2_encode_pcm16_mem(
    const int16_t *pcm,
    size_t frames,
    int channels,
    uint32_t sample_rate,
    uint8_t **out_buf,
    size_t *out_len
);

/* Decodifica un flujo HZ1/HZ2 desde memoria y verifica estrictamente el CRC-32 si es HZ2.
   Devuelve 0 (HZ_OK) si tuvo exito. Liberar *out_pcm con hz2_free(). */
HZ2_EXPORT int hz2_decode_pcm16_mem(
    const uint8_t *hz_buf,
    size_t hz_len,
    int16_t **out_pcm,
    size_t *out_frames,
    int *out_channels,
    uint32_t *out_rate
);

HZ2_EXPORT void hz2_free(void *ptr);

#ifdef __cplusplus
}
#endif

#endif
