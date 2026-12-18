/*
 * hz2_mem.c - Puente C11 en memoria hacia el codec lossless HZ2 (hechizo).
 * Preserva bit-a-bit la cadena exacta de filtros.c + rango.c + codec.c y su CRC-32.
 */
#pragma STDC FP_CONTRACT OFF

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  define HZV_EXPORT __declspec(dllexport)
#else
#  define HZV_EXPORT
#endif

#include "hz2_codec_core.inc"
#include "hz2_mem.h"

static volatile int g_hz2_ready = 0;

static int hz2_ensure_init(void)
{
    if (!g_hz2_ready) {
        if (!filtros_autoprueba())
            return HZ_ERR_COMPILACION;
        rango_iniciar_tablas();
        filtros_iniciar();
        g_hz2_ready = 1;
    }
    return HZ_OK;
}

static void write_le16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void write_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

HZV_EXPORT void hz2_free(void *ptr)
{
    free(ptr);
}

HZV_EXPORT int hz2_encode_pcm16_mem(
    const int16_t *pcm,
    size_t frames,
    int channels,
    uint32_t sample_rate,
    uint8_t **out_buf,
    size_t *out_len
)
{
    if (!pcm || !out_buf || !out_len || (channels != 1 && channels != 2) || sample_rate == 0)
        return HZ_ERR_PARAMETROS;
    *out_buf = NULL;
    *out_len = 0;

    int init_r = hz2_ensure_init();
    if (init_r != HZ_OK)
        return init_r;

    size_t data_bytes = frames * (size_t)channels * 2u;
    if (data_bytes > 0xFFFFFFFFu - 36u)
        return HZ_ERR_PARAMETROS;

    size_t wav_len = 44u + data_bytes;
    uint8_t *wav = (uint8_t *)malloc(wav_len);
    if (!wav)
        return HZ_ERR_MEMORIA;

    memcpy(wav + 0, "RIFF", 4);
    write_le32(wav + 4, (uint32_t)(wav_len - 8u));
    memcpy(wav + 8, "WAVEfmt ", 8);
    write_le32(wav + 16, 16u);
    write_le16(wav + 20, 1u); /* PCM */
    write_le16(wav + 22, (uint16_t)channels);
    write_le32(wav + 24, sample_rate);
    uint32_t byte_rate = sample_rate * (uint32_t)channels * 2u;
    write_le32(wav + 28, byte_rate);
    write_le16(wav + 32, (uint16_t)(channels * 2));
    write_le16(wav + 34, 16u);
    memcpy(wav + 36, "data", 4);
    write_le32(wav + 40, (uint32_t)data_bytes);

    /* Little-endian x86_64: copia directa o empaquetado portable si hiciera falta */
    for (size_t i = 0; i < frames * (size_t)channels; i++) {
        write_le16(wav + 44u + i * 2u, (uint16_t)pcm[i]);
    }

    Bytes salida = {0};
    int crudo = 0;
    int r = codificar(wav, wav_len, &salida, &crudo);
    if (r == HZ_ERR_MEMORIA && hilos_permitidos() > 1) {
        bytes_liberar(&salida);
        memset(&salida, 0, sizeof salida);
        hilos_limitar_a_uno();
        r = codificar(wav, wav_len, &salida, &crudo);
    }
    if (!r)
        r = convertir_a_hz2(&salida, wav, wav_len);

    free(wav);
    if (r) {
        bytes_liberar(&salida);
        return r;
    }

    *out_buf = salida.datos;
    *out_len = salida.largo;
    return HZ_OK;
}

HZV_EXPORT int hz2_decode_pcm16_mem(
    const uint8_t *hz_buf,
    size_t hz_len,
    int16_t **out_pcm,
    size_t *out_frames,
    int *out_channels,
    uint32_t *out_rate
)
{
    if (!hz_buf || !out_pcm || !out_frames || !out_channels || !out_rate)
        return HZ_ERR_PARAMETROS;
    *out_pcm = NULL;
    *out_frames = 0;
    *out_channels = 0;
    *out_rate = 0;

    int init_r = hz2_ensure_init();
    if (init_r != HZ_OK)
        return init_r;

    Bytes wav_out = {0};
    int r = decodificar(hz_buf, hz_len, &wav_out);
    if (r) {
        bytes_liberar(&wav_out);
        return r;
    }

    int canales = 0;
    size_t inicio = 0, cuadros = 0;
    if (!leer_wav(wav_out.datos, wav_out.largo, &canales, &inicio, &cuadros)) {
        bytes_liberar(&wav_out);
        return HZ_ERR_DANADO;
    }

    /* Extraer sample_rate del chunk fmt */
    uint32_t rate = 44100u;
    size_t pos = 12;
    while (pos + 8 <= wav_out.largo) {
        uint32_t sz = lee32(wav_out.datos + pos + 4);
        if (!memcmp(wav_out.datos + pos, "fmt ", 4) && pos + 16 <= wav_out.largo) {
            rate = lee32(wav_out.datos + pos + 12);
            break;
        }
        pos = pos + 8 + sz + (sz & 1u);
    }

    size_t n_samp = cuadros * (size_t)canales;
    int16_t *pcm = (int16_t *)malloc((n_samp ? n_samp : 1u) * sizeof(int16_t));
    if (!pcm) {
        bytes_liberar(&wav_out);
        return HZ_ERR_MEMORIA;
    }
    for (size_t i = 0; i < n_samp; i++) {
        uint32_t lo = wav_out.datos[inicio + 2u * i];
        uint32_t hi = wav_out.datos[inicio + 2u * i + 1u];
        pcm[i] = (int16_t)(uint16_t)(lo | (hi << 8));
    }

    bytes_liberar(&wav_out);
    *out_pcm = pcm;
    *out_frames = cuadros;
    *out_channels = canales;
    *out_rate = rate;
    return HZ_OK;
}
