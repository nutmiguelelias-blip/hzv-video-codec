/*
 * hzv_bitpack_med.h
 * -----------------
 * Utilidades para HZV:
 *   1. CRC-32 IEEE 802.3 (slicing-by-8).
 *   2. Escritor y lector de bits MSB-first sobre buffers del llamador.
 *   3. Codec lossless por teselas (Modo L) con predictor MED (LOCO-I).
 *
 * Solo C11 estandar. Sin main().
 */
#ifndef HZV_BITPACK_MED_H
#define HZV_BITPACK_MED_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------
 * 1. CRC-32 (0xEDB88320, reflejado, init 0xFFFFFFFF, xorout 0xFFFFFFFF)
 * --------------------------------------------------------------------- */

/* Prepara las tablas del CRC. Es idempotente: llamala una vez al inicio.
 * Si no la llamas, hzv_crc32() la llama en su primer uso (esa primera
 * llamada no es segura entre hilos; en programas con hilos, llama antes). */
void hzv_crc32_init(void);

/* Calcula el CRC-32 de data[0..len-1]. Devuelve 0 si len == 0. */
uint32_t hzv_crc32(const uint8_t *data, size_t len);

/* ---------------------------------------------------------------------
 * 2. Bits MSB-first (el primer bit escrito es el mas significativo del
 *    primer byte). Cada put/get admite de 1 a 32 bits.
 * --------------------------------------------------------------------- */

typedef struct HzvBitWriter {
    uint8_t  *buf;     /* buffer del llamador (no se libera aqui)        */
    size_t    cap;     /* capacidad total en bytes                       */
    size_t    pos;     /* bytes completos ya escritos                    */
    uint64_t  acc;     /* bits pendientes, alineados a la derecha        */
    unsigned  nbits;   /* bits pendientes (siempre < 8 entre llamadas)   */
    int       failed;  /* 1 tras un error (desbordamiento, etc.), pegajoso */
} HzvBitWriter;

void   hzv_bw_init(HzvBitWriter *w, uint8_t *buf, size_t cap);
/* Escribe los 'nbits' bajos de 'value' (1..32). Devuelve 0 o -1. */
int    hzv_bw_put(HzvBitWriter *w, uint32_t value, unsigned nbits);
/* Rellena con ceros hasta el siguiente byte y escribe el ultimo byte. */
int    hzv_bw_flush(HzvBitWriter *w);
/* Bytes completos escritos hasta ahora (tras flush, el total). */
size_t hzv_bw_bytes(const HzvBitWriter *w);

typedef struct HzvBitReader {
    const uint8_t *buf;  /* buffer de entrada del llamador               */
    size_t         len;  /* tamano en bytes                              */
    size_t         pos;  /* siguiente byte a cargar                      */
    uint64_t       acc;  /* bits cargados aun no consumidos              */
    unsigned       nbits;/* cuantos bits hay en acc (< 8 entre llamadas) */
    int            failed;
} HzvBitReader;

void hzv_br_init(HzvBitReader *r, const uint8_t *buf, size_t len);
/* Lee 'nbits' (1..32) y los deja en *out. Devuelve 0 o -1 (sin datos). */
int  hzv_br_get(HzvBitReader *r, unsigned nbits, uint32_t *out);
/* Comprueba el final: no deben sobrar bytes y el relleno debe ser cero.
 * Devuelve 0 si todo esta bien, -1 si no. */
int  hzv_br_finish(const HzvBitReader *r);

/* ---------------------------------------------------------------------
 * 3. Codec lossless Modo L por teselas (un plano de uint8)
 *    Requisitos: width > 0, height > 0, tile_w * tile_h == 256,
 *    width % tile_w == 0, height % tile_h == 0  (p. ej. 16x16 o 32x8).
 * --------------------------------------------------------------------- */

/* Codifica 'cur' en out_buf (capacidad out_cap). 'prev' solo se usa si
 * is_pframe != 0. Escribe en *out_len los bytes usados.
 * Devuelve 0 si todo va bien, -1 si hay error. */
int hzv_lossless_encode_plane(const uint8_t *cur, const uint8_t *prev,
                              int width, int height, int tile_w, int tile_h,
                              int is_pframe, uint8_t *out_buf, size_t out_cap,
                              size_t *out_len);

/* Decodifica in_buf (in_len bytes) en out_cur. 'prev' solo se usa si
 * is_pframe != 0. Devuelve 0 si todo va bien, -1 si el flujo es invalido. */
int hzv_lossless_decode_plane(const uint8_t *in_buf, size_t in_len,
                              const uint8_t *prev, int width, int height,
                              int tile_w, int tile_h, int is_pframe,
                              uint8_t *out_cur);

#ifdef __cplusplus
}
#endif

#endif /* HZV_BITPACK_MED_H */
