/*
 * hzv_bitpack_med.c
 * -----------------
 * Implementacion: CRC-32 slicing-by-8, bits MSB-first y codec Modo L (MED).
 * Solo C11 estandar: stdint.h, stddef.h, string.h (y el propio .h).
 */
#include "hzv_bitpack_med.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* =====================================================================
 * 1. CRC-32 (slicing-by-8)
 * ===================================================================== */

#define HZV_CRC_POLY 0xEDB88320u

/* g_crc_tab[0] es la tabla clasica; g_crc_tab[t] avanza t bytes mas. */
static uint32_t g_crc_tab[8][256];
static int      g_crc_ready = 0;

void hzv_crc32_init(void)
{
    uint32_t i;
    int k;
    int t;

    if (g_crc_ready) {
        return;
    }

    /* Tabla base: un bit a la vez para cada valor de byte. */
    for (i = 0u; i < 256u; i++) {
        uint32_t c = i;
        for (k = 0; k < 8; k++) {
            c = (c & 1u) ? ((c >> 1) ^ HZV_CRC_POLY) : (c >> 1);
        }
        g_crc_tab[0][i] = c;
    }

    /* Tablas extra: el CRC de un byte seguido de t bytes a cero. */
    for (i = 0u; i < 256u; i++) {
        uint32_t c = g_crc_tab[0][i];
        for (t = 1; t < 8; t++) {
            c = (c >> 8) ^ g_crc_tab[0][c & 0xFFu];
            g_crc_tab[t][i] = c;
        }
    }

    g_crc_ready = 1;
}

uint32_t hzv_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;

    if (len == 0u || data == NULL) {
        return 0u;
    }
    if (!g_crc_ready) {
        hzv_crc32_init();
    }

    /* Procesa 8 bytes por vuelta. Los bytes se leen en orden little-endian
     * a mano, asi el resultado no depende de la arquitectura. */
    while (len >= 8u) {
        uint32_t one = (uint32_t)data[0]
                     | ((uint32_t)data[1] << 8)
                     | ((uint32_t)data[2] << 16)
                     | ((uint32_t)data[3] << 24);
        uint32_t two = (uint32_t)data[4]
                     | ((uint32_t)data[5] << 8)
                     | ((uint32_t)data[6] << 16)
                     | ((uint32_t)data[7] << 24);

        one ^= crc;
        crc = g_crc_tab[7][one & 0xFFu]
            ^ g_crc_tab[6][(one >> 8) & 0xFFu]
            ^ g_crc_tab[5][(one >> 16) & 0xFFu]
            ^ g_crc_tab[4][one >> 24]
            ^ g_crc_tab[3][two & 0xFFu]
            ^ g_crc_tab[2][(two >> 8) & 0xFFu]
            ^ g_crc_tab[1][(two >> 16) & 0xFFu]
            ^ g_crc_tab[0][two >> 24];

        data += 8;
        len  -= 8u;
    }

    /* Bytes sobrantes (0..7), de uno en uno. */
    while (len > 0u) {
        crc = (crc >> 8) ^ g_crc_tab[0][(crc ^ *data) & 0xFFu];
        data++;
        len--;
    }

    return ~crc;
}

/* =====================================================================
 * 2. Escritor de bits
 *    Idea: vamos metiendo bits en un "acumulador" de 64 bits y, cada vez
 *    que hay 8 o mas, sacamos un byte completo al buffer.
 * ===================================================================== */

void hzv_bw_init(HzvBitWriter *w, uint8_t *buf, size_t cap)
{
    if (w == NULL) {
        return;
    }
    w->buf    = buf;
    w->cap    = (buf != NULL) ? cap : 0u;
    w->pos    = 0u;
    w->acc    = 0u;
    w->nbits  = 0u;
    w->failed = 0;
}

int hzv_bw_put(HzvBitWriter *w, uint32_t value, unsigned nbits)
{
    uint64_t mask;

    if (w == NULL || w->failed) {
        return -1;
    }
    if (nbits == 0u || nbits > 32u) {
        w->failed = 1;
        return -1;
    }

    /* Nos quedamos solo con los 'nbits' bajos del valor y los metemos
     * al final del acumulador (corrimiento a la izquierda). */
    mask = (((uint64_t)1) << nbits) - 1u;
    w->acc = (w->acc << nbits) | ((uint64_t)value & mask);
    w->nbits += nbits;

    /* Saca bytes completos, del bit mas alto al mas bajo (MSB-first). */
    while (w->nbits >= 8u) {
        if (w->pos >= w->cap) {
            w->failed = 1;   /* buffer de salida lleno */
            return -1;
        }
        w->nbits -= 8u;
        w->buf[w->pos++] = (uint8_t)((w->acc >> w->nbits) & 0xFFu);
    }

    /* Borra de 'acc' los bits ya escritos para que no crezca. */
    w->acc &= (((uint64_t)1) << w->nbits) - 1u;
    return 0;
}

int hzv_bw_flush(HzvBitWriter *w)
{
    unsigned pad;

    if (w == NULL || w->failed) {
        return -1;
    }
    if (w->nbits == 0u) {
        return 0;            /* ya estamos alineados a byte */
    }
    if (w->pos >= w->cap) {
        w->failed = 1;
        return -1;
    }

    /* Completa el ultimo byte con ceros a la derecha. */
    pad = 8u - w->nbits;
    w->buf[w->pos++] = (uint8_t)((w->acc << pad) & 0xFFu);
    w->acc   = 0u;
    w->nbits = 0u;
    return 0;
}

size_t hzv_bw_bytes(const HzvBitWriter *w)
{
    return (w != NULL) ? w->pos : 0u;
}

/* =====================================================================
 * 2b. Lector de bits
 *     Idea: cargamos bytes al acumulador solo cuando nos faltan bits y
 *     luego sacamos los que pida el llamador desde arriba.
 * ===================================================================== */

void hzv_br_init(HzvBitReader *r, const uint8_t *buf, size_t len)
{
    if (r == NULL) {
        return;
    }
    r->buf    = buf;
    r->len    = (buf != NULL) ? len : 0u;
    r->pos    = 0u;
    r->acc    = 0u;
    r->nbits  = 0u;
    r->failed = 0;
}

int hzv_br_get(HzvBitReader *r, unsigned nbits, uint32_t *out)
{
    if (r == NULL || out == NULL || r->failed) {
        return -1;
    }
    if (nbits == 0u || nbits > 32u) {
        r->failed = 1;
        return -1;
    }

    /* Cargar bytes hasta tener al menos 'nbits' bits. */
    while (r->nbits < nbits) {
        if (r->pos >= r->len) {
            r->failed = 1;   /* nos pasamos del final: flujo truncado */
            return -1;
        }
        r->acc = (r->acc << 8) | (uint64_t)r->buf[r->pos];
        r->pos++;
        r->nbits += 8u;
    }

    /* Los bits "de arriba" del acumulador son los siguientes en el flujo. */
    r->nbits -= nbits;
    *out = (uint32_t)((r->acc >> r->nbits) & ((((uint64_t)1) << nbits) - 1u));
    r->acc &= (((uint64_t)1) << r->nbits) - 1u;
    return 0;
}

int hzv_br_finish(const HzvBitReader *r)
{
    if (r == NULL || r->failed) {
        return -1;
    }
    /* Sobran bytes sin leer: flujo con basura al final. */
    if (r->pos != r->len) {
        return -1;
    }
    /* El relleno final (los bits que quedan) debe ser todo cero. */
    if (r->acc != 0u) {
        return -1;
    }
    return 0;
}

/* =====================================================================
 * 3. Codec Modo L (MED + ZigZag + Rice/escape por subgrupos de 16)
 * ===================================================================== */

/* Valor absoluto sin usar stdlib.h. */
static int iabs_(int v)
{
    return (v < 0) ? -v : v;
}

/* Predictor MED (LOCO-I). Los vecinos fuera del plano valen 128. */
static int med_predict(const uint8_t *img, int width, int x, int y)
{
    size_t w   = (size_t)width;
    size_t row = (size_t)y * w;
    int a = (x > 0) ? (int)img[row + (size_t)x - 1u] : 128;           /* izquierda */
    int b = (y > 0) ? (int)img[row - w + (size_t)x] : 128;            /* arriba    */
    int c = (x > 0 && y > 0) ? (int)img[row - w + (size_t)x - 1u]     /* diagonal  */
                             : 128;
    int mx = (a > b) ? a : b;
    int mn = (a < b) ? a : b;
    int pred;

    if (c >= mx) {
        pred = mn;
    } else if (c <= mn) {
        pred = mx;
    } else {
        pred = a + b - c;
    }

    if (pred < 0)   pred = 0;
    if (pred > 255) pred = 255;
    return pred;
}

/* ZigZag: 0, -1, 1, -2, 2, ... -> 0, 1, 2, 3, 4, ...
 * Para e en [-255, 255] el resultado cabe en 0..510 (9 bits). */
static uint16_t zigzag_enc(int e)
{
    return (uint16_t)((e >= 0) ? (2 * e) : (-2 * e - 1));
}

static int zigzag_dec(uint16_t z)
{
    return (z & 1u) ? (-(int)(z >> 1) - 1) : (int)(z >> 1);
}

/* Comprueba la geometria pedida. Devuelve 0 si es valida. */
static int check_geometry(int width, int height, int tile_w, int tile_h)
{
    if (width <= 0 || height <= 0 || tile_w <= 0 || tile_h <= 0) {
        return -1;
    }
    if (tile_w > 256 || tile_h > 256) {          /* evita desbordar tile_w*tile_h */
        return -1;
    }
    if (tile_w * tile_h != 256) {
        return -1;
    }
    if (width % tile_w != 0 || height % tile_h != 0) {
        return -1;
    }
    if ((size_t)width > SIZE_MAX / (size_t)height) {  /* tamano del plano */
        return -1;
    }
    return 0;
}

/* 1 si el bloque tw x th en (x0,y0) es identico en cur y prev. */
static int tile_equal(const uint8_t *cur, const uint8_t *prev, size_t stride,
                      int x0, int y0, int tw, int th)
{
    int r;
    for (r = 0; r < th; r++) {
        size_t base = (size_t)(y0 + r) * stride + (size_t)x0;
        if (memcmp(cur + base, prev + base, (size_t)tw) != 0) {
            return 0;
        }
    }
    return 1;
}

/* Codifica 16 valores ZigZag (3 bits de cabecera + datos).
 * Cabecera 0..6: Rice con parametro k = cabecera.
 * Cabecera 7: 16 valores crudos de 9 bits. */
static int encode_group(HzvBitWriter *bw, const uint16_t *zg)
{
    unsigned best_k = 7u;
    uint32_t best_cost = 3u + 16u * 9u;   /* 147 bits: coste del escape crudo */
    unsigned k;
    unsigned i;

    /* Prueba cada k y calcula el coste exacto en bits. */
    for (k = 0u; k <= 6u; k++) {
        uint32_t cost = 3u;
        int ok = 1;
        for (i = 0u; i < 16u; i++) {
            uint32_t q = (uint32_t)zg[i] >> k;
            if (q > 24u) {               /* demasiado largo: este k no vale */
                ok = 0;
                break;
            }
            cost += q + 1u + k;          /* q unos + 1 cero + k bits bajos */
        }
        if (ok && cost < best_cost) {
            best_cost = cost;
            best_k = k;
        }
    }

    if (hzv_bw_put(bw, best_k, 3u) != 0) {
        return -1;
    }

    /* Escape crudo: 16 valores de 9 bits. */
    if (best_k == 7u) {
        for (i = 0u; i < 16u; i++) {
            if (hzv_bw_put(bw, (uint32_t)zg[i], 9u) != 0) {
                return -1;
            }
        }
        return 0;
    }

    /* Rice: q unos, un cero, y k bits bajos. Todo se mete en una sola
     * llamada: ((unos) << (k+1)) | bajos. El bit en posicion k es el 0. */
    for (i = 0u; i < 16u; i++) {
        uint32_t z   = (uint32_t)zg[i];
        uint32_t q   = z >> best_k;
        uint32_t low = z & ((1u << best_k) - 1u);
        uint32_t code = (((1u << q) - 1u) << (best_k + 1u)) | low;
        if (hzv_bw_put(bw, code, q + 1u + best_k) != 0) {
            return -1;
        }
    }
    return 0;
}

/* Decodifica 16 valores ZigZag. Rechaza cualquier cosa fuera de rango. */
static int decode_group(HzvBitReader *br, uint16_t *zg)
{
    uint32_t h = 0u;
    unsigned i;

    if (hzv_br_get(br, 3u, &h) != 0) {
        return -1;
    }

    if (h == 7u) {
        for (i = 0u; i < 16u; i++) {
            uint32_t v = 0u;
            if (hzv_br_get(br, 9u, &v) != 0) {
                return -1;
            }
            if (v > 510u) {
                return -1;
            }
            zg[i] = (uint16_t)v;
        }
        return 0;
    }

    for (i = 0u; i < 16u; i++) {
        uint32_t q = 0u;
        uint32_t bit = 0u;
        uint32_t low = 0u;
        uint32_t v;

        /* Cuenta unos hasta el cero de parada (con limite 24). */
        for (;;) {
            if (hzv_br_get(br, 1u, &bit) != 0) {
                return -1;
            }
            if (bit == 0u) {
                break;
            }
            q++;
            if (q > 24u) {
                return -1;
            }
        }

        if (h > 0u && hzv_br_get(br, h, &low) != 0) {
            return -1;
        }

        v = (q << h) | low;
        if (v > 510u) {
            return -1;
        }
        zg[i] = (uint16_t)v;
    }
    return 0;
}

int hzv_lossless_encode_plane(const uint8_t *cur, const uint8_t *prev,
                              int width, int height, int tile_w, int tile_h,
                              int is_pframe, uint8_t *out_buf, size_t out_cap,
                              size_t *out_len)
{
    HzvBitWriter bw;
    const int pf = (is_pframe != 0);
    const size_t stride = (size_t)width;   /* valido tras check_geometry */
    int tiles_x;
    int tiles_y;
    int ty;
    int tx;
    int r;
    int c;
    int g;

    if (out_len == NULL) {
        return -1;
    }
    *out_len = 0u;

    if (cur == NULL || out_buf == NULL) {
        return -1;
    }
    if (pf && prev == NULL) {
        return -1;
    }
    if (check_geometry(width, height, tile_w, tile_h) != 0) {
        return -1;
    }

    tiles_x = width / tile_w;
    tiles_y = height / tile_h;
    hzv_bw_init(&bw, out_buf, out_cap);

    /* Teselas en orden de filas (raster). */
    for (ty = 0; ty < tiles_y; ty++) {
        for (tx = 0; tx < tiles_x; tx++) {
            const int x0 = tx * tile_w;
            const int y0 = ty * tile_h;
            uint16_t z[256];
            int use_temporal = 0;

            /* 1) SKIP: en P-frame, si la tesela es igual a la anterior,
             *    solo se escribe el bit 1 y nada mas. */
            if (pf && tile_equal(cur, prev, stride, x0, y0, tile_w, tile_h)) {
                if (hzv_bw_put(&bw, 1u, 1u) != 0) {
                    return -1;
                }
                continue;
            }
            if (hzv_bw_put(&bw, 0u, 1u) != 0) {
                return -1;
            }

            /* 2) Modo (solo P-frame): SAD temporal contra SAD MED.
             *    Empate -> espacial. */
            if (pf) {
                uint32_t sad_t = 0u;
                uint32_t sad_s = 0u;
                for (r = 0; r < tile_h; r++) {
                    for (c = 0; c < tile_w; c++) {
                        const int x = x0 + c;
                        const int y = y0 + r;
                        const size_t idx = (size_t)y * stride + (size_t)x;
                        const int v = (int)cur[idx];
                        sad_t += (uint32_t)iabs_(v - (int)prev[idx]);
                        sad_s += (uint32_t)iabs_(v - med_predict(cur, width, x, y));
                    }
                }
                use_temporal = (sad_t < sad_s);
                if (hzv_bw_put(&bw, use_temporal ? 1u : 0u, 1u) != 0) {
                    return -1;
                }
            }

            /* 3) Residuos (cur - base) pasados a ZigZag, en orden de tesela. */
            for (r = 0; r < tile_h; r++) {
                for (c = 0; c < tile_w; c++) {
                    const int x = x0 + c;
                    const int y = y0 + r;
                    const size_t idx = (size_t)y * stride + (size_t)x;
                    int base = use_temporal ? (int)prev[idx]
                                            : med_predict(cur, width, x, y);
                    int e = (int)cur[idx] - base;
                    z[r * tile_w + c] = zigzag_enc(e);
                }
            }

            /* 4) 16 subgrupos de 16 valores consecutivos. */
            for (g = 0; g < 16; g++) {
                if (encode_group(&bw, &z[g * 16]) != 0) {
                    return -1;
                }
            }
        }
    }

    if (hzv_bw_flush(&bw) != 0) {
        return -1;
    }
    *out_len = hzv_bw_bytes(&bw);
    return 0;
}

int hzv_lossless_decode_plane(const uint8_t *in_buf, size_t in_len,
                              const uint8_t *prev, int width, int height,
                              int tile_w, int tile_h, int is_pframe,
                              uint8_t *out_cur)
{
    HzvBitReader br;
    const int pf = (is_pframe != 0);
    const size_t stride = (size_t)width;   /* valido tras check_geometry */
    int tiles_x;
    int tiles_y;
    int ty;
    int tx;
    int r;
    int c;
    int g;

    if (in_buf == NULL || out_cur == NULL) {
        return -1;
    }
    if (pf && prev == NULL) {
        return -1;
    }
    if (check_geometry(width, height, tile_w, tile_h) != 0) {
        return -1;
    }

    tiles_x = width / tile_w;
    tiles_y = height / tile_h;
    hzv_br_init(&br, in_buf, in_len);

    for (ty = 0; ty < tiles_y; ty++) {
        for (tx = 0; tx < tiles_x; tx++) {
            const int x0 = tx * tile_w;
            const int y0 = ty * tile_h;
            uint32_t skip_bit = 0u;
            uint32_t mode_bit = 0u;
            uint16_t z[256];
            int use_temporal = 0;

            if (hzv_br_get(&br, 1u, &skip_bit) != 0) {
                return -1;
            }

            /* SKIP: copiar la tesela de la referencia tal cual. */
            if (skip_bit != 0u) {
                if (!pf) {
                    return -1;   /* un I-frame nunca lleva SKIP */
                }
                for (r = 0; r < tile_h; r++) {
                    size_t base = (size_t)(y0 + r) * stride + (size_t)x0;
                    for (c = 0; c < tile_w; c++) {
                        out_cur[base + (size_t)c] = prev[base + (size_t)c];
                    }
                }
                continue;
            }

            if (pf) {
                if (hzv_br_get(&br, 1u, &mode_bit) != 0) {
                    return -1;
                }
                use_temporal = (mode_bit != 0u);
            }

            for (g = 0; g < 16; g++) {
                if (decode_group(&br, &z[g * 16]) != 0) {
                    return -1;
                }
            }

            /* Reconstruccion pixel a pixel en orden de tesela. El MED lee
             * de out_cur, que ya tiene los pixeles anteriores. */
            for (r = 0; r < tile_h; r++) {
                for (c = 0; c < tile_w; c++) {
                    const int x = x0 + c;
                    const int y = y0 + r;
                    const size_t idx = (size_t)y * stride + (size_t)x;
                    int base = use_temporal ? (int)prev[idx]
                                            : med_predict(out_cur, width, x, y);
                    int v = base + zigzag_dec(z[r * tile_w + c]);
                    if (v < 0 || v > 255) {
                        return -1;   /* un codificador valido nunca hace esto */
                    }
                    out_cur[idx] = (uint8_t)v;
                }
            }
        }
    }

    /* Ningun byte sobrante y relleno a cero. */
    if (hzv_br_finish(&br) != 0) {
        return -1;
    }
    return 0;
}
