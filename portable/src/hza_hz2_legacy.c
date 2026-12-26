/*
 * hza_hz2_legacy.c - Portable C99 Scalar Bit-Exact Decoder for Legacy HZ1/HZ2
 *
 * Strictly C99, scalar (zero AVX2/SIMD/threads), endian-safe, 32-bit & 64-bit safe.
 * Reproduces src/hz_audio/{filtros.c, rango.c, hz2_codec_core.inc, hz2_mem.c} bit-for-bit.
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

#define HZ2_MODO_CRUDO 0u
#define HZ2_MODO_PCM16 1u

#define HZ2_GUARDA_RESIDUO ((int64_t)1 << 50)
#define HZ2_GUARDA_SENAL   ((int64_t)1 << 56)

#define HZ2_REVISION   4096u
#define HZ2_RELLENO_AC 16u
#define HZ2_ROLLO      65536u

#define HZ2_TOPE   (1u << 24)
#define HZ2_LIMITE 60u

/* ============================================================================
 * Wrapping Arithmetic & Helper Utilities (Zero Signed Overflow UB)
 * ============================================================================ */

static inline int64_t hz2_mul_v(int64_t a, int64_t b)
{
    return (int64_t)((uint64_t)a * (uint64_t)b);
}

static inline int64_t hz2_sum_v(int64_t a, int64_t b)
{
    return (int64_t)((uint64_t)a + (uint64_t)b);
}

static inline int64_t hz2_res_v(int64_t a, int64_t b)
{
    return (int64_t)((uint64_t)a - (uint64_t)b);
}

static inline int64_t hz2_redondear(int64_t v, int s)
{
    uint64_t mascara = ((uint64_t)1ULL << (unsigned int)s) - 1ULL;
    uint64_t mitad = (uint64_t)1ULL << (unsigned int)(s - 1);
    return hz_asr64(v, (unsigned int)s) + (int64_t)(((uint64_t)v & mascara) >= mitad);
}

static inline int hz2_fuera(int64_t v)
{
    return (v >= HZ2_GUARDA_SENAL || v <= -HZ2_GUARDA_SENAL);
}

static inline int64_t hz2_recorta16(int64_t v)
{
    return (v < -32768) ? -32768 : ((v > 32767) ? 32767 : v);
}

static inline int hz2_largo_bits(uint64_t x)
{
    uint32_t hi;
    if (x == 0ULL) {
        return 0;
    }
    hi = (uint32_t)(x >> 32);
    if (hi != 0u) {
        return 64 - hz_clz32(hi);
    }
    return 32 - hz_clz32((uint32_t)x);
}

/* Growable byte buffer */
typedef struct {
    uint8_t *datos;
    size_t largo;
    size_t capacidad;
    int sin_memoria;
} Hz2Bytes;

static void hz2_bytes_agregar(Hz2Bytes *b, const void *p, size_t n)
{
    if (b->sin_memoria || n == 0u) {
        return;
    }
    if (n > SIZE_MAX - b->largo) {
        b->sin_memoria = 1;
        return;
    }
    if (n > b->capacidad - b->largo) {
        size_t cap = b->capacidad ? b->capacidad : 4096u;
        uint8_t *nuevo;
        while (cap - b->largo < n) {
            if (cap > SIZE_MAX / 2u) {
                cap = b->largo + n;
                break;
            }
            cap *= 2u;
        }
        nuevo = (uint8_t *)realloc(b->datos, cap);
        if (!nuevo) {
            b->sin_memoria = 1;
            return;
        }
        b->datos = nuevo;
        b->capacidad = cap;
    }
    memcpy(b->datos + b->largo, p, n);
    b->largo += n;
}

static void hz2_bytes_liberar(Hz2Bytes *b)
{
    free(b->datos);
    b->datos = NULL;
    b->largo = 0u;
    b->capacidad = 0u;
    b->sin_memoria = 0;
}

/* ============================================================================
 * Range Decoder & Residual Model (Exact Match to rango.c)
 * ============================================================================ */

/* Precomputed exact table: floor(65536 / (n + 1.5)) == 131072 / (2*n + 3) */
static uint32_t hz2_vel_for(uint32_t n)
{
    return 131072u / (2u * n + 3u);
}

typedef struct {
    const uint8_t *d;
    size_t largo;
    size_t pos;
    uint64_t code;
    uint32_t rng;
    int error;
} Hz2Decodificador;

typedef struct {
    int desp;
    int lento;
    uint16_t pa[12288];
    uint8_t ca[12288];
    uint16_t pm1[4096];
    uint8_t cm1[4096];
    uint16_t pm2[8192];
    uint8_t cm2[8192];
    uint16_t ps[3];
    uint8_t cs[3];
    uint64_t A;
    uint64_t S;
    int prev;
} Hz2ModeloResiduos;

static inline uint32_t hz2_leer_byte(Hz2Decodificador *d)
{
    if (d->pos < d->largo) {
        return d->d[d->pos++];
    }
    if (d->pos < d->largo + 16u) {
        d->pos++;
        return 0u;
    }
    d->error = HZ_ERR_FORMAT;
    return 0u;
}

static inline void hz2_meter_byte(Hz2Decodificador *d)
{
    if (d->code >> 56) {
        d->error = HZ_ERR_FORMAT;
    }
    d->code = (d->code << 8) | (uint64_t)hz2_leer_byte(d);
}

static void hz2_decodificador_iniciar(Hz2Decodificador *d, const uint8_t *datos, size_t largo)
{
    int i;
    d->d = datos;
    d->largo = largo;
    d->pos = 0u;
    d->error = HZ_OK;
    d->code = 0ULL;
    d->rng = 0xFFFFFFFFu;
    for (i = 0; i < 5; i++) {
        d->code = (d->code << 8) | (uint64_t)hz2_leer_byte(d);
    }
}

static inline int hz2_dec_bit(Hz2Decodificador *d, uint16_t *p, uint8_t *cn, size_t i)
{
    uint32_t q = p[i];
    uint32_t n = cn[i];
    uint32_t k = hz2_vel_for(n);
    uint32_t corte;
    int b;

    if (n < HZ2_LIMITE) {
        cn[i] = (uint8_t)(n + 1u);
    }
    corte = (d->rng >> 16) * q;
    if (d->code < (uint64_t)corte) {
        d->rng = corte;
        p[i] = (uint16_t)(q + (((65536u - q) * k) >> 16));
        b = 0;
    } else {
        d->code -= (uint64_t)corte;
        d->rng -= corte;
        p[i] = (uint16_t)(q - ((q * k) >> 16));
        b = 1;
    }
    while (d->rng < HZ2_TOPE) {
        d->rng <<= 8;
        hz2_meter_byte(d);
    }
    return b;
}

static inline uint64_t hz2_dec_directo(Hz2Decodificador *d, int n)
{
    uint64_t v;
    d->rng >>= (unsigned int)n;
    if (d->rng == 0u) {
        d->error = HZ_ERR_FORMAT;
        return 0ULL;
    }
    v = d->code / (uint64_t)d->rng;
    d->code -= v * (uint64_t)d->rng;
    while (d->rng < HZ2_TOPE) {
        d->rng <<= 8;
        hz2_meter_byte(d);
    }
    if (v >> (unsigned int)n) {
        d->error = HZ_ERR_FORMAT;
    }
    return v;
}

static void hz2_modelo_iniciar(Hz2ModeloResiduos *m, int desp, int lento)
{
    int i;
    m->desp = desp;
    m->lento = lento;
    for (i = 0; i < 12288; i++) {
        m->pa[i] = 32768u;
        m->ca[i] = 0u;
    }
    for (i = 0; i < 4096; i++) {
        m->pm1[i] = 32768u;
        m->cm1[i] = 0u;
    }
    for (i = 0; i < 8192; i++) {
        m->pm2[i] = 32768u;
        m->cm2[i] = 0u;
    }
    for (i = 0; i < 3; i++) {
        m->ps[i] = 32768u;
        m->cs[i] = 0u;
    }
    m->A = (uint64_t)8ULL << (unsigned int)desp;
    m->S = (uint64_t)8ULL << (unsigned int)(desp + 3);
    m->prev = 0;
}

static inline size_t hz2_base_contexto(uint64_t A, uint64_t S, int lento, int *ctx_salida)
{
    int q = hz2_largo_bits(A);
    int ctx = (q >= 2) ? ((q << 1) | (int)((A >> (unsigned int)(q - 2)) & 1ULL)) : q;
    int f = 0;
    if (ctx > 63) {
        ctx = 63;
    }
    if (lento) {
        int qs = hz2_largo_bits(S) - 3;
        f = (qs < q) ? 0 : ((qs == q) ? 1 : 2);
    }
    *ctx_salida = ctx;
    return (size_t)(ctx * 3 + f) << 6;
}

static int hz2_decodificar_lista(
    Hz2Decodificador *d,
    Hz2ModeloResiduos *m,
    int64_t *salida,
    size_t cuantos
)
{
    uint64_t A = m->A;
    uint64_t S = m->S;
    int prev = m->prev;
    const unsigned int dsp = (unsigned int)m->desp;
    const unsigned int dsl = (unsigned int)(m->desp + 3);
    const int lento = m->lento;
    size_t j;

    for (j = 0u; j < cuantos; j++) {
        int ctx;
        size_t base = hz2_base_contexto(A, S, lento, &ctx);
        size_t nodo = 1u;
        int t;
        int b;
        uint64_t u;

        for (t = 0; t < 6; t++) {
            nodo = (nodo << 1) | (size_t)hz2_dec_bit(d, m->pa, m->ca, base | nodo);
        }
        b = (int)nodo - 64;
        if (b == 0) {
            u = 0ULL;
            salida[j] = 0;
            prev = 0;
        } else {
            int neg = hz2_dec_bit(d, m->ps, m->cs, (size_t)prev);
            if (b == 1) {
                u = 1ULL;
            } else {
                size_t i1 = ((size_t)b << 6) | (size_t)ctx;
                int t1 = hz2_dec_bit(d, m->pm1, m->cm1, i1);
                uint64_t mm;
                if (b == 2) {
                    mm = (uint64_t)t1;
                } else {
                    int t2 = hz2_dec_bit(d, m->pm2, m->cm2, (i1 << 1) | (size_t)t1);
                    int r = b - 3;
                    uint64_t resto = 0ULL;
                    if (r > 0) {
                        int rr = r;
                        while (rr > 16) {
                            rr -= 16;
                            resto = (resto << 16) | hz2_dec_directo(d, 16);
                        }
                        resto = (resto << (unsigned int)rr) | hz2_dec_directo(d, rr);
                    }
                    mm = ((((uint64_t)t1 << 1) | (uint64_t)t2) << (unsigned int)r) | resto;
                }
                u = ((uint64_t)1ULL << (unsigned int)(b - 1)) + mm;
            }
            if (u >= (uint64_t)HZ2_GUARDA_RESIDUO) {
                return (d->error != HZ_OK) ? d->error : HZ_ERR_FORMAT;
            }
            salida[j] = neg ? -(int64_t)u : (int64_t)u;
            prev = neg ? 2 : 1;
        }
        A = A - (A >> dsp) + u;
        S = S - (S >> dsl) + u;
        if (d->error != HZ_OK) {
            return d->error;
        }
    }
    m->A = A;
    m->S = S;
    m->prev = prev;
    return HZ_OK;
}

/* ============================================================================
 * Scalar Prediction Stages (Exact Match to filtros.c, Zero SIMD)
 * ============================================================================ */

static int hz2_prefiltro_dec(const int64_t *e, int64_t *y, size_t n)
{
    int64_t a = 0;
    size_t i;
    for (i = 0u; i < n; i++) {
        a = hz2_sum_v(e[i], hz_asr64(hz2_mul_v(31, a), 5u));
        if (hz2_fuera(a)) {
            return HZ_ERR_FORMAT;
        }
        y[i] = a;
    }
    return HZ_OK;
}

/* Pure scalar exact-integer-in-double NLMS kernel (identical result to nucleo_generico/avx2) */
static double hz2_nucleo_escalar(
    double *w,
    const double *ad,
    const double *h,
    size_t N,
    double sg
)
{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s;
    size_t j = 0u;
    for (; j + 4u <= N; j += 4u) {
        double v0 = w[j] + sg * ad[j];
        double v1 = w[j + 1u] + sg * ad[j + 1u];
        double v2 = w[j + 2u] + sg * ad[j + 2u];
        double v3 = w[j + 3u] + sg * ad[j + 3u];
        w[j] = v0;
        w[j + 1u] = v1;
        w[j + 2u] = v2;
        w[j + 3u] = v3;
        s0 += v0 * h[j];
        s1 += v1 * h[j + 1u];
        s2 += v2 * h[j + 2u];
        s3 += v3 * h[j + 3u];
    }
    s = (s0 + s1) + (s2 + s3);
    for (; j < N; j++) {
        double v = w[j] + sg * ad[j];
        w[j] = v;
        s += v * h[j];
    }
    return s;
}

static int hz2_etapa_nlms_dec(int64_t *a_buf, size_t total, int N, int s)
{
    size_t NN;
    size_t largo;
    double *hd = NULL;
    double *ad = NULL;
    double *w = NULL;
    int16_t *h16 = NULL;
    int8_t *d8 = NULL;
    int64_t *w64 = NULL;
    unsigned int *sh = NULL;
    double lim;
    int rapido = 1;
    size_t revisar = 0u;
    size_t i;
    double acc = 0.0;
    int64_t prom = 0;
    size_t n;
    int j;
    int resultado = HZ_OK;

    if (N < 0 || N > 8192 || s < 1 || s > 62) {
        return HZ_ERR_UNSUPPORTED;
    }
    NN = (size_t)N;
    largo = NN + HZ2_ROLLO;

    hd = (double *)calloc(largo, sizeof(double));
    ad = (double *)calloc(largo, sizeof(double));
    h16 = (int16_t *)calloc(largo, sizeof(int16_t));
    d8 = (int8_t *)calloc(largo, sizeof(int8_t));
    w = (double *)calloc(NN + 1u, sizeof(double));
    w64 = (int64_t *)calloc(NN + 1u, sizeof(int64_t));
    sh = (unsigned int *)malloc((NN + 1u) * sizeof(unsigned int));
    if (!hd || !ad || !h16 || !d8 || !w || !w64 || !sh) {
        resultado = HZ_ERR_NOMEM;
        goto fin;
    }

    for (j = 0; j < N; j++) {
        int edad = N - j;
        sh[j] = (edad == 1) ? 0u : ((edad == 2) ? 1u : ((edad <= 8) ? 2u : 3u));
    }
    lim = 137438953472.0 / (double)(N ? N : 1);
    i = NN;

    for (n = 0u; n < total; n++) {
        int64_t suma;
        int64_t pred;
        int64_t err;
        int64_t x;
        int64_t abs_x;
        int dd;
        int8_t paso;
        int16_t hx;

        if (rapido && n == revisar) {
            double mayor = 0.0;
            size_t k;
            for (k = 0u; k < NN; k++) {
                double av = fabs(w[k]);
                if (av > mayor) {
                    mayor = av;
                }
            }
            if (mayor + 32.0 * (double)HZ2_REVISION > lim) {
                rapido = 0;
                for (k = 0u; k < NN; k++) {
                    w64[k] = (int64_t)w[k];
                }
            }
            revisar = n + HZ2_REVISION;
        }

        if (rapido) {
            suma = (int64_t)acc;
        } else {
            const int16_t *hv = h16 + (i - NN);
            size_t k;
            suma = 0;
            for (k = 0u; k < NN; k++) {
                suma = hz2_sum_v(suma, hz2_mul_v(w64[k], (int64_t)hv[k]));
            }
        }
        pred = hz2_redondear(suma, s);

        err = a_buf[n];
        x = hz2_sum_v(err, pred);
        if (hz2_fuera(x)) {
            resultado = HZ_ERR_FORMAT;
            goto fin;
        }
        a_buf[n] = x;

        abs_x = (x >= 0) ? x : -x;
        dd = 8 * (abs_x != 0) + 8 * (abs_x > (prom * 4) / 3) + 16 * (abs_x > prom * 3);
        paso = (int8_t)((x < 0) ? -dd : dd);
        hx = (int16_t)hz2_recorta16(x);
        d8[i] = paso;
        h16[i] = hx;
        hd[i] = (double)hx;
        prom += hz_asr64(abs_x - prom, 4u);

        if (rapido) {
            double sg = (double)((err > 0) - (err < 0));
            acc = hz2_nucleo_escalar(w, ad + (i - NN), hd + (i - NN) + 1u, NN, sg);
            if (NN > 0u) {
                ad[i] = (double)paso;
                ad[i - 1u] *= 0.5;
                if (i >= 2u) {
                    ad[i - 2u] *= 0.5;
                }
                if (i >= 8u) {
                    ad[i - 8u] *= 0.5;
                }
            }
        } else if (err != 0) {
            const int8_t *dv = d8 + (i - NN);
            size_t k;
            if (err > 0) {
                for (k = 0u; k < NN; k++) {
                    w64[k] = hz2_sum_v(w64[k], hz_asr64((int64_t)dv[k], sh[k]));
                }
            } else {
                for (k = 0u; k < NN; k++) {
                    w64[k] = hz2_res_v(w64[k], hz_asr64((int64_t)dv[k], sh[k]));
                }
            }
        }

        if (++i == largo) {
            memmove(hd, hd + HZ2_ROLLO, NN * sizeof(double));
            memmove(ad, ad + HZ2_ROLLO, NN * sizeof(double));
            memmove(h16, h16 + HZ2_ROLLO, NN * sizeof(int16_t));
            memmove(d8, d8 + HZ2_ROLLO, NN * sizeof(int8_t));
            i = NN;
        }
    }

fin:
    free(hd);
    free(ad);
    free(h16);
    free(d8);
    free(w);
    free(w64);
    free(sh);
    return resultado;
}

/* Scalar autocorrelation (exact integers stored in double) */
static void hz2_autocorr_escalar(const double *x, size_t n, int p, double *r)
{
    int k;
    for (k = 0; k <= p; k++) {
        size_t len = n - (size_t)k;
        const double *a = x;
        const double *b = x + (size_t)k;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        double s;
        size_t j = 0u;
        for (; j + 4u <= len; j += 4u) {
            s0 += a[j] * b[j];
            s1 += a[j + 1u] * b[j + 1u];
            s2 += a[j + 2u] * b[j + 2u];
            s3 += a[j + 3u] * b[j + 3u];
        }
        s = (s0 + s1) + (s2 + s3);
        for (; j < len; j++) {
            s += a[j] * b[j];
        }
        r[k] = s;
    }
}

/* Levinson-Durbin in IEEE-754 double, EXACT same operation order as filtros.c / Python */
static void hz2_levinson(const double *r, int p, double *salida)
{
    double a[257];
    double nuevo[257];
    int i, j;
    double err;

    for (i = 0; i <= p; i++) {
        a[i] = 0.0;
    }
    err = r[0];
    if (err > 0.0) {
        for (i = 1; i <= p; i++) {
            double acc = r[i];
            double k;
            for (j = 1; j < i; j++) {
                acc -= a[j] * r[i - j];
            }
            k = acc / err;
            if (k >= 1.0 || k <= -1.0) {
                break;
            }
            memcpy(nuevo, a, sizeof(double) * (size_t)(p + 1));
            nuevo[i] = k;
            for (j = 1; j < i; j++) {
                nuevo[j] = a[j] - k * a[i - j];
            }
            memcpy(a, nuevo, sizeof(double) * (size_t)(p + 1));
            err *= (1.0 - k * k);
            if (err <= 0.0) {
                break;
            }
        }
    }
    for (i = 1; i <= p; i++) {
        salida[i - 1] = a[i];
    }
}

/* Bit-exact Levinson-Durbin self-test vectors from filtros.c (PO-01 sealed Python) */
static const double HZ2_AUTO_R[33] = {
    0x1.002db299490b7p+37,
    0x1.e954ed0cf7ef6p+35,
    -0x1.1014d8e3fe4e7p+36,
    -0x1.ebebd75f54cbcp+36,
    -0x1.8e287dc05ec9ap+35,
    0x1.13e25195fb5e3p+36,
    0x1.b26555e16c378p+36,
    0x1.1fdc90cb6bfb0p+35,
    -0x1.fe802e20de2a4p+35,
    -0x1.5e1fb8fd0fcaap+36,
    -0x1.6327d8b2bfe91p+34,
    0x1.ac6de2550b4b0p+35,
    0x1.fafc828ed0b68p+35,
    0x1.4f152dc43a8e7p+33,
    -0x1.413cf48e09fc6p+35,
    -0x1.3f0bb58aeaacep+35,
    -0x1.0c7a7902a465bp+31,
    0x1.a05cfdcc27d29p+34,
    0x1.42420f0da7cd5p+34,
    -0x1.49c8637b9ddb5p+31,
    -0x1.ad504d77e353fp+33,
    -0x1.7fd6538e14fa2p+32,
    0x1.0358eb8c92818p+32,
    0x1.f7da53b5696d9p+31,
    -0x1.1368c52cfeac4p+31,
    -0x1.b033fc6c8a3d7p+31,
    0x1.c15eef4958d37p+30,
    0x1.4a69578d9302bp+32,
    0x1.bef956becaeeap+30,
    -0x1.f801e7b94b5c8p+31,
    -0x1.2b3514adfd638p+32,
    -0x1.3e75aa847192fp+27,
    0x1.c9b18a491cd1cp+31
};

static const double HZ2_AUTO_A[32] = {
    0x1.1f76b4af66d33p+0,
    -0x1.c3aededa21476p+0,
    -0x1.e4a78075b85f1p-2,
    -0x1.ab8a8080cfaacp-8,
    -0x1.7578a422b9e65p-1,
    -0x1.94387351dd602p-1,
    -0x1.1847b3279f88fp-4,
    0x1.3bd42eb2701bdp-2,
    0x1.c4d67a939b25dp-4,
    -0x1.cefaed14024d7p-7,
    0x1.1e7aa49a7a023p-2,
    0x1.8c96842e1e12fp-2,
    0x1.4af8fdfe69723p-7,
    -0x1.2950fff02a296p-2,
    -0x1.51873cb1f1157p-3,
    0x1.4e15a25571ca1p-7,
    -0x1.148e656952702p-4,
    -0x1.159c899ca6012p-3,
    0x1.1fc4aefd65b6ep-10,
    0x1.a78a4c53d73f3p-3,
    0x1.728445c9d30d1p-3,
    -0x1.916d27d9a1672p-6,
    -0x1.354256032718bp-4,
    0x1.a3bb52e545efep-6,
    -0x1.952973bae9e03p-8,
    -0x1.241869c65f3fcp-3,
    -0x1.f0db16d0d0186p-4,
    0x1.0d919a1e0468ep-6,
    0x1.a6a08570da0aap-5,
    -0x1.986e9223c7c50p-6,
    -0x1.87cddde865d98p-7,
    0x1.372970997a83dp-4
};

int hza_hz2_selftest(void)
{
    double r[33];
    double a[32];
    const volatile double *fuente = HZ2_AUTO_R;
    int i;
    for (i = 0; i < 33; i++) {
        r[i] = fuente[i];
    }
    hz2_levinson(r, 32, a);
    return (memcmp(a, HZ2_AUTO_A, sizeof(a)) == 0) ? HZ_OK : HZ_ERR_UNSUPPORTED;
}

static double hz2_redondeo_python(double x)
{
    double r;
    if (!isfinite(x)) {
        return x;
    }
    r = round(x);
    if (fabs(x - r) == 0.5) {
        r = 2.0 * round(x / 2.0);
    }
    return r;
}

typedef struct {
    size_t largo;
    int64_t *v;
} Hz2Ventana;

static int hz2_ventana_welch(Hz2Ventana *vn, size_t W)
{
    int64_t D;
    size_t n;
    if (vn->largo == W) {
        return HZ_OK;
    }
    free(vn->v);
    vn->v = (int64_t *)malloc((W + 1u) * sizeof(int64_t));
    if (!vn->v) {
        vn->largo = 0u;
        return HZ_ERR_NOMEM;
    }
    vn->largo = W;
    D = (int64_t)W + 1;
    for (n = 0u; n < W; n++) {
        int64_t t = 2 * (int64_t)n - ((int64_t)W - 1);
        vn->v[n] = ((D * D - t * t) * 256) / (D * D);
    }
    return HZ_OK;
}

static int hz2_coeficientes_atras(
    const int64_t *fin,
    size_t n0,
    int p,
    uint32_t W,
    int Q,
    Hz2Ventana *vn,
    int64_t *xw,
    double *xd,
    int64_t *c
)
{
    size_t largo = (n0 < (size_t)W) ? n0 : (size_t)W;
    const int64_t *seg;
    uint64_t mayor = 0ULL;
    size_t i;
    int j, k;
    int r0;
    double r[257];
    double a[256];
    int rapido;
    double escala;
    const double lim = 4194304.0;

    for (j = 0; j < p; j++) {
        c[j] = 0;
    }
    if (largo < (size_t)4u * (size_t)p) {
        return HZ_OK;
    }
    seg = fin - largo;
    r0 = hz2_ventana_welch(vn, largo);
    if (r0 != HZ_OK) {
        return r0;
    }
    for (i = 0u; i < largo; i++) {
        uint64_t m;
        xw[i] = hz_asr64(hz2_mul_v(seg[i], vn->v[i]), 8u);
        m = (xw[i] < 0) ? ((uint64_t)0ULL - (uint64_t)xw[i]) : (uint64_t)xw[i];
        if (m > mayor) {
            mayor = m;
        }
    }

    rapido = (mayor < ((uint64_t)1ULL << 26)) &&
             (mayor * mayor <= (((uint64_t)1ULL << 52) / (uint64_t)largo));
    if (rapido) {
        for (i = 0u; i < largo; i++) {
            xd[i] = (double)xw[i];
        }
        for (i = largo; i < largo + (size_t)p + HZ2_RELLENO_AC; i++) {
            xd[i] = 0.0;
        }
        hz2_autocorr_escalar(xd, largo, p, r);
    } else {
        for (k = 0; k <= p; k++) {
            uint64_t acc = 0ULL;
            for (i = 0u; i + (size_t)k < largo; i++) {
                acc += (uint64_t)xw[i] * (uint64_t)xw[i + (size_t)k];
            }
            r[k] = (double)(int64_t)acc;
        }
    }

    if (r[0] <= 0.0) {
        return HZ_OK;
    }
    r[0] *= 1.0 + 1e-5;
    for (k = 1; k <= p; k++) {
        r[k] *= 1.0 - (double)(k * k) * 2e-6;
    }

    hz2_levinson(r, p, a);
    escala = (double)((uint64_t)1ULL << (unsigned int)Q);
    for (j = 0; j < p; j++) {
        double v = hz2_redondeo_python(a[j] * escala);
        if (!isfinite(v)) {
            return HZ_ERR_FORMAT;
        }
        c[j] = (v > lim) ? (int64_t)lim : ((v < -lim) ? -(int64_t)lim : (int64_t)v);
    }
    return HZ_OK;
}

static int hz2_etapa_lpc_atras_dec(
    int64_t *a_buf,
    size_t total,
    int p,
    uint32_t B,
    uint32_t W,
    int Q
)
{
    size_t K;
    size_t L;
    int64_t *hb = NULL;
    int64_t *xw = NULL;
    double *xd = NULL;
    Hz2Ventana vn = {0u, NULL};
    int64_t c[256];
    size_t base = 0u;
    size_t cnt = 0u;
    size_t prox = 0u;
    size_t n;
    const size_t pp = (size_t)p;
    int rc = HZ_OK;

    if (p < 1 || p > 255 || B < 1u || W > (1u << 20) || Q < 1 || Q > 62) {
        return HZ_ERR_UNSUPPORTED;
    }
    memset(c, 0, sizeof(c));
    K = ((size_t)W > pp) ? (size_t)W : pp;
    L = K + HZ2_ROLLO;

    hb = (int64_t *)malloc(L * sizeof(int64_t));
    xw = (int64_t *)malloc(((size_t)W + 1u) * sizeof(int64_t));
    xd = (double *)malloc(((size_t)W + pp + HZ2_RELLENO_AC) * sizeof(double));
    if (!hb || !xw || !xd) {
        rc = HZ_ERR_NOMEM;
        goto fin;
    }

    for (n = 0u; n < total; n++) {
        size_t jmax;
        const int64_t *xa;
        int64_t acc = 0;
        size_t j;
        int64_t pred;
        int64_t x;

        if (n == prox) {
            rc = hz2_coeficientes_atras(hb + (n - base), n, p, W, Q, &vn, xw, xd, c);
            if (rc != HZ_OK) {
                goto fin;
            }
            prox = n + (size_t)B;
        }
        jmax = (n < pp) ? n : pp;
        xa = hb + (n - base);
        for (j = 1u; j <= jmax; j++) {
            acc = hz2_sum_v(acc, hz2_mul_v(c[j - 1u], *(xa - j)));
        }
        pred = hz2_redondear(acc, Q);
        x = hz2_sum_v(a_buf[n], pred);
        if (hz2_fuera(x)) {
            rc = HZ_ERR_FORMAT;
            goto fin;
        }
        a_buf[n] = x;

        hb[cnt++] = x;
        if (cnt == L) {
            memmove(hb, hb + (L - K), K * sizeof(int64_t));
            base += L - K;
            cnt = K;
        }
    }

fin:
    free(hb);
    free(xw);
    free(xd);
    free(vn.v);
    return rc;
}

static int hz2_etapa_cruzada_dec(
    int64_t *a_buf,
    const int64_t *ref,
    size_t total,
    int K,
    int s
)
{
    size_t largo;
    int64_t *ra = NULL;
    int64_t *dr = NULL;
    int64_t w[255];
    size_t i, n;
    int j;
    int resultado = HZ_OK;

    if (K < 1 || K > 255 || s < 1 || s > 62) {
        return HZ_ERR_UNSUPPORTED;
    }
    if (total > SIZE_MAX - (size_t)K - 2u) {
        return HZ_ERR_NOMEM;
    }
    largo = total + (size_t)K + 2u;
    memset(w, 0, sizeof(w));
    ra = (int64_t *)calloc(largo, sizeof(int64_t));
    dr = (int64_t *)calloc(largo, sizeof(int64_t));
    if (!ra || !dr) {
        resultado = HZ_ERR_NOMEM;
        goto fin;
    }
    for (i = 0u; i < total; i++) {
        int64_t v = ref[i];
        ra[(size_t)K - 1u + i] = hz2_recorta16(v);
        dr[(size_t)K - 1u + i] = (v > 0) ? 16 : ((v < 0) ? -16 : 0);
    }
    for (n = 0u; n < total; n++) {
        const int64_t *rv = ra + n + 1u;
        const int64_t *dv = dr + n + 1u;
        int64_t suma = 0;
        int64_t pred;
        int64_t err;
        int64_t v;
        for (j = 0; j < K; j++) {
            suma = hz2_sum_v(suma, hz2_mul_v(w[j], rv[j]));
        }
        pred = hz2_redondear(suma, s);
        err = a_buf[n];
        v = hz2_sum_v(err, pred);
        if (hz2_fuera(v)) {
            resultado = HZ_ERR_FORMAT;
            goto fin;
        }
        a_buf[n] = v;
        if (err > 0) {
            for (j = 0; j < K; j++) {
                w[j] = hz2_sum_v(w[j], dv[j]);
            }
        } else if (err < 0) {
            for (j = 0; j < K; j++) {
                w[j] = hz2_res_v(w[j], dv[j]);
            }
        }
    }

fin:
    free(ra);
    free(dr);
    return resultado;
}

/* ============================================================================
 * HZ1 / HZ2 Container Parser & WAV Reconstruction
 * ============================================================================ */

typedef struct {
    int pre;
    int desp;
    int lento;
    int p;
    uint32_t B;
    uint32_t W;
    int Q;
    int ne;
    int N[256];
    int s[256];
    int K;
    int sk;
} Hz2Config;

typedef struct {
    const uint8_t *z;
    size_t largo;
    size_t pos;
    int malo;
} Hz2Lector;

static uint32_t hz2_toma(Hz2Lector *l, int bytes)
{
    uint32_t v = 0u;
    int i;
    if (l->malo || (size_t)bytes > l->largo - l->pos) {
        l->malo = 1;
        return 0u;
    }
    for (i = 0; i < bytes; i++) {
        v |= (uint32_t)l->z[l->pos + (size_t)i] << (unsigned int)(8 * i);
    }
    l->pos += (size_t)bytes;
    return v;
}

static int hz2_cadena_decodificar(
    int64_t *a,
    size_t total,
    const Hz2Config *cf,
    int canal,
    const int64_t *ref0
)
{
    int r;
    int i;
    if (canal == 1 && cf->K > 0) {
        r = hz2_etapa_cruzada_dec(a, ref0, total, cf->K, cf->sk);
        if (r != HZ_OK) {
            return r;
        }
    }
    for (i = cf->ne - 1; i >= 0; i--) {
        r = hz2_etapa_nlms_dec(a, total, cf->N[i], cf->s[i]);
        if (r != HZ_OK) {
            return r;
        }
    }
    if (cf->p > 0) {
        r = hz2_etapa_lpc_atras_dec(a, total, cf->p, cf->B, cf->W, cf->Q);
        if (r != HZ_OK) {
            return r;
        }
    }
    if (cf->pre) {
        r = hz2_prefiltro_dec(a, a, total);
        if (r != HZ_OK) {
            return r;
        }
    }
    return HZ_OK;
}

static int hz2_decodificar_cuerpo(
    const uint8_t *z,
    size_t largo,
    Hz2Bytes *salida,
    int estricto
)
{
    Hz2Lector l;
    Hz2Config cf;
    size_t lc;
    const uint8_t *cabecera;
    size_t lk;
    const uint8_t *cola;
    int canales;
    uint32_t cuadros_u32;
    size_t cuadros;
    int estereo;
    int i, c;
    double costo;
    int64_t *res[2] = {NULL, NULL};
    int64_t *ref0 = NULL;
    Hz2ModeloResiduos *mod = NULL;
    Hz2Decodificador dec;
    int r = HZ_OK;

    if (largo < 4u) {
        return HZ_ERR_TRUNC;
    }
    if (estricto && z[3] != HZ2_MODO_CRUDO && z[3] != HZ2_MODO_PCM16) {
        return HZ_ERR_FORMAT;
    }
    if (z[3] == HZ2_MODO_CRUDO) {
        hz2_bytes_agregar(salida, z + 4u, largo - 4u);
        return salida->sin_memoria ? HZ_ERR_NOMEM : HZ_OK;
    }

    l.z = z;
    l.largo = largo;
    l.pos = 4u;
    l.malo = 0;
    memset(&cf, 0, sizeof(cf));

    lc = (size_t)hz2_toma(&l, 4);
    if (l.malo || lc > largo - l.pos) {
        return HZ_ERR_FORMAT;
    }
    cabecera = z + l.pos;
    l.pos += lc;

    lk = (size_t)hz2_toma(&l, 4);
    if (l.malo || lk > largo - l.pos) {
        return HZ_ERR_FORMAT;
    }
    cola = z + l.pos;
    l.pos += lk;

    canales = (int)hz2_toma(&l, 1);
    cuadros_u32 = hz2_toma(&l, 4);
    estereo = (int)hz2_toma(&l, 1);
    cf.pre = (int)hz2_toma(&l, 1);
    cf.desp = (int)hz2_toma(&l, 1);
    cf.lento = (int)hz2_toma(&l, 1);
    cf.p = (int)hz2_toma(&l, 1);
    cf.B = hz2_toma(&l, 2);
    cf.W = hz2_toma(&l, 4);
    cf.Q = (int)hz2_toma(&l, 1);
    cf.ne = (int)hz2_toma(&l, 1);
    for (i = 0; i < cf.ne; i++) {
        cf.N[i] = (int)hz2_toma(&l, 2);
        cf.s[i] = (int)hz2_toma(&l, 1);
    }
    cf.K = (int)hz2_toma(&l, 1);
    cf.sk = (int)hz2_toma(&l, 1);
    if (l.malo) {
        return HZ_ERR_FORMAT;
    }

    if (estricto && (estereo > 1 || cf.pre > 1 || cf.lento > 1)) {
        return HZ_ERR_FORMAT;
    }
    if (canales < 1 || canales > 2 || cf.desp > 8) {
        return HZ_ERR_UNSUPPORTED;
    }
    if (cf.p > 0 && (cf.B < 1u || cf.W > (1u << 20) || cf.Q < 1 || cf.Q > 62)) {
        return HZ_ERR_UNSUPPORTED;
    }
    for (i = 0; i < cf.ne; i++) {
        if (cf.N[i] > 8192 || cf.s[i] < 1 || cf.s[i] > 62) {
            return HZ_ERR_UNSUPPORTED;
        }
    }
    if (canales == 2 && cf.K > 0 && (cf.sk < 1 || cf.sk > 62)) {
        return HZ_ERR_UNSUPPORTED;
    }

    costo = 10.0 * (double)cf.K;
    for (i = 0; i < cf.ne; i++) {
        costo += (double)cf.N[i] + 64.0;
    }
    if (cf.p > 0) {
        costo += 4.0 * (double)cf.p
               + ((double)(cf.p + 1) * (double)cf.W + (double)cf.p * (double)cf.p + (double)cf.W) / (double)cf.B;
    }
    if (costo > 20000.0) {
        return HZ_ERR_FORMAT;
    }
    if (cf.p > 0 && (double)cf.W * (double)cf.W / (double)cf.B > 1e7) {
        return HZ_ERR_FORMAT;
    }
    if ((double)cuadros_u32 * (double)canales > ((double)(largo - l.pos) + 64.0) * 4000.0) {
        return HZ_ERR_FORMAT;
    }

    /* A uint32_t count times sizeof(int64_t) always fits a 64-bit size_t. */
#if SIZE_MAX <= UINT32_MAX
    if ((uint64_t)cuadros_u32 > (uint64_t)(SIZE_MAX / sizeof(int64_t))) {
        return HZ_ERR_NOMEM;
    }
#endif
    cuadros = (size_t)cuadros_u32;

    mod = (Hz2ModeloResiduos *)malloc(sizeof(Hz2ModeloResiduos));
    if (!mod) {
        r = HZ_ERR_NOMEM;
        goto fin;
    }
    hz2_decodificador_iniciar(&dec, z + l.pos, largo - l.pos);

    for (c = 0; c < canales; c++) {
        res[c] = (int64_t *)malloc((cuadros ? cuadros : 1u) * sizeof(int64_t));
        if (!res[c]) {
            r = HZ_ERR_NOMEM;
            goto fin;
        }
    }

    for (c = 0; c < canales; c++) {
        hz2_modelo_iniciar(mod, cf.desp, cf.lento);
        r = hz2_decodificar_lista(&dec, mod, res[c], cuadros);
        if (r != HZ_OK) {
            goto fin;
        }
        if (c == 0 && canales == 2 && cf.K > 0) {
            ref0 = (int64_t *)malloc((cuadros ? cuadros : 1u) * sizeof(int64_t));
            if (!ref0) {
                r = HZ_ERR_NOMEM;
                goto fin;
            }
            if (cuadros > 0u) {
                memcpy(ref0, res[0], cuadros * sizeof(int64_t));
            }
        }
    }

    for (c = 0; c < canales; c++) {
        r = hz2_cadena_decodificar(res[c], cuadros, &cf, c, ref0);
        if (r != HZ_OK) {
            goto fin;
        }
    }

    if (estricto && dec.pos != dec.largo) {
        r = HZ_ERR_FORMAT;
        goto fin;
    }

    hz2_bytes_agregar(salida, cabecera, lc);
    {
        size_t n_bytes;
        uint8_t *m;
        size_t idx, k = 0u;
        if (cuadros > SIZE_MAX / (2u * (size_t)canales)) {
            r = HZ_ERR_NOMEM;
            goto fin;
        }
        n_bytes = cuadros * 2u * (size_t)canales;
        m = (uint8_t *)malloc(n_bytes ? n_bytes : 1u);
        if (!m) {
            r = HZ_ERR_NOMEM;
            goto fin;
        }
        for (idx = 0u; idx < cuadros; idx++) {
            int64_t v[2];
            if (canales == 2 && estereo == 1) {
                int64_t medio = res[0][idx];
                int64_t lado = res[1][idx];
                v[1] = hz2_res_v(medio, hz_asr64(lado, 1u));
                v[0] = hz2_sum_v(v[1], lado);
            } else {
                for (c = 0; c < canales; c++) {
                    v[c] = res[c][idx];
                }
            }
            for (c = 0; c < canales; c++) {
                uint64_t u = (uint64_t)v[c];
                m[k++] = (uint8_t)(u & 0xFFu);
                m[k++] = (uint8_t)((u >> 8) & 0xFFu);
            }
        }
        hz2_bytes_agregar(salida, m, n_bytes);
        free(m);
    }
    hz2_bytes_agregar(salida, cola, lk);
    if (salida->sin_memoria) {
        r = HZ_ERR_NOMEM;
    }

fin:
    free(res[0]);
    free(res[1]);
    free(ref0);
    free(mod);
    return r;
}

static int hz2_leer_wav_header(
    const uint8_t *datos,
    size_t largo,
    int *canales,
    size_t *inicio,
    size_t *cuadros,
    uint32_t *sample_rate
)
{
    size_t pos = 12u;
    const uint8_t *fmt = NULL;
    size_t largo_fmt = 0u;

    if (largo < 12u || memcmp(datos, "RIFF", 4u) != 0 || memcmp(datos + 8u, "WAVE", 4u) != 0) {
        return 0;
    }
    while (pos + 8u <= largo) {
        const uint8_t *cid = datos + pos;
        uint32_t tam32 = hz_rd_u32le(datos + pos + 4u);
        size_t tam = (size_t)tam32;
        size_t cuerpo = pos + 8u;
        if (memcmp(cid, "fmt ", 4u) == 0) {
            fmt = datos + cuerpo;
            largo_fmt = (tam < largo - cuerpo) ? tam : (largo - cuerpo);
        } else if (memcmp(cid, "data", 4u) == 0) {
            uint32_t etiqueta, ncan, alineado, bits, sr;
            size_t fin;
            if (!fmt || largo_fmt < 16u) {
                return 0;
            }
            etiqueta = (uint32_t)hz_rd_u16le(fmt);
            ncan = (uint32_t)hz_rd_u16le(fmt + 2u);
            sr = hz_rd_u32le(fmt + 4u);
            alineado = (uint32_t)hz_rd_u16le(fmt + 12u);
            bits = (uint32_t)hz_rd_u16le(fmt + 14u);
            if ((etiqueta != 1u && etiqueta != 0xFFFEu) || bits != 16u || (ncan != 1u && ncan != 2u)) {
                return 0;
            }
            if (alineado != 2u * ncan) {
                return 0;
            }
            fin = (tam < largo - cuerpo) ? (cuerpo + tam) : largo;
            *canales = (int)ncan;
            *inicio = cuerpo;
            *cuadros = (fin - cuerpo) / (size_t)alineado;
            *sample_rate = (sr > 0u) ? sr : 44100u;
            return 1;
        }
        if (tam > largo - cuerpo) {
            break;
        }
        pos = cuerpo + tam + (tam & 1u);
    }
    return 0;
}

int hza_hz2_decode_wav_mem(
    const uint8_t *hz_buf,
    size_t hz_len,
    uint8_t **out_wav,
    size_t *out_wav_len
)
{
    Hz2Bytes salida = {NULL, 0u, 0u, 0};
    int r;

    if (!hz_buf || !out_wav || !out_wav_len) {
        return HZ_ERR_PARAM;
    }
    *out_wav = NULL;
    *out_wav_len = 0u;

    if (hza_hz2_selftest() != HZ_OK) {
        return HZ_ERR_UNSUPPORTED;
    }

    if (hz_len >= 3u && memcmp(hz_buf, "HZ1", 3u) == 0) {
        if (hz_len < 4u) {
            return HZ_ERR_TRUNC;
        }
        r = hz2_decodificar_cuerpo(hz_buf, hz_len, &salida, 0);
        if (r != HZ_OK) {
            hz2_bytes_liberar(&salida);
            return r;
        }
    } else if (hz_len >= 3u && memcmp(hz_buf, "HZ2", 3u) == 0) {
        size_t largo_sin_crc;
        uint32_t crc_guardado;
        uint32_t crc_calc;
        if (hz_len < 8u) {
            return HZ_ERR_TRUNC;
        }
        largo_sin_crc = hz_len - 4u;
        crc_guardado = hz_rd_u32le(hz_buf + largo_sin_crc);
        r = hz2_decodificar_cuerpo(hz_buf, largo_sin_crc, &salida, 1);
        if (r != HZ_OK) {
            hz2_bytes_liberar(&salida);
            return r;
        }
        crc_calc = hz_crc32(salida.datos, salida.largo);
        if (crc_calc != crc_guardado) {
            hz2_bytes_liberar(&salida);
            return HZ_ERR_CRC;
        }
    } else {
        return HZ_ERR_FORMAT;
    }

    *out_wav = salida.datos;
    *out_wav_len = salida.largo;
    return HZ_OK;
}

int hza_hz2_decode_pcm16_mem(
    const uint8_t *hz_buf,
    size_t hz_len,
    int16_t **out_pcm,
    size_t *out_frames,
    int *out_channels,
    uint32_t *out_rate
)
{
    uint8_t *wav_data = NULL;
    size_t wav_len = 0u;
    int canales = 0;
    size_t inicio = 0u;
    size_t cuadros = 0u;
    uint32_t rate = 44100u;
    size_t n_samp;
    int16_t *pcm;
    size_t i;
    int r;

    if (!hz_buf || !out_pcm || !out_frames || !out_channels || !out_rate) {
        return HZ_ERR_PARAM;
    }
    *out_pcm = NULL;
    *out_frames = 0u;
    *out_channels = 0;
    *out_rate = 0u;

    r = hza_hz2_decode_wav_mem(hz_buf, hz_len, &wav_data, &wav_len);
    if (r != HZ_OK) {
        return r;
    }

    if (!hz2_leer_wav_header(wav_data, wav_len, &canales, &inicio, &cuadros, &rate)) {
        free(wav_data);
        return HZ_ERR_FORMAT;
    }

    if (cuadros > SIZE_MAX / (size_t)canales) {
        free(wav_data);
        return HZ_ERR_NOMEM;
    }
    n_samp = cuadros * (size_t)canales;
    if (n_samp > SIZE_MAX / sizeof(int16_t)) {
        free(wav_data);
        return HZ_ERR_NOMEM;
    }
    pcm = (int16_t *)malloc((n_samp ? n_samp : 1u) * sizeof(int16_t));
    if (!pcm) {
        free(wav_data);
        return HZ_ERR_NOMEM;
    }
    for (i = 0u; i < n_samp; i++) {
        pcm[i] = hz_rd_i16le(wav_data + inicio + 2u * i);
    }

    free(wav_data);
    *out_pcm = pcm;
    *out_frames = cuadros;
    *out_channels = canales;
    *out_rate = rate;
    return HZ_OK;
}
