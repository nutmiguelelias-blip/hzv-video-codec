/*
 * rango.c - codificador aritmetico (de rango) binario y adaptativo, y el
 * modelo de los residuos. Traduccion directa de rango.py: mismas cuentas.
 *
 * - Cada decision de si/no se guarda gastando menos de un bit cuando ya se
 *   sabe que es muy probable. La probabilidad se aprende sobre la marcha,
 *   igual al codificar y al decodificar, asi que no se guarda ninguna tabla.
 * - El esquema del rango de 32 bits con "acarreo pendiente" (cache) es el de
 *   LZMA (Igor Pavlov, dominio publico); la velocidad de aprendizaje que
 *   empieza rapida y luego se calma es una idea comun de los compresores de
 *   mezcla de contextos como PAQ (Matt Mahoney).
 */
#include <stdlib.h>
#include <string.h>

#include "hechizo.h"

#define TOPE   (1u << 24)   /* si el rango baja de aqui, se saca un byte */
#define LIMITE 60           /* desde aqui la velocidad de aprendizaje ya no cambia */

/* VEL[n] = cuanto se mueve la probabilidad despues de n usos (en 1/65536).
   Se calcula igual que en Python: int(65536 / (n + 1.5)). */
static uint32_t VEL[LIMITE + 1];

void rango_iniciar_tablas(void)
{
    for (int n = 0; n <= LIMITE; n++)
        VEL[n] = (uint32_t)(65536.0 / ((double)n + 1.5));
}

/* ------------------------------------------------------------------------- */
/* Lista de bytes que crece sola                                              */
/* ------------------------------------------------------------------------- */

void bytes_agregar(Bytes *b, const void *p, size_t n)
{
    if (b->sin_memoria || n == 0)
        return;
    if (n > b->capacidad - b->largo) {
        size_t cap = b->capacidad ? b->capacidad : 4096;
        while (cap - b->largo < n)
            cap *= 2;
        uint8_t *nuevo = realloc(b->datos, cap);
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

void bytes_byte(Bytes *b, uint8_t v)
{
    if (b->largo < b->capacidad)
        b->datos[b->largo++] = v;
    else
        bytes_agregar(b, &v, 1);
}

void bytes_liberar(Bytes *b)
{
    free(b->datos);
    memset(b, 0, sizeof *b);
}

/* ------------------------------------------------------------------------- */
/* Codificador: convierte decisiones de si/no (con su probabilidad) en bytes  */
/* ------------------------------------------------------------------------- */

void codificador_iniciar(Codificador *c)
{
    c->low = 0;
    c->rng = 0xFFFFFFFFu;
    c->cache = 0;
    c->pend = 1;
    memset(&c->out, 0, sizeof c->out);
}

/* Saca el byte mas alto de 'low', resolviendo el acarreo si lo hay. */
static void desplazar(Codificador *c)
{
    uint64_t low = c->low;
    if (low < 0xFF000000u || low > 0xFFFFFFFFu) {
        uint32_t acarreo = (uint32_t)(low >> 32);
        uint32_t t = c->cache;
        do {
            bytes_byte(&c->out, (uint8_t)((t + acarreo) & 0xFF));
            t = 0xFF;
        } while (--c->pend != 0);
        c->cache = (uint32_t)((low >> 24) & 0xFF);
    }
    c->pend++;
    c->low = (low & 0xFFFFFFu) << 8;
}

/* Guarda el bit b usando la probabilidad p[i] (de que salga 0) y la actualiza. */
static inline void cod_bit(Codificador *c, uint16_t *p, uint8_t *cn, size_t i, int b)
{
    uint32_t q = p[i];
    uint32_t n = cn[i];
    uint32_t k = VEL[n];
    if (n < LIMITE)
        cn[i] = (uint8_t)(n + 1);
    uint32_t corte = (c->rng >> 16) * q;
    if (b) {
        c->low += corte;
        c->rng -= corte;
        p[i] = (uint16_t)(q - ((q * k) >> 16));
    } else {
        c->rng = corte;
        p[i] = (uint16_t)(q + (((65536u - q) * k) >> 16));
    }
    while (c->rng < TOPE) {
        c->rng <<= 8;
        desplazar(c);
    }
}

/* Guarda n bits "crudos" (sin modelo, cada uno vale medio-medio). n <= 16. */
static inline void cod_directo(Codificador *c, uint32_t v, int n)
{
    c->rng >>= n;
    c->low += (uint64_t)v * c->rng;
    while (c->rng < TOPE) {
        c->rng <<= 8;
        desplazar(c);
    }
}

void codificador_terminar(Codificador *c)
{
    for (int i = 0; i < 5; i++)
        desplazar(c);
}

/* ------------------------------------------------------------------------- */
/* Decodificador: hace exactamente las mismas cuentas, pero al reves          */
/* ------------------------------------------------------------------------- */

/* Python agrega 16 ceros al final por si se pide algun byte de mas; pedir
   todavia mas alla es un error (en Python, IndexError). Aqui igual. */
static inline uint32_t leer_byte(Decodificador *d)
{
    if (d->pos < d->largo)
        return d->d[d->pos++];
    if (d->pos < d->largo + 16) {
        d->pos++;
        return 0;
    }
    d->error = HZ_ERR_DANADO;
    return 0;
}

/* Mete un byte mas a 'code'. En un archivo bueno 'code' nunca pasa de 32
   bits; si esta por pasar de 64, el archivo esta danado (Python seguiria con
   enteros enormes y basura; aqui se avisa). */
static inline void meter_byte(Decodificador *d)
{
    if (d->code >> 56)
        d->error = HZ_ERR_DANADO;
    d->code = (d->code << 8) | leer_byte(d);
}

void decodificador_iniciar(Decodificador *d, const uint8_t *datos, size_t largo)
{
    d->d = datos;
    d->largo = largo;
    d->pos = 0;
    d->error = HZ_OK;
    d->code = 0;
    d->rng = 0xFFFFFFFFu;
    for (int i = 0; i < 5; i++)
        d->code = (d->code << 8) | leer_byte(d);
}

static inline int dec_bit(Decodificador *d, uint16_t *p, uint8_t *cn, size_t i)
{
    uint32_t q = p[i];
    uint32_t n = cn[i];
    uint32_t k = VEL[n];
    if (n < LIMITE)
        cn[i] = (uint8_t)(n + 1);
    uint32_t corte = (d->rng >> 16) * q;
    int b;
    if (d->code < corte) {
        d->rng = corte;
        p[i] = (uint16_t)(q + (((65536u - q) * k) >> 16));
        b = 0;
    } else {
        d->code -= corte;
        d->rng -= corte;
        p[i] = (uint16_t)(q - ((q * k) >> 16));
        b = 1;
    }
    while (d->rng < TOPE) {
        d->rng <<= 8;
        meter_byte(d);
    }
    return b;
}

static inline uint64_t dec_directo(Decodificador *d, int n)
{
    d->rng >>= n;
    uint64_t v = d->code / d->rng;
    d->code -= v * d->rng;
    while (d->rng < TOPE) {
        d->rng <<= 8;
        meter_byte(d);
    }
    if (v >> n)                 /* en un archivo bueno v siempre cabe en n bits */
        d->error = HZ_ERR_DANADO;
    return v;
}

/* ------------------------------------------------------------------------- */
/* Modelo de los residuos (lo que queda despues de predecir)                  */
/*                                                                            */
/* Para cada residuo e:                                                       */
/*   u = |e|, b = cuantos bits tiene u (0 si u = 0).                          */
/*   1) b va con un arbol de 6 decisiones; las probabilidades dependen del    */
/*      "contexto" = tamano reciente de los residuos (promedio movil).        */
/*   2) si u > 0: el signo (contexto: signo del residuo anterior).            */
/*   3) los 2 bits que siguen al bit mas alto de u, con probabilidades        */
/*      propias; los bits de abajo van crudos (casi no se pueden predecir).   */
/* ------------------------------------------------------------------------- */

void modelo_iniciar(ModeloResiduos *m, int desp, int lento)
{
    m->desp = desp;
    m->lento = lento;
    for (int i = 0; i < 12288; i++) {
        m->pa[i] = 32768;
        m->ca[i] = 0;
    }
    for (int i = 0; i < 4096; i++) {
        m->pm1[i] = 32768;
        m->cm1[i] = 0;
    }
    for (int i = 0; i < 8192; i++) {
        m->pm2[i] = 32768;
        m->cm2[i] = 0;
    }
    for (int i = 0; i < 3; i++) {
        m->ps[i] = 32768;
        m->cs[i] = 0;
    }
    m->A = (uint64_t)8 << desp;          /* promedio rapido de |e| (por 2^desp) */
    m->S = (uint64_t)8 << (desp + 3);    /* promedio lento de |e| (por 2^(desp+3)) */
    m->prev = 0;
}

/* Cuantos bits tiene x (como int.bit_length() de Python). */
static inline int largo_bits(uint64_t x)
{
    return x ? 64 - __builtin_clzll(x) : 0;
}

/* Contexto (2 por octava del promedio A) y "f": promedio lento por debajo
   (0), igual (1) o por encima (2) del rapido. Devuelve la base del arbol. */
static inline size_t base_contexto(uint64_t A, uint64_t S, int lento, int *ctx_salida)
{
    int q = largo_bits(A);
    int ctx = q >= 2 ? ((q << 1) | (int)((A >> (q - 2)) & 1)) : q;
    if (ctx > 63)
        ctx = 63;
    int f = 0;
    if (lento) {
        int qs = largo_bits(S) - 3;
        f = qs < q ? 0 : (qs == q ? 1 : 2);
    }
    *ctx_salida = ctx;
    return (size_t)(ctx * 3 + f) << 6;
}

void codificar_lista(Codificador *c, ModeloResiduos *m, const int64_t *valores, size_t cuantos)
{
    uint64_t A = m->A, S = m->S;
    int prev = m->prev;
    const int dsp = m->desp, dsl = m->desp + 3, lento = m->lento;
    for (size_t j = 0; j < cuantos; j++) {
        int64_t e = valores[j];
        uint64_t u = e < 0 ? (uint64_t)0 - (uint64_t)e : (uint64_t)e;
        int ctx;
        size_t base = base_contexto(A, S, lento, &ctx);
        int b = largo_bits(u);
        /* 1) tamano b con arbol de 6 decisiones (del bit alto al bajo) */
        size_t nodo = 1;
        for (int k = 5; k >= 0; k--) {
            int t = (b >> k) & 1;
            cod_bit(c, m->pa, m->ca, base | nodo, t);
            nodo = (nodo << 1) | (size_t)t;
        }
        if (u) {
            /* 2) signo */
            int neg = e < 0;
            cod_bit(c, m->ps, m->cs, (size_t)prev, neg);
            /* 3) mantisa */
            if (b >= 2) {
                uint64_t mm = u - ((uint64_t)1 << (b - 1));
                size_t i1 = ((size_t)b << 6) | (size_t)ctx;
                int t1 = (int)((mm >> (b - 2)) & 1);
                cod_bit(c, m->pm1, m->cm1, i1, t1);
                if (b >= 3) {
                    int t2 = (int)((mm >> (b - 3)) & 1);
                    cod_bit(c, m->pm2, m->cm2, (i1 << 1) | (size_t)t1, t2);
                    int r = b - 3;
                    if (r) {
                        uint64_t resto = mm & (((uint64_t)1 << r) - 1);
                        while (r > 16) {
                            r -= 16;
                            cod_directo(c, (uint32_t)((resto >> r) & 0xFFFF), 16);
                        }
                        cod_directo(c, (uint32_t)(resto & (((uint64_t)1 << r) - 1)), r);
                    }
                }
            }
            prev = neg ? 2 : 1;
        } else {
            prev = 0;
        }
        A = A - (A >> dsp) + u;
        S = S - (S >> dsl) + u;
    }
    m->A = A;
    m->S = S;
    m->prev = prev;
}

int decodificar_lista(Decodificador *d, ModeloResiduos *m, int64_t *salida, size_t cuantos)
{
    uint64_t A = m->A, S = m->S;
    int prev = m->prev;
    const int dsp = m->desp, dsl = m->desp + 3, lento = m->lento;
    for (size_t j = 0; j < cuantos; j++) {
        int ctx;
        size_t base = base_contexto(A, S, lento, &ctx);
        size_t nodo = 1;
        for (int t = 0; t < 6; t++)
            nodo = (nodo << 1) | (size_t)dec_bit(d, m->pa, m->ca, base | nodo);
        int b = (int)nodo - 64;
        uint64_t u;
        if (b == 0) {
            u = 0;
            salida[j] = 0;
            prev = 0;
        } else {
            int neg = dec_bit(d, m->ps, m->cs, (size_t)prev);
            if (b == 1) {
                u = 1;
            } else {
                size_t i1 = ((size_t)b << 6) | (size_t)ctx;
                int t1 = dec_bit(d, m->pm1, m->cm1, i1);
                uint64_t mm;
                if (b == 2) {
                    mm = (uint64_t)t1;
                } else {
                    int t2 = dec_bit(d, m->pm2, m->cm2, (i1 << 1) | (size_t)t1);
                    int r = b - 3;
                    uint64_t resto = 0;
                    if (r) {
                        int rr = r;
                        while (rr > 16) {
                            rr -= 16;
                            resto = (resto << 16) | dec_directo(d, 16);
                        }
                        resto = (resto << rr) | dec_directo(d, rr);
                    }
                    mm = ((((uint64_t)t1 << 1) | (uint64_t)t2) << r) | resto;
                }
                u = ((uint64_t)1 << (b - 1)) + mm;
            }
            /* ningun archivo bueno tiene residuos tan grandes */
            if (u >= (uint64_t)GUARDA_RESIDUO)
                return d->error ? d->error : HZ_ERR_RANGO;
            salida[j] = neg ? -(int64_t)u : (int64_t)u;
            prev = neg ? 2 : 1;
        }
        A = A - (A >> dsp) + u;
        S = S - (S >> dsl) + u;
        if (d->error)
            return d->error;
    }
    m->A = A;
    m->S = S;
    m->prev = prev;
    return HZ_OK;
}
