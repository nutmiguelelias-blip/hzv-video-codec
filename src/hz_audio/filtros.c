/*
 * filtros.c - etapas de prediccion del hechizo, version en C.
 *
 * Cada funcion es la traduccion de la de filtros.py, con las mismas cuentas
 * y en el mismo orden. Las ideas vienen de los mismos lugares (sin copiar
 * codigo): prefiltro 31/32 y filtros NLMS de signo-signo en cascada, de
 * Monkey's Audio (Matthew T. Ashland); LPC "hacia atras", idea clasica
 * (por ejemplo el G.728 de la UIT); Levinson-Durbin, el metodo de siempre.
 *
 * Reglas para que el resultado sea IDENTICO al de Python:
 *  1. Donde Python usa numpy con int64, aqui se usan enteros de 64 bits que
 *     "dan la vuelta" igual que numpy (ver mul_v y sum_v).
 *  2. Donde Python usa sus enteros sin limite, aqui se comprueba que el numero
 *     quepa; si no cabe, el archivo esta danado y se avisa (nunca pasa con
 *     archivos buenos).
 *  3. Los decimales de verdad (con redondeo) solo estan en Levinson-Durbin:
 *     mismas operaciones, en el mismo orden, sin fusionar multiplicaciones con
 *     sumas (por eso el pragma de abajo y la opcion -ffp-contract=off).
 *  4. Para ir rapido, algunas cuentas de ENTEROS se hacen con "double" (ver
 *     "El truco de la velocidad"): solo cuando se comprueba antes que todos
 *     los numeros caben exactos, asi que el resultado es el mismo entero.
 */
#pragma STDC FP_CONTRACT OFF

/* Candados de compilacion: estas opciones cambian los decimales de Levinson y
   el WAV podria salir distinto SIN avisar. Mejor que no compile. */
#if defined(__FAST_MATH__)
#  error "hechizo: no compiles con -ffast-math ni -Ofast: cambian los decimales y el resultado."
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#  error "hechizo: Visual Studio (MSVC) no esta soportado; usa clang o gcc."
#endif
#include <float.h>
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#  error "hechizo: los decimales deben ir en doble precision exacta (FLT_EVAL_METHOD 0; por ejemplo SSE2 en 64 bits)."
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "hechizo.h"

/* ------------------------------------------------------------------------- */
/* Ayudas                                                                     */
/* ------------------------------------------------------------------------- */

/* Multiplicar y sumar enteros de 64 bits "dando la vuelta" si no caben, como
   hace numpy. En C eso solo esta permitido con enteros sin signo, asi que se
   pasa por ellos y se regresa. (Con archivos buenos nunca se da la vuelta.) */
static inline int64_t mul_v(int64_t a, int64_t b)
{
    return (int64_t)((uint64_t)a * (uint64_t)b);
}

static inline int64_t sum_v(int64_t a, int64_t b)
{
    return (int64_t)((uint64_t)a + (uint64_t)b);
}

static inline int64_t res_v(int64_t a, int64_t b)
{
    return (int64_t)((uint64_t)a - (uint64_t)b);
}

/* (v + 2^(s-1)) >> s, es decir, dividir entre 2^s redondeando, sin que la
   suma se desborde: se toma la parte entera y luego se mira si lo que sobra
   llega a la mitad. Python lo hace con sus enteros sin limite. */
static inline int64_t redondear(int64_t v, int s)
{
    uint64_t mascara = ((uint64_t)1 << s) - 1;
    uint64_t mitad = (uint64_t)1 << (s - 1);
    return (v >> s) + (int64_t)(((uint64_t)v & mascara) >= mitad);
}

/* Verdadero si una senal reconstruida salio de lo posible: archivo danado. */
static inline int fuera(int64_t v)
{
    return v >= GUARDA_SENAL || v <= -GUARDA_SENAL;
}

static inline int64_t recorta16(int64_t v)
{
    return v < -32768 ? -32768 : (v > 32767 ? 32767 : v);
}

/* ------------------------------------------------------------------------- */
/* Prefiltro fijo de primer orden: y[n] = x[n] - (31*x[n-1]) >> 5             */
/* ------------------------------------------------------------------------- */

void prefiltro_cod(const int64_t *x, int64_t *y, size_t n)
{
    /* Se recorre de atras hacia adelante: asi funciona aunque y sea x. */
    for (size_t i = n; i-- > 1;)
        y[i] = x[i] - ((31 * x[i - 1]) >> 5);
    if (n)
        y[0] = x[0];
}

/* 'ant' es lo unico que recuerda el prefiltro: la ultima muestra. */
int prefiltro_dec_trozo(int64_t *ant, const int64_t *e, int64_t *y, size_t desde, size_t hasta)
{
    int64_t a = *ant;
    for (size_t i = desde; i < hasta; i++) {
        a = e[i] + ((31 * a) >> 5);          /* |e| y |a| < 2^56: cabe */
        if (fuera(a)) {
            *ant = a;
            return HZ_ERR_RANGO;
        }
        y[i] = a;
    }
    *ant = a;
    return HZ_OK;
}

int prefiltro_dec(const int64_t *e, int64_t *y, size_t n)
{
    int64_t ant = 0;
    return prefiltro_dec_trozo(&ant, e, y, 0, n);
}

/* ------------------------------------------------------------------------- */
/* Filtro adaptativo NLMS de signo-signo (estilo Monkey's Audio)              */
/* ------------------------------------------------------------------------- */

/* --- El truco de la velocidad (sin perder exactitud) ---
   Un "double" (decimal de doble precision) guarda EXACTO cualquier entero de
   hasta 53 bits, y sumarlos o multiplicarlos tambien da exacto mientras los
   resultados no pasen de 2^53. Los procesadores hacen varias cuentas de
   decimales a la vez (instrucciones SIMD), asi que la suma de 1024 productos
   sale mucho mas rapido que con enteros de 64 bits, y con el MISMO resultado.
   Condicion: |coeficiente| * N * 32768 <= 2^52 (con margen). Se revisa cada
   REVISION muestras; si algun dia no se cumple, se sigue por el camino entero
   (lento, pero exacto siempre). Con musica real nunca hace falta. */
#define REVISION 4096
#define RELLENO_AC 16     /* ceros extra al final para la autocorrelacion */
#define ROLLO 65536      /* muestras entre cada "enrollado" de la historia */

typedef double v4d __attribute__((vector_size(32)));

static inline v4d carga4(const double *p)
{
    v4d v;
    memcpy(&v, p, sizeof v);
    return v;
}

/* Suma de a[j]*b[j] con 16 sumas parciales a la vez. Solo para enteros
   guardados como decimales que cumplen la condicion de arriba: entonces cada
   suma es exacta y el orden no cambia el resultado. */
static double punto_generico(const double *a, const double *b, size_t n)
{
    v4d s0 = {0.0, 0.0, 0.0, 0.0}, s1 = s0, s2 = s0, s3 = s0;
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        s0 += carga4(a + j) * carga4(b + j);
        s1 += carga4(a + j + 4) * carga4(b + j + 4);
        s2 += carga4(a + j + 8) * carga4(b + j + 8);
        s3 += carga4(a + j + 12) * carga4(b + j + 12);
    }
    v4d t = (s0 + s1) + (s2 + s3);
    double s = (t[0] + t[1]) + (t[2] + t[3]);
    for (; j < n; j++)
        s += a[j] * b[j];
    return s;
}

/* El corazon del filtro, en UNA sola pasada por los coeficientes:
       w[j] = w[j] + sg * ad[j]     (aprender con la muestra actual)
       suma = suma + w[j] * h[j]    (prediccion de la muestra siguiente)
   sg es +1, -1 o 0 (el signo del error). Todo son enteros chicos guardados
   como decimales, asi que el resultado es exacto en cualquier orden. */
static double nucleo_generico(double *w, const double *ad, const double *h,
                              size_t N, double sg)
{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t j = 0;
    for (; j + 4 <= N; j += 4) {
        double v0 = w[j] + sg * ad[j], v1 = w[j + 1] + sg * ad[j + 1];
        double v2 = w[j + 2] + sg * ad[j + 2], v3 = w[j + 3] + sg * ad[j + 3];
        w[j] = v0;
        w[j + 1] = v1;
        w[j + 2] = v2;
        w[j + 3] = v3;
        s0 += v0 * h[j];
        s1 += v1 * h[j + 1];
        s2 += v2 * h[j + 2];
        s3 += v3 * h[j + 3];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; j < N; j++) {
        double v = w[j] + sg * ad[j];
        w[j] = v;
        s += v * h[j];
    }
    return s;
}

/* Autocorrelacion r[k] = suma de x[i]*x[i+k] para k = 0..p (enteros guardados
   como decimales, con la condicion de exactitud ya revisada). x debe traer
   ceros de relleno despues de x[n-1] (ver RELLENO_AC). */
static void autocorr_generico(const double *x, size_t n, int p, double *r)
{
    for (int k = 0; k <= p; k++)
        r[k] = punto_generico(x, x + k, n - (size_t)k);
}

#if defined(__x86_64__) && !defined(HZ_SIN_AVX2)
#include <immintrin.h>
#if defined(_MSC_VER)
#  include <intrin.h>
#endif
#define HZ_CON_AVX2 1

/* Las mismas dos cuentas con instrucciones AVX2 y FMA: 4 decimales a la vez
   y "multiplicar y sumar" en un solo paso. Solo se usan si el procesador las
   tiene (se revisa al arrancar). FMA tambien es exacto aqui: los numeros son
   enteros chicos y el resultado cabe sin redondear. */
__attribute__((target("avx2,fma")))
static double nucleo_avx2(double *w, const double *ad, const double *h,
                          size_t N, double sg)
{
    __m256d g = _mm256_set1_pd(sg);
    __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
    size_t j = 0;
    for (; j + 16 <= N; j += 16) {
        __m256d w0 = _mm256_fmadd_pd(g, _mm256_loadu_pd(ad + j), _mm256_loadu_pd(w + j));
        __m256d w1 = _mm256_fmadd_pd(g, _mm256_loadu_pd(ad + j + 4), _mm256_loadu_pd(w + j + 4));
        __m256d w2 = _mm256_fmadd_pd(g, _mm256_loadu_pd(ad + j + 8), _mm256_loadu_pd(w + j + 8));
        __m256d w3 = _mm256_fmadd_pd(g, _mm256_loadu_pd(ad + j + 12), _mm256_loadu_pd(w + j + 12));
        _mm256_storeu_pd(w + j, w0);
        _mm256_storeu_pd(w + j + 4, w1);
        _mm256_storeu_pd(w + j + 8, w2);
        _mm256_storeu_pd(w + j + 12, w3);
        s0 = _mm256_fmadd_pd(w0, _mm256_loadu_pd(h + j), s0);
        s1 = _mm256_fmadd_pd(w1, _mm256_loadu_pd(h + j + 4), s1);
        s2 = _mm256_fmadd_pd(w2, _mm256_loadu_pd(h + j + 8), s2);
        s3 = _mm256_fmadd_pd(w3, _mm256_loadu_pd(h + j + 12), s3);
    }
    double r[4];
    _mm256_storeu_pd(r, _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
    double s = (r[0] + r[1]) + (r[2] + r[3]);
    for (; j < N; j++) {
        double v = w[j] + sg * ad[j];
        w[j] = v;
        s += v * h[j];
    }
    return s;
}

/* La autocorrelacion en una sola pasada para 8 retardos a la vez: se lee
   cada x[i] una vez y se multiplica por x[i+k] de los 8 retardos. Los ceros
   del relleno no cambian ninguna suma. */
__attribute__((target("avx2,fma")))
static void autocorr_avx2(const double *x, size_t n, int p, double *r)
{
    size_t n4 = (n + 3) & ~(size_t)3;       /* n redondeado hacia arriba a multiplo de 4 */
    for (int k0 = 0; k0 <= p; k0 += 8) {
        __m256d a[8];
        for (int g = 0; g < 8; g++)
            a[g] = _mm256_setzero_pd();
        for (size_t i = 0; i < n4; i += 4) {
            __m256d xi = _mm256_loadu_pd(x + i);
            const double *y = x + i + (size_t)k0;
            for (int g = 0; g < 8; g++)
                a[g] = _mm256_fmadd_pd(xi, _mm256_loadu_pd(y + g), a[g]);
        }
        for (int g = 0; g < 8 && k0 + g <= p; g++) {
            double t[4];
            _mm256_storeu_pd(t, a[g]);
            r[k0 + g] = (t[0] + t[1]) + (t[2] + t[3]);
        }
    }
}
#endif

typedef double (*FuncNucleo)(double *, const double *, const double *, size_t, double);

static FuncNucleo nucleo = nucleo_generico;
typedef void (*FuncAutocorr)(const double *, size_t, int, double *);
static FuncAutocorr autocorr = autocorr_generico;

/* Se llama una vez al arrancar: si el procesador tiene AVX2 y FMA, se usan
   las versiones rapidas. Los resultados son los mismos con unas u otras. */
void filtros_iniciar(void)
{
#ifdef HZ_CON_AVX2
#  if defined(_MSC_VER)
    int info1[4] = {0, 0, 0, 0};
    int info7[4] = {0, 0, 0, 0};
    __cpuid(info1, 1);
    __cpuidex(info7, 7, 0);
    int has_fma     = (info1[2] & (1 << 12)) != 0;
    int has_osxsave = (info1[2] & (1 << 27)) != 0;
    int has_avx2    = (info7[1] & (1 << 5))  != 0;
    if (has_fma && has_osxsave && has_avx2 && ((_xgetbv(0) & 6u) == 6u)) {
        nucleo = nucleo_avx2;
        autocorr = autocorr_avx2;
    }
#  else
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        nucleo = nucleo_avx2;
        autocorr = autocorr_avx2;
    }
#  endif
#endif
}

/* Todo lo que un filtro NLMS recuerda entre una muestra y la siguiente. Asi
   se puede procesar la senal por trozos (para la "linea de produccion" del
   decodificador) y el resultado es el mismo que de una sola vez. */
struct EtapaNLMS {
    size_t NN, largo, i, revisar;
    int s, decodificar, rapido;
    double lim, acc;
    int64_t prom;
    double *hd, *ad, *w;
    int16_t *h16;
    int8_t *d8;
    int64_t *w64;
    int *sh;
};

void nlms_liberar(EtapaNLMS *e)
{
    if (!e)
        return;
    free(e->hd);
    free(e->ad);
    free(e->h16);
    free(e->d8);
    free(e->w);
    free(e->w64);
    free(e->sh);
    free(e);
}

EtapaNLMS *nlms_nueva(int N, int s, int decodificar, int *error)
{
    *error = HZ_OK;
    if (N < 0 || N > 8192 || s < 1 || s > 62) {
        *error = HZ_ERR_PARAMETROS;
        return NULL;
    }
    EtapaNLMS *e = calloc(1, sizeof *e);
    if (!e) {
        *error = HZ_ERR_MEMORIA;
        return NULL;
    }
    size_t NN = (size_t)N;
    e->NN = NN;
    e->s = s;
    e->decodificar = decodificar;
    /* La historia de la entrada (recortada a 16 bits) y el paso de
       aprendizaje de cada muestra (+-32, +-16, +-8 o 0) se guardan como
       decimales para el camino rapido y como enteros para el de respaldo.
       No se guarda la cancion entera: solo un arreglo corto de N + ROLLO
       lugares que se "enrolla" (ver el final del ciclo). La ventana de la
       muestra actual son los N lugares antes de 'i'. Al inicio son ceros. */
    e->largo = NN + ROLLO;
    e->hd = calloc(e->largo, sizeof *e->hd);     /* historia, decimal */
    e->ad = calloc(e->largo, sizeof *e->ad);     /* paso ya achicado por la edad, decimal */
    e->h16 = calloc(e->largo, sizeof *e->h16);   /* historia, entero */
    e->d8 = calloc(e->largo, sizeof *e->d8);     /* paso, entero */
    e->w = calloc(NN + 1, sizeof *e->w);         /* coeficientes (camino rapido) */
    e->w64 = calloc(NN + 1, sizeof *e->w64);     /* coeficientes (camino de respaldo) */
    e->sh = malloc((NN + 1) * sizeof *e->sh);
    if (!e->hd || !e->ad || !e->h16 || !e->d8 || !e->w || !e->w64 || !e->sh) {
        nlms_liberar(e);
        *error = HZ_ERR_MEMORIA;
        return NULL;
    }
    /* Edad 1 (la muestra mas nueva): paso completo; edad 2: la mitad;
       edades 3 a 8: un cuarto; 9 o mas: un octavo. */
    for (int j = 0; j < N; j++) {
        int edad = N - j;
        e->sh[j] = edad == 1 ? 0 : (edad == 2 ? 1 : (edad <= 8 ? 2 : 3));
    }
#ifdef HZ_PROBAR_RESPALDO
    e->lim = 0.0;                          /* para probar: siempre el camino entero */
#else
    e->lim = ldexp(1.0, 37) / (double)(N ? N : 1);
#endif
    e->rapido = 1;
    e->revisar = 0;
    e->acc = 0.0;                          /* suma de productos lista para la muestra n */
    e->i = NN;                             /* lugar de la muestra actual en la historia */
    e->prom = 0;                           /* promedio movil de |entrada| */
    return e;
}

/* Procesa las muestras desde..hasta-1 (hay que llamarla con trozos seguidos,
   empezando en 0). entrada y salida pueden ser el mismo arreglo. */
int nlms_procesar(EtapaNLMS *e, const int64_t *entrada, int64_t *salida,
                  size_t desde, size_t hasta)
{
    /* copias locales: el compilador las guarda en registros */
    const size_t NN = e->NN, largo = e->largo;
    const int s = e->s, decodificar = e->decodificar;
    const double lim = e->lim;
    double *hd = e->hd, *ad = e->ad, *w = e->w;
    int16_t *h16 = e->h16;
    int8_t *d8 = e->d8;
    int64_t *w64 = e->w64;
    const int *sh = e->sh;
    int rapido = e->rapido;
    size_t revisar = e->revisar, i = e->i;
    double acc = e->acc;
    int64_t prom = e->prom;
    int resultado = HZ_OK;

    for (size_t n = desde; n < hasta; n++) {
        if (rapido && n == revisar) {
            /* que los coeficientes no puedan pasar el limite antes de la
               proxima revision (cada muestra los mueve 32 como mucho) */
            double mayor = 0.0;
            for (size_t j = 0; j < NN; j++)
                mayor = fmax(mayor, fabs(w[j]));
            if (mayor + 32.0 * REVISION > lim) {
                rapido = 0;
                for (size_t j = 0; j < NN; j++)
                    w64[j] = (int64_t)w[j];     /* enteros exactos: no se pierde nada */
            }
            revisar = n + REVISION;
        }

        int64_t suma;
        if (rapido) {
            suma = (int64_t)acc;
        } else {
            const int16_t *hv = h16 + (i - NN);  /* ventana de esta muestra */
            suma = 0;
            for (size_t j = 0; j < NN; j++)
                suma = sum_v(suma, mul_v(w64[j], hv[j]));
        }
        int64_t pred = redondear(suma, s);

        int64_t x, err;
        if (decodificar) {
            err = entrada[n];
            x = err + pred;                 /* |err| < 2^56, |pred| < 2^62: cabe */
            if (fuera(x)) {
                resultado = HZ_ERR_RANGO;
                goto fin;
            }
            salida[n] = x;
        } else {
            x = entrada[n];
            err = x - pred;
            salida[n] = err;
        }

        /* paso de aprendizaje para esta muestra: mas grande si es "fuerte".
           Es lo mismo que "si a > 3*prom: 32; si no, si a > 4*prom/3: 16;
           si no, si a: 8; si no: 0", pero con cuentas en vez de preguntas
           (el procesador adivina mal las preguntas y pierde tiempo). */
        int64_t a = x >= 0 ? x : -x;
        int dd = 8 * (a != 0) + 8 * (a > (prom * 4) / 3) + 16 * (a > prom * 3);
        int8_t paso = (int8_t)(x < 0 ? -dd : dd);
        int16_t hx = (int16_t)recorta16(x);
        d8[i] = paso;
        h16[i] = hx;
        hd[i] = (double)hx;
        prom += (a - prom) >> 4;

        /* aprender: mover los coeficientes segun el signo del error */
        if (rapido) {
            double sg = (double)((err > 0) - (err < 0));
            acc = nucleo(w, ad + (i - NN), hd + (i - NN) + 1, NN, sg);   /* aprende y prepara la siguiente */
            /* envejecer los pasos guardados para la muestra siguiente: el de
               esta muestra entra completo (edad 1); los que cumplen edad 2,
               3 y 9 se parten a la mitad. Como son multiplos de 8, partirlos
               da exactamente paso >> 1, >> 2 y >> 3. */
            if (NN) {
                ad[i] = (double)paso;
                ad[i - 1] *= 0.5;
                if (i >= 2)
                    ad[i - 2] *= 0.5;
                if (i >= 8)
                    ad[i - 8] *= 0.5;
            }
        } else if (err != 0) {
            const int8_t *dv = d8 + (i - NN);
            if (err > 0) {
                for (size_t j = 0; j < NN; j++)
                    w64[j] = sum_v(w64[j], dv[j] >> sh[j]);
            } else {
                for (size_t j = 0; j < NN; j++)
                    w64[j] = res_v(w64[j], dv[j] >> sh[j]);
            }
        }

        /* Enrollar: cuando el arreglo se llena, las ultimas N muestras (la
           ventana de la siguiente) se copian al principio y se sigue desde
           ahi. Asi la memoria no crece con el largo de la cancion. */
        if (++i == largo) {
            memmove(hd, hd + ROLLO, NN * sizeof *hd);
            memmove(ad, ad + ROLLO, NN * sizeof *ad);
            memmove(h16, h16 + ROLLO, NN * sizeof *h16);
            memmove(d8, d8 + ROLLO, NN * sizeof *d8);
            i = NN;
        }
    }

fin:
    e->rapido = rapido;
    e->revisar = revisar;
    e->i = i;
    e->acc = acc;
    e->prom = prom;
    return resultado;
}

int etapa_nlms(const int64_t *entrada, int64_t *salida, size_t total,
               int N, int s, int decodificar)
{
    int r;
    EtapaNLMS *e = nlms_nueva(N, s, decodificar, &r);
    if (!e)
        return r;
    r = nlms_procesar(e, entrada, salida, 0, total);
    nlms_liberar(e);
    return r;
}

/* ------------------------------------------------------------------------- */
/* LPC "hacia atras": coeficientes calculados con muestras ya conocidas       */
/* ------------------------------------------------------------------------- */

typedef struct {
    size_t largo;       /* para que largo esta calculada (0 = ninguna) */
    int64_t *v;
} Ventana;

/* Ventana de Welch (una parabola) calculada SOLO con enteros, de 0 a 256. */
static int ventana_welch(Ventana *vn, size_t W)
{
    if (vn->largo == W)
        return HZ_OK;
    free(vn->v);
    vn->v = malloc((W + 1) * sizeof *vn->v);
    if (!vn->v) {
        vn->largo = 0;
        return HZ_ERR_MEMORIA;
    }
    vn->largo = W;
    int64_t D = (int64_t)W + 1;
    for (size_t n = 0; n < W; n++) {
        int64_t t = 2 * (int64_t)n - ((int64_t)W - 1);
        vn->v[n] = ((D * D - t * t) * 256) / (D * D);   /* todo positivo: / = piso */
    }
    return HZ_OK;
}

/* Levinson-Durbin con decimales de doble precision, en el MISMO orden que
   _levinson de Python. Devuelve a[1..p] en salida[0..p-1]. */
static void levinson(const double *r, int p, double *salida)
{
    double a[257], nuevo[257];
    for (int i = 0; i <= p; i++)
        a[i] = 0.0;
    double err = r[0];
    if (err > 0.0) {
        for (int i = 1; i <= p; i++) {
            double acc = r[i];
            for (int j = 1; j < i; j++)
                acc -= a[j] * r[i - j];
            double k = acc / err;
            if (k >= 1.0 || k <= -1.0)
                break;
            memcpy(nuevo, a, sizeof(double) * (size_t)(p + 1));
            nuevo[i] = k;
            for (int j = 1; j < i; j++)
                nuevo[j] = a[j] - k * a[i - j];
            memcpy(a, nuevo, sizeof(double) * (size_t)(p + 1));
            err *= (1.0 - k * k);
            if (err <= 0.0)
                break;
        }
    }
    for (int i = 1; i <= p; i++)
        salida[i - 1] = a[i];
}

/* ---- Autoprueba ----
   Hay una opcion que los candados de arriba no pueden ver: "-ffp-contract=fast"
   (juntar multiplicar y sumar en un solo paso, FMA). Por eso, al arrancar, el
   programa calcula Levinson con numeros fijos y compara el resultado BIT A BIT
   con el que da Python. Si no coincide, esta compilacion no es de fiar. */
/* Bloque 41 del chirp de 88 a 22 090 Hz (revision PO-01), sacado del Python
   sellado: r[0..32] y lo que su _levinson devuelve, bit a bit. */
static const double AUTO_R[33] = {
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
    0x1.c9b18a491cd1cp+31,
};
static const double AUTO_A[32] = {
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
    0x1.372970997a83dp-4,
};

int filtros_autoprueba(void)
{
    double r[33], a[32];
    /* "volatile": que el compilador no pueda hacer la cuenta de antemano; asi
       se prueba la cuenta de verdad, la misma que usa el codec. */
    const volatile double *fuente = AUTO_R;
    for (int i = 0; i < 33; i++)
        r[i] = fuente[i];
    levinson(r, 32, a);
    return memcmp(a, AUTO_A, sizeof a) == 0;
}

/* Igual que round(x) de Python: al entero mas cercano y, si queda justo a la
   mitad, al numero par. (round de C redondea las mitades lejos del cero.) */
static double redondeo_python(double x)
{
    double r = round(x);
    if (fabs(x - r) == 0.5)
        r = 2.0 * round(x / 2.0);
    return r;
}

/* Coeficientes LPC enteros calculados SOLO con las muestras anteriores a n0.
   El decodificador ya conoce esas muestras, asi que llega al mismo resultado.
   'fin' apunta justo despues de la ultima muestra conocida (la n0 - 1); antes
   de 'fin' hay por lo menos min(n0, W) muestras. */
static int coeficientes_atras(const int64_t *fin, size_t n0, int p, uint32_t W, int Q,
                              Ventana *vn, int64_t *xw, double *xd, int64_t *c)
{
    size_t largo = n0 < (size_t)W ? n0 : (size_t)W;
    for (int j = 0; j < p; j++)
        c[j] = 0;
    if (largo < (size_t)4 * (size_t)p)
        return HZ_OK;
    const int64_t *seg = fin - largo;
    int r0 = ventana_welch(vn, largo);
    if (r0)
        return r0;
    uint64_t mayor = 0;                                 /* el |xw| mas grande */
    for (size_t i = 0; i < largo; i++) {
        xw[i] = mul_v(seg[i], vn->v[i]) >> 8;          /* senal con ventana */
        uint64_t m = xw[i] < 0 ? (uint64_t)0 - (uint64_t)xw[i] : (uint64_t)xw[i];
        if (m > mayor)
            mayor = m;
    }

    /* Autocorrelacion exacta en enteros, luego a decimal (como float(int(..))).
       Camino rapido: si mayor^2 * largo < 2^52, todas las sumas caben exactas
       en decimales (mismo truco que en los filtros NLMS) y da el mismo numero. */
    double r[257];
#ifdef HZ_PROBAR_RESPALDO
    int rapido = 0;
#else
    int rapido = mayor < ((uint64_t)1 << 26) && mayor * mayor <= (((uint64_t)1 << 52) / largo);
#endif
    if (rapido) {
        for (size_t i = 0; i < largo; i++)
            xd[i] = (double)xw[i];
        for (size_t i = largo; i < largo + (size_t)p + RELLENO_AC; i++)
            xd[i] = 0.0;                                /* relleno de ceros */
        autocorr(xd, largo, p, r);
    } else {
        for (int k = 0; k <= p; k++) {
            uint64_t acc = 0;
            for (size_t i = 0; i + (size_t)k < largo; i++)
                acc += (uint64_t)xw[i] * (uint64_t)xw[i + (size_t)k];
            r[k] = (double)(int64_t)acc;
        }
    }
    if (r[0] <= 0.0)
        return HZ_OK;
    /* pequena correccion de ruido blanco y ventana de retardos (estabilidad) */
    r[0] *= 1.0 + 1e-5;
    for (int k = 1; k <= p; k++)
        r[k] *= 1.0 - (double)(k * k) * 2e-6;

    double a[256];
    levinson(r, p, a);
    double escala = (double)((uint64_t)1 << Q);
    const double lim = 4194304.0;                      /* 2^22 */
    for (int j = 0; j < p; j++) {
        double v = redondeo_python(a[j] * escala);
        if (!isfinite(v))
            return HZ_ERR_RANGO;    /* Python tambien se detiene aqui */
        c[j] = v > lim ? (int64_t)lim : (v < -lim ? -(int64_t)lim : (int64_t)v);
    }
    return HZ_OK;
}

/* Todo lo que el LPC recuerda: sus coeficientes y su propia copia de la
   senal original (la que el decodificador ya conoce). Por tener su propia
   copia puede trabajar "en el mismo lugar" y por trozos. */
struct EtapaLPC {
    int p, Q, decodificar;
    uint32_t B, W;
    size_t K;           /* cuantas muestras pasadas hacen falta: max(W, p) */
    size_t L;           /* largo del arreglo de historia (K + ROLLO) */
    size_t base, cnt;   /* hb[0..cnt) guarda x[base .. base + cnt) */
    size_t prox;        /* muestra donde toca recalcular los coeficientes */
    int64_t *hb, *xw;
    double *xd;
    Ventana vn;
    int64_t c[256];
};

void lpc_liberar(EtapaLPC *e)
{
    if (!e)
        return;
    free(e->hb);
    free(e->xw);
    free(e->xd);
    free(e->vn.v);
    free(e);
}

EtapaLPC *lpc_nueva(int p, uint32_t B, uint32_t W, int Q, int decodificar, int *error)
{
    *error = HZ_OK;
    if (p < 1 || p > 255 || B < 1 || W > (1u << 20) || Q < 1 || Q > 62) {
        *error = HZ_ERR_PARAMETROS;
        return NULL;
    }
    EtapaLPC *e = calloc(1, sizeof *e);
    if (!e) {
        *error = HZ_ERR_MEMORIA;
        return NULL;
    }
    e->p = p;
    e->Q = Q;
    e->decodificar = decodificar;
    e->B = B;
    e->W = W;
    e->K = (size_t)W > (size_t)p ? (size_t)W : (size_t)p;
    e->L = e->K + ROLLO;
    e->hb = malloc(e->L * sizeof *e->hb);
    e->xw = malloc(((size_t)W + 1) * sizeof *e->xw);
    e->xd = malloc(((size_t)W + (size_t)p + RELLENO_AC) * sizeof *e->xd);
    if (!e->hb || !e->xw || !e->xd) {
        lpc_liberar(e);
        *error = HZ_ERR_MEMORIA;
        return NULL;
    }
    return e;                       /* base = cnt = prox = 0 y c[] = 0 (calloc) */
}

/* Procesa las muestras desde..hasta-1 (trozos seguidos, empezando en 0).
   entrada y salida pueden ser el mismo arreglo. */
int lpc_procesar(EtapaLPC *e, const int64_t *entrada, int64_t *salida,
                 size_t desde, size_t hasta)
{
    const size_t pp = (size_t)e->p;
    const int64_t *c = e->c;
    for (size_t n = desde; n < hasta; n++) {
        if (n == e->prox) {
            /* cada B muestras: coeficientes nuevos con la historia conocida */
            int r = coeficientes_atras(e->hb + (n - e->base), n, e->p, e->W, e->Q,
                                       &e->vn, e->xw, e->xd, e->c);
            if (r)
                return r;
            e->prox = n + e->B;
        }
        /* prediccion = suma de c[j-1] * x[n-j], para j = 1..p (antes del
           principio la senal vale 0, asi que esos terminos no se suman) */
        size_t jmax = n < pp ? n : pp;
        const int64_t *xa = e->hb + (n - e->base);  /* xa[-j] = x[n-j] */
        int64_t acc = 0;
        for (size_t j = 1; j <= jmax; j++)
            acc = sum_v(acc, mul_v(c[j - 1], *(xa - j)));
        int64_t pred = redondear(acc, e->Q);
        int64_t x;
        if (e->decodificar) {
            x = entrada[n] + pred;                 /* |entrada| < 2^56: cabe */
            if (fuera(x))
                return HZ_ERR_RANGO;
            salida[n] = x;
        } else {
            x = entrada[n];
            salida[n] = res_v(x, pred);
        }
        /* guardar la muestra original en la historia; si se llena, las
           ultimas K pasan al principio */
        e->hb[e->cnt++] = x;
        if (e->cnt == e->L) {
            memmove(e->hb, e->hb + (e->L - e->K), e->K * sizeof *e->hb);
            e->base += e->L - e->K;
            e->cnt = e->K;
        }
    }
    return HZ_OK;
}

int etapa_lpc_atras(const int64_t *entrada, int64_t *salida, size_t total,
                    int p, uint32_t B, uint32_t W, int Q, int decodificar)
{
    int r;
    EtapaLPC *e = lpc_nueva(p, B, W, Q, decodificar, &r);
    if (!e)
        return r;
    r = lpc_procesar(e, entrada, salida, 0, total);
    lpc_liberar(e);
    return r;
}

/* ------------------------------------------------------------------------- */
/* Etapa cruzada: predice el residuo de este canal con el del otro canal      */
/* (va apagada en la configuracion del programa, pero el formato la permite)  */
/* ------------------------------------------------------------------------- */

int etapa_cruzada(const int64_t *entrada, const int64_t *ref, int64_t *salida,
                  size_t total, int K, int s, int decodificar)
{
    if (K < 1 || K > 255 || s < 1 || s > 62)
        return HZ_ERR_PARAMETROS;
    size_t largo = total + (size_t)K + 2;
    int64_t *ra = calloc(largo, sizeof *ra);   /* referencia recortada a 16 bits */
    int64_t *dr = calloc(largo, sizeof *dr);   /* paso fijo con el signo de la referencia */
    int64_t w[255] = {0};
    int resultado = HZ_OK;
    if (!ra || !dr) {
        resultado = HZ_ERR_MEMORIA;
        goto fin;
    }
    /* para la muestra n se usan ref[n-K+2 .. n+1] (el otro canal ya se conoce) */
    for (size_t i = 0; i < total; i++) {
        int64_t v = ref[i];
        ra[(size_t)K - 1 + i] = recorta16(v);
        dr[(size_t)K - 1 + i] = v > 0 ? 16 : (v < 0 ? -16 : 0);
    }
    for (size_t n = 0; n < total; n++) {
        const int64_t *rv = ra + n + 1;
        const int64_t *dv = dr + n + 1;
        int64_t suma = 0;
        for (int j = 0; j < K; j++)
            suma = sum_v(suma, mul_v(w[j], rv[j]));
        int64_t pred = redondear(suma, s);
        int64_t err;
        if (decodificar) {
            err = entrada[n];
            int64_t v = err + pred;
            if (fuera(v)) {
                resultado = HZ_ERR_RANGO;
                goto fin;
            }
            salida[n] = v;
        } else {
            err = entrada[n] - pred;
            salida[n] = err;
        }
        if (err > 0) {
            for (int j = 0; j < K; j++)
                w[j] = sum_v(w[j], dv[j]);
        } else if (err < 0) {
            for (int j = 0; j < K; j++)
                w[j] = res_v(w[j], dv[j]);
        }
    }

fin:
    free(ra);
    free(dr);
    return resultado;
}
