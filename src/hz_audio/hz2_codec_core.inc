/*
 * codec.c - Hechizo: codec de audio sin perdida, version en C (la rapida).
 *
 * Uso:
 *     hechizo encode [-f] [--hz1] <entrada.wav> <salida.hz>
 *     hechizo decode [-f] <entrada.hz> <salida.wav>
 *
 * Dos formatos de .hz:
 *   - HZ1: el de la version de Python. Firma "HZ1", un byte de modo (0 crudo,
 *     1 PCM16), la cabecera, el flujo del codificador de rango y la cola del
 *     WAV. No trae ningun control: un HZ1 danado puede regresar un WAV
 *     distinto sin avisar. Se escribe con "encode --hz1".
 *   - HZ2 (el de omision): exactamente el HZ1 del mismo WAV, con la firma
 *     "HZ2", y al final 4 bytes mas: la suma de verificacion CRC-32 (la de
 *     zlib/PNG, el byte chico primero) de TODOS los bytes del WAV original.
 *     Al decodificar se rehace el WAV en memoria, se calcula su CRC-32 y,
 *     si no coincide, se da un error y no se escribe nada. Ademas se revisa
 *     de forma estricta: modo 0 o 1, banderas 0 o 1, y el flujo tiene que
 *     terminar justo donde empieza el CRC (ni bytes de mas ni de menos).
 *   "decode" reconoce los dos por la firma. Con HZ1 hace lo mismo de siempre.
 *
 * Protecciones de la consola (no cambian el .hz ni el sonido):
 *   - Si la salida ya existe, no se toca; con -f se reemplaza.
 *   - La salida se escribe primero aparte y al final recibe su nombre, asi
 *     nunca queda un archivo a medias con el nombre bueno (ver archivos.c).
 *   - "encode" de un archivo que ya es .hz se rechaza: casi siempre es un
 *     descuido (se queria "decode") y pisaria el WAV de destino.
 *   - Si la entrada no se pudo comprimir (WAV de 24 bits, flotante, ruido
 *     fuerte...), se avisa. El .hz sigue siendo correcto.
 *
 * Es la traduccion de codec.py (F2b). La cadena es la misma, para cada canal:
 *   WAV -> estereo (izquierdo/derecho o medio/lado: se prueban los dos y se
 *   queda el mas chico) -> prefiltro fijo 31/32 -> LPC de orden 32 "hacia
 *   atras" -> filtros adaptativos NLMS en cascada (1024, 256 y 16
 *   coeficientes) -> residuos -> codificador aritmetico adaptativo -> .hz
 * Al decodificar se hace todo al reves, con las mismas cuentas enteras.
 *
 * La cabecera WAV y cualquier byte fuera de las muestras se guardan tal cual,
 * asi el archivo regresa identico byte por byte.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* archivos.h omitido en puente en memoria hz2_mem.c */
#include "hechizo.h"
#include "hilos.h"

#define MODO_CRUDO 0      /* formato no soportado: se guarda el archivo tal cual */
#define MODO_PCM16 1

/* ------------------------------------------------------------------------- */
/* Suma de verificacion CRC-32 (formato HZ2)                                  */
/* ------------------------------------------------------------------------- */

/* El CRC-32 es una "huella" de 4 bytes de un archivo: si cambia aunque sea
   un bit, la huella cambia (salvo una casualidad de 1 entre 4 mil millones).
   Es el mismo de zlib, PNG y ZIP (polinomio 0xEDB88320), asi que se puede
   comprobar con zlib.crc32() de Python.

   Se usa una tabla de 256 numeros que se llena una sola vez: con ella, cada
   byte cuesta una busqueda en la tabla en lugar de 8 pasos de un bit. */
static uint32_t TABLA_CRC[256];
static int tabla_crc_lista = 0;

static void crc32_llenar_tabla(void)
{
    for (uint32_t n = 0; n < 256; n++) {
        uint32_t c = n;
        for (int k = 0; k < 8; k++)
            c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        TABLA_CRC[n] = c;
    }
    tabla_crc_lista = 1;
}

/* CRC-32 de 'largo' bytes. Para "123456789" da 0xCBF43926 (el valor de
   prueba del estandar). Solo lo llama el hilo principal. */
static uint32_t crc32_calcular(const uint8_t *datos, size_t largo)
{
    if (!tabla_crc_lista)
        crc32_llenar_tabla();
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < largo; i++)
        crc = TABLA_CRC[(crc ^ datos[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

/* Configuracion de la cadena (se guarda en el archivo y el decodificador la
   lee de ahi). */
typedef struct {
    int pre, desp, lento;
    int p;                 /* LPC hacia atras: orden (0 = sin LPC) */
    uint32_t B, W;         /*   cada cuantas muestras y tamano de la ventana */
    int Q;                 /*   precision de los coeficientes */
    int ne;                /* cuantos filtros NLMS */
    int N[256], s[256];    /*   coeficientes y desplazamiento de cada uno */
    int K, sk;             /* etapa cruzada (K = 0: apagada) */
} Config;

/* La configuracion por omision: la misma de codec.py. */
static void config_omision(Config *c)
{
    memset(c, 0, sizeof *c);
    c->pre = 1;
    c->desp = 4;
    c->lento = 0;
    c->p = 32; c->B = 512; c->W = 8192; c->Q = 14;
    c->ne = 3;
    c->N[0] = 1024; c->s[0] = 16;
    c->N[1] = 256;  c->s[1] = 13;
    c->N[2] = 16;   c->s[2] = 11;
    c->K = 0; c->sk = 10;
}

/* ------------------------------------------------------------------------- */
/* Lectura y escritura de numeros "little-endian" (el byte chico primero)     */
/* ------------------------------------------------------------------------- */

static uint32_t lee16(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
static uint32_t lee32(const uint8_t *p) { return lee16(p) | (lee16(p + 2) << 16); }

static void pon16(Bytes *b, uint32_t v)
{
    uint8_t t[2] = {(uint8_t)v, (uint8_t)(v >> 8)};
    bytes_agregar(b, t, 2);
}

static void pon32(Bytes *b, uint32_t v)
{
    uint8_t t[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    bytes_agregar(b, t, 4);
}

/* ------------------------------------------------------------------------- */
/* WAV                                                                        */
/* ------------------------------------------------------------------------- */

/* Busca el formato y las muestras dentro del WAV (igual que leer_wav de
   Python). Devuelve 1 si es PCM de 16 bits mono o estereo, 0 si no. */
static int leer_wav(const uint8_t *datos, size_t largo,
                    int *canales, size_t *inicio, size_t *cuadros)
{
    if (largo < 12 || memcmp(datos, "RIFF", 4) || memcmp(datos + 8, "WAVE", 4))
        return 0;
    size_t pos = 12;
    const uint8_t *fmt = NULL;
    size_t largo_fmt = 0;
    while (pos + 8 <= largo) {
        const uint8_t *cid = datos + pos;
        size_t tam = lee32(datos + pos + 4);
        size_t cuerpo = pos + 8;
        if (!memcmp(cid, "fmt ", 4)) {
            fmt = datos + cuerpo;
            largo_fmt = tam < largo - cuerpo ? tam : largo - cuerpo;   /* como un corte de Python */
        } else if (!memcmp(cid, "data", 4)) {
            if (!fmt || largo_fmt < 16)
                return 0;
            uint32_t etiqueta = lee16(fmt), ncan = lee16(fmt + 2);
            uint32_t alineado = lee16(fmt + 12), bits = lee16(fmt + 14);
            if ((etiqueta != 1 && etiqueta != 0xFFFE) || bits != 16 || (ncan != 1 && ncan != 2))
                return 0;
            if (alineado != 2 * ncan)
                return 0;
            size_t fin = tam < largo - cuerpo ? cuerpo + tam : largo;
            *canales = (int)ncan;
            *inicio = cuerpo;
            *cuadros = (fin - cuerpo) / alineado;
            return 1;
        }
        pos = cuerpo + tam + (tam & 1);
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* La cadena de prediccion de un canal                                        */
/* ------------------------------------------------------------------------- */

static int64_t *nuevo_arreglo(size_t n)
{
    return malloc((n ? n : 1) * sizeof(int64_t));
}

/* Al codificar: senal -> residuos. La senal se modifica (el prefiltro trabaja
   en el mismo lugar) y los residuos quedan en *salida (un arreglo nuevo).
   'res0' son los residuos del canal 0 (solo los usa la etapa cruzada, que va
   apagada por omision). */
static int cadena_codificar(int64_t *senal, size_t total, const Config *cf,
                            int canal, const int64_t *res0, int64_t **salida)
{
    int64_t *a = nuevo_arreglo(total);
    int r = HZ_OK;
    if (!a) {
        r = HZ_ERR_MEMORIA;
        goto fin;
    }
    if (cf->pre)
        prefiltro_cod(senal, senal, total);
    if (cf->p > 0) {
        if ((r = etapa_lpc_atras(senal, a, total, cf->p, cf->B, cf->W, cf->Q, 0)))
            goto fin;
    } else {
        memcpy(a, senal, total * sizeof *a);
    }
    for (int i = 0; i < cf->ne; i++)
        if ((r = etapa_nlms(a, a, total, cf->N[i], cf->s[i], 0)))
            goto fin;
    if (canal == 1 && cf->K > 0 && (r = etapa_cruzada(a, res0, a, total, cf->K, cf->sk, 0)))
        goto fin;
fin:
    if (r) {
        free(a);
        a = NULL;
    }
    *salida = a;
    return r;
}

/* Al decodificar: residuos -> senal, en el mismo arreglo (las etapas en
   orden inverso). 'ref0' son los residuos originales del canal 0 (solo para
   la etapa cruzada). */
static int cadena_decodificar(int64_t *a, size_t total, const Config *cf,
                              int canal, const int64_t *ref0)
{
    int r;
    if (canal == 1 && cf->K > 0 && (r = etapa_cruzada(a, ref0, a, total, cf->K, cf->sk, 1)))
        return r;
    for (int i = cf->ne - 1; i >= 0; i--)
        if ((r = etapa_nlms(a, a, total, cf->N[i], cf->s[i], 1)))
            return r;
    if (cf->p > 0 && (r = etapa_lpc_atras(a, a, total, cf->p, cf->B, cf->W, cf->Q, 1)))
        return r;
    if (cf->pre && (r = prefiltro_dec(a, a, total)))
        return r;
    return HZ_OK;
}

/* Lo que necesita un hilo para hacer la cadena de un canal. */
typedef struct {
    int64_t *datos;          /* entrada de la cadena */
    size_t total;
    const Config *cf;
    int canal;
    const int64_t *ref0;     /* residuos del canal 0 (solo con etapa cruzada) */
    int64_t *salida;         /* al codificar: los residuos (arreglo nuevo) */
} TareaCadena;

static int tarea_codificar(void *p)
{
    TareaCadena *t = p;
    return cadena_codificar(t->datos, t->total, t->cf, t->canal, t->ref0, &t->salida);
}

static int tarea_decodificar(void *p)
{
    TareaCadena *t = p;
    return cadena_decodificar(t->datos, t->total, t->cf, t->canal, t->ref0);
}

/* ------------------------------------------------------------------------- */
/* Codificar                                                                  */
/* ------------------------------------------------------------------------- */

/* Codifica con un modo de estereo fijo (0 = izquierdo/derecho, 1 = medio/lado).
   Avisa si el archivo se guardo crudo o si es mono (para no probar el otro modo). */
static int codificar_modo(const uint8_t *datos, size_t largo, int estereo, const Config *cf,
                          Bytes *z, int *crudo, int *mono)
{
    int canales;
    size_t inicio, cuadros;
    *crudo = 0;
    *mono = 0;
    if (!leer_wav(datos, largo, &canales, &inicio, &cuadros)) {
        bytes_agregar(z, "HZ1", 3);
        bytes_byte(z, MODO_CRUDO);
        bytes_agregar(z, datos, largo);
        *crudo = 1;
        return z->sin_memoria ? HZ_ERR_MEMORIA : HZ_OK;
    }
    size_t fin = inicio + cuadros * 2 * (size_t)canales;
    if (cuadros > 0xFFFFFFFFu || inicio > 0xFFFFFFFFu || largo - fin > 0xFFFFFFFFu)
        return HZ_ERR_PARAMETROS;      /* no cabe en la cabecera (Python tambien falla) */

    int64_t *sen[2] = {NULL, NULL}, *res[2] = {NULL, NULL};
    Codificador co;
    codificador_iniciar(&co);
    ModeloResiduos *mod = malloc(sizeof *mod);
    int r = HZ_OK;
    if (!mod) {
        r = HZ_ERR_MEMORIA;
        goto fin;
    }
    for (int c = 0; c < canales; c++)
        if (!(sen[c] = nuevo_arreglo(cuadros))) {
            r = HZ_ERR_MEMORIA;
            goto fin;
        }
    for (size_t i = 0; i < cuadros; i++)
        for (int c = 0; c < canales; c++) {
            int64_t v = (int64_t)lee16(datos + inicio + 2 * (i * (size_t)canales + (size_t)c));
            sen[c][i] = v >= 32768 ? v - 65536 : v;
        }
    if (canales == 2 && estereo == 1) {
        for (size_t i = 0; i < cuadros; i++) {
            int64_t lado = sen[0][i] - sen[1][i];       /* S = L - R */
            int64_t medio = sen[1][i] + (lado >> 1);    /* M = R + S/2 (hacia abajo) */
            sen[0][i] = medio;
            sen[1][i] = lado;
        }
    } else if (canales == 1) {
        estereo = 0;
        *mono = 1;
    }
    if (canales == 2 && cf->K == 0 && hilos_permitidos() > 1) {
        /* Sin etapa cruzada los dos canales no dependen uno del otro: el
           canal 0 se hace en otro hilo mientras aqui se hace el canal 1. */
        TareaCadena t0 = {sen[0], cuadros, cf, 0, NULL, NULL};
        Hilo h;
        hilo_lanzar(&h, tarea_codificar, &t0);
        int r1 = cadena_codificar(sen[1], cuadros, cf, 1, NULL, &res[1]);
        int r0 = hilo_esperar(&h);
        res[0] = t0.salida;
        r = r0 ? r0 : r1;
        if (r)
            goto fin;
    } else {
        for (int c = 0; c < canales; c++)
            if ((r = cadena_codificar(sen[c], cuadros, cf, c, res[0], &res[c])))
                goto fin;
    }

    for (int c = 0; c < canales; c++) {
        modelo_iniciar(mod, cf->desp, cf->lento);
        codificar_lista(&co, mod, res[c], cuadros);
    }
    codificador_terminar(&co);

    bytes_agregar(z, "HZ1", 3);
    bytes_byte(z, MODO_PCM16);
    pon32(z, (uint32_t)inicio);
    bytes_agregar(z, datos, inicio);                     /* cabecera WAV tal cual */
    pon32(z, (uint32_t)(largo - fin));
    bytes_agregar(z, datos + fin, largo - fin);          /* cola tal cual */
    bytes_byte(z, (uint8_t)canales);
    pon32(z, (uint32_t)cuadros);
    bytes_byte(z, (uint8_t)estereo);
    bytes_byte(z, (uint8_t)cf->pre);
    bytes_byte(z, (uint8_t)cf->desp);
    bytes_byte(z, (uint8_t)cf->lento);
    bytes_byte(z, (uint8_t)cf->p);
    pon16(z, cf->B);
    pon32(z, cf->W);
    bytes_byte(z, (uint8_t)cf->Q);
    bytes_byte(z, (uint8_t)cf->ne);
    for (int i = 0; i < cf->ne; i++) {
        pon16(z, (uint32_t)cf->N[i]);
        bytes_byte(z, (uint8_t)cf->s[i]);
    }
    bytes_byte(z, (uint8_t)cf->K);
    bytes_byte(z, (uint8_t)cf->sk);
    bytes_agregar(z, co.out.datos, co.out.largo);
    if (z->sin_memoria || co.out.sin_memoria)
        r = HZ_ERR_MEMORIA;

fin:
    for (int c = 0; c < 2; c++) {
        free(sen[c]);
        free(res[c]);
    }
    free(mod);
    bytes_liberar(&co.out);
    return r;
}

/* Lo que necesita un hilo para probar un modo de estereo. */
typedef struct {
    const uint8_t *datos;
    size_t largo;
    int estereo;
    const Config *cf;
    Bytes z;
    int crudo, mono;
} TareaModo;

static int tarea_modo(void *p)
{
    TareaModo *t = p;
    return codificar_modo(t->datos, t->largo, t->estereo, t->cf, &t->z, &t->crudo, &t->mono);
}

/* Modo automatico: se codifica de las dos formas y se guarda la mas chica
   (si empatan, se queda la primera: izquierdo/derecho). Si el archivo es un
   WAV estereo, las dos formas se hacen a la vez en hilos distintos.
   *crudo queda en 1 si el archivo se guardo tal cual, sin comprimir. */
static int codificar(const uint8_t *datos, size_t largo, Bytes *salida, int *crudo)
{
    Config cf;
    config_omision(&cf);
    int canales;
    size_t inicio, cuadros;
    int dos_modos = leer_wav(datos, largo, &canales, &inicio, &cuadros) && canales == 2;
    TareaModo m[2];
    for (int k = 0; k < 2; k++) {
        memset(&m[k], 0, sizeof m[k]);
        m[k].datos = datos;
        m[k].largo = largo;
        m[k].estereo = k;
        m[k].cf = &cf;
    }
    int r0, r1 = HZ_OK;
    if (dos_modos && hilos_permitidos() > 1) {
        Hilo h;
        hilo_lanzar(&h, tarea_modo, &m[1]);
        r0 = tarea_modo(&m[0]);
        r1 = hilo_esperar(&h);
    } else {
        r0 = tarea_modo(&m[0]);
        if (!r0 && dos_modos)
            r1 = tarea_modo(&m[1]);
    }
    int r = r0 ? r0 : r1;
    *crudo = m[0].crudo;        /* el modo 0 siempre corre; si no era WAV, fue crudo */
    if (!r && dos_modos && m[1].z.largo < m[0].z.largo) {
        *salida = m[1].z;
        bytes_liberar(&m[0].z);
    } else if (!r) {
        *salida = m[0].z;
        bytes_liberar(&m[1].z);
    } else {
        bytes_liberar(&m[0].z);
        bytes_liberar(&m[1].z);
    }
    return r;
}

/* Convierte un .hz HZ1 (ya armado en 'z') en HZ2: cambia la firma "HZ1" por
   "HZ2" y agrega al final el CRC-32 del WAV original (el byte chico primero).
   Todo lo demas queda igual, byte por byte. */
static int convertir_a_hz2(Bytes *z, const uint8_t *wav, size_t largo_wav)
{
    z->datos[2] = '2';
    pon32(z, crc32_calcular(wav, largo_wav));
    return z->sin_memoria ? HZ_ERR_MEMORIA : HZ_OK;
}

/* ------------------------------------------------------------------------- */
/* Decodificar                                                                */
/* ------------------------------------------------------------------------- */

/* Lector con limites: nunca lee fuera del archivo. */
typedef struct {
    const uint8_t *z;
    size_t largo, pos;
    int malo;
} Lector;

static uint32_t toma(Lector *l, int bytes)
{
    if (l->malo || (size_t)bytes > l->largo - l->pos) {
        l->malo = 1;
        return 0;
    }
    uint32_t v = 0;
    for (int i = 0; i < bytes; i++)
        v |= (uint32_t)l->z[l->pos + (size_t)i] << (8 * i);
    l->pos += (size_t)bytes;
    return v;
}

/* ------------------------------------------------------------------------- */
/* Decodificar en "linea de produccion"                                       */
/* ------------------------------------------------------------------------- */

/* Las etapas de un canal se reparten entre varios trabajadores (hilos) en
   fila, como en una fabrica: el hilo principal lee los residuos del archivo
   y los pasa en trozos; cada trabajador hace sus etapas con un trozo y se lo
   pasa al siguiente. Asi las etapas lentas y las rapidas trabajan a la vez.
   Cada etapa hace exactamente las mismas cuentas que de una sola vez. */

#define TROZO 4096          /* muestras que pasan de un trabajador al siguiente */
#define MAX_GRUPOS 3        /* trabajadores por canal */
#define MAX_PASOS 260       /* hasta 255 NLMS + LPC + prefiltro */

enum { PASO_NLMS, PASO_LPC, PASO_PRE };

typedef struct {
    int tipo;
    EtapaNLMS *nlms;
    EtapaLPC *lpc;
    int64_t ant;            /* lo que recuerda el prefiltro */
} Paso;

typedef struct {
    Paso *pasos;            /* etapas seguidas de la cadena que hace este trabajador */
    int npasos;
    int64_t *a;             /* el canal (se transforma en el mismo lugar) */
    size_t total;
    Avance *entrada;        /* hasta donde llego el anterior */
    Avance *salida;         /* hasta donde llego este (NULL si es el ultimo) */
    Tuberia *t;
} Grupo;

static int paso_procesar(Paso *p, int64_t *a, size_t desde, size_t hasta)
{
    if (p->tipo == PASO_NLMS)
        return nlms_procesar(p->nlms, a, a, desde, hasta);
    if (p->tipo == PASO_LPC)
        return lpc_procesar(p->lpc, a, a, desde, hasta);
    return prefiltro_dec_trozo(&p->ant, a, a, desde, hasta);
}

/* Un trabajador: espera un trozo del anterior, le aplica sus etapas y avisa
   al siguiente. */
static int grupo_trabajar(void *datos)
{
    Grupo *g = datos;
    size_t hecho = 0;
    while (hecho < g->total) {
        size_t listo = avance_esperar(g->entrada, hecho + 1);
        if (listo == 0)
            return HZ_OK;                       /* otro fallo y la linea se paro */
        size_t hasta = listo - hecho > TROZO ? hecho + TROZO : listo;
        for (int k = 0; k < g->npasos; k++) {
            int r = paso_procesar(&g->pasos[k], g->a, hecho, hasta);
            if (r) {
                tuberia_parar(g->t);
                return r;
            }
        }
        hecho = hasta;
        if (g->salida)
            avance_publicar(g->salida, hecho);
    }
    return HZ_OK;
}

/* Reparte S etapas seguidas en hasta MAX_GRUPOS grupos seguidos, de modo que
   el grupo mas lento tarde lo menos posible (la fila avanza a su ritmo).
   Deja en corte[] donde empieza cada grupo y devuelve cuantos grupos son. */
static int repartir(const double *costo, int S, int *corte)
{
    double suma[MAX_PASOS + 1];
    suma[0] = 0.0;
    for (int k = 0; k < S; k++)
        suma[k + 1] = suma[k] + costo[k];
    int mi = S, mj = S;
    double mejor = suma[S];
    for (int i = 1; i <= S; i++)
        for (int j = i; j <= S; j++) {
            double a = suma[i], b = suma[j] - suma[i], c = suma[S] - suma[j];
            double peor = a > b ? (a > c ? a : c) : (b > c ? b : c);
            if (peor < mejor) {
                mejor = peor;
                mi = i;
                mj = j;
            }
        }
    int g = 0;
    int inicio[3] = {0, mi, mj}, final[3] = {mi, mj, S};
    for (int k = 0; k < 3; k++)
        if (final[k] > inicio[k])
            corte[g++] = inicio[k];
    corte[g] = S;
    return g;
}

/* Decodifica los residuos y reconstruye los canales con la linea. Si no se
   pudieron crear los hilos, no hace nada y deja *empezo = 0 (entonces se usa
   el camino de siempre). */
static int decodificar_en_linea(const Config *cf, int canales, size_t cuadros,
                                Decodificador *dec, ModeloResiduos *mod,
                                int64_t **res, int *empezo)
{
    *empezo = 0;
    int S = cf->ne + (cf->p > 0) + (cf->pre != 0);
    Paso *pasos = calloc((size_t)(2 * S + 1), sizeof *pasos);
    Tuberia *t = tuberia_nueva();
    Grupo grupos[2][MAX_GRUPOS];
    Hilo hilos[2][MAX_GRUPOS];
    int ng[2] = {0, 0}, creados[2] = {0, 0};
    Avance *ent[2] = {NULL, NULL};
    int r = HZ_OK;
    if (!pasos || !t) {
        r = HZ_ERR_MEMORIA;
        goto fin;
    }

    for (int c = 0; c < canales; c++) {
        /* las etapas de este canal, en el orden de decodificar */
        Paso *ps = pasos + (size_t)c * (size_t)S;
        double costo[MAX_PASOS];
        int k = 0;
        for (int i = cf->ne - 1; i >= 0; i--, k++) {
            ps[k].tipo = PASO_NLMS;
            if (!(ps[k].nlms = nlms_nueva(cf->N[i], cf->s[i], 1, &r)))
                goto fin;
            costo[k] = 20.0 + 0.17 * cf->N[i];          /* nanosegundos por muestra, mas o menos */
        }
        if (cf->p > 0) {
            ps[k].tipo = PASO_LPC;
            if (!(ps[k].lpc = lpc_nueva(cf->p, cf->B, cf->W, cf->Q, 1, &r)))
                goto fin;
            costo[k++] = 25.0 + 0.5 * cf->p + 0.08 * (double)cf->W * (cf->p + 8) / (double)cf->B;
        }
        if (cf->pre) {
            ps[k].tipo = PASO_PRE;
            costo[k++] = 5.0;
        }
        /* repartir entre trabajadores y conectarlos en fila */
        int corte[MAX_GRUPOS + 1];
        ng[c] = repartir(costo, S, corte);
        if (!(ent[c] = tuberia_avance(t))) {
            r = HZ_ERR_MEMORIA;
            goto fin;
        }
        Avance *anterior = ent[c];
        for (int g = 0; g < ng[c]; g++) {
            Grupo *gr = &grupos[c][g];
            gr->pasos = ps + corte[g];
            gr->npasos = corte[g + 1] - corte[g];
            gr->a = res[c];
            gr->total = cuadros;
            gr->entrada = anterior;
            gr->salida = NULL;
            gr->t = t;
            if (g + 1 < ng[c] && !(gr->salida = tuberia_avance(t))) {
                r = HZ_ERR_MEMORIA;
                goto fin;
            }
            anterior = gr->salida;
        }
    }

    /* arrancar a los trabajadores (todos esperan: aun no hay residuos) */
    for (int c = 0; c < canales; c++)
        for (int g = 0; g < ng[c]; g++) {
            if (!hilo_crear(&hilos[c][g], grupo_trabajar, &grupos[c][g])) {
                /* sin hilos: parar a los que ya arrancaron (no tocaron nada)
                   y que se use el camino de siempre */
                tuberia_parar(t);
                for (int c2 = 0; c2 < canales; c2++)
                    for (int g2 = 0; g2 < creados[c2]; g2++)
                        hilo_esperar(&hilos[c2][g2]);
                goto fin;
            }
            creados[c]++;
        }
    *empezo = 1;

    /* el hilo principal lee los residuos del archivo y los va pasando */
    int r_res = HZ_OK;
    for (int c = 0; c < canales && !r_res; c++) {
        modelo_iniciar(mod, cf->desp, cf->lento);
        for (size_t desde = 0; desde < cuadros; desde += TROZO) {
            size_t hasta = cuadros - desde > TROZO ? desde + TROZO : cuadros;
            r_res = decodificar_lista(dec, mod, res[c] + desde, hasta - desde);
            if (r_res) {
                tuberia_parar(t);
                break;
            }
            avance_publicar(ent[c], hasta);
        }
    }

    /* esperar a todos; el error que se informa es el mismo que sin hilos:
       primero el de los residuos, luego el del canal 0, luego el del 1 */
    int r_can[2] = {HZ_OK, HZ_OK};
    for (int c = 0; c < canales; c++)
        for (int g = 0; g < ng[c]; g++) {
            int rg = hilo_esperar(&hilos[c][g]);
            if (!r_can[c])
                r_can[c] = rg;
        }
    r = r_res ? r_res : (r_can[0] ? r_can[0] : r_can[1]);

fin:
    if (pasos)
        for (int k = 0; k < 2 * S; k++) {
            nlms_liberar(pasos[k].nlms);
            lpc_liberar(pasos[k].lpc);
        }
    free(pasos);
    tuberia_liberar(t);
    return r;
}

/* Decodifica todo lo que va despues de la firma. 'largo' NO incluye el CRC
   de HZ2 (ya se le quito). Con 'estricto' = 1 (HZ2) ademas se revisa que el
   modo y las banderas valgan 0 o 1 y que el flujo termine justo en 'largo'.
   Con 'estricto' = 0 (HZ1) se porta exactamente como siempre. */
static int decodificar_cuerpo(const uint8_t *z, size_t largo, Bytes *salida, int estricto)
{
    if (estricto && z[3] != MODO_CRUDO && z[3] != MODO_PCM16)
        return HZ_ERR_DANADO;
    if (z[3] == MODO_CRUDO) {
        bytes_agregar(salida, z + 4, largo - 4);
        return salida->sin_memoria ? HZ_ERR_MEMORIA : HZ_OK;
    }

    Lector l = {z, largo, 4, 0};
    Config cf;
    memset(&cf, 0, sizeof cf);
    size_t lc = toma(&l, 4);
    if (l.malo || lc > largo - l.pos)
        return HZ_ERR_DANADO;
    const uint8_t *cabecera = z + l.pos;
    l.pos += lc;
    size_t lk = toma(&l, 4);
    if (l.malo || lk > largo - l.pos)
        return HZ_ERR_DANADO;
    const uint8_t *cola = z + l.pos;
    l.pos += lk;
    int canales = (int)toma(&l, 1);
    size_t cuadros = toma(&l, 4);
    int estereo = (int)toma(&l, 1);
    cf.pre = (int)toma(&l, 1);
    cf.desp = (int)toma(&l, 1);
    cf.lento = (int)toma(&l, 1);
    cf.p = (int)toma(&l, 1);
    cf.B = toma(&l, 2);
    cf.W = toma(&l, 4);
    cf.Q = (int)toma(&l, 1);
    cf.ne = (int)toma(&l, 1);
    for (int i = 0; i < cf.ne; i++) {
        cf.N[i] = (int)toma(&l, 2);
        cf.s[i] = (int)toma(&l, 1);
    }
    cf.K = (int)toma(&l, 1);
    cf.sk = (int)toma(&l, 1);
    if (l.malo)
        return HZ_ERR_DANADO;
    /* HZ2: las banderas de si/no solo pueden valer 0 o 1 (el programa nunca
       escribe otra cosa). En HZ1 no se mira, como siempre. */
    if (estricto && (estereo > 1 || cf.pre > 1 || cf.lento > 1))
        return HZ_ERR_DANADO;

    /* Revisar que la configuracion sea una que esta version sabe repetir
       exactamente (la del programa siempre lo es). */
    if (canales < 1 || canales > 2 || cf.desp > 8)
        return HZ_ERR_PARAMETROS;
    if (cf.p > 0 && (cf.B < 1 || cf.W > (1u << 20) || cf.Q < 1 || cf.Q > 62))
        return HZ_ERR_PARAMETROS;
    for (int i = 0; i < cf.ne; i++)
        if (cf.N[i] > 8192 || cf.s[i] < 1 || cf.s[i] > 62)
            return HZ_ERR_PARAMETROS;
    if (canales == 2 && cf.K > 0 && (cf.sk < 1 || cf.sk > 62))
        return HZ_ERR_PARAMETROS;

    /* Tope de trabajo por muestra. Un .hz armado a mala fe puede pedir una
       configuracion valida pero carisima (por ejemplo, recalcular el LPC en
       cada muestra) y tener al programa ocupado horas. Se suman las cuentas
       aproximadas que cuesta cada muestra, con pesos medidos en la revision
       final (10/12):
         - etapa cruzada: 10 por coeficiente (va de uno en uno, en enteros);
         - cada filtro adaptativo: sus N coeficientes + 64 fijos por etapa;
         - prediccion LPC: 4 por coeficiente;
         - recalcular el LPC: (p+1)*W + p*p + W cada B muestras.
       La configuracion del programa cuesta unas 2 160; se aceptan hasta
       20 000 (unas 9 veces mas). */
    double costo = 10.0 * cf.K;
    for (int i = 0; i < cf.ne; i++)
        costo += cf.N[i] + 64.0;
    if (cf.p > 0)
        costo += 4.0 * cf.p + ((double)(cf.p + 1) * cf.W + (double)cf.p * cf.p + cf.W) / cf.B;
    if (costo > 20000.0)
        return HZ_ERR_EXCESO;

    /* Tope del arranque: mientras no hay W muestras, la ventana se vuelve a
       calcular en cada bloque, y eso cuesta unas W*W/B cuentas lentas una
       sola vez. Con la configuracion del programa son unas 131 000; se
       aceptan hasta 10 millones (una fraccion de segundo). */
    if (cf.p > 0 && (double)cf.W * cf.W / cf.B > 1e7)
        return HZ_ERR_EXCESO;

    /* Tope de muestras segun el tamano. Hasta el silencio puro gasta al menos
       un byte por cada ~800 muestras (medido); un archivo que promete mas de
       4 000 muestras por byte no es de fiar, y asi no se aparta memoria de
       mas antes de leer nada. */
    if ((double)cuadros * canales > ((double)(largo - l.pos) + 64.0) * 4000.0)
        return HZ_ERR_EXCESO;

    int64_t *res[2] = {NULL, NULL}, *ref0 = NULL;
    ModeloResiduos *mod = malloc(sizeof *mod);
    Hilo hilo;
    int hay_hilo = 0;
    TareaCadena t0 = {NULL, 0, &cf, 0, NULL, NULL};
    int r = HZ_OK;
    if (!mod) {
        r = HZ_ERR_MEMORIA;
        goto fin;
    }
    Decodificador dec;
    decodificador_iniciar(&dec, z + l.pos, largo - l.pos);
    for (int c = 0; c < canales; c++)
        if (!(res[c] = nuevo_arreglo(cuadros))) {
            r = HZ_ERR_MEMORIA;
            goto fin;
        }

    /* Camino rapido: la linea de produccion. Solo si se pueden usar hilos,
       si no hay etapa cruzada (hace depender un canal del otro) y si la
       configuracion es normal: la linea crea todas las etapas a la vez, y un
       archivo raro con muchas etapas grandes pediria demasiada memoria (ese
       va por el camino de siempre, una etapa a la vez). */
    int empezo = 0;
    if (hilos_permitidos() > 1 && !(canales == 2 && cf.K > 0) && cf.ne <= 8) {
        r = decodificar_en_linea(&cf, canales, cuadros, &dec, mod, res, &empezo);
        if (r)
            goto fin;
    }
    for (int c = 0; c < canales && !empezo; c++) {
        modelo_iniciar(mod, cf.desp, cf.lento);
        if ((r = decodificar_lista(&dec, mod, res[c], cuadros)))
            goto fin;
        if (c == 0 && canales == 2) {
            /* la etapa cruzada del canal 1 usa los residuos originales del
               canal 0, y el canal 0 se va a reconstruir encima: copia */
            if (cf.K > 0) {
                if (!(ref0 = nuevo_arreglo(cuadros))) {
                    r = HZ_ERR_MEMORIA;
                    goto fin;
                }
                memcpy(ref0, res[0], cuadros * sizeof *ref0);
            }
            /* el canal 0 se reconstruye en otro hilo mientras aqui se leen
               los residuos del canal 1 */
            if (hilos_permitidos() > 1) {
                t0.datos = res[0];
                t0.total = cuadros;
                hilo_lanzar(&hilo, tarea_decodificar, &t0);
                hay_hilo = 1;
            }
        }
    }
    if (empezo) {
        /* ya quedo todo reconstruido en la linea */
    } else if (hay_hilo) {
        int r1 = cadena_decodificar(res[1], cuadros, &cf, 1, ref0);
        r = hilo_esperar(&hilo);
        hay_hilo = 0;
        if (!r)
            r = r1;
    } else {
        for (int c = 0; c < canales && !r; c++)
            r = cadena_decodificar(res[c], cuadros, &cf, c, ref0);
    }
    if (r)
        goto fin;

    /* HZ2: el flujo tiene que terminar JUSTO donde empieza el CRC.
       Regla: el codificador saca exactamente 5 bytes al terminar mas 1 byte
       por cada vez que el rango se "agranda" (<< 8); el decodificador lee 5
       al empezar mas 1 por cada vez que hace lo mismo, y repite las mismas
       cuentas. Asi que en un archivo bueno lee EXACTAMENTE todos los bytes
       del flujo: dec.pos == dec.largo. 'pos' cuenta tambien los ceros de
       relleno que se leen pasado el final (hasta 16), asi que:
         - pos < largo: sobran bytes (alguien agrego algo) -> danado;
         - pos > largo: se uso relleno, faltaban bytes (cortado) -> danado. */
    if (estricto && dec.pos != dec.largo) {
        r = HZ_ERR_DANADO;
        goto fin;
    }

    bytes_agregar(salida, cabecera, lc);
    {
        /* muestras de 16 bits intercaladas; si un numero no cabe, se queda con
           sus 16 bits de abajo (como astype("<i2") de numpy) */
        size_t n_bytes = cuadros * 2 * (size_t)canales;
        uint8_t *m = malloc(n_bytes ? n_bytes : 1);
        if (!m) {
            r = HZ_ERR_MEMORIA;
            goto fin;
        }
        size_t k = 0;
        for (size_t i = 0; i < cuadros; i++) {
            int64_t v[2];
            if (canales == 2 && estereo == 1) {
                int64_t medio = res[0][i], lado = res[1][i];
                v[1] = medio - (lado >> 1);              /* derecho */
                v[0] = v[1] + lado;                      /* izquierdo */
            } else {
                for (int c = 0; c < canales; c++)
                    v[c] = res[c][i];
            }
            for (int c = 0; c < canales; c++) {
                uint64_t u = (uint64_t)v[c];
                m[k++] = (uint8_t)u;
                m[k++] = (uint8_t)(u >> 8);
            }
        }
        bytes_agregar(salida, m, n_bytes);
        free(m);
    }
    bytes_agregar(salida, cola, lk);
    if (salida->sin_memoria)
        r = HZ_ERR_MEMORIA;

fin:
    if (hay_hilo)
        hilo_esperar(&hilo);            /* nunca soltar memoria que un hilo usa */
    free(res[0]);
    free(res[1]);
    free(ref0);
    free(mod);
    return r;
}

/* Decodifica un .hz HZ1 o HZ2 (se reconoce por la firma). El WAV queda en
   memoria, en 'salida'; todavia no se escribe nada al disco. */
static int decodificar(const uint8_t *z, size_t largo, Bytes *salida)
{
    /* HZ1: exactamente lo de siempre. */
    if (largo >= 3 && !memcmp(z, "HZ1", 3)) {
        if (largo < 4)
            return HZ_ERR_DANADO;
        return decodificar_cuerpo(z, largo, salida, 0);
    }
    if (largo < 3 || memcmp(z, "HZ2", 3))
        return HZ_ERR_NO_HZ;

    /* HZ2: firma (3) + modo (1) + ... + CRC (4): al menos 8 bytes. */
    if (largo < 8)
        return HZ_ERR_DANADO;
    size_t largo_sin_crc = largo - 4;
    uint32_t crc_guardado = lee32(z + largo_sin_crc);
    int r = decodificar_cuerpo(z, largo_sin_crc, salida, 1);
    if (r)
        return r;
    /* El WAV ya esta rehecho en memoria: su huella tiene que ser la que se
       guardo al comprimir. Si no, no se devuelve nada (main no escribe). */
    if (crc32_calcular(salida->datos, salida->largo) != crc_guardado)
        return HZ_ERR_SUMA;
    return HZ_OK;
}

