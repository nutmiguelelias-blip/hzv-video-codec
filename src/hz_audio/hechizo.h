/*
 * hechizo.h - piezas compartidas del codec Hechizo, version en C.
 *
 * Es la MISMA receta que la version de Python (F2b, la del sobre sellado):
 * las mismas cuentas, en el mismo orden, y el mismo formato .hz (HZ1).
 * Por eso un .hz HZ1 hecho aqui (encode --hz1) es identico, byte por byte,
 * al de Python, y cada version abre los archivos HZ1 de la otra.
 * El formato HZ2 (el de omision en C) es el HZ1 con la firma "HZ2" y 4 bytes
 * mas al final: la suma de verificacion CRC-32 del WAV (ver codec.c). La
 * version de Python no conoce HZ2.
 *
 * Como en la version de Python, los comentarios van sin acentos para que
 * se lean bien en cualquier editor y en cualquier consola.
 */
#ifndef HECHIZO_H
#define HECHIZO_H

#include <stddef.h>
#include <stdint.h>

/* Esta version supone un sistema de 64 bits y que ">>" con negativos
   redondea hacia abajo (asi lo hacen clang y gcc en Windows, Linux y macOS).
   Si algun compilador raro no cumple, mejor que no compile a que de bytes
   distintos sin avisar. */
_Static_assert(sizeof(size_t) >= 8, "hace falta un sistema de 64 bits");
_Static_assert((-1 >> 1) == -1, "hace falta desplazamiento aritmetico");

/* Resultados: 0 = todo bien; los demas son errores con su mensaje. */
enum {
    HZ_OK = 0,
    HZ_ERR_MEMORIA,     /* no alcanzo la memoria */
    HZ_ERR_NO_HZ,       /* el archivo no empieza con la firma de .hz */
    HZ_ERR_DANADO,      /* el .hz esta danado o incompleto */
    HZ_ERR_RANGO,       /* numeros fuera de rango: archivo danado */
    HZ_ERR_PARAMETROS,  /* configuracion que esta version no maneja */
    HZ_ERR_LEER,        /* no se pudo leer la entrada */
    HZ_ERR_ESCRIBIR,    /* no se pudo escribir la salida */
    /* Protecciones de la consola (no son errores del codec): */
    HZ_ERR_YA_EXISTE,   /* la salida ya existe y no se pidio reemplazarla (-f) */
    HZ_ERR_CARPETA,     /* la salida es una carpeta */
    HZ_ERR_MISMO,       /* la entrada y la salida son el mismo archivo */
    HZ_ERR_ES_HZ,       /* se pidio encode de un archivo que ya es .hz */
    HZ_ERR_FLUJO,       /* la salida es un flujo alterno de NTFS ("x.wav:nota") */
    HZ_ERR_COMPILACION, /* esta compilacion no da los mismos decimales que Python */
    HZ_ERR_DISCO,       /* la salida es un disco entero (/dev/sda) */
    HZ_ERR_EXCESO,      /* el .hz pide mucho mas trabajo o memoria de lo normal */
    HZ_ERR_SUMA         /* HZ2: la suma de verificacion (CRC-32) no coincide */
};

/* Ningun archivo valido llega a estos tamanos: con la configuracion del
   programa, los residuos quedan por debajo de 2^48 y las senales tambien.
   Si un archivo los pasa, esta danado y el programa se detiene con un
   error en lugar de inventar numeros. */
#define GUARDA_RESIDUO ((int64_t)1 << 50)
#define GUARDA_SENAL   ((int64_t)1 << 56)

/* ---- lista de bytes que crece sola (como el bytearray de Python) ---- */
typedef struct {
    uint8_t *datos;
    size_t largo, capacidad;
    int sin_memoria;
} Bytes;

void bytes_agregar(Bytes *b, const void *p, size_t n);
void bytes_byte(Bytes *b, uint8_t v);
void bytes_liberar(Bytes *b);

/* ---- filtros.c: etapas de prediccion ----
   filtros_iniciar() se llama una vez al arrancar (elige las instrucciones
   mas rapidas que tenga el procesador; el resultado es el mismo). */
void filtros_iniciar(void);

/* 1 si los decimales de esta compilacion son identicos a los de Python
   (ver filtros.c). Si da 0, el programa no debe trabajar. */
int filtros_autoprueba(void);
/*
   Todas reciben la entrada y escriben la salida (pueden ser el mismo arreglo,
   salvo 'ref' de la etapa cruzada). decodificar = 0 al codificar, 1 al reves. */
void prefiltro_cod(const int64_t *x, int64_t *y, size_t n);
int  prefiltro_dec_trozo(int64_t *ant, const int64_t *e, int64_t *y, size_t desde, size_t hasta);

/* Las etapas con memoria tambien se pueden usar por trozos seguidos (para
   la "linea de produccion"): crear, procesar desde..hasta varias veces y
   liberar. Da lo mismo que procesar todo de una vez. */
typedef struct EtapaNLMS EtapaNLMS;
EtapaNLMS *nlms_nueva(int N, int s, int decodificar, int *error);
int  nlms_procesar(EtapaNLMS *e, const int64_t *entrada, int64_t *salida, size_t desde, size_t hasta);
void nlms_liberar(EtapaNLMS *e);
typedef struct EtapaLPC EtapaLPC;
EtapaLPC *lpc_nueva(int p, uint32_t B, uint32_t W, int Q, int decodificar, int *error);
int  lpc_procesar(EtapaLPC *e, const int64_t *entrada, int64_t *salida, size_t desde, size_t hasta);
void lpc_liberar(EtapaLPC *e);
int  prefiltro_dec(const int64_t *e, int64_t *y, size_t n);
int  etapa_lpc_atras(const int64_t *entrada, int64_t *salida, size_t total,
                     int p, uint32_t B, uint32_t W, int Q, int decodificar);
int  etapa_nlms(const int64_t *entrada, int64_t *salida, size_t total,
                int N, int s, int decodificar);
int  etapa_cruzada(const int64_t *entrada, const int64_t *ref, int64_t *salida,
                   size_t total, int K, int s, int decodificar);

/* ---- rango.c: codificador aritmetico y modelo de los residuos ---- */
typedef struct {
    uint64_t low;       /* inicio del intervalo (hasta 33 bits) */
    uint32_t rng;       /* ancho del intervalo (32 bits) */
    uint32_t cache;     /* byte que espera por si llega un acarreo */
    uint64_t pend;      /* cuantos bytes esperan (cache + 0xFF pendientes) */
    Bytes out;
} Codificador;

typedef struct {
    const uint8_t *d;   /* los datos (sin el relleno de ceros) */
    size_t largo;
    size_t pos;
    uint64_t code;
    uint32_t rng;
    int error;
} Decodificador;

typedef struct {
    int desp, lento;
    uint16_t pa[12288]; uint8_t ca[12288];   /* arbol del tamano b */
    uint16_t pm1[4096]; uint8_t cm1[4096];   /* primer bit de mantisa */
    uint16_t pm2[8192]; uint8_t cm2[8192];   /* segundo bit de mantisa */
    uint16_t ps[3];     uint8_t cs[3];       /* signo */
    uint64_t A, S;                           /* promedios moviles de |e| */
    int prev;                                /* signo del residuo anterior */
} ModeloResiduos;

void rango_iniciar_tablas(void);
void codificador_iniciar(Codificador *c);
void codificador_terminar(Codificador *c);
void decodificador_iniciar(Decodificador *d, const uint8_t *datos, size_t largo);
void modelo_iniciar(ModeloResiduos *m, int desp, int lento);
void codificar_lista(Codificador *c, ModeloResiduos *m, const int64_t *valores, size_t n);
int  decodificar_lista(Decodificador *d, ModeloResiduos *m, int64_t *salida, size_t n);

#endif
