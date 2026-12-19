/*
 * hilos.c - hilos con lo que trae cada sistema: Windows tiene los suyos y
 * Linux/macOS usan "pthreads". Ver hilos.h.
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include <stdlib.h>
#include <string.h>

#include "hilos.h"

#ifdef _WIN32
#if !defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0600
#  undef _WIN32_WINNT
#  define _WIN32_WINNT 0x0600     /* Vista o mas nuevo: candados SRW y senales */
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static DWORD WINAPI inicio_hilo(LPVOID p)
{
    Hilo *h = p;
    h->resultado = h->funcion(h->datos);
    return 0;
}

int hilo_crear(Hilo *h, int (*funcion)(void *), void *datos)
{
    h->funcion = funcion;
    h->datos = datos;
    h->resultado = 0;
    h->en_hilo = 0;
    /* 256 KB de pila apartados desde el principio. Con 0, Windows aparta solo
       4 KB y agranda la pila despues; si en ese momento ya no queda memoria,
       el programa se cae de golpe en vez de decir "no alcanzo la memoria".
       Asi, si no hay memoria, falla aqui CreateThread y se sigue sin hilo. */
    h->manija = CreateThread(NULL, 256 * 1024, inicio_hilo, h, 0, NULL);
    if (!h->manija)
        return 0;
    h->en_hilo = 1;
    return 1;
}

typedef SRWLOCK Candado;
typedef CONDITION_VARIABLE Senal;
static int candado_iniciar(Candado *c) { InitializeSRWLock(c); return 1; }
static void candado_cerrar(Candado *c) { AcquireSRWLockExclusive(c); }
static void candado_abrir(Candado *c) { ReleaseSRWLockExclusive(c); }
static void candado_destruir(Candado *c) { (void)c; }
static int senal_iniciar(Senal *s) { InitializeConditionVariable(s); return 1; }
static void senal_esperar(Senal *s, Candado *c) { SleepConditionVariableSRW(s, c, INFINITE, 0); }
static void senal_todos(Senal *s) { WakeAllConditionVariable(s); }
static void senal_destruir(Senal *s) { (void)s; }

int hilo_esperar(Hilo *h)
{
    if (h->en_hilo) {
        WaitForSingleObject((HANDLE)h->manija, INFINITE);
        CloseHandle((HANDLE)h->manija);
        h->en_hilo = 0;
    }
    return h->resultado;
}

#else
#include <pthread.h>
#include <unistd.h>

static void *inicio_hilo(void *p)
{
    Hilo *h = p;
    h->resultado = h->funcion(h->datos);
    return NULL;
}

int hilo_crear(Hilo *h, int (*funcion)(void *), void *datos)
{
    h->funcion = funcion;
    h->datos = datos;
    h->resultado = 0;
    h->en_hilo = 0;
    h->manija = NULL;
    pthread_t *t = malloc(sizeof *t);
    if (!t)
        return 0;
    if (pthread_create(t, NULL, inicio_hilo, h) != 0) {
        free(t);
        return 0;
    }
    h->manija = t;
    h->en_hilo = 1;
    return 1;
}

typedef pthread_mutex_t Candado;
typedef pthread_cond_t Senal;
static int candado_iniciar(Candado *c) { return pthread_mutex_init(c, NULL) == 0; }
static void candado_cerrar(Candado *c) { pthread_mutex_lock(c); }
static void candado_abrir(Candado *c) { pthread_mutex_unlock(c); }
static void candado_destruir(Candado *c) { pthread_mutex_destroy(c); }
static int senal_iniciar(Senal *s) { return pthread_cond_init(s, NULL) == 0; }
static void senal_esperar(Senal *s, Candado *c) { pthread_cond_wait(s, c); }
static void senal_todos(Senal *s) { pthread_cond_broadcast(s); }
static void senal_destruir(Senal *s) { pthread_cond_destroy(s); }

int hilo_esperar(Hilo *h)
{
    if (h->en_hilo) {
        pthread_t *t = h->manija;
        pthread_join(*t, NULL);
        free(t);
        h->manija = NULL;
        h->en_hilo = 0;
    }
    return h->resultado;
}
#endif

void hilo_lanzar(Hilo *h, int (*funcion)(void *), void *datos)
{
    if (!hilo_crear(h, funcion, datos))
        h->resultado = funcion(datos);  /* no hubo hilo: se hace aqui mismo */
}

/* ---- Linea de produccion ---- */
#define MAX_AVANCES 32

struct Avance {
    Tuberia *t;
    size_t listo;           /* solo se toca con el candado cerrado */
    Senal cambio;           /* despierta a quien espera este contador */
};

struct Tuberia {
    Candado candado;        /* uno para toda la linea: se usa pocas veces */
    int parada;
    int n;
    Avance *avances[MAX_AVANCES];
};

Tuberia *tuberia_nueva(void)
{
    Tuberia *t = calloc(1, sizeof *t);
    if (!t)
        return NULL;
    if (!candado_iniciar(&t->candado)) {
        free(t);
        return NULL;
    }
    return t;
}

Avance *tuberia_avance(Tuberia *t)
{
    if (t->n == MAX_AVANCES)
        return NULL;
    Avance *a = calloc(1, sizeof *a);
    if (!a)
        return NULL;
    if (!senal_iniciar(&a->cambio)) {
        free(a);
        return NULL;
    }
    a->t = t;
    t->avances[t->n++] = a;
    return a;
}

void tuberia_parar(Tuberia *t)
{
    candado_cerrar(&t->candado);
    t->parada = 1;
    for (int i = 0; i < t->n; i++)
        senal_todos(&t->avances[i]->cambio);
    candado_abrir(&t->candado);
}

void tuberia_liberar(Tuberia *t)
{
    if (!t)
        return;
    for (int i = 0; i < t->n; i++) {
        senal_destruir(&t->avances[i]->cambio);
        free(t->avances[i]);
    }
    candado_destruir(&t->candado);
    free(t);
}

void avance_publicar(Avance *a, size_t listo)
{
    candado_cerrar(&a->t->candado);
    a->listo = listo;
    senal_todos(&a->cambio);
    candado_abrir(&a->t->candado);
}

size_t avance_esperar(Avance *a, size_t n)
{
    Tuberia *t = a->t;
    candado_cerrar(&t->candado);
    while (a->listo < n && !t->parada)
        senal_esperar(&a->cambio, &t->candado);
    size_t r = t->parada ? 0 : a->listo;
    candado_abrir(&t->candado);
    return r;
}

static int solo_uno = 0;     /* 1 = se pidio trabajar con un solo hilo */

void hilos_limitar_a_uno(void) { solo_uno = 1; }

int hilos_permitidos(void)
{
    const char *v = getenv("HECHIZO_HILOS");
    if (solo_uno || (v && strcmp(v, "1") == 0))
        return 1;
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
#else
    long nr = sysconf(_SC_NPROCESSORS_ONLN);
    int n = (nr > 0) ? (int)nr : 1;
#endif
    if (n < 1) n = 1;
    if (n > 16) n = 16;
    return n;
}
