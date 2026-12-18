/*
 * hilos.h - correr una tarea en otro nucleo del procesador ("hilo").
 *
 * Un hilo es como un segundo cocinero en la misma cocina: mientras uno
 * prepara el canal izquierdo, el otro prepara el derecho, y al final se
 * juntan. Las cuentas de cada tarea son las mismas que sin hilos, asi que el
 * resultado no cambia; solo termina antes.
 *
 * Si el sistema no deja crear el hilo, la tarea se corre ahi mismo (mas
 * lento, pero igual de correcto).
 */
#ifndef HILOS_H
#define HILOS_H

#include <stddef.h>

typedef struct {
    int (*funcion)(void *);
    void *datos;
    int resultado;
    int en_hilo;        /* 1 si corre en un hilo aparte (hay que esperarlo) */
    void *manija;       /* lo que el sistema usa para identificar el hilo */
} Hilo;

/* Empieza funcion(datos) en otro hilo. */
void hilo_lanzar(Hilo *h, int (*funcion)(void *), void *datos);

/* Igual, pero si no se puede crear el hilo NO la corre: devuelve 0. */
int hilo_crear(Hilo *h, int (*funcion)(void *), void *datos);

/* Espera a que termine y devuelve lo que regreso la funcion. */
int hilo_esperar(Hilo *h);

/* Si se permite trabajar en paralelo: da 1 si la variable de entorno
   HECHIZO_HILOS vale 1 (para comparar o para no ocupar el equipo) y, si no,
   un numero mayor que 1. El codigo solo pregunta "> 1": no es el total de
   hilos. Al descomprimir en estereo, la linea de produccion puede llegar a
   7 hilos a la vez (revision HM-05). */
int hilos_permitidos(void);

/* Desde ahora hilos_permitidos() da 1. Se usa para reintentar con menos
   memoria: con un solo hilo el resultado es el mismo, solo mas lento. */
void hilos_limitar_a_uno(void);

/* ---- Linea de produccion ----
   Varios trabajadores en fila: cada uno toma un trozo del anterior, hace su
   parte y avisa al siguiente. Un "Avance" dice hasta que muestra ya termino
   un trabajador; el siguiente espera (dormido, sin gastar procesador) hasta
   que haya trozo nuevo. Si alguno falla, se para toda la linea. */
typedef struct Tuberia Tuberia;
typedef struct Avance Avance;

Tuberia *tuberia_nueva(void);
Avance *tuberia_avance(Tuberia *t);         /* un contador nuevo (NULL si no hay memoria) */
void tuberia_parar(Tuberia *t);             /* alguien fallo: despertar a todos y parar */
void tuberia_liberar(Tuberia *t);           /* libera tambien sus contadores */
void avance_publicar(Avance *a, size_t listo);
/* Espera a que haya por lo menos n muestras listas. Devuelve cuantas hay,
   o 0 si la linea se paro. */
size_t avance_esperar(Avance *a, size_t n);

#endif
