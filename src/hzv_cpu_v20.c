/*
 * hzv_cpu_v20.c - Motor CPU C11/AVX2 bit-exacto para HZV v2.0 (CUDA == CPU).
 *
 * Implementa con paridad IEEE-754 exacta (`max_abs_pixel_diff == 0`):
 *   - Mode V12/V20 8-bit (`uint8_t`) ME + Encode + Decode
 *   - Mode V20 10-bit (`uint16_t` [0..1023]) ME + Encode + Decode
 *   - Mode V11 Legacy (`HZVG`) Decode
 *   - FiberReconstructor (`deblock8x8` + doble `2D-FWHT_256` + fusion temporal + croma guiado)
 *   - Multihilo portable Win32 (`CreateThread`) / POSIX (`pthreads`)
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#pragma STDC FP_CONTRACT OFF

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <pthread.h>
#  include <stdatomic.h>
#  include <unistd.h>
#endif

#include "hzv_cpu_v20.h"

/* ============================================================================
 * 1. Utilidades portables: nucleos CPU y ejecutor paralelo por lotes
 * ============================================================================ */

HZV_CPU_EXPORT int hzv_cpu_count(void)
{
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
    return n > 0 ? n : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 1;
#endif
}

typedef void (*HzvParRangeFn)(int start, int end, void *ctx);

typedef struct {
    HzvParRangeFn fn;
    void *ctx;
    int total;
    int chunk;
#ifdef _WIN32
    volatile LONG next_idx;
#else
    atomic_int next_idx;
#endif
} HzvParState;

static void par_worker_loop(HzvParState *st)
{
    for (;;) {
#ifdef _WIN32
        int s = (int)InterlockedExchangeAdd(&st->next_idx, (LONG)st->chunk);
#else
        int s = atomic_fetch_add_explicit(&st->next_idx, st->chunk, memory_order_relaxed);
#endif
        if (s >= st->total) break;
        int e = s + st->chunk;
        if (e > st->total) e = st->total;
        st->fn(s, e, st->ctx);
    }
}

#ifdef _WIN32
static DWORD WINAPI par_win32_entry(LPVOID p)
{
    par_worker_loop((HzvParState *)p);
    return 0;
}
#else
static void *par_posix_entry(void *p)
{
    par_worker_loop((HzvParState *)p);
    return NULL;
}
#endif

static void hzv_parallel_for(int total, int chunk, int n_threads, HzvParRangeFn fn, void *ctx)
{
    if (total <= 0) return;
    if (chunk < 1) chunk = 1;
    if (n_threads <= 0) n_threads = hzv_cpu_count();
    if (n_threads > 16) n_threads = 16;
    int max_t = (total + chunk - 1) / chunk;
    if (n_threads > max_t) n_threads = max_t;
    if (n_threads <= 1) {
        fn(0, total, ctx);
        return;
    }

    HzvParState st;
    st.fn = fn;
    st.ctx = ctx;
    st.total = total;
    st.chunk = chunk;
#ifdef _WIN32
    st.next_idx = 0;
    HANDLE hs[16];
    int created = 0;
    for (int t = 0; t < n_threads - 1; ++t) {
        hs[created] = CreateThread(NULL, 256u * 1024u, par_win32_entry, &st, 0, NULL);
        if (hs[created]) created++;
    }
    par_worker_loop(&st);
    if (created > 0) {
        WaitForMultipleObjects((DWORD)created, hs, TRUE, INFINITE);
        for (int t = 0; t < created; ++t) CloseHandle(hs[t]);
    }
#else
    atomic_init(&st.next_idx, 0);
    pthread_t ts[16];
    int created = 0;
    for (int t = 0; t < n_threads - 1; ++t) {
        if (pthread_create(&ts[created], NULL, par_posix_entry, &st) == 0) {
            created++;
        }
    }
    par_worker_loop(&st);
    for (int t = 0; t < created; ++t) {
        pthread_join(ts[t], NULL);
    }
#endif
}

/* ============================================================================
 * 2. Matematica IEEE-754 exacta (paridad bit-a-bit con CUDA sm_75 --fmad=false)
 * ============================================================================ */

static const float g_dz9_mag[5] = {
    0.0f, 1.0f, 2.35f, 4.25f, 7.0f
};

static const float g_lloyd8_lut[8] = {
    -7.0f, -4.37109375f, -2.458984375f, -0.79736328125f,
    0.79736328125f, 2.458984375f, 4.37109375f, 7.0f
};

static const float g_e2b_ladders[16][4] = {
    {1.0f, 0.580078125f, 0.33642578125f, 0.195068359375f},
    {1.0f, 0.607421875f, 0.368896484375f, 0.2239990234375f},
    {1.0f, 0.634765625f, 0.402587890625f, 0.25537109375f},
    {1.0f, 0.662109375f, 0.43798828125f, 0.289794921875f},
    {1.0f, 0.68896484375f, 0.474853515625f, 0.3271484375f},
    {1.0f, 0.71630859375f, 0.51318359375f, 0.36767578125f},
    {1.0f, 0.74365234375f, 0.55322265625f, 0.411376953125f},
    {1.0f, 0.77099609375f, 0.59423828125f, 0.458251953125f},
    {1.0f, 0.79833984375f, 0.63720703125f, 0.5087890625f},
    {1.0f, 0.82568359375f, 0.681640625f, 0.5625f},
    {1.0f, 0.8525390625f, 0.72705078125f, 0.6201171875f},
    {1.0f, 0.8798828125f, 0.7744140625f, 0.681640625f},
    {1.0f, 0.73193359375f, 0.60986328125f, 0.53564453125f},
    {1.0f, 0.65966796875f, 0.51708984375f, 0.435302734375f},
    {1.0f, 0.57421875f, 0.415283203125f, 0.329833984375f},
    {1.0f, 0.5f, 0.333251953125f, 0.25f}
};

static inline int clamp_i(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int float2int_rn(float x)
{
    return (int)lrintf(x);
}

static inline uint8_t clamp_u8_rn(float x)
{
    int v = float2int_rn(x);
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

static inline uint16_t clamp_u16_rn(float x, int max_val)
{
    int v = float2int_rn(x);
    return (uint16_t)(v < 0 ? 0 : (v > max_val ? max_val : v));
}

static inline int clz_u32(uint32_t x)
{
    if (x == 0u) return 32;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_clz(x);
#else
    int n = 0;
    if ((x & 0xFFFF0000u) == 0u) { n += 16; x <<= 16; }
    if ((x & 0xFF000000u) == 0u) { n += 8;  x <<= 8;  }
    if ((x & 0xF0000000u) == 0u) { n += 4;  x <<= 4;  }
    if ((x & 0xC0000000u) == 0u) { n += 2;  x <<= 2;  }
    if ((x & 0x80000000u) == 0u) { n += 1; }
    return n;
#endif
}

/* Conversion IEEE-754 binary32 -> binary16 round-to-nearest-even (identica a __float2half) */
static inline uint16_t f32_to_fp16_rn(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp  = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) return (uint16_t)(sign | 0x7C00u); /* Inf */
        uint32_t nan_m = mant >> 13;
        return (uint16_t)(sign | 0x7E00u | nan_m);
    }

    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u); /* Overflow -> Inf */
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return (uint16_t)sign; /* Underflow -> +-0 */
        }
        uint32_t m = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t h_m = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h_m & 1u))) {
            h_m += 1u;
        }
        return (uint16_t)(sign | h_m);
    }

    uint32_t h_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_m & 1u))) {
        h_m += 1u;
        if (h_m == 0x400u) {
            h_m = 0u;
            new_exp += 1;
            if (new_exp >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | h_m);
}

/* Conversion IEEE-754 binary16 -> binary32 exacta (identica a __half2float) */
static inline float fp16_to_f32(uint16_t h)
{
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t u;

    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            u = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline int seq_4b(int u)
{
    int r = ((u & 1) << 3) | ((u & 2) << 1) | ((u & 4) >> 1) | ((u & 8) >> 3);
    return r ^ (r >> 1);
}

static inline int band_from_seq(int su, int sv)
{
    int mx = (su > sv) ? su : sv;
    if (mx == 0) return -1;
    if (mx < 2)  return 0;
    if (mx < 4)  return 1;
    if (mx < 8)  return 2;
    return 3;
}

/* Reduccion en arbol exactamente igual a __shfl_xor_sync(off=16,8,4,2,1) */
static inline float reduce_sum_warp32(float lv[32])
{
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < off; ++l) {
            lv[l] = lv[l] + lv[l + off];
        }
    }
    return lv[0];
}

/* FWHT_256 ortonormal (1/16) con el mismo orden exacto de mariposas que fwht256_warp_inplace */
static inline void fwht256_cpu_inplace(float v[256])
{
    /* Etapas 0, 1, 2 (strides 1, 2, 4 dentro de cada grupo de 8) */
    for (int base = 0; base < 256; base += 8) {
        float a, b;
        a = v[base + 0]; b = v[base + 1]; v[base + 0] = a + b; v[base + 1] = a - b;
        a = v[base + 2]; b = v[base + 3]; v[base + 2] = a + b; v[base + 3] = a - b;
        a = v[base + 4]; b = v[base + 5]; v[base + 4] = a + b; v[base + 5] = a - b;
        a = v[base + 6]; b = v[base + 7]; v[base + 6] = a + b; v[base + 7] = a - b;

        a = v[base + 0]; b = v[base + 2]; v[base + 0] = a + b; v[base + 2] = a - b;
        a = v[base + 1]; b = v[base + 3]; v[base + 1] = a + b; v[base + 3] = a - b;
        a = v[base + 4]; b = v[base + 6]; v[base + 4] = a + b; v[base + 6] = a - b;
        a = v[base + 5]; b = v[base + 7]; v[base + 5] = a + b; v[base + 7] = a - b;

        a = v[base + 0]; b = v[base + 4]; v[base + 0] = a + b; v[base + 4] = a - b;
        a = v[base + 1]; b = v[base + 5]; v[base + 1] = a + b; v[base + 5] = a - b;
        a = v[base + 2]; b = v[base + 6]; v[base + 2] = a + b; v[base + 6] = a - b;
        a = v[base + 3]; b = v[base + 7]; v[base + 3] = a + b; v[base + 7] = a - b;
    }

    /* Etapas 3..7 (strides 8, 16, 32, 64, 128) */
    for (int stride = 8; stride <= 128; stride <<= 1) {
        int step = stride << 1;
        for (int blk = 0; blk < 256; blk += step) {
            for (int i = 0; i < stride; ++i) {
                float a = v[blk + i];
                float b = v[blk + i + stride];
                v[blk + i]          = a + b;
                v[blk + i + stride] = a - b;
            }
        }
    }

    const float inv16 = 0.0625f;
    for (int i = 0; i < 256; ++i) {
        v[i] *= inv16;
    }
}

static inline float est_mv_bits_v12(int dx, int dy, int tdx, int tdy)
{
    if (dx == 0 && dy == 0) return 0.4f;
    if (dx == tdx && dy == tdy) return 2.0f;
    int d0 = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
    int ex = dx - tdx; if (ex < 0) ex = -ex;
    int ey = dy - tdy; if (ey < 0) ey = -ey;
    int dt = ex + ey;
    int dm = (dt < d0) ? dt : d0;
    int bl = 31 - clz_u32((uint32_t)(dm + 1));
    return 4.8f + 2.0f * (float)bl;
}

static inline int quant_rd9_mag(
    float val, float sc, float lam, float r0_base, float r_nz_bias,
    float *out_err, float *out_bits
)
{
    float a = fabsf(val);
    float best_e = a * a;
    float best_r = r0_base;
    float best_j = best_e + lam * best_r;
    int best_m = 0;

    float d1 = a - 1.0f * sc;
    float e1 = d1 * d1;
    float r1 = 2.35f + r_nz_bias;
    float j1 = e1 + lam * r1;
    if (j1 < best_j) { best_j = j1; best_e = e1; best_r = r1; best_m = 1; }

    float d2 = a - 2.35f * sc;
    float e2 = d2 * d2;
    float r2 = 3.55f + r_nz_bias;
    float j2 = e2 + lam * r2;
    if (j2 < best_j) { best_j = j2; best_e = e2; best_r = r2; best_m = 2; }

    float d3 = a - 4.25f * sc;
    float e3 = d3 * d3;
    float r3 = 4.45f + r_nz_bias;
    float j3 = e3 + lam * r3;
    if (j3 < best_j) { best_j = j3; best_e = e3; best_r = r3; best_m = 3; }

    float d4 = a - 7.0f * sc;
    float e4 = d4 * d4;
    float r4 = 5.15f + r_nz_bias;
    float j4 = e4 + lam * r4;
    if (j4 < best_j) { best_j = j4; best_e = e4; best_r = r4; best_m = 4; }

    *out_err = best_e;
    *out_bits = best_r;
    return best_m;
}

/* ============================================================================
 * 3. Histograma 64-bin L1 para 10-bit uint16_t
 * ============================================================================ */

HZV_CPU_EXPORT float hzv_cpu_hist64_l1_u16(
    const uint16_t *y_cur,
    const uint16_t *y_prev,
    size_t n_pixels,
    int bit_depth
)
{
    if (!y_cur || !y_prev || n_pixels == 0u) return 0.0f;
    uint32_t hc[64], hp[64];
    memset(hc, 0, sizeof(hc));
    memset(hp, 0, sizeof(hp));
    int sh = bit_depth > 6 ? (bit_depth - 6) : 0;
    for (size_t i = 0u; i < n_pixels; ++i) {
        uint32_t bc = (uint32_t)(y_cur[i] >> sh);
        uint32_t bp = (uint32_t)(y_prev[i] >> sh);
        if (bc > 63u) bc = 63u;
        if (bp > 63u) bp = 63u;
        hc[bc]++;
        hp[bp]++;
    }
    uint64_t l1 = 0u;
    for (int b = 0; b < 64; ++b) {
        uint32_t a = hc[b], c = hp[b];
        l1 += (a >= c) ? (uint64_t)(a - c) : (uint64_t)(c - a);
    }
    return (float)((double)l1 / (double)n_pixels);
}

/* ============================================================================
 * 4. Mode V12/V20 8-bit CPU (bit-exacto contra CUDA sm_75)
 * ============================================================================ */

typedef struct {
    const uint8_t *cur;
    const uint8_t *prev_recon;
    const int8_t  *prev_mv_dx;
    const int8_t  *prev_mv_dy;
    int8_t        *mv_dx_out;
    int8_t        *mv_dy_out;
    uint32_t      *mc_sad_out;
    int W, H, nx;
    float lam_mv;
    int has_prev_mv;
} MeU8Ctx;

static inline int eval_mv_sse_u8_patch(const uint8_t ref[48 * 48], const uint8_t cur_blk[256], int oy, int ox)
{
    int tot = 0;
    for (int ry = 0; ry < 16; ++ry) {
        const uint8_t *rp = ref + (oy + ry) * 48 + ox;
        const uint8_t *cp = cur_blk + ry * 16;
        for (int rx = 0; rx < 16; ++rx) {
            int d = (int)cp[rx] - (int)rp[rx];
            tot += d * d;
        }
    }
    return tot;
}

static void me_u8_range(int start, int end, void *p)
{
    MeU8Ctx *c = (MeU8Ctx *)p;
    int W = c->W, H = c->H, nx = c->nx;
    uint8_t ref[48 * 48];
    uint8_t cur_blk[256];

    for (int tid = start; tid < end; ++tid) {
        int ty = tid / nx;
        int tx = tid - ty * nx;
        int x0 = tx << 4;
        int y0 = ty << 4;

        for (int sy = 0; sy < 48; ++sy) {
            int gy = clamp_i(y0 - 16 + sy, 0, H - 1);
            const uint8_t *row_p = c->prev_recon + (size_t)gy * (size_t)W;
            uint8_t *dst_r = ref + sy * 48;
            for (int sx = 0; sx < 48; ++sx) {
                int gx = clamp_i(x0 - 16 + sx, 0, W - 1);
                dst_r[sx] = row_p[gx];
            }
        }
        for (int ry = 0; ry < 16; ++ry) {
            memcpy(cur_blk + ry * 16, c->cur + (size_t)(y0 + ry) * (size_t)W + (size_t)x0, 16u);
        }

        int tdx = c->has_prev_mv ? (int)c->prev_mv_dx[tid] : 0;
        int tdy = c->has_prev_mv ? (int)c->prev_mv_dy[tid] : 0;

        float best_cost = 1e30f;
        int best_dx = 0, best_dy = 0;

        for (int oy = 0; oy < 32; oy += 2) {
            int dy = oy - 16;
            for (int ox = 0; ox < 32; ox += 2) {
                int dx = ox - 16;
                int tot_sse = eval_mv_sse_u8_patch(ref, cur_blk, oy, ox);
                float cost = (float)tot_sse + c->lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }

        int c0x = best_dx, c0y = best_dy;
        for (int pass = 0; pass < 3; ++pass) {
            int cx = (pass == 0) ? c0x : ((pass == 1) ? 0 : tdx);
            int cy = (pass == 0) ? c0y : ((pass == 1) ? 0 : tdy);
            if (pass == 2 && tdx == 0 && tdy == 0) continue;
            for (int ry_o = -2; ry_o <= 2; ++ry_o) {
                int dy = cy + ry_o;
                if (dy < -16 || dy > 15) continue;
                for (int rx_o = -2; rx_o <= 2; ++rx_o) {
                    int dx = cx + rx_o;
                    if (dx < -16 || dx > 15) continue;
                    int tot_sse = eval_mv_sse_u8_patch(ref, cur_blk, dy + 16, dx + 16);
                    float cost = (float)tot_sse + c->lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }
        }

        int tot_sad = 0;
        for (int ry = 0; ry < 16; ++ry) {
            const uint8_t *bp = ref + (best_dy + 16 + ry) * 48 + (best_dx + 16);
            const uint8_t *cp = cur_blk + ry * 16;
            for (int rx = 0; rx < 16; ++rx) {
                int d = (int)cp[rx] - (int)bp[rx];
                tot_sad += (d < 0) ? -d : d;
            }
        }

        c->mv_dx_out[tid] = (int8_t)best_dx;
        c->mv_dy_out[tid] = (int8_t)best_dy;
        c->mc_sad_out[tid] = (uint32_t)tot_sad;
    }
}

HZV_CPU_EXPORT int hzv_cpu_modev12_me_plane_u8(
    const uint8_t *cur, const uint8_t *prev_recon,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    int8_t *mv_dx_out, int8_t *mv_dy_out, uint32_t *mc_sad_out,
    int W, int H, float lam_mv, int has_prev_mv, int n_threads
)
{
    if (!cur || !prev_recon || !mv_dx_out || !mv_dy_out || !mc_sad_out || W <= 0 || H <= 0 || (W & 15) || (H & 15))
        return -1;
    int nx = W >> 4, ny = H >> 4;
    MeU8Ctx ctx = { cur, prev_recon, prev_mv_dx, prev_mv_dy, mv_dx_out, mv_dy_out, mc_sad_out, W, H, nx, lam_mv, has_prev_mv };
    hzv_parallel_for(nx * ny, 16, n_threads, me_u8_range, &ctx);
    return 0;
}

typedef struct {
    const uint8_t *cur;
    const uint8_t *prev_recon;
    const int8_t  *mv_dx_in;
    const int8_t  *mv_dy_in;
    const int8_t  *prev_mv_dx;
    const int8_t  *prev_mv_dy;
    uint8_t       *tiers_out;
    int8_t        *mv_dx_out;
    int8_t        *mv_dy_out;
    int16_t       *dc_q_out;
    uint8_t       *sb_mask_out;
    uint16_t      *scales_fp16_out;
    uint8_t       *ac_sym_out;
    uint8_t       *recon_out;
    int W, H, nx;
    float lam;
    int is_pframe;
    int has_prev_mv;
} EncU8Ctx;

static void enc_u8_range(int start, int end, void *p)
{
    EncU8Ctx *c = (EncU8Ctx *)p;
    int W = c->W, H = c->H, nx = c->nx;
    float lam = c->lam;
    int is_pf = c->is_pframe;
    int has_pmv = c->has_prev_mv;
    float sqrt_lam = sqrtf(fmaxf(lam, 1e-4f));

    for (int tid = start; tid < end; ++tid) {
        int ty = tid / nx;
        int tx = tid - ty * nx;
        int x0 = tx << 4;
        int y0 = ty << 4;

        int dx  = is_pf ? (int)c->mv_dx_in[tid] : 0;
        int dy  = is_pf ? (int)c->mv_dy_in[tid] : 0;
        int tdx = (is_pf && has_pmv) ? (int)c->prev_mv_dx[tid] : 0;
        int tdy = (is_pf && has_pmv) ? (int)c->prev_mv_dy[tid] : 0;

        float w[256];
        float lane_sse_z[32];
        float lane_sse_m[32];

        for (int lane = 0; lane < 32; ++lane) {
            int ry  = lane >> 1;
            int rx0 = (lane & 1) << 3;
            int gy_cur = y0 + ry;
            int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
            float sz = 0.0f, sm = 0.0f;
            for (int i = 0; i < 8; ++i) {
                int gx_cur = x0 + rx0 + i;
                float c_val = (float)c->cur[(size_t)gy_cur * (size_t)W + (size_t)gx_cur];
                float p_val = 128.0f;
                if (is_pf) {
                    float p0_val = (float)c->prev_recon[(size_t)gy_cur * (size_t)W + (size_t)gx_cur];
                    float dz = c_val - p0_val;
                    sz = fmaf(dz, dz, sz);
                    int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                    p_val = (float)c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
                float res = c_val - p_val;
                w[(lane << 3) | i] = res;
                sm = fmaf(res, res, sm);
            }
            lane_sse_z[lane] = sz;
            lane_sse_m[lane] = sm;
        }

        float sse_zero = reduce_sum_warp32(lane_sse_z);
        float sse_mv   = reduce_sum_warp32(lane_sse_m);

        fwht256_cpu_inplace(w);

        float dc_w = w[0];
        int qdc = clamp_i(float2int_rn(dc_w), -32767, 32767);
        float dc_rec = (float)qdc;
        float dc_err = (dc_w - dc_rec) * (dc_w - dc_rec);

        float lane_ac[32];
        for (int lane = 0; lane < 32; ++lane) {
            float e = 0.0f;
            for (int i = 0; i < 8; ++i) {
                int k = (lane << 3) | i;
                if (k != 0) e = fmaf(w[k], w[k], e);
            }
            lane_ac[lane] = e;
        }
        float ac_tot_e = reduce_sum_warp32(lane_ac);

        float r_mv = is_pf ? est_mv_bits_v12(dx, dy, tdx, tdy) : 0.0f;
        int aqdc = qdc < 0 ? -qdc : qdc;
        float r_dc = (qdc == 0) ? 0.8f : (2.2f + 1.8f * (float)(31 - clz_u32((uint32_t)(aqdc + 1))));

        float J_T0 = is_pf ? (sse_zero + lam * 0.7f) : 1e30f;
        float J_T1 = is_pf ? (sse_mv + lam * (1.8f + r_mv)) : 1e30f;
        float J_T2 = (dc_err + ac_tot_e) + lam * ((is_pf ? 2.6f : 1.2f) + r_mv + r_dc);

        uint32_t sb_mask = 0u;
        uint16_t best_hs[4] = {0u, 0u, 0u, 0u};
        float tot_ac_gain = 0.0f;

        for (int b = 0; b < 4; ++b) {
            float lane_be[32];
            float band_m = 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                int ry  = lane >> 1;
                int rx0 = (lane & 1) << 3;
                int su = seq_4b(ry);
                float el = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    int sv = seq_4b(rx0 + i);
                    if (band_from_seq(su, sv) == b) {
                        float val = w[(lane << 3) | i];
                        el = fmaf(val, val, el);
                        float av = fabsf(val);
                        if (av > band_m) band_m = av;
                    }
                }
                lane_be[lane] = el;
            }
            float band_e = reduce_sum_warp32(lane_be);

            float sb_ovh    = (b == 0) ? 7.5f  : ((b == 1) ? 9.5f  : ((b == 2) ? 12.0f : 15.0f));
            float r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
            float r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));

            if (band_e > lam * sb_ovh && band_m >= 0.35f) {
                float best_jb = band_e;
                uint16_t best_h = 0u;

                for (int ci = 0; ci < 4; ++ci) {
                    float c_sc;
                    if (ci == 0)      c_sc = fmaxf(band_m / 7.0f, 0.25f);
                    else if (ci == 1) c_sc = fmaxf(band_m / 4.25f, 0.25f);
                    else if (ci == 2) c_sc = fmaxf(sqrt_lam * 1.45f, band_m / 7.5f);
                    else              c_sc = fmaxf(sqrt_lam * 2.30f, band_m / 7.5f);

                    uint16_t h16 = f32_to_fp16_rn(c_sc);
                    if (h16 < 0x7BA0u) h16 = (uint16_t)((h16 + 0x0020u) & 0xFFC0u);
                    float sc = fp16_to_f32(h16);
                    if (sc <= 0.0f) continue;

                    float lane_se[32], lane_rb[32];
                    int any_nz = 0;
                    for (int lane = 0; lane < 32; ++lane) {
                        int ry  = lane >> 1;
                        int rx0 = (lane & 1) << 3;
                        int su = seq_4b(ry);
                        float se_l = 0.0f, rb_l = 0.0f;
                        for (int i = 0; i < 8; ++i) {
                            int sv = seq_4b(rx0 + i);
                            if (band_from_seq(su, sv) == b) {
                                float ee, rr;
                                int mg = quant_rd9_mag(w[(lane << 3) | i], sc, lam, r0_b, r_nz_bias, &ee, &rr);
                                se_l += ee;
                                rb_l += rr;
                                if (mg > 0) any_nz = 1;
                            }
                        }
                        lane_se[lane] = se_l;
                        lane_rb[lane] = rb_l;
                    }
                    if (!any_nz) continue;
                    float se = reduce_sum_warp32(lane_se);
                    float rb = reduce_sum_warp32(lane_rb);
                    float jb = se + lam * (rb + sb_ovh);
                    if (jb < best_jb) {
                        best_jb = jb;
                        best_h = h16;
                    }
                }

                if (best_h != 0u && best_jb < band_e) {
                    sb_mask |= (1u << b);
                    tot_ac_gain += (band_e - best_jb);
                    best_hs[b] = best_h;
                }
            }
        }

        float J_AC = (sb_mask != 0u) ? (J_T2 - tot_ac_gain + lam * 1.4f) : 1e30f;

        int tier = 2;
        float best_J = J_T2;
        if (J_T0 < best_J) { best_J = J_T0; tier = 0; }
        if (J_T1 < best_J) { best_J = J_T1; tier = 1; }
        if (J_AC < best_J) {
            best_J = J_AC;
            if (sb_mask & 8u)      tier = 5;
            else if (sb_mask & 4u) tier = 4;
            else                   tier = 3;
        }

        if (tier < 3) {
            sb_mask = 0u;
            best_hs[0] = best_hs[1] = best_hs[2] = best_hs[3] = 0u;
        }

        c->tiers_out[tid] = (uint8_t)tier;
        c->mv_dx_out[tid] = (int8_t)((tier == 0 || !is_pf) ? 0 : dx);
        c->mv_dy_out[tid] = (int8_t)((tier == 0 || !is_pf) ? 0 : dy);
        c->dc_q_out[tid]  = (int16_t)((tier < 2) ? 0 : qdc);
        c->sb_mask_out[tid] = (uint8_t)sb_mask;
        c->scales_fp16_out[(size_t)tid * 4u + 0u] = best_hs[0];
        c->scales_fp16_out[(size_t)tid * 4u + 1u] = best_hs[1];
        c->scales_fp16_out[(size_t)tid * 4u + 2u] = best_hs[2];
        c->scales_fp16_out[(size_t)tid * 4u + 3u] = best_hs[3];

        if (tier == 0) {
            for (int ry = 0; ry < 16; ++ry) {
                size_t ro = (size_t)(y0 + ry) * (size_t)W + (size_t)x0;
                memcpy(c->recon_out + ro, c->prev_recon + ro, 16u);
            }
            continue;
        }
        if (tier == 1) {
            for (int ry = 0; ry < 16; ++ry) {
                int gy_cur = y0 + ry;
                int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
                for (int rx = 0; rx < 16; ++rx) {
                    int gx_cur = x0 + rx;
                    int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                    c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] =
                        c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
            }
            continue;
        }

        if (tier == 2) {
            w[0] = dc_rec;
            for (int k = 1; k < 256; ++k) w[k] = 0.0f;
        } else {
            uint8_t *sym_ptr = c->ac_sym_out + (size_t)tid * 256u;
            float scs[4] = {
                fp16_to_f32(best_hs[0]), fp16_to_f32(best_hs[1]),
                fp16_to_f32(best_hs[2]), fp16_to_f32(best_hs[3])
            };
            w[0] = dc_rec;
            sym_ptr[0] = 0u;
            for (int ry = 0; ry < 16; ++ry) {
                int su = seq_4b(ry);
                for (int rx = 0; rx < 16; ++rx) {
                    int k = (ry << 4) | rx;
                    if (k == 0) continue;
                    int sv = seq_4b(rx);
                    int b = band_from_seq(su, sv);
                    if ((sb_mask >> b) & 1u) {
                        float r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
                        float r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));
                        float ee, rr;
                        int mg = quant_rd9_mag(w[k], scs[b], lam, r0_b, r_nz_bias, &ee, &rr);
                        uint32_t sgn = (w[k] < 0.0f) ? 1u : 0u;
                        uint8_t sym = (mg == 0) ? 0u : (uint8_t)((uint32_t)mg | (sgn << 3));
                        sym_ptr[k] = sym;
                        w[k] = (mg == 0) ? 0.0f : ((sgn ? -1.0f : 1.0f) * g_dz9_mag[mg] * scs[b]);
                    } else {
                        sym_ptr[k] = 0u;
                        w[k] = 0.0f;
                    }
                }
            }
        }

        fwht256_cpu_inplace(w);
        for (int ry = 0; ry < 16; ++ry) {
            int gy_cur = y0 + ry;
            int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
            for (int rx = 0; rx < 16; ++rx) {
                int gx_cur = x0 + rx;
                float base = 128.0f;
                if (is_pf) {
                    int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                    base = (float)c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
                c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = clamp_u8_rn(base + w[(ry << 4) | rx]);
            }
        }
    }
}

HZV_CPU_EXPORT int hzv_cpu_modev12_encode_plane_u8(
    const uint8_t *cur, const uint8_t *prev_recon,
    const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    uint8_t *tiers_out, int8_t *mv_dx_out, int8_t *mv_dy_out,
    int16_t *dc_q_out, uint8_t *sb_mask_out, uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out, uint8_t *recon_out,
    int W, int H, float lam, int is_pframe, int has_prev_mv, int n_threads
)
{
    if (!cur || !tiers_out || !mv_dx_out || !mv_dy_out || !dc_q_out || !sb_mask_out ||
        !scales_fp16_out || !ac_sym_out || !recon_out || W <= 0 || H <= 0 || (W & 15) || (H & 15))
        return -1;
    if (is_pframe && (!prev_recon || !mv_dx_in || !mv_dy_in)) return -1;
    int nx = W >> 4, ny = H >> 4;
    EncU8Ctx ctx = {
        cur, prev_recon, mv_dx_in, mv_dy_in, prev_mv_dx, prev_mv_dy,
        tiers_out, mv_dx_out, mv_dy_out, dc_q_out, sb_mask_out,
        scales_fp16_out, ac_sym_out, recon_out, W, H, nx, lam, is_pframe, has_prev_mv
    };
    hzv_parallel_for(nx * ny, 32, n_threads, enc_u8_range, &ctx);
    return 0;
}

typedef struct {
    const uint8_t  *tiers;
    const int8_t   *mv_dx_in;
    const int8_t   *mv_dy_in;
    const int16_t  *dc_q_in;
    const uint8_t  *sb_mask_in;
    const uint16_t *scales_fp16_in;
    const uint8_t  *ac_sym_in;
    const uint8_t  *prev_recon;
    uint8_t        *recon_out;
    int W, H, nx, is_pframe;
} DecU8Ctx;

static void dec_u8_range(int start, int end, void *p)
{
    DecU8Ctx *c = (DecU8Ctx *)p;
    int W = c->W, H = c->H, nx = c->nx, is_pf = c->is_pframe;

    for (int tid = start; tid < end; ++tid) {
        int ty = tid / nx;
        int tx = tid - ty * nx;
        int x0 = tx << 4;
        int y0 = ty << 4;

        int tier = (int)c->tiers[tid];
        if (tier == 0) {
            for (int ry = 0; ry < 16; ++ry) {
                size_t ro = (size_t)(y0 + ry) * (size_t)W + (size_t)x0;
                if (is_pf) memcpy(c->recon_out + ro, c->prev_recon + ro, 16u);
                else       memset(c->recon_out + ro, 128, 16u);
            }
            continue;
        }

        int dx = is_pf ? (int)c->mv_dx_in[tid] : 0;
        int dy = is_pf ? (int)c->mv_dy_in[tid] : 0;

        if (tier == 1) {
            for (int ry = 0; ry < 16; ++ry) {
                int gy_cur = y0 + ry;
                int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
                for (int rx = 0; rx < 16; ++rx) {
                    int gx_cur = x0 + rx;
                    if (is_pf) {
                        int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                        c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] =
                            c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                    } else {
                        c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = 128u;
                    }
                }
            }
            continue;
        }

        float dc_rec = (float)c->dc_q_in[tid];
        float w[256];
        if (tier == 2) {
            w[0] = dc_rec;
            for (int k = 1; k < 256; ++k) w[k] = 0.0f;
        } else {
            uint32_t sb_mask = (uint32_t)c->sb_mask_in[tid];
            float scs[4];
            scs[0] = (sb_mask & 1u) ? fp16_to_f32(c->scales_fp16_in[(size_t)tid * 4u + 0u]) : 0.0f;
            scs[1] = (sb_mask & 2u) ? fp16_to_f32(c->scales_fp16_in[(size_t)tid * 4u + 1u]) : 0.0f;
            scs[2] = (sb_mask & 4u) ? fp16_to_f32(c->scales_fp16_in[(size_t)tid * 4u + 2u]) : 0.0f;
            scs[3] = (sb_mask & 8u) ? fp16_to_f32(c->scales_fp16_in[(size_t)tid * 4u + 3u]) : 0.0f;
            const uint8_t *sym_ptr = c->ac_sym_in + (size_t)tid * 256u;

            w[0] = dc_rec;
            for (int ry = 0; ry < 16; ++ry) {
                int su = seq_4b(ry);
                for (int rx = 0; rx < 16; ++rx) {
                    int k = (ry << 4) | rx;
                    if (k == 0) continue;
                    int sv = seq_4b(rx);
                    int b = band_from_seq(su, sv);
                    if ((sb_mask >> b) & 1u) {
                        uint8_t sym = sym_ptr[k];
                        int mg = (int)(sym & 7u);
                        if (mg == 0) {
                            w[k] = 0.0f;
                        } else {
                            int sgn = (int)((sym >> 3) & 1u);
                            w[k] = (sgn ? -1.0f : 1.0f) * g_dz9_mag[mg] * scs[b];
                        }
                    } else {
                        w[k] = 0.0f;
                    }
                }
            }
        }

        fwht256_cpu_inplace(w);
        for (int ry = 0; ry < 16; ++ry) {
            int gy_cur = y0 + ry;
            int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
            for (int rx = 0; rx < 16; ++rx) {
                int gx_cur = x0 + rx;
                float base = 128.0f;
                if (is_pf) {
                    int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                    base = (float)c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
                c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = clamp_u8_rn(base + w[(ry << 4) | rx]);
            }
        }
    }
}

HZV_CPU_EXPORT int hzv_cpu_modev12_decode_plane_u8(
    const uint8_t *tiers, const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int16_t *dc_q_in, const uint8_t *sb_mask_in,
    const uint16_t *scales_fp16_in, const uint8_t *ac_sym_in,
    const uint8_t *prev_recon, uint8_t *recon_out,
    int W, int H, int is_pframe, int n_threads
)
{
    if (!tiers || !dc_q_in || !sb_mask_in || !recon_out || W <= 0 || H <= 0 || (W & 15) || (H & 15))
        return -1;
    if (is_pframe && (!prev_recon || !mv_dx_in || !mv_dy_in)) return -1;
    int nx = W >> 4, ny = H >> 4;
    DecU8Ctx ctx = {
        tiers, mv_dx_in, mv_dy_in, dc_q_in, sb_mask_in,
        scales_fp16_in, ac_sym_in, prev_recon, recon_out, W, H, nx, is_pframe
    };
    hzv_parallel_for(nx * ny, 64, n_threads, dec_u8_range, &ctx);
    return 0;
}

/* ============================================================================
 * 5. Mode V20 10-bit uint16_t CPU (bit-exacto contra CUDA sm_75)
 * ============================================================================ */

typedef struct {
    const uint16_t *cur;
    const uint16_t *prev_recon;
    const int8_t   *prev_mv_dx;
    const int8_t   *prev_mv_dy;
    int8_t         *mv_dx_out;
    int8_t         *mv_dy_out;
    uint32_t       *mc_sad_out;
    int W, H, nx;
    float lam_mv;
    int has_prev_mv;
} MeU16Ctx;

static inline int eval_mv_sse_u16_patch(const uint16_t ref[48 * 48], const uint16_t cur_blk[256], int oy, int ox)
{
    int tot = 0;
    for (int ry = 0; ry < 16; ++ry) {
        const uint16_t *rp = ref + (oy + ry) * 48 + ox;
        const uint16_t *cp = cur_blk + ry * 16;
        for (int rx = 0; rx < 16; ++rx) {
            int d = (int)cp[rx] - (int)rp[rx];
            tot += d * d;
        }
    }
    return tot;
}

static void me_u16_range(int start, int end, void *p)
{
    MeU16Ctx *c = (MeU16Ctx *)p;
    int W = c->W, H = c->H, nx = c->nx;
    uint16_t ref[48 * 48];
    uint16_t cur_blk[256];

    for (int tid = start; tid < end; ++tid) {
        int ty = tid / nx;
        int tx = tid - ty * nx;
        int x0 = tx << 4;
        int y0 = ty << 4;

        for (int sy = 0; sy < 48; ++sy) {
            int gy = clamp_i(y0 - 16 + sy, 0, H - 1);
            const uint16_t *row_p = c->prev_recon + (size_t)gy * (size_t)W;
            uint16_t *dst_r = ref + sy * 48;
            for (int sx = 0; sx < 48; ++sx) {
                int gx = clamp_i(x0 - 16 + sx, 0, W - 1);
                dst_r[sx] = row_p[gx];
            }
        }
        for (int ry = 0; ry < 16; ++ry) {
            memcpy(cur_blk + ry * 16, c->cur + (size_t)(y0 + ry) * (size_t)W + (size_t)x0, 16u * sizeof(uint16_t));
        }

        int tdx = c->has_prev_mv ? (int)c->prev_mv_dx[tid] : 0;
        int tdy = c->has_prev_mv ? (int)c->prev_mv_dy[tid] : 0;

        float best_cost = 1e30f;
        int best_dx = 0, best_dy = 0;

        for (int oy = 0; oy < 32; oy += 2) {
            int dy = oy - 16;
            for (int ox = 0; ox < 32; ox += 2) {
                int dx = ox - 16;
                int tot_sse = eval_mv_sse_u16_patch(ref, cur_blk, oy, ox);
                float cost = (float)tot_sse + c->lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }

        int c0x = best_dx, c0y = best_dy;
        for (int pass = 0; pass < 3; ++pass) {
            int cx = (pass == 0) ? c0x : ((pass == 1) ? 0 : tdx);
            int cy = (pass == 0) ? c0y : ((pass == 1) ? 0 : tdy);
            if (pass == 2 && tdx == 0 && tdy == 0) continue;
            for (int ry_o = -2; ry_o <= 2; ++ry_o) {
                int dy = cy + ry_o;
                if (dy < -16 || dy > 15) continue;
                for (int rx_o = -2; rx_o <= 2; ++rx_o) {
                    int dx = cx + rx_o;
                    if (dx < -16 || dx > 15) continue;
                    int tot_sse = eval_mv_sse_u16_patch(ref, cur_blk, dy + 16, dx + 16);
                    float cost = (float)tot_sse + c->lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }
        }

        int tot_sad = 0;
        for (int ry = 0; ry < 16; ++ry) {
            const uint16_t *bp = ref + (best_dy + 16 + ry) * 48 + (best_dx + 16);
            const uint16_t *cp = cur_blk + ry * 16;
            for (int rx = 0; rx < 16; ++rx) {
                int d = (int)cp[rx] - (int)bp[rx];
                tot_sad += (d < 0) ? -d : d;
            }
        }

        c->mv_dx_out[tid] = (int8_t)best_dx;
        c->mv_dy_out[tid] = (int8_t)best_dy;
        c->mc_sad_out[tid] = (uint32_t)tot_sad;
    }
}

HZV_CPU_EXPORT int hzv_cpu_modev20_me_plane_u16(
    const uint16_t *cur, const uint16_t *prev_recon,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    int8_t *mv_dx_out, int8_t *mv_dy_out, uint32_t *mc_sad_out,
    int W, int H, float lam_mv, int has_prev_mv, int n_threads
)
{
    if (!cur || !prev_recon || !mv_dx_out || !mv_dy_out || !mc_sad_out || W <= 0 || H <= 0 || (W & 15) || (H & 15))
        return -1;
    int nx = W >> 4, ny = H >> 4;
    MeU16Ctx ctx = { cur, prev_recon, prev_mv_dx, prev_mv_dy, mv_dx_out, mv_dy_out, mc_sad_out, W, H, nx, lam_mv, has_prev_mv };
    hzv_parallel_for(nx * ny, 16, n_threads, me_u16_range, &ctx);
    return 0;
}

typedef struct {
    const uint16_t *cur;
    const uint16_t *prev_recon;
    const int8_t   *mv_dx_in;
    const int8_t   *mv_dy_in;
    const int8_t   *prev_mv_dx;
    const int8_t   *prev_mv_dy;
    uint8_t        *tiers_out;
    int8_t         *mv_dx_out;
    int8_t         *mv_dy_out;
    int16_t        *dc_q_out;
    uint8_t        *sb_mask_out;
    uint16_t       *scales_fp16_out;
    uint8_t        *ac_sym_out;
    uint16_t       *recon_out;
    int W, H, nx;
    float lam;
    int is_pframe;
    int has_prev_mv;
    int bit_depth;
} EncU16Ctx;

static void enc_u16_range(int start, int end, void *p)
{
    EncU16Ctx *c = (EncU16Ctx *)p;
    int W = c->W, H = c->H, nx = c->nx;
    float lam = c->lam;
    int is_pf = c->is_pframe;
    int has_pmv = c->has_prev_mv;
    int bd = c->bit_depth;
    int max_val = (1 << bd) - 1;
    float mid_val = (float)(1 << (bd - 1));
    float scale_amp = (float)(1 << (bd - 8));
    float sqrt_lam = sqrtf(fmaxf(lam, 1e-4f));
    float min_band_m = 0.35f * scale_amp;
    float min_sc = 0.25f * scale_amp;

    for (int tid = start; tid < end; ++tid) {
        int ty = tid / nx;
        int tx = tid - ty * nx;
        int x0 = tx << 4;
        int y0 = ty << 4;

        int dx  = is_pf ? (int)c->mv_dx_in[tid] : 0;
        int dy  = is_pf ? (int)c->mv_dy_in[tid] : 0;
        int tdx = (is_pf && has_pmv) ? (int)c->prev_mv_dx[tid] : 0;
        int tdy = (is_pf && has_pmv) ? (int)c->prev_mv_dy[tid] : 0;

        float w[256];
        float lane_sse_z[32];
        float lane_sse_m[32];

        for (int lane = 0; lane < 32; ++lane) {
            int ry  = lane >> 1;
            int rx0 = (lane & 1) << 3;
            int gy_cur = y0 + ry;
            int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
            float sz = 0.0f, sm = 0.0f;
            for (int i = 0; i < 8; ++i) {
                int gx_cur = x0 + rx0 + i;
                float c_val = (float)c->cur[(size_t)gy_cur * (size_t)W + (size_t)gx_cur];
                float p_val = mid_val;
                if (is_pf) {
                    float p0_val = (float)c->prev_recon[(size_t)gy_cur * (size_t)W + (size_t)gx_cur];
                    float dz = c_val - p0_val;
                    sz = fmaf(dz, dz, sz);
                    int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                    p_val = (float)c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
                float res = c_val - p_val;
                w[(lane << 3) | i] = res;
                sm = fmaf(res, res, sm);
            }
            lane_sse_z[lane] = sz;
            lane_sse_m[lane] = sm;
        }

        float sse_zero = reduce_sum_warp32(lane_sse_z);
        float sse_mv   = reduce_sum_warp32(lane_sse_m);

        fwht256_cpu_inplace(w);

        float dc_w = w[0];
        int qdc = clamp_i(float2int_rn(dc_w), -32767, 32767);
        float dc_rec = (float)qdc;
        float dc_err = (dc_w - dc_rec) * (dc_w - dc_rec);

        float lane_ac[32];
        for (int lane = 0; lane < 32; ++lane) {
            float e = 0.0f;
            for (int i = 0; i < 8; ++i) {
                int k = (lane << 3) | i;
                if (k != 0) e = fmaf(w[k], w[k], e);
            }
            lane_ac[lane] = e;
        }
        float ac_tot_e = reduce_sum_warp32(lane_ac);

        float r_mv = is_pf ? est_mv_bits_v12(dx, dy, tdx, tdy) : 0.0f;
        int aqdc = qdc < 0 ? -qdc : qdc;
        float r_dc = (qdc == 0) ? 0.8f : (2.2f + 1.8f * (float)(31 - clz_u32((uint32_t)(aqdc + 1))));

        float J_T0 = is_pf ? (sse_zero + lam * 0.7f) : 1e30f;
        float J_T1 = is_pf ? (sse_mv + lam * (1.8f + r_mv)) : 1e30f;
        float J_T2 = (dc_err + ac_tot_e) + lam * ((is_pf ? 2.6f : 1.2f) + r_mv + r_dc);

        uint32_t sb_mask = 0u;
        uint16_t best_hs[4] = {0u, 0u, 0u, 0u};
        float tot_ac_gain = 0.0f;

        for (int b = 0; b < 4; ++b) {
            float lane_be[32];
            float band_m = 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                int ry  = lane >> 1;
                int rx0 = (lane & 1) << 3;
                int su = seq_4b(ry);
                float el = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    int sv = seq_4b(rx0 + i);
                    if (band_from_seq(su, sv) == b) {
                        float val = w[(lane << 3) | i];
                        el = fmaf(val, val, el);
                        float av = fabsf(val);
                        if (av > band_m) band_m = av;
                    }
                }
                lane_be[lane] = el;
            }
            float band_e = reduce_sum_warp32(lane_be);

            float sb_ovh    = (b == 0) ? 7.5f  : ((b == 1) ? 9.5f  : ((b == 2) ? 12.0f : 15.0f));
            float r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
            float r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));

            if (band_e > lam * sb_ovh && band_m >= min_band_m) {
                float best_jb = band_e;
                uint16_t best_h = 0u;

                for (int ci = 0; ci < 4; ++ci) {
                    float c_sc;
                    if (ci == 0)      c_sc = fmaxf(band_m / 7.0f, min_sc);
                    else if (ci == 1) c_sc = fmaxf(band_m / 4.25f, min_sc);
                    else if (ci == 2) c_sc = fmaxf(sqrt_lam * 1.45f, band_m / 7.5f);
                    else              c_sc = fmaxf(sqrt_lam * 2.30f, band_m / 7.5f);

                    uint16_t h16 = f32_to_fp16_rn(c_sc);
                    if (h16 < 0x7BA0u) h16 = (uint16_t)((h16 + 0x0020u) & 0xFFC0u);
                    float sc = fp16_to_f32(h16);
                    if (sc <= 0.0f) continue;

                    float lane_se[32], lane_rb[32];
                    int any_nz = 0;
                    for (int lane = 0; lane < 32; ++lane) {
                        int ry  = lane >> 1;
                        int rx0 = (lane & 1) << 3;
                        int su = seq_4b(ry);
                        float se_l = 0.0f, rb_l = 0.0f;
                        for (int i = 0; i < 8; ++i) {
                            int sv = seq_4b(rx0 + i);
                            if (band_from_seq(su, sv) == b) {
                                float ee, rr;
                                int mg = quant_rd9_mag(w[(lane << 3) | i], sc, lam, r0_b, r_nz_bias, &ee, &rr);
                                se_l += ee;
                                rb_l += rr;
                                if (mg > 0) any_nz = 1;
                            }
                        }
                        lane_se[lane] = se_l;
                        lane_rb[lane] = rb_l;
                    }
                    if (!any_nz) continue;
                    float se = reduce_sum_warp32(lane_se);
                    float rb = reduce_sum_warp32(lane_rb);
                    float jb = se + lam * (rb + sb_ovh);
                    if (jb < best_jb) {
                        best_jb = jb;
                        best_h = h16;
                    }
                }

                if (best_h != 0u && best_jb < band_e) {
                    sb_mask |= (1u << b);
                    tot_ac_gain += (band_e - best_jb);
                    best_hs[b] = best_h;
                }
            }
        }

        float J_AC = (sb_mask != 0u) ? (J_T2 - tot_ac_gain + lam * 1.4f) : 1e30f;

        int tier = 2;
        float best_J = J_T2;
        if (J_T0 < best_J) { best_J = J_T0; tier = 0; }
        if (J_T1 < best_J) { best_J = J_T1; tier = 1; }
        if (J_AC < best_J) {
            best_J = J_AC;
            if (sb_mask & 8u)      tier = 5;
            else if (sb_mask & 4u) tier = 4;
            else                   tier = 3;
        }

        if (tier < 3) {
            sb_mask = 0u;
            best_hs[0] = best_hs[1] = best_hs[2] = best_hs[3] = 0u;
        }

        c->tiers_out[tid] = (uint8_t)tier;
        c->mv_dx_out[tid] = (int8_t)((tier == 0 || !is_pf) ? 0 : dx);
        c->mv_dy_out[tid] = (int8_t)((tier == 0 || !is_pf) ? 0 : dy);
        c->dc_q_out[tid]  = (int16_t)((tier < 2) ? 0 : qdc);
        c->sb_mask_out[tid] = (uint8_t)sb_mask;
        c->scales_fp16_out[(size_t)tid * 4u + 0u] = best_hs[0];
        c->scales_fp16_out[(size_t)tid * 4u + 1u] = best_hs[1];
        c->scales_fp16_out[(size_t)tid * 4u + 2u] = best_hs[2];
        c->scales_fp16_out[(size_t)tid * 4u + 3u] = best_hs[3];

        if (tier == 0) {
            for (int ry = 0; ry < 16; ++ry) {
                size_t ro = (size_t)(y0 + ry) * (size_t)W + (size_t)x0;
                memcpy(c->recon_out + ro, c->prev_recon + ro, 16u * sizeof(uint16_t));
            }
            continue;
        }
        if (tier == 1) {
            for (int ry = 0; ry < 16; ++ry) {
                int gy_cur = y0 + ry;
                int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
                for (int rx = 0; rx < 16; ++rx) {
                    int gx_cur = x0 + rx;
                    int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                    c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] =
                        c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
            }
            continue;
        }

        if (tier == 2) {
            w[0] = dc_rec;
            for (int k = 1; k < 256; ++k) w[k] = 0.0f;
        } else {
            uint8_t *sym_ptr = c->ac_sym_out + (size_t)tid * 256u;
            float scs[4] = {
                fp16_to_f32(best_hs[0]), fp16_to_f32(best_hs[1]),
                fp16_to_f32(best_hs[2]), fp16_to_f32(best_hs[3])
            };
            w[0] = dc_rec;
            sym_ptr[0] = 0u;
            for (int ry = 0; ry < 16; ++ry) {
                int su = seq_4b(ry);
                for (int rx = 0; rx < 16; ++rx) {
                    int k = (ry << 4) | rx;
                    if (k == 0) continue;
                    int sv = seq_4b(rx);
                    int b = band_from_seq(su, sv);
                    if ((sb_mask >> b) & 1u) {
                        float r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
                        float r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));
                        float ee, rr;
                        int mg = quant_rd9_mag(w[k], scs[b], lam, r0_b, r_nz_bias, &ee, &rr);
                        uint32_t sgn = (w[k] < 0.0f) ? 1u : 0u;
                        uint8_t sym = (mg == 0) ? 0u : (uint8_t)((uint32_t)mg | (sgn << 3));
                        sym_ptr[k] = sym;
                        w[k] = (mg == 0) ? 0.0f : ((sgn ? -1.0f : 1.0f) * g_dz9_mag[mg] * scs[b]);
                    } else {
                        sym_ptr[k] = 0u;
                        w[k] = 0.0f;
                    }
                }
            }
        }

        fwht256_cpu_inplace(w);
        for (int ry = 0; ry < 16; ++ry) {
            int gy_cur = y0 + ry;
            int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
            for (int rx = 0; rx < 16; ++rx) {
                int gx_cur = x0 + rx;
                float base = mid_val;
                if (is_pf) {
                    int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                    base = (float)c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
                c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = clamp_u16_rn(base + w[(ry << 4) | rx], max_val);
            }
        }
    }
}

HZV_CPU_EXPORT int hzv_cpu_modev20_encode_plane_u16(
    const uint16_t *cur, const uint16_t *prev_recon,
    const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    uint8_t *tiers_out, int8_t *mv_dx_out, int8_t *mv_dy_out,
    int16_t *dc_q_out, uint8_t *sb_mask_out, uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out, uint16_t *recon_out,
    int W, int H, float lam, int is_pframe, int has_prev_mv, int bit_depth, int n_threads
)
{
    if (!cur || !tiers_out || !mv_dx_out || !mv_dy_out || !dc_q_out || !sb_mask_out ||
        !scales_fp16_out || !ac_sym_out || !recon_out || W <= 0 || H <= 0 || (W & 15) || (H & 15))
        return -1;
    if (bit_depth < 8 || bit_depth > 12) return -1;
    if (is_pframe && (!prev_recon || !mv_dx_in || !mv_dy_in)) return -1;
    int nx = W >> 4, ny = H >> 4;
    EncU16Ctx ctx = {
        cur, prev_recon, mv_dx_in, mv_dy_in, prev_mv_dx, prev_mv_dy,
        tiers_out, mv_dx_out, mv_dy_out, dc_q_out, sb_mask_out,
        scales_fp16_out, ac_sym_out, recon_out, W, H, nx, lam, is_pframe, has_prev_mv, bit_depth
    };
    hzv_parallel_for(nx * ny, 32, n_threads, enc_u16_range, &ctx);
    return 0;
}

typedef struct {
    const uint8_t  *tiers;
    const int8_t   *mv_dx_in;
    const int8_t   *mv_dy_in;
    const int16_t  *dc_q_in;
    const uint8_t  *sb_mask_in;
    const uint16_t *scales_fp16_in;
    const uint8_t  *ac_sym_in;
    const uint16_t *prev_recon;
    uint16_t       *recon_out;
    int W, H, nx, is_pframe, bit_depth;
} DecU16Ctx;

static void dec_u16_range(int start, int end, void *p)
{
    DecU16Ctx *c = (DecU16Ctx *)p;
    int W = c->W, H = c->H, nx = c->nx, is_pf = c->is_pframe;
    int bd = c->bit_depth;
    int max_val = (1 << bd) - 1;
    uint16_t mid_i = (uint16_t)(1 << (bd - 1));
    float mid_val = (float)mid_i;

    for (int tid = start; tid < end; ++tid) {
        int ty = tid / nx;
        int tx = tid - ty * nx;
        int x0 = tx << 4;
        int y0 = ty << 4;

        int tier = (int)c->tiers[tid];
        if (tier == 0) {
            for (int ry = 0; ry < 16; ++ry) {
                size_t ro = (size_t)(y0 + ry) * (size_t)W + (size_t)x0;
                if (is_pf) {
                    memcpy(c->recon_out + ro, c->prev_recon + ro, 16u * sizeof(uint16_t));
                } else {
                    for (int rx = 0; rx < 16; ++rx) c->recon_out[ro + (size_t)rx] = mid_i;
                }
            }
            continue;
        }

        int dx = is_pf ? (int)c->mv_dx_in[tid] : 0;
        int dy = is_pf ? (int)c->mv_dy_in[tid] : 0;

        if (tier == 1) {
            for (int ry = 0; ry < 16; ++ry) {
                int gy_cur = y0 + ry;
                int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
                for (int rx = 0; rx < 16; ++rx) {
                    int gx_cur = x0 + rx;
                    if (is_pf) {
                        int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                        c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] =
                            c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                    } else {
                        c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = mid_i;
                    }
                }
            }
            continue;
        }

        float dc_rec = (float)c->dc_q_in[tid];
        float w[256];
        if (tier == 2) {
            w[0] = dc_rec;
            for (int k = 1; k < 256; ++k) w[k] = 0.0f;
        } else {
            uint32_t sb_mask = (uint32_t)c->sb_mask_in[tid];
            float scs[4];
            scs[0] = (sb_mask & 1u) ? fp16_to_f32(c->scales_fp16_in[(size_t)tid * 4u + 0u]) : 0.0f;
            scs[1] = (sb_mask & 2u) ? fp16_to_f32(c->scales_fp16_in[(size_t)tid * 4u + 1u]) : 0.0f;
            scs[2] = (sb_mask & 4u) ? fp16_to_f32(c->scales_fp16_in[(size_t)tid * 4u + 2u]) : 0.0f;
            scs[3] = (sb_mask & 8u) ? fp16_to_f32(c->scales_fp16_in[(size_t)tid * 4u + 3u]) : 0.0f;
            const uint8_t *sym_ptr = c->ac_sym_in + (size_t)tid * 256u;

            w[0] = dc_rec;
            for (int ry = 0; ry < 16; ++ry) {
                int su = seq_4b(ry);
                for (int rx = 0; rx < 16; ++rx) {
                    int k = (ry << 4) | rx;
                    if (k == 0) continue;
                    int sv = seq_4b(rx);
                    int b = band_from_seq(su, sv);
                    if ((sb_mask >> b) & 1u) {
                        uint8_t sym = sym_ptr[k];
                        int mg = (int)(sym & 7u);
                        if (mg == 0) {
                            w[k] = 0.0f;
                        } else {
                            int sgn = (int)((sym >> 3) & 1u);
                            w[k] = (sgn ? -1.0f : 1.0f) * g_dz9_mag[mg] * scs[b];
                        }
                    } else {
                        w[k] = 0.0f;
                    }
                }
            }
        }

        fwht256_cpu_inplace(w);
        for (int ry = 0; ry < 16; ++ry) {
            int gy_cur = y0 + ry;
            int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);
            for (int rx = 0; rx < 16; ++rx) {
                int gx_cur = x0 + rx;
                float base = mid_val;
                if (is_pf) {
                    int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
                    base = (float)c->prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
                c->recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = clamp_u16_rn(base + w[(ry << 4) | rx], max_val);
            }
        }
    }
}

HZV_CPU_EXPORT int hzv_cpu_modev20_decode_plane_u16(
    const uint8_t *tiers, const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int16_t *dc_q_in, const uint8_t *sb_mask_in,
    const uint16_t *scales_fp16_in, const uint8_t *ac_sym_in,
    const uint16_t *prev_recon, uint16_t *recon_out,
    int W, int H, int is_pframe, int bit_depth, int n_threads
)
{
    if (!tiers || !dc_q_in || !sb_mask_in || !recon_out || W <= 0 || H <= 0 || (W & 15) || (H & 15))
        return -1;
    if (bit_depth < 8 || bit_depth > 12) return -1;
    if (is_pframe && (!prev_recon || !mv_dx_in || !mv_dy_in)) return -1;
    int nx = W >> 4, ny = H >> 4;
    DecU16Ctx ctx = {
        tiers, mv_dx_in, mv_dy_in, dc_q_in, sb_mask_in,
        scales_fp16_in, ac_sym_in, prev_recon, recon_out, W, H, nx, is_pframe, bit_depth
    };
    hzv_parallel_for(nx * ny, 64, n_threads, dec_u16_range, &ctx);
    return 0;
}

/* ============================================================================
 * 6. Legacy Mode V11 (HZVG) Decode en CPU (retrocompatibilidad --device cpu)
 * ============================================================================ */

typedef struct {
    const uint8_t  *tiers;
    const uint8_t  *prev_recon;
    const int16_t  *dc_q_in;
    const uint16_t *low64_scale_fp16;
    const uint16_t *low64_q12_in;
    const uint32_t *e2b_tile_sel_in;
    const uint32_t *e2b_meta_y_in;
    const uint32_t *e2b_q24_in;
    uint8_t        *recon_out;
    int W, H, tile_w, tile_h, nx, is_pframe;
} DecV11Ctx;

static void dec_v11_range(int start, int end, void *p)
{
    DecV11Ctx *c = (DecV11Ctx *)p;
    int W = c->W, tw = c->tile_w, th = c->tile_h, nx = c->nx, is_pf = c->is_pframe;

    for (int tid = start; tid < end; ++tid) {
        int ty = tid / nx;
        int tx = tid - ty * nx;
        int x0 = tx * tw;
        int y0 = ty * th;
        int tier = (int)c->tiers[tid];

        if (tier == 0) {
            for (int k = 0; k < 256; ++k) {
                int ly = k / tw, lx = k - ly * tw;
                size_t p_idx = (size_t)(y0 + ly) * (size_t)W + (size_t)(x0 + lx);
                c->recon_out[p_idx] = is_pf ? c->prev_recon[p_idx] : 128u;
            }
            continue;
        }

        float dc_rec = (float)c->dc_q_in[tid] * 0.25f;
        float v[256];
        if (tier == 1) {
            v[0] = dc_rec;
            for (int k = 1; k < 256; ++k) v[k] = 0.0f;
        } else if (tier == 2) {
            float s_f = fp16_to_f32(c->low64_scale_fp16[tid]);
            for (int lane = 0; lane < 32; ++lane) {
                int lane_low = (tw == 16) ? ((lane & 2) == 0)
                             : ((tw == 8) ? ((lane & 1) == 0) : ((lane & 4) == 0));
                uint32_t q12 = 0u;
                if (lane_low) {
                    int idx16 = (tw == 16) ? (((lane >> 2) << 1) | (lane & 1))
                              : ((tw == 8) ? (lane >> 1) : (((lane >> 3) << 2) | (lane & 3)));
                    q12 = (uint32_t)c->low64_q12_in[(size_t)tid * 16u + (size_t)idx16];
                }
                for (int i = 0; i < 8; ++i) {
                    int k = (lane << 3) | i;
                    if (k == 0) {
                        v[k] = dc_rec;
                    } else if (lane_low && ((i & 1) == 0)) {
                        int q = (int)((q12 >> ((i >> 1) * 3)) & 7u);
                        v[k] = g_lloyd8_lut[q] * s_f;
                    } else {
                        v[k] = 0.0f;
                    }
                }
            }
        } else {
            uint32_t sel = c->e2b_tile_sel_in[tid];
            uint32_t my  = c->e2b_meta_y_in[tid];
            float s1 = fp16_to_f32((uint16_t)(my & 0xFFFFu));
            uint32_t lidx = (my >> 16) & 15u;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t my_tier = (sel >> ((lane >> 1) * 2)) & 3u;
                float sc = s1 * g_e2b_ladders[lidx][my_tier];
                uint32_t q24 = c->e2b_q24_in[(size_t)tid * 32u + (size_t)lane];
                for (int i = 0; i < 8; ++i) {
                    int k = (lane << 3) | i;
                    if (k == 0) {
                        v[k] = dc_rec;
                    } else {
                        int q = (int)((q24 >> (i * 3)) & 7u);
                        v[k] = g_lloyd8_lut[q] * sc;
                    }
                }
            }
        }

        fwht256_cpu_inplace(v);
        for (int k = 0; k < 256; ++k) {
            int ly = k / tw, lx = k - ly * tw;
            size_t p_idx = (size_t)(y0 + ly) * (size_t)W + (size_t)(x0 + lx);
            float base = is_pf ? (float)c->prev_recon[p_idx] : 128.0f;
            c->recon_out[p_idx] = clamp_u8_rn(base + v[k]);
        }
    }
}

HZV_CPU_EXPORT int hzv_cpu_modev11_decode_plane_u8(
    const uint8_t *tiers, const uint8_t *prev_recon,
    const int16_t *dc_q_in, const uint16_t *low64_scale_fp16, const uint16_t *low64_q12_in,
    const uint32_t *e2b_tile_sel_in, const uint32_t *e2b_meta_y_in, const uint32_t *e2b_q24_in,
    uint8_t *recon_out, int W, int H, int tile_w, int tile_h, int is_pframe, int n_threads
)
{
    if (!tiers || !dc_q_in || !recon_out || W <= 0 || H <= 0 || tile_w * tile_h != 256) return -1;
    if ((W % tile_w) != 0 || (H % tile_h) != 0) return -1;
    if (is_pframe && !prev_recon) return -1;
    int nx = W / tile_w, ny = H / tile_h;
    DecV11Ctx ctx = {
        tiers, prev_recon, dc_q_in, low64_scale_fp16, low64_q12_in,
        e2b_tile_sel_in, e2b_meta_y_in, e2b_q24_in, recon_out, W, H, tile_w, tile_h, nx, is_pframe
    };
    hzv_parallel_for(nx * ny, 64, n_threads, dec_v11_range, &ctx);
    return 0;
}

/* ============================================================================
 * 7. FiberReconstructor CPU C11 (exacta replica de los 4 kernels CUDA)
 * ============================================================================ */

typedef struct {
    const uint8_t *y_win;
    uint8_t       *y_deb;
    float         *y_acc;
    int B_total, H, W, deblock_strength;
    float sigma_noise, detail_boost, radius_max;
} ReconSpatialCtx;

static void recon_spatial_frame_range(int start, int end, void *p)
{
    ReconSpatialCtx *c = (ReconSpatialCtx *)p;
    int H = c->H, W = c->W;
    size_t hw = (size_t)H * (size_t)W;

    for (int b = start; b < end; ++b) {
        const uint8_t *src = c->y_win + (size_t)b * hw;
        uint8_t *deb = c->y_deb + (size_t)b * hw;
        float *acc = c->y_acc + (size_t)b * hw;
        memcpy(deb, src, hw);

        if (c->deblock_strength > 0) {
            /* Deblocking vertical x = 8, 16, ... */
            for (int y = 0; y < H; ++y) {
                size_t ro = (size_t)y * (size_t)W;
                for (int x = 8; x + 2 <= W; x += 8) {
                    int p1 = (int)src[ro + (size_t)(x - 2)];
                    int p0 = (int)src[ro + (size_t)(x - 1)];
                    int q0 = (int)src[ro + (size_t)x];
                    int q1 = (int)src[ro + (size_t)(x + 1)];
                    int d0 = q0 - p0;
                    int ad0 = d0 < 0 ? -d0 : d0;
                    int gp = p0 - p1; if (gp < 0) gp = -gp;
                    int gq = q1 - q0; if (gq < 0) gq = -gq;
                    int gmax = gp > gq ? gp : gq;
                    if (ad0 >= 2 && ad0 <= c->deblock_strength && gmax * 2 + 1 < ad0 && ad0 > gmax) {
                        int delta = clamp_i((d0 * 3 + 4) >> 3, -5, 5);
                        int delta2 = delta / 3;
                        deb[ro + (size_t)(x - 1)] = (uint8_t)clamp_i(p0 + delta, 0, 255);
                        deb[ro + (size_t)x]       = (uint8_t)clamp_i(q0 - delta, 0, 255);
                        deb[ro + (size_t)(x - 2)] = (uint8_t)clamp_i(p1 + delta2, 0, 255);
                        deb[ro + (size_t)(x + 1)] = (uint8_t)clamp_i(q1 - delta2, 0, 255);
                    }
                }
            }
            /* Deblocking horizontal y = 8, 16, ... */
            for (int y = 8; y + 2 <= H; y += 8) {
                for (int x = 0; x < W; ++x) {
                    int p1 = (int)deb[(size_t)(y - 2) * (size_t)W + (size_t)x];
                    int p0 = (int)deb[(size_t)(y - 1) * (size_t)W + (size_t)x];
                    int q0 = (int)deb[(size_t)y       * (size_t)W + (size_t)x];
                    int q1 = (int)deb[(size_t)(y + 1) * (size_t)W + (size_t)x];
                    int d0 = q0 - p0;
                    int ad0 = d0 < 0 ? -d0 : d0;
                    int gp = p0 - p1; if (gp < 0) gp = -gp;
                    int gq = q1 - q0; if (gq < 0) gq = -gq;
                    int gmax = gp > gq ? gp : gq;
                    if (ad0 >= 2 && ad0 <= c->deblock_strength && gmax * 2 + 1 < ad0 && ad0 > gmax) {
                        int delta = clamp_i((d0 * 3 + 4) >> 3, -5, 5);
                        int delta2 = delta / 3;
                        deb[(size_t)(y - 1) * (size_t)W + (size_t)x] = (uint8_t)clamp_i(p0 + delta, 0, 255);
                        deb[(size_t)y       * (size_t)W + (size_t)x] = (uint8_t)clamp_i(q0 - delta, 0, 255);
                        deb[(size_t)(y - 2) * (size_t)W + (size_t)x] = (uint8_t)clamp_i(p1 + delta2, 0, 255);
                        deb[(size_t)(y + 1) * (size_t)W + (size_t)x] = (uint8_t)clamp_i(q1 - delta2, 0, 255);
                    }
                }
            }
        }

        /* Doble pasada espectral 2D-FWHT_256 (shift=0, luego shift=8 promediando 0.5) */
        for (int pass = 0; pass < 2; ++pass) {
            int shift_px = (pass == 0) ? 0 : 8;
            int acc_half = (pass == 1);
            int nx = (W + shift_px + 15) >> 4;
            int ny = (H + shift_px + 15) >> 4;
            float v[256], orig[256];

            for (int ty = 0; ty < ny; ++ty) {
                int y0 = ty * 16 - shift_px;
                for (int tx = 0; tx < nx; ++tx) {
                    int x0 = tx * 16 - shift_px;
                    for (int ry = 0; ry < 16; ++ry) {
                        int gy = clamp_i(y0 + ry, 0, H - 1);
                        const uint8_t *row_p = deb + (size_t)gy * (size_t)W;
                        for (int rx = 0; rx < 16; ++rx) {
                            int gx = clamp_i(x0 + rx, 0, W - 1);
                            float px = (float)row_p[gx];
                            orig[(ry << 4) | rx] = px;
                            v[(ry << 4) | rx] = px;
                        }
                    }

                    fwht256_cpu_inplace(v);

                    for (int ry = 0; ry < 16; ++ry) {
                        int sy = seq_4b(ry);
                        for (int rx = 0; rx < 16; ++rx) {
                            if (ry == 0 && rx == 0) continue;
                            int sx = seq_4b(rx);
                            int ssum = sx + sy;
                            float cc = v[(ry << 4) | rx];
                            float c2 = cc * cc;
                            float sig = c->sigma_noise * (0.45f + 0.055f * (float)ssum);
                            float sig2 = sig * sig;
                            float wiener = c2 / (c2 + sig2 + 1e-6f);
                            float gain = 1.0f;
                            if (ssum >= 2 && ssum <= 10 && c2 > 4.0f * sig2) {
                                gain = 1.0f + c->detail_boost;
                            }
                            v[(ry << 4) | rx] = cc * wiener * gain;
                        }
                    }

                    fwht256_cpu_inplace(v);

                    for (int ry = 0; ry < 16; ++ry) {
                        int real_y = y0 + ry;
                        if (real_y < 0 || real_y >= H) continue;
                        for (int rx = 0; rx < 16; ++rx) {
                            int real_x = x0 + rx;
                            if (real_x < 0 || real_x >= W) continue;
                            int idx256 = (ry << 4) | rx;
                            float p_in = orig[idx256];
                            float diff = v[idx256] - p_in;
                            if (diff > c->radius_max) diff = c->radius_max;
                            if (diff < -c->radius_max) diff = -c->radius_max;
                            float rec = p_in + diff;
                            if (rec < 0.0f) rec = 0.0f;
                            if (rec > 255.0f) rec = 255.0f;
                            size_t oidx = (size_t)real_y * (size_t)W + (size_t)real_x;
                            if (acc_half) acc[oidx] = 0.5f * (acc[oidx] + rec);
                            else          acc[oidx] = rec;
                        }
                    }
                }
            }
        }
    }
}

typedef struct {
    const float   *y_acc;
    const uint8_t *u_core;
    const uint8_t *v_core;
    uint8_t       *y_out;
    uint8_t       *u_out;
    uint8_t       *v_out;
    int B_total, t_offset, B_out, H, W, Hc, Wc;
    float motion_thresh, max_neighbor_w;
    float chroma_sigma_y, chroma_sigma_c, chroma_radius;
} ReconFinalCtx;

static inline float read_y_guide_avg(const uint8_t *yp, int W, int H, int Wc, int Hc, int gx, int gy)
{
    int sub_x = (W > Wc) ? 2 : 1;
    int sub_y = (H > Hc) ? 2 : 1;
    if (sub_x == 2 && sub_y == 2) {
        int x2 = clamp_i(gx * 2, 0, W - 2);
        int y2 = clamp_i(gy * 2, 0, H - 2);
        float s = (float)yp[(size_t)y2 * (size_t)W + (size_t)x2]
                + (float)yp[(size_t)y2 * (size_t)W + (size_t)(x2 + 1)]
                + (float)yp[(size_t)(y2 + 1) * (size_t)W + (size_t)x2]
                + (float)yp[(size_t)(y2 + 1) * (size_t)W + (size_t)(x2 + 1)];
        return 0.25f * s;
    }
    if (sub_x == 2) {
        int x2 = clamp_i(gx * 2, 0, W - 2);
        int y2 = clamp_i(gy, 0, H - 1);
        return 0.5f * ((float)yp[(size_t)y2 * (size_t)W + (size_t)x2]
                     + (float)yp[(size_t)y2 * (size_t)W + (size_t)(x2 + 1)]);
    }
    int x2 = clamp_i(gx, 0, W - 1);
    int y2 = clamp_i(gy, 0, H - 1);
    return (float)yp[(size_t)y2 * (size_t)W + (size_t)x2];
}

static void recon_final_frame_range(int start, int end, void *p)
{
    ReconFinalCtx *c = (ReconFinalCtx *)p;
    int H = c->H, W = c->W, Hc = c->Hc, Wc = c->Wc;
    size_t hw = (size_t)H * (size_t)W;
    size_t hwc = (size_t)Hc * (size_t)Wc;
    float inv_thr = 1.0f / c->motion_thresh;
    float inv_sy2 = -0.5f / (c->chroma_sigma_y * c->chroma_sigma_y);
    float inv_sc2 = -0.5f / (c->chroma_sigma_c * c->chroma_sigma_c);

    for (int bo = start; bo < end; ++bo) {
        int t = c->t_offset + bo;
        const float *cur_f  = c->y_acc + (size_t)t * hw;
        const float *prev_f = (t > 0) ? (c->y_acc + (size_t)(t - 1) * hw) : NULL;
        const float *next_f = (t + 1 < c->B_total) ? (c->y_acc + (size_t)(t + 1) * hw) : NULL;
        uint8_t *yo = c->y_out + (size_t)bo * hw;

        for (size_t pix = 0u; pix < hw; ++pix) {
            float cv = cur_f[pix];
            float acc = cv;
            float wsum = 1.0f;
            if (prev_f && c->max_neighbor_w > 0.0f) {
                float pv = prev_f[pix];
                float ad = fabsf(cv - pv) * inv_thr;
                if (ad < 1.0f) {
                    float u = 1.0f - ad * ad;
                    float wp = c->max_neighbor_w * u * u;
                    acc = fmaf(wp, pv, acc);
                    wsum += wp;
                }
            }
            if (next_f && c->max_neighbor_w > 0.0f) {
                float nv = next_f[pix];
                float ad = fabsf(cv - nv) * inv_thr;
                if (ad < 1.0f) {
                    float u = 1.0f - ad * ad;
                    float wn = c->max_neighbor_w * u * u;
                    acc = fmaf(wn, nv, acc);
                    wsum += wn;
                }
            }
            yo[pix] = clamp_u8_rn(acc / wsum);
        }

        /* Refinamiento guiado de U y V */
        for (int ch = 0; ch < 2; ++ch) {
            const uint8_t *cp = (ch == 0 ? c->u_core : c->v_core) + (size_t)bo * hwc;
            uint8_t *cd = (ch == 0 ? c->u_out : c->v_out) + (size_t)bo * hwc;
            for (int cy = 0; cy < Hc; ++cy) {
                for (int cx = 0; cx < Wc; ++cx) {
                    float y_center = read_y_guide_avg(yo, W, H, Wc, Hc, cx, cy);
                    float c_center = (float)cp[(size_t)cy * (size_t)Wc + (size_t)cx];
                    float num = c_center;
                    float den = 1.0f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        int ny = clamp_i(cy + dy, 0, Hc - 1);
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            int nx = clamp_i(cx + dx, 0, Wc - 1);
                            float yn = read_y_guide_avg(yo, W, H, Wc, Hc, nx, ny);
                            float cn = (float)cp[(size_t)ny * (size_t)Wc + (size_t)nx];
                            float dyv = yn - y_center;
                            float dcv = cn - c_center;
                            float wt = expf(dyv * dyv * inv_sy2 + dcv * dcv * inv_sc2)
                                     * ((dx != 0 && dy != 0) ? 0.5f : 0.75f);
                            num = fmaf(wt, cn, num);
                            den += wt;
                        }
                    }
                    float rec = num / den;
                    float delta = rec - c_center;
                    if (delta > c->chroma_radius) delta = c->chroma_radius;
                    if (delta < -c->chroma_radius) delta = -c->chroma_radius;
                    cd[(size_t)cy * (size_t)Wc + (size_t)cx] = clamp_u8_rn(c_center + delta);
                }
            }
        }
    }
}

HZV_CPU_EXPORT int hzv_cpu_reconstruct_batch(
    const uint8_t *y_win, const uint8_t *u_core, const uint8_t *v_core,
    uint8_t *y_out, uint8_t *u_out, uint8_t *v_out,
    int B_total, int t_offset, int B_out,
    int H, int W, int Hc, int Wc,
    int deblock_strength, float sigma_noise, float detail_boost, float radius_max,
    float motion_thresh, float max_neighbor_w,
    float chroma_sigma_y, float chroma_sigma_c, float chroma_radius,
    int n_threads
)
{
    if (!y_win || !u_core || !v_core || !y_out || !u_out || !v_out) return -1;
    if (B_total <= 0 || B_out <= 0 || t_offset < 0 || t_offset + B_out > B_total) return -1;
    if (H <= 0 || W <= 0 || Hc <= 0 || Wc <= 0) return -1;

    size_t y_tot = (size_t)B_total * (size_t)H * (size_t)W;
    uint8_t *y_deb = (uint8_t *)malloc(y_tot);
    float   *y_acc = (float *)malloc(y_tot * sizeof(float));
    if (!y_deb || !y_acc) {
        free(y_deb);
        free(y_acc);
        return -1;
    }

    ReconSpatialCtx sctx = { y_win, y_deb, y_acc, B_total, H, W, deblock_strength, sigma_noise, detail_boost, radius_max };
    hzv_parallel_for(B_total, 1, n_threads, recon_spatial_frame_range, &sctx);

    ReconFinalCtx fctx = {
        y_acc, u_core, v_core, y_out, u_out, v_out,
        B_total, t_offset, B_out, H, W, Hc, Wc,
        motion_thresh, max_neighbor_w, chroma_sigma_y, chroma_sigma_c, chroma_radius
    };
    hzv_parallel_for(B_out, 1, n_threads, recon_final_frame_range, &fctx);

    free(y_deb);
    free(y_acc);
    return 0;
}
