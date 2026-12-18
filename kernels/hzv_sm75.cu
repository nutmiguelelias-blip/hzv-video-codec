/*
 * hzv_sm75.cu - Kernels CUDA nativos sm_75 (NVIDIA Turing GTX 1650, TU117) para HZV:
 *   1. Pipeline de reconstruccion acotada por fibra (Video anti-Instagram):
 *      - Deblocking 8x8 H/V acotado por fibra (CertifiedChange, abstencion en bordes reales)
 *      - Filtrado espectral 2D-FWHT_256 (H_16 x H_16 == H_256) en registros + __shfl_xor_sync
 *        con doble traslacion (0,0) y (8,8), contraccion ANTIVIDA-safe y radio +-5
 *      - Fusion temporal [t-1, t, t+1] guiada por movimiento (0 ghosting en cortes)
 *      - Refinamiento de croma U,V (4:2:0) guiado por gradientes de Luma Y
 *   2. Nucleo de compresion/descompresion en GPU para Modo V (VIDA-Turing E2b + AskLargest):
 *      - Transformada 2D-FWHT_256 sobre residuos temporales (I/P-frame, bucle cerrado)
 *      - Cuantizacion/reconstruccion bit-exacta en VRAM de:
 *          Tier 0: SKIP
 *          Tier 1: DC_ONLY
 *          Tier 2: VIDA_LOW64 (64 modos 2D de menor secuenciamiento a 3 bits LloydMax_Gauss)
 *          Tier 3: VIDA_E2B_256 (cabecera uint2 8B + 4 escalas geometricas/Bose + 3 bits LloydMax)
 */

#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <stdint.h>
#else
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
#endif
#include <cuda_fp16.h>

/* Tablas exactas VIDA-Turing v3 (LloydMax_Gauss 8 niveles + 16 escaleras FP16) */
__constant__ float c_lloyd8_lut[8] = {
    -7.0f, -4.37109375f, -2.458984375f, -0.79736328125f,
    0.79736328125f, 2.458984375f, 4.37109375f, 7.0f
};

__constant__ float c_lloyd8_mids[7] = {
    -5.685546875f, -3.4150390625f, -1.628173828125f, 0.0f,
    1.628173828125f, 3.4150390625f, 5.685546875f
};

__constant__ float c_e2b_ladders[16][4] = {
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

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ uint8_t clamp_u8(float x) {
    int v = __float2int_rn(x);
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_f32(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        if (other > val) val = other;
    }
    return val;
}

__device__ __forceinline__ int quantize_lloyd8(float val, float inv_s) {
    float z = val * inv_s;
    int q = 0;
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        q += (z >= c_lloyd8_mids[i]) ? 1 : 0;
    }
    return q;
}

/* Mapeo de orden natural Hadamard -> secuenciamiento exacto (numero de cambios de signo) */
__device__ __forceinline__ int seq_4b(int u) {
    int r = ((u & 1) << 3) | ((u & 2) << 1) | ((u & 4) >> 1) | ((u & 8) >> 3);
    return r ^ (r >> 1);
}

__device__ __forceinline__ int seq_3b(int u) {
    int r = ((u & 1) << 2) | (u & 2) | ((u & 4) >> 2);
    return r ^ (r >> 1);
}

__device__ __forceinline__ int seq_5b(int u) {
    int r = ((u & 1) << 4) | ((u & 2) << 2) | (u & 4) | ((u & 8) >> 2) | ((u & 16) >> 4);
    return r ^ (r >> 1);
}

/*
 * FWHT_256 ortonormal exacta (1/16) en registros + __shfl_xor_sync (0 smem, 0 spills).
 * Calcula tanto WHT 1D de 256 como WHT 2D separable 16x16 u 8x32 exactamente.
 */
__device__ __forceinline__ void fwht256_warp_inplace(float v[8], int lane) {
    float a, b;
    // Etapa 0 (stride 1)
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
    a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;
    // Etapa 1 (stride 2)
    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
    a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
    a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;
    // Etapa 2 (stride 4)
    a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
    a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
    a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
    a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;

    // Etapas 3..7 (strides 8, 16, 32, 64, 128)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        int is_hi = (lane & mask);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = is_hi ? (other - v[i]) : (v[i] + other);
        }
    }

    const float inv16 = 0.0625f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= inv16;
    }
}

/* ============================================================================
 * 1. RECONSTRUCTOR ACOTADO POR FIBRA (VIDEO ANTI-INSTAGRAM)
 * ============================================================================ */

/*
 * Deblocking vertical en bordes x = 8, 16, 24, ... para un lote de B cuadros [B, H, W].
 * Grid:  ((W/8 + 15) / 16, (H + 15) / 16, B)
 * Block: (16, 16, 1)
 */
extern "C" __global__ void hzv_deblock8x8_vert_sm75(
    const uint8_t* __restrict__ src,
    uint8_t*       __restrict__ dst,
    int B, int H, int W,
    int strength
) {
    int bx_edge = blockIdx.x * blockDim.x + threadIdx.x;
    int y       = blockIdx.y * blockDim.y + threadIdx.y;
    int b       = blockIdx.z;
    if (b >= B || y >= H) return;

    // Primero copiar si es borde izquierdo o usar kernel dedicado; aqui procesamos bordes 8*k
    int x = (bx_edge + 1) * 8;
    if (x < 2 || x + 2 > W) return;

    size_t row_off = ((size_t)b * H + y) * W;
    int p1 = (int)__ldg(src + row_off + x - 2);
    int p0 = (int)__ldg(src + row_off + x - 1);
    int q0 = (int)__ldg(src + row_off + x);
    int q1 = (int)__ldg(src + row_off + x + 1);

    int d0 = q0 - p0;
    int ad0 = d0 < 0 ? -d0 : d0;
    int gp = p0 - p1; if (gp < 0) gp = -gp;
    int gq = q1 - q0; if (gq < 0) gq = -gq;
    int gmax = gp > gq ? gp : gq;

    if (ad0 >= 2 && ad0 <= strength && gmax * 2 + 1 < ad0 && ad0 > gmax) {
        int delta = clamp_i((d0 * 3 + 4) >> 3, -5, 5);
        int delta2 = delta / 3;
        dst[row_off + x - 1] = (uint8_t)clamp_i(p0 + delta, 0, 255);
        dst[row_off + x]     = (uint8_t)clamp_i(q0 - delta, 0, 255);
        dst[row_off + x - 2] = (uint8_t)clamp_i(p1 + delta2, 0, 255);
        dst[row_off + x + 1] = (uint8_t)clamp_i(q1 - delta2, 0, 255);
    }
}

/*
 * Deblocking horizontal en bordes y = 8, 16, 24, ... in-place / src->dst sobre [B, H, W].
 * Grid:  ((W + 31) / 32, (H/8 + 7) / 8, B)
 * Block: (32, 8, 1)
 */
extern "C" __global__ void hzv_deblock8x8_horiz_sm75(
    uint8_t* img,
    int B, int H, int W,
    int strength
) {
    int x       = blockIdx.x * blockDim.x + threadIdx.x;
    int by_edge = blockIdx.y * blockDim.y + threadIdx.y;
    int b       = blockIdx.z;
    if (b >= B || x >= W) return;

    int y = (by_edge + 1) * 8;
    if (y < 2 || y + 2 > H) return;

    size_t plane_off = (size_t)b * H * W + x;
    int p1 = (int)img[plane_off + (size_t)(y - 2) * W];
    int p0 = (int)img[plane_off + (size_t)(y - 1) * W];
    int q0 = (int)img[plane_off + (size_t)(y)     * W];
    int q1 = (int)img[plane_off + (size_t)(y + 1) * W];

    int d0 = q0 - p0;
    int ad0 = d0 < 0 ? -d0 : d0;
    int gp = p0 - p1; if (gp < 0) gp = -gp;
    int gq = q1 - q0; if (gq < 0) gq = -gq;
    int gmax = gp > gq ? gp : gq;

    if (ad0 >= 2 && ad0 <= strength && gmax * 2 + 1 < ad0 && ad0 > gmax) {
        int delta = clamp_i((d0 * 3 + 4) >> 3, -5, 5);
        int delta2 = delta / 3;
        img[plane_off + (size_t)(y - 1) * W] = (uint8_t)clamp_i(p0 + delta, 0, 255);
        img[plane_off + (size_t)(y)     * W] = (uint8_t)clamp_i(q0 - delta, 0, 255);
        img[plane_off + (size_t)(y - 2) * W] = (uint8_t)clamp_i(p1 + delta2, 0, 255);
        img[plane_off + (size_t)(y + 1) * W] = (uint8_t)clamp_i(q1 - delta2, 0, 255);
    }
}

/*
 * Filtrado espectral 2D-FWHT_256 (H_16 x H_16) trasladable con radio acotado +-radius_max:
 *   - shift = 0: rejilla exacta [0..W) x [0..H) (escribe out = w0 * rec)
 *   - shift = 8: rejilla desplazada (-8,-8) (promedia acumulando out = 0.5f * (prev_out + rec),
 *     y promedia bordes exteriores con el original para eliminar cualquier costura de bloque!)
 * Grid:  ((n_bx * n_by + 3) / 4, B, 1)  [4 warps por bloque -> 4 tiles 16x16]
 * Block: (128, 1, 1)
 */
extern "C" __global__ void hzv_fwht256_restore_luma_pass_sm75(
    const uint8_t* __restrict__ src,
    float*                      accum_f32,
    int B, int H, int W,
    int shift_px,
    float sigma_noise,
    float detail_boost,
    float radius_max,
    int accumulate_half
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;
    int b       = blockIdx.y;

    int nx = (W + shift_px + 15) >> 4;
    int ny = (H + shift_px + 15) >> 4;
    int n_tiles = nx * ny;
    if (b >= B || tid_blk >= n_tiles) return;

    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx * 16 - shift_px;
    int y0 = ty * 16 - shift_px;

    int ry  = lane >> 1;          // 0..15 fila dentro del bloque 16x16
    int rx0 = (lane & 1) << 3;    // 0 u 8
    int gy  = clamp_i(y0 + ry, 0, H - 1);

    const uint8_t* plane = src + (size_t)b * H * W;
    float v[8];
    float orig[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gx = clamp_i(x0 + rx0 + i, 0, W - 1);
        float px = (float)__ldg(plane + (size_t)gy * W + gx);
        orig[i] = px;
        v[i] = px;
    }

    fwht256_warp_inplace(v, lane);

    int sy = seq_4b(ry);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int kx = rx0 + i;
        if (!(ry == 0 && kx == 0)) {
            int sx = seq_4b(kx);
            int ssum = sx + sy;
            float c = v[i];
            float c2 = c * c;
            // Ruido mosquito concentrado en frecuencias altas; detalles estructurales en medias
            float sig = sigma_noise * (0.45f + 0.055f * (float)ssum);
            float sig2 = sig * sig;
            float wiener = c2 / (c2 + sig2 + 1e-6f);
            float gain = 1.0f;
            if (ssum >= 2 && ssum <= 10 && c2 > 4.0f * sig2) {
                gain = 1.0f + detail_boost;
            }
            v[i] = c * wiener * gain;
        }
    }

    fwht256_warp_inplace(v, lane);

    int real_y = y0 + ry;
    if (real_y >= 0 && real_y < H) {
        float* out_plane = accum_f32 + (size_t)b * H * W;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int real_x = x0 + rx0 + i;
            if (real_x >= 0 && real_x < W) {
                float p_in = orig[i];
                float diff = v[i] - p_in;
                if (diff > radius_max) diff = radius_max;
                if (diff < -radius_max) diff = -radius_max;
                float rec = p_in + diff;
                if (rec < 0.0f) rec = 0.0f;
                if (rec > 255.0f) rec = 255.0f;
                size_t idx = (size_t)real_y * W + real_x;
                if (accumulate_half) {
                    out_plane[idx] = 0.5f * (out_plane[idx] + rec);
                } else {
                    out_plane[idx] = rec;
                }
            }
        }
    }
}

/*
 * Fusion temporal guiada por movimiento [t-1, t, t+1]:
 *   spatial_all: float [B_total, H, W]
 *   out_u8:      uint8 [B_out, H, W] empezando en offset_t dentro de spatial_all
 * Grid:  ((W + 31) / 32, (H + 7) / 8, B_out)
 * Block: (32, 8, 1)
 */
extern "C" __global__ void hzv_temporal_blend_luma_sm75(
    const float* __restrict__ spatial_all,
    uint8_t*                  out_u8,
    int B_total,
    int t_offset,
    int B_out,
    int H, int W,
    float motion_thresh,
    float max_neighbor_w
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int bo = blockIdx.z;
    if (bo >= B_out || x >= W || y >= H) return;

    int t = t_offset + bo;
    size_t hw = (size_t)H * W;
    size_t pix = (size_t)y * W + x;
    float c = __ldg(spatial_all + (size_t)t * hw + pix);

    float acc = c;
    float wsum = 1.0f;
    float inv_thr = 1.0f / motion_thresh;

    if (t > 0 && max_neighbor_w > 0.0f) {
        float p = __ldg(spatial_all + (size_t)(t - 1) * hw + pix);
        float ad = fabsf(c - p) * inv_thr;
        if (ad < 1.0f) {
            float u = 1.0f - ad * ad;
            float wp = max_neighbor_w * u * u;
            acc = fmaf(wp, p, acc);
            wsum += wp;
        }
    }
    if (t + 1 < B_total && max_neighbor_w > 0.0f) {
        float n = __ldg(spatial_all + (size_t)(t + 1) * hw + pix);
        float ad = fabsf(c - n) * inv_thr;
        if (ad < 1.0f) {
            float u = 1.0f - ad * ad;
            float wn = max_neighbor_w * u * u;
            acc = fmaf(wn, n, acc);
            wsum += wn;
        }
    }

    out_u8[(size_t)bo * hw + pix] = clamp_u8(acc / wsum);
}

/*
 * Refinamiento de croma 4:2:0 (U o V [B, Hc, Wc]) guiado por luma reconstituida Y [B, 2*Hc, 2*Wc].
 * Radio acotado +-4 niveles de croma (cero sangrado entre bordes de luma).
 * Grid:  ((Wc + 31) / 32, (Hc + 7) / 8, B)
 * Block: (32, 8, 1)
 */
extern "C" __global__ void hzv_chroma_guided_420_sm75(
    const uint8_t* __restrict__ c_src,
    const uint8_t* __restrict__ y_guide,
    uint8_t*       __restrict__ c_dst,
    int B, int Hc, int Wc,
    float sigma_y,
    float sigma_c,
    float radius_max
) {
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (b >= B || cx >= Wc || cy >= Hc) return;

    int W = Wc * 2;
    int H = Hc * 2;
    const uint8_t* cp = c_src   + (size_t)b * Hc * Wc;
    const uint8_t* yp = y_guide + (size_t)b * H * W;

    auto read_y_avg = [&](int gx, int gy) -> float {
        int x2 = clamp_i(gx * 2, 0, W - 2);
        int y2 = clamp_i(gy * 2, 0, H - 2);
        float s = (float)__ldg(yp + (size_t)y2 * W + x2)
                + (float)__ldg(yp + (size_t)y2 * W + x2 + 1)
                + (float)__ldg(yp + (size_t)(y2 + 1) * W + x2)
                + (float)__ldg(yp + (size_t)(y2 + 1) * W + x2 + 1);
        return 0.25f * s;
    };

    float y_center = read_y_avg(cx, cy);
    float c_center = (float)__ldg(cp + (size_t)cy * Wc + cx);
    float inv_sy2 = -0.5f / (sigma_y * sigma_y);
    float inv_sc2 = -0.5f / (sigma_c * sigma_c);

    float num = c_center;
    float den = 1.0f;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = clamp_i(cy + dy, 0, Hc - 1);
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = clamp_i(cx + dx, 0, Wc - 1);
            float yn = read_y_avg(nx, ny);
            float cn = (float)__ldg(cp + (size_t)ny * Wc + nx);
            float dyv = yn - y_center;
            float dcv = cn - c_center;
            float w = expf(dyv * dyv * inv_sy2 + dcv * dcv * inv_sc2) * ((dx != 0 && dy != 0) ? 0.5f : 0.75f);
            num = fmaf(w, cn, num);
            den += w;
        }
    }

    float rec = num / den;
    float delta = rec - c_center;
    if (delta > radius_max) delta = radius_max;
    if (delta < -radius_max) delta = -radius_max;
    c_dst[(size_t)b * Hc * Wc + (size_t)cy * Wc + cx] = clamp_u8(c_center + delta);
}

/* ============================================================================
 * 2. KERNELS MODO V (FWHT_256 + VIDA Forge AskLargest + E2b uint2, Bucle Cerrado)
 * ============================================================================ */

/*
 * Fase 1 del Modo V: dado un plano cur [H, W] y referencia prev [H, W] (si is_pframe),
 * agrupa en tiles de (tile_h x tile_w == 256), ejecuta FWHT_256 en warp y emite:
 *   - wht_out[n_tiles * 256] float
 *   - dc_q[n_tiles] int16_t  (dc_q = rintf(dc_wht * 4.0f), paso 0.25 exacto)
 *   - ac_energy[n_tiles] float (riesgo cuadratico R_b para AskLargest!)
 * Grid:  ((n_tiles + 3) / 4, 1, 1)
 * Block: (128, 1, 1)
 */
extern "C" __global__ void hzv_modev_analyze_plane_sm75(
    const uint8_t* __restrict__ cur,
    const uint8_t* __restrict__ prev_recon,
    float*                      wht_out,
    int16_t*                    dc_q_out,
    float*                      ac_energy_out,
    int W, int H,
    int tile_w, int tile_h,
    int is_pframe
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;

    int nx = W / tile_w;
    int ny = H / tile_h;
    int n_tiles = nx * ny;
    if (tid_blk >= n_tiles) return;

    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx * tile_w;
    int y0 = ty * tile_h;

    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int k  = (lane << 3) | i;
        int ly = k / tile_w;
        int lx = k - ly * tile_w;
        size_t p_idx = (size_t)(y0 + ly) * W + (x0 + lx);
        float c_val = (float)__ldg(cur + p_idx);
        float r_val = is_pframe ? (float)__ldg(prev_recon + p_idx) : 128.0f;
        v[i] = c_val - r_val;
    }

    fwht256_warp_inplace(v, lane);

    float* out_ptr = wht_out + (size_t)tid_blk * 256;
    float ac_e = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int k = (lane << 3) | i;
        out_ptr[k] = v[i];
        if (k != 0) {
            ac_e = fmaf(v[i], v[i], ac_e);
        }
    }

    ac_e = warp_reduce_sum_f32(ac_e);
    if (lane == 0) {
        int qdc = __float2int_rn(v[0] * 4.0f);
        dc_q_out[tid_blk] = (int16_t)clamp_i(qdc, -32767, 32767);
        ac_energy_out[tid_blk] = ac_e;
    }
}

/*
 * Fase 2 (Encoder + Decoder) del Modo V: Quantize + Reconstruct en una pasada determinista,
 * o Decode puro desde flujos empaquetados (cuando is_encode == 0).
 *
 * Tiers por tile (2 bits):
 *   0 = SKIP       (prev_recon intacto si P-frame, o 128 si I-frame)
 *   1 = DC_ONLY    (dc_q * 0.25f)
 *   2 = VIDA_LOW64 (64 modos AC de menor secuenciamiento 2D a 3 bits LloydMax_Gauss + 1 escala FP16)
 *   3 = VIDA_E2B   (256 modos en formato uint2 header + 16 escaleras x 16 subtiles + 3 bits LloydMax)
 *
 * Layout E2b por tile (compatible con carga rapida LDG.64):
 *   - e2b_hdr[tid_blk]       uint2: .x = tile_sel (16 x 2b), .y = (uint32)half_bits(s1) | (ladder_idx << 16)
 *   - e2b_w[tid_blk * 24]    uint32_t x 24 (1 uint32 por lane 0..23? No: 3 uint32 por chunk de 32 = 8 chunks * 3 = 24 uint32 -> 96 B)
 *     Nota: para cero conflicto dentro del warp en E2b del codec de video, almacenamos 1 palabra de 24 bits por lane
 *     en `e2b_codes32[tid_blk * 32 + lane]` si es 32*3=96 B compactados luego en C11, O simplemente guardamos los
 *     codigos 3-bit en `e2b_q24[tid_blk * 32 + lane]` (uint32 con bits 0..23 = 8 codigos de 3 bits; C11 los empaqueta a exactamente 96 bytes)!
 *     Separar el packing exacto 24b->96B y 12b->24B en C11 evita contencion atomica en GPU y mantiene registros <= 40 y 0 spills!
 */
extern "C" __global__ void hzv_modev_quant_recon_plane_sm75(
    const float*    __restrict__ wht_in,
    const uint8_t*  __restrict__ tiers,
    const uint8_t*  __restrict__ prev_recon,
    const int16_t*  __restrict__ dc_q_in,
    uint16_t*                    low64_scale_fp16,
    uint16_t*                    low64_q12_out,
    uint32_t*                    e2b_tile_sel_out,
    uint32_t*                    e2b_meta_y_out,
    uint32_t*                    e2b_q24_out,
    uint8_t*                     recon_out,
    int W, int H,
    int tile_w, int tile_h,
    int is_pframe
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;

    int nx = W / tile_w;
    int ny = H / tile_h;
    int n_tiles = nx * ny;
    if (tid_blk >= n_tiles) return;

    int tier = (int)__ldg(tiers + tid_blk);
    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx * tile_w;
    int y0 = ty * tile_h;

    if (tier == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k  = (lane << 3) | i;
            int ly = k / tile_w;
            int lx = k - ly * tile_w;
            size_t p_idx = (size_t)(y0 + ly) * W + (x0 + lx);
            recon_out[p_idx] = is_pframe ? __ldg(prev_recon + p_idx) : (uint8_t)128;
        }
        return;
    }

    float dc_rec = (float)__ldg(dc_q_in + tid_blk) * 0.25f;
    float v[8];
    const float* wptr = wht_in + (size_t)tid_blk * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int k = (lane << 3) | i;
        v[i] = (k == 0) ? dc_rec : __ldg(wptr + k);
    }

    if (tier == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            v[i] = (k == 0) ? dc_rec : 0.0f;
        }
    } else if (tier == 2) {
        // VIDA_LOW64: 64 modos con menor secuenciamiento (fila even / col even)
        // Para 16x16: lane&2 == 0; para 8x32: lane&1 == 0; para 32x8: lane&4 == 0; y i in {0,2,4,6}
        int lane_low = (tile_w == 16) ? ((lane & 2) == 0)
                     : ((tile_w == 8) ? ((lane & 1) == 0) : ((lane & 4) == 0));
        float max_ac = 0.0f;
        if (lane_low) {
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                int k = (lane << 3) | i;
                if (k != 0) {
                    float a = fabsf(v[i]);
                    if (a > max_ac) max_ac = a;
                }
            }
        }
        max_ac = warp_reduce_max_f32(max_ac);
        float s_f = __half2float(__float2half(fmaxf(max_ac / 7.0f, 1e-5f)));
        float inv_s = 1.0f / s_f;

        if (lane == 0) {
            low64_scale_fp16[tid_blk] = __half_as_ushort(__float2half(s_f));
        }

        uint32_t q12 = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            if (k == 0) {
                v[i] = dc_rec;
            } else if (lane_low && ((i & 1) == 0)) {
                int q = quantize_lloyd8(v[i], inv_s);
                q12 |= ((uint32_t)q << ((i >> 1) * 3));
                v[i] = c_lloyd8_lut[q] * s_f;
            } else {
                v[i] = 0.0f;
            }
        }
        if (lane_low) {
            int idx16 = (tile_w == 16) ? (((lane >> 2) << 1) | (lane & 1))
                      : ((tile_w == 8) ? (lane >> 1) : (((lane >> 3) << 2) | (lane & 3)));
            low64_q12_out[(size_t)tid_blk * 16 + idx16] = (uint16_t)q12;
        }
    } else {
        // Tier 3: VIDA_E2B_256 completo con cabecera uint2 (s1_fp16, ladder_idx, tile_sel 16x2b)
        float max_ac = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            if (k != 0) {
                float a = fabsf(v[i]);
                if (a > max_ac) max_ac = a;
            }
        }
        max_ac = warp_reduce_max_f32(max_ac);
        // Buscamos mejor (s1 en {1.0, 0.88} * max/7, ladder_idx en 0..15) en registros sin smem!
        float best_sse = 1e30f;
        uint32_t best_lidx = 0;
        uint32_t best_sel = 0;
        float best_s1 = __half2float(__float2half(fmaxf(max_ac / 7.0f, 1e-5f)));

        #pragma unroll 1
        for (int ai = 0; ai < 2; ++ai) {
            float alpha = (ai == 0) ? 1.0f : 0.88f;
            float s1 = __half2float(__float2half(fmaxf((max_ac * alpha) / 7.0f, 1e-5f)));
            for (int li = 0; li < 16; ++li) {
                // SSE de las 2 lanes del subtile (lane ^ 1 es el par!)
                float min_t_sse = 1e30f;
                int best_tr = 0;
                for (int tr = 0; tr < 4; ++tr) {
                    float sc = s1 * c_e2b_ladders[li][tr];
                    float inv_sc = 1.0f / sc;
                    float e_lane = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int k = (lane << 3) | i;
                        if (k != 0) {
                            int q = quantize_lloyd8(v[i], inv_sc);
                            float d = v[i] - c_lloyd8_lut[q] * sc;
                            e_lane = fmaf(d, d, e_lane);
                        }
                    }
                    float e_pair = e_lane + __shfl_xor_sync(0xFFFFFFFFu, e_lane, 1);
                    if (e_pair < min_t_sse) {
                        min_t_sse = e_pair;
                        best_tr = tr;
                    }
                }
                // Reducir error total del grupo (16 subtiles: lanes pares 0,2,4..30)
                float e_contrib = ((lane & 1) == 0) ? min_t_sse : 0.0f;
                float tot_sse = warp_reduce_sum_f32(e_contrib);
                if (tot_sse < best_sse) {
                    best_sse = tot_sse;
                    best_lidx = (uint32_t)li;
                    best_s1 = s1;
                    // Recolectar los 16 tiers (2 bits cada uno) via ballot o mascara bit a bit
                    uint32_t b0 = __ballot_sync(0xFFFFFFFFu, ((lane & 1) == 0) && (best_tr & 1));
                    uint32_t b1 = __ballot_sync(0xFFFFFFFFu, ((lane & 1) == 0) && (best_tr & 2));
                    uint32_t sel_mask = 0;
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        uint32_t bt = ((b0 >> (2 * t)) & 1u) | (((b1 >> (2 * t)) & 1u) << 1);
                        sel_mask |= (bt << (2 * t));
                    }
                    best_sel = sel_mask;
                }
            }
        }

        int subtile = lane >> 1;
        uint32_t my_tier = (best_sel >> (subtile * 2)) & 3u;
        float sc_final = best_s1 * c_e2b_ladders[best_lidx][my_tier];
        float inv_sc_final = 1.0f / sc_final;

        uint32_t q24 = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            if (k == 0) {
                // codigo dummy 3 (se sobreescribe por dc_rec en decodificador y aqui)
                q24 |= (3u << (i * 3));
                v[i] = dc_rec;
            } else {
                int q = quantize_lloyd8(v[i], inv_sc_final);
                q24 |= ((uint32_t)q << (i * 3));
                v[i] = c_lloyd8_lut[q] * sc_final;
            }
        }
        e2b_q24_out[(size_t)tid_blk * 32 + lane] = q24;
        if (lane == 0) {
            e2b_tile_sel_out[tid_blk] = best_sel;
            uint32_t s1_u16 = (uint32_t)__half_as_ushort(__float2half(best_s1));
            e2b_meta_y_out[tid_blk] = s1_u16 | (best_lidx << 16);
        }
    }

    // Reconstruccion inversa exacta in-loop 2D-FWHT_256
    fwht256_warp_inplace(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int k  = (lane << 3) | i;
        int ly = k / tile_w;
        int lx = k - ly * tile_w;
        size_t p_idx = (size_t)(y0 + ly) * W + (x0 + lx);
        float base = is_pframe ? (float)__ldg(prev_recon + p_idx) : 128.0f;
        recon_out[p_idx] = clamp_u8(base + v[i]);
    }
}

/*
 * Decodificador puro del Modo V en GPU sm_75: identico bit a bit a la reconstruccion in-loop.
 * Grid:  ((n_tiles + 3) / 4, 1, 1)
 * Block: (128, 1, 1)
 */
extern "C" __global__ void hzv_modev_decode_plane_sm75(
    const uint8_t*  __restrict__ tiers,
    const uint8_t*  __restrict__ prev_recon,
    const int16_t*  __restrict__ dc_q_in,
    const uint16_t* __restrict__ low64_scale_fp16,
    const uint16_t* __restrict__ low64_q12_in,
    const uint32_t* __restrict__ e2b_tile_sel_in,
    const uint32_t* __restrict__ e2b_meta_y_in,
    const uint32_t* __restrict__ e2b_q24_in,
    uint8_t*                     recon_out,
    int W, int H,
    int tile_w, int tile_h,
    int is_pframe
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;

    int nx = W / tile_w;
    int ny = H / tile_h;
    int n_tiles = nx * ny;
    if (tid_blk >= n_tiles) return;

    int tier = (int)__ldg(tiers + tid_blk);
    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx * tile_w;
    int y0 = ty * tile_h;

    if (tier == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k  = (lane << 3) | i;
            int ly = k / tile_w;
            int lx = k - ly * tile_w;
            size_t p_idx = (size_t)(y0 + ly) * W + (x0 + lx);
            recon_out[p_idx] = is_pframe ? __ldg(prev_recon + p_idx) : (uint8_t)128;
        }
        return;
    }

    float dc_rec = (float)__ldg(dc_q_in + tid_blk) * 0.25f;
    float v[8];

    if (tier == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            v[i] = (k == 0) ? dc_rec : 0.0f;
        }
    } else if (tier == 2) {
        int lane_low = (tile_w == 16) ? ((lane & 2) == 0)
                     : ((tile_w == 8) ? ((lane & 1) == 0) : ((lane & 4) == 0));
        float s_f = __half2float(__ushort_as_half(__ldg(low64_scale_fp16 + tid_blk)));
        uint32_t q12 = 0;
        if (lane_low) {
            int idx16 = (tile_w == 16) ? (((lane >> 2) << 1) | (lane & 1))
                      : ((tile_w == 8) ? (lane >> 1) : (((lane >> 3) << 2) | (lane & 3)));
            q12 = (uint32_t)__ldg(low64_q12_in + (size_t)tid_blk * 16 + idx16);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            if (k == 0) {
                v[i] = dc_rec;
            } else if (lane_low && ((i & 1) == 0)) {
                int q = (int)((q12 >> ((i >> 1) * 3)) & 7u);
                v[i] = c_lloyd8_lut[q] * s_f;
            } else {
                v[i] = 0.0f;
            }
        }
    } else {
        uint32_t sel = __ldg(e2b_tile_sel_in + tid_blk);
        uint32_t my  = __ldg(e2b_meta_y_in + tid_blk);
        float s1 = __half2float(__ushort_as_half((uint16_t)(my & 0xFFFFu)));
        uint32_t lidx = (my >> 16) & 15u;
        uint32_t my_tier = (sel >> ((lane >> 1) * 2)) & 3u;
        float sc = s1 * c_e2b_ladders[lidx][my_tier];
        uint32_t q24 = __ldg(e2b_q24_in + (size_t)tid_blk * 32 + lane);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            if (k == 0) {
                v[i] = dc_rec;
            } else {
                int q = (int)((q24 >> (i * 3)) & 7u);
                v[i] = c_lloyd8_lut[q] * sc;
            }
        }
    }

    fwht256_warp_inplace(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int k  = (lane << 3) | i;
        int ly = k / tile_w;
        int lx = k - ly * tile_w;
        size_t p_idx = (size_t)(y0 + ly) * W + (x0 + lx);
        float base = is_pframe ? (float)__ldg(prev_recon + p_idx) : 128.0f;
        recon_out[p_idx] = clamp_u8(base + v[i]);
    }
}

/* ============================================================================
 * 3. KERNELS HZV v1.2.0 (ME 16x16 [-16,+15]^2 + 6-Tier RDO + 4 Sub-Bandas FP16
 *    + Cuantizador Deadzone 9-Niveles {0, +-1.0, +-2.35, +-4.25, +-7.0})
 * ============================================================================ */

__constant__ float c_dz9_mag[5] = {
    0.0f, 1.0f, 2.35f, 4.25f, 7.0f
};

__device__ __forceinline__ int warp_reduce_sum_i32(int val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

__device__ __forceinline__ int band_from_seq(int su, int sv) {
    int mx = (su > sv) ? su : sv;
    if (mx == 0) return -1;
    if (mx < 2)  return 0;
    if (mx < 4)  return 1;
    if (mx < 8)  return 2;
    return 3;
}

__device__ __forceinline__ int quant_rd9_mag(
    float val, float sc, float lam, float r0_base, float r_nz_bias,
    float &out_err, float &out_bits
) {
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

    out_err = best_e;
    out_bits = best_r;
    return best_m;
}

__device__ __forceinline__ float est_mv_bits_v12(int dx, int dy, int tdx, int tdy) {
    if (dx == 0 && dy == 0) return 0.4f;
    if (dx == tdx && dy == tdy) return 2.0f;
    int d0 = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
    int ex = dx - tdx; if (ex < 0) ex = -ex;
    int ey = dy - tdy; if (ey < 0) ey = -ey;
    int dt = ex + ey;
    int dm = (dt < d0) ? dt : d0;
    int bl = 31 - __clz(dm + 1);
    return 4.8f + 2.0f * (float)bl;
}

__device__ __forceinline__ int eval_mv_sse_smem(
    const uint8_t* my_ref, int oy, int ox, int ry, int rx0, uint32_t c_lo, uint32_t c_hi
) {
    const uint8_t* rp = my_ref + (oy + ry) * 48 + (ox + rx0);
    int d0 = (int)(c_lo & 0xFFu)         - (int)rp[0];
    int d1 = (int)((c_lo >> 8)  & 0xFFu) - (int)rp[1];
    int d2 = (int)((c_lo >> 16) & 0xFFu) - (int)rp[2];
    int d3 = (int)((c_lo >> 24) & 0xFFu) - (int)rp[3];
    int d4 = (int)(c_hi & 0xFFu)         - (int)rp[4];
    int d5 = (int)((c_hi >> 8)  & 0xFFu) - (int)rp[5];
    int d6 = (int)((c_hi >> 16) & 0xFFu) - (int)rp[6];
    int d7 = (int)((c_hi >> 24) & 0xFFu) - (int)rp[7];
    int lsse = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
             + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
    return warp_reduce_sum_i32(lsse);
}

/*
 * Fase 1 v1.2.0: Estimacion de Movimiento entera 16x16 en [-16, +15]^2 con penalizacion R-D.
 * 1 warp por tesela 16x16, 4 warps por bloque (128 hilos), halo 48x48 en memoria compartida.
 * Grid:  ((n_tiles + 3) / 4, 1, 1)
 * Block: (128, 1, 1)
 */
extern "C" __global__ void hzv_modev12_me_plane_sm75(
    const uint8_t* __restrict__ cur,
    const uint8_t* __restrict__ prev_recon,
    const int8_t*  __restrict__ prev_mv_dx,
    const int8_t*  __restrict__ prev_mv_dy,
    int8_t*                     mv_dx_out,
    int8_t*                     mv_dy_out,
    uint32_t*                   mc_sad_out,
    int W, int H,
    float lam_mv,
    int has_prev_mv
) {
    __shared__ uint8_t s_ref[4][48 * 48];

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;

    int nx = W >> 4;
    int ny = H >> 4;
    int n_tiles = nx * ny;
    if (tid_blk >= n_tiles) return;

    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx << 4;
    int y0 = ty << 4;

    uint8_t* my_ref = &s_ref[warp_id][0];

    /* Cargar ventana de busqueda 48x48 ([-16, +31] x [-16, +31]) con clamp de borde */
    #pragma unroll 1
    for (int sy = 0; sy < 48; ++sy) {
        int gy = clamp_i(y0 - 16 + sy, 0, H - 1);
        const uint8_t* row_p = prev_recon + (size_t)gy * W;
        int gx0 = clamp_i(x0 - 16 + lane, 0, W - 1);
        my_ref[sy * 48 + lane] = __ldg(row_p + gx0);
        if (lane < 16) {
            int gx1 = clamp_i(x0 - 16 + lane + 32, 0, W - 1);
            my_ref[sy * 48 + lane + 32] = __ldg(row_p + gx1);
        }
    }
    __syncwarp();

    /* Cargar los 8 pixeles propios del bloque actual en 2 registros uint32_t */
    int ry  = lane >> 1;
    int rx0 = (lane & 1) << 3;
    const uint8_t* cur_row = cur + (size_t)(y0 + ry) * W + (x0 + rx0);
    uint32_t c_lo = ((uint32_t)__ldg(cur_row + 0))
                  | ((uint32_t)__ldg(cur_row + 1) << 8)
                  | ((uint32_t)__ldg(cur_row + 2) << 16)
                  | ((uint32_t)__ldg(cur_row + 3) << 24);
    uint32_t c_hi = ((uint32_t)__ldg(cur_row + 4))
                  | ((uint32_t)__ldg(cur_row + 5) << 8)
                  | ((uint32_t)__ldg(cur_row + 6) << 16)
                  | ((uint32_t)__ldg(cur_row + 7) << 24);

    int tdx = has_prev_mv ? (int)__ldg(prev_mv_dx + tid_blk) : 0;
    int tdy = has_prev_mv ? (int)__ldg(prev_mv_dy + tid_blk) : 0;

    float best_cost = 1e30f;
    int best_dx = 0;
    int best_dy = 0;

    /* Etapa 1: Busqueda gruesa paso 2 en todo [-16, +15]^2 (256 candidatos) */
    #pragma unroll 1
    for (int oy = 0; oy < 32; oy += 2) {
        int dy = oy - 16;
        #pragma unroll 1
        for (int ox = 0; ox < 32; ox += 2) {
            int dx = ox - 16;
            int tot_sse = eval_mv_sse_smem(my_ref, oy, ox, ry, rx0, c_lo, c_hi);
            float cost = (float)tot_sse + lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
            if (cost < best_cost) {
                best_cost = cost;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    /* Etapa 2: Refinamiento exacto [-2, +2]^2 alrededor del ganador grueso, (0,0) y (tdx,tdy) */
    int c0x = best_dx, c0y = best_dy;
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        int cx = (pass == 0) ? c0x : ((pass == 1) ? 0 : tdx);
        int cy = (pass == 0) ? c0y : ((pass == 1) ? 0 : tdy);
        if (pass == 2 && tdx == 0 && tdy == 0) continue;
        #pragma unroll 1
        for (int ry_o = -2; ry_o <= 2; ++ry_o) {
            int dy = cy + ry_o;
            if (dy < -16 || dy > 15) continue;
            #pragma unroll 1
            for (int rx_o = -2; rx_o <= 2; ++rx_o) {
                int dx = cx + rx_o;
                if (dx < -16 || dx > 15) continue;
                int tot_sse = eval_mv_sse_smem(my_ref, dy + 16, dx + 16, ry, rx0, c_lo, c_hi);
                float cost = (float)tot_sse + lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }
    }

    /* Calcular SAD exacto del vector ganador para detector de corte de escena mc_mad */
    const uint8_t* bp = my_ref + (best_dy + 16 + ry) * 48 + (best_dx + 16 + rx0);
    int lsad = abs((int)(c_lo & 0xFFu)         - (int)bp[0])
             + abs((int)((c_lo >> 8)  & 0xFFu) - (int)bp[1])
             + abs((int)((c_lo >> 16) & 0xFFu) - (int)bp[2])
             + abs((int)((c_lo >> 24) & 0xFFu) - (int)bp[3])
             + abs((int)(c_hi & 0xFFu)         - (int)bp[4])
             + abs((int)((c_hi >> 8)  & 0xFFu) - (int)bp[5])
             + abs((int)((c_hi >> 16) & 0xFFu) - (int)bp[6])
             + abs((int)((c_hi >> 24) & 0xFFu) - (int)bp[7]);
    int tot_sad = warp_reduce_sum_i32(lsad);

    if (lane == 0) {
        mv_dx_out[tid_blk] = (int8_t)best_dx;
        mv_dy_out[tid_blk] = (int8_t)best_dy;
        mc_sad_out[tid_blk] = (uint32_t)tot_sad;
    }
}

/*
 * Fase 2 v1.2.0: RDO Lagrangiano 6 tiers (T0..T5) + 4 sub-bandas FP16 + 9 niveles deadzone
 * + reconstruccion exacta in-loop 2D-FWHT_256 (0 deriva garantizada).
 * Grid:  ((n_tiles + 3) / 4, 1, 1)
 * Block: (128, 1, 1)
 */
extern "C" __global__ void hzv_modev12_encode_plane_sm75(
    const uint8_t* __restrict__ cur,
    const uint8_t* __restrict__ prev_recon,
    const int8_t*  __restrict__ mv_dx_in,
    const int8_t*  __restrict__ mv_dy_in,
    const int8_t*  __restrict__ prev_mv_dx,
    const int8_t*  __restrict__ prev_mv_dy,
    uint8_t*                    tiers_out,
    int8_t*                     mv_dx_out,
    int8_t*                     mv_dy_out,
    int16_t*                    dc_q_out,
    uint8_t*                    sb_mask_out,
    uint16_t*                   scales_fp16_out,
    uint8_t*                    ac_sym_out,
    uint8_t*                    recon_out,
    int W, int H,
    float lam,
    int is_pframe,
    int has_prev_mv
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;

    int nx = W >> 4;
    int ny = H >> 4;
    int n_tiles = nx * ny;
    if (tid_blk >= n_tiles) return;

    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx << 4;
    int y0 = ty << 4;

    int ry  = lane >> 1;
    int rx0 = (lane & 1) << 3;
    int dx = is_pframe ? (int)__ldg(mv_dx_in + tid_blk) : 0;
    int dy = is_pframe ? (int)__ldg(mv_dy_in + tid_blk) : 0;
    int tdx = (is_pframe && has_prev_mv) ? (int)__ldg(prev_mv_dx + tid_blk) : 0;
    int tdy = (is_pframe && has_prev_mv) ? (int)__ldg(prev_mv_dy + tid_blk) : 0;

    int gy_cur = y0 + ry;
    int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);

    float w[8];
    float sse_zero_l = 0.0f;
    float sse_mv_l = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gx_cur = x0 + rx0 + i;
        float c_val = (float)__ldg(cur + (size_t)gy_cur * W + gx_cur);
        float p_val = 128.0f;
        if (is_pframe) {
            float p0_val = (float)__ldg(prev_recon + (size_t)gy_cur * W + gx_cur);
            float dz = c_val - p0_val;
            sse_zero_l = fmaf(dz, dz, sse_zero_l);
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            p_val = (float)__ldg(prev_recon + (size_t)gy_ref * W + gx_ref);
        }
        float res = c_val - p_val;
        w[i] = res;
        sse_mv_l = fmaf(res, res, sse_mv_l);
    }

    float sse_zero = warp_reduce_sum_f32(sse_zero_l);
    float sse_mv   = warp_reduce_sum_f32(sse_mv_l);

    fwht256_warp_inplace(w, lane);

    /* DC cuantizado a paso exacto 1.0 en dominio WHT (1/16 de nivel de pixel) */
    float dc_w = __shfl_sync(0xFFFFFFFFu, w[0], 0);
    int qdc = clamp_i(__float2int_rn(dc_w), -32767, 32767);
    float dc_rec = (float)qdc;
    float dc_err = (dc_w - dc_rec) * (dc_w - dc_rec);

    float ac_e_l = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int k = (lane << 3) | i;
        if (k != 0) ac_e_l = fmaf(w[i], w[i], ac_e_l);
    }
    float ac_tot_e = warp_reduce_sum_f32(ac_e_l);

    float r_mv = is_pframe ? est_mv_bits_v12(dx, dy, tdx, tdy) : 0.0f;
    float r_dc = (qdc == 0) ? 0.8f : (2.2f + 1.8f * (float)(31 - __clz(abs(qdc) + 1)));

    float J_T0 = is_pframe ? (sse_zero + lam * 0.7f) : 1e30f;
    float J_T1 = is_pframe ? (sse_mv + lam * (1.8f + r_mv)) : 1e30f;
    float J_T2 = (dc_err + ac_tot_e) + lam * ((is_pframe ? 2.6f : 1.2f) + r_mv + r_dc);

    /* Optimizar las 4 sub-bandas diadicas de secuenciamiento de forma independiente (Parseval exacto) */
    int su = seq_4b(ry);
    float sqrt_lam = sqrtf(fmaxf(lam, 1e-4f));
    uint32_t sb_mask = 0u;
    uint32_t h_pack01 = 0u;
    uint32_t h_pack23 = 0u;
    float tot_ac_gain = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        float e_l = 0.0f;
        float m_l = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int sv = seq_4b(rx0 + i);
            if (band_from_seq(su, sv) == b) {
                float val = w[i];
                e_l = fmaf(val, val, e_l);
                float av = fabsf(val);
                if (av > m_l) m_l = av;
            }
        }
        float band_e = warp_reduce_sum_f32(e_l);
        float band_m = warp_reduce_max_f32(m_l);

        float sb_ovh    = (b == 0) ? 7.5f  : ((b == 1) ? 9.5f  : ((b == 2) ? 12.0f : 15.0f));
        float r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
        float r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));

        if (band_e > lam * sb_ovh && band_m >= 0.35f) {
            float best_jb = band_e;
            uint16_t best_h = 0u;

            #pragma unroll 1
            for (int ci = 0; ci < 4; ++ci) {
                float c_sc;
                if (ci == 0)      c_sc = fmaxf(band_m / 7.0f, 0.25f);
                else if (ci == 1) c_sc = fmaxf(band_m / 4.25f, 0.25f);
                else if (ci == 2) c_sc = fmaxf(sqrt_lam * 1.45f, band_m / 7.5f);
                else              c_sc = fmaxf(sqrt_lam * 2.30f, band_m / 7.5f);

                /* Cuantizar mantisa FP16 a 4 bits (~4.4% paso): 3x menos bytes de escalas, <0.01 dB impacto */
                uint16_t h16 = __half_as_ushort(__float2half(c_sc));
                if (h16 < 0x7BA0u) h16 = (uint16_t)((h16 + 0x0020u) & 0xFFC0u);
                float sc = __half2float(__ushort_as_half(h16));
                if (sc <= 0.0f) continue;

                float se_l = 0.0f;
                float rb_l = 0.0f;
                int nz_l = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int sv = seq_4b(rx0 + i);
                    if (band_from_seq(su, sv) == b) {
                        float ee, rr;
                        int mg = quant_rd9_mag(w[i], sc, lam, r0_b, r_nz_bias, ee, rr);
                        se_l += ee;
                        rb_l += rr;
                        if (mg > 0) nz_l = 1;
                    }
                }
                int any_nz = warp_reduce_sum_i32(nz_l);
                if (any_nz == 0) continue;
                float se = warp_reduce_sum_f32(se_l);
                float rb = warp_reduce_sum_f32(rb_l);
                float jb = se + lam * (rb + sb_ovh);
                if (jb < best_jb) {
                    best_jb = jb;
                    best_h = h16;
                }
            }

            if (best_h != 0u && best_jb < band_e) {
                sb_mask |= (1u << b);
                tot_ac_gain += (band_e - best_jb);
                if (b == 0)      h_pack01 |= (uint32_t)best_h;
                else if (b == 1) h_pack01 |= ((uint32_t)best_h << 16);
                else if (b == 2) h_pack23 |= (uint32_t)best_h;
                else             h_pack23 |= ((uint32_t)best_h << 16);
            }
        }
    }

    float J_AC = (sb_mask != 0u) ? (J_T2 - tot_ac_gain + lam * 1.4f) : 1e30f;

    /* Seleccionar tier ganador entre T0, T1, T2 y AC (T3/T4/T5) */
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
        h_pack01 = 0u;
        h_pack23 = 0u;
    }

    if (lane == 0) {
        tiers_out[tid_blk] = (uint8_t)tier;
        mv_dx_out[tid_blk] = (int8_t)((tier == 0 || !is_pframe) ? 0 : dx);
        mv_dy_out[tid_blk] = (int8_t)((tier == 0 || !is_pframe) ? 0 : dy);
        dc_q_out[tid_blk]  = (int16_t)((tier < 2) ? 0 : qdc);
        sb_mask_out[tid_blk] = (uint8_t)sb_mask;
        scales_fp16_out[(size_t)tid_blk * 4 + 0] = (uint16_t)(h_pack01 & 0xFFFFu);
        scales_fp16_out[(size_t)tid_blk * 4 + 1] = (uint16_t)(h_pack01 >> 16);
        scales_fp16_out[(size_t)tid_blk * 4 + 2] = (uint16_t)(h_pack23 & 0xFFFFu);
        scales_fp16_out[(size_t)tid_blk * 4 + 3] = (uint16_t)(h_pack23 >> 16);
    }

    if (tier == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gx_cur = x0 + rx0 + i;
            size_t p_idx = (size_t)gy_cur * W + gx_cur;
            recon_out[p_idx] = __ldg(prev_recon + p_idx);
        }
        return;
    }
    if (tier == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gx_cur = x0 + rx0 + i;
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            recon_out[(size_t)gy_cur * W + gx_cur] = __ldg(prev_recon + (size_t)gy_ref * W + gx_ref);
        }
        return;
    }

    if (tier == 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            w[i] = (k == 0) ? dc_rec : 0.0f;
        }
    } else {
        uint8_t* sym_ptr = ac_sym_out + (size_t)tid_blk * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            if (k == 0) {
                w[i] = dc_rec;
                sym_ptr[0] = 0u;
            } else {
                int sv = seq_4b(rx0 + i);
                int b = band_from_seq(su, sv);
                if ((sb_mask >> b) & 1u) {
                    uint16_t h16 = (b == 0) ? (uint16_t)(h_pack01 & 0xFFFFu)
                                 : ((b == 1) ? (uint16_t)(h_pack01 >> 16)
                                 : ((b == 2) ? (uint16_t)(h_pack23 & 0xFFFFu)
                                 : (uint16_t)(h_pack23 >> 16)));
                    float sc = __half2float(__ushort_as_half(h16));
                    float r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
                    float r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));
                    float ee, rr;
                    int mg = quant_rd9_mag(w[i], sc, lam, r0_b, r_nz_bias, ee, rr);
                    uint32_t sgn = (w[i] < 0.0f) ? 1u : 0u;
                    uint8_t sym = (mg == 0) ? 0u : (uint8_t)((uint32_t)mg | (sgn << 3));
                    sym_ptr[k] = sym;
                    w[i] = (mg == 0) ? 0.0f : ((sgn ? -1.0f : 1.0f) * c_dz9_mag[mg] * sc);
                } else {
                    sym_ptr[k] = 0u;
                    w[i] = 0.0f;
                }
            }
        }
    }

    fwht256_warp_inplace(w, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gx_cur = x0 + rx0 + i;
        float base = 128.0f;
        if (is_pframe) {
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            base = (float)__ldg(prev_recon + (size_t)gy_ref * W + gx_ref);
        }
        recon_out[(size_t)gy_cur * W + gx_cur] = clamp_u8(base + w[i]);
    }
}

/*
 * Decodificador puro HZV v1.2.0 en GPU sm_75: identico bit a bit a la reconstruccion in-loop.
 * Grid:  ((n_tiles + 3) / 4, 1, 1)
 * Block: (128, 1, 1)
 */
extern "C" __global__ void hzv_modev12_decode_plane_sm75(
    const uint8_t*  __restrict__ tiers,
    const int8_t*   __restrict__ mv_dx_in,
    const int8_t*   __restrict__ mv_dy_in,
    const int16_t*  __restrict__ dc_q_in,
    const uint8_t*  __restrict__ sb_mask_in,
    const uint16_t* __restrict__ scales_fp16_in,
    const uint8_t*  __restrict__ ac_sym_in,
    const uint8_t*  __restrict__ prev_recon,
    uint8_t*                     recon_out,
    int W, int H,
    int is_pframe
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;

    int nx = W >> 4;
    int ny = H >> 4;
    int n_tiles = nx * ny;
    if (tid_blk >= n_tiles) return;

    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx << 4;
    int y0 = ty << 4;

    int ry  = lane >> 1;
    int rx0 = (lane & 1) << 3;
    int gy_cur = y0 + ry;

    int tier = (int)__ldg(tiers + tid_blk);
    if (tier == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gx_cur = x0 + rx0 + i;
            size_t p_idx = (size_t)gy_cur * W + gx_cur;
            recon_out[p_idx] = is_pframe ? __ldg(prev_recon + p_idx) : (uint8_t)128;
        }
        return;
    }

    int dx = is_pframe ? (int)__ldg(mv_dx_in + tid_blk) : 0;
    int dy = is_pframe ? (int)__ldg(mv_dy_in + tid_blk) : 0;
    int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);

    if (tier == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gx_cur = x0 + rx0 + i;
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            recon_out[(size_t)gy_cur * W + gx_cur] = is_pframe
                ? __ldg(prev_recon + (size_t)gy_ref * W + gx_ref)
                : (uint8_t)128;
        }
        return;
    }

    float dc_rec = (float)__ldg(dc_q_in + tid_blk);
    float w[8];
    if (tier == 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            w[i] = (k == 0) ? dc_rec : 0.0f;
        }
    } else {
        uint32_t sb_mask = (uint32_t)__ldg(sb_mask_in + tid_blk);
        float sc0 = (sb_mask & 1u) ? __half2float(__ushort_as_half(__ldg(scales_fp16_in + (size_t)tid_blk * 4 + 0))) : 0.0f;
        float sc1 = (sb_mask & 2u) ? __half2float(__ushort_as_half(__ldg(scales_fp16_in + (size_t)tid_blk * 4 + 1))) : 0.0f;
        float sc2 = (sb_mask & 4u) ? __half2float(__ushort_as_half(__ldg(scales_fp16_in + (size_t)tid_blk * 4 + 2))) : 0.0f;
        float sc3 = (sb_mask & 8u) ? __half2float(__ushort_as_half(__ldg(scales_fp16_in + (size_t)tid_blk * 4 + 3))) : 0.0f;
        int su = seq_4b(ry);
        const uint8_t* sym_ptr = ac_sym_in + (size_t)tid_blk * 256;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            if (k == 0) {
                w[i] = dc_rec;
            } else {
                int sv = seq_4b(rx0 + i);
                int b = band_from_seq(su, sv);
                if ((sb_mask >> b) & 1u) {
                    uint8_t sym = __ldg(sym_ptr + k);
                    int mg = (int)(sym & 7u);
                    if (mg == 0) {
                        w[i] = 0.0f;
                    } else {
                        int sgn = (int)((sym >> 3) & 1u);
                        float sc = (b == 0) ? sc0 : ((b == 1) ? sc1 : ((b == 2) ? sc2 : sc3));
                        w[i] = (sgn ? -1.0f : 1.0f) * c_dz9_mag[mg] * sc;
                    }
                } else {
                    w[i] = 0.0f;
                }
            }
        }
    }

    fwht256_warp_inplace(w, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gx_cur = x0 + rx0 + i;
        float base = 128.0f;
        if (is_pframe) {
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            base = (float)__ldg(prev_recon + (size_t)gy_ref * W + gx_ref);
        }
        recon_out[(size_t)gy_cur * W + gx_cur] = clamp_u8(base + w[i]);
    }
}

/* ============================================================================
 * 4. KERNELS HZV v2.0 (10-bit HDR uint16_t [0..1023] + Bit-Exact CUDA==CPU)
 * ============================================================================ */

__device__ __forceinline__ uint16_t clamp_u16(float x, int max_val) {
    int v = __float2int_rn(x);
    return (uint16_t)(v < 0 ? 0 : (v > max_val ? max_val : v));
}

__device__ __forceinline__ int eval_mv_sse_smem_u16(
    const uint16_t* my_ref, int oy, int ox, int ry, int rx0,
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3
) {
    const uint16_t* rp = my_ref + (oy + ry) * 48 + (ox + rx0);
    int d0 = (int)(c0 & 0xFFFFu) - (int)rp[0];
    int d1 = (int)(c0 >> 16)     - (int)rp[1];
    int d2 = (int)(c1 & 0xFFFFu) - (int)rp[2];
    int d3 = (int)(c1 >> 16)     - (int)rp[3];
    int d4 = (int)(c2 & 0xFFFFu) - (int)rp[4];
    int d5 = (int)(c2 >> 16)     - (int)rp[5];
    int d6 = (int)(c3 & 0xFFFFu) - (int)rp[6];
    int d7 = (int)(c3 >> 16)     - (int)rp[7];
    int lsse = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
             + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
    return warp_reduce_sum_i32(lsse);
}

/*
 * Fase 1 v2.0 (10-bit uint16_t): Estimacion de Movimiento entera 16x16 en [-16, +15]^2.
 * Grid:  ((n_tiles + 3) / 4, 1, 1)
 * Block: (128, 1, 1)
 */
extern "C" __global__ void hzv_modev20_me_plane_u16_sm75(
    const uint16_t* __restrict__ cur,
    const uint16_t* __restrict__ prev_recon,
    const int8_t*   __restrict__ prev_mv_dx,
    const int8_t*   __restrict__ prev_mv_dy,
    int8_t*                      mv_dx_out,
    int8_t*                      mv_dy_out,
    uint32_t*                    mc_sad_out,
    int W, int H,
    float lam_mv,
    int has_prev_mv
) {
    __shared__ uint16_t s_ref[4][48 * 48];

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;

    int nx = W >> 4;
    int ny = H >> 4;
    int n_tiles = nx * ny;
    if (tid_blk >= n_tiles) return;

    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx << 4;
    int y0 = ty << 4;

    uint16_t* my_ref = &s_ref[warp_id][0];

    #pragma unroll 1
    for (int sy = 0; sy < 48; ++sy) {
        int gy = clamp_i(y0 - 16 + sy, 0, H - 1);
        const uint16_t* row_p = prev_recon + (size_t)gy * W;
        int gx0 = clamp_i(x0 - 16 + lane, 0, W - 1);
        my_ref[sy * 48 + lane] = __ldg(row_p + gx0);
        if (lane < 16) {
            int gx1 = clamp_i(x0 - 16 + lane + 32, 0, W - 1);
            my_ref[sy * 48 + lane + 32] = __ldg(row_p + gx1);
        }
    }
    __syncwarp();

    int ry  = lane >> 1;
    int rx0 = (lane & 1) << 3;
    const uint16_t* cur_row = cur + (size_t)(y0 + ry) * W + (x0 + rx0);
    uint32_t c0 = ((uint32_t)__ldg(cur_row + 0)) | ((uint32_t)__ldg(cur_row + 1) << 16);
    uint32_t c1 = ((uint32_t)__ldg(cur_row + 2)) | ((uint32_t)__ldg(cur_row + 3) << 16);
    uint32_t c2 = ((uint32_t)__ldg(cur_row + 4)) | ((uint32_t)__ldg(cur_row + 5) << 16);
    uint32_t c3 = ((uint32_t)__ldg(cur_row + 6)) | ((uint32_t)__ldg(cur_row + 7) << 16);

    int tdx = has_prev_mv ? (int)__ldg(prev_mv_dx + tid_blk) : 0;
    int tdy = has_prev_mv ? (int)__ldg(prev_mv_dy + tid_blk) : 0;

    float best_cost = 1e30f;
    int best_dx = 0;
    int best_dy = 0;

    #pragma unroll 1
    for (int oy = 0; oy < 32; oy += 2) {
        int dy = oy - 16;
        #pragma unroll 1
        for (int ox = 0; ox < 32; ox += 2) {
            int dx = ox - 16;
            int tot_sse = eval_mv_sse_smem_u16(my_ref, oy, ox, ry, rx0, c0, c1, c2, c3);
            float cost = (float)tot_sse + lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
            if (cost < best_cost) {
                best_cost = cost;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    int c0x = best_dx, c0y = best_dy;
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        int cx = (pass == 0) ? c0x : ((pass == 1) ? 0 : tdx);
        int cy = (pass == 0) ? c0y : ((pass == 1) ? 0 : tdy);
        if (pass == 2 && tdx == 0 && tdy == 0) continue;
        #pragma unroll 1
        for (int ry_o = -2; ry_o <= 2; ++ry_o) {
            int dy = cy + ry_o;
            if (dy < -16 || dy > 15) continue;
            #pragma unroll 1
            for (int rx_o = -2; rx_o <= 2; ++rx_o) {
                int dx = cx + rx_o;
                if (dx < -16 || dx > 15) continue;
                int tot_sse = eval_mv_sse_smem_u16(my_ref, dy + 16, dx + 16, ry, rx0, c0, c1, c2, c3);
                float cost = (float)tot_sse + lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }
    }

    const uint16_t* bp = my_ref + (best_dy + 16 + ry) * 48 + (best_dx + 16 + rx0);
    int lsad = abs((int)(c0 & 0xFFFFu) - (int)bp[0])
             + abs((int)(c0 >> 16)     - (int)bp[1])
             + abs((int)(c1 & 0xFFFFu) - (int)bp[2])
             + abs((int)(c1 >> 16)     - (int)bp[3])
             + abs((int)(c2 & 0xFFFFu) - (int)bp[4])
             + abs((int)(c2 >> 16)     - (int)bp[5])
             + abs((int)(c3 & 0xFFFFu) - (int)bp[6])
             + abs((int)(c3 >> 16)     - (int)bp[7]);
    int tot_sad = warp_reduce_sum_i32(lsad);

    if (lane == 0) {
        mv_dx_out[tid_blk] = (int8_t)best_dx;
        mv_dy_out[tid_blk] = (int8_t)best_dy;
        mc_sad_out[tid_blk] = (uint32_t)tot_sad;
    }
}

/*
 * Fase 2 v2.0 (10-bit uint16_t): RDO 6-tier + 4 sub-bandas FP16 + 9 niveles deadzone
 * + reconstruccion exacta in-loop 2D-FWHT_256 (0 deriva CUDA==CPU).
 */
extern "C" __global__ void hzv_modev20_encode_plane_u16_sm75(
    const uint16_t* __restrict__ cur,
    const uint16_t* __restrict__ prev_recon,
    const int8_t*   __restrict__ mv_dx_in,
    const int8_t*   __restrict__ mv_dy_in,
    const int8_t*   __restrict__ prev_mv_dx,
    const int8_t*   __restrict__ prev_mv_dy,
    uint8_t*                     tiers_out,
    int8_t*                      mv_dx_out,
    int8_t*                      mv_dy_out,
    int16_t*                     dc_q_out,
    uint8_t*                     sb_mask_out,
    uint16_t*                    scales_fp16_out,
    uint8_t*                     ac_sym_out,
    uint16_t*                    recon_out,
    int W, int H,
    float lam,
    int is_pframe,
    int has_prev_mv,
    int bit_depth
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;

    int nx = W >> 4;
    int ny = H >> 4;
    int n_tiles = nx * ny;
    if (tid_blk >= n_tiles) return;

    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx << 4;
    int y0 = ty << 4;

    int max_val = (1 << bit_depth) - 1;
    float mid_val = (float)(1 << (bit_depth - 1));
    float scale_amp = (float)(1 << (bit_depth - 8));

    int ry  = lane >> 1;
    int rx0 = (lane & 1) << 3;
    int dx = is_pframe ? (int)__ldg(mv_dx_in + tid_blk) : 0;
    int dy = is_pframe ? (int)__ldg(mv_dy_in + tid_blk) : 0;
    int tdx = (is_pframe && has_prev_mv) ? (int)__ldg(prev_mv_dx + tid_blk) : 0;
    int tdy = (is_pframe && has_prev_mv) ? (int)__ldg(prev_mv_dy + tid_blk) : 0;

    int gy_cur = y0 + ry;
    int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);

    float w[8];
    float sse_zero_l = 0.0f;
    float sse_mv_l = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gx_cur = x0 + rx0 + i;
        float c_val = (float)__ldg(cur + (size_t)gy_cur * W + gx_cur);
        float p_val = mid_val;
        if (is_pframe) {
            float p0_val = (float)__ldg(prev_recon + (size_t)gy_cur * W + gx_cur);
            float dz = c_val - p0_val;
            sse_zero_l = fmaf(dz, dz, sse_zero_l);
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            p_val = (float)__ldg(prev_recon + (size_t)gy_ref * W + gx_ref);
        }
        float res = c_val - p_val;
        w[i] = res;
        sse_mv_l = fmaf(res, res, sse_mv_l);
    }

    float sse_zero = warp_reduce_sum_f32(sse_zero_l);
    float sse_mv   = warp_reduce_sum_f32(sse_mv_l);

    fwht256_warp_inplace(w, lane);

    float dc_w = __shfl_sync(0xFFFFFFFFu, w[0], 0);
    int qdc = clamp_i(__float2int_rn(dc_w), -32767, 32767);
    float dc_rec = (float)qdc;
    float dc_err = (dc_w - dc_rec) * (dc_w - dc_rec);

    float ac_e_l = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int k = (lane << 3) | i;
        if (k != 0) ac_e_l = fmaf(w[i], w[i], ac_e_l);
    }
    float ac_tot_e = warp_reduce_sum_f32(ac_e_l);

    float r_mv = is_pframe ? est_mv_bits_v12(dx, dy, tdx, tdy) : 0.0f;
    float r_dc = (qdc == 0) ? 0.8f : (2.2f + 1.8f * (float)(31 - __clz(abs(qdc) + 1)));

    float J_T0 = is_pframe ? (sse_zero + lam * 0.7f) : 1e30f;
    float J_T1 = is_pframe ? (sse_mv + lam * (1.8f + r_mv)) : 1e30f;
    float J_T2 = (dc_err + ac_tot_e) + lam * ((is_pframe ? 2.6f : 1.2f) + r_mv + r_dc);

    int su = seq_4b(ry);
    float sqrt_lam = sqrtf(fmaxf(lam, 1e-4f));
    float min_band_m = 0.35f * scale_amp;
    float min_sc = 0.25f * scale_amp;
    uint32_t sb_mask = 0u;
    uint32_t h_pack01 = 0u;
    uint32_t h_pack23 = 0u;
    float tot_ac_gain = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        float e_l = 0.0f;
        float m_l = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int sv = seq_4b(rx0 + i);
            if (band_from_seq(su, sv) == b) {
                float val = w[i];
                e_l = fmaf(val, val, e_l);
                float av = fabsf(val);
                if (av > m_l) m_l = av;
            }
        }
        float band_e = warp_reduce_sum_f32(e_l);
        float band_m = warp_reduce_max_f32(m_l);

        float sb_ovh    = (b == 0) ? 7.5f  : ((b == 1) ? 9.5f  : ((b == 2) ? 12.0f : 15.0f));
        float r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
        float r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));

        if (band_e > lam * sb_ovh && band_m >= min_band_m) {
            float best_jb = band_e;
            uint16_t best_h = 0u;

            #pragma unroll 1
            for (int ci = 0; ci < 4; ++ci) {
                float c_sc;
                if (ci == 0)      c_sc = fmaxf(band_m / 7.0f, min_sc);
                else if (ci == 1) c_sc = fmaxf(band_m / 4.25f, min_sc);
                else if (ci == 2) c_sc = fmaxf(sqrt_lam * 1.45f, band_m / 7.5f);
                else              c_sc = fmaxf(sqrt_lam * 2.30f, band_m / 7.5f);

                uint16_t h16 = __half_as_ushort(__float2half(c_sc));
                if (h16 < 0x7BA0u) h16 = (uint16_t)((h16 + 0x0020u) & 0xFFC0u);
                float sc = __half2float(__ushort_as_half(h16));
                if (sc <= 0.0f) continue;

                float se_l = 0.0f;
                float rb_l = 0.0f;
                int nz_l = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int sv = seq_4b(rx0 + i);
                    if (band_from_seq(su, sv) == b) {
                        float ee, rr;
                        int mg = quant_rd9_mag(w[i], sc, lam, r0_b, r_nz_bias, ee, rr);
                        se_l += ee;
                        rb_l += rr;
                        if (mg > 0) nz_l = 1;
                    }
                }
                int any_nz = warp_reduce_sum_i32(nz_l);
                if (any_nz == 0) continue;
                float se = warp_reduce_sum_f32(se_l);
                float rb = warp_reduce_sum_f32(rb_l);
                float jb = se + lam * (rb + sb_ovh);
                if (jb < best_jb) {
                    best_jb = jb;
                    best_h = h16;
                }
            }

            if (best_h != 0u && best_jb < band_e) {
                sb_mask |= (1u << b);
                tot_ac_gain += (band_e - best_jb);
                if (b == 0)      h_pack01 |= (uint32_t)best_h;
                else if (b == 1) h_pack01 |= ((uint32_t)best_h << 16);
                else if (b == 2) h_pack23 |= (uint32_t)best_h;
                else             h_pack23 |= ((uint32_t)best_h << 16);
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
        h_pack01 = 0u;
        h_pack23 = 0u;
    }

    if (lane == 0) {
        tiers_out[tid_blk] = (uint8_t)tier;
        mv_dx_out[tid_blk] = (int8_t)((tier == 0 || !is_pframe) ? 0 : dx);
        mv_dy_out[tid_blk] = (int8_t)((tier == 0 || !is_pframe) ? 0 : dy);
        dc_q_out[tid_blk]  = (int16_t)((tier < 2) ? 0 : qdc);
        sb_mask_out[tid_blk] = (uint8_t)sb_mask;
        scales_fp16_out[(size_t)tid_blk * 4 + 0] = (uint16_t)(h_pack01 & 0xFFFFu);
        scales_fp16_out[(size_t)tid_blk * 4 + 1] = (uint16_t)(h_pack01 >> 16);
        scales_fp16_out[(size_t)tid_blk * 4 + 2] = (uint16_t)(h_pack23 & 0xFFFFu);
        scales_fp16_out[(size_t)tid_blk * 4 + 3] = (uint16_t)(h_pack23 >> 16);
    }

    if (tier == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gx_cur = x0 + rx0 + i;
            size_t p_idx = (size_t)gy_cur * W + gx_cur;
            recon_out[p_idx] = __ldg(prev_recon + p_idx);
        }
        return;
    }
    if (tier == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gx_cur = x0 + rx0 + i;
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            recon_out[(size_t)gy_cur * W + gx_cur] = __ldg(prev_recon + (size_t)gy_ref * W + gx_ref);
        }
        return;
    }

    if (tier == 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            w[i] = (k == 0) ? dc_rec : 0.0f;
        }
    } else {
        uint8_t* sym_ptr = ac_sym_out + (size_t)tid_blk * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            if (k == 0) {
                w[i] = dc_rec;
                sym_ptr[0] = 0u;
            } else {
                int sv = seq_4b(rx0 + i);
                int b = band_from_seq(su, sv);
                if ((sb_mask >> b) & 1u) {
                    uint16_t h16 = (b == 0) ? (uint16_t)(h_pack01 & 0xFFFFu)
                                 : ((b == 1) ? (uint16_t)(h_pack01 >> 16)
                                 : ((b == 2) ? (uint16_t)(h_pack23 & 0xFFFFu)
                                 : (uint16_t)(h_pack23 >> 16)));
                    float sc = __half2float(__ushort_as_half(h16));
                    float r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
                    float r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));
                    float ee, rr;
                    int mg = quant_rd9_mag(w[i], sc, lam, r0_b, r_nz_bias, ee, rr);
                    uint32_t sgn = (w[i] < 0.0f) ? 1u : 0u;
                    uint8_t sym = (mg == 0) ? 0u : (uint8_t)((uint32_t)mg | (sgn << 3));
                    sym_ptr[k] = sym;
                    w[i] = (mg == 0) ? 0.0f : ((sgn ? -1.0f : 1.0f) * c_dz9_mag[mg] * sc);
                } else {
                    sym_ptr[k] = 0u;
                    w[i] = 0.0f;
                }
            }
        }
    }

    fwht256_warp_inplace(w, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gx_cur = x0 + rx0 + i;
        float base = mid_val;
        if (is_pframe) {
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            base = (float)__ldg(prev_recon + (size_t)gy_ref * W + gx_ref);
        }
        recon_out[(size_t)gy_cur * W + gx_cur] = clamp_u16(base + w[i], max_val);
    }
}

/*
 * Decodificador puro HZV v2.0 (10-bit uint16_t) en GPU: identico bit a bit a CPU C11.
 */
extern "C" __global__ void hzv_modev20_decode_plane_u16_sm75(
    const uint8_t*  __restrict__ tiers,
    const int8_t*   __restrict__ mv_dx_in,
    const int8_t*   __restrict__ mv_dy_in,
    const int16_t*  __restrict__ dc_q_in,
    const uint8_t*  __restrict__ sb_mask_in,
    const uint16_t* __restrict__ scales_fp16_in,
    const uint8_t*  __restrict__ ac_sym_in,
    const uint16_t* __restrict__ prev_recon,
    uint16_t*                    recon_out,
    int W, int H,
    int is_pframe,
    int bit_depth
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid_blk = blockIdx.x * 4 + warp_id;

    int nx = W >> 4;
    int ny = H >> 4;
    int n_tiles = nx * ny;
    if (tid_blk >= n_tiles) return;

    int ty = tid_blk / nx;
    int tx = tid_blk - ty * nx;
    int x0 = tx << 4;
    int y0 = ty << 4;

    int max_val = (1 << bit_depth) - 1;
    int mid_i = 1 << (bit_depth - 1);
    float mid_val = (float)mid_i;

    int ry  = lane >> 1;
    int rx0 = (lane & 1) << 3;
    int gy_cur = y0 + ry;

    int tier = (int)__ldg(tiers + tid_blk);
    if (tier == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gx_cur = x0 + rx0 + i;
            size_t p_idx = (size_t)gy_cur * W + gx_cur;
            recon_out[p_idx] = is_pframe ? __ldg(prev_recon + p_idx) : (uint16_t)mid_i;
        }
        return;
    }

    int dx = is_pframe ? (int)__ldg(mv_dx_in + tid_blk) : 0;
    int dy = is_pframe ? (int)__ldg(mv_dy_in + tid_blk) : 0;
    int gy_ref = clamp_i(gy_cur + dy, 0, H - 1);

    if (tier == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int gx_cur = x0 + rx0 + i;
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            recon_out[(size_t)gy_cur * W + gx_cur] = is_pframe
                ? __ldg(prev_recon + (size_t)gy_ref * W + gx_ref)
                : (uint16_t)mid_i;
        }
        return;
    }

    float dc_rec = (float)__ldg(dc_q_in + tid_blk);
    float w[8];
    if (tier == 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            w[i] = (k == 0) ? dc_rec : 0.0f;
        }
    } else {
        uint32_t sb_mask = (uint32_t)__ldg(sb_mask_in + tid_blk);
        float sc0 = (sb_mask & 1u) ? __half2float(__ushort_as_half(__ldg(scales_fp16_in + (size_t)tid_blk * 4 + 0))) : 0.0f;
        float sc1 = (sb_mask & 2u) ? __half2float(__ushort_as_half(__ldg(scales_fp16_in + (size_t)tid_blk * 4 + 1))) : 0.0f;
        float sc2 = (sb_mask & 4u) ? __half2float(__ushort_as_half(__ldg(scales_fp16_in + (size_t)tid_blk * 4 + 2))) : 0.0f;
        float sc3 = (sb_mask & 8u) ? __half2float(__ushort_as_half(__ldg(scales_fp16_in + (size_t)tid_blk * 4 + 3))) : 0.0f;
        int su = seq_4b(ry);
        const uint8_t* sym_ptr = ac_sym_in + (size_t)tid_blk * 256;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int k = (lane << 3) | i;
            if (k == 0) {
                w[i] = dc_rec;
            } else {
                int sv = seq_4b(rx0 + i);
                int b = band_from_seq(su, sv);
                if ((sb_mask >> b) & 1u) {
                    uint8_t sym = __ldg(sym_ptr + k);
                    int mg = (int)(sym & 7u);
                    if (mg == 0) {
                        w[i] = 0.0f;
                    } else {
                        int sgn = (int)((sym >> 3) & 1u);
                        float sc = (b == 0) ? sc0 : ((b == 1) ? sc1 : ((b == 2) ? sc2 : sc3));
                        w[i] = (sgn ? -1.0f : 1.0f) * c_dz9_mag[mg] * sc;
                    }
                } else {
                    w[i] = 0.0f;
                }
            }
        }
    }

    fwht256_warp_inplace(w, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gx_cur = x0 + rx0 + i;
        float base = mid_val;
        if (is_pframe) {
            int gx_ref = clamp_i(gx_cur + dx, 0, W - 1);
            base = (float)__ldg(prev_recon + (size_t)gy_ref * W + gx_ref);
        }
        recon_out[(size_t)gy_cur * W + gx_cur] = clamp_u16(base + w[i], max_val);
    }
}
