/*
 * hzv_modev.c - Bit-Exact Portable C99 Mode V Kernels (v1.1 HZVG, v1.2 HZV2, v2.0 HZV3 8/10-bit)
 *
 * Pure C99, scalar, #pragma STDC FP_CONTRACT OFF, software FP16 and RNE via hz_portable.h,
 * exact warp tree reduction order matching kernels/hzv_sm75.cu and src/hzv_cpu_v20.c.
 * Optional multithreading disabled automatically under HZ_NO_THREADS or WebAssembly.
 *
 * License: Apache-2.0
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hzv_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Precomputed exact IEEE-754 double table for _vida_q_to_lambda(q), q=10..100
 *    Avoids transcendental exp() completely; matches Python math.exp bit-for-bit.
 * ============================================================================ */

static const uint64_t g_vida_q_lam_u64[91] = {
    UINT64_C(0x4097A51221411F3E), UINT64_C(0x4096AC1B4FF68494), UINT64_C(0x4095BD61EBFDCD9B), UINT64_C(0x4094D87A23740B2E),
    UINT64_C(0x4093FCFC93BBD8D7), UINT64_C(0x40932A861ACBB494), UINT64_C(0x409260B7AA67FED9), UINT64_C(0x40919F361D3469B0),
    UINT64_C(0x4090E5AA0D897345), UINT64_C(0x409033BFADFB541D), UINT64_C(0x408F124D470119C5), UINT64_C(0x408DCB23C24DF773),
    UINT64_C(0x408C916F0A8E2958), UINT64_C(0x408B64A1704B0B72), UINT64_C(0x408A443317E8684D), UINT64_C(0x40892FA1BC483FA4),
    UINT64_C(0x4088267073F4A21E), UINT64_C(0x4087282778B50F51), UINT64_C(0x40863453F175DB43), UINT64_C(0x40854A87BE692C60),
    UINT64_C(0x40846A59474A24A2), UINT64_C(0x408393634BABBF24), UINT64_C(0x4082C544B53DD79D), UINT64_C(0x4081FFA06BF3B4B3),
    UINT64_C(0x4081421D2BF846BC), UINT64_C(0x40808C655D5D1DE0), UINT64_C(0x407FBC4DDAE3C387), UINT64_C(0x407E6E265365AA78),
    UINT64_C(0x407D2DBD387B4FD0), UINT64_C(0x407BFA81D379105B), UINT64_C(0x407AD3E9617021CC), UINT64_C(0x4079B96ED482A08B),
    UINT64_C(0x4078AA9297CB817B), UINT64_C(0x4077A6DA55BF43C4), UINT64_C(0x4076ADD0C0EB5BF9), UINT64_C(0x4075BF055EFB6462),
    UINT64_C(0x4074DA0C55EC2493), UINT64_C(0x4073FE7E3B557ED2), UINT64_C(0x40732BF7E5B54304), UINT64_C(0x4072621A3FA5CEB6),
    UINT64_C(0x4071A08A1CEC3FFE), UINT64_C(0x4070E6F0114AD5BF), UINT64_C(0x407034F84904E440), UINT64_C(0x406F14A4C6051174),
    UINT64_C(0x406DCD62990604E0), UINT64_C(0x406C93963C9A975B), UINT64_C(0x406B66B1F69E73FE), UINT64_C(0x406A462DE138246B),
    UINT64_C(0x40693187AD783780), UINT64_C(0x40682842687EADDF), UINT64_C(0x406729E6430C1781), UINT64_C(0x406636005B64E55F),
    UINT64_C(0x40654C22896E7EB1), UINT64_C(0x40646BE32CEEAA72), UINT64_C(0x406394DCFDD6D4AC), UINT64_C(0x4062C6AEDE85A3C3),
    UINT64_C(0x406200FBAFEA34A2), UINT64_C(0x4061436A27752E56), UINT64_C(0x40608DA4A6C4AE3B), UINT64_C(0x405FBEB229F1ABB7),
    UINT64_C(0x405E7071733F06BF), UINT64_C(0x405D2FF0324CEAD1), UINT64_C(0x405BFC9DA58796EF), UINT64_C(0x405AD5EEFF8AFA26),
    UINT64_C(0x4059BB5F28720820), UINT64_C(0x4058AC6E81BA2387), UINT64_C(0x4057A8A2AC9F77FA), UINT64_C(0x4056AF8652D83B32),
    UINT64_C(0x4055C0A8F195DF0E), UINT64_C(0x4054DB9EA6B44518), UINT64_C(0x4054000000000000), UINT64_C(0x40532D69CC7DA15E),
    UINT64_C(0x4052637CEF9CF9A8), UINT64_C(0x4051A1DE36440E74), UINT64_C(0x4050E8362D9E6041), UINT64_C(0x40503630FB9DE53D),
    UINT64_C(0x404F16FC7237C4B5), UINT64_C(0x404DCFA19B110FDA), UINT64_C(0x404C95BD9831D627), UINT64_C(0x404B68C2A4C743C8),
    UINT64_C(0x404A4828D0B9DBE4), UINT64_C(0x4049336DC347FF0E), UINT64_C(0x40482A148026E843), UINT64_C(0x40472BA52F0F89AA),
    UINT64_C(0x404637ACE59DCA38), UINT64_C(0x40454DBD7369B1CD), UINT64_C(0x40446D6D304312CD), UINT64_C(0x40439656CC793702),
    UINT64_C(0x4042C81923190248), UINT64_C(0x404202570E0CE074), UINT64_C(0x404144B73C0AAD74)
};

double hzv_vida_q_to_lambda_f64(uint32_t quality)
{
    union {
        uint64_t u;
        double d;
    } conv;
    uint32_t q = quality;
    if (q < 10u) q = 10u;
    if (q > 100u) q = 100u;
    conv.u = g_vida_q_lam_u64[q - 10u];
    return conv.d;
}

/* ============================================================================
 * 2. Exact IEEE-754 tables & scalar helpers (software FP16 + RNE)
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

static float mv_fabsf(float x)
{
    return hz_bits_f32(hz_f32_bits(x) & 0x7FFFFFFFu);
}

static float mv_fmaxf(float a, float b)
{
    return (a >= b) ? a : b;
}

static uint8_t mv_clamp_u8_rn(float x)
{
    int32_t v = hz_rint_f32_to_i32(x);
    return hz_clamp_u8(v);
}

static uint16_t mv_clamp_u16_rn(float x, int32_t max_val)
{
    int32_t v = hz_rint_f32_to_i32(x);
    return hz_clamp_u16(v, max_val);
}

static int seq_4b(int u)
{
    int r = ((u & 1) << 3) | ((u & 2) << 1) | ((u & 4) >> 1) | ((u & 8) >> 3);
    return r ^ (r >> 1);
}

static int band_from_seq(int su, int sv)
{
    int mx = (su > sv) ? su : sv;
    if (mx == 0) return -1;
    if (mx < 2)  return 0;
    if (mx < 4)  return 1;
    if (mx < 8)  return 2;
    return 3;
}

/* Tree reduction matching CUDA __shfl_xor_sync(off=16,8,4,2,1) */
static float reduce_sum_warp32(float lv[32])
{
    int off, l;
    for (off = 16; off > 0; off >>= 1) {
        for (l = 0; l < off; ++l) {
            lv[l] = lv[l] + lv[l + off];
        }
    }
    return lv[0];
}

/* Orthonormal 2D-FWHT_256 (1/16), exact butterfly order matching fwht256_warp_inplace */
static void fwht256_scalar_inplace(float v[256])
{
    int base, stride, blk, i;

    for (base = 0; base < 256; base += 8) {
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

    for (stride = 8; stride <= 128; stride <<= 1) {
        int step = stride << 1;
        for (blk = 0; blk < 256; blk += step) {
            for (i = 0; i < stride; ++i) {
                float a = v[blk + i];
                float b = v[blk + i + stride];
                v[blk + i]          = a + b;
                v[blk + i + stride] = a - b;
            }
        }
    }

    for (i = 0; i < 256; ++i) {
        v[i] = v[i] * 0.0625f;
    }
}

static float est_mv_bits_v12(int32_t dx, int32_t dy, int32_t tdx, int32_t tdy)
{
    int32_t d0, ex, ey, dt, dm, bl;
    if (dx == 0 && dy == 0) return 0.4f;
    if (dx == tdx && dy == tdy) return 2.0f;
    d0 = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
    ex = dx - tdx; if (ex < 0) ex = -ex;
    ey = dy - tdy; if (ey < 0) ey = -ey;
    dt = ex + ey;
    dm = (dt < d0) ? dt : d0;
    bl = 31 - hz_clz32((uint32_t)(dm + 1));
    return 4.8f + 2.0f * (float)bl;
}

/* Experimental rate proxy, not an exact simulation of the range coder.
 * Context = sub-band and FP16 scale bin. Positive pseudocounts and bounded
 * rescaling prevent zero probabilities/overflow. State belongs to one plane
 * encode call; only emitted AC magnitudes from earlier tiles train it.
 * The snapshot of costs is frozen during candidate trials and reconstruction
 * of one tile, so candidate evaluation cannot train or perturb the model. */
#if HZ_EXPERIMENT_RD_CONTEXT
typedef struct {
    uint32_t count[4][4][5];
    uint32_t total[4][4];
} RdMagModel;

static unsigned int rd_scale_bin(uint16_t sc)
{
    int e = (int)((sc >> 10) & 31u) - 13;
    if (e < 0) return 0u;
    if (e < 2) return 1u;
    if (e < 4) return 2u;
    return 3u;
}

static void rd_model_init(RdMagModel *model)
{
    unsigned int b, c, m;
    for (b = 0u; b < 4u; ++b) {
        for (c = 0u; c < 4u; ++c) {
            model->count[b][c][0] = 16u << b;
            model->count[b][c][1] = 8u;
            model->count[b][c][2] = 4u;
            model->count[b][c][3] = 2u;
            model->count[b][c][4] = 1u;
            model->total[b][c] = 0u;
            for (m = 0u; m < 5u; ++m) model->total[b][c] += model->count[b][c][m];
        }
    }
}

static void rd_model_rates(const RdMagModel *model, float rates[4][4][5])
{
    unsigned int b, c, m;
    for (b = 0u; b < 4u; ++b) {
        for (c = 0u; c < 4u; ++c) {
            for (m = 0u; m < 5u; ++m) {
                /* Sign is a bypass bit only for a nonzero magnitude. */
                rates[b][c][m] = log2f((float)model->total[b][c] /
                    (float)model->count[b][c][m]) + (m != 0u ? 1.0f : 0.0f);
            }
        }
    }
}

static void rd_model_observe(RdMagModel *model, unsigned int band, uint16_t scale, unsigned int mag)
{
    unsigned int c = rd_scale_bin(scale), m;
    model->count[band][c][mag]++;
    model->total[band][c]++;
    if (model->total[band][c] >= 4096u) {
        model->total[band][c] = 0u;
        for (m = 0u; m < 5u; ++m) {
            model->count[band][c][m] = (model->count[band][c][m] + 1u) >> 1;
            model->total[band][c] += model->count[band][c][m];
        }
    }
}
#define HZ_RD_RATE_PTR(b, scale) rd_rates[(b)][rd_scale_bin(scale)]
#else
#define HZ_RD_RATE_PTR(b, scale) NULL
#endif

static int quant_rd9_mag(
    float val, float sc, float lam, float r0_base, float r_nz_bias,
    const float *rates, float *out_err, float *out_bits)
{
    float a = mv_fabsf(val);
    float best_e = a * a;
#if HZ_EXPERIMENT_RD_CONTEXT
    float best_r = rates[0];
#else
    float best_r = r0_base;
#endif
    float best_j = best_e + lam * best_r;
    int best_m = 0;
    float d1, e1, r1, j1;
    float d2, e2, r2, j2;
    float d3, e3, r3, j3;
    float d4, e4, r4, j4;

#if HZ_EXPERIMENT_RD_CONTEXT
    (void)r0_base;
    (void)r_nz_bias;
    r1 = rates[1]; r2 = rates[2]; r3 = rates[3]; r4 = rates[4];
#else
    (void)rates;
    r1 = 2.35f + r_nz_bias; r2 = 3.55f + r_nz_bias;
    r3 = 4.45f + r_nz_bias; r4 = 5.15f + r_nz_bias;
#endif
    d1 = a - 1.0f * sc;  e1 = d1 * d1; j1 = e1 + lam * r1;
    if (j1 < best_j) { best_j = j1; best_e = e1; best_r = r1; best_m = 1; }

    d2 = a - 2.35f * sc; e2 = d2 * d2; j2 = e2 + lam * r2;
    if (j2 < best_j) { best_j = j2; best_e = e2; best_r = r2; best_m = 2; }

    d3 = a - 4.25f * sc; e3 = d3 * d3; j3 = e3 + lam * r3;
    if (j3 < best_j) { best_j = j3; best_e = e3; best_r = r3; best_m = 3; }

    d4 = a - 7.0f * sc;  e4 = d4 * d4; j4 = e4 + lam * r4;
    if (j4 < best_j) { best_j = j4; best_e = e4; best_r = r4; best_m = 4; }

    *out_err = best_e;
    *out_bits = best_r;
    return best_m;
}

/* ============================================================================
 * 3. Mode V12/V20 8-bit ME, Encode, Decode
 * ============================================================================ */

/* Experimental half-pixel profile. Coordinates are in half-pixels of
 * the current plane, with legal components [-32,30] ([-16,+15] pixels).
 * Floor division is explicit: C integer division would truncate negatives.
 * Bilinear interpolation rounds once to nearest integer, with ties upward.
 * Each source tap is independently edge-replicated before interpolation. */
static int32_t half_floor_i32(int32_t value)
{
    return value >= 0 ? value / 2 : -((-value + 1) / 2);
}

static uint8_t half_bilinear_u8(uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                                uint32_t fx, uint32_t fy)
{
    return (uint8_t)((a * (2u - fx) * (2u - fy) + b * fx * (2u - fy) +
                      c * (2u - fx) * fy + d * fx * fy + 2u) >> 2);
}

static uint8_t mv_predict_u8(const uint8_t *ref, uint32_t W, uint32_t H,
                            int32_t x, int32_t y, int32_t dx, int32_t dy,
                            int half_pixel)
{
    int32_t x0, y0, x1, y1;
    uint32_t fx, fy;
    if (!half_pixel) {
        x0 = hz_clamp_i32(x + dx, 0, (int32_t)W - 1);
        y0 = hz_clamp_i32(y + dy, 0, (int32_t)H - 1);
        return ref[(size_t)y0 * (size_t)W + (size_t)x0];
    }
    x0 = half_floor_i32(dx);
    y0 = half_floor_i32(dy);
    fx = (uint32_t)(dx - 2 * x0);
    fy = (uint32_t)(dy - 2 * y0);
    x0 += x;
    y0 += y;
    x1 = hz_clamp_i32(x0 + 1, 0, (int32_t)W - 1);
    y1 = hz_clamp_i32(y0 + 1, 0, (int32_t)H - 1);
    x0 = hz_clamp_i32(x0, 0, (int32_t)W - 1);
    y0 = hz_clamp_i32(y0, 0, (int32_t)H - 1);
    return half_bilinear_u8(ref[(size_t)y0 * W + (size_t)x0],
                            ref[(size_t)y0 * W + (size_t)x1],
                            ref[(size_t)y1 * W + (size_t)x0],
                            ref[(size_t)y1 * W + (size_t)x1], fx, fy);
}

static int half_vectors_valid(const int8_t *dx, const int8_t *dy, uint32_t nt)
{
    uint32_t i;
    if (!dx || !dy) return 0;
    for (i = 0u; i < nt; ++i) {
        if (dx[i] < -32 || dx[i] > 30 || dy[i] < -32 || dy[i] > 30) return 0;
    }
    return 1;
}

static uint8_t half_patch_predict_u8(const uint8_t ref[48 * 48],
                                    int32_t ry, int32_t rx, int32_t dx, int32_t dy)
{
    int32_t ix = half_floor_i32(dx), iy = half_floor_i32(dy);
    uint32_t fx = (uint32_t)(dx - 2 * ix), fy = (uint32_t)(dy - 2 * iy);
    const uint8_t *tap = ref + (iy + 16 + ry) * 48 + ix + 16 + rx;
    return half_bilinear_u8(tap[0], tap[1], tap[48], tap[49], fx, fy);
}

static int32_t eval_mv_half_sse_u8_patch(const uint8_t ref[48 * 48],
                                        const uint8_t cur_blk[256], int32_t dx, int32_t dy)
{
    int32_t total = 0, ry, rx;
    for (ry = 0; ry < 16; ++ry) {
        for (rx = 0; rx < 16; ++rx) {
            int32_t d = (int32_t)cur_blk[ry * 16 + rx] -
                        (int32_t)half_patch_predict_u8(ref, ry, rx, dx, dy);
            total += d * d;
        }
    }
    return total;
}

static int32_t eval_mv_sse_u8_patch(const uint8_t ref[48 * 48], const uint8_t cur_blk[256], int32_t oy, int32_t ox)
{
    int32_t tot = 0;
    int32_t ry, rx;
    for (ry = 0; ry < 16; ++ry) {
        const uint8_t *rp = ref + (oy + ry) * 48 + ox;
        const uint8_t *cp = cur_blk + ry * 16;
        for (rx = 0; rx < 16; ++rx) {
            int32_t d = (int32_t)cp[rx] - (int32_t)rp[rx];
            tot += d * d;
        }
    }
    return tot;
}

static int mv_me_plane_u8(
    const uint8_t *cur, const uint8_t *prev_recon,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    int8_t *mv_dx_out, int8_t *mv_dy_out, uint32_t *mc_sad_out,
    uint32_t W, uint32_t H, float lam_mv, int has_prev_mv, int n_threads, int half_pixel)
{
    uint32_t nx, ny, nt, tid;
    uint8_t ref[48 * 48];
    uint8_t cur_blk[256];
    (void)n_threads;

    if (!cur || !prev_recon || !mv_dx_out || !mv_dy_out || !mc_sad_out ||
        W == 0u || H == 0u || (W & 15u) != 0u || (H & 15u) != 0u) {
        return HZ_ERR_PARAM;
    }
    if (half_pixel && (W > (uint32_t)INT32_MAX - 32u || H > (uint32_t)INT32_MAX - 32u ||
        (W >> 4) > UINT32_MAX / (H >> 4))) return HZ_ERR_PARAM;

    nx = W >> 4;
    ny = H >> 4;
    nt = nx * ny;
    if (half_pixel && has_prev_mv && !half_vectors_valid(prev_mv_dx, prev_mv_dy, nt)) {
        return HZ_ERR_PARAM;
    }

    for (tid = 0u; tid < nt; ++tid) {
        int32_t ty = (int32_t)(tid / nx);
        int32_t tx = (int32_t)(tid - (uint32_t)ty * nx);
        int32_t x0 = tx << 4;
        int32_t y0 = ty << 4;
        int32_t sy, sx, ry, rx, oy, ox, pass, ry_o, rx_o;
        int32_t tdx, tdy, best_dx = 0, best_dy = 0, c0x, c0y, tot_sad = 0;
        float best_cost = 1e30f;

        for (sy = 0; sy < 48; ++sy) {
            int32_t gy = hz_clamp_i32(y0 - 16 + sy, 0, (int32_t)H - 1);
            const uint8_t *row_p = prev_recon + (size_t)gy * (size_t)W;
            uint8_t *dst_r = ref + sy * 48;
            for (sx = 0; sx < 48; ++sx) {
                int32_t gx = hz_clamp_i32(x0 - 16 + sx, 0, (int32_t)W - 1);
                dst_r[sx] = row_p[gx];
            }
        }
        for (ry = 0; ry < 16; ++ry) {
            memcpy(cur_blk + ry * 16, cur + (size_t)(y0 + ry) * (size_t)W + (size_t)x0, 16u);
        }

        tdx = has_prev_mv ? (int32_t)prev_mv_dx[tid] : 0;
        tdy = has_prev_mv ? (int32_t)prev_mv_dy[tid] : 0;

        for (oy = 0; oy < 32; oy += 2) {
            int32_t dy = oy - 16;
            for (ox = 0; ox < 32; ox += 2) {
                int32_t dx = ox - 16;
                int32_t tot_sse = eval_mv_sse_u8_patch(ref, cur_blk, oy, ox);
                float cost = (float)tot_sse + lam_mv * est_mv_bits_v12(half_pixel ? dx * 2 : dx, half_pixel ? dy * 2 : dy, tdx, tdy);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }

        c0x = best_dx;
        c0y = best_dy;
        for (pass = 0; pass < 3; ++pass) {
            int32_t cx = (pass == 0) ? c0x : ((pass == 1) ? 0 : (half_pixel ? half_floor_i32(tdx) : tdx));
            int32_t cy = (pass == 0) ? c0y : ((pass == 1) ? 0 : (half_pixel ? half_floor_i32(tdy) : tdy));
            if (pass == 2 && tdx == 0 && tdy == 0) continue;
            for (ry_o = -2; ry_o <= 2; ++ry_o) {
                int32_t dy = cy + ry_o;
                if (dy < -16 || dy > 15) continue;
                for (rx_o = -2; rx_o <= 2; ++rx_o) {
                    int32_t dx = cx + rx_o;
                    int32_t tot_sse;
                    float cost;
                    if (dx < -16 || dx > 15) continue;
                    tot_sse = eval_mv_sse_u8_patch(ref, cur_blk, dy + 16, dx + 16);
                    cost = (float)tot_sse + lam_mv * est_mv_bits_v12(half_pixel ? dx * 2 : dx, half_pixel ? dy * 2 : dy, tdx, tdy);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }
        }

        if (half_pixel) {
            int32_t anchor_x = 2 * best_dx, anchor_y = 2 * best_dy;
            best_dx = anchor_x;
            best_dy = anchor_y;
            /* Eight half-grid neighbors of the integer winner. Strict <
             * retains the integer candidate and traversal order on ties. */
            for (ry_o = -1; ry_o <= 1; ++ry_o) {
                for (rx_o = -1; rx_o <= 1; ++rx_o) {
                    int32_t hx = anchor_x + rx_o, hy = anchor_y + ry_o;
                    float cost;
                    if ((rx_o == 0 && ry_o == 0) || hx < -32 || hx > 30 || hy < -32 || hy > 30) continue;
                    cost = (float)eval_mv_half_sse_u8_patch(ref, cur_blk, hx, hy) +
                           lam_mv * est_mv_bits_v12(hx, hy, tdx, tdy);
                    if (cost < best_cost) { best_cost = cost; best_dx = hx; best_dy = hy; }
                }
            }
            for (ry = 0; ry < 16; ++ry) {
                for (rx = 0; rx < 16; ++rx) {
                    int32_t d = (int32_t)cur_blk[ry * 16 + rx] -
                                (int32_t)half_patch_predict_u8(ref, ry, rx, best_dx, best_dy);
                    tot_sad += d < 0 ? -d : d;
                }
            }
        } else {
            for (ry = 0; ry < 16; ++ry) {
                const uint8_t *bp = ref + (best_dy + 16 + ry) * 48 + (best_dx + 16);
                const uint8_t *cp = cur_blk + ry * 16;
                for (rx = 0; rx < 16; ++rx) {
                    int32_t d = (int32_t)cp[rx] - (int32_t)bp[rx];
                    tot_sad += (d < 0) ? -d : d;
                }
            }
        }

        mv_dx_out[tid] = (int8_t)best_dx;
        mv_dy_out[tid] = (int8_t)best_dy;
        mc_sad_out[tid] = (uint32_t)tot_sad;
    }
    return HZ_OK;
}

int hzv_mv12_me_plane_u8(
    const uint8_t *cur, const uint8_t *prev_recon,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    int8_t *mv_dx_out, int8_t *mv_dy_out, uint32_t *mc_sad_out,
    uint32_t W, uint32_t H, float lam_mv, int has_prev_mv, int n_threads)
{
    return mv_me_plane_u8(cur, prev_recon, prev_mv_dx, prev_mv_dy, mv_dx_out, mv_dy_out, mc_sad_out, W, H, lam_mv, has_prev_mv, n_threads, 0);
}

int hzv_mv_half_me_plane_u8(
    const uint8_t *cur, const uint8_t *prev_recon,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    int8_t *mv_dx_out, int8_t *mv_dy_out, uint32_t *mc_sad_out,
    uint32_t W, uint32_t H, float lam_mv, int has_prev_mv, int n_threads)
{
    return mv_me_plane_u8(cur, prev_recon, prev_mv_dx, prev_mv_dy, mv_dx_out, mv_dy_out, mc_sad_out, W, H, lam_mv, has_prev_mv, n_threads, 1);
}

static int mv_encode_plane_u8(
    const uint8_t *cur, const uint8_t *prev_recon,
    const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    uint8_t *tiers_out, int8_t *mv_dx_out, int8_t *mv_dy_out,
    int16_t *dc_q_out, uint8_t *sb_mask_out, uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out, uint8_t *recon_out,
    uint32_t W, uint32_t H, float lam, int is_pframe, int has_prev_mv, int n_threads, int half_pixel)
{
    uint32_t nx, ny, nt, tid;
    float sqrt_lam;
#if HZ_EXPERIMENT_RD_CONTEXT
    RdMagModel rd_model;
    float rd_rates[4][4][5];
    rd_model_init(&rd_model);
#endif
    (void)n_threads;

    if (!cur || !tiers_out || !mv_dx_out || !mv_dy_out || !dc_q_out || !sb_mask_out ||
        !scales_fp16_out || !ac_sym_out || !recon_out ||
        W == 0u || H == 0u || (W & 15u) != 0u || (H & 15u) != 0u) {
        return HZ_ERR_PARAM;
    }
    if (is_pframe && (!prev_recon || !mv_dx_in || !mv_dy_in)) {
        return HZ_ERR_PARAM;
    }

    if (half_pixel && (W > (uint32_t)INT32_MAX - 32u || H > (uint32_t)INT32_MAX - 32u ||
        (W >> 4) > UINT32_MAX / (H >> 4))) return HZ_ERR_PARAM;

    nx = W >> 4;
    ny = H >> 4;
    nt = nx * ny;
    if (half_pixel && is_pframe &&
        (!half_vectors_valid(mv_dx_in, mv_dy_in, nt) ||
         (has_prev_mv && !half_vectors_valid(prev_mv_dx, prev_mv_dy, nt)))) return HZ_ERR_PARAM;
    sqrt_lam = sqrtf(mv_fmaxf(lam, 1e-4f));

    for (tid = 0u; tid < nt; ++tid) {
        int32_t ty = (int32_t)(tid / nx);
        int32_t tx = (int32_t)(tid - (uint32_t)ty * nx);
        int32_t x0 = tx << 4;
        int32_t y0 = ty << 4;
        int32_t dx  = is_pframe ? (int32_t)mv_dx_in[tid] : 0;
        int32_t dy  = is_pframe ? (int32_t)mv_dy_in[tid] : 0;
        int32_t tdx = (is_pframe && has_prev_mv) ? (int32_t)prev_mv_dx[tid] : 0;
        int32_t tdy = (is_pframe && has_prev_mv) ? (int32_t)prev_mv_dy[tid] : 0;
        float w[256], lane_sse_z[32], lane_sse_m[32], lane_ac[32];
        float sse_zero, sse_mv, dc_w, dc_rec, dc_err, ac_tot_e, r_mv, r_dc;
        float J_T0, J_T1, J_T2, tot_ac_gain = 0.0f, J_AC, best_J;
        int32_t qdc, aqdc, lane, i, b, tier, ry, rx, k;
        uint32_t sb_mask = 0u;
        uint16_t best_hs[4] = { 0u, 0u, 0u, 0u };
#if HZ_EXPERIMENT_RD_CONTEXT
        rd_model_rates(&rd_model, rd_rates);
#endif

        for (lane = 0; lane < 32; ++lane) {
            int32_t lry = lane >> 1;
            int32_t rx0 = (lane & 1) << 3;
            int32_t gy_cur = y0 + lry;
            float sz = 0.0f, sm = 0.0f;
            for (i = 0; i < 8; ++i) {
                int32_t gx_cur = x0 + rx0 + i;
                float c_val = (float)cur[(size_t)gy_cur * (size_t)W + (size_t)gx_cur];
                float p_val = 128.0f;
                float res;
                if (is_pframe) {
                    float p0_val = (float)prev_recon[(size_t)gy_cur * (size_t)W + (size_t)gx_cur];
                    float dz = c_val - p0_val;
                    sz = fmaf(dz, dz, sz);
                    p_val = (float)mv_predict_u8(prev_recon, W, H, gx_cur, gy_cur, dx, dy, half_pixel);
                }
                res = c_val - p_val;
                w[(lane << 3) | i] = res;
                sm = fmaf(res, res, sm);
            }
            lane_sse_z[lane] = sz;
            lane_sse_m[lane] = sm;
        }

        sse_zero = reduce_sum_warp32(lane_sse_z);
        sse_mv   = reduce_sum_warp32(lane_sse_m);

        fwht256_scalar_inplace(w);

        dc_w = w[0];
        qdc = hz_clamp_i32(hz_rint_f32_to_i32(dc_w), -32767, 32767);
        dc_rec = (float)qdc;
        dc_err = (dc_w - dc_rec) * (dc_w - dc_rec);

        for (lane = 0; lane < 32; ++lane) {
            float e = 0.0f;
            for (i = 0; i < 8; ++i) {
                int32_t idx = (lane << 3) | i;
                if (idx != 0) e = fmaf(w[idx], w[idx], e);
            }
            lane_ac[lane] = e;
        }
        ac_tot_e = reduce_sum_warp32(lane_ac);

        r_mv = is_pframe ? est_mv_bits_v12(dx, dy, tdx, tdy) : 0.0f;
        aqdc = (qdc < 0) ? -qdc : qdc;
        r_dc = (qdc == 0) ? 0.8f : (2.2f + 1.8f * (float)(31 - hz_clz32((uint32_t)(aqdc + 1))));

        J_T0 = is_pframe ? (sse_zero + lam * 0.7f) : 1e30f;
        J_T1 = is_pframe ? (sse_mv + lam * (1.8f + r_mv)) : 1e30f;
        J_T2 = (dc_err + ac_tot_e) + lam * ((is_pframe ? 2.6f : 1.2f) + r_mv + r_dc);

        for (b = 0; b < 4; ++b) {
            float lane_be[32];
            float band_m = 0.0f, band_e;
            float sb_ovh, r0_b, r_nz_bias;
            for (lane = 0; lane < 32; ++lane) {
                int32_t lry = lane >> 1;
                int32_t rx0 = (lane & 1) << 3;
                int su = seq_4b(lry);
                float el = 0.0f;
                for (i = 0; i < 8; ++i) {
                    int sv = seq_4b(rx0 + i);
                    if (band_from_seq(su, sv) == b) {
                        float val = w[(lane << 3) | i];
                        float av = mv_fabsf(val);
                        el = fmaf(val, val, el);
                        if (av > band_m) band_m = av;
                    }
                }
                lane_be[lane] = el;
            }
            band_e = reduce_sum_warp32(lane_be);

            sb_ovh    = (b == 0) ? 7.5f  : ((b == 1) ? 9.5f  : ((b == 2) ? 12.0f : 15.0f));
            r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
            r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));

            if (band_e > lam * sb_ovh && band_m >= 0.35f) {
                float best_jb = band_e;
                uint16_t best_h = 0u;
                int ci;

                for (ci = 0; ci < 4; ++ci) {
                    float c_sc, sc, se, rb, jb;
                    uint16_t h16;
                    float lane_se[32], lane_rb[32];
                    int any_nz = 0;

                    if (ci == 0)      c_sc = mv_fmaxf(band_m / 7.0f, 0.25f);
                    else if (ci == 1) c_sc = mv_fmaxf(band_m / 4.25f, 0.25f);
                    else if (ci == 2) c_sc = mv_fmaxf(sqrt_lam * 1.45f, band_m / 7.5f);
                    else              c_sc = mv_fmaxf(sqrt_lam * 2.30f, band_m / 7.5f);

                    h16 = hz_f32_to_f16_rne(c_sc);
                    if (h16 < 0x7BA0u) h16 = (uint16_t)((h16 + 0x0020u) & 0xFFC0u);
                    sc = hz_f16_to_f32(h16);
                    if (sc <= 0.0f) continue;

                    for (lane = 0; lane < 32; ++lane) {
                        int32_t lry = lane >> 1;
                        int32_t rx0 = (lane & 1) << 3;
                        int su = seq_4b(lry);
                        float se_l = 0.0f, rb_l = 0.0f;
                        for (i = 0; i < 8; ++i) {
                            int sv = seq_4b(rx0 + i);
                            if (band_from_seq(su, sv) == b) {
                                float ee, rr;
                                int mg = quant_rd9_mag(w[(lane << 3) | i], sc, lam, r0_b, r_nz_bias, HZ_RD_RATE_PTR(b, h16), &ee, &rr);
                                se_l += ee;
                                rb_l += rr;
                                if (mg > 0) any_nz = 1;
                            }
                        }
                        lane_se[lane] = se_l;
                        lane_rb[lane] = rb_l;
                    }
                    if (!any_nz) continue;
                    se = reduce_sum_warp32(lane_se);
                    rb = reduce_sum_warp32(lane_rb);
                    jb = se + lam * (rb + sb_ovh);
                    if (jb < best_jb) {
                        best_jb = jb;
                        best_h = h16;
                    }
                }

                if (best_h != 0u && best_jb < band_e) {
                    sb_mask |= (1u << (unsigned int)b);
                    tot_ac_gain += (band_e - best_jb);
                    best_hs[b] = best_h;
                }
            }
        }

        J_AC = (sb_mask != 0u) ? (J_T2 - tot_ac_gain + lam * 1.4f) : 1e30f;

        tier = 2;
        best_J = J_T2;
        if (J_T0 < best_J) { best_J = J_T0; tier = 0; }
        if (J_T1 < best_J) { best_J = J_T1; tier = 1; }
        if (J_AC < best_J) {
            if (sb_mask & 8u)      tier = 5;
            else if (sb_mask & 4u) tier = 4;
            else                   tier = 3;
        }

        if (tier < 3) {
            sb_mask = 0u;
            best_hs[0] = best_hs[1] = best_hs[2] = best_hs[3] = 0u;
        }

        tiers_out[tid] = (uint8_t)tier;
        mv_dx_out[tid] = (int8_t)((tier == 0 || !is_pframe) ? 0 : dx);
        mv_dy_out[tid] = (int8_t)((tier == 0 || !is_pframe) ? 0 : dy);
        dc_q_out[tid]  = (int16_t)((tier < 2) ? 0 : qdc);
        sb_mask_out[tid] = (uint8_t)sb_mask;
        scales_fp16_out[(size_t)tid * 4u + 0u] = best_hs[0];
        scales_fp16_out[(size_t)tid * 4u + 1u] = best_hs[1];
        scales_fp16_out[(size_t)tid * 4u + 2u] = best_hs[2];
        scales_fp16_out[(size_t)tid * 4u + 3u] = best_hs[3];

        if (tier == 0) {
            for (ry = 0; ry < 16; ++ry) {
                size_t ro = (size_t)(y0 + ry) * (size_t)W + (size_t)x0;
                memcpy(recon_out + ro, prev_recon + ro, 16u);
            }
            continue;
        }
        if (tier == 1) {
            for (ry = 0; ry < 16; ++ry) {
                int32_t gy_cur = y0 + ry;
                for (rx = 0; rx < 16; ++rx) {
                    int32_t gx_cur = x0 + rx;
                    recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] =
                        mv_predict_u8(prev_recon, W, H, gx_cur, gy_cur, dx, dy, half_pixel);
                }
            }
            continue;
        }

        if (tier == 2) {
            w[0] = dc_rec;
            for (k = 1; k < 256; ++k) w[k] = 0.0f;
        } else {
            uint8_t *sym_ptr = ac_sym_out + (size_t)tid * 256u;
            float scs[4];
            scs[0] = hz_f16_to_f32(best_hs[0]);
            scs[1] = hz_f16_to_f32(best_hs[1]);
            scs[2] = hz_f16_to_f32(best_hs[2]);
            scs[3] = hz_f16_to_f32(best_hs[3]);
            w[0] = dc_rec;
            sym_ptr[0] = 0u;
            for (ry = 0; ry < 16; ++ry) {
                int su = seq_4b(ry);
                for (rx = 0; rx < 16; ++rx) {
                    int32_t idx = (ry << 4) | rx;
                    int sv, bb;
                    if (idx == 0) continue;
                    sv = seq_4b(rx);
                    bb = band_from_seq(su, sv);
                    if ((sb_mask >> (unsigned int)bb) & 1u) {
                        float r0_b      = (bb == 0) ? 0.35f : ((bb == 1) ? 0.22f : ((bb == 2) ? 0.12f : 0.06f));
                        float r_nz_bias = (bb == 0) ? 0.25f : ((bb == 1) ? 0.70f : ((bb == 2) ? 1.35f : 2.00f));
                        float ee, rr;
                        int mg = quant_rd9_mag(w[idx], scs[bb], lam, r0_b, r_nz_bias, HZ_RD_RATE_PTR(bb, best_hs[bb]), &ee, &rr);
                        uint32_t sgn = (w[idx] < 0.0f) ? 1u : 0u;
                        uint8_t sym = (mg == 0) ? 0u : (uint8_t)((uint32_t)mg | (sgn << 3));
                        sym_ptr[idx] = sym;
#if HZ_EXPERIMENT_RD_CONTEXT
                        rd_model_observe(&rd_model, (unsigned int)bb, best_hs[bb], (unsigned int)mg);
#endif
                        w[idx] = (mg == 0) ? 0.0f : ((sgn ? -1.0f : 1.0f) * g_dz9_mag[mg] * scs[bb]);
                    } else {
                        sym_ptr[idx] = 0u;
                        w[idx] = 0.0f;
                    }
                }
            }
        }

        fwht256_scalar_inplace(w);
        for (ry = 0; ry < 16; ++ry) {
            int32_t gy_cur = y0 + ry;
            for (rx = 0; rx < 16; ++rx) {
                int32_t gx_cur = x0 + rx;
                float base = 128.0f;
                if (is_pframe) {
                    base = (float)mv_predict_u8(prev_recon, W, H, gx_cur, gy_cur, dx, dy, half_pixel);
                }
                recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = mv_clamp_u8_rn(base + w[(ry << 4) | rx]);
            }
        }
    }
    return HZ_OK;
}

int hzv_mv12_encode_plane_u8(
    const uint8_t *cur, const uint8_t *prev_recon,
    const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    uint8_t *tiers_out, int8_t *mv_dx_out, int8_t *mv_dy_out,
    int16_t *dc_q_out, uint8_t *sb_mask_out, uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out, uint8_t *recon_out,
    uint32_t W, uint32_t H, float lam, int is_pframe, int has_prev_mv, int n_threads)
{
    return mv_encode_plane_u8(cur, prev_recon, mv_dx_in, mv_dy_in, prev_mv_dx, prev_mv_dy, tiers_out, mv_dx_out, mv_dy_out, dc_q_out, sb_mask_out, scales_fp16_out, ac_sym_out, recon_out, W, H, lam, is_pframe, has_prev_mv, n_threads, 0);
}

int hzv_mv_half_encode_plane_u8(
    const uint8_t *cur, const uint8_t *prev_recon,
    const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    uint8_t *tiers_out, int8_t *mv_dx_out, int8_t *mv_dy_out,
    int16_t *dc_q_out, uint8_t *sb_mask_out, uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out, uint8_t *recon_out,
    uint32_t W, uint32_t H, float lam, int is_pframe, int has_prev_mv, int n_threads)
{
    return mv_encode_plane_u8(cur, prev_recon, mv_dx_in, mv_dy_in, prev_mv_dx, prev_mv_dy, tiers_out, mv_dx_out, mv_dy_out, dc_q_out, sb_mask_out, scales_fp16_out, ac_sym_out, recon_out, W, H, lam, is_pframe, has_prev_mv, n_threads, 1);
}

static int mv_decode_plane_u8(
    const uint8_t *tiers, const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int16_t *dc_q_in, const uint8_t *sb_mask_in,
    const uint16_t *scales_fp16_in, const uint8_t *ac_sym_in,
    const uint8_t *prev_recon, uint8_t *recon_out,
    uint32_t W, uint32_t H, int is_pframe, int n_threads, int half_pixel)
{
    uint32_t nx, ny, nt, tid;
    (void)n_threads;

    if (!tiers || !dc_q_in || !sb_mask_in || !recon_out ||
        W == 0u || H == 0u || (W & 15u) != 0u || (H & 15u) != 0u) {
        return HZ_ERR_PARAM;
    }
    if (is_pframe && (!prev_recon || !mv_dx_in || !mv_dy_in)) {
        return HZ_ERR_PARAM;
    }

    if (half_pixel && (W > (uint32_t)INT32_MAX - 32u || H > (uint32_t)INT32_MAX - 32u ||
        (W >> 4) > UINT32_MAX / (H >> 4))) return HZ_ERR_PARAM;

    nx = W >> 4;
    ny = H >> 4;
    nt = nx * ny;
    if (half_pixel && is_pframe && !half_vectors_valid(mv_dx_in, mv_dy_in, nt)) return HZ_ERR_FORMAT;

    for (tid = 0u; tid < nt; ++tid) {
        int32_t ty = (int32_t)(tid / nx);
        int32_t tx = (int32_t)(tid - (uint32_t)ty * nx);
        int32_t x0 = tx << 4;
        int32_t y0 = ty << 4;
        int32_t tier = (int32_t)tiers[tid];
        int32_t dx, dy, ry, rx, k;
        float dc_rec;
        float w[256];

        if (tier == 0) {
            for (ry = 0; ry < 16; ++ry) {
                size_t ro = (size_t)(y0 + ry) * (size_t)W + (size_t)x0;
                if (is_pframe) memcpy(recon_out + ro, prev_recon + ro, 16u);
                else           memset(recon_out + ro, 128, 16u);
            }
            continue;
        }

        dx = is_pframe ? (int32_t)mv_dx_in[tid] : 0;
        dy = is_pframe ? (int32_t)mv_dy_in[tid] : 0;

        if (tier == 1) {
            for (ry = 0; ry < 16; ++ry) {
                int32_t gy_cur = y0 + ry;
                for (rx = 0; rx < 16; ++rx) {
                    int32_t gx_cur = x0 + rx;
                    if (is_pframe) {
                        recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] =
                            mv_predict_u8(prev_recon, W, H, gx_cur, gy_cur, dx, dy, half_pixel);
                    } else {
                        recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = 128u;
                    }
                }
            }
            continue;
        }

        dc_rec = (float)dc_q_in[tid];
        if (tier == 2) {
            w[0] = dc_rec;
            for (k = 1; k < 256; ++k) w[k] = 0.0f;
        } else {
            uint32_t sb_mask = (uint32_t)sb_mask_in[tid];
            float scs[4];
            const uint8_t *sym_ptr = ac_sym_in + (size_t)tid * 256u;
            scs[0] = (sb_mask & 1u) ? hz_f16_to_f32(scales_fp16_in[(size_t)tid * 4u + 0u]) : 0.0f;
            scs[1] = (sb_mask & 2u) ? hz_f16_to_f32(scales_fp16_in[(size_t)tid * 4u + 1u]) : 0.0f;
            scs[2] = (sb_mask & 4u) ? hz_f16_to_f32(scales_fp16_in[(size_t)tid * 4u + 2u]) : 0.0f;
            scs[3] = (sb_mask & 8u) ? hz_f16_to_f32(scales_fp16_in[(size_t)tid * 4u + 3u]) : 0.0f;

            w[0] = dc_rec;
            for (ry = 0; ry < 16; ++ry) {
                int su = seq_4b(ry);
                for (rx = 0; rx < 16; ++rx) {
                    int32_t idx = (ry << 4) | rx;
                    int sv, bb;
                    if (idx == 0) continue;
                    sv = seq_4b(rx);
                    bb = band_from_seq(su, sv);
                    if ((sb_mask >> (unsigned int)bb) & 1u) {
                        uint8_t sym = sym_ptr[idx];
                        int mg = (int)(sym & 7u);
                        if (mg == 0) {
                            w[idx] = 0.0f;
                        } else {
                            int sgn = (int)((sym >> 3) & 1u);
                            if (mg > 4) mg = 4;
                            w[idx] = (sgn ? -1.0f : 1.0f) * g_dz9_mag[mg] * scs[bb];
                        }
                    } else {
                        w[idx] = 0.0f;
                    }
                }
            }
        }

        fwht256_scalar_inplace(w);
        for (ry = 0; ry < 16; ++ry) {
            int32_t gy_cur = y0 + ry;
            for (rx = 0; rx < 16; ++rx) {
                int32_t gx_cur = x0 + rx;
                float base = 128.0f;
                if (is_pframe) {
                    base = (float)mv_predict_u8(prev_recon, W, H, gx_cur, gy_cur, dx, dy, half_pixel);
                }
                recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = mv_clamp_u8_rn(base + w[(ry << 4) | rx]);
            }
        }
    }
    return HZ_OK;
}

int hzv_mv12_decode_plane_u8(
    const uint8_t *tiers, const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int16_t *dc_q_in, const uint8_t *sb_mask_in,
    const uint16_t *scales_fp16_in, const uint8_t *ac_sym_in,
    const uint8_t *prev_recon, uint8_t *recon_out,
    uint32_t W, uint32_t H, int is_pframe, int n_threads)
{
    return mv_decode_plane_u8(tiers, mv_dx_in, mv_dy_in, dc_q_in, sb_mask_in, scales_fp16_in, ac_sym_in, prev_recon, recon_out, W, H, is_pframe, n_threads, 0);
}

int hzv_mv_half_decode_plane_u8(
    const uint8_t *tiers, const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int16_t *dc_q_in, const uint8_t *sb_mask_in,
    const uint16_t *scales_fp16_in, const uint8_t *ac_sym_in,
    const uint8_t *prev_recon, uint8_t *recon_out,
    uint32_t W, uint32_t H, int is_pframe, int n_threads)
{
    return mv_decode_plane_u8(tiers, mv_dx_in, mv_dy_in, dc_q_in, sb_mask_in, scales_fp16_in, ac_sym_in, prev_recon, recon_out, W, H, is_pframe, n_threads, 1);
}

/* ============================================================================
 * 4. Mode V20 10-bit uint16_t ME, Encode, Decode
 * ============================================================================ */

static int32_t eval_mv_sse_u16_patch(const uint16_t ref[48 * 48], const uint16_t cur_blk[256], int32_t oy, int32_t ox)
{
    int32_t tot = 0;
    int32_t ry, rx;
    for (ry = 0; ry < 16; ++ry) {
        const uint16_t *rp = ref + (oy + ry) * 48 + ox;
        const uint16_t *cp = cur_blk + ry * 16;
        for (rx = 0; rx < 16; ++rx) {
            int32_t d = (int32_t)cp[rx] - (int32_t)rp[rx];
            tot += d * d;
        }
    }
    return tot;
}

int hzv_mv20_me_plane_u16(
    const uint16_t *cur, const uint16_t *prev_recon,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    int8_t *mv_dx_out, int8_t *mv_dy_out, uint32_t *mc_sad_out,
    uint32_t W, uint32_t H, float lam_mv, int has_prev_mv, int n_threads)
{
    uint32_t nx, ny, nt, tid;
    uint16_t ref[48 * 48];
    uint16_t cur_blk[256];
    (void)n_threads;

    if (!cur || !prev_recon || !mv_dx_out || !mv_dy_out || !mc_sad_out ||
        W == 0u || H == 0u || (W & 15u) != 0u || (H & 15u) != 0u) {
        return HZ_ERR_PARAM;
    }
    nx = W >> 4;
    ny = H >> 4;
    nt = nx * ny;

    for (tid = 0u; tid < nt; ++tid) {
        int32_t ty = (int32_t)(tid / nx);
        int32_t tx = (int32_t)(tid - (uint32_t)ty * nx);
        int32_t x0 = tx << 4;
        int32_t y0 = ty << 4;
        int32_t sy, sx, ry, rx, oy, ox, pass, ry_o, rx_o;
        int32_t tdx, tdy, best_dx = 0, best_dy = 0, c0x, c0y, tot_sad = 0;
        float best_cost = 1e30f;

        for (sy = 0; sy < 48; ++sy) {
            int32_t gy = hz_clamp_i32(y0 - 16 + sy, 0, (int32_t)H - 1);
            const uint16_t *row_p = prev_recon + (size_t)gy * (size_t)W;
            uint16_t *dst_r = ref + sy * 48;
            for (sx = 0; sx < 48; ++sx) {
                int32_t gx = hz_clamp_i32(x0 - 16 + sx, 0, (int32_t)W - 1);
                dst_r[sx] = row_p[gx];
            }
        }
        for (ry = 0; ry < 16; ++ry) {
            memcpy(cur_blk + ry * 16, cur + (size_t)(y0 + ry) * (size_t)W + (size_t)x0, 16u * sizeof(uint16_t));
        }

        tdx = has_prev_mv ? (int32_t)prev_mv_dx[tid] : 0;
        tdy = has_prev_mv ? (int32_t)prev_mv_dy[tid] : 0;

        for (oy = 0; oy < 32; oy += 2) {
            int32_t dy = oy - 16;
            for (ox = 0; ox < 32; ox += 2) {
                int32_t dx = ox - 16;
                int32_t tot_sse = eval_mv_sse_u16_patch(ref, cur_blk, oy, ox);
                float cost = (float)tot_sse + lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }

        c0x = best_dx;
        c0y = best_dy;
        for (pass = 0; pass < 3; ++pass) {
            int32_t cx = (pass == 0) ? c0x : ((pass == 1) ? 0 : tdx);
            int32_t cy = (pass == 0) ? c0y : ((pass == 1) ? 0 : tdy);
            if (pass == 2 && tdx == 0 && tdy == 0) continue;
            for (ry_o = -2; ry_o <= 2; ++ry_o) {
                int32_t dy = cy + ry_o;
                if (dy < -16 || dy > 15) continue;
                for (rx_o = -2; rx_o <= 2; ++rx_o) {
                    int32_t dx = cx + rx_o;
                    int32_t tot_sse;
                    float cost;
                    if (dx < -16 || dx > 15) continue;
                    tot_sse = eval_mv_sse_u16_patch(ref, cur_blk, dy + 16, dx + 16);
                    cost = (float)tot_sse + lam_mv * est_mv_bits_v12(dx, dy, tdx, tdy);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
            }
        }

        for (ry = 0; ry < 16; ++ry) {
            const uint16_t *bp = ref + (best_dy + 16 + ry) * 48 + (best_dx + 16);
            const uint16_t *cp = cur_blk + ry * 16;
            for (rx = 0; rx < 16; ++rx) {
                int32_t d = (int32_t)cp[rx] - (int32_t)bp[rx];
                tot_sad += (d < 0) ? -d : d;
            }
        }

        mv_dx_out[tid] = (int8_t)best_dx;
        mv_dy_out[tid] = (int8_t)best_dy;
        mc_sad_out[tid] = (uint32_t)tot_sad;
    }
    return HZ_OK;
}

int hzv_mv20_encode_plane_u16(
    const uint16_t *cur, const uint16_t *prev_recon,
    const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int8_t *prev_mv_dx, const int8_t *prev_mv_dy,
    uint8_t *tiers_out, int8_t *mv_dx_out, int8_t *mv_dy_out,
    int16_t *dc_q_out, uint8_t *sb_mask_out, uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out, uint16_t *recon_out,
    uint32_t W, uint32_t H, float lam, int is_pframe, int has_prev_mv,
    uint32_t bit_depth, int n_threads)
{
    uint32_t nx, ny, nt, tid;
    int32_t max_val;
    float mid_val, scale_amp, sqrt_lam, min_band_m, min_sc;
#if HZ_EXPERIMENT_RD_CONTEXT
    RdMagModel rd_model;
    float rd_rates[4][4][5];
    rd_model_init(&rd_model);
#endif
    (void)n_threads;

    if (!cur || !tiers_out || !mv_dx_out || !mv_dy_out || !dc_q_out || !sb_mask_out ||
        !scales_fp16_out || !ac_sym_out || !recon_out ||
        W == 0u || H == 0u || (W & 15u) != 0u || (H & 15u) != 0u) {
        return HZ_ERR_PARAM;
    }
    if (bit_depth < 8u || bit_depth > 12u) {
        return HZ_ERR_UNSUPPORTED;
    }
    if (is_pframe && (!prev_recon || !mv_dx_in || !mv_dy_in)) {
        return HZ_ERR_PARAM;
    }

    nx = W >> 4;
    ny = H >> 4;
    nt = nx * ny;
    max_val = (1 << bit_depth) - 1;
    mid_val = (float)(1 << (bit_depth - 1u));
    scale_amp = (float)(1 << (bit_depth - 8u));
    sqrt_lam = sqrtf(mv_fmaxf(lam, 1e-4f));
    min_band_m = 0.35f * scale_amp;
    min_sc = 0.25f * scale_amp;

    for (tid = 0u; tid < nt; ++tid) {
        int32_t ty = (int32_t)(tid / nx);
        int32_t tx = (int32_t)(tid - (uint32_t)ty * nx);
        int32_t x0 = tx << 4;
        int32_t y0 = ty << 4;
        int32_t dx  = is_pframe ? (int32_t)mv_dx_in[tid] : 0;
        int32_t dy  = is_pframe ? (int32_t)mv_dy_in[tid] : 0;
        int32_t tdx = (is_pframe && has_prev_mv) ? (int32_t)prev_mv_dx[tid] : 0;
        int32_t tdy = (is_pframe && has_prev_mv) ? (int32_t)prev_mv_dy[tid] : 0;
        float w[256], lane_sse_z[32], lane_sse_m[32], lane_ac[32];
        float sse_zero, sse_mv, dc_w, dc_rec, dc_err, ac_tot_e, r_mv, r_dc;
        float J_T0, J_T1, J_T2, tot_ac_gain = 0.0f, J_AC, best_J;
        int32_t qdc, aqdc, lane, i, b, tier, ry, rx, k;
        uint32_t sb_mask = 0u;
        uint16_t best_hs[4] = { 0u, 0u, 0u, 0u };
#if HZ_EXPERIMENT_RD_CONTEXT
        rd_model_rates(&rd_model, rd_rates);
#endif

        for (lane = 0; lane < 32; ++lane) {
            int32_t lry = lane >> 1;
            int32_t rx0 = (lane & 1) << 3;
            int32_t gy_cur = y0 + lry;
            int32_t gy_ref = hz_clamp_i32(gy_cur + dy, 0, (int32_t)H - 1);
            float sz = 0.0f, sm = 0.0f;
            for (i = 0; i < 8; ++i) {
                int32_t gx_cur = x0 + rx0 + i;
                float c_val = (float)cur[(size_t)gy_cur * (size_t)W + (size_t)gx_cur];
                float p_val = mid_val;
                float res;
                if (is_pframe) {
                    float p0_val = (float)prev_recon[(size_t)gy_cur * (size_t)W + (size_t)gx_cur];
                    float dz = c_val - p0_val;
                    int32_t gx_ref = hz_clamp_i32(gx_cur + dx, 0, (int32_t)W - 1);
                    sz = fmaf(dz, dz, sz);
                    p_val = (float)prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
                res = c_val - p_val;
                w[(lane << 3) | i] = res;
                sm = fmaf(res, res, sm);
            }
            lane_sse_z[lane] = sz;
            lane_sse_m[lane] = sm;
        }

        sse_zero = reduce_sum_warp32(lane_sse_z);
        sse_mv   = reduce_sum_warp32(lane_sse_m);

        fwht256_scalar_inplace(w);

        dc_w = w[0];
        qdc = hz_clamp_i32(hz_rint_f32_to_i32(dc_w), -32767, 32767);
        dc_rec = (float)qdc;
        dc_err = (dc_w - dc_rec) * (dc_w - dc_rec);

        for (lane = 0; lane < 32; ++lane) {
            float e = 0.0f;
            for (i = 0; i < 8; ++i) {
                int32_t idx = (lane << 3) | i;
                if (idx != 0) e = fmaf(w[idx], w[idx], e);
            }
            lane_ac[lane] = e;
        }
        ac_tot_e = reduce_sum_warp32(lane_ac);

        r_mv = is_pframe ? est_mv_bits_v12(dx, dy, tdx, tdy) : 0.0f;
        aqdc = (qdc < 0) ? -qdc : qdc;
        r_dc = (qdc == 0) ? 0.8f : (2.2f + 1.8f * (float)(31 - hz_clz32((uint32_t)(aqdc + 1))));

        J_T0 = is_pframe ? (sse_zero + lam * 0.7f) : 1e30f;
        J_T1 = is_pframe ? (sse_mv + lam * (1.8f + r_mv)) : 1e30f;
        J_T2 = (dc_err + ac_tot_e) + lam * ((is_pframe ? 2.6f : 1.2f) + r_mv + r_dc);

        for (b = 0; b < 4; ++b) {
            float lane_be[32];
            float band_m = 0.0f, band_e;
            float sb_ovh, r0_b, r_nz_bias;
            for (lane = 0; lane < 32; ++lane) {
                int32_t lry = lane >> 1;
                int32_t rx0 = (lane & 1) << 3;
                int su = seq_4b(lry);
                float el = 0.0f;
                for (i = 0; i < 8; ++i) {
                    int sv = seq_4b(rx0 + i);
                    if (band_from_seq(su, sv) == b) {
                        float val = w[(lane << 3) | i];
                        float av = mv_fabsf(val);
                        el = fmaf(val, val, el);
                        if (av > band_m) band_m = av;
                    }
                }
                lane_be[lane] = el;
            }
            band_e = reduce_sum_warp32(lane_be);

            sb_ovh    = (b == 0) ? 7.5f  : ((b == 1) ? 9.5f  : ((b == 2) ? 12.0f : 15.0f));
            r0_b      = (b == 0) ? 0.35f : ((b == 1) ? 0.22f : ((b == 2) ? 0.12f : 0.06f));
            r_nz_bias = (b == 0) ? 0.25f : ((b == 1) ? 0.70f : ((b == 2) ? 1.35f : 2.00f));

            if (band_e > lam * sb_ovh && band_m >= min_band_m) {
                float best_jb = band_e;
                uint16_t best_h = 0u;
                int ci;

                for (ci = 0; ci < 4; ++ci) {
                    float c_sc, sc, se, rb, jb;
                    uint16_t h16;
                    float lane_se[32], lane_rb[32];
                    int any_nz = 0;

                    if (ci == 0)      c_sc = mv_fmaxf(band_m / 7.0f, min_sc);
                    else if (ci == 1) c_sc = mv_fmaxf(band_m / 4.25f, min_sc);
                    else if (ci == 2) c_sc = mv_fmaxf(sqrt_lam * 1.45f, band_m / 7.5f);
                    else              c_sc = mv_fmaxf(sqrt_lam * 2.30f, band_m / 7.5f);

                    h16 = hz_f32_to_f16_rne(c_sc);
                    if (h16 < 0x7BA0u) h16 = (uint16_t)((h16 + 0x0020u) & 0xFFC0u);
                    sc = hz_f16_to_f32(h16);
                    if (sc <= 0.0f) continue;

                    for (lane = 0; lane < 32; ++lane) {
                        int32_t lry = lane >> 1;
                        int32_t rx0 = (lane & 1) << 3;
                        int su = seq_4b(lry);
                        float se_l = 0.0f, rb_l = 0.0f;
                        for (i = 0; i < 8; ++i) {
                            int sv = seq_4b(rx0 + i);
                            if (band_from_seq(su, sv) == b) {
                                float ee, rr;
                                int mg = quant_rd9_mag(w[(lane << 3) | i], sc, lam, r0_b, r_nz_bias, HZ_RD_RATE_PTR(b, h16), &ee, &rr);
                                se_l += ee;
                                rb_l += rr;
                                if (mg > 0) any_nz = 1;
                            }
                        }
                        lane_se[lane] = se_l;
                        lane_rb[lane] = rb_l;
                    }
                    if (!any_nz) continue;
                    se = reduce_sum_warp32(lane_se);
                    rb = reduce_sum_warp32(lane_rb);
                    jb = se + lam * (rb + sb_ovh);
                    if (jb < best_jb) {
                        best_jb = jb;
                        best_h = h16;
                    }
                }

                if (best_h != 0u && best_jb < band_e) {
                    sb_mask |= (1u << (unsigned int)b);
                    tot_ac_gain += (band_e - best_jb);
                    best_hs[b] = best_h;
                }
            }
        }

        J_AC = (sb_mask != 0u) ? (J_T2 - tot_ac_gain + lam * 1.4f) : 1e30f;

        tier = 2;
        best_J = J_T2;
        if (J_T0 < best_J) { best_J = J_T0; tier = 0; }
        if (J_T1 < best_J) { best_J = J_T1; tier = 1; }
        if (J_AC < best_J) {
            if (sb_mask & 8u)      tier = 5;
            else if (sb_mask & 4u) tier = 4;
            else                   tier = 3;
        }

        if (tier < 3) {
            sb_mask = 0u;
            best_hs[0] = best_hs[1] = best_hs[2] = best_hs[3] = 0u;
        }

        tiers_out[tid] = (uint8_t)tier;
        mv_dx_out[tid] = (int8_t)((tier == 0 || !is_pframe) ? 0 : dx);
        mv_dy_out[tid] = (int8_t)((tier == 0 || !is_pframe) ? 0 : dy);
        dc_q_out[tid]  = (int16_t)((tier < 2) ? 0 : qdc);
        sb_mask_out[tid] = (uint8_t)sb_mask;
        scales_fp16_out[(size_t)tid * 4u + 0u] = best_hs[0];
        scales_fp16_out[(size_t)tid * 4u + 1u] = best_hs[1];
        scales_fp16_out[(size_t)tid * 4u + 2u] = best_hs[2];
        scales_fp16_out[(size_t)tid * 4u + 3u] = best_hs[3];

        if (tier == 0) {
            for (ry = 0; ry < 16; ++ry) {
                size_t ro = (size_t)(y0 + ry) * (size_t)W + (size_t)x0;
                memcpy(recon_out + ro, prev_recon + ro, 16u * sizeof(uint16_t));
            }
            continue;
        }
        if (tier == 1) {
            for (ry = 0; ry < 16; ++ry) {
                int32_t gy_cur = y0 + ry;
                int32_t gy_ref = hz_clamp_i32(gy_cur + dy, 0, (int32_t)H - 1);
                for (rx = 0; rx < 16; ++rx) {
                    int32_t gx_cur = x0 + rx;
                    int32_t gx_ref = hz_clamp_i32(gx_cur + dx, 0, (int32_t)W - 1);
                    recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] =
                        prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
            }
            continue;
        }

        if (tier == 2) {
            w[0] = dc_rec;
            for (k = 1; k < 256; ++k) w[k] = 0.0f;
        } else {
            uint8_t *sym_ptr = ac_sym_out + (size_t)tid * 256u;
            float scs[4];
            scs[0] = hz_f16_to_f32(best_hs[0]);
            scs[1] = hz_f16_to_f32(best_hs[1]);
            scs[2] = hz_f16_to_f32(best_hs[2]);
            scs[3] = hz_f16_to_f32(best_hs[3]);
            w[0] = dc_rec;
            sym_ptr[0] = 0u;
            for (ry = 0; ry < 16; ++ry) {
                int su = seq_4b(ry);
                for (rx = 0; rx < 16; ++rx) {
                    int32_t idx = (ry << 4) | rx;
                    int sv, bb;
                    if (idx == 0) continue;
                    sv = seq_4b(rx);
                    bb = band_from_seq(su, sv);
                    if ((sb_mask >> (unsigned int)bb) & 1u) {
                        float r0_b      = (bb == 0) ? 0.35f : ((bb == 1) ? 0.22f : ((bb == 2) ? 0.12f : 0.06f));
                        float r_nz_bias = (bb == 0) ? 0.25f : ((bb == 1) ? 0.70f : ((bb == 2) ? 1.35f : 2.00f));
                        float ee, rr;
                        int mg = quant_rd9_mag(w[idx], scs[bb], lam, r0_b, r_nz_bias, HZ_RD_RATE_PTR(bb, best_hs[bb]), &ee, &rr);
                        uint32_t sgn = (w[idx] < 0.0f) ? 1u : 0u;
                        uint8_t sym = (mg == 0) ? 0u : (uint8_t)((uint32_t)mg | (sgn << 3));
                        sym_ptr[idx] = sym;
#if HZ_EXPERIMENT_RD_CONTEXT
                        rd_model_observe(&rd_model, (unsigned int)bb, best_hs[bb], (unsigned int)mg);
#endif
                        w[idx] = (mg == 0) ? 0.0f : ((sgn ? -1.0f : 1.0f) * g_dz9_mag[mg] * scs[bb]);
                    } else {
                        sym_ptr[idx] = 0u;
                        w[idx] = 0.0f;
                    }
                }
            }
        }

        fwht256_scalar_inplace(w);
        for (ry = 0; ry < 16; ++ry) {
            int32_t gy_cur = y0 + ry;
            int32_t gy_ref = hz_clamp_i32(gy_cur + dy, 0, (int32_t)H - 1);
            for (rx = 0; rx < 16; ++rx) {
                int32_t gx_cur = x0 + rx;
                float base = mid_val;
                if (is_pframe) {
                    int32_t gx_ref = hz_clamp_i32(gx_cur + dx, 0, (int32_t)W - 1);
                    base = (float)prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
                recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = mv_clamp_u16_rn(base + w[(ry << 4) | rx], max_val);
            }
        }
    }
    return HZ_OK;
}

int hzv_mv20_decode_plane_u16(
    const uint8_t *tiers, const int8_t *mv_dx_in, const int8_t *mv_dy_in,
    const int16_t *dc_q_in, const uint8_t *sb_mask_in,
    const uint16_t *scales_fp16_in, const uint8_t *ac_sym_in,
    const uint16_t *prev_recon, uint16_t *recon_out,
    uint32_t W, uint32_t H, int is_pframe, uint32_t bit_depth, int n_threads)
{
    uint32_t nx, ny, nt, tid;
    int32_t max_val;
    uint16_t mid_i;
    float mid_val;
    (void)n_threads;

    if (!tiers || !dc_q_in || !sb_mask_in || !recon_out ||
        W == 0u || H == 0u || (W & 15u) != 0u || (H & 15u) != 0u) {
        return HZ_ERR_PARAM;
    }
    if (bit_depth < 8u || bit_depth > 12u) {
        return HZ_ERR_UNSUPPORTED;
    }
    if (is_pframe && (!prev_recon || !mv_dx_in || !mv_dy_in)) {
        return HZ_ERR_PARAM;
    }

    nx = W >> 4;
    ny = H >> 4;
    nt = nx * ny;
    max_val = (1 << bit_depth) - 1;
    mid_i = (uint16_t)(1u << (bit_depth - 1u));
    mid_val = (float)mid_i;

    for (tid = 0u; tid < nt; ++tid) {
        int32_t ty = (int32_t)(tid / nx);
        int32_t tx = (int32_t)(tid - (uint32_t)ty * nx);
        int32_t x0 = tx << 4;
        int32_t y0 = ty << 4;
        int32_t tier = (int32_t)tiers[tid];
        int32_t dx, dy, ry, rx, k;
        float dc_rec;
        float w[256];

        if (tier == 0) {
            for (ry = 0; ry < 16; ++ry) {
                size_t ro = (size_t)(y0 + ry) * (size_t)W + (size_t)x0;
                if (is_pframe) {
                    memcpy(recon_out + ro, prev_recon + ro, 16u * sizeof(uint16_t));
                } else {
                    for (rx = 0; rx < 16; ++rx) recon_out[ro + (size_t)rx] = mid_i;
                }
            }
            continue;
        }

        dx = is_pframe ? (int32_t)mv_dx_in[tid] : 0;
        dy = is_pframe ? (int32_t)mv_dy_in[tid] : 0;

        if (tier == 1) {
            for (ry = 0; ry < 16; ++ry) {
                int32_t gy_cur = y0 + ry;
                int32_t gy_ref = hz_clamp_i32(gy_cur + dy, 0, (int32_t)H - 1);
                for (rx = 0; rx < 16; ++rx) {
                    int32_t gx_cur = x0 + rx;
                    if (is_pframe) {
                        int32_t gx_ref = hz_clamp_i32(gx_cur + dx, 0, (int32_t)W - 1);
                        recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] =
                            prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                    } else {
                        recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = mid_i;
                    }
                }
            }
            continue;
        }

        dc_rec = (float)dc_q_in[tid];
        if (tier == 2) {
            w[0] = dc_rec;
            for (k = 1; k < 256; ++k) w[k] = 0.0f;
        } else {
            uint32_t sb_mask = (uint32_t)sb_mask_in[tid];
            float scs[4];
            const uint8_t *sym_ptr = ac_sym_in + (size_t)tid * 256u;
            scs[0] = (sb_mask & 1u) ? hz_f16_to_f32(scales_fp16_in[(size_t)tid * 4u + 0u]) : 0.0f;
            scs[1] = (sb_mask & 2u) ? hz_f16_to_f32(scales_fp16_in[(size_t)tid * 4u + 1u]) : 0.0f;
            scs[2] = (sb_mask & 4u) ? hz_f16_to_f32(scales_fp16_in[(size_t)tid * 4u + 2u]) : 0.0f;
            scs[3] = (sb_mask & 8u) ? hz_f16_to_f32(scales_fp16_in[(size_t)tid * 4u + 3u]) : 0.0f;

            w[0] = dc_rec;
            for (ry = 0; ry < 16; ++ry) {
                int su = seq_4b(ry);
                for (rx = 0; rx < 16; ++rx) {
                    int32_t idx = (ry << 4) | rx;
                    int sv, bb;
                    if (idx == 0) continue;
                    sv = seq_4b(rx);
                    bb = band_from_seq(su, sv);
                    if ((sb_mask >> (unsigned int)bb) & 1u) {
                        uint8_t sym = sym_ptr[idx];
                        int mg = (int)(sym & 7u);
                        if (mg == 0) {
                            w[idx] = 0.0f;
                        } else {
                            int sgn = (int)((sym >> 3) & 1u);
                            if (mg > 4) mg = 4;
                            w[idx] = (sgn ? -1.0f : 1.0f) * g_dz9_mag[mg] * scs[bb];
                        }
                    } else {
                        w[idx] = 0.0f;
                    }
                }
            }
        }

        fwht256_scalar_inplace(w);
        for (ry = 0; ry < 16; ++ry) {
            int32_t gy_cur = y0 + ry;
            int32_t gy_ref = hz_clamp_i32(gy_cur + dy, 0, (int32_t)H - 1);
            for (rx = 0; rx < 16; ++rx) {
                int32_t gx_cur = x0 + rx;
                float base = mid_val;
                if (is_pframe) {
                    int32_t gx_ref = hz_clamp_i32(gx_cur + dx, 0, (int32_t)W - 1);
                    base = (float)prev_recon[(size_t)gy_ref * (size_t)W + (size_t)gx_ref];
                }
                recon_out[(size_t)gy_cur * (size_t)W + (size_t)gx_cur] = mv_clamp_u16_rn(base + w[(ry << 4) | rx], max_val);
            }
        }
    }
    return HZ_OK;
}

/* ============================================================================
 * 5. Legacy Mode V11 (HZVG) Decode
 * ============================================================================ */

int hzv_mv11_decode_plane_u8(
    const uint8_t *tiers, const uint8_t *prev_recon,
    const int16_t *dc_q_in, const uint16_t *low64_scale_fp16, const uint16_t *low64_q12_in,
    const uint32_t *e2b_tile_sel_in, const uint32_t *e2b_meta_y_in, const uint32_t *e2b_q24_in,
    uint8_t *recon_out, uint32_t W, uint32_t H, uint32_t tile_w, uint32_t tile_h,
    int is_pframe, int n_threads)
{
    uint32_t nx, ny, nt, tid;
    (void)n_threads;

    if (!tiers || !dc_q_in || !recon_out || W == 0u || H == 0u ||
        tile_w == 0u || tile_h == 0u || tile_w * tile_h != 256u ||
        (W % tile_w) != 0u || (H % tile_h) != 0u) {
        return HZ_ERR_PARAM;
    }
    if (is_pframe && !prev_recon) {
        return HZ_ERR_PARAM;
    }

    nx = W / tile_w;
    ny = H / tile_h;
    nt = nx * ny;

    for (tid = 0u; tid < nt; ++tid) {
        uint32_t ty = tid / nx;
        uint32_t tx = tid - ty * nx;
        uint32_t x0 = tx * tile_w;
        uint32_t y0 = ty * tile_h;
        uint32_t tier = tiers[tid];
        float dc_rec;
        float v[256];
        uint32_t k, lane, i;

        if (tier == 0u) {
            for (k = 0u; k < 256u; ++k) {
                uint32_t ly = k / tile_w, lx = k - ly * tile_w;
                size_t p_idx = (size_t)(y0 + ly) * (size_t)W + (size_t)(x0 + lx);
                recon_out[p_idx] = is_pframe ? prev_recon[p_idx] : 128u;
            }
            continue;
        }

        dc_rec = (float)dc_q_in[tid] * 0.25f;
        if (tier == 1u) {
            v[0] = dc_rec;
            for (k = 1u; k < 256u; ++k) v[k] = 0.0f;
        } else if (tier == 2u) {
            float s_f = hz_f16_to_f32(low64_scale_fp16[tid]);
            for (lane = 0u; lane < 32u; ++lane) {
                int lane_low = (tile_w == 16u) ? ((lane & 2u) == 0u)
                             : ((tile_w == 8u) ? ((lane & 1u) == 0u) : ((lane & 4u) == 0u));
                uint32_t q12 = 0u;
                if (lane_low) {
                    uint32_t idx16 = (tile_w == 16u) ? (((lane >> 2) << 1) | (lane & 1u))
                                   : ((tile_w == 8u) ? (lane >> 1) : (((lane >> 3) << 2) | (lane & 3u)));
                    q12 = (uint32_t)low64_q12_in[(size_t)tid * 16u + (size_t)idx16];
                }
                for (i = 0u; i < 8u; ++i) {
                    uint32_t idx = (lane << 3) | i;
                    if (idx == 0u) {
                        v[idx] = dc_rec;
                    } else if (lane_low && ((i & 1u) == 0u)) {
                        uint32_t q = (q12 >> ((i >> 1) * 3u)) & 7u;
                        v[idx] = g_lloyd8_lut[q] * s_f;
                    } else {
                        v[idx] = 0.0f;
                    }
                }
            }
        } else {
            uint32_t sel = e2b_tile_sel_in[tid];
            uint32_t my  = e2b_meta_y_in[tid];
            float s1 = hz_f16_to_f32((uint16_t)(my & 0xFFFFu));
            uint32_t lidx = (my >> 16) & 15u;
            for (lane = 0u; lane < 32u; ++lane) {
                uint32_t my_tier = (sel >> ((lane >> 1) * 2u)) & 3u;
                float sc = s1 * g_e2b_ladders[lidx][my_tier];
                uint32_t q24 = e2b_q24_in[(size_t)tid * 32u + (size_t)lane];
                for (i = 0u; i < 8u; ++i) {
                    uint32_t idx = (lane << 3) | i;
                    if (idx == 0u) {
                        v[idx] = dc_rec;
                    } else {
                        uint32_t q = (q24 >> (i * 3u)) & 7u;
                        v[idx] = g_lloyd8_lut[q] * sc;
                    }
                }
            }
        }

        fwht256_scalar_inplace(v);
        for (k = 0u; k < 256u; ++k) {
            uint32_t ly = k / tile_w, lx = k - ly * tile_w;
            size_t p_idx = (size_t)(y0 + ly) * (size_t)W + (size_t)(x0 + lx);
            float base = is_pframe ? (float)prev_recon[p_idx] : 128.0f;
            recon_out[p_idx] = mv_clamp_u8_rn(base + v[k]);
        }
    }
    return HZ_OK;
}
