#ifndef HZV_CPU_V20_H
#define HZV_CPU_V20_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  define HZV_CPU_EXPORT __declspec(dllexport)
#else
#  define HZV_CPU_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Portable CPU logical core count (>= 1) */
HZV_CPU_EXPORT int hzv_cpu_count(void);

/* 64-bin normalized L1 histogram distance for 10-bit uint16_t luma [0..1023] */
HZV_CPU_EXPORT float hzv_cpu_hist64_l1_u16(
    const uint16_t *y_cur,
    const uint16_t *y_prev,
    size_t n_pixels,
    int bit_depth
);

/* Bit-exact IEEE-754 Mode V12/V20 8-bit (uint8_t) CPU kernels (CUDA == CPU) */
HZV_CPU_EXPORT int hzv_cpu_modev12_me_plane_u8(
    const uint8_t *cur,
    const uint8_t *prev_recon,
    const int8_t  *prev_mv_dx,
    const int8_t  *prev_mv_dy,
    int8_t        *mv_dx_out,
    int8_t        *mv_dy_out,
    uint32_t      *mc_sad_out,
    int W, int H,
    float lam_mv,
    int has_prev_mv,
    int n_threads
);

HZV_CPU_EXPORT int hzv_cpu_modev12_encode_plane_u8(
    const uint8_t *cur,
    const uint8_t *prev_recon,
    const int8_t  *mv_dx_in,
    const int8_t  *mv_dy_in,
    const int8_t  *prev_mv_dx,
    const int8_t  *prev_mv_dy,
    uint8_t       *tiers_out,
    int8_t        *mv_dx_out,
    int8_t        *mv_dy_out,
    int16_t       *dc_q_out,
    uint8_t       *sb_mask_out,
    uint16_t      *scales_fp16_out,
    uint8_t       *ac_sym_out,
    uint8_t       *recon_out,
    int W, int H,
    float lam,
    int is_pframe,
    int has_prev_mv,
    int n_threads
);

HZV_CPU_EXPORT int hzv_cpu_modev12_decode_plane_u8(
    const uint8_t  *tiers,
    const int8_t   *mv_dx_in,
    const int8_t   *mv_dy_in,
    const int16_t  *dc_q_in,
    const uint8_t  *sb_mask_in,
    const uint16_t *scales_fp16_in,
    const uint8_t  *ac_sym_in,
    const uint8_t  *prev_recon,
    uint8_t        *recon_out,
    int W, int H,
    int is_pframe,
    int n_threads
);

/* Bit-exact IEEE-754 Mode V20 10-bit (uint16_t [0..1023]) CPU kernels (CUDA == CPU) */
HZV_CPU_EXPORT int hzv_cpu_modev20_me_plane_u16(
    const uint16_t *cur,
    const uint16_t *prev_recon,
    const int8_t   *prev_mv_dx,
    const int8_t   *prev_mv_dy,
    int8_t         *mv_dx_out,
    int8_t         *mv_dy_out,
    uint32_t       *mc_sad_out,
    int W, int H,
    float lam_mv,
    int has_prev_mv,
    int n_threads
);

HZV_CPU_EXPORT int hzv_cpu_modev20_encode_plane_u16(
    const uint16_t *cur,
    const uint16_t *prev_recon,
    const int8_t   *mv_dx_in,
    const int8_t   *mv_dy_in,
    const int8_t   *prev_mv_dx,
    const int8_t   *prev_mv_dy,
    uint8_t        *tiers_out,
    int8_t         *mv_dx_out,
    int8_t         *mv_dy_out,
    int16_t        *dc_q_out,
    uint8_t        *sb_mask_out,
    uint16_t       *scales_fp16_out,
    uint8_t        *ac_sym_out,
    uint16_t       *recon_out,
    int W, int H,
    float lam,
    int is_pframe,
    int has_prev_mv,
    int bit_depth,
    int n_threads
);

HZV_CPU_EXPORT int hzv_cpu_modev20_decode_plane_u16(
    const uint8_t  *tiers,
    const int8_t   *mv_dx_in,
    const int8_t   *mv_dy_in,
    const int16_t  *dc_q_in,
    const uint8_t  *sb_mask_in,
    const uint16_t *scales_fp16_in,
    const uint8_t  *ac_sym_in,
    const uint16_t *prev_recon,
    uint16_t       *recon_out,
    int W, int H,
    int is_pframe,
    int bit_depth,
    int n_threads
);

/* Legacy v1.1 (HZVG) CPU decode for full --device cpu backward compatibility */
HZV_CPU_EXPORT int hzv_cpu_modev11_decode_plane_u8(
    const uint8_t  *tiers,
    const uint8_t  *prev_recon,
    const int16_t  *dc_q_in,
    const uint16_t *low64_scale_fp16,
    const uint16_t *low64_q12_in,
    const uint32_t *e2b_tile_sel_in,
    const uint32_t *e2b_meta_y_in,
    const uint32_t *e2b_q24_in,
    uint8_t        *recon_out,
    int W, int H,
    int tile_w, int tile_h,
    int is_pframe,
    int n_threads
);

/* FiberReconstructor CPU C11 bit-exact fallback for `hzv reconstruct --device cpu` */
HZV_CPU_EXPORT int hzv_cpu_reconstruct_batch(
    const uint8_t *y_win,
    const uint8_t *u_core,
    const uint8_t *v_core,
    uint8_t       *y_out,
    uint8_t       *u_out,
    uint8_t       *v_out,
    int B_total,
    int t_offset,
    int B_out,
    int H, int W,
    int Hc, int Wc,
    int deblock_strength,
    float sigma_noise,
    float detail_boost,
    float radius_max,
    float motion_thresh,
    float max_neighbor_w,
    float chroma_sigma_y,
    float chroma_sigma_c,
    float chroma_radius,
    int n_threads
);

#ifdef __cplusplus
}
#endif

#endif /* HZV_CPU_V20_H */
