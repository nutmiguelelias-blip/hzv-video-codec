/*
 * hzv_internal.h - Internal declarations shared across portable/src/hzv_*.c
 *
 * License: Apache-2.0
 */
#ifndef HZV_INTERNAL_H
#define HZV_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "hz_portable.h"
#include "hzv.h"

/* Encoder-only experiments. The default path preserves reference bitstreams.
 * Set individual flags to 1 through CPPFLAGS; decoder syntax is unchanged. */
#ifndef HZ_EXPERIMENT_RD_CONTEXT
#define HZ_EXPERIMENT_RD_CONTEXT 0
#endif
#ifndef HZ_EXPERIMENT_RICE_COST
#define HZ_EXPERIMENT_RICE_COST 0
#endif
#ifndef HZ_EXPERIMENT_COPY_ELISION
#define HZ_EXPERIMENT_COPY_ELISION 0
#endif

/* ============================================================================
 * Geometry & padding helpers (hzv_model.c)
 * ============================================================================ */

int hzv_pick_tile_shape(uint32_t w, uint32_t h, uint32_t *tw, uint32_t *th);
int hzv_modev11_padded_dims(uint32_t w, uint32_t h, uint32_t *pad_w, uint32_t *pad_h);
int hzv_modev12_padded_dims(uint32_t w, uint32_t h, uint32_t *pad_w, uint32_t *pad_h);

void hzv_pad_plane_u8_edge(const uint8_t *src, uint32_t w, uint32_t h,
                           uint8_t *dst, uint32_t pw, uint32_t ph);
void hzv_crop_plane_u8(const uint8_t *src, uint32_t pw,
                       uint8_t *dst, uint32_t w, uint32_t h);

/* Endian-safe LE byte buffer <-> host uint16_t edge pad & crop */
void hzv_pad_plane_u16le_edge(const uint8_t *src_le, uint32_t w, uint32_t h,
                              uint16_t *dst, uint32_t pw, uint32_t ph);
void hzv_crop_plane_u16le(const uint16_t *src, uint32_t pw,
                          uint8_t *dst_le, uint32_t w, uint32_t h);
void hzv_u16_from_le_bytes(const uint8_t *src_le, uint16_t *dst, size_t count);

/* ============================================================================
 * Mode L (HZLG v1.1 + HZL2 v2.0 8/10-bit) & Mode V v1.1 Unpack (hzv_model.c)
 * ============================================================================ */

int hzv_model_encode_hzlb_batch(
    const uint8_t *frames_yuv,
    uint32_t n_frames,
    uint32_t width,
    uint32_t height,
    uint32_t gop_size,
    uint8_t **out_blob,
    size_t *out_len
);

int hzv_model_decode_hzlb_batch(
    const uint8_t *blob,
    size_t blob_len,
    uint32_t width,
    uint32_t height,
    uint8_t *out_yuv,
    uint32_t max_frames,
    uint32_t *out_frames
);

int hzv_model_encode_hzl2_batch(
    const uint8_t *frames_raw,
    uint32_t n_frames,
    uint32_t width,
    uint32_t height,
    uint32_t chroma_w,
    uint32_t chroma_h,
    uint32_t bit_depth,
    uint32_t gop_size,
    uint8_t **out_blob,
    size_t *out_len
);

int hzv_model_decode_hzl2_batch(
    const uint8_t *blob,
    size_t blob_len,
    uint32_t width,
    uint32_t height,
    uint32_t chroma_w,
    uint32_t chroma_h,
    uint32_t bit_depth,
    uint8_t *out_raw,
    uint32_t max_frames,
    uint32_t *out_frames
);

int hzv_modev11_unpack_plane(
    const uint8_t *in_buf,
    size_t in_len,
    uint32_t n_tiles,
    uint8_t *tiers_out,
    int16_t *dc_q_out,
    uint16_t *low64_scale_fp16_out,
    uint16_t *low64_q12_out,
    uint32_t *e2b_tile_sel_out,
    uint32_t *e2b_meta_y_out,
    uint32_t *e2b_q24_out
);

/* ============================================================================
 * Mode V v1.2 / v2.0 Range Coder & Histograms (hzv_entropy.c)
 * ============================================================================ */

typedef struct {
    uint32_t header_crc_bytes;
    uint32_t tiers_bytes;
    uint32_t mv_bytes;
    uint32_t dc_bytes;
    uint32_t sb_scales_bytes;
    uint32_t ac_bytes;
    uint32_t total_bytes;
} hzv_ent_subsizes_t;

float hzv_ent_hist64_l1_u8(const uint8_t *y_cur, const uint8_t *y_prev, size_t n_pixels);
float hzv_ent_hist64_l1_u16le(const uint8_t *y_cur_le, const uint8_t *y_prev_le,
                              size_t n_pixels, uint32_t bit_depth);

int hzv_ent_compact_frame(
    uint32_t nt,
    const uint8_t *sb_mask,
    const uint16_t *scales_fp16,
    const uint8_t *ac_sym,
    uint16_t *b0_scales, uint8_t *b0_syms,
    uint16_t *b1_scales, uint8_t *b1_syms,
    uint16_t *b2_scales, uint8_t *b2_syms,
    uint16_t *b3_scales, uint8_t *b3_syms,
    uint32_t out_counts[4]
);

int hzv_ent_expand_frame(
    uint32_t nt,
    const uint8_t *sb_mask,
    const uint16_t *b0_scales, const uint8_t *b0_syms,
    const uint16_t *b1_scales, const uint8_t *b1_syms,
    const uint16_t *b2_scales, const uint8_t *b2_syms,
    const uint16_t *b3_scales, const uint8_t *b3_syms,
    const uint32_t n_b_limits[4],
    uint32_t io_offsets[4],
    uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out
);

int hzv_ent_encode_plane_gop(
    uint32_t n_frames,
    uint32_t ny,
    uint32_t nx,
    const uint8_t *tiers,
    const int8_t *mv_dx,
    const int8_t *mv_dy,
    const int16_t *dc_q,
    const uint8_t *sb_mask,
    const uint32_t n_b[4],
    const uint16_t *b0_scales, const uint8_t *b0_syms,
    const uint16_t *b1_scales, const uint8_t *b1_syms,
    const uint16_t *b2_scales, const uint8_t *b2_syms,
    const uint16_t *b3_scales, const uint8_t *b3_syms,
    uint8_t *out_buf,
    uint32_t out_cap,
    uint32_t *out_total_bytes,
    hzv_ent_subsizes_t *out_sizes
);

int hzv_ent_peek_plane_gop(
    const uint8_t *in_buf,
    uint32_t in_len,
    uint32_t *out_n_frames,
    uint32_t *out_ny,
    uint32_t *out_nx,
    uint32_t out_n_b[4]
);

int hzv_ent_decode_plane_gop(
    const uint8_t *in_buf,
    uint32_t in_len,
    uint32_t n_frames,
    uint32_t ny,
    uint32_t nx,
    uint8_t *tiers,
    int8_t *mv_dx,
    int8_t *mv_dy,
    int16_t *dc_q,
    uint8_t *sb_mask,
    const uint32_t n_b[4],
    uint16_t *b0_scales, uint8_t *b0_syms,
    uint16_t *b1_scales, uint8_t *b1_syms,
    uint16_t *b2_scales, uint8_t *b2_syms,
    uint16_t *b3_scales, uint8_t *b3_syms,
    hzv_ent_subsizes_t *out_sizes
);

/* ============================================================================
 * Mode V Bit-Exact Scalar Kernels (hzv_modev.c)
 * ============================================================================ */

double hzv_vida_q_to_lambda_f64(uint32_t quality);

int hzv_mv12_me_plane_u8(
    const uint8_t *cur,
    const uint8_t *prev_recon,
    const int8_t *prev_mv_dx,
    const int8_t *prev_mv_dy,
    int8_t *mv_dx_out,
    int8_t *mv_dy_out,
    uint32_t *mc_sad_out,
    uint32_t W, uint32_t H,
    float lam_mv,
    int has_prev_mv,
    int n_threads
);

int hzv_mv12_encode_plane_u8(
    const uint8_t *cur,
    const uint8_t *prev_recon,
    const int8_t *mv_dx_in,
    const int8_t *mv_dy_in,
    const int8_t *prev_mv_dx,
    const int8_t *prev_mv_dy,
    uint8_t *tiers_out,
    int8_t *mv_dx_out,
    int8_t *mv_dy_out,
    int16_t *dc_q_out,
    uint8_t *sb_mask_out,
    uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out,
    uint8_t *recon_out,
    uint32_t W, uint32_t H,
    float lam,
    int is_pframe,
    int has_prev_mv,
    int n_threads
);

int hzv_mv12_decode_plane_u8(
    const uint8_t *tiers,
    const int8_t *mv_dx_in,
    const int8_t *mv_dy_in,
    const int16_t *dc_q_in,
    const uint8_t *sb_mask_in,
    const uint16_t *scales_fp16_in,
    const uint8_t *ac_sym_in,
    const uint8_t *prev_recon,
    uint8_t *recon_out,
    uint32_t W, uint32_t H,
    int is_pframe,
    int n_threads
);

/* Experimental 8-bit half-pixel kernels. MV components are signed half-pixel
 * units of this plane in [-32,30]; chroma planes use their own sample grid.
 * Round bilinear interpolation once: (weighted_sum + 2) / 4, replicate each
 * edge tap. Old v12 entry points and their units remain unchanged. The caller
 * must signal the new profile in the bitstream before selecting these calls. */
int hzv_mv_half_me_plane_u8(
    const uint8_t *cur,
    const uint8_t *prev_recon,
    const int8_t *prev_mv_dx,
    const int8_t *prev_mv_dy,
    int8_t *mv_dx_out,
    int8_t *mv_dy_out,
    uint32_t *mc_sad_out,
    uint32_t W, uint32_t H,
    float lam_mv,
    int has_prev_mv,
    int n_threads
);

int hzv_mv_half_encode_plane_u8(
    const uint8_t *cur,
    const uint8_t *prev_recon,
    const int8_t *mv_dx_in,
    const int8_t *mv_dy_in,
    const int8_t *prev_mv_dx,
    const int8_t *prev_mv_dy,
    uint8_t *tiers_out,
    int8_t *mv_dx_out,
    int8_t *mv_dy_out,
    int16_t *dc_q_out,
    uint8_t *sb_mask_out,
    uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out,
    uint8_t *recon_out,
    uint32_t W, uint32_t H,
    float lam,
    int is_pframe,
    int has_prev_mv,
    int n_threads
);

int hzv_mv_half_decode_plane_u8(
    const uint8_t *tiers,
    const int8_t *mv_dx_in,
    const int8_t *mv_dy_in,
    const int16_t *dc_q_in,
    const uint8_t *sb_mask_in,
    const uint16_t *scales_fp16_in,
    const uint8_t *ac_sym_in,
    const uint8_t *prev_recon,
    uint8_t *recon_out,
    uint32_t W, uint32_t H,
    int is_pframe,
    int n_threads
);

int hzv_mv20_me_plane_u16(
    const uint16_t *cur,
    const uint16_t *prev_recon,
    const int8_t *prev_mv_dx,
    const int8_t *prev_mv_dy,
    int8_t *mv_dx_out,
    int8_t *mv_dy_out,
    uint32_t *mc_sad_out,
    uint32_t W, uint32_t H,
    float lam_mv,
    int has_prev_mv,
    int n_threads
);

int hzv_mv20_encode_plane_u16(
    const uint16_t *cur,
    const uint16_t *prev_recon,
    const int8_t *mv_dx_in,
    const int8_t *mv_dy_in,
    const int8_t *prev_mv_dx,
    const int8_t *prev_mv_dy,
    uint8_t *tiers_out,
    int8_t *mv_dx_out,
    int8_t *mv_dy_out,
    int16_t *dc_q_out,
    uint8_t *sb_mask_out,
    uint16_t *scales_fp16_out,
    uint8_t *ac_sym_out,
    uint16_t *recon_out,
    uint32_t W, uint32_t H,
    float lam,
    int is_pframe,
    int has_prev_mv,
    uint32_t bit_depth,
    int n_threads
);

int hzv_mv20_decode_plane_u16(
    const uint8_t *tiers,
    const int8_t *mv_dx_in,
    const int8_t *mv_dy_in,
    const int16_t *dc_q_in,
    const uint8_t *sb_mask_in,
    const uint16_t *scales_fp16_in,
    const uint8_t *ac_sym_in,
    const uint16_t *prev_recon,
    uint16_t *recon_out,
    uint32_t W, uint32_t H,
    int is_pframe,
    uint32_t bit_depth,
    int n_threads
);

int hzv_mv11_decode_plane_u8(
    const uint8_t *tiers,
    const uint8_t *prev_recon,
    const int16_t *dc_q_in,
    const uint16_t *low64_scale_fp16,
    const uint16_t *low64_q12_in,
    const uint32_t *e2b_tile_sel_in,
    const uint32_t *e2b_meta_y_in,
    const uint32_t *e2b_q24_in,
    uint8_t *recon_out,
    uint32_t W, uint32_t H,
    uint32_t tile_w, uint32_t tile_h,
    int is_pframe,
    int n_threads
);

#endif /* HZV_INTERNAL_H */
