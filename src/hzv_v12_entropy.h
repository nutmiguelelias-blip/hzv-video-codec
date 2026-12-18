#ifndef HZV_V12_ENTROPY_H
#define HZV_V12_ENTROPY_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  define HZV_V12_EXPORT __declspec(dllexport)
#else
#  define HZV_V12_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HZV_V12_OK          0
#define HZV_V12_ERR_PARAM  -1
#define HZV_V12_ERR_CRC    -2
#define HZV_V12_ERR_FORMAT -3
#define HZV_V12_ERR_BUFFER -4
#define HZV_V12_ERR_COUNT  -5

typedef struct {
    uint32_t header_crc_bytes;
    uint32_t tiers_bytes;
    uint32_t mv_bytes;
    uint32_t dc_bytes;
    uint32_t sb_scales_bytes;
    uint32_t ac_bytes;
    uint32_t total_bytes;
} HzvV12SubSizes;

/* Fast 64-bin normalized L1 histogram distance in [0.0, 2.0] for scene-cut detection */
HZV_V12_EXPORT float hzv_v12_hist64_l1(
    const uint8_t *y_cur,
    const uint8_t *y_prev,
    size_t n_pixels
);

/* Compact 1 frame's GPU dense outputs (scales[nt*4], ac_sym[nt*256]) into active per-band arrays */
HZV_V12_EXPORT int32_t hzv_v12_compact_frame(
    uint32_t nt,
    const uint8_t  *sb_mask,
    const uint16_t *scales_fp16,
    const uint8_t  *ac_sym,
    uint16_t *b0_scales, uint8_t *b0_syms,
    uint16_t *b1_scales, uint8_t *b1_syms,
    uint16_t *b2_scales, uint8_t *b2_syms,
    uint16_t *b3_scales, uint8_t *b3_syms,
    uint32_t out_counts[4]
);

/* Expand 1 frame's active per-band arrays back into GPU-ready dense scales[nt*4] & ac_sym[nt*256] */
HZV_V12_EXPORT int32_t hzv_v12_expand_frame(
    uint32_t nt,
    const uint8_t  *sb_mask,
    const uint16_t *b0_scales, const uint8_t *b0_syms,
    const uint16_t *b1_scales, const uint8_t *b1_syms,
    const uint16_t *b2_scales, const uint8_t *b2_syms,
    const uint16_t *b3_scales, const uint8_t *b3_syms,
    uint32_t io_offsets[4],
    uint16_t *scales_fp16_out,
    uint8_t  *ac_sym_out
);

/* Lossless Range Coder + CRC-32 for a full GOP of 1 plane (Y, U, or V) */
HZV_V12_EXPORT int32_t hzv_v12_encode_plane_gop(
    uint32_t n_frames,
    uint32_t ny,
    uint32_t nx,
    const uint8_t  *tiers,
    const int8_t   *mv_dx,
    const int8_t   *mv_dy,
    const int16_t  *dc_q,
    const uint8_t  *sb_mask,
    const uint32_t  n_b[4],
    const uint16_t *b0_scales, const uint8_t *b0_syms,
    const uint16_t *b1_scales, const uint8_t *b1_syms,
    const uint16_t *b2_scales, const uint8_t *b2_syms,
    const uint16_t *b3_scales, const uint8_t *b3_syms,
    uint8_t  *out_buf,
    uint32_t  out_cap,
    HzvV12SubSizes *out_sizes
);

/* Inspect plane GOP header + verify CRC-32 before allocating output buffers */
HZV_V12_EXPORT int32_t hzv_v12_peek_plane_gop(
    const uint8_t *in_buf,
    uint32_t in_len,
    uint32_t *out_n_frames,
    uint32_t *out_ny,
    uint32_t *out_nx,
    uint32_t  out_n_b[4]
);

/* Lossless Range Decoder + CRC-32 for a full GOP of 1 plane */
HZV_V12_EXPORT int32_t hzv_v12_decode_plane_gop(
    const uint8_t *in_buf,
    uint32_t in_len,
    uint32_t n_frames,
    uint32_t ny,
    uint32_t nx,
    uint8_t  *tiers,
    int8_t   *mv_dx,
    int8_t   *mv_dy,
    int16_t  *dc_q,
    uint8_t  *sb_mask,
    const uint32_t n_b[4],
    uint16_t *b0_scales, uint8_t *b0_syms,
    uint16_t *b1_scales, uint8_t *b1_syms,
    uint16_t *b2_scales, uint8_t *b2_syms,
    uint16_t *b3_scales, uint8_t *b3_syms,
    HzvV12SubSizes *out_sizes
);

#ifdef __cplusplus
}
#endif

#endif /* HZV_V12_ENTROPY_H */
