#ifndef HZV_NATIVE_H
#define HZV_NATIVE_H

#include <stddef.h>
#include <stdint.h>
#include "hzv_v12_entropy.h"
#include "hzv_cpu_v20.h"

#ifdef _WIN32
#  define HZV_EXPORT __declspec(dllexport)
#else
#  define HZV_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

HZV_EXPORT int  hzv_native_init(void);
HZV_EXPORT uint32_t hzv_crc32_mem(const uint8_t *data, size_t len);
HZV_EXPORT void hzv_native_free(void *ptr);

/* Modo L (100% lossless YUV420p) frame y GOP multihilo */
HZV_EXPORT int hzv_encode_lossless_frame(
    const uint8_t *cur_yuv,
    const uint8_t *prev_yuv,
    int width,
    int height,
    int is_pframe,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);

HZV_EXPORT int hzv_decode_lossless_frame(
    const uint8_t *in_buf,
    size_t in_len,
    const uint8_t *prev_yuv,
    int width,
    int height,
    int is_pframe,
    uint8_t *out_yuv
);

HZV_EXPORT int hzv_encode_lossless_batch_mt(
    const uint8_t *frames_yuv,
    int n_frames,
    int width,
    int height,
    int gop_size,
    int n_threads,
    uint8_t **out_blob,
    size_t *out_len
);

HZV_EXPORT int hzv_decode_lossless_batch_mt(
    const uint8_t *blob,
    size_t blob_len,
    int width,
    int height,
    int n_threads,
    uint8_t *out_yuv,
    int *out_frames
);

/* Modo L v2.0 Universal (HZL2: cualquier resolucion par/impar, 4:2:0/4:2:2/4:4:4, 8-bit y 10-bit) */
HZV_EXPORT int hzv_encode_lossless_v2_batch_mt(
    const uint8_t *frames_raw,
    int n_frames,
    int width,
    int height,
    int chroma_w,
    int chroma_h,
    int bit_depth,
    int gop_size,
    int n_threads,
    uint8_t **out_blob,
    size_t *out_len
);

HZV_EXPORT int hzv_decode_lossless_v2_batch_mt(
    const uint8_t *blob,
    size_t blob_len,
    int width,
    int height,
    int chroma_w,
    int chroma_h,
    int bit_depth,
    int n_threads,
    uint8_t *out_raw,
    int *out_frames
);

/* Modo V (VIDA Forge AskLargest + VIDA_LOW64 + VIDA_E2B uint2) en C11 */
HZV_EXPORT int hzv_modev_asklargest_assign(
    const float *ac_energy,
    const int16_t *dc_q,
    int n_tiles,
    int is_pframe,
    float skip_ac_thr,
    int skip_dc_thr,
    int k_e2b,
    int k_low64,
    uint8_t *tiers_out
);

HZV_EXPORT int hzv_modev_pack_plane(
    const uint8_t *tiers,
    const int16_t *dc_q,
    const uint16_t *low64_scale_fp16,
    const uint16_t *low64_q12,
    const uint32_t *e2b_tile_sel,
    const uint32_t *e2b_meta_y,
    const uint32_t *e2b_q24,
    int n_tiles,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);

HZV_EXPORT int hzv_modev_unpack_plane(
    const uint8_t *in_buf,
    size_t in_len,
    int n_tiles,
    uint8_t *tiers_out,
    int16_t *dc_q_out,
    uint16_t *low64_scale_fp16_out,
    uint16_t *low64_q12_out,
    uint32_t *e2b_tile_sel_out,
    uint32_t *e2b_meta_y_out,
    uint32_t *e2b_q24_out
);

#ifdef __cplusplus
}
#endif

#endif
