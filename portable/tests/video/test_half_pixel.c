/* Independent scalar checks for the experimental half-pixel predictor.
 * No external media, GPU, entropy coder or container is needed.
 * Build with src/hz_common.c src/hzv_modev.c -Iinclude -Isrc -lm.
 */
#include "hzv_internal.h"

#include <stdio.h>
#include <string.h>

#define MAX_PIXELS (64u * 64u)
#define MAX_TILES (MAX_PIXELS / 256u)
#define CHECK(test, message) do { if (!(test)) { \
    fprintf(stderr, "half-pixel failure at line %d: %s\n", __LINE__, message); \
    return 1; } } while (0)

typedef struct {
    uint8_t tiers[MAX_TILES], mask[MAX_TILES], symbols[MAX_PIXELS];
    int8_t dx[MAX_TILES], dy[MAX_TILES];
    int16_t dc[MAX_TILES];
    uint16_t scales[MAX_TILES * 4u];
    uint8_t recon[MAX_PIXELS];
} EncodedPlane;

static uint32_t rng_state = 119u;

static uint8_t next_sample(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (uint8_t)(rng_state >> 24);
}

static unsigned int sample_at(const uint8_t *plane, int width, int height, int x, int y)
{
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x >= width) x = width - 1;
    if (y >= height) y = height - 1;
    return plane[(size_t)y * (size_t)width + (size_t)x];
}

/* Oracle uses absolute doubled coordinates and separate interpolation cases.
 * It intentionally does not call the implementation's sampling helpers. */
static uint8_t reference_sample(const uint8_t *plane, int width, int height,
                                int x, int y, int dx, int dy)
{
    int qx = 2 * x + dx, qy = 2 * y + dy;
    int ix = (qx - (qx < 0)) / 2, iy = (qy - (qy < 0)) / 2;
    int fx = qx - 2 * ix, fy = qy - 2 * iy;
    unsigned int a = sample_at(plane, width, height, ix, iy);
    if (!fx && !fy) return (uint8_t)a;
    if (!fy) return (uint8_t)((a + sample_at(plane, width, height, ix + 1, iy) + 1u) / 2u);
    if (!fx) return (uint8_t)((a + sample_at(plane, width, height, ix, iy + 1) + 1u) / 2u);
    return (uint8_t)((a + sample_at(plane, width, height, ix + 1, iy) +
                     sample_at(plane, width, height, ix, iy + 1) +
                     sample_at(plane, width, height, ix + 1, iy + 1) + 2u) / 4u);
}

static int decode_half(const EncodedPlane *p, const uint8_t *previous, uint8_t *output,
                       uint32_t width, uint32_t height, int is_p)
{
    return hzv_mv_half_decode_plane_u8(p->tiers, p->dx, p->dy, p->dc,
        p->mask, p->scales, p->symbols, previous, output, width, height, is_p, 1);
}

static int test_interpolation(void)
{
    static const int components[] = { -32, -31, -3, -1, 0, 1, 3, 29, 30 };
    static const uint32_t shapes[][2] = { {16u,16u}, {32u,16u}, {16u,32u}, {64u,64u} };
    uint8_t previous[MAX_PIXELS], decoded[MAX_PIXELS];
    EncodedPlane p;
    size_t shape, ix, iy;
    uint32_t i, x, y;
    for (i = 0u; i < MAX_PIXELS; ++i) previous[i] = next_sample();
    for (shape = 0u; shape < sizeof(shapes) / sizeof(shapes[0]); ++shape) {
        uint32_t w = shapes[shape][0], h = shapes[shape][1], nt = w * h / 256u;
        memset(&p, 0, sizeof(p));
        memset(p.tiers, 1, nt);
        for (iy = 0u; iy < sizeof(components) / sizeof(components[0]); ++iy) {
            for (ix = 0u; ix < sizeof(components) / sizeof(components[0]); ++ix) {
                for (i = 0u; i < nt; ++i) {
                    p.dx[i] = (int8_t)components[ix];
                    p.dy[i] = (int8_t)components[iy];
                }
                CHECK(decode_half(&p, previous, decoded, w, h, 1) == HZ_OK, "motion-only decode");
                for (y = 0u; y < h; ++y) {
                    for (x = 0u; x < w; ++x) {
                        CHECK(decoded[y * w + x] == reference_sample(previous, (int)w, (int)h,
                            (int)x, (int)y, components[ix], components[iy]), "edge or half rounding");
                    }
                }
            }
        }
        for (i = 0u; i <= 2u; ++i) {
            memset(&p, 0, sizeof(p));
            memset(p.tiers, (int)i, nt);
            CHECK(decode_half(&p, previous, decoded, w, h, 0) == HZ_OK, "I-frame neutral prediction");
            for (x = 0u; x < w * h; ++x) CHECK(decoded[x] == 128u, "I-frame should predict 128");
        }
        p.tiers[0] = 1u;
        p.dx[0] = -33;
        CHECK(decode_half(&p, previous, decoded, w, h, 1) != HZ_OK, "negative out-of-profile MV accepted");
        p.dx[0] = 31;
        CHECK(decode_half(&p, previous, decoded, w, h, 1) != HZ_OK, "positive out-of-profile MV accepted");
    }
    return 0;
}

static int test_motion_search(void)
{
    static const int shifts[][2] = { {1,0}, {0,1}, {1,1}, {-1,-1}, {-31,0}, {29,0} };
    uint8_t noise[MAX_PIXELS], previous[MAX_PIXELS], current[MAX_PIXELS];
    int8_t pdx[MAX_TILES], pdy[MAX_TILES], dx[MAX_TILES], dy[MAX_TILES];
    uint32_t sad[MAX_TILES], i, x, y;
    size_t k;
    for (i = 0u; i < MAX_PIXELS; ++i) noise[i] = next_sample();
    /* Correlated texture is a controlled sub-pixel translation fixture.
     * Coarse/local search does not promise the global optimum on white noise. */
    for (y = 0u; y < 64u; ++y) {
        for (x = 0u; x < 64u; ++x) {
            unsigned int sum = 0u;
            int oy, ox;
            for (oy = -2; oy <= 2; ++oy) {
                for (ox = -2; ox <= 2; ++ox) sum += sample_at(noise, 64, 64, (int)x + ox, (int)y + oy);
            }
            previous[y * 64u + x] = (uint8_t)((sum + 12u) / 25u);
        }
    }
    for (k = 0u; k < sizeof(shifts) / sizeof(shifts[0]); ++k) {
        unsigned int fractional = 0u;
        for (i = 0u; i < MAX_TILES; ++i) { pdx[i] = (int8_t)shifts[k][0]; pdy[i] = (int8_t)shifts[k][1]; }
        for (y = 0u; y < 64u; ++y) {
            for (x = 0u; x < 64u; ++x) current[y * 64u + x] = reference_sample(previous, 64, 64,
                (int)x, (int)y, shifts[k][0], shifts[k][1]);
        }
        CHECK(hzv_mv_half_me_plane_u8(current, previous, pdx, pdy, dx, dy, sad,
              64u, 64u, 0.0f, 1, 1) == HZ_OK, "half ME failed");
        for (i = 0u; i < MAX_TILES; ++i) {
            uint32_t expected = 0u, tx = (i % 4u) * 16u, ty = (i / 4u) * 16u;
            CHECK(dx[i] >= -32 && dx[i] <= 30 && dy[i] >= -32 && dy[i] <= 30, "ME range");
            if (dx[i] % 2 != 0 || dy[i] % 2 != 0) fractional++;
            for (y = ty; y < ty + 16u; ++y) {
                for (x = tx; x < tx + 16u; ++x) {
                    int error = (int)current[y * 64u + x] - reference_sample(previous, 64, 64,
                        (int)x, (int)y, dx[i], dy[i]);
                    expected += (uint32_t)(error < 0 ? -error : error);
                }
            }
            CHECK(sad[i] == expected, "ME SAD differs from reference interpolation");
            CHECK(sad[i] == 0u, "controlled fractional translation not recovered");
        }
        CHECK(fractional > 0u, "search never selected fractional motion");
    }
    return 0;
}

static int test_closed_loop(void)
{
    uint8_t previous[MAX_PIXELS], current[MAX_PIXELS], decoded[MAX_PIXELS];
    int8_t pdx[MAX_TILES], pdy[MAX_TILES], dx[MAX_TILES], dy[MAX_TILES];
    uint32_t sad[MAX_TILES], frame, i;
    EncodedPlane p;
    memset(previous, 128, sizeof(previous));
    memset(pdx, 0, sizeof(pdx));
    memset(pdy, 0, sizeof(pdy));
    for (frame = 0u; frame < 12u; ++frame) {
        int is_p = (frame % 4u) != 0u;
        float lambda = (frame % 3u == 0u) ? 5.0f : ((frame % 3u == 1u) ? 80.0f : 2000.0f);
        for (i = 0u; i < MAX_PIXELS; ++i) {
            current[i] = frame % 3u == 1u ? previous[i] : next_sample();
        }
        memset(&p, 0, sizeof(p));
        CHECK(hzv_mv_half_me_plane_u8(current, previous, pdx, pdy, dx, dy, sad,
            64u, 64u, lambda, is_p, 1) == HZ_OK, "closed-loop ME");
        CHECK(hzv_mv_half_encode_plane_u8(current, previous, dx, dy, pdx, pdy,
            p.tiers, p.dx, p.dy, p.dc, p.mask, p.scales, p.symbols, p.recon,
            64u, 64u, lambda, is_p, is_p, 1) == HZ_OK, "closed-loop encode");
        CHECK(decode_half(&p, previous, decoded, 64u, 64u, is_p) == HZ_OK, "closed-loop decode");
        CHECK(memcmp(decoded, p.recon, MAX_PIXELS) == 0, "encoder/decoder drift");
        memcpy(previous, decoded, sizeof(previous));
        memcpy(pdx, p.dx, sizeof(pdx));
        memcpy(pdy, p.dy, sizeof(pdy));
    }
    return 0;
}

int main(void)
{
    if (test_interpolation() || test_motion_search() || test_closed_loop()) return 1;
    puts("PASS: half-pixel edges/rounding, motion/SAD oracle, I/P closed loop, vector bounds");
    return 0;
}
