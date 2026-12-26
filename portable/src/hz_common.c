/*
 * hz_common.c - Portable C99 base implementation for libhz
 *
 * Implements:
 *   - Error string mapping (hz_strerror)
 *   - IEEE 802.3 CRC-32 (static const 256-entry table, zero mutable globals)
 *   - Software IEEE-754 binary32 <-> binary16 (hz_f32_to_f16_rne, hz_f16_to_f32)
 *   - Software IEEE-754 binary32 -> int32 round-half-to-even (hz_rint_f32_to_i32)
 *   - Built-in portable base self-test (hz_portable_selftest)
 *
 * License: Apache-2.0
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hz_portable.h"

#include <limits.h>

/* ============================================================================
 * Error strings
 * ============================================================================ */

const char *hz_strerror(int err)
{
    switch (err) {
        case HZ_OK:              return "ok";
        case HZ_ERR_PARAM:       return "invalid parameter";
        case HZ_ERR_CRC:         return "crc32 mismatch";
        case HZ_ERR_FORMAT:      return "invalid format";
        case HZ_ERR_TRUNC:       return "truncated input or buffer overflow";
        case HZ_ERR_NOMEM:       return "out of memory";
        case HZ_ERR_UNSUPPORTED: return "unsupported feature";
        case HZ_ERR_IO:          return "io error";
        default:                 return "unknown error";
    }
}

/* ============================================================================
 * Static const IEEE 802.3 CRC-32 table (poly 0xEDB88320, thread-safe)
 * ============================================================================ */

static const uint32_t k_hz_crc32_tab[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu,
    0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
    0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u,
    0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
    0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu,
    0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu,
    0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
    0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u,
    0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
    0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u,
    0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u,
    0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u,
    0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
    0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au,
    0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u,
    0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
    0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu,
    0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
    0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu,
    0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u,
    0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
    0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u,
    0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u,
    0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u,
    0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
    0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au,
    0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
    0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u,
    0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu,
    0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
    0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu,
    0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
    0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u,
    0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u,
    0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
    0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u,
    0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
    0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u,
    0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au,
    0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
    0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u,
    0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
    0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu,
    0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu,
    0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u,
    0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
    0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u,
    0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u,
    0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
    0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u,
    0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du
};

uint32_t hz_crc32_update(uint32_t crc, const uint8_t *data, size_t len)
{
    uint32_t c = crc ^ 0xFFFFFFFFu;
    size_t i;
    if (!data && len > 0u) {
        return crc;
    }
    for (i = 0u; i < len; ++i) {
        c = k_hz_crc32_tab[(c ^ (uint32_t)data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t hz_crc32(const uint8_t *data, size_t len)
{
    return hz_crc32_update(0u, data, len);
}

/* ============================================================================
 * Software IEEE-754 binary32 <-> binary16 conversions
 * ============================================================================ */

uint16_t hz_f32_to_f16_rne(float f)
{
    uint32_t u = hz_f32_bits(f);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp  = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;
    int32_t new_exp;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return (uint16_t)(sign | 0x7C00u); /* +-Inf */
        }
        return (uint16_t)(sign | 0x7E00u | (mant >> 13)); /* quiet NaN + payload */
    }

    new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u); /* overflow -> +-Inf */
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return (uint16_t)sign; /* underflow -> +-0 */
        }
        {
            uint32_t m = mant | 0x00800000u;
            unsigned int shift = (unsigned int)(14 - new_exp); /* 14..24 */
            uint32_t h_m = m >> shift;
            uint32_t rem = m & ((1u << shift) - 1u);
            uint32_t half = 1u << (shift - 1u);
            if (rem > half || (rem == half && (h_m & 1u) != 0u)) {
                h_m += 1u;
            }
            return (uint16_t)(sign | h_m);
        }
    }

    {
        uint32_t h_m = mant >> 13;
        uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h_m & 1u) != 0u)) {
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
}

float hz_f16_to_f32(uint16_t h)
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

    return hz_bits_f32(u);
}

/* ============================================================================
 * Software IEEE-754 binary32 -> int32 round-to-nearest-even
 * ============================================================================ */

int32_t hz_rint_f32_to_i32(float x)
{
    uint32_t u = hz_f32_bits(x);
    uint32_t sign = u >> 31;
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;
    int32_t e = (int32_t)exp - 127;
    uint32_t val;

    if (exp == 0xFFu) {
        if (mant != 0u) {
            return 0; /* NaN */
        }
        return sign ? INT32_MIN : INT32_MAX; /* +-Inf */
    }
    if (e < -1) {
        return 0; /* |x| < 0.5 */
    }
    if (e >= 31) {
        /* Exact -2^31 or saturation */
        return sign ? INT32_MIN : INT32_MAX;
    }

    {
        uint32_t sig = mant | 0x00800000u; /* 24-bit significand */
        if (e >= 23) {
            val = sig << (unsigned int)(e - 23);
        } else {
            unsigned int shift = (unsigned int)(23 - e); /* 1..24 */
            uint32_t q = (shift < 24u) ? (sig >> shift) : 0u;
            uint32_t rem = (shift < 24u) ? (sig & ((1u << shift) - 1u)) : sig;
            uint32_t half = 1u << (shift - 1u);
            if (rem > half || (rem == half && (q & 1u) != 0u)) {
                q += 1u;
            }
            val = q;
        }
    }

    return sign ? -(int32_t)val : (int32_t)val;
}

/* ============================================================================
 * Built-in portable base self-test
 * ============================================================================ */

int hz_portable_selftest(void)
{
    /* 1. CRC-32 IEEE 802.3 standard vector */
    {
        static const uint8_t msg[9] = { '1','2','3','4','5','6','7','8','9' };
        uint32_t full = hz_crc32(msg, 9u);
        uint32_t part = hz_crc32_update(0u, msg, 4u);
        part = hz_crc32_update(part, msg + 4, 5u);
        if (full != 0xCBF43926u || part != 0xCBF43926u) {
            return -101;
        }
    }

    /* 2. Endian LE round-trips */
    {
        uint8_t buf[8];
        hz_wr_u16le(buf, 0xABCDu);
        if (buf[0] != 0xCDu || buf[1] != 0xABu || hz_rd_u16le(buf) != 0xABCDu) {
            return -102;
        }
        hz_wr_u24le(buf, 0x123456u);
        if (buf[0] != 0x56u || buf[1] != 0x34u || buf[2] != 0x12u || hz_rd_u24le(buf) != 0x123456u) {
            return -103;
        }
        buf[0] = 0x00u; buf[1] = 0x00u; buf[2] = 0x80u;
        if (hz_rd_i24le(buf) != -8388608) {
            return -104;
        }
        hz_wr_u32le(buf, 0x89ABCDEFu);
        if (hz_rd_u32le(buf) != 0x89ABCDEFu) {
            return -105;
        }
        hz_wr_u64le(buf, 0x0123456789ABCDEFu);
        if (buf[0] != 0xEFu || buf[7] != 0x01u || hz_rd_u64le(buf) != 0x0123456789ABCDEFu) {
            return -106;
        }
    }

    /* 3. Portable arithmetic right shift */
    {
        if (hz_asr32(-1, 1u) != -1 || hz_asr32(-8, 2u) != -2 || hz_asr32(-7, 2u) != -2) {
            return -107;
        }
        if (hz_asr32(INT32_MIN, 31u) != -1 || hz_asr32(INT32_MIN, 32u) != -1 || hz_asr32(100, 35u) != 0) {
            return -108;
        }
        if (hz_asr64((int64_t)(-7), 2u) != (int64_t)(-2) || hz_asr64(INT64_MIN, 63u) != (int64_t)(-1)) {
            return -109;
        }
    }

    /* 4. Exhaustive all 65536 FP16 -> FP32 -> FP16 round-trip (except NaN canonicalization) */
    {
        uint32_t h;
        for (h = 0u; h < 65536u; ++h) {
            uint16_t h16 = (uint16_t)h;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x03FFu;
            float f = hz_f16_to_f32(h16);
            uint16_t back = hz_f32_to_f16_rne(f);
            if (exp == 31u && mant != 0u) {
                /* NaN remains NaN with same sign */
                if (((back >> 10) & 0x1Fu) != 31u || (back & 0x03FFu) == 0u || (back & 0x8000u) != (h16 & 0x8000u)) {
                    return -110;
                }
            } else {
                if (back != h16) {
                    return -111;
                }
            }
        }
    }

    /* 5. Software rint_f32_to_i32 ties-to-even + extremes */
    {
        if (hz_rint_f32_to_i32(0.0f) != 0) return -120;
        if (hz_rint_f32_to_i32(-0.0f) != 0) return -121;
        if (hz_rint_f32_to_i32(0.5f) != 0) return -122;
        if (hz_rint_f32_to_i32(-0.5f) != 0) return -123;
        if (hz_rint_f32_to_i32(1.5f) != 2) return -124;
        if (hz_rint_f32_to_i32(-1.5f) != -2) return -125;
        if (hz_rint_f32_to_i32(2.5f) != 2) return -126;
        if (hz_rint_f32_to_i32(-2.5f) != -2) return -127;
        if (hz_rint_f32_to_i32(3.5f) != 4) return -128;
        if (hz_rint_f32_to_i32(hz_bits_f32(0x3F000001u)) != 1) return -129; /* nextafter(0.5, 1.0) */
        if (hz_rint_f32_to_i32(hz_bits_f32(0xBF000001u)) != -1) return -130;
        if (hz_rint_f32_to_i32(-2147483648.0f) != INT32_MIN) return -131;
        if (hz_rint_f32_to_i32(2147483648.0f) != INT32_MAX) return -132;
        if (hz_rint_f32_to_i32(hz_bits_f32(0x7FC00000u)) != 0) return -133; /* qNaN */
    }

    /* 6. Bitstream writer/reader + bounds check */
    {
        uint8_t bs[8];
        hz_bw_t bw;
        hz_br_t br;
        hz_bw_init(&bw, bs, sizeof(bs));
        hz_bw_write(&bw, 0x5u, 3u);
        hz_bw_write(&bw, 0x1A5u, 9u);
        hz_bw_write(&bw, 0xDEADBEEFu, 32u);
        hz_bw_write(&bw, 0x1u, 1u);
        if (hz_bw_flush(&bw) != HZ_OK || bw.pos != 6u) {
            return -140;
        }
        hz_br_init(&br, bs, bw.pos);
        if (hz_br_read(&br, 3u) != 0x5u) return -141;
        if (hz_br_read(&br, 9u) != 0x1A5u) return -142;
        if (hz_br_read(&br, 32u) != 0xDEADBEEFu) return -143;
        if (hz_br_read(&br, 1u) != 0x1u) return -144;
        hz_br_align_byte(&br);
        if (br.error != HZ_OK || hz_br_bits_left(&br) != 0u) return -145;
        /* Over-read must fail cleanly with HZ_ERR_TRUNC */
        (void)hz_br_read(&br, 1u);
        if (br.error != HZ_ERR_TRUNC) return -146;
        /* Over-write must fail cleanly with HZ_ERR_TRUNC */
        hz_bw_init(&bw, bs, 1u);
        hz_bw_write(&bw, 0xFFFFu, 16u);
        if (bw.error != HZ_ERR_TRUNC) return -147;
    }

    return HZ_OK;
}
