#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#include "types.glsl"

#if defined(DATA_A_Q2_0)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib / 2].d);
}
#elif defined(DATA_A_Q4_0) || defined(DATA_A_Q5_0) || defined(DATA_A_Q8_0) || defined(DATA_A_IQ1_S) || defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S) || defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib].d);
}
#endif

#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
FLOAT_TYPEV2 get_dm(uint ib) {
    return FLOAT_TYPEV2(data_a_packed32[ib].dm);
}
#endif

#if defined(DATA_A_MXFP4)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(e8m0_to_fp32(data_a[ib].e));
}
#endif

#if defined(DATA_A_Q2_K)
FLOAT_TYPEV2 get_dm(uint ib) {
    const uint ib_k = ib / 8;
    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm);
}
#endif

// Each iqs value maps to a 32-bit integer
#if defined(DATA_A_Q2_0)
// Transpose-matched 2-bit unpack: byte b of bits holds (q_{4b+0..3}); shifting by 2k & 0x03030303
// packs (q_{0+k}, q_{4+k}, q_{8+k}, q_{12+k}) into 4 bytes to dot with 4x4-byte-transposed B.
i32vec4 repack4(uint ib, uint iqs) {
    const uint qs_idx = (ib & 1u) * 4u + iqs * 2u;
    const uint bits = pack32(u16vec2(data_a_packed16[ib / 2].qs[qs_idx],
                                     data_a_packed16[ib / 2].qs[qs_idx + 1]));
    return i32vec4( bits        & 0x03030303u,
                   (bits >> 2u) & 0x03030303u,
                   (bits >> 4u) & 0x03030303u,
                   (bits >> 6u) & 0x03030303u);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - dsb.y / float(sum_divisor)));
}
#endif

#if defined(DATA_A_Q4_0)
// 2-byte loads for Q4_0 blocks (18 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (8 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q4_1)
// 4-byte loads for Q4_1 blocks (20 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t vui = data_a_packed32[ib].qs[iqs];
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q5_0)
// 2-byte loads for Q5_0 blocks (22 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t((uint32_t(data_a_packed16[ib].qh[1]) << 16 | data_a_packed16[ib].qh[0]) >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (16 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q5_1)
// 4-byte loads for Q5_1 blocks (24 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t(data_a_packed32[ib].qh >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q8_0)
// 2-byte loads for Q8_0 blocks (34 bytes)
int32_t repack(uint ib, uint iqs) {
    return pack32(i16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                          data_a_packed16[ib].qs[iqs * 2 + 1]));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * da * dsb.x);
}
#endif

#if defined(DATA_A_MXFP4)
// 1-byte loads for mxfp4 blocks (17 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t qs = pack32(u8vec4(data_a[ib].qs[iqs * 4    ],
                                      data_a[ib].qs[iqs * 4 + 1],
                                      data_a[ib].qs[iqs * 4 + 2],
                                      data_a[ib].qs[iqs * 4 + 3]));

    const u8vec4 i_a0 = unpack8( qs       & 0x0F0F0F0F);
    const u8vec4 i_a1 = unpack8((qs >> 4) & 0x0F0F0F0F);

    return i32vec2(pack32(i8vec4(kvalues_mxfp4[i_a0.x], kvalues_mxfp4[i_a0.y], kvalues_mxfp4[i_a0.z], kvalues_mxfp4[i_a0.w])),
                   pack32(i8vec4(kvalues_mxfp4[i_a1.x], kvalues_mxfp4[i_a1.y], kvalues_mxfp4[i_a1.z], kvalues_mxfp4[i_a1.w])));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * dsb.x * float(q_sum) * 0.5);
}
#endif

#if defined(DATA_A_Q2_0)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;
    const i32vec4 qs_a = repack4(ib_a, 0);
    const i32vec4 qs_b = repack4(ib_a, 1);
    q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(qs_a.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(qs_a.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(qs_b.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(qs_b.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(qs_b.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(qs_b.w, cache_b_qs[7]);

    // 32 quants per call (a whole q8_1 block)
    return mul_q8_1(q_sum, get_dm(ib_a), cache_b_ds, 1);
}
#define HAS_MMVQ_COLS
// unpack the 32 A quants once and reuse them for every B column (the generic path re-unpacks per column)
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const i32vec4 qs_a = repack4(ib_a, 0);
    const i32vec4 qs_b = repack4(ib_a, 1);
    const float da = float(get_dm(ib_a));
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs_cols[j][0]);
        q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs_cols[j][1]);
        q_sum += dotPacked4x8EXT(qs_a.z, cache_b_qs_cols[j][2]);
        q_sum += dotPacked4x8EXT(qs_a.w, cache_b_qs_cols[j][3]);
        q_sum += dotPacked4x8EXT(qs_b.x, cache_b_qs_cols[j][4]);
        q_sum += dotPacked4x8EXT(qs_b.y, cache_b_qs_cols[j][5]);
        q_sum += dotPacked4x8EXT(qs_b.z, cache_b_qs_cols[j][6]);
        q_sum += dotPacked4x8EXT(qs_b.w, cache_b_qs_cols[j][7]);
        temp[j][row_idx] += mul_q8_1(q_sum, da, cache_b_ds_cols[j], 1);
    }
}
#elif defined(DATA_A_QUANT_LEGACY) || defined(DATA_A_MXFP4)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;
#if QUANT_R == 2
    const i32vec2 data_a_qs = repack(ib_a, iqs);
    q_sum += dotPacked4x8EXT(data_a_qs.x,
                             cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(data_a_qs.y,
                             cache_b_qs[1]);
#else
    int32_t data_a_qs = repack(ib_a, iqs * 2);
    q_sum += dotPacked4x8EXT(data_a_qs,
                             cache_b_qs[0]);
    data_a_qs = repack(ib_a, iqs * 2 + 1);
    q_sum += dotPacked4x8EXT(data_a_qs,
                             cache_b_qs[1]);
#endif

    // 2 quants per call => divide sums by 8/2 = 4
    return mul_q8_1(q_sum, get_dm(ib_a), cache_b_ds, 4);
}
#if defined(DATA_A_Q4_0)
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const i32vec2 data_a_qs = repack(ib_a, iqs);
    const float da = float(get_dm(ib_a));
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(data_a_qs.x, cache_b_qs_cols[j][0]);
        q_sum += dotPacked4x8EXT(data_a_qs.y, cache_b_qs_cols[j][1]);
        temp[j][row_idx] += mul_q8_1(q_sum, da, cache_b_ds_cols[j], 4);
    }
}
#endif
#endif

#if defined(DATA_A_Q2_K)
// 4-byte loads for Q2_K blocks (84 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;

    return i32vec4((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x03030303);
}

uint8_t get_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    return data_a[ib_k].scales[iqs_k / 4];
}

FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t sum_d = 0;
    int32_t sum_m = 0;

    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const uint8_t scale = get_scale(ib_a, iqs * 4);
    const vec2 dm = vec2(get_dm(ib_a));
    const int32_t scale_m = int32_t(scale >> 4) * 0x01010101; // Duplicate 8-bit value across 32-bits.

    sum_d += dotPacked4x8EXT(qs_a.x, cache_b_qs[0]) * (scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[0]);

    sum_d += dotPacked4x8EXT(qs_a.y, cache_b_qs[1]) * (scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[1]);

    sum_d += dotPacked4x8EXT(qs_a.z, cache_b_qs[2]) * (scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[2]);

    sum_d += dotPacked4x8EXT(qs_a.w, cache_b_qs[3]) * (scale & 0xF);
    sum_m += dotPacked4x8EXT(scale_m, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * (float(dm.x) * float(sum_d) - float(dm.y) * float(sum_m)));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const uint8_t scale = get_scale(ib_a, iqs * 4);
    const vec2 dm = vec2(get_dm(ib_a));
    const int32_t scale_d = int32_t(scale & 0xF);
    const int32_t scale_m = int32_t(scale >> 4) * 0x01010101;
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t sum_d = 0;
        int32_t sum_m = 0;
        sum_d += dotPacked4x8EXT(qs_a.x, cache_b_qs_cols[j][0]) * scale_d;
        sum_m += dotPacked4x8EXT(scale_m, cache_b_qs_cols[j][0]);
        sum_d += dotPacked4x8EXT(qs_a.y, cache_b_qs_cols[j][1]) * scale_d;
        sum_m += dotPacked4x8EXT(scale_m, cache_b_qs_cols[j][1]);
        sum_d += dotPacked4x8EXT(qs_a.z, cache_b_qs_cols[j][2]) * scale_d;
        sum_m += dotPacked4x8EXT(scale_m, cache_b_qs_cols[j][2]);
        sum_d += dotPacked4x8EXT(qs_a.w, cache_b_qs_cols[j][3]) * scale_d;
        sum_m += dotPacked4x8EXT(scale_m, cache_b_qs_cols[j][3]);
        temp[j][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[j].x) * (float(dm.x) * float(sum_d) - float(dm.y) * float(sum_m)));
    }
}
#endif

#if defined(DATA_A_Q3_K)
// 2-byte loads for Q3_K blocks (110 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;
    const uint hm_shift = iqs_k / 8;

    const uvec4 qs = uvec4( uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 7]) << 16));

    const uvec4 hmask = uvec4( uint32_t(data_a_packed16[ib_k].hmask[iqs * 2    ]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 1]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 2]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 3]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 4]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 5]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 6]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 7]) << 16));

    // bitwise OR to add 4 if hmask is set, subtract later
    const uint vals0 = ((    qs.x >> qs_shift) & 0x03030303) |
                       (((hmask.x >> hm_shift) & 0x01010101) << 2);
    const uint vals1 = ((    qs.y >> qs_shift) & 0x03030303) |
                       (((hmask.y >> hm_shift) & 0x01010101) << 2);
    const uint vals2 = ((    qs.z >> qs_shift) & 0x03030303) |
                       (((hmask.z >> hm_shift) & 0x01010101) << 2);
    const uint vals3 = ((    qs.w >> qs_shift) & 0x03030303) |
                       (((hmask.w >> hm_shift) & 0x01010101) << 2);

    // Subtract 4 by twiddling bits rather than using re-packing as mesa
    // compiles repacking poorly.
    return i32vec4(int32_t(((vals0 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals1 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals2 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals3 ^ 0x80808080) - 0x04040404) ^ 0x80808080));
}

float get_d_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    const uint is = iqs_k / 4;

    const int8_t scale = int8_t(((data_a[ib_k].scales[is % 8      ] >> (4 * (is / 8))) & 0x0F0F) |
                               (((data_a[ib_k].scales[8 + (is % 4)] >> (2 * (is / 4))) & 0x0303) << 4));
    return float(data_a[ib_k].d) * float(scale - 32);
}

FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;

    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const float d_scale = get_d_scale(ib_a, iqs * 4);

    q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(qs_a.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(qs_a.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * d_scale * float(q_sum));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const float d_scale = get_d_scale(ib_a, iqs * 4);
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs_cols[j][0]);
        q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs_cols[j][1]);
        q_sum += dotPacked4x8EXT(qs_a.z, cache_b_qs_cols[j][2]);
        q_sum += dotPacked4x8EXT(qs_a.w, cache_b_qs_cols[j][3]);
        temp[j][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[j].x) * d_scale * float(q_sum));
    }
}
#endif

#if defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
// 4-byte loads for Q4_K blocks (144 bytes) and Q5_K blocks (176 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 16) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 16) / 8) * 4;

#if defined(DATA_A_Q4_K)
    const uint32_t vals0 = (data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals1 = (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals2 = (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals3 = (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x0F0F0F0F;

    return i32vec4(vals0, vals1, vals2, vals3);
#else // defined(DATA_A_Q5_K)
    const uint qh_idx = iqs;
    const uint qh_shift = iqs_k / 8;

    return i32vec4(((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx    ] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 1] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 2] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 3] >> qh_shift) & 0x01010101) << 4));
#endif
}

vec2 get_dm_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    const uint is = iqs_k / 8;

    const uvec3 scales = uvec3(data_a_packed32[ib_k].scales[0],
                               data_a_packed32[ib_k].scales[1],
                               data_a_packed32[ib_k].scales[2]);
    const uint scalesoffs = (is & 3) * 8;

    const uint scidx0 = (is < 4) ? 0 : 2;
    const uint scidxshift0 = scalesoffs;
    const uint scidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;
    const uint mbidx0 = (is < 4) ? 1 : 2;
    const uint mbidxshift0 = (is < 4) ? scalesoffs : scalesoffs + 4;
    const uint mbidxshift1 = (is < 4) ? scalesoffs : scalesoffs + 2;

    const uint8_t sc    = uint8_t(((scales[scidx0] >> scidxshift0) & 0xF) | ((scales[0] >> scidxshift1) & 0x30));
    const uint8_t mbyte = uint8_t(((scales[mbidx0] >> mbidxshift0) & 0xF) | ((scales[1] >> mbidxshift1) & 0x30));
    u8vec2 scale_dm = u8vec2(sc, mbyte);

    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm) * FLOAT_TYPEV2(scale_dm);
}

FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;

    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const vec2 dm_scale = get_dm_scale(ib_a, iqs * 4);

    q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(qs_a.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(qs_a.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(dm_scale.x) * float(q_sum) - float(dm_scale.y) * float(cache_b_ds.y / 2));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const vec2 dm_scale = get_dm_scale(ib_a, iqs * 4);
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs_cols[j][0]);
        q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs_cols[j][1]);
        q_sum += dotPacked4x8EXT(qs_a.z, cache_b_qs_cols[j][2]);
        q_sum += dotPacked4x8EXT(qs_a.w, cache_b_qs_cols[j][3]);
        temp[j][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[j].x) * float(dm_scale.x) * float(q_sum) - float(dm_scale.y) * float(cache_b_ds_cols[j].y / 2));
    }
}
#endif

#if defined(DATA_A_Q6_K)
// 2-byte loads for Q6_K blocks (210 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint ql_idx = (iqs_k / 32) * 16 + iqs_k % 16;
    const uint ql_shift = ((iqs_k % 32) / 16) * 4;

    const uint qh_idx = (iqs_k / 32) * 8 + iqs;
    const uint qh_shift = ((iqs_k % 32) / 8) * 2;

    const uvec4 ql = uvec4( uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 7]) << 16));

    const uvec4 qh = uvec4( uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 7]) << 16));

    const uint vals0 = (( ql.x >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.x >> qh_shift) & 0x03030303) << 4);
    const uint vals1 = (( ql.y >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.y >> qh_shift) & 0x03030303) << 4);
    const uint vals2 = (( ql.z >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.z >> qh_shift) & 0x03030303) << 4);
    const uint vals3 = (( ql.w >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.w >> qh_shift) & 0x03030303) << 4);

    // Subtract 32 by twiddling bits rather than using re-packing as mesa
    // compiles repacking poorly.
    return i32vec4(int32_t(((vals0 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                   int32_t(((vals1 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                   int32_t(((vals2 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                   int32_t(((vals3 ^ 0x80808080) - 0x20202020) ^ 0x80808080));
}

float get_d_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    return float(data_a[ib_k].d) * float(data_a[ib_k].scales[iqs_k / 4]);
}

FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;

    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const float d_scale = get_d_scale(ib_a, iqs * 4);

    q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(qs_a.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(qs_a.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(d_scale) * float(q_sum));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const float d_scale = get_d_scale(ib_a, iqs * 4);
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs_cols[j][0]);
        q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs_cols[j][1]);
        q_sum += dotPacked4x8EXT(qs_a.z, cache_b_qs_cols[j][2]);
        q_sum += dotPacked4x8EXT(qs_a.w, cache_b_qs_cols[j][3]);
        temp[j][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[j].x) * float(d_scale) * float(q_sum));
    }
}
#endif

#if defined(DATA_A_IQ4_NL)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uint32_t vui = pack32(u16vec2(data_a_packed16[ib_a].qs[2 * j],
                                            data_a_packed16[ib_a].qs[2 * j + 1]));
        const i32vec2 qs_a = iq4nl_to_i8x8(vui);

        q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs[j]);
        q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs[j + 4]);
    }
    return FLOAT_TYPE(float(cache_b_ds.x) * float(data_a[ib_a].d) * float(q_sum));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    int32_t q_sum[NUM_COLS];
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) { q_sum[c] = 0; }
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uint32_t vui = pack32(u16vec2(data_a_packed16[ib_a].qs[2 * j],
                                            data_a_packed16[ib_a].qs[2 * j + 1]));
        const i32vec2 qs_a = iq4nl_to_i8x8(vui);
        [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
            q_sum[c] += dotPacked4x8EXT(qs_a.x, cache_b_qs_cols[c][j]);
            q_sum[c] += dotPacked4x8EXT(qs_a.y, cache_b_qs_cols[c][j + 4]);
        }
    }
    const float d = float(data_a[ib_a].d);
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
        temp[c][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[c].x) * d * float(q_sum[c]));
    }
}
#endif

#if defined(DATA_A_IQ4_XS)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;

    int32_t q_sum = 0;
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uint32_t vui = data_a_packed32[ib].qs[4 * ib32 + j];
        const i32vec2 qs_a = iq4nl_to_i8x8(vui);

        q_sum += dotPacked4x8EXT(qs_a.x, cache_b_qs[j]);
        q_sum += dotPacked4x8EXT(qs_a.y, cache_b_qs[j + 4]);
    }

    const uint sl = (data_a_packed32[ib].scales_l >> (4 * ib32)) & 0xF;
    const uint sh = (data_a_packed32[ib].scales_h >> (2 * ib32)) & 3;
    const float d = float(data_a[ib].d) * float(int(sl | (sh << 4)) - 32);

    return FLOAT_TYPE(float(cache_b_ds.x) * d * float(q_sum));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;

    int32_t q_sum[NUM_COLS];
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) { q_sum[c] = 0; }
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uint32_t vui = data_a_packed32[ib].qs[4 * ib32 + j];
        const i32vec2 qs_a = iq4nl_to_i8x8(vui);
        [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
            q_sum[c] += dotPacked4x8EXT(qs_a.x, cache_b_qs_cols[c][j]);
            q_sum[c] += dotPacked4x8EXT(qs_a.y, cache_b_qs_cols[c][j + 4]);
        }
    }

    const uint sl = (data_a_packed32[ib].scales_l >> (4 * ib32)) & 0xF;
    const uint sh = (data_a_packed32[ib].scales_h >> (2 * ib32)) & 3;
    const float d = float(data_a[ib].d) * float(int(sl | (sh << 4)) - 32);

    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
        temp[c][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[c].x) * d * float(q_sum[c]));
    }
}
#endif

#if defined(DATA_A_IQ1_S)
void repack8(uint ib, uint iqs, out i32vec4 out0, out i32vec4 out1) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];

    const uint qs16_0 = data_a_packed16[ib].qs[(4 * ib32 + 0) / 2];
    const uint qs16_1 = data_a_packed16[ib].qs[(4 * ib32 + 2) / 2];

    const uint qs0 = qs16_0 & 0xFF;
    const uint qs1 = qs16_0 >> 8;
    const uint qs2 = qs16_1 & 0xFF;
    const uint qs3 = qs16_1 >> 8;

    const uint hi0 = bitfieldExtract(qh, 3 * int(0), 3);
    const uint hi1 = bitfieldExtract(qh, 3 * int(1), 3);
    const uint hi2 = bitfieldExtract(qh, 3 * int(2), 3);
    const uint hi3 = bitfieldExtract(qh, 3 * int(3), 3);

    const int32_t grid0 = int32_t(iq1s_grid_gpu[qs0 | (hi0 << 8)]);
    const int32_t grid1 = int32_t(iq1s_grid_gpu[qs1 | (hi1 << 8)]);
    const int32_t grid2 = int32_t(iq1s_grid_gpu[qs2 | (hi2 << 8)]);
    const int32_t grid3 = int32_t(iq1s_grid_gpu[qs3 | (hi3 << 8)]);

    out0 = i32vec4((grid0 >> 0) & 0x0F0F0F0F,
                   (grid0 >> 4) & 0x0F0F0F0F,
                   (grid1 >> 0) & 0x0F0F0F0F,
                   (grid1 >> 4) & 0x0F0F0F0F);
    out1 = i32vec4((grid2 >> 0) & 0x0F0F0F0F,
                   (grid2 >> 4) & 0x0F0F0F0F,
                   (grid3 >> 0) & 0x0F0F0F0F,
                   (grid3 >> 4) & 0x0F0F0F0F);
}

vec2 get_dm(uint ib, uint iqs) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;

    const float d = float(data_a[ib].d);
    const float dl = d * float(2 * bitfieldExtract(qh, 12, 3) + 1);

    // the -1 cancels out the bias in iq1s_grid_gpu
    return FLOAT_TYPEV2(dl, dl * (delta - 1));
}

FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    int32_t q_sum = 0;

    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    i32vec4 qs_a0;
    i32vec4 qs_a1;
    repack8(ib_k, iqs_k, qs_a0, qs_a1);

    const vec2 dm = get_dm(ib_k, iqs_k);

    q_sum += dotPacked4x8EXT(qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(qs_a1.w, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(dm.x) * float(q_sum) + float(dm.y) * float(cache_b_ds.y));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    i32vec4 qs_a0;
    i32vec4 qs_a1;
    repack8(ib_k, iqs_k, qs_a0, qs_a1);

    const vec2 dm = get_dm(ib_k, iqs_k);

    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(qs_a0.x, cache_b_qs_cols[c][0]);
        q_sum += dotPacked4x8EXT(qs_a0.y, cache_b_qs_cols[c][1]);
        q_sum += dotPacked4x8EXT(qs_a0.z, cache_b_qs_cols[c][2]);
        q_sum += dotPacked4x8EXT(qs_a0.w, cache_b_qs_cols[c][3]);
        q_sum += dotPacked4x8EXT(qs_a1.x, cache_b_qs_cols[c][4]);
        q_sum += dotPacked4x8EXT(qs_a1.y, cache_b_qs_cols[c][5]);
        q_sum += dotPacked4x8EXT(qs_a1.z, cache_b_qs_cols[c][6]);
        q_sum += dotPacked4x8EXT(qs_a1.w, cache_b_qs_cols[c][7]);
        temp[c][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[c].x) * float(dm.x) * float(q_sum) + float(dm.y) * float(cache_b_ds_cols[c].y));
    }
}
#endif

#if defined(DATA_A_IQ1_M)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    const uint ib32 = iqs_k / 32;
    const uint ib64 = ib32 / 2;

    const uint16_t[4] scales = data_a[ib_k].scales;
    const u16vec4 s = u16vec4(scales[0], scales[1], scales[2], scales[3]) >> 12;
    const float d = float(unpackHalf2x16(s.x | (s.y << 4) | (s.z << 8) | (s.w << 12)).x);

    const uint qs32 = data_a_packed32[ib_k].qs[ib32];
    const uint qh16 = data_a_packed16[ib_k].qh[ib32];

    float sum = 0;
    const uint sc = data_a[ib_k].scales[ib64];
    [[unroll]] for (int l = 0; l < 4; ++l) {
        const uint ib16 = 2 * ib32 + l / 2;
        const float dl = d * (2 * bitfieldExtract(sc, 3 * int(ib16 & 3), 3) + 1);
        const uint qh = qh16 >> (4 * l);
        const uint qs = (qs32 >> (8 * l)) & 0xFF;
        const float delta = ((qh & 8) != 0) ? -IQ1M_DELTA : IQ1M_DELTA;

        const int32_t grid = int32_t(iq1s_grid_gpu[qs | ((qh & 7) << 8)]);

        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT((grid >> 0) & 0x0F0F0F0F, cache_b_qs[2 * l + 0]);
        q_sum += dotPacked4x8EXT((grid >> 4) & 0x0F0F0F0F, cache_b_qs[2 * l + 1]);

        int32_t y_sum = 0;
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 0]);
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 1]);

        // the -1 cancels out the bias in iq1s_grid_gpu
        sum += dl * (q_sum + y_sum * (delta - 1));
    }
    sum *= float(cache_b_ds.x);

    return sum;
}
#endif

#if defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S)
// Sign handling via a shared table of byte masks: iq_smask[s] = (mask for bits 0..3, mask for bits 4..7), 0xFF per negated byte.
// Grid bytes are in (0,128), so (b ^ 0xFF) + 1 = -b never carries into the next byte.
// 7-bit-sign types (ksigns: 8th bit = parity) bake the parity bit into a 128-entry table indexed by the raw 7 bits.
#if defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ3_XXS)
#define IQ_SMASK_N 128
#else
#define IQ_SMASK_N 256
#endif
shared uvec2 iq_smask[IQ_SMASK_N];
#define IQ_SMASK_INIT
void init_iq_smask() {
    [[unroll]] for (uint i0 = 0; i0 < IQ_SMASK_N; i0 += gl_WorkGroupSize.x) {
        const uint i = i0 + gl_LocalInvocationIndex.x;
        if (i < IQ_SMASK_N) {
            const uint s8 = IQ_SMASK_N == 128 ? (i | ((bitCount(i) & 1u) << 7)) : i;
            const uint lo = ((s8 & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint hi = ((s8 >> 4)   * 0x00204081u) & 0x01010101u;
            iq_smask[i] = uvec2(lo * 0xFFu, hi * 0xFFu);
        }
    }
}
// dot of 8 grid values (uvec2) with sign index s against cache_b_qs[2k], [2k+1]
int32_t iq_dot8(const uvec2 g, const uint s, const uint k) {
    const uvec2 m = iq_smask[s];
    return dotPacked4x8EXT(int32_t((g.x ^ m.x) + (m.x & 0x01010101u)), cache_b_qs[2 * k]) +
           dotPacked4x8EXT(int32_t((g.y ^ m.y) + (m.y & 0x01010101u)), cache_b_qs[2 * k + 1]);
}
void iq_dot8_cols(const uvec2 g, const uint s, const uint k, inout int32_t acc[NUM_COLS]) {
    const uvec2 m = iq_smask[s];
    const int32_t a0 = int32_t((g.x ^ m.x) + (m.x & 0x01010101u));
    const int32_t a1 = int32_t((g.y ^ m.y) + (m.y & 0x01010101u));
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
        acc[c] += dotPacked4x8EXT(a0, cache_b_qs_cols[c][2 * k]) +
                  dotPacked4x8EXT(a1, cache_b_qs_cols[c][2 * k + 1]);
    }
}
#endif

#if defined(DATA_A_IQ2_XXS)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint qs01 = uint(data_a_packed16[ib].qs[4 * ib32 + 0]) | (uint(data_a_packed16[ib].qs[4 * ib32 + 1]) << 16);
    const uint signscale = uint(data_a_packed16[ib].qs[4 * ib32 + 2]) | (uint(data_a_packed16[ib].qs[4 * ib32 + 3]) << 16);
    int32_t q_sum = 0;
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uvec2 g = iq2xxs_grid[(qs01 >> (8 * k)) & 0xFF];
        q_sum += iq_dot8(g, bitfieldExtract(signscale, 7 * int(k), 7), k);
    }
    const float db = float(data_a[ib].d) * 0.25 * (0.5 + float(signscale >> 28));
    return FLOAT_TYPE(float(cache_b_ds.x) * db * float(q_sum));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint qs01 = uint(data_a_packed16[ib].qs[4 * ib32 + 0]) | (uint(data_a_packed16[ib].qs[4 * ib32 + 1]) << 16);
    const uint signscale = uint(data_a_packed16[ib].qs[4 * ib32 + 2]) | (uint(data_a_packed16[ib].qs[4 * ib32 + 3]) << 16);
    int32_t q_sum[NUM_COLS];
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) { q_sum[c] = 0; }
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uvec2 g = iq2xxs_grid[(qs01 >> (8 * k)) & 0xFF];
        iq_dot8_cols(g, bitfieldExtract(signscale, 7 * int(k), 7), k, q_sum);
    }
    const float db = float(data_a[ib].d) * 0.25 * (0.5 + float(signscale >> 28));
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
        temp[c][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[c].x) * db * float(q_sum[c]));
    }
}
#endif

#if defined(DATA_A_IQ2_XS)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    int32_t q_sum0 = 0, q_sum1 = 0;
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uint qs = uint(data_a[ib].qs[4 * ib32 + k]);
        const int32_t s = iq_dot8(iq2xs_grid[qs & 511], qs >> 9, k);
        if (k < 2) { q_sum0 += s; } else { q_sum1 += s; }
    }
    const uint sc = uint(data_a[ib].scales[ib32]);
    const float d = float(data_a[ib].d) * 0.25;
    const float sum = d * ((0.5 + float(sc & 0xF)) * float(q_sum0) + (0.5 + float(sc >> 4)) * float(q_sum1));
    return FLOAT_TYPE(float(cache_b_ds.x) * sum);
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    int32_t q_sum0[NUM_COLS], q_sum1[NUM_COLS];
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) { q_sum0[c] = 0; q_sum1[c] = 0; }
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uint qs = uint(data_a[ib].qs[4 * ib32 + k]);
        const uvec2 g = iq2xs_grid[qs & 511];
        if (k < 2) {
            iq_dot8_cols(g, qs >> 9, k, q_sum0);
        } else {
            iq_dot8_cols(g, qs >> 9, k, q_sum1);
        }
    }
    const uint sc = uint(data_a[ib].scales[ib32]);
    const float d = float(data_a[ib].d) * 0.25;
    const float s0 = 0.5 + float(sc & 0xF);
    const float s1 = 0.5 + float(sc >> 4);
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
        const float sum = d * (s0 * float(q_sum0[c]) + s1 * float(q_sum1[c]));
        temp[c][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[c].x) * sum);
    }
}
#endif

#if defined(DATA_A_IQ2_S)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint qs = uint(data_a_packed16[ib].qs[2 * ib32]) | (uint(data_a_packed16[ib].qs[2 * ib32 + 1]) << 16);
    const uint sg = uint(data_a_packed16[ib].qs[QUANT_K / 16 + 2 * ib32]) | (uint(data_a_packed16[ib].qs[QUANT_K / 16 + 2 * ib32 + 1]) << 16);
    const uint qh = uint(data_a[ib].qh[ib32]);
    int32_t q_sum0 = 0, q_sum1 = 0;
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uint idx = ((qs >> (8 * k)) & 0xFF) | (((qh >> (2 * k)) & 3) << 8);
        const int32_t s = iq_dot8(iq2s_grid[idx], (sg >> (8 * k)) & 0xFF, k);
        if (k < 2) { q_sum0 += s; } else { q_sum1 += s; }
    }
    const uint sc = uint(data_a[ib].scales[ib32]);
    const float d = float(data_a[ib].d) * 0.25;
    const float sum = d * ((0.5 + float(sc & 0xF)) * float(q_sum0) + (0.5 + float(sc >> 4)) * float(q_sum1));
    return FLOAT_TYPE(float(cache_b_ds.x) * sum);
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint qs = uint(data_a_packed16[ib].qs[2 * ib32]) | (uint(data_a_packed16[ib].qs[2 * ib32 + 1]) << 16);
    const uint sg = uint(data_a_packed16[ib].qs[QUANT_K / 16 + 2 * ib32]) | (uint(data_a_packed16[ib].qs[QUANT_K / 16 + 2 * ib32 + 1]) << 16);
    const uint qh = uint(data_a[ib].qh[ib32]);
    int32_t q_sum0[NUM_COLS], q_sum1[NUM_COLS];
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) { q_sum0[c] = 0; q_sum1[c] = 0; }
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uint idx = ((qs >> (8 * k)) & 0xFF) | (((qh >> (2 * k)) & 3) << 8);
        const uvec2 g = iq2s_grid[idx];
        if (k < 2) {
            iq_dot8_cols(g, (sg >> (8 * k)) & 0xFF, k, q_sum0);
        } else {
            iq_dot8_cols(g, (sg >> (8 * k)) & 0xFF, k, q_sum1);
        }
    }
    const uint sc = uint(data_a[ib].scales[ib32]);
    const float d = float(data_a[ib].d) * 0.25;
    const float s0 = 0.5 + float(sc & 0xF);
    const float s1 = 0.5 + float(sc >> 4);
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
        const float sum = d * (s0 * float(q_sum0[c]) + s1 * float(q_sum1[c]));
        temp[c][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[c].x) * sum);
    }
}
#endif

#if defined(DATA_A_IQ3_XXS)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint signscale = uint(data_a_packed16[ib].qs[QUANT_K / 8 + 2 * ib32]) | (uint(data_a_packed16[ib].qs[QUANT_K / 8 + 2 * ib32 + 1]) << 16);
    int32_t q_sum = 0;
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uint q2 = uint(data_a_packed16[ib].qs[4 * ib32 + k]);
        const uvec2 g = uvec2(iq3xxs_grid[q2 & 0xFF], iq3xxs_grid[q2 >> 8]);
        q_sum += iq_dot8(g, bitfieldExtract(signscale, 7 * int(k), 7), k);
    }
    const float db = float(data_a[ib].d) * 0.5 * (0.5 + float(signscale >> 28));
    return FLOAT_TYPE(float(cache_b_ds.x) * db * float(q_sum));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint signscale = uint(data_a_packed16[ib].qs[QUANT_K / 8 + 2 * ib32]) | (uint(data_a_packed16[ib].qs[QUANT_K / 8 + 2 * ib32 + 1]) << 16);
    int32_t q_sum[NUM_COLS];
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) { q_sum[c] = 0; }
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uint q2 = uint(data_a_packed16[ib].qs[4 * ib32 + k]);
        const uvec2 g = uvec2(iq3xxs_grid[q2 & 0xFF], iq3xxs_grid[q2 >> 8]);
        iq_dot8_cols(g, bitfieldExtract(signscale, 7 * int(k), 7), k, q_sum);
    }
    const float db = float(data_a[ib].d) * 0.5 * (0.5 + float(signscale >> 28));
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
        temp[c][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[c].x) * db * float(q_sum[c]));
    }
}
#endif

#if defined(DATA_A_IQ3_S)
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint qh = uint(data_a[ib].qh[ib32]);
    const uint sg = uint(data_a_packed16[ib].signs[2 * ib32]) | (uint(data_a_packed16[ib].signs[2 * ib32 + 1]) << 16);
    int32_t q_sum = 0;
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uint q2 = uint(data_a_packed16[ib].qs[4 * ib32 + k]);
        const uvec2 g = uvec2(iq3s_grid[(q2 & 0xFF) | (((qh >> (2 * k)) & 1) << 8)],
                              iq3s_grid[(q2 >> 8)   | (((qh >> (2 * k + 1)) & 1) << 8)]);
        q_sum += iq_dot8(g, (sg >> (8 * k)) & 0xFF, k);
    }
    const uint scale = (uint(data_a[ib].scales[ib32 / 2]) >> (4 * (ib32 & 1))) & 0xF;
    const float db = float(data_a[ib].d) * float(1 + 2 * scale);
    return FLOAT_TYPE(float(cache_b_ds.x) * db * float(q_sum));
}
#define HAS_MMVQ_COLS
void mmvq_dot_product_cols(const uint ib_a, const uint iqs, inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint row_idx) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint qh = uint(data_a[ib].qh[ib32]);
    const uint sg = uint(data_a_packed16[ib].signs[2 * ib32]) | (uint(data_a_packed16[ib].signs[2 * ib32 + 1]) << 16);
    int32_t q_sum[NUM_COLS];
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) { q_sum[c] = 0; }
    [[unroll]] for (uint k = 0; k < 4; ++k) {
        const uint q2 = uint(data_a_packed16[ib].qs[4 * ib32 + k]);
        const uvec2 g = uvec2(iq3s_grid[(q2 & 0xFF) | (((qh >> (2 * k)) & 1) << 8)],
                              iq3s_grid[(q2 >> 8)   | (((qh >> (2 * k + 1)) & 1) << 8)]);
        iq_dot8_cols(g, (sg >> (8 * k)) & 0xFF, k, q_sum);
    }
    const uint scale = (uint(data_a[ib].scales[ib32 / 2]) >> (4 * (ib32 & 1))) & 0xF;
    const float db = float(data_a[ib].d) * float(1 + 2 * scale);
    [[unroll]] for (uint c = 0; c < NUM_COLS; ++c) {
        temp[c][row_idx] += FLOAT_TYPE(float(cache_b_ds_cols[c].x) * db * float(q_sum[c]));
    }
}
#endif
