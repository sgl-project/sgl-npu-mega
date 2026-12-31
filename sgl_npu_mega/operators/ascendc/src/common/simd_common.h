// SPDX-License-Identifier: Apache-2.0
// Shared Ascend 950DT (dav-3510) SIMD Primitives (BF16, MXFP8, MXFP4, Sinkhorn, Head RMSNorm).
#pragma once

#include "c_api/asc_simd.h"
#include <stdint.h>
#include <type_traits>

namespace dsv41 {

// Round FP32 vector to BF16 (RNE) and unpack back to FP32 in the even half.
__simd_callee__ inline vector_float bf16_rne(vector_float x, vector_bool mask) {
    vector_bfloat16_t q = asc_float2bfloat16_rn(x, mask, ASC_POSITION_EVEN);
    return asc_bfloat162float(q, mask, ASC_POSITION_EVEN);
}

__simd_callee__ inline vector_float load_bf16(__ubuf__ bfloat16_t* src, vector_bool m) {
    return asc_bfloat162float(asc_loadalign_unpack(src), m, ASC_POSITION_EVEN);
}

__simd_callee__ inline vector_float save_bf16(__ubuf__ bfloat16_t* dst, vector_float v, vector_bool m) {
    vector_bfloat16_t q = asc_float2bfloat16_rn(v, m, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t*)dst, reinterpret_cast<vector_uint32_t&>(q), m);
    return asc_bfloat162float(q, m, ASC_POSITION_EVEN);
}

__simd_callee__ inline vector_float sink_sum4(
        vector_float x, vector_uint32_t a, vector_uint32_t b, vector_bool m) {
    vector_float p = asc_add(x, asc_gather(x, a), m);
    return asc_add(p, asc_gather(p, b), m);
}

// Reduce [32, 64] Split-K cube partials into 24-col sums in lanes 0..23.
__simd_callee__ inline vector_float hc_sink_cube_reduce32(
        __ubuf__ float* cube_32x64, vector_uint32_t j, vector_bool all) {
    vector_float u48 = asc_loadalign(cube_32x64);
    for (uint16_t k = 1u; k < 32u; ++k) {
        u48 = asc_add(u48, asc_loadalign(cube_32x64 + k * 64u), all);
    }
    vector_uint32_t sh24 = asc_and(asc_add_scalar(j, 24u, all), asc_duplicate_scalar(63u, all), all);
    return asc_add(u48, asc_gather(u48, sh24), all);
}

// Compute mHC next_pre / next_post / 4x4 Sinkhorn comb from reduced cube sums + joint SS.
template <unsigned FixedRounds = 0u>
__simd_callee__ inline void hc_sink_cube_finalize(
        vector_float sums, vector_float joint,
        __ubuf__ float* base, __ubuf__ float* scale,
        __ubuf__ float* outputs, vector_uint32_t j,
        float eps, float rms, unsigned rounds, vector_bool all) {
    vector_bool four = asc_create_mask_b32(PAT_VL4);
    vector_bool eight = asc_create_mask_b32(PAT_VL8);
    vector_bool sixteen = asc_create_mask_b32(PAT_VL16);

    vector_float one = asc_duplicate_scalar(1.0f, all);
    vector_float mean = asc_div(joint, asc_duplicate_scalar(20480.0f, all), all);
    vector_float inv = asc_div(one, asc_sqrt(asc_add_scalar(mean, rms, all), all), all);
    vector_uint32_t col = asc_min_scalar(j, 23u, all);
    vector_uint32_t grp = asc_min_scalar(asc_shiftright_scalar(j, 2, all), 2u, all);
    vector_float v = asc_mul(asc_gather(sums, col), inv, all);
    vector_float w = asc_gather(asc_loadalign(scale), grp);
    vector_float logits = asc_add(asc_mul(v, w, all), asc_gather(asc_loadalign(base), col), all);

    vector_float e = asc_exp(asc_neg(logits, eight), eight);
    vector_float sig = asc_div(one, asc_add_scalar(e, 1.0f, eight), eight);
    vector_uint32_t post_idx = asc_add_scalar(asc_and(j, asc_duplicate_scalar(3u), all), 4u, all);
    asc_storealign(outputs, asc_add_scalar(sig, eps, four), four);
    asc_storealign(outputs + 64u, asc_mul_scalar(asc_gather(sig, post_idx), 2.0f, four), four);

    vector_uint32_t mat = asc_add_scalar(asc_and(j, asc_duplicate_scalar(15u), all), 8u, all);
    vector_float z = asc_gather(logits, mat);
    vector_uint32_t r1 = asc_xor(j, asc_duplicate_scalar(1u), all);
    vector_uint32_t r2 = asc_xor(j, asc_duplicate_scalar(2u), all);
    vector_uint32_t c1 = asc_xor(j, asc_duplicate_scalar(4u), all);
    vector_uint32_t c2 = asc_xor(j, asc_duplicate_scalar(8u), all);
    vector_float eps_v = asc_duplicate_scalar(eps, sixteen);

    vector_float peak = asc_max(z, asc_gather(z, r1), sixteen);
    peak = asc_max(peak, asc_gather(peak, r2), sixteen);
    z = asc_exp(asc_sub(z, peak, sixteen), sixteen);
    z = asc_add(asc_div(z, sink_sum4(z, r1, r2, sixteen), sixteen), eps_v, sixteen);
    z = asc_div(z, asc_add(sink_sum4(z, c1, c2, sixteen), eps_v, sixteen), sixteen);
    if constexpr (FixedRounds > 0u) {
        (void)rounds;
        for (uint16_t rd = 1u; rd < FixedRounds; ++rd) {
            z = asc_div(z, asc_add(sink_sum4(z, r1, r2, sixteen), eps_v, sixteen), sixteen);
            z = asc_div(z, asc_add(sink_sum4(z, c1, c2, sixteen), eps_v, sixteen), sixteen);
        }
    } else {
        for (unsigned rd = 1u; rd < rounds; ++rd) {
            z = asc_div(z, asc_add(sink_sum4(z, r1, r2, sixteen), eps_v, sixteen), sixteen);
            z = asc_div(z, asc_add(sink_sum4(z, c1, c2, sixteen), eps_v, sixteen), sixteen);
        }
    }
    asc_storealign(outputs + 128u, z, sixteen);
}

// Cube Sinkhorn VF reducing NumParts (40 or 64) x 64 SS rows for token `tok`.
template <uint16_t NumParts>
__simd_vf__ inline void hc_sink_cube_parts_vf(
        __ubuf__ float* cube_32x64, __ubuf__ float* ss_res_parts,
        __ubuf__ float* base, __ubuf__ float* scale,
        __ubuf__ float* outputs, unsigned tok, float eps, float rms, unsigned rounds) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(int32_t(0));
    vector_uint32_t j = reinterpret_cast<vector_uint32_t&>(lanes);

    vector_float sums = hc_sink_cube_reduce32(cube_32x64, j, all);
    vector_float ss_all = asc_loadalign(ss_res_parts);
    for (uint16_t p = 1u; p < NumParts; ++p) {
        ss_all = asc_add(ss_all, asc_loadalign(ss_res_parts + p * 64u), all);
    }
    vector_float joint = asc_gather(ss_all, asc_duplicate_scalar(tok, all));
    hc_sink_cube_finalize<0u>(sums, joint, base, scale, outputs, j, eps, rms, rounds, all);
}

// MXFP8 quantize 64 FP32 lanes into 64 FP8 bytes + return packed (e0 | e1<<8) scale pair.
__simd_callee__ inline vector_uint32_t encode_vec64_get_pair16(
        __ubuf__ uint8_t* code_dst, vector_float y,
        vector_uint32_t repeat2, vector_uint32_t repeat32,
        vector_bool all, vector_bool bytes) {
    vector_uint32_t one = asc_duplicate_scalar(1u, all), sign_bit = asc_duplicate_scalar(128u, all);
    vector_uint32_t mask8 = asc_duplicate_scalar(0xffu, all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float mag = asc_abs(y, all);
    vector_float blocks = asc_reduce_max_datablock(mag, all);
    vector_float peaks = asc_max_scalar(asc_reduce_max_datablock(asc_gather(blocks, repeat2), all), 1.e-4f, all);
    vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peaks), 0x1fffffu, all);
    vector_uint32_t exps = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);
    vector_uint32_t e = asc_gather(exps, repeat32);
    vector_uint32_t base = asc_add_scalar(e, -6u, all);
    vector_uint32_t bias = asc_shiftleft_scalar(base, 23, all);
    vector_float normal = reinterpret_cast<vector_float&>(bias);
    vector_bool low = asc_lt(mag, normal, all);
    vector_float z = asc_add(mag, asc_select(normal, zero, low), all);
    vector_uint32_t bits = reinterpret_cast<vector_uint32_t&>(z);
    vector_uint32_t odd = asc_and(asc_shiftright_scalar(bits, 20, all), one, all);
    vector_uint32_t rounded = asc_add(asc_add_scalar(bits, 0x7ffffu, all), odd, all);
    vector_uint32_t offset = asc_select(base, asc_add_scalar(base, -1u, all), low);
    vector_uint32_t raw = asc_sub(asc_shiftright_scalar(rounded, 20, all), asc_shiftleft_scalar(offset, 3, all), all);
    vector_uint32_t input = reinterpret_cast<vector_uint32_t&>(y);
    vector_uint32_t sign = asc_and(asc_shiftright_scalar(input, 24, all), sign_bit, all);
    asc_storealign(code_dst, asc_pack_to_low(asc_pack_to_low(asc_or(raw, sign, all))), bytes);
    vector_uint32_t e0 = asc_and(asc_gather(exps, asc_duplicate_scalar(0u, all)), mask8, all);
    vector_uint32_t e1 = asc_and(asc_gather(exps, asc_duplicate_scalar(1u, all)), mask8, all);
    return asc_or(e0, asc_shiftleft_scalar(e1, 8, all), all);
}

__simd_callee__ inline vector_uint32_t set_u16_slot(
        vector_uint32_t sa_vec, vector_uint32_t p16, unsigned u16_idx,
        vector_int32_t lane, vector_bool all) {
    const unsigned word = u16_idx >> 1;
    const bool hi = (u16_idx & 1u) != 0u;
    vector_bool hit = asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(word), all), all);
    vector_uint32_t nv = hi ? asc_or(asc_and(sa_vec, asc_duplicate_scalar(0x0000ffffu, all), all),
                                     asc_shiftleft_scalar(p16, 16, all), all)
                            : asc_or(asc_and(sa_vec, asc_duplicate_scalar(0xffff0000u, all), all), p16, all);
    return asc_select(nv, sa_vec, hit);
}

// Indexed-Q partial interleaved RoPE + OCP MXFP4 (scale_alg=0, RNE) encode for 128 dims.
// InT = float (BS=1 attn_normal) or bfloat16_t (MB attn_normal_mb).
template <typename InT>
__simd_vf__ inline void vf_index_q_rope_mx4_128(
        __ubuf__ uint8_t* code_64, __ubuf__ uint8_t* scale_64,
        __ubuf__ InT* iq_128, __ubuf__ float* cs_64) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool bytes32 = asc_create_mask_b8(PAT_VL32);
    vector_bool pair = asc_create_mask_b8(PAT_VL2);
    vector_int32_t lane_i = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(lane_i);
    vector_uint32_t zero_u = asc_duplicate_scalar(0u);
    vector_uint32_t one_u = asc_duplicate_scalar(1u);
    vector_uint32_t eight_u = asc_duplicate_scalar(8u);
    vector_uint32_t v254 = asc_duplicate_scalar(254u);
    vector_float zero_f = asc_duplicate_scalar(0.0f);

    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);
    vector_uint32_t even_idx = asc_shiftleft_scalar(lane, 1, all);
    vector_uint32_t odd_idx = asc_add_scalar(even_idx, 1u, all);

    vector_float y0, x1;
    if constexpr (std::is_same_v<InT, bfloat16_t>) {
        y0 = asc_bfloat162float(asc_loadalign_unpack(iq_128), all, ASC_POSITION_EVEN);
        x1 = asc_bfloat162float(asc_loadalign_unpack(iq_128 + 64u), all, ASC_POSITION_EVEN);
    } else {
        y0 = bf16_rne(asc_loadalign(iq_128), all);
        x1 = bf16_rne(asc_loadalign(iq_128 + 64u), all);
    }
    vector_float cs = asc_loadalign(cs_64);
    vector_uint32_t bit0 = asc_and(lane, one_u, all);
    vector_bool is_odd = asc_eq(reinterpret_cast<vector_int32_t&>(bit0), asc_duplicate_scalar(int32_t(1)), all);
    vector_uint32_t other_idx = asc_select(asc_sub(lane, one_u, all), asc_add(lane, one_u, all), is_odd);
    vector_float c_v = asc_gather(cs, repeat2);
    vector_float s_v = asc_gather(cs, asc_add_scalar(repeat2, 32u, all));
    vector_float x_swap = asc_gather(x1, other_idx);
    vector_float s_signed = asc_select(s_v, asc_neg(s_v, all), is_odd);
    vector_float y1 = bf16_rne(asc_add(asc_mul(x1, c_v, all), asc_mul(x_swap, s_signed, all), all), all);

    vector_uint32_t mask_ff = asc_duplicate_scalar(0xFFu);
    vector_int32_t two_i = asc_duplicate_scalar(int32_t(2));
    vector_int32_t max_e_i = asc_duplicate_scalar(int32_t(253));
    vector_int32_t zero_i = asc_duplicate_scalar(int32_t(0));
    #pragma unroll
    for (uint16_t half = 0u; half < 2u; ++half) {
        vector_float y = (half == 0u) ? y0 : y1;
        vector_float mag = asc_abs(y, all);
        vector_float blocks = asc_reduce_max_datablock(mag, all);
        vector_float peaks = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
        vector_uint32_t p_bits = reinterpret_cast<vector_uint32_t&>(peaks);
        vector_uint32_t raw_e_u = asc_and(asc_shiftright_scalar(p_bits, 23, all), mask_ff, all);
        vector_int32_t raw_e_i = reinterpret_cast<vector_int32_t&>(raw_e_u);
        vector_bool nz = asc_gt(raw_e_i, two_i, all);
        vector_int32_t exps_i = asc_select(asc_sub(raw_e_i, two_i, all), zero_i, nz);
        exps_i = asc_min(exps_i, max_e_i, all);
        vector_uint32_t exps = reinterpret_cast<vector_uint32_t&>(exps_i);
        asc_storealign(scale_64 + 32u * half, asc_pack_to_low(asc_pack_to_low(exps)), pair);

        vector_uint32_t e = asc_gather(exps, repeat32);
        vector_bool e_nz = asc_gt(reinterpret_cast<vector_int32_t&>(e), zero_i, all);
        vector_uint32_t inv_bits = asc_shiftleft_scalar(asc_sub(v254, e, all), 23, all);
        vector_float inv_f = asc_select(reinterpret_cast<vector_float&>(inv_bits), zero_f, e_nz);
        vector_float a = asc_mul(mag, inv_f, all);

        vector_uint32_t c = asc_select(one_u, zero_u, asc_gt(a, asc_duplicate_scalar(0.25f), all));
        c = asc_add(c, asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(0.75f), all)), all);
        c = asc_add(c, asc_select(one_u, zero_u, asc_gt(a, asc_duplicate_scalar(1.25f), all)), all);
        c = asc_add(c, asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(1.75f), all)), all);
        c = asc_add(c, asc_select(one_u, zero_u, asc_gt(a, asc_duplicate_scalar(2.5f),  all)), all);
        c = asc_add(c, asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(3.5f),  all)), all);
        c = asc_add(c, asc_select(one_u, zero_u, asc_gt(a, asc_duplicate_scalar(5.0f),  all)), all);
        vector_uint32_t sign = asc_select(eight_u, zero_u, asc_lt(y, zero_f, all));
        vector_uint32_t nib = asc_or(c, sign, all);

        vector_uint32_t lo_nib = asc_gather(nib, even_idx);
        vector_uint32_t hi_nib = asc_shiftleft_scalar(asc_gather(nib, odd_idx), 4, all);
        vector_uint32_t packed = asc_or(lo_nib, hi_nib, all);
        asc_storealign(code_64 + 32u * half, asc_pack_to_low(asc_pack_to_low(packed)), bytes32);
    }
}

// Pure-PIPE_V direct-NZ OCP MXFP4 encoder for a [rows_mt <= 16, 128] FP32 tile (1024 B code + 64 B scale).
__simd_vf__ inline void vf_mx4_encode_128_nz_tile(
        __ubuf__ uint8_t* code_1024, __ubuf__ uint8_t* sa_64,
        __ubuf__ float* x_tile, uint16_t rows_mt) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool bytes32 = asc_create_mask_b8(PAT_VL32);
    vector_bool m_u16_32 = asc_create_mask_b16(PAT_VL32);
    vector_int32_t index = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(index);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);
    vector_uint32_t even_idx = asc_shiftleft_scalar(lane, 1, all);
    vector_uint32_t odd_idx  = asc_add_scalar(even_idx, 1u, all);
    vector_uint32_t zero_idx = asc_duplicate_scalar(0u, all);
    vector_uint32_t one_idx  = asc_duplicate_scalar(1u, all);
    vector_uint32_t zero_u   = asc_duplicate_scalar(0u);
    vector_uint32_t one_u    = asc_duplicate_scalar(1u);
    vector_uint32_t eight_u  = asc_duplicate_scalar(8u);
    vector_uint32_t v254     = asc_duplicate_scalar(254u);
    vector_float zero_f      = asc_duplicate_scalar(0.0f);
    vector_uint8_t zero8     = asc_duplicate_scalar(static_cast<uint8_t>(0u));

    vector_uint32_t sa_pairs = asc_duplicate_scalar(0x00007f7fu, all);
    for (uint16_t r = 0u; r < rows_mt; ++r) {
        for (uint16_t k = 0u; k < 2u; ++k) {
            vector_float y = asc_loadalign(x_tile + static_cast<unsigned>(r) * 128u + static_cast<unsigned>(k) * 64u);
            vector_float mag = asc_abs(y, all);
            vector_float blocks = asc_reduce_max_datablock(mag, all);
            vector_float peaks = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
            peaks = asc_max_scalar(peaks, 1.e-4f, all);
            vector_float q = asc_mul_scalar(peaks, (1.0f / 6.0f), all);
            vector_uint32_t q_bits = reinterpret_cast<vector_uint32_t&>(q);
            vector_uint32_t exps = asc_shiftright_scalar(asc_add_scalar(q_bits, 0x7FFFFFu, all), 23, all);

            vector_uint32_t e0 = asc_gather(exps, zero_idx);
            vector_uint32_t e1 = asc_gather(exps, one_idx);
            vector_uint32_t pair_u32 = asc_or(e0, asc_shiftleft_scalar(e1, 8, all), all);
            sa_pairs = asc_select(pair_u32, sa_pairs,
                                  asc_eq(index, asc_duplicate_scalar(static_cast<int32_t>(k * 16u + r), all), all));

            vector_uint32_t e = asc_gather(exps, repeat32);
            vector_uint32_t inv_bits = asc_shiftleft_scalar(asc_sub(v254, e, all), 23, all);
            vector_float a = asc_mul(mag, reinterpret_cast<vector_float&>(inv_bits), all);

            vector_uint32_t c = asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(0.25f), all));
            c = asc_add(c, asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(0.75f), all)), all);
            c = asc_add(c, asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(1.25f), all)), all);
            c = asc_add(c, asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(1.75f), all)), all);
            c = asc_add(c, asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(2.5f),  all)), all);
            c = asc_add(c, asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(3.5f),  all)), all);
            c = asc_add(c, asc_select(one_u, zero_u, asc_ge(a, asc_duplicate_scalar(5.0f),  all)), all);
            vector_uint32_t sign = asc_select(eight_u, zero_u, asc_lt(y, zero_f, all));
            vector_uint32_t nib = asc_or(c, sign, all);

            vector_uint32_t lo_nib = asc_gather(nib, even_idx);
            vector_uint32_t hi_nib = asc_shiftleft_scalar(asc_gather(nib, odd_idx), 4, all);
            vector_uint32_t packed = asc_or(lo_nib, hi_nib, all);
            asc_storealign(code_1024 + static_cast<unsigned>(k) * 512u + static_cast<unsigned>(r) * 32u,
                           asc_pack_to_low(asc_pack_to_low(packed)), bytes32);
        }
    }
    for (uint16_t r = rows_mt; r < 16u; ++r) {
        asc_storealign(code_1024 + 0u   + static_cast<unsigned>(r) * 32u, zero8, bytes32);
        asc_storealign(code_1024 + 512u + static_cast<unsigned>(r) * 32u, zero8, bytes32);
    }
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(sa_64), asc_pack_to_low(sa_pairs), m_u16_32);
}

// mHC combine tile (exact BF16-RNE, <=16 rows/chunk for T<=64) shared by epilogue and vocab.
__simd_vf__ inline void vf_mx4_mb_head_stage1_tile(
        __ubuf__ float* raw_mt, __ubuf__ float* ssq_mt,
        __ubuf__ bfloat16_t* h_mt, __ubuf__ float* pre_ub,
        unsigned b0, unsigned rows_mt) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m8 = asc_create_mask_b32(PAT_VL8);
    vector_float zero = asc_duplicate_scalar(0.0f, all);

    for (unsigned lb = 0u; lb < rows_mt; ++lb) {
        const unsigned b = b0 + lb;
        __ubuf__ bfloat16_t* h_bf16 = h_mt + lb * 4u * 128u;
        const unsigned p_blk = (b >> 4) * 64u;
        const unsigned p_off = (b & 15u) * 4u;
        vector_float pv = asc_loadalign(pre_ub + p_blk);

        vector_float raw0 = zero;
        vector_float raw1 = zero;
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            vector_float pj = asc_gather(pv, asc_duplicate_scalar(p_off + j, all));
            vector_float h0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + j * 128u), all, ASC_POSITION_EVEN);
            vector_float h1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + j * 128u + 64u), all, ASC_POSITION_EVEN);
            raw0 = asc_add(raw0, asc_mul(h0, pj, all), all);
            raw1 = asc_add(raw1, asc_mul(h1, pj, all), all);
        }
        raw0 = bf16_rne(raw0, all);
        raw1 = bf16_rne(raw1, all);
        asc_storealign(raw_mt + lb * 128u, raw0, all);
        asc_storealign(raw_mt + lb * 128u + 64u, raw1, all);
        vector_float sr = asc_add(asc_mul(raw0, raw0, all), asc_mul(raw1, raw1, all), all);
        asc_storealign(ssq_mt + lb * 8u, asc_reduce_sum(sr, all), m8);
    }
}

// RMSNorm -> BF16-RNE producing both x_tile_bf16 (for exact rescore) and x_tile_f32 (for MX4 encode).
template <bool AllowFp32Norm = false, typename NormT = uint8_t>
__simd_vf__ inline void vf_mx4_mb_head_stage2_tile(
        __ubuf__ float* x_tile_f32, __ubuf__ bfloat16_t* x_tile_bf16,
        __ubuf__ float* raw_mt, __ubuf__ float* ssq_mt,
        __ubuf__ NormT* norm_ub, unsigned rows_mt, float eps, unsigned norm_is_bf16 = 1u) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_uint32_t lane_u = reinterpret_cast<vector_uint32_t&>(lane);
    vector_uint32_t mod8 = asc_and(lane_u, asc_duplicate_scalar(7u, all), all);
    vector_bool is_slot0 = asc_eq(reinterpret_cast<vector_int32_t&>(mod8), asc_duplicate_scalar(int32_t(0), all), all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float one = asc_duplicate_scalar(1.0f, all);
    vector_float inv_d = asc_duplicate_scalar(1.0f / 5120.0f, all);
    vector_float eps_v = asc_duplicate_scalar(eps, all);

    vector_float w0, w1;
    if constexpr (AllowFp32Norm) {
        if (norm_is_bf16) {
            __ubuf__ bfloat16_t* nb = reinterpret_cast<__ubuf__ bfloat16_t*>(norm_ub);
            w0 = asc_bfloat162float(asc_loadalign_unpack(nb), all, ASC_POSITION_EVEN);
            w1 = asc_bfloat162float(asc_loadalign_unpack(nb + 64u), all, ASC_POSITION_EVEN);
        } else {
            __ubuf__ float* nf = reinterpret_cast<__ubuf__ float*>(norm_ub);
            w0 = asc_loadalign(nf);
            w1 = asc_loadalign(nf + 64u);
        }
    } else {
        (void)norm_is_bf16;
        __ubuf__ bfloat16_t* nb = reinterpret_cast<__ubuf__ bfloat16_t*>(norm_ub);
        w0 = asc_bfloat162float(asc_loadalign_unpack(nb), all, ASC_POSITION_EVEN);
        w1 = asc_bfloat162float(asc_loadalign_unpack(nb + 64u), all, ASC_POSITION_EVEN);
    }

    for (unsigned lb = 0u; lb < rows_mt; ++lb) {
        __ubuf__ float* sp = ssq_mt + lb * 320u; // 40 active AIV slots * 8 floats = 5 vectors
        vector_float acc = asc_select(asc_loadalign(sp), zero, is_slot0);
        #pragma unroll
        for (unsigned k = 1u; k < 5u; ++k) {
            acc = asc_add(acc, asc_select(asc_loadalign(sp + k * 64u), zero, is_slot0), all);
        }
        vector_float ss = asc_duplicate(asc_reduce_sum(acc, all), all);
        vector_float inv = asc_div(one, asc_sqrt(asc_add(asc_mul(ss, inv_d, all), eps_v, all), all), all);
        vector_float r0 = asc_loadalign(raw_mt + lb * 128u);
        vector_float r1 = asc_loadalign(raw_mt + lb * 128u + 64u);
        vector_bfloat16_t b0 = asc_float2bfloat16_rn(asc_mul(asc_mul(r0, inv, all), w0, all), all, ASC_POSITION_EVEN);
        vector_bfloat16_t b1 = asc_float2bfloat16_rn(asc_mul(asc_mul(r1, inv, all), w1, all), all, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(x_tile_bf16 + lb * 128u),
                            reinterpret_cast<vector_uint32_t&>(b0), all);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(x_tile_bf16 + lb * 128u + 64u),
                            reinterpret_cast<vector_uint32_t&>(b1), all);
        asc_storealign(x_tile_f32 + lb * 128u, asc_bfloat162float(b0, all, ASC_POSITION_EVEN), all);
        asc_storealign(x_tile_f32 + lb * 128u + 64u, asc_bfloat162float(b1, all, ASC_POSITION_EVEN), all);
    }
}

// 64-AIV x 80-col head RMSNorm Stage 2 shared by epilogue and spec.
__simd_vf__ inline void vf_head_stage2(
        __ubuf__ float* out_ub, __ubuf__ float* raw_ub, __ubuf__ float* ssq_all,
        __ubuf__ float* norm_ub, unsigned B, float eps) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m16 = asc_lt(lane, asc_duplicate_scalar(int32_t(16), all), all);
    vector_uint32_t lane_u = reinterpret_cast<vector_uint32_t&>(lane);
    auto mod8 = asc_and(lane_u, asc_duplicate_scalar(7u, all), all);
    vector_bool is_slot0 = asc_eq(reinterpret_cast<vector_int32_t&>(mod8), asc_duplicate_scalar(int32_t(0), all), all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float one = asc_duplicate_scalar(1.0f, all);
    vector_float inv_d = asc_duplicate_scalar(1.0f / 5120.0f, all);
    vector_float eps_v = asc_duplicate_scalar(eps, all);
    vector_float w0 = asc_loadalign(norm_ub);
    vector_float w1 = asc_select(asc_loadalign(norm_ub + 64u), zero, m16);

    for (unsigned b = 0u; b < B; ++b) {
        __ubuf__ float* sp = ssq_all + b * 512u;
        vector_float acc = asc_select(asc_loadalign(sp), zero, is_slot0);
        for (unsigned k = 1u; k < 8u; ++k) {
            acc = asc_add(acc, asc_select(asc_loadalign(sp + k * 64u), zero, is_slot0), all);
        }
        vector_float ss = asc_duplicate(asc_reduce_sum(acc, all), all);
        vector_float inv = asc_div(one, asc_sqrt(asc_add(asc_mul(ss, inv_d, all), eps_v, all), all), all);
        vector_float r0 = asc_loadalign(raw_ub + b * 128u);
        vector_float r1 = asc_loadalign(raw_ub + b * 128u + 64u);
        asc_storealign(out_ub + b * 128u, bf16_rne(asc_mul(asc_mul(r0, inv, all), w0, all), all), all);
        asc_storealign(out_ub + b * 128u + 64u, bf16_rne(asc_mul(asc_mul(r1, inv, all), w1, all), all), all);
    }
}

// Exact BF16 x BF16 dot product over 5120 elements in FP32 (80 x 64-lane SIMD FMA).
__simd_vf__ inline void vf_dot_bf16_bf16_5120(
        __ubuf__ bfloat16_t* x_bf16, __ubuf__ bfloat16_t* w_bf16, __ubuf__ float* out_scalar) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float acc = asc_duplicate_scalar(0.0f);
    for (uint16_t i = 0u; i < 80u; ++i) {
        vector_float xv = asc_bfloat162float(asc_loadalign_unpack(x_bf16 + 64u * i), all, ASC_POSITION_EVEN);
        vector_float wv = asc_bfloat162float(asc_loadalign_unpack(w_bf16 + 64u * i), all, ASC_POSITION_EVEN);
        acc = asc_add(acc, asc_mul(xv, wv, all), all);
    }
    asc_storealign(out_scalar, asc_reduce_sum(acc, all), asc_create_mask_b32(PAT_VL8));
}

// Runtime-sized LUT nibble unpack (4x unrolled + tail) shared by moe and moe_mb.
__simd_vf__ inline void decode_mx4_runtime_vf(
        __ubuf__ uint8_t* dst, __ubuf__ uint8_t* src, __ubuf__ uint8_t* table, unsigned n_vec256) {
    vector_bool all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t lo = asc_loadalign(table);
    vector_uint8_t hi = asc_loadalign(table + 256u);
    uint16_t i = 0u;
    for (; i + 4u <= n_vec256; i += 4u) {
        vector_uint8_t x0 = asc_loadalign(src + (i + 0u) * 256u);
        vector_uint8_t x1 = asc_loadalign(src + (i + 1u) * 256u);
        vector_uint8_t x2 = asc_loadalign(src + (i + 2u) * 256u);
        vector_uint8_t x3 = asc_loadalign(src + (i + 3u) * 256u);
        asc_storealign(dst + (i + 0u) * 512u,        asc_gather(lo, x0), all);
        asc_storealign(dst + (i + 0u) * 512u + 256u, asc_gather(hi, x0), all);
        asc_storealign(dst + (i + 1u) * 512u,        asc_gather(lo, x1), all);
        asc_storealign(dst + (i + 1u) * 512u + 256u, asc_gather(hi, x1), all);
        asc_storealign(dst + (i + 2u) * 512u,        asc_gather(lo, x2), all);
        asc_storealign(dst + (i + 2u) * 512u + 256u, asc_gather(hi, x2), all);
        asc_storealign(dst + (i + 3u) * 512u,        asc_gather(lo, x3), all);
        asc_storealign(dst + (i + 3u) * 512u + 256u, asc_gather(hi, x3), all);
    }
    for (; i < n_vec256; ++i) {
        vector_uint8_t x = asc_loadalign(src + i * 256u);
        asc_storealign(dst + i * 512u,        asc_gather(lo, x), all);
        asc_storealign(dst + i * 512u + 256u, asc_gather(hi, x), all);
    }
}

// Fill 4096B zero code buffer + 256B neutral scale buffer (127).
__simd_vf__ inline void fill_zbuf_vf(__ubuf__ uint8_t* zbuf, __ubuf__ uint8_t* sbuf) {
    vector_bool all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t zv = asc_duplicate_scalar(uint8_t(0), all);
    for (uint16_t i = 0; i < 16; ++i) asc_storealign(zbuf + 256 * i, zv, all);
    vector_uint8_t sv = asc_duplicate_scalar(uint8_t(127), all);
    asc_storealign(sbuf, sv, all);
}

// Zero 1024 bytes in UB via 16 x 64B stores (shared by kv_compressor & low_ratio_k_epilogue).
__simd_vf__ inline void vf_zero_1024_u8(__ubuf__ uint8_t* dst) {
    vector_bool bytes64 = asc_create_mask_b8(PAT_VL64);
    vector_uint8_t z = asc_duplicate_scalar(static_cast<uint8_t>(0u));
    #pragma unroll
    for (uint16_t i = 0u; i < 16u; ++i) {
        asc_storealign(dst + static_cast<unsigned>(i) * 64u, z, bytes64);
    }
}

} // namespace dsv41
