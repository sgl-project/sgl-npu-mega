#pragma once
#include "../op_host/dspark_seed_head_tiling.h"

// Ascend 950DT (dav-3510) Native Ascend C Speculative Decode Suite ().
// 1. run_ag_seed / run_ag_seed_dynamic
// 2. run_ag_markov
// 3. run_ag_head_input
// 4. run_ag_spec_decide / publish
// 5. run_ag_graph_journal
// 6. run_ag_pick / run_ag_feedback

#include "c_api/asc_simd.h"
#include "simd_common.h"
#include "sync_common.h"

namespace {

// BladeRT-safe FFTS+ flags strictly outside reserved {11, 12, 13, 14} / {27..30}.
constexpr int64_t kSyncSeedInterAiv = 9;

__aicore__ inline void ag_spec_rendezvous() {
    dsv41::rendezvous_bladert<false>();
}

__simd_callee__ inline vector_float ag_bf16_rne(vector_float x, vector_bool mask) {
    return dsv41::bf16_rne(x, mask);
}

__simd_callee__ inline vector_float ag_rope_fwd_reg(vector_float x, vector_float tab, vector_bool all) {
    vector_int32_t idx = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(idx);
    vector_uint32_t even_idx = asc_and(lane, asc_duplicate_scalar(0xFFFFFFFEu, all), all);
    vector_uint32_t odd_idx = asc_add_scalar(even_idx, 1u, all);
    vector_uint32_t c_idx = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t s_idx = asc_add_scalar(c_idx, 32u, all);
    vector_uint32_t lsb = asc_and(lane, asc_duplicate_scalar(1u, all), all);
    vector_bool is_even = asc_eq(reinterpret_cast<vector_int32_t&>(lsb), asc_duplicate_scalar(int32_t(0), all), all);

    vector_float a = asc_gather(x, even_idx);
    vector_float b = asc_gather(x, odd_idx);
    vector_float c = asc_gather(tab, c_idx);
    vector_float s = asc_gather(tab, s_idx);
    vector_float re = asc_sub(asc_mul(a, c, all), asc_mul(b, s, all), all);
    vector_float im = asc_add(asc_mul(a, s, all), asc_mul(b, c, all), all);
    return ag_bf16_rne(asc_select(re, im, is_even), all);
}

// 1b. Native MXFP8 32-AIC Cube DSpark Seed — Contiguous HBM Bursts + Zero-Rendezvous + Pure-PIPE_V NZ Code/Scale Pack
using AgMXCode = fp8_e4m3fn_t;
using AgMXScale = fp8_e8m0_t;

template <asc_load_l2_cache_mode Mode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM>
__aicore__ inline void ag_mx8_read_l1(__cbuf__ uint8_t* dst, __gm__ uint8_t* src, unsigned bytes) {
    dsv41::read_l1<Mode>(dst, src, bytes);
}

// Pure-PIPE_V Stage-0 BF16 -> MXFP8 NZ [8, 16, 32] (4096B) Code + 128B Scale Packer (1 contiguous 4KB ub2gm, ZERO PIPE_S!)
__simd_vf__ inline void ag_mx8_encode_bf16_kt256_nz_vf(
        __ubuf__ uint8_t* code_4096, __ubuf__ uint8_t* sa_128, __ubuf__ bfloat16_t* x_bf16, uint16_t keep) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m_b8_32 = asc_create_mask_b8(PAT_VL32);
    vector_bool m_u16_64 = asc_create_mask_b16(PAT_VL64);
    vector_int32_t index = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(index);
    vector_uint32_t lane_hi = asc_xor(lane, asc_duplicate_scalar(32u, all), all);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);
    vector_uint32_t zero_idx = asc_duplicate_scalar(0u, all);
    vector_uint32_t one_idx = asc_duplicate_scalar(1u, all);
    vector_uint32_t zero_u32 = asc_duplicate_scalar(0u, all);
    vector_uint32_t one = asc_duplicate_scalar(1u);
    vector_uint32_t sign_bit = asc_duplicate_scalar(128u);
    vector_float zero = asc_duplicate_scalar(0.0f);

    __ubuf__ uint32_t* c_u32 = reinterpret_cast<__ubuf__ uint32_t*>(code_4096);
    #pragma unroll
    for (uint16_t z = 0u; z < 16u; ++z) {
        asc_storealign(c_u32 + z * 64u, zero_u32, all);
    }

    vector_uint32_t sa_pairs = asc_duplicate_scalar(0x00007f7fu, all);
    for (uint16_t r = 0u; r < keep; ++r) {
        for (uint16_t g = 0u; g < 4u; ++g) {
            const uint16_t i = r * 4u + g;
            vector_bfloat16_t bf = asc_loadalign_unpack(x_bf16 + 64u * i);
            vector_float y = asc_bfloat162float(bf, all, ASC_POSITION_EVEN);
            vector_float mag = asc_abs(y, all);
            vector_float blocks = asc_reduce_max_datablock(mag, all);
            vector_float peaks = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
            peaks = asc_max_scalar(peaks, 1.e-4f, all);
            vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peaks), 0x1fffffu, all);
            vector_uint32_t exps = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);

            vector_uint32_t e0 = asc_gather(exps, zero_idx);
            vector_uint32_t e1 = asc_gather(exps, one_idx);
            vector_uint32_t pair_u32 = asc_or(e0, asc_shiftleft_scalar(e1, 8, all), all);
            sa_pairs = asc_select(pair_u32, sa_pairs,
                                  asc_eq(index, asc_duplicate_scalar(static_cast<int32_t>(g * 16u + r), all), all));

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
            vector_uint32_t raw = asc_sub(asc_shiftright_scalar(rounded, 20, all),
                                          asc_shiftleft_scalar(offset, 3, all), all);
            vector_uint32_t input = reinterpret_cast<vector_uint32_t&>(y);
            vector_uint32_t sign = asc_and(asc_shiftright_scalar(input, 24, all), sign_bit, all);
            vector_uint32_t result = asc_or(raw, sign, all);

            vector_uint32_t res_hi = asc_gather(result, lane_hi);
            asc_storealign(code_4096 + (2u * g) * 512u + r * 32u,
                           asc_pack_to_low(asc_pack_to_low(result)), m_b8_32);
            asc_storealign(code_4096 + (2u * g + 1u) * 512u + r * 32u,
                           asc_pack_to_low(asc_pack_to_low(res_hi)), m_b8_32);
        }
    }
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(sa_128), asc_pack_to_low(sa_pairs), m_u16_64);
}

__simd_vf__ inline void ag_seed_mx8_inv_rms_5120_vf(
        __ubuf__ float* out_inv, __ubuf__ float* main_row_f32, float eps) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m8 = asc_create_mask_b32(PAT_VL8);
    vector_float ss = asc_duplicate_scalar(0.0f);
    #pragma unroll 4
    for (unsigned v = 0u; v < 80u; ++v) {
        vector_float x = ag_bf16_rne(asc_loadalign(main_row_f32 + v * 64u), all);
        ss = asc_add(ss, asc_mul(x, x, all), all);
    }
    vector_float s_all = asc_duplicate(asc_reduce_sum(ss, all), all);
    vector_float inv = asc_div(asc_duplicate_scalar(1.0f, all),
                               asc_sqrt(asc_add(asc_mul(s_all, asc_duplicate_scalar(1.0f / 5120.0f, all), all),
                                                asc_duplicate_scalar(eps, all), all), all), all);
    asc_storealign(out_inv, inv, m8);
}

// Pure-PIPE_V Stage-2B Norm + MXFP8 NZ [4, 16, 32] (2048B) Code + 64B Scale Packer (1 contiguous 2KB ub2gm, ZERO PIPE_S!)
template <bool BrcInv = false>
__simd_vf__ inline void ag_seed_mx8_quant_kt128_nz_vf(
        __ubuf__ uint8_t* code_2048, __ubuf__ uint8_t* sa_64,
        __ubuf__ float* tile_in, __ubuf__ float* mn_kt_f32, __ubuf__ float* inv_ub, uint16_t keep) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m_b8_32 = asc_create_mask_b8(PAT_VL32);
    vector_bool m_u16_32 = asc_create_mask_b16(PAT_VL32);
    vector_int32_t index = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(index);
    vector_uint32_t lane_hi = asc_xor(lane, asc_duplicate_scalar(32u, all), all);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);
    vector_uint32_t zero_idx = asc_duplicate_scalar(0u, all);
    vector_uint32_t one_idx = asc_duplicate_scalar(1u, all);
    vector_uint32_t zero_u32 = asc_duplicate_scalar(0u, all);
    vector_uint32_t one = asc_duplicate_scalar(1u);
    vector_uint32_t sign_bit = asc_duplicate_scalar(128u);
    vector_float zero = asc_duplicate_scalar(0.0f);

    __ubuf__ uint32_t* c_u32 = reinterpret_cast<__ubuf__ uint32_t*>(code_2048);
    #pragma unroll
    for (uint16_t z = 0u; z < 8u; ++z) {
        asc_storealign(c_u32 + z * 64u, zero_u32, all);
    }

    vector_float w0 = asc_loadalign(mn_kt_f32 + 0u);
    vector_float w1 = asc_loadalign(mn_kt_f32 + 64u);
    vector_float inv_vec;
    if constexpr (!BrcInv) {
        inv_vec = asc_loadalign(inv_ub);
    }
    vector_uint32_t sa_pairs = asc_duplicate_scalar(0x00007f7fu, all);

    for (uint16_t r = 0u; r < keep; ++r) {
        vector_float inv;
        if constexpr (BrcInv) {
            inv = asc_loadalign_brc_elem(inv_ub + r * 8u);
        } else {
            inv = asc_gather(inv_vec, asc_duplicate_scalar(static_cast<uint32_t>(r * 8u), all));
        }
        for (uint16_t v = 0u; v < 2u; ++v) {
            vector_float x = ag_bf16_rne(asc_loadalign(tile_in + r * 128u + v * 64u), all);
            vector_float w = (v == 0u) ? w0 : w1;
            vector_float y = ag_bf16_rne(asc_mul(asc_mul(x, inv, all), w, all), all);
            vector_float mag = asc_abs(y, all);
            vector_float blocks = asc_reduce_max_datablock(mag, all);
            vector_float peaks = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
            peaks = asc_max_scalar(peaks, 1.e-4f, all);
            vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peaks), 0x1fffffu, all);
            vector_uint32_t exps = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);

            vector_uint32_t e0 = asc_gather(exps, zero_idx);
            vector_uint32_t e1 = asc_gather(exps, one_idx);
            vector_uint32_t pair_u32 = asc_or(e0, asc_shiftleft_scalar(e1, 8, all), all);
            sa_pairs = asc_select(pair_u32, sa_pairs,
                                  asc_eq(index, asc_duplicate_scalar(static_cast<int32_t>(v * 16u + r), all), all));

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
            vector_uint32_t raw = asc_sub(asc_shiftright_scalar(rounded, 20, all),
                                          asc_shiftleft_scalar(offset, 3, all), all);
            vector_uint32_t input = reinterpret_cast<vector_uint32_t&>(y);
            vector_uint32_t sign = asc_and(asc_shiftright_scalar(input, 24, all), sign_bit, all);
            vector_uint32_t result = asc_or(raw, sign, all);

            vector_uint32_t res_hi = asc_gather(result, lane_hi);
            asc_storealign(code_2048 + (2u * v) * 512u + r * 32u,
                           asc_pack_to_low(asc_pack_to_low(result)), m_b8_32);
            asc_storealign(code_2048 + (2u * v + 1u) * 512u + r * 32u,
                           asc_pack_to_low(asc_pack_to_low(res_hi)), m_b8_32);
        }
    }
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(sa_64), asc_pack_to_low(sa_pairs), m_u16_32);
}


__simd_vf__ inline void ag_head_stage1_vf(
        __ubuf__ float* raw_ub, __ubuf__ float* ssq_out,
        __ubuf__ bfloat16_t* h_bf16, __ubuf__ uint8_t* x_buf, __ubuf__ float* comb_t,
        float p0, float p1, float p2, float p3,
        float pre0, float pre1, float pre2, float pre3,
        unsigned ffn_slots, unsigned x_is_fp32) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m8 = asc_create_mask_b32(PAT_VL8);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m16 = asc_lt(lane, asc_duplicate_scalar(int32_t(16), all), all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);

    vector_float h0_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * 128u), all, ASC_POSITION_EVEN);
    vector_float h0_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * 128u + 64u), all, ASC_POSITION_EVEN);
    vector_float h1_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * 128u), all, ASC_POSITION_EVEN);
    vector_float h1_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * 128u + 64u), all, ASC_POSITION_EVEN);
    vector_float h2_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * 128u), all, ASC_POSITION_EVEN);
    vector_float h2_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * 128u + 64u), all, ASC_POSITION_EVEN);
    vector_float h3_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * 128u), all, ASC_POSITION_EVEN);
    vector_float h3_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * 128u + 64u), all, ASC_POSITION_EVEN);

    vector_float x0, x1;
    if (ffn_slots == 7u) {
        __ubuf__ float* xf = reinterpret_cast<__ubuf__ float*>(x_buf);
        x0 = ag_bf16_rne(asc_loadalign(xf), all);
        x1 = ag_bf16_rne(asc_loadalign(xf + 64u), all);
        for (unsigned s = 1u; s < 7u; ++s) {
            x0 = asc_add(x0, ag_bf16_rne(asc_loadalign(xf + s * 128u), all), all);
            x1 = asc_add(x1, ag_bf16_rne(asc_loadalign(xf + s * 128u + 64u), all), all);
        }
        x0 = ag_bf16_rne(x0, all);
        x1 = ag_bf16_rne(x1, all);
    } else if (x_is_fp32) {
        __ubuf__ float* xf = reinterpret_cast<__ubuf__ float*>(x_buf);
        x0 = ag_bf16_rne(asc_loadalign(xf), all);
        x1 = ag_bf16_rne(asc_loadalign(xf + 64u), all);
    } else {
        __ubuf__ bfloat16_t* xb = reinterpret_cast<__ubuf__ bfloat16_t*>(x_buf);
        x0 = asc_bfloat162float(asc_loadalign_unpack(xb), all, ASC_POSITION_EVEN);
        x1 = asc_bfloat162float(asc_loadalign_unpack(xb + 64u), all, ASC_POSITION_EVEN);
    }

    vector_float cv = asc_loadalign(comb_t);
    vector_float raw0 = zero, raw1 = zero;
    #pragma unroll
    for (unsigned j = 0u; j < 4u; ++j) {
        const float pj = (j == 0u) ? p0 : ((j == 1u) ? p1 : ((j == 2u) ? p2 : p3));
        const float prej = (j == 0u) ? pre0 : ((j == 1u) ? pre1 : ((j == 2u) ? pre2 : pre3));
        vector_float pvj = asc_duplicate_scalar(pj, all);
        vector_float prevj = asc_duplicate_scalar(prej, all);
        vector_float c0 = asc_gather(cv, asc_duplicate_scalar(0u + j, all));
        vector_float c1 = asc_gather(cv, asc_duplicate_scalar(4u + j, all));
        vector_float c2 = asc_gather(cv, asc_duplicate_scalar(8u + j, all));
        vector_float c3 = asc_gather(cv, asc_duplicate_scalar(12u + j, all));

        vector_float o0 = asc_add(asc_add(asc_mul(c0, h0_0, all), asc_mul(c1, h1_0, all), all),
                                  asc_add(asc_mul(c2, h2_0, all), asc_mul(c3, h3_0, all), all), all);
        vector_float a0 = ag_bf16_rne(asc_add(o0, asc_mul(pvj, x0, all), all), all);

        vector_float o1 = asc_add(asc_add(asc_mul(c0, h0_1, all), asc_mul(c1, h1_1, all), all),
                                  asc_add(asc_mul(c2, h2_1, all), asc_mul(c3, h3_1, all), all), all);
        vector_float a1 = asc_select(ag_bf16_rne(asc_add(o1, asc_mul(pvj, x1, all), all), all), zero, m16);

        raw0 = asc_add(raw0, asc_mul(a0, prevj, all), all);
        raw1 = asc_add(raw1, asc_mul(a1, prevj, all), all);
    }
    raw0 = ag_bf16_rne(raw0, all);
    raw1 = asc_select(ag_bf16_rne(raw1, all), zero, m16);
    asc_storealign(raw_ub, raw0, all);
    asc_storealign(raw_ub + 64u, raw1, all);
    vector_float sr = asc_add(asc_mul(raw0, raw0, all), asc_mul(raw1, raw1, all), all);
    asc_storealign(ssq_out, asc_reduce_sum(sr, all), m8);
}

__aicore__ inline void ag_head_input_body(
        __gm__ uint8_t* h_u8, __gm__ uint8_t* x_u8, __gm__ float* post_gm, __gm__ float* comb_gm,
        __gm__ float* pre_gm, __gm__ float* norm_gm, __gm__ float* out_gm, __gm__ float* tmp_ssq,
        unsigned B, unsigned ffn_slots, unsigned x_is_fp32, float eps) {
    if ASC_IS_AIV {
        const unsigned pid = dsv41::cur_block_idx() * 2u + dsv41::cur_sub_block_id();
        const unsigned col = pid * 80u;
        __gm__ bfloat16_t* h_gm = reinterpret_cast<__gm__ bfloat16_t*>(h_u8);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ float* raw_ub = reinterpret_cast<__ubuf__ float*>(ub);                      // 4096 B (8x128 f32)
        __ubuf__ float* ssq_out = reinterpret_cast<__ubuf__ float*>(ub + 4096);              // 256 B (8x8 f32)
        __ubuf__ bfloat16_t* h_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 4352);      // 8192 B
        __ubuf__ uint8_t* x_all = ub + 12544;                                                // 28672 B
        __ubuf__ float* pre_ub = reinterpret_cast<__ubuf__ float*>(ub + 41216);              // 128 B
        __ubuf__ float* post_ub = reinterpret_cast<__ubuf__ float*>(ub + 41344);             // 128 B
        __ubuf__ float* comb_ub = reinterpret_cast<__ubuf__ float*>(ub + 41472);             // 512 B

        const unsigned p_words = (B * 4u + 7u) & ~7u;
        const unsigned c_words = (B * 16u + 7u) & ~7u;
        asc_copy_gm2ub_align(pre_ub, pre_gm, p_words * sizeof(float));
        asc_copy_gm2ub_align(post_ub, post_gm, p_words * sizeof(float));
        asc_copy_gm2ub_align(comb_ub, comb_gm, c_words * sizeof(float));
        for (unsigned b = 0u; b < B; ++b) {
            for (unsigned j = 0u; j < 4u; ++j) {
                asc_copy_gm2ub_align(h_all + (b * 4u + j) * 128u, h_gm + (b * 4u + j) * 5120u + col,
                                     80u * sizeof(bfloat16_t));
            }
            __ubuf__ uint8_t* xb = x_all + b * 7u * 128u * sizeof(float);
            if (ffn_slots == 7u) {
                for (unsigned s = 0u; s < 7u; ++s) {
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(xb) + s * 128u,
                                         reinterpret_cast<__gm__ float*>(x_u8) + (b * 7u + s) * 5120u + col,
                                         80u * sizeof(float));
                }
            } else if (x_is_fp32) {
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(xb),
                                     reinterpret_cast<__gm__ float*>(x_u8) + b * 5120u + col, 80u * sizeof(float));
            } else {
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bfloat16_t*>(xb),
                                     reinterpret_cast<__gm__ bfloat16_t*>(x_u8) + b * 5120u + col,
                                     80u * sizeof(bfloat16_t));
            }
        }
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        for (unsigned b = 0u; b < B; ++b) {
            __ubuf__ uint8_t* xb = x_all + b * 7u * 128u * sizeof(float);
            ag_head_stage1_vf(
                raw_ub + b * 128u, ssq_out + b * 8u, h_all + b * 4u * 128u, xb, comb_ub + b * 16u,
                post_ub[b * 4u + 0u], post_ub[b * 4u + 1u], post_ub[b * 4u + 2u], post_ub[b * 4u + 3u],
                pre_ub[b * 4u + 0u], pre_ub[b * 4u + 1u], pre_ub[b * 4u + 2u], pre_ub[b * 4u + 3u],
                ffn_slots, x_is_fp32);
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (unsigned b = 0u; b < B; ++b) {
            asc_copy_ub2gm_align(tmp_ssq + (b * 64u + pid) * 8u, ssq_out + b * 8u, 8u * sizeof(float));
        }
    }
    ag_spec_rendezvous();
    if ASC_IS_AIV {
        const unsigned pid = dsv41::cur_block_idx() * 2u + dsv41::cur_sub_block_id();
        const unsigned col = pid * 80u;
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ float* raw_ub = reinterpret_cast<__ubuf__ float*>(ub);                  // STILL RESIDENT!
        __ubuf__ float* out_ub = reinterpret_cast<__ubuf__ float*>(ub + 4352);           // 4096 B
        __ubuf__ float* norm_ub = reinterpret_cast<__ubuf__ float*>(ub + 8448);          // 512 B
        __ubuf__ float* ssq_all = reinterpret_cast<__ubuf__ float*>(ub + 8960);          // 16384 B

        asc_copy_gm2ub_align(norm_ub, norm_gm + col, 80u * sizeof(float));
        asc_copy_gm2ub_align(ssq_all, tmp_ssq, B * 512u * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        dsv41::vf_head_stage2(out_ub, raw_ub, ssq_all, norm_ub, B, eps);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (unsigned b = 0u; b < B; ++b) {
            asc_copy_ub2gm_align(out_gm + b * 5120u + col, out_ub + b * 128u, 80u * sizeof(float));
        }
    }
    asc_sync_pipe(PIPE_ALL);
}

} // namespace

// ===========================================================================
// Global Kernels
// ===========================================================================


// ===========================================================================
// Stage 5F-C: Single-Kernel SGLang Draft Seed (main_proj + main_norm + 3x wkv
//             + 3x kv_norm/RoPE + 3x 608B V4_FP8 scatter into Draft SWA pool)
// ===========================================================================
namespace {

__simd_vf__ inline void ag_seed_sgl_v4_608_vf(
        __ubuf__ uint8_t* out_608, __ubuf__ uint16_t* sc_tmp,
        __ubuf__ float* kv_f32, __ubuf__ float* kn_f32, __ubuf__ float* tab_ub, float eps) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool bytes64 = asc_create_mask_b8(PAT_VL64);
    vector_bool out_m16 = asc_create_mask_b16(PAT_VL64);
    vector_bool sc_m1 = asc_create_mask_b16(PAT_VL1);
    vector_int32_t idx = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(idx);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t zero_idx = asc_duplicate_scalar(0u, all);
    vector_uint32_t one_idx = asc_duplicate_scalar(1u, all);
    vector_uint32_t one = asc_duplicate_scalar(1u, all);
    vector_uint32_t sign_bit = asc_duplicate_scalar(128u, all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);

    vector_float x[8];
    vector_float ss = zero;
    #pragma unroll
    for (unsigned v = 0u; v < 8u; ++v) {
        x[v] = ag_bf16_rne(asc_loadalign(kv_f32 + v * 64u), all);
        ss = asc_add(ss, asc_mul(x[v], x[v], all), all);
    }
    vector_float s_all = asc_duplicate(asc_reduce_sum(ss, all), all);
    vector_float inv = asc_div(asc_duplicate_scalar(1.0f, all),
                               asc_sqrt(asc_add(asc_mul(s_all, asc_duplicate_scalar(1.0f / 512.0f, all), all),
                                                asc_duplicate_scalar(eps, all), all), all), all);

    // Group 7 (RoPE 64 dims -> bytes [0..127] raw BF16)
    {
        vector_float tab = asc_loadalign(tab_ub);
        vector_float w7 = asc_loadalign(kn_f32 + 7u * 64u);
        vector_float y7 = ag_rope_fwd_reg(ag_bf16_rne(asc_mul(asc_mul(x[7], inv, all), w7, all), all), tab, all);
        vector_uint32_t word = reinterpret_cast<vector_uint32_t&>(y7);
        asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(out_608),
                       asc_pack_to_low(asc_shiftright_scalar(word, 16, all)), out_m16);
    }

    // Groups 0..6 (NoPE 7x64 dims -> bytes [128..575] FP8 E4M3 + 7 BF16 scales in sc_tmp[v*16])
    #pragma unroll
    for (unsigned v = 0u; v < 7u; ++v) {
        vector_float wv = asc_loadalign(kn_f32 + v * 64u);
        vector_float y = ag_bf16_rne(asc_mul(asc_mul(x[v], inv, all), wv, all), all);
        vector_float mag = asc_abs(y, all);
        vector_float blocks = asc_reduce_max_datablock(mag, all);
        vector_float p2 = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
        vector_float peak = asc_max_scalar(asc_max(asc_gather(p2, zero_idx), asc_gather(p2, one_idx), all), 1.0e-4f, all);
        vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peak), 0x1fffffu, all);
        vector_uint32_t e = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);
        vector_uint32_t bf_sc = asc_shiftleft_scalar(e, 7, all);
        asc_storealign(sc_tmp + v * 16u, asc_pack_to_low(bf_sc), sc_m1);

        vector_uint32_t base = asc_add_scalar(e, -6u, all);
        vector_uint32_t bias = asc_shiftleft_scalar(base, 23, all);
        vector_float normal = reinterpret_cast<vector_float&>(bias);
        vector_bool low = asc_lt(mag, normal, all);
        vector_float z = asc_add(mag, asc_select(normal, zero, low), all);
        vector_uint32_t bits = reinterpret_cast<vector_uint32_t&>(z);
        vector_uint32_t odd = asc_and(asc_shiftright_scalar(bits, 20, all), one, all);
        vector_uint32_t rounded = asc_add(asc_add_scalar(bits, 0x7ffffu, all), odd, all);
        vector_uint32_t offset = asc_select(base, asc_add_scalar(base, -1u, all), low);
        vector_uint32_t raw_c = asc_sub(asc_shiftright_scalar(rounded, 20, all),
                                        asc_shiftleft_scalar(offset, 3, all), all);
        vector_uint32_t input = reinterpret_cast<vector_uint32_t&>(y);
        vector_uint32_t sign = asc_and(asc_shiftright_scalar(input, 24, all), sign_bit, all);
        asc_storealign(out_608 + 128u + v * 64u, asc_pack_to_low(asc_pack_to_low(asc_or(raw_c, sign, all))), bytes64);
    }
}

} // namespace


// Multi-batch (1 <= T <= 64) Fused Draft Seed: loads WM (78.6 MB) and WK (7.8 MB) ONCE across m_tiles <= 4!

__aicore__ inline void ag_seed_sgl_mx8_mb_body(
        unsigned blk, unsigned sub,
        __gm__ uint8_t* hidden_u8,
        __gm__ uint8_t* b_wm, __gm__ uint8_t* sb_wm, __gm__ float* mn_f32,
        __gm__ uint8_t* b_wk, __gm__ uint8_t* sb_wk, __gm__ float* kn_f32, __gm__ float* table_f32,
        __gm__ uint8_t* ori0_u8, __gm__ uint8_t* ori1_u8, __gm__ uint8_t* ori2_u8,
        __gm__ uint8_t* a_x, __gm__ uint8_t* sa_x, __gm__ float* main_f32,
        __gm__ uint8_t* a_main, __gm__ uint8_t* sa_main, __gm__ uint8_t* sa_tmp, __gm__ float* kv_f32,
        __gm__ int64_t* positions_i64, __gm__ int32_t* swa_loc_i32,
        unsigned T, float eps_main, float eps_kv, uint64_t max_slots) {
    if (T == 0u || T > 64u) return;
    const unsigned pid = blk * 2u + sub;
    const unsigned m_tiles = (T + 15u) >> 4;
    __gm__ float* inv_gm = reinterpret_cast<__gm__ float*>(sa_tmp);

    if ASC_IS_AIC {
        // Preload Stage 2 sb_wm (both tiles) + iter=0 b_wm chunks 0..1 into L1 behind Stage 1 AIV quant.
        constexpr unsigned TN = 80u, TK = 256u, Steps = 60u;
        constexpr unsigned BW = TN * TK, SB_SZ = BW / 32u;
        constexpr unsigned ChunkSteps = 4u, WChunkBytes = ChunkSteps * BW, SBBytes = Steps * SB_SZ;
        __cbuf__ uint8_t* ws_base = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(139264u));
        __cbuf__ uint8_t* w_bank0 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(221184u));
        __cbuf__ uint8_t* w_bank1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(303104u));
        ag_mx8_read_l1<asc_load_l2_cache_mode::NOTALLOC_KEEP>(
            ws_base, sb_wm + static_cast<uint64_t>(blk) * SBBytes, SBBytes);
        ag_mx8_read_l1<asc_load_l2_cache_mode::NOTALLOC_KEEP>(
            ws_base + SBBytes, sb_wm + static_cast<uint64_t>(blk + 32u) * SBBytes, SBBytes);
        ag_mx8_read_l1<asc_load_l2_cache_mode::NOTALLOC_KEEP>(
            w_bank0, b_wm + (static_cast<uint64_t>(blk) * Steps) * BW, WChunkBytes);
        ag_mx8_read_l1<asc_load_l2_cache_mode::NOTALLOC_KEEP>(
            w_bank1, b_wm + (static_cast<uint64_t>(blk) * Steps + ChunkSteps) * BW, WChunkBytes);
    }
    if ASC_IS_AIV {
        // W8c-3c: 2-slot double-buffered Stage 1 BF16->MXFP8 quant (eliminates serial MTE3->MTE2 stalls!)
        constexpr unsigned SlotBytes = 16384u; // in_bf(8,192) + code(4,096) + sa(128) = 12,416 B
        __gm__ bfloat16_t* hidden_bf = reinterpret_cast<__gm__ bfloat16_t*>(hidden_u8);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        const unsigned total_jobs = m_tiles * 60u;
        const unsigned num_iters = (pid < total_jobs) ? (((total_jobs - 1u - pid) >> 6) + 1u) : 0u;

        auto issue_s1 = [&](unsigned it) __aicore__ {
            const unsigned job = pid + it * 64u;
            const unsigned mt = job / 60u;
            const unsigned kt = job - mt * 60u;
            const unsigned r0 = mt * 16u;
            const unsigned r_mt = ((T - r0) < 16u) ? (T - r0) : 16u;
            const unsigned sl = it & 1u;
            const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
            __ubuf__ bfloat16_t* in_bf = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + sl * SlotBytes);
            asc_copy_gm2ub_align(in_bf, hidden_bf + static_cast<uint64_t>(r0) * 15360u + kt * 256u,
                                 r_mt, 512u, 0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 15360u * sizeof(bfloat16_t), 512u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
        };

        if (num_iters > 0u) issue_s1(0u);
        for (unsigned it = 0u; it < num_iters; ++it) {
            if (it + 1u < num_iters) {
                const unsigned nxt = it + 1u;
                const event_t nev = (nxt & 1u) ? EVENT_ID1 : EVENT_ID0;
                if (nxt >= 2u) asc_sync_wait(PIPE_V, PIPE_MTE2, nev);
                issue_s1(nxt);
            }
            const unsigned job = pid + it * 64u;
            const unsigned mt = job / 60u;
            const unsigned kt = job - mt * 60u;
            const unsigned r0 = mt * 16u;
            const unsigned r_mt = ((T - r0) < 16u) ? (T - r0) : 16u;
            const unsigned sl = it & 1u;
            const event_t ev_in  = sl ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_out = sl ? EVENT_ID3 : EVENT_ID2;
            __ubuf__ uint8_t* sb       = ub + sl * SlotBytes;
            __ubuf__ bfloat16_t* in_bf = reinterpret_cast<__ubuf__ bfloat16_t*>(sb);
            __ubuf__ uint8_t* code_4k  = sb + 8192u;
            __ubuf__ uint8_t* sa_128   = sb + 12288u;

            if (it >= 2u) asc_sync_wait(PIPE_MTE3, PIPE_V, ev_out);
            asc_sync_wait(PIPE_MTE2, PIPE_V, ev_in);
            ag_mx8_encode_bf16_kt256_nz_vf(code_4k, sa_128, in_bf, static_cast<uint16_t>(r_mt));
            if (it + 2u < num_iters) asc_sync_notify(PIPE_V, PIPE_MTE2, ev_in);
            asc_sync_notify(PIPE_V, PIPE_MTE3, ev_out);
            asc_sync_wait(PIPE_V, PIPE_MTE3, ev_out);
            asc_copy_ub2gm_align(a_x + (mt * 60u + kt) * 4096u, code_4k, 4096u);
            asc_copy_ub2gm_align(sa_x + (mt * 60u + kt) * 128u, sa_128, 128u);
            if (it + 2u < num_iters) asc_sync_notify(PIPE_MTE3, PIPE_V, ev_out);
        }
    }
    ag_spec_rendezvous();

    if ASC_IS_AIC {
        constexpr unsigned N = 5120u, K = 15360u, TN = 80u, TM = 16u, TK = 256u;
        constexpr unsigned Steps = K / TK;
        constexpr unsigned AX = TM * TK, SA_SZ = AX / 32u, BW = TN * TK, SB_SZ = BW / 32u;
        constexpr unsigned ChunkSteps = 4u, Chunks = Steps / ChunkSteps;
        constexpr unsigned WChunkBytes = ChunkSteps * BW;
        constexpr unsigned SBBytes = Steps * SB_SZ;
        __cbuf__ uint8_t* x_bank0  = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __cbuf__ uint8_t* x_bank1  = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(69632u));
        __cbuf__ uint8_t* ws_base  = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(139264u));
        __cbuf__ uint8_t* w_bank0  = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(221184u));
        __cbuf__ uint8_t* w_bank1  = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(303104u));
        __ca__ AgMXCode* lhs = reinterpret_cast<__ca__ AgMXCode*>(asc_get_phy_buf_addr(0));
        __cb__ AgMXCode* rhs = reinterpret_cast<__cb__ AgMXCode*>(asc_get_phy_buf_addr(0));
        __cc__ float* c_base = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0));

        // ws_base (both tiles) and iter=0 w_bank0/w_bank1 were preloaded during Stage 1.
        // Unify iter=0,1 into 30 continuous chunks so iter=1 ch=0 overlaps iter=0 ch=14!
        constexpr unsigned TotalChunks = 2u * Chunks;
        constexpr unsigned total_ksteps = 2u * Steps;
        const unsigned total_msteps = 2u * Steps * m_tiles;
        unsigned kstep = 0u;
        unsigned mstep = 0u;

        auto issue_gchunk = [&](unsigned g) __aicore__ {
            const unsigned gi = (g < Chunks) ? 0u : 1u;
            const unsigned gc = gi ? (g - Chunks) : g;
            const unsigned gtile = blk + gi * 32u;
            const unsigned b = g & 1u;
            const event_t ev = b ? EVENT_ID3 : EVENT_ID2;
            __cbuf__ uint8_t* xb = b ? x_bank1 : x_bank0;
            __cbuf__ uint8_t* xsb = xb + 4u * ChunkSteps * AX;
            __cbuf__ uint8_t* wb = b ? w_bank1 : w_bank0;
            if (g >= 2u) {
                ag_mx8_read_l1<asc_load_l2_cache_mode::NOTALLOC_KEEP>(
                    wb, b_wm + (static_cast<uint64_t>(gtile) * Steps + gc * ChunkSteps) * BW, WChunkBytes);
            }
            for (unsigned mt = 0u; mt < m_tiles; ++mt) {
                ag_mx8_read_l1(xb + mt * ChunkSteps * AX, a_x + (mt * Steps + gc * ChunkSteps) * AX, ChunkSteps * AX);
                ag_mx8_read_l1(xsb + mt * ChunkSteps * SA_SZ, sa_x + (mt * Steps + gc * ChunkSteps) * SA_SZ, ChunkSteps * SA_SZ);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev);
        };

        issue_gchunk(0u);
        for (unsigned gch = 0u; gch < TotalChunks; ++gch) {
            if (gch + 1u < TotalChunks) {
                if (gch >= 1u) {
                    const event_t pev = ((gch + 1u) & 1u) ? EVENT_ID3 : EVENT_ID2;
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, pev);
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, pev);
                }
                issue_gchunk(gch + 1u);
            }
            const unsigned iter = (gch < Chunks) ? 0u : 1u;
            const unsigned ch = iter ? (gch - Chunks) : gch;
            const unsigned tile = blk + iter * 32u;
            __cbuf__ uint8_t* ws_l1 = ws_base + iter * SBBytes;
            __cc__ float* c_iter = c_base + iter * (4u * TM * TN);
            const unsigned b = gch & 1u;
            const event_t ev = b ? EVENT_ID3 : EVENT_ID2;
            __cbuf__ uint8_t* xb = b ? x_bank1 : x_bank0;
            __cbuf__ uint8_t* xsb = xb + 4u * ChunkSteps * AX;
            __cbuf__ uint8_t* wb = b ? w_bank1 : w_bank0;
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev);

            for (unsigned j = 0u; j < ChunkSteps; ++j, ++kstep) {
                const unsigned t = ch * ChunkSteps + j;
                const unsigned r_slot = kstep & 1u;
                const event_t ev_r = r_slot ? EVENT_ID3 : EVENT_ID2;
                __cb__ AgMXCode* r = rhs + r_slot * BW;
                if (kstep >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_r);
                asc_copy_l12l0b_mx(reinterpret_cast<uint64_t>(r) / 16u,
                                   reinterpret_cast<__cbuf__ AgMXScale*>(ws_l1 + t * SB_SZ),
                                   0, 0, TN / 16u, TK / 64u, TK / 64u, TK / 64u);
                asc_copy_l12l0b(r, reinterpret_cast<__cbuf__ AgMXCode*>(wb + j * BW),
                                0, 0, TN / 16u, TK / 32u, TN / 16u, TN / 16u);
                asc_sync_notify(PIPE_MTE1, PIPE_M, ev_r);
                asc_sync_wait(PIPE_MTE1, PIPE_M, ev_r);

                for (unsigned mt = 0u; mt < m_tiles; ++mt, ++mstep) {
                    const unsigned l_slot = mstep & 1u;
                    const event_t ev_l = l_slot ? EVENT_ID1 : EVENT_ID0;
                    __ca__ AgMXCode* l = lhs + l_slot * AX;
                    __cc__ float* c = c_iter + mt * (TM * TN);
                    if (mstep >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_l);
                    asc_copy_l12l0a(l, reinterpret_cast<__cbuf__ AgMXCode*>(xb + (mt * ChunkSteps + j) * AX),
                                    0, 0, 1, TK / 32u, 1, 1);
                    asc_copy_l12l0a_mx(reinterpret_cast<uint64_t>(l) / 16u,
                                       reinterpret_cast<__cbuf__ AgMXScale*>(xsb + (mt * ChunkSteps + j) * SA_SZ),
                                       0, 0, 1, TK / 64u, TK / 64u, TK / 64u);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, ev_l);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, ev_l);
                    if (mstep > 0u) asc_sync_pipe(PIPE_M);
                    asc_mmad_mx(c, l, r, TM, TK, TN, asc_unit_flag_mode::DISABLE, true, false, t == 0u);
                    if (mstep + 2u < total_msteps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev_l);
                }
                if (kstep + 2u < total_ksteps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev_r);
            }

            if (ch + 1u == Chunks) {
                const event_t ev_m2f = iter ? EVENT_ID1 : EVENT_ID0;
                asc_sync_notify(PIPE_M, PIPE_FIX, ev_m2f);
                asc_sync_wait(PIPE_M, PIPE_FIX, ev_m2f);
                asc_set_l0c_copy_nz_para(1, 0, 0);
                for (unsigned mt = 0u; mt < m_tiles; ++mt) {
                    const unsigned r0 = mt * 16u;
                    const unsigned r_mt = ((T - r0) < 16u) ? (T - r0) : 16u;
                    asc_copy_l0c2gm(main_f32 + static_cast<uint64_t>(r0) * N + tile * TN,
                                    c_iter + mt * (TM * TN), TN, r_mt, N, TM,
                                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                                    asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
                }
            }
        }
    }
    ag_spec_rendezvous();

    if ASC_IS_AIC {
        // Overlap 253 KiB sb_wk + b_wk L1 preload across BOTH Stage 3 (inv_rms) AND Stage 4 (quant)!
        constexpr unsigned Steps = 20u, BW = 48u * 256u, SB_SZ = BW / 32u;
        ag_mx8_read_l1<asc_load_l2_cache_mode::NOTALLOC_KEEP>(
            reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(86016u)),
            sb_wk + static_cast<uint64_t>(blk) * Steps * SB_SZ, Steps * SB_SZ);
        ag_mx8_read_l1<asc_load_l2_cache_mode::NOTALLOC_KEEP>(
            reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(94208u)),
            b_wk + static_cast<uint64_t>(blk) * Steps * BW, Steps * BW);
    }
    if ASC_IS_AIV {
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        if (pid < T) {
            __ubuf__ float* row_ub  = reinterpret_cast<__ubuf__ float*>(ub);
            __ubuf__ float* inv_out = reinterpret_cast<__ubuf__ float*>(ub + 20480u);
            asc_copy_gm2ub_align(row_ub, main_f32 + static_cast<uint64_t>(pid) * 5120u, 5120u * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            ag_seed_mx8_inv_rms_5120_vf(inv_out, row_ub, eps_main);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(inv_gm + pid * 8u, inv_out, 32u);
        }
        // AIV-only inter-core barrier (does NOT stall AIC's sb_wk/b_wk L1 preload!)
        const unsigned total_jobs = m_tiles * 40u;
        const unsigned num_iters = (pid < total_jobs) ? (((total_jobs - 1u - pid) >> 6) + 1u) : 0u;
        asc_sync_inter_arrive(PIPE_MTE3, kSyncSeedInterAiv);
        if (num_iters > 0u) {
            asc_sync_inter_wait(PIPE_MTE2, kSyncSeedInterAiv);
        } else {
            asc_sync_inter_wait(PIPE_S, kSyncSeedInterAiv);
        }

        // Wave-14D #6: 2-slot double-buffered Stage 4 (main_norm + MXFP8 quant) + single inv_gm preload!
        // UB: 2 * 12,288 (slots) + 2,048 (inv_all_ub) = 26,624 B << 192 KiB.
        if (num_iters > 0u) {
            constexpr unsigned SlotBytes = 12288u; // tile(8,192) + mn(512) + code(2,048) + sa(64) = 10,816 B
            __ubuf__ float* inv_all_ub = reinterpret_cast<__ubuf__ float*>(ub + 2u * SlotBytes);
            asc_copy_gm2ub_align(inv_all_ub, inv_gm, T * 32u);

            auto issue_s4 = [&](unsigned it) __aicore__ {
                const unsigned job = pid + it * 64u;
                const unsigned mt = job / 40u;
                const unsigned qid = job - mt * 40u;
                const unsigned r0 = mt * 16u;
                const unsigned r_mt = ((T - r0) < 16u) ? (T - r0) : 16u;
                const unsigned sl = it & 1u;
                const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
                __ubuf__ uint8_t* sb    = ub + sl * SlotBytes;
                __ubuf__ float* tile_ub = reinterpret_cast<__ubuf__ float*>(sb);
                __ubuf__ float* mn_ub   = reinterpret_cast<__ubuf__ float*>(sb + 8192u);
                asc_copy_gm2ub_align(mn_ub, mn_f32 + qid * 128u, 128u * sizeof(float));
                asc_copy_gm2ub_align(tile_ub, main_f32 + static_cast<uint64_t>(r0) * 5120u + qid * 128u,
                                     r_mt, 128u * sizeof(float), 0, 0, false,
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                     5120u * sizeof(float), 128u * sizeof(float));
                asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
            };

            issue_s4(0u);
            for (unsigned it = 0u; it < num_iters; ++it) {
                if (it + 1u < num_iters) {
                    const unsigned nxt = it + 1u;
                    const event_t nev = (nxt & 1u) ? EVENT_ID1 : EVENT_ID0;
                    if (nxt >= 2u) asc_sync_wait(PIPE_V, PIPE_MTE2, nev);
                    issue_s4(nxt);
                }
                const unsigned job = pid + it * 64u;
                const unsigned mt = job / 40u;
                const unsigned qid = job - mt * 40u;
                const unsigned r0 = mt * 16u;
                const unsigned r_mt = ((T - r0) < 16u) ? (T - r0) : 16u;
                const unsigned sl = it & 1u;
                const event_t ev_in  = sl ? EVENT_ID1 : EVENT_ID0;
                const event_t ev_out = sl ? EVENT_ID3 : EVENT_ID2;
                __ubuf__ uint8_t* sb      = ub + sl * SlotBytes;
                __ubuf__ float* tile_ub   = reinterpret_cast<__ubuf__ float*>(sb);
                __ubuf__ float* mn_ub     = reinterpret_cast<__ubuf__ float*>(sb + 8192u);
                __ubuf__ uint8_t* code_2k = sb + 8704u;
                __ubuf__ uint8_t* sa_64   = sb + 10752u;

                if (it >= 2u) asc_sync_wait(PIPE_MTE3, PIPE_V, ev_out);
                asc_sync_wait(PIPE_MTE2, PIPE_V, ev_in);
                ag_seed_mx8_quant_kt128_nz_vf<true>(
                    code_2k, sa_64, tile_ub, mn_ub, inv_all_ub + r0 * 8u, static_cast<uint16_t>(r_mt));
                if (it + 2u < num_iters) asc_sync_notify(PIPE_V, PIPE_MTE2, ev_in);
                asc_sync_notify(PIPE_V, PIPE_MTE3, ev_out);
                asc_sync_wait(PIPE_V, PIPE_MTE3, ev_out);
                asc_copy_ub2gm_align(a_main + (mt * 40u + qid) * 2048u, code_2k, 2048u);
                asc_copy_ub2gm_align(sa_main + (mt * 40u + qid) * 64u, sa_64, 64u);
                if (it + 2u < num_iters) asc_sync_notify(PIPE_MTE3, PIPE_V, ev_out);
            }
        }
    }
    ag_spec_rendezvous();

    if ASC_IS_AIC {
        // Flip Stage 5 to t-outer / mt-inner with 2-bank ChunkK=5 double buffering ([0..84K) & [344K..428K)):
        // fits all m_tiles <= 4 alongside L1-resident ws_l1/w_l1 and loads L0B ONCE per K-step!
        constexpr unsigned N = 1536u, K = 5120u, TN = 48u, TM = 16u, TK = 256u, Steps = 20u;
        constexpr unsigned ChunkK = 5u, Chunks = Steps / ChunkK;
        constexpr unsigned AX = TM * TK, SA_SZ = AX / 32u, BW = TN * TK, SB_SZ = BW / 32u;
        __cbuf__ uint8_t* x_db[2] = {
            reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(0u)),
            reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(344064u)),
        };
        __cbuf__ uint8_t* xs_db[2] = {
            reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(4u * ChunkK * AX)),
            reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(344064u + 4u * ChunkK * AX)),
        };
        __cbuf__ uint8_t* ws_l1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(86016u));
        __cbuf__ uint8_t* w_l1  = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(94208u));
        __ca__ AgMXCode* lhs = reinterpret_cast<__ca__ AgMXCode*>(asc_get_phy_buf_addr(0));
        __cb__ AgMXCode* rhs = reinterpret_cast<__cb__ AgMXCode*>(asc_get_phy_buf_addr(0));
        __cc__ float* c_base = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0));
        const unsigned total_msteps = Steps * m_tiles;

        auto issue_x_chunk = [&](unsigned ch) __aicore__ {
            const unsigned cb = ch & 1u;
            const event_t x_ev = cb ? EVENT_ID4 : EVENT_ID3;
            for (unsigned mt = 0u; mt < m_tiles; ++mt) {
                ag_mx8_read_l1(x_db[cb]  + mt * ChunkK * AX,    a_main  + (mt * Steps + ch * ChunkK) * AX,    ChunkK * AX);
                ag_mx8_read_l1(xs_db[cb] + mt * ChunkK * SA_SZ, sa_main + (mt * Steps + ch * ChunkK) * SA_SZ, ChunkK * SA_SZ);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, x_ev);
        };

        issue_x_chunk(0u);
        issue_x_chunk(1u);

        unsigned mstep = 0u;
        for (unsigned ch = 0u; ch < Chunks; ++ch) {
            const unsigned cb = ch & 1u;
            const event_t x_ev = cb ? EVENT_ID4 : EVENT_ID3;
            __cbuf__ uint8_t* x_l1  = x_db[cb];
            __cbuf__ uint8_t* xs_l1 = xs_db[cb];
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, x_ev);

            for (unsigned j = 0u; j < ChunkK; ++j) {
                const unsigned t = ch * ChunkK + j;
                const unsigned r_slot = t & 1u;
                const event_t ev_r = r_slot ? EVENT_ID3 : EVENT_ID2;
                __cb__ AgMXCode* r = rhs + r_slot * BW;
                if (t >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_r);
                asc_copy_l12l0b_mx(reinterpret_cast<uint64_t>(r) / 16u,
                                   reinterpret_cast<__cbuf__ AgMXScale*>(ws_l1 + t * SB_SZ),
                                   0, 0, TN / 16u, TK / 64u, TK / 64u, TK / 64u);
                asc_copy_l12l0b(r, reinterpret_cast<__cbuf__ AgMXCode*>(w_l1 + t * BW),
                                0, 0, TN / 16u, TK / 32u, TN / 16u, TN / 16u);
                asc_sync_notify(PIPE_MTE1, PIPE_M, ev_r);
                asc_sync_wait(PIPE_MTE1, PIPE_M, ev_r);

                for (unsigned mt = 0u; mt < m_tiles; ++mt, ++mstep) {
                    const unsigned l_slot = mstep & 1u;
                    const event_t ev_l = l_slot ? EVENT_ID1 : EVENT_ID0;
                    __ca__ AgMXCode* l = lhs + l_slot * AX;
                    __cc__ float* c = c_base + mt * (TM * TN);
                    if (mstep >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_l);
                    asc_copy_l12l0a(l, reinterpret_cast<__cbuf__ AgMXCode*>(x_l1 + (mt * ChunkK + j) * AX),
                                    0, 0, 1, TK / 32u, 1, 1);
                    asc_copy_l12l0a_mx(reinterpret_cast<uint64_t>(l) / 16u,
                                       reinterpret_cast<__cbuf__ AgMXScale*>(xs_l1 + (mt * ChunkK + j) * SA_SZ),
                                       0, 0, 1, TK / 64u, TK / 64u, TK / 64u);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, ev_l);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, ev_l);
                    if (mstep > 0u) asc_sync_pipe(PIPE_M);
                    asc_mmad_mx(c, l, r, TM, TK, TN, asc_unit_flag_mode::DISABLE, true, false, t == 0u);
                    if (mstep + 2u < total_msteps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev_l);
                }
                if (t + 2u < Steps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev_r);
            }
            if (ch + 2u < Chunks) {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, x_ev);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, x_ev);
                issue_x_chunk(ch + 2u);
            }
        }
        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        for (unsigned mt = 0u; mt < m_tiles; ++mt) {
            const unsigned r0 = mt * 16u;
            const unsigned r_mt = ((T - r0) < 16u) ? (T - r0) : 16u;
            asc_copy_l0c2gm(kv_f32 + static_cast<uint64_t>(r0) * N + blk * TN,
                            c_base + mt * (TM * TN), TN, r_mt, N, TM,
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
        }
        asc_sync_pipe(PIPE_FIX);
    }
    if ASC_IS_AIV {
        // Overlap Stage 6 metadata + kn_f32 preload into UB[0..7,168) while AIC runs Stage 5 wkv!
        __ubuf__ uint8_t* ub     = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ int64_t* pos_ub = reinterpret_cast<__ubuf__ int64_t*>(ub);
        __ubuf__ int32_t* loc_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 512u);
        __ubuf__ float* kn_all   = reinterpret_cast<__ubuf__ float*>(ub + 1024u);
        const unsigned pos_bytes = ((T * 8u + 31u) & ~31u);
        const unsigned loc_bytes = ((T * 4u + 31u) & ~31u);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(pos_ub),
                             reinterpret_cast<__gm__ uint8_t*>(positions_i64), pos_bytes);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(loc_ub),
                             reinterpret_cast<__gm__ uint8_t*>(swa_loc_i32), loc_bytes);
        asc_copy_gm2ub_align(kn_all, kn_f32, 3u * 512u * sizeof(float));
    }
    ag_spec_rendezvous();

    if ASC_IS_AIV {
        // Wave-14D #6: 2-slot double-buffered Stage 6 (kv_norm + RoPE + 608B V4_FP8 scatter)!
        // pos_ub/loc_ub/kn_all in UB[0..7,168) were already preloaded during Stage 5.
        // 2 slots at UB[7,168..15,360): 15 KiB total UB << 192 KiB.
        constexpr unsigned SlotBytes = 4096u; // t(256) + k(2,048) + out_608(608->768) + sc_tmp(256) = 3,328 B
        __ubuf__ uint8_t* ub     = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ int64_t* pos_ub = reinterpret_cast<__ubuf__ int64_t*>(ub);
        __ubuf__ int32_t* loc_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 512u);
        __ubuf__ float* kn_all   = reinterpret_cast<__ubuf__ float*>(ub + 1024u);
        __ubuf__ uint8_t* slots  = ub + 7168u;

        unsigned v_job[3];
        unsigned v_stage[3];
        uint64_t v_abs_pos[3];
        uint64_t v_slot[3];
        unsigned n_valid = 0u;
        const unsigned total_jobs = T * 3u;
        for (unsigned job = pid; job < total_jobs; job += 64u) {
            const unsigned tok = job / 3u;
            const int64_t slot = static_cast<int64_t>(loc_ub[tok]);
            if (slot < 0 || static_cast<uint64_t>(slot) >= max_slots) continue;
            const int64_t p_raw = pos_ub[tok];
            v_job[n_valid]     = job;
            v_stage[n_valid]   = job - tok * 3u;
            v_abs_pos[n_valid] = (p_raw > 0) ? static_cast<uint64_t>(p_raw) : 0ull;
            v_slot[n_valid]    = static_cast<uint64_t>(slot);
            ++n_valid;
        }

        auto issue_s6 = [&](unsigned idx) __aicore__ {
            const unsigned sl = idx & 1u;
            const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
            __ubuf__ uint8_t* sb = slots + sl * SlotBytes;
            __ubuf__ float* t_ub = reinterpret_cast<__ubuf__ float*>(sb);
            __ubuf__ float* k_ub = reinterpret_cast<__ubuf__ float*>(sb + 256u);
            asc_copy_gm2ub_align(t_ub, table_f32 + v_abs_pos[idx] * 64ull, 64u * sizeof(float));
            asc_copy_gm2ub_align(k_ub, kv_f32 + static_cast<uint64_t>(v_job[idx]) * 512u, 512u * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
        };

        if (n_valid > 0u) issue_s6(0u);
        for (unsigned it = 0u; it < n_valid; ++it) {
            if (it + 1u < n_valid) {
                const unsigned nxt = it + 1u;
                const event_t nev = (nxt & 1u) ? EVENT_ID1 : EVENT_ID0;
                if (nxt >= 2u) asc_sync_wait(PIPE_V, PIPE_MTE2, nev);
                issue_s6(nxt);
            }
            const unsigned sl = it & 1u;
            const event_t ev_in  = sl ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_out = sl ? EVENT_ID3 : EVENT_ID2;
            __ubuf__ uint8_t* sb      = slots + sl * SlotBytes;
            __ubuf__ float* t_ub      = reinterpret_cast<__ubuf__ float*>(sb);
            __ubuf__ float* k_ub      = reinterpret_cast<__ubuf__ float*>(sb + 256u);
            __ubuf__ uint8_t* out_608 = sb + 2304u;
            __ubuf__ uint16_t* sc_tmp = reinterpret_cast<__ubuf__ uint16_t*>(sb + 3072u);

            if (it >= 2u) asc_sync_wait(PIPE_MTE3, PIPE_V, ev_out);
            asc_sync_wait(PIPE_MTE2, PIPE_V, ev_in);
            ag_seed_sgl_v4_608_vf(out_608, sc_tmp, k_ub, kn_all + v_stage[it] * 512u, t_ub, eps_kv);
            if (it + 2u < n_valid) asc_sync_notify(PIPE_V, PIPE_MTE2, ev_in);
            asc_sync_notify(PIPE_V, PIPE_S, ev_out);
            asc_sync_wait(PIPE_V, PIPE_S, ev_out);
            __ubuf__ uint16_t* tail_u16 = reinterpret_cast<__ubuf__ uint16_t*>(out_608 + 576u);
            #pragma unroll
            for (unsigned v = 0u; v < 7u; ++v) tail_u16[v] = sc_tmp[v * 16u];
            #pragma unroll
            for (unsigned v = 7u; v < 16u; ++v) tail_u16[v] = 0u;
            asc_sync_notify(PIPE_S, PIPE_MTE3, ev_out);
            asc_sync_wait(PIPE_S, PIPE_MTE3, ev_out);
            asc_sync_notify(PIPE_V, PIPE_MTE3, ev_out);
            asc_sync_wait(PIPE_V, PIPE_MTE3, ev_out);

            const unsigned stage = v_stage[it];
            __gm__ uint8_t* ori_dst = (stage == 0u) ? ori0_u8 : ((stage == 1u) ? ori1_u8 : ori2_u8);
            asc_copy_ub2gm_align(ori_dst + v_slot[it] * 608u, out_608, 608u);
            if (it + 2u < n_valid) asc_sync_notify(PIPE_MTE3, PIPE_V, ev_out);
        }
    }
    asc_sync_pipe(PIPE_ALL);
}

