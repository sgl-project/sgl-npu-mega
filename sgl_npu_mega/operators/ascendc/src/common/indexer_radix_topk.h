// SPDX-License-Identifier: Apache-2.0
// Shared AscendC pure-SIMD chistv2 radix Top-K and register-resident 512-element
// bitonic sort helpers for DeepSeek-V4.1-Flash dense (quant_lightning_indexer) and
// sparse (quant_sparse_lightning_indexer) indexers on Ascend 950DT (dav-3510).
#pragma once

#include <stdint.h>
#include "c_api/asc_simd.h"

namespace dsv41 {

#ifdef __DAV_C310_VEC__

// Fast 2-pass 4-way unrolled pure-SIMD hardware chistv2 radix Top-K:
//   - Supports 1 <= k_want < n_valid (dense QLI up to n_valid <= 17408, sparse QSLI up to 16384;
//     caller must size `out_pos` >= n_valid + 256 uint16 slots).
//   - Emits all (v > kth) then (v == kth) in ascending position order (tie-stable across shards).
//   - When WriteValidCnt == true and kth == 0, masks out (v == 0) and writes the exact valid count
//     to `out_n_valid_u32[0..63]` so sparse callers pack a dense valid prefix + `-1` tail.
template <bool WriteValidCnt = false>
__simd_vf__ inline void vf_radix_topk_u16(
        __ubuf__ uint16_t* out_pos,
        __ubuf__ uint32_t* out_n_valid_u32,
        __ubuf__ uint16_t* scores,
        uint32_t n_valid,
        uint32_t k_want) {
    asc_mem_bar(VST_VLD);
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all8 = asc_create_mask_b8(PAT_ALL);
    const uint16_t bottom_k = static_cast<uint16_t>(n_valid - k_want + 1u);

    auto* sc_u8 = reinterpret_cast<__ubuf__ uint8_t*>(scores);
    vector_uint16_t h0_0 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t h1_0 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t h0_1 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t h1_1 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t h0_2 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t h1_2 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t h0_3 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t h1_3 = asc_duplicate_scalar(uint16_t(0u), all16);

    uint32_t pos = 0u;
    for (; pos + 1024u <= n_valid; pos += 1024u) {
        vector_uint8_t b0, b1, lo_b, hi_b;
        b0 = asc_loadalign(sc_u8 + pos * 2u);
        b1 = asc_loadalign(sc_u8 + pos * 2u + 256u);
        asc_deintlv(lo_b, hi_b, b0, b1);
        asc_cumulative_histogram_bin0(h0_0, hi_b, all8);
        asc_cumulative_histogram_bin1(h1_0, hi_b, all8);

        b0 = asc_loadalign(sc_u8 + pos * 2u + 512u);
        b1 = asc_loadalign(sc_u8 + pos * 2u + 768u);
        asc_deintlv(lo_b, hi_b, b0, b1);
        asc_cumulative_histogram_bin0(h0_1, hi_b, all8);
        asc_cumulative_histogram_bin1(h1_1, hi_b, all8);

        b0 = asc_loadalign(sc_u8 + pos * 2u + 1024u);
        b1 = asc_loadalign(sc_u8 + pos * 2u + 1280u);
        asc_deintlv(lo_b, hi_b, b0, b1);
        asc_cumulative_histogram_bin0(h0_2, hi_b, all8);
        asc_cumulative_histogram_bin1(h1_2, hi_b, all8);

        b0 = asc_loadalign(sc_u8 + pos * 2u + 1536u);
        b1 = asc_loadalign(sc_u8 + pos * 2u + 1792u);
        asc_deintlv(lo_b, hi_b, b0, b1);
        asc_cumulative_histogram_bin0(h0_3, hi_b, all8);
        asc_cumulative_histogram_bin1(h1_3, hi_b, all8);
    }
    vector_uint16_t h0 = asc_add(asc_add(h0_0, h0_1, all16), asc_add(h0_2, h0_3, all16), all16);
    vector_uint16_t h1 = asc_add(asc_add(h1_0, h1_1, all16), asc_add(h1_2, h1_3, all16), all16);
    uint32_t rem = n_valid - pos;
    for (; pos < n_valid; pos += 256u) {
        vector_bool m8 = asc_update_mask_b8(rem);
        vector_uint8_t b0 = asc_loadalign(sc_u8 + pos * 2u);
        vector_uint8_t b1 = asc_loadalign(sc_u8 + pos * 2u + 256u);
        vector_uint8_t lo_b, hi_b;
        asc_deintlv(lo_b, hi_b, b0, b1);
        asc_cumulative_histogram_bin0(h0, hi_b, m8);
        asc_cumulative_histogram_bin1(h1, hi_b, m8);
    }

    vector_uint16_t ffff16 = asc_duplicate_scalar(uint16_t(0xFFFFu), all16);
    vector_int16_t ar0_i = asc_arange(int16_t(0));
    vector_int16_t ar1_i = asc_arange(int16_t(128));
    vector_uint16_t ar0 = reinterpret_cast<vector_uint16_t&>(ar0_i);
    vector_uint16_t ar1 = reinterpret_cast<vector_uint16_t&>(ar1_i);
    vector_uint16_t c0 = asc_select(ar0, ffff16, asc_ge_scalar(h0, bottom_k, all16));
    vector_uint16_t c1 = asc_select(ar1, ffff16, asc_ge_scalar(h1, bottom_k, all16));
    vector_uint16_t ht_v = asc_duplicate(asc_reduce_min(asc_min(c0, c1, all16), all16), all16);

    vector_bool is_ht0 = asc_eq_scalar(ht_v, uint16_t(0u), all16);
    vector_uint16_t prev_b = asc_sub(ht_v, asc_duplicate_scalar(uint16_t(1u), all16), all16);
    vector_bool prev_in_0 = asc_lt_scalar(prev_b, uint16_t(128u), all16);
    vector_uint16_t prev_idx = asc_and(prev_b, asc_duplicate_scalar(uint16_t(127u), all16), all16);
    vector_uint16_t prev_cum = asc_select(asc_gather(h0, prev_idx), asc_gather(h1, prev_idx), prev_in_0);
    prev_cum = asc_select(asc_duplicate_scalar(uint16_t(0u), all16), prev_cum, is_ht0);
    vector_uint16_t next_k_v = asc_sub(asc_duplicate_scalar(bottom_k, all16), prev_cum, all16);

    vector_uint8_t ht_u8 = asc_duplicate(asc_pack_to_low(ht_v), all8);
    vector_uint16_t l0_0 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t l1_0 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t l0_1 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t l1_1 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t l0_2 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t l1_2 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t l0_3 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t l1_3 = asc_duplicate_scalar(uint16_t(0u), all16);

    pos = 0u;
    for (; pos + 1024u <= n_valid; pos += 1024u) {
        vector_uint8_t b0, b1, lo_b, hi_b;
        vector_bool eq_hi;
        b0 = asc_loadalign(sc_u8 + pos * 2u);
        b1 = asc_loadalign(sc_u8 + pos * 2u + 256u);
        asc_deintlv(lo_b, hi_b, b0, b1);
        eq_hi = asc_eq(hi_b, ht_u8, all8);
        asc_cumulative_histogram_bin0(l0_0, lo_b, eq_hi);
        asc_cumulative_histogram_bin1(l1_0, lo_b, eq_hi);

        b0 = asc_loadalign(sc_u8 + pos * 2u + 512u);
        b1 = asc_loadalign(sc_u8 + pos * 2u + 768u);
        asc_deintlv(lo_b, hi_b, b0, b1);
        eq_hi = asc_eq(hi_b, ht_u8, all8);
        asc_cumulative_histogram_bin0(l0_1, lo_b, eq_hi);
        asc_cumulative_histogram_bin1(l1_1, lo_b, eq_hi);

        b0 = asc_loadalign(sc_u8 + pos * 2u + 1024u);
        b1 = asc_loadalign(sc_u8 + pos * 2u + 1280u);
        asc_deintlv(lo_b, hi_b, b0, b1);
        eq_hi = asc_eq(hi_b, ht_u8, all8);
        asc_cumulative_histogram_bin0(l0_2, lo_b, eq_hi);
        asc_cumulative_histogram_bin1(l1_2, lo_b, eq_hi);

        b0 = asc_loadalign(sc_u8 + pos * 2u + 1536u);
        b1 = asc_loadalign(sc_u8 + pos * 2u + 1792u);
        asc_deintlv(lo_b, hi_b, b0, b1);
        eq_hi = asc_eq(hi_b, ht_u8, all8);
        asc_cumulative_histogram_bin0(l0_3, lo_b, eq_hi);
        asc_cumulative_histogram_bin1(l1_3, lo_b, eq_hi);
    }
    vector_uint16_t l0 = asc_add(asc_add(l0_0, l0_1, all16), asc_add(l0_2, l0_3, all16), all16);
    vector_uint16_t l1 = asc_add(asc_add(l1_0, l1_1, all16), asc_add(l1_2, l1_3, all16), all16);
    rem = n_valid - pos;
    for (; pos < n_valid; pos += 256u) {
        vector_bool m8 = asc_update_mask_b8(rem);
        vector_uint8_t b0 = asc_loadalign(sc_u8 + pos * 2u);
        vector_uint8_t b1 = asc_loadalign(sc_u8 + pos * 2u + 256u);
        vector_uint8_t lo_b, hi_b;
        asc_deintlv(lo_b, hi_b, b0, b1);
        vector_bool eq_hi = asc_eq(hi_b, ht_u8, m8);
        asc_cumulative_histogram_bin0(l0, lo_b, eq_hi);
        asc_cumulative_histogram_bin1(l1, lo_b, eq_hi);
    }

    vector_uint16_t lc0 = asc_select(ar0, ffff16, asc_ge(l0, next_k_v, all16));
    vector_uint16_t lc1 = asc_select(ar1, ffff16, asc_ge(l1, next_k_v, all16));
    vector_uint16_t lt_v = asc_duplicate(asc_reduce_min(asc_min(lc0, lc1, all16), all16), all16);
    vector_uint16_t kth_v = asc_or(asc_shiftleft_scalar(ht_v, 8, all16), lt_v, all16);

    vector_bool allow_eq_m = all16;
    if constexpr (WriteValidCnt) {
        vector_uint16_t m127 = asc_duplicate_scalar(uint16_t(127u), all16);
        vector_bool lt_in_0 = asc_lt_scalar(lt_v, uint16_t(128u), all16);
        vector_uint16_t lt_idx = asc_and(lt_v, m127, all16);
        vector_uint16_t l_at_lt = asc_select(asc_gather(l0, lt_idx), asc_gather(l1, lt_idx), lt_in_0);
        vector_uint16_t raw_need_eq = asc_add_scalar(asc_sub(l_at_lt, next_k_v, all16), uint16_t(1u), all16);
        vector_bool kth_is_zero = asc_eq_scalar(kth_v, uint16_t(0u), all16);
        allow_eq_m = asc_gt_scalar(kth_v, uint16_t(0u), all16);
        vector_uint16_t kw16 = asc_duplicate_scalar(static_cast<uint16_t>(k_want), all16);
        vector_uint16_t n_val16 = asc_select(asc_sub(kw16, raw_need_eq, all16), kw16, kth_is_zero);
        vector_bool all32 = asc_create_mask_b32(PAT_ALL);
        asc_storealign(out_n_valid_u32, asc_unpack_lower(n_val16), all32);
    } else {
        (void)out_n_valid_u32;
    }

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign st_buf;
    vector_uint16_t sqz_tmp;

    rem = n_valid;
    for (uint32_t p = 0u; p < n_valid; p += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem);
        vector_uint16_t v = asc_loadalign(scores + p);
        vector_bool gt_m = asc_gt(v, kth_v, m16);
        vector_uint16_t p_idx = asc_add_scalar(ar0, static_cast<uint16_t>(p), all16);
        asc_squeeze_and_storeunalign(out_pos, sqz_tmp, st_buf, p_idx, gt_m);
    }
    rem = n_valid;
    for (uint32_t p = 0u; p < n_valid; p += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem);
        vector_uint16_t v = asc_loadalign(scores + p);
        vector_bool eq_m = asc_eq(v, kth_v, m16);
        if constexpr (WriteValidCnt) {
            eq_m = asc_and(eq_m, allow_eq_m, m16);
        }
        vector_uint16_t p_idx = asc_add_scalar(ar0, static_cast<uint16_t>(p), all16);
        asc_squeeze_and_storeunalign(out_pos, sqz_tmp, st_buf, p_idx, eq_m);
    }
    asc_squeeze_and_storeunalign_finalize(out_pos, st_buf);
    asc_mem_bar(VST_VLD);
}

// Register-resident bitonic sort helpers for 512 x uint32_t (zero dynamic stack arrays, zero UB scratch).
__simd_callee__ inline vector_uint32_t bitonic_intra_step_u32(
        vector_uint32_t v, vector_uint32_t perm_j, vector_bool m_min, vector_bool all32) {
    vector_uint32_t partner = asc_gather(v, perm_j);
    vector_uint32_t lo = asc_min(v, partner, all32);
    vector_uint32_t hi = asc_max(v, partner, all32);
    return asc_select(lo, hi, m_min);
}

__simd_callee__ inline void bitonic_inter_step_u32(
        vector_uint32_t& a, vector_uint32_t& b, bool descending, vector_bool all32) {
    vector_uint32_t lo = asc_min(a, b, all32);
    vector_uint32_t hi = asc_max(a, b, all32);
    a = descending ? hi : lo;
    b = descending ? lo : hi;
}

template <uint32_t DescMask>
__simd_callee__ inline void bitonic_intra_cascade_64_u32(
        vector_uint32_t& v0, vector_uint32_t& v1, vector_uint32_t& v2, vector_uint32_t& v3,
        vector_uint32_t& v4, vector_uint32_t& v5, vector_uint32_t& v6, vector_uint32_t& v7,
        vector_uint32_t lane, vector_uint32_t zero32, vector_bool all32) {
    for (uint32_t j = 32u; j >= 1u; j >>= 1) {
        vector_uint32_t j_v = asc_duplicate_scalar(j, all32);
        vector_uint32_t perm_j = asc_xor(lane, j_v, all32);
        vector_uint32_t j_bit = asc_and(lane, j_v, all32);
        vector_bool m_asc = asc_eq(j_bit, zero32, all32);
        vector_bool m_dsc = asc_gt(j_bit, zero32, all32);
        v0 = bitonic_intra_step_u32(v0, perm_j, ((DescMask & 0x01u) != 0u) ? m_dsc : m_asc, all32);
        v1 = bitonic_intra_step_u32(v1, perm_j, ((DescMask & 0x02u) != 0u) ? m_dsc : m_asc, all32);
        v2 = bitonic_intra_step_u32(v2, perm_j, ((DescMask & 0x04u) != 0u) ? m_dsc : m_asc, all32);
        v3 = bitonic_intra_step_u32(v3, perm_j, ((DescMask & 0x08u) != 0u) ? m_dsc : m_asc, all32);
        v4 = bitonic_intra_step_u32(v4, perm_j, ((DescMask & 0x10u) != 0u) ? m_dsc : m_asc, all32);
        v5 = bitonic_intra_step_u32(v5, perm_j, ((DescMask & 0x20u) != 0u) ? m_dsc : m_asc, all32);
        v6 = bitonic_intra_step_u32(v6, perm_j, ((DescMask & 0x40u) != 0u) ? m_dsc : m_asc, all32);
        v7 = bitonic_intra_step_u32(v7, perm_j, ((DescMask & 0x80u) != 0u) ? m_dsc : m_asc, all32);
    }
}

template <int16_t LK, int16_t LJ>
__simd_callee__ inline void bitonic_intra_same_u32(
        vector_uint32_t& v0, vector_uint32_t& v1, vector_uint32_t& v2, vector_uint32_t& v3,
        vector_uint32_t& v4, vector_uint32_t& v5, vector_uint32_t& v6, vector_uint32_t& v7,
        vector_uint32_t lane, vector_uint32_t zero32, vector_uint32_t one32, vector_bool all32) {
    vector_uint32_t perm_j = asc_xor(lane, asc_duplicate_scalar(1u << LJ, all32), all32);
    vector_uint32_t b_kj = asc_xor(
        asc_shiftright_scalar(lane, LK, all32),
        asc_shiftright_scalar(lane, LJ, all32), all32);
    vector_bool m_min = asc_eq(asc_and(b_kj, one32, all32), zero32, all32);
    v0 = bitonic_intra_step_u32(v0, perm_j, m_min, all32);
    v1 = bitonic_intra_step_u32(v1, perm_j, m_min, all32);
    v2 = bitonic_intra_step_u32(v2, perm_j, m_min, all32);
    v3 = bitonic_intra_step_u32(v3, perm_j, m_min, all32);
    v4 = bitonic_intra_step_u32(v4, perm_j, m_min, all32);
    v5 = bitonic_intra_step_u32(v5, perm_j, m_min, all32);
    v6 = bitonic_intra_step_u32(v6, perm_j, m_min, all32);
    v7 = bitonic_intra_step_u32(v7, perm_j, m_min, all32);
}

// Pure-SIMD in-place ascending sort of 512 x int32_t interpreted as uint32_t:
// valid indices [0..135167] sort strictly ascending FIRST, and -1 (0xFFFFFFFFu) sorts LAST!
__simd_vf__ inline void vf_bitonic_sort_u32_512(__ubuf__ int32_t* buf) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane_i = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(lane_i);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_uint32_t one32  = asc_duplicate_scalar(1u, all32);

    auto* u = reinterpret_cast<__ubuf__ uint32_t*>(buf);
    vector_uint32_t v0 = asc_loadalign(u + 0u * 64u);
    vector_uint32_t v1 = asc_loadalign(u + 1u * 64u);
    vector_uint32_t v2 = asc_loadalign(u + 2u * 64u);
    vector_uint32_t v3 = asc_loadalign(u + 3u * 64u);
    vector_uint32_t v4 = asc_loadalign(u + 4u * 64u);
    vector_uint32_t v5 = asc_loadalign(u + 5u * 64u);
    vector_uint32_t v6 = asc_loadalign(u + 6u * 64u);
    vector_uint32_t v7 = asc_loadalign(u + 7u * 64u);

    // Stages k = 2, 4, 8, 16, 32 (purely intra-register, compile-time constant shift immediates).
    bitonic_intra_same_u32<1, 0>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<2, 1>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<2, 0>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<3, 2>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<3, 1>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<3, 0>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<4, 3>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<4, 2>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<4, 1>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<4, 0>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<5, 4>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<5, 3>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<5, 2>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<5, 1>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);
    bitonic_intra_same_u32<5, 0>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, one32, all32);

    // Stage k = 64: alternating ascending/descending 64-element sorted blocks (desc_mask = 0xAA).
    bitonic_intra_cascade_64_u32<0xAAu>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, all32);

    // Stage k = 128: inter j=64 + intra cascade (desc_mask = 0xCC).
    bitonic_inter_step_u32(v0, v1, false, all32);
    bitonic_inter_step_u32(v2, v3, true,  all32);
    bitonic_inter_step_u32(v4, v5, false, all32);
    bitonic_inter_step_u32(v6, v7, true,  all32);
    bitonic_intra_cascade_64_u32<0xCCu>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, all32);

    // Stage k = 256: inter j=128, j=64 + intra cascade (desc_mask = 0xF0).
    bitonic_inter_step_u32(v0, v2, false, all32);
    bitonic_inter_step_u32(v1, v3, false, all32);
    bitonic_inter_step_u32(v4, v6, true,  all32);
    bitonic_inter_step_u32(v5, v7, true,  all32);
    bitonic_inter_step_u32(v0, v1, false, all32);
    bitonic_inter_step_u32(v2, v3, false, all32);
    bitonic_inter_step_u32(v4, v5, true,  all32);
    bitonic_inter_step_u32(v6, v7, true,  all32);
    bitonic_intra_cascade_64_u32<0xF0u>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, all32);

    // Stage k = 512: inter j=256, j=128, j=64 + intra cascade (all ascending, desc_mask = 0x00).
    bitonic_inter_step_u32(v0, v4, false, all32);
    bitonic_inter_step_u32(v1, v5, false, all32);
    bitonic_inter_step_u32(v2, v6, false, all32);
    bitonic_inter_step_u32(v3, v7, false, all32);
    bitonic_inter_step_u32(v0, v2, false, all32);
    bitonic_inter_step_u32(v1, v3, false, all32);
    bitonic_inter_step_u32(v4, v6, false, all32);
    bitonic_inter_step_u32(v5, v7, false, all32);
    bitonic_inter_step_u32(v0, v1, false, all32);
    bitonic_inter_step_u32(v2, v3, false, all32);
    bitonic_inter_step_u32(v4, v5, false, all32);
    bitonic_inter_step_u32(v6, v7, false, all32);
    bitonic_intra_cascade_64_u32<0x00u>(v0, v1, v2, v3, v4, v5, v6, v7, lane, zero32, all32);

    asc_storealign(u + 0u * 64u, v0, all32);
    asc_storealign(u + 1u * 64u, v1, all32);
    asc_storealign(u + 2u * 64u, v2, all32);
    asc_storealign(u + 3u * 64u, v3, all32);
    asc_storealign(u + 4u * 64u, v4, all32);
    asc_storealign(u + 5u * 64u, v5, all32);
    asc_storealign(u + 6u * 64u, v6, all32);
    asc_storealign(u + 7u * 64u, v7, all32);
}

#endif  // __DAV_C310_VEC__

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
// Partition NumWorkers (32 AICs) across bs requests (shared by quant_lightning_indexer & quant_sparse_lightning_indexer).
template <uint32_t NumWorkers = 32u>
__aicore__ inline void resolve_shard_assignment(
        uint32_t blk, uint32_t bs,
        uint32_t& my_b, uint32_t& shard_beg, uint32_t& my_shards, uint32_t& local_s) {
    const uint32_t base_s = NumWorkers / bs;
    const uint32_t rem_s = NumWorkers % bs;
    uint32_t cur = 0u;
    my_b = 0u;
    shard_beg = 0u;
    my_shards = base_s;
    local_s = 0u;
    for (uint32_t b = 0u; b < bs; ++b) {
        const uint32_t sb = base_s + ((b < rem_s) ? 1u : 0u);
        if (blk >= cur && blk < cur + sb) {
            my_b = b;
            shard_beg = cur;
            my_shards = sb;
            local_s = blk - cur;
            return;
        }
        cur += sb;
    }
}

template <uint32_t NumWorkers = 32u>
__aicore__ inline void resolve_req_shards(
        uint32_t b, uint32_t bs, uint32_t& shard_beg, uint32_t& s_cnt) {
    const uint32_t base_s = NumWorkers / bs;
    const uint32_t rem_s = NumWorkers % bs;
    shard_beg = b * base_s + ((b < rem_s) ? b : rem_s);
    s_cnt = base_s + ((b < rem_s) ? 1u : 0u);
}
#endif  // __DAV_C310_CUBE__ || __DAV_C310_VEC__

}  // namespace dsv41
