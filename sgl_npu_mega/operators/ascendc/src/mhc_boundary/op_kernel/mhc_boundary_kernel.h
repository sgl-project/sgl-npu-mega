#pragma once
#include "../op_host/mhc_boundary_tiling.h"

// Standalone entry points (embeddable mHC Stage 0 header!).
// Ascend 950DT (dav-3510) Native Ascend C mHC Boundary Kernel (MERGE=0/1/2 + Tap + FFN_SLOTS=1/7).
// 1. Column-sharded across ALL 64 AIVs (80 cols/AIV = 160B BF16 / 320B FP32, 32B-aligned):
// - Reads FN [24, 20480] (1.97 MB) ONCE across all T tokens (6x less HBM traffic at T=6!).
// - Double-buffered 8-row FN bursts (16 KiB/bank) overlapped with vectorized FMA.
// 2. Zero GM RAW buffer: raw_ub[0..T-1][0..79] stays 100% UB-resident across the single barrier
// and feeds Phase 2 Y RMSNorm directly!
// 3. 100% vectorized Sinkhorn (20 rounds of 4x4 in 16-lane FP32 vector registers) and Engram gates
// (zero <cmath> scalar math, zero PIPE_V <-> PIPE_S stalls).

#ifndef DSV41_BLADERT_NATIVE
#include "acl/acl.h"
#endif
#include "c_api/asc_simd.h"
#include "simd_common.h"
#include "sync_common.h"

namespace ag_hc {

__aicore__ inline unsigned hc_block_idx() {
#ifdef DSV41_BLADERT_NATIVE
    return static_cast<unsigned>(get_block_idx());
#else
    return static_cast<unsigned>(block_idx);
#endif
}

__aicore__ inline unsigned hc_sub_block_id() {
#ifdef DSV41_BLADERT_NATIVE
#ifdef __DAV_C310_VEC__
    return static_cast<unsigned>(get_subblockid());
#else
    return 0u;
#endif
#else
    return static_cast<unsigned>(asc_get_sub_block_id());
#endif
}

__aicore__ inline void ag_hc_rendezvous() {
#ifdef DSV41_BLADERT_NATIVE
    // BladeRT-safe FFTS+ barrier strictly outside reserved {11, 12, 13, 14} / {27..30}.
    asc_sync_pipe(PIPE_ALL);
#ifdef __DAV_C310_CUBE__
    asc_sync_intra_wait(PIPE_S, 6);
    asc_sync_intra_wait(PIPE_S, 22);
    asc_sync_inter_arrive(PIPE_FIX, 8);
    asc_sync_inter_wait(PIPE_S, 8);
    asc_sync_intra_arrive(PIPE_S, 7);
    asc_sync_intra_arrive(PIPE_S, 23);
#endif
#ifdef __DAV_C310_VEC__
    asc_sync_intra_arrive(PIPE_MTE3, 6);
    asc_sync_intra_wait(PIPE_S, 7);
#endif
#else
    dsv41::rendezvous<11u, false>();
#endif
}

__simd_callee__ inline vector_float ag_hc_bf16_rne(vector_float x, vector_bool mask) {
    return dsv41::bf16_rne(x, mask);
}

__simd_callee__ inline void ag_hc_store_bf16_80(__ubuf__ bfloat16_t* dst, vector_float v0, vector_float v1,
                                                vector_bool all) {
    vector_bfloat16_t b0 = asc_float2bfloat16_rn(v0, all, ASC_POSITION_EVEN);
    vector_bfloat16_t b1 = asc_float2bfloat16_rn(v1, all, ASC_POSITION_EVEN);
    asc_storealign_pack((__ubuf__ uint32_t*)(dst), reinterpret_cast<vector_uint32_t&>(b0), all);
    asc_storealign_pack((__ubuf__ uint32_t*)(dst + 64u), reinterpret_cast<vector_uint32_t&>(b1), all);
}

// Compute x_post[0..79] in FP32 from x_buf (FFN_SLOTS=1 BF16/FP32 or FFN_SLOTS=7 FP32)
__simd_callee__ inline void ag_hc_load_x_post(
        vector_float& x0, vector_float& x1,
        __ubuf__ uint8_t* x_buf, unsigned ffn_slots, unsigned x_is_fp32, vector_bool all) {
    if (ffn_slots == 7u) {
        __ubuf__ float* xf = reinterpret_cast<__ubuf__ float*>(x_buf);
        x0 = ag_hc_bf16_rne(asc_loadalign(xf), all);
        x1 = ag_hc_bf16_rne(asc_loadalign(xf + 64u), all);
        for (unsigned s = 1u; s < 7u; ++s) {
            x0 = asc_add(x0, ag_hc_bf16_rne(asc_loadalign(xf + s * AG_HC_STRIDE), all), all);
            x1 = asc_add(x1, ag_hc_bf16_rne(asc_loadalign(xf + s * AG_HC_STRIDE + 64u), all), all);
        }
        x0 = ag_hc_bf16_rne(x0, all);
        x1 = ag_hc_bf16_rne(x1, all);
    } else if (x_is_fp32) {
        __ubuf__ float* xf = reinterpret_cast<__ubuf__ float*>(x_buf);
        x0 = ag_hc_bf16_rne(asc_loadalign(xf), all);
        x1 = ag_hc_bf16_rne(asc_loadalign(xf + 64u), all);
    } else {
        __ubuf__ bfloat16_t* xb = reinterpret_cast<__ubuf__ bfloat16_t*>(x_buf);
        x0 = asc_bfloat162float(asc_loadalign_unpack(xb), all, ASC_POSITION_EVEN);
        x1 = asc_bfloat162float(asc_loadalign_unpack(xb + 64u), all, ASC_POSITION_EVEN);
    }
}

// Sum 64 workers' [3, 32] Engram partials -> compute all T*4 <= 32 gates in ONE VF!
__simd_vf__ inline void ag_hc_engram_gates_vf(
        __ubuf__ float* gates_out, __ubuf__ float* eng_all, float rms_eps) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float dot = asc_loadalign(eng_all + 0u);
    vector_float q2 = asc_loadalign(eng_all + 32u);
    vector_float k2 = asc_loadalign(eng_all + 64u);
    // Note: each worker has 96 floats (0..31 dot, 32..63 q2, 64..95 k2); loadaligned at 0, 32, 64 (128B aligned!)
    for (unsigned p = 1u; p < 64u; ++p) {
        dot = asc_add(dot, asc_loadalign(eng_all + p * 96u + 0u), all);
        q2 = asc_add(q2, asc_loadalign(eng_all + p * 96u + 32u), all);
        k2 = asc_add(k2, asc_loadalign(eng_all + p * 96u + 64u), all);
    }
    vector_float inv_d = asc_duplicate_scalar(1.0f / 5120.0f, all);
    vector_float eps_v = asc_duplicate_scalar(rms_eps, all);
    vector_float one = asc_duplicate_scalar(1.0f, all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float rq = asc_div(one, asc_sqrt(asc_add(asc_mul(q2, inv_d, all), eps_v, all), all), all);
    vector_float rk = asc_div(one, asc_sqrt(asc_add(asc_mul(k2, inv_d, all), eps_v, all), all), all);
    vector_float score = asc_mul(asc_mul(dot, asc_mul(rq, rk, all), all),
                                 asc_duplicate_scalar(AG_HC_INV_SQRT_D, all), all);
    vector_float mag = asc_sqrt(asc_max_scalar(asc_abs(score, all), 1.0e-6f, all), all);
    vector_float smag = asc_select(asc_neg(mag, all), mag, asc_lt(score, zero, all));
    vector_float gate = asc_div(one, asc_add(one, asc_exp(asc_neg(smag, all), all), all), all);
    vector_bool m32 = asc_create_mask_b32(PAT_VL32);
    asc_storealign(gates_out, gate, m32);
}

// 32-AIC Split-K Cube Dual-BF16 FN [48, 20480] Projection + Vectorized Finalize
// Splits K=20480 across all 32 AICs (K_slice=640, 5 K-tiles of BK=128).
// FN_DUAL [48, 20480] BF16: rows 0..23 = bf16(FN), rows 24..47 = bf16(FN - bf16(FN)).
// Total L1 per AIC = 20 KiB (x) + 60 KiB (w) = 80 KiB (1 burst each!).
template <bool WPreloaded>
__aicore__ inline void ag_hc_cube_fn_splitk(
        __gm__ bfloat16_t* x_bf16, __gm__ bfloat16_t* fn_dual, __gm__ float* part_cube, unsigned T) {
    constexpr unsigned M = 16u, N = 48u, K = 20480u, KSlice = 640u, BK = 128u, Steps = 5u;
    const unsigned bid = hc_block_idx();
    const unsigned k_off = bid * KSlice;
    __cbuf__ bfloat16_t* x_l1 = reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0)); // 20 KiB
    __cbuf__ bfloat16_t* w_l1 = x_l1 + M * KSlice;                                                // 60 KiB
    __ca__ bfloat16_t* lhs0 = reinterpret_cast<__ca__ bfloat16_t*>(asc_get_phy_buf_addr(0));
    __ca__ bfloat16_t* lhs1 = lhs0 + M * BK;
    __cb__ bfloat16_t* rhs0 = reinterpret_cast<__cb__ bfloat16_t*>(asc_get_phy_buf_addr(0));
    __cb__ bfloat16_t* rhs1 = rhs0 + N * BK; // 48*128*2 = 12 KiB * 2 = 24 KiB <= 64 KiB!
    __cc__ float* acc = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0));
    constexpr uint64_t x_cfg = (static_cast<uint64_t>(M) << 32) | 0x10001ULL;
    constexpr uint64_t w_cfg = (static_cast<uint64_t>(N) << 32) | 0x10001ULL;

    asc_set_gm2l1_nz_para(x_cfg);
    asc_copy_gm2l1_nd2nz(x_l1, x_bf16 + k_off, K * sizeof(bfloat16_t),
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, T, KSlice, 0, false);
    if constexpr (!WPreloaded) {
        asc_set_gm2l1_nz_para(w_cfg);
        asc_copy_gm2l1_nd2nz(w_l1, fn_dual + k_off, K * sizeof(bfloat16_t),
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, N, KSlice, 0, false);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    for (unsigned i = 0u; i < Steps; ++i) {
        const unsigned sl = i & 1u;
        const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
        __ca__ bfloat16_t* lhs = sl ? lhs1 : lhs0;
        __cb__ bfloat16_t* rhs = sl ? rhs1 : rhs0;
        if (i >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
        asc_copy_l12l0a(lhs, x_l1 + i * M * BK, 0, 0, M / 16, BK / 16, M / 16, M / 16);
        asc_copy_l12l0b(rhs, w_l1 + i * N * BK, 0, 0, N / 16, BK / 16, N / 16, N / 16);
        asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
        asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
        if (i != 0u) asc_sync_pipe(PIPE_M);
        asc_mmad(acc, lhs, rhs, M, BK, N, asc_unit_flag_mode::DISABLE, false, false, i == 0u);
        if (i + 2u < Steps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
    }
    asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
    asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    // Write [T, 48] contiguous for this AIC at part_cube + bid * T * 48 (48*4=192B aligned!)
    asc_copy_l0c2gm(part_cube + bid * T * 48u, acc, N, T, N, M,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
}

// Zero-unused-activ MERGE=0/1 Cube Stage 1 VFs: pack ALL T tokens' ssq_activ[0..7] + ssq_raw[8..15] into 16 floats (64B)!
__simd_vf__ inline void ag_hc_merge0_cube_all_vf(
        __ubuf__ float* raw_ub, __ubuf__ float* ssq16_out,
        __ubuf__ bfloat16_t* h_bf16_all, __ubuf__ float* pre_ub, unsigned T) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m16 = asc_lt(lane, asc_duplicate_scalar(int32_t(16), all), all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float pre_all = asc_loadalign(pre_ub);
    vector_float ssq16 = zero;

    for (unsigned t = 0u; t < T; ++t) {
        __ubuf__ bfloat16_t* h_bf16 = h_bf16_all + t * 4u * AG_HC_STRIDE;
        vector_float a0_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float a0_1 = asc_select(asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN), zero, m16);
        vector_float a1_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float a1_1 = asc_select(asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN), zero, m16);
        vector_float a2_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float a2_1 = asc_select(asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN), zero, m16);
        vector_float a3_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float a3_1 = asc_select(asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN), zero, m16);

        vector_float p0 = asc_gather(pre_all, asc_duplicate_scalar(t * 4u + 0u, all));
        vector_float p1 = asc_gather(pre_all, asc_duplicate_scalar(t * 4u + 1u, all));
        vector_float p2 = asc_gather(pre_all, asc_duplicate_scalar(t * 4u + 2u, all));
        vector_float p3 = asc_gather(pre_all, asc_duplicate_scalar(t * 4u + 3u, all));

        vector_float r0 = ag_hc_bf16_rne(asc_add(asc_add(asc_mul(a0_0, p0, all), asc_mul(a1_0, p1, all), all),
                                                 asc_add(asc_mul(a2_0, p2, all), asc_mul(a3_0, p3, all), all), all), all);
        vector_float r1 = asc_select(ag_hc_bf16_rne(asc_add(asc_add(asc_mul(a0_1, p0, all), asc_mul(a1_1, p1, all), all),
                                                            asc_add(asc_mul(a2_1, p2, all), asc_mul(a3_1, p3, all), all), all), all), zero, m16);
        asc_storealign(raw_ub + t * AG_HC_STRIDE, r0, all);
        asc_storealign(raw_ub + t * AG_HC_STRIDE + 64u, r1, all);

        vector_float sa = asc_add(asc_add(asc_mul(a0_0, a0_0, all), asc_mul(a1_0, a1_0, all), all),
                                  asc_add(asc_mul(a2_0, a2_0, all), asc_mul(a3_0, a3_0, all), all), all);
        sa = asc_add(sa, asc_add(asc_add(asc_mul(a0_1, a0_1, all), asc_mul(a1_1, a1_1, all), all),
                                 asc_add(asc_mul(a2_1, a2_1, all), asc_mul(a3_1, a3_1, all), all), all), all);
        vector_float sr = asc_add(asc_mul(r0, r0, all), asc_mul(r1, r1, all), all);
        ssq16 = asc_select(asc_duplicate(asc_reduce_sum(sa, all), all), ssq16,
                           asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(t), all), all));
        ssq16 = asc_select(asc_duplicate(asc_reduce_sum(sr, all), all), ssq16,
                           asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(8u + t), all), all));
    }
    asc_storealign(ssq16_out, ssq16, m16);
}

__simd_vf__ inline void ag_hc_merge1_cube_all_vf(
        __ubuf__ float* raw_ub, __ubuf__ bfloat16_t* res_bf16_all, __ubuf__ bfloat16_t* tap_bf16_all,
        __ubuf__ float* ssq16_out, __ubuf__ bfloat16_t* h_bf16_all, __ubuf__ uint8_t* x_buf_all,
        __ubuf__ float* pre_ub, __ubuf__ float* post_ub, __ubuf__ float* comb_ub,
        unsigned T, unsigned ffn_slots, unsigned x_is_fp32, unsigned has_tap) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m16 = asc_lt(lane, asc_duplicate_scalar(int32_t(16), all), all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float pre_all = asc_loadalign(pre_ub);
    vector_float post_all = asc_loadalign(post_ub);
    vector_float ssq16 = zero;

    for (unsigned t = 0u; t < T; ++t) {
        __ubuf__ bfloat16_t* h_bf16 = h_bf16_all + t * 4u * AG_HC_STRIDE;
        __ubuf__ bfloat16_t* res_bf16 = res_bf16_all + t * 4u * AG_HC_STRIDE;
        __ubuf__ uint8_t* x_buf = x_buf_all + t * 7u * AG_HC_STRIDE * sizeof(float);

        vector_float h0_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float h0_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN);
        vector_float h1_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float h1_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN);
        vector_float h2_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float h2_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN);
        vector_float h3_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float h3_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN);

        vector_float x0, x1;
        ag_hc_load_x_post(x0, x1, x_buf, ffn_slots, x_is_fp32, all);
        vector_float cv = asc_loadalign(comb_ub + t * 16u);

        vector_float raw0 = zero, raw1 = zero, sa0 = zero, sa1 = zero, tap0 = zero, tap1 = zero;
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            vector_float pvj = asc_gather(post_all, asc_duplicate_scalar(t * 4u + j, all));
            vector_float prevj = asc_gather(pre_all, asc_duplicate_scalar(t * 4u + j, all));
            vector_float c0 = asc_gather(cv, asc_duplicate_scalar(0u + j, all));
            vector_float c1 = asc_gather(cv, asc_duplicate_scalar(4u + j, all));
            vector_float c2 = asc_gather(cv, asc_duplicate_scalar(8u + j, all));
            vector_float c3 = asc_gather(cv, asc_duplicate_scalar(12u + j, all));

            vector_float o0 = asc_add(asc_add(asc_mul(c0, h0_0, all), asc_mul(c1, h1_0, all), all),
                                      asc_add(asc_mul(c2, h2_0, all), asc_mul(c3, h3_0, all), all), all);
            o0 = asc_add(o0, asc_mul(pvj, x0, all), all);
            vector_bfloat16_t b0 = asc_float2bfloat16_rn(o0, all, ASC_POSITION_EVEN);
            asc_storealign_pack((__ubuf__ uint32_t*)(res_bf16 + j * AG_HC_STRIDE),
                                reinterpret_cast<vector_uint32_t&>(b0), all);
            vector_float a0 = asc_bfloat162float(b0, all, ASC_POSITION_EVEN);

            vector_float o1 = asc_add(asc_add(asc_mul(c0, h0_1, all), asc_mul(c1, h1_1, all), all),
                                      asc_add(asc_mul(c2, h2_1, all), asc_mul(c3, h3_1, all), all), all);
            o1 = asc_add(o1, asc_mul(pvj, x1, all), all);
            vector_bfloat16_t b1 = asc_float2bfloat16_rn(o1, all, ASC_POSITION_EVEN);
            asc_storealign_pack((__ubuf__ uint32_t*)(res_bf16 + j * AG_HC_STRIDE + 64u),
                                reinterpret_cast<vector_uint32_t&>(b1), all);
            vector_float a1 = asc_select(asc_bfloat162float(b1, all, ASC_POSITION_EVEN), zero, m16);

            raw0 = asc_add(raw0, asc_mul(a0, prevj, all), all);
            raw1 = asc_add(raw1, asc_mul(a1, prevj, all), all);
            sa0 = asc_add(sa0, asc_mul(a0, a0, all), all);
            sa1 = asc_add(sa1, asc_mul(a1, a1, all), all);
            if (has_tap) {
                tap0 = asc_add(tap0, a0, all);
                tap1 = asc_add(tap1, a1, all);
            }
        }
        if (has_tap) {
            vector_float qtr = asc_duplicate_scalar(0.25f, all);
            ag_hc_store_bf16_80(tap_bf16_all + t * AG_HC_STRIDE, asc_mul(tap0, qtr, all), asc_mul(tap1, qtr, all), all);
        }
        raw0 = ag_hc_bf16_rne(raw0, all);
        raw1 = asc_select(ag_hc_bf16_rne(raw1, all), zero, m16);
        asc_storealign(raw_ub + t * AG_HC_STRIDE, raw0, all);
        asc_storealign(raw_ub + t * AG_HC_STRIDE + 64u, raw1, all);

        vector_float sa = asc_add(sa0, sa1, all);
        vector_float sr = asc_add(asc_mul(raw0, raw0, all), asc_mul(raw1, raw1, all), all);
        ssq16 = asc_select(asc_duplicate(asc_reduce_sum(sa, all), all), ssq16,
                           asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(t), all), all));
        ssq16 = asc_select(asc_duplicate(asc_reduce_sum(sr, all), all), ssq16,
                           asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(8u + t), all), all));
    }
    asc_storealign(ssq16_out, ssq16, m16);
}

// Phase 2 Y RMSNorm using packed 4 KiB ssq16_all [64, 16] (6x less GM read than 24 KiB!)
__simd_vf__ inline void ag_hc_y_norm_packed16_vf(
        __ubuf__ bfloat16_t* y_bf16, __ubuf__ float* raw_ub,
        __ubuf__ float* ssq16_all, __ubuf__ float* norm_ub,
        unsigned T, float rms_eps) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m16 = asc_lt(lane, asc_duplicate_scalar(int32_t(16), all), all);
    vector_uint32_t lane_u = reinterpret_cast<vector_uint32_t&>(lane);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float one = asc_duplicate_scalar(1.0f, all);
    vector_float inv_d = asc_duplicate_scalar(1.0f / 5120.0f, all);
    vector_float eps_v = asc_duplicate_scalar(rms_eps, all);

    // Sum 64 workers' 16-float vectors (4 workers per 64-float vector -> 16 loads, fold 64->16!)
    vector_float acc = asc_loadalign(ssq16_all);
    for (unsigned k = 1u; k < 16u; ++k) {
        acc = asc_add(acc, asc_loadalign(ssq16_all + k * 64u), all);
    }
    vector_uint32_t sh32 = asc_and(asc_add_scalar(lane_u, 32u, all), asc_duplicate_scalar(63u, all), all);
    acc = asc_add(acc, asc_gather(acc, sh32), all);
    vector_uint32_t sh16 = asc_and(asc_add_scalar(lane_u, 16u, all), asc_duplicate_scalar(63u, all), all);
    acc = asc_add(acc, asc_gather(acc, sh16), all); // lanes 8..15 = ssq_raw[0..7]!

    vector_float w0 = asc_loadalign(norm_ub);
    vector_float w1 = asc_select(asc_loadalign(norm_ub + 64u), zero, m16);
    for (unsigned t = 0u; t < T; ++t) {
        vector_float ss = asc_gather(acc, asc_duplicate_scalar(8u + t, all));
        vector_float inv = asc_div(one, asc_sqrt(asc_add(asc_mul(ss, inv_d, all), eps_v, all), all), all);
        vector_float r0 = asc_loadalign(raw_ub + t * AG_HC_STRIDE);
        vector_float r1 = asc_loadalign(raw_ub + t * AG_HC_STRIDE + 64u);
        ag_hc_store_bf16_80(y_bf16 + t * AG_HC_STRIDE,
                            asc_mul(asc_mul(r0, inv, all), w0, all),
                            asc_mul(asc_mul(r1, inv, all), w1, all), all);
    }
}

// 1-VF MERGE=2 Phase 0 for ALL T tokens: zero per-token PIPE_S/MTE2 stalls, loads qk_f32 ONCE!
__simd_vf__ inline void ag_hc_engram_pre_all_vf(
        __ubuf__ float* activ_all, __ubuf__ float* eng_out,
        __ubuf__ bfloat16_t* h_bf16_all, __ubuf__ uint8_t* x_buf_all,
        __ubuf__ bfloat16_t* kv_bf16_all, __ubuf__ float* qk_f32,
        __ubuf__ float* post_ub, __ubuf__ float* comb_ub,
        unsigned T, unsigned ffn_slots, unsigned x_is_fp32) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m32 = asc_create_mask_b32(PAT_VL32);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m16 = asc_lt(lane, asc_duplicate_scalar(int32_t(16), all), all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);

    vector_float w0_0 = asc_loadalign(qk_f32 + 0u * AG_HC_STRIDE);
    vector_float w0_1 = asc_select(asc_loadalign(qk_f32 + 0u * AG_HC_STRIDE + 64u), zero, m16);
    vector_float w1_0 = asc_loadalign(qk_f32 + 1u * AG_HC_STRIDE);
    vector_float w1_1 = asc_select(asc_loadalign(qk_f32 + 1u * AG_HC_STRIDE + 64u), zero, m16);
    vector_float w2_0 = asc_loadalign(qk_f32 + 2u * AG_HC_STRIDE);
    vector_float w2_1 = asc_select(asc_loadalign(qk_f32 + 2u * AG_HC_STRIDE + 64u), zero, m16);
    vector_float w3_0 = asc_loadalign(qk_f32 + 3u * AG_HC_STRIDE);
    vector_float w3_1 = asc_select(asc_loadalign(qk_f32 + 3u * AG_HC_STRIDE + 64u), zero, m16);
    vector_float post_vec = asc_loadalign(post_ub);
    vector_float d_pack = zero, q2_pack = zero, k2_pack = zero;

    for (unsigned t = 0u; t < T; ++t) {
        __ubuf__ bfloat16_t* h_bf16 = h_bf16_all + t * 4u * AG_HC_STRIDE;
        __ubuf__ bfloat16_t* kv_bf16 = kv_bf16_all + t * 5u * AG_HC_STRIDE;
        __ubuf__ uint8_t* x_buf = x_buf_all + t * 7u * AG_HC_STRIDE * sizeof(float);
        __ubuf__ float* q_t = activ_all + t * 4u * AG_HC_STRIDE;

        vector_float h0_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float h0_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN);
        vector_float h1_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float h1_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN);
        vector_float h2_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float h2_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN);
        vector_float h3_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
        vector_float h3_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN);

        vector_float x0, x1;
        ag_hc_load_x_post(x0, x1, x_buf, ffn_slots, x_is_fp32, all);
        vector_float cv = asc_loadalign(comb_ub + t * 16u);

        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            vector_float pvj = asc_gather(post_vec, asc_duplicate_scalar(t * 4u + j, all));
            vector_float c0 = asc_gather(cv, asc_duplicate_scalar(0u + j, all));
            vector_float c1 = asc_gather(cv, asc_duplicate_scalar(4u + j, all));
            vector_float c2 = asc_gather(cv, asc_duplicate_scalar(8u + j, all));
            vector_float c3 = asc_gather(cv, asc_duplicate_scalar(12u + j, all));

            vector_float o0 = asc_mul(c0, h0_0, all);
            o0 = asc_add(o0, asc_mul(c1, h1_0, all), all);
            o0 = asc_add(o0, asc_mul(c2, h2_0, all), all);
            o0 = asc_add(o0, asc_mul(c3, h3_0, all), all);
            o0 = asc_add(o0, asc_mul(pvj, x0, all), all);
            vector_float q0 = ag_hc_bf16_rne(o0, all);

            vector_float o1 = asc_mul(c0, h0_1, all);
            o1 = asc_add(o1, asc_mul(c1, h1_1, all), all);
            o1 = asc_add(o1, asc_mul(c2, h2_1, all), all);
            o1 = asc_add(o1, asc_mul(c3, h3_1, all), all);
            o1 = asc_add(o1, asc_mul(pvj, x1, all), all);
            vector_float q1 = asc_select(ag_hc_bf16_rne(o1, all), zero, m16);

            asc_storealign(q_t + j * AG_HC_STRIDE, q0, all);
            asc_storealign(q_t + j * AG_HC_STRIDE + 64u, q1, all);

            vector_float k0 = asc_bfloat162float(asc_loadalign_unpack(kv_bf16 + j * AG_HC_STRIDE), all, ASC_POSITION_EVEN);
            vector_float k1 = asc_select(
                asc_bfloat162float(asc_loadalign_unpack(kv_bf16 + j * AG_HC_STRIDE + 64u), all, ASC_POSITION_EVEN), zero, m16);
            vector_float w0 = (j == 0u) ? w0_0 : ((j == 1u) ? w1_0 : ((j == 2u) ? w2_0 : w3_0));
            vector_float w1 = (j == 0u) ? w0_1 : ((j == 1u) ? w1_1 : ((j == 2u) ? w2_1 : w3_1));

            vector_float dv = asc_add(asc_mul(asc_mul(q0, w0, all), k0, all),
                                      asc_mul(asc_mul(q1, w1, all), k1, all), all);
            vector_float qv = asc_add(asc_mul(q0, q0, all), asc_mul(q1, q1, all), all);
            vector_float kv = asc_add(asc_mul(k0, k0, all), asc_mul(k1, k1, all), all);

            vector_bool hit = asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(t * 4u + j), all), all);
            d_pack = asc_select(asc_duplicate(asc_reduce_sum(dv, all), all), d_pack, hit);
            q2_pack = asc_select(asc_duplicate(asc_reduce_sum(qv, all), all), q2_pack, hit);
            k2_pack = asc_select(asc_duplicate(asc_reduce_sum(kv, all), all), k2_pack, hit);
        }
    }
    asc_storealign(eng_out + 0u, d_pack, m32);
    asc_storealign(eng_out + 32u, q2_pack, m32);
    asc_storealign(eng_out + 64u, k2_pack, m32);
}

// 1-VF MERGE=2 Apply gate to ALL T tokens' UB-resident q_all + KV[t*5+4] -> res_bf16_all, raw_ub, packed ssq16_out!
__simd_vf__ inline void ag_hc_merge2_cube_all_vf(
        __ubuf__ float* raw_ub, __ubuf__ bfloat16_t* res_bf16_all, __ubuf__ float* ssq16_out,
        __ubuf__ float* activ_all, __ubuf__ bfloat16_t* kv_bf16_all,
        __ubuf__ float* gates_ub, __ubuf__ float* pre_ub, unsigned T) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m16 = asc_lt(lane, asc_duplicate_scalar(int32_t(16), all), all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float g_vec = asc_loadalign(gates_ub);
    vector_float p_vec = asc_loadalign(pre_ub);
    vector_float ssq_vec = zero;

    for (unsigned t = 0u; t < T; ++t) {
        __ubuf__ bfloat16_t* v_bf16 = kv_bf16_all + (t * 5u + 4u) * AG_HC_STRIDE;
        __ubuf__ float* act_t = activ_all + t * 4u * AG_HC_STRIDE;
        __ubuf__ bfloat16_t* res_t = res_bf16_all + t * 4u * AG_HC_STRIDE;
        vector_float v0 = asc_bfloat162float(asc_loadalign_unpack(v_bf16), all, ASC_POSITION_EVEN);
        vector_float v1 = asc_select(
            asc_bfloat162float(asc_loadalign_unpack(v_bf16 + 64u), all, ASC_POSITION_EVEN), zero, m16);
        vector_float raw0 = zero, raw1 = zero;
        vector_float sa0 = zero, sa1 = zero;
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            vector_float gvj = asc_gather(g_vec, asc_duplicate_scalar(t * 4u + j, all));
            vector_float prevj = asc_gather(p_vec, asc_duplicate_scalar(t * 4u + j, all));
            vector_float q0 = asc_loadalign(act_t + j * AG_HC_STRIDE);
            vector_float q1 = asc_loadalign(act_t + j * AG_HC_STRIDE + 64u);
            vector_float o0 = asc_add(q0, asc_mul(gvj, v0, all), all);
            vector_float o1 = asc_add(q1, asc_mul(gvj, v1, all), all);
            vector_bfloat16_t b0 = asc_float2bfloat16_rn(o0, all, ASC_POSITION_EVEN);
            vector_bfloat16_t b1 = asc_float2bfloat16_rn(o1, all, ASC_POSITION_EVEN);
            asc_storealign_pack((__ubuf__ uint32_t*)(res_t + j * AG_HC_STRIDE),
                                reinterpret_cast<vector_uint32_t&>(b0), all);
            asc_storealign_pack((__ubuf__ uint32_t*)(res_t + j * AG_HC_STRIDE + 64u),
                                reinterpret_cast<vector_uint32_t&>(b1), all);
            vector_float a0 = asc_bfloat162float(b0, all, ASC_POSITION_EVEN);
            vector_float a1 = asc_select(asc_bfloat162float(b1, all, ASC_POSITION_EVEN), zero, m16);
            raw0 = asc_add(raw0, asc_mul(a0, prevj, all), all);
            raw1 = asc_add(raw1, asc_mul(a1, prevj, all), all);
            sa0 = asc_add(sa0, asc_mul(a0, a0, all), all);
            sa1 = asc_add(sa1, asc_mul(a1, a1, all), all);
        }
        raw0 = ag_hc_bf16_rne(raw0, all);
        raw1 = asc_select(ag_hc_bf16_rne(raw1, all), zero, m16);
        asc_storealign(raw_ub + t * AG_HC_STRIDE, raw0, all);
        asc_storealign(raw_ub + t * AG_HC_STRIDE + 64u, raw1, all);
        vector_float sa = asc_duplicate(asc_reduce_sum(asc_add(sa0, sa1, all), all), all);
        vector_float sr = asc_duplicate(asc_reduce_sum(asc_add(asc_mul(raw0, raw0, all), asc_mul(raw1, raw1, all), all), all), all);
        ssq_vec = asc_select(sa, ssq_vec, asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(t), all), all));
        ssq_vec = asc_select(sr, ssq_vec, asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(8u + t), all), all));
    }
    asc_storealign(ssq16_out, ssq_vec, m16);
}

// Phase 3 (pid == 0): Sum 32 AIC [T, 48] Dual-BF16 partials + packed 4 KiB ssq16_all [64, 16] -> 4-way Sinkhorn!
__simd_vf__ inline void ag_hc_finalize_cube_chunk_vf(
        __ubuf__ float* next_sep, __ubuf__ float* post_sep, __ubuf__ float* comb_ub,
        __ubuf__ float* cube_all, __ubuf__ float* ssq16_all, __ubuf__ float* base_ub, __ubuf__ float* scale_ub,
        unsigned tb, unsigned n_tok, unsigned T, float eps, float rms_eps, unsigned rounds) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool m8 = asc_create_mask_b32(PAT_VL8);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_uint32_t lane_u = reinterpret_cast<vector_uint32_t&>(lane);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float one = asc_duplicate_scalar(1.0f, all);
    vector_float two = asc_duplicate_scalar(2.0f, all);
    vector_float eps_v = asc_duplicate_scalar(eps, all);
    vector_float base = asc_loadalign(base_ub);
    vector_float sc = asc_loadalign(scale_ub);
    vector_float sc0 = asc_gather(sc, asc_duplicate_scalar(0u, all));
    vector_float sc1 = asc_gather(sc, asc_duplicate_scalar(1u, all));
    vector_float sc2 = asc_gather(sc, asc_duplicate_scalar(2u, all));
    vector_uint32_t sh24 = asc_and(asc_add_scalar(lane_u, 24u, all), asc_duplicate_scalar(63u, all), all);
    vector_uint32_t sh4 = asc_and(asc_add_scalar(lane_u, 4u, all), asc_duplicate_scalar(63u, all), all);
    vector_uint32_t sh8_mod16 = asc_add_scalar(asc_and(lane_u, asc_duplicate_scalar(15u, all), all), 8u, all);
    vector_float base_z = asc_gather(base, sh8_mod16);
    vector_uint32_t r_xor1 = asc_xor(lane_u, asc_duplicate_scalar(1u, all), all);
    vector_uint32_t r_xor2 = asc_xor(lane_u, asc_duplicate_scalar(2u, all), all);
    vector_uint32_t c_xor4 = asc_xor(lane_u, asc_duplicate_scalar(4u, all), all);
    vector_uint32_t c_xor8 = asc_xor(lane_u, asc_duplicate_scalar(8u, all), all);

    // Sum 64 workers' ssq_activ[0..7] in 16 vector adds + 2 folds!
    vector_float sa_vec = asc_loadalign(ssq16_all);
    for (unsigned k = 1u; k < 16u; ++k) {
        sa_vec = asc_add(sa_vec, asc_loadalign(ssq16_all + k * 64u), all);
    }
    vector_uint32_t sh32 = asc_and(asc_add_scalar(lane_u, 32u, all), asc_duplicate_scalar(63u, all), all);
    sa_vec = asc_add(sa_vec, asc_gather(sa_vec, sh32), all);
    vector_uint32_t sh16 = asc_and(asc_add_scalar(lane_u, 16u, all), asc_duplicate_scalar(63u, all), all);
    sa_vec = asc_add(sa_vec, asc_gather(sa_vec, sh16), all); // lanes 0..7 = joint ssq_activ[0..7]!

    vector_float z4 = zero;
    for (unsigned k = 0u; k < n_tok; ++k) {
        const unsigned t = tb + k;
        vector_float u48 = asc_loadalign(cube_all + t * 48u);
        for (unsigned b = 1u; b < 32u; ++b) {
            u48 = asc_add(u48, asc_loadalign(cube_all + (b * T + t) * 48u), all);
        }
        vector_float u = asc_add(u48, asc_gather(u48, sh24), all);
        vector_float joint = asc_gather(sa_vec, asc_duplicate_scalar(t, all));
        vector_float inv = asc_div(one, asc_sqrt(asc_add(
            asc_mul(joint, asc_duplicate_scalar(1.0f / 20480.0f, all), all),
            asc_duplicate_scalar(rms_eps, all), all), all), all);

        vector_float x_next = asc_add(asc_mul(asc_mul(u, inv, all), sc0, all), base, all);
        vector_float nxt = asc_add(asc_div(one, asc_add(one, asc_exp(asc_neg(x_next, all), all), all), all), eps_v, all);
        asc_storealign(next_sep + k * 8u, nxt, m8);

        vector_float x_post = asc_add(asc_mul(asc_mul(asc_gather(u, sh4), inv, all), sc1, all), asc_gather(base, sh4), all);
        vector_float post = asc_mul(two, asc_div(one, asc_add(one, asc_exp(asc_neg(x_post, all), all), all), all), all);
        asc_storealign(post_sep + k * 8u, post, m8);

        vector_float zk = asc_add(asc_mul(asc_mul(asc_gather(u, sh8_mod16), inv, all), sc2, all), base_z, all);
        vector_int32_t grp = asc_shiftright_scalar(lane, 4, all);
        vector_bool in_grp = asc_eq(grp, asc_duplicate_scalar(static_cast<int32_t>(k), all), all);
        z4 = asc_select(zk, z4, in_grp);
    }

    vector_float rmax = asc_max(z4, asc_gather(z4, r_xor1), all);
    rmax = asc_max(rmax, asc_gather(rmax, r_xor2), all);
    z4 = asc_exp(asc_sub(z4, rmax, all), all);
    vector_float rsum = asc_add(z4, asc_gather(z4, r_xor1), all);
    rsum = asc_add(rsum, asc_gather(rsum, r_xor2), all);
    z4 = asc_add(asc_div(z4, rsum, all), eps_v, all);
    vector_float csum = asc_add(z4, asc_gather(z4, c_xor4), all);
    csum = asc_add(csum, asc_gather(csum, c_xor8), all);
    z4 = asc_div(z4, asc_add(csum, eps_v, all), all);

    for (unsigned rd = 1u; rd < rounds; ++rd) {
        vector_float rs = asc_add(z4, asc_gather(z4, r_xor1), all);
        rs = asc_add(rs, asc_gather(rs, r_xor2), all);
        z4 = asc_div(z4, asc_add(rs, eps_v, all), all);
        vector_float cs = asc_add(z4, asc_gather(z4, c_xor4), all);
        cs = asc_add(cs, asc_gather(cs, c_xor8), all);
        z4 = asc_div(z4, asc_add(cs, eps_v, all), all);
    }
    asc_storealign(comb_ub, z4, all);
}

__aicore__ inline void ag_hc_finalize_cube_all_vf(
        __ubuf__ float* next_sep, __ubuf__ float* post_sep, __ubuf__ float* comb_ub,
        __ubuf__ float* cube_all, __ubuf__ float* ssq16_all, __ubuf__ float* base_ub, __ubuf__ float* scale_ub,
        unsigned T, float eps, float rms_eps, unsigned rounds) {
    for (unsigned tb = 0u; tb < T; tb += 4u) {
        const unsigned n_tok = (T - tb < 4u) ? (T - tb) : 4u;
        ag_hc_finalize_cube_chunk_vf(
            next_sep + tb * 8u, post_sep + tb * 8u, comb_ub + tb * 16u,
            cube_all, ssq16_all, base_ub, scale_ub, tb, n_tok, T, eps, rms_eps, rounds);
        if (tb + 4u < T) asc_sync_pipe(PIPE_V);
    }
}

// 32-AIC Split-K Cube Dual-BF16 FN mHC Boundary (MERGE=0/1/2: overlapped FN preload + overlapped Y norm + 2-AIV Sinkhorn!)
template <unsigned MergeMode>
__aicore__ inline void ag_hc_boundary_cube_body(
        __gm__ uint8_t* h_u8, __gm__ float* pre_gm, __gm__ uint8_t* fn_dual_u8,
        __gm__ uint8_t* x_u8, __gm__ float* post_in_gm, __gm__ float* comb_in_gm,
        __gm__ uint8_t* res_u8, __gm__ float* tmp_gm,
        __gm__ float* base_gm, __gm__ float* scale_gm, __gm__ float* norm_gm,
        __gm__ uint8_t* y_u8, __gm__ float* next_gm, __gm__ float* post_gm, __gm__ float* comb_gm,
        __gm__ uint8_t* tap_u8,
        unsigned T, unsigned ffn_slots, unsigned x_is_fp32, unsigned has_tap,
        float eps, float rms_eps, unsigned rounds,
        __gm__ uint8_t* kv_u8 = nullptr, __gm__ float* qk_gm = nullptr) {
    static_assert(MergeMode == 0u || MergeMode == 1u || MergeMode == 2u, "cube body supports MERGE=0/1/2");
    __gm__ bfloat16_t* h_gm = reinterpret_cast<__gm__ bfloat16_t*>(h_u8);
    __gm__ bfloat16_t* fn_dual = reinterpret_cast<__gm__ bfloat16_t*>(fn_dual_u8);
    __gm__ bfloat16_t* res_gm = reinterpret_cast<__gm__ bfloat16_t*>(res_u8);
    __gm__ bfloat16_t* y_gm = reinterpret_cast<__gm__ bfloat16_t*>(y_u8);
    __gm__ bfloat16_t* tap_gm = reinterpret_cast<__gm__ bfloat16_t*>(tap_u8);
    __gm__ bfloat16_t* kv_gm = reinterpret_cast<__gm__ bfloat16_t*>(kv_u8);

    // tmp_gm layout: 0..12287 part_cube [32, T, 48], 12288..13311 tmp_ssq16 [64, 16], 13312..19455 tmp_eng [64, 96]
    __gm__ float* part_cube = tmp_gm;
    __gm__ float* tmp_ssq16 = tmp_gm + 12288u;
    __gm__ float* tmp_eng = tmp_gm + 13312u;

    const unsigned pid = hc_block_idx() * 2u + hc_sub_block_id();
    const unsigned col = pid * AG_HC_COLS;
    constexpr auto lmode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto smode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

    if constexpr (MergeMode == 2u) {
        if ASC_IS_AIC {
            const unsigned bid = hc_block_idx();
            __cbuf__ bfloat16_t* w_l1 = reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0)) + 16u * 640u;
            constexpr uint64_t w_cfg = (static_cast<uint64_t>(48u) << 32) | 0x10001ULL;
            asc_set_gm2l1_nz_para(w_cfg);
            asc_copy_gm2l1_nd2nz(w_l1, fn_dual + bid * 640u, 20480u * sizeof(bfloat16_t),
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 48u, 640u, 0, false);
        }
        if ASC_IS_AIV {
            __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
            __ubuf__ float* activ_ub = reinterpret_cast<__ubuf__ float*>(ub + 16384);            // 16384 B (STAYS IN UB!)
            __ubuf__ bfloat16_t* h_bf16_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 32768);// 8192 B
            __ubuf__ bfloat16_t* kv_bf16_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 40960);// 10240 B (STAYS IN UB!)
            __ubuf__ float* post_ub = reinterpret_cast<__ubuf__ float*>(ub + 51712);             // 256 B
            __ubuf__ float* comb_ub = reinterpret_cast<__ubuf__ float*>(ub + 51968);             // 512 B
            __ubuf__ float* eng_out = reinterpret_cast<__ubuf__ float*>(ub + 52480);             // 384 B
            __ubuf__ uint8_t* x_buf_all = ub + 53248;                                            // 28672 B
            __ubuf__ float* qk_f32 = reinterpret_cast<__ubuf__ float*>(ub + 81920);              // 2048 B

            const unsigned p_words = (T * 4u + 7u) & ~7u;
            const unsigned c_words = (T * 16u + 7u) & ~7u;
            asc_copy_gm2ub_align(qk_f32, qk_gm + col, 4u, AG_HC_COLS * sizeof(float), 0, 0, false, lmode,
                                 AG_HC_D * sizeof(float), AG_HC_STRIDE * sizeof(float));
            asc_copy_gm2ub_align(post_ub, post_in_gm, p_words * sizeof(float));
            asc_copy_gm2ub_align(comb_ub, comb_in_gm, c_words * sizeof(float));
            // Single-burst strided DMAs for ALL T tokens' H, KV[0..4], and X (ZERO per-token loop, ZERO PIPE_S stall!)
            asc_copy_gm2ub_align(h_bf16_all, h_gm + col, 4u * T, AG_HC_COLS * sizeof(bfloat16_t),
                                 0, 0, false, lmode, AG_HC_D * sizeof(bfloat16_t), AG_HC_STRIDE * sizeof(bfloat16_t));
            asc_copy_gm2ub_align(kv_bf16_all, kv_gm + col, 5u * T, AG_HC_COLS * sizeof(bfloat16_t),
                                 0, 0, false, lmode, AG_HC_D * sizeof(bfloat16_t), AG_HC_STRIDE * sizeof(bfloat16_t));
            if (ffn_slots == 7u) {
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(x_buf_all),
                                     reinterpret_cast<__gm__ float*>(x_u8) + col,
                                     7u * T, AG_HC_COLS * sizeof(float), 0, 0, false, lmode,
                                     AG_HC_D * sizeof(float), AG_HC_STRIDE * sizeof(float));
            } else if (x_is_fp32) {
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(x_buf_all),
                                     reinterpret_cast<__gm__ float*>(x_u8) + col,
                                     T, AG_HC_COLS * sizeof(float), 0, 0, false, lmode,
                                     AG_HC_D * sizeof(float), 7u * AG_HC_STRIDE * sizeof(float));
            } else {
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bfloat16_t*>(x_buf_all),
                                     reinterpret_cast<__gm__ bfloat16_t*>(x_u8) + col,
                                     T, AG_HC_COLS * sizeof(bfloat16_t), 0, 0, false, lmode,
                                     AG_HC_D * sizeof(bfloat16_t), 7u * AG_HC_STRIDE * sizeof(float));
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            ag_hc_engram_pre_all_vf(activ_ub, eng_out, h_bf16_all, x_buf_all, kv_bf16_all, qk_f32,
                                    post_ub, comb_ub, T, ffn_slots, x_is_fp32);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(tmp_eng + pid * 96u, eng_out, 96u * sizeof(float));
        }
        ag_hc_rendezvous();
    }

    if ASC_IS_AIC {
        if constexpr (MergeMode == 0u) {
            ag_hc_cube_fn_splitk<false>(h_gm, fn_dual, part_cube, T);
        } else if constexpr (MergeMode == 1u) {
            const unsigned bid = hc_block_idx();
            __cbuf__ bfloat16_t* w_l1 = reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0)) + 16u * 640u;
            constexpr uint64_t w_cfg = (static_cast<uint64_t>(48u) << 32) | 0x10001ULL;
            asc_set_gm2l1_nz_para(w_cfg);
            asc_copy_gm2l1_nd2nz(w_l1, fn_dual + bid * 640u, 20480u * sizeof(bfloat16_t),
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 48u, 640u, 0, false);
        }
    }
    if ASC_IS_AIV {
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ float* raw_ub = reinterpret_cast<__ubuf__ float*>(ub);                         // 4096 B (STAYS IN UB!)
        __ubuf__ bfloat16_t* h_bf16_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 4096);    // 8192 B
        __ubuf__ bfloat16_t* res_bf16_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 12288); // 8192 B
        __ubuf__ bfloat16_t* tap_bf16_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 20480); // 2048 B
        __ubuf__ uint8_t* x_buf_all = ub + 22528;                                               // 28672 B
        __ubuf__ float* ssq16_out = reinterpret_cast<__ubuf__ float*>(ub + 51200);              // 256 B (16 f32)
        __ubuf__ float* pre_ub = reinterpret_cast<__ubuf__ float*>(ub + 51456);                 // 256 B
        __ubuf__ float* post_ub = reinterpret_cast<__ubuf__ float*>(ub + 51712);                // 256 B
        __ubuf__ float* comb_ub = reinterpret_cast<__ubuf__ float*>(ub + 51968);                // 512 B

        const unsigned p_words = (T * 4u + 7u) & ~7u;
        asc_copy_gm2ub_align(pre_ub, pre_gm, p_words * sizeof(float));
        if constexpr (MergeMode == 1u) {
            const unsigned c_words = (T * 16u + 7u) & ~7u;
            asc_copy_gm2ub_align(post_ub, post_in_gm, p_words * sizeof(float));
            asc_copy_gm2ub_align(comb_ub, comb_in_gm, c_words * sizeof(float));
        }
        if constexpr (MergeMode == 2u) {
            // activ_ub (ub+16384) and kv_bf16_all (ub+40960) are ALREADY HOT IN UB from Phase 0! Zero KV[4] GM reload!
            __ubuf__ float* activ_ub = reinterpret_cast<__ubuf__ float*>(ub + 16384);
            __ubuf__ bfloat16_t* kv_bf16_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 40960);
            __ubuf__ bfloat16_t* res_m2 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 53248);
            __ubuf__ float* gates_ub = reinterpret_cast<__ubuf__ float*>(ub + 61440);
            __ubuf__ float* eng_all = reinterpret_cast<__ubuf__ float*>(ub + 65536);
            asc_copy_gm2ub_align(eng_all, tmp_eng, 64u * 96u * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            ag_hc_engram_gates_vf(gates_ub, eng_all, rms_eps);
            asc_sync_pipe(PIPE_V);
            ag_hc_merge2_cube_all_vf(raw_ub, res_m2, ssq16_out, activ_ub, kv_bf16_all, gates_ub, pre_ub, T);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(tmp_ssq16 + pid * 16u, ssq16_out, 16u * sizeof(float));
            // Single strided DMA for ALL 4*T RES slices!
            asc_copy_ub2gm_align(res_gm + col, res_m2, 4u * T, AG_HC_COLS * sizeof(bfloat16_t), smode,
                                 AG_HC_D * sizeof(bfloat16_t), AG_HC_STRIDE * sizeof(bfloat16_t));
        } else {
            // Single strided DMA for ALL 4*T H slices (24 DMAs -> 1 DMA)!
            asc_copy_gm2ub_align(h_bf16_all, h_gm + col, 4u * T, AG_HC_COLS * sizeof(bfloat16_t),
                                 0, 0, false, lmode, AG_HC_D * sizeof(bfloat16_t), AG_HC_STRIDE * sizeof(bfloat16_t));
            if constexpr (MergeMode == 1u) {
                // Single strided DMA for ALL X slices (6 or 42 DMAs -> 1 DMA)!
                if (ffn_slots == 7u) {
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(x_buf_all),
                                         reinterpret_cast<__gm__ float*>(x_u8) + col,
                                         7u * T, AG_HC_COLS * sizeof(float), 0, 0, false, lmode,
                                         AG_HC_D * sizeof(float), AG_HC_STRIDE * sizeof(float));
                } else if (x_is_fp32) {
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(x_buf_all),
                                         reinterpret_cast<__gm__ float*>(x_u8) + col,
                                         T, AG_HC_COLS * sizeof(float), 0, 0, false, lmode,
                                         AG_HC_D * sizeof(float), 7u * AG_HC_STRIDE * sizeof(float));
                } else {
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bfloat16_t*>(x_buf_all),
                                         reinterpret_cast<__gm__ bfloat16_t*>(x_u8) + col,
                                         T, AG_HC_COLS * sizeof(bfloat16_t), 0, 0, false, lmode,
                                         AG_HC_D * sizeof(bfloat16_t), 7u * AG_HC_STRIDE * sizeof(float));
                }
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if constexpr (MergeMode == 0u) {
                ag_hc_merge0_cube_all_vf(raw_ub, ssq16_out, h_bf16_all, pre_ub, T);
            } else {
                ag_hc_merge1_cube_all_vf(raw_ub, res_bf16_all, tap_bf16_all, ssq16_out,
                                         h_bf16_all, x_buf_all, pre_ub, post_ub, comb_ub,
                                         T, ffn_slots, x_is_fp32, has_tap);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(tmp_ssq16 + pid * 16u, ssq16_out, 16u * sizeof(float));
            if constexpr (MergeMode == 1u) {
                // Single strided DMA for ALL 4*T RES slices + single strided DMA for TAP!
                asc_copy_ub2gm_align(res_gm + col, res_bf16_all, 4u * T, AG_HC_COLS * sizeof(bfloat16_t), smode,
                                     AG_HC_D * sizeof(bfloat16_t), AG_HC_STRIDE * sizeof(bfloat16_t));
                if (has_tap) {
                    asc_copy_ub2gm_align(tap_gm + col, tap_bf16_all, T, AG_HC_COLS * sizeof(bfloat16_t), smode,
                                         3u * AG_HC_D * sizeof(bfloat16_t), AG_HC_STRIDE * sizeof(bfloat16_t));
                }
            }
        }
    }
    ag_hc_rendezvous();

    // Stage 2: 64 AIVs compute Y RMSNorm from UB-resident raw_ub + 4 KiB tmp_ssq16 (OVERLAPPED with MERGE=1/2 AIC!)
    if constexpr (MergeMode == 1u || MergeMode == 2u) {
        if ASC_IS_AIC {
            ag_hc_cube_fn_splitk<true>(res_gm, fn_dual, part_cube, T);
        }
    }
    if ASC_IS_AIV {
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ float* raw_ub = reinterpret_cast<__ubuf__ float*>(ub);                    // STILL RESIDENT!
        __ubuf__ float* norm_ub = reinterpret_cast<__ubuf__ float*>(ub + 4096);            // 512 B
        __ubuf__ bfloat16_t* y_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 4608);   // 2048 B
        __ubuf__ float* ssq16_all = reinterpret_cast<__ubuf__ float*>(ub + 6656);          // 4096 B (64x16 f32!)

        asc_copy_gm2ub_align(norm_ub, norm_gm + col, AG_HC_COLS * sizeof(float));
        asc_copy_gm2ub_align(ssq16_all, tmp_ssq16, 64u * 16u * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        // Overlap base/scale/cube_all prefetch on pid 0..1 with Y-RMSNorm!
        const bool split2_pre = (T == 6u || T == 8u);
        if (pid == 0u || (split2_pre && pid == 1u)) {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(ub + 59904), base_gm, 24u * sizeof(float));
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(ub + 60160), scale_gm, 8u * sizeof(float));
            if constexpr (MergeMode == 0u) {
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(ub + 10752), part_cube, 32u * T * 48u * sizeof(float));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
        }
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ag_hc_y_norm_packed16_vf(y_bf16, raw_ub, ssq16_all, norm_ub, T, rms_eps);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(y_gm + col, y_bf16, T, AG_HC_COLS * sizeof(bfloat16_t), smode,
                             AG_HC_D * sizeof(bfloat16_t), AG_HC_STRIDE * sizeof(bfloat16_t));
    }
    if constexpr (MergeMode == 1u || MergeMode == 2u) {
        ag_hc_rendezvous();
    }

    // Stage 3: 2-AIV parallel 4-way SIMD Sinkhorn (pid==0: t=0..3, pid==1: t=4..T-1 when T is 6 or 8 -> 2x faster!)
    if ASC_IS_AIV {
        const bool split2 = (T == 6u || T == 8u);
        if (pid == 0u || (split2 && pid == 1u)) {
            __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
            __ubuf__ float* ssq16_all = reinterpret_cast<__ubuf__ float*>(ub + 6656);   // ALREADY IN UB!!
            __ubuf__ float* cube_all = reinterpret_cast<__ubuf__ float*>(ub + 10752);   // 49152 B (32*8*48 f32)
            __ubuf__ float* base_ub = reinterpret_cast<__ubuf__ float*>(ub + 59904);    // ALREADY IN UB!!
            __ubuf__ float* scale_ub = reinterpret_cast<__ubuf__ float*>(ub + 60160);   // ALREADY IN UB!!
            __ubuf__ float* next_sep = reinterpret_cast<__ubuf__ float*>(ub + 60416);   // 256 B
            __ubuf__ float* post_sep = reinterpret_cast<__ubuf__ float*>(ub + 60672);   // 256 B
            __ubuf__ float* next_ub = reinterpret_cast<__ubuf__ float*>(ub + 60928);    // 256 B
            __ubuf__ float* post_ub = reinterpret_cast<__ubuf__ float*>(ub + 61184);    // 256 B
            __ubuf__ float* comb_ub = reinterpret_cast<__ubuf__ float*>(ub + 61440);    // 512 B

            if constexpr (MergeMode == 1u || MergeMode == 2u) {
                asc_copy_gm2ub_align(cube_all, part_cube, 32u * T * 48u * sizeof(float));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);

            if (split2) {
                const unsigned tb = pid * 4u;
                const unsigned n_tok = (pid == 0u) ? 4u : (T - 4u);
                ag_hc_finalize_cube_chunk_vf(
                    next_sep, post_sep, comb_ub, cube_all, ssq16_all, base_ub, scale_ub,
                    tb, n_tok, T, eps, rms_eps, rounds);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
                for (unsigned k = 0u; k < n_tok; ++k) {
                    for (unsigned j = 0u; j < 4u; ++j) {
                        next_ub[k * 4u + j] = next_sep[k * 8u + j];
                        post_ub[k * 4u + j] = post_sep[k * 8u + j];
                    }
                }
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
                asc_copy_ub2gm_align(next_gm + tb * 4u, next_ub, n_tok * 4u * sizeof(float));
                asc_copy_ub2gm_align(post_gm + tb * 4u, post_ub, n_tok * 4u * sizeof(float));
                asc_copy_ub2gm_align(comb_gm + tb * 16u, comb_ub, n_tok * 16u * sizeof(float));
            } else {
                ag_hc_finalize_cube_all_vf(
                    next_sep, post_sep, comb_ub, cube_all, ssq16_all, base_ub, scale_ub, T, eps, rms_eps, rounds);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
                for (unsigned t = 0u; t < T; ++t) {
                    for (unsigned j = 0u; j < 4u; ++j) {
                        next_ub[t * 4u + j] = next_sep[t * 8u + j];
                        post_ub[t * 4u + j] = post_sep[t * 8u + j];
                    }
                }
                const unsigned p_words = (T * 4u + 7u) & ~7u;
                for (unsigned i = T * 4u; i < p_words; ++i) {
                    next_ub[i] = 0.0f;
                    post_ub[i] = 0.0f;
                }
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
                const unsigned c_words = (T * 16u + 7u) & ~7u;
                asc_copy_ub2gm_align(next_gm, next_ub, p_words * sizeof(float));
                asc_copy_ub2gm_align(post_gm, post_ub, p_words * sizeof(float));
                asc_copy_ub2gm_align(comb_gm, comb_ub, c_words * sizeof(float));
            }
        }
    }
    asc_sync_pipe(PIPE_ALL);
}

// ============================================================================
// Multi-Batch (9 <= T <= 64) MERGE=0 32-AIC Split-K Dual-BF16 Cube Stage-0 mHC
// - 1 rendezvous total; raw_all [T, 128] BF16 stays 100% UB-resident (0 GM raw!).
// - tmp_gm needs 106,496 floats: [0..98304) part_cube[32,T,48], [98304..102400) ss_res[64,64], [102400..106496) ss_raw[64,64].
// ============================================================================
__simd_callee__ inline vector_float ag_hc_mb_load_bf16(__ubuf__ bfloat16_t* src, vector_bool m) {
    return dsv41::load_bf16(src, m);
}

__simd_callee__ inline vector_float ag_hc_mb_save_bf16(__ubuf__ bfloat16_t* dst, vector_float v, vector_bool m) {
    return dsv41::save_bf16(dst, v, m);
}

__simd_vf__ inline void ag_hc_merge0_mb_80_chunk_vf(
        __ubuf__ bfloat16_t* raw_all, __ubuf__ float* ss_res_ub, __ubuf__ float* ss_raw_ub,
        __ubuf__ bfloat16_t* h_chunk, __ubuf__ float* pre_all, unsigned r0, unsigned r_cnt) {
    constexpr unsigned S = 128u;
    vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b32(PAT_VL16);
    vector_float zero = asc_duplicate_scalar(0.0f, m64);

    for (unsigned k = 0u; k < r_cnt; ++k) {
        const unsigned r = r0 + k;
        __ubuf__ bfloat16_t* h = h_chunk + k * 4u * S;
        __ubuf__ bfloat16_t* raw = raw_all + r * S;
        __ubuf__ float* pre = pre_all + r * 4u;

        vector_float h0 = ag_hc_mb_load_bf16(h + 0u * S, m64), g0 = asc_select(ag_hc_mb_load_bf16(h + 0u * S + 64u, m64), zero, m16);
        vector_float h1 = ag_hc_mb_load_bf16(h + 1u * S, m64), g1 = asc_select(ag_hc_mb_load_bf16(h + 1u * S + 64u, m64), zero, m16);
        vector_float h2 = ag_hc_mb_load_bf16(h + 2u * S, m64), g2 = asc_select(ag_hc_mb_load_bf16(h + 2u * S + 64u, m64), zero, m16);
        vector_float h3 = ag_hc_mb_load_bf16(h + 3u * S, m64), g3 = asc_select(ag_hc_mb_load_bf16(h + 3u * S + 64u, m64), zero, m16);

        vector_float p0 = asc_loadalign_brc_elem(pre + 0u);
        vector_float p1 = asc_loadalign_brc_elem(pre + 1u);
        vector_float p2 = asc_loadalign_brc_elem(pre + 2u);
        vector_float p3 = asc_loadalign_brc_elem(pre + 3u);

        vector_float r0_v = asc_add(asc_add(asc_mul(h0, p0, m64), asc_mul(h1, p1, m64), m64),
                                    asc_add(asc_mul(h2, p2, m64), asc_mul(h3, p3, m64), m64), m64);
        vector_float r1_v = asc_add(asc_add(asc_mul(g0, p0, m64), asc_mul(g1, p1, m64), m64),
                                    asc_add(asc_mul(g2, p2, m64), asc_mul(g3, p3, m64), m64), m64);
        vector_float rq0 = ag_hc_mb_save_bf16(raw, r0_v, m64);
        vector_float rq1 = asc_select(ag_hc_mb_save_bf16(raw + 64u, r1_v, m64), zero, m16);

        vector_float ss_a = asc_add(
            asc_add(asc_add(asc_mul(h0, h0, m64), asc_mul(g0, g0, m64), m64),
                    asc_add(asc_mul(h1, h1, m64), asc_mul(g1, g1, m64), m64), m64),
            asc_add(asc_add(asc_mul(h2, h2, m64), asc_mul(g2, g2, m64), m64),
                    asc_add(asc_mul(h3, h3, m64), asc_mul(g3, g3, m64), m64), m64), m64);
        vector_float ss_r = asc_add(asc_mul(rq0, rq0, m64), asc_mul(rq1, rq1, m64), m64);
        asc_storealign_1st(ss_res_ub + r, asc_reduce_sum(ss_a, m64));
        asc_storealign_1st(ss_raw_ub + r, asc_reduce_sum(ss_r, m64));
    }
}

__simd_vf__ inline void ag_hc_y_norm_mb_80_vf(
        __ubuf__ bfloat16_t* y_all, __ubuf__ bfloat16_t* raw_all,
        __ubuf__ float* ss_raw_64x64, __ubuf__ float* norm_ub, unsigned T, float rms_eps) {
    constexpr unsigned S = 128u;
    vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    vector_float sum = asc_loadalign(ss_raw_64x64);
    for (uint16_t p = 1u; p < 64u; ++p) {
        sum = asc_add(sum, asc_loadalign(ss_raw_64x64 + p * 64u), m64);
    }
    vector_float mean = asc_mul(sum, asc_duplicate_scalar(1.0f / 5120.0f, m64), m64);
    vector_float inv_all = asc_div(asc_duplicate_scalar(1.0f, m64),
                                   asc_sqrt(asc_add_scalar(mean, rms_eps, m64), m64), m64);
    vector_float w0 = asc_loadalign(norm_ub);
    vector_float w1 = asc_loadalign(norm_ub + 64u);
    for (unsigned t = 0u; t < T; ++t) {
        vector_float inv = asc_gather(inv_all, asc_duplicate_scalar(t, m64));
        vector_float r0 = ag_hc_mb_load_bf16(raw_all + t * S, m64);
        vector_float r1 = ag_hc_mb_load_bf16(raw_all + t * S + 64u, m64);
        ag_hc_mb_save_bf16(y_all + t * S, asc_mul(asc_mul(r0, inv, m64), w0, m64), m64);
        ag_hc_mb_save_bf16(y_all + t * S + 64u, asc_mul(asc_mul(r1, inv, m64), w1, m64), m64);
    }
}

__aicore__ inline void ag_hc_cube_fn_splitk_mb(
        __gm__ bfloat16_t* h_gm, __gm__ bfloat16_t* fn_dual, __gm__ float* part_cube, unsigned T) {
    constexpr unsigned M = 16u, N = 48u, K = 20480u, KSlice = 640u, BK = 128u, Steps = 5u;
    const unsigned bid = hc_block_idx();
    const unsigned k_off = bid * KSlice;
    __cbuf__ bfloat16_t* x_l1[2] = {
        reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0)),
        reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(24576)),
    };
    __cbuf__ bfloat16_t* w_l1 = reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(65536));
    __ca__ bfloat16_t* lhs0 = reinterpret_cast<__ca__ bfloat16_t*>(asc_get_phy_buf_addr(0));
    __ca__ bfloat16_t* lhs1 = lhs0 + M * BK;
    __cb__ bfloat16_t* rhs0 = reinterpret_cast<__cb__ bfloat16_t*>(asc_get_phy_buf_addr(0));
    __cb__ bfloat16_t* rhs1 = rhs0 + N * BK;
    __cc__ float* c_base = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0));
    constexpr uint64_t x_cfg = (static_cast<uint64_t>(M) << 32) | 0x10001ULL;
    constexpr uint64_t w_cfg = (static_cast<uint64_t>(N) << 32) | 0x10001ULL;

    asc_set_gm2l1_nz_para(w_cfg);
    asc_copy_gm2l1_nd2nz(w_l1, fn_dual + k_off, K * sizeof(bfloat16_t),
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, N, KSlice, 0, false);

    const unsigned m_tiles = (T + 15u) >> 4;
    auto load_x_mt = [&](unsigned mt) __aicore__ {
        const unsigned r0 = mt * 16u;
        const unsigned r_mt = ((T - r0) < 16u) ? (T - r0) : 16u;
        const unsigned xb = mt & 1u;
        const event_t ev = xb ? EVENT_ID3 : EVENT_ID2;
        asc_set_gm2l1_nz_para(x_cfg);
        asc_copy_gm2l1_nd2nz(x_l1[xb], h_gm + static_cast<uint64_t>(r0) * K + k_off,
                             K * sizeof(bfloat16_t), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                             r_mt, KSlice, 0, false);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev);
    };

    load_x_mt(0u);
    if (m_tiles > 1u) load_x_mt(1u);

    unsigned gt = 0u;
    for (unsigned mt = 0u; mt < m_tiles; ++mt) {
        const unsigned r0 = mt * 16u;
        const unsigned r_mt = ((T - r0) < 16u) ? (T - r0) : 16u;
        const unsigned xb = mt & 1u;
        const event_t ev_x = xb ? EVENT_ID3 : EVENT_ID2;
        const event_t ev_fix = xb ? EVENT_ID5 : EVENT_ID4;
        const event_t ev_m2f = xb ? EVENT_ID7 : EVENT_ID6;
        __cc__ float* acc = c_base + xb * 2048u;

        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev_x);
        if (r_mt < M) {
            asc_fill_value_config padding{};
            padding.repeat = KSlice / 16u;
            padding.blk_num = M - r_mt;
            padding.dst_gap = r_mt;
            asc_fill_l1(x_l1[xb] + r_mt * 16u, 0u, padding);
            asc_sync_pipe(PIPE_MTE1);
        }
        for (unsigned i = 0u; i < Steps; ++i, ++gt) {
            const unsigned sl = gt & 1u;
            const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
            __ca__ bfloat16_t* lhs = sl ? lhs1 : lhs0;
            __cb__ bfloat16_t* rhs = sl ? rhs1 : rhs0;
            if (gt >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
            asc_copy_l12l0a(lhs, x_l1[xb] + i * M * BK, 0, 0, M / 16u, BK / 16u, M / 16u, M / 16u);
            asc_copy_l12l0b(rhs, w_l1 + i * N * BK, 0, 0, N / 16u, BK / 16u, N / 16u, N / 16u);
            asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
            asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
            if (i == 0u && mt >= 2u) asc_sync_wait(PIPE_FIX, PIPE_M, ev_fix);
            if (i != 0u) asc_sync_pipe(PIPE_M);
            asc_mmad(acc, lhs, rhs, M, BK, N, asc_unit_flag_mode::DISABLE, false, false, i == 0u);
            if (gt + 2u < m_tiles * Steps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
        }
        if (mt + 2u < m_tiles) {
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev_x);
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev_x);
            load_x_mt(mt + 2u);
        }
        asc_sync_notify(PIPE_M, PIPE_FIX, ev_m2f);
        asc_sync_wait(PIPE_M, PIPE_FIX, ev_m2f);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm(part_cube + (bid * T + r0) * N, acc, N, r_mt, N, M,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                        asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
        if (mt + 2u < m_tiles) asc_sync_notify(PIPE_FIX, PIPE_M, ev_fix);
    }
    asc_sync_pipe(PIPE_FIX);
}

__aicore__ inline void ag_hc_boundary_cube_m0_mb_body(
        __gm__ uint8_t* h_u8, __gm__ float* pre_gm, __gm__ uint8_t* fn_dual_u8,
        __gm__ float* tmp_gm, __gm__ float* base_gm, __gm__ float* scale_gm, __gm__ float* norm_gm,
        __gm__ uint8_t* y_u8, __gm__ float* next_gm, __gm__ float* post_gm, __gm__ float* comb_gm,
        unsigned T, float eps, float rms_eps, unsigned rounds) {
    constexpr unsigned COLS = 80u, STRIDE = 128u, CHUNK = 16u;
    constexpr auto lmode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto smode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

    __gm__ bfloat16_t* h_gm = reinterpret_cast<__gm__ bfloat16_t*>(h_u8);
    __gm__ bfloat16_t* fn_dual = reinterpret_cast<__gm__ bfloat16_t*>(fn_dual_u8);
    __gm__ bfloat16_t* y_gm = reinterpret_cast<__gm__ bfloat16_t*>(y_u8);
    __gm__ float* part_cube = tmp_gm;              // [32, T, 48] <= 98,304 f32
    __gm__ float* tmp_ss_res = tmp_gm + 98304u;    // [64, 64] = 4,096 f32
    __gm__ float* tmp_ss_raw = tmp_gm + 102400u;   // [64, 64] = 4,096 f32

    const unsigned pid = hc_block_idx() * 2u + hc_sub_block_id();
    const unsigned col = pid * COLS;

    // Stage 1: 32-AIC Split-K Cube fn_dual || 64-AIV 80-col collapse (raw_all stays in UB[0..16 KiB)!)
    if ASC_IS_AIC {
        ag_hc_cube_fn_splitk_mb(h_gm, fn_dual, part_cube, T);
    }
    if ASC_IS_AIV {
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ bfloat16_t* raw_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub);       // 16,384 B (STAYS IN UB!)
        __ubuf__ float* pre_all = reinterpret_cast<__ubuf__ float*>(ub + 16384u);        // 1,024 B
        __ubuf__ float* ss_res = reinterpret_cast<__ubuf__ float*>(ub + 17408u);         // 256 B
        __ubuf__ float* ss_raw = reinterpret_cast<__ubuf__ float*>(ub + 17664u);         // 256 B
        __ubuf__ uint8_t* h_base = ub + 20480u;                                          // 2 * 16,384 = 32,768 B

        const unsigned p_bytes = ((T * 4u + 7u) & ~7u) * sizeof(float);
        asc_copy_gm2ub_align(pre_all, pre_gm, p_bytes);
        const unsigned num_chunks = (T + CHUNK - 1u) / CHUNK;

        auto issue_h = [&](unsigned ci) __aicore__ {
            const unsigned r0 = ci * CHUNK;
            const unsigned r_cnt = ((T - r0) < CHUNK) ? (T - r0) : CHUNK;
            const unsigned sl = ci & 1u;
            const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
            __ubuf__ bfloat16_t* h_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(h_base + sl * 16384u);
            asc_copy_gm2ub_align(h_ub, h_gm + r0 * 4u * AG_HC_D + col, 4u * r_cnt, COLS * sizeof(bfloat16_t),
                                 0, 0, false, lmode, AG_HC_D * sizeof(bfloat16_t), STRIDE * sizeof(bfloat16_t));
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
        };

        issue_h(0u);
        for (unsigned ci = 0u; ci < num_chunks; ++ci) {
            if (ci + 1u < num_chunks) {
                const unsigned nxt = ci + 1u;
                const event_t nev = (nxt & 1u) ? EVENT_ID1 : EVENT_ID0;
                if (nxt >= 2u) asc_sync_wait(PIPE_V, PIPE_MTE2, nev);
                issue_h(nxt);
            }
            const unsigned r0 = ci * CHUNK;
            const unsigned r_cnt = ((T - r0) < CHUNK) ? (T - r0) : CHUNK;
            const unsigned sl = ci & 1u;
            const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
            __ubuf__ bfloat16_t* h_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(h_base + sl * 16384u);
            asc_sync_wait(PIPE_MTE2, PIPE_V, ev);
            ag_hc_merge0_mb_80_chunk_vf(raw_all, ss_res, ss_raw, h_ub, pre_all, r0, r_cnt);
            if (ci + 2u < num_chunks) asc_sync_notify(PIPE_V, PIPE_MTE2, ev);
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_copy_ub2gm_align(tmp_ss_res + pid * 64u, ss_res, 64u * sizeof(float));
        asc_copy_ub2gm_align(tmp_ss_raw + pid * 64u, ss_raw, 64u * sizeof(float));
    }
    ag_hc_rendezvous();
    asc_sync_pipe(PIPE_ALL);

    // Stage 2: 64-AIV Y RMSNorm (from UB-resident raw_all!) + overlapped per-token Sinkhorn on pid < T
    if ASC_IS_AIV {
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ bfloat16_t* raw_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub);         // STILL HOT IN UB!
        __ubuf__ bfloat16_t* y_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 16384u);  // 16,384 B
        __ubuf__ float* ss_raw_all = reinterpret_cast<__ubuf__ float*>(ub + 32768u);       // 16,384 B
        __ubuf__ float* norm_ub = reinterpret_cast<__ubuf__ float*>(ub + 49152u);          // 512 B
        __ubuf__ float* cube_ub = reinterpret_cast<__ubuf__ float*>(ub + 53248u);          // 8,192 B
        __ubuf__ float* ss_res_all = reinterpret_cast<__ubuf__ float*>(ub + 61440u);       // 16,384 B
        __ubuf__ float* base_ub = reinterpret_cast<__ubuf__ float*>(ub + 77824u);          // 256 B
        __ubuf__ float* scale_ub = reinterpret_cast<__ubuf__ float*>(ub + 78080u);         // 256 B
        __ubuf__ float* sink_out = reinterpret_cast<__ubuf__ float*>(ub + 78336u);         // 768 B

        asc_copy_gm2ub_align(norm_ub, norm_gm + col, COLS * sizeof(float));
        asc_copy_gm2ub_align(ss_raw_all, tmp_ss_raw, 64u * 64u * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (pid < T) {
            asc_copy_gm2ub_align(cube_ub, part_cube + pid * 48u, 32u, 48u * sizeof(float), 0, 0, false, lmode,
                                 T * 48u * sizeof(float), 64u * sizeof(float));
            asc_copy_gm2ub_align(ss_res_all, tmp_ss_res, 64u * 64u * sizeof(float));
            asc_copy_gm2ub_align(base_ub, base_gm, 96u);
            asc_copy_gm2ub_align(scale_ub, scale_gm, 12u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ag_hc_y_norm_mb_80_vf(y_all, raw_all, ss_raw_all, norm_ub, T, rms_eps);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(y_gm + col, y_all, T, COLS * sizeof(bfloat16_t), smode,
                             AG_HC_D * sizeof(bfloat16_t), STRIDE * sizeof(bfloat16_t));

        if (pid < T) {
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            dsv41::hc_sink_cube_parts_vf<64u>(cube_ub, ss_res_all, base_ub, scale_ub, sink_out, pid, eps, rms_eps, rounds);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_copy_ub2gm_align(next_gm + pid * 4u, sink_out, 16u);
            asc_copy_ub2gm_align(post_gm + pid * 4u, sink_out + 64u, 16u);
            asc_copy_ub2gm_align(comb_gm + pid * 16u, sink_out + 128u, 64u);
        }
    }
    asc_sync_pipe(PIPE_ALL);
}

// ============================================================================
// Multi-Batch (9 <= T <= 64) MERGE=0 + Engram Gate + Stage-0 mHC (L1 & L14)
// Reuses existing 106,496-float tmp_gm:
//   - Stage 0/1: [0..49152) tmp_eng_{d,q2,k2}[4, 64, 64]; [98304..106496) ss_res/ss_raw
//   - Stage 2/3: [0..98304) part_cube[32, T, 48] (after tmp_eng consumed!)
// ============================================================================
__simd_vf__ inline void ag_hc_engram_pre_mb_chunk_vf(
        __ubuf__ float* eng_out, __ubuf__ bfloat16_t* h_chunk,
        __ubuf__ bfloat16_t* kv_chunk, __ubuf__ float* qk_f32, unsigned r_cnt) {
    constexpr unsigned S = 128u;
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m16 = asc_lt(lane, asc_duplicate_scalar(int32_t(16), all), all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);

    vector_float w0_0 = asc_loadalign(qk_f32 + 0u * S);
    vector_float w0_1 = asc_select(asc_loadalign(qk_f32 + 0u * S + 64u), zero, m16);
    vector_float w1_0 = asc_loadalign(qk_f32 + 1u * S);
    vector_float w1_1 = asc_select(asc_loadalign(qk_f32 + 1u * S + 64u), zero, m16);
    vector_float w2_0 = asc_loadalign(qk_f32 + 2u * S);
    vector_float w2_1 = asc_select(asc_loadalign(qk_f32 + 2u * S + 64u), zero, m16);
    vector_float w3_0 = asc_loadalign(qk_f32 + 3u * S);
    vector_float w3_1 = asc_select(asc_loadalign(qk_f32 + 3u * S + 64u), zero, m16);

    vector_float d_pack = zero, q2_pack = zero, k2_pack = zero;
    for (unsigned k = 0u; k < r_cnt; ++k) {
        __ubuf__ bfloat16_t* h_t = h_chunk + k * 4u * S;
        __ubuf__ bfloat16_t* kv_t = kv_chunk + k * 5u * S;
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            vector_float q0 = ag_hc_mb_load_bf16(h_t + j * S, all);
            vector_float q1 = asc_select(ag_hc_mb_load_bf16(h_t + j * S + 64u, all), zero, m16);
            vector_float k0 = ag_hc_mb_load_bf16(kv_t + j * S, all);
            vector_float k1 = asc_select(ag_hc_mb_load_bf16(kv_t + j * S + 64u, all), zero, m16);
            vector_float w0 = (j == 0u) ? w0_0 : ((j == 1u) ? w1_0 : ((j == 2u) ? w2_0 : w3_0));
            vector_float w1 = (j == 0u) ? w0_1 : ((j == 1u) ? w1_1 : ((j == 2u) ? w2_1 : w3_1));

            vector_float dv = asc_add(asc_mul(asc_mul(q0, w0, all), k0, all),
                                      asc_mul(asc_mul(q1, w1, all), k1, all), all);
            vector_float qv = asc_add(asc_mul(q0, q0, all), asc_mul(q1, q1, all), all);
            vector_float kv = asc_add(asc_mul(k0, k0, all), asc_mul(k1, k1, all), all);

            vector_bool hit = asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(k * 4u + j), all), all);
            d_pack = asc_select(asc_duplicate(asc_reduce_sum(dv, all), all), d_pack, hit);
            q2_pack = asc_select(asc_duplicate(asc_reduce_sum(qv, all), all), q2_pack, hit);
            k2_pack = asc_select(asc_duplicate(asc_reduce_sum(kv, all), all), k2_pack, hit);
        }
    }
    asc_storealign(eng_out + 0u,   d_pack, all);
    asc_storealign(eng_out + 64u,  q2_pack, all);
    asc_storealign(eng_out + 128u, k2_pack, all);
}

__simd_vf__ inline void ag_hc_engram_gates_mb64_vf(
        __ubuf__ float* gates_64, __ubuf__ float* d_64x64,
        __ubuf__ float* q2_64x64, __ubuf__ float* k2_64x64, float rms_eps) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float dot = asc_loadalign(d_64x64);
    vector_float q2  = asc_loadalign(q2_64x64);
    vector_float k2  = asc_loadalign(k2_64x64);
    for (uint16_t p = 1u; p < 64u; ++p) {
        dot = asc_add(dot, asc_loadalign(d_64x64  + p * 64u), all);
        q2  = asc_add(q2,  asc_loadalign(q2_64x64 + p * 64u), all);
        k2  = asc_add(k2,  asc_loadalign(k2_64x64 + p * 64u), all);
    }
    vector_float inv_d = asc_duplicate_scalar(1.0f / 5120.0f, all);
    vector_float eps_v = asc_duplicate_scalar(rms_eps, all);
    vector_float one   = asc_duplicate_scalar(1.0f, all);
    vector_float zero  = asc_duplicate_scalar(0.0f, all);
    vector_float rq = asc_div(one, asc_sqrt(asc_add(asc_mul(q2, inv_d, all), eps_v, all), all), all);
    vector_float rk = asc_div(one, asc_sqrt(asc_add(asc_mul(k2, inv_d, all), eps_v, all), all), all);
    vector_float score = asc_mul(asc_mul(dot, asc_mul(rq, rk, all), all),
                                 asc_duplicate_scalar(AG_HC_INV_SQRT_D, all), all);
    vector_float mag = asc_sqrt(asc_max_scalar(asc_abs(score, all), 1.0e-6f, all), all);
    vector_float smag = asc_select(asc_neg(mag, all), mag, asc_lt(score, zero, all));
    vector_float gate = asc_div(one, asc_add(one, asc_exp(asc_neg(smag, all), all), all), all);
    asc_storealign(gates_64, gate, all);
}

__simd_vf__ inline void ag_hc_engram_apply_mb_80_chunk_vf(
        __ubuf__ bfloat16_t* res_chunk, __ubuf__ bfloat16_t* raw_all,
        __ubuf__ float* ss_res_ub, __ubuf__ float* ss_raw_ub,
        __ubuf__ bfloat16_t* h_chunk, __ubuf__ bfloat16_t* v_chunk,
        __ubuf__ float* gates_64, __ubuf__ float* pre_all,
        unsigned r0, unsigned r_cnt, bool zero_init) {
    constexpr unsigned S = 128u;
    vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b32(PAT_VL16);
    vector_float zero = asc_duplicate_scalar(0.0f, m64);
    if (zero_init) {
        asc_storealign(ss_res_ub, zero, m64);
        asc_storealign(ss_raw_ub, zero, m64);
    }
    vector_float g_vec = asc_loadalign(gates_64);
    for (unsigned k = 0u; k < r_cnt; ++k) {
        const unsigned r = r0 + k;
        __ubuf__ bfloat16_t* h = h_chunk + k * 4u * S;
        __ubuf__ bfloat16_t* dst = res_chunk + k * 4u * S;
        __ubuf__ bfloat16_t* raw = raw_all + r * S;
        __ubuf__ float* pre = pre_all + r * 4u;

        vector_float v0 = ag_hc_mb_load_bf16(v_chunk + k * S, m64);
        vector_float v1 = asc_select(ag_hc_mb_load_bf16(v_chunk + k * S + 64u, m64), zero, m16);
        vector_float r0_v = zero, r1_v = zero;
        vector_float ss_a = zero;
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            vector_float gj = asc_gather(g_vec, asc_duplicate_scalar(k * 4u + j, m64));
            vector_float pj = asc_loadalign_brc_elem(pre + j);
            vector_float q0 = ag_hc_mb_load_bf16(h + j * S, m64);
            vector_float q1 = asc_select(ag_hc_mb_load_bf16(h + j * S + 64u, m64), zero, m16);
            vector_float a0 = ag_hc_mb_save_bf16(dst + j * S, asc_add(q0, asc_mul(gj, v0, m64), m64), m64);
            vector_float a1 = asc_select(
                ag_hc_mb_save_bf16(dst + j * S + 64u, asc_add(q1, asc_mul(gj, v1, m64), m64), m64), zero, m16);
            r0_v = asc_add(r0_v, asc_mul(a0, pj, m64), m64);
            r1_v = asc_add(r1_v, asc_mul(a1, pj, m64), m64);
            ss_a = asc_add(ss_a, asc_add(asc_mul(a0, a0, m64), asc_mul(a1, a1, m64), m64), m64);
        }
        vector_float rq0 = ag_hc_mb_save_bf16(raw, r0_v, m64);
        vector_float rq1 = asc_select(ag_hc_mb_save_bf16(raw + 64u, r1_v, m64), zero, m16);
        vector_float ss_r = asc_add(asc_mul(rq0, rq0, m64), asc_mul(rq1, rq1, m64), m64);
        asc_storealign_1st(ss_res_ub + r, asc_reduce_sum(ss_a, m64));
        asc_storealign_1st(ss_raw_ub + r, asc_reduce_sum(ss_r, m64));
    }
}

__aicore__ inline void ag_hc_boundary_cube_m2_mb_body(
        __gm__ uint8_t* h_u8, __gm__ float* pre_gm, __gm__ uint8_t* fn_dual_u8,
        __gm__ uint8_t* res_u8, __gm__ float* tmp_gm,
        __gm__ float* base_gm, __gm__ float* scale_gm, __gm__ float* norm_gm,
        __gm__ uint8_t* y_u8, __gm__ float* next_gm, __gm__ float* post_gm, __gm__ float* comb_gm,
        __gm__ uint8_t* kv_u8, __gm__ float* qk_gm,
        unsigned T, float eps, float rms_eps, unsigned rounds) {
    constexpr unsigned COLS = 80u, STRIDE = 128u, CHUNK = 16u;
    constexpr auto lmode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto smode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

    __gm__ bfloat16_t* h_gm = reinterpret_cast<__gm__ bfloat16_t*>(h_u8);
    __gm__ bfloat16_t* fn_dual = reinterpret_cast<__gm__ bfloat16_t*>(fn_dual_u8);
    __gm__ bfloat16_t* res_gm = reinterpret_cast<__gm__ bfloat16_t*>(res_u8);
    __gm__ bfloat16_t* y_gm = reinterpret_cast<__gm__ bfloat16_t*>(y_u8);
    __gm__ bfloat16_t* kv_gm = reinterpret_cast<__gm__ bfloat16_t*>(kv_u8);

    __gm__ float* tmp_eng_d  = tmp_gm;               // [4, 64, 64] = 16,384 f32
    __gm__ float* tmp_eng_q2 = tmp_gm + 16384u;      // [4, 64, 64] = 16,384 f32
    __gm__ float* tmp_eng_k2 = tmp_gm + 32768u;      // [4, 64, 64] = 16,384 f32
    __gm__ float* part_cube  = tmp_gm;               // [32, T, 48] <= 98,304 f32 (Stage 2, after tmp_eng done!)
    __gm__ float* tmp_ss_res = tmp_gm + 98304u;      // [64, 64] = 4,096 f32
    __gm__ float* tmp_ss_raw = tmp_gm + 102400u;     // [64, 64] = 4,096 f32

    const unsigned pid = hc_block_idx() * 2u + hc_sub_block_id();
    const unsigned col = pid * COLS;
    const unsigned num_chunks = (T + CHUNK - 1u) / CHUNK;

    // Stage 0: 64 AIVs compute Engram (dot, q2, k2) partials across all chunks
    if ASC_IS_AIV {
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ float* qk_ub   = reinterpret_cast<__ubuf__ float*>(ub);            // 2,048 B
        __ubuf__ float* eng_out = reinterpret_cast<__ubuf__ float*>(ub + 2048u);  // 2 * 768 B (1024B slot)
        __ubuf__ uint8_t* h_base  = ub + 4096u;                                   // 2 * 16,384 B
        __ubuf__ uint8_t* kv_base = ub + 36864u;                                  // 2 * 20,480 B

        asc_copy_gm2ub_align(qk_ub, qk_gm + col, 4u, COLS * sizeof(float), 0, 0, false, lmode,
                             AG_HC_D * sizeof(float), STRIDE * sizeof(float));

        auto issue_s0 = [&](unsigned ci) __aicore__ {
            const unsigned r0 = ci * CHUNK;
            const unsigned r_cnt = ((T - r0) < CHUNK) ? (T - r0) : CHUNK;
            const unsigned sl = ci & 1u;
            const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
            __ubuf__ bfloat16_t* h_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(h_base + sl * 16384u);
            __ubuf__ bfloat16_t* kv_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(kv_base + sl * 20480u);
            asc_copy_gm2ub_align(h_ub, h_gm + r0 * 4u * AG_HC_D + col, 4u * r_cnt, COLS * sizeof(bfloat16_t),
                                 0, 0, false, lmode, AG_HC_D * sizeof(bfloat16_t), STRIDE * sizeof(bfloat16_t));
            asc_copy_gm2ub_align(kv_ub, kv_gm + r0 * 5u * AG_HC_D + col, 5u * r_cnt, COLS * sizeof(bfloat16_t),
                                 0, 0, false, lmode, AG_HC_D * sizeof(bfloat16_t), STRIDE * sizeof(bfloat16_t));
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
        };

        issue_s0(0u);
        for (unsigned ci = 0u; ci < num_chunks; ++ci) {
            if (ci + 1u < num_chunks) {
                const unsigned nxt = ci + 1u;
                const event_t nev = (nxt & 1u) ? EVENT_ID1 : EVENT_ID0;
                if (nxt >= 2u) asc_sync_wait(PIPE_V, PIPE_MTE2, nev);
                issue_s0(nxt);
            }
            const unsigned r0 = ci * CHUNK;
            const unsigned r_cnt = ((T - r0) < CHUNK) ? (T - r0) : CHUNK;
            const unsigned sl = ci & 1u;
            const event_t ev_in  = sl ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_out = sl ? EVENT_ID3 : EVENT_ID2;
            __ubuf__ bfloat16_t* h_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(h_base + sl * 16384u);
            __ubuf__ bfloat16_t* kv_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(kv_base + sl * 20480u);
            __ubuf__ float* eo = eng_out + sl * 256u;

            if (ci >= 2u) asc_sync_wait(PIPE_MTE3, PIPE_V, ev_out);
            asc_sync_wait(PIPE_MTE2, PIPE_V, ev_in);
            ag_hc_engram_pre_mb_chunk_vf(eo, h_ub, kv_ub, qk_ub, r_cnt);
            if (ci + 2u < num_chunks) asc_sync_notify(PIPE_V, PIPE_MTE2, ev_in);
            asc_sync_notify(PIPE_V, PIPE_MTE3, ev_out);
            asc_sync_wait(PIPE_V, PIPE_MTE3, ev_out);
            asc_copy_ub2gm_align(tmp_eng_d  + (ci * 64u + pid) * 64u, eo + 0u,   64u * sizeof(float));
            asc_copy_ub2gm_align(tmp_eng_q2 + (ci * 64u + pid) * 64u, eo + 64u,  64u * sizeof(float));
            asc_copy_ub2gm_align(tmp_eng_k2 + (ci * 64u + pid) * 64u, eo + 128u, 64u * sizeof(float));
            if (ci + 2u < num_chunks) asc_sync_notify(PIPE_MTE3, PIPE_V, ev_out);
        }
    }
    ag_hc_rendezvous();

    // Stage 1: 64 AIVs reduce gates -> apply Engram residual -> write res_gm & keep raw_all in UB[0..16 KiB)!
    if ASC_IS_AIV {
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ bfloat16_t* raw_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub);       // 16,384 B (STAYS HOT!)
        __ubuf__ float* pre_all   = reinterpret_cast<__ubuf__ float*>(ub + 16384u);      // 1,024 B
        __ubuf__ float* ss_res    = reinterpret_cast<__ubuf__ float*>(ub + 17408u);      // 256 B
        __ubuf__ float* ss_raw    = reinterpret_cast<__ubuf__ float*>(ub + 17664u);      // 256 B
        __ubuf__ float* gates_all = reinterpret_cast<__ubuf__ float*>(ub + 18432u);      // 1,024 B (4 * 64 f32)
        __ubuf__ float* d_all     = reinterpret_cast<__ubuf__ float*>(ub + 20480u);      // 16,384 B
        __ubuf__ float* q2_all    = reinterpret_cast<__ubuf__ float*>(ub + 36864u);      // 16,384 B
        __ubuf__ float* k2_all    = reinterpret_cast<__ubuf__ float*>(ub + 53248u);      // 16,384 B

        const unsigned p_bytes = ((T * 4u + 7u) & ~7u) * sizeof(float);
        asc_copy_gm2ub_align(pre_all, pre_gm, p_bytes);
        for (unsigned ci = 0u; ci < num_chunks; ++ci) {
            asc_copy_gm2ub_align(d_all,  tmp_eng_d  + ci * 4096u, 4096u * sizeof(float));
            asc_copy_gm2ub_align(q2_all, tmp_eng_q2 + ci * 4096u, 4096u * sizeof(float));
            asc_copy_gm2ub_align(k2_all, tmp_eng_k2 + ci * 4096u, 4096u * sizeof(float));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            ag_hc_engram_gates_mb64_vf(gates_all + ci * 64u, d_all, q2_all, k2_all, rms_eps);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        // Reuse ub+20480.. for double-buffered h, v, res chunks!
        __ubuf__ uint8_t* h_base   = ub + 20480u; // 2 * 16,384 B
        __ubuf__ uint8_t* v_base   = ub + 53248u; // 2 * 4,096 B
        __ubuf__ uint8_t* res_base = ub + 61440u; // 2 * 16,384 B

        auto issue_s1 = [&](unsigned ci) __aicore__ {
            const unsigned r0 = ci * CHUNK;
            const unsigned r_cnt = ((T - r0) < CHUNK) ? (T - r0) : CHUNK;
            const unsigned sl = ci & 1u;
            const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
            __ubuf__ bfloat16_t* h_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(h_base + sl * 16384u);
            __ubuf__ bfloat16_t* v_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(v_base + sl * 4096u);
            asc_copy_gm2ub_align(h_ub, h_gm + r0 * 4u * AG_HC_D + col, 4u * r_cnt, COLS * sizeof(bfloat16_t),
                                 0, 0, false, lmode, AG_HC_D * sizeof(bfloat16_t), STRIDE * sizeof(bfloat16_t));
            asc_copy_gm2ub_align(v_ub, kv_gm + (r0 * 5u + 4u) * AG_HC_D + col, r_cnt, COLS * sizeof(bfloat16_t),
                                 0, 0, false, lmode, 5u * AG_HC_D * sizeof(bfloat16_t), STRIDE * sizeof(bfloat16_t));
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
        };

        issue_s1(0u);
        for (unsigned ci = 0u; ci < num_chunks; ++ci) {
            if (ci + 1u < num_chunks) {
                const unsigned nxt = ci + 1u;
                const event_t nev = (nxt & 1u) ? EVENT_ID1 : EVENT_ID0;
                if (nxt >= 2u) asc_sync_wait(PIPE_V, PIPE_MTE2, nev);
                issue_s1(nxt);
            }
            const unsigned r0 = ci * CHUNK;
            const unsigned r_cnt = ((T - r0) < CHUNK) ? (T - r0) : CHUNK;
            const unsigned sl = ci & 1u;
            const event_t ev_in  = sl ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_out = sl ? EVENT_ID3 : EVENT_ID2;
            __ubuf__ bfloat16_t* h_ub   = reinterpret_cast<__ubuf__ bfloat16_t*>(h_base + sl * 16384u);
            __ubuf__ bfloat16_t* v_ub   = reinterpret_cast<__ubuf__ bfloat16_t*>(v_base + sl * 4096u);
            __ubuf__ bfloat16_t* res_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(res_base + sl * 16384u);

            if (ci >= 2u) asc_sync_wait(PIPE_MTE3, PIPE_V, ev_out);
            asc_sync_wait(PIPE_MTE2, PIPE_V, ev_in);
            ag_hc_engram_apply_mb_80_chunk_vf(
                res_ub, raw_all, ss_res, ss_raw, h_ub, v_ub, gates_all + ci * 64u, pre_all, r0, r_cnt, ci == 0u);
            if (ci + 2u < num_chunks) asc_sync_notify(PIPE_V, PIPE_MTE2, ev_in);
            asc_sync_notify(PIPE_V, PIPE_MTE3, ev_out);
            asc_sync_wait(PIPE_V, PIPE_MTE3, ev_out);
            asc_copy_ub2gm_align(res_gm + r0 * 4u * AG_HC_D + col, res_ub, 4u * r_cnt, COLS * sizeof(bfloat16_t),
                                 smode, AG_HC_D * sizeof(bfloat16_t), STRIDE * sizeof(bfloat16_t));
            if (ci + 2u < num_chunks) asc_sync_notify(PIPE_MTE3, PIPE_V, ev_out);
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
        asc_copy_ub2gm_align(tmp_ss_res + pid * 64u, ss_res, 64u * sizeof(float));
        asc_copy_ub2gm_align(tmp_ss_raw + pid * 64u, ss_raw, 64u * sizeof(float));
    }
    ag_hc_rendezvous();

    // Stage 2: 32 AICs compute fn_dual on res_gm || 64 AIVs compute Y RMSNorm from UB-resident raw_all!
    if ASC_IS_AIC {
        ag_hc_cube_fn_splitk_mb(res_gm, fn_dual, part_cube, T);
    }
    if ASC_IS_AIV {
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
        __ubuf__ bfloat16_t* raw_all = reinterpret_cast<__ubuf__ bfloat16_t*>(ub);         // STILL HOT!
        __ubuf__ bfloat16_t* y_all   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 16384u);
        __ubuf__ float* ss_raw_all   = reinterpret_cast<__ubuf__ float*>(ub + 32768u);
        __ubuf__ float* norm_ub      = reinterpret_cast<__ubuf__ float*>(ub + 49152u);

        asc_copy_gm2ub_align(norm_ub, norm_gm + col, COLS * sizeof(float));
        asc_copy_gm2ub_align(ss_raw_all, tmp_ss_raw, 64u * 64u * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ag_hc_y_norm_mb_80_vf(y_all, raw_all, ss_raw_all, norm_ub, T, rms_eps);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(y_gm + col, y_all, T, COLS * sizeof(bfloat16_t), smode,
                             AG_HC_D * sizeof(bfloat16_t), STRIDE * sizeof(bfloat16_t));
    }
    ag_hc_rendezvous();

    // Stage 3: Per-token Sinkhorn on pid < T
    if ASC_IS_AIV {
        if (pid < T) {
            __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
            __ubuf__ float* cube_ub    = reinterpret_cast<__ubuf__ float*>(ub + 53248u);
            __ubuf__ float* ss_res_all = reinterpret_cast<__ubuf__ float*>(ub + 61440u);
            __ubuf__ float* base_ub    = reinterpret_cast<__ubuf__ float*>(ub + 77824u);
            __ubuf__ float* scale_ub   = reinterpret_cast<__ubuf__ float*>(ub + 78080u);
            __ubuf__ float* sink_out   = reinterpret_cast<__ubuf__ float*>(ub + 78336u);

            asc_copy_gm2ub_align(cube_ub, part_cube + pid * 48u, 32u, 48u * sizeof(float), 0, 0, false, lmode,
                                 T * 48u * sizeof(float), 64u * sizeof(float));
            asc_copy_gm2ub_align(ss_res_all, tmp_ss_res, 64u * 64u * sizeof(float));
            asc_copy_gm2ub_align(base_ub, base_gm, 96u);
            asc_copy_gm2ub_align(scale_ub, scale_gm, 32u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            dsv41::hc_sink_cube_parts_vf<64u>(cube_ub, ss_res_all, base_ub, scale_ub, sink_out, pid, eps, rms_eps, rounds);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_copy_ub2gm_align(next_gm + pid * 4u, sink_out, 16u);
            asc_copy_ub2gm_align(post_gm + pid * 4u, sink_out + 64u, 16u);
            asc_copy_ub2gm_align(comb_gm + pid * 16u, sink_out + 128u, 64u);
        }
    }
    asc_sync_pipe(PIPE_ALL);
}

} // namespace ag_hc

#ifndef DSV41_BLADERT_NATIVE
__global__ __mix__(1, 2) __schedmode__(1) void ag_hc_boundary_cube_m0(
        __gm__ uint8_t* h, __gm__ float* pre, __gm__ uint8_t* fn_dual,
        __gm__ uint8_t* x, __gm__ float* post_in, __gm__ float* comb_in,
        __gm__ uint8_t* res, __gm__ float* tmp,
        __gm__ float* base, __gm__ float* scale, __gm__ float* norm,
        __gm__ uint8_t* y, __gm__ float* next, __gm__ float* post, __gm__ float* comb,
        __gm__ uint8_t* tap,
        unsigned T, unsigned ffn_slots, unsigned x_is_fp32, unsigned has_tap,
        float eps, float rms_eps, unsigned rounds) {
    asc_init();
    ag_hc::ag_hc_boundary_cube_body<0u>(
        h, pre, fn_dual, x, post_in, comb_in, res, tmp, base, scale, norm,
        y, next, post, comb, tap, T, ffn_slots, x_is_fp32, has_tap, eps, rms_eps, rounds);
}

__global__ __mix__(1, 2) __schedmode__(1) void ag_hc_boundary_cube_m0_mb(
        __gm__ uint8_t* h, __gm__ float* pre, __gm__ uint8_t* fn_dual,
        __gm__ float* tmp, __gm__ float* base, __gm__ float* scale, __gm__ float* norm,
        __gm__ uint8_t* y, __gm__ float* next, __gm__ float* post, __gm__ float* comb,
        unsigned T, float eps, float rms_eps, unsigned rounds) {
    asc_init();
    ag_hc::ag_hc_boundary_cube_m0_mb_body(
        h, pre, fn_dual, tmp, base, scale, norm, y, next, post, comb, T, eps, rms_eps, rounds);
}

__global__ __mix__(1, 2) __schedmode__(1) void ag_hc_boundary_cube_m1(
        __gm__ uint8_t* h, __gm__ float* pre, __gm__ uint8_t* fn_dual,
        __gm__ uint8_t* x, __gm__ float* post_in, __gm__ float* comb_in,
        __gm__ uint8_t* res, __gm__ float* tmp,
        __gm__ float* base, __gm__ float* scale, __gm__ float* norm,
        __gm__ uint8_t* y, __gm__ float* next, __gm__ float* post, __gm__ float* comb,
        __gm__ uint8_t* tap,
        unsigned T, unsigned ffn_slots, unsigned x_is_fp32, unsigned has_tap,
        float eps, float rms_eps, unsigned rounds) {
    asc_init();
    ag_hc::ag_hc_boundary_cube_body<1u>(
        h, pre, fn_dual, x, post_in, comb_in, res, tmp, base, scale, norm,
        y, next, post, comb, tap, T, ffn_slots, x_is_fp32, has_tap, eps, rms_eps, rounds);
}

__global__ __mix__(1, 2) __schedmode__(1) void ag_hc_boundary_cube_m2(
        __gm__ uint8_t* h, __gm__ float* pre, __gm__ uint8_t* fn_dual,
        __gm__ uint8_t* x, __gm__ float* post_in, __gm__ float* comb_in,
        __gm__ uint8_t* res, __gm__ float* tmp,
        __gm__ float* base, __gm__ float* scale, __gm__ float* norm,
        __gm__ uint8_t* y, __gm__ float* next, __gm__ float* post, __gm__ float* comb,
        __gm__ uint8_t* kv, __gm__ float* qk,
        unsigned T, unsigned ffn_slots, unsigned x_is_fp32,
        float eps, float rms_eps, unsigned rounds) {
    asc_init();
    ag_hc::ag_hc_boundary_cube_body<2u>(
        h, pre, fn_dual, x, post_in, comb_in, res, tmp, base, scale, norm,
        y, next, post, comb, nullptr, T, ffn_slots, x_is_fp32, 0u, eps, rms_eps, rounds, kv, qk);
}

__global__ __mix__(1, 2) __schedmode__(1) void ag_hc_boundary_cube_m2_mb(
        __gm__ uint8_t* h, __gm__ float* pre, __gm__ uint8_t* fn_dual,
        __gm__ uint8_t* res, __gm__ float* tmp,
        __gm__ float* base, __gm__ float* scale, __gm__ float* norm,
        __gm__ uint8_t* y, __gm__ float* next, __gm__ float* post, __gm__ float* comb,
        __gm__ uint8_t* kv, __gm__ float* qk,
        unsigned T, float eps, float rms_eps, unsigned rounds) {
    asc_init();
    ag_hc::ag_hc_boundary_cube_m2_mb_body(
        h, pre, fn_dual, res, tmp, base, scale, norm, y, next, post, comb, kv, qk,
        T, eps, rms_eps, rounds);
}
#endif  // !DSV41_BLADERT_NATIVE
