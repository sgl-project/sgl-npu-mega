// SPDX-License-Identifier: Apache-2.0
// Shared Ascend 950DT (dav-3510) MoE, Draft-FFN, and mHC Pipeline SIMD Helpers.
#pragma once

#include "simd_common.h"

#ifndef V41_HC_PIPE_STREAM_TREE
#define V41_HC_PIPE_STREAM_TREE 0
#endif
#ifndef V41_HC_SINK_TILE_ORDER
#define V41_HC_SINK_TILE_ORDER 0
#endif
#ifndef V41_HC_SINK_VL16
#define V41_HC_SINK_VL16 1
#endif
#ifndef V41_HC_SINK_VEC_EPS
#define V41_HC_SINK_VEC_EPS 1
#endif
#ifndef V41_HC_SINK_UNROLL
#define V41_HC_SINK_UNROLL 1
#endif
#ifndef V41_HC_SINK_OVERLAP_IO
#define V41_HC_SINK_OVERLAP_IO 0
#endif
#ifndef V41_HC_SINK_DROPIN
#define V41_HC_SINK_DROPIN 0
#endif

static_assert(V41_HC_PIPE_STREAM_TREE == 0 || V41_HC_PIPE_STREAM_TREE == 1,
              "V41_HC_PIPE_STREAM_TREE must be 0 or 1");
static_assert(V41_HC_SINK_TILE_ORDER >= 0 && V41_HC_SINK_TILE_ORDER <= 2,
              "V41_HC_SINK_TILE_ORDER must be 0, 1, or 2");
static_assert(V41_HC_SINK_VL16 == 0 || V41_HC_SINK_VL16 == 1);
static_assert(V41_HC_SINK_VEC_EPS == 0 || V41_HC_SINK_VEC_EPS == 1);
static_assert(V41_HC_SINK_UNROLL == 0 || V41_HC_SINK_UNROLL == 1);
static_assert(V41_HC_SINK_OVERLAP_IO == 0 || V41_HC_SINK_OVERLAP_IO == 1);

namespace dsv41 {

// ============================================================================
// MoE / Draft-FFN Router Gate + Shared Expert Activation VFs
// ============================================================================

// Preserve raw sqrtsoftplus score separately; bias affects selection only.
template <unsigned NumExperts>
__simd_vf__ inline void gate_scores_vf(
        __ubuf__ float* raw, __ubuf__ float* scores,
        __ubuf__ float* logits, __ubuf__ float* bias, float temp) {
    constexpr uint16_t Vecs = static_cast<uint16_t>(NumExperts / 64u);
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float divisor = asc_duplicate_scalar(temp, all);
    vector_float threshold = asc_duplicate_scalar(0.001f, all);
    for (uint16_t i = 0; i < Vecs; ++i) {
        vector_float z = asc_div(asc_loadalign(logits + i * 64), divisor, all);
        vector_float v = asc_exp(asc_neg(asc_abs(z, all), all), all);
        vector_float poly = asc_mul(v, asc_add_scalar(asc_mul_scalar(v, -0.5f, all), 1.f, all), all);
        vector_float logv;
        asc_ln(logv, asc_add_scalar(v, 1.f, all), all);
        vector_float corr = asc_select(poly, logv, asc_lt(v, threshold, all));
        vector_float r = asc_sqrt(asc_add(asc_max_scalar(z, 0.f, all), corr, all), all);
        asc_storealign(raw + i * 64, r, all);
        asc_storealign(scores + i * 64, asc_add(r, asc_loadalign(bias + i * 64), all), all);
    }
}

// Top-6 pick over 384 biased scores in registers (deterministic lowest-ID tiebreak).
__simd_vf__ inline void gate_pick_384_vf(
        __ubuf__ int32_t* ids, __ubuf__ float* coeff,
        __ubuf__ float* raw, __ubuf__ float* scores, float scale) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool row = asc_create_mask_b32(PAT_VL8);
    vector_int32_t j0 = asc_arange(int32_t(0));
    vector_int32_t j1 = asc_add_scalar(j0, int32_t(64), all);
    vector_int32_t j2 = asc_add_scalar(j0, int32_t(128), all);
    vector_int32_t j3 = asc_add_scalar(j0, int32_t(192), all);
    vector_int32_t j4 = asc_add_scalar(j0, int32_t(256), all);
    vector_int32_t j5 = asc_add_scalar(j0, int32_t(320), all);
    vector_float s0 = asc_loadalign(scores);
    vector_float s1 = asc_loadalign(scores + 64);
    vector_float s2 = asc_loadalign(scores + 128);
    vector_float s3 = asc_loadalign(scores + 192);
    vector_float s4 = asc_loadalign(scores + 256);
    vector_float s5 = asc_loadalign(scores + 320);
    vector_float off = asc_duplicate_scalar(-__builtin_inff(), all);
    vector_int32_t none = asc_duplicate_scalar(int32_t(384), all);
    vector_int32_t result = asc_duplicate_scalar(int32_t(0), all);
    for (uint16_t k = 0; k < 6; ++k) {
        vector_float a = asc_max(s0, s1, all);
        vector_float b = asc_max(s2, s3, all);
        vector_float c = asc_max(s4, s5, all);
        vector_float peak = asc_max(asc_max(a, b, all), c, all);
        vector_float best = asc_duplicate(asc_reduce_max(peak, all), all);
        vector_int32_t id = asc_select(j5, none, asc_eq(s5, best, all));
        id = asc_select(j4, id, asc_eq(s4, best, all));
        id = asc_select(j3, id, asc_eq(s3, best, all));
        id = asc_select(j2, id, asc_eq(s2, best, all));
        id = asc_select(j1, id, asc_eq(s1, best, all));
        id = asc_select(j0, id, asc_eq(s0, best, all));
        vector_int32_t winner = asc_duplicate(asc_reduce_min(id, all), all);
        winner = asc_select(winner, asc_duplicate_scalar(int32_t(383), all), asc_lt(winner, none, all));
        vector_bool slot = asc_eq(j0, asc_duplicate_scalar(int32_t(k), all), all);
        result = asc_select(winner, result, slot);
        s0 = asc_select(off, s0, asc_eq(j0, winner, all));
        s1 = asc_select(off, s1, asc_eq(j1, winner, all));
        s2 = asc_select(off, s2, asc_eq(j2, winner, all));
        s3 = asc_select(off, s3, asc_eq(j3, winner, all));
        s4 = asc_select(off, s4, asc_eq(j4, winner, all));
        s5 = asc_select(off, s5, asc_eq(j5, winner, all));
    }
    vector_int32_t six = asc_duplicate_scalar(int32_t(6), all);
    vector_bool routed = asc_lt(j0, six, all);
    vector_float values = asc_gather(raw, reinterpret_cast<vector_uint32_t&>(result), routed);
    vector_float sum = asc_duplicate(asc_reduce_sum(values, routed), all);
    vector_float w = asc_mul_scalar(asc_div(values, asc_add_scalar(sum, 1.e-20f, all), all), scale, all);
    w = asc_select(w, asc_duplicate_scalar(0.f, all), routed);
    w = asc_select(asc_duplicate_scalar(1.f, all), w, asc_eq(j0, six, all));
    result = asc_select(result, asc_duplicate_scalar(int32_t(-1), all), routed);
    asc_storealign(ids, result, row);
    asc_storealign(coeff, w, row);
}

// Top-3 pick over 128 biased scores in registers (draft FFN router).
__simd_vf__ inline void gate_pick_128_vf(
        __ubuf__ int32_t* ids, __ubuf__ float* coeff,
        __ubuf__ float* raw, __ubuf__ float* scores, float scale) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool row = asc_create_mask_b32(PAT_VL8);
    vector_int32_t j0 = asc_arange(int32_t(0));
    vector_int32_t j1 = asc_add_scalar(j0, int32_t(64), all);
    vector_float s0 = asc_loadalign(scores);
    vector_float s1 = asc_loadalign(scores + 64);
    vector_float off = asc_duplicate_scalar(-__builtin_inff(), all);
    vector_int32_t none = asc_duplicate_scalar(int32_t(128), all);
    vector_int32_t result = asc_duplicate_scalar(int32_t(0), all);
    for (uint16_t k = 0; k < 3; ++k) {
        vector_float peak = asc_max(s0, s1, all);
        vector_float best = asc_duplicate(asc_reduce_max(peak, all), all);
        vector_int32_t id = asc_select(j1, none, asc_eq(s1, best, all));
        id = asc_select(j0, id, asc_eq(s0, best, all));
        vector_int32_t winner = asc_duplicate(asc_reduce_min(id, all), all);
        winner = asc_select(winner, asc_duplicate_scalar(int32_t(127), all), asc_lt(winner, none, all));
        vector_bool slot = asc_eq(j0, asc_duplicate_scalar(int32_t(k), all), all);
        result = asc_select(winner, result, slot);
        s0 = asc_select(off, s0, asc_eq(j0, winner, all));
        s1 = asc_select(off, s1, asc_eq(j1, winner, all));
    }
    vector_int32_t three = asc_duplicate_scalar(int32_t(3), all);
    vector_bool routed = asc_lt(j0, three, all);
    vector_float values = asc_gather(raw, reinterpret_cast<vector_uint32_t&>(result), routed);
    vector_float sum = asc_duplicate(asc_reduce_sum(values, routed), all);
    vector_float w = asc_mul_scalar(asc_div(values, asc_add_scalar(sum, 1.e-20f, all), all), scale, all);
    w = asc_select(w, asc_duplicate_scalar(0.f, all), routed);
    w = asc_select(asc_duplicate_scalar(1.f, all), w, asc_eq(j0, three, all));
    result = asc_select(result, asc_duplicate_scalar(int32_t(-1), all), routed);
    asc_storealign(ids, result, row);
    asc_storealign(coeff, w, row);
}

// Register-fused SwiGLU + MX8-grid BF16 rounding for TP8 shared expert.
template <uint16_t Iters, bool Mask32>
__simd_vf__ inline void shared_act_dual_vf(
        __ubuf__ uint16_t* rounded_out, __ubuf__ float* gate_ub, __ubuf__ float* up_ub) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool vl32 = asc_create_mask_b32(PAT_VL32);
    vector_bool half32 = asc_create_mask_b16(PAT_VL32);
    vector_bool half64 = asc_create_mask_b16(PAT_VL64);
    vector_int32_t index = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(index);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);
    vector_uint32_t one_u = asc_duplicate_scalar(1u);
    vector_uint32_t grid_mask = asc_duplicate_scalar(0xfff00000u);
    vector_float one_f = asc_duplicate_scalar(1.0f, all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);

    for (uint16_t i = 0; i < Iters; ++i) {
        vector_float gr = asc_loadalign(gate_ub + i * 64);
        vector_float ur = asc_loadalign(up_ub + i * 64);
        if constexpr (Mask32) {
            gr = asc_select(gr, zero, vl32);
            ur = asc_select(ur, zero, vl32);
        }
        vector_float g = bf16_rne(gr, all);
        vector_float u = bf16_rne(ur, all);
        g = asc_min_scalar(g, 10.0f, all);
        u = asc_min_scalar(asc_max_scalar(u, -10.0f, all), 10.0f, all);
        vector_float e_neg = asc_exp(asc_neg(g, all), all);
        vector_float sigmoid = asc_div(one_f, asc_add_scalar(e_neg, 1.0f, all), all);
        vector_float y = bf16_rne(asc_mul(asc_mul(g, sigmoid, all), u, all), all);

        vector_float mag = asc_abs(y, all);
        vector_float blocks = asc_reduce_max_datablock(mag, all);
        vector_float peaks = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
        peaks = asc_max_scalar(peaks, 1.e-4f, all);
        vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peaks), 0x1fffffu, all);
        vector_uint32_t exps = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);

        vector_uint32_t e = asc_gather(exps, repeat32);
        vector_uint32_t base = asc_add_scalar(e, -6u, all);
        vector_uint32_t bias = asc_shiftleft_scalar(base, 23, all);
        vector_float normal = reinterpret_cast<vector_float&>(bias);
        vector_bool low = asc_lt(mag, normal, all);
        vector_float z = asc_add(mag, asc_select(normal, zero, low), all);
        vector_uint32_t bits = reinterpret_cast<vector_uint32_t&>(z);
        vector_uint32_t odd = asc_and(asc_shiftright_scalar(bits, 20, all), one_u, all);
        vector_uint32_t rounded = asc_add(asc_add_scalar(bits, 0x7ffffu, all), odd, all);
        vector_uint32_t grid = asc_and(rounded, grid_mask, all);
        vector_float value = asc_sub(reinterpret_cast<vector_float&>(grid),
                                     asc_select(normal, zero, low), all);
        vector_float signed_value = asc_select(asc_neg(value, all), value, asc_lt(y, zero, all));
        vector_uint32_t word = reinterpret_cast<vector_uint32_t&>(signed_value);
        if constexpr (Mask32) {
            asc_storealign(rounded_out + 64u * i, asc_pack_to_low(asc_shiftright_scalar(word, 16, all)), half32);
        } else {
            asc_storealign(rounded_out + 64u * i, asc_pack_to_low(asc_shiftright_scalar(word, 16, all)), half64);
        }
    }
}

// ============================================================================
// Stage 2b: 20-Round Sinkhorn & mHC Mix (shared by fused_moe & draft_ffn)
// ============================================================================

__simd_callee__ inline vector_float mx_hc_sink_mix8(__ubuf__ float* p, vector_bool all) {
    vector_float a = asc_add(asc_loadalign(p), asc_loadalign(p + 64), all);
    vector_float b = asc_add(asc_loadalign(p + 128), asc_loadalign(p + 192), all);
    return asc_add(a, b, all);
}

__simd_callee__ inline vector_float mx_hc_sink_sum_lo(
        __ubuf__ float* parts, vector_uint32_t swap, vector_bool all) {
#if V41_HC_SINK_TILE_ORDER == 0
    (void)swap;
    return asc_add(mx_hc_sink_mix8(parts, all), mx_hc_sink_mix8(parts + 256, all), all);
#else
    vector_float v0 = asc_loadalign(parts);
    vector_float acc = asc_add(v0, asc_gather(v0, swap), all);
    for (uint16_t k = 1; k < 8; ++k) {
        vector_float v = asc_loadalign(parts + 64 * k);
        acc = asc_add(acc, v, all);
        acc = asc_add(acc, asc_gather(v, swap), all);
    }
    return acc;
#endif
}

__simd_callee__ inline vector_float mx_hc_sink_sum_hi(
        __ubuf__ float* parts, vector_float lo_sum, vector_uint32_t swap, vector_bool all) {
#if V41_HC_SINK_TILE_ORDER == 0
    vector_float b = asc_add(mx_hc_sink_mix8(parts + 512, all), mx_hc_sink_mix8(parts + 768, all), all);
    vector_float acc = asc_add(asc_add(lo_sum, b, all), mx_hc_sink_mix8(parts + 1024, all), all);
    return asc_add(acc, asc_gather(acc, swap), all);
#else
    vector_float acc = lo_sum;
    for (uint16_t k = 8; k < 20; ++k) {
        vector_float v = asc_loadalign(parts + 64 * k);
        acc = asc_add(acc, v, all);
        acc = asc_add(acc, asc_gather(v, swap), all);
    }
    return acc;
#endif
}

__simd_callee__ inline vector_float mx_hc_sink_add_eps(
        vector_float x, vector_float eps_v, float eps, vector_bool m) {
#if V41_HC_SINK_VEC_EPS == 1
    (void)eps;
    return asc_add(x, eps_v, m);
#else
    (void)eps_v;
    return asc_add_scalar(x, eps, m);
#endif
}

__simd_callee__ inline vector_float mx_hc_sink_round(
        vector_float z, vector_uint32_t r1, vector_uint32_t r2,
        vector_uint32_t c1, vector_uint32_t c2,
        vector_float eps_v, float eps, vector_bool m) {
    z = asc_div(z, mx_hc_sink_add_eps(sink_sum4(z, r1, r2, m), eps_v, eps, m), m);
    z = asc_div(z, mx_hc_sink_add_eps(sink_sum4(z, c1, c2, m), eps_v, eps, m), m);
    return z;
}

__simd_callee__ inline vector_float mx_hc_sink_run20(
        vector_float z, vector_uint32_t j, float eps, vector_bool all) {
#if V41_HC_SINK_VL16 == 1
    vector_bool sm = asc_create_mask_b32(PAT_VL16);
#else
    vector_bool sm = all;
#endif
    vector_uint32_t r1 = asc_xor(j, asc_duplicate_scalar(1u), all);
    vector_uint32_t r2 = asc_xor(j, asc_duplicate_scalar(2u), all);
    vector_uint32_t c1 = asc_xor(j, asc_duplicate_scalar(4u), all);
    vector_uint32_t c2 = asc_xor(j, asc_duplicate_scalar(8u), all);
    vector_float eps_v = asc_duplicate_scalar(eps, sm);

    vector_float peak = asc_max(z, asc_gather(z, r1), sm);
    peak = asc_max(peak, asc_gather(peak, r2), sm);
    z = asc_exp(asc_sub(z, peak, sm), sm);
    z = mx_hc_sink_add_eps(asc_div(z, sink_sum4(z, r1, r2, sm), sm), eps_v, eps, sm);
    z = asc_div(z, mx_hc_sink_add_eps(sink_sum4(z, c1, c2, sm), eps_v, eps, sm), sm);

#if V41_HC_SINK_UNROLL == 1
#define DSV41_HC_SINK_STEP() z = mx_hc_sink_round(z, r1, r2, c1, c2, eps_v, eps, sm)
#define DSV41_HC_SINK_STEP4() DSV41_HC_SINK_STEP(); DSV41_HC_SINK_STEP(); DSV41_HC_SINK_STEP(); DSV41_HC_SINK_STEP()
    DSV41_HC_SINK_STEP4();
    DSV41_HC_SINK_STEP4();
    DSV41_HC_SINK_STEP4();
    DSV41_HC_SINK_STEP4();
    DSV41_HC_SINK_STEP();
    DSV41_HC_SINK_STEP();
    DSV41_HC_SINK_STEP();
#undef DSV41_HC_SINK_STEP4
#undef DSV41_HC_SINK_STEP
#else
    for (uint16_t round = 1; round < 20; ++round) {
        z = mx_hc_sink_round(z, r1, r2, c1, c2, eps_v, eps, sm);
    }
#endif
    return z;
}

__simd_callee__ inline vector_float mx_hc_sink_logits_and_prepost(
        vector_float sums, __ubuf__ float* base, __ubuf__ float* scale,
        __ubuf__ float* outputs, vector_uint32_t j, float eps, float rms,
        vector_bool all) {
    vector_bool four = asc_create_mask_b32(PAT_VL4);
#if V41_HC_SINK_VL16 == 1
    vector_bool eight = asc_create_mask_b32(PAT_VL8);
    vector_bool sig_m = eight;
#else
    vector_bool sig_m = all;
#endif
    vector_float joint = asc_gather(sums, asc_duplicate_scalar(24u));
    vector_float one = asc_duplicate_scalar(1.f, all);
    vector_float mean = asc_div(joint, asc_duplicate_scalar(20480.f, all), all);
    vector_float inv = asc_div(one, asc_sqrt(asc_add_scalar(mean, rms, all), all), all);
    vector_uint32_t col = asc_min_scalar(j, 23u, all);
    vector_uint32_t group = asc_min_scalar(asc_shiftright_scalar(j, 2, all), 2u, all);
    vector_float v = asc_mul(asc_gather(sums, col), inv, all);
    vector_float w = asc_gather(asc_loadalign(scale), group);
    vector_float logits = asc_add(asc_mul(v, w, all), asc_gather(asc_loadalign(base), col), all);

    vector_float e = asc_exp(asc_neg(logits, sig_m), sig_m);
    vector_float sigmoid = asc_div(one, asc_add_scalar(e, 1.f, sig_m), sig_m);
    vector_uint32_t post_idx = asc_add_scalar(asc_and(j, asc_duplicate_scalar(3u), all), 4u, all);
    asc_storealign(outputs, asc_add_scalar(sigmoid, eps, four), four);
    asc_storealign(outputs + 64, asc_mul_scalar(asc_gather(sigmoid, post_idx), 2.f, four), four);

    vector_uint32_t matrix = asc_add_scalar(asc_and(j, asc_duplicate_scalar(15u), all), 8u, all);
    return asc_gather(logits, matrix);
}

#if V41_HC_SINK_OVERLAP_IO == 0
__simd_vf__ inline void mx_hc_sink_vf(__ubuf__ float* parts, __ubuf__ float* base,
                                      __ubuf__ float* scale, __ubuf__ float* outputs,
                                      float eps, float rms) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool sixteen = asc_create_mask_b32(PAT_VL16);
    vector_int32_t lanes = asc_arange(int32_t(0));
    vector_uint32_t j = reinterpret_cast<vector_uint32_t&>(lanes);
    vector_uint32_t swap = asc_xor(j, asc_duplicate_scalar(32u), all);
    vector_float lo = mx_hc_sink_sum_lo(parts, swap, all);
    vector_float sums = mx_hc_sink_sum_hi(parts, lo, swap, all);
    vector_float z = mx_hc_sink_logits_and_prepost(sums, base, scale, outputs, j, eps, rms, all);
    z = mx_hc_sink_run20(z, j, eps, all);
    asc_storealign(outputs + 128, z, sixteen);
}
#else
__simd_vf__ inline void mx_hc_sink_lo_vf(__ubuf__ float* parts, __ubuf__ float* scratch) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(int32_t(0));
    vector_uint32_t j = reinterpret_cast<vector_uint32_t&>(lanes);
    vector_uint32_t swap = asc_xor(j, asc_duplicate_scalar(32u), all);
    asc_storealign(scratch, mx_hc_sink_sum_lo(parts, swap, all), all);
}

__simd_vf__ inline void mx_hc_sink_prep_vf(__ubuf__ float* parts, __ubuf__ float* base,
                                           __ubuf__ float* scale, __ubuf__ float* outputs,
                                           float eps, float rms) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool sixteen = asc_create_mask_b32(PAT_VL16);
    vector_int32_t lanes = asc_arange(int32_t(0));
    vector_uint32_t j = reinterpret_cast<vector_uint32_t&>(lanes);
    vector_uint32_t swap = asc_xor(j, asc_duplicate_scalar(32u), all);
    vector_float lo = asc_loadalign(outputs + 128);
    vector_float sums = mx_hc_sink_sum_hi(parts, lo, swap, all);
    vector_float z = mx_hc_sink_logits_and_prepost(sums, base, scale, outputs, j, eps, rms, all);
    asc_storealign(outputs + 128, z, sixteen);
}

__simd_vf__ inline void mx_hc_sink_iter_vf(__ubuf__ float* outputs, float eps) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool sixteen = asc_create_mask_b32(PAT_VL16);
    vector_int32_t lanes = asc_arange(int32_t(0));
    vector_uint32_t j = reinterpret_cast<vector_uint32_t&>(lanes);
    vector_float z = asc_loadalign(outputs + 128);
    z = mx_hc_sink_run20(z, j, eps, all);
    asc_storealign(outputs + 128, z, sixteen);
}
#endif

__aicore__ inline void mx_hc_sink_mix(__gm__ float* tmp, __gm__ float* base,
                                      __gm__ float* scale, __gm__ float* next,
                                      __gm__ float* post, __gm__ float* comb,
                                      unsigned token, float eps, float rms) {
    __ubuf__ float* parts = (__ubuf__ float*)asc_get_phy_buf_addr(0);
    __ubuf__ float* b = parts + 1280;
    __ubuf__ float* w = b + 64;
    __ubuf__ float* out = w + 64;
#if V41_HC_SINK_OVERLAP_IO == 0
    asc_copy_gm2ub_align(parts, tmp + token * 1280, 5120);
    asc_copy_gm2ub_align(b, base, 96);
    asc_copy_gm2ub_align(w, scale, 12);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
    mx_hc_sink_vf(parts, b, w, out, eps, rms);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_copy_ub2gm_align(next + token * 4, out, 16);
    asc_copy_ub2gm_align(post + token * 4, out + 64, 16);
    asc_copy_ub2gm_align(comb + token * 16, out + 128, 64);
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID3);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID3);
#else
    asc_copy_gm2ub_align(parts, tmp + token * 1280, 2048);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_copy_gm2ub_align(parts + 512, tmp + token * 1280 + 512, 3072);
    asc_copy_gm2ub_align(b, base, 96);
    asc_copy_gm2ub_align(w, scale, 12);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
    mx_hc_sink_lo_vf(parts, out + 128);
    asc_sync_pipe(PIPE_V);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
    mx_hc_sink_prep_vf(parts, b, w, out, eps, rms);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_sync_pipe(PIPE_V);

    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_copy_ub2gm_align(next + token * 4, out, 16);
    asc_copy_ub2gm_align(post + token * 4, out + 64, 16);

    mx_hc_sink_iter_vf(out, eps);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_copy_ub2gm_align(comb + token * 16, out + 128, 64);
    asc_sync_pipe(PIPE_ALL);
#endif
}

// ============================================================================
// Stage 1/2 mHC Pipe Expand / FN Projection / SA Pack Helpers (moe & draft_ffn)
// ============================================================================

__simd_callee__ inline vector_float mx_hc_pipe_stream_sum4(
        vector_float a, vector_float b, vector_float c, vector_float d, vector_bool m) {
#if V41_HC_PIPE_STREAM_TREE == 1
    return asc_add(asc_add(a, b, m), asc_add(c, d, m), m);
#else
    return asc_add(asc_add(asc_add(a, b, m), c, m), d, m);
#endif
}

__simd_callee__ inline vector_float mx_hc_pipe_expand_one(
        vector_float h0, vector_float h1, vector_float h2, vector_float h3,
        vector_float x, __ubuf__ float* post, __ubuf__ float* comb,
        __ubuf__ bfloat16_t* res_dst, uint16_t s, vector_bool m) {
    vector_float t0 = asc_mul(h0, asc_loadalign_brc_elem(comb + s), m);
    vector_float t1 = asc_mul(h1, asc_loadalign_brc_elem(comb + 4 + s), m);
    vector_float t2 = asc_mul(h2, asc_loadalign_brc_elem(comb + 8 + s), m);
    vector_float t3 = asc_mul(h3, asc_loadalign_brc_elem(comb + 12 + s), m);
    vector_float v = asc_add(mx_hc_pipe_stream_sum4(t0, t1, t2, t3, m),
                             asc_mul(x, asc_loadalign_brc_elem(post + s), m), m);
    return save_bf16(res_dst, v, m);
}

__simd_callee__ inline vector_float mx_hc_pipe_dot(
        vector_float x0, vector_float x1, vector_float y0, vector_float y1, vector_bool m) {
    return asc_reduce_sum(asc_add(asc_mul(x0, y0, m), asc_mul(x1, y1, m), m), m);
}

__simd_callee__ inline void hc_expand_half(
        __ubuf__ bfloat16_t* h, __ubuf__ float* attn,
        __ubuf__ float* post, __ubuf__ float* comb, __ubuf__ float* pre,
        __ubuf__ bfloat16_t* res, __ubuf__ float* y_fp32, __ubuf__ bfloat16_t* raw,
        uint16_t i, vector_bool m,
        vector_float& y0, vector_float& y1, vector_float& y2, vector_float& y3, vector_float& pr) {
    vector_float h0 = load_bf16(h + i, m);
    vector_float h1 = load_bf16(h + i + 128u, m);
    vector_float h2 = load_bf16(h + i + 256u, m);
    vector_float h3 = load_bf16(h + i + 384u, m);
    vector_bfloat16_t q = asc_float2bfloat16_rn(asc_loadalign(attn + i), m, ASC_POSITION_EVEN);
    vector_float x = asc_bfloat162float(q, m, ASC_POSITION_EVEN);
    y0 = mx_hc_pipe_expand_one(h0, h1, h2, h3, x, post, comb, res + i, 0u, m);
    y1 = mx_hc_pipe_expand_one(h0, h1, h2, h3, x, post, comb, res + 128u + i, 1u, m);
    y2 = mx_hc_pipe_expand_one(h0, h1, h2, h3, x, post, comb, res + 256u + i, 2u, m);
    y3 = mx_hc_pipe_expand_one(h0, h1, h2, h3, x, post, comb, res + 384u + i, 3u, m);
    asc_storealign(y_fp32 + i, y0, m);
    asc_storealign(y_fp32 + 128u + i, y1, m);
    asc_storealign(y_fp32 + 256u + i, y2, m);
    asc_storealign(y_fp32 + 384u + i, y3, m);
#if V41_HC_PIPE_STREAM_TREE == 1
    vector_float c01 = asc_add(asc_mul(y0, asc_loadalign_brc_elem(pre + 0u), m),
                               asc_mul(y1, asc_loadalign_brc_elem(pre + 1u), m), m);
    vector_float c23 = asc_add(asc_mul(y2, asc_loadalign_brc_elem(pre + 2u), m),
                               asc_mul(y3, asc_loadalign_brc_elem(pre + 3u), m), m);
    vector_float collapsed = asc_add(c01, c23, m);
#else
    vector_float collapsed = asc_duplicate_scalar(0.f, m);
    collapsed = asc_add(collapsed, asc_mul(y0, asc_loadalign_brc_elem(pre + 0u), m), m);
    collapsed = asc_add(collapsed, asc_mul(y1, asc_loadalign_brc_elem(pre + 1u), m), m);
    collapsed = asc_add(collapsed, asc_mul(y2, asc_loadalign_brc_elem(pre + 2u), m), m);
    collapsed = asc_add(collapsed, asc_mul(y3, asc_loadalign_brc_elem(pre + 3u), m), m);
#endif
    pr = save_bf16(raw + i, collapsed, m);
}

__simd_callee__ inline void hc_expand_yonly_half(
        __ubuf__ bfloat16_t* h, __ubuf__ float* attn,
        __ubuf__ float* post, __ubuf__ float* comb,
        __ubuf__ float* y_fp32, uint16_t i, vector_bool m) {
    vector_float h0 = load_bf16(h + i, m);
    vector_float h1 = load_bf16(h + 128u + i, m);
    vector_float h2 = load_bf16(h + 256u + i, m);
    vector_float h3 = load_bf16(h + 384u + i, m);
    vector_bfloat16_t qx = asc_float2bfloat16_rn(asc_loadalign(attn + i), m, ASC_POSITION_EVEN);
    vector_float x = asc_bfloat162float(qx, m, ASC_POSITION_EVEN);
    for (uint16_t s = 0u; s < 4u; ++s) {
        vector_float t0 = asc_mul(h0, asc_loadalign_brc_elem(comb + s), m);
        vector_float t1 = asc_mul(h1, asc_loadalign_brc_elem(comb + 4u + s), m);
        vector_float t2 = asc_mul(h2, asc_loadalign_brc_elem(comb + 8u + s), m);
        vector_float t3 = asc_mul(h3, asc_loadalign_brc_elem(comb + 12u + s), m);
        vector_float v = asc_add(mx_hc_pipe_stream_sum4(t0, t1, t2, t3, m),
                                 asc_mul(x, asc_loadalign_brc_elem(post + s), m), m);
        vector_bfloat16_t qb = asc_float2bfloat16_rn(v, m, ASC_POSITION_EVEN);
        asc_storealign(y_fp32 + s * 128u + i, asc_bfloat162float(qb, m, ASC_POSITION_EVEN), m);
    }
}

template <uint16_t FixedRows = 0u>
__simd_vf__ inline void hc_expand_and_ss_vf(
        __ubuf__ bfloat16_t* h_all, __ubuf__ float* attn_all,
        __ubuf__ float* post_all, __ubuf__ float* comb_all, __ubuf__ float* pre_all,
        __ubuf__ bfloat16_t* res_all, __ubuf__ float* y_fp32_all,
        __ubuf__ bfloat16_t* raw_all, __ubuf__ float* sums_all,
        __ubuf__ float* ss_pkt, uint16_t rows = FixedRows) {
    vector_bool m = asc_create_mask_b32(PAT_ALL);
    vector_bool m8 = asc_create_mask_b32(PAT_VL8);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_float pkt = asc_duplicate_scalar(0.0f, m);
    const uint16_t R = (FixedRows > 0u) ? FixedRows : rows;
    for (uint16_t r = 0u; r < R; ++r) {
        vector_float a, b, c, d, e, f, g, hh, p0, p1;
        hc_expand_half(
            h_all + r * 512u, attn_all + r * 128u,
            post_all + r * 4u, comb_all + r * 16u, pre_all + r * 4u,
            res_all + r * 512u, y_fp32_all + r * 512u, raw_all + r * 128u,
            0u, m, a, c, e, g, p0);
        hc_expand_half(
            h_all + r * 512u, attn_all + r * 128u,
            post_all + r * 4u, comb_all + r * 16u, pre_all + r * 4u,
            res_all + r * 512u, y_fp32_all + r * 512u, raw_all + r * 128u,
            64u, m, b, d, f, hh, p1);
        vector_float ss = mx_hc_pipe_stream_sum4(
            mx_hc_pipe_dot(a, b, a, b, m),
            mx_hc_pipe_dot(c, d, c, d, m),
            mx_hc_pipe_dot(e, f, e, f, m),
            mx_hc_pipe_dot(g, hh, g, hh, m), m);
        vector_float rss = mx_hc_pipe_dot(p0, p1, p0, p1, m);
        asc_storealign_1st(sums_all + r * 64u + 24u, ss);
        asc_storealign_1st(sums_all + r * 64u + 25u, rss);
        vector_bool hit = asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(r), m), m);
        pkt = asc_select(asc_duplicate(rss, m), pkt, hit);
    }
    asc_storealign(ss_pkt, pkt, m8);
}

template <uint16_t FixedRows = 0u>
__simd_vf__ inline void hc_expand_yonly_vf(
        __ubuf__ bfloat16_t* h_all, __ubuf__ float* attn_all,
        __ubuf__ float* post_all, __ubuf__ float* comb_all,
        __ubuf__ float* y_fp32_all, uint16_t rows = FixedRows) {
    vector_bool m = asc_create_mask_b32(PAT_ALL);
    const uint16_t R = (FixedRows > 0u) ? FixedRows : rows;
    for (uint16_t r = 0u; r < R; ++r) {
        hc_expand_yonly_half(
            h_all + r * 512u, attn_all + r * 128u,
            post_all + r * 4u, comb_all + r * 16u,
            y_fp32_all + r * 512u, 0u, m);
        hc_expand_yonly_half(
            h_all + r * 512u, attn_all + r * 128u,
            post_all + r * 4u, comb_all + r * 16u,
            y_fp32_all + r * 512u, 64u, m);
    }
}

template <uint16_t KChunk, uint16_t FixedRows = 0u>
__simd_vf__ inline void hc_project_fn_vf(
        __ubuf__ float* y_fp32_all, __ubuf__ float* fn_chunk,
        __ubuf__ float* sums_all, uint16_t k_base, uint16_t rows = FixedRows) {
    vector_bool m = asc_create_mask_b32(PAT_ALL);
    const uint16_t R = (FixedRows > 0u) ? FixedRows : rows;
    for (uint16_t k = 0u; k < KChunk; ++k) {
        __ubuf__ float* w = fn_chunk + 512u * k;
        vector_float w0 = asc_loadalign(w + 0u);
        vector_float w1 = asc_loadalign(w + 64u);
        vector_float w2 = asc_loadalign(w + 128u);
        vector_float w3 = asc_loadalign(w + 192u);
        vector_float w4 = asc_loadalign(w + 256u);
        vector_float w5 = asc_loadalign(w + 320u);
        vector_float w6 = asc_loadalign(w + 384u);
        vector_float w7 = asc_loadalign(w + 448u);
        for (uint16_t r = 0u; r < R; ++r) {
            __ubuf__ float* y = y_fp32_all + r * 512u;
            vector_float u = mx_hc_pipe_stream_sum4(
                mx_hc_pipe_dot(asc_loadalign(y + 0u),   asc_loadalign(y + 64u),  w0, w1, m),
                mx_hc_pipe_dot(asc_loadalign(y + 128u), asc_loadalign(y + 192u), w2, w3, m),
                mx_hc_pipe_dot(asc_loadalign(y + 256u), asc_loadalign(y + 320u), w4, w5, m),
                mx_hc_pipe_dot(asc_loadalign(y + 384u), asc_loadalign(y + 448u), w6, w7, m), m);
            asc_storealign_1st(sums_all + r * 64u + k_base + k, u);
        }
    }
}

__simd_vf__ inline void hc_pack_sa_half_vf(
        __ubuf__ uint32_t* out_sa_u32, __ubuf__ uint32_t* in_scale_u32) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool vl16 = asc_create_mask_b32(PAT_VL16);
    vector_int32_t idx = asc_arange(int32_t(0));
    vector_uint32_t j = reinterpret_cast<vector_uint32_t&>(idx);
    vector_uint32_t loc_k = asc_min_scalar(asc_shiftright_scalar(j, 3, all), 1u, all);
    vector_uint32_t w = asc_and(j, asc_duplicate_scalar(7u), all);
    vector_uint32_t wc = asc_min_scalar(w, 2u, all);
    vector_uint32_t k8 = asc_shiftleft_scalar(loc_k, 3, all);
    vector_uint32_t off_e = asc_add(asc_shiftleft_scalar(wc, 5, all), k8, all);
    vector_uint32_t off_o = asc_add(asc_add_scalar(asc_shiftleft_scalar(wc, 5, all), 16u, all), k8, all);
    vector_uint32_t ve = asc_gather(in_scale_u32, off_e, all);
    vector_uint32_t vo = asc_gather(in_scale_u32, off_o, all);
    vector_uint32_t comb = asc_or(asc_and(ve, asc_duplicate_scalar(0xFFFFu), all),
                                  asc_shiftleft_scalar(vo, 16, all), all);
    vector_bool active = asc_lt(reinterpret_cast<vector_int32_t&>(w),
                                asc_duplicate_scalar(int32_t(3), all), all);
    vector_uint32_t res = asc_select(comb, asc_duplicate_scalar(0x7f7f7f7fu, all), active);
    asc_storealign(out_sa_u32, res, vl16);
}

// Pure-SIMD zero-fill of out_a + RMSNorm + MX8 dual quant over 128 cols (moe & draft_ffn).
template <uint16_t FixedRows = 0u, bool FillInScale = false>
__simd_vf__ inline void hc_norm_quant_col40_vf(
        __ubuf__ bfloat16_t* x_out, __ubuf__ uint16_t* xq_out,
        __ubuf__ uint8_t* out_a, __ubuf__ uint8_t* in_scale,
        __ubuf__ bfloat16_t* z_raw, __ubuf__ float* norm_w,
        __ubuf__ float* ss_all, float rms, uint16_t rows = FixedRows) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool all_b8 = asc_create_mask_b8(PAT_ALL);
    vector_bool bytes32 = asc_create_mask_b8(PAT_VL32);
    vector_bool pair = asc_create_mask_b8(PAT_VL2);
    vector_bool half64 = asc_create_mask_b16(PAT_VL64);

    vector_uint8_t zv = asc_duplicate_scalar(uint8_t(0), all_b8);
    for (uint16_t z = 0u; z < 8u; ++z) {
        asc_storealign(out_a + 256u * z, zv, all_b8);
    }
    if constexpr (FillInScale) {
        vector_uint8_t sv = asc_duplicate_scalar(uint8_t(127), all_b8);
        asc_storealign(in_scale, sv, all_b8);
        asc_storealign(in_scale + 256u, sv, all_b8);
    }

    vector_int32_t idx = asc_arange(int32_t(0));
    vector_bool valid40 = asc_lt(idx, asc_duplicate_scalar(int32_t(40), all), all);
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(idx);
    vector_uint32_t lane8 = asc_shiftleft_scalar(lane, 3, all);
    vector_uint32_t hi32_idx = asc_min_scalar(asc_add_scalar(lane, 32u, all), 63u, all);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);
    vector_uint32_t one = asc_duplicate_scalar(1u);
    vector_uint32_t sign_bit = asc_duplicate_scalar(128u);
    vector_uint32_t grid_mask = asc_duplicate_scalar(0xfff00000u);
    vector_float zero = asc_duplicate_scalar(0.0f);

    vector_float nw0 = asc_loadalign(norm_w);
    vector_float nw1 = asc_loadalign(norm_w + 64u);

    const uint16_t R = (FixedRows > 0u) ? FixedRows : rows;
    for (uint16_t tok = 0u; tok < R; ++tok) {
        vector_uint32_t offsets = asc_add_scalar(lane8, static_cast<uint32_t>(tok), all);
        vector_float ss = asc_gather(ss_all, offsets, valid40);
        vector_float total = asc_duplicate(asc_reduce_sum(ss, valid40), all);
        vector_float mean = asc_div(total, asc_duplicate_scalar(5120.f, all), all);
        vector_float inv = asc_div(asc_duplicate_scalar(1.f, all),
                                   asc_sqrt(asc_add_scalar(mean, rms, all), all), all);

        for (uint16_t loc_k = 0u; loc_k < 2u; ++loc_k) {
            vector_float nw = (loc_k == 0u) ? nw0 : nw1;
            const uint16_t off64 = tok * 128u + loc_k * 64u;
            vector_bfloat16_t xr = asc_loadalign_unpack(z_raw + off64);
            vector_float v = asc_bfloat162float(xr, all, ASC_POSITION_EVEN);
            vector_float y_raw = asc_mul(asc_mul(v, inv, all), nw, all);
            vector_bfloat16_t bf = asc_float2bfloat16_rn(y_raw, all, ASC_POSITION_EVEN);
            asc_storealign_pack((__ubuf__ uint32_t*)(x_out + off64),
                                reinterpret_cast<vector_uint32_t&>(bf), all);
            vector_float y = asc_bfloat162float(bf, all, ASC_POSITION_EVEN);

            vector_float mag = asc_abs(y, all);
            vector_float blocks = asc_reduce_max_datablock(mag, all);
            vector_float peaks = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
            peaks = asc_max_scalar(peaks, 1.e-4f, all);
            vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peaks),
                                                 0x1fffffu, all);
            vector_uint32_t exps = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);
            asc_storealign(in_scale + (tok * 2u + loc_k) * 32u,
                           asc_pack_to_low(asc_pack_to_low(exps)), pair);

            vector_uint32_t e = asc_gather(exps, repeat32);
            vector_uint32_t base_e = asc_add_scalar(e, -6u, all);
            vector_uint32_t bias = asc_shiftleft_scalar(base_e, 23, all);
            vector_float normal = reinterpret_cast<vector_float&>(bias);
            vector_bool low = asc_lt(mag, normal, all);
            vector_float z = asc_add(mag, asc_select(normal, zero, low), all);
            vector_uint32_t bits = reinterpret_cast<vector_uint32_t&>(z);
            vector_uint32_t odd = asc_and(asc_shiftright_scalar(bits, 20, all), one, all);
            vector_uint32_t rounded = asc_add(asc_add_scalar(bits, 0x7ffffu, all), odd, all);

            vector_uint32_t grid = asc_and(rounded, grid_mask, all);
            vector_float value = asc_sub(reinterpret_cast<vector_float&>(grid),
                                         asc_select(normal, zero, low), all);
            vector_float signed_value = asc_select(asc_neg(value, all), value, asc_lt(y, zero, all));
            vector_uint32_t word = reinterpret_cast<vector_uint32_t&>(signed_value);
            asc_storealign(xq_out + off64,
                           asc_pack_to_low(asc_shiftright_scalar(word, 16, all)), half64);

            vector_uint32_t offset = asc_select(base_e, asc_add_scalar(base_e, -1u, all), low);
            vector_uint32_t raw_q = asc_sub(asc_shiftright_scalar(rounded, 20, all),
                                            asc_shiftleft_scalar(offset, 3, all), all);
            vector_uint32_t input = reinterpret_cast<vector_uint32_t&>(y);
            vector_uint32_t sign = asc_and(asc_shiftright_scalar(input, 24, all), sign_bit, all);
            vector_uint32_t result = asc_or(raw_q, sign, all);
            vector_uint32_t result_hi = asc_gather(result, hi32_idx);
            asc_storealign(out_a + (2u * loc_k) * 512u + tok * 32u,
                           asc_pack_to_low(asc_pack_to_low(result)), bytes32);
            asc_storealign(out_a + (2u * loc_k + 1u) * 512u + tok * 32u,
                           asc_pack_to_low(asc_pack_to_low(result_hi)), bytes32);
        }
    }
}

// ============================================================================
// Multi-Batch Quarter-Row (1280-col) mHC Expand+SS VF (attn_normal_mb & moe_mb)
// ============================================================================

template <bool AttnIsBf16, typename AttnT = uint8_t>
__simd_vf__ inline void hc_expand_1280_q_vf(
        __ubuf__ bfloat16_t* h_q, __ubuf__ AttnT* attn_q,
        __ubuf__ float* post, __ubuf__ float* comb, __ubuf__ float* pre,
        __ubuf__ bfloat16_t* res_q, __ubuf__ bfloat16_t* raw_q,
        __ubuf__ float* ss_res_slot, __ubuf__ float* ss_raw_slot) {
    constexpr unsigned QCols = 1280u;
    vector_bool m = asc_create_mask_b32(PAT_ALL);
    vector_float zero = asc_duplicate_scalar(0.f, m);

    vector_float c00 = asc_loadalign_brc_elem(comb + 0u),  c10 = asc_loadalign_brc_elem(comb + 4u);
    vector_float c20 = asc_loadalign_brc_elem(comb + 8u),  c30 = asc_loadalign_brc_elem(comb + 12u);
    vector_float c01 = asc_loadalign_brc_elem(comb + 1u),  c11 = asc_loadalign_brc_elem(comb + 5u);
    vector_float c21 = asc_loadalign_brc_elem(comb + 9u),  c31 = asc_loadalign_brc_elem(comb + 13u);
    vector_float c02 = asc_loadalign_brc_elem(comb + 2u),  c12 = asc_loadalign_brc_elem(comb + 6u);
    vector_float c22 = asc_loadalign_brc_elem(comb + 10u), c32 = asc_loadalign_brc_elem(comb + 14u);
    vector_float c03 = asc_loadalign_brc_elem(comb + 3u),  c13 = asc_loadalign_brc_elem(comb + 7u);
    vector_float c23 = asc_loadalign_brc_elem(comb + 11u), c33 = asc_loadalign_brc_elem(comb + 15u);
    vector_float ps0 = asc_loadalign_brc_elem(post + 0u),  ps1 = asc_loadalign_brc_elem(post + 1u);
    vector_float ps2 = asc_loadalign_brc_elem(post + 2u),  ps3 = asc_loadalign_brc_elem(post + 3u);
    vector_float pr0 = asc_loadalign_brc_elem(pre + 0u),   pr1 = asc_loadalign_brc_elem(pre + 1u);
    vector_float pr2 = asc_loadalign_brc_elem(pre + 2u),   pr3 = asc_loadalign_brc_elem(pre + 3u);

    vector_float ss_res_v = zero, ss_raw_v = zero;
    for (uint16_t i = 0u; i < 20u; ++i) {
        const unsigned off = static_cast<unsigned>(i) * 64u;
        vector_float h0 = load_bf16(h_q + 0u * QCols + off, m);
        vector_float h1 = load_bf16(h_q + 1u * QCols + off, m);
        vector_float h2 = load_bf16(h_q + 2u * QCols + off, m);
        vector_float h3 = load_bf16(h_q + 3u * QCols + off, m);
        vector_float x;
        if constexpr (AttnIsBf16) {
            x = load_bf16(reinterpret_cast<__ubuf__ bfloat16_t*>(attn_q) + off, m);
        } else {
            x = bf16_rne(asc_loadalign(reinterpret_cast<__ubuf__ float*>(attn_q) + off), m);
        }

        vector_float y0 = save_bf16(res_q + 0u * QCols + off,
            asc_add(asc_add(asc_add(asc_mul(h0, c00, m), asc_mul(h1, c10, m), m),
                            asc_add(asc_mul(h2, c20, m), asc_mul(h3, c30, m), m), m), asc_mul(x, ps0, m), m), m);
        vector_float y1 = save_bf16(res_q + 1u * QCols + off,
            asc_add(asc_add(asc_add(asc_mul(h0, c01, m), asc_mul(h1, c11, m), m),
                            asc_add(asc_mul(h2, c21, m), asc_mul(h3, c31, m), m), m), asc_mul(x, ps1, m), m), m);
        vector_float y2 = save_bf16(res_q + 2u * QCols + off,
            asc_add(asc_add(asc_add(asc_mul(h0, c02, m), asc_mul(h1, c12, m), m),
                            asc_add(asc_mul(h2, c22, m), asc_mul(h3, c32, m), m), m), asc_mul(x, ps2, m), m), m);
        vector_float y3 = save_bf16(res_q + 3u * QCols + off,
            asc_add(asc_add(asc_add(asc_mul(h0, c03, m), asc_mul(h1, c13, m), m),
                            asc_add(asc_mul(h2, c23, m), asc_mul(h3, c33, m), m), m), asc_mul(x, ps3, m), m), m);

        ss_res_v = asc_add(ss_res_v, asc_add(asc_add(asc_mul(y0, y0, m), asc_mul(y1, y1, m), m),
                                             asc_add(asc_mul(y2, y2, m), asc_mul(y3, y3, m), m), m), m);
        vector_float col = asc_add(asc_add(asc_mul(y0, pr0, m), asc_mul(y1, pr1, m), m),
                                   asc_add(asc_mul(y2, pr2, m), asc_mul(y3, pr3, m), m), m);
        vector_float rq = save_bf16(raw_q + off, col, m);
        ss_raw_v = asc_add(ss_raw_v, asc_mul(rq, rq, m), m);
    }
    asc_storealign_1st(ss_res_slot, asc_reduce_sum(ss_res_v, m));
    asc_storealign_1st(ss_raw_slot, asc_reduce_sum(ss_raw_v, m));
}

// Single-batch L1-resident shared-expert BF16 down-projection [160, 288] -> [rows, 5120]
// shared by Target SB MoE and Draft SB FFN (caller provides its L1 panel offset).
template<unsigned PanelOffset>
__aicore__ inline void shared_down_resident(__gm__ bfloat16_t* mid_r, __gm__ float* shared_r,
                                            unsigned rows, unsigned worker) {
    constexpr unsigned N = 5120, K = 288, M = 16, Width = 160, Step = 96;
    __cbuf__ bfloat16_t* input = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(0);
    __cbuf__ bfloat16_t* panel = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(PanelOffset);
    __ca__ bfloat16_t* lhs = (__ca__ bfloat16_t*)asc_get_phy_buf_addr(0);
    __cb__ bfloat16_t* rhs = (__cb__ bfloat16_t*)asc_get_phy_buf_addr(0);
    __cc__ float* acc = (__cc__ float*)asc_get_phy_buf_addr(0);

    asc_set_gm2l1_nz_para(1, 1, M, 0);
    asc_copy_gm2l1_nd2nz(input, mid_r, K * sizeof(bfloat16_t),
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, rows, K, 0, false);
    asc_fill_value_config padding{};
    padding.repeat = K / 16;
    padding.blk_num = M - rows;
    padding.dst_gap = rows;
    asc_fill_l1(input + rows * 16, 0u, padding);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    for (unsigned j = 0; j < 3u; ++j) {
        event_t slot = (j & 1u) ? EVENT_ID1 : EVENT_ID0;
        __ca__ bfloat16_t* a = lhs + (j & 1u) * M * Step;
        __cb__ bfloat16_t* b = rhs + (j & 1u) * Width * Step;
        if (j >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, slot);
        asc_copy_l12l0a(a, input + j * M * Step, 0, 0, 1, Step / 16, 1, 1);
        asc_copy_l12l0b(b, panel + j * Width * Step, 0, 0,
                        Width / 16, Step / 16, Width / 16, Width / 16);
        asc_sync_notify(PIPE_MTE1, PIPE_M, slot);
        asc_sync_wait(PIPE_MTE1, PIPE_M, slot);
        // Width/16 == 10 fractals -> zero asc_sync_pipe(PIPE_M) needed!
        asc_mmad(acc, a, b, M, Step, Width, asc_unit_flag_mode::DISABLE, true, false, j == 0u);
        if (j + 2u < 3u) asc_sync_notify(PIPE_M, PIPE_MTE1, slot);
    }
    asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
    asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm(shared_r + worker * Width, acc, Width, rows, N, M,
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                    asc_relu_pre_mode::NONE, false, true, false, false);
}

} // namespace dsv41
