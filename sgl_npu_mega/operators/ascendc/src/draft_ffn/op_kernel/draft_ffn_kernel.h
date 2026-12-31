#pragma once
#include "../op_host/draft_ffn_tiling.h"

// CommMode:
// 0 = Local No-Comm
// 1 = Default 8-Card 2-Phase 1-Slot Reduce-Scatter + AllGather (RS1_AG1: 175 KiB/rank/layer = 4x less UBurma traffic,
// 100% BIT-EXACT FP32, monotonic +2 epoch per call compatible with DirectReduce.windows()!)
// 2 = Fallback 8-Card Exact7 Wave 0/1 All-to-All (enabled via V41_DRAFT_TP8_EXACT7=1)
#define V41_MX_RESIDENT 1
#define V41_MX_ROUTED 1
#define V41_MX_CHAIN 1
#define V41_MX_MOE 1
#define V41_MX_FFN 1
#define V41_MX_LOCAL_OWNER 1
// W13 and W2 of a 1017 routed expert. One mixed block owns an entire
// 16x64 output, including the full reduction. No GM expansion or split-K.
#include "c_api/asc_simd.h"
#include "moe_common.h"
#include "sync_common.h"
#include "attn_common.h"

constexpr uint16_t kSyncDraftAivBar       = 4u;  // remapped off BladeRT-reserved 14
constexpr uint16_t kSyncDraftSt3To4       = 5u;  // remapped off BladeRT-reserved 14
constexpr uint16_t kSyncDraftW13DoneInter = 8u;  // remapped off BladeRT-reserved 11
constexpr uint16_t kSyncDraftSt6In        = 6u;  // remapped off BladeRT-reserved 12/28 -> 6/22
constexpr uint16_t kSyncDraftSt6Inter     = 8u;  // remapped off BladeRT-reserved 11
constexpr uint16_t kSyncDraftSt6Out       = 7u;  // remapped off BladeRT-reserved 13/29 -> 7/23
constexpr uint16_t kSyncDraftW2Done       = 5u;  // remapped off BladeRT-reserved 14

using dsv41::mx_ready;
using dsv41::mx_wait_ready;
using dsv41::mx_release;
using dsv41::mx_wait_release;

constexpr unsigned TM = 16, TN = 64, TK = 256;
constexpr unsigned AX = TM * TK, BW = TN * TK;
using MXCode = fp8_e4m3fn_t;
using MXScale = fp8_e8m0_t;

template<unsigned Bytes>
__simd_vf__ inline void decode_group(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
                                     __ubuf__ uint8_t* table) {
    vector_bool all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t lo = asc_loadalign(table);
    vector_uint8_t hi = asc_loadalign(table + 256);
    for (uint16_t i = 0; i < Bytes/256; ++i) {
        vector_uint8_t x = asc_loadalign(src + i*256);
        asc_storealign(dst + i*512, asc_gather(lo, x), all);
        asc_storealign(dst + i*512 + 256, asc_gather(hi, x), all);
    }
}

#if V41_MX_CHAIN
__simd_callee__ inline vector_float mx_bf16_rne(vector_float x, vector_bool mask) {
    return dsv41::bf16_rne(x, mask);
}

// One K256 panel of _mx_middle, before per-K32 MX8 quantization.
// The caller owns UB transfers and synchronization around this VF.
__simd_vf__ inline void mx_gated(__ubuf__ float* dst, __ubuf__ float* gate,
                                 __ubuf__ float* up, float weight) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float one = asc_duplicate_scalar(1.0f, all);
    for (uint16_t i = 0; i < 4; ++i) {
        vector_float g = mx_bf16_rne(asc_loadalign(gate + i*64), all);
        vector_float u = mx_bf16_rne(asc_loadalign(up + i*64), all);
        g = asc_min_scalar(g, 10.0f, all);
        u = asc_min_scalar(asc_max_scalar(u, -10.0f, all), 10.0f, all);
        vector_float e = asc_exp(asc_neg(g, all), all);
        vector_float sigmoid = asc_div(one, asc_add_scalar(e, 1.0f, all), all);
        vector_float act = asc_mul(asc_mul(g, sigmoid, all), u, all);
        vector_float y = asc_mul_scalar(act, weight, all);
        asc_storealign(dst + i*64, mx_bf16_rne(y, all), all);
    }
}
// One finite FP32 panel, all three UB addresses aligned to 32 bytes.
// code[256] is contiguous. scale[128] holds four pairs at offsets 0,32,64,96.
template<bool Dual>
__simd_callee__ inline void mx_encode(__ubuf__ uint16_t* rounded_out,
                                      __ubuf__ uint8_t* code, __ubuf__ uint8_t* scale,
                                      __ubuf__ float* x) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool bytes = asc_create_mask_b8(PAT_VL64);
    vector_bool pair = asc_create_mask_b8(PAT_VL2);
    vector_int32_t index = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(index);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);
    vector_uint32_t one = asc_duplicate_scalar(1u);
    vector_uint32_t sign_bit = asc_duplicate_scalar(128u);
    vector_float zero = asc_duplicate_scalar(0.0f);
    for (uint16_t i = 0; i < 4; ++i) {
        vector_float y = asc_loadalign(x + 64*i);
        vector_float mag = asc_abs(y, all);
        // Eight 8-lane maxima. Repeat each twice, so the next two blocks
        // reduce maxima 0..3 and 4..7 respectively.
        vector_float blocks = asc_reduce_max_datablock(mag, all);
        vector_float peaks = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
        peaks = asc_max_scalar(peaks, 1.e-4f, all);
        // Add a carry to the exponent iff mantissa > 0x600000 (strict).
        vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peaks),
                                            0x1fffffu, all);
        vector_uint32_t exps = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);
        asc_storealign(scale + 32*i, asc_pack_to_low(asc_pack_to_low(exps)), pair);

        // Match _store_panel: add the minimum normal only to subnormals
        // to put them on a uniform grid before rounding to nearest even.
        vector_uint32_t e = asc_gather(exps, repeat32);
        vector_uint32_t base = asc_add_scalar(e, -6u, all);
        vector_uint32_t bias = asc_shiftleft_scalar(base, 23, all);
        vector_float normal = reinterpret_cast<vector_float&>(bias);
        vector_bool low = asc_lt(mag, normal, all);
        vector_float z = asc_add(mag, asc_select(normal, zero, low), all);
        vector_uint32_t bits = reinterpret_cast<vector_uint32_t&>(z);
        vector_uint32_t odd = asc_and(asc_shiftright_scalar(bits, 20, all), one, all);
        vector_uint32_t rounded = asc_add(asc_add_scalar(bits, 0x7ffffu, all), odd, all);
#if V41_MX_MOE
        if constexpr (Dual) {
            vector_uint32_t grid = asc_and(rounded,asc_duplicate_scalar(0xfff00000u),all);
            vector_float value = asc_sub(reinterpret_cast<vector_float&>(grid),
                                         asc_select(normal,zero,low),all);
            vector_float signed_value = asc_select(asc_neg(value,all),value,asc_lt(y,zero,all));
            vector_uint32_t word = reinterpret_cast<vector_uint32_t&>(signed_value);
            // The MX8 grid already fits BF16 exactly.
            asc_storealign(rounded_out+64*i,asc_pack_to_low(asc_shiftright_scalar(word,16,all)),
                           asc_create_mask_b16(PAT_VL64));
        }
#endif
        vector_uint32_t offset = asc_select(base, asc_add_scalar(base, -1u, all), low);
        vector_uint32_t raw = asc_sub(asc_shiftright_scalar(rounded, 20, all),
                                      asc_shiftleft_scalar(offset, 3, all), all);
        vector_uint32_t input = reinterpret_cast<vector_uint32_t&>(y);
        vector_uint32_t sign = asc_and(asc_shiftright_scalar(input, 24, all), sign_bit, all);
        vector_uint32_t result = asc_or(raw, sign, all);
        asc_storealign(code + 64*i, asc_pack_to_low(asc_pack_to_low(result)), bytes);
    }
}

#if V41_MX_MOE

__simd_vf__ inline void mx_dual(__ubuf__ uint16_t* dst, __ubuf__ uint8_t* code,
                              __ubuf__ uint8_t* scale, __ubuf__ float* x) {
    mx_encode<true>(dst,code,scale,x);
}
#endif

__aicore__ inline void mx_rendezvous() { dsv41::rendezvous<11u, false>(); }

#endif

using dsv41::mx_hc_sink_mix;
#if V41_HC_SINK_DROPIN
#define mx_hc_mix mx_hc_sink_mix
#endif

// Zero lanes 32..255 of a 256-float UB panel while preserving lanes 0..31.
__simd_vf__ inline void mx_zero_tail_224(__ubuf__ float* buf) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool vl32 = asc_create_mask_b32(PAT_VL32);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float head = asc_loadalign(buf);
    asc_storealign(buf, asc_select(head, zero, vl32), all);
    for (uint16_t i = 1; i < 4; ++i) {
        asc_storealign(buf + 64 * i, zero, all);
    }
}

// One 256-wide panel per expert, plus one extra on lane e%8. Low bits
// identify the leader's dense output column. Prefix is measured in K256.
__aicore__ inline unsigned mega_prefix(unsigned e, unsigned rank) {
    return e + (e>>3) + unsigned((e&7)>rank);
}

// Fine-grained Wave 0 / Wave 1 column-striped MTE AllReduce for mega_tp8 (mega_pull_overlap.h).
// 100% layout-compatible with comm/mte/layout.h (16 lanes, 2 banks, kFlags/kSlice) and
// mega_tp8_host.cpp .
// Each lane in 0..15 owns columns [lane*320 .. (lane+1)*320 - 1] across all `rows` (6*320=1920 FP32):
// - Wave 0 (lanes 0..7): cols 0..2559 (produced by W2 TN=80 iter=0, AIC 0..31)
// - Wave 1 (lanes 8..15): cols 2560..5119 (produced by W2 TN=80 iter=1, AIC 0..31)
// Wave 0 lanes launch MTE AllReduce as soon as AIV finishes pushing W2 iter=1 into L1 ring
// (and their 4 producer AICs 4*lane..4*lane+3 finished iter=0), overlapping Wave 0 AllReduce
// with AIC iter=1 tail compute!
#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608
#endif

// Same mailbox layout as comm/mte/layout.h with 16 blocks and two banks.
// Caller drains all local producers before entering. No AIC or grid waits here.
__simd_vf__ inline void mega_sum8(__ubuf__ float* data, unsigned n) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < n / 64; ++i) {
        __ubuf__ float* p = data + 64 * i;
        vector_float acc = asc_loadalign(p);
        for (uint16_t s = 1; s < 8; ++s)
            acc = asc_add(acc, asc_loadalign(p + s * n), mask);
        asc_storealign(p, acc, mask);
    }
}

// High-bandwidth Pure TP8 routed MoE stages (mega_routed_fast.h).
// 1) Stage 3: idle AIVs (6..63) clear da[0..71] & fill dsa[0..71]=127 (0 us exposed).
// 2) Stage 5: Unified W13 TN=128 (4 tiles/panel, G=2, 6-slot branchless L1 ring,
// 4-deep AIV PIPE_MTE2 prefetch [src[4] -> 3 MB in-flight], double-buffered sb prefetch).
// 3) Stage 6: Zero-stack 1-wave mega_transition_compact writing COMPACT da[0..n_panels-1].
// 4) Stage 7: Fused K-Streaming W2 TN=80 (64 tiles = EXACT 2.0 waves on 32 AICs,
// 1 contiguous da/dsa read_l1, 4-deep AIV PIPE_MTE2 prefetch [src[4] -> 1.28 MB in-flight],
// double-buffered dsb prefetch inside p loop, panel-major coalesced across 32 AICs).

__aicore__ inline void mega_read_l1_nocache(__cbuf__ uint8_t* dst, __gm__ uint8_t* src, unsigned bytes) {
    dsv41::read_l1_nocache(dst, src, bytes);
}

__aicore__ inline void mega_read_l1_hot(__cbuf__ uint8_t* dst, __gm__ uint8_t* src, unsigned bytes) {
    dsv41::read_l1_hot(dst, src, bytes);
}

__aicore__ inline void mega_read_ub_nocache(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, unsigned bytes) {
    dsv41::read_ub_nocache(dst, src, bytes);
}

__aicore__ inline event_t mega_ev8(unsigned s) { return dsv41::ev8(s); }

// Stage 3 idle AIVs (pid 6..25, 1 AIV per tile 0..19): packs all `rows` tokens into contiguous
// 4096 B `a` + 128 B `sa` in UB and writes with ZERO L2 RMW contention (100% hidden behind AIC GEMM!).

// Single-VF register-fused SwiGLU + MX8 panel quantization (bit-exact with mx_gated + mx_quant_panel).
__simd_vf__ inline void mega_gated_quant_256(
        __ubuf__ uint8_t* code, __ubuf__ uint8_t* scale,
        __ubuf__ float* gate, __ubuf__ float* up, float weight) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool bytes = asc_create_mask_b8(PAT_VL64);
    vector_bool pair = asc_create_mask_b8(PAT_VL2);
    vector_int32_t index = asc_arange(int32_t(0));
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(index);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane, 5, all);
    vector_uint32_t one_u = asc_duplicate_scalar(1u);
    vector_uint32_t sign_bit = asc_duplicate_scalar(128u);
    vector_float one_f = asc_duplicate_scalar(1.0f, all);
    vector_float zero = asc_duplicate_scalar(0.0f);
    for (uint16_t i = 0; i < 4; ++i) {
        vector_float g = mx_bf16_rne(asc_loadalign(gate + i * 64), all);
        vector_float u = mx_bf16_rne(asc_loadalign(up + i * 64), all);
        g = asc_min_scalar(g, 10.0f, all);
        u = asc_min_scalar(asc_max_scalar(u, -10.0f, all), 10.0f, all);
        vector_float e_neg = asc_exp(asc_neg(g, all), all);
        vector_float sigmoid = asc_div(one_f, asc_add_scalar(e_neg, 1.0f, all), all);
        vector_float act = asc_mul(asc_mul(g, sigmoid, all), u, all);
        vector_float y = mx_bf16_rne(asc_mul_scalar(act, weight, all), all);

        vector_float mag = asc_abs(y, all);
        vector_float blocks = asc_reduce_max_datablock(mag, all);
        vector_float peaks = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
        peaks = asc_max_scalar(peaks, 1.e-4f, all);
        vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peaks),
                                             0x1fffffu, all);
        vector_uint32_t exps = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);
        asc_storealign(scale + 32 * i, asc_pack_to_low(asc_pack_to_low(exps)), pair);

        vector_uint32_t e = asc_gather(exps, repeat32);
        vector_uint32_t base = asc_add_scalar(e, -6u, all);
        vector_uint32_t bias = asc_shiftleft_scalar(base, 23, all);
        vector_float normal = reinterpret_cast<vector_float&>(bias);
        vector_bool low = asc_lt(mag, normal, all);
        vector_float z = asc_add(mag, asc_select(normal, zero, low), all);
        vector_uint32_t bits = reinterpret_cast<vector_uint32_t&>(z);
        vector_uint32_t odd = asc_and(asc_shiftright_scalar(bits, 20, all), one_u, all);
        vector_uint32_t rounded = asc_add(asc_add_scalar(bits, 0x7ffffu, all), odd, all);
        vector_uint32_t offset = asc_select(base, asc_add_scalar(base, -1u, all), low);
        vector_uint32_t raw_q = asc_sub(asc_shiftright_scalar(rounded, 20, all),
                                        asc_shiftleft_scalar(offset, 3, all), all);
        vector_uint32_t input = reinterpret_cast<vector_uint32_t&>(y);
        vector_uint32_t sign = asc_and(asc_shiftright_scalar(input, 24, all), sign_bit, all);
        vector_uint32_t result = asc_or(raw_q, sign, all);
        asc_storealign(code + 64 * i, asc_pack_to_low(asc_pack_to_low(result)), bytes);
    }
}

__simd_vf__ inline void mega_add_256_inplace(__ubuf__ float* dst, __ubuf__ float* extra) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < 4; ++i) {
        vector_float a = asc_loadalign(dst + i * 64);
        vector_float b = asc_loadalign(extra + i * 64);
        asc_storealign(dst + i * 64, asc_add(a, b, all), all);
    }
}

// Stage 6: Zero-stack 1-wave 64-AIV mega_transition_compact writing COMPACT da[0..n_panels-1].
// When W13 used Tail-Wave Split-K (split_k > 1), merges split partials from `tail_scratch` in UB!
// Draft Pure TP8 Optimized Routed & Shared Stages (T=1..5, E=128, K=3).
// 1. Stage 5 W13 G=1, RingSlots=12, 4x/5x Split-K (draft_v4_w13_tn128):
// Halves pipeline startup latency (8KB packed / 16KB decoded per AIV), doubles ring depth (12 slots),
// and unlocks 4x Split-K on rem==8 (0.25 wave vs 0.50 wave) + 5x Split-K on rem==4 (0.20 wave)!
// 2. Stage 6 NOTALLOC_KEEP shdown_r with Step=144 (2 K-steps instead of 3) overlapped with
// draft_transition_compact (AIV 0..29) + mx_hc_sink_mix (AIV 59..63) moved out of Stage 3!
// 3. Zero-Barrier-7 local output epilogue (draft_v4_w2_kstream_local):
// Each AIC signals its paired AIV via intra-block PIPE_FIX flag right after l0c2gm -> paired AIV
// sums down + shared_r -> out with ZERO global mx_rendezvous() Barrier 7!

// Draft Pure TP8 Routed MoE stages (T=1..5, E=128, K=3, 16 primary experts/rank = 144 panels/rank).
// Includes after mega_routed_fast.h to reuse LUT dequant, W2 K-streaming TN=80, and Wave 0/1 MTE pull.

__aicore__ inline unsigned draft_id(__gm__ int32_t* ids, unsigned slot) {
    return static_cast<unsigned>(ids[(slot / 3u) * 8u + (slot % 3u)]);
}

// Stage 6: Zero-stack 1-wave 64-AIV draft_transition_compact (K=3, max 15 slots -> 30 panels).
__aicore__ inline void draft_transition_compact(
        __gm__ float* up, __gm__ float* tail_scratch, __gm__ float* coeff,
        __gm__ uint8_t* a, __gm__ uint8_t* sa, unsigned rows, unsigned rank,
        const uint16_t* e_arr, const uint8_t* leader_arr, const uint8_t* compact_map,
        unsigned n_panels) {
    __ubuf__ float* gate = (__ubuf__ float*)asc_get_phy_buf_addr(0);
    __ubuf__ float* value = gate + 256;
    __ubuf__ uint8_t* code = (__ubuf__ uint8_t*)(value + 256);
    __ubuf__ uint8_t* scale = code + 256;
    __ubuf__ float* g_ext = (__ubuf__ float*)(scale + 256);
    __ubuf__ float* v_ext = g_ext + 256;
    const unsigned total_tiles = n_panels * 4u;
    const unsigned full_waves = total_tiles / Workers;
    const unsigned rem = total_tiles - full_waves * Workers;
    const unsigned split_k = (rem == 4u) ? 5u : ((rem > 0u && rem <= 16u) ? 2u : 1u);
    const unsigned tail_cp0 = full_waves * 8u;
    const unsigned pid = dsv41::cur_block_idx() * 2u + dsv41::cur_sub_block_id();
    unsigned job = 0;
    bool did_any = false;
    for (unsigned slot = 0; slot < 3u * rows; ++slot) {
        const unsigned e = unsigned(e_arr[slot]);
        const unsigned blocks = 1u + unsigned((e & 7u) == rank);
        const unsigned leader = unsigned(leader_arr[slot]);
        const unsigned token = slot / 3u;
        for (unsigned tile = 0; tile < blocks; ++tile) {
            if ((job & 63u) == pid) {
                if (did_any) asc_sync_pipe(PIPE_ALL);
                const unsigned src = (token * 3u * rows + leader) * 1024u + tile * 256u;
                const unsigned cpanel = unsigned(compact_map[2u * leader + tile]);
                const float weight = coeff[token * 8u + (slot % 3u)];
                asc_copy_gm2ub_align(gate, up + src, 1024);
                asc_copy_gm2ub_align(value, up + src + blocks * 256u, 1024);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
                if (split_k > 1u) {
                    const unsigned g_cp = unsigned(compact_map[2u * leader + 0u]);
                    const unsigned v_cp = unsigned(compact_map[2u * leader + (blocks - 1u)]);
                    const unsigned g_sub = (blocks == 1u) ? 0u : (tile * 2u);
                    const unsigned v_sub = (blocks == 1u) ? 2u : (tile * 2u);
                    const bool g_tail = (g_cp >= tail_cp0);
                    const bool v_tail = (v_cp >= tail_cp0);
                    if (g_tail || v_tail) {
                        for (unsigned ks = 1u; ks < split_k; ++ks) {
                            if (ks > 1u) {
                                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
                                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
                            }
                            if (g_tail) {
                                const unsigned t0 = (ks - 1u) * rem + (g_cp - tail_cp0) * 4u + g_sub;
                                asc_copy_gm2ub_align(g_ext, tail_scratch + (t0 * rows + token) * 128u, 512u);
                                asc_copy_gm2ub_align(g_ext + 128, tail_scratch + ((t0 + 1u) * rows + token) * 128u, 512u);
                            }
                            if (v_tail) {
                                const unsigned t0 = (ks - 1u) * rem + (v_cp - tail_cp0) * 4u + v_sub;
                                asc_copy_gm2ub_align(v_ext, tail_scratch + (t0 * rows + token) * 128u, 512u);
                                asc_copy_gm2ub_align(v_ext + 128, tail_scratch + ((t0 + 1u) * rows + token) * 128u, 512u);
                            }
                            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
                            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
                            if (g_tail) mega_add_256_inplace(gate, g_ext);
                            if (v_tail) mega_add_256_inplace(value, v_ext);
                            asc_sync_pipe(PIPE_V);
                        }
                    }
                }
                mega_gated_quant_256(code, scale, gate, value, weight);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
                asc_copy_ub2gm_align(a + cpanel * 4096u + token * 32u, code, 8, 32,
                                     asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 512, 32);
                asc_copy_ub2gm_align(sa + cpanel * 128u + token * 2u, scale, 4, 2,
                                     asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 32, 32);
                did_any = true;
            }
            ++job;
        }
    }
    asc_sync_pipe(PIPE_ALL);
}

// Build routing plan for Draft E=128, K=3 (max 15 slots, max 30 panels).

// Add 80-float tiles across `rows` tokens (64 + 16 lanes per row).
__simd_vf__ inline void draft_v7_sum80_rows(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b,
                                            unsigned rows) {
    vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    vector_bool m16 = asc_create_mask_b32(PAT_VL16);
    for (uint16_t r = 0; r < static_cast<uint16_t>(rows); ++r) {
        const uint16_t off = r * 80u;
        asc_storealign(dst + off, asc_add(asc_loadalign(a + off), asc_loadalign(b + off), m64), m64);
        asc_storealign(dst + off + 64u, asc_add(asc_loadalign(a + off + 64u), asc_loadalign(b + off + 64u), m16), m16);
    }
}

// 2-Phase 1-Slot Reduce-Scatter + AllGather (RS1_AG1) for Pure TP8 Draft FFN (draft_tp8_v9).
// 100% layout-compatible with comm/mte/layout.h (16 lanes, 2 banks, kFlags/kSlice) and
// DirectReduce.windows() .
// Phase 2 (AG1, 14 non-owner lanes x 1 owner) = 87.5 KiB + 14 remote flag writes.
// Total = 175 KiB/rank/layer (4.0x less payload, 4.0x fewer remote flags),
// 100.000% BIT-EXACT FP32 (exact 0..7 mega_sum8 accumulation order)!
// Monotonic epoch safety across 200+ continuous rounds (interleaved with DirectReduce):
// - Each call advances self[lane].epoch by +2 (epoch1 = old+1 on bank1, epoch2 = old+2 on bank2).
// - bank1 is completely consumed by owner before epoch2 is signaled -> ZERO bank overwrite hazard!
__simd_vf__ inline void draft_rs_sum2_fp32(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b,
                                           unsigned n) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    const uint16_t vecs = static_cast<uint16_t>(n >> 6);
    for (uint16_t i = 0; i < vecs; ++i) {
        asc_storealign(dst + 64 * i, asc_add(asc_loadalign(a + 64 * i), asc_loadalign(b + 64 * i), mask), mask);
    }
}

// ============================================================================
// P2 v3 Full-Pipeline Block & Pipe Concurrency Optimizer (dav-3510):
// 1. Stage 1 All-64-AIV Column-Stationary mHC + Stage-1 da/dsa Clear:
//    - pid 0..39 load FN rows 0..15 (32 KiB) ONCE across all `rows` tokens (5x less FN HBM traffic!)
//      and keep `z_raw` + `norm_ub` resident in high UB [184..186 KiB) across the 0.15us AIV-only barrier!
//    - pid 40..63 clear da/dsa (UB[0..4.35 KiB)) in parallel with loading & projecting FN rows 16..23!
//    - AIC 0..21 stream full-5120 gate||shup_r continuously across Stages 1+2 with ZERO barrier stall!
// 2. Stage 2 Direct a/sa Pack + Spatial Sinkhorn Overlap:
//    - pid 0..39 (block_idx < 20) consume UB-resident `z_raw` + `norm_ub` and 1,280 B L2 `raw_ss_scratch`,
//      writing `x`, `xq`, `a + pid*2048`, and `sa + pid*64` directly in Stage 2 (eliminating `scratch` and
//      Stage 3 `pack_a_sa` completely!).
//    - pid 58..58+rows-1 (block_idx >= 29) run 20-round Sinkhorn uninterrupted across Stages 2+3+4!
// 3. Fused Stage 3 + Stage 4:
//    - Idle AIC 22..31 preload `a` & `sa` at t=0 of Stage 3; busy AIC 0..21 preload `a` & `sa` at t=9
//      (MTE1->MTE2 EVENT_ID7 fence) overlapped with step-9 MMAD, l0c2gm, and Stage 4 gate_select!
//    - AIC wakes preloaded-bias `draft_gate_select` + `mx_shared_act_tp8_at<6>` via inter(8)->intra(14/30)!
// 4. Stage 5->6: Tail-idle AICs preload Cold-HBM `shdown_r` (90 KiB/AIC) during W13's tail wave
//    + 1-way AIC PIPE_FIX -> AIV broadcast (eliminating Barrier 5)!
// 5. Stage 6->7: All 64 AIVs pre-prime `lut` + 7 panels (2.24 MiB Cold HBM) of W2 `db` on PIPE_MTE2
//    during Stage 6 behind `shdown_r` + non-draining Barrier 6!
// 6. Stage 7+8: 14-slot (280 KiB) L1 W2 ring + Wave-0 / Wave-1 PIPE_FIX -> inter(10/9) -> intra(14)
//    handoff so lanes 0..7 execute `RS1_AG1` IN PARALLEL WITH Wave 1 W2 Cube (eliminating Barrier 7)!
// ============================================================================

namespace draft_pipe_ub {
constexpr unsigned kZRawOff = 188416u; // 184.0 KiB (up to 6 * 128 BF16 = 1,536 B)
constexpr unsigned kNormOff = 189952u; // 185.5 KiB (128 FP32 = 512 B)
static_assert(kNormOff + 512u <= 192u * 1024u);
} // namespace draft_pipe_ub

__aicore__ inline void draft_pipe_aiv_only_barrier() {
    if ASC_IS_AIV {
        asc_sync_pipe(PIPE_ALL);
        asc_sync_inter_arrive(PIPE_MTE3, kSyncDraftAivBar);
        asc_sync_inter_wait(PIPE_S, kSyncDraftAivBar);
    }
}

__aicore__ inline void draft_pipe_aiv_barrier_no_aic_stall() { dsv41::aiv_barrier_no_aic_stall<11u, true>(); }

__aicore__ inline void draft_pipe_stage2_to_3_sync_col40() { dsv41::stage2_to_3_sync_col40(); }

__aicore__ inline void draft_pipe_stage6_to_7_sync_no_aiv_mte2_stall() {
    if ASC_IS_AIV {
        asc_sync_intra_arrive(PIPE_MTE3, kSyncDraftSt6In);
        asc_sync_intra_wait(PIPE_S, kSyncDraftSt6Out);
    }
    if ASC_IS_AIC {
        asc_sync_pipe(PIPE_ALL);
        asc_sync_intra_wait(PIPE_S, kSyncDraftSt6In);
        asc_sync_intra_wait(PIPE_S, static_cast<uint16_t>(kSyncDraftSt6In + 16u));
        asc_sync_inter_arrive(PIPE_FIX, kSyncDraftSt6Inter);
        asc_sync_inter_wait(PIPE_S, kSyncDraftSt6Inter);
        asc_sync_intra_arrive(PIPE_S, kSyncDraftSt6Out);
        asc_sync_intra_arrive(PIPE_S, static_cast<uint16_t>(kSyncDraftSt6Out + 16u));
    }
}

__aicore__ inline void draft_pipe_hc_partials_all64(
        __gm__ bfloat16_t* h, __gm__ float* attn,
        __gm__ float* post, __gm__ float* comb, __gm__ float* pre, __gm__ float* fn,
        __gm__ float* norm, __gm__ bfloat16_t* res, __gm__ bfloat16_t* raw,
        __gm__ float* tmp, __gm__ float* raw_ss_scratch,
        __gm__ uint8_t* da, __gm__ uint8_t* dsa, unsigned rows) {
    constexpr unsigned D = 5120, Tile = 128, Parts = D / Tile; // 40
    constexpr unsigned KChunk8 = 8;
    constexpr unsigned FnSlices8 = KChunk8 * 4;                // 32
    constexpr unsigned FnBufBytes8 = FnSlices8 * Tile * 4;     // 16,384 B
    constexpr auto load = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto load_fn = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    constexpr auto store = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

    const unsigned pid = dsv41::cur_block_idx() * 2u + dsv41::cur_sub_block_id();

    if (pid < Parts) {
        const unsigned col = pid * Tile;
        __ubuf__ uint8_t* base = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __ubuf__ bfloat16_t* in_h   = (__ubuf__ bfloat16_t*)(base + 0);       // 6,144 B
        __ubuf__ bfloat16_t* y_res  = (__ubuf__ bfloat16_t*)(base + 6144);    // 6,144 B
        __ubuf__ float*      y_fp32 = (__ubuf__ float*)(base + 12288);        // 12,288 B
        __ubuf__ float*      in_x   = (__ubuf__ float*)(base + 24576);        // 3,072 B
        __ubuf__ float*      p_all  = (__ubuf__ float*)(base + 27648);        // 256 B
        __ubuf__ float*      c_all  = (__ubuf__ float*)(base + 27904);        // 512 B
        __ubuf__ float*      r_all  = (__ubuf__ float*)(base + 28416);        // 256 B
        __ubuf__ float*      sums   = (__ubuf__ float*)(base + 28672);        // 1,536 B
        __ubuf__ float*      ss_pkt = (__ubuf__ float*)(base + 30208);        // 256 B
        __ubuf__ float* w_buf[2] = {
            (__ubuf__ float*)(base + 30464),
            (__ubuf__ float*)(base + 30464 + FnBufBytes8),
        };
        __ubuf__ bfloat16_t* z_raw   = (__ubuf__ bfloat16_t*)(base + draft_pipe_ub::kZRawOff);
        __ubuf__ float*      norm_ub = (__ubuf__ float*)(base + draft_pipe_ub::kNormOff);

        asc_copy_gm2ub_align(in_h, h + col, rows * 4u, Tile * 2u, 0, 0, false, load, D * 2u, Tile * 2u);
        asc_copy_gm2ub_align(in_x, attn + col, rows, Tile * 4u, 0, 0, false, load, D * 4u, Tile * 4u);
        asc_copy_gm2ub_align(p_all, post, rows * 16u);
        asc_copy_gm2ub_align(c_all, comb, rows * 64u);
        asc_copy_gm2ub_align(r_all, pre, rows * 16u);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);

        asc_copy_gm2ub_align(w_buf[0], fn + 0u * FnSlices8 * D + col,
                             FnSlices8, Tile * 4u, 0, 0, false, load_fn, D * 4u, Tile * 4u);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_copy_gm2ub_align(w_buf[1], fn + 1u * FnSlices8 * D + col,
                             FnSlices8, Tile * 4u, 0, 0, false, load_fn, D * 4u, Tile * 4u);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_copy_gm2ub_align(norm_ub, norm + col, Tile * 4u);

        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
        dsv41::hc_expand_and_ss_vf<0u>(in_h, in_x, p_all, c_all, r_all,
                                        y_res, y_fp32, z_raw, sums, ss_pkt, static_cast<uint16_t>(rows));

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
        asc_copy_ub2gm_align(res + col, y_res, rows * 4u, Tile * 2u, store, D * 2u, Tile * 2u);
        asc_copy_ub2gm_align(raw + col, z_raw, rows, Tile * 2u, store, D * 2u, Tile * 2u);
        asc_copy_ub2gm_align(raw_ss_scratch + pid * 8u, ss_pkt, 32u);
        for (unsigned r = 0; r < rows; ++r) {
            asc_copy_ub2gm_align(tmp + (r * Parts + pid) * 32u + 24u, sums + r * 64u + 24u, 32u);
        }

        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        dsv41::hc_project_fn_vf<KChunk8, 0u>(y_fp32, w_buf[0], sums, 0u, static_cast<uint16_t>(rows));
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
        dsv41::hc_project_fn_vf<KChunk8, 0u>(y_fp32, w_buf[1], sums, 8u, static_cast<uint16_t>(rows));

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
        for (unsigned r = 0; r < rows; ++r) {
            asc_copy_ub2gm_align(tmp + (r * Parts + pid) * 32u, sums + r * 64u, 64u);
        }
    } else {
        // pid in [40, 64): Clear da/dsa in UB[0..4.35 KiB) || load & project FN rows 16..23 in UB[8..89 KiB)!
        const unsigned w = pid - Parts; // 0..23
        const unsigned max_panels = rows * 6u;
        __ubuf__ uint8_t* zbuf = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __ubuf__ uint8_t* sbuf = zbuf + 4096u;
        dsv41::fill_zbuf_vf(zbuf, sbuf);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
        for (unsigned p = w; p < max_panels; p += 24u) {
            asc_copy_ub2gm_align(da + p * 4096u, zbuf, 4096u);
            asc_copy_ub2gm_align(dsa + p * 128u, sbuf, 128u);
        }

        const unsigned n_cols = (w < 16u) ? 2u : 1u;
        constexpr unsigned BankBase = 8192u;
        constexpr unsigned BankStride = 40960u;
        __ubuf__ uint8_t* ubase = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(BankBase);
        __ubuf__ float* p_all = (__ubuf__ float*)(ubase + 2u * BankStride);
        __ubuf__ float* c_all = (__ubuf__ float*)(ubase + 2u * BankStride + 256u);

        asc_copy_gm2ub_align(p_all, post, rows * 16u);
        asc_copy_gm2ub_align(c_all, comb, rows * 64u);

        for (unsigned it = 0; it < n_cols; ++it) {
            const unsigned col_id = (it == 0u) ? w : (24u + w);
            const unsigned col = col_id * Tile;
            __ubuf__ uint8_t* bptr = ubase + it * BankStride;
            __ubuf__ bfloat16_t* in_h = (__ubuf__ bfloat16_t*)(bptr + 0);
            __ubuf__ float*      in_x = (__ubuf__ float*)(bptr + 6144);
            __ubuf__ float*      fn_w = (__ubuf__ float*)(bptr + 9216);
            const event_t ev_in = it ? EVENT_ID3 : EVENT_ID2;
            const event_t ev_fn = it ? EVENT_ID1 : EVENT_ID0;

            asc_copy_gm2ub_align(in_h, h + col, rows * 4u, Tile * 2u, 0, 0, false, load, D * 2u, Tile * 2u);
            asc_copy_gm2ub_align(in_x, attn + col, rows, Tile * 4u, 0, 0, false, load, D * 4u, Tile * 4u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev_in);

            asc_copy_gm2ub_align(fn_w, fn + 2u * FnSlices8 * D + col,
                                 FnSlices8, Tile * 4u, 0, 0, false, load_fn, D * 4u, Tile * 4u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev_fn);
        }

        for (unsigned it = 0; it < n_cols; ++it) {
            const unsigned col_id = (it == 0u) ? w : (24u + w);
            __ubuf__ uint8_t* bptr = ubase + it * BankStride;
            __ubuf__ bfloat16_t* in_h   = (__ubuf__ bfloat16_t*)(bptr + 0);
            __ubuf__ float*      in_x   = (__ubuf__ float*)(bptr + 6144);
            __ubuf__ float*      fn_w   = (__ubuf__ float*)(bptr + 9216);
            __ubuf__ float*      y_fp32 = (__ubuf__ float*)(bptr + 25600);
            __ubuf__ float*      sums   = (__ubuf__ float*)(bptr + 37888);
            const event_t ev_in  = it ? EVENT_ID3 : EVENT_ID2;
            const event_t ev_fn  = it ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_out = it ? EVENT_ID6 : EVENT_ID5;

            asc_sync_wait(PIPE_MTE2, PIPE_V, ev_in);
            dsv41::hc_expand_yonly_vf<0u>(in_h, in_x, p_all, c_all, y_fp32, static_cast<uint16_t>(rows));
            asc_sync_wait(PIPE_MTE2, PIPE_V, ev_fn);
            dsv41::hc_project_fn_vf<KChunk8, 0u>(y_fp32, fn_w, sums, 16u, static_cast<uint16_t>(rows));

            asc_sync_notify(PIPE_V, PIPE_MTE3, ev_out);
            asc_sync_wait(PIPE_V, PIPE_MTE3, ev_out);
            for (unsigned r = 0; r < rows; ++r) {
                asc_copy_ub2gm_align(tmp + (r * Parts + col_id) * 32u + 16u, sums + r * 64u + 16u, 32u);
            }
        }
    }
}

__aicore__ inline void draft_pipe_hc_norm_quant_pack_col40(
        __gm__ float* raw_ss_scratch,
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* xq,
        __gm__ uint8_t* a, __gm__ uint8_t* sa, unsigned rows, float rms) {
    constexpr unsigned D = 5120, Tile = 128, Parts = D / Tile; // 40
    constexpr auto store = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;

    const unsigned pid = dsv41::cur_block_idx() * 2u + dsv41::cur_sub_block_id();
    if (pid >= Parts) return;
    const unsigned col = pid * Tile;

    __ubuf__ uint8_t* base = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
    __ubuf__ float*      ss_all   = (__ubuf__ float*)(base + 0);          // 1,536 B
    __ubuf__ bfloat16_t* x_ub     = (__ubuf__ bfloat16_t*)(base + 1536);  // 1,536 B
    __ubuf__ uint16_t*   xq_ub    = (__ubuf__ uint16_t*)(base + 3072);    // 1,536 B
    __ubuf__ uint8_t*    out_a    = (__ubuf__ uint8_t*)(base + 4608);     // 2,048 B
    __ubuf__ uint8_t*    out_sa   = (__ubuf__ uint8_t*)(base + 6656);     // 256 B
    __ubuf__ uint8_t*    in_scale = (__ubuf__ uint8_t*)(base + 6912);     // 512 B

    __ubuf__ bfloat16_t* z_raw   = (__ubuf__ bfloat16_t*)(base + draft_pipe_ub::kZRawOff);
    __ubuf__ float*      norm_ub = (__ubuf__ float*)(base + draft_pipe_ub::kNormOff);

    asc_copy_gm2ub_align(ss_all, raw_ss_scratch, Parts * 8u * sizeof(float));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);

    dsv41::hc_norm_quant_col40_vf<0u, true>(x_ub, xq_ub, out_a, in_scale, z_raw, norm_ub, ss_all, rms, static_cast<uint16_t>(rows));
    asc_sync_pipe(PIPE_V);
    dsv41::hc_pack_sa_half_vf((__ubuf__ uint32_t*)out_sa, (__ubuf__ uint32_t*)in_scale);

    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_copy_ub2gm_align(x + col, x_ub, rows, Tile * 2u, store, D * 2u, Tile * 2u);
    asc_copy_ub2gm_align((__gm__ uint16_t*)(xq + col), xq_ub, rows, Tile * 2u, store, D * 2u, Tile * 2u);
    asc_copy_ub2gm_align(a + pid * 2048u, out_a, 2048u);
    asc_copy_ub2gm_align(sa + pid * 64u, out_sa, 64u);
}

__aicore__ inline void draft_pipe_preload_gate_and_shup_full(
        __gm__ bfloat16_t* gate, __gm__ bfloat16_t* shup_r) {
    constexpr unsigned K = 5120, M = 16, Width = 32;
    const unsigned blk = dsv41::cur_block_idx();
    if (blk < 22u) {
        const bool is_gate = (blk < 4u);
        const unsigned worker = is_gate ? blk : (blk - 4u);
        __gm__ bfloat16_t* w_ptr = is_gate ? gate : shup_r;
        __cbuf__ bfloat16_t* input = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(0);
        __cbuf__ bfloat16_t* panel = input + M * K;
        asc_set_gm2l1_nz_para(1, 1, Width, 0);
        asc_copy_gm2l1_nd2nz(panel, w_ptr + worker * Width * K,
                             K * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP,
                             Width, K, 0, false);
    }
}

constexpr unsigned kDraftP2ShdownL1Off = 420u * 1024u; // 430,080 B (+ 92,160 B = 522,240 <= 512 KiB)

__aicore__ inline void draft_pipe_preload_a_sa_shdown_l1(
        __gm__ uint8_t* a, __gm__ uint8_t* sa, __gm__ bfloat16_t* shdown_r) {
    constexpr unsigned ShK = 288u, ShW = 160u;
    const unsigned blk = dsv41::cur_block_idx();
    __cbuf__ uint8_t* x_l1 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
    __cbuf__ uint8_t* xs_l1 = x_l1 + AX * (5120u / TK);
    mega_read_l1_hot(x_l1, a, AX * (5120u / TK));
    mega_read_l1_hot(xs_l1, sa, AX * (5120u / TK) / 32u);
    __cbuf__ bfloat16_t* sh_panel = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(kDraftP2ShdownL1Off);
    asc_set_gm2l1_nz_para(1, 1, ShW, 0);
    asc_copy_gm2l1_nd2nz(sh_panel, shdown_r + blk * ShW * ShK, ShK * sizeof(bfloat16_t),
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, ShW, ShK, 0, false);
}

__aicore__ inline void draft_pipe_gate_shup_and_preload_a_sa(
        __gm__ bfloat16_t* x, __gm__ float* logits,
        __gm__ bfloat16_t* xq, __gm__ float* shared_up_r,
        __gm__ uint8_t* a, __gm__ uint8_t* sa, __gm__ bfloat16_t* shdown_r, unsigned rows) {
    constexpr unsigned K = 5120, M = 16, Width = 32, Step = 512, KSteps = K / Step;
    const unsigned blk = dsv41::cur_block_idx();
    if (blk < 22u) {
        const bool is_gate = (blk < 4u);
        const unsigned worker = is_gate ? blk : (blk - 4u);
        const unsigned N = is_gate ? 128u : 576u;
        __gm__ bfloat16_t* in_ptr = is_gate ? x : xq;
        __gm__ float* out_ptr = is_gate ? logits : shared_up_r;

        __cbuf__ bfloat16_t* input = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(0);
        __cbuf__ bfloat16_t* panel = input + M * K;
        __ca__ bfloat16_t* lhs = (__ca__ bfloat16_t*)asc_get_phy_buf_addr(0);
        __cb__ bfloat16_t* rhs = (__cb__ bfloat16_t*)asc_get_phy_buf_addr(0);
        __cc__ float* acc = (__cc__ float*)asc_get_phy_buf_addr(0);

        asc_set_gm2l1_nz_para(1, 1, M, 0);
        asc_copy_gm2l1_nd2nz(input, in_ptr, K * sizeof(bfloat16_t),
                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, rows, K, 0, false);
        asc_fill_value_config padding{};
        padding.repeat = K / 16;
        padding.blk_num = M - rows;
        padding.dst_gap = rows;
        asc_fill_l1(input + rows * 16, 0u, padding);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        for (unsigned t = 0; t < KSteps; ++t) {
            event_t slot = (t & 1u) ? EVENT_ID1 : EVENT_ID0;
            __ca__ bfloat16_t* la = lhs + (t & 1u) * M * Step;
            __cb__ bfloat16_t* rb = rhs + (t & 1u) * Width * Step;
            if (t >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, slot);
            asc_copy_l12l0a(la, input + t * M * Step, 0, 0, 1, Step / 16, 1, 1);
            asc_copy_l12l0b(rb, panel + t * Width * Step, 0, 0,
                            Width / 16, Step / 16, Width / 16, Width / 16);
            if (t + 1u == KSteps) {
                // Stage-2 already wrote a & sa! Fence MTE1->MTE2 and stream a & sa into L1[0..82.5 KiB) right now!
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                draft_pipe_preload_a_sa_shdown_l1(a, sa, shdown_r);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, slot);
            asc_sync_wait(PIPE_MTE1, PIPE_M, slot);
            if (t) asc_sync_pipe(PIPE_M);
            asc_mmad(acc, la, rb, M, Step, Width, asc_unit_flag_mode::DISABLE, true, false, t == 0u);
            if (t + 2u < KSteps) asc_sync_notify(PIPE_M, PIPE_MTE1, slot);
        }

        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm(out_ptr + worker * Width, acc, Width, rows, N, M,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                        asc_relu_pre_mode::NONE, false, true, false, false);
        asc_sync_pipe(PIPE_FIX);
    } else {
        // Idle AIC 22..31 preload a & sa immediately at t=0 of Stage 3!
        draft_pipe_preload_a_sa_shdown_l1(a, sa, shdown_r);
    }
    asc_sync_inter_arrive(PIPE_FIX, 8);
    asc_sync_inter_wait(PIPE_S, 8);
    if (blk < 15u) {
        asc_sync_intra_arrive(PIPE_S, kSyncDraftSt3To4);
    }
}

__aicore__ inline void draft_pipe_gate_select_preloaded_bias(
        __gm__ float* logits, __ubuf__ float* b_preloaded,
        __gm__ int32_t* ids, __gm__ float* coeff,
        unsigned token, float temp, float scale) {
    __ubuf__ float* z = (__ubuf__ float*)asc_get_phy_buf_addr(0);
    __ubuf__ float* raw = b_preloaded + 128;
    __ubuf__ float* scores = raw + 128;
    __ubuf__ int32_t* out = (__ubuf__ int32_t*)(scores + 128);
    __ubuf__ float* weight = (__ubuf__ float*)(out + 64);
    asc_copy_gm2ub_align(z, logits + token * 128u, 512u);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
    dsv41::gate_scores_vf<128u>(raw, scores, z, b_preloaded, temp);
    asc_sync_pipe(PIPE_V);
    dsv41::gate_pick_128_vf(out, weight, raw, scores, scale);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_copy_ub2gm_align(ids + token * 8u, out, 32u);
    asc_copy_ub2gm_align(coeff + token * 8u, weight, 32u);
}

__aicore__ inline void draft_pipe_shared_act_job(
        __gm__ float* up_r, __gm__ bfloat16_t* mid_r, unsigned j) {
    __ubuf__ float* g = (__ubuf__ float*)asc_get_phy_buf_addr(0);
    __ubuf__ float* v = g + 256;
    __ubuf__ float* act = v + 256;
    __ubuf__ uint8_t* code = (__ubuf__ uint8_t*)(act + 256);
    __ubuf__ uint16_t* rounded = (__ubuf__ uint16_t*)(code + 384);
    const unsigned token = j >> 1u;
    if ((j & 1u) == 0u) {
        const unsigned pos = token * 576u;
        asc_copy_gm2ub_align(g, up_r + pos, 1024u);
        asc_copy_gm2ub_align(v, up_r + pos + 288u, 1024u);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
        mx_gated(act, g, v, 1.f);
        asc_sync_pipe(PIPE_V);
        mx_dual(rounded, code, code + 256, act);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_copy_ub2gm_align((__gm__ uint16_t*)(mid_r + token * 288u), rounded, 512u);
    } else {
        const unsigned pos = token * 576u + 256u;
        asc_copy_gm2ub_align(g, up_r + pos, 128u);
        asc_copy_gm2ub_align(v, up_r + pos + 288u, 128u);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
        mx_zero_tail_224(g);
        mx_zero_tail_224(v);
        asc_sync_pipe(PIPE_V);
        mx_gated(act, g, v, 1.f);
        asc_sync_pipe(PIPE_V);
        mx_dual(rounded, code, code + 256, act);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_copy_ub2gm_align((__gm__ uint16_t*)(mid_r + token * 288u + 256u), rounded, 64u);
    }
}

__aicore__ inline void draft_pipe_w13_tn128_and_broadcast(
        __gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ uint8_t* sa, __gm__ uint8_t* sb,
        __gm__ float* coeff, __gm__ float* up, __gm__ float* tail_scratch, unsigned rows,
        const uint16_t* b128_base, const uint16_t* up128_base, unsigned n_units) {
    constexpr unsigned TN128 = 128, K = 5120, Steps = K / TK;
    constexpr unsigned G = 2, Groups = Steps / G;
    constexpr unsigned RingSlots = 4; // 4 * 64 KiB = 256 KiB [128..384 KiB), preserving shdown_r at [420..510 KiB)!
    constexpr unsigned BW128 = TN128 * TK;
    constexpr unsigned GroupL1 = G * BW128;
    constexpr unsigned Bytes = G * BW128 / 4;
    constexpr unsigned WsBytes = BW128 * Steps / 32;
    constexpr unsigned BOffset = 128 * 1024;

    const unsigned total_tiles = n_units * 4u;
    const unsigned full_waves = total_tiles / Workers;
    const unsigned rem = total_tiles - full_waves * Workers;
    const unsigned split_k = (rem == 4u) ? 5u : ((rem > 0u && rem <= 16u) ? 2u : 1u);
    const unsigned block = dsv41::cur_block_idx();
    const bool has_tail = (block < rem * split_k);
    const unsigned rounds = full_waves + (has_tail ? 1u : 0u);

    const unsigned tail_tile_in = has_tail ? (block % rem) : 0u;
    const unsigned tail_ks = has_tail ? (block / rem) : 0u;
    const unsigned tail_tile = full_waves * Workers + tail_tile_in;
    const unsigned tail_g_count = Groups / split_k;
    const unsigned tail_g_begin = tail_ks * tail_g_count;
    const unsigned total_groups = full_waves * Groups + (has_tail ? tail_g_count : 0u);
    const unsigned total_steps = total_groups * G;
    __cbuf__ uint8_t* w_ring = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(BOffset);

    if ASC_IS_AIV {
        if (rounds > 0u) {
            __ubuf__ uint8_t* lut = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
            __ubuf__ uint8_t* src = lut + 512;
            __ubuf__ uint8_t* expanded = src + 6 * Bytes;
            const unsigned lane = dsv41::cur_sub_block_id();
            // lut (512 B) was pre-issued before draft_build_plan!
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);

            auto issue_load = [&](unsigned idx, unsigned s6) __aicore__ {
                unsigned tile, gg;
                if (idx < full_waves * Groups) {
                    const unsigned it = idx / Groups;
                    gg = idx - it * Groups;
                    tile = block + it * Workers;
                } else {
                    gg = tail_g_begin + (idx - full_waves * Groups);
                    tile = tail_tile;
                }
                const unsigned panel = unsigned(b128_base[tile >> 2]) + (tile & 3u);
                const unsigned offset = (gg * 2u + lane) * Bytes;
                mega_read_ub_nocache(src + s6 * Bytes, b + panel * (BW128 * Steps / 2) + offset, Bytes);
                asc_sync_notify(PIPE_MTE2, PIPE_V, mega_ev8(s6));
            };

            const unsigned prime = (total_groups < 5u) ? total_groups : 5u;
            for (unsigned k = 0; k < prime; ++k) issue_load(k, k);

            unsigned slot = 0, s6 = 0, pf_s6 = prime;
            for (unsigned index = 0; index < total_groups; ++index) {
                if (index + 5u < total_groups) {
                    if (index >= 1u) asc_sync_wait(PIPE_V, PIPE_MTE2, mega_ev8(pf_s6));
                    issue_load(index + 5u, pf_s6);
                    pf_s6 = (pf_s6 + 1u == 6u) ? 0u : (pf_s6 + 1u);
                }
                const unsigned es = index & 1u;
                event_t ev_e = es ? EVENT_ID5 : EVENT_ID4;
                asc_sync_wait(PIPE_MTE2, PIPE_V, mega_ev8(s6));
                if (index >= 2u) asc_sync_wait(PIPE_MTE3, PIPE_V, ev_e);
                decode_group<Bytes>(expanded + es * 2 * Bytes, src + s6 * Bytes, lut);
                if (index + 6u < total_groups) asc_sync_notify(PIPE_V, PIPE_MTE2, mega_ev8(s6));
                asc_sync_notify(PIPE_V, PIPE_MTE3, ev_e);
                asc_sync_wait(PIPE_V, PIPE_MTE3, ev_e);
                if (index >= RingSlots) mx_wait_release();
                asc_copy_ub2l1(w_ring + slot * GroupL1 + lane * 2 * Bytes, expanded + es * 2 * Bytes, 2 * Bytes);
                if (index + 2u < total_groups) asc_sync_notify(PIPE_MTE3, PIPE_V, ev_e);
                mx_ready(0);
                slot = (slot + 1u == RingSlots) ? 0u : (slot + 1u);
                s6 = (s6 + 1u == 6u) ? 0u : (s6 + 1u);
            }
        } else {
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
        }
        // Invalidate coeff DCache lines in W13 AIV tail shadow while AIC finishes final MMADs + l0c2gm!
        for (unsigned r = 0; r < rows; ++r) {
            asc_dcci_single((__gm__ void*)(coeff + 8 * r));
        }
        asc_sync_pipe(PIPE_ALL);
        asc_sync_intra_wait(PIPE_S, 15);
    }

    if ASC_IS_AIC {
        if (rounds > 0u) {
            __cbuf__ uint8_t* x_l1 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
            __cbuf__ uint8_t* xs_l1 = x_l1 + AX * Steps;
            __cbuf__ uint8_t* ws_base = xs_l1 + AX * Steps / 32;
            __ca__ MXCode* lhs = (__ca__ MXCode*)asc_get_phy_buf_addr(0);
            __cb__ MXCode* rhs = (__cb__ MXCode*)asc_get_phy_buf_addr(0);
            __cc__ float* c_base = (__cc__ float*)asc_get_phy_buf_addr(0);

            auto load_sb = [&](unsigned it) __aicore__ {
                const bool tail_it = (it == full_waves);
                const unsigned tl = tail_it ? tail_tile : (block + it * Workers);
                const unsigned panel = unsigned(b128_base[tl >> 2]) + (tl & 3u);
                const unsigned off = tail_it ? (tail_g_begin * G * (BW128 / 32)) : 0u;
                const unsigned sz = tail_it ? (tail_g_count * G * (BW128 / 32)) : WsBytes;
                mega_read_l1_nocache(ws_base + (it & 1u) * WsBytes + off, sb + panel * WsBytes + off, sz);
            };
            load_sb(0u);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            if (rounds > 1u) {
                load_sb(1u);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            }

            unsigned slot = 0, g_idx = 0, gt = 0;
            for (unsigned iter = 0; iter < rounds; ++iter) {
                const bool is_tail = (iter == full_waves);
                const unsigned tile = is_tail ? tail_tile : (block + iter * Workers);
                const unsigned out_tile = unsigned(up128_base[tile >> 2]) + (tile & 3u);
                const unsigned g_begin = is_tail ? tail_g_begin : 0u;
                const unsigned g_count = is_tail ? tail_g_count : Groups;
                const unsigned sb_bank = iter & 1u;
                event_t cur_ev = sb_bank ? EVENT_ID3 : EVENT_ID2;
                event_t fix_ev = sb_bank ? EVENT_ID5 : EVENT_ID4;
                event_t m2f_ev = sb_bank ? EVENT_ID7 : EVENT_ID6;
                __cbuf__ uint8_t* ws_l1 = ws_base + sb_bank * WsBytes;
                __cc__ float* c = c_base + sb_bank * 2048u;

                if (iter >= 2u) {
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, cur_ev);
                    load_sb(iter);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, cur_ev);
                }
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, cur_ev);
                if (iter >= 2u) asc_sync_wait(PIPE_FIX, PIPE_M, fix_ev);

                for (unsigned lg = 0; lg < g_count; ++lg) {
                    const unsigned gg = g_begin + lg;
                    mx_wait_ready(0);
                    __cbuf__ uint8_t* w_l1 = w_ring + slot * GroupL1;
                    for (unsigned j = 0; j < G; ++j) {
                        const unsigned t = gg * G + j;
                        const unsigned lt = lg * G + j;
                        event_t ev = (gt & 1u) ? EVENT_ID1 : EVENT_ID0;
                        __ca__ MXCode* l = lhs + (gt & 1u) * AX;
                        __cb__ MXCode* r = rhs + (gt & 1u) * BW128;
                        if (gt >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
                        asc_copy_l12l0a(l, (__cbuf__ MXCode*)(x_l1 + t * AX), 0, 0, 1, TK / 32, 1, 1);
                        asc_copy_l12l0a_mx((uint64_t)l / 16, (__cbuf__ MXScale*)(xs_l1 + t * (AX / 32)),
                                           0, 0, 1, TK / 64, TK / 64, TK / 64);
                        asc_copy_l12l0b_mx((uint64_t)r / 16, (__cbuf__ MXScale*)(ws_l1 + t * (BW128 / 32)),
                                           0, 0, TN128 / 16, TK / 64, TK / 64, TK / 64);
                        asc_copy_l12l0b(r, (__cbuf__ MXCode*)(w_l1 + j * BW128), 0, 0,
                                        TN128 / 16, TK / 32, TN128 / 16, TN128 / 16);
                        if (j + 1 == G && g_idx + RingSlots < total_groups) mx_release();
                        asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
                        asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
                        if (lt) asc_sync_pipe(PIPE_M);
                        asc_mmad_mx(c, l, r, TM, TK, TN128, asc_unit_flag_mode::DISABLE, true, false, lt == 0);
                        if (gt + 2u < total_steps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
                        ++gt;
                    }
                    slot = (slot + 1u == RingSlots) ? 0u : (slot + 1u);
                    ++g_idx;
                }
                if (iter + 2u < rounds) asc_sync_notify(PIPE_MTE1, PIPE_MTE2, cur_ev);
                asc_sync_notify(PIPE_M, PIPE_FIX, m2f_ev);
                asc_sync_wait(PIPE_M, PIPE_FIX, m2f_ev);
                asc_set_l0c_copy_nz_para(1, 0, 0);
                if (!is_tail || tail_ks == 0u) {
                    asc_copy_l0c2gm(up + out_tile * TN128, c, TN128, rows, 3u * rows * 1024u, TM,
                                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                    asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                                    asc_relu_pre_mode::NONE, false, true, false, false);
                } else {
                    const unsigned scratch_idx = (tail_ks - 1u) * rem + tail_tile_in;
                    asc_copy_l0c2gm(tail_scratch + scratch_idx * rows * TN128, c, TN128, rows, TN128, TM,
                                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                    asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                                    asc_relu_pre_mode::NONE, false, true, false, false);
                }
                if (iter + 2u < rounds) asc_sync_notify(PIPE_FIX, PIPE_M, fix_ev);
            }
        }

        asc_sync_pipe(PIPE_FIX);
        asc_sync_inter_arrive(PIPE_FIX, kSyncDraftW13DoneInter);
        asc_sync_inter_wait(PIPE_S, kSyncDraftW13DoneInter);
        asc_sync_intra_arrive(PIPE_S, 15);
        asc_sync_intra_arrive(PIPE_S, 31);
    }
}

__aicore__ inline void draft_pipe_w2_prefetch_stage6(
        __gm__ uint8_t* db, __gm__ uint8_t* table, const uint16_t* p_idx, unsigned n_panels) {
    constexpr unsigned TN80 = 80, BW80 = TN80 * TK, Bytes = BW80 / 4;
    __ubuf__ uint8_t* lut = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
    __ubuf__ uint8_t* src = lut + 512;
    const unsigned lane = dsv41::cur_sub_block_id();
    const unsigned block = dsv41::cur_block_idx();
    const unsigned total_steps = 2u * n_panels;
    const unsigned prime = (total_steps < 7u) ? total_steps : 7u;

    asc_copy_gm2ub_align(lut, table, 512);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
    for (unsigned k = 0; k < prime; ++k) {
        const unsigned it = (k >= n_panels) ? 1u : 0u;
        const unsigned pp = k - it * n_panels;
        const unsigned n_tile = block + it * Workers;
        const unsigned w_idx = unsigned(p_idx[pp]) * 64u + n_tile;
        mega_read_ub_nocache(src + k * Bytes, db + w_idx * (BW80 / 2) + lane * Bytes, Bytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, mega_ev8(k));
    }
}

#define DRAFT_RS_PIPE_FENCE(src, dst) do { \
    asc_sync_notify(src, dst, EVENT_ID3); \
    asc_sync_wait(src, dst, EVENT_ID3); \
} while (0)

__aicore__ inline void draft_pipe_rs1_ag1_lane_ovl(
        __gm__ float* out, __gm__ float* routed_sum, __gm__ float* shared_r,
        unsigned rows, unsigned rank, __gm__ uint32_t** windows, unsigned lane, bool wait_wave_ready) {
    namespace sent = dsv41_sent::sb_attn;
    constexpr unsigned ColsPerLane = 5120u / sent::kLanes; // 320 cols
    constexpr unsigned ColBytes = ColsPerLane * 4u;
    constexpr unsigned RowBytes = 5120u * 4u;
    constexpr unsigned kMaxStrideBf16 = 1920u;       // 6 * 320 = 3,840 B (15 x 256 B)
    constexpr auto lmode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto smode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto lmode_win = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
    constexpr auto smode_win = asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    const unsigned n = rows * ColsPerLane;
    const unsigned n_bytes = n * 2u;
    const bool contig_slots = (n_bytes == sent::kSliceBytes);
    const unsigned col_off = lane * ColsPerLane;
    const unsigned stride_bf16 = (n + 127u) & ~127u;
    const unsigned stride_bytes = stride_bf16 * 2u;
    const uint16_t slice_vecs128 = static_cast<uint16_t>(stride_bf16 >> 7);
    const uint16_t total_vecs128 = static_cast<uint16_t>(slice_vecs128 * 8u);

    unsigned rot7 = lane;
    while (rot7 >= 7u) rot7 -= 7u;
    __gm__ uint32_t* self = windows[rank] + sent::kBaseWords + lane * 8u;

    // Compact 72 KiB UB layout (256B-aligned):
    //   peers_bf16: [0 .. 30,720)      (8 x <= 3,840 B)
    //   ffff_ub:    [30,720 .. 57,600) (7 x 3,840 B for 2-DMA bulk re-arm!)
    //   work_r:     [57,856 .. 65,536) (<= 1,920 x 4 B)
    //   work_s:     [65,536 .. 73,216) (<= 1,920 x 4 B)
    //   verdict:    [73,216 .. 73,472) (256 B)
    __ubuf__ uint8_t*    base       = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0u);
    __ubuf__ bfloat16_t* peers_bf16 = (__ubuf__ bfloat16_t*)(base + 0u);
    __ubuf__ uint16_t*   ffff_ub    = (__ubuf__ uint16_t*)(base + dsv41_sent::kWorld * kMaxStrideBf16 * 2u);
    __ubuf__ float*      work_r     = (__ubuf__ float*)(base + 57856u);
    __ubuf__ float*      work_s     = (__ubuf__ float*)(base + 65536u);
    __ubuf__ uint32_t*   verdict    = (__ubuf__ uint32_t*)(base + 73216u);

    // Drain any prior Stage-7 UB->GM DMA, then zero peers_bf16 & pre-fill ffff_ub behind AIC W2!
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID3);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID3);
    if (!contig_slots) {
        dsv41_sent::zero_u8_256_vf(reinterpret_cast<__ubuf__ uint8_t*>(peers_bf16), total_vecs128);
    }
    dsv41_sent::fill_ffff_u16_vf(ffff_ub, contig_slots ? uint16_t(7u * 15u) : slice_vecs128);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID3);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_copy_gm2ub_align(work_s, shared_r + col_off, rows, ColBytes, 0, 0, false, lmode, RowBytes, ColBytes);

    const uint64_t saved_ctrl = asc_get_ctrl();
    const unsigned old = asc_load_dev(self);
    const unsigned orig_status = asc_load_dev(self + 1u);
    unsigned status = orig_status;
    const unsigned epoch = status ? old : (old + 1u);
    const unsigned slot  = epoch & (dsv41_sent::kRing - 1u);
    const unsigned lane_base   = sent::kPayloadBase + slot * sent::kBankWords + lane * sent::kLaneWords;
    const unsigned my_push_off = lane_base + rank * sent::kSliceWords;

    if (wait_wave_ready) {
        asc_sync_intra_wait(PIPE_MTE2, kSyncDraftW2Done);
    }
    asc_copy_gm2ub_align(work_r, routed_sum + col_off, rows, ColBytes, 0, 0, false, lmode, RowBytes, ColBytes);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
    draft_rs_sum2_fp32(work_r, work_r, work_s, n);
    asc_sync_pipe(PIPE_V);
    __ubuf__ bfloat16_t* my_slot = peers_bf16 + rank * stride_bf16;
    ag_reduce::ag_pack_fp32_to_bf16(my_slot, work_r, n);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);

    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
    if (!status) {
        unsigned idx7 = rot7;
        for (unsigned k = 0u, k_lim = 7u - (rank >> 3); k < k_lim; ++k) {
            const unsigned dst = (rank + 1u + idx7) & 7u;
            idx7 = (idx7 == 6u) ? 0u : (idx7 + 1u);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[dst] + my_push_off),
                                 my_slot, 1u, n_bytes, smode_win, n_bytes, n_bytes);
        }

        bool ready = false;
        for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
            if (contig_slots) {
                if (rank > 0u) {
                    const unsigned lo_b = rank * sent::kSliceBytes;
                    asc_copy_gm2ub_align(peers_bf16,
                                         reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + lane_base),
                                         1u, lo_b, 0, 0, false, lmode_win, lo_b, lo_b);
                }
                if (rank < 7u) {
                    const unsigned hi_b = (7u - rank) * sent::kSliceBytes;
                    asc_copy_gm2ub_align(peers_bf16 + (rank + 1u) * stride_bf16,
                                         reinterpret_cast<__gm__ bfloat16_t*>(
                                             windows[rank] + lane_base + (rank + 1u) * sent::kSliceWords),
                                         1u, hi_b, 0, 0, false, lmode_win, hi_b, hi_b);
                }
            } else {
                if (rank > 0u) {
                    asc_copy_gm2ub_align(peers_bf16,
                                         reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + lane_base),
                                         rank, n_bytes, 0, 0, false, lmode_win, sent::kSliceBytes, stride_bytes);
                }
                if (rank < 7u) {
                    asc_copy_gm2ub_align(peers_bf16 + (rank + 1u) * stride_bf16,
                                         reinterpret_cast<__gm__ bfloat16_t*>(
                                             windows[rank] + lane_base + (rank + 1u) * sent::kSliceWords),
                                         7u - rank, n_bytes, 0, 0, false, lmode_win, sent::kSliceBytes, stride_bytes);
                }
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            dsv41_sent::check_max_u16_fp32_vf(
                verdict, reinterpret_cast<__ubuf__ uint32_t*>(peers_bf16), total_vecs128);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
            if (verdict[0] < 0x3F80FFFFu) {
                ready = true;
                break;
            }
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);
        }
        if (!ready) {
            status = 0x7fc00500U;
        }
    }

    if (status) {
        asc_sync_pipe(PIPE_ALL);
        asc_store_dev(self, (status == orig_status) ? old : epoch);
        asc_store_dev(self + 1u, status);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(out + col_off), status);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        asc_sync_pipe(PIPE_ALL);
        asc_set_ctrl(saved_ctrl);
    } else {
        asc_store_dev(self, epoch);
        if (contig_slots) {
            if (rank > 0u) {
                const unsigned lo_b = rank * sent::kSliceBytes;
                asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint16_t*>(windows[rank] + lane_base),
                                     ffff_ub, 1u, lo_b, smode_win, lo_b, lo_b);
            }
            if (rank < 7u) {
                const unsigned hi_b = (7u - rank) * sent::kSliceBytes;
                asc_copy_ub2gm_align(
                    reinterpret_cast<__gm__ uint16_t*>(windows[rank] + lane_base + (rank + 1u) * sent::kSliceWords),
                    ffff_ub, 1u, hi_b, smode_win, hi_b, hi_b);
            }
        } else {
            for (unsigned p = 0u; p < dsv41_sent::kWorld; ++p) {
                if (p == rank) continue;
                asc_copy_ub2gm_align(
                    reinterpret_cast<__gm__ uint16_t*>(windows[rank] + lane_base + p * sent::kSliceWords),
                    ffff_ub, 1u, n_bytes, smode_win, n_bytes, n_bytes);
            }
        }
        ag_reduce::ag_sum8_bf16_to_fp32(work_r, peers_bf16, n, stride_bf16);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID3);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID3);
        asc_set_ctrl(saved_ctrl);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
        asc_copy_ub2gm_align(out + col_off, work_r, rows, ColBytes, smode, RowBytes, ColBytes);
    }
}

#undef DRAFT_RS_PIPE_FENCE

template<bool WithComm>
__aicore__ inline void draft_pipe_w2_kstream_wave_overlap(
        __gm__ uint8_t* da, __gm__ uint8_t* db, __gm__ uint8_t* dsa, __gm__ uint8_t* dsb,
        __gm__ float* out_routed, __gm__ float* shared_r, __gm__ float* out,
        unsigned rows, unsigned rank, const uint16_t* p_idx, unsigned n_panels,
        __gm__ uint32_t** windows) {
    constexpr unsigned TN80 = 80, RingSlots = 14;
    constexpr unsigned BW80 = TN80 * TK;
    constexpr unsigned Bytes = BW80 / 4;
    constexpr unsigned WsBytes = BW80 / 32;
    constexpr unsigned Ntiles = 5120u / TN80;
    constexpr unsigned BOffset = 160 * 1024;
    const unsigned block = dsv41::cur_block_idx();
    constexpr unsigned rounds = Ntiles / Workers;
    __cbuf__ uint8_t* w_ring = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(BOffset);

    if ASC_IS_AIV {
        __ubuf__ uint8_t* lut = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __ubuf__ uint8_t* src = lut + 512;
        __ubuf__ uint8_t* expanded = src + 8 * Bytes;
        const unsigned lane = dsv41::cur_sub_block_id();
        const unsigned total_steps = rounds * n_panels;

        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);

        auto issue_load = [&](unsigned st) __aicore__ {
            const unsigned it = (st >= n_panels) ? 1u : 0u;
            const unsigned pp = st - it * n_panels;
            const unsigned n_tile = block + it * Workers;
            const unsigned w_idx = unsigned(p_idx[pp]) * 64u + n_tile;
            const unsigned s8 = st & 7u;
            mega_read_ub_nocache(src + s8 * Bytes, db + w_idx * (BW80 / 2) + lane * Bytes, Bytes);
            asc_sync_notify(PIPE_MTE2, PIPE_V, mega_ev8(s8));
        };

        unsigned slot = 0u;
        for (unsigned step = 0; step < total_steps; ++step) {
            if (step + 7u < total_steps) {
                const unsigned pf = step + 7u;
                if (pf >= 8u) asc_sync_wait(PIPE_V, PIPE_MTE2, mega_ev8(pf & 7u));
                issue_load(pf);
            }
            const unsigned s8 = step & 7u;
            const unsigned es = step & 1u;
            event_t ev_e = es ? EVENT_ID5 : EVENT_ID4;
            asc_sync_wait(PIPE_MTE2, PIPE_V, mega_ev8(s8));
            if (step >= 2u) asc_sync_wait(PIPE_MTE3, PIPE_V, ev_e);
            decode_group<Bytes>(expanded + es * 2 * Bytes, src + s8 * Bytes, lut);
            if (step + 8u < total_steps) asc_sync_notify(PIPE_V, PIPE_MTE2, mega_ev8(s8));
            asc_sync_notify(PIPE_V, PIPE_MTE3, ev_e);
            asc_sync_wait(PIPE_V, PIPE_MTE3, ev_e);
            if (step >= RingSlots) mx_wait_release();
            asc_copy_ub2l1(w_ring + slot * BW80 + lane * 2 * Bytes, expanded + es * 2 * Bytes, 2 * Bytes);
            if (step + 2u < total_steps) asc_sync_notify(PIPE_MTE3, PIPE_V, ev_e);
            mx_ready(0);
            slot = (slot + 1u == RingSlots) ? 0u : (slot + 1u);
        }
        asc_sync_pipe(PIPE_ALL);

        if constexpr (!WithComm) {
            const unsigned col = (block + lane * Workers) * TN80;
            __ubuf__ float* d_ub = (__ubuf__ float*)asc_get_phy_buf_addr(0);
            __ubuf__ float* s_ub = d_ub + 5u * TN80;
            constexpr auto lmode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            constexpr auto smode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
            asc_copy_gm2ub_align(s_ub, shared_r + col, rows, TN80 * 4u, 0, 0, false, lmode, 5120u * 4u, TN80 * 4u);
            asc_sync_intra_wait(PIPE_MTE2, 5);
            asc_copy_gm2ub_align(d_ub, out_routed + col, rows, TN80 * 4u, 0, 0, false, lmode, 5120u * 4u, TN80 * 4u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
            draft_v7_sum80_rows(d_ub, d_ub, s_ub, rows);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_copy_ub2gm_align(out + col, d_ub, rows, TN80 * 4u, smode, 5120u * 4u, TN80 * 4u);
            asc_sync_pipe(PIPE_ALL);
        }
    }

    if ASC_IS_AIC {
        __cbuf__ uint8_t* x_l1 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __cbuf__ uint8_t* xs_l1 = x_l1 + n_panels * AX;
        __cbuf__ uint8_t* ws_ring = xs_l1 + n_panels * (AX / 32);
        __ca__ MXCode* lhs = (__ca__ MXCode*)asc_get_phy_buf_addr(0);
        __cb__ MXCode* rhs = (__cb__ MXCode*)asc_get_phy_buf_addr(0);
        __cc__ float* c_base = (__cc__ float*)asc_get_phy_buf_addr(0);

        mega_read_l1_hot(x_l1, da, n_panels * AX);
        mega_read_l1_hot(xs_l1, dsa, n_panels * (AX / 32));
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

        const unsigned total_steps = rounds * n_panels;
        auto issue_ws = [&](unsigned st) __aicore__ {
            const unsigned it = (st >= n_panels) ? 1u : 0u;
            const unsigned pp = st - it * n_panels;
            const unsigned n_tile = block + it * Workers;
            const unsigned w_idx = unsigned(p_idx[pp]) * 64u + n_tile;
            const unsigned s8 = st & 7u;
            mega_read_l1_nocache(ws_ring + s8 * WsBytes, dsb + w_idx * WsBytes, WsBytes);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, mega_ev8(s8));
        };
        const unsigned ws_prime = (total_steps < 7u) ? total_steps : 7u;
        for (unsigned k = 0; k < ws_prime; ++k) issue_ws(k);

        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

        const unsigned kick = (n_panels < 4u) ? n_panels : 4u;
        unsigned gt = 0u, slot = 0u;
        for (unsigned iter = 0; iter < rounds; ++iter) {
            const unsigned n_tile = block + iter * Workers;
            const unsigned cb_bank = iter & 1u;
            event_t m2f_ev = cb_bank ? EVENT_ID7 : EVENT_ID6;
            __cc__ float* c = c_base + cb_bank * 2048u;

            for (unsigned pp = 0; pp < n_panels; ++pp) {
                if (gt + 7u < total_steps) {
                    const unsigned pf = gt + 7u;
                    if (pf >= 8u) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, mega_ev8(pf & 7u));
                    issue_ws(pf);
                }
                const unsigned s8 = gt & 7u;
                mx_wait_ready(0);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, mega_ev8(s8));
                event_t ev = (gt & 1u) ? EVENT_ID1 : EVENT_ID0;
                __ca__ MXCode* l = lhs + (gt & 1u) * AX;
                __cb__ MXCode* r = rhs + (gt & 1u) * BW80;
                if (gt >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev);
                asc_copy_l12l0a(l, (__cbuf__ MXCode*)(x_l1 + pp * AX), 0, 0, 1, TK / 32, 1, 1);
                asc_copy_l12l0a_mx((uint64_t)l / 16, (__cbuf__ MXScale*)(xs_l1 + pp * (AX / 32)),
                                   0, 0, 1, TK / 64, TK / 64, TK / 64);
                asc_copy_l12l0b_mx((uint64_t)r / 16, (__cbuf__ MXScale*)(ws_ring + s8 * WsBytes),
                                   0, 0, TN80 / 16, TK / 64, TK / 64, TK / 64);
                asc_copy_l12l0b(r, (__cbuf__ MXCode*)(w_ring + slot * BW80), 0, 0,
                                TN80 / 16, TK / 32, TN80 / 16, TN80 / 16);
                if (gt + 8u < total_steps) asc_sync_notify(PIPE_MTE1, PIPE_MTE2, mega_ev8(s8));
                if (gt + RingSlots < total_steps) mx_release();
                asc_sync_notify(PIPE_MTE1, PIPE_M, ev);
                asc_sync_wait(PIPE_MTE1, PIPE_M, ev);
                if (pp) asc_sync_pipe(PIPE_M);
                asc_mmad_mx(c, l, r, TM, TK, TN80, asc_unit_flag_mode::DISABLE, true, false, pp == 0);
                if (gt + 2u < total_steps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev);
                slot = (slot + 1u == RingSlots) ? 0u : (slot + 1u);
                ++gt;

                if constexpr (WithComm) {
                    if (iter == 1u && pp + 1u == kick) {
                        asc_sync_inter_wait(PIPE_S, 10);
                        if ((block & 1u) == 0u && block < 16u) {
                            asc_sync_intra_arrive(PIPE_S, kSyncDraftW2Done);
                        }
                    }
                }
            }
            asc_sync_notify(PIPE_M, PIPE_FIX, m2f_ev);
            asc_sync_wait(PIPE_M, PIPE_FIX, m2f_ev);
            asc_set_l0c_copy_nz_para(1, 0, 0);
            asc_copy_l0c2gm(out_routed + n_tile * TN80, c, TN80, rows, 5120u, TM,
                            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                            asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                            asc_relu_pre_mode::NONE, false, true, false, false);
            if constexpr (WithComm) {
                if (iter == 0u) {
                    asc_sync_inter_arrive(PIPE_FIX, 10);
                } else {
                    asc_sync_inter_arrive(PIPE_FIX, 9);
                    asc_sync_inter_wait(PIPE_S, 9);
                    if ((block & 1u) == 0u && block >= 16u) {
                        asc_sync_intra_arrive(PIPE_S, kSyncDraftW2Done);
                    }
                }
            } else {
                asc_sync_intra_arrive(PIPE_FIX, iter ? 21 : 5);
            }
        }
        asc_sync_pipe(PIPE_ALL);
    }
}

template<unsigned CommMode>
__aicore__ inline void mx_draft_tp8_v9_body(
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* gate, __gm__ float* bias,
        __gm__ bfloat16_t* shup_r, __gm__ bfloat16_t* shdown_r,
        __gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ uint8_t* sa, __gm__ uint8_t* sb,
        __gm__ uint8_t* da, __gm__ uint8_t* db, __gm__ uint8_t* dsa, __gm__ uint8_t* dsb,
        __gm__ uint8_t* table, __gm__ int32_t* ids, __gm__ float* coeff,
        __gm__ float* up, __gm__ float* down, __gm__ float* logits,
        __gm__ bfloat16_t* xq, __gm__ float* shared_up_r, __gm__ bfloat16_t* mid_r,
        __gm__ float* shared_r, __gm__ float* out, unsigned rows, unsigned rank,
        float temp, float scale,
        __gm__ bfloat16_t* h, __gm__ float* attn, __gm__ float* post, __gm__ float* comb,
        __gm__ float* pre, __gm__ float* fn, __gm__ float* base, __gm__ float* hc_scale,
        __gm__ float* norm, __gm__ bfloat16_t* res, __gm__ bfloat16_t* raw, __gm__ float* tmp,
        __gm__ float* next, __gm__ float* next_post, __gm__ float* next_comb,
        float eps, float rms, unsigned stage_only,
        __gm__ uint32_t* w0, __gm__ uint32_t* w1, __gm__ uint32_t* w2, __gm__ uint32_t* w3,
        __gm__ uint32_t* w4, __gm__ uint32_t* w5, __gm__ uint32_t* w6, __gm__ uint32_t* w7) {
    if (stage_only == 99u) {
        asc_sync_pipe(PIPE_ALL);
        return;
    }

    if constexpr (CommMode != 2u) {
        const unsigned blk = dsv41::cur_block_idx();
        const unsigned sub_id = dsv41::cur_sub_block_id();
        // 1) Stage 1: AIC full-5120 continuous gate||shup_r preload || All-64-AIV column-stationary mHC + da/dsa clear!
        if ASC_IS_AIC { draft_pipe_preload_gate_and_shup_full(gate, shup_r); }
        if ASC_IS_AIV {
            draft_pipe_hc_partials_all64(h, attn, post, comb, pre, fn, norm, res, raw, tmp, up, da, dsa, rows);
        }
        if (stage_only == 1u) { mx_rendezvous(); return; }
        draft_pipe_aiv_only_barrier();

        // 2) Stage 2: pid 0..39 direct x/xq/a/sa norm+quant+pack || pid 58..62 20-round Sinkhorn across Stages 2+3+4!
        if ASC_IS_AIV {
            const unsigned pid = blk * 2u + sub_id;
            if (pid < 40u) {
                draft_pipe_hc_norm_quant_pack_col40(up, x, xq, a, sa, rows, rms);
            } else if (pid >= 58u && pid < 58u + rows) {
                mx_hc_sink_mix(tmp, base, hc_scale, next, next_post, next_comb, pid - 58u, eps, rms);
            }
        }
        if (stage_only == 2u) { mx_rendezvous(); return; }
        draft_pipe_stage2_to_3_sync_col40();

        // 3) Fused Stage 3 + Stage 4 (Zero Stage-3 AIV L2 contention; early AIC a/sa L1 preload + preloaded-bias Top-3!):
        if ASC_IS_AIC {
            draft_pipe_gate_shup_and_preload_a_sa(x, logits, xq, shared_up_r, a, sa, shdown_r, rows);
        }
        if ASC_IS_AIV {
            if (blk < 15u && sub_id == 0u) {
                if (blk < rows) {
                    __ubuf__ float* b_ub = (__ubuf__ float*)asc_get_phy_buf_addr(128u * sizeof(float));
                    asc_copy_gm2ub_align(b_ub, bias, 512u);
                    asc_sync_intra_wait(PIPE_MTE2, kSyncDraftSt3To4);
                    draft_pipe_gate_select_preloaded_bias(logits, b_ub, ids, coeff, blk, temp, scale);
                } else if (blk >= 5u && blk < 5u + rows * 2u) {
                    asc_sync_intra_wait(PIPE_MTE2, kSyncDraftSt3To4);
                    draft_pipe_shared_act_job(shared_up_r, mid_r, blk - 5u);
                } else {
                    asc_sync_intra_wait(PIPE_S, kSyncDraftSt3To4);
                }
            }
        }
        draft_pipe_aiv_barrier_no_aic_stall();
        if (stage_only == 3u || stage_only == 4u) { asc_sync_pipe(PIPE_ALL); return; }

        // 4) Pre-fetch W13 LUT (512 B Cold HBM) on PIPE_MTE2 DURING DCCI + DSB_DDR + draft_build_plan!
        if ASC_IS_AIV {
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)asc_get_phy_buf_addr(0), table, 512u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
        }
        uint16_t e_arr[15];
        uint8_t leader_arr[15];
        uint16_t w13_b128_base[30], w13_up128_base[30], w2_p_idx[30];
        uint8_t compact_map[30];
        unsigned n_panels = 0;
        // 64B-aligned ids (max 5*32 = 160 B -> <= 3 64B cache lines!):
        asc_dcci_single((__gm__ void*)(ids + 0));
        if (rows > 2u) asc_dcci_single((__gm__ void*)(ids + 16));
        if (rows > 4u) asc_dcci_single((__gm__ void*)(ids + 32));
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        {
            const unsigned nslots = rows * 3u;
            unsigned long long seen_e[2] = {};
            for (unsigned i = 0; i < nslots; ++i) {
                const unsigned e = draft_id(ids, i);
                e_arr[i] = uint16_t(e);
                unsigned ldr = i;
                if (e < 128u) {
                    const unsigned long long bit = 1ULL << (e & 63u);
                    if (seen_e[e >> 6] & bit) {
                        for (unsigned j = 0; j < i; ++j) {
                            if (unsigned(e_arr[j]) == e) { ldr = j; break; }
                        }
                    } else {
                        seen_e[e >> 6] |= bit;
                    }
                }
                leader_arr[i] = uint8_t(ldr);
                if (ldr != i || e >= 128u) continue;
                const unsigned prefix = mega_prefix(e, rank);
                const unsigned blocks = 1u + unsigned((e & 7u) == rank);
                for (unsigned sub = 0; sub < blocks; ++sub) {
                    const uint16_t pidx = uint16_t(prefix + sub);
                    w2_p_idx[n_panels] = pidx;
                    w13_b128_base[n_panels] = uint16_t(pidx * 4u);
                    w13_up128_base[n_panels] = uint16_t(i * 8u + sub * 4u);
                    compact_map[i * 2u + sub] = uint8_t(n_panels);
                    ++n_panels;
                }
            }
        }

        // 5) Stage 5: W13 TN=128 (RingSlots=4 preserving L1 shdown_r!) + 1-Way AIC->AIV Broadcast!
        if (n_panels) {
            draft_pipe_w13_tn128_and_broadcast(
                a, b, sa, sb, coeff, up, down, rows, w13_b128_base, w13_up128_base, n_panels);
        } else if ASC_IS_AIV {
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
            asc_sync_pipe(PIPE_ALL);
        }
        if (stage_only == 5u) { mx_rendezvous(); return; }

        // 6) Stage 6: L1-Resident shdown_r (0.35 us!) || transition + 2.24 MiB W2 db prefetch!
        if ASC_IS_AIC {
            dsv41::shared_down_resident<kDraftP2ShdownL1Off>(mid_r, shared_r, rows, dsv41::cur_block_idx());
        }
        if ASC_IS_AIV {
            if (n_panels) {
                draft_transition_compact(up, down, coeff, da, dsa, rows, rank, e_arr, leader_arr, compact_map, n_panels);
                if (stage_only != 6u) {
                    draft_pipe_w2_prefetch_stage6(db, table, w2_p_idx, n_panels);
                }
            }
        }
        if (stage_only == 6u) { mx_rendezvous(); return; }
        draft_pipe_stage6_to_7_sync_no_aiv_mte2_stall();

        // 7) Stage 7 + 8: 14-Slot L1 Ring W2 + Wave 0 / Wave 1 Pipe Overlap (ZERO Barrier 7!)
        if constexpr (CommMode == 1u) {
            __gm__ uint32_t* windows[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
            if (n_panels) {
                draft_pipe_w2_kstream_wave_overlap<true>(
                    da, db, dsa, dsb, down, shared_r, out, rows, rank, w2_p_idx, n_panels, windows);
            } else {
                mx_rendezvous();
            }
            if ASC_IS_AIV {
                if (sub_id == 0u && (blk & 1u) == 0u) {
                    const unsigned lane = blk >> 1u;
                    draft_pipe_rs1_ag1_lane_ovl(out, down, shared_r, rows, rank, windows, lane, n_panels != 0u);
                }
            }
        } else {
            if (n_panels) {
                draft_pipe_w2_kstream_wave_overlap<false>(
                    da, db, dsa, dsb, down, shared_r, out, rows, rank, w2_p_idx, n_panels, nullptr);
            }
        }
        asc_sync_pipe(PIPE_ALL);
        return;
    }
}


