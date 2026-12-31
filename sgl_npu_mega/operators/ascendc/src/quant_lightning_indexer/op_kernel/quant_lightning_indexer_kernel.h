// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash MXFP4 Quant Lightning Indexer (dsv41_qli) for Ascend 950DT (dav-3510).
//
// Shared device kernel body used by BOTH:
//   - qli_native.cpp : BladeRT ABI-4 native_kernel_bundle MIX .o (no asc_init / __schedmode__)
//   - qli_host.cpp   : Standalone libdsv41_qli.so (calls asc_init() + __schedmode__(1))
//
// BladeRT-safe FFTS+ sync flags ONLY ({2..9} / sub1 {18..25}; ZERO reserved {11..14, 27..30}):
//   - Stage 1 intra (3-slot direct L0C->UB ring):
//       2, 3, 4 / 18, 19, 20 : AIC -> AIV sub0/1 qk UB slot ready
//       5, 6, 7 / 21, 22, 23 : AIV sub0/1 -> AIC qk UB slot consumed
//   - Stage 2 inter          : 9 (all-AIV barrier)
#pragma once

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "sync_common.h"
#include "indexer_radix_topk.h"
#include "mte_sentinel_common.h"

#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608
#endif

namespace dsv41_qli_detail {

using MX4Code = fp4x2_e2m1_t;
using MXScale = fp8_e8m0_t;

// Supported geometry limits (DSV4.1 Target Verify & Decode, seq_len <= 135,168).
constexpr uint32_t kMaxT = 64u;
constexpr uint32_t kMaxBs = 8u;
constexpr uint32_t kMaxQPerReq = 6u;
constexpr uint32_t kMaxLocalToksPerAiv = 3u;  // sub0: 0..2, sub1: 3..5
constexpr uint32_t kNumAic = 32u;
constexpr uint32_t kHeads = 32u;
constexpr uint32_t kPackedD = 64u;            // 128 FP4 values = 64 bytes
constexpr uint32_t kScaleD = 4u;              // 4 x 32-dim E8M0 scales = 4 bytes
constexpr uint32_t kIdxPageKeys = 64u;
constexpr uint32_t kTileKeys = 128u;          // 2 index pages per K-tile
constexpr uint32_t kMaxPages = 1088u;         // covers 139,264 tokens (page_size=128)
constexpr uint32_t kTopKMax = 512u;
constexpr uint32_t kCandBlockSize = 8u;
constexpr uint32_t kCandTopKMax = 2048u;
constexpr uint32_t kMaxCandBlocks = 17408u;   // 17408 * 8 = 139,264 >= 135,168
constexpr uint32_t kTrunkCap = 8192u;         // 64 tiles of 128 keys buffered in UB
constexpr uint32_t kBufScStride = kTopKMax + kTrunkCap;          // 8,704 uint16 = 17,408 B (256B-aligned)
constexpr uint32_t kBmaxTrunkStride = kTrunkCap / kCandBlockSize;  // 1,024 uint16 = 2,048 B (256B-aligned)
constexpr uint32_t kUbRingSlots = 3u;
constexpr uint32_t kUbQkRingOff = 2560u;      // 512B-aligned physical UB base shared by AIC L0C->UB & AIV
constexpr uint32_t kQkSlotElems = kMaxLocalToksPerAiv * kHeads * kTileKeys;  // 12,288 BF16
constexpr uint32_t kQkSlotBytes = kQkSlotElems * 2u;                         // 24,576 B (512B-aligned)

// Recyclable workspace layout (all offsets 512B-aligned; total = 6,010,880 B ~= 5.73 MiB).
// [0..3186688) is unused after direct L0C->UB + hardware dn2nz, kept for exact ABI compatibility.
constexpr uint64_t kWsShardScoresOff  = 3186688ull;                                    // 196,608 B
constexpr uint64_t kWsShardIndicesOff = 3383296ull;                                    // 393,216 B
constexpr uint64_t kWsShardCountsOff  = 3776512ull;                                    // 6,144 B
constexpr uint64_t kWsBlockMaxOff     = 3782656ull;                                    // 2,228,224 B
constexpr uint64_t kWsTotalBytes      = kWsBlockMaxOff + uint64_t(kMaxT) * kMaxCandBlocks * 2ull;

static_assert(kWsTotalBytes == 6010880ull, "kWsTotalBytes must match qli.py QLI_WORKSPACE_BYTES");
static_assert(kUbQkRingOff % 512u == 0u && kQkSlotBytes % 512u == 0u,
              "UB QK ring slots must be 512B-aligned");

// BladeRT-safe hardware sync flags (strictly in {2..9} / sub1 {18..25}).
constexpr uint64_t kSyncQkReadySub0Base    = 2ull;   // AIC -> sub0: {2, 3, 4}
constexpr uint64_t kSyncQkReadySub1Base    = 18ull;  // AIC -> sub1: {18, 19, 20}
constexpr uint64_t kSyncQkConsumedSub0Base = 5ull;   // sub0 -> AIC: {5, 6, 7}
constexpr uint64_t kSyncQkConsumedSub1Base = 21ull;  // sub1 -> AIC: {21, 22, 23}
constexpr int64_t  kSyncInterAiv           = 9;

static_assert(kSyncQkReadySub0Base >= 2ull && kSyncQkReadySub0Base + kUbRingSlots <= 10ull,
              "Ready flags must stay in BladeRT-safe {2..9}");
static_assert(kSyncQkConsumedSub0Base >= 2ull && kSyncQkConsumedSub0Base + kUbRingSlots <= 10ull,
              "Consumed flags must stay in BladeRT-safe {2..9}");
static_assert(kSyncQkReadySub1Base == kSyncQkReadySub0Base + 16ull
              && kSyncQkConsumedSub1Base == kSyncQkConsumedSub0Base + 16ull,
              "Sub1 intra flags must be sub0 + 16");

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)

// Compute effective causal visible key count for request `b`, local query offset `r`.
__aicore__ inline uint32_t compute_eff_keys(
        uint32_t t, uint32_t r, uint32_t b,
        int32_t seqused_q_b, uint32_t cmp_ratio, uint32_t mode_flag,
        uint32_t max_visible_cap,
        int64_t pos_t, int32_t seqk_b, int32_t res_k_b) {
    if (seqused_q_b <= 0 || static_cast<int32_t>(r) >= seqused_q_b) {
        return 0u;
    }
    int64_t eff = 0;
    if ((mode_flag & 1u) != 0u) {
        const int64_t num = pos_t + 1;
        eff = (num > 0) ? (num / static_cast<int64_t>(cmp_ratio)) : 0;
    } else {
        if (seqk_b <= 0) return 0u;
        const int64_t res = (cmp_ratio > 1u) ? static_cast<int64_t>(res_k_b) : 0;
        const int64_t num = static_cast<int64_t>(seqk_b) * static_cast<int64_t>(cmp_ratio)
                          + res - static_cast<int64_t>(seqused_q_b) + static_cast<int64_t>(r) + 1;
        eff = (num > 0) ? (num / static_cast<int64_t>(cmp_ratio)) : 0;
        if (eff > static_cast<int64_t>(seqk_b)) {
            eff = static_cast<int64_t>(seqk_b);
        }
    }
    if (eff <= 0) return 0u;
    const uint32_t ueff = static_cast<uint32_t>(eff);
    return (ueff > max_visible_cap) ? max_visible_cap : ueff;
}

// Map logical 64-key index page `pg` through full page_size=128 `block_tables[b, :]`.
template <typename BtPtr>
__aicore__ inline uint32_t map_phys_page64(
        BtPtr bt_row, uint32_t pg, uint32_t cmp_ratio,
        uint32_t max_pages, uint32_t max_idx_pages) {
    const uint32_t full_pg = (cmp_ratio == 1u) ? (pg >> 1) : pg;
    if (full_pg >= max_pages) return 0u;
    const int32_t raw = bt_row[full_pg];
    if (raw < 0) return 0u;
    const uint32_t phys = (cmp_ratio == 1u)
        ? (static_cast<uint32_t>(raw) * 2u + (pg & 1u))
        : static_cast<uint32_t>(raw);
    return (phys < max_idx_pages) ? phys : 0u;
}

// Map AIC block `blk` (0..31) to `(my_b, shard_beg, my_shards, local_s)` via shared helper.
using dsv41::resolve_req_shards;
using dsv41::resolve_shard_assignment;

// Uniform TP8 S/8 sequence-sharding range computation (identical across AIC, AIV Stage 1/2, and all 8 ranks).
// Splits `total_tiles` contiguously across 8 ranks when `tp_world == 8 && total_tiles > thresh` and
// per-rank candidate block count fits inside the 8 KiB sentinel packet (covers up to 147,456 keys).
__aicore__ inline bool compute_s8_tile_range(
        uint32_t total_tiles, uint32_t emit_candidates,
        uint32_t tp_rank, uint32_t tp_world, uint32_t s8_min_tiles,
        uint32_t& rank_ti_beg, uint32_t& rank_tiles) {
    const uint32_t thresh = (s8_min_tiles > 0u) ? s8_min_tiles : 32u;
    const uint32_t max_rank_tiles = (total_tiles + 7u) >> 3;
    const bool can_bmax = (emit_candidates == 0u)
        || (max_rank_tiles * 16u <= dsv41_sent::qli_s8::kMaxBmaxPerRank);
    if (tp_world == 8u && total_tiles > thresh && can_bmax) {
        const uint32_t r_base = total_tiles >> 3;
        const uint32_t r_rem  = total_tiles & 7u;
        rank_ti_beg = tp_rank * r_base + ((tp_rank < r_rem) ? tp_rank : r_rem);
        rank_tiles  = r_base + ((tp_rank < r_rem) ? 1u : 0u);
        return true;
    }
    rank_ti_beg = 0u;
    rank_tiles  = total_tiles;
    return false;
}

#endif  // __DAV_C310_CUBE__ || __DAV_C310_VEC__

#ifdef __DAV_C310_CUBE__

// Direct hardware L0C (FP32 NZ) -> AIV UB (BF16 ND, hardware ReLU relu_pre_mode=1).
// Normal ReLU (mode=1) zeroes negatives purely in FixPipe without reading relu_alpha SPR.
__aicore__ inline void copy_l0c2ub_f32_to_bf16_nd(
        __ubuf__ bfloat16_t* dst,
        __cc__ float* src,
        uint16_t m_size,
        uint16_t n_size,
        bool sub_blockid) {
    copy_matrix_cc_to_ub(
        dst, src, 0, n_size, m_size,
        static_cast<uint32_t>(n_size), m_size,
        static_cast<uint8_t>(0), sub_blockid,
        static_cast<uint8_t>(0), static_cast<uint8_t>(0),
        QuantMode_t::F322BF16, static_cast<uint8_t>(1),
        false, true,
        static_cast<QuantMode_post>(0), static_cast<uint8_t>(0), false,
        false, static_cast<uint8_t>(0), false,
        false, false, false, false, false);
}

#endif  // __DAV_C310_CUBE__

#ifdef __DAV_C310_VEC__

// Convert `n_toks` (1..3) contiguous 32-float head weight rows into 256B-aligned BF16 UB slots.
__simd_vf__ inline void vf_convert_w_batch_f32_to_bf16(
        __ubuf__ bfloat16_t* dst_bf16, __ubuf__ float* src_f32, uint32_t n_toks) {
    vector_bool m32 = asc_create_mask_b32(PAT_VL32);
    vector_float wf01 = asc_loadalign(src_f32);
    vector_bfloat16_t wb0 = asc_float2bfloat16_rn(wf01, m32, ASC_POSITION_EVEN);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16),
                        reinterpret_cast<vector_uint32_t&>(wb0), m32);
    if (n_toks >= 2u) {
        vector_bool all32 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t ar32_i = asc_arange(int32_t(0));
        vector_uint32_t lane32 = reinterpret_cast<vector_uint32_t&>(ar32_i);
        vector_uint32_t hi32 = asc_and(
            asc_add_scalar(lane32, uint32_t(32u), all32),
            asc_duplicate_scalar(uint32_t(63u), all32), all32);
        vector_float wf1 = asc_gather(wf01, hi32);
        vector_bfloat16_t wb1 = asc_float2bfloat16_rn(wf1, m32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16 + 128u),
                            reinterpret_cast<vector_uint32_t&>(wb1), m32);
    }
    if (n_toks >= 3u) {
        vector_float wf2 = asc_loadalign(src_f32 + 64u);
        vector_bfloat16_t wb2 = asc_float2bfloat16_rn(wf2, m32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16 + 256u),
                            reinterpret_cast<vector_uint32_t&>(wb2), m32);
    }
    asc_mem_bar(VST_VLD);
}

// Canonicalize -0.0 -> +0.0, encode order-preserving sortable_u16, apply optional causal mask,
// and optionally compute 16 x 8-key block maxes via 6-instruction asc_deintlv + asc_max tree.
template <bool CheckCausal>
__simd_callee__ inline void store_skey_and_opt_bmax(
        __ubuf__ uint16_t* skey_out,
        __ubuf__ uint16_t* bmax_out,
        vector_bfloat16_t acc,
        uint32_t valid_n,
        uint32_t emit_bmax,
        vector_bool all16) {
    vector_uint16_t bits = reinterpret_cast<vector_uint16_t&>(acc);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t sign16 = asc_duplicate_scalar(uint16_t(0x8000u), all16);
    vector_uint16_t ffff16 = asc_duplicate_scalar(uint16_t(0xFFFFu), all16);
    bits = asc_select(zero16, bits, asc_eq(bits, sign16, all16));
    vector_bool is_neg = asc_ge(bits, sign16, all16);
    vector_uint16_t skey = asc_select(
        asc_xor(bits, ffff16, all16), asc_xor(bits, sign16, all16), is_neg);

    if constexpr (CheckCausal) {
        if (valid_n < 128u) {
            uint32_t rem = valid_n;
            vector_bool vmask = asc_update_mask_b16(rem);
            // BF16 -inf (0xFF80) maps to sortable_u16 0x007F.
            skey = asc_select(skey, asc_duplicate_scalar(uint16_t(0x007Fu), all16), vmask);
        }
    } else {
        (void)valid_n;
    }
    asc_storealign(skey_out, skey, all16);

    if (emit_bmax != 0u) {
        vector_uint16_t e0, o0, e1, o1, e2, o2;
        asc_deintlv(e0, o0, skey, skey);
        vector_uint16_t m0 = asc_max(e0, o0, all16);
        asc_deintlv(e1, o1, m0, m0);
        vector_uint16_t m1 = asc_max(e1, o1, all16);
        asc_deintlv(e2, o2, m1, m1);
        vector_uint16_t m2 = asc_max(e2, o2, all16);
        asc_storealign(bmax_out, m2, asc_create_mask_b16(PAT_VL16));
    }
}

// 2-tile x 3-token batched full-tile reduction (valid_n == 128 for all 3 tokens on both tiles):
// FixPipe already applied hardware ReLU (zero AIV VMAX), and sharing w0/w1/w2 across 2 tiles
// halves UB VLD_BRC port traffic while keeping 6 independent BF16 FMA chains live.
__simd_vf__ inline void vf_reduce_2tiles_3toks_32_heads_bf16_and_bmax(
        __ubuf__ uint16_t* skey0a_out, __ubuf__ uint16_t* skey1a_out, __ubuf__ uint16_t* skey2a_out,
        __ubuf__ uint16_t* skey0b_out, __ubuf__ uint16_t* skey1b_out, __ubuf__ uint16_t* skey2b_out,
        __ubuf__ uint16_t* bmax0a_out, __ubuf__ uint16_t* bmax1a_out, __ubuf__ uint16_t* bmax2a_out,
        __ubuf__ uint16_t* bmax0b_out, __ubuf__ uint16_t* bmax1b_out, __ubuf__ uint16_t* bmax2b_out,
        __ubuf__ bfloat16_t* qk_slot_a,
        __ubuf__ bfloat16_t* qk_slot_b,
        __ubuf__ bfloat16_t* w_bf16,
        uint32_t bmax_mask) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    const bfloat16_t zero_bf16 = static_cast<bfloat16_t>(0.0f);
    vector_bfloat16_t acc0a = asc_duplicate_scalar(zero_bf16, all16);
    vector_bfloat16_t acc1a = asc_duplicate_scalar(zero_bf16, all16);
    vector_bfloat16_t acc2a = asc_duplicate_scalar(zero_bf16, all16);
    vector_bfloat16_t acc0b = asc_duplicate_scalar(zero_bf16, all16);
    vector_bfloat16_t acc1b = asc_duplicate_scalar(zero_bf16, all16);
    vector_bfloat16_t acc2b = asc_duplicate_scalar(zero_bf16, all16);

    __ubuf__ bfloat16_t* q0a_base = qk_slot_a;
    __ubuf__ bfloat16_t* q1a_base = qk_slot_a + kHeads * kTileKeys;
    __ubuf__ bfloat16_t* q2a_base = qk_slot_a + 2u * kHeads * kTileKeys;
    __ubuf__ bfloat16_t* q0b_base = qk_slot_b;
    __ubuf__ bfloat16_t* q1b_base = qk_slot_b + kHeads * kTileKeys;
    __ubuf__ bfloat16_t* q2b_base = qk_slot_b + 2u * kHeads * kTileKeys;
    __ubuf__ bfloat16_t* w0_base  = w_bf16;
    __ubuf__ bfloat16_t* w1_base  = w_bf16 + 128u;
    __ubuf__ bfloat16_t* w2_base  = w_bf16 + 256u;

    for (uint32_t h = 0u; h < kHeads; ++h) {
        const uint32_t off = h * kTileKeys;
        vector_bfloat16_t w0, w1, w2;
        asc_loadalign_brc(w0, w0_base + h);
        asc_loadalign_brc(w1, w1_base + h);
        asc_loadalign_brc(w2, w2_base + h);

        vector_bfloat16_t q0a = asc_loadalign(q0a_base + off);
        vector_bfloat16_t q1a = asc_loadalign(q1a_base + off);
        vector_bfloat16_t q2a = asc_loadalign(q2a_base + off);
        asc_mula(acc0a, q0a, w0, all16);
        asc_mula(acc1a, q1a, w1, all16);
        asc_mula(acc2a, q2a, w2, all16);

        vector_bfloat16_t q0b = asc_loadalign(q0b_base + off);
        vector_bfloat16_t q1b = asc_loadalign(q1b_base + off);
        vector_bfloat16_t q2b = asc_loadalign(q2b_base + off);
        asc_mula(acc0b, q0b, w0, all16);
        asc_mula(acc1b, q1b, w1, all16);
        asc_mula(acc2b, q2b, w2, all16);
    }

    store_skey_and_opt_bmax<false>(skey0a_out, bmax0a_out, acc0a, kTileKeys, bmax_mask & 1u, all16);
    store_skey_and_opt_bmax<false>(skey1a_out, bmax1a_out, acc1a, kTileKeys, bmax_mask & 2u, all16);
    store_skey_and_opt_bmax<false>(skey2a_out, bmax2a_out, acc2a, kTileKeys, bmax_mask & 4u, all16);
    store_skey_and_opt_bmax<false>(skey0b_out, bmax0b_out, acc0b, kTileKeys, bmax_mask & 1u, all16);
    store_skey_and_opt_bmax<false>(skey1b_out, bmax1b_out, acc1b, kTileKeys, bmax_mask & 2u, all16);
    store_skey_and_opt_bmax<false>(skey2b_out, bmax2b_out, acc2b, kTileKeys, bmax_mask & 4u, all16);
}

// 3-token interleaved full-tile reduction (valid_n == 128 for all 3 tokens, FixPipe ReLU active).
__simd_vf__ inline void vf_reduce_3toks_32_heads_bf16_and_bmax(
        __ubuf__ uint16_t* skey0_out,
        __ubuf__ uint16_t* skey1_out,
        __ubuf__ uint16_t* skey2_out,
        __ubuf__ uint16_t* bmax0_out,
        __ubuf__ uint16_t* bmax1_out,
        __ubuf__ uint16_t* bmax2_out,
        __ubuf__ bfloat16_t* qk_slot,
        __ubuf__ bfloat16_t* w_bf16,
        uint32_t bmax_mask) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    const bfloat16_t zero_bf16 = static_cast<bfloat16_t>(0.0f);
    vector_bfloat16_t acc0 = asc_duplicate_scalar(zero_bf16, all16);
    vector_bfloat16_t acc1 = asc_duplicate_scalar(zero_bf16, all16);
    vector_bfloat16_t acc2 = asc_duplicate_scalar(zero_bf16, all16);

    __ubuf__ bfloat16_t* qk0_base = qk_slot;
    __ubuf__ bfloat16_t* qk1_base = qk_slot + kHeads * kTileKeys;
    __ubuf__ bfloat16_t* qk2_base = qk_slot + 2u * kHeads * kTileKeys;
    __ubuf__ bfloat16_t* w0_base  = w_bf16;
    __ubuf__ bfloat16_t* w1_base  = w_bf16 + 128u;
    __ubuf__ bfloat16_t* w2_base  = w_bf16 + 256u;

    for (uint32_t h = 0u; h < kHeads; h += 2u) {
        const uint32_t off_a = h * kTileKeys;
        const uint32_t off_b = (h + 1u) * kTileKeys;

        vector_bfloat16_t q0a = asc_loadalign(qk0_base + off_a);
        vector_bfloat16_t q1a = asc_loadalign(qk1_base + off_a);
        vector_bfloat16_t q2a = asc_loadalign(qk2_base + off_a);
        vector_bfloat16_t w0a, w1a, w2a;
        asc_loadalign_brc(w0a, w0_base + h);
        asc_loadalign_brc(w1a, w1_base + h);
        asc_loadalign_brc(w2a, w2_base + h);
        asc_mula(acc0, q0a, w0a, all16);
        asc_mula(acc1, q1a, w1a, all16);
        asc_mula(acc2, q2a, w2a, all16);

        vector_bfloat16_t q0b = asc_loadalign(qk0_base + off_b);
        vector_bfloat16_t q1b = asc_loadalign(qk1_base + off_b);
        vector_bfloat16_t q2b = asc_loadalign(qk2_base + off_b);
        vector_bfloat16_t w0b, w1b, w2b;
        asc_loadalign_brc(w0b, w0_base + h + 1u);
        asc_loadalign_brc(w1b, w1_base + h + 1u);
        asc_loadalign_brc(w2b, w2_base + h + 1u);
        asc_mula(acc0, q0b, w0b, all16);
        asc_mula(acc1, q1b, w1b, all16);
        asc_mula(acc2, q2b, w2b, all16);
    }

    store_skey_and_opt_bmax<false>(skey0_out, bmax0_out, acc0, kTileKeys, bmax_mask & 1u, all16);
    store_skey_and_opt_bmax<false>(skey1_out, bmax1_out, acc1, kTileKeys, bmax_mask & 2u, all16);
    store_skey_and_opt_bmax<false>(skey2_out, bmax2_out, acc2, kTileKeys, bmax_mask & 4u, all16);
}

// Single-token fallback reduction (for my_n_toks != 3 or causal tail tile with valid_n < 128).
__simd_vf__ inline void vf_reduce_32_heads_bf16_and_bmax(
        __ubuf__ uint16_t* skey_out,
        __ubuf__ uint16_t* bmax_out,
        __ubuf__ bfloat16_t* qk_tok,
        __ubuf__ bfloat16_t* w_tok,
        uint32_t valid_n,
        uint32_t emit_cand) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    const bfloat16_t zero_bf16 = static_cast<bfloat16_t>(0.0f);
    vector_bfloat16_t acc = asc_duplicate_scalar(zero_bf16, all16);

    for (uint32_t h = 0u; h < kHeads; h += 4u) {
        vector_bfloat16_t qk0 = asc_loadalign(qk_tok + h * kTileKeys);
        vector_bfloat16_t qk1 = asc_loadalign(qk_tok + (h + 1u) * kTileKeys);
        vector_bfloat16_t qk2 = asc_loadalign(qk_tok + (h + 2u) * kTileKeys);
        vector_bfloat16_t qk3 = asc_loadalign(qk_tok + (h + 3u) * kTileKeys);
        vector_bfloat16_t wh0, wh1, wh2, wh3;
        asc_loadalign_brc(wh0, w_tok + h);
        asc_loadalign_brc(wh1, w_tok + h + 1u);
        asc_loadalign_brc(wh2, w_tok + h + 2u);
        asc_loadalign_brc(wh3, w_tok + h + 3u);
        asc_mula(acc, qk0, wh0, all16);
        asc_mula(acc, qk1, wh1, all16);
        asc_mula(acc, qk2, wh2, all16);
        asc_mula(acc, qk3, wh3, all16);
    }

    store_skey_and_opt_bmax<true>(skey_out, bmax_out, acc, valid_n, emit_cand, all16);
}

using dsv41::vf_radix_topk_u16;
using dsv41::vf_bitonic_sort_u32_512;

// Fill `dst[0..count-1]` with `[base .. base + count - 1]` using SIMD.
__simd_vf__ inline void vf_fill_iota_u32(__ubuf__ int32_t* dst, uint32_t base, uint32_t count) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t ar = asc_arange(int32_t(0));
    uint32_t rem = count;
    for (uint32_t i = 0u; i < count; i += 64u) {
        vector_bool m32 = asc_update_mask_b32(rem);
        vector_int32_t idx = asc_add_scalar(ar, static_cast<int32_t>(base + i), all32);
        asc_storealign(dst + i, idx, m32);
    }
}

// Pure-SIMD gather of winning Top-K scores & logical indices from contiguous [run_sc | trunk_sc].
__simd_vf__ inline void vf_gather_trunk_topk(
        __ubuf__ uint16_t* dst_sc,
        __ubuf__ int32_t*  dst_idx,
        __ubuf__ uint16_t* src_sc,
        __ubuf__ int32_t*  his_idx,
        __ubuf__ uint16_t* pos_u16,
        uint32_t rcnt,
        uint32_t tbase,
        uint32_t k_want) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);

    uint32_t rem16 = k_want;
    for (uint32_t i = 0u; i < k_want; i += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem16);
        vector_uint16_t p16 = asc_loadalign(pos_u16 + i);
        vector_uint16_t sc;
        asc_gather(sc, src_sc, p16, m16);
        asc_storealign(dst_sc + i, sc, m16);
    }

    vector_uint32_t rcnt_v = asc_duplicate_scalar(rcnt, all32);
    vector_int32_t base_minus_r = asc_duplicate_scalar(
        static_cast<int32_t>(tbase) - static_cast<int32_t>(rcnt), all32);
    uint32_t rem32 = k_want;
    for (uint32_t i = 0u; i < k_want; i += 128u) {
        vector_uint16_t p16 = asc_loadalign(pos_u16 + i);
        vector_uint32_t p_lo = asc_unpack_lower(p16);
        vector_uint32_t p_hi = asc_unpack_upper(p16);

        vector_bool m0 = asc_update_mask_b32(rem32);
        vector_int32_t new_i0 = asc_add(reinterpret_cast<vector_int32_t&>(p_lo), base_minus_r, m0);
        if (rcnt > 0u) {
            vector_bool is_his0 = asc_lt(p_lo, rcnt_v, m0);
            vector_int32_t his_i0;
            asc_gather(his_i0, his_idx, p_lo, is_his0);
            new_i0 = asc_select(his_i0, new_i0, is_his0);
        }
        asc_storealign(dst_idx + i, new_i0, m0);

        if (i + 64u < k_want) {
            vector_bool m1 = asc_update_mask_b32(rem32);
            vector_int32_t new_i1 = asc_add(reinterpret_cast<vector_int32_t&>(p_hi), base_minus_r, m1);
            if (rcnt > 0u) {
                vector_bool is_his1 = asc_lt(p_hi, rcnt_v, m1);
                vector_int32_t his_i1;
                asc_gather(his_i1, his_idx, p_hi, is_his1);
                new_i1 = asc_select(his_i1, new_i1, is_his1);
            }
            asc_storealign(dst_idx + i + 64u, new_i1, m1);
        }
    }
    asc_mem_bar(VST_VLD);
}

// Pure-SIMD copy back of winning Top-K scores & indices into persistent running slots.
__simd_vf__ inline void vf_copy_topk_back(
        __ubuf__ uint16_t* dst_sc, __ubuf__ uint16_t* src_sc,
        __ubuf__ int32_t*  dst_idx, __ubuf__ int32_t*  src_idx,
        uint32_t k_want) {
    uint32_t rem16 = k_want;
    for (uint32_t i = 0u; i < k_want; i += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem16);
        vector_uint16_t v = asc_loadalign(src_sc + i);
        asc_storealign(dst_sc + i, v, m16);
    }
    uint32_t rem32 = k_want;
    for (uint32_t i = 0u; i < k_want; i += 64u) {
        vector_bool m32 = asc_update_mask_b32(rem32);
        vector_int32_t v = asc_loadalign(src_idx + i);
        asc_storealign(dst_idx + i, v, m32);
    }
    asc_mem_bar(VST_VLD);
}

// Pure-SIMD gather `dst[j] = src_tbl[pos_u16[j]]` for Stage 2a shard merge.
__simd_vf__ inline void vf_gather_i32_by_u16(
        __ubuf__ int32_t* dst,
        __ubuf__ int32_t* src_tbl,
        __ubuf__ uint16_t* pos_u16,
        uint32_t count) {
    uint32_t rem32 = count;
    for (uint32_t i = 0u; i < count; i += 128u) {
        vector_uint16_t p16 = asc_loadalign(pos_u16 + i);
        vector_uint32_t p_lo = asc_unpack_lower(p16);
        vector_uint32_t p_hi = asc_unpack_upper(p16);

        vector_bool m0 = asc_update_mask_b32(rem32);
        vector_int32_t v0;
        asc_gather(v0, src_tbl, p_lo, m0);
        asc_storealign(dst + i, v0, m0);

        if (i + 64u < count) {
            vector_bool m1 = asc_update_mask_b32(rem32);
            vector_int32_t v1;
            asc_gather(v1, src_tbl, p_hi, m1);
            asc_storealign(dst + i + 64u, v1, m1);
        }
    }
    asc_mem_bar(VST_VLD);
}

// Copy `src[0..n_valid-1]` -> `dst` and pad `[n_valid..count-1]` with `-1`.
__simd_vf__ inline void vf_copy_i32_pad_neg1(
        __ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint32_t n_valid, uint32_t count) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t ar = asc_arange(int32_t(0));
    vector_int32_t neg1 = asc_duplicate_scalar(int32_t(-1), all32);
    vector_int32_t v_lim = asc_duplicate_scalar(static_cast<int32_t>(n_valid), all32);
    uint32_t rem = count;
    for (uint32_t i = 0u; i < count; i += 64u) {
        vector_bool m32 = asc_update_mask_b32(rem);
        vector_int32_t v = asc_loadalign(src + i);
        vector_int32_t idx = asc_add_scalar(ar, static_cast<int32_t>(i), all32);
        vector_int32_t out = asc_select(v, neg1, asc_lt(idx, v_lim, all32));
        asc_storealign(dst + i, out, m32);
    }
    asc_mem_bar(VST_VLD);
}

// Fill `dst[0..count-1]` with `[0..n_valid-1]` followed by `-1` padding.
__simd_vf__ inline void vf_fill_iota_or_neg1(__ubuf__ int32_t* dst, uint32_t n_valid, uint32_t count) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t ar = asc_arange(int32_t(0));
    vector_int32_t neg1 = asc_duplicate_scalar(int32_t(-1), all32);
    vector_int32_t v_lim = asc_duplicate_scalar(static_cast<int32_t>(n_valid), all32);
    uint32_t rem = count;
    for (uint32_t i = 0u; i < count; i += 64u) {
        vector_bool m32 = asc_update_mask_b32(rem);
        vector_int32_t idx = asc_add_scalar(ar, static_cast<int32_t>(i), all32);
        vector_int32_t out = asc_select(idx, neg1, asc_lt(idx, v_lim, all32));
        asc_storealign(dst + i, out, m32);
    }
}

// Widen `src_u16[0..count-1]` -> `dst_i32[0..count-1]` (used for candidate block IDs).
__simd_vf__ inline void vf_widen_u16_to_i32(__ubuf__ int32_t* dst_i32, __ubuf__ uint16_t* src_u16, uint32_t count) {
    uint32_t rem = count;
    for (uint32_t i = 0u; i < count; i += 128u) {
        vector_uint16_t v16 = asc_loadalign(src_u16 + i);
        vector_uint32_t lo = asc_unpack_lower(v16);
        vector_uint32_t hi = asc_unpack_upper(v16);
        vector_bool m0 = asc_update_mask_b32(rem);
        asc_storealign(dst_i32 + i, reinterpret_cast<vector_int32_t&>(lo), m0);
        if (i + 64u < count) {
            vector_bool m1 = asc_update_mask_b32(rem);
            asc_storealign(dst_i32 + i + 64u, reinterpret_cast<vector_int32_t&>(hi), m1);
        }
    }
}

// Pure-SIMD gather `dst[j] = src_tbl[pos_u16[j]]` for u16 scores in Stage 2a local Top-K.
__simd_vf__ inline void vf_gather_u16_by_u16(
        __ubuf__ uint16_t* dst, __ubuf__ uint16_t* src_tbl,
        __ubuf__ uint16_t* pos_u16, uint32_t count) {
    uint32_t rem16 = count;
    for (uint32_t i = 0u; i < count; i += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem16);
        vector_uint16_t p16 = asc_loadalign(pos_u16 + i);
        vector_uint16_t v16;
        asc_gather(v16, src_tbl, p16, m16);
        asc_storealign(dst + i, v16, m16);
    }
    asc_mem_bar(VST_VLD);
}

// Encode `n_valid <= 512` non-negative int32 indices (< 2^30) into 15-bit-safe u32 words
// `(u & 0x7FFF) | ((u >> 15) << 16)` (bit 15 = 0 in BOTH u16 halves -> zero false 0xFFFF sentinels!),
// padding `[n_valid..512)` with `0x7FFE7FFE`. Both `dst_u32` and `src_i32` are 256B-aligned.
__simd_vf__ inline void vf_encode_15b_u32_512(
        __ubuf__ uint32_t* dst_u32, __ubuf__ int32_t* src_i32, uint32_t n_valid) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t ar = asc_arange(int32_t(0));
    vector_int32_t v_lim = asc_duplicate_scalar(static_cast<int32_t>(n_valid), m32);
    vector_uint32_t mask15 = asc_duplicate_scalar(0x7FFFu, m32);
    vector_uint32_t pad = asc_duplicate_scalar(0x7FFE7FFEu, m32);
    for (uint32_t i = 0u; i < 512u; i += 64u) {
        vector_uint32_t u = asc_loadalign(reinterpret_cast<__ubuf__ uint32_t*>(src_i32 + i));
        vector_uint32_t lo = asc_and(u, mask15, m32);
        vector_uint32_t hi = asc_and(asc_shiftright_scalar(u, 15, m32), mask15, m32);
        vector_uint32_t enc = asc_or(lo, asc_shiftleft_scalar(hi, 16, m32), m32);
        vector_int32_t idx = asc_add_scalar(ar, static_cast<int32_t>(i), m32);
        vector_uint32_t out = asc_select(enc, pad, asc_lt(idx, v_lim, m32));
        asc_storealign(dst_u32 + i, out, m32);
    }
    asc_mem_bar(VST_VLD);
}

// Decode 512 15-bit-safe u32 words back to exact int32 indices (`256B`-aligned fast path).
__simd_vf__ inline void vf_decode_15b_u32_512(
        __ubuf__ int32_t* dst_i32, __ubuf__ uint32_t* src_u32) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask15 = asc_duplicate_scalar(0x7FFFu, m32);
    for (uint32_t i = 0u; i < 512u; i += 64u) {
        vector_uint32_t w = asc_loadalign(src_u32 + i);
        vector_uint32_t lo = asc_and(w, mask15, m32);
        vector_uint32_t hi = asc_and(asc_shiftright_scalar(w, 16, m32), mask15, m32);
        vector_uint32_t dec = asc_or(lo, asc_shiftleft_scalar(hi, 15, m32), m32);
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(dst_i32 + i), dec, m32);
    }
    asc_mem_bar(VST_VLD);
}

// Copy 512 u16 scores (`256B`-aligned fast path).
__simd_vf__ inline void vf_copy_u16_512(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src) {
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    for (uint32_t i = 0u; i < 512u; i += 128u) {
        asc_storealign(dst + i, asc_loadalign(src + i), m16);
    }
    asc_mem_bar(VST_VLD);
}

// Clamp any 0xFFFF u16 word to 0xFFFE across `vecs128 * 256 B` (guarantees zero false 0xFFFF sentinels
// while preserving sortable_u16 max ordering on scores & candidate block maxima).
__simd_vf__ inline void vf_clamp_no_ffff_u16(__ubuf__ uint32_t* buf32, uint16_t vecs128) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask16 = asc_duplicate_scalar(0xFFFFu, m32);
    vector_uint32_t repl16 = asc_duplicate_scalar(0xFFFEu, m32);
    for (uint16_t v = 0u; v < vecs128; ++v) {
        vector_uint32_t w  = asc_loadalign(buf32 + static_cast<unsigned>(v) * 64u);
        vector_uint32_t lo = asc_and(w, mask16, m32);
        vector_uint32_t hi = asc_shiftright_scalar(w, 16, m32);
        lo = asc_select(repl16, lo, asc_eq(reinterpret_cast<vector_int32_t&>(lo),
                                           reinterpret_cast<vector_int32_t&>(mask16), m32));
        hi = asc_select(repl16, hi, asc_eq(reinterpret_cast<vector_int32_t&>(hi),
                                           reinterpret_cast<vector_int32_t&>(mask16), m32));
        asc_storealign(buf32 + static_cast<unsigned>(v) * 64u,
                       asc_or(lo, asc_shiftleft_scalar(hi, 16, m32), m32), m32);
    }
}

#endif  // __DAV_C310_VEC__

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)

// Unified 32-AIC + 64-AIV MIX device body for dsv41_qli.
__aicore__ inline void qli_device_body(
        __gm__ const uint8_t* q_gm,
        __gm__ const uint8_t* descale_q_gm,
        __gm__ const float*   w_gm,
        __gm__ const uint8_t* k_gm,
        __gm__ const uint8_t* descale_k_gm,
        __gm__ const int32_t* block_tables_gm,
        __gm__ const int32_t* cu_seqlens_q_gm,
        __gm__ const int32_t* seqused_q_gm,
        __gm__ const void*    positions_or_seqk_gm,
        __gm__ const int32_t* aux_res_k_gm,
        __gm__ const int32_t* params_i32_gm,
        __gm__ int32_t*       out_indices_gm,
        __gm__ int32_t*       out_cand_indices_gm,
        __gm__ int32_t*       out_cand_lengths_gm,
        __gm__ uint8_t*       ws_gm) {
    const uint32_t blk = static_cast<uint32_t>(get_block_idx());
    if (blk >= kNumAic) return;

    auto* ws_shard_scores  = reinterpret_cast<__gm__ uint16_t*>(ws_gm + kWsShardScoresOff);
    auto* ws_shard_indices = reinterpret_cast<__gm__ int32_t*>(ws_gm + kWsShardIndicesOff);
    auto* ws_shard_counts  = reinterpret_cast<__gm__ uint32_t*>(ws_gm + kWsShardCountsOff);
    auto* ws_block_max     = reinterpret_cast<__gm__ uint16_t*>(ws_gm + kWsBlockMaxOff);

    // =========================================================================
    // CUBE PATH (32 AICs)
    // =========================================================================
#ifdef __DAV_C310_CUBE__
    (void)w_gm;
    (void)out_indices_gm;
    (void)out_cand_indices_gm;
    (void)out_cand_lengths_gm;
    (void)ws_shard_scores;
    (void)ws_shard_indices;
    (void)ws_shard_counts;
    (void)ws_block_max;

    // Targeted scalar D-cache invalidation for BladeRT no_dcci=True replay safety.
    dsv41::dcci_no_dsb(params_i32_gm, 64ull);
    dsv41::dcci_no_dsb(cu_seqlens_q_gm, 64ull);
    dsv41::dcci_no_dsb(seqused_q_gm, 64ull);
    dsv41::dcci_no_dsb(positions_or_seqk_gm, kMaxT * 8ull);
    dsv41::dcci_no_dsb(aux_res_k_gm, 64ull);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    const uint32_t T                = static_cast<uint32_t>(params_i32_gm[0]);
    const uint32_t bs               = static_cast<uint32_t>(params_i32_gm[1]);
    const uint32_t max_pages        = static_cast<uint32_t>(params_i32_gm[2]);
    const uint32_t cmp_ratio        = static_cast<uint32_t>(params_i32_gm[3]);
    uint32_t topk                   = static_cast<uint32_t>(params_i32_gm[4]);
    const uint32_t emit_candidates  = static_cast<uint32_t>(params_i32_gm[5]);
    uint32_t cand_topk_blocks       = static_cast<uint32_t>(params_i32_gm[7]);
    const uint32_t mode_flag        = static_cast<uint32_t>(params_i32_gm[8]);
    const uint32_t max_idx_pages    = static_cast<uint32_t>(params_i32_gm[9]);
    const uint32_t tp_rank          = static_cast<uint32_t>(params_i32_gm[10]);
    const uint32_t tp_world         = static_cast<uint32_t>(params_i32_gm[11]);
    const uint32_t s8_min_tiles     = static_cast<uint32_t>(params_i32_gm[12]);

    if (T == 0u || T > kMaxT || bs == 0u || bs > kMaxBs || cmp_ratio == 0u) {
        return;
    }
    if (topk == 0u || topk > kTopKMax) topk = kTopKMax;
    if (cand_topk_blocks == 0u || cand_topk_blocks > kCandTopKMax) cand_topk_blocks = kCandTopKMax;

    const uint32_t max_vis_cap = (cmp_ratio == 1u)
        ? (max_pages * 128u) : (max_pages * 64u);
    const uint32_t max_cap_clamped = (max_vis_cap < kMaxCandBlocks * kCandBlockSize)
        ? max_vis_cap : (kMaxCandBlocks * kCandBlockSize);

    // Uniform early-exit check identical across all 32 AICs & 64 AIVs before any cross-core sync:
    // if every token's eff_t fits inside topk (and cand_topk_blocks when enabled), Stage 2 emits
    // exact iota + -1 padding without touching any Cube scores or workspace.
    uint32_t max_eff_all = 0u;
    for (uint32_t t = 0u; t < T; ++t) {
        uint32_t tb = 0u, tr = 0u;
        for (uint32_t b = 0u; b < bs; ++b) {
            const uint32_t qb = static_cast<uint32_t>(cu_seqlens_q_gm[b]);
            const uint32_t qe = static_cast<uint32_t>(cu_seqlens_q_gm[b + 1u]);
            if (t >= qb && t < qe) {
                tb = b;
                tr = t - qb;
                break;
            }
        }
        const int64_t pos_t = ((mode_flag & 1u) != 0u)
            ? reinterpret_cast<__gm__ const int64_t*>(positions_or_seqk_gm)[t] : 0;
        const int32_t seqk_b = ((mode_flag & 1u) == 0u)
            ? reinterpret_cast<__gm__ const int32_t*>(positions_or_seqk_gm)[tb] : 0;
        const int32_t res_b = ((mode_flag & 1u) == 0u && cmp_ratio > 1u) ? aux_res_k_gm[tb] : 0;
        const uint32_t e = compute_eff_keys(
            t, tr, tb, seqused_q_gm[tb], cmp_ratio, mode_flag, max_cap_clamped, pos_t, seqk_b, res_b);
        if (e > max_eff_all) max_eff_all = e;
    }
    const uint32_t cand_eff_lim = cand_topk_blocks * kCandBlockSize;
    const bool skip_scoring =
        (max_eff_all <= topk) && (emit_candidates == 0u || max_eff_all <= cand_eff_lim);
    if (!skip_scoring) {

    uint32_t my_b = 0u, shard_beg = 0u, my_shards = 1u, local_s = 0u;
    resolve_shard_assignment(blk, bs, my_b, shard_beg, my_shards, local_s);
    (void)shard_beg;

    const uint32_t q_beg = static_cast<uint32_t>(cu_seqlens_q_gm[my_b]);
    const uint32_t q_end = static_cast<uint32_t>(cu_seqlens_q_gm[my_b + 1u]);
    uint32_t q_len = (q_end > q_beg) ? (q_end - q_beg) : 0u;
    if (q_len > kMaxQPerReq) q_len = kMaxQPerReq;

    const int32_t uq_b = seqused_q_gm[my_b];
    uint32_t max_eff_b = 0u;
    for (uint32_t r = 0u; r < q_len; ++r) {
        const uint32_t t = q_beg + r;
        const int64_t pos_t = ((mode_flag & 1u) != 0u)
            ? reinterpret_cast<__gm__ const int64_t*>(positions_or_seqk_gm)[t] : 0;
        const int32_t seqk_b = ((mode_flag & 1u) == 0u)
            ? reinterpret_cast<__gm__ const int32_t*>(positions_or_seqk_gm)[my_b] : 0;
        const int32_t res_b = ((mode_flag & 1u) == 0u && cmp_ratio > 1u) ? aux_res_k_gm[my_b] : 0;
        const uint32_t e = compute_eff_keys(
            t, r, my_b, uq_b, cmp_ratio, mode_flag, max_cap_clamped, pos_t, seqk_b, res_b);
        if (e > max_eff_b) max_eff_b = e;
    }

    const bool req_skip = (q_end <= q_beg + kMaxQPerReq)
        && (max_eff_b <= topk) && (emit_candidates == 0u || max_eff_b <= cand_eff_lim);
    const uint32_t total_pages_b = req_skip ? 0u : ((max_eff_b + kIdxPageKeys - 1u) / kIdxPageKeys);
    const uint32_t total_tiles = (total_pages_b + 1u) >> 1;
    uint32_t rank_ti_beg = 0u, rank_tiles = total_tiles;
    (void)compute_s8_tile_range(
        total_tiles, emit_candidates, tp_rank, tp_world, s8_min_tiles, rank_ti_beg, rank_tiles);
    const uint32_t base_ti = rank_tiles / my_shards;
    const uint32_t rem_ti  = rank_tiles % my_shards;
    const uint32_t ti_beg  = rank_ti_beg + local_s * base_ti + ((local_s < rem_ti) ? local_s : rem_ti);
    const uint32_t my_tiles = base_ti + ((local_s < rem_ti) ? 1u : 0u);
    const uint32_t pg_beg = ti_beg * 2u;
    const uint32_t pg_end_raw = (ti_beg + my_tiles) * 2u;
    const uint32_t pg_end = (pg_end_raw < total_pages_b) ? pg_end_raw : total_pages_b;

    // L1 layout (50 KiB / 512 KiB):
    //   q0_l1   [0 .. 6144)      : sub0 n0<=3 tokens x 2048 B ([K1=2, M0/16, 16, 32B])
    //   q1_l1   [6144 .. 12288)  : sub1 n1<=3 tokens x 2048 B ([K1=2, M1/16, 16, 32B])
    //   q0_sc   [12288 .. 12672) : sub0 n0<=3 tokens x 128 B  ([M0/16, K1=2, 16, 2B])
    //   q1_sc   [12800 .. 13184) : sub1 n1<=3 tokens x 128 B  ([M1/16, K1=2, 16, 2B])
    //   k_l1[4] [16384 .. 49152) : 4 slots x 8192 B ([K1=2, N1=8, 16, 32B])
    //   k_sc[4] [49152 .. 51200) : 4 slots x 512 B  ([N1=8, K1=2, 16, 2B])
    // L0A layout (14 KiB / 64 KiB): lhs_sub0 @ 0, lhs_sub1 @ 8192 (L0A_MX @ 0, 512).
    // L0B layout (32 KiB / 64 KiB): 4 slots x 8192 B (L0B_MX @ 0, 512, 1024, 1536).
    // L0C layout (192 KiB / 256 KiB): 2 slots x (acc_sub0 48 KiB + acc_sub1 48 KiB).
    if (my_tiles > 0u && q_len > 0u) {
        const uint32_t n0 = (q_len < kMaxLocalToksPerAiv) ? q_len : kMaxLocalToksPerAiv;
        const uint32_t n1 = (q_len > kMaxLocalToksPerAiv) ? (q_len - kMaxLocalToksPerAiv) : 0u;
        const uint32_t m0 = n0 * kHeads;
        const uint32_t m1 = n1 * kHeads;
        const uint32_t m0_16 = n0 * 2u;
        const uint32_t m1_16 = n1 * 2u;

        auto* q0_l1    = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(0u));
        auto* q1_l1    = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(6144u));
        auto* q0_sc_l1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(12288u));
        auto* q1_sc_l1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(12800u));

        constexpr uint64_t cfg_dn = (2ULL << 32) | 0x10001ULL;
        constexpr uint64_t cfg128 = (static_cast<uint64_t>(kTileKeys) << 32) | 0x10001ULL;

        // Preload Q FP4 codes (nd2nz) & E8M0 scales (dn2nz) directly from GM -> L1 (zero AIV pack/rdz!).
        asc_set_gm2l1_nz_para((static_cast<uint64_t>(m0) << 32) | 0x10001ULL);
        asc_copy_gm2l1_nd2nz(
            q0_l1,
            const_cast<__gm__ uint8_t*>(q_gm + static_cast<uint64_t>(q_beg) * 2048ull),
            kPackedD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            m0, kPackedD, 0u, false);
        asc_set_gm2l1_nz_para(cfg_dn);
        asc_copy_gm2l1_dn2nz(
            reinterpret_cast<__cbuf__ int16_t*>(q0_sc_l1),
            reinterpret_cast<__gm__ int16_t*>(
                const_cast<__gm__ uint8_t*>(descale_q_gm + static_cast<uint64_t>(q_beg) * 128ull)),
            kScaleD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            2u, m0, 0u, false);
        if (n1 > 0u) {
            asc_set_gm2l1_nz_para((static_cast<uint64_t>(m1) << 32) | 0x10001ULL);
            asc_copy_gm2l1_nd2nz(
                q1_l1,
                const_cast<__gm__ uint8_t*>(q_gm + static_cast<uint64_t>(q_beg + n0) * 2048ull),
                kPackedD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                m1, kPackedD, 0u, false);
            asc_set_gm2l1_nz_para(cfg_dn);
            asc_copy_gm2l1_dn2nz(
                reinterpret_cast<__cbuf__ int16_t*>(q1_sc_l1),
                reinterpret_cast<__gm__ int16_t*>(
                    const_cast<__gm__ uint8_t*>(
                        descale_q_gm + static_cast<uint64_t>(q_beg + n0) * 128ull)),
                kScaleD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                2u, m1, 0u, false);
        }

        // Overlap sliced block_tables[my_b, :] D-cache invalidation with Q GM->L1 DMA.
        const auto* bt_row = block_tables_gm + static_cast<uint64_t>(my_b) * max_pages;
        const uint32_t bt_beg = (cmp_ratio == 1u) ? (pg_beg >> 1) : pg_beg;
        const uint32_t bt_end_raw = (cmp_ratio == 1u) ? ((pg_end + 1u) >> 1) : pg_end;
        const uint32_t bt_end = (bt_end_raw < max_pages) ? bt_end_raw : max_pages;
        if (bt_end > bt_beg) {
            dsv41::dcci_range(bt_row + bt_beg, static_cast<uint64_t>(bt_end - bt_beg) * 4ull);
        }

        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

        // Keep sub0 & sub1 Q codes + scales 100% resident in L0A / L0A_MX across all K-tiles!
        auto* lhs_sub0 = reinterpret_cast<__ca__ MX4Code*>(asc_get_phy_buf_addr(0u));
        auto* lhs_sub1 = reinterpret_cast<__ca__ MX4Code*>(asc_get_phy_buf_addr(8192u));
        asc_copy_l12l0a(lhs_sub0, reinterpret_cast<__cbuf__ MX4Code*>(q0_l1),
                        0, 0, m0_16, 2, m0_16, m0_16);
        asc_copy_l12l0a_mx(reinterpret_cast<uint64_t>(lhs_sub0) / 16u,
                           reinterpret_cast<__cbuf__ MXScale*>(q0_sc_l1),
                           0, 0, m0_16, 2, 2, 2);
        if (n1 > 0u) {
            asc_copy_l12l0a(lhs_sub1, reinterpret_cast<__cbuf__ MX4Code*>(q1_l1),
                            0, 0, m1_16, 2, m1_16, m1_16);
            asc_copy_l12l0a_mx(reinterpret_cast<uint64_t>(lhs_sub1) / 16u,
                               reinterpret_cast<__cbuf__ MXScale*>(q1_sc_l1),
                               0, 0, m1_16, 2, 2, 2);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID6);
        asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID6);

        asc_set_l0c_copy_nz_para(1, 0, 0);

        constexpr uint32_t kKSlots = 4u;
        uint32_t slot_ub = 0u;
        for (uint32_t ti = 0u; ti < my_tiles; ++ti) {
            const uint32_t slot_k = ti & 3u;
            const uint32_t slot_c = ti & 1u;
            const event_t ev_k = (slot_k == 0u) ? EVENT_ID0
                : ((slot_k == 1u) ? EVENT_ID1 : ((slot_k == 2u) ? EVENT_ID2 : EVENT_ID3));
            const event_t ev_m = ev_k;
            const event_t ev_f = slot_c ? EVENT_ID5 : EVENT_ID4;

            const uint32_t pg0 = pg_beg + ti * 2u;
            const bool has_p1 = (pg0 + 1u < pg_end);
            const uint32_t phys0 = map_phys_page64(bt_row, pg0, cmp_ratio, max_pages, max_idx_pages);
            const uint32_t phys1 = has_p1
                ? map_phys_page64(bt_row, pg0 + 1u, cmp_ratio, max_pages, max_idx_pages) : phys0;
            const bool contig_128 = has_p1 && (phys1 == phys0 + 1u);

            auto* k_slot_l1 = reinterpret_cast<__cbuf__ uint8_t*>(
                asc_get_phy_buf_addr(16384u + slot_k * 8192u));
            auto* k_sc_slot = reinterpret_cast<__cbuf__ uint8_t*>(
                asc_get_phy_buf_addr(49152u + slot_k * 512u));

            if (ti >= kKSlots) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev_k);
            if (contig_128) {
                asc_set_gm2l1_nz_para(cfg128);
                asc_copy_gm2l1_nd2nz(
                    k_slot_l1,
                    const_cast<__gm__ uint8_t*>(k_gm + static_cast<uint64_t>(phys0) * 4096ull),
                    kPackedD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                    kTileKeys, kPackedD, 0u, false);
                asc_set_gm2l1_nz_para(cfg_dn);
                asc_copy_gm2l1_dn2nz(
                    reinterpret_cast<__cbuf__ int16_t*>(k_sc_slot),
                    reinterpret_cast<__gm__ int16_t*>(
                        const_cast<__gm__ uint8_t*>(
                            descale_k_gm + static_cast<uint64_t>(phys0) * 256ull)),
                    kScaleD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                    2u, kTileKeys, 0u, false);
            } else {
                // Two 64-key pages into single 128-key NZ tile (dst_c0_stride=128 -> +2048 B for pg1).
                asc_set_gm2l1_nz_para(cfg128);
                asc_copy_gm2l1_nd2nz(
                    k_slot_l1,
                    const_cast<__gm__ uint8_t*>(k_gm + static_cast<uint64_t>(phys0) * 4096ull),
                    kPackedD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                    kIdxPageKeys, kPackedD, 0u, false);
                asc_copy_gm2l1_nd2nz(
                    k_slot_l1 + 2048u,
                    const_cast<__gm__ uint8_t*>(k_gm + static_cast<uint64_t>(phys1) * 4096ull),
                    kPackedD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                    kIdxPageKeys, kPackedD, 0u, false);
                asc_set_gm2l1_nz_para(cfg_dn);
                asc_copy_gm2l1_dn2nz(
                    reinterpret_cast<__cbuf__ int16_t*>(k_sc_slot),
                    reinterpret_cast<__gm__ int16_t*>(
                        const_cast<__gm__ uint8_t*>(
                            descale_k_gm + static_cast<uint64_t>(phys0) * 256ull)),
                    kScaleD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                    2u, kIdxPageKeys, 0u, false);
                asc_copy_gm2l1_dn2nz(
                    reinterpret_cast<__cbuf__ int16_t*>(k_sc_slot + 256u),
                    reinterpret_cast<__gm__ int16_t*>(
                        const_cast<__gm__ uint8_t*>(
                            descale_k_gm + static_cast<uint64_t>(phys1) * 256ull)),
                    kScaleD, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                    2u, kIdxPageKeys, 0u, false);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev_k);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev_k);

            if (ti >= kKSlots) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_m);
            auto* rhs_k = reinterpret_cast<__cb__ MX4Code*>(asc_get_phy_buf_addr(slot_k * 8192u));
            asc_copy_l12l0b(rhs_k, reinterpret_cast<__cbuf__ MX4Code*>(k_slot_l1),
                            0, 0, 8, 2, 8, 8);
            asc_copy_l12l0b_mx(reinterpret_cast<uint64_t>(rhs_k) / 16u,
                               reinterpret_cast<__cbuf__ MXScale*>(k_sc_slot),
                               0, 0, 8, 2, 2, 2);
            if (ti + kKSlots < my_tiles) {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev_k);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, ev_m);
            asc_sync_wait(PIPE_MTE1, PIPE_M, ev_m);

            if (ti >= 2u) asc_sync_wait(PIPE_FIX, PIPE_M, ev_f);
            auto* acc_sub0 = reinterpret_cast<__cc__ float*>(
                asc_get_phy_buf_addr(slot_c * 98304u));
            auto* acc_sub1 = reinterpret_cast<__cc__ float*>(
                asc_get_phy_buf_addr(slot_c * 98304u + 49152u));
            asc_mmad_mx(acc_sub0, lhs_sub0, rhs_k, m0, 128u, kTileKeys,
                        asc_unit_flag_mode::DISABLE, true, false, true);
            if (n1 > 0u) {
                asc_mmad_mx(acc_sub1, lhs_sub1, rhs_k, m1, 128u, kTileKeys,
                            asc_unit_flag_mode::DISABLE, true, false, true);
            }
            if (ti + kKSlots < my_tiles) {
                asc_sync_notify(PIPE_M, PIPE_MTE1, ev_m);
            }
            asc_sync_notify(PIPE_M, PIPE_FIX, ev_f);
            asc_sync_wait(PIPE_M, PIPE_FIX, ev_f);

            // Direct hardware L0C -> AIV UB into 3-slot UB ring (zero GM handoff bounce!).
            // Wait on ti == 0 for paired AIV Stage-1 entry handshake so FixPipe can never
            // clobber a prior op's AIV UB in back-to-back BladeRT GraphUnit chains.
            auto* qk_ub_dst = reinterpret_cast<__ubuf__ bfloat16_t*>(
                asc_get_phy_buf_addr(kUbQkRingOff + slot_ub * kQkSlotBytes));
            if (ti == 0u || ti >= kUbRingSlots) {
                asc_sync_intra_wait(PIPE_FIX, kSyncQkConsumedSub0Base + slot_ub);
            }
            copy_l0c2ub_f32_to_bf16_nd(
                qk_ub_dst, acc_sub0, static_cast<uint16_t>(m0), static_cast<uint16_t>(kTileKeys), false);
            asc_sync_intra_arrive(PIPE_FIX, kSyncQkReadySub0Base + slot_ub);

            if (n1 > 0u) {
                if (ti == 0u || ti >= kUbRingSlots) {
                    asc_sync_intra_wait(PIPE_FIX, kSyncQkConsumedSub1Base + slot_ub);
                }
                copy_l0c2ub_f32_to_bf16_nd(
                    qk_ub_dst, acc_sub1, static_cast<uint16_t>(m1), static_cast<uint16_t>(kTileKeys), true);
                asc_sync_intra_arrive(PIPE_FIX, kSyncQkReadySub1Base + slot_ub);
            }

            if (ti + 2u < my_tiles) {
                asc_sync_notify(PIPE_FIX, PIPE_M, ev_f);
            }
            if (++slot_ub == kUbRingSlots) slot_ub = 0u;
        }
    }
    }  // if (!skip_scoring)
    // Wait for all 64 AIVs to finish Stage 2 writes before AIC returns in BladeRT GraphUnit.
    dsv41::rendezvous<11u, true>();
#endif  // __DAV_C310_CUBE__

    // =========================================================================
    // VECTOR PATH (64 AIVs)
    // =========================================================================
#ifdef __DAV_C310_VEC__
    (void)q_gm;
    (void)descale_q_gm;
    (void)k_gm;
    (void)descale_k_gm;
    (void)block_tables_gm;

    const uint32_t sub = static_cast<uint32_t>(get_subblockid());
    const uint32_t pid = blk * 2u + sub;
    constexpr auto st_lv = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;

    // Persistent metadata region [0..1024) kept across Stage 0, 1, and 2.
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0u));
    auto* params_ub   = reinterpret_cast<__ubuf__ int32_t*>(ub + 0u);     // 64 B
    auto* cu_q_ub     = reinterpret_cast<__ubuf__ int32_t*>(ub + 64u);    // 64 B
    auto* seq_q_ub    = reinterpret_cast<__ubuf__ int32_t*>(ub + 128u);   // 64 B
    auto* aux_res_ub  = reinterpret_cast<__ubuf__ int32_t*>(ub + 192u);   // 64 B
    auto* pos_seqk_ub = ub + 256u;                                        // 512 B (<= 64 * 8 B)
    auto* wins_ub     = reinterpret_cast<__ubuf__ uint64_t*>(ub + 768u);  // 64 B (8 x uint64 windows)

    // Load small metadata via MTE2 DMA (always coherent even with BladeRT no_dcci=True!).
    asc_copy_gm2ub_align(params_ub, const_cast<__gm__ int32_t*>(params_i32_gm), 64u);
    asc_copy_gm2ub_align(cu_q_ub, const_cast<__gm__ int32_t*>(cu_seqlens_q_gm), 64u);
    asc_copy_gm2ub_align(seq_q_ub, const_cast<__gm__ int32_t*>(seqused_q_gm), 64u);
    asc_copy_gm2ub_align(aux_res_ub, const_cast<__gm__ int32_t*>(aux_res_k_gm), 32u);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const uint32_t T                = static_cast<uint32_t>(params_ub[0]);
    const uint32_t bs               = static_cast<uint32_t>(params_ub[1]);
    const uint32_t max_pages        = static_cast<uint32_t>(params_ub[2]);
    const uint32_t cmp_ratio        = static_cast<uint32_t>(params_ub[3]);
    uint32_t topk                   = static_cast<uint32_t>(params_ub[4]);
    const uint32_t emit_candidates  = static_cast<uint32_t>(params_ub[5]);
    uint32_t cand_topk_blocks       = static_cast<uint32_t>(params_ub[7]);
    const uint32_t mode_flag        = static_cast<uint32_t>(params_ub[8]);
    const uint32_t max_idx_pages    = static_cast<uint32_t>(params_ub[9]);
    const uint32_t tp_rank          = static_cast<uint32_t>(params_ub[10]);
    const uint32_t tp_world         = static_cast<uint32_t>(params_ub[11]);
    const uint32_t s8_min_tiles     = static_cast<uint32_t>(params_ub[12]);

    if (T == 0u || T > kMaxT || bs == 0u || bs > kMaxBs || cmp_ratio == 0u) {
        return;
    }
    if (topk == 0u || topk > kTopKMax) topk = kTopKMax;
    if (cand_topk_blocks == 0u || cand_topk_blocks > kCandTopKMax) cand_topk_blocks = kCandTopKMax;

    const uint32_t pos_bytes = ((mode_flag & 1u) != 0u)
        ? ((T * 8u + 31u) & ~31u) : ((bs * 4u + 31u) & ~31u);
    asc_copy_gm2ub_align(pos_seqk_ub, const_cast<__gm__ uint8_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(positions_or_seqk_gm)), pos_bytes);
    if (tp_world == 8u) {
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ int32_t*>(wins_ub),
            const_cast<__gm__ int32_t*>(params_i32_gm + 16u), 64u);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);

    const uint32_t max_vis_cap = (cmp_ratio == 1u)
        ? (max_pages * 128u) : (max_pages * 64u);
    const uint32_t max_cap_clamped = (max_vis_cap < kMaxCandBlocks * kCandBlockSize)
        ? max_vis_cap : (kMaxCandBlocks * kCandBlockSize);

    auto get_eff = [&](uint32_t t, uint32_t r, uint32_t b) __aicore__ -> uint32_t {
        const int64_t pos_t = ((mode_flag & 1u) != 0u)
            ? reinterpret_cast<__ubuf__ int64_t*>(pos_seqk_ub)[t] : 0;
        const int32_t seqk_b = ((mode_flag & 1u) == 0u)
            ? reinterpret_cast<__ubuf__ int32_t*>(pos_seqk_ub)[b] : 0;
        const int32_t res_b = ((mode_flag & 1u) == 0u && cmp_ratio > 1u) ? aux_res_ub[b] : 0;
        return compute_eff_keys(
            t, r, b, seq_q_ub[b], cmp_ratio, mode_flag, max_cap_clamped, pos_t, seqk_b, res_b);
    };

    // Identical uniform early-exit decision to AIC: if every token skips scoring, bypass Stage 0+1
    // and all inter-core barriers completely and jump straight to Stage 2 output writing.
    uint32_t max_eff_all = 0u;
    for (uint32_t t = 0u; t < T; ++t) {
        uint32_t tb = 0u, tr = 0u;
        for (uint32_t b = 0u; b < bs; ++b) {
            const uint32_t qb = static_cast<uint32_t>(cu_q_ub[b]);
            const uint32_t qe = static_cast<uint32_t>(cu_q_ub[b + 1u]);
            if (t >= qb && t < qe) {
                tb = b;
                tr = t - qb;
                break;
            }
        }
        const uint32_t e = get_eff(t, tr, tb);
        if (e > max_eff_all) max_eff_all = e;
    }
    const uint32_t cand_eff_lim = cand_topk_blocks * kCandBlockSize;
    const bool skip_scoring =
        (max_eff_all <= topk) && (emit_candidates == 0u || max_eff_all <= cand_eff_lim);

    if (!skip_scoring) {
    // Stage 1 UB map (peak = 161,792 B = 158.00 KiB <= 192 KiB; 34 KiB headroom):
    //   [0 .. 1024)       : persistent metadata (params/cu_q/seq_q/aux_res/pos_seqk)
    //   [1024 .. 1536)    : w_f32_ub      (512 B; dedicated, disjoint from qk_tile_ub!)
    //   [1536 .. 2304)    : w_bf16_ub     (768 B = 3 x 256 B)
    //   [2304 .. 2560)    : cnt_stage_ub  (256 B = 3 x 32 B staged shard counts)
    //   [2560 .. 76288)   : qk_tile_ub    (73,728 B = 3 x 24,576 B; 512B-aligned L0C->UB ring)
    //   [76288 .. 82432)  : bmax_trunk_ub (6,144 B = 3 x 1,024 x 2 B)
    //   [82432 .. 134656) : buf_sc_ub     (52,224 B = 3 x 8,704 x 2 B)
    //   [134656 .. 140800): run_idx_ub    (6,144 B = 3 x 512 x 4 B)
    //   [140800 .. 158720): merge_pos_ub  (17,920 B = (8,704 + 256) x 2 B)
    //   [158720 .. 159744): tmp_new_sc    (1,024 B = 512 x 2 B)
    //   [159744 .. 161792): tmp_new_idx   (2,048 B = 512 x 4 B)
    auto* w_f32_ub      = reinterpret_cast<__ubuf__ float*>(ub + 1024u);
    auto* w_bf16_ub     = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 1536u);
    auto* cnt_stage_ub  = reinterpret_cast<__ubuf__ uint32_t*>(ub + 2304u);
    auto* qk_tile_ub    = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + kUbQkRingOff);
    auto* bmax_trunk_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 76288u);
    auto* buf_sc_ub     = reinterpret_cast<__ubuf__ uint16_t*>(ub + 82432u);
    auto* run_idx_ub    = reinterpret_cast<__ubuf__ int32_t*>(ub + 134656u);
    auto* merge_pos_ub  = reinterpret_cast<__ubuf__ uint16_t*>(ub + 140800u);
    auto* tmp_new_sc    = reinterpret_cast<__ubuf__ uint16_t*>(ub + 158720u);
    auto* tmp_new_idx   = reinterpret_cast<__ubuf__ int32_t*>(ub + 159744u);

    uint32_t my_b = 0u, shard_beg = 0u, my_shards = 1u, local_s = 0u;
    resolve_shard_assignment(blk, bs, my_b, shard_beg, my_shards, local_s);
    (void)shard_beg;

    const uint32_t q_beg = static_cast<uint32_t>(cu_q_ub[my_b]);
    const uint32_t q_end = static_cast<uint32_t>(cu_q_ub[my_b + 1u]);
    uint32_t q_len = (q_end > q_beg) ? (q_end - q_beg) : 0u;
    if (q_len > kMaxQPerReq) q_len = kMaxQPerReq;

    uint32_t max_eff_b = 0u;
    uint32_t my_eff[kMaxLocalToksPerAiv] = {0u, 0u, 0u};
    const uint32_t my_r_beg = sub * kMaxLocalToksPerAiv;
    uint32_t my_n_toks = 0u;
    if (my_r_beg < q_len) {
        my_n_toks = q_len - my_r_beg;
        if (my_n_toks > kMaxLocalToksPerAiv) my_n_toks = kMaxLocalToksPerAiv;
    }
    for (uint32_t r = 0u; r < q_len; ++r) {
        const uint32_t e = get_eff(q_beg + r, r, my_b);
        if (e > max_eff_b) max_eff_b = e;
        if (r >= my_r_beg && r < my_r_beg + my_n_toks) {
            my_eff[r - my_r_beg] = e;
        }
    }

    const bool req_skip = (q_end <= q_beg + kMaxQPerReq)
        && (max_eff_b <= topk) && (emit_candidates == 0u || max_eff_b <= cand_eff_lim);
    const uint32_t total_pages_b = req_skip ? 0u : ((max_eff_b + kIdxPageKeys - 1u) / kIdxPageKeys);
    const uint32_t total_tiles = (total_pages_b + 1u) >> 1;
    uint32_t rank_ti_beg = 0u, rank_tiles = total_tiles;
    (void)compute_s8_tile_range(
        total_tiles, emit_candidates, tp_rank, tp_world, s8_min_tiles, rank_ti_beg, rank_tiles);
    const uint32_t base_ti = rank_tiles / my_shards;
    const uint32_t rem_ti  = rank_tiles % my_shards;
    const uint32_t ti_beg  = rank_ti_beg + local_s * base_ti + ((local_s < rem_ti) ? local_s : rem_ti);
    const uint32_t my_tiles = base_ti + ((local_s < rem_ti) ? 1u : 0u);
    const uint32_t pg_beg = ti_beg * 2u;
    (void)max_idx_pages;

    // Preload my tokens' FP32 head weights into dedicated w_f32_ub -> w_bf16_ub (100% symmetric sub0/sub1).
    if (my_tiles > 0u && my_n_toks > 0u) {
        const uint32_t t_beg = q_beg + my_r_beg;
        asc_copy_gm2ub_align(
            w_f32_ub,
            const_cast<__gm__ float*>(w_gm + static_cast<uint64_t>(t_beg) * kHeads),
            my_n_toks * 128u);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
        vf_convert_w_batch_f32_to_bf16(w_bf16_ub, w_f32_ub, my_n_toks);
        // Ensure VST writes to w_bf16_ub are visible before tile-0 asc_loadalign_brc VLD,
        // and signal AIC that AIV UB[2560..76288) is safe to receive tile-0 FixPipe writes.
        asc_sync_pipe(PIPE_V);
        asc_sync_intra_arrive(PIPE_V, kSyncQkConsumedSub0Base);
    }

    // =========================================================================
    // Stage 1 (AIV): 100% symmetric sub0/sub1 direct-UB 3-slot ring consumer +
    //                3-token interleaved reduction + zero-copy 8192-trunk Top-K
    // =========================================================================
    uint32_t run_cnt[kMaxLocalToksPerAiv]    = {0u, 0u, 0u};
    uint32_t trunk_len[kMaxLocalToksPerAiv]  = {0u, 0u, 0u};
    uint32_t trunk_base[kMaxLocalToksPerAiv] = {0u, 0u, 0u};

    auto flush_trunk = [&](uint32_t lt) __aicore__ {
        const uint32_t tlen = trunk_len[lt];
        if (tlen == 0u) return;
        const uint32_t rcnt = run_cnt[lt];
        const uint32_t trunk_off = (rcnt + 127u) & ~127u;
        const uint32_t tot = rcnt + tlen;
        const uint32_t tbase = trunk_base[lt];
        __ubuf__ uint16_t* buf_sc = buf_sc_ub + lt * kBufScStride;
        __ubuf__ int32_t*  r_ix   = run_idx_ub + lt * kTopKMax;

        // Kick off buffered bmax trunk DMA (<= 2,048 B) asynchronously on PIPE_MTE3
        // ONLY when Stage 2b actually reads ws_block_max (eff > cand_topk_blocks * 8).
        const bool need_bmax = (emit_candidates != 0u) && (my_eff[lt] > cand_eff_lim);
        if (need_bmax) {
            const uint32_t t = q_beg + my_r_beg + lt;
            const uint32_t blk_off = tbase >> 3;
            const uint32_t bmax_bytes = ((tlen + kTileKeys - 1u) / kTileKeys) * 32u;
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_copy_ub2gm_align(
                ws_block_max + static_cast<uint64_t>(t) * kMaxCandBlocks + blk_off,
                bmax_trunk_ub + lt * kBmaxTrunkStride,
                1u, bmax_bytes, st_lv, bmax_bytes, bmax_bytes);
        }

        // Only reachable for non-128-multiple topk on trunk >= 1 (0 cost for topk=512).
        if (trunk_off != rcnt) {
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID5);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID5);
            for (uint32_t j = 0u; j < tlen; ++j) {
                buf_sc[rcnt + j] = buf_sc[trunk_off + j];
            }
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID5);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID5);
        }

        if (tot <= topk) {
            // Scores are already in-place at buf_sc[0..tot); fill indices via SIMD (rcnt == 0 here).
            vf_fill_iota_u32(r_ix + rcnt, tbase, tlen);
            run_cnt[lt] = tot;
        } else {
            asc_sync_pipe(PIPE_V);
            vf_radix_topk_u16<false>(merge_pos_ub, nullptr, buf_sc, tot, topk);
            asc_sync_pipe(PIPE_V);
            vf_gather_trunk_topk(tmp_new_sc, tmp_new_idx, buf_sc, r_ix, merge_pos_ub, rcnt, tbase, topk);
            asc_sync_pipe(PIPE_V);
            vf_copy_topk_back(buf_sc, tmp_new_sc, r_ix, tmp_new_idx, topk);
            asc_sync_pipe(PIPE_V);
            run_cnt[lt] = topk;
        }
        trunk_len[lt] = 0u;

        if (need_bmax) {
            asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID5);
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID5);
        }
    };

    if (my_tiles > 0u && my_n_toks > 0u) {
        const uint32_t bmax_mask_3tok =
            ((emit_candidates != 0u && my_eff[0] > cand_eff_lim) ? 1u : 0u) |
            ((emit_candidates != 0u && my_eff[1] > cand_eff_lim) ? 2u : 0u) |
            ((emit_candidates != 0u && my_eff[2] > cand_eff_lim) ? 4u : 0u);
        uint32_t slot_ub = 0u;

        for (uint32_t ti = 0u; ti < my_tiles; ++ti) {
            const uint32_t pg0 = pg_beg + ti * 2u;
            const uint32_t tile_key_base = pg0 * kIdxPageKeys;

            if (ti + 1u < my_tiles
                    && my_n_toks == 3u
                    && tile_key_base + 2u * kTileKeys <= my_eff[0]
                    && tile_key_base + 2u * kTileKeys <= my_eff[1]
                    && tile_key_base + 2u * kTileKeys <= my_eff[2]
                    && trunk_len[0] + 2u * kTileKeys <= kTrunkCap
                    && trunk_len[1] + 2u * kTileKeys <= kTrunkCap
                    && trunk_len[2] + 2u * kTileKeys <= kTrunkCap) {
                const uint32_t slot_a = slot_ub;
                const uint32_t slot_b = (slot_a + 1u == kUbRingSlots) ? 0u : (slot_a + 1u);
                asc_sync_intra_wait(PIPE_V, kSyncQkReadySub0Base + slot_a);
                asc_sync_intra_wait(PIPE_V, kSyncQkReadySub0Base + slot_b);
                for (uint32_t lt = 0u; lt < 3u; ++lt) {
                    if (trunk_len[lt] == 0u) trunk_base[lt] = tile_key_base;
                }
                const uint32_t off0 = ((run_cnt[0] + 127u) & ~127u) + trunk_len[0];
                const uint32_t off1 = ((run_cnt[1] + 127u) & ~127u) + trunk_len[1];
                const uint32_t off2 = ((run_cnt[2] + 127u) & ~127u) + trunk_len[2];
                vf_reduce_2tiles_3toks_32_heads_bf16_and_bmax(
                    buf_sc_ub + 0u * kBufScStride + off0,
                    buf_sc_ub + 1u * kBufScStride + off1,
                    buf_sc_ub + 2u * kBufScStride + off2,
                    buf_sc_ub + 0u * kBufScStride + off0 + kTileKeys,
                    buf_sc_ub + 1u * kBufScStride + off1 + kTileKeys,
                    buf_sc_ub + 2u * kBufScStride + off2 + kTileKeys,
                    bmax_trunk_ub + 0u * kBmaxTrunkStride + (trunk_len[0] >> 3),
                    bmax_trunk_ub + 1u * kBmaxTrunkStride + (trunk_len[1] >> 3),
                    bmax_trunk_ub + 2u * kBmaxTrunkStride + (trunk_len[2] >> 3),
                    bmax_trunk_ub + 0u * kBmaxTrunkStride + ((trunk_len[0] + kTileKeys) >> 3),
                    bmax_trunk_ub + 1u * kBmaxTrunkStride + ((trunk_len[1] + kTileKeys) >> 3),
                    bmax_trunk_ub + 2u * kBmaxTrunkStride + ((trunk_len[2] + kTileKeys) >> 3),
                    qk_tile_ub + slot_a * kQkSlotElems,
                    qk_tile_ub + slot_b * kQkSlotElems,
                    w_bf16_ub, bmax_mask_3tok);
                trunk_len[0] += 2u * kTileKeys;
                trunk_len[1] += 2u * kTileKeys;
                trunk_len[2] += 2u * kTileKeys;
                if (ti + kUbRingSlots < my_tiles) {
                    asc_sync_intra_arrive(PIPE_V, kSyncQkConsumedSub0Base + slot_a);
                }
                if (ti + 1u + kUbRingSlots < my_tiles) {
                    asc_sync_intra_arrive(PIPE_V, kSyncQkConsumedSub0Base + slot_b);
                }
                slot_ub = (slot_b + 1u == kUbRingSlots) ? 0u : (slot_b + 1u);
                ++ti;
            } else {
                asc_sync_intra_wait(PIPE_V, kSyncQkReadySub0Base + slot_ub);
                __ubuf__ bfloat16_t* qk_slot = qk_tile_ub + slot_ub * kQkSlotElems;

                if (my_n_toks == 3u
                        && tile_key_base + kTileKeys <= my_eff[0]
                        && tile_key_base + kTileKeys <= my_eff[1]
                        && tile_key_base + kTileKeys <= my_eff[2]) {
                    for (uint32_t lt = 0u; lt < 3u; ++lt) {
                        if (trunk_len[lt] == 0u) trunk_base[lt] = tile_key_base;
                    }
                    const uint32_t off0 = ((run_cnt[0] + 127u) & ~127u) + trunk_len[0];
                    const uint32_t off1 = ((run_cnt[1] + 127u) & ~127u) + trunk_len[1];
                    const uint32_t off2 = ((run_cnt[2] + 127u) & ~127u) + trunk_len[2];
                    vf_reduce_3toks_32_heads_bf16_and_bmax(
                        buf_sc_ub + 0u * kBufScStride + off0,
                        buf_sc_ub + 1u * kBufScStride + off1,
                        buf_sc_ub + 2u * kBufScStride + off2,
                        bmax_trunk_ub + 0u * kBmaxTrunkStride + (trunk_len[0] >> 3),
                        bmax_trunk_ub + 1u * kBmaxTrunkStride + (trunk_len[1] >> 3),
                        bmax_trunk_ub + 2u * kBmaxTrunkStride + (trunk_len[2] >> 3),
                        qk_slot, w_bf16_ub, bmax_mask_3tok);
                    trunk_len[0] += kTileKeys;
                    trunk_len[1] += kTileKeys;
                    trunk_len[2] += kTileKeys;
                } else {
                    for (uint32_t lt = 0u; lt < my_n_toks; ++lt) {
                        const uint32_t eff_lt = my_eff[lt];
                        if (tile_key_base >= eff_lt) continue;

                        uint32_t valid_n = eff_lt - tile_key_base;
                        if (valid_n > kTileKeys) valid_n = kTileKeys;
                        if (trunk_len[lt] == 0u) trunk_base[lt] = tile_key_base;

                        const uint32_t trunk_off = (run_cnt[lt] + 127u) & ~127u;
                        const uint32_t need_bmax =
                            (emit_candidates != 0u && eff_lt > cand_eff_lim) ? 1u : 0u;
                        vf_reduce_32_heads_bf16_and_bmax(
                            buf_sc_ub + lt * kBufScStride + trunk_off + trunk_len[lt],
                            bmax_trunk_ub + lt * kBmaxTrunkStride + (trunk_len[lt] >> 3),
                            qk_slot + lt * (kHeads * kTileKeys),
                            w_bf16_ub + lt * 128u,
                            valid_n,
                            need_bmax);
                        trunk_len[lt] += valid_n;
                    }
                }

                // Release UB slot immediately before any trunk flush so AIC runs up to 3 tiles ahead.
                if (ti + kUbRingSlots < my_tiles) {
                    asc_sync_intra_arrive(PIPE_V, kSyncQkConsumedSub0Base + slot_ub);
                }
                if (++slot_ub == kUbRingSlots) slot_ub = 0u;
            }

            for (uint32_t lt = 0u; lt < my_n_toks; ++lt) {
                if (trunk_len[lt] + kTileKeys > kTrunkCap) {
                    flush_trunk(lt);
                }
            }
        }

        // Flush remaining buffered trunk scores & bmax for each local token.
        for (uint32_t lt = 0u; lt < my_n_toks; ++lt) {
            flush_trunk(lt);
        }
    }

    // Write each local token's shard count + Top-K candidates to workspace (1 S->MTE3 sync!).
    for (uint32_t lt = 0u; lt < my_n_toks; ++lt) {
        cnt_stage_ub[lt * 8u] = run_cnt[lt];
    }
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID7);
    for (uint32_t lt = 0u; lt < my_n_toks; ++lt) {
        const uint32_t r = my_r_beg + lt;
        const uint32_t cnt = run_cnt[lt];
        const uint64_t slot_id = static_cast<uint64_t>(blk) * kMaxQPerReq + r;
        asc_copy_ub2gm_align(
            ws_shard_counts + slot_id * 8ull, cnt_stage_ub + lt * 8u,
            1u, 32u, st_lv, 32u, 32u);
        if (cnt > 0u) {
            const uint32_t sc_bytes = ((cnt * 2u + 31u) & ~31u);
            const uint32_t ix_bytes = ((cnt * 4u + 31u) & ~31u);
            asc_copy_ub2gm_align(
                ws_shard_scores + slot_id * kTopKMax, buf_sc_ub + lt * kBufScStride,
                1u, sc_bytes, st_lv, sc_bytes, sc_bytes);
            asc_copy_ub2gm_align(
                ws_shard_indices + slot_id * kTopKMax, run_idx_ub + lt * kTopKMax,
                1u, ix_bytes, st_lv, ix_bytes, ix_bytes);
        }
    }

    // Inter-AIV barrier (flag 9; independent of AICs!) before Stage 2 shard merge & candidate Top-K.
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, kSyncInterAiv);
    asc_sync_inter_wait(PIPE_MTE2, kSyncInterAiv);
    }  // if (!skip_scoring)

    // =========================================================================
    // Stage 2 (AIV): 1 AIV (pid = t < T) merges all shards for token t
    // =========================================================================
    if (pid < T) {
        const uint32_t t = pid;
        uint32_t tok_b = 0u, tok_r = 0u;
        for (uint32_t b = 0u; b < bs; ++b) {
            const uint32_t qb = static_cast<uint32_t>(cu_q_ub[b]);
            const uint32_t qe = static_cast<uint32_t>(cu_q_ub[b + 1u]);
            if (t >= qb && t < qe) {
                tok_b = b;
                tok_r = t - qb;
                break;
            }
        }
        const uint32_t eff_t = get_eff(t, tok_r, tok_b);

        // Compute request-level max_eff_b and TP8 S/8 activation identically to Stage 1!
        const uint32_t req_q_beg = static_cast<uint32_t>(cu_q_ub[tok_b]);
        const uint32_t req_q_end = static_cast<uint32_t>(cu_q_ub[tok_b + 1u]);
        uint32_t req_q_len = (req_q_end > req_q_beg) ? (req_q_end - req_q_beg) : 0u;
        if (req_q_len > kMaxQPerReq) req_q_len = kMaxQPerReq;
        uint32_t req_max_eff = 0u;
        for (uint32_t r = 0u; r < req_q_len; ++r) {
            const uint32_t e = get_eff(req_q_beg + r, r, tok_b);
            if (e > req_max_eff) req_max_eff = e;
        }
        const bool req_skip_s2 = (req_q_end <= req_q_beg + kMaxQPerReq)
            && (req_max_eff <= topk) && (emit_candidates == 0u || req_max_eff <= cand_eff_lim);
        const uint32_t req_total_pages = req_skip_s2 ? 0u : ((req_max_eff + kIdxPageKeys - 1u) / kIdxPageKeys);
        const uint32_t req_total_tiles = (req_total_pages + 1u) >> 1;
        uint32_t my_rank_ti_beg = 0u, my_rank_tiles = req_total_tiles;
        const bool req_use_s8 = compute_s8_tile_range(
            req_total_tiles, emit_candidates, tp_rank, tp_world, s8_min_tiles,
            my_rank_ti_beg, my_rank_tiles);
        const bool need_bmax_comm = req_use_s8 && (emit_candidates != 0u) && (eff_t > cand_eff_lim);
        bool s8_bmax_done = false;

        // Stage 2a UB map (peak = 139,776 B = 136.5 KiB <= 192 KiB; metadata [0..1024) intact).
        auto* s2_cnt_ub    = reinterpret_cast<__ubuf__ uint32_t*>(ub + 1024u);    // 1,024 B (32 x 32 B)
        auto* s2_sc_ub     = reinterpret_cast<__ubuf__ uint16_t*>(ub + 2048u);    // 33,280 B (16640 x 2)
        auto* s2_idx_ub    = reinterpret_cast<__ubuf__ int32_t*>(ub + 35328u);    // 66,048 B (16512 x 4)
        auto* s2_pos_ub    = reinterpret_cast<__ubuf__ uint16_t*>(ub + 101376u);  // 33,280 B (16640 x 2)
        auto* s2_out_ub    = reinterpret_cast<__ubuf__ int32_t*>(ub + 134656u);   // 2,048 B (512 x 4)
        auto* s2_stage_sc  = reinterpret_cast<__ubuf__ uint16_t*>(ub + 136704u);  // 1,024 B (512 x 2)
        auto* s2_stage_idx = reinterpret_cast<__ubuf__ int32_t*>(ub + 137728u);   // 2,048 B (512 x 4)

        if (eff_t <= topk) {
            // Fast path: emit [0..eff_t-1] + -1 padding (handles eff_t == 0 too).
            vf_fill_iota_or_neg1(s2_out_ub, eff_t, topk);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(
                out_indices_gm + static_cast<uint64_t>(t) * topk, s2_out_ub, topk * 4u);
        } else {
            uint32_t s_beg = 0u, s_cnt = 1u;
            resolve_req_shards(tok_b, bs, s_beg, s_cnt);

            // Load shard counts for this request & local token `tok_r`.
            for (uint32_t s = 0u; s < s_cnt; ++s) {
                const uint64_t slot_id = static_cast<uint64_t>(s_beg + s) * kMaxQPerReq + tok_r;
                asc_copy_gm2ub_align(s2_cnt_ub + s * 8u, ws_shard_counts + slot_id * 8ull, 32u);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

            // Gather non-empty shard candidates in ascending shard order (preserves tie-breaking!).
            uint32_t total_cands = 0u;
            for (uint32_t s = 0u; s < s_cnt; ++s) {
                const uint32_t c = s2_cnt_ub[s * 8u];
                if (c == 0u) continue;
                const uint64_t slot_id = static_cast<uint64_t>(s_beg + s) * kMaxQPerReq + tok_r;
                const uint32_t sc_bytes = ((c * 2u + 31u) & ~31u);
                const uint32_t ix_bytes = ((c * 4u + 31u) & ~31u);
                if ((total_cands & 15u) == 0u) {
                    asc_copy_gm2ub_align(s2_sc_ub + total_cands, ws_shard_scores + slot_id * kTopKMax, sc_bytes);
                    asc_copy_gm2ub_align(s2_idx_ub + total_cands, ws_shard_indices + slot_id * kTopKMax, ix_bytes);
                } else {
                    asc_copy_gm2ub_align(s2_stage_sc, ws_shard_scores + slot_id * kTopKMax, sc_bytes);
                    asc_copy_gm2ub_align(s2_stage_idx, ws_shard_indices + slot_id * kTopKMax, ix_bytes);
                    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID1);
                    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID1);
                    for (uint32_t j = 0u; j < c; ++j) {
                        s2_sc_ub[total_cands + j] = s2_stage_sc[j];
                        s2_idx_ub[total_cands + j] = s2_stage_idx[j];
                    }
                    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);
                    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);
                }
                total_cands += c;
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);

            if (!req_use_s8) {
                if (total_cands <= topk) {
                    vf_copy_i32_pad_neg1(s2_out_ub, s2_idx_ub, total_cands, topk);
                } else {
                    vf_radix_topk_u16<false>(s2_pos_ub, nullptr, s2_sc_ub, total_cands, topk);
                    asc_sync_pipe(PIPE_V);
                    vf_gather_i32_by_u16(s2_out_ub, s2_idx_ub, s2_pos_ub, topk);
                    if (topk < kTopKMax) {
                        asc_sync_pipe(PIPE_V);
                        vf_copy_i32_pad_neg1(s2_out_ub, s2_out_ub, topk, kTopKMax);
                    }
                    asc_sync_pipe(PIPE_V);
                    vf_bitonic_sort_u32_512(s2_out_ub);
                }
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(
                    out_indices_gm + static_cast<uint64_t>(t) * topk, s2_out_ub, topk * 4u);
            } else {
                // =================================================================
                // TP8 S/8 1-Hop 0xFFFF Sentinel Direct PUSH + Exact Global Top-K
                // =================================================================
                // Step A: Keep local Top-`loc_cnt` (<= topk <= 512) scores & indices in [136704..139776).
                uint32_t loc_cnt = total_cands;
                if (total_cands <= topk) {
                    if (total_cands > 0u) {
                        const uint32_t sc_b = ((total_cands * 2u + 31u) & ~31u);
                        const uint32_t ix_b = ((total_cands * 4u + 31u) & ~31u);
                        asc_copy_ub2ub(s2_stage_sc, s2_sc_ub, sc_b);
                        asc_copy_ub2ub(s2_stage_idx, s2_idx_ub, ix_b);
                        asc_sync_pipe(PIPE_V);
                    }
                } else {
                    vf_radix_topk_u16<false>(s2_pos_ub, nullptr, s2_sc_ub, total_cands, topk);
                    asc_sync_pipe(PIPE_V);
                    vf_gather_u16_by_u16(s2_stage_sc, s2_sc_ub, s2_pos_ub, topk);
                    vf_gather_i32_by_u16(s2_stage_idx, s2_idx_ub, s2_pos_ub, topk);
                    asc_sync_pipe(PIPE_V);
                    loc_cnt = topk;
                }

                // Step B: Pack 256B-aligned packet at [1024..9216) & exchange across all 8 ranks.
                // UB map during comm ([136704..139776) preserved until packet is packed):
                //   send_pkt_ub : [1024 .. 9216)     (8,192 B, 256B-aligned)
                //   recv_pkts_ub: [9216 .. 74752)    (8 x <= 8,192 B, 256B-aligned)
                //   ffff_ub     : [74752 .. 82944)   (8,192 B, 256B-aligned)
                //   verdict     : [82944 .. 83200)   (256 B)
                namespace sent = dsv41_sent::qli_s8;
                constexpr auto lmode_win = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                constexpr auto smode_win = asc_store_l2_cache_mode::NOTALLOC_CLEAN;

                uint32_t num_blks_t = (eff_t + kCandBlockSize - 1u) / kCandBlockSize;
                if (num_blks_t > kMaxCandBlocks) num_blks_t = kMaxCandBlocks;
                const uint32_t my_blk_beg = my_rank_ti_beg * 16u;
                const uint32_t my_blk_end_raw = (my_rank_ti_beg + my_rank_tiles) * 16u;
                const uint32_t my_blk_end = (my_blk_end_raw < num_blks_t) ? my_blk_end_raw : num_blks_t;
                const uint32_t my_bmax_cnt =
                    (need_bmax_comm && my_blk_end > my_blk_beg) ? (my_blk_end - my_blk_beg) : 0u;
                const uint32_t max_rank_bmax = ((req_total_tiles + 7u) >> 3) * 16u;
                const uint32_t push_bytes = need_bmax_comm
                    ? ((sent::kPktBmaxOff + max_rank_bmax * 2u + 255u) & ~255u)
                    : sent::kPktNoBmaxBytes;
                const uint16_t push_vecs = static_cast<uint16_t>(push_bytes >> 8);
                const uint16_t total_vecs = static_cast<uint16_t>(push_vecs * 8u);

                auto* send_pkt_ub  = ub + 1024u;
                auto* recv_pkts_ub = ub + 9216u;
                auto* ffff_ub      = reinterpret_cast<__ubuf__ uint16_t*>(ub + 74752u);
                auto* verdict      = reinterpret_cast<__ubuf__ uint32_t*>(ub + 82944u);

                dsv41_sent::zero_u8_256_vf(send_pkt_ub, push_vecs);
                dsv41_sent::fill_ffff_u16_vf(ffff_ub, push_vecs);
                asc_sync_pipe(PIPE_V);

                if (loc_cnt > 0u) {
                    const uint32_t sc_b = ((loc_cnt * 2u + 31u) & ~31u);
                    asc_copy_ub2ub(send_pkt_ub + sent::kPktScOff,
                                   reinterpret_cast<__ubuf__ uint8_t*>(s2_stage_sc), sc_b);
                }
                vf_encode_15b_u32_512(
                    reinterpret_cast<__ubuf__ uint32_t*>(send_pkt_ub + sent::kPktIdxOff),
                    s2_stage_idx, loc_cnt);
                if (my_bmax_cnt > 0u) {
                    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    const uint32_t bmax_dma_b = ((my_bmax_cnt * 2u + 31u) & ~31u);
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ uint16_t*>(send_pkt_ub + sent::kPktBmaxOff),
                        ws_block_max + static_cast<uint64_t>(t) * kMaxCandBlocks + my_blk_beg,
                        bmax_dma_b);
                    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
                }
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID4);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID4);
                auto* pkt_hdr = reinterpret_cast<__ubuf__ uint32_t*>(send_pkt_ub);
                pkt_hdr[0] = loc_cnt;
                pkt_hdr[1] = my_bmax_cnt;
                asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID4);
                asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID4);
                vf_clamp_no_ffff_u16(reinterpret_cast<__ubuf__ uint32_t*>(send_pkt_ub), push_vecs);
                asc_sync_pipe(PIPE_V);
                asc_copy_ub2ub(recv_pkts_ub + tp_rank * push_bytes, send_pkt_ub, push_bytes);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID4);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID4);
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);

                __gm__ uint32_t* windows[8];
                #pragma unroll
                for (uint32_t r = 0u; r < 8u; ++r) {
                    windows[r] = reinterpret_cast<__gm__ uint32_t*>(wins_ub[r]);
                }
                uint32_t rot7 = t;
                while (rot7 >= 7u) rot7 -= 7u;

                __gm__ uint32_t* self = windows[tp_rank] + sent::kBaseWords + t * 8u;
                const uint64_t saved_ctrl = asc_get_ctrl();
                const uint32_t old = asc_load_dev(self);
                const uint32_t orig_status = asc_load_dev(self + 1u);
                uint32_t status = orig_status;
                const uint32_t epoch = status ? old : (old + 1u);
                const uint32_t slot  = epoch & (dsv41_sent::kRing - 1u);
                const uint32_t lane_base   = sent::kPayloadBase + slot * sent::kBankWords + t * sent::kLaneWords;
                const uint32_t my_push_off = lane_base + tp_rank * sent::kSliceWords;

                asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
                if (!status) {
                    uint32_t idx7 = rot7;
                    for (uint32_t k = 0u, k_lim = 7u - (tp_rank >> 3); k < k_lim; ++k) {
                        const uint32_t dst = (tp_rank + 1u + idx7) & 7u;
                        idx7 = (idx7 == 6u) ? 0u : (idx7 + 1u);
                        asc_copy_ub2gm_align(
                            reinterpret_cast<__gm__ uint8_t*>(windows[dst] + my_push_off),
                            send_pkt_ub, 1u, push_bytes, smode_win, push_bytes, push_bytes);
                    }

                    bool ready = false;
                    for (uint32_t tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
                        if (tp_rank > 0u) {
                            asc_copy_gm2ub_align(
                                recv_pkts_ub,
                                reinterpret_cast<__gm__ uint8_t*>(windows[tp_rank] + lane_base),
                                tp_rank, push_bytes, 0, 0, false, lmode_win, sent::kSliceBytes, push_bytes);
                        }
                        if (tp_rank < 7u) {
                            asc_copy_gm2ub_align(
                                recv_pkts_ub + (tp_rank + 1u) * push_bytes,
                                reinterpret_cast<__gm__ uint8_t*>(
                                    windows[tp_rank] + lane_base + (tp_rank + 1u) * sent::kSliceWords),
                                7u - tp_rank, push_bytes, 0, 0, false, lmode_win, sent::kSliceBytes, push_bytes);
                        }
                        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
                        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
                        dsv41_sent::check_max_u16_fp32_vf(
                            verdict, reinterpret_cast<__ubuf__ uint32_t*>(recv_pkts_ub), total_vecs);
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
                    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
                    asc_sync_pipe(PIPE_ALL);
                    asc_set_ctrl(saved_ctrl);
                } else {
                    // Advance self epoch + overlap local 0xFFFF re-arm with global Top-K unpack & merge!
                    asc_store_dev(self, epoch);
                    for (uint32_t p = 0u; p < 8u; ++p) {
                        if (p == tp_rank) continue;
                        asc_copy_ub2gm_align(
                            reinterpret_cast<__gm__ uint16_t*>(windows[tp_rank] + lane_base + p * sent::kSliceWords),
                            ffff_ub, 1u, push_bytes, smode_win, push_bytes, push_bytes);
                    }

                    // Step C: Exact global Top-512 merge across ranks 0..7 in [83200..118528).
                    auto* m_sc_ub  = reinterpret_cast<__ubuf__ uint16_t*>(ub + 83200u);   // 8,192 B (4096 x 2)
                    auto* m_idx_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 91392u);    // 16,384 B (4096 x 4)
                    auto* m_pos_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 107776u);  // 8,704 B
                    auto* m_out_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 116480u);   // 2,048 B

                    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID5);
                    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID5);
                    uint32_t g_tot = 0u;
                    bool used_scalar_m = false;
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        auto* rpkt = recv_pkts_ub + r * push_bytes;
                        const uint32_t rc = reinterpret_cast<__ubuf__ uint32_t*>(rpkt)[0];
                        if (rc == 0u) continue;
                        auto* rsc = reinterpret_cast<__ubuf__ uint16_t*>(rpkt + sent::kPktScOff);
                        auto* rix = reinterpret_cast<__ubuf__ uint32_t*>(rpkt + sent::kPktIdxOff);
                        if (rc == 512u && (g_tot & 127u) == 0u) {
                            vf_copy_u16_512(m_sc_ub + g_tot, rsc);
                            vf_decode_15b_u32_512(m_idx_ub + g_tot, rix);
                        } else {
                            if (!used_scalar_m && g_tot > 0u) {
                                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID5);
                                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID5);
                            }
                            used_scalar_m = true;
                            for (uint32_t j = 0u; j < rc; ++j) {
                                const uint32_t w = rix[j];
                                m_sc_ub[g_tot + j] = rsc[j];
                                m_idx_ub[g_tot + j] = static_cast<int32_t>((w & 0x7FFFu) | ((w >> 16) << 15));
                            }
                        }
                        g_tot += rc;
                    }
                    if (used_scalar_m) {
                        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID5);
                        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID5);
                    } else {
                        asc_sync_pipe(PIPE_V);
                    }

                    if (g_tot <= topk) {
                        vf_copy_i32_pad_neg1(m_out_ub, m_idx_ub, g_tot, topk);
                    } else {
                        vf_radix_topk_u16<false>(m_pos_ub, nullptr, m_sc_ub, g_tot, topk);
                        asc_sync_pipe(PIPE_V);
                        vf_gather_i32_by_u16(m_out_ub, m_idx_ub, m_pos_ub, topk);
                        if (topk < kTopKMax) {
                            asc_sync_pipe(PIPE_V);
                            vf_copy_i32_pad_neg1(m_out_ub, m_out_ub, topk, kTopKMax);
                        }
                        asc_sync_pipe(PIPE_V);
                        vf_bitonic_sort_u32_512(m_out_ub);
                    }
                    // Drain remote PUSH + local 0xFFFF re-arm BEFORE restoring CTRL[49]=1!
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID3);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID3);
                    asc_set_ctrl(saved_ctrl);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    asc_copy_ub2gm_align(
                        out_indices_gm + static_cast<uint64_t>(t) * topk, m_out_ub, topk * 4u);

                    // Step D: If candidate blocks needed, assemble global bmax directly from recv_pkts_ub!
                    if (need_bmax_comm) {
                        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID2);
                        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID2);
                        // UB [83200..162304) = 158.5 KiB <= 192 KiB; recv_pkts_ub [9216..74752) intact!
                        auto* s2_bmax_ub     = reinterpret_cast<__ubuf__ uint16_t*>(ub + 83200u);   // 35,328 B
                        auto* s2_bpos_ub     = reinterpret_cast<__ubuf__ uint16_t*>(ub + 118528u);  // 35,328 B
                        auto* s2_cand_out_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 153856u);   // 8,192 B
                        auto* s2_cand_len_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 162048u);   // 256 B

                        uint32_t b_tot = 0u;
                        bool b_used_scalar = false;
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            auto* rpkt = recv_pkts_ub + r * push_bytes;
                            const uint32_t rb = reinterpret_cast<__ubuf__ uint32_t*>(rpkt)[1];
                            if (rb == 0u) continue;
                            auto* rbmax = reinterpret_cast<__ubuf__ uint16_t*>(rpkt + sent::kPktBmaxOff);
                            const uint32_t rb_al = rb & ~15u;
                            if (rb_al > 0u && (b_tot & 15u) == 0u) {
                                asc_copy_ub2ub(s2_bmax_ub + b_tot, rbmax, rb_al * 2u);
                            }
                            const uint32_t sc_beg = ((b_tot & 15u) == 0u) ? rb_al : 0u;
                            if (sc_beg < rb) {
                                if (!b_used_scalar) {
                                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID5);
                                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID5);
                                    b_used_scalar = true;
                                }
                                for (uint32_t j = sc_beg; j < rb; ++j) {
                                    s2_bmax_ub[b_tot + j] = rbmax[j];
                                }
                            }
                            b_tot += rb;
                        }
                        if (!b_used_scalar) {
                            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID5);
                            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID5);
                        }
                        s2_bmax_ub[(eff_t - 1u) / kCandBlockSize] = uint16_t(0xFF80u);
                        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID2);
                        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID2);

                        vf_radix_topk_u16<false>(s2_bpos_ub, nullptr, s2_bmax_ub, num_blks_t, cand_topk_blocks);
                        asc_sync_pipe(PIPE_V);
                        vf_widen_u16_to_i32(s2_cand_out_ub, s2_bpos_ub, cand_topk_blocks);
                        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
                        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
                        asc_copy_ub2gm_align(
                            out_cand_indices_gm + static_cast<uint64_t>(t) * cand_topk_blocks,
                            s2_cand_out_ub, cand_topk_blocks * 4u);

                        if (pid == 0u) {
                            for (uint32_t ti_tok = 0u; ti_tok < T; ++ti_tok) {
                                uint32_t tb = 0u, tr = 0u;
                                for (uint32_t b = 0u; b < bs; ++b) {
                                    const uint32_t qb = static_cast<uint32_t>(cu_q_ub[b]);
                                    const uint32_t qe = static_cast<uint32_t>(cu_q_ub[b + 1u]);
                                    if (ti_tok >= qb && ti_tok < qe) {
                                        tb = b;
                                        tr = ti_tok - qb;
                                        break;
                                    }
                                }
                                const uint32_t ef = get_eff(ti_tok, tr, tb);
                                uint32_t nb = (ef + kCandBlockSize - 1u) / kCandBlockSize;
                                if (nb > kMaxCandBlocks) nb = kMaxCandBlocks;
                                if (nb > cand_topk_blocks) nb = cand_topk_blocks;
                                s2_cand_len_ub[ti_tok] = static_cast<int32_t>(nb);
                            }
                            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID3);
                            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID3);
                            asc_copy_ub2gm_align(out_cand_lengths_gm, s2_cand_len_ub, T * 4u);
                        }
                        s8_bmax_done = true;
                    }
                }
            }
        }

        // Stage 2b (optional candidate blocks Top-2048; reuses UB from offset 1024 B!).
        if (emit_candidates != 0u && !s8_bmax_done) {
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);

            // Stage 2b UB map (peak = 80,128 B = 78.25 KiB <= 192 KiB).
            auto* s2_bmax_ub     = reinterpret_cast<__ubuf__ uint16_t*>(ub + 1024u);   // 35,328 B
            auto* s2_bpos_ub     = reinterpret_cast<__ubuf__ uint16_t*>(ub + 36352u);  // 35,328 B
            auto* s2_cand_out_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 71680u);   // 8,192 B
            auto* s2_cand_len_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 79872u);   // 256 B

            uint32_t num_blks = (eff_t + kCandBlockSize - 1u) / kCandBlockSize;
            if (num_blks > kMaxCandBlocks) num_blks = kMaxCandBlocks;

            if (num_blks <= cand_topk_blocks) {
                vf_fill_iota_or_neg1(s2_cand_out_ub, num_blks, cand_topk_blocks);
            } else {
                const uint32_t bmax_bytes = ((num_blks * 2u + 31u) & ~31u);
                asc_copy_gm2ub_align(
                    s2_bmax_ub, ws_block_max + static_cast<uint64_t>(t) * kMaxCandBlocks, bmax_bytes);
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);

                // Force newest visible block (eff-1)/8 to +inf (BF16 0x7F80 -> sortable_u16 0xFF80)
                // so partial/latest causal block is ALWAYS retained!
                s2_bmax_ub[(eff_t - 1u) / kCandBlockSize] = uint16_t(0xFF80u);

                asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID2);
                asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID2);

                vf_radix_topk_u16<false>(s2_bpos_ub, nullptr, s2_bmax_ub, num_blks, cand_topk_blocks);
                asc_sync_pipe(PIPE_V);
                vf_widen_u16_to_i32(s2_cand_out_ub, s2_bpos_ub, cand_topk_blocks);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
            asc_copy_ub2gm_align(
                out_cand_indices_gm + static_cast<uint64_t>(t) * cand_topk_blocks,
                s2_cand_out_ub, cand_topk_blocks * 4u);

            // Zero-race out_cand_lengths[0..T-1] write by pid == 0 only.
            if (pid == 0u) {
                for (uint32_t ti_tok = 0u; ti_tok < T; ++ti_tok) {
                    uint32_t tb = 0u, tr = 0u;
                    for (uint32_t b = 0u; b < bs; ++b) {
                        const uint32_t qb = static_cast<uint32_t>(cu_q_ub[b]);
                        const uint32_t qe = static_cast<uint32_t>(cu_q_ub[b + 1u]);
                        if (ti_tok >= qb && ti_tok < qe) {
                            tb = b;
                            tr = ti_tok - qb;
                            break;
                        }
                    }
                    const uint32_t ef = get_eff(ti_tok, tr, tb);
                    uint32_t nb = (ef + kCandBlockSize - 1u) / kCandBlockSize;
                    if (nb > kMaxCandBlocks) nb = kMaxCandBlocks;
                    if (nb > cand_topk_blocks) nb = cand_topk_blocks;
                    s2_cand_len_ub[ti_tok] = static_cast<int32_t>(nb);
                }
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID3);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID3);
                asc_copy_ub2gm_align(out_cand_lengths_gm, s2_cand_len_ub, T * 4u);
            }
        }
    }

    // Match AIC exit rendezvous so downstream BladeRT ops see complete out_indices/cand writes.
    dsv41::rendezvous<11u, true>();
#endif  // __DAV_C310_VEC__
}

#endif  // __DAV_C310_CUBE__ || __DAV_C310_VEC__

}  // namespace dsv41_qli_detail
