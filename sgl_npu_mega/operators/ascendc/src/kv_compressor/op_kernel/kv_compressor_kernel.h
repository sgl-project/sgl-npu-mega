// SPDX-License-Identifier: Apache-2.0
// Ascend 950DT (dav-3510) Fused KV Compressor (cmp_ratio = 2, H = 5120, D = 512)
// Shared 32-AIC + 64-AIV MIX kernel body for both standalone libdsv41_kv_compressor.so
// and BladeRT native ABI-4 (dsv41_kv_compressor.o).
//
// BladeRT FFTS+ FlagId hygiene:
//   Uses ONLY BladeRT-safe flags {6/22, 7/23, 8, 9} (NEVER {11, 12, 13, 14}).
#pragma once

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "simd_common.h"
#include "sync_common.h"
#include "../op_host/kv_compressor_tiling.h"

namespace dsv41_kv_cmp {

constexpr int64_t kSyncInterAivBarrier = 9;

__aicore__ inline void rendezvous() {
    dsv41::rendezvous_bladert<true>();
}

#ifdef __DAV_C310_VEC__
using dsv41::vf_zero_1024_u8;

// Channel-wise FP32 2-way softmax over 512 channels -> BF16 RNE:
//   m = max(s0, s1), e0 = exp(s0 - m), e1 = exp(s1 - m), inv = 1 / (e0 + e1)
//   out = bf16_rne(kv0 * (e0 * inv) + kv1 * (e1 * inv))
__simd_vf__ inline void vf_softmax2_kv_bf16(
        __ubuf__ bfloat16_t* out_bf16,
        __ubuf__ float* row0,
        __ubuf__ float* row1) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float one = asc_duplicate_scalar(1.0f, all);
    #pragma unroll
    for (uint16_t c = 0u; c < 8u; ++c) {
        const unsigned off = static_cast<unsigned>(c) * 64u;
        vector_float kv0 = asc_loadalign(row0 + off);
        vector_float s0 = asc_loadalign(row0 + kDim + off);
        vector_float kv1 = asc_loadalign(row1 + off);
        vector_float s1 = asc_loadalign(row1 + kDim + off);
        vector_float m = asc_max(s0, s1, all);
        vector_float e0 = asc_exp(asc_sub(s0, m, all), all);
        vector_float e1 = asc_exp(asc_sub(s1, m, all), all);
        vector_float inv = asc_div(one, asc_add(e0, e1, all), all);
        vector_float w0 = asc_mul(e0, inv, all);
        vector_float w1 = asc_mul(e1, inv, all);
        vector_float y = asc_add(asc_mul(kv0, w0, all), asc_mul(kv1, w1, all), all);
        vector_bfloat16_t q = asc_float2bfloat16_rn(y, all, ASC_POSITION_EVEN);
        asc_storealign_pack(
            reinterpret_cast<__ubuf__ uint32_t*>(out_bf16 + off),
            reinterpret_cast<vector_uint32_t&>(q),
            all);
    }
}
// Convert 512 FP32 channels to BF16 RNE (used by cmp_ratio = 1 L20 fallback when T > 64).
__simd_vf__ inline void vf_f32_to_bf16_512(
        __ubuf__ bfloat16_t* out_bf16,
        __ubuf__ float* row0) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    #pragma unroll
    for (uint16_t c = 0u; c < 8u; ++c) {
        const unsigned off = static_cast<unsigned>(c) * 64u;
        vector_float y = asc_loadalign(row0 + off);
        vector_bfloat16_t q = asc_float2bfloat16_rn(y, all, ASC_POSITION_EVEN);
        asc_storealign_pack(
            reinterpret_cast<__ubuf__ uint32_t*>(out_bf16 + off),
            reinterpret_cast<vector_uint32_t&>(q),
            all);
    }
}

// Sum two 512-channel FP32 Split-K halves ([0:512] + [512:1024]) -> BF16 RNE (cmp_ratio = 1 L20).
__simd_vf__ inline void vf_add_f32_to_bf16_512(
        __ubuf__ bfloat16_t* out_bf16,
        __ubuf__ float* row0) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    #pragma unroll
    for (uint16_t c = 0u; c < 8u; ++c) {
        const unsigned off = static_cast<unsigned>(c) * 64u;
        vector_float y = asc_add(asc_loadalign(row0 + off), asc_loadalign(row0 + kDim + off), all);
        vector_bfloat16_t q = asc_float2bfloat16_rn(y, all, ASC_POSITION_EVEN);
        asc_storealign_pack(
            reinterpret_cast<__ubuf__ uint32_t*>(out_bf16 + off),
            reinterpret_cast<vector_uint32_t&>(q),
            all);
    }
}
#endif  // __DAV_C310_VEC__

__aicore__ inline void dsv41_kv_compressor_body(
        unsigned blk,
        unsigned lane,
        __gm__ bfloat16_t* x,
        __gm__ bfloat16_t* wkv,
        __gm__ bfloat16_t* wgate,
        __gm__ float* state_cache_in,
        __gm__ int32_t* state_block_table,
        __gm__ int32_t* cu_seqlens,
        __gm__ int32_t* seqused,
        __gm__ int32_t* start_pos,
        __gm__ bfloat16_t* out_kv,
        __gm__ float* state_cache_out,
        __gm__ float* ws_kv_gate,
        uint32_t T,
        uint32_t bs,
        uint32_t t_cmp,
        uint32_t ring_size,
        uint32_t num_banks,
        uint32_t cmp_ratio) {
    if (T == 0u || T > kMaxT || bs == 0u || bs > kMaxBs || t_cmp > kMaxTCmp ||
        (cmp_ratio != 1u && cmp_ratio != 2u) ||
        (cmp_ratio == 2u && (ring_size < 2u || num_banks == 0u))) {
        return;
    }

#ifdef __DAV_C310_CUBE__
    (void)lane;
    (void)state_cache_in;
    (void)state_block_table;
    (void)cu_seqlens;
    (void)seqused;
    (void)start_pos;
    (void)out_kv;
    (void)state_cache_out;
    (void)bs;
    (void)t_cmp;
    (void)ring_size;
    (void)num_banks;

    // ==================== Stage 0 (32 AIC Cube): x @ wkv^T and x @ wgate^T ====================
    // For cmp_ratio == 1 (L20) with T <= 64, use 2-way Split-K across all 32 AICs:
    //   blk  0..15 compute k = 0..9  -> ws_kv_gate[r,   0:512]
    //   blk 16..31 compute k = 10..19 -> ws_kv_gate[r, 512:1024]
    // Fits identically in the existing 256 KiB workspace (2 * T * 512 * 4 <= 262,144 B).
    const bool use_splitk = (cmp_ratio == 1u) && (T <= 64u);
    if (blk < kWorkers && (cmp_ratio == 2u || use_splitk || blk < 16u)) {
        constexpr unsigned kKStep = 256u;
        constexpr unsigned kKSteps = kHidden / kKStep;  // 20
        constexpr unsigned kNBlk = 32u;
        constexpr unsigned kMTileRows = 16u;
        constexpr unsigned kXTileElems = kMTileRows * kKStep;  // 4,096 BF16 = 8 KiB

        const bool is_hi = (blk >= 16u);
        const unsigned n_tile = blk & 15u;
        __gm__ bfloat16_t* w_ptr = ((cmp_ratio == 2u && is_hi) ? wgate : wkv)
            + static_cast<uint64_t>(n_tile) * kNBlk * kHidden;
        const unsigned out_col = (is_hi ? kDim : 0u) + n_tile * kNBlk;
        const unsigned k_beg = (use_splitk && is_hi) ? (kKSteps / 2u) : 0u;
        const unsigned k_cnt = use_splitk ? (kKSteps / 2u) : kKSteps;
        const unsigned m_tiles = (T + 15u) >> 4;
        const unsigned tail_rows = T - (m_tiles - 1u) * kMTileRows;
        const unsigned total_gt = k_cnt * m_tiles;

        // L1 layout (96 KiB / 512 KiB): x_l1[0..1] (2x32 KiB) + w_l1[0..1] (2x16 KiB)
        __cbuf__ bfloat16_t* x_l1[2] = {
            reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0u)),
            reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(32768u)),
        };
        __cbuf__ bfloat16_t* w_l1[2] = {
            reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(65536u)),
            reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(81920u)),
        };
        // L0A (16 KiB / 64 KiB), L0B (32 KiB / 64 KiB), L0C (8 KiB = 4 x 16x32 FP32)
        __ca__ bfloat16_t* lhs[2] = {
            reinterpret_cast<__ca__ bfloat16_t*>(asc_get_phy_buf_addr(0u)),
            reinterpret_cast<__ca__ bfloat16_t*>(asc_get_phy_buf_addr(8192u)),
        };
        __cb__ bfloat16_t* rhs[2] = {
            reinterpret_cast<__cb__ bfloat16_t*>(asc_get_phy_buf_addr(0u)),
            reinterpret_cast<__cb__ bfloat16_t*>(asc_get_phy_buf_addr(16384u)),
        };
        __cc__ float* acc_base = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0u));

        auto load_k_step = [&](unsigned k_rel) __aicore__ {
            const unsigned buf = k_rel & 1u;
            const unsigned k_off = (k_beg + k_rel) * kKStep;
            const event_t ev_gm = buf ? EVENT_ID1 : EVENT_ID0;

            asc_set_gm2l1_nz_para(1, 1, kNBlk, 0);
            asc_copy_gm2l1_nd2nz(
                w_l1[buf], w_ptr + k_off,
                kHidden * sizeof(bfloat16_t),
                asc_load_l2_cache_mode::NOTALLOC_KEEP,
                kNBlk, kKStep, 0, false);

            asc_set_gm2l1_nz_para(1, 1, kMTileRows, 0);
            for (unsigned mt = 0u; mt < m_tiles; ++mt) {
                const unsigned r0 = mt * kMTileRows;
                const unsigned r_mt = ((T - r0) < kMTileRows) ? (T - r0) : kMTileRows;
                asc_copy_gm2l1_nd2nz(
                    x_l1[buf] + mt * kXTileElems,
                    x + static_cast<uint64_t>(r0) * kHidden + k_off,
                    kHidden * sizeof(bfloat16_t),
                    asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                    r_mt, kKStep, 0, false);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev_gm);
        };

        load_k_step(0u);
        unsigned gt = 0u;

        for (unsigned k = 0u; k < k_cnt; ++k) {
            const unsigned buf = k & 1u;
            const unsigned nbuf = buf ^ 1u;
            const event_t ev_gm = buf ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_ngm = nbuf ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_b = buf ? EVENT_ID3 : EVENT_ID2;

            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev_gm);

            // Prefetch next K_step into opposite L1 bank in parallel with MTE1 + PIPE_M.
            if (k + 1u < k_cnt) {
                if (k >= 1u) {
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev_ngm);
                }
                load_k_step(k + 1u);
            }

            if (tail_rows < kMTileRows) {
                asc_fill_value_config padding{};
                padding.repeat = kKStep / 16u;
                padding.blk_num = kMTileRows - tail_rows;
                padding.dst_gap = tail_rows;
                asc_fill_l1(
                    x_l1[buf] + (m_tiles - 1u) * kXTileElems + tail_rows * 16u,
                    0u,
                    padding);
                asc_sync_pipe(PIPE_MTE1);
            }

            // Load W[32, 256] once into L0B and reuse across all m_tiles <= 4.
            if (k >= 2u) {
                asc_sync_wait(PIPE_M, PIPE_MTE1, ev_b);
            }
            asc_copy_l12l0b(rhs[buf], w_l1[buf], 0, 0, kNBlk / 16u, kKStep / 16u,
                            kNBlk / 16u, kNBlk / 16u);
            asc_sync_notify(PIPE_MTE1, PIPE_M, ev_b);

            for (unsigned mt = 0u; mt < m_tiles; ++mt, ++gt) {
                const unsigned lslot = gt & 1u;
                const event_t ev_a = lslot ? EVENT_ID5 : EVENT_ID4;
                __cc__ float* acc = acc_base + mt * (kMTileRows * kNBlk);

                if (gt >= 2u) {
                    asc_sync_wait(PIPE_M, PIPE_MTE1, ev_a);
                }
                asc_copy_l12l0a(lhs[lslot], x_l1[buf] + mt * kXTileElems, 0, 0,
                                1, kKStep / 16u, 1, 1);
                asc_sync_notify(PIPE_MTE1, PIPE_M, ev_a);

                if (mt == 0u) {
                    asc_sync_wait(PIPE_MTE1, PIPE_M, ev_b);
                    if (k > 0u) {
                        asc_sync_pipe(PIPE_M);
                    }
                }
                asc_sync_wait(PIPE_MTE1, PIPE_M, ev_a);
                asc_mmad(acc, lhs[lslot], rhs[buf], kMTileRows, kKStep, kNBlk,
                         asc_unit_flag_mode::DISABLE, false, false, k == 0u);
                if (gt + 2u < total_gt) {
                    asc_sync_notify(PIPE_M, PIPE_MTE1, ev_a);
                }
            }

            if (k + 2u < k_cnt) {
                asc_sync_notify(PIPE_M, PIPE_MTE1, ev_b);
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev_gm);
            }
        }

        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        for (unsigned mt = 0u; mt < m_tiles; ++mt) {
            const unsigned r0 = mt * kMTileRows;
            const unsigned r_mt = ((T - r0) < kMTileRows) ? (T - r0) : kMTileRows;
            __cc__ float* acc = acc_base + mt * (kMTileRows * kNBlk);
            asc_copy_l0c2gm(
                ws_kv_gate + static_cast<uint64_t>(r0) * kStateRowFloats + out_col,
                acc, kNBlk, r_mt, kStateRowFloats, kMTileRows,
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                asc_relu_pre_mode::NONE, false, true, false, false);
        }
        asc_sync_pipe(PIPE_FIX);
    }

    rendezvous();
#endif  // __DAV_C310_CUBE__

#ifdef __DAV_C310_VEC__
    (void)x;
    (void)wkv;
    (void)wgate;

    const unsigned pid = blk * 2u + lane;

    // Persistent per-AIV UB map (13.25 KiB / 192 KiB; all vector buffers 256B aligned)
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0u));
    auto* blk_tbl_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 0u);          // 64 B
    auto* cu_seq_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 64u);          // 64 B
    auto* seqused_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 128u);        // 64 B
    auto* start_pos_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 192u);      // 64 B
    auto* row0_ub = reinterpret_cast<__ubuf__ float*>(ub + 256u);             // 4,096 B
    auto* row1_ub = reinterpret_cast<__ubuf__ float*>(ub + 4352u);            // 4,096 B
    auto* out_bf16_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 8448u);   // 1,024 B
    auto* state_row_ub = reinterpret_cast<__ubuf__ float*>(ub + 9472u);       // 4,096 B

    // Preload small metadata arrays into UB in parallel with Stage 0 Cube GEMM (ratio=2 only).
    if (cmp_ratio == 2u) {
        asc_copy_gm2ub_align(blk_tbl_ub, state_block_table, bs * sizeof(int32_t));
        asc_copy_gm2ub_align(cu_seq_ub, cu_seqlens, (bs + 1u) * sizeof(int32_t));
        asc_copy_gm2ub_align(seqused_ub, seqused, bs * sizeof(int32_t));
        asc_copy_gm2ub_align(start_pos_ub, start_pos, bs * sizeof(int32_t));
    }

    // Rendezvous waits for Stage 0 Cube ws_kv_gate writes and drains metadata DMA into UB.
    rendezvous();

    // cmp_ratio == 1 (L20): direct BF16 RNE projection without pairing or state_cache updates.
    // rendezvous() above already synced all 32 AICs (both Split-K halves) before AIV reads ws_kv_gate.
    if (cmp_ratio == 1u) {
        const bool use_splitk = (T <= 64u);
        if (pid < T && pid < t_cmp && out_kv != nullptr) {
            if (use_splitk) {
                asc_copy_gm2ub_align(
                    row0_ub,
                    ws_kv_gate + static_cast<uint64_t>(pid) * kStateRowFloats,
                    kStateRowFloats * sizeof(float));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vf_add_f32_to_bf16_512(out_bf16_ub, row0_ub);
            } else {
                asc_copy_gm2ub_align(
                    row0_ub,
                    ws_kv_gate + static_cast<uint64_t>(pid) * kStateRowFloats,
                    kDim * sizeof(float));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vf_f32_to_bf16_512(out_bf16_ub, row0_ub);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(
                out_kv + static_cast<uint64_t>(pid) * kDim,
                out_bf16_ub,
                kDim * sizeof(bfloat16_t));
        } else if (pid < t_cmp && out_kv != nullptr) {
            vf_zero_1024_u8(reinterpret_cast<__ubuf__ uint8_t*>(out_bf16_ub));
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(
                out_kv + static_cast<uint64_t>(pid) * kDim,
                out_bf16_ub,
                kDim * sizeof(bfloat16_t));
        }
        asc_sync_pipe(PIPE_ALL);
        return;
    }

    // ==================== Stage 1a: Read-Only state_cache + Emit out_kv ====================
    const int32_t t_limit = static_cast<int32_t>(T);
    unsigned total_emitted = 0u;
    bool has_emit = false;
    int32_t emit_b = 0;
    int32_t emit_j = 0;
    int32_t emit_t = 0;
    int32_t emit_p = 0;

    for (unsigned b = 0u; b < bs; ++b) {
        int32_t seq_beg = cu_seq_ub[b];
        int32_t seq_end = cu_seq_ub[b + 1u];
        if (seq_beg < 0) seq_beg = 0;
        if (seq_end > t_limit) seq_end = t_limit;
        const int32_t span = (seq_end > seq_beg) ? (seq_end - seq_beg) : 0;
        int32_t used = seqused_ub[b];
        if (used < 0) used = 0;
        if (used > span) used = span;
        const int32_t L = start_pos_ub[b];
        const int32_t j_first = (L & 1) ? 0 : 1;
        const unsigned n_b = (used > j_first)
            ? static_cast<unsigned>((used - j_first + 1) >> 1)
            : 0u;

        if (!has_emit && pid >= total_emitted && pid < total_emitted + n_b && pid < t_cmp) {
            const int32_t k_local = static_cast<int32_t>(pid - total_emitted);
            emit_b = static_cast<int32_t>(b);
            emit_j = j_first + 2 * k_local;
            emit_t = seq_beg + emit_j;
            emit_p = L + emit_j;
            has_emit = true;
        }
        total_emitted += n_b;
    }

    if (has_emit && out_kv != nullptr) {
        asc_copy_gm2ub_align(
            row1_ub,
            ws_kv_gate + static_cast<uint64_t>(emit_t) * kStateRowFloats,
            kStateRowFloats * sizeof(float));

        if (emit_j > 0) {
            asc_copy_gm2ub_align(
                row0_ub,
                ws_kv_gate + static_cast<uint64_t>(emit_t - 1) * kStateRowFloats,
                kStateRowFloats * sizeof(float));
        } else {
            const int32_t bank = blk_tbl_ub[emit_b];
            if (emit_p > 0 && bank >= 0 && static_cast<uint32_t>(bank) < num_banks) {
                const uint32_t prev_slot = static_cast<uint32_t>(emit_p - 1) % ring_size;
                const uint64_t state_off =
                    (static_cast<uint64_t>(bank) * ring_size + prev_slot) * kStateRowFloats;
                asc_copy_gm2ub_align(
                    row0_ub, state_cache_in + state_off, kStateRowFloats * sizeof(float));
            } else {
                asc_copy_gm2ub_align(
                    row0_ub,
                    ws_kv_gate + static_cast<uint64_t>(emit_t) * kStateRowFloats,
                    kStateRowFloats * sizeof(float));
            }
        }

        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

        vf_softmax2_kv_bf16(out_bf16_ub, row0_ub, row1_ub);

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);

        asc_copy_ub2gm_align(
            out_kv + static_cast<uint64_t>(pid) * kDim,
            out_bf16_ub,
            kDim * sizeof(bfloat16_t));
    } else if (pid < t_cmp && out_kv != nullptr) {
        vf_zero_1024_u8(reinterpret_cast<__ubuf__ uint8_t*>(out_bf16_ub));
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(
            out_kv + static_cast<uint64_t>(pid) * kDim,
            out_bf16_ub,
            kDim * sizeof(bfloat16_t));
    }

    // ==================== Stage 1b: All-AIV Barrier (state_cache Reads -> Writes) ====================
    asc_sync_inter_arrive(PIPE_MTE2, kSyncInterAivBarrier);
    asc_sync_inter_wait(PIPE_MTE3, kSyncInterAivBarrier);

    // ==================== Stage 1c: In-Place state_cache Ring Update ====================
    if (pid < T && state_cache_out != nullptr) {
        const int32_t t_i = static_cast<int32_t>(pid);
        for (unsigned b = 0u; b < bs; ++b) {
            int32_t seq_beg = cu_seq_ub[b];
            int32_t seq_end = cu_seq_ub[b + 1u];
            if (seq_beg < 0) seq_beg = 0;
            if (seq_end > t_limit) seq_end = t_limit;
            if (t_i >= seq_beg && t_i < seq_end) {
                const int32_t j = t_i - seq_beg;
                const int32_t span = seq_end - seq_beg;
                int32_t used = seqused_ub[b];
                if (used < 0) used = 0;
                if (used > span) used = span;
                const int32_t min_j = used - static_cast<int32_t>(ring_size);
                const int32_t bank = blk_tbl_ub[b];
                const int32_t L = start_pos_ub[b];
                if (j < used && j >= min_j && L + j >= 0 &&
                    bank >= 0 && static_cast<uint32_t>(bank) < num_banks) {
                    const uint32_t dst_slot = static_cast<uint32_t>(L + j) % ring_size;
                    const uint64_t dst_off =
                        (static_cast<uint64_t>(bank) * ring_size + dst_slot) * kStateRowFloats;
                    asc_copy_gm2ub_align(
                        state_row_ub,
                        ws_kv_gate + static_cast<uint64_t>(pid) * kStateRowFloats,
                        kStateRowFloats * sizeof(float));
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
                    asc_copy_ub2gm_align(
                        state_cache_out + dst_off,
                        state_row_ub,
                        kStateRowFloats * sizeof(float));
                }
                break;
            }
        }
    }

    asc_sync_pipe(PIPE_ALL);
#endif  // __DAV_C310_VEC__
}

}  // namespace dsv41_kv_cmp
