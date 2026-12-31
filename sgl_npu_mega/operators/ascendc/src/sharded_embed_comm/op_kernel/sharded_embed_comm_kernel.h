#pragma once
#include "../op_host/sharded_embed_comm_tiling.h"

// SPDX-License-Identifier: Apache-2.0
// Ascend 950DT (dav-3510) TP8 Sharded Embedding Gather + 64-AIV DirectReduce BF16 AllReduce.
// Uses DirectReduce 8-rank ping-pong UB_MEM windows via mte64_common.h when `with_comm != 0`.

#include "c_api/asc_simd.h"

#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608u
#endif

#include "mte64_common.h"
#include "sync_common.h"

namespace ag_comm {


#define AG_COMM_FENCE(src, dst) do { \
    asc_sync_notify(src, dst, EVENT_ID3); \
    asc_sync_wait(src, dst, EVENT_ID3); \
} while (0)

using dsv41::dcci_range;

// Zero-division 3-comparison binary search for rank owner in 0..7 when x < 8 * span!
// Eliminates ~40-cycle software __udivsi3 calls on Ascend AIV scalar core.
__aicore__ inline unsigned owner8_fast(uint32_t x, uint32_t span) {
    unsigned ow = (x >= 4u * span) ? 4u : 0u;
    if (x >= (ow + 2u) * span) ow += 2u;
    if (x >= (ow + 1u) * span) ow += 1u;
    return ow;
}


// ===========================================================================
// KERNEL 9 (Wave-14D #5): 64-AIV 1-Wave MTE64 Owner-Routed Sharded Embedding (D=5120)
// - 1 <= n_tokens <= 64, repeat_rows in {1, 4}, id_is_i32 in {0, 1}, D = 5120.
// - Each of 64 AIVs owns 80 BF16 cols = 160 B/token (max 64 * 160 = 10,240 B == kSliceBytes -> 1 wave!).
// - Deduplicates ids[0..n_tokens-1] in UB/scalar so repeated mask tokens transfer once.
// - Shares exact `tpot_mte64` per-lane epoch (`kSelfBase`), bank (`epoch & 1`), `kPayABase`, and
//   `kInboxBBase` 1-RTT eager-pull protocol (100% compatible with `attn_normal_mb`, `moe_mb`, `input` MB).
// - When `with_comm == false` (single-rank local test mode), gathers directly from `w_local_bf16`
//   for `raw in [0, rows_per_rank)` without touching `windows[]`.
// ===========================================================================
__aicore__ inline void ag_comm_sharded_embed_mte64_body(
        unsigned lane,
        __gm__ bfloat16_t* out_bf16, __gm__ uint8_t* ids_gm, __gm__ bfloat16_t* w_local_bf16,
        unsigned n_tokens, unsigned rows_per_rank, unsigned repeat_rows,
        unsigned id_is_i32, unsigned rank, bool with_comm,
        __gm__ uint32_t* w0, __gm__ uint32_t* w1, __gm__ uint32_t* w2, __gm__ uint32_t* w3,
        __gm__ uint32_t* w4, __gm__ uint32_t* w5, __gm__ uint32_t* w6, __gm__ uint32_t* w7) {
    if (lane >= tpot_mte64::kLanes) return;

    constexpr unsigned kDim = 5120u;
    constexpr unsigned kCols = 80u;            // 5120 / 64 AIVs
    constexpr unsigned kColBytes = kCols * 2u; // 160 B (exact 5 * 32B)
    static_assert(64u * kCols == tpot_mte64::kSliceBf16, "64 unique tokens x 80 BF16 must fit in 1 MTE64 slice");
    static_assert((kColBytes & 31u) == 0u, "kColBytes must be 32B aligned");

    const unsigned col_off = lane * kCols;

    // 81.1 KiB UB layout (<< 192 KiB; all buffers 32B/256B aligned)
    __ubuf__ bfloat16_t* peers_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(0)); // 81,920 B (8 * 10 KiB)
    __ubuf__ bfloat16_t* zero_bf16  = peers_bf16 + kWorld * tpot_mte64::kSliceBf16;                    // 256 B (128 BF16)
    __ubuf__ uint32_t* seen_self    = reinterpret_cast<__ubuf__ uint32_t*>(zero_bf16 + 128u);          // 32 B
    __ubuf__ uint32_t* stamp        = seen_self + tpot_mte64::kSlotWords;                              // 32 B
    __ubuf__ uint32_t* seen         = stamp + tpot_mte64::kSlotWords;                                  // 256 B
    __ubuf__ uint64_t* ids_ub       = reinterpret_cast<__ubuf__ uint64_t*>(seen + tpot_mte64::kTableWords); // 512 B

    const unsigned ids_bytes = n_tokens * (id_is_i32 ? 4u : 8u);
    if (!with_comm) {
        if ((reinterpret_cast<uint64_t>(ids_gm) & 31ull) == 0ull) {
            const unsigned ids_bytes_up32 = (ids_bytes + 31u) & ~31u;
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(ids_ub),
                                 reinterpret_cast<__gm__ uint32_t*>(ids_gm), ids_bytes_up32);
            AG_COMM_FENCE(PIPE_MTE2, PIPE_S);
        } else {
            dcci_range(ids_gm, static_cast<uint64_t>(ids_bytes));
            if (id_is_i32) {
                __ubuf__ int32_t* dst32 = reinterpret_cast<__ubuf__ int32_t*>(ids_ub);
                __gm__ int32_t* src32 = reinterpret_cast<__gm__ int32_t*>(ids_gm);
                for (unsigned t = 0u; t < n_tokens; ++t) dst32[t] = src32[t];
            } else {
                __ubuf__ int64_t* dst64 = reinterpret_cast<__ubuf__ int64_t*>(ids_ub);
                __gm__ int64_t* src64 = reinterpret_cast<__gm__ int64_t*>(ids_gm);
                for (unsigned t = 0u; t < n_tokens; ++t) dst64[t] = src64[t];
            }
        }
        const uint64_t saved_ctrl = asc_get_ctrl();
        asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
        int64_t uniq_id[64];
        uint8_t uniq_valid[64];
        uint8_t uniq_slot[64];
        uint8_t tok_to_uniq[64];
        unsigned num_uniq = 0u;
        unsigned local_cnt = 0u;
        bool has_invalid = false;
        __ubuf__ int32_t* ids_i32 = reinterpret_cast<__ubuf__ int32_t*>(ids_ub);
        __ubuf__ int64_t* ids_i64 = reinterpret_cast<__ubuf__ int64_t*>(ids_ub);
        for (unsigned t = 0u; t < n_tokens; ++t) {
            const int64_t raw = id_is_i32 ? static_cast<int64_t>(ids_i32[t]) : ids_i64[t];
            unsigned found = num_uniq;
            for (unsigned u = 0u; u < num_uniq; ++u) {
                if (uniq_id[u] == raw) { found = u; break; }
            }
            if (found == num_uniq) {
                uniq_id[num_uniq] = raw;
                if (raw >= 0 && raw < static_cast<int64_t>(rows_per_rank)) {
                    const unsigned sl = local_cnt++;
                    uniq_valid[num_uniq] = 1u;
                    uniq_slot[num_uniq] = static_cast<uint8_t>(sl);
                    asc_copy_gm2ub_align(
                        peers_bf16 + sl * kCols,
                        w_local_bf16 + static_cast<uint64_t>(raw) * kDim + col_off,
                        kColBytes);
                } else {
                    uniq_valid[num_uniq] = 0u;
                    uniq_slot[num_uniq] = 0u;
                    has_invalid = true;
                }
                num_uniq++;
            }
            tok_to_uniq[t] = static_cast<uint8_t>(found);
        }
        if (has_invalid) {
            __ubuf__ uint64_t* z64 = reinterpret_cast<__ubuf__ uint64_t*>(zero_bf16);
            for (unsigned i = 0u; i < (kColBytes >> 3); ++i) z64[i] = 0ull;
        }
        if (local_cnt > 0u) AG_COMM_FENCE(PIPE_MTE2, PIPE_MTE3);
        if (has_invalid) AG_COMM_FENCE(PIPE_S, PIPE_MTE3);
        for (unsigned t = 0u; t < n_tokens; ++t) {
            const unsigned u = static_cast<unsigned>(tok_to_uniq[t]);
            const uint64_t t_base = static_cast<uint64_t>(t) * repeat_rows * kDim + col_off;
            __ubuf__ bfloat16_t* src_u = uniq_valid[u]
                ? (peers_bf16 + static_cast<unsigned>(uniq_slot[u]) * kCols)
                : zero_bf16;
            if (repeat_rows == 1u) {
                asc_copy_ub2gm_align(out_bf16 + t_base, src_u, kColBytes);
            } else {
                #pragma unroll
                for (unsigned r = 0u; r < 4u; ++r) {
                    asc_copy_ub2gm_align(out_bf16 + t_base + static_cast<uint64_t>(r) * kDim,
                                         src_u, kColBytes);
                }
            }
        }
        asc_sync_pipe(PIPE_ALL);
        asc_set_ctrl(saved_ctrl);
        return;
    }

    __gm__ uint32_t* windows[kWorld] = {w0, w1, w2, w3, w4, w5, w6, w7};
    __gm__ uint32_t* self = windows[rank] + tpot_mte64::kSelfBase + lane * tpot_mte64::kSlotWords;

    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(seen_self),
                         reinterpret_cast<__gm__ uint8_t*>(self),
                         1, 32u, 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, 32u, 32u);

    if ((reinterpret_cast<uint64_t>(ids_gm) & 31ull) == 0ull) {
        const unsigned ids_bytes_up32 = (ids_bytes + 31u) & ~31u;
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(ids_ub),
                             reinterpret_cast<__gm__ uint32_t*>(ids_gm), ids_bytes_up32);
        AG_COMM_FENCE(PIPE_MTE2, PIPE_S);
    } else {
        AG_COMM_FENCE(PIPE_MTE2, PIPE_S);
        dcci_range(ids_gm, static_cast<uint64_t>(ids_bytes));
        if (id_is_i32) {
            __ubuf__ int32_t* dst32 = reinterpret_cast<__ubuf__ int32_t*>(ids_ub);
            __gm__ int32_t* src32 = reinterpret_cast<__gm__ int32_t*>(ids_gm);
            for (unsigned t = 0u; t < n_tokens; ++t) dst32[t] = src32[t];
        } else {
            __ubuf__ int64_t* dst64 = reinterpret_cast<__ubuf__ int64_t*>(ids_ub);
            __gm__ int64_t* src64 = reinterpret_cast<__gm__ int64_t*>(ids_gm);
            for (unsigned t = 0u; t < n_tokens; ++t) dst64[t] = src64[t];
        }
    }

    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
    const unsigned old = seen_self[0];
    unsigned status = seen_self[1];
    const unsigned epoch = status ? old : (old + 1u);
    const unsigned bank = epoch & 1u;

    stamp[0] = epoch;
    for (unsigned j = 1u; j < tpot_mte64::kSlotWords; ++j) stamp[j] = 0u;

    int64_t uniq_id[64];
    uint8_t uniq_owner[64];
    uint8_t uniq_slot[64];
    uint8_t tok_to_uniq[64];
    unsigned cnt_per_rank[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    unsigned num_uniq = 0u;
    unsigned last_u = 0u;
    bool has_invalid = false;

    __ubuf__ bfloat16_t* my_slot = peers_bf16 + rank * tpot_mte64::kSliceBf16;
    const int64_t total_vocab = static_cast<int64_t>(kWorld) * static_cast<int64_t>(rows_per_rank);
    __ubuf__ int32_t* ids_i32 = reinterpret_cast<__ubuf__ int32_t*>(ids_ub);
    __ubuf__ int64_t* ids_i64 = reinterpret_cast<__ubuf__ int64_t*>(ids_ub);

    for (unsigned t = 0u; t < n_tokens; ++t) {
        const int64_t raw = id_is_i32 ? static_cast<int64_t>(ids_i32[t]) : ids_i64[t];
        unsigned found = num_uniq;
        if (num_uniq > 0u && uniq_id[last_u] == raw) {
            found = last_u;
        } else {
            for (unsigned u = 0u; u < num_uniq; ++u) {
                if (uniq_id[u] == raw) {
                    found = u;
                    break;
                }
            }
        }
        if (found == num_uniq) {
            uniq_id[num_uniq] = raw;
            if (raw >= 0 && raw < total_vocab) {
                const uint32_t raw_u32 = static_cast<uint32_t>(raw);
                const unsigned ow = owner8_fast(raw_u32, rows_per_rank);
                const unsigned loc = raw_u32 - ow * rows_per_rank;
                const unsigned sl = cnt_per_rank[ow]++;
                uniq_owner[num_uniq] = static_cast<uint8_t>(ow);
                uniq_slot[num_uniq] = static_cast<uint8_t>(sl);
                if (!status && ow == rank) {
                    asc_copy_gm2ub_align(
                        my_slot + sl * kCols,
                        w_local_bf16 + static_cast<uint64_t>(loc) * kDim + col_off,
                        kColBytes);
                }
            } else {
                uniq_owner[num_uniq] = 0xffu;
                uniq_slot[num_uniq] = 0u;
                has_invalid = true;
            }
            num_uniq++;
        }
        tok_to_uniq[t] = static_cast<uint8_t>(found);
        last_u = found;
    }

    if (has_invalid) {
        __ubuf__ uint64_t* z64 = reinterpret_cast<__ubuf__ uint64_t*>(zero_bf16);
        for (unsigned i = 0u; i < (kColBytes >> 3); ++i) z64[i] = 0ull;
    }

    unsigned remote_need_mask = 0u;
    #pragma unroll
    for (unsigned s = 0u; s < kWorld; ++s) {
        if (s != rank && cnt_per_rank[s] > 0u) remote_need_mask |= (1u << s);
    }

    const unsigned my_pub_bytes = cnt_per_rank[rank] * kColBytes;
    bool pulled_any = false;

    if (!status) {
        const unsigned pay_a_lane =
            tpot_mte64::kPayABase + (bank * tpot_mte64::kLanes + lane) * tpot_mte64::kSliceWords;
        const unsigned inbox_b_lane =
            tpot_mte64::kInboxBBase + (bank * tpot_mte64::kLanes + lane) * tpot_mte64::kTableWords;

        if (my_pub_bytes > 0u) {
            AG_COMM_FENCE(PIPE_MTE2, PIPE_MTE3);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + pay_a_lane),
                                 my_slot, my_pub_bytes);
            AG_COMM_FENCE(PIPE_MTE3, PIPE_S);
        }
        AG_COMM_FENCE(PIPE_S, PIPE_MTE3);
        #pragma unroll
        for (unsigned k = 0u; k < kWorld - 1u; ++k) {
            const unsigned dst = (rank + 1u + k) & 7u;
            asc_copy_ub2gm_align(windows[dst] + inbox_b_lane + rank * tpot_mte64::kSlotWords, stamp, 32u);
        }
        AG_COMM_FENCE(PIPE_MTE3, PIPE_MTE2);

        // Overlap local-owned and OOB-zero output stores on PIPE_MTE3 with network RTT!
        if (my_pub_bytes > 0u || has_invalid) {
            for (unsigned t = 0u; t < n_tokens; ++t) {
                const unsigned u = static_cast<unsigned>(tok_to_uniq[t]);
                const unsigned ow = static_cast<unsigned>(uniq_owner[u]);
                if (ow == rank || ow == 0xffu) {
                    const uint64_t t_base = static_cast<uint64_t>(t) * repeat_rows * kDim + col_off;
                    __ubuf__ bfloat16_t* src_u = (ow == rank)
                        ? (my_slot + static_cast<unsigned>(uniq_slot[u]) * kCols)
                        : zero_bf16;
                    if (repeat_rows == 1u) {
                        asc_copy_ub2gm_align(out_bf16 + t_base, src_u, kColBytes);
                    } else {
                        #pragma unroll
                        for (unsigned r = 0u; r < 4u; ++r) {
                            asc_copy_ub2gm_align(out_bf16 + t_base + static_cast<uint64_t>(r) * kDim,
                                                 src_u, kColBytes);
                        }
                    }
                }
            }
        }

        // Wait for ALL 7 peers' doorbells (mandatory for 2-bank ping-pong safety) while eager-pulling needed peers!
        const unsigned rot = (rank + lane) & 7u;
        unsigned pulled = (1u << rank);
        for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(seen),
                                 reinterpret_cast<__gm__ uint8_t*>(windows[rank] + inbox_b_lane),
                                 1, tpot_mte64::kTableWords * 4u, 0, 0, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                 tpot_mte64::kTableWords * 4u, tpot_mte64::kTableWords * 4u);
            AG_COMM_FENCE(PIPE_MTE2, PIPE_S);
            unsigned pending = (~pulled) & 0xFFu;
            unsigned newly = 0u;
            while (pending) {
                const unsigned s = static_cast<unsigned>(__builtin_ctz(pending));
                pending &= pending - 1u;
                if (seen[s * tpot_mte64::kSlotWords] == epoch) newly |= (1u << s);
            }
            if (newly) {
                pulled |= newly;
                const unsigned need = newly & remote_need_mask;
                if (need) {
                    AG_COMM_FENCE(PIPE_S, PIPE_MTE2);
                    unsigned rmask = ((need >> rot) | (need << (8u - rot))) & 0xFFu;
                    while (rmask) {
                        const unsigned k = static_cast<unsigned>(__builtin_ctz(rmask));
                        rmask &= rmask - 1u;
                        const unsigned s = (k + rot) & 7u;
                        const unsigned s_bytes = cnt_per_rank[s] * kColBytes;
                        asc_copy_gm2ub_align(
                            reinterpret_cast<__ubuf__ uint8_t*>(peers_bf16 + s * tpot_mte64::kSliceBf16),
                            reinterpret_cast<__gm__ uint8_t*>(windows[s] + pay_a_lane),
                            1, s_bytes, 0, 0, false,
                            asc_load_l2_cache_mode::NOTALLOC_KEEP, s_bytes, s_bytes);
                    }
                    pulled_any = true;
                    if (pulled == 0xFFu) break;
                } else {
                    if (pulled == 0xFFu) break;
                    AG_COMM_FENCE(PIPE_S, PIPE_MTE2);
                }
            } else {
                AG_COMM_FENCE(PIPE_S, PIPE_MTE2);
            }
        }
        if (pulled != 0xFFu) status = 0x7fc00100U | ((~pulled) & 0xFFu);
    }

    if (status) {
        stamp[0] = (status == seen_self[1]) ? old : epoch;
        stamp[1] = status;
        AG_COMM_FENCE(PIPE_S, PIPE_MTE3);
        asc_copy_ub2gm_align(self, stamp, 32u);
        if (lane == 0u) {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint32_t*>(out_bf16), stamp, 32u);
        }
    } else {
        // Persist per-lane epoch on PIPE_MTE3 (overlaps remote pulls), then scatter remote tokens.
        asc_copy_ub2gm_align(self, stamp, 32u);
        if (pulled_any) {
            AG_COMM_FENCE(PIPE_MTE2, PIPE_MTE3);
            for (unsigned t = 0u; t < n_tokens; ++t) {
                const unsigned u = static_cast<unsigned>(tok_to_uniq[t]);
                const unsigned ow = static_cast<unsigned>(uniq_owner[u]);
                if (ow < kWorld && ow != rank) {
                    const uint64_t t_base = static_cast<uint64_t>(t) * repeat_rows * kDim + col_off;
                    __ubuf__ bfloat16_t* src_u =
                        peers_bf16 + ow * tpot_mte64::kSliceBf16 + static_cast<unsigned>(uniq_slot[u]) * kCols;
                    if (repeat_rows == 1u) {
                        asc_copy_ub2gm_align(out_bf16 + t_base, src_u, kColBytes);
                    } else {
                        #pragma unroll
                        for (unsigned r = 0u; r < 4u; ++r) {
                            asc_copy_ub2gm_align(out_bf16 + t_base + static_cast<uint64_t>(r) * kDim,
                                                 src_u, kColBytes);
                        }
                    }
                }
            }
        }
    }

    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(saved_ctrl);
}


#undef AG_COMM_FENCE

} // namespace ag_comm

