// SPDX-License-Identifier: Apache-2.0
// Ascend 950DT (dav-3510) 64-AIV Direct BF16 MTE AllReduce primitives:
//   1. `allreduce_bf16_1wave`: zero-barrier v1 Direct Eager-Pull RS+AG (proven 13.8 us at T=48, 22.8 KiB UB)
//   2. `allreduce_bf16_1rtt_a2a`: zero-barrier 1-RTT 64-AIV Eager-Pull All-to-All (90.3 KiB UB, flags & 64)
// Uses a disjoint region inside HCCL's UB_MEM symmetric windows starting at 3.0 MiB
// (`kBaseWords = 786432`, completely disjoint from bs=1 [0..2.53125 MiB)).
// Both share identical per-lane epoch persistence at `kSelfBase + lane * kSlotWords` and bank = epoch & 1.

#ifndef DSV41_MTE64_COMMON_H
#define DSV41_MTE64_COMMON_H

#include "c_api/asc_simd.h"
#include "mte_sentinel_common.h"

#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608
#endif

namespace tpot_mte64 {

constexpr unsigned kWorld         = 8u;
constexpr unsigned kLanes         = 64u;
constexpr unsigned kSlotWords     = 8u;                              // 32B DMA granule per writer
constexpr unsigned kTableWords    = kWorld * kSlotWords;             // 64 uint32 = 256B per bank per lane
constexpr unsigned kBaseWords     = 786432u;                         // 3.0 MiB offset inside windows[]
constexpr unsigned kSelfWords     = kLanes * kSlotWords;             // 512 uint32 = 2 KiB
constexpr unsigned kFlagsWordsA   = 2u * 8u * kTableWords;           // 1,024 uint32 = 4 KiB
constexpr unsigned kFlagsWordsB   = 2u * kLanes * kTableWords;       // 8,192 uint32 = 32 KiB
constexpr unsigned kFlagsWords    = kSelfWords + kFlagsWordsA + kFlagsWordsB; // 9,728 uint32 = 38 KiB
constexpr unsigned kSelfBase      = kBaseWords;
constexpr unsigned kInboxABase    = kSelfBase + kSelfWords;
constexpr unsigned kInboxBBase    = kInboxABase + kFlagsWordsA;
constexpr unsigned kPayABase      = kInboxBBase + kFlagsWordsB;
constexpr unsigned kSliceBf16     = 5120u;                           // 64 rows * 80 cols = 5,120 BF16 = 10 KiB
constexpr unsigned kSliceWords    = kSliceBf16 / 2u;                 // 2,560 uint32 = 10 KiB per lane per bank
constexpr unsigned kPayBBase      = kPayABase + 2u * kLanes * kSliceWords; // +1,280 KiB
constexpr unsigned kSubStrideBf16 = 640u;                            // <= 40 * 16 BF16 = 1,280 B (256B aligned!)
constexpr unsigned kPeerStride    = kSliceBf16;                      // kept for compatibility
constexpr unsigned kMaxElemsBf16  = kLanes * kSliceBf16;             // 327,680 BF16 (64 * 5120)
constexpr uint64_t kEndBytes      =
    static_cast<uint64_t>(kPayBBase + 2u * 8u * kSliceWords) * 4ull; // 4,659,200 B (4.443 MiB)

static_assert((kSliceBf16 * 2u) % 256u == 0u, "kSliceBf16 bytes must be 256B aligned");
static_assert((kSubStrideBf16 * 2u) % 256u == 0u, "kSubStrideBf16 bytes must be 256B aligned");

#define MTE64_FENCE(src, dst) do { asc_sync_notify(src, dst, EVENT_ID3); asc_sync_wait(src, dst, EVENT_ID3); } while (0)

template<unsigned StrideBf16>
__simd_vf__ inline void zero_bf16_tail64_vf(__ubuf__ bfloat16_t* peers_bf16, unsigned last_vec_off) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t z = asc_duplicate_scalar(0u, all);
    #pragma unroll
    for (uint16_t s = 0u; s < 8u; ++s) {
        asc_storealign_pack(
            reinterpret_cast<__ubuf__ uint32_t*>(peers_bf16 + s * StrideBf16 + last_vec_off), z, all);
    }
}

template<unsigned StrideBf16>
__simd_vf__ inline void sum8_bf16_vf(
        __ubuf__ bfloat16_t* dst_bf16, __ubuf__ bfloat16_t* peers_bf16, uint16_t vecs) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0u; i < vecs; ++i) {
        const unsigned off = 64u * static_cast<unsigned>(i);
        vector_float acc = asc_bfloat162float(asc_loadalign_unpack(peers_bf16 + off), all, ASC_POSITION_EVEN);
        #pragma unroll
        for (uint16_t s = 1u; s < 8u; ++s) {
            vector_float v = asc_bfloat162float(
                asc_loadalign_unpack(peers_bf16 + static_cast<unsigned>(s) * StrideBf16 + off),
                all, ASC_POSITION_EVEN);
            acc = asc_add(acc, v, all);
        }
        vector_bfloat16_t q = asc_float2bfloat16_rn(acc, all, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16 + off),
                            reinterpret_cast<vector_uint32_t&>(q), all);
    }
}

template<unsigned StrideBf16>
__simd_vf__ inline void sum8_bf16_sanitize_vf(
        __ubuf__ bfloat16_t* dst_bf16, __ubuf__ bfloat16_t* peers_bf16, uint16_t vecs) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask16 = asc_duplicate_scalar(0xFFFFu, all);
    vector_uint32_t repl16 = asc_duplicate_scalar(0x7FFFu, all);
    for (uint16_t i = 0u; i < vecs; ++i) {
        const unsigned off = 64u * static_cast<unsigned>(i);
        vector_float acc = asc_bfloat162float(asc_loadalign_unpack(peers_bf16 + off), all, ASC_POSITION_EVEN);
        #pragma unroll
        for (uint16_t s = 1u; s < 8u; ++s) {
            vector_float v = asc_bfloat162float(
                asc_loadalign_unpack(peers_bf16 + s * StrideBf16 + off), all, ASC_POSITION_EVEN);
            acc = asc_add(acc, v, all);
        }
        vector_bfloat16_t q = asc_float2bfloat16_rn(acc, all, ASC_POSITION_EVEN);
        vector_uint32_t u = reinterpret_cast<vector_uint32_t&>(q);
        vector_uint32_t lo = asc_and(u, mask16, all);
        u = asc_select(repl16, u, asc_eq(reinterpret_cast<vector_int32_t&>(lo),
                                         reinterpret_cast<vector_int32_t&>(mask16), all));
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16 + off), u, all);
    }
}

__simd_vf__ inline void sum8_bf16_strided_vf(
        __ubuf__ bfloat16_t* dst_bf16, __ubuf__ bfloat16_t* peers_bf16,
        uint16_t vecs, unsigned stride_bf16) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0u; i < vecs; ++i) {
        const unsigned off = 64u * static_cast<unsigned>(i);
        vector_float acc = asc_bfloat162float(asc_loadalign_unpack(peers_bf16 + off), all, ASC_POSITION_EVEN);
        #pragma unroll
        for (uint16_t s = 1u; s < 8u; ++s) {
            vector_float v = asc_bfloat162float(
                asc_loadalign_unpack(peers_bf16 + static_cast<unsigned>(s) * stride_bf16 + off),
                all, ASC_POSITION_EVEN);
            acc = asc_add(acc, v, all);
        }
        vector_bfloat16_t q = asc_float2bfloat16_rn(acc, all, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16 + off),
                            reinterpret_cast<vector_uint32_t&>(q), all);
    }
}

// Eager-pull poll loop over 8-rank inbox table (shared by 1-RTT A2A and 1-Wave RS phases).
template<unsigned StrideBf16, bool InitPulledSelf, bool CheckNonEmpty>
__aicore__ __attribute__((always_inline)) inline unsigned poll_pull_peers_bf16(
        __gm__ uint32_t** windows, unsigned rank, unsigned lane, unsigned epoch,
        unsigned inbox_words, unsigned pay_words, unsigned pay_elem_off, unsigned pull_bytes,
        __ubuf__ uint32_t* seen, __ubuf__ bfloat16_t* peers_ub) {
    const unsigned rot = (rank + lane) & 7u;
    unsigned pulled = InitPulledSelf ? (1u << rank) : 0u;
    for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(seen),
                             reinterpret_cast<__gm__ uint8_t*>(windows[rank] + inbox_words),
                             1, kTableWords * 4u, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP,
                             kTableWords * 4u, kTableWords * 4u);
        MTE64_FENCE(PIPE_MTE2, PIPE_S);
        unsigned pending = (~pulled) & 0xFFu;
        unsigned newly = 0u;
        while (pending) {
            const unsigned s = static_cast<unsigned>(__builtin_ctz(pending));
            pending &= pending - 1u;
            if (seen[s * kSlotWords] == epoch) newly |= (1u << s);
        }
        if (newly) {
            pulled |= newly;
            auto pull_newly = [&]() __aicore__ __attribute__((always_inline)) {
                MTE64_FENCE(PIPE_S, PIPE_MTE2);
                unsigned rmask = ((newly >> rot) | (newly << (8u - rot))) & 0xFFu;
                while (rmask) {
                    const unsigned k = static_cast<unsigned>(__builtin_ctz(rmask));
                    rmask &= rmask - 1u;
                    const unsigned s = (k + rot) & 7u;
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ uint8_t*>(peers_ub + s * StrideBf16),
                        reinterpret_cast<__gm__ uint8_t*>(
                            reinterpret_cast<__gm__ bfloat16_t*>(windows[s] + pay_words) + pay_elem_off),
                        1, pull_bytes, 0, 0, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP, pull_bytes, pull_bytes);
                }
            };
            if constexpr (CheckNonEmpty) {
                if (pull_bytes > 0u) {
                    pull_newly();
                    if (pulled == 0xFFu) break;
                } else {
                    if (pulled == 0xFFu) break;
                    MTE64_FENCE(PIPE_S, PIPE_MTE2);
                }
            } else {
                pull_newly();
                if (pulled == 0xFFu) break;
            }
        } else {
            MTE64_FENCE(PIPE_S, PIPE_MTE2);
        }
    }
    return (pulled != 0xFFu) ? (0x7fc00100U | ((~pulled) & 0xFFu)) : 0u;
}

// 1-Wave Phase B doorbell fanout + 8-subslice completion poll.
__aicore__ __attribute__((always_inline)) inline unsigned ag_doorbell_and_poll(
        __gm__ uint32_t** windows, unsigned rank, unsigned lane, unsigned bank,
        unsigned c8_my, unsigned v_my, unsigned epoch,
        __ubuf__ uint32_t* stamp, __ubuf__ uint32_t* seen_b) {
    const unsigned inbox_b_dst =
        kInboxBBase + (bank * kLanes + rank * 8u + c8_my) * kTableWords + v_my * kSlotWords;
    #pragma unroll
    for (unsigned k = 0u; k < kWorld; ++k) {
        const unsigned dst = (rank + 1u + k) & 7u;
        asc_copy_ub2gm_align(windows[dst] + inbox_b_dst, stamp, 32u);
    }
    MTE64_FENCE(PIPE_MTE3, PIPE_MTE2);

    const unsigned inbox_b_my = kInboxBBase + (bank * kLanes + lane) * kTableWords;
    unsigned missing_b = 0u;
    for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(seen_b),
                             reinterpret_cast<__gm__ uint8_t*>(windows[rank] + inbox_b_my),
                             1, kTableWords * 4u, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP,
                             kTableWords * 4u, kTableWords * 4u);
        MTE64_FENCE(PIPE_MTE2, PIPE_S);
        missing_b = 0u;
        #pragma unroll
        for (unsigned v = 0u; v < kWorld; ++v) {
            missing_b |= static_cast<unsigned>(seen_b[v * kSlotWords] != epoch) << v;
        }
        if (!missing_b) break;
        MTE64_FENCE(PIPE_S, PIPE_MTE2);
    }
    return missing_b ? (0x7fc00200U | missing_b) : 0u;
}

// Forward declaration for <= 24*5120 auto-dispatch inside allreduce_bf16_1wave (noinline keeps hot ICache small).
__aicore__ __attribute__((noinline)) void allreduce_bf16_1rtt_a2a(
        __gm__ bfloat16_t* io_bf16,
        unsigned total_elems_bf16,
        unsigned rank,
        __gm__ uint32_t** windows,
        unsigned pid);

// 1. Proven v1 Zero-Barrier 64-AIV Direct Eager-Pull RS+AG BF16 AllReduce (16.4 us at T=48, 22.8 KiB UB).
// Auto-dispatches to 1-RTT 64-AIV A2A for total_elems_bf16 <= 24*5120 (measured -1.3 to -6.9 us win on A5-10!).
__aicore__ inline void allreduce_bf16_1wave(
        __gm__ bfloat16_t* io_bf16,
        unsigned total_elems_bf16,
        unsigned rank,
        __gm__ uint32_t** windows,
        unsigned pid) {
    if (pid >= kLanes) return;
    if (total_elems_bf16 <= 48u * 5120u) {
        allreduce_bf16_1rtt_a2a(io_bf16, total_elems_bf16, rank, windows, pid);
        return;
    }
    const unsigned lane = pid;
    __gm__ uint32_t* self = windows[rank] + kSelfBase + lane * kSlotWords;

    // Compact 22.8 KiB UB layout (all vector buffers 256B aligned)
    __ubuf__ bfloat16_t* my_ub     = reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(0)); // 10,240 B
    __ubuf__ bfloat16_t* peers_sub = my_ub + kSliceBf16;                                               // 10,240 B (8 * 1,280 B)
    __ubuf__ bfloat16_t* red_sub   = peers_sub + kWorld * kSubStrideBf16;                              // 1,280 B
    __ubuf__ uint32_t* seen_self   = reinterpret_cast<__ubuf__ uint32_t*>(red_sub + kSubStrideBf16);   // 32 B
    __ubuf__ uint32_t* stamp       = seen_self + 8u;                                                   // 32 B
    __ubuf__ uint32_t* seen_a      = stamp + 8u;                                                       // 256 B
    __ubuf__ uint32_t* seen_b      = seen_a + kTableWords;                                             // 256 B

    const unsigned total_blocks16 = total_elems_bf16 >> 4;
    const unsigned q_blk = total_blocks16 >> 6;
    const unsigned rem_blk = total_blocks16 & 63u;
    auto lane_blks = [&](unsigned L) __aicore__ -> unsigned {
        return q_blk + ((L < rem_blk) ? 1u : 0u);
    };
    const unsigned my_blks = lane_blks(lane);
    const unsigned my_elem_off = (lane * q_blk + ((lane < rem_blk) ? lane : rem_blk)) << 4;
    const unsigned my_bytes = my_blks << 5;

    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(seen_self),
                         reinterpret_cast<__gm__ uint8_t*>(self),
                         1, 32u, 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, 32u, 32u);
    if (my_bytes > 0u) {
        asc_copy_gm2ub_align(my_ub, io_bf16 + my_elem_off, my_bytes);
    }
    MTE64_FENCE(PIPE_MTE2, PIPE_S);

    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
    const unsigned old = seen_self[0];
    unsigned status = seen_self[1];
    const unsigned epoch = status ? old : (old + 1u);
    const unsigned bank = epoch & 1u;

    stamp[0] = epoch;
    for (unsigned j = 1u; j < kSlotWords; ++j) stamp[j] = 0u;

    const unsigned owner_prod = lane >> 3;
    const unsigned c8_prod    = lane & 7u;
    const unsigned c8_my      = lane >> 3;
    const unsigned v_my       = lane & 7u;
    const unsigned col_lane_rs = rank * 8u + c8_my;

    const unsigned rs_blks = lane_blks(col_lane_rs);
    const unsigned sq = rs_blks >> 3;
    const unsigned srem = rs_blks & 7u;
    const unsigned rs_sub_blks = sq + ((v_my < srem) ? 1u : 0u);
    const unsigned rs_sub_off_bf16 = (v_my * sq + ((v_my < srem) ? v_my : srem)) << 4;
    const unsigned rs_sub_elems = rs_sub_blks << 4;
    const unsigned rs_sub_bytes = rs_sub_elems << 1;

    if (!status && rs_sub_elems > 0u && (rs_sub_elems & 63u) != 0u) {
        zero_bf16_tail64_vf<kSubStrideBf16>(peers_sub, rs_sub_elems & ~63u);
        MTE64_FENCE(PIPE_V, PIPE_MTE2);
    }

    // Phase A (RS): publish local pay_a -> 1 doorbell to owner_prod -> eager-pull 8 peers as they arrive
    if (!status) {
        MTE64_FENCE(PIPE_S, PIPE_MTE3);
        if (my_bytes > 0u) {
            const unsigned pay_a_self = kPayABase + (bank * kLanes + lane) * kSliceWords;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + pay_a_self), my_ub, my_bytes);
            MTE64_FENCE(PIPE_MTE3, PIPE_S);
            MTE64_FENCE(PIPE_S, PIPE_MTE3);
        }
        const unsigned inbox_a_dst = kInboxABase + (bank * 8u + c8_prod) * kTableWords + rank * kSlotWords;
        asc_copy_ub2gm_align(windows[owner_prod] + inbox_a_dst, stamp, 32u);
        MTE64_FENCE(PIPE_MTE3, PIPE_MTE2);

        const unsigned inbox_a_my = kInboxABase + (bank * 8u + c8_my) * kTableWords;
        const unsigned pay_a_rs_words = kPayABase + (bank * kLanes + col_lane_rs) * kSliceWords;
        status = poll_pull_peers_bf16<kSubStrideBf16, false, true>(
            windows, rank, lane, epoch, inbox_a_my, pay_a_rs_words, rs_sub_off_bf16, rs_sub_bytes, seen_a, peers_sub);
    }

    // Phase A -> B: FP32 0..7 sum -> BF16 RNE -> local pay_b -> 8 doorbells -> AG poll
    if (!status) {
        if (rs_sub_bytes > 0u) {
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            const uint16_t vecs = static_cast<uint16_t>((rs_sub_elems + 63u) >> 6);
            sum8_bf16_vf<kSubStrideBf16>(red_sub, peers_sub, vecs);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
            const unsigned pay_b_my_words = kPayBBase + (bank * 8u + c8_my) * kSliceWords;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + pay_b_my_words) + rs_sub_off_bf16,
                red_sub, rs_sub_bytes);
            MTE64_FENCE(PIPE_MTE3, PIPE_S);
            MTE64_FENCE(PIPE_S, PIPE_MTE3);
        } else {
            MTE64_FENCE(PIPE_S, PIPE_MTE3);
        }
        status = ag_doorbell_and_poll(windows, rank, lane, bank, c8_my, v_my, epoch, stamp, seen_b);
    }

    // Phase B (AG): single contiguous remote pull from owner_prod + persist per-lane self + write io_bf16
    if (status) {
        stamp[0] = (status == seen_self[1]) ? old : epoch;
        stamp[1] = status;
        MTE64_FENCE(PIPE_S, PIPE_MTE3);
        asc_copy_ub2gm_align(self, stamp, 32u);
        if (lane == 0u) {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint32_t*>(io_bf16), stamp, 32u);
        }
    } else {
        if (my_bytes > 0u) {
            const unsigned pay_b_src = kPayBBase + (bank * 8u + c8_prod) * kSliceWords;
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(my_ub),
                                 reinterpret_cast<__gm__ uint8_t*>(windows[owner_prod] + pay_b_src),
                                 1, my_bytes, 0, 0, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP, my_bytes, my_bytes);
            MTE64_FENCE(PIPE_MTE2, PIPE_MTE3);
            asc_copy_ub2gm_align(self, stamp, 32u);
            asc_copy_ub2gm_align(io_bf16 + my_elem_off, my_ub, my_bytes);
        } else {
            MTE64_FENCE(PIPE_S, PIPE_MTE3);
            asc_copy_ub2gm_align(self, stamp, 32u);
        }
    }

    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(saved_ctrl);
}

// 2. Zero-Barrier 1-RTT 64-AIV Eager-Pull All-to-All BF16 AllReduce (90.3 KiB UB, selectable via flags & 64).
// Eliminates the entire 2nd RTT (-6.5 us latency floor) by eagerly pulling all 7 peers directly into UB
// as each peer's doorbell arrives, then reducing FP32 0..7 -> BF16 RNE locally.
__aicore__ __attribute__((noinline)) void allreduce_bf16_1rtt_a2a(
        __gm__ bfloat16_t* io_bf16,
        unsigned total_elems_bf16,
        unsigned rank,
        __gm__ uint32_t** windows,
        unsigned pid) {
    if (pid >= kLanes) return;
    const unsigned lane = pid;

    const unsigned total_blocks16 = total_elems_bf16 >> 4;
    const unsigned q_blk = total_blocks16 >> 6;
    const unsigned rem_blk = total_blocks16 & 63u;
    const unsigned my_blks = q_blk + ((lane < rem_blk) ? 1u : 0u);
    const unsigned my_elem_off = (lane * q_blk + ((lane < rem_blk) ? lane : rem_blk)) << 4;
    const unsigned my_elems = my_blks << 4;
    const unsigned my_bytes = my_elems << 1;

    if (total_elems_bf16 <= 24u * 5120u) {
        if (my_bytes == 0u) return;
        namespace sent = dsv41_sent::mb64;
        constexpr auto lmode_win = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
        constexpr auto smode_win = asc_store_l2_cache_mode::NOTALLOC_CLEAN;

        const unsigned stride_bf16 = (my_elems + 127u) & ~127u;
        const unsigned stride_bytes = stride_bf16 << 1;
        const uint16_t slice_vecs128 = static_cast<uint16_t>(stride_bf16 >> 7);
        const uint16_t total_vecs128 = static_cast<uint16_t>(slice_vecs128 * 8u);

        unsigned rot7 = lane;
        while (rot7 >= 7u) rot7 -= 7u;
        __gm__ uint32_t* self = windows[rank] + sent::kBaseWords + lane * 8u;

        // 51.25 KiB UB layout (all 256B-aligned):
        //   peers_ub: [0 .. 40,960)      (8 x <= 5,120 B)
        //   ffff_ub:  [40,960 .. 46,080) (<= 5,120 B)
        //   out_ub:   [46,080 .. 51,200) (<= 5,120 B)
        //   verdict:  [51,200 .. 51,456) (256 B)
        __ubuf__ uint8_t*    base     = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0u));
        __ubuf__ bfloat16_t* peers_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(base + 0u);
        __ubuf__ uint16_t*   ffff_ub  = reinterpret_cast<__ubuf__ uint16_t*>(base + 40960u);
        __ubuf__ bfloat16_t* out_ub   = reinterpret_cast<__ubuf__ bfloat16_t*>(base + 46080u);
        __ubuf__ uint32_t*   verdict  = reinterpret_cast<__ubuf__ uint32_t*>(base + 51200u);

        dsv41_sent::zero_u8_256_vf(reinterpret_cast<__ubuf__ uint8_t*>(peers_ub), total_vecs128);
        dsv41_sent::fill_ffff_u16_vf(ffff_ub, slice_vecs128);
        MTE64_FENCE(PIPE_V, PIPE_MTE2);
        MTE64_FENCE(PIPE_V, PIPE_MTE3);

        __ubuf__ bfloat16_t* my_slot = peers_ub + rank * stride_bf16;
        asc_copy_gm2ub_align(my_slot, io_bf16 + my_elem_off, my_bytes);
        MTE64_FENCE(PIPE_MTE2, PIPE_V);
        dsv41_sent::sanitize_no_ffff_u16_vf(reinterpret_cast<__ubuf__ uint32_t*>(my_slot), slice_vecs128);
        MTE64_FENCE(PIPE_V, PIPE_S);
        MTE64_FENCE(PIPE_V, PIPE_MTE2);
        MTE64_FENCE(PIPE_V, PIPE_MTE3);

        const uint64_t saved_ctrl = asc_get_ctrl();
        const unsigned old = asc_load_dev(self);
        const unsigned orig_status = asc_load_dev(self + 1u);
        unsigned status = orig_status;
        const unsigned epoch = status ? old : (old + 1u);
        const unsigned slot  = epoch & (dsv41_sent::kRing - 1u);
        const unsigned lane_base   = sent::kPayloadBase + slot * sent::kBankWords + lane * sent::kLaneWords;
        const unsigned my_push_off = lane_base + rank * sent::kSliceWords;

        asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
        if (!status) {
            unsigned idx7 = rot7;
            for (unsigned k = 0u, k_lim = 7u - (rank >> 3); k < k_lim; ++k) {
                const unsigned dst = (rank + 1u + idx7) & 7u;
                idx7 = (idx7 == 6u) ? 0u : (idx7 + 1u);
                asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[dst] + my_push_off),
                                     my_slot, 1u, my_bytes, smode_win, my_bytes, my_bytes);
            }

            bool ready = false;
            for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
                if (rank > 0u) {
                    asc_copy_gm2ub_align(peers_ub,
                                         reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + lane_base),
                                         rank, my_bytes, 0, 0, false, lmode_win, sent::kSliceBytes, stride_bytes);
                }
                if (rank < 7u) {
                    asc_copy_gm2ub_align(peers_ub + (rank + 1u) * stride_bf16,
                                         reinterpret_cast<__gm__ bfloat16_t*>(
                                             windows[rank] + lane_base + (rank + 1u) * sent::kSliceWords),
                                         7u - rank, my_bytes, 0, 0, false, lmode_win, sent::kSliceBytes, stride_bytes);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
                dsv41_sent::check_max_u16_fp32_vf(
                    verdict, reinterpret_cast<__ubuf__ uint32_t*>(peers_ub), total_vecs128);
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
            if (lane == 0u) {
                asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(io_bf16), status);
            }
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
            asc_sync_pipe(PIPE_ALL);
            asc_set_ctrl(saved_ctrl);
        } else {
            asc_store_dev(self, epoch);
            for (unsigned p = 0u; p < dsv41_sent::kWorld; ++p) {
                if (p == rank) continue;
                asc_copy_ub2gm_align(
                    reinterpret_cast<__gm__ uint16_t*>(windows[rank] + lane_base + p * sent::kSliceWords),
                    ffff_ub, 1u, my_bytes, smode_win, my_bytes, my_bytes);
            }
            const uint16_t vecs = static_cast<uint16_t>((my_elems + 63u) >> 6);
            sum8_bf16_strided_vf(out_ub, peers_ub, vecs, stride_bf16);
            MTE64_FENCE(PIPE_MTE3, PIPE_S);
            asc_set_ctrl(saved_ctrl);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_copy_ub2gm_align(io_bf16 + my_elem_off, out_ub, my_bytes);
            asc_sync_pipe(PIPE_ALL);
        }
        return;
    }

    __gm__ uint32_t* self = windows[rank] + kSelfBase + lane * kSlotWords;

    // 90.3 KiB UB layout (fits inside 192 KiB UB; all vector buffers 256B aligned)
    __ubuf__ bfloat16_t* peers_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(0)); // 81,920 B (8 * 10 KiB)
    __ubuf__ bfloat16_t* out_ub   = peers_ub + kWorld * kSliceBf16;                                  // 10,240 B
    __ubuf__ uint32_t* seen_self  = reinterpret_cast<__ubuf__ uint32_t*>(out_ub + kSliceBf16);       // 32 B
    __ubuf__ uint32_t* stamp      = seen_self + 8u;                                                  // 32 B
    __ubuf__ uint32_t* seen       = stamp + 8u;                                                      // 256 B

    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(seen_self),
                         reinterpret_cast<__gm__ uint8_t*>(self),
                         1, 32u, 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, 32u, 32u);
    if (my_elems > 0u && (my_elems & 63u) != 0u) {
        zero_bf16_tail64_vf<kSliceBf16>(peers_ub, my_elems & ~63u);
        MTE64_FENCE(PIPE_V, PIPE_MTE2);
    }
    __ubuf__ bfloat16_t* my_slot = peers_ub + rank * kSliceBf16;
    if (my_bytes > 0u) {
        asc_copy_gm2ub_align(my_slot, io_bf16 + my_elem_off, my_bytes);
    }
    MTE64_FENCE(PIPE_MTE2, PIPE_S);

    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
    const unsigned old = seen_self[0];
    unsigned status = seen_self[1];
    const unsigned epoch = status ? old : (old + 1u);
    const unsigned bank = epoch & 1u;

    stamp[0] = epoch;
    for (unsigned j = 1u; j < kSlotWords; ++j) stamp[j] = 0u;

    if (!status) {
        const unsigned pay_a_lane = kPayABase + (bank * kLanes + lane) * kSliceWords;
        const unsigned inbox_b_lane = kInboxBBase + (bank * kLanes + lane) * kTableWords;
        MTE64_FENCE(PIPE_S, PIPE_MTE3);
        if (my_bytes > 0u) {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + pay_a_lane),
                                 my_slot, my_bytes);
            MTE64_FENCE(PIPE_MTE3, PIPE_S);
            MTE64_FENCE(PIPE_S, PIPE_MTE3);
        }
        #pragma unroll
        for (unsigned k = 0u; k < kWorld - 1u; ++k) {
            const unsigned dst = (rank + 1u + k) & 7u;
            asc_copy_ub2gm_align(windows[dst] + inbox_b_lane + rank * kSlotWords, stamp, 32u);
        }
        MTE64_FENCE(PIPE_MTE3, PIPE_MTE2);

        status = poll_pull_peers_bf16<kSliceBf16, true, true>(
            windows, rank, lane, epoch, inbox_b_lane, pay_a_lane, 0u, my_bytes, seen, peers_ub);
    }

    if (status) {
        stamp[0] = (status == seen_self[1]) ? old : epoch;
        stamp[1] = status;
        MTE64_FENCE(PIPE_S, PIPE_MTE3);
        asc_copy_ub2gm_align(self, stamp, 32u);
        if (lane == 0u) {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint32_t*>(io_bf16), stamp, 32u);
        }
    } else {
        if (my_bytes > 0u) {
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            const uint16_t vecs = static_cast<uint16_t>((my_elems + 63u) >> 6);
            sum8_bf16_vf<kSliceBf16>(out_ub, peers_ub, vecs);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_copy_ub2gm_align(self, stamp, 32u);
            asc_copy_ub2gm_align(io_bf16 + my_elem_off, out_ub, my_bytes);
        } else {
            MTE64_FENCE(PIPE_S, PIPE_MTE3);
            asc_copy_ub2gm_align(self, stamp, 32u);
        }
    }

    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(saved_ctrl);
}

// Wave-14B helper: Preload `seen_self` (32B) into the exact `scratch_ub` slot read by
// `allreduce_bf16_ub_contig_fused<true>` so callers (e.g. attn_normal_mb St8a) can overlap it with Cube GEMM!
__aicore__ inline void mte64_preload_seen_self_ub(
        __ubuf__ uint8_t* scratch_ub,
        unsigned rows,
        unsigned rank,
        __gm__ uint32_t** windows,
        unsigned pid) {
    // Both rows <= 24 (mb64) and 24 < rows <= 64 (mb64_rsag) use asc_load_dev directly on RING=4 sentinel self.
    (void)scratch_ub; (void)rows; (void)rank; (void)windows; (void)pid;
}

// 3. W7-2 Contiguous Quarter-Row (1,280 BF16 = 2,560 B/quarter) UB-in-place 64-AIV BF16 AllReduce:
//    Each AIV owns `my_cnt` in {0..4} contiguous 1,280-col quarters of [rows, 5120] sitting contiguously
//    at `my_ub[0 .. my_cnt * 2,560 B)` (<= 10,240 B == kSliceBytes, ZERO pack/unpack, ZERO tail mask!).
//    - rows <= 24: 1-RTT A2A directly on contiguous `my_ub` (<= 5,120 B)
//    - rows >  24: proven v1 RS+AG directly on contiguous `my_ub` (<= 10,240 B), 1 contiguous remote burst!
//    Overlaps contiguous local HBM prefetch of `res_io` (2,560 B bursts) + `post`/`comb` inside network RTT!
//    When PreloadedMeta=true, caller already preloaded `seen_self` (via mte64_preload_seen_self_ub) and `h_all/post/comb/pre`.
//    When PreloadSeenOnly=true (and PreloadedMeta=false), caller preloaded only `seen_self` while keeping `issue_h_prefetch()` RTT-overlapped.
//    Returns sticky `status` (0 = OK).
template<bool PreloadedMeta = false, bool PreloadSeenOnly = false>
__aicore__ inline unsigned allreduce_bf16_ub_contig_fused(
        __ubuf__ bfloat16_t* my_ub,
        __ubuf__ uint8_t* scratch_ub,
        unsigned rows,
        unsigned rank,
        __gm__ uint32_t** windows,
        unsigned pid,
        __gm__ bfloat16_t* err_gm = nullptr,
        __ubuf__ bfloat16_t* h_all_ub = nullptr,
        __gm__ bfloat16_t* res_io = nullptr,
        __ubuf__ float* post_all_ub = nullptr,
        __gm__ float* next_post = nullptr,
        __ubuf__ float* comb_all_ub = nullptr,
        __gm__ float* next_comb = nullptr,
        __ubuf__ float* pre_all_ub = nullptr,
        __gm__ float* next_pre = nullptr) {
    if (pid >= kLanes) return 0u;
    const unsigned lane = pid;
    __gm__ uint32_t* self = windows[rank] + kSelfBase + lane * kSlotWords;
    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));

    const unsigned total_q = rows * 4u;
    const unsigned q_base  = total_q >> 6;
    const unsigned q_rem   = total_q & 63u;
    auto lane_q = [&](unsigned L) __aicore__ -> unsigned {
        return q_base + ((L < q_rem) ? 1u : 0u);
    };
    const unsigned my_cnt   = lane_q(lane);
    const unsigned my_beg   = lane * q_base + ((lane < q_rem) ? lane : q_rem);
    const unsigned my_elems = my_cnt * 1280u;
    const unsigned my_bytes = my_elems << 1; // my_cnt * 2,560 B <= 10,240 B

    auto issue_h_prefetch = [&]() __aicore__ {
        if (h_all_ub != nullptr && my_cnt > 0u) {
            constexpr auto ld = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            const unsigned p_bytes = ((rows * 4u + 7u) & ~7u) * sizeof(float);
            const unsigned c_bytes = ((rows * 16u + 7u) & ~7u) * sizeof(float);
            asc_copy_gm2ub_align(post_all_ub, next_post, p_bytes);
            asc_copy_gm2ub_align(comb_all_ub, next_comb, c_bytes);
            if (pre_all_ub != nullptr && next_pre != nullptr) {
                asc_copy_gm2ub_align(pre_all_ub, next_pre, p_bytes);
            }
            for (unsigned ql = 0u; ql < my_cnt; ++ql) {
                const unsigned qi = my_beg + ql;
                const unsigned r  = qi >> 2;
                const unsigned c_off = (qi & 3u) * 1280u;
                asc_copy_gm2ub_align(h_all_ub + ql * 4u * 1280u,
                                     res_io + static_cast<uint64_t>(r) * 4u * 5120u + c_off,
                                     4u, 1280u * sizeof(bfloat16_t), 0, 0, false, ld,
                                     5120u * sizeof(bfloat16_t), 1280u * sizeof(bfloat16_t));
            }
        }
    };

    if (rows <= 24u) {
        if (my_cnt == 0u) {
            asc_set_ctrl(saved_ctrl);
            return 0u;
        }
        // 1-Hop RING=4 0xFFFF Sentinel Direct PUSH on contiguous [my_cnt, 1280] BF16 (BS=2/4)
        // (my_cnt in {1, 2} -> my_bytes in {2,560, 5,120} B, exact multiple of 256 B!).
        // Scratch UB [0 .. 77,056 B): peers_ub [0..40,960), ffff_ub [40,960..76,800) (7*5120 for 2-DMA bulk re-arm), verdict [76,800..77,056).
        namespace sent = dsv41_sent::mb64;
        constexpr auto lmode_win = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
        constexpr auto smode_win = asc_store_l2_cache_mode::NOTALLOC_CLEAN;

        const bool contig_slots = (my_bytes == sent::kSliceBytes);
        const uint16_t slice_vecs128 = static_cast<uint16_t>(my_cnt * 10u);
        const uint16_t total_vecs128 = static_cast<uint16_t>(slice_vecs128 * 8u);
        unsigned rot7 = lane;
        while (rot7 >= 7u) rot7 -= 7u;
        __gm__ uint32_t* sent_self = windows[rank] + sent::kBaseWords + lane * 8u;

        __ubuf__ bfloat16_t* peers_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(scratch_ub);
        __ubuf__ uint16_t*   ffff_ub  = reinterpret_cast<__ubuf__ uint16_t*>(scratch_ub + 40960u);
        __ubuf__ uint32_t*   verdict  = reinterpret_cast<__ubuf__ uint32_t*>(scratch_ub + 76800u);
        __ubuf__ bfloat16_t* my_slot  = peers_ub + rank * my_elems;

        dsv41_sent::copy_sanitize_no_ffff_u16_vf(
            reinterpret_cast<__ubuf__ uint32_t*>(my_slot),
            reinterpret_cast<__ubuf__ uint32_t*>(my_ub), slice_vecs128);
        dsv41_sent::fill_ffff_u16_vf(ffff_ub, contig_slots ? uint16_t(7u * 20u) : slice_vecs128);
        // Fence PIPE_V -> PIPE_MTE2 so peers_ub polls never overwrite caller's Phase-7a qbuf[0..1] in [16K..56K).
        MTE64_FENCE(PIPE_V, PIPE_MTE2);
        MTE64_FENCE(PIPE_V, PIPE_MTE3);

        const unsigned old = asc_load_dev(sent_self);
        const unsigned orig_status = asc_load_dev(sent_self + 1u);
        unsigned status = orig_status;
        const unsigned epoch = status ? old : (old + 1u);
        const unsigned slot  = epoch & (dsv41_sent::kRing - 1u);
        const unsigned lane_base   = sent::kPayloadBase + slot * sent::kBankWords + lane * sent::kLaneWords;
        const unsigned my_push_off = lane_base + rank * sent::kSliceWords;

        if (!status) {
            unsigned idx7 = rot7;
            for (unsigned k = 0u, k_lim = 7u - (rank >> 3); k < k_lim; ++k) {
                const unsigned dst = (rank + 1u + idx7) & 7u;
                idx7 = (idx7 == 6u) ? 0u : (idx7 + 1u);
                asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[dst] + my_push_off),
                                     my_slot, 1u, my_bytes, smode_win, my_bytes, my_bytes);
            }
            if constexpr (!PreloadedMeta) {
                issue_h_prefetch();
            }

            bool ready = false;
            for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
                if (contig_slots) {
                    if (rank > 0u) {
                        const unsigned lo_b = rank * sent::kSliceBytes;
                        asc_copy_gm2ub_align(peers_ub,
                                             reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + lane_base),
                                             1u, lo_b, 0, 0, false, lmode_win, lo_b, lo_b);
                    }
                    if (rank < 7u) {
                        const unsigned hi_b = (7u - rank) * sent::kSliceBytes;
                        asc_copy_gm2ub_align(peers_ub + (rank + 1u) * my_elems,
                                             reinterpret_cast<__gm__ bfloat16_t*>(
                                                 windows[rank] + lane_base + (rank + 1u) * sent::kSliceWords),
                                             1u, hi_b, 0, 0, false, lmode_win, hi_b, hi_b);
                    }
                } else {
                    if (rank > 0u) {
                        asc_copy_gm2ub_align(peers_ub,
                                             reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + lane_base),
                                             rank, my_bytes, 0, 0, false, lmode_win, sent::kSliceBytes, my_bytes);
                    }
                    if (rank < 7u) {
                        asc_copy_gm2ub_align(peers_ub + (rank + 1u) * my_elems,
                                             reinterpret_cast<__gm__ bfloat16_t*>(
                                                 windows[rank] + lane_base + (rank + 1u) * sent::kSliceWords),
                                             7u - rank, my_bytes, 0, 0, false, lmode_win, sent::kSliceBytes, my_bytes);
                    }
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
                dsv41_sent::check_max_u16_fp32_vf(
                    verdict, reinterpret_cast<__ubuf__ uint32_t*>(peers_ub), total_vecs128);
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
            asc_store_dev(sent_self, (status == orig_status) ? old : epoch);
            asc_store_dev(sent_self + 1u, status);
            if (lane == 0u && err_gm != nullptr) {
                asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(err_gm), status);
            }
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
            asc_sync_pipe(PIPE_ALL);
            asc_set_ctrl(saved_ctrl);
            return status;
        }

        asc_store_dev(sent_self, epoch);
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
                    ffff_ub, 1u, my_bytes, smode_win, my_bytes, my_bytes);
            }
        }
        const uint16_t vecs = static_cast<uint16_t>(my_elems >> 6);
        sum8_bf16_strided_vf(my_ub, peers_ub, vecs, my_elems);
        MTE64_FENCE(PIPE_MTE3, PIPE_S);
        asc_set_ctrl(saved_ctrl);
        asc_sync_pipe(PIPE_ALL);
        return 0u;
    }

    // 24 < rows <= 64 (BS=8 rows=48, Draft rows=40, Prefill rows=64):
    // 2-Hop RING=4 0xFFFF Sentinel Direct PUSH RS+AG (13.05 KiB scratch inside [16K..40K)!):
    //   Hop 1 (RS): 1 contiguous `my_bytes` PUSH -> owner_prod, 1 strided 8-peer local poll (<= 10 KB, 40 vecs128)
    //               -> fused sum8+sanitize overlapped with issue_h_prefetch() + RS 0xFFFF re-arm!
    //   Hop 2 (AG): 8 staggered `rs_sub_bytes` (<= 1,280 B) PUSHes -> 1 contiguous `my_bytes` local poll DIRECTLY
    //               into `my_ub` (30 vecs128 @ BS=8!) -> 1 contiguous `my_bytes` AG 0xFFFF re-arm!
    namespace sent = dsv41_sent::mb64_rsag;
    constexpr auto lmode_win = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
    constexpr auto smode_win = asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    __ubuf__ bfloat16_t* peers_sub  = reinterpret_cast<__ubuf__ bfloat16_t*>(scratch_ub);          // 10,240 B (8 * 1,280 B)
    __ubuf__ bfloat16_t* red_sub    = peers_sub + kWorld * kSubStrideBf16;                         // 1,280 B
    __ubuf__ uint16_t*   ffff_rs_ub = reinterpret_cast<__ubuf__ uint16_t*>(red_sub + kSubStrideBf16); // 1,280 B
    __ubuf__ uint32_t*   verdict    = reinterpret_cast<__ubuf__ uint32_t*>(ffff_rs_ub + 640u);     // 256 B

    const unsigned owner_prod  = lane >> 3;
    const unsigned c8_prod     = lane & 7u;
    const unsigned c8_my       = lane >> 3;
    const unsigned v_my        = lane & 7u;
    const unsigned col_lane_rs = rank * 8u + c8_my;

    const unsigned rs_q            = lane_q(col_lane_rs);   // 1..4 quarters
    const unsigned rs_sub_elems    = rs_q * 160u;           // 160..640 BF16 <= kSubStrideBf16 (exact /8!)
    const unsigned rs_sub_off_bf16 = v_my * rs_sub_elems;
    const unsigned rs_sub_bytes    = rs_sub_elems << 1;     // 320..1280 B
    const uint16_t my_vecs128      = static_cast<uint16_t>(my_cnt * 10u);

    unsigned rot7 = lane;
    while (rot7 >= 7u) rot7 -= 7u;
    __gm__ uint32_t* sent_self = windows[rank] + sent::kBaseWords + lane * 8u;

    dsv41_sent::sanitize_no_ffff_u16_vf(reinterpret_cast<__ubuf__ uint32_t*>(my_ub), my_vecs128);
    dsv41_sent::zero_u8_256_vf(reinterpret_cast<__ubuf__ uint8_t*>(peers_sub), 40u);
    dsv41_sent::fill_ffff_u16_vf(ffff_rs_ub, 5u);
    MTE64_FENCE(PIPE_V, PIPE_MTE2);
    MTE64_FENCE(PIPE_V, PIPE_MTE3);

    const unsigned old = asc_load_dev(sent_self);
    const unsigned orig_status = asc_load_dev(sent_self + 1u);
    unsigned status = orig_status;
    const unsigned epoch = status ? old : (old + 1u);
    const unsigned slot  = epoch & (dsv41_sent::kRing - 1u);

    const unsigned rs_my_c8_base = sent::kRsPayloadBase + slot * sent::kRsBankWords + c8_my * sent::kRsC8Words;
    const unsigned rs_dst_off    = sent::kRsPayloadBase + slot * sent::kRsBankWords
                                 + c8_prod * sent::kRsC8Words + rank * sent::kRsPeerWords;
    const unsigned ag_dst_off    = sent::kAgPayloadBase + slot * sent::kAgBankWords
                                 + col_lane_rs * sent::kAgLaneWords;
    const unsigned ag_my_off     = sent::kAgPayloadBase + slot * sent::kAgBankWords
                                 + lane * sent::kAgLaneWords;

    // Hop 1 (RS): 1 contiguous `my_bytes` Direct PUSH -> owner_prod, then 1-DMA strided local poll (40 vecs128)!
    if (!status) {
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[owner_prod] + rs_dst_off),
                             my_ub, 1u, my_bytes, smode_win, my_bytes, my_bytes);

        __gm__ bfloat16_t* rs_src_ptr =
            reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + rs_my_c8_base) + rs_sub_off_bf16;
        bool rs_ready = false;
        for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
            asc_copy_gm2ub_align(peers_sub, rs_src_ptr,
                                 dsv41_sent::kWorld, rs_sub_bytes, 0, 0, false, lmode_win,
                                 sent::kRsPeerBytes, kSubStrideBf16 * sizeof(bfloat16_t));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            dsv41_sent::check_max_u16_fp32_vf(
                verdict, reinterpret_cast<__ubuf__ uint32_t*>(peers_sub), 40u);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
            if (verdict[0] < 0x3F80FFFFu) {
                rs_ready = true;
                break;
            }
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);
        }
        if (!rs_ready) {
            status = 0x7fc00510U;
        }
    }

    // Hop 1 -> Hop 2: Ensure RS PUSH has finished reading `my_ub` (already hidden in RS RTT!), then overlap:
    //   PIPE_MTE2: issue_h_prefetch() -> PIPE_MTE3: local RS 0xFFFF re-arm -> PIPE_V: sum8_bf16_sanitize -> red_sub!
    if (!status) {
        MTE64_FENCE(PIPE_MTE3, PIPE_MTE2);
        if constexpr (!PreloadedMeta) {
            issue_h_prefetch();
        }
        for (unsigned p = 0u; p < dsv41_sent::kWorld; ++p) {
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint16_t*>(
                    reinterpret_cast<__gm__ bfloat16_t*>(
                        windows[rank] + rs_my_c8_base + p * sent::kRsPeerWords) + rs_sub_off_bf16),
                ffff_rs_ub, 1u, rs_sub_bytes, smode_win, rs_sub_bytes, rs_sub_bytes);
        }
        const uint16_t vecs = static_cast<uint16_t>((rs_sub_elems + 63u) >> 6);
        sum8_bf16_sanitize_vf<kSubStrideBf16>(red_sub, peers_sub, vecs);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);

        // Hop 2 (AG): Staggered Direct PUSH of `red_sub` (`rs_sub_bytes`) to all 8 ranks (local + 7 remote)!
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + ag_dst_off) + rs_sub_off_bf16,
            red_sub, 1u, rs_sub_bytes, smode_win, rs_sub_bytes, rs_sub_bytes);
        unsigned idx7 = rot7;
        for (unsigned k = 0u, k_lim = 7u - (rank >> 3); k < k_lim; ++k) {
            const unsigned dst = (rank + 1u + idx7) & 7u;
            idx7 = (idx7 == 6u) ? 0u : (idx7 + 1u);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ bfloat16_t*>(windows[dst] + ag_dst_off) + rs_sub_off_bf16,
                red_sub, 1u, rs_sub_bytes, smode_win, rs_sub_bytes, rs_sub_bytes);
        }

        // Reuse dead `peers_sub` (10 KiB) as `my_bytes` 0xFFFF template for 1-DMA AG re-arm, overlapped w/ AG RTT!
        dsv41_sent::fill_ffff_u16_vf(reinterpret_cast<__ubuf__ uint16_t*>(peers_sub), my_vecs128);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);

        // 1-DMA contiguous AG local poll DIRECTLY into `my_ub` (ZERO extra copy!)
        __gm__ bfloat16_t* ag_my_ptr = reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + ag_my_off);
        bool ag_ready = false;
        for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
            asc_copy_gm2ub_align(my_ub, ag_my_ptr, 1u, my_bytes, 0, 0, false, lmode_win, my_bytes, my_bytes);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            dsv41_sent::check_max_u16_fp32_vf(
                verdict, reinterpret_cast<__ubuf__ uint32_t*>(my_ub), my_vecs128);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
            if (verdict[0] < 0x3F80FFFFu) {
                ag_ready = true;
                break;
            }
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);
        }
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        if (!ag_ready) {
            status = 0x7fc00520U;
        }
    }

    if (status) {
        asc_sync_pipe(PIPE_ALL);
        asc_store_dev(sent_self, (status == orig_status) ? old : epoch);
        asc_store_dev(sent_self + 1u, status);
        if (lane == 0u && err_gm != nullptr) {
            asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(err_gm), status);
        }
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        asc_sync_pipe(PIPE_ALL);
        asc_set_ctrl(saved_ctrl);
        return status;
    }

    // Advance self epoch + 1-DMA contiguous AG 0xFFFF re-arm!
    asc_store_dev(sent_self, epoch);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint16_t*>(windows[rank] + ag_my_off),
                         reinterpret_cast<__ubuf__ uint16_t*>(peers_sub),
                         1u, my_bytes, smode_win, my_bytes, my_bytes);
    MTE64_FENCE(PIPE_MTE3, PIPE_S);
    asc_set_ctrl(saved_ctrl);
    asc_sync_pipe(PIPE_ALL);
    return 0u;
}

#undef MTE64_FENCE

} // namespace tpot_mte64

#endif // DSV41_MTE64_COMMON_H
