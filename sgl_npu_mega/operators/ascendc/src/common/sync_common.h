// SPDX-License-Identifier: Apache-2.0
// Shared Ascend 950DT (dav-3510) Sync, Barrier, Cache, DMA, and Rank-Pick Primitives.
#pragma once

#include "c_api/asc_simd.h"
#include <stdint.h>

namespace dsv41 {

// Core/sub-block identity helpers: standalone `-x asc` uses `block_idx` / `asc_get_sub_block_id()`;
// BladeRT ABI-4 native children run without `asc_init()` and read CP1 hardware IDs directly.
__aicore__ inline unsigned cur_block_idx() {
#ifdef DSV41_BLADERT_NATIVE
    return static_cast<unsigned>(get_block_idx());
#else
    return static_cast<unsigned>(block_idx);
#endif
}

__aicore__ inline unsigned cur_sub_block_id() {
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

__aicore__ inline float u32_as_f32(uint32_t bits) {
    union { uint32_t u; float f; } v;
    v.u = bits;
    return v.f;
}

// Mixed 1:2 full-chip hardware barrier (32 AIC + 64 AIV).
// InterId and TrailingPipeAll match each caller's exact hardware flag/pipe sequence.
// Under DSV41_BLADERT_NATIVE, remap off BladeRT-reserved FFTS+ flags {11, 12, 13, 14}
// (and intra sub1 aliases {27, 28, 29, 30}) to proven BladeRT-safe {6/22, 8, 7/23}.
template <uint16_t InterId = 11u, bool TrailingPipeAll = false>
__aicore__ inline void rendezvous() {
#ifdef DSV41_BLADERT_NATIVE
    constexpr uint16_t kIntraIn0 = 6u;
    constexpr uint16_t kIntraIn1 = 22u;
    constexpr uint16_t kInterAic = 8u;
    constexpr uint16_t kIntraOut0 = 7u;
    constexpr uint16_t kIntraOut1 = 23u;
#else
    constexpr uint16_t kIntraIn0 = 12u;
    constexpr uint16_t kIntraIn1 = 28u;
    constexpr uint16_t kInterAic = InterId;
    constexpr uint16_t kIntraOut0 = 13u;
    constexpr uint16_t kIntraOut1 = 29u;
#endif
    asc_sync_pipe(PIPE_ALL);
    if ASC_IS_AIC {
        asc_sync_intra_wait(PIPE_S, kIntraIn0);
        asc_sync_intra_wait(PIPE_S, kIntraIn1);
        asc_sync_inter_arrive(PIPE_FIX, kInterAic);
        asc_sync_inter_wait(PIPE_S, kInterAic);
        asc_sync_intra_arrive(PIPE_S, kIntraOut0);
        asc_sync_intra_arrive(PIPE_S, kIntraOut1);
    }
    if ASC_IS_AIV {
        asc_sync_intra_arrive(PIPE_MTE3, kIntraIn0);
        asc_sync_intra_wait(PIPE_S, kIntraOut0);
    }
    if constexpr (TrailingPipeAll) {
        asc_sync_pipe(PIPE_ALL);
    }
}

// Unconditional BladeRT-safe mixed 1:2 barrier using {6/22, 8, 7/23} (independent of DSV41_BLADERT_NATIVE).
template <bool TrailingPipeAll = true>
__aicore__ inline void rendezvous_bladert() {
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
    if constexpr (TrailingPipeAll) {
        asc_sync_pipe(PIPE_ALL);
    }
}

// AIV-only global barrier relayed via AIC PIPE_S without draining AIC PIPE_MTE2.
template <uint16_t InterFlag = 11u, bool AivPipeAll = true>
__aicore__ inline void aiv_barrier_no_aic_stall() {
#ifdef DSV41_BLADERT_NATIVE
    constexpr uint16_t kIntraIn0 = 6u;
    constexpr uint16_t kIntraIn1 = 22u;
    constexpr uint16_t kInterAic = 8u;
    constexpr uint16_t kIntraOut0 = 7u;
    constexpr uint16_t kIntraOut1 = 23u;
#else
    constexpr uint16_t kIntraIn0 = 12u;
    constexpr uint16_t kIntraIn1 = 28u;
    constexpr uint16_t kInterAic = InterFlag;
    constexpr uint16_t kIntraOut0 = 13u;
    constexpr uint16_t kIntraOut1 = 29u;
#endif
    if ASC_IS_AIV {
        if constexpr (AivPipeAll) {
            asc_sync_pipe(PIPE_ALL);
        }
        asc_sync_intra_arrive(PIPE_MTE3, kIntraIn0);
        asc_sync_intra_wait(PIPE_S, kIntraOut0);
    }
    if ASC_IS_AIC {
        asc_sync_intra_wait(PIPE_S, kIntraIn0);
        asc_sync_intra_wait(PIPE_S, kIntraIn1);
        asc_sync_inter_arrive(PIPE_FIX, kInterAic);
        asc_sync_inter_wait(PIPE_S, kInterAic);
        asc_sync_intra_arrive(PIPE_S, kIntraOut0);
        asc_sync_intra_arrive(PIPE_S, kIntraOut1);
    }
}

// Only block_idx < 20 (pid 0..39, producers of x, xq, a, sa) sync AIV -> AIC.
__aicore__ inline void stage2_to_3_sync_col40() {
#ifdef DSV41_BLADERT_NATIVE
    constexpr uint16_t kIntraIn0 = 6u;
    constexpr uint16_t kIntraIn1 = 22u;
    constexpr uint16_t kInterAic = 8u;
#else
    constexpr uint16_t kIntraIn0 = 12u;
    constexpr uint16_t kIntraIn1 = 28u;
    constexpr uint16_t kInterAic = 11u;
#endif
    const unsigned blk = cur_block_idx();
    if ASC_IS_AIV {
        if (blk < 20u) {
            asc_sync_pipe(PIPE_ALL);
            asc_sync_intra_arrive(PIPE_MTE3, kIntraIn0);
        }
    }
    if ASC_IS_AIC {
        if (blk < 20u) {
            asc_sync_intra_wait(PIPE_S, kIntraIn0);
            asc_sync_intra_wait(PIPE_S, kIntraIn1);
        }
        asc_sync_inter_arrive(PIPE_FIX, kInterAic);
        asc_sync_inter_wait(PIPE_S, kInterAic);
    }
}

// Intra-block AIV <-> AIC ring handshakes (W13/W2 L1 stripe sync).
__aicore__ inline void mx_ready(unsigned group = 0u) {
#if V41_MX_BLOCK_SYNC
    asc_sync_block_arrive(PIPE_MTE3, group);
#else
    (void)group;
    asc_sync_intra_arrive(PIPE_MTE3, 0);
#endif
}

__aicore__ inline void mx_wait_ready(unsigned group = 0u) {
#if V41_MX_BLOCK_SYNC
    asc_sync_block_wait(PIPE_MTE1, group);
#else
    (void)group;
    asc_sync_intra_wait(PIPE_MTE1, 0);
    asc_sync_intra_wait(PIPE_MTE1, 16);
#endif
}

__aicore__ inline void mx_release() {
#if V41_MX_BLOCK_SYNC
    asc_sync_block_arrive(PIPE_MTE1, 15);
#else
    asc_sync_intra_arrive(PIPE_MTE1, 1);
    asc_sync_intra_arrive(PIPE_MTE1, 17);
#endif
}

__aicore__ inline void mx_wait_release() {
#if V41_MX_BLOCK_SYNC
    asc_sync_block_wait(PIPE_MTE3, 15);
#else
    asc_sync_intra_wait(PIPE_MTE3, 1);
#endif
}

// Scalar DCache invalidate range [ptr, ptr + nbytes), without or with DSB_DDR.
__aicore__ inline void dcci_no_dsb(__gm__ const void* ptr, uint64_t nbytes) {
    if (!ptr || nbytes == 0ull) return;
    const uint64_t beg = reinterpret_cast<uint64_t>(ptr) & ~63ull;
    const uint64_t end = (reinterpret_cast<uint64_t>(ptr) + nbytes + 63ull) & ~63ull;
    for (uint64_t addr = beg; addr < end; addr += 64ull) {
        asc_dcci_single(reinterpret_cast<__gm__ void*>(addr));
    }
}

__aicore__ inline void dcci_range(__gm__ const void* ptr, uint64_t nbytes) {
    dcci_no_dsb(ptr, nbytes);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

// Contiguous GM -> L1 / UB DMA helpers with explicit L2 cache mode.
template <asc_load_l2_cache_mode Mode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM>
__aicore__ inline void read_l1(__cbuf__ uint8_t* dst, __gm__ uint8_t* src, unsigned bytes) {
    asc_copy_gm2l1_align(dst, src, 1, bytes, 0, 0, false, Mode, bytes, bytes);
}

__aicore__ inline void read_l1_nocache(__cbuf__ uint8_t* dst, __gm__ uint8_t* src, unsigned bytes) {
    read_l1<asc_load_l2_cache_mode::NOTALLOC_KEEP>(dst, src, bytes);
}

__aicore__ inline void read_l1_hot(__cbuf__ uint8_t* dst, __gm__ uint8_t* src, unsigned bytes) {
    read_l1<asc_load_l2_cache_mode::NORMAL_LAST_VICTIM>(dst, src, bytes);
}

__aicore__ inline void read_ub_nocache(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, unsigned bytes) {
    asc_copy_gm2ub_align(dst, src, 1, bytes, 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
}

__aicore__ inline event_t ev8(unsigned s) {
    switch (s & 7u) {
        case 0u: return EVENT_ID0;
        case 1u: return EVENT_ID1;
        case 2u: return EVENT_ID2;
        case 3u: return EVENT_ID3;
        case 4u: return EVENT_ID4;
        case 5u: return EVENT_ID5;
        case 6u: return EVENT_ID6;
        default: return EVENT_ID7;
    }
}

// Load one packed 170 KiB (10 * 1024B scale + 10 * 16384B code) MX4 tile from GM to L1.
__aicore__ inline void aic_load_mx4_tile_packed(
        __cbuf__ uint8_t* tile_dst, __gm__ uint8_t* b_packed, unsigned tile_idx) {
    constexpr uint64_t TileBytes = 10ull * 1024ull + 10ull * 16384ull;
    asc_copy_gm2l1_align(tile_dst, b_packed + static_cast<uint64_t>(tile_idx) * TileBytes,
                         1, TileBytes, 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, TileBytes, TileBytes);
}

// Exact NaN-aware 8-rank pick over strided UB peers[r * stride_f32 + b * 2 + 0..1].
// Earliest NaN rank wins; otherwise smallest rank achieving the maximum score wins.
__aicore__ inline int64_t winner_rank8_strided_ub(
        __ubuf__ const float* peers, unsigned b, unsigned stride_f32) {
    unsigned best_r = 0u;
    float best_v = peers[0u * stride_f32 + b * 2u];
    if (best_v == best_v) {
        for (unsigned r = 1u; r < 8u; ++r) {
            float v = peers[r * stride_f32 + b * 2u];
            if (v != v) {
                best_r = r;
                break;
            }
            if (v > best_v) {
                best_r = r;
                best_v = v;
            }
        }
    }
    return static_cast<int64_t>(static_cast<int32_t>(peers[best_r * stride_f32 + b * 2u + 1u]));
}

} // namespace dsv41
