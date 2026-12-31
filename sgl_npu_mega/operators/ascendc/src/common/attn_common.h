// SPDX-License-Identifier: Apache-2.0
// Shared Ascend 950DT (dav-3510) Attention 1-RTT BF16-Wire MTE AllReduce & HC Norm-Encode Helpers.
#pragma once

#include "simd_common.h"
#include "mte_sentinel_common.h"

#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608
#endif

namespace ag_reduce {

constexpr unsigned kWorld = 8u;
constexpr unsigned kLanes = 16u;                            // 16 AIV lanes total (8 per wave in Split-N)
constexpr unsigned kSlotWords = 8u;                         // 32B DMA granule per writer
constexpr unsigned kTableWords = kWorld * kSlotWords;       // 64 uint32 = 256B per bank per lane
constexpr unsigned kFlagsWords = 2u * kLanes * kTableWords; // 2048 words (8 KiB)
constexpr unsigned kMaxRows = 9u;
constexpr unsigned kRow = 5120u;
constexpr unsigned kSliceBf16 = kMaxRows * (kRow / kLanes); // 2880 bf16 elements
constexpr unsigned kSliceWords = kSliceBf16;                // 2880 uint32 words == tpot_mte::kSlice
constexpr unsigned kTotalBytes = (kFlagsWords + 2u * kLanes * kSliceWords) * 4u;
static_assert((kSliceBf16 * 2u) % 32u == 0u, "BF16 slice must be 32B aligned");

#if !defined(V41_AG_CPU_SIM) && !defined(V41_AG_HOST_ONLY)

#define AG_FENCE(src, dst) do { \
    asc_sync_notify(src, dst, EVENT_ID3); \
    asc_sync_wait(src, dst, EVENT_ID3); \
} while (0)

__simd_vf__ inline void ag_pack_fp32_to_bf16(
        __ubuf__ bfloat16_t* dst_bf16, __ubuf__ float* src_fp32, unsigned n) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask16 = asc_duplicate_scalar(0xFFFFu, all);
    vector_uint32_t repl16 = asc_duplicate_scalar(0x7FFFu, all);
    const uint16_t vecs = static_cast<uint16_t>(n >> 6);
    for (uint16_t i = 0; i < vecs; ++i) {
        const unsigned off = 64u * i;
        vector_float v = asc_loadalign(src_fp32 + off);
        vector_bfloat16_t bf = asc_float2bfloat16_rn(v, all, ASC_POSITION_EVEN);
        vector_uint32_t u = reinterpret_cast<vector_uint32_t&>(bf);
        vector_uint32_t lo = asc_and(u, mask16, all);
        u = asc_select(repl16, u, asc_eq(reinterpret_cast<vector_int32_t&>(lo),
                                         reinterpret_cast<vector_int32_t&>(mask16), all));
        asc_storealign_pack((__ubuf__ uint32_t*)(dst_bf16 + off), u, all);
    }
}

// Deterministic 0..7 FP32 accumulation (bit-identical to reference BF16-wire reduction).
__simd_vf__ inline void ag_sum8_bf16_to_fp32(
        __ubuf__ float* dst_fp32, __ubuf__ bfloat16_t* peers_bf16,
        unsigned n, unsigned peer_stride_bf16) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    const uint16_t vecs = static_cast<uint16_t>(n >> 6);
    for (uint16_t i = 0; i < vecs; ++i) {
        const unsigned off = 64u * i;
        vector_float acc = asc_bfloat162float(
            asc_loadalign_unpack(peers_bf16 + off), all, ASC_POSITION_EVEN);
        #pragma unroll
        for (uint16_t s = 1; s < 8; ++s) {
            vector_float v = asc_bfloat162float(
                asc_loadalign_unpack(peers_bf16 + static_cast<unsigned>(s) * peer_stride_bf16 + off),
                all, ASC_POSITION_EVEN);
            acc = asc_add(acc, v, all);
        }
        asc_storealign(dst_fp32 + off, acc, all);
    }
}

// 1-Hop RING=4 0xFFFF Data-In-Band Sentinel BF16 Direct PUSH AllReduce (16 AIV lanes).
// Eliminates local GM bounce, 7 remote doorbells, and 7 remote pulls; overlaps local 0xFFFF
// re-arm (PIPE_MTE3) with FP32 sum8 reduction (PIPE_V) and avoids local DSB_DDR on hot path.
__aicore__ inline void ag_mte_pull_1rtt_fastpoll(
        __gm__ float* io, unsigned rows, unsigned rank,
        __gm__ uint32_t** windows, unsigned lane, uint16_t wait_flag) {
    namespace sent = dsv41_sent::sb_attn;
    constexpr unsigned ColsPerLane = kRow / sent::kLanes; // 320 cols
    constexpr unsigned kMaxStrideBf16 = 1920u;            // 6 * 320 = 1,920 BF16 = 3,840 B (15 x 256 B)
    constexpr auto lmode_win = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
    constexpr auto smode_win = asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    const unsigned n = rows * ColsPerLane;
    const unsigned n_bytes = n * 2u;
    const bool contig_slots = (n_bytes == sent::kSliceBytes);
    const unsigned stride_bf16 = (n + 127u) & ~127u;
    const unsigned stride_bytes = stride_bf16 * 2u;
    const uint16_t slice_vecs128 = static_cast<uint16_t>(stride_bf16 >> 7);
    const uint16_t total_vecs128 = static_cast<uint16_t>(slice_vecs128 * 8u);

    unsigned rot7 = lane;
    while (rot7 >= 7u) rot7 -= 7u;

    __gm__ uint32_t* self = windows[rank] + sent::kBaseWords + lane * 8u;

    // Compact 64.5 KiB UB layout (all vector buffers 256B-aligned):
    //   peers_bf16: [0 .. 30,720)      (8 x <= 3,840 B)
    //   ffff_ub:    [30,720 .. 57,600) (7 x 3,840 B = 26,880 B for 2-DMA contiguous bulk re-arm!)
    //   work_fp32:  [57,856 .. 65,536) (<= 1,920 x 4 B)
    //   verdict:    [65,536 .. 65,792) (256 B)
    __ubuf__ uint8_t*    base       = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0u);
    __ubuf__ bfloat16_t* peers_bf16 = (__ubuf__ bfloat16_t*)(base + 0u);
    __ubuf__ uint16_t*   ffff_ub    = (__ubuf__ uint16_t*)(base + dsv41_sent::kWorld * kMaxStrideBf16 * 2u);
    __ubuf__ float*      work_fp32  = (__ubuf__ float*)(base + 57856u);
    __ubuf__ uint32_t*   verdict    = (__ubuf__ uint32_t*)(base + 65536u);

    // Hidden behind AIC WO_B Cube before wait_flag: zero peers_bf16 (only needed when n_bytes != stride_bytes)
    // and pre-fill ffff_ub (7*slice for 2-DMA bulk re-arm at rows==6, else 1*slice) for post-poll re-arm.
    if (!contig_slots) {
        dsv41_sent::zero_u8_256_vf(reinterpret_cast<__ubuf__ uint8_t*>(peers_bf16), total_vecs128);
    }
    dsv41_sent::fill_ffff_u16_vf(ffff_ub, contig_slots ? uint16_t(7u * 15u) : slice_vecs128);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID3);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);

    const uint64_t saved_ctrl = asc_get_ctrl();
    const unsigned old = asc_load_dev(self);
    const unsigned orig_status = asc_load_dev(self + 1u);
    unsigned status = orig_status;
    const unsigned epoch = status ? old : (old + 1u);
    const unsigned slot  = epoch & (dsv41_sent::kRing - 1u);
    const unsigned lane_base   = sent::kPayloadBase + slot * sent::kBankWords + lane * sent::kLaneWords;
    const unsigned my_push_off = lane_base + rank * sent::kSliceWords;

    asc_sync_intra_wait(PIPE_S, wait_flag);

    asc_copy_gm2ub_align(work_fp32, io + lane * ColsPerLane, rows, ColsPerLane * 4u, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, kRow * 4u, ColsPerLane * 4u);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    __ubuf__ bfloat16_t* my_slot = peers_bf16 + rank * stride_bf16;
    ag_pack_fp32_to_bf16(my_slot, work_fp32, n);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);

    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
    if (!status) {
        // 1-Hop Staggered Direct PUSH into all 7 remote peers' RING=4 sentinel slots!
        unsigned idx7 = rot7;
        for (unsigned k = 0u, k_lim = 7u - (rank >> 3); k < k_lim; ++k) {
            const unsigned dst = (rank + 1u + idx7) & 7u;
            idx7 = (idx7 == 6u) ? 0u : (idx7 + 1u);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[dst] + my_push_off),
                                 my_slot, 1u, n_bytes, smode_win, n_bytes, n_bytes);
        }

        // 2-DMA local poll (100% contiguous burst_count=1 at rows==6, strided for rows<6) + FP32 0xFFFF check!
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
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(io + lane * ColsPerLane), status);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        asc_sync_pipe(PIPE_ALL);
        asc_set_ctrl(saved_ctrl);
    } else {
        // Advance self epoch (no DSB_DDR) + 2-DMA bulk (or 7-DMA) 0xFFFF re-arm overlapped with sum8!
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
        ag_sum8_bf16_to_fp32(work_fp32, peers_bf16, n, stride_bf16);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID3);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID3);
        asc_set_ctrl(saved_ctrl);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_copy_ub2gm_align(io + lane * ColsPerLane, work_fp32, rows, ColsPerLane * 4u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, kRow * 4u, ColsPerLane * 4u);
    }
}

#undef AG_FENCE
#endif // !V41_AG_CPU_SIM && !V41_AG_HOST_ONLY

} // namespace ag_reduce

namespace dsv41 {

// Stage-0 mHC RMSNorm + MXFP8 encode over 128 cols x T tokens (shared by attn_normal & draft_attn).
template <bool EmitY>
__simd_vf__ inline void hc_y_norm_and_encode_mx8_vf(
        __ubuf__ uint8_t* codes, __ubuf__ uint32_t* sa_64_u32, __ubuf__ bfloat16_t* y_bf16,
        __ubuf__ float* raw_ub, __ubuf__ float* ssq16_all, __ubuf__ float* norm_ub,
        unsigned T, float rms_eps) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool bytes = asc_create_mask_b8(PAT_VL64);
    vector_bool m16 = asc_create_mask_b32(PAT_VL16);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_uint32_t lane_u = reinterpret_cast<vector_uint32_t&>(lane);
    vector_uint32_t repeat2 = asc_shiftright_scalar(lane_u, 1, all);
    vector_uint32_t repeat32 = asc_shiftright_scalar(lane_u, 5, all);
    vector_float one = asc_duplicate_scalar(1.0f, all);
    vector_float inv_d = asc_duplicate_scalar(1.0f / 5120.0f, all);
    vector_float eps_v = asc_duplicate_scalar(rms_eps, all);
    vector_uint32_t sa_vec = asc_duplicate_scalar(0x7f7f7f7fu, all);

    vector_float acc = asc_loadalign(ssq16_all);
    for (unsigned k = 1u; k < 10u; ++k) {
        acc = asc_add(acc, asc_loadalign(ssq16_all + k * 64u), all);
    }
    vector_uint32_t sh32 = asc_and(asc_add_scalar(lane_u, 32u, all), asc_duplicate_scalar(63u, all), all);
    acc = asc_add(acc, asc_gather(acc, sh32), all);
    vector_uint32_t sh16 = asc_and(asc_add_scalar(lane_u, 16u, all), asc_duplicate_scalar(63u, all), all);
    acc = asc_add(acc, asc_gather(acc, sh16), all);

    vector_float w0 = asc_loadalign(norm_ub);
    vector_float w1 = asc_loadalign(norm_ub + 64u);
    for (unsigned t = 0u; t < T; ++t) {
        vector_float ss = asc_gather(acc, asc_duplicate_scalar(8u + t, all));
        vector_float inv = asc_div(one, asc_sqrt(asc_add(asc_mul(ss, inv_d, all), eps_v, all), all), all);
        vector_float r0 = asc_loadalign(raw_ub + t * 128u);
        vector_float r1 = asc_loadalign(raw_ub + t * 128u + 64u);
        vector_bfloat16_t b0 = asc_float2bfloat16_rn(asc_mul(asc_mul(r0, inv, all), w0, all), all, ASC_POSITION_EVEN);
        vector_bfloat16_t b1 = asc_float2bfloat16_rn(asc_mul(asc_mul(r1, inv, all), w1, all), all, ASC_POSITION_EVEN);
        if constexpr (EmitY) {
            asc_storealign_pack((__ubuf__ uint32_t*)(y_bf16 + t * 128u), reinterpret_cast<vector_uint32_t&>(b0), all);
            asc_storealign_pack((__ubuf__ uint32_t*)(y_bf16 + t * 128u + 64u), reinterpret_cast<vector_uint32_t&>(b1), all);
        }
        vector_float y0 = asc_bfloat162float(b0, all, ASC_POSITION_EVEN);
        vector_float y1 = asc_bfloat162float(b1, all, ASC_POSITION_EVEN);
        vector_uint32_t p0 = encode_vec64_get_pair16(codes + t * 128u, y0, repeat2, repeat32, all, bytes);
        vector_uint32_t p1 = encode_vec64_get_pair16(codes + t * 128u + 64u, y1, repeat2, repeat32, all, bytes);
        sa_vec = set_u16_slot(sa_vec, p0, 0u + t, lane, all);
        sa_vec = set_u16_slot(sa_vec, p1, 16u + t, lane, all);
    }
    asc_storealign(sa_64_u32, sa_vec, m16);
}

// 32-AIC Split-K Cube Dual-BF16 FN [48, 20480] in L1 [0..81920) with caller-supplied
// overlapped MTE2 prefetch callback (shared by attn_normal & draft_attn).
template <bool WPreloaded, typename PrefetchFn>
__aicore__ __attribute__((always_inline)) inline void hc_cube_fn_splitk_64(
        __gm__ bfloat16_t* x_bf16, __gm__ bfloat16_t* fn_dual, __gm__ float* part_cube,
        unsigned T, unsigned bid, PrefetchFn&& prefetch_fn) {
    constexpr unsigned M = 16u, N = 48u, K = 20480u, KSlice = 640u, BK = 128u, Steps = 5u;
    const unsigned k_off = bid * KSlice;
    __cbuf__ bfloat16_t* x_l1 = reinterpret_cast<__cbuf__ bfloat16_t*>(asc_get_phy_buf_addr(0));
    __cbuf__ bfloat16_t* w_l1 = x_l1 + M * KSlice;
    __ca__ bfloat16_t* lhs0 = reinterpret_cast<__ca__ bfloat16_t*>(asc_get_phy_buf_addr(0));
    __ca__ bfloat16_t* lhs1 = lhs0 + M * BK;
    __cb__ bfloat16_t* rhs0 = reinterpret_cast<__cb__ bfloat16_t*>(asc_get_phy_buf_addr(0));
    __cb__ bfloat16_t* rhs1 = rhs0 + N * BK;
    __cc__ float* acc = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0));

    asc_set_gm2l1_nz_para(1, 1, M, 0);
    asc_copy_gm2l1_nd2nz(x_l1, x_bf16 + k_off, K * sizeof(bfloat16_t),
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, T, KSlice, 0, false);
    asc_fill_value_config pad{};
    pad.repeat = KSlice / 16u;
    pad.blk_num = M - T;
    pad.dst_gap = T;
    asc_fill_l1(x_l1 + T * 16u, 0u, pad);
    if constexpr (!WPreloaded) {
        asc_set_gm2l1_nz_para(1, 1, N, 0);
        asc_copy_gm2l1_nd2nz(w_l1, fn_dual + k_off, K * sizeof(bfloat16_t),
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, N, KSlice, 0, false);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    prefetch_fn();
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
    asc_copy_l0c2gm(part_cube + bid * 8u * 64u, acc, N, T, 64u, M,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
}

// MergeMode=0 4-stream weighted sum + SS accumulation over 128 cols x T tokens
// (shared by attn_normal & draft_attn; TreeSum preserves exact FP32 add association).
template <bool TreeSum>
__simd_vf__ inline void hc_merge0_all_128_vf(
        __ubuf__ float* raw_ub, __ubuf__ float* ssq16_out,
        __ubuf__ bfloat16_t* h_bf16_all, __ubuf__ float* pre_ub, unsigned T) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m16 = asc_lt(lane, asc_duplicate_scalar(int32_t(16), all), all);
    vector_float zero = asc_duplicate_scalar(0.0f, all);
    vector_float pre_all = asc_loadalign(pre_ub);
    vector_float ssq16 = zero;

    for (unsigned t = 0u; t < T; ++t) {
        __ubuf__ bfloat16_t* h_bf16 = h_bf16_all + t * 4u * 128u;
        vector_float a0_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * 128u), all, ASC_POSITION_EVEN);
        vector_float a0_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 0u * 128u + 64u), all, ASC_POSITION_EVEN);
        vector_float a1_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * 128u), all, ASC_POSITION_EVEN);
        vector_float a1_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 1u * 128u + 64u), all, ASC_POSITION_EVEN);
        vector_float a2_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * 128u), all, ASC_POSITION_EVEN);
        vector_float a2_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 2u * 128u + 64u), all, ASC_POSITION_EVEN);
        vector_float a3_0 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * 128u), all, ASC_POSITION_EVEN);
        vector_float a3_1 = asc_bfloat162float(asc_loadalign_unpack(h_bf16 + 3u * 128u + 64u), all, ASC_POSITION_EVEN);

        vector_float p0 = asc_gather(pre_all, asc_duplicate_scalar(t * 4u + 0u, all));
        vector_float p1 = asc_gather(pre_all, asc_duplicate_scalar(t * 4u + 1u, all));
        vector_float p2 = asc_gather(pre_all, asc_duplicate_scalar(t * 4u + 2u, all));
        vector_float p3 = asc_gather(pre_all, asc_duplicate_scalar(t * 4u + 3u, all));

        vector_float r0, r1;
        if constexpr (TreeSum) {
            r0 = bf16_rne(asc_add(asc_add(asc_mul(a0_0, p0, all), asc_mul(a1_0, p1, all), all),
                                  asc_add(asc_mul(a2_0, p2, all), asc_mul(a3_0, p3, all), all), all), all);
            r1 = bf16_rne(asc_add(asc_add(asc_mul(a0_1, p0, all), asc_mul(a1_1, p1, all), all),
                                  asc_add(asc_mul(a2_1, p2, all), asc_mul(a3_1, p3, all), all), all), all);
        } else {
            r0 = asc_mul(a0_0, p0, all);
            r0 = asc_add(r0, asc_mul(a1_0, p1, all), all);
            r0 = asc_add(r0, asc_mul(a2_0, p2, all), all);
            r0 = asc_add(r0, asc_mul(a3_0, p3, all), all);
            r0 = bf16_rne(r0, all);

            r1 = asc_mul(a0_1, p0, all);
            r1 = asc_add(r1, asc_mul(a1_1, p1, all), all);
            r1 = asc_add(r1, asc_mul(a2_1, p2, all), all);
            r1 = asc_add(r1, asc_mul(a3_1, p3, all), all);
            r1 = bf16_rne(r1, all);
        }
        asc_storealign(raw_ub + t * 128u, r0, all);
        asc_storealign(raw_ub + t * 128u + 64u, r1, all);

        vector_float sa = asc_add(asc_mul(a0_0, a0_0, all), asc_mul(a0_1, a0_1, all), all);
        sa = asc_add(sa, asc_add(asc_mul(a1_0, a1_0, all), asc_mul(a1_1, a1_1, all), all), all);
        sa = asc_add(sa, asc_add(asc_mul(a2_0, a2_0, all), asc_mul(a2_1, a2_1, all), all), all);
        sa = asc_add(sa, asc_add(asc_mul(a3_0, a3_0, all), asc_mul(a3_1, a3_1, all), all), all);
        vector_float sr = asc_add(asc_mul(r0, r0, all), asc_mul(r1, r1, all), all);

        ssq16 = asc_select(asc_duplicate(asc_reduce_sum(sa, all), all), ssq16,
                           asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(t), all), all));
        ssq16 = asc_select(asc_duplicate(asc_reduce_sum(sr, all), all), ssq16,
                           asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(8u + t), all), all));
    }
    asc_storealign(ssq16_out, ssq16, m16);
}

} // namespace dsv41
