#pragma once
#include "../op_host/vocab_top1_head_tiling.h"

// Native Ascend 950DT (dav-3510) Cube+Vector kernels for outer vocabulary & Engram WKV ops:
// 1. ag_vocab_head_top1: X [B, D] FP32 x W [N, D] BF16 -> local [B, 2] FP32 [best_score, offset+token]
// - 32 AICs Cube GEMM (dual-BF16 residual for B<=8 -> ~15-bit mantissa precision at 0 extra FLOPs!)
// - Double-buffered G=5 160KB nd2nz bursts (2.5KB/row) + NOTALLOC_KEEP (zero L2 thrashing)
// - Paired AIV streaming online argmax overlapped 100% with Cube GEMM -> final 32-way reduce.
// 2. ag_vocab_pair_input: Fused PRE [B,4] + H [B,4,D] broadcast + 2x block-scaled WKV Cube GEMM
// - 16 AICs/bank (32 AICs total) with exact power-of-2 E8M0 pre-scaling of X into BF16 (0 mantissa loss!)
// - Per-block asynchronous ping-pong AIV(scale X + RNE store) || AIC(Cube GEMM) pipeline, zero loop barriers.
#include "c_api/asc_simd.h"
#include "simd_common.h"
#include "sync_common.h"

namespace ag_vocab {

// BladeRT-safe FFTS+ flags strictly outside reserved {11, 12, 13, 14} / {27..30}
// and disjoint from Stage-1 streaming ring {1, 2, 5, 6} / {17, 18, 21, 22}.
constexpr uint64_t kSyncRdzAivToAicSub0 = 7ull;
constexpr uint64_t kSyncRdzAivToAicSub1 = 23ull;
constexpr uint64_t kSyncRdzAicToAivSub0 = 4ull;
constexpr uint64_t kSyncRdzAicToAivSub1 = 20ull;
constexpr int64_t kSyncRdzInterAic = 8;
constexpr int64_t kSyncInterAivBarrier = 9;

__aicore__ inline void rendezvous() {
    asc_sync_pipe(PIPE_ALL);
#ifdef __DAV_C310_CUBE__
    asc_sync_intra_wait(PIPE_S, kSyncRdzAivToAicSub0);
    asc_sync_intra_wait(PIPE_S, kSyncRdzAivToAicSub1);
    asc_sync_inter_arrive(PIPE_FIX, kSyncRdzInterAic);
    asc_sync_inter_wait(PIPE_S, kSyncRdzInterAic);
    asc_sync_intra_arrive(PIPE_S, kSyncRdzAicToAivSub0);
    asc_sync_intra_arrive(PIPE_S, kSyncRdzAicToAivSub1);
#endif
#ifdef __DAV_C310_VEC__
    asc_sync_intra_arrive(PIPE_MTE3, kSyncRdzAivToAicSub0);
    asc_sync_intra_wait(PIPE_S, kSyncRdzAicToAivSub0);
#endif
    asc_sync_pipe(PIPE_ALL);
}

// ===========================================================================
// KERNEL 1: ag_vocab_head_top1
// Workspace layout (2 MiB total):
// WS_X_PAD = 0 KB (256 KB: [16, D] BF16, D <= 8192)
// WS_SCORES = 256 KB (256 KB: 32 blocks * 2 ping * 16 * 64 * 4 B)
// WS_PART_VAL = 512 KB ( 16 KB: 9 * 32 * 4 B, 128B-padded per (b, blk) -> 9*32*32B = 9 KB)
// WS_PART_IDX = 528 KB ( 16 KB: 9 * 32 * 4 B)
// ===========================================================================

using MXScale = fp8_e8m0_t;


// Exact FP32 x BF16 dot product over 5120 elements in UB (80 x 64-lane SIMD FMA -> ~0.15 us!)
__simd_vf__ inline void vf_dot_f32_bf16_5120(__ubuf__ float* x_f32,
                                             __ubuf__ bfloat16_t* w_bf16,
                                             __ubuf__ float* out_scalar) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_float acc = asc_duplicate_scalar(0.0f);
    for (uint16_t i = 0; i < 80; ++i) {
        vector_float xv = asc_loadalign(x_f32 + 64 * i);
        vector_float wv = asc_bfloat162float(asc_loadalign_unpack(w_bf16 + 64 * i), all, ASC_POSITION_EVEN);
        acc = asc_add(acc, asc_mul(xv, wv, all), all);
    }
    vector_float total = asc_reduce_sum(acc, all);
    asc_storealign(out_scalar, total, asc_create_mask_b32(PAT_VL8));
}


// ===========================================================================
// KERNEL 1E & 1F : Native Hardware MXFP4 (fp4x2_e2m1_t) 32-AIC Engine!
// - 43.96 MB total for N=16160 (HALF of MXFP8, 1/4 of BF16!) -> ~17-20 us HBM!
// - ag_kernel_head_top1_mx4: Coarse-MXFP4 (TN=64, TK=512, 10 steps) -> 60-AIV Top-10 Exact-BF16 Re-Score!
// - ag_kernel_logits_f32_mx4: Direct L0C -> out [B, N] FP32 (ZERO AIV in Stage 1!)
// ===========================================================================
using MX4Code = fp4x2_e2m1_t;

using dsv41::aic_load_mx4_tile_packed;

// ===========================================================================
// KERNEL 1G: Wave-14D #4 Fused Multi-Batch MXFP4 Top-1 Head (1 <= B <= 64, 0 extra weight HBM!)
// - Stage 0: Optional L39 mHC combine + RMSNorm -> x_norm_bf16 + OCP MXFP4 (40 AIVs)
//            OR standalone x_f32 -> OCP MXFP4 (64 AIVs) || 32 AICs preload MX4 tile 0!
// - Stage 1: 32 AICs 44 MB MX4 stream (all m_tiles<=4 L1-resident: 170+340=510 KiB <= 512 KiB,
//            hoisted L1->L0B outside mt loop!) || 64 AIVs SIMD Top-2/block streaming (ZERO 3.1 MB HBM!)
// - Stage 2: 64 AIVs SIMD Top-8 extraction + double-buffered exact BF16 dot rescore in FP32
// - Stage 3: Local pairs/ids store OR inline Lane-0 MTE AllGather + NaN-exact Pick (100% comm.asc compatible!)
// Workspace layout (fits inside existing 1,152 KiB TOP1_WS_BYTES; peak 1,130 KiB, all 512B-aligned):
//   [      0 ..  163,840) : a_mx4       (4 * 40,960 B = 160 KiB)
//   [163,840 ..  174,080) : sa_mx4      (4 *  2,560 B =  10 KiB)
//   [174,080 ..  829,440) : x_norm_bf16 (64 * 5,120 * 2 B = 640 KiB)
//   [829,440 ..  894,976) : cand_blk    (64 * 32 * 32 B = 64 KiB; Stage 1->2)
//   [894,976 ..1,157,120) : shared      (Stage 0: tmp_ssq 80 KiB | Stage 1: scores_gm 256 KiB | Stage 2->3: stage_pairs 2 KiB)
// ===========================================================================
#ifndef V41_VOCAB_MTE_POLL_LIMIT
#define V41_VOCAB_MTE_POLL_LIMIT 8388608u
#endif


__aicore__ inline void vocab_dcci_range(__gm__ void* ptr, uint64_t nbytes) {
    dsv41::dcci_range(ptr, nbytes);
}

using dsv41::vf_mx4_encode_128_nz_tile;
using dsv41::vf_mx4_mb_head_stage1_tile;
using dsv41::vf_mx4_mb_head_stage2_tile;

// Pure-SIMD Top-2 extractor per row over a [b_cnt <= 8, 64] FP32 score tile (zero 64-col scalar scan!).
// Maps NaN -> +inf so any NaN coarse score is guaranteed to enter Stage-2 exact BF16 rescore.
__simd_vf__ inline void vf_tile_top2_64(
        __ubuf__ float* sc_ub,
        __ubuf__ float* out_v0, __ubuf__ float* out_v1,
        __ubuf__ int32_t* out_i0, __ubuf__ int32_t* out_i1,
        unsigned b_cnt, int32_t n0, int32_t valid_rows) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_bool m_valid = asc_lt(lane, asc_duplicate_scalar(valid_rows, all), all);
    vector_float neg_inf = asc_duplicate_scalar(-__builtin_inff(), all);
    vector_float pos_inf = asc_duplicate_scalar(__builtin_inff(), all);
    vector_int32_t big_i = asc_duplicate_scalar(int32_t(0x7fffffff), all);
    vector_int32_t valid_col_ids = asc_select(asc_add_scalar(lane, n0, all), big_i, m_valid);

    vector_float rv0 = neg_inf;
    vector_float rv1 = neg_inf;
    vector_int32_t ri0 = big_i;
    vector_int32_t ri1 = big_i;

    for (unsigned lb = 0u; lb < b_cnt; ++lb) {
        vector_float raw = asc_loadalign(sc_ub + lb * 64u);
        vector_float clean = asc_select(raw, pos_inf, asc_eq(raw, raw, all));
        vector_float v = asc_select(clean, neg_inf, m_valid);

        vector_float mx0 = asc_duplicate(asc_reduce_max(v, all), all);
        vector_int32_t wi0 = asc_duplicate(
            asc_reduce_min(asc_select(valid_col_ids, big_i, asc_eq(v, mx0, all)), all), all);

        vector_bool is_w0 = asc_eq(valid_col_ids, wi0, all);
        vector_float v2 = asc_select(neg_inf, v, is_w0);
        vector_int32_t ids2 = asc_select(big_i, valid_col_ids, is_w0);
        vector_float mx1 = asc_duplicate(asc_reduce_max(v2, all), all);
        vector_int32_t wi1 = asc_duplicate(
            asc_reduce_min(asc_select(ids2, big_i, asc_eq(v2, mx1, all)), all), all);

        vector_bool is_lb = asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(lb), all), all);
        rv0 = asc_select(mx0, rv0, is_lb);
        rv1 = asc_select(mx1, rv1, is_lb);
        ri0 = asc_select(wi0, ri0, is_lb);
        ri1 = asc_select(wi1, ri1, is_lb);
    }
    asc_storealign(out_v0, rv0, all);
    asc_storealign(out_v1, rv1, all);
    asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(out_i0), reinterpret_cast<vector_uint32_t&>(ri0), all);
    asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(out_i1), reinterpret_cast<vector_uint32_t&>(ri1), all);
}

// Pure-SIMD Top-8 extractor over 64 block candidates packed in cand_raw_f[32 blocks * 8 words] = [v0, v1, i0, i1, ...].
__simd_vf__ inline void vf_pick_top8_from_64(
        __ubuf__ int32_t* top8_i, __ubuf__ float* cand_raw_f, int32_t N) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_uint32_t lane_u = reinterpret_cast<vector_uint32_t&>(lane);
    vector_uint32_t g_v0 = asc_shiftleft_scalar(asc_and(lane_u, asc_duplicate_scalar(7u, all), all), 3, all);
    vector_uint32_t g_v1 = asc_add_scalar(g_v0, 1u, all);
    vector_uint32_t g_i0 = asc_add_scalar(g_v0, 2u, all);
    vector_uint32_t g_i1 = asc_add_scalar(g_v0, 3u, all);
    vector_uint32_t blk8_u = asc_shiftright_scalar(lane_u, 3, all);
    vector_int32_t blk8 = reinterpret_cast<vector_int32_t&>(blk8_u);
    vector_float neg_inf = asc_duplicate_scalar(-__builtin_inff(), all);
    vector_int32_t big_i = asc_duplicate_scalar(int32_t(0x7fffffff), all);
    vector_int32_t v_n = asc_duplicate_scalar(N, all);

    vector_float vals = neg_inf;
    vector_uint32_t idxs_u = reinterpret_cast<vector_uint32_t&>(big_i);
    #pragma unroll
    for (unsigned k = 0u; k < 4u; ++k) {
        vector_float cf = asc_loadalign(cand_raw_f + k * 64u);
        vector_uint32_t cu = reinterpret_cast<vector_uint32_t&>(cf);
        vector_bool m_lo = asc_eq(blk8, asc_duplicate_scalar(static_cast<int32_t>(k), all), all);
        vector_bool m_hi = asc_eq(blk8, asc_duplicate_scalar(static_cast<int32_t>(4u + k), all), all);
        vals   = asc_select(asc_gather(cf, g_v0), vals, m_lo);
        vals   = asc_select(asc_gather(cf, g_v1), vals, m_hi);
        idxs_u = asc_select(asc_gather(cu, g_i0), idxs_u, m_lo);
        idxs_u = asc_select(asc_gather(cu, g_i1), idxs_u, m_hi);
    }
    vector_int32_t idxs = reinterpret_cast<vector_int32_t&>(idxs_u);
    vector_bool valid = asc_lt(idxs, v_n, all);
    vals = asc_select(vals, neg_inf, valid);
    idxs = asc_select(idxs, big_i, valid);

    vector_int32_t out_top8 = big_i;
    #pragma unroll
    for (unsigned r = 0u; r < 8u; ++r) {
        vector_float mx = asc_duplicate(asc_reduce_max(vals, all), all);
        vector_int32_t win_i = asc_duplicate(
            asc_reduce_min(asc_select(idxs, big_i, asc_eq(vals, mx, all)), all), all);
        out_top8 = asc_select(win_i, out_top8,
                              asc_eq(lane, asc_duplicate_scalar(static_cast<int32_t>(r), all), all));
        vector_bool hit = asc_eq(idxs, win_i, all);
        vals = asc_select(neg_inf, vals, hit);
        idxs = asc_select(big_i, idxs, hit);
    }
    asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(top8_i), reinterpret_cast<vector_uint32_t&>(out_top8), all);
}

using dsv41::vf_dot_bf16_bf16_5120;

__aicore__ inline int64_t vocab_winner_rank8_strided_ub(
        __ubuf__ float* peers, unsigned b, unsigned stride_f32) {
    return dsv41::winner_rank8_strided_ub(peers, b, stride_f32);
}

// 1-AIV (pid == 0) Lane-0 MTE [B, 2] FP32 AllGather + NaN-exact Pick for 1 <= B <= 64.
// Uses the EXACT same window offsets, lane-0 epoch/bank (+1), sticky status word, and HCCS pull
// protocol as comm.asc:ag_comm_allgather_pick & epilogue.asc:mte_lane0_allgather_pairs_pick!
__aicore__ inline void vocab_mte_lane0_allgather_pick_mb(
        __ubuf__ float* local_pairs_ub,
        __gm__ int64_t* out_ids_i64,
        unsigned B, bool out_padded32, unsigned rank, __gm__ uint32_t** windows,
        __ubuf__ uint8_t* scratch_ub) {
    const unsigned count_f32 = B * 2u;
    const unsigned bytes_up32 = ((count_f32 * 4u) + 31u) & ~31u; // 32..512 B (<< 11,520 B kSliceBytes!)
    const unsigned stride_f32 = bytes_up32 >> 2;                 // 8..128 floats

    __ubuf__ float*    peers  = reinterpret_cast<__ubuf__ float*>(scratch_ub);                 // 4,096 B
    __ubuf__ uint32_t* seen   = reinterpret_cast<__ubuf__ uint32_t*>(peers + MX4_MTE_WORLD * 128u); // 256 B
    __ubuf__ uint32_t* stamp  = seen + MX4_MTE_TABLE_WORDS;                                    // 32 B
    __ubuf__ int64_t*  tok_ub = reinterpret_cast<__ubuf__ int64_t*>(stamp + MX4_MTE_SLOT_WORDS + 56u); // 512 B (256B-aligned)

    __ubuf__ float* my_slot = peers + rank * stride_f32;
    for (unsigned k = 0u; k < count_f32; ++k) my_slot[k] = local_pairs_ub[k];
    for (unsigned k = count_f32; k < stride_f32; ++k) my_slot[k] = 0.0f;

    asc_sync_pipe(PIPE_MTE3);
    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));

    __gm__ uint32_t* self = windows[rank] + rank * MX4_MTE_SLOT_WORDS; // lane 0 -> base = 0
    asc_copy_gm2ub_align(seen, self, 32u);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);

    const unsigned old = seen[0];
    unsigned status = seen[1];
    const unsigned epoch = status ? old : (old + 1u);
    const unsigned bank = epoch & 1u;
    const unsigned inbox = bank * MX4_MTE_TABLE_WORDS;
    const unsigned offset = MX4_MTE_FLAGS_WORDS + (bank * MX4_MTE_LANES) * MX4_MTE_SLICE_WORDS;

    stamp[0] = epoch;
    stamp[1] = status;
    for (unsigned j = 2u; j < MX4_MTE_SLOT_WORDS; ++j) stamp[j] = 0u;

    if (!status) {
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID3);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ float*>(windows[rank] + offset), my_slot, bytes_up32);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID3);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID3);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID3);
        for (unsigned k = 0u; k < MX4_MTE_WORLD - 1u; ++k) {
            const unsigned d = (rank + 1u + k) & 7u;
            asc_copy_ub2gm_align(windows[d] + inbox + rank * MX4_MTE_SLOT_WORDS, stamp, 32u);
        }
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        unsigned pulled_mask = (1u << rank);
        for (unsigned tries = 0u; tries < V41_VOCAB_MTE_POLL_LIMIT; ++tries) {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(seen),
                                 reinterpret_cast<__gm__ uint8_t*>(windows[rank] + inbox),
                                 1, MX4_MTE_TABLE_WORDS * 4u, 0, 0, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                 MX4_MTE_TABLE_WORDS * 4u, MX4_MTE_TABLE_WORDS * 4u);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);
            unsigned pending = (~pulled_mask) & 0xFFu;
            unsigned newly_ready = 0u;
            while (pending) {
                const unsigned s = static_cast<unsigned>(__builtin_ctz(pending));
                pending &= pending - 1u;
                if (seen[s * MX4_MTE_SLOT_WORDS] == epoch) newly_ready |= (1u << s);
            }
            if (newly_ready) {
                pulled_mask |= newly_ready;
                while (newly_ready) {
                    const unsigned s = static_cast<unsigned>(__builtin_ctz(newly_ready));
                    newly_ready &= newly_ready - 1u;
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(peers + s * stride_f32),
                                         reinterpret_cast<__gm__ uint8_t*>(windows[s] + offset),
                                         1, bytes_up32, 0, 0, false,
                                         asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes_up32, bytes_up32);
                }
            }
            if (pulled_mask == 0xFFu) break;
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID3);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID3);
        }
        if (pulled_mask != 0xFFu) {
            status = 0x7fc00100U | (~pulled_mask & 0xFFu);
        } else {
            asc_copy_ub2gm_align(self, stamp, 32u);
        }
    }

    if (status) {
        stamp[1] = status;
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID3);
        asc_copy_ub2gm_align(self, stamp, 32u);
        for (unsigned b = 0u; b < B; ++b) {
            tok_ub[b] = static_cast<int64_t>(static_cast<int32_t>(local_pairs_ub[b * 2u + 1u]));
        }
    } else {
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);
        for (unsigned b = 0u; b < B; ++b) {
            tok_ub[b] = vocab_winner_rank8_strided_ub(peers, b, stride_f32);
        }
    }

    const uint64_t ids_addr = reinterpret_cast<uint64_t>(out_ids_i64);
    if ((ids_addr & 31ull) == 0ull && (((B & 3u) == 0u) || out_padded32)) {
        const unsigned tok_bytes_up32 = ((B * 8u) + 31u) & ~31u;
        for (unsigned b = B; b < (tok_bytes_up32 >> 3); ++b) tok_ub[b] = 0;
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID3);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint32_t*>(out_ids_i64),
                             reinterpret_cast<__ubuf__ uint32_t*>(tok_ub),
                             tok_bytes_up32);
    } else {
        for (unsigned b = 0u; b < B; ++b) {
            out_ids_i64[b] = tok_ub[b];
        }
        vocab_dcci_range(out_ids_i64, static_cast<uint64_t>(B) * sizeof(int64_t));
    }
    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(saved_ctrl);
}

// 32-AIC Multi-Batch MXFP4 Streamer (1 <= B <= 64, m_tiles <= 4, hoisted L1->L0B outside mt loop!).
// L1 layout (522,240 B = 510 KiB <= 512 KiB, every base 512B/2048B-aligned):
//   x_all  [     0 .. 163,840) : <= 4 * 40,960 B
//   xs_all [163,840.. 174,080) : <= 4 *  2,560 B
//   tile0  [174,080.. 348,160) : 174,080 B (preloaded during Stage 0!)
//   tile1  [348,160.. 522,240) : 174,080 B
__aicore__ inline void aic_mx4_stream_d5120_mb(
        __gm__ uint8_t* a_mx4, __gm__ uint8_t* sa_mx4,
        __gm__ uint8_t* b_packed,
        __gm__ float* scores_gm,
        unsigned blk, unsigned B, unsigned m_tiles,
        unsigned t_beg, unsigned my_tiles) {
    if (my_tiles == 0u) return;
    constexpr unsigned TM = 16u, TK = 512u, TN = 64u, Steps = 10u;
    constexpr unsigned AX = (TM * TK) / 2u;          // 4,096 B
    constexpr unsigned SA_SZ = (TM * TK) / 32u;      // 256 B
    constexpr unsigned A_TILE_BYTES = Steps * AX;    // 40,960 B
    constexpr unsigned SA_TILE_BYTES = Steps * SA_SZ;// 2,560 B
    constexpr unsigned BW = (TN * TK) / 2u;          // 16,384 B
    constexpr unsigned SB_SZ = (TN * TK) / 32u;      // 1,024 B
    constexpr unsigned WS_BYTES = Steps * SB_SZ;     // 10,240 B

    __cbuf__ uint8_t* x_all  = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
    __cbuf__ uint8_t* xs_all = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(163840);
    __cbuf__ uint8_t* tile0  = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(174080); // preloaded!
    __cbuf__ uint8_t* tile1  = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(348160);

    __ca__ MX4Code* lhs0 = (__ca__ MX4Code*)asc_get_phy_buf_addr(0);
    __ca__ MX4Code* lhs1 = (__ca__ MX4Code*)asc_get_phy_buf_addr(AX);
    __cb__ MX4Code* rhs0 = (__cb__ MX4Code*)asc_get_phy_buf_addr(0);
    __cb__ MX4Code* rhs1 = (__cb__ MX4Code*)asc_get_phy_buf_addr(BW);

    asc_copy_gm2l1_align(x_all, a_mx4, 1, m_tiles * A_TILE_BYTES, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                         m_tiles * A_TILE_BYTES, m_tiles * A_TILE_BYTES);
    asc_copy_gm2l1_align(xs_all, sa_mx4, 1, m_tiles * SA_TILE_BYTES, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                         m_tiles * SA_TILE_BYTES, m_tiles * SA_TILE_BYTES);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    if (my_tiles > 1u) {
        aic_load_mx4_tile_packed(tile1, b_packed, t_beg + 1u);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    }

    const unsigned total_ksteps = my_tiles * Steps;
    const unsigned total_msteps = total_ksteps * m_tiles;
    unsigned kstep = 0u;
    unsigned mstep = 0u;

    for (unsigned local_idx = 0u; local_idx < my_tiles; ++local_idx) {
        const unsigned t = t_beg + local_idx;
        const event_t cur_ev = (local_idx & 1u) ? EVENT_ID3 : EVENT_ID2;
        __cbuf__ uint8_t* cur_tile = (local_idx & 1u) ? tile1 : tile0;
        __cbuf__ uint8_t* cur_ws = cur_tile;
        __cbuf__ uint8_t* cur_wb = cur_tile + WS_BYTES;
        const unsigned cbank = local_idx & 1u;
        const event_t ev_fix = cbank ? EVENT_ID6 : EVENT_ID5;

        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, cur_ev);
        if (local_idx >= 2u) asc_sync_wait(PIPE_FIX, PIPE_M, ev_fix);

        for (unsigned i = 0u; i < Steps; ++i, ++kstep) {
            const unsigned r_slot = kstep & 1u;
            const event_t ev_r = r_slot ? EVENT_ID3 : EVENT_ID2;
            __cb__ MX4Code* r = r_slot ? rhs1 : rhs0;
            if (kstep >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_r);
            asc_copy_l12l0b_mx((uint64_t)r / 16, (__cbuf__ MXScale*)(cur_ws + i * SB_SZ),
                               0, 0, TN / 16, TK / 64, TK / 64, TK / 64);
            asc_copy_l12l0b(r, (__cbuf__ MX4Code*)(cur_wb + i * BW),
                            0, 0, TN / 16, TK / 64, TN / 16, TN / 16);
            if (i == Steps - 1u && local_idx + 2u < my_tiles) {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, cur_ev);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, cur_ev);
                aic_load_mx4_tile_packed(cur_tile, b_packed, t + 2u);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, cur_ev);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, ev_r);
            asc_sync_wait(PIPE_MTE1, PIPE_M, ev_r);

            for (unsigned mt = 0u; mt < m_tiles; ++mt, ++mstep) {
                const unsigned l_slot = mstep & 1u;
                const event_t ev_l = l_slot ? EVENT_ID1 : EVENT_ID0;
                __ca__ MX4Code* l = l_slot ? lhs1 : lhs0;
                __cc__ float* acc = (__cc__ float*)asc_get_phy_buf_addr((cbank * 4u + mt) * 4096u);
                if (mstep >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_l);
                asc_copy_l12l0a(l, (__cbuf__ MX4Code*)(x_all + mt * A_TILE_BYTES + i * AX),
                                0, 0, 1, TK / 64, 1, 1);
                asc_copy_l12l0a_mx((uint64_t)l / 16, (__cbuf__ MXScale*)(xs_all + mt * SA_TILE_BYTES + i * SA_SZ),
                                   0, 0, 1, TK / 64, TK / 64, TK / 64);
                asc_sync_notify(PIPE_MTE1, PIPE_M, ev_l);
                asc_sync_wait(PIPE_MTE1, PIPE_M, ev_l);
                if (i != 0u && mt == 0u) asc_sync_pipe(PIPE_M);
                asc_mmad_mx(acc, l, r, TM, TK, TN, asc_unit_flag_mode::DISABLE, true, false, i == 0u);
                if (mstep + 2u < total_msteps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev_l);
            }
            if (kstep + 2u < total_ksteps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev_r);
        }

        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        for (unsigned mt = 0u; mt < m_tiles; ++mt) {
            const unsigned step_idx = local_idx * m_tiles + mt;
            const unsigned qslot = step_idx & 1u;
            const unsigned b0 = mt * 16u;
            const unsigned rows_mt = ((B - b0) < 16u) ? (B - b0) : 16u;
            __cc__ float* acc = (__cc__ float*)asc_get_phy_buf_addr((cbank * 4u + mt) * 4096u);
            __gm__ float* slot_gm = scores_gm + (blk * 2u + qslot) * 16u * 64u;
            if (step_idx >= 2u) {
                asc_sync_intra_wait(PIPE_S, 5 + qslot);
                if (B > 1u) asc_sync_intra_wait(PIPE_S, 21 + qslot);
            }
            asc_copy_l0c2gm(slot_gm, acc, 64, rows_mt, 64, TM,
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
            asc_sync_intra_arrive(PIPE_FIX, 1 + qslot);
            if (B > 1u) asc_sync_intra_arrive(PIPE_FIX, 17 + qslot);
        }
        if (local_idx + 2u < my_tiles) asc_sync_notify(PIPE_FIX, PIPE_M, ev_fix);
    }
}

template <bool WithComm>
__aicore__ inline void ag_kernel_head_top1_mx4_mb_body(
        unsigned blk, unsigned sub,
        __gm__ float* x_f32,
        __gm__ bfloat16_t* h_res_bf16,
        __gm__ float* pre_f32,
        __gm__ bfloat16_t* norm_w_bf16,
        float eps,
        __gm__ uint8_t* b_mx4,
        __gm__ bfloat16_t* w_bf16,
        __gm__ float* out_pairs_f32,
        __gm__ int64_t* out_ids_i64,
        __gm__ uint8_t* ws,
        unsigned B_flags, unsigned N, unsigned offset,
        unsigned rank,
        __gm__ uint32_t* p0, __gm__ uint32_t* p1, __gm__ uint32_t* p2, __gm__ uint32_t* p3,
        __gm__ uint32_t* p4, __gm__ uint32_t* p5, __gm__ uint32_t* p6, __gm__ uint32_t* p7) {
    const unsigned pid = blk * 2u + sub;

    const unsigned B = B_flags & 0xffu;
    const bool out_padded32 = (B_flags & 0x100u) != 0u;
    const unsigned m_tiles = (B + 15u) >> 4;
    const bool is_fused = (h_res_bf16 != nullptr && pre_f32 != nullptr && norm_w_bf16 != nullptr);

    __gm__ uint8_t*    a_mx4       = ws + MX4_MB_WS_A;
    __gm__ uint8_t*    sa_mx4      = ws + MX4_MB_WS_SA;
    __gm__ bfloat16_t* x_norm_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(ws + MX4_MB_WS_X_BF16);
    __gm__ float*      cand_blk    = reinterpret_cast<__gm__ float*>(ws + MX4_MB_WS_CAND_BLK);
    __gm__ float*      tmp_ssq     = reinterpret_cast<__gm__ float*>(ws + MX4_MB_WS_SHARED);
    __gm__ float*      scores_gm   = reinterpret_cast<__gm__ float*>(ws + MX4_MB_WS_SHARED);
    __gm__ float*      stage_pairs = reinterpret_cast<__gm__ float*>(ws + MX4_MB_WS_SHARED);

    const unsigned total_tiles64 = (N + 63u) >> 6;
    const unsigned base_t = total_tiles64 >> 5;
    const unsigned rem_t = total_tiles64 & 31u;
    const unsigned my_tiles = base_t + ((blk < rem_t) ? 1u : 0u);
    const unsigned t_beg = blk * base_t + ((blk < rem_t) ? blk : rem_t);

    // =========================================================================
    // Stage 0: L39 mHC combine + RMSNorm + OCP MXFP4 (or standalone x_f32 -> MXFP4)
    //          || 32 AICs preload tile 0 of b_mx4 (5.44 MB) into L1[174,080]!
    // =========================================================================
    if ASC_IS_AIC {
        if (my_tiles > 0u) {
            aic_load_mx4_tile_packed((__cbuf__ uint8_t*)asc_get_phy_buf_addr(174080), b_mx4, t_beg);
        }
    }
    if ASC_IS_AIV {
        if (is_fused) {
            const unsigned qid = (sub == 0u) ? blk : (((blk & 3u) == 0u) ? (32u + (blk >> 2)) : 64u);
            __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
            if (qid < 40u) {
                const unsigned col = qid * 128u;
                __ubuf__ float*      raw_ub    = reinterpret_cast<__ubuf__ float*>(ub);              // [0..32,768)
                __ubuf__ float*      ssq_out   = reinterpret_cast<__ubuf__ float*>(ub + 32768u);     // [32,768..34,816)
                __ubuf__ float*      pre_ub    = reinterpret_cast<__ubuf__ float*>(ub + 34816u);     // [34,816..35,840)
                __ubuf__ bfloat16_t* norm_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 35840u);// [35,840..36,096)
                __ubuf__ bfloat16_t* h_chunk0  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 36864u);// [36,864..53,248)
                __ubuf__ bfloat16_t* h_chunk1  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 53248u);// [53,248..69,632)

                const unsigned p_words = (B * 4u + 7u) & ~7u;
                asc_copy_gm2ub_align(pre_ub, pre_f32, p_words * sizeof(float));
                asc_copy_gm2ub_align(norm_bf16, norm_w_bf16 + col, 128u * sizeof(bfloat16_t));

                auto issue_h = [&](unsigned mt_i) __aicore__ {
                    const unsigned b0_i = mt_i * 16u;
                    const unsigned rows_i = ((B - b0_i) < 16u) ? (B - b0_i) : 16u;
                    const unsigned sl = mt_i & 1u;
                    const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
                    asc_copy_gm2ub_align(sl ? h_chunk1 : h_chunk0,
                                         h_res_bf16 + static_cast<uint64_t>(b0_i) * 4u * 5120u + col,
                                         rows_i * 4u, 128u * sizeof(bfloat16_t), 0, 0, false,
                                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                         5120u * sizeof(bfloat16_t), 128u * sizeof(bfloat16_t));
                    asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
                };
                issue_h(0u);
                for (unsigned mt = 0u; mt < m_tiles; ++mt) {
                    if (mt + 1u < m_tiles) {
                        const unsigned nxt = mt + 1u;
                        const event_t nev = (nxt & 1u) ? EVENT_ID1 : EVENT_ID0;
                        if (nxt >= 2u) asc_sync_wait(PIPE_V, PIPE_MTE2, nev);
                        issue_h(nxt);
                    }
                    const unsigned b0 = mt * 16u;
                    const unsigned rows_mt = ((B - b0) < 16u) ? (B - b0) : 16u;
                    const unsigned sl = mt & 1u;
                    const event_t ev = sl ? EVENT_ID1 : EVENT_ID0;
                    asc_sync_wait(PIPE_MTE2, PIPE_V, ev);
                    vf_mx4_mb_head_stage1_tile(raw_ub + b0 * 128u, ssq_out + b0 * 8u,
                                               sl ? h_chunk1 : h_chunk0, pre_ub, b0, rows_mt);
                    if (mt + 2u < m_tiles) asc_sync_notify(PIPE_V, PIPE_MTE2, ev);
                }
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(tmp_ssq + qid * 8u, ssq_out, B, 8u * sizeof(float),
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     40u * 8u * sizeof(float), 8u * sizeof(float));
            }
            asc_sync_inter_arrive(PIPE_MTE3, kSyncInterAivBarrier);
            if (qid < 40u) {
                asc_sync_inter_wait(PIPE_MTE2, kSyncInterAivBarrier);
                const unsigned col = qid * 128u;
                const unsigned step = qid >> 2;
                const unsigned q = qid & 3u;
                __ubuf__ float*      raw_ub      = reinterpret_cast<__ubuf__ float*>(ub);              // STILL RESIDENT!
                __ubuf__ bfloat16_t* norm_bf16   = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 35840u);// STILL RESIDENT!
                __ubuf__ float*      ssq_mt      = reinterpret_cast<__ubuf__ float*>(ub + 36864u);     // [36,864..57,344)
                __ubuf__ float*      x_tile_f32  = reinterpret_cast<__ubuf__ float*>(ub + 57344u);     // [57,344..65,536)
                __ubuf__ bfloat16_t* x_tile_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 65536u);// [65,536..69,632)
                __ubuf__ uint8_t*    code_1024   = ub + 69632u;                                        // [69,632..70,656)
                __ubuf__ uint8_t*    sa_64       = ub + 70656u;                                        // [70,656..70,720)

                for (unsigned mt = 0u; mt < m_tiles; ++mt) {
                    const unsigned b0 = mt * 16u;
                    const unsigned rows_mt = ((B - b0) < 16u) ? (B - b0) : 16u;
                    if (mt > 0u) asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    asc_copy_gm2ub_align(ssq_mt, tmp_ssq + static_cast<uint64_t>(b0) * 320u,
                                         rows_mt * 320u * sizeof(float));
                    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    if (mt > 0u) asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
                    vf_mx4_mb_head_stage2_tile(x_tile_f32, x_tile_bf16, raw_ub + b0 * 128u,
                                               ssq_mt, norm_bf16, rows_mt, eps);
                    if (mt + 1u < m_tiles) asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    vf_mx4_encode_128_nz_tile(code_1024, sa_64, x_tile_f32, static_cast<uint16_t>(rows_mt));
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    asc_copy_ub2gm_align(a_mx4 + static_cast<uint64_t>(mt) * 40960u + step * 4096u + q * 1024u,
                                         code_1024, 1024u);
                    asc_copy_ub2gm_align(sa_mx4 + static_cast<uint64_t>(mt) * 2560u + step * 256u + q * 64u,
                                         sa_64, 64u);
                    asc_copy_ub2gm_align(x_norm_bf16 + static_cast<uint64_t>(b0) * 5120u + col,
                                         x_tile_bf16, rows_mt, 128u * sizeof(bfloat16_t),
                                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                         5120u * sizeof(bfloat16_t), 128u * sizeof(bfloat16_t));
                    if (mt + 1u < m_tiles) asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
                }
            } else {
                asc_sync_inter_wait(PIPE_S, kSyncInterAivBarrier);
            }
        } else {
            // Standalone x_f32[B, 5120] -> OCP MXFP4 a_mx4 / sa_mx4 (64 AIVs across m_tiles * 40 jobs)
            __ubuf__ float*   x_tile_f32 = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(0)); // 8,192 B
            __ubuf__ uint8_t* code_1024  = reinterpret_cast<__ubuf__ uint8_t*>(x_tile_f32 + 16u * 128u); // 1,024 B
            __ubuf__ uint8_t* sa_64      = code_1024 + 1024u;                                            // 64 B
            const unsigned total_jobs = m_tiles * 40u;
            for (unsigned job = pid; job < total_jobs; job += 64u) {
                const unsigned mt = job / 40u;
                const unsigned qid = job - mt * 40u;
                const unsigned b0 = mt * 16u;
                const unsigned rows_mt = ((B - b0) < 16u) ? (B - b0) : 16u;
                const unsigned col = qid * 128u;
                const unsigned step = qid >> 2;
                const unsigned q = qid & 3u;
                if (job != pid) asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID2);
                asc_copy_gm2ub_align(x_tile_f32, x_f32 + static_cast<uint64_t>(b0) * 5120u + col,
                                     rows_mt, 128u * sizeof(float), 0, 0, false,
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                     5120u * sizeof(float), 128u * sizeof(float));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (job != pid) asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
                vf_mx4_encode_128_nz_tile(code_1024, sa_64, x_tile_f32, static_cast<uint16_t>(rows_mt));
                if (job + 64u < total_jobs) asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID2);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(a_mx4 + static_cast<uint64_t>(mt) * 40960u + step * 4096u + q * 1024u,
                                     code_1024, 1024u);
                asc_copy_ub2gm_align(sa_mx4 + static_cast<uint64_t>(mt) * 2560u + step * 256u + q * 64u,
                                     sa_64, 64u);
                if (job + 64u < total_jobs) asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
            }
        }
    }
    rendezvous();

    // =========================================================================
    // Stage 1: 32 AICs stream 44 MB MX4 (all m_tiles<=4 L1-resident, hoisted L1->L0B)
    //          || 64 AIVs stream SIMD Top-2/block into 64 KiB cand_blk[B, 32, 8]!
    // =========================================================================
    if ASC_IS_AIC {
        aic_mx4_stream_d5120_mb(a_mx4, sa_mx4, b_mx4, scores_gm, blk, B, m_tiles, t_beg, my_tiles);
    }
    if ASC_IS_AIV {
        const bool aiv_participates = (sub == 0u || B > 1u);
        if (aiv_participates) {
            __ubuf__ float*   sc_ub0   = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(0));      // 2,048 B
            __ubuf__ float*   sc_ub1   = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(2048u));  // 2,048 B
            __ubuf__ float*   tv0      = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(4096u));  // 256 B
            __ubuf__ float*   tv1      = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(4352u));  // 256 B
            __ubuf__ int32_t* ti0      = reinterpret_cast<__ubuf__ int32_t*>(asc_get_phy_buf_addr(4608u));// 256 B
            __ubuf__ int32_t* ti1      = reinterpret_cast<__ubuf__ int32_t*>(asc_get_phy_buf_addr(4864u));// 256 B
            __ubuf__ float*   best_v0  = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(5120u));  // 128 B
            __ubuf__ float*   best_v1  = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(5248u));  // 128 B
            __ubuf__ int32_t* best_i0  = reinterpret_cast<__ubuf__ int32_t*>(asc_get_phy_buf_addr(5376u));// 128 B
            __ubuf__ int32_t* best_i1  = reinterpret_cast<__ubuf__ int32_t*>(asc_get_phy_buf_addr(5504u));// 128 B
            __ubuf__ float*   cand_out = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(5632u));  // 1,024 B

            for (unsigned k = 0u; k < 32u; ++k) {
                best_v0[k] = -__builtin_inff();
                best_v1[k] = -__builtin_inff();
                best_i0[k] = static_cast<int32_t>(N);
                best_i1[k] = static_cast<int32_t>(N);
            }

            const unsigned total_packets = my_tiles * m_tiles;
            const unsigned active_mts = (sub == 0u) ? m_tiles
                                                    : (m_tiles - (((B & 15u) == 1u) ? 1u : 0u));
            const unsigned total_used = my_tiles * active_mts;
            unsigned used_step = 0u;

            for (unsigned local_idx = 0u; local_idx < my_tiles; ++local_idx) {
                const unsigned n0 = (t_beg + local_idx) * 64u;
                const unsigned valid_rows = (n0 + 64u <= N) ? 64u : (N - n0);
                for (unsigned mt = 0u; mt < m_tiles; ++mt) {
                    const unsigned step_idx = local_idx * m_tiles + mt;
                    const unsigned qslot = step_idx & 1u;
                    const unsigned b0 = mt * 16u;
                    const unsigned rows_mt = ((B - b0) < 16u) ? (B - b0) : 16u;
                    const unsigned mid = (rows_mt + 1u) >> 1;
                    const unsigned rb0 = (sub == 0u) ? 0u : mid;
                    const unsigned cnt = (sub == 0u) ? mid : (rows_mt - mid);
                    __gm__ float* slot_gm = scores_gm + (blk * 2u + qslot) * 16u * 64u;

                    asc_sync_intra_wait(PIPE_S, 1 + qslot);
                    if (cnt > 0u) {
                        const unsigned u = used_step & 1u;
                        const event_t ev_u = u ? EVENT_ID1 : EVENT_ID0;
                        __ubuf__ float* sc_ub = u ? sc_ub1 : sc_ub0;
                        if (used_step >= 2u) asc_sync_wait(PIPE_V, PIPE_MTE2, ev_u);
                        asc_copy_gm2ub_align(sc_ub, slot_gm + rb0 * 64u, cnt * 64u * sizeof(float));
                        if (step_idx + 2u < total_packets) {
                            asc_sync_intra_arrive(PIPE_MTE2, 5 + qslot);
                        }
                        asc_sync_notify(PIPE_MTE2, PIPE_V, ev_u);
                        asc_sync_wait(PIPE_MTE2, PIPE_V, ev_u);
                        vf_tile_top2_64(sc_ub, tv0, tv1, ti0, ti1, cnt,
                                        static_cast<int32_t>(n0), static_cast<int32_t>(valid_rows));
                        if (used_step + 2u < total_used) asc_sync_notify(PIPE_V, PIPE_MTE2, ev_u);
                        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID2);
                        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID2);

                        const unsigned base_k = mt * 8u;
                        for (unsigned lb = 0u; lb < cnt; ++lb) {
                            float v0 = best_v0[base_k + lb], v1 = best_v1[base_k + lb];
                            int32_t i0 = best_i0[base_k + lb], i1 = best_i1[base_k + lb];
                            const float c0v = tv0[lb]; const int32_t c0i = ti0[lb];
                            const float c1v = tv1[lb]; const int32_t c1i = ti1[lb];
                            if (c0i < static_cast<int32_t>(N)) {
                                if (i0 == static_cast<int32_t>(N) || c0v > v0 || (c0v == v0 && c0i < i0)) {
                                    v1 = v0; i1 = i0; v0 = c0v; i0 = c0i;
                                } else if (i1 == static_cast<int32_t>(N) || c0v > v1 || (c0v == v1 && c0i < i1)) {
                                    v1 = c0v; i1 = c0i;
                                }
                            }
                            if (c1i < static_cast<int32_t>(N)) {
                                if (i0 == static_cast<int32_t>(N) || c1v > v0 || (c1v == v0 && c1i < i0)) {
                                    v1 = v0; i1 = i0; v0 = c1v; i0 = c1i;
                                } else if (i1 == static_cast<int32_t>(N) || c1v > v1 || (c1v == v1 && c1i < i1)) {
                                    v1 = c1v; i1 = c1i;
                                }
                            }
                            best_v0[base_k + lb] = v0; best_i0[base_k + lb] = i0;
                            best_v1[base_k + lb] = v1; best_i1[base_k + lb] = i1;
                        }
                        if (used_step + 1u < total_used) {
                            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID2);
                            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID2);
                        }
                        ++used_step;
                    } else if (step_idx + 2u < total_packets) {
                        asc_sync_intra_arrive(PIPE_MTE2, 5 + qslot);
                    }
                }
            }

            // Pack all owned rows [v0, v1, i0, i1, 0, 0, 0, 0] and write exclusive 32B slots into cand_blk[row, blk]!
            __ubuf__ int32_t* cand_out_i = reinterpret_cast<__ubuf__ int32_t*>(cand_out);
            for (unsigned mt = 0u; mt < m_tiles; ++mt) {
                const unsigned b0 = mt * 16u;
                const unsigned rows_mt = ((B - b0) < 16u) ? (B - b0) : 16u;
                const unsigned mid = (rows_mt + 1u) >> 1;
                const unsigned cnt = (sub == 0u) ? mid : (rows_mt - mid);
                const unsigned base_k = mt * 8u;
                for (unsigned lb = 0u; lb < cnt; ++lb) {
                    const unsigned o = (base_k + lb) * 8u;
                    cand_out[o + 0u]   = best_v0[base_k + lb];
                    cand_out[o + 1u]   = best_v1[base_k + lb];
                    cand_out_i[o + 2u] = best_i0[base_k + lb];
                    cand_out_i[o + 3u] = best_i1[base_k + lb];
                    cand_out_i[o + 4u] = 0;
                    cand_out_i[o + 5u] = 0;
                    cand_out_i[o + 6u] = 0;
                    cand_out_i[o + 7u] = 0;
                }
            }
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            for (unsigned mt = 0u; mt < m_tiles; ++mt) {
                const unsigned b0 = mt * 16u;
                const unsigned rows_mt = ((B - b0) < 16u) ? (B - b0) : 16u;
                const unsigned mid = (rows_mt + 1u) >> 1;
                const unsigned rb0 = (sub == 0u) ? 0u : mid;
                const unsigned cnt = (sub == 0u) ? mid : (rows_mt - mid);
                if (cnt > 0u) {
                    const unsigned g_row0 = b0 + rb0;
                    asc_copy_ub2gm_align(cand_blk + (static_cast<uint64_t>(g_row0) * 32u + blk) * 8u,
                                         cand_out + mt * 8u * 8u,
                                         cnt, 32u,
                                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                         32u * 32u, 32u);
                }
            }
        }
    }
    rendezvous();

    // =========================================================================
    // Stage 2: 64 AIVs SIMD Top-8 extraction + double-buffered exact BF16 dot rescore!
    // =========================================================================
    if ASC_IS_AIV {
        const unsigned splits = (B <= 8u) ? 8u : ((B <= 16u) ? 4u : ((B <= 32u) ? 2u : 1u));
        const unsigned cands_per_aiv = 8u / splits;
        const unsigned active_aivs = B * splits;

        if (pid < active_aivs) {
            const unsigned b = pid / splits;
            const unsigned s = pid - b * splits;
            const unsigned r_beg = s * cands_per_aiv;

            __ubuf__ float*      cand_raw  = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(0));        // 1,024 B
            __ubuf__ int32_t*    top8_i    = reinterpret_cast<__ubuf__ int32_t*>(asc_get_phy_buf_addr(1024u));  // 256 B
            __ubuf__ float*      x_ub_f32  = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(2048u));    // 20,480 B
            __ubuf__ bfloat16_t* x_ub_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(2048u));
            __ubuf__ bfloat16_t* w_ub0     = reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(22528u));// 10,240 B
            __ubuf__ bfloat16_t* w_ub1     = reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(32768u));// 10,240 B
            __ubuf__ float*      dot_ub    = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(43008u));   // 32 B
            __ubuf__ float*      stage_out = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(43264u));   // 32 B

            // Overlap 1 KiB cand_blk load + SIMD Top-8 with 10/20 KiB x[b] load!
            asc_copy_gm2ub_align(cand_raw, cand_blk + static_cast<uint64_t>(b) * 32u * 8u, 1024u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (is_fused) {
                asc_copy_gm2ub_align(x_ub_bf16, x_norm_bf16 + static_cast<uint64_t>(b) * 5120u, 5120u * sizeof(bfloat16_t));
            } else {
                asc_copy_gm2ub_align(x_ub_f32, x_f32 + static_cast<uint64_t>(b) * 5120u, 5120u * sizeof(float));
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vf_pick_top8_from_64(top8_i, cand_raw, static_cast<int32_t>(N));
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

            // Compact valid indices in our slice [r_beg .. r_beg + cands_per_aiv)
            unsigned valid_k = 0u;
            for (unsigned k = 0u; k < cands_per_aiv; ++k) {
                const int32_t idx = top8_i[r_beg + k];
                if (idx >= 0 && idx < static_cast<int32_t>(N)) {
                    top8_i[16u + valid_k] = idx;
                    ++valid_k;
                }
            }

            float my_best_v = -__builtin_inff();
            int32_t my_best_i = static_cast<int32_t>(N);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);

            if (valid_k > 0u) {
                auto issue_w = [&](unsigned ki) __aicore__ {
                    const int32_t ridx = top8_i[16u + ki];
                    const unsigned sl = ki & 1u;
                    const event_t ev = sl ? EVENT_ID3 : EVENT_ID2;
                    asc_copy_gm2ub_align(sl ? w_ub1 : w_ub0,
                                         w_bf16 + static_cast<uint64_t>(ridx) * 5120u,
                                         5120u * sizeof(bfloat16_t));
                    asc_sync_notify(PIPE_MTE2, PIPE_V, ev);
                };
                issue_w(0u);
                for (unsigned k = 0u; k < valid_k; ++k) {
                    if (k + 1u < valid_k) {
                        const unsigned nxt = k + 1u;
                        const event_t nev = (nxt & 1u) ? EVENT_ID3 : EVENT_ID2;
                        if (nxt >= 2u) asc_sync_wait(PIPE_V, PIPE_MTE2, nev);
                        issue_w(nxt);
                    }
                    const int32_t ridx = top8_i[16u + k];
                    const unsigned sl = k & 1u;
                    const event_t ev = sl ? EVENT_ID3 : EVENT_ID2;
                    asc_sync_wait(PIPE_MTE2, PIPE_V, ev);
                    if (is_fused) {
                        vf_dot_bf16_bf16_5120(x_ub_bf16, sl ? w_ub1 : w_ub0, dot_ub);
                    } else {
                        vf_dot_f32_bf16_5120(x_ub_f32, sl ? w_ub1 : w_ub0, dot_ub);
                    }
                    if (k + 2u < valid_k) asc_sync_notify(PIPE_V, PIPE_MTE2, ev);
                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                    const float v = dot_ub[0];
                    if (v != v) {
                        if (my_best_v == my_best_v || ridx < my_best_i) {
                            my_best_v = v;
                            my_best_i = ridx;
                        }
                    } else if (my_best_v == my_best_v) {
                        if (my_best_i == static_cast<int32_t>(N) || v > my_best_v || (v == my_best_v && ridx < my_best_i)) {
                            my_best_v = v;
                            my_best_i = ridx;
                        }
                    }
                }
            }

            __ubuf__ int32_t* stage_out_i = reinterpret_cast<__ubuf__ int32_t*>(stage_out);
            stage_out[0] = my_best_v;
            stage_out_i[1] = my_best_i;
            for (unsigned j = 2u; j < 8u; ++j) stage_out_i[j] = 0;
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(stage_pairs + pid * 8u, stage_out, 32u);
        }

        asc_sync_inter_arrive(PIPE_MTE3, kSyncInterAivBarrier);
        asc_sync_inter_wait(PIPE_MTE2, kSyncInterAivBarrier);

        // =====================================================================
        // Stage 3: pid == 0 reduces splits partials -> local pairs/ids OR inline Lane-0 MTE!
        // =====================================================================
        if (pid == 0u) {
            __ubuf__ float*   stage_in_f  = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(0));     // 2,048 B
            __ubuf__ int32_t* stage_in_i  = reinterpret_cast<__ubuf__ int32_t*>(stage_in_f);
            __ubuf__ float*   local_pairs = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(2048u)); // 512 B
            __ubuf__ int64_t* local_ids   = reinterpret_cast<__ubuf__ int64_t*>(asc_get_phy_buf_addr(2560u));// 512 B
            __ubuf__ uint8_t* mte_scratch = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(4096u));// ~5 KiB

            asc_copy_gm2ub_align(stage_in_f, stage_pairs, active_aivs * 32u);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

            for (unsigned b = 0u; b < B; ++b) {
                float bv = -__builtin_inff();
                int32_t bi = static_cast<int32_t>(N);
                for (unsigned s = 0u; s < splits; ++s) {
                    const unsigned slot = (b * splits + s) * 8u;
                    const float v = stage_in_f[slot];
                    const int32_t idx = stage_in_i[slot + 1u];
                    if (idx < 0 || idx >= static_cast<int32_t>(N)) continue;
                    if (v != v) {
                        if (bv == bv || idx < bi) { bv = v; bi = idx; }
                    } else if (bv == bv) {
                        if (bi == static_cast<int32_t>(N) || v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
                    }
                }
                const int64_t gid64 = static_cast<int64_t>(offset) + static_cast<int64_t>(bi);
                local_pairs[b * 2u + 0u] = bv;
                local_pairs[b * 2u + 1u] = static_cast<float>(gid64);
                local_ids[b] = gid64;
            }

            if (out_pairs_f32 != nullptr) {
                const unsigned pair_bytes = B * 8u;
                const uint64_t p_addr = reinterpret_cast<uint64_t>(out_pairs_f32);
                if ((p_addr & 31ull) == 0ull && (pair_bytes & 31u) == 0u) {
                    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    asc_copy_ub2gm_align(out_pairs_f32, local_pairs, pair_bytes);
                } else {
                    for (unsigned b = 0u; b < B; ++b) {
                        out_pairs_f32[b * 2u + 0u] = local_pairs[b * 2u + 0u];
                        out_pairs_f32[b * 2u + 1u] = local_pairs[b * 2u + 1u];
                    }
                    vocab_dcci_range(out_pairs_f32, pair_bytes);
                }
            }

            if constexpr (WithComm) {
                __gm__ uint32_t* wins[MX4_MTE_WORLD] = {p0, p1, p2, p3, p4, p5, p6, p7};
                vocab_mte_lane0_allgather_pick_mb(
                    local_pairs, out_ids_i64, B, out_padded32, rank, wins, mte_scratch);
            } else if (out_ids_i64 != nullptr) {
                const uint64_t ids_addr = reinterpret_cast<uint64_t>(out_ids_i64);
                if ((ids_addr & 31ull) == 0ull && (((B & 3u) == 0u) || out_padded32)) {
                    const unsigned tok_bytes_up32 = ((B * 8u) + 31u) & ~31u;
                    for (unsigned b = B; b < (tok_bytes_up32 >> 3); ++b) local_ids[b] = 0;
                    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
                    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
                    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint32_t*>(out_ids_i64),
                                         reinterpret_cast<__ubuf__ uint32_t*>(local_ids),
                                         tok_bytes_up32);
                } else {
                    for (unsigned b = 0u; b < B; ++b) {
                        out_ids_i64[b] = local_ids[b];
                    }
                    vocab_dcci_range(out_ids_i64, static_cast<uint64_t>(B) * sizeof(int64_t));
                }
            }
        }
    }
    asc_sync_pipe(PIPE_ALL);
}


// ===========================================================================
// KERNEL 2: ag_vocab_pair_input
// Workspace layout (16 MiB total):
// WS_XS = 0 MB (12 MiB: 32 blocks * 2 ping * 16 * 6144 * 2 B)
// WS_ACC = 12 MB ( 1 MiB: 32 blocks * 2 ping * 16 * 128 * 4 B = 512 KB)
// ===========================================================================

// Scale 128 BF16 elements by E8M0 block scale(s) (1 scale if BLOCK==128, 4 scales if BLOCK==32)
// Exact power-of-2 multiply -> ZERO mantissa loss in BF16!

} // namespace ag_vocab
