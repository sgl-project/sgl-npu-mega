#pragma once
#include "../op_host/engram_hash_gather_tiling.h"

// Native Ascend 950DT (dav-3510) 12.98MB 4-Quarter Wave-0 Preload + Coalesced Word DMA + 5/11 Split-N MTE.
//. NO `const` on `__gm__` pointer params of `__global__` functions!

// Common constants, 1-hop FFTS+ barriers, and pure-SIMD VF kernels
// Target: Ascend 950DT (dav-3510).

#include "c_api/asc_simd.h"
#include "mte64_common.h"
#include "sync_common.h"

#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608u
#endif

namespace ag_input {

using MXCode = fp8_e4m3fn_t;
using MXScale = fp8_e8m0_t;


#define AG_IN_FENCE(src, dst) do { \
    asc_sync_notify(src, dst, EVENT_ID3); \
    asc_sync_wait(src, dst, EVENT_ID3); \
} while (0)

// BladeRT-safe FFTS+ flags strictly outside reserved {11, 12, 13, 14} / {27..30}.
constexpr uint64_t kSyncRdzAivToAicSub0 = 6ull;
constexpr uint64_t kSyncRdzAivToAicSub1 = 22ull;
constexpr uint64_t kSyncRdzAicToAivSub0 = 7ull;
constexpr uint64_t kSyncRdzAicToAivSub1 = 23ull;
constexpr int64_t kSyncRdzInterAic = 8;
constexpr uint64_t kSyncWave1IntraSub0 = 5ull;
constexpr uint64_t kSyncWave1IntraSub1 = 21ull;
constexpr uint64_t kSyncWave2IntraSub0 = 4ull;
constexpr uint64_t kSyncWave2IntraSub1 = 20ull;
constexpr int64_t kSyncMte64AivWave0 = 9;
constexpr int64_t kSyncMte64AivWave1 = 10;

// Non-draining AIV (PIPE_MTE3) -> AIC + AIV barrier: keeps AIC background PIPE_MTE2 streaming uninterrupted!
template <unsigned InterFlag = 11u>
__aicore__ inline void aiv_barrier_keep_aic_mte2() {
    (void)InterFlag;
#ifdef __DAV_C310_VEC__
    asc_sync_intra_arrive(PIPE_MTE3, kSyncRdzAivToAicSub0);
    asc_sync_intra_wait(PIPE_S, kSyncRdzAicToAivSub0);
#endif
#ifdef __DAV_C310_CUBE__
    asc_sync_intra_wait(PIPE_S, kSyncRdzAivToAicSub0);
    asc_sync_intra_wait(PIPE_S, kSyncRdzAivToAicSub1);
    asc_sync_inter_arrive(PIPE_FIX, kSyncRdzInterAic);
    asc_sync_inter_wait(PIPE_S, kSyncRdzInterAic);
    asc_sync_intra_arrive(PIPE_S, kSyncRdzAicToAivSub0);
    asc_sync_intra_arrive(PIPE_S, kSyncRdzAicToAivSub1);
#endif
}

// Non-blocking 1-way AIC (PIPE_FIX all cols done) -> AIV barrier
__aicore__ inline void aic_to_aiv() {
    if ASC_IS_AIC {
        asc_sync_inter_arrive(PIPE_FIX, 10);
        asc_sync_inter_wait(PIPE_S, 10);
        asc_sync_intra_arrive(PIPE_S, kSyncWave2IntraSub0);
        asc_sync_intra_arrive(PIPE_S, kSyncWave2IntraSub1);
    }
    if ASC_IS_AIV {
        asc_sync_intra_wait(PIPE_S, kSyncWave2IntraSub0);
    }
}

__aicore__ inline void engram_rendezvous_full() {
    asc_sync_pipe(PIPE_ALL);
#ifdef __DAV_C310_VEC__
    asc_sync_intra_arrive(PIPE_MTE3, kSyncRdzAivToAicSub0);
    asc_sync_intra_wait(PIPE_S, kSyncRdzAicToAivSub0);
#endif
#ifdef __DAV_C310_CUBE__
    asc_sync_intra_wait(PIPE_S, kSyncRdzAivToAicSub0);
    asc_sync_intra_wait(PIPE_S, kSyncRdzAivToAicSub1);
    asc_sync_inter_arrive(PIPE_FIX, kSyncRdzInterAic);
    asc_sync_inter_wait(PIPE_S, kSyncRdzInterAic);
    asc_sync_intra_arrive(PIPE_S, kSyncRdzAicToAivSub0);
    asc_sync_intra_arrive(PIPE_S, kSyncRdzAicToAivSub1);
#endif
    asc_sync_pipe(PIPE_ALL);
}

using dsv41::dcci_no_dsb;
using dsv41::dcci_range;

__simd_vf__ inline void vf_zero_u32_words(__ubuf__ uint32_t* dst, uint16_t vecs64) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t z = asc_duplicate_scalar(0u, all);
    for (uint16_t i = 0u; i < vecs64; ++i) {
        asc_storealign(dst + 64u * i, z, all);
    }
}

} // namespace ag_input
// Full-K (`K_splits == 1`) + Zero-Pad `TN=64` + Split-Quarter-0 `X` Startup + Direct `PIPE_FIX` `F322BF16`:
// - Strips 295 KB of dummy `ws` padding on `TN=64` packets (`3,072 B` is already 512B-aligned!)
// - Starts Cube `ti=0, q_sub=0` after loading only Quarter-0 `X` (`24.75 KiB`, 4x faster startup!)

namespace ag_input {

constexpr unsigned L1_V5_X       = 0u;        // 24 * 4096 = 98,304 B (96 KiB full-X)
constexpr unsigned L1_V5_XS      = 98304u;    // 24 * 128 = 3,072 B (3 KiB full-XS, ends at 101,376)
constexpr unsigned L1_V5_WB_OFF64 = 3072u;    // 6 * 512 B (already 512B-aligned, 0 dummy bytes!)
constexpr unsigned L1_V5_WB_OFF80 = 4096u;    // 8 * 512 B (512B-aligned for TN=80)
constexpr uint64_t L1_V5_PKT64   = 101376ull; // 3,072 B ws + 6 * 64 * 256 (98,304 B) = 99 KiB
constexpr uint64_t L1_V5_PKT80   = 126976ull; // 4,096 B ws + 6 * 80 * 256 (122,880 B) = 124 KiB
constexpr unsigned L1_V5_BUF0    = 102400u;   // 100 KiB .. 224 KiB
constexpr unsigned L1_V5_BUF1    = 229376u;   // 224 KiB .. 348 KiB
constexpr unsigned L1_V5_BUF2    = 356352u;   // 348 KiB .. 472 KiB (ends at 483,328 B!)

__aicore__ inline void aic_load_quarter_v5(__cbuf__ uint8_t* buf_dst, __gm__ uint8_t* b_mx,
                                           unsigned local_blk, unsigned q_idx) {
    constexpr uint64_t QSTRIDE_01 = 16ull * L1_V5_PKT64;                       // 1,622,016 B (q_idx 0..7)
    constexpr uint64_t QSTRIDE_2  = 8ull * L1_V5_PKT80 + 8ull * L1_V5_PKT64;   // 1,826,816 B (q_idx 8..11)
    uint64_t off, pkt_sz;
    if (q_idx < 8u) {
        pkt_sz = L1_V5_PKT64;
        off = static_cast<uint64_t>(q_idx) * QSTRIDE_01 + static_cast<uint64_t>(local_blk) * L1_V5_PKT64;
    } else {
        const uint64_t q_base = 8ull * QSTRIDE_01 + static_cast<uint64_t>(q_idx - 8u) * QSTRIDE_2;
        if (local_blk < 8u) {
            pkt_sz = L1_V5_PKT80;
            off = q_base + static_cast<uint64_t>(local_blk) * L1_V5_PKT80;
        } else {
            pkt_sz = L1_V5_PKT64;
            off = q_base + 8ull * L1_V5_PKT80 + static_cast<uint64_t>(local_blk - 8u) * L1_V5_PKT64;
        }
    }
    asc_copy_gm2l1_align(buf_dst, b_mx + off, 1, pkt_sz, 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, pkt_sz, pkt_sz);
}

} // namespace ag_input
// 4-Quarter Wave-0 (`12.98 MB`!) Stage-0 L1 Preload (`S0..S3` -> `W0..W2`) for `ag_input_engram_mega_mte_k`!
// Transfers +3.24 MB MORE WKV weights in Stage 0 while AIV runs Hash+MTE, with 0 extra MTE waves & <= 506,880 B L1!

namespace ag_input {

constexpr unsigned L1_Q4_S0 = 101376u; // 198*512: q=0,4 [101376..202752], also W0 for q=8,11 [101376..228352]
constexpr unsigned L1_Q4_S1 = 202752u; // 396*512: q=1,5 [202752..304128]
constexpr unsigned L1_Q4_S2 = 304128u; // 594*512: q=2,6 [304128..405504]
constexpr unsigned L1_Q4_S3 = 405504u; // 792*512: q=3,7 [405504..506880 <= 524288!]
constexpr unsigned L1_Q4_W1 = 228352u; // 446*512: q=9 [228352..355328]
constexpr unsigned L1_Q4_W2 = 355328u; // 694*512: q=10 [355328..482304]

__aicore__ inline void aic_preload_wkv_3200x6144_q4(__gm__ uint8_t* b0, __gm__ uint8_t* b1, unsigned blk) {
    const unsigned bank = blk >> 4;
    const unsigned local_blk = blk & 15u;
    __gm__ uint8_t* b_mx = bank ? b1 : b0;
    const unsigned offs[4] = {L1_Q4_S0, L1_Q4_S1, L1_Q4_S2, L1_Q4_S3};
    for (unsigned q = 0u; q < 4u; ++q) {
        aic_load_quarter_v5(reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(offs[q])),
                            b_mx, local_blk, q);
    }
}

__aicore__ inline void aic_stream_wkv_3200x6144_q4(__gm__ uint8_t* a0, __gm__ uint8_t* sa0,
                                                   __gm__ uint8_t* a1, __gm__ uint8_t* sa1,
                                                   __gm__ uint8_t* b0, __gm__ uint8_t* b1,
                                                   __gm__ bfloat16_t* out_kv_bf16, unsigned blk, unsigned B) {
    constexpr unsigned TM = 16u, TK = 256u;
    constexpr unsigned AX = TM * TK, SA_SZ = AX / 32u, BW_MAX = 80u * TK, TotalSteps = 72u;

    const unsigned bank = blk >> 4;
    const unsigned local_blk = blk & 15u;
    __gm__ uint8_t* a_mx = bank ? a1 : a0, *sa_mx = bank ? sa1 : sa0, *b_mx = bank ? b1 : b0;

    __cbuf__ uint8_t* x_all  = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_V5_X));
    __cbuf__ uint8_t* xs_all = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_V5_XS));
    __cbuf__ uint8_t* s0 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_S0));
    __cbuf__ uint8_t* s1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_S1));
    __cbuf__ uint8_t* s2 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_S2));
    __cbuf__ uint8_t* s3 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_S3));
    __cbuf__ uint8_t* w1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_W1));
    __cbuf__ uint8_t* w2 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_W2));

    __ca__ MXCode* lhs0 = reinterpret_cast<__ca__ MXCode*>(asc_get_phy_buf_addr(0));
    __ca__ MXCode* lhs1 = reinterpret_cast<__ca__ MXCode*>(asc_get_phy_buf_addr(AX));
    __cb__ MXCode* rhs0 = reinterpret_cast<__cb__ MXCode*>(asc_get_phy_buf_addr(0));
    __cb__ MXCode* rhs1 = reinterpret_cast<__cb__ MXCode*>(asc_get_phy_buf_addr(BW_MAX));

    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    asc_copy_gm2l1_align(x_all, a_mx, 1, 6u * AX, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 6u * AX, 6u * AX);
    asc_copy_gm2l1_align(xs_all, sa_mx, 1, 6u * SA_SZ, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 6u * SA_SZ, 6u * SA_SZ);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    asc_copy_gm2l1_align(x_all + 6u * AX, a_mx + 6u * AX, 1, 18u * AX, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 18u * AX, 18u * AX);
    asc_copy_gm2l1_align(xs_all + 6u * SA_SZ, sa_mx + 6u * SA_SZ, 1, 18u * SA_SZ, 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 18u * SA_SZ, 18u * SA_SZ);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    const bool is_tn64_all = (local_blk >= 8u);
    __cbuf__ uint8_t* q_bufs[12] = {
        s0, s1, s2, s3,
        s0, s1, s2, s3,
        s0, is_tn64_all ? s1 : w1, is_tn64_all ? s2 : w2, is_tn64_all ? s3 : s0
    };

    for (unsigned ti = 0u; ti < 3u; ++ti) {
        const unsigned cur_tn = (ti == 2u && !is_tn64_all) ? 80u : 64u;
        const unsigned cur_n16 = cur_tn >> 4;
        const unsigned cur_bw = cur_tn * TK, cur_sb = cur_bw >> 5;
        const unsigned cur_wb_off = (cur_tn == 80u) ? L1_V5_WB_OFF80 : L1_V5_WB_OFF64;
        const unsigned col_tile = (ti < 2u)
            ? (ti * 1024u + local_blk * 64u)
            : ((!is_tn64_all) ? (2048u + local_blk * 80u) : (2688u + (local_blk - 8u) * 64u));
        __cc__ float* acc = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(ti * 8192u));

        for (unsigned q_sub = 0u; q_sub < 4u; ++q_sub) {
            const unsigned q_idx = ti * 4u + q_sub;
            if (q_idx == 1u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            const event_t wait_ev = is_tn64_all
                ? ((q_sub == 0u) ? EVENT_ID1 : (q_sub == 1u) ? EVENT_ID2 : (q_sub == 2u) ? EVENT_ID3 : EVENT_ID0)
                : ((q_idx == 0u || q_idx == 4u || q_idx == 8u || q_idx == 11u) ? EVENT_ID1 :
                   (q_idx == 1u || q_idx == 5u || q_idx == 9u)                 ? EVENT_ID2 :
                   (q_idx == 2u || q_idx == 6u || q_idx == 10u)                ? EVENT_ID3 : EVENT_ID0);
            if (q_idx != 3u) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, wait_ev);

            __cbuf__ uint8_t* cur_ws = q_bufs[q_idx];
            __cbuf__ uint8_t* cur_wb = cur_ws + cur_wb_off;

            for (unsigned sub = 0u; sub < 6u; ++sub) {
                const unsigned i_task = q_sub * 6u + sub;
                const unsigned step_global = ti * 24u + i_task;
                const unsigned slot = step_global & 1u;
                const event_t ev_m = slot ? EVENT_ID1 : EVENT_ID0;
                __ca__ MXCode* l = slot ? lhs1 : lhs0;
                __cb__ MXCode* r = slot ? rhs1 : rhs0;

                if (step_global >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_m);
                asc_copy_l12l0a(l, reinterpret_cast<__cbuf__ MXCode*>(x_all + i_task * AX), 0, 0, 1, TK / 32u, 1, 1);
                asc_copy_l12l0a_mx(reinterpret_cast<uint64_t>(l) / 16u,
                                   reinterpret_cast<__cbuf__ MXScale*>(xs_all + i_task * SA_SZ),
                                   0, 0, 1, TK / 64u, TK / 64u, TK / 64u);
                asc_copy_l12l0b_mx(reinterpret_cast<uint64_t>(r) / 16u,
                                   reinterpret_cast<__cbuf__ MXScale*>(cur_ws + sub * cur_sb),
                                   0, 0, cur_n16, TK / 64u, TK / 64u, TK / 64u);
                asc_copy_l12l0b(r, reinterpret_cast<__cbuf__ MXCode*>(cur_wb + sub * cur_bw),
                                0, 0, cur_n16, TK / 32u, cur_n16, cur_n16);

                if (sub == 5u && (is_tn64_all ? (q_idx < 8u) : (q_idx != 4u && q_idx < 9u))) {
                    const unsigned nxt_q = (is_tn64_all || q_idx < 4u) ? (q_idx + 4u) : (q_idx + 3u);
                    const event_t nxt_ev = is_tn64_all
                        ? ((q_sub == 0u) ? EVENT_ID1 : (q_sub == 1u) ? EVENT_ID2 : (q_sub == 2u) ? EVENT_ID3 : EVENT_ID0)
                        : ((nxt_q == 4u || nxt_q == 8u || nxt_q == 11u) ? EVENT_ID1 :
                           (nxt_q == 5u || nxt_q == 9u)                 ? EVENT_ID2 :
                           (nxt_q == 6u || nxt_q == 10u)                ? EVENT_ID3 : EVENT_ID0);
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, nxt_ev);
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, nxt_ev);
                    aic_load_quarter_v5(q_bufs[nxt_q], b_mx, local_blk, nxt_q);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, nxt_ev);
                }
                asc_sync_notify(PIPE_MTE1, PIPE_M, ev_m);

                asc_sync_wait(PIPE_MTE1, PIPE_M, ev_m);
                if (i_task != 0u) asc_sync_pipe(PIPE_M);
                asc_mmad_mx(acc, l, r, TM, TK, cur_tn, asc_unit_flag_mode::DISABLE, true, false, i_task == 0u);
                if (step_global + 2u < TotalSteps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev_m);

                if (q_sub == 0u && sub == 1u) {
                    if (ti == 1u) {
                        asc_sync_inter_wait(PIPE_S, 8);
                        asc_sync_intra_arrive(PIPE_S, 8);
                        asc_sync_intra_arrive(PIPE_S, 24);
                    } else if (ti == 2u) {
                        asc_sync_inter_wait(PIPE_S, 9);
                        asc_sync_intra_arrive(PIPE_S, kSyncWave1IntraSub0);
                        asc_sync_intra_arrive(PIPE_S, kSyncWave1IntraSub1);
                    }
                }
            }
        }

        __gm__ bfloat16_t* dst_kv = out_kv_bf16 + static_cast<uint64_t>(bank) * B * 3200ull + col_tile;
        const event_t fix_ev = (ti & 1u) ? EVENT_ID1 : EVENT_ID0;
        asc_sync_notify(PIPE_M, PIPE_FIX, fix_ev);
        asc_sync_wait(PIPE_M, PIPE_FIX, fix_ev);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm(dst_kv, acc, cur_tn, B, 3200u, TM,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                        asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, true, false, false);
        if (ti == 0u) {
            asc_sync_inter_arrive(PIPE_FIX, 8);
        } else if (ti == 1u) {
            asc_sync_inter_arrive(PIPE_FIX, 9);
        }
    }
}

} // namespace ag_input
// ZERO-`.vector.thread` Pure-DMA BF16 Split-N Wave-0 (64%: 256 cols/lane) / Wave-1 (36%: 144 cols/lane)
// 16-AIV UB_MEM MTE WKV AllGather + Assemble (reads direct PIPE_FIX F322BF16 output!) + General/Pull helpers.

namespace ag_input {

struct WkvMtePrep {
    unsigned epoch;
    unsigned status;
};

// 5/11 Split-N for B <= 6: 5 lanes (`416*4 + 384 = 2048` cols) hidden under Wave 2, 11 lanes (`112*6 + 96*5 = 1152` cols, -22.2% tail!)
__aicore__ inline void wkv_3200_lane_slice_3w(unsigned lane, unsigned B,
                                              unsigned& col_off, unsigned& my_cols, unsigned& wave_id) {
    (void)B;
    if (lane < 4u)       { wave_id = 0u; col_off = lane * 208u;                my_cols = 208u; }
    else if (lane == 4u) { wave_id = 0u; col_off = 832u;                       my_cols = 192u; }
    else if (lane < 9u)  { wave_id = 1u; col_off = 1024u + (lane - 5u) * 208u; my_cols = 208u; }
    else if (lane == 9u) { wave_id = 1u; col_off = 1856u;                      my_cols = 192u; }
    else                 { wave_id = 2u; col_off = 2048u + (lane - 10u) * 192u; my_cols = 192u; }
}

// Pre-load `seen` (`32B`) + pre-stage `stamp` in UB while AIC is busy computing WKV Cube (`0.00 us` exposed!)
__aicore__ inline WkvMtePrep aiv_wkv_mte_prep_lane(unsigned lane, unsigned rank, __gm__ uint32_t** windows) {
    const unsigned base = lane * (2u * kTableWords);
    __gm__ uint32_t* self = windows[rank] + base + rank * kSlotWords;
    __ubuf__ bfloat16_t* peers_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(0));
    __ubuf__ uint32_t* seen = reinterpret_cast<__ubuf__ uint32_t*>(peers_bf16 + kWorld * kPeerStrideBf16);
    __ubuf__ uint32_t* stamp = seen + kTableWords;

    asc_copy_gm2ub_align(seen, self, 32u);
    AG_IN_FENCE(PIPE_MTE2, PIPE_S);
    const unsigned old = seen[0];
    const unsigned status = seen[1];
    const unsigned epoch = status ? old : (old + 1u);
    stamp[0] = epoch;
    for (unsigned j = 1u; j < kSlotWords; ++j) stamp[j] = 0u;
    AG_IN_FENCE(PIPE_S, PIPE_MTE3);
    return {epoch, status};
}

// Hardware 2D-Strided Pure-DMA BF16 MTE WKV AllGather + Assemble (108 scalar DMAs -> 9 hardware 2D DMAs!)
__aicore__ inline void aiv_wkv_mte_exec_lane(
        __gm__ bfloat16_t* kv_bf16, __gm__ bfloat16_t* out_assembled,
        unsigned lane, unsigned col_off, unsigned my_col_elems,
        unsigned B, unsigned r_local, unsigned rank, __gm__ uint32_t** windows, WkvMtePrep prep) {
    constexpr auto ld_mode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto st_mode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const unsigned rows_2b = 2u * B;
    const unsigned base = lane * (2u * kTableWords);
    __gm__ uint32_t* self = windows[rank] + base + rank * kSlotWords;
    const unsigned my_col_bytes = my_col_elems << 1;
    const unsigned total_my_bytes = rows_2b * my_col_bytes;
    const uint64_t kv_row_pitch = static_cast<uint64_t>(r_local) * sizeof(bfloat16_t);
    const uint64_t out_row_pitch = static_cast<uint64_t>(kWorld * r_local) * sizeof(bfloat16_t);

    __ubuf__ bfloat16_t* peers_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(asc_get_phy_buf_addr(0));
    __ubuf__ uint32_t* seen = reinterpret_cast<__ubuf__ uint32_t*>(peers_bf16 + kWorld * kPeerStrideBf16);
    __ubuf__ uint32_t* stamp = seen + kTableWords;
    __ubuf__ bfloat16_t* my_slot = peers_bf16 + rank * kPeerStrideBf16;

    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));

    const unsigned epoch = prep.epoch;
    unsigned status = prep.status;
    const unsigned ebank = epoch & 1u;
    const unsigned inbox = base + ebank * kTableWords;
    const unsigned offset = kFlagsWords + (ebank * kLanes + lane) * kSliceWords;

    if (!status) {
        if (my_col_bytes > 0u) {
            asc_copy_gm2ub_align(my_slot, kv_bf16 + col_off, rows_2b, my_col_bytes, 0, 0, false,
                                 ld_mode, kv_row_pitch, my_col_bytes);
            AG_IN_FENCE(PIPE_MTE2, PIPE_MTE3);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + offset),
                                 my_slot, total_my_bytes);
            AG_IN_FENCE(PIPE_MTE3, PIPE_S);
            AG_IN_FENCE(PIPE_S, PIPE_MTE3);
        }
        asc_copy_ub2gm_align(windows[rank] + base + rank * kSlotWords, stamp, 32u);
        for (unsigned k = 0u; k < kWorld - 1u; ++k) {
            asc_copy_ub2gm_align(windows[(rank + 1u + k) & 7u] + inbox + rank * kSlotWords, stamp, 32u);
        }
        if (my_col_bytes > 0u) {
            asc_copy_ub2gm_align(out_assembled + static_cast<uint64_t>(rank) * r_local + col_off,
                                 my_slot, rows_2b, my_col_bytes, st_mode, out_row_pitch, my_col_bytes);
        }
        AG_IN_FENCE(PIPE_MTE3, PIPE_MTE2);
        unsigned missing = 0u;
        for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
            asc_copy_gm2ub_align(seen, windows[rank] + inbox, kTableWords * sizeof(uint32_t));
            AG_IN_FENCE(PIPE_MTE2, PIPE_S);
            missing = 0u;
            for (unsigned s = 0u; s < kWorld; ++s) {
                if (s != rank) missing |= unsigned(seen[s * kSlotWords] != epoch) << s;
            }
            AG_IN_FENCE(PIPE_S, PIPE_MTE2);
            if (!missing) break;
        }
        if (missing) status = 0x7fc00100U | missing;
    }

    if (status) {
        stamp[1] = status;
        AG_IN_FENCE(PIPE_S, PIPE_MTE3);
        asc_copy_ub2gm_align(self, stamp, 32u);
        if (lane == 0u || lane == 8u) {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint32_t*>(out_assembled), stamp, 32u);
        }
    } else if (my_col_bytes > 0u) {
        for (unsigned k = 0u; k < kWorld - 1u; ++k) {
            const unsigned s = (rank + 1u + k) & 7u;
            asc_copy_gm2ub_align(peers_bf16 + s * kPeerStrideBf16,
                                 reinterpret_cast<__gm__ bfloat16_t*>(windows[s] + offset),
                                 total_my_bytes);
            if (k == 1u) asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            else if (k == 3u) asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            else if (k == 6u) asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
        }
        for (unsigned k = 0u; k < kWorld - 1u; ++k) {
            if (k == 0u) asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            else if (k == 2u) asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            else if (k == 4u) asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
            const unsigned s = (rank + 1u + k) & 7u;
            asc_copy_ub2gm_align(out_assembled + static_cast<uint64_t>(s) * r_local + col_off,
                                 peers_bf16 + s * kPeerStrideBf16,
                                 rows_2b, my_col_bytes, st_mode, out_row_pitch, my_col_bytes);
        }
    }

    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(saved_ctrl);
}

} // namespace ag_input
// 64-AIV Pure-SIMD (`lut` + `exp` on PIPE_V) Owner-Only Gather + 16-AIV Pure-DMA MTE `gather_inputs` (for `return_extras=True`).
// 54-AIV Parallel 4-Gram Modular Engram Hash:
// - `hist_out_gm` DSB_DDR deferred AFTER `hashes_ws` PIPE_MTE3 store (0 stall on `limbs_gm` load!)
// - Single batched 4-way `table_gm` DMA wait + hoisted single 63-bit integer `full63` (8 modulos/AIV!)

namespace ag_input {

// SGLang-native 16-AIV Fused 4-Gram Hash + Engram MXFP8 passthrough gather + MTE exchange!
// Eliminates all 45 PyTorch EngramHasher kernels (including 29.5us Cummax) while overlapping 100% with AIC WKV preload!
__aicore__ __attribute__((noinline)) void aiv_fused_hash_gather_mte_pack_mx8_sgl_16aiv(
        __gm__ uint8_t* ids_gm, __gm__ int64_t* pos_gm,
        __gm__ uint8_t* req_slot_gm, __gm__ int32_t* history_gm,
        __gm__ int64_t* token_map_gm, __gm__ int64_t* mult_gm,
        __gm__ int64_t* primes_gm, __gm__ int64_t* offsets_gm,
        __gm__ uint8_t* t0_gm, __gm__ uint8_t* s0_gm,
        __gm__ uint8_t* t1_gm, __gm__ uint8_t* s1_gm,
        __gm__ int32_t* g0_bounds_gm, __gm__ int32_t* g1_bounds_gm,
        __gm__ uint8_t* a0, __gm__ uint8_t* sa0,
        __gm__ uint8_t* a1, __gm__ uint8_t* sa1,
        __gm__ bfloat16_t* err_out,
        unsigned rows, unsigned rank,
        int64_t pad_id, int64_t image_token_id, int64_t mm_pad_shift,
        unsigned vocab_size, unsigned flags,
        __gm__ uint32_t** windows, unsigned pid) {
    if (pid >= kLanes) return;
    constexpr auto st_mode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const unsigned lane = pid;
    const unsigned base = lane * (2u * kTableWords);
    __gm__ uint32_t* self = windows[rank] + base + rank * kSlotWords;

    const unsigned lane_layer = lane >> 3;
    const unsigned kt_base = (lane & 7u) * 3u;
    __gm__ uint8_t* a_bank = lane_layer ? a1 : a0;
    __gm__ uint8_t* sa_bank = lane_layer ? sa1 : sa0;
    __gm__ uint8_t* t_gm = lane_layer ? t1_gm : t0_gm;
    __gm__ uint8_t* s_gm = lane_layer ? s1_gm : s0_gm;
    __gm__ int32_t* b_gm = lane_layer ? g1_bounds_gm : g0_bounds_gm;
    const unsigned my_ejobs = 3u * rows;
    const bool ids_is_i32 = (flags & 1u) != 0u;
    const bool slot_is_i32 = (flags & 2u) != 0u;

    __ubuf__ uint8_t* peers_u8   = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0)); // 92,160 B
    __ubuf__ uint8_t* zero_u8    = peers_u8 + kWorld * kSliceBytes;                              // 512 B
    __ubuf__ uint64_t* sa_384_ub = reinterpret_cast<__ubuf__ uint64_t*>(zero_u8 + 512u);         // 384 B
    __ubuf__ int32_t* bounds_ub  = reinterpret_cast<__ubuf__ int32_t*>(sa_384_ub + 48u);         // 64 B
    __ubuf__ uint32_t* seen      = reinterpret_cast<__ubuf__ uint32_t*>(bounds_ub + 16u);        // 256 B
    __ubuf__ uint32_t* stamp     = seen + kTableWords;                                           // 32 B
    __ubuf__ int64_t* tmp4_ub    = reinterpret_cast<__ubuf__ int64_t*>(stamp + 8u);              // 32 B
    __ubuf__ int64_t* mult_ub    = tmp4_ub + 4u;                                                 // 32 B
    __ubuf__ int64_t* pr_ub      = mult_ub + 4u;                                                 // 256 B (24*8=192B)
    __ubuf__ int64_t* off_ub     = pr_ub + 32u;                                                  // 256 B

    asc_copy_gm2ub_align(seen, self, 32u);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(bounds_ub),
                         reinterpret_cast<__gm__ uint32_t*>(b_gm), 64u);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(mult_ub),
                         reinterpret_cast<__gm__ uint32_t*>(mult_gm + lane_layer * 4u), 32u);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(pr_ub),
                         reinterpret_cast<__gm__ uint32_t*>(primes_gm + lane_layer * 24u), 192u);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(off_ub),
                         reinterpret_cast<__gm__ uint32_t*>(offsets_gm + lane_layer * 24u), 192u);
    AG_IN_FENCE(PIPE_MTE2, PIPE_S);

    int32_t bounds_stk[kWorld + 1u];
    for (unsigned r = 0u; r <= kWorld; ++r) bounds_stk[r] = bounds_ub[r];
    const int64_t max_r = static_cast<int64_t>(bounds_stk[kWorld]);
    int64_t mult_stk[4];
    for (unsigned m = 0u; m < 4u; ++m) mult_stk[m] = mult_ub[m];
    int64_t pr_stk[3], off_stk[3];
    for (unsigned lk = 0u; lk < 3u; ++lk) {
        pr_stk[lk] = pr_ub[kt_base + lk];
        off_stk[lk] = off_ub[kt_base + lk];
    }

    // Scalar reads of tiny dynamic inputs (req_slot, history[req_slot][0..2], ids[0..rows-1], pos[0..rows-1])
    dcci_range(req_slot_gm, 8u);
    dcci_range(ids_gm, static_cast<uint64_t>(rows) * (ids_is_i32 ? 4ull : 8ull));
    dcci_range(pos_gm, static_cast<uint64_t>(rows) * sizeof(int64_t));
    const int64_t req_slot = slot_is_i32
        ? static_cast<int64_t>(reinterpret_cast<__gm__ int32_t*>(req_slot_gm)[0])
        : reinterpret_cast<__gm__ int64_t*>(req_slot_gm)[0];
    __gm__ int32_t* h_row = history_gm + req_slot * 3LL;
    dcci_range(h_row, 16u);

    int64_t win_tok[12];
    bool is_img[12];
    int64_t tok_comp[12];
    int64_t pos_stk[9];
    for (unsigned k = 0u; k < 3u; ++k) win_tok[k] = static_cast<int64_t>(h_row[k]);
    for (unsigned t = 0u; t < rows; ++t) {
        win_tok[3u + t] = ids_is_i32
            ? static_cast<int64_t>(reinterpret_cast<__gm__ int32_t*>(ids_gm)[t])
            : reinterpret_cast<__gm__ int64_t*>(ids_gm)[t];
        pos_stk[t] = pos_gm[t];
    }
    const unsigned n_win = 3u + rows;
    for (unsigned k = 0u; k < n_win; ++k) {
        int64_t tk = win_tok[k];
        if (image_token_id >= 0 && tk >= mm_pad_shift) tk = image_token_id;
        is_img[k] = (image_token_id >= 0 && tk == image_token_id);
        if (tk >= 0 && tk < static_cast<int64_t>(vocab_size)) {
            const uint64_t u = static_cast<uint64_t>(tk);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(tmp4_ub),
                                 reinterpret_cast<__gm__ uint32_t*>(token_map_gm + (u & ~3ull)), 32u);
            AG_IN_FENCE(PIPE_MTE2, PIPE_S);
            tok_comp[k] = tmp4_ub[u & 3ull];
            AG_IN_FENCE(PIPE_S, PIPE_MTE2);
        } else {
            tok_comp[k] = pad_id;
        }
    }

    // Compute exact SGLang 2/3/4-gram hashes for this lane's 3 columns (kt_base..kt_base+2)
    uint8_t loc_meta[28];
    int32_t loc_local[28];
    uint16_t loc_boff[28];
    unsigned w_bytes[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    bool any_oob = false;

    for (unsigned pos = 0u; pos < rows; ++pos) {
        bool blk_so_far = false;
        int64_t c[4];
        for (unsigned s = 0u; s < 4u; ++s) {
            const unsigned widx = 3u + pos - s;
            if (pos_stk[pos] < static_cast<int64_t>(s) || is_img[widx]) blk_so_far = true;
            c[s] = blk_so_far ? pad_id : tok_comp[widx];
        }
        const int64_t p0 = c[0] * mult_stk[0];
        const int64_t r1 = p0 ^ (c[1] * mult_stk[1]);
        const int64_t r2 = r1 ^ (c[2] * mult_stk[2]);
        const int64_t r3 = r2 ^ (c[3] * mult_stk[3]);
        const int64_t r_arr[3] = {r1, r2, r3};

        for (unsigned lk = 0u; lk < 3u; ++lk) {
            const unsigned kt = kt_base + lk;
            const unsigned ng = kt >> 3;
            const int64_t rid = static_cast<int64_t>(
                static_cast<uint64_t>(r_arr[ng]) % static_cast<uint64_t>(pr_stk[lk])) + off_stk[lk];
            const unsigned loc_j = lk * rows + pos;
            uint8_t enc = 0xffu;
            int32_t loc = 0;
            if (rid >= 0 && rid < max_r) {
                const int32_t r32 = static_cast<int32_t>(rid);
                unsigned cand = lane & 7u;
                if (!(r32 >= bounds_stk[cand] && r32 < bounds_stk[cand + 1u])) {
                    cand = kWorld;
                    for (unsigned r = 0u; r < kWorld; ++r) {
                        if (r32 >= bounds_stk[r] && r32 < bounds_stk[r + 1u]) {
                            cand = r;
                            break;
                        }
                    }
                }
                if (cand < kWorld) {
                    loc = r32 - bounds_stk[cand];
                    const unsigned q2 = static_cast<unsigned>(loc) & 3u;
                    enc = static_cast<uint8_t>((q2 << 4) | cand);
                }
            }
            if (enc == 0xffu) any_oob = true;
            loc_meta[loc_j] = enc;
            loc_local[loc_j] = loc;
        }
    }

    uint64_t sa_stk[48];
    for (unsigned u = 0u; u < 48u; ++u) sa_stk[u] = 0x7f7f7f7f7f7f7f7fULL;
    uint16_t* sa_u16 = reinterpret_cast<uint16_t*>(sa_stk);

    if (any_oob) {
        vf_zero_u32_words(reinterpret_cast<__ubuf__ uint32_t*>(zero_u8), 2u);
        AG_IN_FENCE(PIPE_V, PIPE_MTE3);
    }

    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
    unsigned cur_epoch = seen[0], status = seen[1];
    __ubuf__ uint8_t* my_slot_u8 = peers_u8 + rank * kSliceBytes;

    for (unsigned loc_j = 0u; loc_j < my_ejobs; ++loc_j) {
        const uint8_t raw_m = loc_meta[loc_j];
        if (raw_m != 0xffu) {
            const unsigned ow = raw_m & 7u;
            const unsigned boff = w_bytes[ow];
            w_bytes[ow] = boff + 288u;
            loc_boff[loc_j] = static_cast<uint16_t>(boff);
            if (!status && ow == rank) {
                const uint64_t local = static_cast<uint64_t>(loc_local[loc_j]);
                asc_copy_gm2ub_align(my_slot_u8 + boff, t_gm + local * 256ull, 256u);
                asc_copy_gm2ub_align(my_slot_u8 + boff + 256u, s_gm + ((local * 8ull) & ~31ull), 32u);
            }
        }
    }
    if (!status && w_bytes[rank] > 0u) AG_IN_FENCE(PIPE_MTE2, PIPE_MTE3);

    const unsigned epoch = status ? cur_epoch : (cur_epoch + 1u);
    const unsigned bank = epoch & 1u;
    const unsigned inbox = base + bank * kTableWords;
    const unsigned offset = kFlagsWords + (bank * kLanes + lane) * kSliceWords;
    stamp[0] = epoch;
    for (unsigned k = 1u; k < kSlotWords; ++k) stamp[k] = 0u;

    if (!status) {
        AG_IN_FENCE(PIPE_S, PIPE_MTE3);
        if (w_bytes[rank] > 0u) {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(windows[rank] + offset), my_slot_u8, w_bytes[rank]);
            AG_IN_FENCE(PIPE_MTE3, PIPE_S);
            AG_IN_FENCE(PIPE_S, PIPE_MTE3);
        }
        asc_copy_ub2gm_align(windows[rank] + base + rank * kSlotWords, stamp, 32u);
        for (unsigned k = 0u; k < kWorld - 1u; ++k) {
            asc_copy_ub2gm_align(windows[(rank + 1u + k) & 7u] + inbox + rank * kSlotWords, stamp, 32u);
        }
        AG_IN_FENCE(PIPE_MTE3, PIPE_MTE2);
        unsigned missing = 0u;
        for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
            asc_copy_gm2ub_align(seen, windows[rank] + inbox, kTableWords * sizeof(uint32_t));
            AG_IN_FENCE(PIPE_MTE2, PIPE_S);
            missing = 0u;
            for (unsigned s = 0u; s < kWorld; ++s) {
                if (s != rank) missing |= unsigned(seen[s * kSlotWords] != epoch) << s;
            }
            AG_IN_FENCE(PIPE_S, PIPE_MTE2);
            if (!missing) break;
        }
        if (missing) status = 0x7fc00100U | missing;
    }
    if (status) {
        stamp[1] = status;
        AG_IN_FENCE(PIPE_S, PIPE_MTE3);
        asc_copy_ub2gm_align(self, stamp, 32u);
        if (lane == 0u) asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint32_t*>(err_out), stamp, 32u);
    } else {
        bool pulled_any = false;
        for (unsigned k = 0u; k < kWorld - 1u; ++k) {
            const unsigned s = (rank + 1u + k) & 7u;
            if (w_bytes[s] > 0u) {
                asc_copy_gm2ub_align(peers_u8 + s * kSliceBytes,
                                     reinterpret_cast<__gm__ uint8_t*>(windows[s] + offset), w_bytes[s]);
                pulled_any = true;
            }
        }
        if (pulled_any) {
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID1);
        }
        for (unsigned loc_j = 0u; loc_j < my_ejobs; ++loc_j) {
            const uint8_t raw_m = loc_meta[loc_j];
            __ubuf__ uint8_t* src_pkt = (raw_m != 0xffu)
                ? (peers_u8 + (raw_m & 7u) * kSliceBytes + static_cast<unsigned>(loc_boff[loc_j]))
                : zero_u8;
            const unsigned lk = loc_j / rows;
            const unsigned pos = loc_j % rows;
            const unsigned kt = kt_base + lk;
            asc_copy_ub2gm_align(a_bank + kt * 4096u + pos * 32u, src_pkt, 8, 32, st_mode, 512, 32);
            if (raw_m != 0xffu) {
                const unsigned q2 = (raw_m >> 4) & 3u;
                const uint64_t sc64 = reinterpret_cast<__ubuf__ uint64_t*>(src_pkt + 256u)[q2];
                sa_u16[lk * 64u +  0u + pos] = static_cast<uint16_t>(sc64);
                sa_u16[lk * 64u + 16u + pos] = static_cast<uint16_t>(sc64 >> 16);
                sa_u16[lk * 64u + 32u + pos] = static_cast<uint16_t>(sc64 >> 32);
                sa_u16[lk * 64u + 48u + pos] = static_cast<uint16_t>(sc64 >> 48);
            }
        }
        for (unsigned u = 0u; u < 48u; ++u) sa_384_ub[u] = sa_stk[u];
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
        asc_copy_ub2gm_align(sa_bank + kt_base * 128u, reinterpret_cast<__ubuf__ uint8_t*>(sa_384_ub), 384u);
    }

    asc_sync_pipe(PIPE_ALL);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    asc_set_ctrl(saved_ctrl);
}

} // namespace ag_input

namespace ag_input {

// KERNEL 6: SGLang-native Fused 4-Gram Hash + L1+L14 Engram Gather + MXFP8 WKV + MTE AllGather
__aicore__ inline void ag_input_engram_sgl_hash_mte_body(
        unsigned blk, unsigned sub,
        __gm__ uint8_t* ids_gm, __gm__ int64_t* pos_gm,
        __gm__ uint8_t* req_slot_gm, __gm__ int32_t* history_gm,
        __gm__ int64_t* token_map_gm, __gm__ int64_t* mult_gm,
        __gm__ int64_t* primes_gm, __gm__ int64_t* offsets_gm,
        __gm__ uint8_t* t0_gm, __gm__ uint8_t* s0_gm,
        __gm__ uint8_t* t1_gm, __gm__ uint8_t* s1_gm,
        __gm__ uint8_t* b0, __gm__ uint8_t* b1,
        __gm__ int32_t* g0_bounds_gm, __gm__ int32_t* g1_bounds_gm,
        __gm__ bfloat16_t* out_assembled, __gm__ uint8_t* ws,
        unsigned rows, unsigned rank,
        int64_t pad_id, int64_t image_token_id, int64_t mm_pad_shift,
        unsigned vocab_size, unsigned flags,
        __gm__ uint32_t* w0, __gm__ uint32_t* w1, __gm__ uint32_t* w2, __gm__ uint32_t* w3,
        __gm__ uint32_t* w4, __gm__ uint32_t* w5, __gm__ uint32_t* w6, __gm__ uint32_t* w7) {
    const unsigned pid = (sub << 5) | ((blk & 1u) << 4) | (blk >> 1);

    __gm__ uint8_t* a0 = ws + WS_A0_MX, *sa0 = ws + WS_SA0_MX;
    __gm__ uint8_t* a1 = ws + WS_A1_MX, *sa1 = ws + WS_SA1_MX;
    __gm__ bfloat16_t* kv_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(ws + WS_PART);
    __gm__ uint32_t* windows[kWorld] = {w0, w1, w2, w3, w4, w5, w6, w7};

    if ASC_IS_AIC {
        aic_preload_wkv_3200x6144_q4(b0, b1, blk);
    }
    if ASC_IS_AIV {
        aiv_fused_hash_gather_mte_pack_mx8_sgl_16aiv(
            ids_gm, pos_gm, req_slot_gm, history_gm,
            token_map_gm, mult_gm, primes_gm, offsets_gm,
            t0_gm, s0_gm, t1_gm, s1_gm, g0_bounds_gm, g1_bounds_gm,
            a0, sa0, a1, sa1, out_assembled,
            rows, rank, pad_id, image_token_id, mm_pad_shift, vocab_size, flags, windows, pid);
    }
    aiv_barrier_keep_aic_mte2();

    WkvMtePrep wkv_prep = {0u, 0u};
    unsigned col_off = 0u, my_cols = 0u, wave_id = 2u;
    if ASC_IS_AIC {
        aic_stream_wkv_3200x6144_q4(a0, sa0, a1, sa1, b0, b1, kv_bf16, blk, rows);
        aic_to_aiv();
    }
    if ASC_IS_AIV {
        if (pid < 16u) {
            wkv_3200_lane_slice_3w(pid, rows, col_off, my_cols, wave_id);
            wkv_prep = aiv_wkv_mte_prep_lane(pid, rank, windows);
            asc_sync_intra_wait(PIPE_S, 8);
            if (wave_id >= 1u) asc_sync_intra_wait(PIPE_S, kSyncWave1IntraSub0);
            if (wave_id >= 2u) asc_sync_intra_wait(PIPE_S, kSyncWave2IntraSub0);
            aiv_wkv_mte_exec_lane(kv_bf16, out_assembled, pid, col_off, my_cols, rows, 3200u, rank, windows, wkv_prep);
            if (wave_id < 1u) asc_sync_intra_wait(PIPE_S, kSyncWave1IntraSub0);
            if (wave_id < 2u) asc_sync_intra_wait(PIPE_S, kSyncWave2IntraSub0);
        } else {
            asc_sync_intra_wait(PIPE_S, 8);
            asc_sync_intra_wait(PIPE_S, kSyncWave1IntraSub0);
            asc_sync_intra_wait(PIPE_S, kSyncWave2IntraSub0);
        }
    }
    asc_sync_pipe(PIPE_ALL);
}


// ============================================================================
// KERNEL 7 (Wave 4C-2): Multi-Batch (2 <= bs <= 8, T <= 64) Fused 4-Gram Hash +
// L1+L14 Engram Gather + Multi-Tile WKV MXFP8 + 50-AIV MTE64 AllGather!
// Dispatched via existing `ag_input_engram_sgl_hash_mte` when `(rows >> 16) > 1`
// (zero opcmd ABI change; shares `tpot_mte64` window epoch across all 64 lanes).
// ============================================================================

constexpr uint64_t WS_MB_A0   = 0ull;                 // 4 * 24 * 4096 = 393,216 B
constexpr uint64_t WS_MB_SA0  = 384ull * 1024ull;     // 4 * 24 * 128  = 12,288 B
constexpr uint64_t WS_MB_A1   = 400ull * 1024ull;     // 4 * 24 * 4096 = 393,216 B
constexpr uint64_t WS_MB_SA1  = 784ull * 1024ull;     // 4 * 24 * 128  = 12,288 B
constexpr uint64_t WS_MB_PART = 1024ull * 1024ull;    // 2 * 64 * 3200 * 2 = 819,200 B (< 4 MiB!)

__aicore__ inline void aiv_mte64_barrier_wave(
        unsigned rank, __gm__ uint32_t** windows, unsigned pid,
        unsigned epoch, unsigned& status,
        __ubuf__ uint32_t* seen_ub, __ubuf__ uint32_t* stamp_ub) {
    AG_IN_FENCE(PIPE_MTE3, PIPE_S);
    asc_sync_inter_arrive(PIPE_MTE3, kSyncMte64AivWave0);
    asc_sync_inter_wait(PIPE_S, kSyncMte64AivWave0);
    if (pid == 0u && !status) {
        const unsigned bank = epoch & 1u;
        const unsigned inbox = tpot_mte64::kInboxABase + (bank * 8u) * tpot_mte64::kTableWords;
        stamp_ub[0] = epoch;
        for (unsigned j = 1u; j < tpot_mte64::kSlotWords; ++j) stamp_ub[j] = 0u;
        AG_IN_FENCE(PIPE_S, PIPE_MTE3);
        for (unsigned k = 0u; k < kWorld - 1u; ++k) {
            const unsigned dst = (rank + 1u + k) & 7u;
            asc_copy_ub2gm_align(windows[dst] + inbox + rank * tpot_mte64::kSlotWords, stamp_ub, 32u);
        }
        AG_IN_FENCE(PIPE_MTE3, PIPE_MTE2);
        unsigned missing = 0u;
        for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(seen_ub),
                                 reinterpret_cast<__gm__ uint8_t*>(windows[rank] + inbox),
                                 1, tpot_mte64::kTableWords * 4u, 0, 0, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                 tpot_mte64::kTableWords * 4u, tpot_mte64::kTableWords * 4u);
            AG_IN_FENCE(PIPE_MTE2, PIPE_S);
            missing = 0u;
            for (unsigned s = 0u; s < kWorld; ++s) {
                if (s != rank) missing |= unsigned(seen_ub[s * tpot_mte64::kSlotWords] != epoch) << s;
            }
            if (!missing) break;
            AG_IN_FENCE(PIPE_S, PIPE_MTE2);
        }
        if (missing) status = 0x7fc00100U | missing;
    }
    AG_IN_FENCE(PIPE_S, PIPE_MTE3);
    asc_sync_inter_arrive(PIPE_MTE3, kSyncMte64AivWave1);
    asc_sync_inter_wait(PIPE_MTE2, kSyncMte64AivWave1);
}

__aicore__ __attribute__((noinline)) void aiv_fused_hash_gather_mte64_mb(
        __gm__ uint8_t* ids_gm, __gm__ int64_t* pos_gm,
        __gm__ uint8_t* req_slot_gm, __gm__ int32_t* history_gm,
        __gm__ int64_t* token_map_gm, __gm__ int64_t* mult_gm,
        __gm__ int64_t* primes_gm, __gm__ int64_t* offsets_gm,
        __gm__ uint8_t* t0_gm, __gm__ uint8_t* s0_gm,
        __gm__ uint8_t* t1_gm, __gm__ uint8_t* s1_gm,
        __gm__ int32_t* g0_bounds_gm, __gm__ int32_t* g1_bounds_gm,
        __gm__ uint8_t* a0, __gm__ uint8_t* sa0,
        __gm__ uint8_t* a1, __gm__ uint8_t* sa1,
        unsigned bs, unsigned n_tok, unsigned rank,
        int64_t pad_id, int64_t image_token_id, int64_t mm_pad_shift,
        unsigned vocab_size, unsigned flags,
        __gm__ uint32_t** windows, unsigned pid,
        unsigned& cur_epoch_io, unsigned& status_io) {
    constexpr auto st_mode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr unsigned kWaveRows = 24u;
    constexpr unsigned kPeerStride = 7168u; // >= 24 * 288 = 6,912 B (256B aligned)
    const unsigned T = bs * n_tok;
    const unsigned m_tiles = (T + 15u) >> 4;
    const unsigned num_waves = (T + kWaveRows - 1u) / kWaveRows;
    const bool ids_is_i32 = (flags & 1u) != 0u;
    const bool slot_is_i32 = (flags & 2u) != 0u;
    const bool active = (pid < 48u);

    __ubuf__ uint8_t* peers_u8   = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0)); // 8 * 7,168 = 57,344 B
    __ubuf__ uint8_t* zero_u8    = peers_u8 + kWorld * kPeerStride;                              // 512 B
    __ubuf__ uint64_t* sa_ub     = reinterpret_cast<__ubuf__ uint64_t*>(zero_u8 + 512u);         // 4 * 128 = 512 B
    __ubuf__ int32_t* bounds_ub  = reinterpret_cast<__ubuf__ int32_t*>(sa_ub + 64u);             // 64 B
    __ubuf__ uint32_t* seen      = reinterpret_cast<__ubuf__ uint32_t*>(bounds_ub + 16u);        // 256 B
    __ubuf__ uint32_t* stamp     = seen + tpot_mte64::kTableWords;                               // 32 B
    __ubuf__ int64_t* tmp4_ub    = reinterpret_cast<__ubuf__ int64_t*>(stamp + 8u);              // 32 B
    __ubuf__ int64_t* mult_ub    = tmp4_ub + 4u;                                                 // 32 B
    __ubuf__ int64_t* pr_ub      = mult_ub + 4u;                                                 // 256 B
    __ubuf__ int64_t* off_ub     = pr_ub + 32u;                                                  // 256 B

    __gm__ uint32_t* self_lane = windows[rank] + tpot_mte64::kSelfBase + pid * tpot_mte64::kSlotWords;
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(seen),
                         reinterpret_cast<__gm__ uint8_t*>(self_lane),
                         1, 32u, 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, 32u, 32u);

    const unsigned lane_layer = active ? (pid / 24u) : 0u;
    const unsigned kt = active ? (pid - lane_layer * 24u) : 0u;
    __gm__ uint8_t* a_bank  = lane_layer ? a1 : a0;
    __gm__ uint8_t* sa_bank = lane_layer ? sa1 : sa0;
    __gm__ uint8_t* t_gm    = lane_layer ? t1_gm : t0_gm;
    __gm__ uint8_t* s_gm    = lane_layer ? s1_gm : s0_gm;
    __gm__ int32_t* b_gm    = lane_layer ? g1_bounds_gm : g0_bounds_gm;

    if (active) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(bounds_ub),
                             reinterpret_cast<__gm__ uint32_t*>(b_gm), 64u);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(mult_ub),
                             reinterpret_cast<__gm__ uint32_t*>(mult_gm + lane_layer * 4u), 32u);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(pr_ub),
                             reinterpret_cast<__gm__ uint32_t*>(primes_gm + lane_layer * 24u), 192u);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(off_ub),
                             reinterpret_cast<__gm__ uint32_t*>(offsets_gm + lane_layer * 24u), 192u);
    }
    AG_IN_FENCE(PIPE_MTE2, PIPE_S);

    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
    unsigned cur_epoch = seen[0];
    unsigned status = seen[1];

    uint8_t loc_meta[64];
    int32_t loc_local[64];
    uint16_t loc_boff[64];
    uint64_t sa_stk[4u * 16u]; // 4 m_tiles * 128 B = 512 B
    bool need_zero = ((T & 15u) != 0u);

    if (active) {
        int32_t bounds_stk[kWorld + 1u];
        for (unsigned r = 0u; r <= kWorld; ++r) bounds_stk[r] = bounds_ub[r];
        const int64_t max_r = static_cast<int64_t>(bounds_stk[kWorld]);
        int64_t mult_stk[4];
        for (unsigned m = 0u; m < 4u; ++m) mult_stk[m] = mult_ub[m];
        const int64_t pr_k = pr_ub[kt];
        const int64_t off_k = off_ub[kt];
        const unsigned ng = kt >> 3;

        dcci_no_dsb(req_slot_gm, static_cast<uint64_t>(bs) * (slot_is_i32 ? 4ull : 8ull));
        dcci_no_dsb(ids_gm, static_cast<uint64_t>(T) * (ids_is_i32 ? 4ull : 8ull));
        dcci_no_dsb(pos_gm, static_cast<uint64_t>(T) * sizeof(int64_t));
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

        for (unsigned u = 0u; u < m_tiles * 16u; ++u) sa_stk[u] = 0x7f7f7f7f7f7f7f7fULL;

        // W8c-3c: Batch ALL bs history dccis into 1 DSB_DDR AND ALL <=96 token_map_gm DMAs into 1 MTE2->S fence!
        int64_t req_slots[8];
        for (unsigned bi = 0u; bi < bs; ++bi) {
            req_slots[bi] = slot_is_i32
                ? static_cast<int64_t>(reinterpret_cast<__gm__ int32_t*>(req_slot_gm)[bi])
                : reinterpret_cast<__gm__ int64_t*>(req_slot_gm)[bi];
            dcci_no_dsb(history_gm + req_slots[bi] * 3LL, 16u);
        }
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

        const unsigned n_win = 3u + n_tok;
        __ubuf__ int64_t* tok_map_ub = reinterpret_cast<__ubuf__ int64_t*>(peers_u8); // <= 96 * 32B = 3,072 B (free before wave loop!)
        uint8_t tok_lane_all[96];
        bool is_img_all[96];
        bool any_map_dma = false;
        for (unsigned bi = 0u; bi < bs; ++bi) {
            __gm__ int32_t* h_row = history_gm + req_slots[bi] * 3LL;
            const unsigned tok_base = bi * n_tok;
            const unsigned win_base = bi * n_win;
            for (unsigned k = 0u; k < n_win; ++k) {
                int64_t tk = (k < 3u)
                    ? static_cast<int64_t>(h_row[k])
                    : (ids_is_i32
                           ? static_cast<int64_t>(reinterpret_cast<__gm__ int32_t*>(ids_gm)[tok_base + k - 3u])
                           : reinterpret_cast<__gm__ int64_t*>(ids_gm)[tok_base + k - 3u]);
                if (image_token_id >= 0 && tk >= mm_pad_shift) tk = image_token_id;
                is_img_all[win_base + k] = (image_token_id >= 0 && tk == image_token_id);
                if (tk >= 0 && tk < static_cast<int64_t>(vocab_size)) {
                    const uint64_t u = static_cast<uint64_t>(tk);
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint32_t*>(tok_map_ub + (win_base + k) * 4u),
                                         reinterpret_cast<__gm__ uint32_t*>(token_map_gm + (u & ~3ull)), 32u);
                    tok_lane_all[win_base + k] = static_cast<uint8_t>(u & 3ull);
                    any_map_dma = true;
                } else {
                    tok_lane_all[win_base + k] = 0xffu;
                }
            }
        }
        if (any_map_dma) {
            AG_IN_FENCE(PIPE_MTE2, PIPE_S);
        }

        for (unsigned bi = 0u; bi < bs; ++bi) {
            int64_t tok_comp[12];
            int64_t pos_b[8];
            const unsigned tok_base = bi * n_tok;
            const unsigned win_base = bi * n_win;
            for (unsigned k = 0u; k < n_win; ++k) {
                const uint8_t ln = tok_lane_all[win_base + k];
                tok_comp[k] = (ln < 4u) ? tok_map_ub[(win_base + k) * 4u + ln] : pad_id;
            }
            for (unsigned t = 0u; t < n_tok; ++t) pos_b[t] = pos_gm[tok_base + t];

            for (unsigned t = 0u; t < n_tok; ++t) {
                bool blk_so_far = false;
                int64_t c[4];
                for (unsigned s = 0u; s < 4u; ++s) {
                    const unsigned widx = 3u + t - s;
                    if (pos_b[t] < static_cast<int64_t>(s) || is_img_all[win_base + widx]) blk_so_far = true;
                    c[s] = blk_so_far ? pad_id : tok_comp[widx];
                }
                const int64_t p0 = c[0] * mult_stk[0];
                const int64_t r1 = p0 ^ (c[1] * mult_stk[1]);
                const int64_t r2 = r1 ^ (c[2] * mult_stk[2]);
                const int64_t r3 = r2 ^ (c[3] * mult_stk[3]);
                const int64_t r_val = (ng == 0u) ? r1 : ((ng == 1u) ? r2 : r3);
                const int64_t rid = static_cast<int64_t>(
                    static_cast<uint64_t>(r_val) % static_cast<uint64_t>(pr_k)) + off_k;

                uint8_t enc = 0xffu;
                int32_t loc = 0;
                if (rid >= 0 && rid < max_r) {
                    const int32_t r32 = static_cast<int32_t>(rid);
                    for (unsigned r = 0u; r < kWorld; ++r) {
                        if (r32 >= bounds_stk[r] && r32 < bounds_stk[r + 1u]) {
                            loc = r32 - bounds_stk[r];
                            const unsigned q2 = static_cast<unsigned>(loc) & 3u;
                            enc = static_cast<uint8_t>((q2 << 4) | r);
                            break;
                        }
                    }
                }
                if (enc == 0xffu) need_zero = true;
                loc_meta[tok_base + t] = enc;
                loc_local[tok_base + t] = loc;
            }
        }
        if (any_map_dma) {
            AG_IN_FENCE(PIPE_S, PIPE_MTE2);
        }
        if (need_zero) {
            vf_zero_u32_words(reinterpret_cast<__ubuf__ uint32_t*>(zero_u8), 2u);
            AG_IN_FENCE(PIPE_V, PIPE_MTE3);
        }
    }

    uint16_t* sa_u16 = reinterpret_cast<uint16_t*>(sa_stk);
    __ubuf__ uint8_t* my_slot_u8 = peers_u8 + rank * kPeerStride;

    for (unsigned w = 0u; w < num_waves; ++w) {
        const unsigned r_beg = w * kWaveRows;
        const unsigned r_end = ((r_beg + kWaveRows) < T) ? (r_beg + kWaveRows) : T;
        const unsigned epoch = status ? cur_epoch : (cur_epoch + 1u);
        cur_epoch = epoch;
        const unsigned bank = epoch & 1u;
        const unsigned pay_off = tpot_mte64::kPayABase + (bank * tpot_mte64::kLanes + pid) * tpot_mte64::kSliceWords;

        unsigned w_bytes[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (active && !status) {
            for (unsigned tok = r_beg; tok < r_end; ++tok) {
                const uint8_t raw_m = loc_meta[tok];
                if (raw_m != 0xffu) {
                    const unsigned ow = raw_m & 7u;
                    const unsigned boff = w_bytes[ow];
                    w_bytes[ow] = boff + 288u;
                    loc_boff[tok] = static_cast<uint16_t>(boff);
                    if (ow == rank) {
                        const uint64_t local = static_cast<uint64_t>(loc_local[tok]);
                        asc_copy_gm2ub_align(my_slot_u8 + boff, t_gm + local * 256ull, 256u);
                        asc_copy_gm2ub_align(my_slot_u8 + boff + 256u, s_gm + ((local * 8ull) & ~31ull), 32u);
                    }
                }
            }
            if (w_bytes[rank] > 0u) {
                AG_IN_FENCE(PIPE_MTE2, PIPE_MTE3);
                asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(windows[rank] + pay_off),
                                     my_slot_u8, w_bytes[rank]);
            }
        }

        aiv_mte64_barrier_wave(rank, windows, pid, epoch, status, seen, stamp);

        if (active && !status) {
            bool pulled = false;
            for (unsigned k = 0u; k < kWorld - 1u; ++k) {
                const unsigned s = (rank + 1u + k) & 7u;
                if (w_bytes[s] > 0u) {
                    asc_copy_gm2ub_align(peers_u8 + s * kPeerStride,
                                         reinterpret_cast<__gm__ uint8_t*>(windows[s] + pay_off),
                                         1, w_bytes[s], 0, 0, false,
                                         asc_load_l2_cache_mode::NOTALLOC_KEEP, w_bytes[s], w_bytes[s]);
                    pulled = true;
                }
            }
            if (pulled) {
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID1);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID1);
            }
            for (unsigned tok = r_beg; tok < r_end; ++tok) {
                const uint8_t raw_m = loc_meta[tok];
                __ubuf__ uint8_t* src_pkt = (raw_m != 0xffu)
                    ? (peers_u8 + (raw_m & 7u) * kPeerStride + static_cast<unsigned>(loc_boff[tok]))
                    : zero_u8;
                const unsigned mt = tok >> 4;
                const unsigned r_in = tok & 15u;
                asc_copy_ub2gm_align(a_bank + (mt * 24u + kt) * 4096u + r_in * 32u,
                                     src_pkt, 8u, 32u, st_mode, 512u, 32u);
                if (raw_m != 0xffu) {
                    const unsigned q2 = (raw_m >> 4) & 3u;
                    const uint64_t sc64 = reinterpret_cast<__ubuf__ uint64_t*>(src_pkt + 256u)[q2];
                    const unsigned sb = mt * 64u + r_in;
                    sa_u16[sb +  0u] = static_cast<uint16_t>(sc64);
                    sa_u16[sb + 16u] = static_cast<uint16_t>(sc64 >> 16);
                    sa_u16[sb + 32u] = static_cast<uint16_t>(sc64 >> 32);
                    sa_u16[sb + 48u] = static_cast<uint16_t>(sc64 >> 48);
                }
            }
            if (w + 1u < num_waves) asc_sync_pipe(PIPE_ALL);
        }
    }

    if (active && !status) {
        if ((T & 15u) != 0u) {
            const unsigned last_mt = m_tiles - 1u;
            for (unsigned r_in = (T & 15u); r_in < 16u; ++r_in) {
                asc_copy_ub2gm_align(a_bank + (last_mt * 24u + kt) * 4096u + r_in * 32u,
                                     zero_u8, 8u, 32u, st_mode, 512u, 32u);
            }
        }
        for (unsigned u = 0u; u < m_tiles * 16u; ++u) sa_ub[u] = sa_stk[u];
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
        for (unsigned mt = 0u; mt < m_tiles; ++mt) {
            asc_copy_ub2gm_align(sa_bank + (mt * 24u + kt) * 128u,
                                 reinterpret_cast<__ubuf__ uint8_t*>(sa_ub + mt * 16u), 128u);
        }
    }

    cur_epoch_io = cur_epoch;
    status_io = status;
    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(saved_ctrl);
}

__aicore__ inline void aic_stream_wkv_3200x6144_q4_mb(
        __gm__ uint8_t* a0, __gm__ uint8_t* sa0,
        __gm__ uint8_t* a1, __gm__ uint8_t* sa1,
        __gm__ uint8_t* b0, __gm__ uint8_t* b1,
        __gm__ bfloat16_t* out_kv_bf16, unsigned blk, unsigned T) {
    constexpr unsigned TM = 16u, TK = 256u;
    constexpr unsigned AX = TM * TK, SA_SZ = AX / 32u, BW_MAX = 80u * TK;
    constexpr unsigned kHalfK = 3u;
    constexpr unsigned kXBankBytes = 4u * kHalfK * (AX + SA_SZ); // 49,152 + 1,536 = 50,688 B (512B aligned)
    static_assert((kXBankBytes & 511u) == 0u, "kXBankBytes must be 512B aligned");
    static_assert(2u * kXBankBytes == L1_Q4_S0, "2 half-quarter X banks must fit exactly before L1_Q4_S0");
    const unsigned m_tiles = (T + 15u) >> 4;
    constexpr unsigned total_ksteps = 72u;
    const unsigned total_msteps = 72u * m_tiles;

    const unsigned bank = blk >> 4;
    const unsigned local_blk = blk & 15u;
    __gm__ uint8_t* a_mx = bank ? a1 : a0;
    __gm__ uint8_t* sa_mx = bank ? sa1 : sa0;
    __gm__ uint8_t* b_mx = bank ? b1 : b0;

    __cbuf__ uint8_t* x_db[2] = {
        reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_V5_X)),
        reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_V5_X + kXBankBytes)),
    };
    __cbuf__ uint8_t* xs_db[2] = {
        x_db[0] + 4u * kHalfK * AX,
        x_db[1] + 4u * kHalfK * AX,
    };
    __cbuf__ uint8_t* s0 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_S0));
    __cbuf__ uint8_t* s1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_S1));
    __cbuf__ uint8_t* s2 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_S2));
    __cbuf__ uint8_t* s3 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_S3));
    __cbuf__ uint8_t* w1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_W1));
    __cbuf__ uint8_t* w2 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(L1_Q4_W2));

    __ca__ MXCode* lhs0 = reinterpret_cast<__ca__ MXCode*>(asc_get_phy_buf_addr(0));
    __ca__ MXCode* lhs1 = reinterpret_cast<__ca__ MXCode*>(asc_get_phy_buf_addr(AX));
    __cb__ MXCode* rhs0 = reinterpret_cast<__cb__ MXCode*>(asc_get_phy_buf_addr(0));
    __cb__ MXCode* rhs1 = reinterpret_cast<__cb__ MXCode*>(asc_get_phy_buf_addr(BW_MAX));

    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    // Wave-14D #6: 2-bank half-quarter X double-buffering (EVENT_ID4/EVENT_ID5) inside [0..101,376)
    // prefetches next quarter's X BEFORE queuing 101-127 KiB weight loads on PIPE_MTE2!
    auto issue_x_half = [&](unsigned hidx) __aicore__ {
        const unsigned xb = hidx & 1u;
        const event_t xev = xb ? EVENT_ID5 : EVENT_ID4;
        const unsigned k_off = (hidx & 7u) * kHalfK; // (q_sub * 2 + h) * 3 in {0,3,6,9,12,15,18,21}
        for (unsigned mt = 0u; mt < m_tiles; ++mt) {
            asc_copy_gm2l1_align(x_db[xb] + mt * kHalfK * AX, a_mx + (mt * 24u + k_off) * AX,
                                 1, kHalfK * AX, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, kHalfK * AX, kHalfK * AX);
            asc_copy_gm2l1_align(xs_db[xb] + mt * kHalfK * SA_SZ, sa_mx + (mt * 24u + k_off) * SA_SZ,
                                 1, kHalfK * SA_SZ, 0, 0, false,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, kHalfK * SA_SZ, kHalfK * SA_SZ);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, xev);
    };

    issue_x_half(0u);
    issue_x_half(1u);

    const bool is_tn64_all = (local_blk >= 8u);
    __cbuf__ uint8_t* q_bufs[12] = {
        s0, s1, s2, s3,
        s0, s1, s2, s3,
        s0, is_tn64_all ? s1 : w1, is_tn64_all ? s2 : w2, is_tn64_all ? s3 : s0
    };

    unsigned kstep = 0u;
    unsigned mstep = 0u;
    for (unsigned ti = 0u; ti < 3u; ++ti) {
        const unsigned cur_tn = (ti == 2u && !is_tn64_all) ? 80u : 64u;
        const unsigned cur_n16 = cur_tn >> 4;
        const unsigned cur_bw = cur_tn * TK, cur_sb = cur_bw >> 5;
        const unsigned cur_wb_off = (cur_tn == 80u) ? L1_V5_WB_OFF80 : L1_V5_WB_OFF64;
        const unsigned col_tile = (ti < 2u)
            ? (ti * 1024u + local_blk * 64u)
            : ((!is_tn64_all) ? (2048u + local_blk * 80u) : (2688u + (local_blk - 8u) * 64u));

        // Double-buffer L0C across ti=0,1,2 (2 * 32 KiB = 64 KiB <= 128 KiB L0C): zero FIX->M bubble at ti=1!
        const unsigned c_bank = ti & 1u;
        const unsigned c_base_off = c_bank * 32768u;
        const event_t fix_ev = c_bank ? EVENT_ID7 : EVENT_ID6;
        if (ti >= 2u) asc_sync_wait(PIPE_FIX, PIPE_M, fix_ev);

        for (unsigned q_sub = 0u; q_sub < 4u; ++q_sub) {
            const unsigned q_idx = ti * 4u + q_sub;
            const event_t wait_ev = is_tn64_all
                ? ((q_sub == 0u) ? EVENT_ID1 : (q_sub == 1u) ? EVENT_ID2 : (q_sub == 2u) ? EVENT_ID3 : EVENT_ID0)
                : ((q_idx == 0u || q_idx == 4u || q_idx == 8u || q_idx == 11u) ? EVENT_ID1 :
                   (q_idx == 1u || q_idx == 5u || q_idx == 9u)                 ? EVENT_ID2 :
                   (q_idx == 2u || q_idx == 6u || q_idx == 10u)                ? EVENT_ID3 : EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, wait_ev);

            __cbuf__ uint8_t* cur_ws = q_bufs[q_idx];
            __cbuf__ uint8_t* cur_wb = cur_ws + cur_wb_off;

            for (unsigned h = 0u; h < 2u; ++h) {
                const unsigned hidx = q_idx * 2u + h;
                const unsigned xb = hidx & 1u;
                const event_t xev = xb ? EVENT_ID5 : EVENT_ID4;
                __cbuf__ uint8_t* x_b  = x_db[xb];
                __cbuf__ uint8_t* xs_b = xs_db[xb];
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, xev);

                for (unsigned s = 0u; s < kHalfK; ++s, ++kstep) {
                    const unsigned sub = h * kHalfK + s;
                    const unsigned i_task = q_sub * 6u + sub;
                    const unsigned r_slot = kstep & 1u;
                    const event_t ev_r = r_slot ? EVENT_ID3 : EVENT_ID2;
                    __cb__ MXCode* r = r_slot ? rhs1 : rhs0;

                    if (kstep >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_r);
                    asc_copy_l12l0b_mx(reinterpret_cast<uint64_t>(r) / 16u,
                                       reinterpret_cast<__cbuf__ MXScale*>(cur_ws + sub * cur_sb),
                                       0, 0, cur_n16, TK / 64u, TK / 64u, TK / 64u);
                    asc_copy_l12l0b(r, reinterpret_cast<__cbuf__ MXCode*>(cur_wb + sub * cur_bw),
                                    0, 0, cur_n16, TK / 32u, cur_n16, cur_n16);
                    asc_sync_notify(PIPE_MTE1, PIPE_M, ev_r);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, ev_r);

                    for (unsigned mt = 0u; mt < m_tiles; ++mt, ++mstep) {
                        const unsigned l_slot = mstep & 1u;
                        const event_t ev_l = l_slot ? EVENT_ID1 : EVENT_ID0;
                        __ca__ MXCode* l = l_slot ? lhs1 : lhs0;
                        __cc__ float* acc = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(c_base_off + mt * 8192u));

                        if (mstep >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, ev_l);
                        asc_copy_l12l0a(l, reinterpret_cast<__cbuf__ MXCode*>(x_b + (mt * kHalfK + s) * AX),
                                        0, 0, 1, TK / 32u, 1, 1);
                        asc_copy_l12l0a_mx(reinterpret_cast<uint64_t>(l) / 16u,
                                           reinterpret_cast<__cbuf__ MXScale*>(xs_b + (mt * kHalfK + s) * SA_SZ),
                                           0, 0, 1, TK / 64u, TK / 64u, TK / 64u);
                        asc_sync_notify(PIPE_MTE1, PIPE_M, ev_l);

                        asc_sync_wait(PIPE_MTE1, PIPE_M, ev_l);
                        if (mstep != 0u) asc_sync_pipe(PIPE_M);
                        asc_mmad_mx(acc, l, r, TM, TK, cur_tn, asc_unit_flag_mode::DISABLE, true, false, i_task == 0u);
                        if (mstep + 2u < total_msteps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev_l);
                    }
                    if (kstep + 2u < total_ksteps) asc_sync_notify(PIPE_M, PIPE_MTE1, ev_r);
                }

                if (hidx + 2u < 24u) {
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, xev);
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, xev);
                    issue_x_half(hidx + 2u);
                }
            }

            if (is_tn64_all ? (q_idx < 8u) : (q_idx != 4u && q_idx < 9u)) {
                const unsigned nxt_q = (is_tn64_all || q_idx < 4u) ? (q_idx + 4u) : (q_idx + 3u);
                const event_t nxt_ev = is_tn64_all
                    ? ((q_sub == 0u) ? EVENT_ID1 : (q_sub == 1u) ? EVENT_ID2 : (q_sub == 2u) ? EVENT_ID3 : EVENT_ID0)
                    : ((nxt_q == 4u || nxt_q == 8u || nxt_q == 11u) ? EVENT_ID1 :
                       (nxt_q == 5u || nxt_q == 9u)                 ? EVENT_ID2 :
                       (nxt_q == 6u || nxt_q == 10u)                ? EVENT_ID3 : EVENT_ID0);
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, nxt_ev);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, nxt_ev);
                aic_load_quarter_v5(q_bufs[nxt_q], b_mx, local_blk, nxt_q);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, nxt_ev);
            }
        }

        asc_sync_notify(PIPE_M, PIPE_FIX, fix_ev);
        asc_sync_wait(PIPE_M, PIPE_FIX, fix_ev);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        for (unsigned mt = 0u; mt < m_tiles; ++mt) {
            const unsigned r0 = mt * 16u;
            const unsigned r_mt = ((T - r0) < 16u) ? (T - r0) : 16u;
            __cc__ float* acc = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(c_base_off + mt * 8192u));
            __gm__ bfloat16_t* dst_kv = out_kv_bf16 + (static_cast<uint64_t>(bank) * T + r0) * 3200ull + col_tile;
            asc_copy_l0c2gm(dst_kv, acc, cur_tn, r_mt, 3200u, TM,
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, true, false, false);
        }
        if (ti + 2u < 3u) asc_sync_notify(PIPE_FIX, PIPE_M, fix_ev);
    }
    asc_sync_pipe(PIPE_FIX);
}

__aicore__ inline void aiv_wkv_allgather_mte64_mb(
        __gm__ bfloat16_t* kv_bf16, __gm__ bfloat16_t* out_assembled,
        unsigned T, unsigned rank, __gm__ uint32_t** windows, unsigned pid,
        unsigned cur_epoch, unsigned status) {
    constexpr auto ld_mode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto st_mode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));

    if (T <= 48u) {
        // W8c-3c: 1-Wave 64-AIV Contiguous 1,600-BF16 (3,200 B) Half-Row AllGather across BOTH Engram layers!
        // Total half-rows = 4*T <= 192 -> <= 3 half-rows/AIV = 9,600 B <= 10,240 B (kSliceWords*4)!
        // Cuts 2 MTE64 barriers -> 1 barrier AND 25x larger burst DMAs (3,200 B vs 128 B)!
        constexpr unsigned kHalfStride = 9728u; // >= 9,600 B, 256B aligned!
        const unsigned total_h = 4u * T;
        const unsigned h_base  = total_h >> 6;
        const unsigned h_rem   = total_h & 63u;
        const unsigned my_cnt  = h_base + ((pid < h_rem) ? 1u : 0u);
        const unsigned my_beg  = pid * h_base + ((pid < h_rem) ? pid : h_rem);
        const unsigned my_bytes = my_cnt * 3200u;

        __ubuf__ uint8_t* peers_u8 = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0)); // 8 * 9,728 = 77,824 B
        __ubuf__ uint32_t* seen    = reinterpret_cast<__ubuf__ uint32_t*>(peers_u8 + kWorld * kHalfStride);
        __ubuf__ uint32_t* stamp   = seen + tpot_mte64::kTableWords;
        __ubuf__ bfloat16_t* my_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(peers_u8 + rank * kHalfStride);

        const unsigned epoch = status ? cur_epoch : (cur_epoch + 1u);
        cur_epoch = epoch;
        const unsigned bank = epoch & 1u;
        const unsigned pay_off = tpot_mte64::kPayABase + (bank * tpot_mte64::kLanes + pid) * tpot_mte64::kSliceWords;

        if (my_cnt > 0u && !status) {
            asc_copy_gm2ub_align(my_ub, kv_bf16 + static_cast<uint64_t>(my_beg) * 1600ull, my_bytes);
            AG_IN_FENCE(PIPE_MTE2, PIPE_MTE3);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + pay_off), my_ub, my_bytes);
            for (unsigned j = 0u; j < my_cnt; ++j) {
                const unsigned hi = my_beg + j;
                const unsigned row_all = hi >> 1; // L * T + row
                const unsigned half = hi & 1u;
                asc_copy_ub2gm_align(
                    out_assembled + static_cast<uint64_t>(row_all) * 25600ull +
                        static_cast<uint64_t>(rank) * 3200ull + half * 1600u,
                    my_ub + j * 1600u, 3200u);
            }
        }

        aiv_mte64_barrier_wave(rank, windows, pid, epoch, status, seen, stamp);

        if (my_cnt > 0u && !status) {
            for (unsigned k = 0u; k < kWorld - 1u; ++k) {
                const unsigned s = (rank + 1u + k) & 7u;
                asc_copy_gm2ub_align(peers_u8 + s * kHalfStride,
                                     reinterpret_cast<__gm__ uint8_t*>(windows[s] + pay_off),
                                     1, my_bytes, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, my_bytes, my_bytes);
            }
            AG_IN_FENCE(PIPE_MTE2, PIPE_MTE3);
            for (unsigned k = 0u; k < kWorld - 1u; ++k) {
                const unsigned s = (rank + 1u + k) & 7u;
                __ubuf__ bfloat16_t* p_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(peers_u8 + s * kHalfStride);
                for (unsigned j = 0u; j < my_cnt; ++j) {
                    const unsigned hi = my_beg + j;
                    const unsigned row_all = hi >> 1;
                    const unsigned half = hi & 1u;
                    asc_copy_ub2gm_align(
                        out_assembled + static_cast<uint64_t>(row_all) * 25600ull +
                            static_cast<uint64_t>(s) * 3200ull + half * 1600u,
                        p_ub + j * 1600u, 3200u);
                }
            }
        }

        stamp[0] = cur_epoch;
        stamp[1] = status;
        for (unsigned j = 2u; j < tpot_mte64::kSlotWords; ++j) stamp[j] = 0u;
        AG_IN_FENCE(PIPE_S, PIPE_MTE3);
        asc_copy_ub2gm_align(windows[rank] + tpot_mte64::kSelfBase + pid * tpot_mte64::kSlotWords, stamp, 32u);
        if (pid == 0u && status) {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint32_t*>(out_assembled), stamp, 32u);
        }
        asc_sync_pipe(PIPE_ALL);
        asc_set_ctrl(saved_ctrl);
        return;
    }

    constexpr unsigned kColStride = 8192u; // >= 64 * 128 B (256B aligned)
    const bool active = (pid < 50u);
    const unsigned col_off = pid * 64u;
    const unsigned my_bytes = T * 128u; // <= 8,192 B <= 10,240 B!

    __ubuf__ uint8_t* peers_u8 = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0)); // 64 KiB
    __ubuf__ uint32_t* seen    = reinterpret_cast<__ubuf__ uint32_t*>(peers_u8 + kWorld * kColStride);
    __ubuf__ uint32_t* stamp   = seen + tpot_mte64::kTableWords;
    __ubuf__ bfloat16_t* my_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(peers_u8 + rank * kColStride);

    for (unsigned L = 0u; L < 2u; ++L) {
        const unsigned epoch = status ? cur_epoch : (cur_epoch + 1u);
        cur_epoch = epoch;
        const unsigned bank = epoch & 1u;
        const unsigned pay_off = tpot_mte64::kPayABase + (bank * tpot_mte64::kLanes + pid) * tpot_mte64::kSliceWords;
        __gm__ bfloat16_t* kv_L = kv_bf16 + static_cast<uint64_t>(L) * T * 3200ull;
        __gm__ bfloat16_t* out_L = out_assembled + static_cast<uint64_t>(L) * T * 25600ull;

        if (active && !status) {
            asc_copy_gm2ub_align(my_ub, kv_L + col_off, T, 128u, 0, 0, false, ld_mode, 6400u, 128u);
            AG_IN_FENCE(PIPE_MTE2, PIPE_MTE3);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + pay_off), my_ub, my_bytes);
            asc_copy_ub2gm_align(out_L + static_cast<uint64_t>(rank) * 3200ull + col_off,
                                 my_ub, T, 128u, st_mode, 51200u, 128u);
        }

        aiv_mte64_barrier_wave(rank, windows, pid, epoch, status, seen, stamp);

        if (active && !status) {
            for (unsigned k = 0u; k < kWorld - 1u; ++k) {
                const unsigned s = (rank + 1u + k) & 7u;
                asc_copy_gm2ub_align(peers_u8 + s * kColStride,
                                     reinterpret_cast<__gm__ uint8_t*>(windows[s] + pay_off),
                                     1, my_bytes, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, my_bytes, my_bytes);
            }
            AG_IN_FENCE(PIPE_MTE2, PIPE_MTE3);
            for (unsigned k = 0u; k < kWorld - 1u; ++k) {
                const unsigned s = (rank + 1u + k) & 7u;
                asc_copy_ub2gm_align(out_L + static_cast<uint64_t>(s) * 3200ull + col_off,
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(peers_u8 + s * kColStride),
                                     T, 128u, st_mode, 51200u, 128u);
            }
            if (L == 0u) asc_sync_pipe(PIPE_ALL);
        }
    }

    // Persist per-lane epoch at kSelfBase + pid * kSlotWords (matching tpot_mte64::allreduce_bf16_1wave / 1rtt_a2a)!
    stamp[0] = cur_epoch;
    stamp[1] = status;
    for (unsigned j = 2u; j < tpot_mte64::kSlotWords; ++j) stamp[j] = 0u;
    AG_IN_FENCE(PIPE_S, PIPE_MTE3);
    asc_copy_ub2gm_align(windows[rank] + tpot_mte64::kSelfBase + pid * tpot_mte64::kSlotWords, stamp, 32u);
    if (pid == 0u && status) {
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint32_t*>(out_assembled), stamp, 32u);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl(saved_ctrl);
}

__aicore__ inline void ag_input_engram_sgl_hash_mte_mb_body(
        unsigned blk, unsigned sub,
        __gm__ uint8_t* ids_gm, __gm__ int64_t* pos_gm,
        __gm__ uint8_t* req_slot_gm, __gm__ int32_t* history_gm,
        __gm__ int64_t* token_map_gm, __gm__ int64_t* mult_gm,
        __gm__ int64_t* primes_gm, __gm__ int64_t* offsets_gm,
        __gm__ uint8_t* t0_gm, __gm__ uint8_t* s0_gm,
        __gm__ uint8_t* t1_gm, __gm__ uint8_t* s1_gm,
        __gm__ uint8_t* b0, __gm__ uint8_t* b1,
        __gm__ int32_t* g0_bounds_gm, __gm__ int32_t* g1_bounds_gm,
        __gm__ bfloat16_t* out_assembled, __gm__ uint8_t* ws,
        unsigned bs, unsigned n_tok, unsigned rank,
        int64_t pad_id, int64_t image_token_id, int64_t mm_pad_shift,
        unsigned vocab_size, unsigned flags,
        __gm__ uint32_t* w0, __gm__ uint32_t* w1, __gm__ uint32_t* w2, __gm__ uint32_t* w3,
        __gm__ uint32_t* w4, __gm__ uint32_t* w5, __gm__ uint32_t* w6, __gm__ uint32_t* w7) {
    const unsigned pid = blk * 2u + sub;
    const unsigned T = bs * n_tok;

    __gm__ uint8_t* a0 = ws + WS_MB_A0, *sa0 = ws + WS_MB_SA0;
    __gm__ uint8_t* a1 = ws + WS_MB_A1, *sa1 = ws + WS_MB_SA1;
    __gm__ bfloat16_t* kv_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(ws + WS_MB_PART);
    __gm__ uint32_t* windows[kWorld] = {w0, w1, w2, w3, w4, w5, w6, w7};

    unsigned cur_epoch = 0u, status = 0u;
    if ASC_IS_AIC {
        aic_preload_wkv_3200x6144_q4(b0, b1, blk);
    }
    if ASC_IS_AIV {
        aiv_fused_hash_gather_mte64_mb(
            ids_gm, pos_gm, req_slot_gm, history_gm,
            token_map_gm, mult_gm, primes_gm, offsets_gm,
            t0_gm, s0_gm, t1_gm, s1_gm, g0_bounds_gm, g1_bounds_gm,
            a0, sa0, a1, sa1, bs, n_tok, rank,
            pad_id, image_token_id, mm_pad_shift, vocab_size, flags,
            windows, pid, cur_epoch, status);
    }
    aiv_barrier_keep_aic_mte2();

    if ASC_IS_AIC {
        aic_stream_wkv_3200x6144_q4_mb(a0, sa0, a1, sa1, b0, b1, kv_bf16, blk, T);
    }
    // Global AIC+AIV rendezvous before Phase 3 AllGather
    engram_rendezvous_full();

    if ASC_IS_AIV {
        aiv_wkv_allgather_mte64_mb(kv_bf16, out_assembled, T, rank, windows, pid, cur_epoch, status);
    }
    asc_sync_pipe(PIPE_ALL);
}


} // namespace ag_input
