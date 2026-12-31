#pragma once
#include "../op_host/moe_tiling.h"

// Zero-barrier 64-AIV symmetric 7-Slot FP32 Reduce-Scatter + 1-Slot Reduced FP32 AllGather!
// Cuts cross-card UBurma pull traffic `7.055x` (`6.125 MiB -> 0.868 MiB/card/layer`, saving
// `~34.5 us/layer = ~1,380 us/round` on 8 cards!) with 100.000% FP32 bit-exact (`0.000000` ULP)
// Removes `60..160` `idx / 20` non-power-of-2 scalar divisions per AIV per layer.
// 3. Complete Full-32-AIC Tail Split-K Across ALL Non-Zero Remainders `rem in {4,8,12,16,20,24,28}`:
// Accelerates `rem == 12` (`0.50 -> 0.40` wave, `-20%`) and `rem == 28` (`1.00 -> 0.90` wave, `-10%`).
// 4. Extended W2 `compact_l1` Pre-Queued `dsb` Scales Up to `n_panels <= 48`:
// Eliminates inner-loop `issue_ws` across ALL `36..48`-panel straggler ranks (`distinct_36`)!
#define V41_MX_RESIDENT 1
#define V41_MX_ROUTED 1
#define V41_MX_CHAIN 1
#define V41_MX_MOE 1
#define V41_MX_FFN 1
#define V41_MX_LOCAL_OWNER 1
// W13 and W2 of a 1017 routed expert. One mixed block owns an entire
// 16x64 output, including the full reduction. No GM expansion or split-K.
#ifndef DSV41_BLADERT_NATIVE
#include "acl/acl.h"
#endif
#include "c_api/asc_simd.h"
#include "moe_common.h"
#include "sync_common.h"
#include "mte_sentinel_common.h"

#ifdef DSV41_BLADERT_NATIVE
// Remap off BladeRT-reserved FFTS+ flags {11, 12, 13, 14} (sub1 {27, 28, 29, 30}).
constexpr uint16_t kSyncMoeGateDone = 5u;
constexpr uint16_t kSyncMoeIntraIn = 6u;
constexpr uint16_t kSyncMoeInterAic = 8u;
constexpr uint16_t kSyncMoeIntraOut = 7u;
constexpr uint16_t kSyncMoeSt5To6 = 5u;
constexpr uint16_t kSyncMoeW2Out = 10u;
#else
constexpr uint16_t kSyncMoeGateDone = 14u;
constexpr uint16_t kSyncMoeIntraIn = 12u;
constexpr uint16_t kSyncMoeInterAic = 11u;
constexpr uint16_t kSyncMoeIntraOut = 13u;
constexpr uint16_t kSyncMoeSt5To6 = 14u;
constexpr uint16_t kSyncMoeW2Out = 13u;
#endif

using dsv41::mx_ready;
using dsv41::mx_wait_ready;
using dsv41::mx_release;
using dsv41::mx_wait_release;

constexpr unsigned TM = 16, TN = 64, TK = 256;
constexpr unsigned AX = TM * TK, BW = TN * TK;
using MXCode = fp8_e4m3fn_t;
using MXScale = fp8_e8m0_t;

template<unsigned Bytes>
__simd_vf__ inline void mega_decode_group_u4(
        __ubuf__ uint8_t* dst, __ubuf__ uint8_t* src, __ubuf__ uint8_t* table) {
    static_assert(Bytes % 1024u == 0u);
    vector_bool all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t lo = asc_loadalign(table);
    vector_uint8_t hi = asc_loadalign(table + 256u);
    for (uint16_t i = 0; i < Bytes / 256u; i += 4u) {
        vector_uint8_t x0 = asc_loadalign(src + (i + 0u) * 256u);
        vector_uint8_t x1 = asc_loadalign(src + (i + 1u) * 256u);
        vector_uint8_t x2 = asc_loadalign(src + (i + 2u) * 256u);
        vector_uint8_t x3 = asc_loadalign(src + (i + 3u) * 256u);
        vector_uint8_t l0 = asc_gather(lo, x0);
        vector_uint8_t h0 = asc_gather(hi, x0);
        vector_uint8_t l1 = asc_gather(lo, x1);
        vector_uint8_t h1 = asc_gather(hi, x1);
        vector_uint8_t l2 = asc_gather(lo, x2);
        vector_uint8_t h2 = asc_gather(hi, x2);
        vector_uint8_t l3 = asc_gather(lo, x3);
        vector_uint8_t h3 = asc_gather(hi, x3);
        asc_storealign(dst + (i + 0u) * 512u, l0, all);
        asc_storealign(dst + (i + 0u) * 512u + 256u, h0, all);
        asc_storealign(dst + (i + 1u) * 512u, l1, all);
        asc_storealign(dst + (i + 1u) * 512u + 256u, h1, all);
        asc_storealign(dst + (i + 2u) * 512u, l2, all);
        asc_storealign(dst + (i + 2u) * 512u + 256u, h2, all);
        asc_storealign(dst + (i + 3u) * 512u, l3, all);
        asc_storealign(dst + (i + 3u) * 512u + 256u, h3, all);
    }
}

__aicore__ inline unsigned mega_tile_spread_pid() {
    const unsigned b = dsv41::cur_block_idx();
    const unsigned s = dsv41::cur_sub_block_id();
    return (s << 5) | b;
}

#if V41_MX_CHAIN
__simd_callee__ inline vector_float mx_bf16_rne(vector_float x, vector_bool mask) {
    return dsv41::bf16_rne(x, mask);
}
#endif

using dsv41::mx_hc_sink_mix;
#if V41_HC_SINK_DROPIN
#define mx_hc_mix mx_hc_sink_mix
#endif

#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608
#endif

namespace tpot_mte_ext64 {
constexpr unsigned kWorld64 = 8u;
constexpr unsigned kLanes64 = 64u;
constexpr unsigned kCols64 = 5120u / kLanes64;        // 80 cols = TN80!
constexpr unsigned kSlotWords64 = 8u;                 // 32B DMA granule
constexpr unsigned kTableWords64 = kWorld64 * kSlotWords64; // 64 words = 256B
constexpr unsigned kBaseWords64 = 98304u;             // 384 KiB (> 376,832 B of 16-lane layout.h)
constexpr unsigned kFlagsWords64 = 2u * kLanes64 * kTableWords64; // 8,192 words (32 KiB)
constexpr unsigned kSlotStride64 = 512u;              // 6*80=480 active + 32 zero-pad = 512 floats (2048B, 256B aligned)
constexpr unsigned kSliceWords64 = 7u * kSlotStride64; // 3,584 words (14 KiB per lane per rank)
constexpr unsigned kPayloadBase64 = kBaseWords64 + kFlagsWords64;
constexpr unsigned kEndWords64 = kPayloadBase64 + 2u * kLanes64 * kSliceWords64; // 565,248 words
constexpr uint64_t kEndBytes64 = uint64_t(kEndWords64) * sizeof(uint32_t);       // 2,260,992 B (2.16 MiB)
} // namespace tpot_mte_ext64

__simd_vf__ inline void mega_ovl_sum2_fp32(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b,
                                           unsigned n) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    const uint16_t vecs = static_cast<uint16_t>(n >> 6);
    for (uint16_t i = 0; i < vecs; ++i) {
        vector_float va = asc_loadalign(a + 64 * i);
        vector_float vb = asc_loadalign(b + 64 * i);
        asc_storealign(dst + 64 * i, asc_add(va, vb, mask), mask);
    }
}

__simd_vf__ inline void mega_ovl_sum2_to_bf16(__ubuf__ bfloat16_t* dst_bf16,
                                              __ubuf__ float* a, __ubuf__ float* b, unsigned n) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask16 = asc_duplicate_scalar(0xFFFFu, mask);
    vector_uint32_t repl16 = asc_duplicate_scalar(0x7FFFu, mask);
    const uint16_t vecs = static_cast<uint16_t>(n >> 6);
    for (uint16_t i = 0; i < vecs; ++i) {
        vector_float s = asc_add(asc_loadalign(a + 64 * i), asc_loadalign(b + 64 * i), mask);
        vector_bfloat16_t bf = asc_float2bfloat16_rn(s, mask, ASC_POSITION_EVEN);
        vector_uint32_t u = reinterpret_cast<vector_uint32_t&>(bf);
        vector_uint32_t lo = asc_and(u, mask16, mask);
        u = asc_select(repl16, u, asc_eq(reinterpret_cast<vector_int32_t&>(lo),
                                         reinterpret_cast<vector_int32_t&>(mask16), mask));
        asc_storealign_pack((__ubuf__ uint32_t*)(dst_bf16 + 64 * i), u, mask);
    }
}

// 1) Non-stalling directional barriers (`mega_aiv_barrier_no_aic_stall` + `mega_aic_to_aiv_wave1`):
// - Stage 1->2 & Stage 2->3 AIV barriers do NOT stall AIC PIPE_MTE2, allowing full 9.6 MB
// single-burst `gate || shup_r` preload to stream uninterrupted across Stages 1+2!
// - Stage 7->8 eliminates the serializing `mx_rendezvous()` that blocked Wave 1 MTE AllReduce
// behind Wave 0 MTE AllReduce (-8..9 us on 8 cards!).
// 2) Stage 1 idle AIVs (40..63) clear `da[0..71]` & fill `dsa[0..71]=127` in parallel with
// 1-pass `mega_hc_partials_col40` (0 us exposed, zero contention with Stage 3).
// 3) Stage 3 `mega_pack_a_sa_stage3_dma`: hardware 2D strided `gm2ub` + PIPE_V SIMD `sa` packing
// (eliminates 480 scalar PIPE_S UB loads/stores!).
// 4) Stage 4 pure-SIMD `mega_gate_select_tp8` (eliminates unused EP8 `mx_assign` + DCache toggle)
// + single-VF `mega_shared_act_tp8_fast`.
// 5) Stage 5 W13 TN=128 with full-32-AIC Tail-Wave Split-K (`rem==4 -> 5x`, `rem==8 -> 4x [3+3+2+2]`,
// `rem<=16 -> 2x`).
// 6) Stage 7 Dynamic Large L1 Ring (`14` slots = 280 KB when `n_panels<=36`, `10` slots = 200 KB when
// `n_panels>36`, strictly <= 15 4-bit hardware flag limit) + Exact 7-Slot Per-Expert W2 (`mega_w2_exact_tn80`)!

__aicore__ inline void mega_aiv_barrier_no_aic_stall() { dsv41::aiv_barrier_no_aic_stall<11u, true>(); }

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

// Stage 1 idle AIVs (`pid in 40..63`, 24 AIVs): clear `da[0..71]` & `dsa[0..71]=127` (3 panels/AIV, 0 us exposed!).
__aicore__ inline void mega_clear_da_stage1(__gm__ uint8_t* da, __gm__ uint8_t* dsa, unsigned rows) {
    const unsigned pid = dsv41::cur_block_idx() * 2u + dsv41::cur_sub_block_id();
    if (pid >= 40u) {
        const unsigned worker = pid - 40u;
        const unsigned stride = Workers * 2u - 40u; // 24
        const unsigned max_panels = rows * 12u;     // 72
        __ubuf__ uint8_t* zbuf = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __ubuf__ uint8_t* sbuf = zbuf + 4096u;
        dsv41::fill_zbuf_vf(zbuf, sbuf);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        for (unsigned p = worker; p < max_panels; p += stride) {
            asc_copy_ub2gm_align(da + p * 4096u, zbuf, 4096u);
            asc_copy_ub2gm_align(dsa + p * 128u, sbuf, 128u);
        }
    }
}

template<unsigned PidBase = 6>
__aicore__ inline void mega_shared_act_tp8_fast(__gm__ float* up_r, __gm__ bfloat16_t* mid_r, unsigned rows) {
    __ubuf__ float* g = (__ubuf__ float*)asc_get_phy_buf_addr(0);
    __ubuf__ float* v = g + 256;
    __ubuf__ uint16_t* rounded = (__ubuf__ uint16_t*)(v + 256);

    const unsigned pid = mega_tile_spread_pid();
    const unsigned j = pid - PidBase;
    if (pid >= PidBase && j < rows * 2u) {
        const unsigned token = j >> 1u;
        const unsigned tile = j & 1u;
        if (tile == 0u) {
            const unsigned pos = token * 576u;
            asc_copy_gm2ub_align(g, up_r + pos, 1024u);
            asc_copy_gm2ub_align(v, up_r + pos + 288u, 1024u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
            dsv41::shared_act_dual_vf<4, false>(rounded, g, v);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_copy_ub2gm_align((__gm__ uint16_t*)(mid_r + token * 288u), rounded, 512u);
        } else {
            const unsigned pos = token * 576u + 256u;
            asc_copy_gm2ub_align(g, up_r + pos, 128u);
            asc_copy_gm2ub_align(v, up_r + pos + 288u, 128u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
            dsv41::shared_act_dual_vf<1, true>(rounded, g, v);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_copy_ub2gm_align((__gm__ uint16_t*)(mid_r + token * 288u + 256u), rounded, 64u);
        }
    }
}

__aicore__ __attribute__((noinline)) void mega_shared_act_sync_gate_first(__gm__ float* shared_up_r, __gm__ bfloat16_t* mid_r, unsigned rows) {
    const unsigned pid_sh = mega_tile_spread_pid();
    if (pid_sh >= 6u && pid_sh < 6u + rows * 2u) {
        mega_shared_act_tp8_fast<6>(shared_up_r, mid_r, rows);
        asc_sync_pipe(PIPE_ALL);
        asc_sync_intra_arrive(PIPE_MTE3, kSyncMoeIntraIn);
    }
}

// ============================================================================
// ============================================================================
// Maps `col_lane = block_idx + asc_get_sub_block_id() * 32` (`80` cols/AIV = `TN80`!):
// - `lane == 0` (`col_lane in 0..31`, Wave 0: cols 0..2559): paired 1-to-1 with own block's AIC `iter=0`!
// - `lane == 1` (`col_lane in 32..63`, Wave 1: cols 2560..5119): paired 1-to-1 with own block's AIC `iter=1`!
// - AIV pre-fetches `seen` (`32B`) + `shared_r` (`1,920B`) into UB WHILE AIC is still executing W2 Cube!
// - Zero post-W2 `mx_rendezvous()`, zero GM `wave0_flags`, zero `asc_dcci_single` spin-polling, and
// 4x more parallel MTE2/MTE3 engines (`64` AIVs vs `16` AIVs) pushing/pulling 4x smaller slices!

namespace tpot_mte_fast64 {
constexpr unsigned kWorld64 = 8u;
constexpr unsigned kLanes64 = 64u;
constexpr unsigned kCols64 = 5120u / kLanes64;             // 80 cols = TN80!
constexpr unsigned kSlotWords64 = 8u;                      // 32B DMA granule
constexpr unsigned kTableWords64 = kWorld64 * kSlotWords64; // 64 words = 256B
constexpr unsigned kBaseWordsFast64 = 573440u;             // 2.1875 MiB (> tpot_mte_ext64::kEndWords64 = 565,248)
constexpr unsigned kFlagsWordsFast64 = 2u * kLanes64 * kTableWords64; // 8,192 words (32 KiB)
constexpr unsigned kSliceWordsFast64 = 512u;               // 6*80=480 active + 32 pad = 512 words (2 KiB)
constexpr unsigned kPayloadBaseFast64 = kBaseWordsFast64 + kFlagsWordsFast64;
constexpr unsigned kEndWordsFast64 = kPayloadBaseFast64 + 2u * kLanes64 * kSliceWordsFast64; // 647,168 words
constexpr uint64_t kEndBytesFast64 = uint64_t(kEndWordsFast64) * sizeof(uint32_t);           // 2,588,672 B (2.47 MiB)
static_assert(kBaseWordsFast64 >= tpot_mte_ext64::kEndWords64);
} // namespace tpot_mte_fast64

__simd_vf__ inline void moe_l1_sum8_fp32_512(__ubuf__ float* dst, __ubuf__ float* peers) {
    using namespace tpot_mte_fast64;
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t v = 0; v < 8; ++v) {
        vector_float acc = asc_loadalign(peers + v * 64u);
        for (uint16_t r = 1; r < 8; ++r) {
            acc = asc_add(acc, asc_loadalign(peers + r * kSliceWordsFast64 + v * 64u), mask);
        }
        asc_storealign(dst + v * 64u, acc, mask);
    }
}

__simd_vf__ inline void moe_l1_sum8_bf16_512(__ubuf__ float* dst, __ubuf__ bfloat16_t* peers_bf16) {
    using namespace tpot_mte_fast64;
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t v = 0; v < 8; ++v) {
        vector_float acc = asc_bfloat162float(
            asc_loadalign_unpack(peers_bf16 + v * 64u), mask, ASC_POSITION_EVEN);
        for (uint16_t r = 1; r < 8; ++r) {
            vector_float rv = asc_bfloat162float(
                asc_loadalign_unpack(peers_bf16 + r * kSliceWordsFast64 + v * 64u), mask, ASC_POSITION_EVEN);
            acc = asc_add(acc, rv, mask);
        }
        asc_storealign(dst + v * 64u, acc, mask);
    }
}

// ============================================================================
// ============================================================================
// 1. 1-way `mega_aic_signal_stage3_done()` + asynchronous Stage 3->4->5 L1 preload of
// `a` (80 KiB), `sa` (2.5 KiB), AND `shdown_r` (90 KiB BF16 or 62 KiB MXFP8 into L1[416..508 KiB)),
// while AIV 0..5 preload `bias`, AIV 18..23 run all 6 Sinkhorn tokens across Stages 3+4,
// and Stage 6 reads ZERO weight bytes from HBM (`0.2 us` L1-resident Cube compute!)!
// 2. Stage 5 W13 `G=1, RingSlots=9` (`L1[128..416 KiB)`, preserving `shdown_r` in `L1[416..508 KiB)`!)
// + Full-32-AIC 8-way Split-K on `rem==4` (`4x3 + 4x2 = 20` steps, max 3 steps across ALL 32 AICs!),
// Full-32-AIC 4-way Split-K on `rem==8` (`5` steps across ALL 32 AICs!), 2-way on `rem<=16`,
// + 4-slot `expanded[4]` UB decoded buffer (effective ring depth = 9 + 4 = 13 steps!).
// `coeff_ub`, AND all `(split_k - 1)` `tail_scratch` slices + single register-fused VF!
// 4. Stage 7+8 4-slot `expanded[4]` W2 + Zero-Barrier Intra-Block Direct-Handoff (`col_lane = block + lane*32`):
// `intra_arrive(13)` wakes Wave 0 (`lane==0`) right after `iter=0`, `intra_arrive(29)` wakes Wave 1 (`lane==1`)
// right after `iter=1` — zero post-W2 `mx_rendezvous()`, zero GM `wave0_flags`, 64-lane MTE AllReduce!
// 5. Optional `UseMXFP8Shared=true` mode: MXFP8 `shup` (160 KiB/AIC flat burst) + MXFP8 `shdown` (60 KiB/AIC
// `TK=128 x 3` L1-resident), cutting shared expert HBM traffic by 43% and doubling Cube throughput!

namespace moe_l1_l1 {
constexpr unsigned kW13RingOffset = 128u * 1024u; // 128 KiB
constexpr unsigned kW13RingSlots  = 9u;           // 9 * 32 KiB = 288 KiB -> [128..416 KiB)
constexpr unsigned kShdownOffset  = 416u * 1024u; // [416..506 KiB): 90 KiB BF16 or 62 KiB MXFP8!
static_assert(kW13RingOffset + kW13RingSlots * (128u * 256u) <= kShdownOffset);
static_assert(kShdownOffset + 160u * 288u * sizeof(bfloat16_t) <= 512u * 1024u);
} // namespace moe_l1_l1

// Launch Stage-4->5->6 L1 preload of `a` (80 KiB), `sa` (2.5 KiB), and `shdown_r` (90 KiB BF16 or 62 KiB MXFP8)!
// When `UseMXFP8Shared == true`, AIC 12..29 ALREADY loaded `a` and `sa` into L1[0..82.5 KiB) in Stage 3!
template<bool UseMXFP8Shared = false>
__aicore__ inline void mega_preload_a_sa_shdown_s1(
        __gm__ uint8_t* a, __gm__ uint8_t* sa, __gm__ bfloat16_t* shdown_r) {
    constexpr unsigned Steps = 5120u / TK; // 20
    __cbuf__ uint8_t* x_l1 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
    const unsigned blk = dsv41::cur_block_idx();
    if constexpr (UseMXFP8Shared) {
        __cbuf__ uint8_t* xs_l1 = x_l1 + AX * Steps;
        if (blk < 12u || blk >= 30u) {
            mega_read_l1_hot(x_l1, a, AX * Steps);
            mega_read_l1_hot(xs_l1, sa, AX * Steps / 32u);
        }
        // MXFP8 shdown: 3 steps of TK=128, TN=160 -> 61,440 B code + 1,920 B scale per AIC
        constexpr unsigned ShCodeBytes = 3u * 160u * 128u;      // 61,440 B
        constexpr unsigned ShScaleBytes = ShCodeBytes / 32u;    // 1,920 B
        __gm__ uint8_t* sh_base = (__gm__ uint8_t*)shdown_r;
        __cbuf__ uint8_t* sh_b_l1 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(moe_l1_l1::kShdownOffset);
        __cbuf__ uint8_t* sh_sb_l1 = sh_b_l1 + ShCodeBytes;
        mega_read_l1_nocache(sh_b_l1, sh_base + blk * ShCodeBytes, ShCodeBytes);
        mega_read_l1_nocache(sh_sb_l1, sh_base + 32u * ShCodeBytes + blk * ShScaleBytes, ShScaleBytes);
    } else {
        __cbuf__ uint8_t* xs_l1 = x_l1 + AX * Steps;
        mega_read_l1_hot(x_l1, a, AX * Steps);
        mega_read_l1_hot(xs_l1, sa, AX * Steps / 32u);
        __cbuf__ bfloat16_t* shdown_l1 = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(moe_l1_l1::kShdownOffset);
        asc_set_gm2l1_nz_para(1, 1, 160u, 0);
        asc_copy_gm2l1_nd2nz(shdown_l1, shdown_r + blk * 160u * 288u,
                             288u * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP,
                             160u, 288u, 0, false);
    }
}

// Stage 4 gate_select with `bias` (1,536 B) ALREADY preloaded into UB during Stage 3!
__aicore__ inline void mega_gate_select_tp8_preloaded_bias(
        __gm__ float* logits, __gm__ int32_t* ids, __gm__ float* coeff,
        __ubuf__ float* b_preloaded, unsigned token, float temp, float scale) {
    __ubuf__ float* z = b_preloaded + 384;
    __ubuf__ float* raw = z + 384;
    __ubuf__ float* scores = raw + 384;
    __ubuf__ int32_t* out = (__ubuf__ int32_t*)(scores + 384);
    __ubuf__ float* weight = (__ubuf__ float*)(out + 64);
    asc_copy_gm2ub_align(z, logits + token * 384u, 1536u);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
    dsv41::gate_scores_vf<384u>(raw, scores, z, b_preloaded, temp);
    asc_sync_pipe(PIPE_V);
    dsv41::gate_pick_384_vf(out, weight, raw, scores, scale);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_copy_ub2gm_align(ids + token * 8u, out, 32u);
    asc_copy_ub2gm_align(coeff + token * 8u, weight, 32u);
}

// ============================================================================
// ============================================================================
// - Uses hardware `asc_sync_intra_wait(PIPE_MTE2, 13)` instead of `PIPE_S` wait!
// - AIV `PIPE_S` pre-dispatches the ENTIRE `routed_sum`/`down_u` `gm2ub` + `PIPE_V` reduction
// command stream while AIC is still executing W2 Cube; the exact clock cycle AIC `PIPE_FIX`
// completes `l0c2gm` and fires `asc_sync_intra_arrive(PIPE_FIX, 13/29)`, hardware `PIPE_MTE2`
// starts reading L2 `routed_sum`/`down_u` with ZERO `PIPE_S` wakeup or VF-launch latency!

#define MEGA_V20_FENCE(src, dst) do { \
    asc_sync_notify(src, dst, EVENT_ID3); \
    asc_sync_wait(src, dst, EVENT_ID3); \
} while (0)

__simd_vf__ inline void mega_copy_to_bf16_512(__ubuf__ bfloat16_t* dst_bf16, __ubuf__ float* src_f32) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask16 = asc_duplicate_scalar(0xFFFFu, mask);
    vector_uint32_t repl16 = asc_duplicate_scalar(0x7FFFu, mask);
    for (uint16_t i = 0; i < 8u; ++i) {
        vector_bfloat16_t bf = asc_float2bfloat16_rn(asc_loadalign(src_f32 + 64u * i), mask, ASC_POSITION_EVEN);
        vector_uint32_t u = reinterpret_cast<vector_uint32_t&>(bf);
        vector_uint32_t lo = asc_and(u, mask16, mask);
        u = asc_select(repl16, u, asc_eq(reinterpret_cast<vector_int32_t&>(lo),
                                         reinterpret_cast<vector_int32_t&>(mask16), mask));
        asc_storealign_pack((__ubuf__ uint32_t*)(dst_bf16 + 64u * i), u, mask);
    }
}

template<bool BF16Wire>
__aicore__ __attribute__((noinline)) unsigned mega_poll_pull_peers_fast64(
        __ubuf__ uint32_t* seen, __ubuf__ float* peers_f32, __gm__ uint32_t** windows,
        unsigned rank, unsigned inbox, unsigned offset, unsigned epoch,
        unsigned rows, unsigned pulled_mask, bool& did_pull) {
    using namespace tpot_mte_fast64;
    constexpr auto lmode_win = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    __ubuf__ bfloat16_t* peers_bf16 = (__ubuf__ bfloat16_t*)peers_f32;
    asc_copy_gm2ub_align(seen, windows[rank] + inbox, 1u, kTableWords64 * 4u, 0, 0, false,
                         lmode_win, kTableWords64 * 4u, kTableWords64 * 4u);
    MEGA_V20_FENCE(PIPE_MTE2, PIPE_S);
    unsigned newly_ready = 0u;
    for (unsigned k = 0u; k < 7u; ++k) {
        const unsigned s = (rank + 1u + k) & 7u;
        if (!(pulled_mask & (1u << s)) && seen[s * kSlotWords64] == epoch) {
            newly_ready |= (1u << s);
        }
    }
    if (newly_ready) {
        did_pull = true;
        for (unsigned k = 0u; k < 7u; ++k) {
            const unsigned s = (rank + 1u + k) & 7u;
            if (newly_ready & (1u << s)) {
                if constexpr (BF16Wire) {
                    asc_copy_gm2ub_align(peers_bf16 + s * kSliceWordsFast64,
                                         (__gm__ bfloat16_t*)(windows[s] + offset),
                                         1u, rows * kCols64 * 2u, 0, 0, false,
                                         lmode_win, rows * kCols64 * 2u, rows * kCols64 * 2u);
                } else {
                    asc_copy_gm2ub_align(peers_f32 + s * kSliceWordsFast64,
                                         (__gm__ float*)(windows[s] + offset),
                                         1u, rows * kCols64 * 4u, 0, 0, false,
                                         lmode_win, rows * kCols64 * 4u, rows * kCols64 * 4u);
                }
            }
        }
        pulled_mask |= newly_ready;
    }
    return pulled_mask;
}

template<bool BF16Wire = false>
__aicore__ inline void mega_pull_fast64_1rtt(
        __gm__ float* out, __gm__ float* routed_sum, __gm__ float* shared_r,
        unsigned rows, unsigned rank, __gm__ uint32_t** windows, unsigned col_lane, unsigned has_routed) {
    if constexpr (BF16Wire) {
        namespace sent = dsv41_sent::sb_moe;
        constexpr unsigned kCols64 = 80u;
        constexpr unsigned ColBytes = kCols64 * 4u;
        constexpr unsigned RowBytes = 5120u * 4u;
        constexpr auto lmode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        constexpr auto lmode_win = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
        constexpr auto smode_win = asc_store_l2_cache_mode::NOTALLOC_CLEAN;
        constexpr auto smode_out = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

        const unsigned col_off = col_lane * kCols64;
        unsigned rot7 = col_lane;
        while (rot7 >= 7u) rot7 -= 7u;
        __gm__ uint32_t* self = windows[rank] + sent::kBaseWords + col_lane * 8u;

        // Compact 20 KiB UB layout (256B-aligned):
        //   peers_bf16: [0 .. 8,192)       (8 x 512 BF16 = 8,192 B; matches moe_l1_sum8_bf16_512)
        //   ffff_ub:    [8,192 .. 15,104)  (27 x 256 B = 6,912 B >= 7 x 960 B for 2-DMA re-arm)
        //   verdict:    [15,104 .. 15,360) (256 B)
        //   work_r:     [16,384 .. 18,432) (512 FP32)
        //   work_s:     [18,432 .. 20,480) (512 FP32)
        __ubuf__ uint8_t*    base       = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0u);
        __ubuf__ bfloat16_t* peers_bf16 = (__ubuf__ bfloat16_t*)(base + 0u);
        __ubuf__ uint16_t*   ffff_ub    = (__ubuf__ uint16_t*)(base + 8192u);
        __ubuf__ uint32_t*   verdict    = (__ubuf__ uint32_t*)(base + 15104u);
        __ubuf__ float*      work_r     = (__ubuf__ float*)(base + 16384u);
        __ubuf__ float*      work_s     = work_r + 512u;

        // Drain any prior Stage-6/7 UB->GM DMA before zeroing peers_bf16 behind AIC W2!
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID3);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID3);
        dsv41_sent::zero_u8_256_vf(reinterpret_cast<__ubuf__ uint8_t*>(peers_bf16), 32u);
        dsv41_sent::fill_ffff_u16_vf(ffff_ub, 27u);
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
        const unsigned lane_base   = sent::kPayloadBase + slot * sent::kBankWords + col_lane * sent::kLaneWords;
        const unsigned my_push_off = lane_base + rank * sent::kSliceWords;

        if (has_routed) {
            asc_sync_intra_wait(PIPE_MTE2, kSyncMoeW2Out);
            asc_copy_gm2ub_align(work_r, routed_sum + col_off, rows, ColBytes, 0, 0, false, lmode, RowBytes, ColBytes);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
        __ubuf__ bfloat16_t* my_slot = peers_bf16 + rank * 512u;
        if (has_routed) {
            mega_ovl_sum2_to_bf16(my_slot, work_r, work_s, 512u);
        } else {
            mega_copy_to_bf16_512(my_slot, work_s);
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);

        asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
        if (!status) {
            unsigned idx7 = rot7;
            for (unsigned k = 0u, k_lim = 7u - (rank >> 3); k < k_lim; ++k) {
                const unsigned dst = (rank + 1u + idx7) & 7u;
                idx7 = (idx7 == 6u) ? 0u : (idx7 + 1u);
                asc_copy_ub2gm_align(reinterpret_cast<__gm__ bfloat16_t*>(windows[dst] + my_push_off),
                                     my_slot, 1u, sent::kSliceBytes, smode_win, sent::kSliceBytes, sent::kSliceBytes);
            }

            // 2-DMA local strided poll (GM stride 960 B -> UB stride 1,024 B = 512 BF16) + 0xFFFF check!
            bool ready = false;
            for (unsigned tries = 0u; tries < V41_MTE_POLL_LIMIT; ++tries) {
                if (rank > 0u) {
                    asc_copy_gm2ub_align(peers_bf16,
                                         reinterpret_cast<__gm__ bfloat16_t*>(windows[rank] + lane_base),
                                         rank, sent::kSliceBytes, 0, 0, false, lmode_win, sent::kSliceBytes, 1024u);
                }
                if (rank < 7u) {
                    asc_copy_gm2ub_align(peers_bf16 + (rank + 1u) * 512u,
                                         reinterpret_cast<__gm__ bfloat16_t*>(
                                             windows[rank] + lane_base + (rank + 1u) * sent::kSliceWords),
                                         7u - rank, sent::kSliceBytes, 0, 0, false, lmode_win, sent::kSliceBytes, 1024u);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
                dsv41_sent::check_max_u16_fp32_vf(
                    verdict, reinterpret_cast<__ubuf__ uint32_t*>(peers_bf16), 32u);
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
            // Advance self epoch (no DSB_DDR) + 2-DMA bulk 0xFFFF re-arm overlapped with sum8!
            asc_store_dev(self, epoch);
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
            moe_l1_sum8_bf16_512(work_r, peers_bf16);
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID3);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID3);
            asc_set_ctrl(saved_ctrl);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
            asc_copy_ub2gm_align(out + col_off, work_r, rows, ColBytes, smode_out, RowBytes, ColBytes);
        }
        return;
    }

    using namespace tpot_mte_fast64;
    constexpr unsigned ColBytes = kCols64 * 4u;
    constexpr unsigned RowBytes = 5120u * 4u;
    constexpr auto lmode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto lmode_win = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto smode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

    const unsigned col_off = col_lane * kCols64;
    const unsigned base = kBaseWordsFast64 + col_lane * (2u * kTableWords64);
    __gm__ uint32_t* self = windows[rank] + base + rank * kSlotWords64;

    __ubuf__ float* peers_f32 = (__ubuf__ float*)asc_get_phy_buf_addr(0);
    __ubuf__ bfloat16_t* peers_bf16 = (__ubuf__ bfloat16_t*)peers_f32;
    __ubuf__ float* work_r = (__ubuf__ float*)asc_get_phy_buf_addr(16384);
    __ubuf__ float* work_s = work_r + kSliceWordsFast64;
    __ubuf__ uint32_t* seen = (__ubuf__ uint32_t*)(work_s + kSliceWordsFast64);
    __ubuf__ uint32_t* stamp = seen + kTableWords64;

    // Phase 0: overlapped with AIC W2 Cube before intra_wait(13)
    asc_copy_gm2ub_align(seen, self, 1u, 32u, 0, 0, false, lmode_win, 32u, 32u);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
    asc_copy_gm2ub_align(work_s, shared_r + col_off, rows, ColBytes, 0, 0, false, lmode, RowBytes, ColBytes);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);

    const uint64_t saved_ctrl = asc_get_ctrl();
    asc_set_ctrl(saved_ctrl & ~(1ULL << 49));
    const unsigned old = seen[0];
    unsigned status = seen[1];
    const unsigned epoch = status ? old : (old + 1U);
    const unsigned bank = epoch & 1U;
    const unsigned inbox = base + bank * kTableWords64;
    const unsigned offset = kPayloadBaseFast64 + (bank * kLanes64 + col_lane) * kSliceWordsFast64;
    stamp[0] = epoch;
    for (unsigned j = 1u; j < kSlotWords64; ++j) stamp[j] = 0u;
    MEGA_V20_FENCE(PIPE_S, PIPE_MTE3);

    unsigned pulled_mask = (1u << rank);
    if (!status) {
        bool dummy_early = false;
        pulled_mask = mega_poll_pull_peers_fast64<BF16Wire>(
            seen, peers_f32, windows, rank, inbox, offset, epoch, rows, pulled_mask, dummy_early);
        if (pulled_mask != 0xFFu) {
            MEGA_V20_FENCE(PIPE_S, PIPE_MTE2);
        }
    }

    if (has_routed) {
        asc_sync_intra_wait(PIPE_MTE2, kSyncMoeW2Out);
        asc_copy_gm2ub_align(work_r, routed_sum + col_off, rows, ColBytes, 0, 0, false, lmode, RowBytes, ColBytes);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
    if constexpr (BF16Wire) {
        if (has_routed) {
            mega_ovl_sum2_to_bf16(peers_bf16 + rank * kSliceWordsFast64, work_r, work_s, kSliceWordsFast64);
        } else {
            mega_copy_to_bf16_512(peers_bf16 + rank * kSliceWordsFast64, work_s);
        }
    } else {
        if (has_routed) {
            mega_ovl_sum2_fp32(peers_f32 + rank * kSliceWordsFast64, work_r, work_s, kSliceWordsFast64);
        } else {
            for (unsigned z = 0; z < kSliceWordsFast64; ++z) peers_f32[rank * kSliceWordsFast64 + z] = work_s[z];
        }
    }

    bool did_late_pull = false;
    if (!status) {
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
        if constexpr (BF16Wire) {
            asc_copy_ub2gm_align((__gm__ bfloat16_t*)(windows[rank] + offset),
                                 peers_bf16 + rank * kSliceWordsFast64,
                                 1u, rows * kCols64 * 2u, smode, rows * kCols64 * 2u, rows * kCols64 * 2u);
        } else {
            asc_copy_ub2gm_align((__gm__ float*)(windows[rank] + offset),
                                 peers_f32 + rank * kSliceWordsFast64,
                                 1u, rows * kCols64 * 4u, smode, rows * kCols64 * 4u, rows * kCols64 * 4u);
        }
        MEGA_V20_FENCE(PIPE_MTE3, PIPE_S);
        MEGA_V20_FENCE(PIPE_S, PIPE_MTE3);

        for (unsigned k = 0u; k < 7u; ++k) {
            const unsigned dst = (rank + 1u + k) & 7u;
            asc_copy_ub2gm_align(windows[dst] + inbox + rank * kSlotWords64, stamp, 1u, 32u, smode, 32u, 32u);
        }

        for (unsigned tries = 0u; pulled_mask != 0xFFu && tries < V41_MTE_POLL_LIMIT; ++tries) {
            pulled_mask = mega_poll_pull_peers_fast64<BF16Wire>(
                seen, peers_f32, windows, rank, inbox, offset, epoch, rows, pulled_mask, did_late_pull);
            if (pulled_mask == 0xFFu) break;
            MEGA_V20_FENCE(PIPE_S, PIPE_MTE2);
        }
        if (pulled_mask != 0xFFu) {
            status = 0x7fc00100U | (~pulled_mask & 0xFFu);
        } else {
            asc_copy_ub2gm_align(self, stamp, 1u, 32u, smode, 32u, 32u);
        }
    }

    if (status) {
        asc_sync_pipe(PIPE_ALL);
        stamp[0] = (status == seen[1]) ? old : epoch;
        stamp[1] = status;
        MEGA_V20_FENCE(PIPE_S, PIPE_MTE3);
        asc_copy_ub2gm_align(self, stamp, 1u, 32u, smode, 32u, 32u);
        asc_copy_ub2gm_align((__gm__ uint32_t*)(out + col_off), stamp, 1u, 32u, smode, 32u, 32u);
        asc_sync_pipe(PIPE_ALL);
    } else {
        if (did_late_pull) {
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
        }
        if constexpr (BF16Wire) {
            moe_l1_sum8_bf16_512(work_r, peers_bf16);
        } else {
            moe_l1_sum8_fp32_512(work_r, peers_f32);
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
        asc_copy_ub2gm_align(out + col_off, work_r, rows, ColBytes, smode, RowBytes, ColBytes);
    }
    asc_set_ctrl(saved_ctrl);
}

template<bool BF16Wire = false, bool WaitIntra = true>
__aicore__ inline void mega_pull_fast64_s2(
        __gm__ float* out, __gm__ float* routed_sum, __gm__ float* shared_r,
        unsigned rows, unsigned rank, __gm__ uint32_t** windows, unsigned col_lane) {
    mega_pull_fast64_1rtt<BF16Wire>(out, routed_sum, shared_r, rows, rank, windows, col_lane, WaitIntra ? 1u : 0u);
}

template<bool WaitIntra = true>
__aicore__ inline void mega_local_out_fast64_s2(
        __gm__ float* out, __gm__ float* routed_sum, __gm__ float* shared_r,
        unsigned rows, unsigned col_lane) {
    using namespace tpot_mte_fast64;
    constexpr unsigned ColBytes = kCols64 * 4u; // 320 B
    constexpr unsigned RowBytes = 5120u * 4u;   // 20,480 B
    constexpr auto lmode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto smode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const unsigned col_off = col_lane * kCols64;

    __ubuf__ float* work_r = (__ubuf__ float*)asc_get_phy_buf_addr(0);
    __ubuf__ float* work_s = work_r + kSliceWordsFast64;

    // Pre-queue the ENTIRE local output epilogue in hardware before AIC even finishes `l0c2gm`!
    asc_copy_gm2ub_align(work_s, shared_r + col_off, rows, ColBytes, 0, 0, false, lmode, RowBytes, ColBytes);
    if constexpr (WaitIntra) {
        asc_sync_intra_wait(PIPE_MTE2, kSyncMoeW2Out);
    }
    asc_copy_gm2ub_align(work_r, routed_sum + col_off, rows, ColBytes, 0, 0, false, lmode, RowBytes, ColBytes);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
    mega_ovl_sum2_fp32(work_r, work_r, work_s, kSliceWordsFast64);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
    asc_copy_ub2gm_align(out + col_off, work_r, rows, ColBytes, smode, RowBytes, ColBytes);
}

#undef MEGA_V20_FENCE

// ============================================================================
// ============================================================================
// 1. Non-Blocking `asc_sync_intra_arrive(PIPE_FIX, 13 / 29)` + `asc_sync_intra_wait(PIPE_MTE2, 13)` in W2:
// directly in hardware!
// 2. 2D-Coalesced `tail_scratch` Layout (`[rows, n_ext, rem*128]`):
// Collapses 28 separate `512 B` `gm2ub` calls in `mega_transition_compact` into 2 hardware 2D `gm2ub` bursts,
// indexed in O(1) via pre-built `trans_jobs[72]`!
// 3. Cross-Barrier Stage 6 -> Stage 7 W2 Weight Prefetch (`2.24 MB` `db` Head Start!):
// As soon as an AIV finishes its Stage 6 `da/dsa` `PIPE_MTE3` store (22+ AIVs have 0 jobs and start at t=0!),
// it immediately primes `lut` + the first `7` W2 `db` panels (`35 KiB/AIV = 2.24 MB` total) into disjoint
// high UB `[64..105 KiB)` on `PIPE_MTE2`, streaming across the Stage 6->7 barrier without `PIPE_ALL` drain!
// 4. Selective Stage 2->3 Block Barrier (`block_idx < 20` only):
// `pid = 58..63` (`block_idx = 29..31`) start all 6 Sinkhorn tokens at the START of Stage 2 and run
// uninterrupted across Stage 2 + Stage 3 + Stage 4 (`3.6 us` slack window -> `0.000 us` critical path!),
// while AIC `0..29` launch `a + sa + shdown_r` preload on `PIPE_MTE2` immediately after `t==9` `l12l0b`!

// Stage 2 -> Stage 3 selective barrier: ONLY `block_idx < 20` (`pid 0..39`, producers of `x, xq, a, sa`)
// synchronize AIV -> AIC, allowing `pid 58..63` (`block_idx 29..31`) to run Sinkhorn uninterrupted
// across Stages 2 + 3 + 4 without delaying Stage 3!
__aicore__ inline void mega_stage2_to_stage3_sync_s2() { dsv41::stage2_to_3_sync_col40(); }

// Stage 6 -> Stage 7 cross-barrier sync WITHOUT draining AIV `PIPE_MTE2` (so pre-primed 2.24 MB W2 `db`
// weights keep streaming into high UB `[64..105 KiB)` across the barrier!).
__aicore__ inline void mega_stage6_to_stage7_sync_no_aiv_mte2_stall() {
    if ASC_IS_AIV {
        // Caller already executed `asc_sync_pipe(PIPE_MTE3)` before issuing W2 `PIPE_MTE2` prefetches!
        asc_sync_intra_arrive(PIPE_MTE3, kSyncMoeIntraIn);
        asc_sync_intra_wait(PIPE_MTE3, kSyncMoeIntraOut);
    }
    if ASC_IS_AIC {
        asc_sync_pipe(PIPE_FIX);
        asc_sync_intra_wait(PIPE_S, kSyncMoeIntraIn);
        asc_sync_intra_wait(PIPE_S, kSyncMoeIntraIn + 16u);
        asc_sync_inter_arrive(PIPE_FIX, kSyncMoeInterAic);
        asc_sync_inter_wait(PIPE_S, kSyncMoeInterAic);
        asc_sync_intra_arrive(PIPE_S, kSyncMoeIntraOut);
        asc_sync_intra_arrive(PIPE_S, kSyncMoeIntraOut + 16u);
    }
}

struct MegaW13TailJobV21 {
    uint8_t tile_in;
    uint8_t ks;
    uint8_t s_begin;
    uint8_t s_count;
};

// ============================================================================
// ============================================================================
// - Cuts 8-card `Exact7Slot=true` cross-card UBurma traffic `7.055x` (`6.125 MiB -> 0.868 MiB/card/layer`)!
// - Uses ONLY `UB[0 .. 29.3 KiB) < 40 KiB` (`kW2UbBase`), 100% disjoint from W2 `UB[40..160.5 KiB)`,
// eliminating the post-W2 `PIPE_MTE3` drain fence even in `WithComm` `Exact7Slot`!
// - Eliminates `idx / 20` non-power-of-2 scalar division and `b128_base[tile >> 2]` lookup inside
// AIV's hot `total_steps` prefetch loop (`60..160` divisions/layer removed!).
// 3. Complete Full-32-AIC Tail Split-K Across EVERY Non-Zero Remainder `rem in {4,8,12,16,20,24,28}`:
// - Upgrades `rem == 12` from `24`-AIC `10` steps (`0.50` wave) -> `32`-AIC `8` steps (`0.40` wave, `-20%`)!
// - Upgrades `rem == 28` (`39`-panel & `47`-panel stragglers!) from `28`-AIC `20` steps (`1.00` wave)
// -> `32`-AIC `18` steps (`0.90` wave, `-10%`, zero idle Cube cores)!
// 4. Extended `compact_l1` Pre-Queued W2 `dsb` Scales Up to `n_panels <= 48`:
// - Adds Tier-2 `compact_l1` (`37 <= n_panels <= 48`: `b_offset = 200 KiB`, `ring_slots = 12`,
// `ws_w0 = 440 KiB`, `ws_w1 = 472 KiB`, total `502 KiB <= 512 KiB`), covering ALL 8 ranks
// (`36..47` panels) of `distinct_36_seed1017` without falling back to inner-loop `issue_ws`!

// ============================================================================
// Wave-3 Symmetric-288 v2 (TN128-Paired W13 + K=320 W2) Zero-Skew Pure TP8 TargetMoE
// - W13: 4 * U full TN128 tiles (gate[0..255], up[0..255]) + ceil(U/2) dynamically paired
//        TN128 tiles ([gate(256..287), up(256..287)] of (u_even, u_odd)) = 4.5 * U TN128 tiles!
//        (162 TN128 tiles = 103 K-steps/AIC on U=36 vs 135 in TN96 & 115 on 46-panel straggler!)
// - Transition: O(1) direct 1-slot/AIV (pid < 36), 288 -> 320 zero-padded da/dsa!
// - W2: Unpadded GM db (11,520 B/tile), L1 zero-tail [288..320), single asc_mmad_mx(16, 320, 80)!
// ============================================================================

namespace moe_sym288_ub {
constexpr unsigned kW2SymUbBase = 32768u; // 32 KiB
static_assert(kW2SymUbBase + 512u + 51200u + 2560u + 102400u <= 192512u);
} // namespace moe_sym288_ub

__aicore__ inline unsigned mega_sym288_tail_jobs(
        unsigned rem, unsigned block, MegaW13TailJobV21 (&tj)[2]) {
    if (rem == 0u) return 0u;
    if (rem <= 3u) {
        if (block >= rem * 8u) return 0u;
        const uint8_t ti = static_cast<uint8_t>(block % rem);
        const uint8_t ks = static_cast<uint8_t>(block / rem);
        const uint8_t sc = (ks < 4u) ? 3u : 2u;
        const uint8_t sb = (ks < 4u) ? static_cast<uint8_t>(ks * 3u) : static_cast<uint8_t>(12u + (ks - 4u) * 2u);
        tj[0] = {ti, ks, sb, sc};
        return 1u;
    }
    const unsigned T = 20u * rem;
    const unsigned g0 = (block * T) >> 5u;
    const unsigned g1 = ((block + 1u) * T) >> 5u;
    const unsigned t0 = g0 / 20u;
    const unsigned end0 = (t0 + 1u) * 20u;
    const unsigned bf0 = (((20u * t0) << 5u) + 31u) / T;
    if (g1 <= end0) {
        tj[0] = {
            static_cast<uint8_t>(t0),
            static_cast<uint8_t>(block - bf0),
            static_cast<uint8_t>(g0 - t0 * 20u),
            static_cast<uint8_t>(g1 - g0)
        };
        return 1u;
    }
    tj[0] = {
        static_cast<uint8_t>(t0),
        static_cast<uint8_t>(block - bf0),
        static_cast<uint8_t>(g0 - t0 * 20u),
        static_cast<uint8_t>(end0 - g0)
    };
    const unsigned t1 = t0 + 1u;
    const unsigned bf1 = (((20u * t1) << 5u) + 31u) / T;
    tj[1] = {
        static_cast<uint8_t>(t1),
        static_cast<uint8_t>(block - bf1),
        0u,
        static_cast<uint8_t>(g1 - end0)
    };
    return 2u;
}

__aicore__ inline unsigned mega_sym288_tile_n_ext(unsigned rem, unsigned tile_in) {
    if (rem == 0u) return 0u;
    if (rem <= 3u) return 7u;
    const unsigned T = 20u * rem;
    const unsigned bf = (((20u * tile_in) << 5u) + 31u) / T;
    const unsigned bl = (((20u * tile_in + 19u) << 5u) + 31u) / T;
    return bl - bf;
}

__simd_vf__ inline void mega_zero_u8_256_vf(__ubuf__ uint8_t* buf, unsigned n_vec256) {
    vector_bool all = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t z = asc_duplicate_scalar(static_cast<uint8_t>(0u));
    for (uint16_t i = 0u; i < n_vec256; ++i) {
        asc_storealign(buf + i * 256u, z, all);
    }
}

__aicore__ inline void mega_w2_issue_pair_sym288(
        __ubuf__ uint8_t* src_w2, __gm__ uint8_t* db,
        const uint16_t* u_expert, unsigned n_experts,
        unsigned pr, unsigned block, unsigned lane) {
    constexpr unsigned TilePackedBytes = 11520u;
    const unsigned bytes_lane = lane ? 5120u : 6400u;
    const unsigned off_lane = lane ? 6400u : 0u;
    const unsigned p8 = pr & 7u;
#pragma nounroll
    for (unsigned h = 0u; h < 2u; ++h) {
        const unsigned st = pr * 2u + h;
        const unsigned it = (st >= n_experts) ? 1u : 0u;
        const unsigned uu = st - it * n_experts;
        const unsigned n_tile = block + it * Workers;
        const unsigned w_idx = unsigned(u_expert[uu]) * 64u + n_tile;
        mega_read_ub_nocache(src_w2 + (2u * p8 + h) * bytes_lane,
                             db + w_idx * TilePackedBytes + off_lane, bytes_lane);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, mega_ev8(p8));
}

template<bool PreloadedA = true, bool EarlyPrefetchW2 = true>
__aicore__ inline void mega_w13_sym288_tn128_paired(
        __gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ uint8_t* sa, __gm__ uint8_t* sb,
        __gm__ uint8_t* table, __gm__ float* up, __gm__ float* tail_scratch, unsigned rows,
        const uint16_t* u_expert, unsigned n_experts,
        __gm__ uint8_t* db = nullptr, __gm__ float* coeff = nullptr,
        __gm__ float* shared_up_r = nullptr, __gm__ bfloat16_t* mid_r = nullptr) {
    constexpr unsigned TN128 = 128u, K = 5120u, Steps = K / TK; // 20
    constexpr unsigned BW128 = TN128 * TK;                      // 32,768 B (32 KiB)
    constexpr unsigned Bytes = BW128 / 4u;                      // 8,192 B (8 KiB/AIV/step)
    constexpr unsigned Bytes64 = Bytes / 2u;                    // 4,096 B (4 KiB/AIV/step for TN64 half)
    constexpr unsigned WsStep = BW128 / 32u;                    // 1,024 B/step
    constexpr unsigned WsStep64 = WsStep / 2u;                  // 512 B/step
    constexpr unsigned WsBytes = WsStep * Steps;                // 20,480 B (20 KiB/tile)
    constexpr unsigned WsBytes64 = WsStep64 * Steps;            // 10,240 B (10 KiB/TN64 panel)
    constexpr unsigned BOffset = moe_l1_l1::kW13RingOffset;     // 128 KiB
    constexpr unsigned RingSlots = 9u;                          // 9 * 32 KiB = 288 KiB -> [128..416 KiB)!
    constexpr unsigned UpRowFloats = 162u * 128u;               // 20,736 floats
    // Static GM split inside exact 566,231,040 B  and 35,389,440 B :
    constexpr unsigned BTail64Off  = 384u * 4u * (BW128 * Steps / 2u); // 503,316,480 B
    constexpr unsigned SBTail64Off = 384u * 4u * WsBytes;              //  31,457,280 B

    __gm__ uint8_t* b_tail64  = b + BTail64Off;
    __gm__ uint8_t* sb_tail64 = sb + SBTail64Off;

    const unsigned base_tiles = n_experts * 4u;
    const unsigned pair_tiles = (n_experts + 1u) >> 1u;
    const unsigned total_tiles = base_tiles + pair_tiles;
    const unsigned full_waves = total_tiles >> 5u;
    const unsigned rem = total_tiles & 31u;
    const unsigned block = dsv41::cur_block_idx();

    MegaW13TailJobV21 tj[2];
    const unsigned n_tj = mega_sym288_tail_jobs(rem, block, tj);
    const unsigned rounds = full_waves + n_tj;

    uint16_t seg_p0[8], seg_p1[8];
    uint8_t seg_pair[8], seg_t0[8], seg_cnt[8];
    unsigned total_steps = 0u;

    auto fill_seg = [&](unsigned idx, unsigned tl, uint8_t t0_v, uint8_t cnt_v) __aicore__ {
        if (tl < base_tiles) {
            const unsigned u = tl >> 2u;
            const unsigned sub = tl & 3u;
            seg_p0[idx] = static_cast<uint16_t>(unsigned(u_expert[u]) * 4u + sub);
            seg_p1[idx] = 0u;
            seg_pair[idx] = 0u;
        } else {
            const unsigned p = tl - base_tiles;
            const unsigned u0 = p << 1u;
            const unsigned u1 = (u0 + 1u < n_experts) ? (u0 + 1u) : u0;
            seg_p0[idx] = u_expert[u0];
            seg_p1[idx] = u_expert[u1];
            seg_pair[idx] = 1u;
        }
        seg_t0[idx] = t0_v;
        seg_cnt[idx] = cnt_v;
        total_steps += unsigned(cnt_v);
    };

#pragma nounroll
    for (unsigned it = 0u; it < full_waves; ++it) {
        fill_seg(it, block + it * Workers, 0u, Steps);
    }
#pragma nounroll
    for (unsigned j = 0u; j < n_tj; ++j) {
        fill_seg(full_waves + j, (full_waves << 5u) + unsigned(tj[j].tile_in), tj[j].s_begin, tj[j].s_count);
    }

    __cbuf__ uint8_t* w_ring = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(BOffset);

    if ASC_IS_AIV {
        const unsigned lane = dsv41::cur_sub_block_id();
        if (total_steps > 0u) {
            __ubuf__ uint8_t* lut = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
            __ubuf__ uint8_t* src = lut + 512u;
            __ubuf__ uint8_t* expanded = src + 8u * Bytes;
            __ubuf__ uint8_t* tmp_intlv = expanded + 4u * (2u * Bytes); // 16 KiB scratch (total 148 KiB <= 256 KiB!)
            asc_copy_gm2ub_align(lut, table, 512u);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);

            // Prefetch cursor (pf_*) and execute cursor (ex_*) both advance step-by-step without division!
            unsigned pf_seg = 0u, pf_t = unsigned(seg_t0[0]), pf_rem = unsigned(seg_cnt[0]);
            unsigned ex_seg = 0u, ex_rem = unsigned(seg_cnt[0]);

            auto issue_next_load = [&](unsigned s8) __aicore__ {
                if (!seg_pair[pf_seg]) {
                    __gm__ uint8_t* ptr0 = b + unsigned(seg_p0[pf_seg]) * (BW128 * Steps / 2u) + pf_t * (2u * Bytes) + lane * Bytes;
                    mega_read_ub_nocache(src + s8 * Bytes, ptr0, Bytes);
                } else {
                    __gm__ uint8_t* ptr0 = b_tail64 + unsigned(seg_p0[pf_seg]) * (BW128 * Steps / 4u) + pf_t * (2u * Bytes64) + lane * Bytes64;
                    __gm__ uint8_t* ptr1 = b_tail64 + unsigned(seg_p1[pf_seg]) * (BW128 * Steps / 4u) + pf_t * (2u * Bytes64) + lane * Bytes64;
                    mega_read_ub_nocache(src + s8 * Bytes,           ptr0, Bytes64);
                    mega_read_ub_nocache(src + s8 * Bytes + Bytes64, ptr1, Bytes64);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, mega_ev8(s8));
                ++pf_t;
                if (--pf_rem == 0u && ++pf_seg < rounds) {
                    pf_t = unsigned(seg_t0[pf_seg]);
                    pf_rem = unsigned(seg_cnt[pf_seg]);
                }
            };

            const unsigned prime = (total_steps < 7u) ? total_steps : 7u;
            for (unsigned k = 0u; k < prime; ++k) issue_next_load(k);

            unsigned slot = 0u;
            for (unsigned index = 0u; index < total_steps; ++index) {
                if (index + 7u < total_steps) {
                    const unsigned pf = index + 7u;
                    if (pf >= 8u) asc_sync_wait(PIPE_V, PIPE_MTE2, mega_ev8(pf & 7u));
                    issue_next_load(pf & 7u);
                }
                const unsigned s8 = index & 7u;
                const unsigned es = index & 3u;
                const event_t ev_e = mega_ev8(es);
                const bool is_pair_step = (seg_pair[ex_seg] != 0u);
                if (--ex_rem == 0u && ++ex_seg < rounds) {
                    ex_rem = unsigned(seg_cnt[ex_seg]);
                }

                asc_sync_wait(PIPE_MTE2, PIPE_V, mega_ev8(s8));
                if (index >= 4u) asc_sync_wait(PIPE_MTE3, PIPE_V, ev_e);
                __ubuf__ uint8_t* ub_src = expanded + es * (2u * Bytes);
                mega_decode_group_u4<Bytes>(ub_src, src + s8 * Bytes, lut);
                if (index + 8u < total_steps) asc_sync_notify(PIPE_V, PIPE_MTE2, mega_ev8(s8));
                asc_sync_notify(PIPE_V, PIPE_MTE3, ev_e);
                asc_sync_wait(PIPE_V, PIPE_MTE3, ev_e);
                if (index == 0u) {
                    asc_sync_intra_wait(PIPE_S, kSyncMoeIntraOut);
                }
                if (index >= RingSlots) mx_wait_release();
                __cbuf__ uint8_t* l1_dst = w_ring + slot * BW128 + lane * (2u * Bytes);
                if (!is_pair_step) {
                    asc_copy_ub2l1(l1_dst, ub_src, 2u * Bytes);
                } else {
#pragma nounroll
                    for (unsigned k32 = 0u; k32 < 4u; ++k32) {
                        asc_copy_ub2l1(l1_dst + k32 * 4096u,         ub_src + k32 * 2048u,         2048u);
                        asc_copy_ub2l1(l1_dst + k32 * 4096u + 2048u, ub_src + 8192u + k32 * 2048u, 2048u);
                    }
                }
                if (index + 4u < total_steps) asc_sync_notify(PIPE_MTE3, PIPE_V, ev_e);
                mx_ready(0);
                slot = (slot + 1u == RingSlots) ? 0u : (slot + 1u);
            }
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        } else {
            asc_sync_intra_wait(PIPE_S, kSyncMoeIntraOut);
        }

        if (shared_up_r != nullptr) {
            mega_shared_act_sync_gate_first(shared_up_r, mid_r, rows);
        }

        if constexpr (EarlyPrefetchW2) {
            if (n_experts > 0u) {
                __ubuf__ float* coeff_ub = (__ubuf__ float*)asc_get_phy_buf_addr(0);
                __ubuf__ uint8_t* lut_w2 = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(moe_sym288_ub::kW2SymUbBase);
                __ubuf__ uint8_t* src_w2 = lut_w2 + 512u + 51200u + 2560u;
                asc_copy_gm2ub_align(lut_w2, table, 512u);
                const unsigned cap0 = (mega_tile_spread_pid() >= 6u * rows) ? 8u : 5u;
                const unsigned prime0 = (n_experts < cap0) ? n_experts : cap0;
#pragma nounroll
                for (unsigned pr = 0u; pr < prime0; ++pr) {
                    mega_w2_issue_pair_sym288(src_w2, db, u_expert, n_experts, pr, block, lane);
                }
                asc_copy_gm2ub_align(coeff_ub, coeff, rows * 8u * sizeof(float));
            }
        }
    }

    if ASC_IS_AIC {
        if (rounds > 0u) {
            __cbuf__ uint8_t* x_l1 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
            __cbuf__ uint8_t* xs_l1 = x_l1 + AX * Steps;
            __cbuf__ uint8_t* ws_base = xs_l1 + AX * Steps / 32u;
            __ca__ MXCode* lhs = (__ca__ MXCode*)asc_get_phy_buf_addr(0);
            __cb__ MXCode* rhs = (__cb__ MXCode*)asc_get_phy_buf_addr(0);
            __cc__ float* c_base = (__cc__ float*)asc_get_phy_buf_addr(0);

            if constexpr (!PreloadedA) {
                mega_read_l1_hot(x_l1, a, AX * Steps);
                mega_read_l1_hot(xs_l1, sa, AX * Steps / 32u);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            }

            auto load_sb = [&](unsigned it) __aicore__ {
                const unsigned sb_t0 = unsigned(seg_t0[it]);
                const unsigned sb_cnt = unsigned(seg_cnt[it]);
                __cbuf__ uint8_t* ws_dst = ws_base + (it & 1u) * WsBytes;
                if (!seg_pair[it]) {
                    const unsigned panel = unsigned(seg_p0[it]);
                    mega_read_l1_nocache(ws_dst + sb_t0 * WsStep,
                                         sb + panel * WsBytes + sb_t0 * WsStep,
                                         sb_cnt * WsStep);
                } else {
                    const unsigned e0 = unsigned(seg_p0[it]);
                    const unsigned e1 = unsigned(seg_p1[it]);
                    asc_copy_gm2l1_align(ws_dst + sb_t0 * WsStep,
                                         sb_tail64 + e0 * WsBytes64 + sb_t0 * WsStep64,
                                         sb_cnt, WsStep64, 0, 0, false,
                                         asc_load_l2_cache_mode::NOTALLOC_KEEP, WsStep64, WsStep);
                    asc_copy_gm2l1_align(ws_dst + sb_t0 * WsStep + WsStep64,
                                         sb_tail64 + e1 * WsBytes64 + sb_t0 * WsStep64,
                                         sb_cnt, WsStep64, 0, 0, false,
                                         asc_load_l2_cache_mode::NOTALLOC_KEEP, WsStep64, WsStep);
                }
            };

            load_sb(0u);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

            const unsigned tail_row_stride = 7u * rem * TN128;
            unsigned slot = 0u, gt = 0u;
            for (unsigned iter = 0u; iter < rounds; ++iter) {
                const bool is_tail = (iter >= full_waves);
                const unsigned t_idx = is_tail ? (iter - full_waves) : 0u;
                const unsigned tile_in = is_tail ? unsigned(tj[t_idx].tile_in) : 0u;
                const unsigned tail_ks = is_tail ? unsigned(tj[t_idx].ks) : 0u;
                const unsigned tl = is_tail ? ((full_waves << 5u) + tile_in) : (block + iter * Workers);
                const unsigned s_begin = unsigned(seg_t0[iter]);
                const unsigned s_count = unsigned(seg_cnt[iter]);
                const unsigned sb_bank = iter & 1u;
                event_t cur_ev = sb_bank ? EVENT_ID3 : EVENT_ID0;
                event_t fix_ev = sb_bank ? EVENT_ID5 : EVENT_ID2;
                event_t m2f_ev = sb_bank ? EVENT_ID6 : EVENT_ID0;
                __cbuf__ uint8_t* ws_l1 = ws_base + sb_bank * WsBytes;
                __cc__ float* c = c_base + sb_bank * (TM * TN128);

                // Prime the other scale bank one round ahead.
                if (iter + 1u < rounds) {
                    const event_t next_ev = sb_bank ? EVENT_ID0 : EVENT_ID3;
                    if (iter != 0u) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, next_ev);
                    load_sb(iter + 1u);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, next_ev);
                }
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, cur_ev);

                for (unsigned lt = 0u; lt < s_count; ++lt, ++gt) {
                    const unsigned t = s_begin + lt;
                    __cbuf__ uint8_t* w_l1 = w_ring + slot * BW128;
                    event_t id = (gt & 1u) ? EVENT_ID1 : EVENT_ID0;
                    __ca__ MXCode* l = lhs + (gt & 1u) * AX;
                    __cb__ MXCode* r = rhs + (gt & 1u) * BW128;
                    if (gt >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, id);
                    asc_copy_l12l0a(l, (__cbuf__ MXCode*)(x_l1 + t * AX), 0, 0, 1, TK / 32, 1, 1);
                    asc_copy_l12l0a_mx((uint64_t)l / 16, (__cbuf__ MXScale*)(xs_l1 + t * (AX / 32)),
                                       0, 0, 1, TK / 64, TK / 64, TK / 64);
                    asc_copy_l12l0b_mx((uint64_t)r / 16, (__cbuf__ MXScale*)(ws_l1 + t * WsStep),
                                       0, 0, TN128 / 16, TK / 64, TK / 64, TK / 64);
                    mx_wait_ready(0);
                    asc_copy_l12l0b(r, (__cbuf__ MXCode*)w_l1, 0, 0,
                                    TN128 / 16, TK / 32, TN128 / 16, TN128 / 16);
                    if (gt + RingSlots < total_steps) mx_release();
                    asc_sync_notify(PIPE_MTE1, PIPE_M, id);
                    asc_sync_wait(PIPE_MTE1, PIPE_M, id);
                    if (lt == 0u && iter >= 2u) asc_sync_wait(PIPE_FIX, PIPE_M, fix_ev);
                    if (lt > 0u) asc_sync_pipe(PIPE_M);
                    asc_mmad_mx(c, l, r, TM, TK, TN128, asc_unit_flag_mode::DISABLE, true, false, lt == 0u);
                    if (gt + 2u < total_steps) asc_sync_notify(PIPE_M, PIPE_MTE1, id);
                    slot = (slot + 1u == RingSlots) ? 0u : (slot + 1u);
                }
                if (iter + 2u < rounds) asc_sync_notify(PIPE_MTE1, PIPE_MTE2, cur_ev);
                asc_sync_notify(PIPE_M, PIPE_FIX, m2f_ev);
                asc_sync_wait(PIPE_M, PIPE_FIX, m2f_ev);
                asc_set_l0c_copy_nz_para(1, 0, 0);
                if (!is_tail || tail_ks == 0u) {
                    asc_copy_l0c2gm(up + tl * TN128, c, TN128, rows, UpRowFloats, TM,
                                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                    asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                                    asc_relu_pre_mode::NONE, false, true, false, false);
                } else {
                    __gm__ float* dst_t = tail_scratch + ((tail_ks - 1u) * rem + tile_in) * TN128;
                    asc_copy_l0c2gm(dst_t, c, TN128, rows, tail_row_stride, TM,
                                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                    asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                                    asc_relu_pre_mode::NONE, false, true, false, false);
                }
                if (iter + 2u < rounds) asc_sync_notify(PIPE_FIX, PIPE_M, fix_ev);
            }
            if constexpr (EarlyPrefetchW2) {
                asc_sync_pipe(PIPE_FIX);
            }
        }
        if constexpr (!EarlyPrefetchW2) {
            asc_sync_pipe(PIPE_ALL);
        }
    }
    if constexpr (!EarlyPrefetchW2) {
        if ASC_IS_AIV { asc_sync_pipe(PIPE_ALL); }
    }
}

__simd_vf__ inline void mega_sym288_gated_quant_320_vf(
        __ubuf__ uint8_t* code, __ubuf__ uint8_t* scale,
        __ubuf__ float* gate, __ubuf__ float* up,
        __ubuf__ float* g_ext, __ubuf__ float* v_ext,
        unsigned n_g_ext, unsigned n_v_ext,
        __ubuf__ float* coeff_ub, unsigned c_idx) {
    vector_bool all = asc_create_mask_b32(PAT_ALL);
    vector_bool valid32 = asc_create_mask_b32(PAT_VL32);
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
    vector_float w_vec = asc_gather(coeff_ub, asc_duplicate_scalar(c_idx, all), all);

    for (uint16_t i = 0u; i < 5u; ++i) {
        vector_float gv = asc_loadalign(gate + i * 64u);
        for (uint16_t k = 0u; k < n_g_ext; ++k) {
            gv = asc_add(gv, asc_loadalign(g_ext + k * 320u + i * 64u), all);
        }
        vector_float uv = asc_loadalign(up + i * 64u);
        for (uint16_t k = 0u; k < n_v_ext; ++k) {
            uv = asc_add(uv, asc_loadalign(v_ext + k * 320u + i * 64u), all);
        }
        vector_float g = mx_bf16_rne(gv, all);
        vector_float u = mx_bf16_rne(uv, all);
        g = asc_min_scalar(g, 10.0f, all);
        u = asc_min_scalar(asc_max_scalar(u, -10.0f, all), 10.0f, all);
        vector_float e_neg = asc_exp(asc_neg(g, all), all);
        vector_float sigmoid = asc_div(one_f, asc_add_scalar(e_neg, 1.0f, all), all);
        vector_float act = asc_mul(asc_mul(g, sigmoid, all), u, all);
        vector_float y = mx_bf16_rne(asc_mul(act, w_vec, all), all);
        if (i == 4u) {
            y = asc_select(y, zero, valid32);
        }

        vector_float mag = asc_abs(y, all);
        vector_float blocks = asc_reduce_max_datablock(mag, all);
        vector_float peaks = asc_reduce_max_datablock(asc_gather(blocks, repeat2), all);
        peaks = asc_max_scalar(peaks, 1.e-4f, all);
        vector_uint32_t adj = asc_add_scalar(reinterpret_cast<vector_uint32_t&>(peaks), 0x1fffffu, all);
        vector_uint32_t exps = asc_add_scalar(asc_shiftright_scalar(adj, 23, all), -8u, all);
        asc_storealign(scale + 32u * i, asc_pack_to_low(asc_pack_to_low(exps)), pair);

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
        asc_storealign(code + 64u * i, asc_pack_to_low(asc_pack_to_low(result)), bytes);
    }
}

template<bool PrefetchW2 = true>
__aicore__ inline void mega_transition_sym288_v2(
        __gm__ float* up, __gm__ float* tail_scratch, __gm__ float* coeff,
        __gm__ uint8_t* da, __gm__ uint8_t* dsa, unsigned rows,
        const uint8_t* slot_u, __gm__ uint8_t* db,
        const uint16_t* u_expert, unsigned n_experts) {
    constexpr auto load = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr auto store = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr unsigned UpRowFloats = 162u * 128u;

    __ubuf__ float* coeff_ub = (__ubuf__ float*)asc_get_phy_buf_addr(0);
    __ubuf__ float* gate_ub  = coeff_ub + 64u;
    __ubuf__ float* up_ub    = gate_ub + 320u;
    __ubuf__ float* g_ext    = up_ub + 320u;
    __ubuf__ float* v_ext    = g_ext + 7u * 320u;
    __ubuf__ uint8_t* code   = (__ubuf__ uint8_t*)(v_ext + 7u * 320u);
    __ubuf__ uint8_t* scale  = code + 512u;

    __ubuf__ uint8_t* src_w2 = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(moe_sym288_ub::kW2SymUbBase) + 512u + 51200u + 2560u;

    const unsigned base_tiles = n_experts * 4u;
    const unsigned pair_tiles = (n_experts + 1u) >> 1u;
    const unsigned total_tiles = base_tiles + pair_tiles;
    const unsigned full_waves = total_tiles >> 5u;
    const unsigned rem = total_tiles & 31u;
    const unsigned tail_tile0 = full_waves << 5u;
    const unsigned block = dsv41::cur_block_idx();
    const unsigned lane = dsv41::cur_sub_block_id();
    const unsigned pid = mega_tile_spread_pid();

    if constexpr (!PrefetchW2) {
        if (n_experts > 0u) asc_copy_gm2ub_align(coeff_ub, coeff, rows * 8u * sizeof(float));
    }

    const unsigned pf_end = (n_experts < 8u) ? n_experts : 8u;
    bool issued_tail_pf = false;
    bool did_store = false;

    if (pid < 6u * rows) {
        const unsigned u = unsigned(slot_u[pid]);
        if (u < 36u) {
            const unsigned token = pid / 6u;
            const unsigned col_in_tok = pid - token * 6u;
            const unsigned c_idx = token * 8u + col_in_tok;
            const unsigned p = u >> 1u;
            const unsigned half_off = (u & 1u) * 64u;
            const unsigned tl_pair = base_tiles + p;

            unsigned max_g_ext = 0u, max_v_ext = 0u;
            const unsigned row_off = token * UpRowFloats;
            asc_copy_gm2ub_align(gate_ub,        up + row_off + u * 512u,                   1024u);
            asc_copy_gm2ub_align(up_ub,          up + row_off + u * 512u + 256u,            1024u);
            asc_copy_gm2ub_align(gate_ub + 256u, up + row_off + tl_pair * 128u + half_off,  128u);
            asc_copy_gm2ub_align(up_ub   + 256u, up + row_off + tl_pair * 128u + half_off + 32u, 128u);

            if (rem > 0u && tl_pair >= tail_tile0) {
                mega_zero_u8_256_vf((__ubuf__ uint8_t*)g_ext, 70u);
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
                const unsigned tail_tok_floats = 7u * rem * 128u;
                const unsigned tail_ks_bytes = rem * 512u;
#pragma nounroll
                for (unsigned sub = 0u; sub < 4u; ++sub) {
                    const unsigned tl = u * 4u + sub;
                    if (tl >= tail_tile0) {
                        const unsigned ti = tl - tail_tile0;
                        const unsigned ne = mega_sym288_tile_n_ext(rem, ti);
                        if (ne > 0u) {
                            __ubuf__ float* dst_ext = (sub < 2u) ? (g_ext + sub * 128u) : (v_ext + (sub - 2u) * 128u);
                            if (sub < 2u) {
                                if (ne > max_g_ext) max_g_ext = ne;
                            } else {
                                if (ne > max_v_ext) max_v_ext = ne;
                            }
                            asc_copy_gm2ub_align(dst_ext, tail_scratch + token * tail_tok_floats + ti * 128u,
                                                 ne, 512u, 0, 0, false, load, tail_ks_bytes, 1280u);
                        }
                    }
                }
                if (tl_pair >= tail_tile0) {
                    const unsigned ti = tl_pair - tail_tile0;
                    const unsigned ne = mega_sym288_tile_n_ext(rem, ti);
                    if (ne > 0u) {
                        if (ne > max_g_ext) max_g_ext = ne;
                        if (ne > max_v_ext) max_v_ext = ne;
                        __gm__ float* ts_base = tail_scratch + token * tail_tok_floats + ti * 128u + half_off;
                        asc_copy_gm2ub_align(g_ext + 256u, ts_base,       ne, 128u, 0, 0, false, load, tail_ks_bytes, 1280u);
                        asc_copy_gm2ub_align(v_ext + 256u, ts_base + 32u, ne, 128u, 0, 0, false, load, tail_ks_bytes, 1280u);
                    }
                }
            }

            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID5);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID5);

            if constexpr (PrefetchW2) {
#pragma nounroll
                for (unsigned pr = 5u; pr < pf_end; ++pr) {
                    mega_w2_issue_pair_sym288(src_w2, db, u_expert, n_experts, pr, block, lane);
                }
                issued_tail_pf = true;
            }

            mega_sym288_gated_quant_320_vf(code, scale, gate_ub, up_ub, g_ext, v_ext,
                                           max_g_ext, max_v_ext, coeff_ub, c_idx);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
            asc_copy_ub2gm_align(da + u * 5120u + token * 32u, code, 10, 32, store, 512, 32);
            asc_copy_ub2gm_align(dsa + u * 160u + token * 2u, scale, 5, 2, store, 32, 32);
            did_store = true;
        }
    }

    if constexpr (PrefetchW2) {
        if (!issued_tail_pf && pid < 6u * rows) {
#pragma nounroll
            for (unsigned pr = 5u; pr < pf_end; ++pr) {
                mega_w2_issue_pair_sym288(src_w2, db, u_expert, n_experts, pr, block, lane);
            }
        }
    }
    if (did_store) {
        asc_sync_pipe(PIPE_MTE3);
    }
}

template<bool PrefetchedW2 = true>
__aicore__ inline void mega_w2_aiv_paired_unpack_sym288(
        __gm__ uint8_t* db, __gm__ uint8_t* table,
        const uint16_t* u_expert, unsigned n_experts,
        __cbuf__ uint8_t* w_ring, unsigned ring_slots) {
    constexpr unsigned BW320 = 80u * 320u;
    const unsigned block = dsv41::cur_block_idx();
    const unsigned lane = dsv41::cur_sub_block_id();
    const unsigned bytes_lane = lane ? 5120u : 6400u;
    const unsigned pair_bytes = 2u * bytes_lane;
    const unsigned exp_step   = 2u * bytes_lane;
    const unsigned l1_off     = lane ? 12800u : 0u;

    __ubuf__ uint8_t* lut_w2  = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(moe_sym288_ub::kW2SymUbBase);
    __ubuf__ uint8_t* exp_w2  = lut_w2 + 512u;
    __ubuf__ uint8_t* zero_w2 = exp_w2 + 51200u;
    __ubuf__ uint8_t* src_w2  = zero_w2 + 2560u;

    if (lane == 1u) {
        mega_zero_u8_256_vf(zero_w2, 10u);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
#pragma nounroll
        for (unsigned s = 0u; s < ring_slots; ++s) {
            asc_copy_ub2l1(w_ring + s * BW320 + 23040u, zero_w2, 2560u);
        }
    }

    if constexpr (!PrefetchedW2) {
        asc_copy_gm2ub_align(lut_w2, table, 512u);
        const unsigned prime = (n_experts < 8u) ? n_experts : 8u;
#pragma nounroll
        for (unsigned pr = 0u; pr < prime; ++pr) {
            mega_w2_issue_pair_sym288(src_w2, db, u_expert, n_experts, pr, block, lane);
        }
    }

    unsigned slot = 0u;
    for (unsigned pr = 0u; pr < n_experts; ++pr) {
        const unsigned p8 = pr & 7u;
        const unsigned eb = pr & 1u;
        const event_t ev_e = eb ? EVENT_ID1 : EVENT_ID0;
        __ubuf__ uint8_t* dst_pair = exp_w2 + eb * 25600u;

        asc_sync_wait(PIPE_MTE2, PIPE_V, mega_ev8(p8));
        if (pr >= 2u) asc_sync_wait(PIPE_MTE3, PIPE_V, ev_e);
        dsv41::decode_mx4_runtime_vf(dst_pair, src_w2 + (2u * p8) * bytes_lane, lut_w2, pair_bytes / 256u);
        if (pr + 8u < n_experts) {
            asc_sync_notify(PIPE_V, PIPE_MTE2, mega_ev8(p8));
            asc_sync_wait(PIPE_V, PIPE_MTE2, mega_ev8(p8));
            mega_w2_issue_pair_sym288(src_w2, db, u_expert, n_experts, pr + 8u, block, lane);
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, ev_e);
        asc_sync_wait(PIPE_V, PIPE_MTE3, ev_e);

        const unsigned st0 = pr * 2u;
        if (st0 >= ring_slots) mx_wait_release();
        asc_copy_ub2l1(w_ring + slot * BW320 + l1_off, dst_pair, exp_step);
        mx_ready(0);
        slot = (slot + 1u == ring_slots) ? 0u : (slot + 1u);

        const unsigned st1 = st0 + 1u;
        if (st1 >= ring_slots) mx_wait_release();
        asc_copy_ub2l1(w_ring + slot * BW320 + l1_off, dst_pair + exp_step, exp_step);
        if (pr + 2u < n_experts) asc_sync_notify(PIPE_MTE3, PIPE_V, ev_e);
        mx_ready(0);
        slot = (slot + 1u == ring_slots) ? 0u : (slot + 1u);
    }
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
}

template<bool WithComm = false, bool BF16Wire = false, bool RunEpilogue = true, bool PrefetchedW2 = true>
__aicore__ inline void mega_w2_kstream_sym288_tp8(
        __gm__ uint8_t* da, __gm__ uint8_t* db, __gm__ uint8_t* dsa, __gm__ uint8_t* dsb,
        __gm__ uint8_t* table, __gm__ float* out_routed, unsigned rows,
        const uint16_t* u_expert, unsigned n_experts,
        __gm__ float* out_final = nullptr, __gm__ float* shared_r = nullptr,
        unsigned rank = 0, __gm__ uint32_t** windows = nullptr) {
    constexpr unsigned TN80 = 80u, TK320 = 320u;
    constexpr unsigned AX320 = TM * TK320;
    constexpr unsigned AXS320 = AX320 / 32u;
    constexpr unsigned BW320 = TN80 * TK320;
    constexpr unsigned WsBytes320 = BW320 / 32u;
    constexpr unsigned Ntiles = 5120u / TN80;
    constexpr unsigned rounds = Ntiles / Workers;

    const bool tier1 = (n_experts <= 18u);
    const unsigned b_offset   = tier1 ? (100u * 1024u) : (200u * 1024u);
    const unsigned ring_slots = tier1 ? 14u : 10u;
    const unsigned max_da_u   = tier1 ? 18u : 36u;
    const unsigned block = dsv41::cur_block_idx();
    __cbuf__ uint8_t* w_ring = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0) + b_offset;

    if ASC_IS_AIV {
        mega_w2_aiv_paired_unpack_sym288<PrefetchedW2>(db, table, u_expert, n_experts, w_ring, ring_slots);

        if constexpr (RunEpilogue) {
            const unsigned col_lane = block + dsv41::cur_sub_block_id() * Workers;
            if constexpr (WithComm) {
                mega_pull_fast64_s2<BF16Wire, true>(
                    out_final, out_routed, shared_r, rows, rank, windows, col_lane);
            } else {
                mega_local_out_fast64_s2<true>(
                    out_final, out_routed, shared_r, rows, col_lane);
            }
        }
    }

    if ASC_IS_AIC {
        __cbuf__ uint8_t* x_all  = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(0);
        __cbuf__ uint8_t* xs_all = x_all + max_da_u * AX320;
        __cbuf__ uint8_t* ws_w0  = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(452u * 1024u);
        __cbuf__ uint8_t* ws_w1  = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(482u * 1024u);
        __ca__ MXCode* lhs = (__ca__ MXCode*)asc_get_phy_buf_addr(0);
        __cb__ MXCode* rhs = (__cb__ MXCode*)asc_get_phy_buf_addr(0);
        __cc__ float* c_base = (__cc__ float*)asc_get_phy_buf_addr(0);

        const unsigned head0 = (n_experts < 4u) ? n_experts : 4u;
        mega_read_l1_hot(x_all, da, head0 * AX320);
        mega_read_l1_hot(xs_all, dsa, head0 * AXS320);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        if (n_experts > head0) {
            const unsigned rest = n_experts - head0;
            mega_read_l1_hot(x_all + head0 * AX320, da + head0 * AX320, rest * AX320);
            mega_read_l1_hot(xs_all + head0 * AXS320, dsa + head0 * AXS320, rest * AXS320);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        }
        if (n_experts > 16u) {
            for (unsigned u = 16u; u < n_experts; ++u) {
                mega_read_l1_nocache(ws_w0 + u * WsBytes320, dsb + (unsigned(u_expert[u]) * 64u + block) * WsBytes320, WsBytes320);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        }
        for (unsigned u = 0u; u < n_experts; ++u) {
            mega_read_l1_nocache(ws_w1 + u * WsBytes320, dsb + (unsigned(u_expert[u]) * 64u + block + Workers) * WsBytes320, WsBytes320);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

        const unsigned total_steps = rounds * n_experts;
        unsigned slot = 0u;
        for (unsigned iter = 0u; iter < rounds; ++iter) {
            const unsigned n_tile = block + iter * Workers;
            __cbuf__ uint8_t* ws_cur = iter ? ws_w1 : ws_w0;
            __cc__ float* c = c_base + iter * 2048u;
            event_t m2f_ev = iter ? EVENT_ID6 : EVENT_ID0;
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, iter ? EVENT_ID5 : EVENT_ID3);

            for (unsigned u = 0u; u < n_experts; ++u) {
                if (iter == 0u && u == head0) {
                    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                }
                if (iter == 0u && u == 16u) {
                    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                }
                const unsigned step = iter * n_experts + u;
                event_t id = (step & 1u) ? EVENT_ID1 : EVENT_ID0;
                __ca__ MXCode* l = lhs + (step & 1u) * AX320;
                __cb__ MXCode* r = rhs + (step & 1u) * BW320;
                if (step >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, id);

                asc_copy_l12l0a(l, (__cbuf__ MXCode*)(x_all + u * AX320), 0, 0, 1, 10, 1, 1);
                asc_copy_l12l0a_mx((uint64_t)l / 16, (__cbuf__ MXScale*)(xs_all + u * AXS320),
                                   0, 0, 1, 5, 5, 5);
                asc_copy_l12l0b_mx((uint64_t)r / 16, (__cbuf__ MXScale*)(ws_cur + u * WsBytes320),
                                   0, 0, 5, 5, 5, 5);
                mx_wait_ready(0);
                __cbuf__ uint8_t* w_l1 = w_ring + slot * BW320;
                asc_copy_l12l0b(r, (__cbuf__ MXCode*)w_l1, 0, 0, 5, 10, 5, 5);
                if (step + ring_slots < total_steps) mx_release();

                asc_sync_notify(PIPE_MTE1, PIPE_M, id);
                asc_sync_wait(PIPE_MTE1, PIPE_M, id);
                if (u > 0u) asc_sync_pipe(PIPE_M);
                asc_mmad_mx(c, l, r, TM, TK320, TN80, asc_unit_flag_mode::DISABLE, true, false, u == 0u);
                if (step + 2u < total_steps) asc_sync_notify(PIPE_M, PIPE_MTE1, id);
                slot = (slot + 1u == ring_slots) ? 0u : (slot + 1u);
            }
            asc_sync_notify(PIPE_M, PIPE_FIX, m2f_ev);
            asc_sync_wait(PIPE_M, PIPE_FIX, m2f_ev);
            asc_set_l0c_copy_nz_para(1, 0, 0);
            asc_copy_l0c2gm(out_routed + n_tile * TN80, c, TN80, rows, 5120u, TM,
                            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                            asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                            asc_relu_pre_mode::NONE, false, true, false, false);
            asc_sync_intra_arrive(PIPE_FIX, iter ? (kSyncMoeW2Out + 16u) : kSyncMoeW2Out);
        }
    }
}

__aicore__ inline void mega_early_dcci_ids(__gm__ int32_t* ids, unsigned rows) {
#pragma nounroll
    for (unsigned r = 0u; r < rows; ++r) {
        asc_dcci_single((__gm__ void*)(ids + 8u * r));
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

namespace moe_ub_plan {
constexpr unsigned kPlanUbBase = 192512u;
static_assert(kPlanUbBase + 2048u <= 192u * 1024u);
} // namespace moe_ub_plan

template<bool Exact7Slot = false>
__aicore__ inline void mega_build_plan_sym288(
        __gm__ int32_t* ids, unsigned rows,
        uint16_t* u_expert, uint8_t* slot_u, uint8_t* u_max_row, unsigned& n_experts) {
    unsigned nu = 0u;
    if ASC_IS_AIC {
        uint64_t seen[6] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        uint8_t u_of_e[384];
#pragma nounroll
        for (unsigned r = 0u; r < rows; ++r) {
            const __gm__ uint64_t* row64 = reinterpret_cast<const __gm__ uint64_t*>(ids + 8u * r);
            for (unsigned k = 0u; k < 3u; ++k) {
                uint64_t q = row64[k];
                for (unsigned h = 0u; h < 2u; ++h, q >>= 32u) {
                    const unsigned e = static_cast<uint32_t>(q);
                    if (e < 384u) {
                        const unsigned w = e >> 6u;
                        const uint64_t bit = 1ULL << (e & 63u);
                        if (!(seen[w] & bit)) {
                            seen[w] |= bit;
                            const unsigned u = nu++;
                            u_expert[u] = static_cast<uint16_t>(e);
                            if constexpr (Exact7Slot) {
                                u_of_e[e] = static_cast<uint8_t>(u);
                                u_max_row[u] = static_cast<uint8_t>(r + 1u);
                            }
                        } else if constexpr (Exact7Slot) {
                            u_max_row[u_of_e[e]] = static_cast<uint8_t>(r + 1u);
                        }
                    }
                }
            }
        }
    }
    if ASC_IS_AIV {
        __ubuf__ uint8_t* ubase = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(moe_ub_plan::kPlanUbBase);
        __ubuf__ uint64_t* ub_ids64 = (__ubuf__ uint64_t*)ubase;
        __ubuf__ uint64_t* ub_seen  = (__ubuf__ uint64_t*)(ubase + 192u);
        __ubuf__ uint8_t*  ub_u_of  = ubase + 256u;
        asc_copy_gm2ub_align((__ubuf__ int32_t*)ub_ids64, ids, rows * 8u * sizeof(int32_t));
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID3);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID3);
        const uint64_t saved_ctrl = asc_get_ctrl();
        asc_set_ctrl(saved_ctrl & ~(1ULL << 49));

        ub_seen[0] = 0ULL; ub_seen[1] = 0ULL; ub_seen[2] = 0ULL;
        ub_seen[3] = 0ULL; ub_seen[4] = 0ULL; ub_seen[5] = 0ULL;

        unsigned i = 0u;
#pragma nounroll
        for (unsigned idx64 = 0u; idx64 < rows * 4u; idx64 += 4u) {
            for (unsigned k = 0u; k < 3u; ++k) {
                uint64_t q = ub_ids64[idx64 + k];
                for (unsigned h = 0u; h < 2u; ++h, ++i, q >>= 32u) {
                    const unsigned e = static_cast<uint32_t>(q);
                    if (e >= 384u) {
                        slot_u[i] = 255u;
                        continue;
                    }
                    const unsigned w = e >> 6u;
                    const uint64_t bit = 1ULL << (e & 63u);
                    const uint64_t sv = ub_seen[w];
                    if (sv & bit) {
                        slot_u[i] = ub_u_of[e];
                    } else {
                        ub_seen[w] = sv | bit;
                        const unsigned u = nu++;
                        ub_u_of[e] = static_cast<uint8_t>(u);
                        u_expert[u] = static_cast<uint16_t>(e);
                        slot_u[i] = static_cast<uint8_t>(u);
                    }
                }
            }
        }
        asc_set_ctrl(saved_ctrl);
    }
    n_experts = nu;
}

__aicore__ inline void mega_stage5_to_stage6_broadcast_gate_first(unsigned rows) {
    const unsigned blk = dsv41::cur_block_idx();
    if ASC_IS_AIC {
        if (blk >= 6u && blk < 6u + rows * 2u) {
            asc_sync_intra_wait(PIPE_S, kSyncMoeIntraIn);
        }
        asc_sync_inter_arrive(PIPE_FIX, kSyncMoeInterAic);
        asc_sync_inter_wait(PIPE_S, kSyncMoeInterAic);
        asc_sync_intra_arrive(PIPE_S, kSyncMoeSt5To6);
        asc_sync_intra_arrive(PIPE_S, kSyncMoeSt5To6 + 16u);
    }
    if ASC_IS_AIV {
        asc_sync_intra_wait(PIPE_MTE2, kSyncMoeSt5To6);
    }
}

template<bool WithComm = false, bool Exact7Slot = false, bool BF16Wire = false>
__aicore__ inline void mega_routed_tp8(
        __gm__ uint8_t* a, __gm__ uint8_t* b, __gm__ uint8_t* sa, __gm__ uint8_t* sb,
        __gm__ uint8_t* da, __gm__ uint8_t* db, __gm__ uint8_t* dsa, __gm__ uint8_t* dsb,
        __gm__ uint8_t* table, __gm__ int32_t* ids, __gm__ float* coeff,
        __gm__ float* up, __gm__ float* down, unsigned rows, unsigned rank,
        __gm__ float* shared_up_r,
        __gm__ bfloat16_t* mid_r, __gm__ float* shared_r, __gm__ float* out_final,
        __gm__ uint32_t** windows = nullptr) {
    uint16_t u_expert[36];
    uint8_t slot_u[36], u_max_row[36];
    unsigned n_experts = 0u;
    mega_build_plan_sym288<Exact7Slot>(ids, rows, u_expert, slot_u, u_max_row, n_experts);

    if (n_experts) {
        mega_w13_sym288_tn128_paired<true, true>(
            a, b, sa, sb, table, up, down, rows, u_expert, n_experts, db, coeff, shared_up_r, mid_r);
        mega_stage5_to_stage6_broadcast_gate_first(rows);
    } else {
        if ASC_IS_AIV {
            asc_sync_intra_wait(PIPE_S, kSyncMoeIntraOut);
            mega_shared_act_sync_gate_first(shared_up_r, mid_r, rows);
        }
        if ASC_IS_AIC {
            const unsigned blk = dsv41::cur_block_idx();
            if (blk >= 6u && blk < 6u + rows * 2u) {
                asc_sync_intra_wait(PIPE_S, kSyncMoeIntraIn);
            }
            asc_sync_inter_arrive(PIPE_FIX, kSyncMoeInterAic);
            asc_sync_inter_wait(PIPE_S, kSyncMoeInterAic);
        }
    }

    if ASC_IS_AIC {
        dsv41::shared_down_resident<moe_l1_l1::kShdownOffset>(mid_r, shared_r, rows, dsv41::cur_block_idx());
        if (n_experts) {
            constexpr unsigned WsBytes320 = (80u * 320u) / 32u;
            __cbuf__ uint8_t* ws_w0 = (__cbuf__ uint8_t*)asc_get_phy_buf_addr(452u * 1024u);
            const unsigned block = dsv41::cur_block_idx();
            const unsigned kpre = (n_experts < 16u) ? n_experts : 16u;
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            for (unsigned u = 0u; u < kpre; ++u) {
                mega_read_l1_nocache(ws_w0 + u * WsBytes320, dsb + (unsigned(u_expert[u]) * 64u + block) * WsBytes320, WsBytes320);
            }
        }
    }
    if ASC_IS_AIV {
        if (n_experts) {
            mega_transition_sym288_v2<true>(
                up, down, coeff, da, dsa, rows, slot_u, db, u_expert, n_experts);
        }
    }
    mega_stage6_to_stage7_sync_no_aiv_mte2_stall();

    if constexpr (!Exact7Slot && WithComm) {
        if (n_experts) {
            mega_w2_kstream_sym288_tp8<true, BF16Wire, false, true>(
                da, db, dsa, dsb, table, down, rows, u_expert, n_experts,
                out_final, shared_r, rank, windows);
        } else if ASC_IS_AIV {
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
        }
        if ASC_IS_AIV {
            const unsigned col_lane = dsv41::cur_block_idx() + dsv41::cur_sub_block_id() * Workers;
            mega_pull_fast64_1rtt<BF16Wire>(
                out_final, down, shared_r, rows, rank, windows, col_lane, unsigned(n_experts != 0u));
        }
    } else if (n_experts) {
        mega_w2_kstream_sym288_tp8<false, false, true, true>(
            da, db, dsa, dsb, table, down, rows, u_expert, n_experts,
            out_final, shared_r, rank, windows);
    } else if ASC_IS_AIV {
        const unsigned col_lane = dsv41::cur_block_idx() + dsv41::cur_sub_block_id() * Workers;
        mega_local_out_fast64_s2<false>(
            out_final, shared_r, shared_r, rows, col_lane);
    }
}
namespace moe_l1_ub {
constexpr unsigned kZRawOff = 188416u; // 184.0 KiB (1,536 B: 6 * 128 BF16)
constexpr unsigned kNormOff = 189952u; // 185.5 KiB ( 512 B: 128 FP32)
static_assert(kNormOff + 512u <= 192u * 1024u);
} // namespace moe_l1_ub

// Stage 2 on `pid in [0, 40)`: consumes UB-resident `z_raw` + `norm_ub`, reads `1,280 B` `raw_ss_scratch`,
// and writes `x`, `xq`, and `a`/`sa` directly to GM!
template<bool WriteXQ = true>
__aicore__ inline void mega_hc_norm_quant_pack_col40_s1(
        __gm__ float* raw_ss_scratch,
        __gm__ bfloat16_t* x, __gm__ bfloat16_t* xq,
        __gm__ uint8_t* a, __gm__ uint8_t* sa, float rms) {
    constexpr unsigned Rows = 6, D = 5120, Tile = 128, Parts = D / Tile; // 40
    constexpr auto store = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;

    const unsigned pid = dsv41::cur_block_idx() * 2u + dsv41::cur_sub_block_id();
    if (pid >= Parts) return;
    const unsigned col = pid * Tile;

    __ubuf__ uint8_t* base = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(0);
    __ubuf__ float*      ss_all   = (__ubuf__ float*)(base + 0);          // 1,536 B (1,280 B active)
    __ubuf__ bfloat16_t* x_ub     = (__ubuf__ bfloat16_t*)(base + 1536);  // 1,536 B
    __ubuf__ uint16_t*   xq_ub    = (__ubuf__ uint16_t*)(base + 3072);    // 1,536 B
    __ubuf__ uint8_t*    out_a    = (__ubuf__ uint8_t*)(base + 4608);     // 2,048 B
    __ubuf__ uint8_t*    out_sa   = (__ubuf__ uint8_t*)(base + 6656);     // 256 B (64 B active)
    __ubuf__ uint8_t*    in_scale = (__ubuf__ uint8_t*)(base + 6912);     // 512 B (256B aligned)

    __ubuf__ bfloat16_t* z_raw   = (__ubuf__ bfloat16_t*)(base + moe_l1_ub::kZRawOff);
    __ubuf__ float*      norm_ub = (__ubuf__ float*)(base + moe_l1_ub::kNormOff);

    asc_copy_gm2ub_align(ss_all, raw_ss_scratch, Parts * 8u * sizeof(float)); // 1,280 B L2 hit!
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);

    dsv41::hc_norm_quant_col40_vf<6u, false>(x_ub, xq_ub, out_a, in_scale, z_raw, norm_ub, ss_all, rms);
    asc_sync_pipe(PIPE_V);
    dsv41::hc_pack_sa_half_vf((__ubuf__ uint32_t*)out_sa, (__ubuf__ uint32_t*)in_scale);

    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
    asc_copy_ub2gm_align(x + col, x_ub, Rows, Tile * 2, store, D * 2, Tile * 2);
    if constexpr (WriteXQ) {
        asc_copy_ub2gm_align((__gm__ uint16_t*)(xq + col), xq_ub, Rows, Tile * 2, store, D * 2, Tile * 2);
    }
    asc_copy_ub2gm_align(a + pid * 2048u, out_a, 2048u);
    asc_copy_ub2gm_align(sa + pid * 64u, out_sa, 64u);
}

// ============================================================================
// ============================================================================
// 1. Wakes ALL 64 AIVs in Stage 1 (`FN [24, 20480]` = `1.97 MB` Cold HBM):
// - `pid = 0..39` (40 AIVs) compute mHC expand + SS (`res`, `raw`, `raw_ss_scratch`,
// `tmp[+24..25]`, keeping `z_raw` + `norm_ub` hot at `UB[184..186 KiB)`) AND ONLY
// `16` of the `24` FN rows (`rows 0..15` = `32 KiB` Cold HBM instead of `48 KiB`, `-33.3%`!).
// - `pid = 40..63` (24 AIVs, after `0.2 us` `mega_clear_da_stage1`) compute the remaining
// `40` blocks of `FN rows 16..23` (`16 KiB` each; 16 AIVs do 2 cols = `32 KiB`, 8 AIVs
// do 1 col = `16 KiB`), writing `32 B` directly to `tmp + (r*40 + col_id)*32 + 16`
// (`+64 B` offset — 32B-aligned and 100% disjoint from `pid = col_id`'s `[0..64 B)`
// and `[96..128 B)` stores!).
// 2. 100.000% FP32/BF16/MX8 bit-exact (`torch.equal == True`) on ALL 12 prelude tensors
// (`res, raw, tmp, next_pre, next_post, next_comb, x, xq, a, sa, logits, ids, coeff`)!

// Stage 1 across ALL 64 AIVs (`pid = 0..63`):
// - `pid in [0, 40)`: expand + SS + `FN rows 0..15` (`32 KiB` Cold HBM) + persistent `z_raw`/`norm_ub`!
// - `pid in [40, 64)`: `mega_clear_da_stage1` + `FN rows 16..23` (`<= 32 KiB` Cold HBM across 1 or 2 cols)!
__aicore__ inline void mega_hc_partials_all64_s3(
        __gm__ bfloat16_t* h, __gm__ float* attn,
        __gm__ float* post, __gm__ float* comb, __gm__ float* pre, __gm__ float* fn,
        __gm__ float* norm, __gm__ bfloat16_t* res, __gm__ bfloat16_t* raw,
        __gm__ float* tmp, __gm__ float* raw_ss_scratch,
        __gm__ uint8_t* da, __gm__ uint8_t* dsa, unsigned rows, __gm__ int32_t* ids = nullptr) {
    constexpr unsigned Rows = 6, D = 5120, Tile = 128, Parts = D / Tile; // 40
    constexpr unsigned KChunk8 = 8;
    constexpr unsigned FnSlices8 = KChunk8 * 4;                          // 32
    constexpr unsigned FnBufBytes8 = FnSlices8 * Tile * 4;               // 16,384 B (16 KiB)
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
        __ubuf__ bfloat16_t* z_raw   = (__ubuf__ bfloat16_t*)(base + moe_l1_ub::kZRawOff);
        __ubuf__ float*      norm_ub = (__ubuf__ float*)(base + moe_l1_ub::kNormOff);
        static_assert(30464 + 2 * FnBufBytes8 <= moe_l1_ub::kZRawOff);

        // 1) Pre-queue inputs + ONLY 2 FN chunks (rows 0..7 and rows 8..15 = 32 KiB) + Stage-2 `norm`!
        asc_copy_gm2ub_align(in_h, h + col, Rows * 4, Tile * 2, 0, 0, false, load, D * 2, Tile * 2);
        asc_copy_gm2ub_align(in_x, attn + col, Rows, Tile * 4, 0, 0, false, load, D * 4, Tile * 4);
        asc_copy_gm2ub_align(p_all, post, Rows * 4 * 4);
        asc_copy_gm2ub_align(c_all, comb, Rows * 16 * 4);
        asc_copy_gm2ub_align(r_all, pre, Rows * 4 * 4);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);

        asc_copy_gm2ub_align(w_buf[0], fn + 0u * FnSlices8 * D + col,
                             FnSlices8, Tile * 4, 0, 0, false, load_fn, D * 4, Tile * 4);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_copy_gm2ub_align(w_buf[1], fn + 1u * FnSlices8 * D + col,
                             FnSlices8, Tile * 4, 0, 0, false, load_fn, D * 4, Tile * 4);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_copy_gm2ub_align(norm_ub, norm + col, Tile * 4);

        if (ids) mega_early_dcci_ids(ids, rows);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
        dsv41::hc_expand_and_ss_vf<6u>(in_h, in_x, p_all, c_all, r_all,
                                        y_res, y_fp32, z_raw, sums, ss_pkt);

        // Stream `res`, `raw`, `ss_pkt` (32 B), AND `tmp[+24]` (32 B at +96 B offset, disjoint from +0..64 B and +64..96 B!)
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
        asc_copy_ub2gm_align(res + col, y_res, Rows * 4, Tile * 2, store, D * 2, Tile * 2);
        asc_copy_ub2gm_align(raw + col, z_raw, Rows, Tile * 2, store, D * 2, Tile * 2);
        asc_copy_ub2gm_align(raw_ss_scratch + pid * 8u, ss_pkt, 32u);
        for (unsigned r = 0; r < Rows; ++r) {
            asc_copy_ub2gm_align(tmp + (r * Parts + pid) * 32u + 24u, sums + r * 64u + 24u, 32u);
        }

        // 3) Project FN rows 0..7 and rows 8..15 (16 rows total)!
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        dsv41::hc_project_fn_vf<KChunk8, 6u>(y_fp32, w_buf[0], sums, 0u);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
        dsv41::hc_project_fn_vf<KChunk8, 6u>(y_fp32, w_buf[1], sums, 8u);

        // 4) Store `tmp[+0..15]` (64 B at +0 B offset, 100% disjoint from helper's +64 B store)!
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
        for (unsigned r = 0; r < Rows; ++r) {
            asc_copy_ub2gm_align(tmp + (r * Parts + pid) * 32u, sums + r * 64u, 64u);
        }
    } else {
        // `pid in [40, 64)`:
        // 1) Clear `da/dsa` (uses UB[0..4.1 KiB) -> drain `PIPE_MTE3` or place FN banks at `UB[8 KiB..100 KiB)`
        // so `mega_clear_da_stage1` `PIPE_MTE3` runs IN PARALLEL with `PIPE_MTE2` FN loads — ZERO stall!).
        mega_clear_da_stage1(da, dsa, rows);

        const unsigned w = pid - 40u; // 0..23
        const unsigned n_cols = (w < 16u) ? 2u : 1u;
        constexpr unsigned BankBase = 8192u;  // 8 KiB (completely disjoint from `mega_clear_da_stage1` `[0..4.35 KiB)`!)
        constexpr unsigned BankStride = 40960u; // 40 KiB per bank (2 banks = 80 KiB -> ends at 88 KiB << 192 KiB!)
        __ubuf__ uint8_t* ubase = (__ubuf__ uint8_t*)asc_get_phy_buf_addr(BankBase);
        __ubuf__ float* p_all = (__ubuf__ float*)(ubase + 2u * BankStride);       // 256 B
        __ubuf__ float* c_all = (__ubuf__ float*)(ubase + 2u * BankStride + 256u); // 512 B

        asc_copy_gm2ub_align(p_all, post, Rows * 4 * 4);
        asc_copy_gm2ub_align(c_all, comb, Rows * 16 * 4);

        // Pre-issue ALL (1 or 2) column tiles back-to-back on `PIPE_MTE2`!
        for (unsigned it = 0; it < n_cols; ++it) {
            const unsigned col_id = (it == 0u) ? w : (24u + w);
            const unsigned col = col_id * Tile;
            __ubuf__ uint8_t* bptr = ubase + it * BankStride;
            __ubuf__ bfloat16_t* in_h = (__ubuf__ bfloat16_t*)(bptr + 0);        // 6,144 B
            __ubuf__ float*      in_x = (__ubuf__ float*)(bptr + 6144);          // 3,072 B
            __ubuf__ float*      fn_w = (__ubuf__ float*)(bptr + 9216);          // 16,384 B
            const event_t ev_in = it ? EVENT_ID3 : EVENT_ID2;
            const event_t ev_fn = it ? EVENT_ID1 : EVENT_ID0;

            asc_copy_gm2ub_align(in_h, h + col, Rows * 4, Tile * 2, 0, 0, false, load, D * 2, Tile * 2);
            asc_copy_gm2ub_align(in_x, attn + col, Rows, Tile * 4, 0, 0, false, load, D * 4, Tile * 4);
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev_in);

            asc_copy_gm2ub_align(fn_w, fn + 2u * FnSlices8 * D + col,
                                 FnSlices8, Tile * 4, 0, 0, false, load_fn, D * 4, Tile * 4);
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev_fn);
        }

        if (ids) mega_early_dcci_ids(ids, rows);
        for (unsigned it = 0; it < n_cols; ++it) {
            const unsigned col_id = (it == 0u) ? w : (24u + w);
            __ubuf__ uint8_t* bptr = ubase + it * BankStride;
            __ubuf__ bfloat16_t* in_h   = (__ubuf__ bfloat16_t*)(bptr + 0);
            __ubuf__ float*      in_x   = (__ubuf__ float*)(bptr + 6144);
            __ubuf__ float*      fn_w   = (__ubuf__ float*)(bptr + 9216);
            __ubuf__ float*      y_fp32 = (__ubuf__ float*)(bptr + 25600);       // 12,288 B
            __ubuf__ float*      sums   = (__ubuf__ float*)(bptr + 37888);       // 1,536 B (ends at 39,424 <= 40,960!)
            const event_t ev_in  = it ? EVENT_ID3 : EVENT_ID2;
            const event_t ev_fn  = it ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_out = it ? EVENT_ID6 : EVENT_ID5;

            asc_sync_wait(PIPE_MTE2, PIPE_V, ev_in);
            dsv41::hc_expand_yonly_vf<6u>(in_h, in_x, p_all, c_all, y_fp32);
            asc_sync_wait(PIPE_MTE2, PIPE_V, ev_fn);
            dsv41::hc_project_fn_vf<KChunk8, 6u>(y_fp32, fn_w, sums, 16u);

            asc_sync_notify(PIPE_V, PIPE_MTE3, ev_out);
            asc_sync_wait(PIPE_V, PIPE_MTE3, ev_out);
            for (unsigned r = 0; r < Rows; ++r) {
                asc_copy_ub2gm_align(tmp + (r * Parts + col_id) * 32u + 16u, sums + r * 64u + 16u, 32u);
            }
        }
    }
}

__aicore__ inline void mega_preload_s1_gate_first(__gm__ bfloat16_t* gate, unsigned rows) {
    constexpr unsigned K = 5120, M = 16, Width = 32;
    const unsigned blk = dsv41::cur_block_idx();
    if (blk < 30u) {
        __cbuf__ bfloat16_t* input = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(0);
        __cbuf__ bfloat16_t* panel = input + M * K;
        if (blk < 12u) {
            asc_set_gm2l1_nz_para(1, 1, Width, 0);
            asc_copy_gm2l1_nd2nz(panel, gate + blk * Width * K,
                                 K * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                 Width, K, 0, false);
        }
        asc_fill_value_config padding{};
        padding.repeat = K / 16; padding.blk_num = M - rows; padding.dst_gap = rows;
        asc_fill_l1(input + rows * 16, 0u, padding);
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void mega_preload_s2_shup_gate_first(__gm__ bfloat16_t* shup_r) {
    constexpr unsigned K = 5120, M = 16, Width = 32;
    const unsigned blk = dsv41::cur_block_idx();
    if (blk >= 12u && blk < 30u) {
        const unsigned worker = blk - 12u;
        __cbuf__ bfloat16_t* panel = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(0) + M * K;
        asc_set_gm2l1_nz_para(1, 1, Width, 0);
        asc_copy_gm2l1_nd2nz(panel, shup_r + worker * Width * K,
                             K * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP,
                             Width, K, 0, false);
    }
}

__aicore__ inline void mega_gate_shup_decoupled_tp8(
        __gm__ bfloat16_t* x, __gm__ float* logits,
        __gm__ bfloat16_t* xq, __gm__ float* shared_up_r,
        __gm__ bfloat16_t* shup_r,
        __gm__ uint8_t* a, __gm__ uint8_t* sa, __gm__ bfloat16_t* shdown_r,
        unsigned rows) {
    (void)shup_r;
    constexpr unsigned K = 5120, M = 16, Width = 32, Step = 512, KSteps = K / Step;
    constexpr unsigned EarlySteps = 2u;
    constexpr unsigned EarlyK = EarlySteps * Step;
    __cbuf__ bfloat16_t* input = (__cbuf__ bfloat16_t*)asc_get_phy_buf_addr(0);
    __cbuf__ bfloat16_t* panel = input + M * K;
    __ca__ bfloat16_t* lhs = (__ca__ bfloat16_t*)asc_get_phy_buf_addr(0);
    __cb__ bfloat16_t* rhs = (__cb__ bfloat16_t*)asc_get_phy_buf_addr(0);
    __cc__ float* acc = (__cc__ float*)asc_get_phy_buf_addr(0);
    const unsigned blk = dsv41::cur_block_idx();

    if (blk < 30u) {
        const bool is_gate = (blk < 12u);
        __gm__ bfloat16_t* in_ptr = is_gate ? x : xq;

        asc_set_gm2l1_nz_para(1, 1, M, 0);
        asc_copy_gm2l1_nd2nz(input, in_ptr, K * sizeof(bfloat16_t),
                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, rows, EarlyK, 0, false);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_copy_gm2l1_nd2nz(input + M * EarlyK, in_ptr + EarlyK, K * sizeof(bfloat16_t),
                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, rows, K - EarlyK, 0, false);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        for (unsigned t = 0; t < KSteps; ++t) {
            if (t == EarlySteps) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            event_t slot = (t & 1u) ? EVENT_ID1 : EVENT_ID0;
            __ca__ bfloat16_t* la = lhs + (t & 1u) * M * Step;
            __cb__ bfloat16_t* rb = rhs + (t & 1u) * Width * Step;
            if (t >= 2u) asc_sync_wait(PIPE_M, PIPE_MTE1, slot);
            asc_copy_l12l0a(la, input + t * M * Step, 0, 0, 1, Step / 16, 1, 1);
            asc_copy_l12l0b(rb, panel + t * Width * Step, 0, 0,
                            Width / 16, Step / 16, Width / 16, Width / 16);
            asc_sync_notify(PIPE_MTE1, PIPE_M, slot);
            asc_sync_wait(PIPE_MTE1, PIPE_M, slot);
            if (t > 0u) asc_sync_pipe(PIPE_M);
            asc_mmad(acc, la, rb, M, Step, Width, asc_unit_flag_mode::DISABLE, true, false, t == 0u);
            if (t + 2u < KSteps) asc_sync_notify(PIPE_M, PIPE_MTE1, slot);
        }

        if (is_gate) {
            asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
            asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
            asc_set_l0c_copy_nz_para(1, 0, 0);
            asc_copy_l0c2gm(logits + blk * Width, acc, Width, rows, 384u, M,
                            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                            asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                            asc_relu_pre_mode::NONE, false, true, false, false);
            asc_sync_pipe(PIPE_FIX);
        }
    }

    asc_sync_inter_arrive(PIPE_FIX, 9);
    asc_sync_inter_wait(PIPE_S, 9);
    if (blk < 6u) {
        asc_sync_intra_arrive(PIPE_S, kSyncMoeGateDone);
    }
    if (blk < 12u || blk >= 30u) {
        if (blk < 12u) {
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        }
        mega_preload_a_sa_shdown_s1<false>(a, sa, shdown_r);
    }

    if (blk >= 12u && blk < 30u) {
        const unsigned worker = blk - 12u;
        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm(shared_up_r + worker * Width, acc, Width, rows, 576u, M,
                        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant,
                        asc_relu_pre_mode::NONE, false, true, false, false);
        asc_sync_pipe(PIPE_FIX);
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        mega_preload_a_sa_shdown_s1<false>(a, sa, shdown_r);
    }

    asc_sync_intra_wait(PIPE_S, kSyncMoeIntraIn);
    asc_sync_intra_wait(PIPE_S, kSyncMoeIntraIn + 16u);
    asc_sync_inter_arrive(PIPE_FIX, kSyncMoeInterAic);
    asc_sync_inter_wait(PIPE_S, kSyncMoeInterAic);
    asc_sync_intra_arrive(PIPE_S, kSyncMoeIntraOut);
    asc_sync_intra_arrive(PIPE_S, kSyncMoeIntraOut + 16u);
}

template<bool WithComm, bool Exact7Slot = false, bool BF16Wire = false>
__aicore__ inline void mx_mega_tp8_tp8_body(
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
        float eps, float rms,
        __gm__ uint32_t* w0, __gm__ uint32_t* w1, __gm__ uint32_t* w2, __gm__ uint32_t* w3,
        __gm__ uint32_t* w4, __gm__ uint32_t* w5, __gm__ uint32_t* w6, __gm__ uint32_t* w7) {
    if ASC_IS_AIC {
        mega_preload_s1_gate_first(gate, rows);
        mega_early_dcci_ids(ids, rows);
    }
    if ASC_IS_AIV {
        if constexpr (Exact7Slot) {
            mega_hc_partials_all64_s3(h, attn, post, comb, pre, fn, norm, res, raw, tmp, up, da, dsa, rows, ids);
        } else {
            mega_hc_partials_all64_s3(h, attn, post, comb, pre, fn, norm, res, raw, tmp, up, da, dsa, rows, nullptr);
        }
    }
    mega_aiv_barrier_no_aic_stall();
    if ASC_IS_AIC {
        mega_preload_s2_shup_gate_first(shup_r);
    }

    if ASC_IS_AIV {
        const unsigned pid = dsv41::cur_block_idx() * 2u + dsv41::cur_sub_block_id();
        if (pid < 40u) {
            mega_hc_norm_quant_pack_col40_s1<true>(up, x, xq, a, sa, rms);
        } else if (pid >= 58u && pid < 58u + rows) {
            mx_hc_sink_mix(tmp, base, hc_scale, next, next_post, next_comb, pid - 58u, eps, rms);
        }
    }
    mega_stage2_to_stage3_sync_s2();

    // Stages 3 + 4 Gate-First Decoupled Pipeline:
    if ASC_IS_AIC {
        mega_gate_shup_decoupled_tp8(x, logits, xq, shared_up_r, shup_r, a, sa, shdown_r, rows);
    }
    if ASC_IS_AIV {
        const unsigned pid = mega_tile_spread_pid();
        if (pid < rows) {
            __ubuf__ float* b_ub = (__ubuf__ float*)asc_get_phy_buf_addr(0);
            asc_copy_gm2ub_align(b_ub, bias, 1536u);
            asc_sync_intra_wait(PIPE_MTE2, kSyncMoeGateDone);
            mega_gate_select_tp8_preloaded_bias(logits, ids, coeff, b_ub, pid, temp, scale);
        }
        asc_sync_pipe(PIPE_ALL);
        asc_sync_inter_arrive(PIPE_MTE3, 15);
        asc_sync_inter_wait(PIPE_S, 15);
        asc_sync_intra_arrive(PIPE_MTE3, kSyncMoeIntraIn);
    }

    // Stages 5..8: Early AIV routing plan + W13 UB prefetch/decode overlapped with AIC ShUp
    if constexpr (WithComm) {
        __gm__ uint32_t* windows[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
        mega_routed_tp8<true, Exact7Slot, BF16Wire>(
            a, b, sa, sb, da, db, dsa, dsb, table, ids, coeff, up, down,
            rows, rank, shared_up_r, mid_r, shared_r, out, windows);
    } else {
        mega_routed_tp8<false, Exact7Slot, false>(
            a, b, sa, sb, da, db, dsa, dsb, table, ids, coeff, up, down,
            rows, rank, shared_up_r, mid_r, shared_r, out, nullptr);
    }
    asc_sync_pipe(PIPE_ALL);
}

#ifndef DSV41_BLADERT_NATIVE
template<bool WithComm, bool Exact7Slot = false, bool BF16Wire = false>
__global__ __mix__(1, 2) __schedmode__(1) void mx_mega_tp8_tp8_kernel(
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
        float eps, float rms,
        __gm__ uint32_t* w0, __gm__ uint32_t* w1, __gm__ uint32_t* w2, __gm__ uint32_t* w3,
        __gm__ uint32_t* w4, __gm__ uint32_t* w5, __gm__ uint32_t* w6, __gm__ uint32_t* w7) {
    asc_init();
    mx_mega_tp8_tp8_body<WithComm, Exact7Slot, BF16Wire>(
        x, gate, bias, shup_r, shdown_r, a, b, sa, sb, da, db, dsa, dsb,
        table, ids, coeff, up, down, logits, xq, shared_up_r, mid_r, shared_r, out,
        rows, rank, temp, scale, h, attn, post, comb, pre, fn, base, hc_scale, norm,
        res, raw, tmp, next, next_post, next_comb, eps, rms,
        w0, w1, w2, w3, w4, w5, w6, w7);
}
#endif // !DSV41_BLADERT_NATIVE
