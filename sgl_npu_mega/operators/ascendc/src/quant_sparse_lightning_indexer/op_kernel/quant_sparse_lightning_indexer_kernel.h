// SPDX-License-Identifier: Apache-2.0
// Ascend 950DT (dav-3510) Fused Quantized Sparse Lightning Indexer (`dsv41_qsli`)
// Shared 32-AIC + 64-AIV MIX kernel body for both standalone libdsv41_qsli.so
// and BladeRT native ABI-4 (dsv41_qsli.o).
//
// Replaces 4x quant_sparse_lightning_indexer_dsl (L24/28/32/36, cmp_ratio = 1)
// and eliminates c1a_qsli_metadata + c1_index_page_table!
//
// Three unified, zero-divergence execution paths (all 32 AICs + 64 AIVs agree lockstep):
//   1. Contiguous Short/Medium-Seq Request-Batched Fast Path (seq <= 16,384, q_len <= 6,
//      verified cand[t, 0..cand_len-1] == iota & valid block_tables):
//      - Direct AIC GM -> L1 K/descale_k/descale_q loads (`nd2nz` + `dn2nz`, ZERO AIV scale pack),
//      - Batched M=n_sub*32 x N=128 MMAD + direct L0C -> UB (`copy_matrix_cc_to_ub`, ZERO ws_qk),
//      - 3-token interleaved 128-lane SIMD `vf_reduce` (`asc_loadalign_brc`), 4-way chistv2 Top-K.
//   2. Adaptive Request-Union M<=6 Sparse Path (!all_contig, q_len in [2..6], max_eff <= 139,264,
//      per-request unique block union |Union_b| <= 4,096 and no intra-token duplicate blocks):
//      - Stage 0a (48 AIVs parallel): 4x-unrolled u32 1-bit/block token bitmaps + valid_cnt,
//      - Stage 0b (8 AIVs parallel): 8-iter SIMD OR + nibble-LUT popcount (fast bailout if
//        dup or |Union| > 4,096) + 2-pass `vsqz` compaction + SIMD `bt_ub` validity masking,
//      - Stage 1: Tile-aligned sharding + Request-batched M=n_sub*32 x N=128 Cube + direct
//        L0C -> UB + L2-coalesced `NORMAL_LAST_VICTIM` K-gather (4-6x less K traffic on real
//        128K Verify!) + 3-tok interleaved 128-lane SIMD `vf_reduce` + 16-aligned Top-K.
//   3. General Sparse Path (arbitrary non-contiguous / |Union| > 4,096 / q_len == 1 or > 6):
//      - Request-contiguous 32-AIC work assignment (`block_tables` loaded 1x per request),
//      - Even/odd 128-key tile split across sub0/sub1 -> 1x [32,128]x[128,128] MMAD,
//      - Direct L0C -> UB (`copy_matrix_cc_to_ub`, ZERO ws_qk, ZERO AIV MTE2 load_qk contention),
//      - Double-buffered 2-slot `NORMAL_LAST_VICTIM` K-gather (`T <= 60`, zero `kSyncKConsumed`
//        stall; 1-slot fallback for `61 <= T <= 64`) + 4-slot `blk_vcnt/blk_base` ring + 128-lane SIMD.
//
// BladeRT FFTS+ FlagId hygiene:
//   Uses ONLY BladeRT-safe flags {2/18, 3/19, 4/20, 5/21, 6/22, 7/23, 8, 9}
//   (NEVER touches BladeRT-reserved {11, 12, 13, 14, 27, 28, 29, 30}).
#pragma once

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "indexer_radix_topk.h"

namespace dsv41_qsli_op {

constexpr uint32_t kWorkers = 32u;
constexpr uint32_t kMaxBs = 8u;
constexpr uint32_t kMaxT = 64u;
constexpr uint32_t kHeads = 32u;
constexpr uint32_t kDim = 128u;
constexpr uint32_t kPackedDimBytes = 64u;     // 128 FP4 E2M1 nibbles
constexpr uint32_t kScaleBytesPerTok = 4u;    // 4 x 32-dim E8M0 scales
constexpr uint32_t kMaxTopk = 512u;
constexpr uint32_t kCandBlockSize = 8u;
constexpr uint32_t kMaxCandBlocks = 2048u;
constexpr uint32_t kMaxPagesUb = 2048u;       // covers max_pages <= 1088 (seq_len <= 139,264)
constexpr uint32_t kMaxTotalShards = 128u;    // max T * S across all T in [1, 64]
constexpr uint32_t kMaxHalfShards = 2u * kMaxTotalShards;  // 256 (sub0 & sub1)
constexpr uint32_t kTileCandBlocks = 16u;     // 128 keys/tile
constexpr uint32_t kTileKeys = 128u;
constexpr uint32_t kHalfTileBlocks = 8u;      // 64 keys/sub-AIV (Path 2 cooperative gather)
constexpr uint32_t kHalfTileKeys = 64u;
constexpr uint32_t kBlockFp4Bytes = kCandBlockSize * kPackedDimBytes;     // 512 B
constexpr uint32_t kBlockScaleBytes = kCandBlockSize * kScaleBytesPerTok; // 32 B
constexpr uint32_t kHalfTileFp4Bytes = kHalfTileKeys * kPackedDimBytes;   // 4,096 B
constexpr uint32_t kHalfTileScaleBytes = kHalfTileKeys * kScaleBytesPerTok; // 256 B
constexpr uint32_t kTileFp4Bytes = kTileKeys * kPackedDimBytes;           // 8,192 B
constexpr uint32_t kTileScaleBytes = kTileKeys * kScaleBytesPerTok;       // 512 B
constexpr uint32_t kModeFlagPositionsI64 = 1u;

// Request-batched geometry (Path 1 Contig & Path 2 Union M<=6).
constexpr uint32_t kFastMaxQPerReq = 6u;
constexpr uint32_t kFastMaxLocalToks = 3u;    // sub0: r=0..2, sub1: r=3..5
constexpr uint32_t kFastIdxPageKeys = 64u;
constexpr uint32_t kFastMaxKeysPerShard = 4096u;  // 16384 / 4 shards = 4096 keys (32 tiles x 128)
constexpr uint32_t kFastQkSlotElems = kFastMaxLocalToks * kHeads * kTileKeys;  // 12,288 BF16 (24 KiB)
constexpr uint32_t kFastQkSlotBytes = kFastQkSlotElems * 2u;                   // 24,576 B

// Adaptive Request-Union M<=6 limits (covers seq_len <= 139,264 = 17,408 blocks).
constexpr uint32_t kUnionMaxTotalBlks = 17408u;
constexpr uint32_t kUnionBmBytes = kUnionMaxTotalBlks / 8u;       // 2,176 B (1 bit/block)
constexpr uint32_t kUnionBmStrideBytes = 2304u;                   // 2,176 B + 32 B dup hdr + pad (256B-aligned)
constexpr uint32_t kUnionBmStrideU16 = kUnionBmStrideBytes / 2u;  // 1,152 u16
constexpr uint32_t kUnionSliceBmStrideBytes = 768u;               // <=17*32=544 B per-shard slice (256B-aligned)
constexpr uint32_t kUnionSliceBmStrideU16 = kUnionSliceBmStrideBytes / 2u;  // 384 u16
constexpr uint32_t kUnionMaxBlocks = 8192u;
constexpr uint32_t kUnionMaxBlksPerShard = 1536u;                 // per-shard union cap (<= 12,288 keys/shard)
constexpr uint32_t kUnionMaxKeysPerShard = kUnionMaxBlksPerShard * kCandBlockSize;  // 12,288 keys
constexpr uint32_t kUnionFailSentinel = 0xFFFFFFFFu;
constexpr uint32_t kUbCapBytes = 196608u;                         // 192 KiB per AIV UB
constexpr uint32_t kUnionStage0bUbPeakBytes = 15872u;             // 15.5 KiB (per-shard parallel Stage 0b)
constexpr uint32_t kUnionStage1UbPeakBytes = 175872u;             // 171.75 KiB (slice bt_ub + k_gath, no sc_pack)

// Shared per-(blk, sub) Stage-1 -> Stage-2 handoff slice for Path 1 & Path 2 (9,472 B, 256B-aligned).
constexpr uint64_t kReqSubOffScores = 0ull;                       // 3 * 512 * 2 = 3,072 B
constexpr uint64_t kReqSubOffIndices = 3072ull;                   // 3 * 512 * 4 = 6,144 B
constexpr uint64_t kReqSubOffCounts = 9216ull;                    // 3 * 32      =    96 B
constexpr uint64_t kReqSubSliceBytes = 9472ull;                   // 256B-aligned (>= 9,312 B)
constexpr uint64_t kReqS1HandoffBytes =
    static_cast<uint64_t>(kWorkers) * 2ull * kReqSubSliceBytes;   // 606,208 B

// Fixed workspace ABI size (1,875,968 B = 1,832 KiB; must match qsli.py QSLI_WS_BYTES).
constexpr uint64_t kWsBytes = 1875968ull;

// Tail mode/decision flag region (4,096 B at [1,871,872 .. 1,875,968), strictly above all 3 paths!).
// Shared mutually-exclusively by Stage 0 contig flags (<=48 * 64 B) and Stage 0 union counts (<=8 * 64 B).
constexpr uint64_t kSizeModeFlags = static_cast<uint64_t>(kMaxT) * 64ull;  // 4,096 B
constexpr uint64_t kOffModeFlags = kWsBytes - kSizeModeFlags;              // 1,871,872 B

// Path 1 (Contig) workspace overlay: Stage-1 -> Stage-2 handoff only (ZERO QK / K-scale GM bounce!).
constexpr uint64_t kFastOffS1Handoff = 0ull;
constexpr uint64_t kFastEndBytes = kFastOffS1Handoff + kReqS1HandoffBytes; // 606,208 B

// Path 2 (Adaptive Request-Union M<=6) workspace overlay (zero aliasing between union, K-gather, & Stage-1).
constexpr uint64_t kUnionOffBm = 0ull;
constexpr uint64_t kUnionSizeBm =
    static_cast<uint64_t>(kMaxBs * kFastMaxQPerReq) * kUnionBmStrideBytes; // 110,592 B
constexpr uint64_t kUnionOffBlks = kUnionOffBm + kUnionSizeBm;             // 110,592 B
constexpr uint64_t kUnionSizeBlks =
    static_cast<uint64_t>(kMaxBs) * kUnionMaxBlocks * 2ull;                // 131,072 B
constexpr uint64_t kUnionOffMasks = kUnionOffBlks + kUnionSizeBlks;        // 241,664 B
constexpr uint64_t kUnionSizeMasks =
    static_cast<uint64_t>(kMaxBs) * kUnionMaxBlocks * 2ull;                // 131,072 B
constexpr uint64_t kUnionOffKFp4 = kUnionOffMasks + kUnionSizeMasks;       // 372,736 B
constexpr uint64_t kUnionSizeKFp4 =
    static_cast<uint64_t>(kWorkers) * 2ull * kTileFp4Bytes;                // 524,288 B ([blk][slot][sub][4096 B])
constexpr uint64_t kUnionOffKSc = kUnionOffKFp4 + kUnionSizeKFp4;          // 897,024 B
constexpr uint64_t kUnionSizeKSc =
    static_cast<uint64_t>(kWorkers) * 2ull * kTileScaleBytes;              // 32,768 B ([blk][slot][sub][256 B])
constexpr uint64_t kUnionOffS1Handoff = kUnionOffKSc + kUnionSizeKSc;      // 929,792 B
constexpr uint64_t kUnionEndBytes = kUnionOffS1Handoff + kReqS1HandoffBytes;  // 1,536,000 B

// Path 3 (General Sparse) workspace overlay (ZERO ws_q_scale_nz, ZERO ws_qk!).
// Primary 2-slot double-buffered layout (covers all T <= 60, i.e., 2*T*S <= 240 half-shards):
// removes kSyncKConsumed stall completely while keeping QSLI_WS_BYTES == 1,875,968 B unchanged!
constexpr uint32_t kGen2MaxHalfShards = 240u;
constexpr uint64_t kGen2OffKFp4 = 0ull;
constexpr uint64_t kGen2SizeKFp4 =
    static_cast<uint64_t>(kWorkers) * 2ull * 2ull * kTileFp4Bytes;         // 1,048,576 B ([blk][sub][slot][8192 B])
constexpr uint64_t kGen2OffKSc = kGen2OffKFp4 + kGen2SizeKFp4;             // 1,048,576 B
constexpr uint64_t kGen2SizeKSc =
    static_cast<uint64_t>(kWorkers) * 2ull * 2ull * kTileScaleBytes;       //    65,536 B ([blk][sub][slot][512 B])
constexpr uint64_t kGen2OffShardKeys = kGen2OffKSc + kGen2SizeKSc;         // 1,114,112 B
constexpr uint64_t kGen2SizeShardKeys =
    static_cast<uint64_t>(kGen2MaxHalfShards) * kMaxTopk * 2ull;           //   245,760 B
constexpr uint64_t kGen2OffShardIndices = kGen2OffShardKeys + kGen2SizeShardKeys;  // 1,359,872 B
constexpr uint64_t kGen2SizeShardIndices =
    static_cast<uint64_t>(kGen2MaxHalfShards) * kMaxTopk * 4ull;           //   491,520 B
constexpr uint64_t kGen2EndBytes = kGen2OffShardIndices + kGen2SizeShardIndices;   // 1,851,392 B

// Fallback 1-slot Path 3 layout for extreme T in [61..64] (244..256 half-shards).
constexpr uint64_t kGen1OffKFp4 = 0ull;
constexpr uint64_t kGen1SizeKFp4 =
    static_cast<uint64_t>(kWorkers) * 2ull * kTileFp4Bytes;                //   524,288 B ([blk][sub][8192 B])
constexpr uint64_t kGen1OffKSc = kGen1OffKFp4 + kGen1SizeKFp4;             //   524,288 B
constexpr uint64_t kGen1SizeKSc =
    static_cast<uint64_t>(kWorkers) * 2ull * kTileScaleBytes;              //    32,768 B ([blk][sub][512 B])
constexpr uint64_t kGen1OffShardKeys = kGen1OffKSc + kGen1SizeKSc;         //   557,056 B
constexpr uint64_t kGen1SizeShardKeys =
    static_cast<uint64_t>(kMaxHalfShards) * kMaxTopk * 2ull;               //   262,144 B
constexpr uint64_t kGen1OffShardIndices = kGen1OffShardKeys + kGen1SizeShardKeys;  // 819,200 B
constexpr uint64_t kGen1SizeShardIndices =
    static_cast<uint64_t>(kMaxHalfShards) * kMaxTopk * 4ull;               //   524,288 B
constexpr uint64_t kGen1EndBytes = kGen1OffShardIndices + kGen1SizeShardIndices;   // 1,343,488 B

static_assert(kWsBytes == 1875968ull, "kWsBytes must match qsli.py QSLI_WS_BYTES");
static_assert((kOffModeFlags & 255ull) == 0ull, "kOffModeFlags must be 256B-aligned");
static_assert((kUnionOffBlks & 255ull) == 0ull, "kUnionOffBlks must be 256B-aligned");
static_assert((kUnionOffMasks & 255ull) == 0ull, "kUnionOffMasks must be 256B-aligned");
static_assert((kUnionOffKFp4 & 255ull) == 0ull, "kUnionOffKFp4 must be 256B-aligned");
static_assert((kUnionOffS1Handoff & 255ull) == 0ull, "kUnionOffS1Handoff must be 256B-aligned");
static_assert((kGen2OffShardKeys & 255ull) == 0ull, "kGen2OffShardKeys must be 256B-aligned");
static_assert((kGen2OffShardIndices & 255ull) == 0ull, "kGen2OffShardIndices must be 256B-aligned");
static_assert(kFastEndBytes <= kOffModeFlags, "Path 1 workspace must fit strictly below kOffModeFlags");
static_assert(kUnionEndBytes <= kOffModeFlags, "Path 2 workspace must fit strictly below kOffModeFlags");
static_assert(kGen2EndBytes <= kOffModeFlags, "Path 3 (2-slot) workspace must fit strictly below kOffModeFlags");
static_assert(kGen1EndBytes <= kOffModeFlags, "Path 3 (1-slot) workspace must fit strictly below kOffModeFlags");
static_assert(kReqSubOffCounts + kFastMaxLocalToks * 32ull <= kReqSubSliceBytes,
              "per-sub Stage-1 handoff must fit inside kReqSubSliceBytes");
static_assert((kUnionMaxBlksPerShard % kTileCandBlocks) == 0u,
              "kUnionMaxBlksPerShard must be a multiple of kTileCandBlocks (16)");
static_assert(kUnionStage0bUbPeakBytes <= kUbCapBytes,
              "Path 2 Stage 0b UB must fit inside 192 KiB");
static_assert(kUnionStage1UbPeakBytes <= kUbCapBytes,
              "Path 2 Stage 1 UB must fit inside 192 KiB");

// BladeRT-safe FFTS+ sync flags (strictly within {2..9}, sub1 aliases {18..23}; ZERO {11..14, 27..30}).
constexpr uint64_t kSyncRdzAivToAic = 2ull;   // Rendezvous: AIV -> AIC (sub0=2, sub1=18)
constexpr uint64_t kSyncRdzAicToAiv = 3ull;   // Rendezvous: AIC -> AIV (sub0=3, sub1=19)
constexpr uint64_t kSyncKReady0 = 2ull;       // Path 2/3 slot0: AIV MTE3 -> AIC MTE2 (sub0=2, sub1=18)
constexpr uint64_t kSyncKReady1 = 3ull;       // Path 2/3 (2-slot) slot1: AIV MTE3 -> AIC MTE2 (sub0=3, sub1=19)
constexpr uint64_t kSyncKConsumed = 3ull;     // Path 3 (1-slot fallback only): AIC MTE2 -> AIV MTE3 (sub0=3, sub1=19)
constexpr uint64_t kSyncUbReady0 = 4ull;      // Path 1/2/3 slot0: AIC FIX -> AIV V (sub0=4, sub1=20)
constexpr uint64_t kSyncUbReady1 = 5ull;      // Path 1/2/3 slot1: AIC FIX -> AIV V (sub0=5, sub1=21)
constexpr uint64_t kSyncUbFree0 = 6ull;       // Path 1/2/3 slot0: AIV V -> AIC FIX (sub0=6, sub1=22)
constexpr uint64_t kSyncUbFree1 = 7ull;       // Path 1/2/3 slot1: AIV V -> AIC FIX (sub0=7, sub1=23)
constexpr int64_t kSyncInterAicBarrier = 8;
constexpr int64_t kSyncInterAivBarrier = 9;

// Balanced shard count S per token across 32 AICs:
// - Always 2 <= S <= 8 (each sub-AIV half-shard <= 4,096 keys, Stage-2 merge <= 8,192 keys).
// - Exact 32-AIC balance for DSV4.1 Verify T=12 (96), T=24 (96), T=48 (96), and 1-wave T=6 (30).
__aicore__ inline uint32_t choose_shards_per_tok(uint32_t T) {
    if (T <= 4u) return 8u;
    if (T <= 6u) return 5u;
    if (T <= 8u) return 4u;
    if (T <= 12u) return 8u;
    if (T <= 24u) return 4u;
    return 2u;
}

// Exact count of 128-key tiles owned by sub-AIV `sub` (even tiles -> sub0, odd tiles -> sub1).
__aicore__ inline uint32_t half_shard_sub_tiles(uint32_t blk_cnt, uint32_t sub) {
    if (blk_cnt == 0u) return 0u;
    const uint32_t n_tiles = (blk_cnt + kTileCandBlocks - 1u) / kTileCandBlocks;
    return (sub == 0u) ? ((n_tiles + 1u) >> 1) : (n_tiles >> 1);
}

// Exact deterministic count of keys published by Path 3 half-shard (s, sub),
// multiple of 16 (32B-aligned for u16 & i32 DMA) and <= kMaxTopk.
__aicore__ inline uint32_t half_shard_pub_cnt(
        uint32_t cand_len, uint32_t S, uint32_t s, uint32_t sub, uint32_t topk) {
    const uint32_t base_b = cand_len / S;
    const uint32_t rem_b = cand_len - base_b * S;
    const uint32_t blk_cnt = base_b + ((s < rem_b) ? 1u : 0u);
    const uint32_t raw_keys = half_shard_sub_tiles(blk_cnt, sub) * kTileKeys;
    if (raw_keys == 0u) return 0u;
    if (raw_keys <= topk) return raw_keys;  // multiple of 128
    const uint32_t aligned = (topk + 15u) & ~15u;
    return (aligned < kMaxTopk) ? aligned : kMaxTopk;
}

// Partition 32 AICs across bs requests via shared helper.
using dsv41::resolve_req_shards;
using dsv41::resolve_shard_assignment;

// Partition [0 .. num_total_blks) into disjoint 256-block (32B bitmap, 16-page bt) chunks
// evenly across `my_shards` shards so all 32 AIC shards build union blocks/masks in parallel!
__aicore__ inline void resolve_union_c256_shard(
        uint32_t num_total_blks, uint32_t my_shards, uint32_t local_s,
        uint32_t& c256_beg, uint32_t& c256_cnt) {
    const uint32_t total_c256 = (num_total_blks + 255u) >> 8;
    const uint32_t base_c = total_c256 / my_shards;
    const uint32_t rem_c = total_c256 - base_c * my_shards;
    c256_beg = local_s * base_c + ((local_s < rem_c) ? local_s : rem_c);
    c256_cnt = base_c + ((local_s < rem_c) ? 1u : 0u);
}

__aicore__ inline void dcci_gm_range(__gm__ const void* ptr, uint64_t nbytes) {
    if (ptr == nullptr || nbytes == 0ull) return;
    const uint64_t beg = reinterpret_cast<uint64_t>(ptr) & ~63ull;
    const uint64_t end = (reinterpret_cast<uint64_t>(ptr) + nbytes + 63ull) & ~63ull;
    for (uint64_t addr = beg; addr < end; addr += 64ull) {
        asc_dcci_single(reinterpret_cast<__gm__ void*>(addr));
    }
}

__aicore__ inline void rendezvous() {
    asc_sync_pipe(PIPE_ALL);
#ifdef __DAV_C310_CUBE__
    asc_sync_intra_wait(PIPE_S, kSyncRdzAivToAic);
    asc_sync_intra_wait(PIPE_S, kSyncRdzAivToAic + 16ull);
    asc_sync_inter_arrive(PIPE_FIX, kSyncInterAicBarrier);
    asc_sync_inter_wait(PIPE_S, kSyncInterAicBarrier);
    asc_sync_intra_arrive(PIPE_S, kSyncRdzAicToAiv);
    asc_sync_intra_arrive(PIPE_S, kSyncRdzAicToAiv + 16ull);
#endif
#ifdef __DAV_C310_VEC__
    asc_sync_intra_arrive(PIPE_MTE3, kSyncRdzAivToAic);
    asc_sync_intra_wait(PIPE_S, kSyncRdzAicToAiv);
#endif
    asc_sync_pipe(PIPE_ALL);
}

__aicore__ inline int64_t compute_req_tok_eff(
        uint32_t t,
        uint32_t b,
        int32_t r,
        int32_t uq,
        uint32_t mode_flag,
        __gm__ const void* positions_or_seqk) {
    if (r < 0 || r >= uq || uq <= 0) {
        return 0;
    }
    if ((mode_flag & kModeFlagPositionsI64) != 0u) {
        const int64_t pos = reinterpret_cast<__gm__ const int64_t*>(positions_or_seqk)[t];
        return (pos + 1 > 0) ? (pos + 1) : 0;
    }
    const int64_t sk = static_cast<int64_t>(
        reinterpret_cast<__gm__ const int32_t*>(positions_or_seqk)[b]);
    int64_t v = sk - static_cast<int64_t>(uq) + static_cast<int64_t>(r) + 1;
    if (v < 0) v = 0;
    if (v > sk) v = sk;
    return v;
}

// Identical token bounds computation on both AIC and AIV (guarantees exact tile-loop lockstep).
__aicore__ inline void compute_token_bounds(
        uint32_t t,
        uint32_t bs,
        uint32_t max_cand_blocks,
        uint32_t mode_flag,
        __gm__ const int32_t* cu_seqlens_q,
        __gm__ const int32_t* seqused_q,
        __gm__ const void* positions_or_seqk,
        __gm__ const int32_t* candidate_block_lengths,
        uint32_t& out_batch,
        int64_t& out_eff,
        uint32_t& out_cand_len) {
    out_batch = 0u;
    out_eff = 0;
    out_cand_len = 0u;

    const int32_t ti = static_cast<int32_t>(t);
    uint32_t found_b = bs;
    int32_t r = 0;
    for (uint32_t b = 0u; b < bs; ++b) {
        const int32_t beg = cu_seqlens_q[b];
        const int32_t end = cu_seqlens_q[b + 1u];
        if (ti >= beg && ti < end) {
            found_b = b;
            r = ti - beg;
            break;
        }
    }
    if (found_b >= bs) {
        return;
    }
    out_batch = found_b;
    const int64_t eff = compute_req_tok_eff(
        t, found_b, r, seqused_q[found_b], mode_flag, positions_or_seqk);
    out_eff = eff;
    if (eff <= 0) {
        return;
    }
    const int32_t raw_clen = candidate_block_lengths[t];
    if (raw_clen <= 0) {
        return;
    }
    const uint32_t clen = static_cast<uint32_t>(raw_clen);
    out_cand_len = (clen < max_cand_blocks) ? clen : max_cand_blocks;
}

// Uniform scalar-only precondition for Path 1 (Contiguous Fast Path, seq <= 16,384, q_len <= 6).
__aicore__ inline bool check_maybe_contig(
        uint32_t T,
        uint32_t bs,
        uint32_t max_pages,
        uint32_t max_cand_blocks,
        uint32_t mode_flag,
        __gm__ const int32_t* cu_seqlens_q,
        __gm__ const int32_t* seqused_q,
        __gm__ const void* positions_or_seqk,
        __gm__ const int32_t* candidate_block_lengths) {
    if (T > bs * kFastMaxQPerReq) {
        return false;
    }
    if (cu_seqlens_q[0] != 0 || cu_seqlens_q[bs] != static_cast<int32_t>(T)) {
        return false;
    }
    for (uint32_t b = 0u; b < bs; ++b) {
        const int32_t qb = cu_seqlens_q[b];
        const int32_t qe = cu_seqlens_q[b + 1u];
        if (qb < 0 || qe < qb || qe > static_cast<int32_t>(T)) {
            return false;
        }
        const uint32_t q_len = static_cast<uint32_t>(qe - qb);
        if (q_len > kFastMaxQPerReq) {
            return false;
        }
        const int32_t uq = seqused_q[b];
        for (uint32_t r = 0u; r < q_len; ++r) {
            const uint32_t t = static_cast<uint32_t>(qb) + r;
            const int64_t eff = compute_req_tok_eff(
                t, b, static_cast<int32_t>(r), uq, mode_flag, positions_or_seqk);
            if (eff <= 0) {
                continue;
            }
            const int32_t raw_clen = candidate_block_lengths[t];
            if (raw_clen <= 0) {
                return false;
            }
            const uint32_t clen = (static_cast<uint32_t>(raw_clen) < max_cand_blocks)
                ? static_cast<uint32_t>(raw_clen) : max_cand_blocks;
            const int64_t need_blks = (eff + static_cast<int64_t>(kCandBlockSize) - 1)
                / static_cast<int64_t>(kCandBlockSize);
            if (static_cast<int64_t>(clen) != need_blks) {
                return false;
            }
            const int64_t need_pages128 = (eff + 127) / 128;
            if (need_pages128 > static_cast<int64_t>(max_pages)) {
                return false;
            }
        }
    }
    return true;
}

// Uniform scalar-only precondition for Path 2 (Adaptive Request-Union M<=6, max_eff <= 139,264).
__aicore__ inline bool check_maybe_union(
        bool maybe_contig,
        uint32_t T,
        uint32_t bs,
        uint32_t max_cand_blocks,
        uint32_t mode_flag,
        __gm__ const int32_t* cu_seqlens_q,
        __gm__ const int32_t* seqused_q,
        __gm__ const void* positions_or_seqk,
        __gm__ const int32_t* candidate_block_lengths) {
    if (maybe_contig || T > bs * kFastMaxQPerReq) {
        return false;
    }
    if (cu_seqlens_q[0] != 0 || cu_seqlens_q[bs] != static_cast<int32_t>(T)) {
        return false;
    }
    constexpr int64_t kMaxUnionEff =
        static_cast<int64_t>(kUnionMaxTotalBlks) * static_cast<int64_t>(kCandBlockSize);
    bool any_multi = false;
    for (uint32_t b = 0u; b < bs; ++b) {
        const int32_t qb = cu_seqlens_q[b];
        const int32_t qe = cu_seqlens_q[b + 1u];
        if (qb < 0 || qe < qb || qe > static_cast<int32_t>(T)) {
            return false;
        }
        const uint32_t q_len = static_cast<uint32_t>(qe - qb);
        if (q_len > kFastMaxQPerReq) {
            return false;
        }
        const int32_t uq = seqused_q[b];
        uint32_t active_toks = 0u;
        for (uint32_t r = 0u; r < q_len; ++r) {
            const uint32_t t = static_cast<uint32_t>(qb) + r;
            const int64_t eff = compute_req_tok_eff(
                t, b, static_cast<int32_t>(r), uq, mode_flag, positions_or_seqk);
            if (eff > kMaxUnionEff) {
                return false;
            }
            if (eff > 0) {
                const int32_t raw_clen = candidate_block_lengths[t];
                const uint32_t clen = (raw_clen > 0)
                    ? ((static_cast<uint32_t>(raw_clen) < max_cand_blocks)
                        ? static_cast<uint32_t>(raw_clen) : max_cand_blocks)
                    : 0u;
                if (clen > 0u) {
                    ++active_toks;
                }
            }
        }
        if (active_toks >= 2u) {
            any_multi = true;
        }
    }
    return any_multi;
}

// ==================================================================================================
// CUBE HELPERS (Direct L0C -> UB + Hardware-Transposed Q/K Scale Loads)
// ==================================================================================================
#ifdef __DAV_C310_CUBE__

// Exact silicon-proven dav-3510 direct L0C (FP32 NZ) -> AIV UB (BF16 ND) FixPipe transfer
// with pure hardware normal ReLU (reluEn=1; zero relu_alpha SPR dependency under BladeRT).
__aicore__ inline void qsli_copy_l0c2ub_bf16(
        __ubuf__ bfloat16_t* dst,
        __cc__ float* src,
        uint16_t n_size,
        uint16_t m_size,
        uint32_t dst_stride,
        uint16_t src_stride,
        bool sub_blockid) {
    asc_set_l0c_copy_nz_para(1, 0, 0);
    copy_matrix_cc_to_ub(
        dst, src, 0, n_size, m_size, dst_stride, src_stride,
        static_cast<uint8_t>(0), sub_blockid,
        static_cast<uint8_t>(0), static_cast<uint8_t>(0),
        QuantMode_t::F322BF16, static_cast<uint8_t>(1),
        false, true,
        static_cast<QuantMode_post>(0), static_cast<uint8_t>(0), false,
        false, static_cast<uint8_t>(0), false,
        false, false, false, false, false);
}

// Load request's Q FP4 (`nd2nz`) + raw ND E8M0 `descale_q` (`dn2nz`) directly into AIC L1
// partitioned into sub0 (`n0 <= 3` tokens -> `m0 = n0*32`) and sub1 (`n1 <= 3` tokens -> `m1 = n1*32`).
__aicore__ inline void aic_preload_req_q_to_l1(
        __cbuf__ uint8_t* q_l1_0,
        __cbuf__ uint8_t* q_l1_1,
        __cbuf__ uint8_t* qs_l1_0,
        __cbuf__ uint8_t* qs_l1_1,
        __gm__ uint8_t* q,
        __gm__ uint8_t* descale_q,
        uint32_t q_beg,
        uint32_t n0,
        uint32_t n1) {
    constexpr auto ld_lv = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr uint64_t kCfgDn2 = (2ull << 32) | 0x10001ull;
    if (n0 > 0u) {
        const uint32_t m0 = n0 * kHeads;
        asc_set_gm2l1_nz_para((static_cast<uint64_t>(m0) << 32) | 0x10001ull);
        asc_copy_gm2l1_nd2nz(
            q_l1_0, q + static_cast<uint64_t>(q_beg) * 2048ull,
            64ull, ld_lv, static_cast<uint16_t>(m0), 64u, 0ull, false);
        asc_set_gm2l1_nz_para(kCfgDn2);
        asc_copy_gm2l1_dn2nz(
            reinterpret_cast<__cbuf__ int16_t*>(qs_l1_0),
            reinterpret_cast<__gm__ int16_t*>(descale_q + static_cast<uint64_t>(q_beg) * 128ull),
            4ull, ld_lv, 2u, m0, 0ull, false);
    }
    if (n1 > 0u) {
        const uint32_t m1 = n1 * kHeads;
        const uint32_t q1_beg = q_beg + kFastMaxLocalToks;
        asc_set_gm2l1_nz_para((static_cast<uint64_t>(m1) << 32) | 0x10001ull);
        asc_copy_gm2l1_nd2nz(
            q_l1_1, q + static_cast<uint64_t>(q1_beg) * 2048ull,
            64ull, ld_lv, static_cast<uint16_t>(m1), 64u, 0ull, false);
        asc_set_gm2l1_nz_para(kCfgDn2);
        asc_copy_gm2l1_dn2nz(
            reinterpret_cast<__cbuf__ int16_t*>(qs_l1_1),
            reinterpret_cast<__gm__ int16_t*>(descale_q + static_cast<uint64_t>(q1_beg) * 128ull),
            4ull, ld_lv, 2u, m1, 0ull, false);
    }
}

// Move preloaded request Q FP4 & E8M0 scales from L1 -> L0A & L0A_MX (resident across tile loop!).
__aicore__ inline void aic_load_req_q_l1_to_l0a(
        __ca__ fp4x2_e2m1_t* l0a_0,
        __ca__ fp4x2_e2m1_t* l0a_1,
        __cbuf__ uint8_t* q_l1_0,
        __cbuf__ uint8_t* q_l1_1,
        __cbuf__ uint8_t* qs_l1_0,
        __cbuf__ uint8_t* qs_l1_1,
        uint32_t n0,
        uint32_t n1) {
    if (n0 > 0u) {
        const uint16_t m16 = static_cast<uint16_t>(n0 * 2u);
        asc_copy_l12l0a(
            l0a_0, reinterpret_cast<__cbuf__ fp4x2_e2m1_t*>(q_l1_0),
            0, 0, m16, 2, m16, m16);
        asc_copy_l12l0a_mx(
            reinterpret_cast<uint64_t>(l0a_0) / 16u,
            reinterpret_cast<__cbuf__ fp8_e8m0_t*>(qs_l1_0),
            0, 0, m16, 2, 2, 2);
    }
    if (n1 > 0u) {
        const uint16_t m16 = static_cast<uint16_t>(n1 * 2u);
        asc_copy_l12l0a(
            l0a_1, reinterpret_cast<__cbuf__ fp4x2_e2m1_t*>(q_l1_1),
            0, 0, m16, 2, m16, m16);
        asc_copy_l12l0a_mx(
            reinterpret_cast<uint64_t>(l0a_1) / 16u,
            reinterpret_cast<__cbuf__ fp8_e8m0_t*>(qs_l1_1),
            0, 0, m16, 2, 2, 2);
    }
}

// Shared Cube L1->L0B + dual-request MMAD + L0C->UB publish tail for Path 1 (contig) & Path 2 (union).
__aicore__ inline void finish_qk_tile(
        __cbuf__ uint8_t* k_slot_l1, __cbuf__ uint8_t* ks_slot_l1,
        __ca__ fp4x2_e2m1_t* l0a_0, __ca__ fp4x2_e2m1_t* l0a_1,
        uint32_t req_n0, uint32_t req_n1, uint16_t m0, uint16_t m1,
        uint32_t ti, uint32_t my_tiles, uint32_t slot, event_t ev_k, event_t ev_m, event_t ev_f) {
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev_k);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev_k);

    if (ti >= 2u) {
        asc_sync_wait(PIPE_M, PIPE_MTE1, ev_m);
    }
    auto* rhs = reinterpret_cast<__cb__ fp4x2_e2m1_t*>(asc_get_phy_buf_addr(slot * 8192u));
    asc_copy_l12l0b_mx(
        reinterpret_cast<uint64_t>(rhs) / 16u,
        reinterpret_cast<__cbuf__ fp8_e8m0_t*>(ks_slot_l1),
        0, 0, 8, 2, 2, 2);
    asc_copy_l12l0b(
        rhs, reinterpret_cast<__cbuf__ fp4x2_e2m1_t*>(k_slot_l1),
        0, 0, 8, 2, 8, 8);
    if (ti + 2u < my_tiles) {
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev_k);
    }
    asc_sync_notify(PIPE_MTE1, PIPE_M, ev_m);
    asc_sync_wait(PIPE_MTE1, PIPE_M, ev_m);

    if (ti >= 2u) {
        asc_sync_wait(PIPE_FIX, PIPE_M, ev_f);
    }
    auto* acc0 = reinterpret_cast<__cc__ float*>(
        asc_get_phy_buf_addr((slot * 2u + 0u) * 49152u));
    auto* acc1 = reinterpret_cast<__cc__ float*>(
        asc_get_phy_buf_addr((slot * 2u + 1u) * 49152u));
    if (req_n0 > 0u) {
        asc_mmad_mx(
            acc0, l0a_0, rhs, m0, 128u, kTileKeys,
            asc_unit_flag_mode::DISABLE, true, false, true);
    }
    if (req_n1 > 0u) {
        asc_mmad_mx(
            acc1, l0a_1, rhs, m1, 128u, kTileKeys,
            asc_unit_flag_mode::DISABLE, true, false, true);
    }
    if (ti + 2u < my_tiles) {
        asc_sync_notify(PIPE_M, PIPE_MTE1, ev_m);
    }
    asc_sync_notify(PIPE_M, PIPE_FIX, ev_f);
    asc_sync_wait(PIPE_M, PIPE_FIX, ev_f);

    if (ti >= 2u) {
        asc_sync_intra_wait(PIPE_FIX, kSyncUbFree0 + static_cast<uint64_t>(slot));
        asc_sync_intra_wait(PIPE_FIX, kSyncUbFree0 + static_cast<uint64_t>(slot) + 16ull);
    }
    auto* ub_dst = reinterpret_cast<__ubuf__ bfloat16_t*>(
        asc_get_phy_buf_addr(slot * kFastQkSlotBytes));
    if (req_n0 > 0u) {
        qsli_copy_l0c2ub_bf16(ub_dst, acc0, kTileKeys, m0, kTileKeys, m0, false);
    }
    if (req_n1 > 0u) {
        qsli_copy_l0c2ub_bf16(ub_dst, acc1, kTileKeys, m1, kTileKeys, m1, true);
    }
    asc_sync_intra_arrive(PIPE_FIX, kSyncUbReady0 + static_cast<uint64_t>(slot));
    asc_sync_intra_arrive(PIPE_FIX, kSyncUbReady0 + static_cast<uint64_t>(slot) + 16ull);
    if (ti + 2u < my_tiles) {
        asc_sync_notify(PIPE_FIX, PIPE_M, ev_f);
    }
}

#endif  // __DAV_C310_CUBE__

// ==================================================================================================
// VECTOR SIMD HELPERS
// ==================================================================================================
#ifdef __DAV_C310_VEC__

// Verify cand_ub[0..count-1] == [0, 1, ..., count-1] in SIMD; writes 1 (all match) or 0 to ok_out_ub[0..63].
__simd_vf__ inline void vf_check_iota_i32(
        __ubuf__ int32_t* ok_out_ub,
        __ubuf__ int32_t* cand_ub,
        uint32_t count) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t ar = asc_arange(int32_t(0));
    vector_int32_t one = asc_duplicate_scalar(int32_t(1), all32);
    vector_int32_t zero = asc_duplicate_scalar(int32_t(0), all32);
    vector_int32_t ok_v = one;
    uint32_t rem = count;
    for (uint32_t i = 0u; i < count; i += 64u) {
        vector_bool m32 = asc_update_mask_b32(rem);
        vector_int32_t v = asc_loadalign(cand_ub + i);
        vector_int32_t exp = asc_add_scalar(ar, static_cast<int32_t>(i), all32);
        vector_int32_t lane_ok = asc_select(one, zero, asc_eq(v, exp, m32));
        lane_ok = asc_select(lane_ok, one, m32);
        ok_v = asc_min(ok_v, lane_ok, all32);
    }
    vector_int32_t res = asc_duplicate(asc_reduce_min(ok_v, all32), all32);
    asc_storealign(ok_out_ub, res, all32);
}

// Zero `n_vecs256` x 256B chunks in UB on PIPE_V.
template <uint32_t NVecs256>
__simd_vf__ inline void vf_zero_256b(__ubuf__ uint8_t* dst_ub) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    auto* dst_u16 = reinterpret_cast<__ubuf__ uint16_t*>(dst_ub);
    #pragma unroll
    for (uint32_t c = 0u; c < NVecs256; ++c) {
        asc_storealign(dst_u16 + c * 128u, zero16, all16);
    }
}

// Exact 4-nibble register-LUT popcount of 128 x uint16_t words (zero UB gathers).
__simd_callee__ inline vector_uint16_t nibble_popcount_u16(
        vector_uint16_t w,
        vector_uint16_t nib_lut,
        vector_uint16_t mask_0f,
        vector_bool all16) {
    vector_uint16_t p = asc_gather(nib_lut, asc_and(w, mask_0f, all16));
    p = asc_add(p, asc_gather(nib_lut, asc_and(asc_shiftright_scalar(w, 4, all16), mask_0f, all16)), all16);
    p = asc_add(p, asc_gather(nib_lut, asc_and(asc_shiftright_scalar(w, 8, all16), mask_0f, all16)), all16);
    p = asc_add(p, asc_gather(nib_lut, asc_shiftright_scalar(w, 12, all16)), all16);
    return p;
}

__simd_vf__ inline void vf_zero_u16_vecs(__ubuf__ uint16_t* dst, uint32_t n_vecs) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);
    for (uint32_t v = 0u; v < n_vecs; ++v) {
        asc_storealign(dst + v * 128u, zero16, all16);
    }
}

__simd_callee__ inline vector_uint16_t pack_flags_pair2(
        __ubuf__ uint16_t* p,
        vector_uint16_t& distinct_acc16,
        vector_bool all16) {
    vector_uint16_t a = asc_loadalign(p);
    vector_uint16_t b = asc_loadalign(p + 128u);
    distinct_acc16 = asc_add(distinct_acc16, a, all16);
    distinct_acc16 = asc_add(distinct_acc16, b, all16);
    vector_uint16_t ev, od;
    asc_deintlv(ev, od, a, b);
    return asc_or(ev, asc_shiftleft_scalar(od, 1, all16), all16);
}

// Vectorized Stage 0a: hardware `asc_scatter` into zeroed s0_flag_u16[0..n_chunks*2048)
// + 4-stage `asc_deintlv` bit-packing (2,048 flags -> 128 uint16 bitmap words per chunk)
// + exact duplicate detection via valid_cnt vs distinct_cnt.
__simd_vf__ inline void vf_stage0a_scatter_and_pack_bm(
        __ubuf__ uint16_t* s0_bm_u16,
        __ubuf__ uint32_t* s0_cnt_ub,
        __ubuf__ uint16_t* s0_flag_u16,
        __ubuf__ int32_t* s0_cand_ub,
        uint32_t s0_clen,
        uint32_t max_valid_cb,
        uint32_t n_chunks) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t one16 = asc_duplicate_scalar(uint16_t(1u), all16);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_uint32_t one32 = asc_duplicate_scalar(1u, all32);
    vector_uint32_t max_cb32 = asc_duplicate_scalar(max_valid_cb, all32);

    vector_uint16_t valid_acc16 = zero16;
    uint32_t rem = s0_clen;
    for (uint32_t i = 0u; i < s0_clen; i += 128u) {
        vector_bool m_lo = asc_update_mask_b32(rem);
        vector_bool m_hi = asc_update_mask_b32(rem);
        vector_int32_t c_lo = asc_loadalign(s0_cand_ub + i);
        vector_int32_t c_hi = asc_loadalign(s0_cand_ub + i + 64u);
        vector_uint32_t u_lo = asc_select(
            reinterpret_cast<vector_uint32_t&>(c_lo), max_cb32, m_lo);
        vector_uint32_t u_hi = asc_select(
            reinterpret_cast<vector_uint32_t&>(c_hi), max_cb32, m_hi);
        vector_bool ok_lo = asc_lt(u_lo, max_cb32, all32);
        vector_bool ok_hi = asc_lt(u_hi, max_cb32, all32);

        vector_uint32_t idx_lo32 = asc_select(u_lo, zero32, ok_lo);
        vector_uint32_t idx_hi32 = asc_select(u_hi, zero32, ok_hi);
        vector_uint32_t flg_lo32 = asc_select(one32, zero32, ok_lo);
        vector_uint32_t flg_hi32 = asc_select(one32, zero32, ok_hi);

        vector_uint16_t idx16, hi_unused0, flg16, hi_unused1;
        asc_deintlv(
            idx16, hi_unused0,
            reinterpret_cast<vector_uint16_t&>(idx_lo32),
            reinterpret_cast<vector_uint16_t&>(idx_hi32));
        asc_deintlv(
            flg16, hi_unused1,
            reinterpret_cast<vector_uint16_t&>(flg_lo32),
            reinterpret_cast<vector_uint16_t&>(flg_hi32));
        vector_bool ok16 = asc_gt(flg16, zero16, all16);
        valid_acc16 = asc_add(valid_acc16, flg16, all16);
        asc_scatter(s0_flag_u16, one16, idx16, ok16);
    }
    asc_mem_bar(VST_VLD);

    vector_uint16_t distinct_acc16 = zero16;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        __ubuf__ uint16_t* base = s0_flag_u16 + c * 2048u;
        vector_uint16_t p2_0 = pack_flags_pair2(base + 0u, distinct_acc16, all16);
        vector_uint16_t p2_1 = pack_flags_pair2(base + 256u, distinct_acc16, all16);
        vector_uint16_t p2_2 = pack_flags_pair2(base + 512u, distinct_acc16, all16);
        vector_uint16_t p2_3 = pack_flags_pair2(base + 768u, distinct_acc16, all16);
        vector_uint16_t p2_4 = pack_flags_pair2(base + 1024u, distinct_acc16, all16);
        vector_uint16_t p2_5 = pack_flags_pair2(base + 1280u, distinct_acc16, all16);
        vector_uint16_t p2_6 = pack_flags_pair2(base + 1536u, distinct_acc16, all16);
        vector_uint16_t p2_7 = pack_flags_pair2(base + 1792u, distinct_acc16, all16);

        vector_uint16_t ev, od;
        asc_deintlv(ev, od, p2_0, p2_1);
        vector_uint16_t p4_0 = asc_or(ev, asc_shiftleft_scalar(od, 2, all16), all16);
        asc_deintlv(ev, od, p2_2, p2_3);
        vector_uint16_t p4_1 = asc_or(ev, asc_shiftleft_scalar(od, 2, all16), all16);
        asc_deintlv(ev, od, p2_4, p2_5);
        vector_uint16_t p4_2 = asc_or(ev, asc_shiftleft_scalar(od, 2, all16), all16);
        asc_deintlv(ev, od, p2_6, p2_7);
        vector_uint16_t p4_3 = asc_or(ev, asc_shiftleft_scalar(od, 2, all16), all16);

        asc_deintlv(ev, od, p4_0, p4_1);
        vector_uint16_t p8_0 = asc_or(ev, asc_shiftleft_scalar(od, 4, all16), all16);
        asc_deintlv(ev, od, p4_2, p4_3);
        vector_uint16_t p8_1 = asc_or(ev, asc_shiftleft_scalar(od, 4, all16), all16);

        asc_deintlv(ev, od, p8_0, p8_1);
        vector_uint16_t p16 = asc_or(ev, asc_shiftleft_scalar(od, 8, all16), all16);
        asc_storealign(s0_bm_u16 + c * 128u, p16, all16);
    }
    for (uint32_t c = n_chunks; c < 9u; ++c) {
        asc_storealign(s0_bm_u16 + c * 128u, zero16, all16);
    }
    asc_storealign(s0_cnt_ub, asc_reduce_sum(valid_acc16, all16), all32);
    asc_storealign(s0_cnt_ub + 64u, asc_reduce_sum(distinct_acc16, all16), all32);
    asc_mem_bar(VST_VLD);
}

// Per-shard Stage 0b Step 1 (<=3 vector iterations!): OR bitmap across active tokens
// on this shard's [cb_base .. cb_base + n_words16*16) slice + exact union popcount
// (intra-token duplicates are already detected inline in Stage 0a!).
__simd_vf__ inline void vf_union_or_popcount_slice(
        __ubuf__ uint16_t* or_bm_u16,
        __ubuf__ uint32_t* pop_out_u32,
        __ubuf__ uint16_t* bm_base_u16,
        __ubuf__ uint16_t* nib_lut_ub,
        uint32_t active_tok_mask,
        uint32_t n_words16) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t mask_0f = asc_duplicate_scalar(uint16_t(0xFu), all16);
    vector_uint16_t nib_lut = asc_loadalign(nib_lut_ub);
    vector_uint16_t u_acc = zero16;

    const uint32_t n_vecs = (n_words16 + 127u) >> 7;
    uint32_t rem = n_words16;
    for (uint32_t v = 0u; v < n_vecs; ++v) {
        vector_bool m16 = asc_update_mask_b16(rem);
        vector_uint16_t or_w = zero16;
        const uint32_t off = v * 128u;
        if ((active_tok_mask & 1u) != 0u) {
            or_w = asc_or(or_w, asc_select(
                asc_loadalign(bm_base_u16 + 0u * kUnionSliceBmStrideU16 + off), zero16, m16), all16);
        }
        if ((active_tok_mask & 2u) != 0u) {
            or_w = asc_or(or_w, asc_select(
                asc_loadalign(bm_base_u16 + 1u * kUnionSliceBmStrideU16 + off), zero16, m16), all16);
        }
        if ((active_tok_mask & 4u) != 0u) {
            or_w = asc_or(or_w, asc_select(
                asc_loadalign(bm_base_u16 + 2u * kUnionSliceBmStrideU16 + off), zero16, m16), all16);
        }
        if ((active_tok_mask & 8u) != 0u) {
            or_w = asc_or(or_w, asc_select(
                asc_loadalign(bm_base_u16 + 3u * kUnionSliceBmStrideU16 + off), zero16, m16), all16);
        }
        if ((active_tok_mask & 16u) != 0u) {
            or_w = asc_or(or_w, asc_select(
                asc_loadalign(bm_base_u16 + 4u * kUnionSliceBmStrideU16 + off), zero16, m16), all16);
        }
        if ((active_tok_mask & 32u) != 0u) {
            or_w = asc_or(or_w, asc_select(
                asc_loadalign(bm_base_u16 + 5u * kUnionSliceBmStrideU16 + off), zero16, m16), all16);
        }
        asc_storealign(or_bm_u16 + off, or_w, all16);
        u_acc = asc_add(u_acc, nibble_popcount_u16(or_w, nib_lut, mask_0f, all16), all16);
    }

    asc_storealign(pop_out_u32, asc_reduce_sum(u_acc, all16), all32);
    asc_mem_bar(VST_VLD);
}

// Per-shard Stage 0b Pass 1 (<= 34 chunks for BS=8, <= 16 for BS=4, <= 8 for BS=2, <= 4 for BS=1):
// squeeze ascending absolute block IDs (`cb_base + rel_cb`) from this shard's `or_bm_u16`.
__simd_vf__ inline void vf_union_squeeze_or(
        __ubuf__ uint16_t* union_blk_ub,
        __ubuf__ uint16_t* or_bm_u16,
        __ubuf__ uint16_t* bit_lut_ub,
        uint32_t n_chunks,
        uint16_t cb_base) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_int16_t ar_i = asc_arange(int16_t(0));
    vector_uint16_t lane = reinterpret_cast<vector_uint16_t&>(ar_i);
    vector_uint16_t word_off = asc_shiftright_scalar(lane, 4, all16);
    vector_uint16_t bit_pos = asc_and(lane, asc_duplicate_scalar(uint16_t(15u), all16), all16);
    vector_uint16_t bit_mask = asc_gather(asc_loadalign(bit_lut_ub), bit_pos);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign ureg;
    vector_uint16_t sq_tmp;

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        vector_uint16_t word_idx = asc_add_scalar(word_off, static_cast<uint16_t>(c * 8u), all16);
        vector_uint16_t w_or;
        asc_gather(w_or, or_bm_u16, word_idx, all16);
        vector_bool nz = asc_gt(asc_and(w_or, bit_mask, all16), zero16, all16);
        vector_uint16_t cb_v = asc_add_scalar(lane, static_cast<uint16_t>(cb_base + c * 128u), all16);
        asc_squeeze_and_storeunalign(union_blk_ub, sq_tmp, ureg, cb_v, nz);
    }
    asc_squeeze_and_storeunalign_finalize(union_blk_ub, ureg);
    asc_mem_bar(VST_VLD);
}

// Pack two 64-lane uint32_t vectors (low 16 bits each) into one 128-lane uint16_t vector
// using silicon-proven `asc_pack_to_low` + register `asc_gather` + `asc_select`.
__simd_callee__ inline vector_uint16_t pack_two_u32_to_u16(
        vector_uint32_t lo32,
        vector_uint32_t hi32,
        vector_uint16_t hi_gather_idx,
        vector_bool m64_b16) {
    vector_uint16_t p_lo = asc_pack_to_low(lo32);
    vector_uint16_t p_hi = asc_gather(asc_pack_to_low(hi32), hi_gather_idx);
    return asc_select(p_lo, p_hi, m64_b16);
}

// Per-shard Stage 0b Pass 2 (<= 12 chunks for shard u_cnt <= 1536): gather active token bitmaps at
// relative block `cb - cb_base` to build 6-bit `union_mask_ub[i]` AND zero any invalid `bt_ub`!
__simd_vf__ inline void vf_union_build_masks_bt(
        __ubuf__ uint16_t* union_mask_ub,
        __ubuf__ uint16_t* union_blk_ub,
        __ubuf__ uint16_t* bm_base_u16,
        __ubuf__ uint16_t* bit_lut_ub,
        __ubuf__ int32_t* bt_ub,
        uint32_t q_len,
        uint32_t active_tok_mask,
        uint32_t u_cnt,
        uint16_t cb_base,
        uint32_t bt_slice_pages,
        uint32_t max_idx_pages) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_bool m64_b16 = asc_create_mask_b16(PAT_VL64);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t one16 = asc_duplicate_scalar(uint16_t(1u), all16);
    vector_uint16_t mask_0f = asc_duplicate_scalar(uint16_t(15u), all16);
    vector_uint16_t cb_base_v = asc_duplicate_scalar(cb_base, all16);
    vector_uint16_t bit_lut = asc_loadalign(bit_lut_ub);
    vector_int16_t ar16_i = asc_arange(int16_t(0));
    vector_uint16_t hi_idx = asc_and(
        reinterpret_cast<vector_uint16_t&>(ar16_i),
        asc_duplicate_scalar(uint16_t(63u), all16), all16);

    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_uint32_t one32 = asc_duplicate_scalar(1u, all32);
    vector_uint32_t eight32 = asc_duplicate_scalar(8u, all32);
    vector_int32_t zero_i32 = asc_duplicate_scalar(int32_t(0), all32);
    vector_uint32_t bt_pages_v = asc_duplicate_scalar(bt_slice_pages, all32);
    const uint32_t lim_even = ((max_idx_pages - 1u) >> 1) + 1u;
    const uint32_t lim_odd = max_idx_pages >> 1;
    vector_uint32_t lim_even_v = asc_duplicate_scalar(lim_even, all32);
    vector_uint32_t lim_odd_v = asc_duplicate_scalar(lim_odd, all32);

    uint32_t rem = u_cnt;
    for (uint32_t i = 0u; i < u_cnt; i += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem);
        vector_uint16_t cb16 = asc_select(asc_loadalign(union_blk_ub + i), cb_base_v, m16);
        vector_uint16_t rel16 = asc_sub(cb16, cb_base_v, all16);
        vector_uint16_t word_idx = asc_shiftright_scalar(rel16, 4, all16);
        vector_uint16_t bit_pos = asc_and(rel16, mask_0f, all16);
        vector_uint16_t bit_mask = asc_gather(bit_lut, bit_pos);

        vector_uint16_t mask16 = zero16;
        for (uint32_t r = 0u; r < q_len; ++r) {
            if ((active_tok_mask & (1u << r)) == 0u) continue;
            vector_uint16_t w_r;
            asc_gather(w_r, bm_base_u16 + r * kUnionSliceBmStrideU16, word_idx, all16);
            vector_bool has_r = asc_gt(asc_and(w_r, bit_mask, all16), zero16, all16);
            vector_uint16_t bit_r = asc_duplicate_scalar(static_cast<uint16_t>(1u << r), all16);
            mask16 = asc_select(asc_or(mask16, bit_r, all16), mask16, has_r);
        }

        // Exact bt_ub slice validity check: rel_p < bt_slice_pages && phys128 >= 0 && 2*phys128+half64 < max_idx_pages.
        // Note: cb_base is a multiple of 256, so (cb & 8) == (rel_cb & 8).
        vector_uint32_t rel_lo = asc_unpack_lower(rel16);
        vector_uint32_t p_lo = asc_shiftright_scalar(rel_lo, 4, all32);
        vector_bool in_pg_lo = asc_lt(p_lo, bt_pages_v, all32);
        vector_int32_t phys_lo;
        asc_gather(phys_lo, bt_ub, asc_select(p_lo, zero32, in_pg_lo), all32);
        vector_bool nn_lo = asc_ge(phys_lo, zero_i32, all32);
        vector_uint32_t lim_lo = asc_select(
            lim_odd_v, lim_even_v, asc_gt(asc_and(rel_lo, eight32, all32), zero32, all32));
        vector_bool idx_lo = asc_lt(reinterpret_cast<vector_uint32_t&>(phys_lo), lim_lo, all32);
        vector_uint32_t ok_lo = asc_and(
            asc_and(asc_select(one32, zero32, in_pg_lo), asc_select(one32, zero32, nn_lo), all32),
            asc_select(one32, zero32, idx_lo), all32);

        vector_uint32_t rel_hi = asc_unpack_upper(rel16);
        vector_uint32_t p_hi = asc_shiftright_scalar(rel_hi, 4, all32);
        vector_bool in_pg_hi = asc_lt(p_hi, bt_pages_v, all32);
        vector_int32_t phys_hi;
        asc_gather(phys_hi, bt_ub, asc_select(p_hi, zero32, in_pg_hi), all32);
        vector_bool nn_hi = asc_ge(phys_hi, zero_i32, all32);
        vector_uint32_t lim_hi = asc_select(
            lim_odd_v, lim_even_v, asc_gt(asc_and(rel_hi, eight32, all32), zero32, all32));
        vector_bool idx_hi = asc_lt(reinterpret_cast<vector_uint32_t&>(phys_hi), lim_hi, all32);
        vector_uint32_t ok_hi = asc_and(
            asc_and(asc_select(one32, zero32, in_pg_hi), asc_select(one32, zero32, nn_hi), all32),
            asc_select(one32, zero32, idx_hi), all32);

        vector_uint16_t ok16 = pack_two_u32_to_u16(ok_lo, ok_hi, hi_idx, m64_b16);
        vector_bool bt_ok = asc_eq(ok16, one16, all16);
        mask16 = asc_select(mask16, zero16, bt_ok);
        asc_storealign(union_mask_ub + i, asc_select(mask16, zero16, m16), all16);
    }
}

// Convert single token w[t, 0..31] FP32 -> BF16 (RNE) into w_bf16_ub[0..31].
__simd_vf__ inline void vf_cvt_w_f32_to_bf16(__ubuf__ bfloat16_t* dst_bf16, __ubuf__ float* src_f32) {
    vector_bool m32 = asc_create_mask_b32(PAT_VL32);
    vector_float wf = asc_loadalign(src_f32);
    vector_bfloat16_t wb = asc_float2bfloat16_rn(wf, m32, ASC_POSITION_EVEN);
    asc_storealign_pack(
        reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16),
        reinterpret_cast<vector_uint32_t&>(wb),
        m32);
    asc_mem_bar(VST_VLD);
}

// Convert `n_toks` (1..3) contiguous 32-float head weight rows into 256B-aligned BF16 UB slots.
__simd_vf__ inline void vf_cvt_w_batch_f32_to_bf16(
        __ubuf__ bfloat16_t* dst_bf16, __ubuf__ float* src_f32, uint32_t n_toks) {
    vector_bool m32 = asc_create_mask_b32(PAT_VL32);
    vector_float wf01 = asc_loadalign(src_f32);
    vector_bfloat16_t wb0 = asc_float2bfloat16_rn(wf01, m32, ASC_POSITION_EVEN);
    asc_storealign_pack(
        reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16),
        reinterpret_cast<vector_uint32_t&>(wb0), m32);
    if (n_toks >= 2u) {
        vector_bool all32 = asc_create_mask_b32(PAT_ALL);
        vector_int32_t ar32_i = asc_arange(int32_t(0));
        vector_uint32_t lane32 = reinterpret_cast<vector_uint32_t&>(ar32_i);
        vector_uint32_t hi32 = asc_and(
            asc_add_scalar(lane32, 32u, all32),
            asc_duplicate_scalar(63u, all32), all32);
        vector_float wf1 = asc_gather(wf01, hi32);
        vector_bfloat16_t wb1 = asc_float2bfloat16_rn(wf1, m32, ASC_POSITION_EVEN);
        asc_storealign_pack(
            reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16 + 128u),
            reinterpret_cast<vector_uint32_t&>(wb1), m32);
    }
    if (n_toks >= 3u) {
        vector_float wf2 = asc_loadalign(src_f32 + 64u);
        vector_bfloat16_t wb2 = asc_float2bfloat16_rn(wf2, m32, ASC_POSITION_EVEN);
        asc_storealign_pack(
            reinterpret_cast<__ubuf__ uint32_t*>(dst_bf16 + 256u),
            reinterpret_cast<vector_uint32_t&>(wb2), m32);
    }
    asc_mem_bar(VST_VLD);
}

__simd_callee__ inline vector_uint16_t bf16_to_sortable_u16(
        vector_bfloat16_t acc,
        vector_bfloat16_t zero_bf16,
        vector_uint16_t sign_bit,
        vector_uint16_t all_ones,
        vector_bool all16) {
    acc = asc_add(acc, zero_bf16, all16);  // canonicalize -0.0 -> +0.0
    vector_uint16_t bits = reinterpret_cast<vector_uint16_t&>(acc);
    vector_bool is_neg = asc_eq(asc_and(bits, sign_bit, all16), sign_bit, all16);
    vector_uint16_t pos_key = asc_xor(bits, sign_bit, all16);
    vector_uint16_t neg_key = asc_xor(bits, all_ones, all16);
    return asc_select(neg_key, pos_key, is_neg);
}

__simd_callee__ inline void union_mask_and_store_128(
        __ubuf__ uint16_t* dst_ub,
        vector_bfloat16_t acc,
        vector_bfloat16_t zero_bf16,
        vector_uint16_t zero_u16,
        vector_uint16_t one16,
        vector_uint16_t sign_bit,
        vector_uint16_t all_ones,
        vector_uint16_t cb16,
        vector_uint16_t mk16,
        vector_uint16_t j_in_blk,
        uint32_t tok_r,
        uint32_t eff_lt,
        vector_bool all16) {
    vector_uint16_t skey = bf16_to_sortable_u16(acc, zero_bf16, sign_bit, all_ones, all16);
    vector_uint16_t bit_r = asc_duplicate_scalar(static_cast<uint16_t>(1u << tok_r), all16);
    vector_bool in_tok = asc_gt(asc_and(mk16, bit_r, all16), zero_u16, all16);
    vector_uint16_t eff_blks = asc_duplicate_scalar(static_cast<uint16_t>(eff_lt >> 3), all16);
    vector_uint16_t eff_rem = asc_duplicate_scalar(static_cast<uint16_t>(eff_lt & 7u), all16);
    vector_bool lt_blk = asc_lt(cb16, eff_blks, all16);
    vector_bool eq_blk = asc_eq(cb16, eff_blks, all16);
    vector_bool lt_rem = asc_lt(j_in_blk, eff_rem, all16);
    vector_uint16_t c_full = asc_select(one16, zero_u16, lt_blk);
    vector_uint16_t c_tail = asc_and(
        asc_select(one16, zero_u16, eq_blk), asc_select(one16, zero_u16, lt_rem), all16);
    vector_uint16_t c_tok = asc_and(
        asc_select(one16, zero_u16, in_tok), asc_or(c_full, c_tail, all16), all16);
    vector_bool valid = asc_gt(c_tok, zero_u16, all16);
    asc_storealign(dst_ub, asc_select(skey, zero_u16, valid), all16);
}

// Shared 3-token 32-head BF16 FMA reduction for Path 1 (contig) & Path 2 (union).
__simd_callee__ __attribute__((always_inline)) inline void reduce_3tok_bf16_32h(
        __ubuf__ bfloat16_t* qk_slot_ub,
        __ubuf__ bfloat16_t* w_bf16_ub,
        vector_bfloat16_t zero_bf16,
        vector_bool all16,
        vector_bfloat16_t& acc0,
        vector_bfloat16_t& acc1,
        vector_bfloat16_t& acc2) {
    __ubuf__ bfloat16_t* qk0 = qk_slot_ub;
    __ubuf__ bfloat16_t* qk1 = qk_slot_ub + kHeads * kTileKeys;
    __ubuf__ bfloat16_t* qk2 = qk_slot_ub + 2u * kHeads * kTileKeys;
    acc0 = zero_bf16;
    acc1 = zero_bf16;
    acc2 = zero_bf16;
    for (uint32_t h = 0u; h < kHeads; h += 2u) {
        const uint32_t ha = h * kTileKeys;
        const uint32_t hb = (h + 1u) * kTileKeys;
        vector_bfloat16_t q0a = asc_loadalign(qk0 + ha);
        vector_bfloat16_t q1a = asc_loadalign(qk1 + ha);
        vector_bfloat16_t q2a = asc_loadalign(qk2 + ha);
        vector_bfloat16_t w0a, w1a, w2a;
        asc_loadalign_brc(w0a, w_bf16_ub + h);
        asc_loadalign_brc(w1a, w_bf16_ub + 128u + h);
        asc_loadalign_brc(w2a, w_bf16_ub + 256u + h);
        asc_mula(acc0, q0a, w0a, all16);
        asc_mula(acc1, q1a, w1a, all16);
        asc_mula(acc2, q2a, w2a, all16);

        vector_bfloat16_t q0b = asc_loadalign(qk0 + hb);
        vector_bfloat16_t q1b = asc_loadalign(qk1 + hb);
        vector_bfloat16_t q2b = asc_loadalign(qk2 + hb);
        vector_bfloat16_t w0b, w1b, w2b;
        asc_loadalign_brc(w0b, w_bf16_ub + h + 1u);
        asc_loadalign_brc(w1b, w_bf16_ub + 128u + h + 1u);
        asc_loadalign_brc(w2b, w_bf16_ub + 256u + h + 1u);
        asc_mula(acc0, q0b, w0b, all16);
        asc_mula(acc1, q1b, w1b, all16);
        asc_mula(acc2, q2b, w2b, all16);
    }
}

__simd_callee__ __attribute__((always_inline)) inline vector_bfloat16_t reduce_1tok_bf16_32h(
        __ubuf__ bfloat16_t* qk,
        __ubuf__ bfloat16_t* wb,
        vector_bfloat16_t zero_bf16,
        vector_bool all16) {
    vector_bfloat16_t acc = zero_bf16;
    for (uint32_t h = 0u; h < kHeads; ++h) {
        vector_bfloat16_t qv = asc_loadalign(qk + h * kTileKeys);
        vector_bfloat16_t wh;
        asc_loadalign_brc(wh, wb + h);
        asc_mula(acc, qv, wh, all16);
    }
    return acc;
}

// Path 1 (Contig) full 128-lane SIMD 32-head BF16 sequential FMA (FixPipe ReLU active).
__simd_vf__ inline void vf_reduce_128_contig(
        __ubuf__ uint16_t* tok_sc_ub,
        __ubuf__ bfloat16_t* qk_slot_ub,
        __ubuf__ bfloat16_t* w_bf16_ub,
        uint32_t tile_idx,
        uint32_t n_toks) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero_u16 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_bfloat16_t zero_bf16 = reinterpret_cast<vector_bfloat16_t&>(zero_u16);
    vector_uint16_t sign_bit = asc_duplicate_scalar(static_cast<uint16_t>(0x8000u), all16);
    vector_uint16_t all_ones = asc_duplicate_scalar(static_cast<uint16_t>(0xFFFFu), all16);
    const uint32_t sc_off = tile_idx * kTileKeys;

    if (n_toks == 3u) {
        vector_bfloat16_t acc0, acc1, acc2;
        reduce_3tok_bf16_32h(qk_slot_ub, w_bf16_ub, zero_bf16, all16, acc0, acc1, acc2);
        asc_storealign(tok_sc_ub + 0u * kFastMaxKeysPerShard + sc_off,
                       bf16_to_sortable_u16(acc0, zero_bf16, sign_bit, all_ones, all16), all16);
        asc_storealign(tok_sc_ub + 1u * kFastMaxKeysPerShard + sc_off,
                       bf16_to_sortable_u16(acc1, zero_bf16, sign_bit, all_ones, all16), all16);
        asc_storealign(tok_sc_ub + 2u * kFastMaxKeysPerShard + sc_off,
                       bf16_to_sortable_u16(acc2, zero_bf16, sign_bit, all_ones, all16), all16);
        return;
    }

    for (uint32_t lt = 0u; lt < n_toks; ++lt) {
        vector_bfloat16_t acc = reduce_1tok_bf16_32h(
            qk_slot_ub + lt * (kHeads * kTileKeys), w_bf16_ub + lt * 128u, zero_bf16, all16);
        asc_storealign(tok_sc_ub + lt * kFastMaxKeysPerShard + sc_off,
                       bf16_to_sortable_u16(acc, zero_bf16, sign_bit, all_ones, all16), all16);
    }
}

// Path 2 (Request-Union M<=6) full 128-lane SIMD 32-head BF16 FMA with causal & bitmask filtering.
__simd_vf__ inline void vf_reduce_128_union(
        __ubuf__ uint16_t* tok_sc_ub,
        __ubuf__ bfloat16_t* qk_slot_ub,
        __ubuf__ bfloat16_t* w_bf16_ub,
        __ubuf__ uint16_t* union_blk_ub,
        __ubuf__ uint16_t* union_mask_ub,
        uint32_t tile_idx,
        uint32_t n_toks,
        uint32_t r_beg,
        uint32_t eff0,
        uint32_t eff1,
        uint32_t eff2) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero_u16 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint16_t one16 = asc_duplicate_scalar(static_cast<uint16_t>(1u), all16);
    vector_bfloat16_t zero_bf16 = reinterpret_cast<vector_bfloat16_t&>(zero_u16);
    vector_uint16_t sign_bit = asc_duplicate_scalar(static_cast<uint16_t>(0x8000u), all16);
    vector_uint16_t all_ones = asc_duplicate_scalar(static_cast<uint16_t>(0xFFFFu), all16);
    const uint32_t sc_off = tile_idx * kTileKeys;

    vector_int16_t lane_i = asc_arange(int16_t(0));
    vector_uint16_t lane = reinterpret_cast<vector_uint16_t&>(lane_i);
    vector_uint16_t u_idx = asc_add_scalar(
        asc_shiftright_scalar(lane, 3, all16), static_cast<uint16_t>(tile_idx * kTileCandBlocks), all16);
    vector_uint16_t j_in_blk = asc_and(lane, asc_duplicate_scalar(uint16_t(7u), all16), all16);
    vector_uint16_t cb16, mk16;
    asc_gather(cb16, union_blk_ub, u_idx, all16);
    asc_gather(mk16, union_mask_ub, u_idx, all16);

    if (n_toks == 3u) {
        vector_bfloat16_t acc0, acc1, acc2;
        reduce_3tok_bf16_32h(qk_slot_ub, w_bf16_ub, zero_bf16, all16, acc0, acc1, acc2);
        union_mask_and_store_128(
            tok_sc_ub + 0u * kUnionMaxKeysPerShard + sc_off, acc0,
            zero_bf16, zero_u16, one16, sign_bit, all_ones, cb16, mk16, j_in_blk, r_beg + 0u, eff0, all16);
        union_mask_and_store_128(
            tok_sc_ub + 1u * kUnionMaxKeysPerShard + sc_off, acc1,
            zero_bf16, zero_u16, one16, sign_bit, all_ones, cb16, mk16, j_in_blk, r_beg + 1u, eff1, all16);
        union_mask_and_store_128(
            tok_sc_ub + 2u * kUnionMaxKeysPerShard + sc_off, acc2,
            zero_bf16, zero_u16, one16, sign_bit, all_ones, cb16, mk16, j_in_blk, r_beg + 2u, eff2, all16);
        return;
    }

    for (uint32_t lt = 0u; lt < n_toks; ++lt) {
        vector_bfloat16_t acc = reduce_1tok_bf16_32h(
            qk_slot_ub + lt * (kHeads * kTileKeys), w_bf16_ub + lt * 128u, zero_bf16, all16);
        union_mask_and_store_128(
            tok_sc_ub + lt * kUnionMaxKeysPerShard + sc_off, acc,
            zero_bf16, zero_u16, one16, sign_bit, all_ones, cb16, mk16, j_in_blk, r_beg + lt,
            (lt == 0u) ? eff0 : eff1, all16);
    }
}

// Path 3 (General Sparse) full 128-lane SIMD 32-head BF16 sequential FMA (`asc_loadalign_brc`,
// FixPipe hardware ReLU active), exact causal valid mask for 16 candidate blocks (128 keys).
__simd_vf__ inline void vf_reduce_128_general(
        __ubuf__ uint16_t* my_keys_ub,
        __ubuf__ int32_t* my_idxs_ub,
        __ubuf__ bfloat16_t* qk_ub,
        __ubuf__ bfloat16_t* w_bf16_ub,
        __ubuf__ int32_t* blk_valid_cnt_ub,
        __ubuf__ int32_t* blk_base_idx_ub,
        uint32_t sub_tile_idx) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m64_b16 = asc_create_mask_b16(PAT_VL64);
    vector_uint16_t zero_u16 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_bfloat16_t zero_bf16 = reinterpret_cast<vector_bfloat16_t&>(zero_u16);
    vector_uint16_t sign_bit = asc_duplicate_scalar(static_cast<uint16_t>(0x8000u), all16);
    vector_uint16_t all_ones = asc_duplicate_scalar(static_cast<uint16_t>(0xFFFFu), all16);
    vector_bfloat16_t acc = zero_bf16;

    for (uint32_t h = 0u; h < kHeads; h += 4u) {
        vector_bfloat16_t q0 = asc_loadalign(qk_ub + (h + 0u) * kTileKeys);
        vector_bfloat16_t q1 = asc_loadalign(qk_ub + (h + 1u) * kTileKeys);
        vector_bfloat16_t q2 = asc_loadalign(qk_ub + (h + 2u) * kTileKeys);
        vector_bfloat16_t q3 = asc_loadalign(qk_ub + (h + 3u) * kTileKeys);
        vector_bfloat16_t w0, w1, w2, w3;
        asc_loadalign_brc(w0, w_bf16_ub + h + 0u);
        asc_loadalign_brc(w1, w_bf16_ub + h + 1u);
        asc_loadalign_brc(w2, w_bf16_ub + h + 2u);
        asc_loadalign_brc(w3, w_bf16_ub + h + 3u);
        asc_mula(acc, q0, w0, all16);
        asc_mula(acc, q1, w1, all16);
        asc_mula(acc, q2, w2, all16);
        asc_mula(acc, q3, w3, all16);
    }

    vector_uint16_t skey = bf16_to_sortable_u16(acc, zero_bf16, sign_bit, all_ones, all16);

    // Compute exact 128 logical indices & causal valid mask across 16 candidate blocks (2 x 64 lanes).
    vector_int32_t lane32_i = asc_arange(int32_t(0));
    vector_uint32_t lane32 = reinterpret_cast<vector_uint32_t&>(lane32_i);
    vector_uint32_t m_lo = asc_shiftright_scalar(lane32, 3, all32);
    vector_uint32_t m_hi = asc_add_scalar(m_lo, 8u, all32);
    vector_uint32_t j_u = asc_and(lane32, asc_duplicate_scalar(7u, all32), all32);
    vector_int32_t j_i = reinterpret_cast<vector_int32_t&>(j_u);
    vector_int32_t neg1_32 = asc_duplicate_scalar(int32_t(-1), all32);
    vector_uint32_t one32 = asc_duplicate_scalar(1u, all32);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);

    vector_int32_t vcnt_tbl = asc_loadalign(blk_valid_cnt_ub);
    vector_int32_t base_tbl = asc_loadalign(blk_base_idx_ub);

    vector_int32_t cnt_lo = asc_gather(vcnt_tbl, m_lo);
    vector_int32_t base_lo = asc_gather(base_tbl, m_lo);
    vector_bool valid_lo = asc_lt(j_i, cnt_lo, all32);
    asc_storealign(
        my_idxs_ub + sub_tile_idx * kTileKeys,
        asc_select(asc_add(base_lo, j_i, all32), neg1_32, valid_lo), all32);

    vector_int32_t cnt_hi = asc_gather(vcnt_tbl, m_hi);
    vector_int32_t base_hi = asc_gather(base_tbl, m_hi);
    vector_bool valid_hi = asc_lt(j_i, cnt_hi, all32);
    asc_storealign(
        my_idxs_ub + sub_tile_idx * kTileKeys + 64u,
        asc_select(asc_add(base_hi, j_i, all32), neg1_32, valid_hi), all32);

    vector_int16_t ar16_i = asc_arange(int16_t(0));
    vector_uint16_t hi_idx = asc_and(
        reinterpret_cast<vector_uint16_t&>(ar16_i),
        asc_duplicate_scalar(static_cast<uint16_t>(63u), all16), all16);
    vector_uint32_t v_lo_u32 = asc_select(one32, zero32, valid_lo);
    vector_uint32_t v_hi_u32 = asc_select(one32, zero32, valid_hi);
    vector_uint16_t v_u16 = pack_two_u32_to_u16(v_lo_u32, v_hi_u32, hi_idx, m64_b16);
    vector_bool valid16 = asc_eq(v_u16, asc_duplicate_scalar(static_cast<uint16_t>(1u), all16), all16);
    asc_storealign(my_keys_ub + sub_tile_idx * kTileKeys, asc_select(skey, zero_u16, valid16), all16);
}

// Pad [n_sub_tiles * 128 .. n_pad) with (key=0, idx=-1) for Path 3.
__simd_vf__ inline void vf_pad_keys_idxs_128(
        __ubuf__ uint16_t* keys_ub,
        __ubuf__ int32_t* idxs_ub,
        uint32_t n_sub_tiles,
        uint32_t n_pad) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_int32_t neg1_32 = asc_duplicate_scalar(int32_t(-1), all32);
    const uint32_t filled = n_sub_tiles * kTileKeys;
    for (uint32_t off = filled; off < n_pad; off += 128u) {
        asc_storealign(keys_ub + off, zero16, all16);
    }
    for (uint32_t off = filled; off < n_pad; off += 64u) {
        asc_storealign(idxs_ub + off, neg1_32, all32);
    }
}

// Pad [sum_cnt .. n_pad) with (key=0, idx=-1) for arbitrary sum_cnt <= n_pad (n_pad multiple of 256).
__simd_vf__ inline void vf_pad_tail_zero_neg1(
        __ubuf__ uint16_t* keys_ub,
        __ubuf__ int32_t* idxs_ub,
        uint32_t sum_cnt,
        uint32_t n_pad) {
    if (sum_cnt >= n_pad) return;
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_int32_t neg1_32 = asc_duplicate_scalar(int32_t(-1), all32);

    const uint32_t k_base = sum_cnt & ~127u;
    const uint32_t k_rem = sum_cnt - k_base;
    if (k_rem != 0u) {
        vector_int16_t ar16_i = asc_arange(int16_t(0));
        vector_uint16_t ar16 = reinterpret_cast<vector_uint16_t&>(ar16_i);
        vector_bool keep16 = asc_lt(
            ar16, asc_duplicate_scalar(static_cast<uint16_t>(k_rem), all16), all16);
        vector_uint16_t cur = asc_loadalign(keys_ub + k_base);
        asc_storealign(keys_ub + k_base, asc_select(cur, zero16, keep16), all16);
    }
    for (uint32_t off = (k_rem != 0u) ? (k_base + 128u) : k_base; off < n_pad; off += 128u) {
        asc_storealign(keys_ub + off, zero16, all16);
    }

    const uint32_t i_base = sum_cnt & ~63u;
    const uint32_t i_rem = sum_cnt - i_base;
    if (i_rem != 0u) {
        vector_int32_t ar32 = asc_arange(int32_t(0));
        vector_bool keep32 = asc_lt(
            ar32, asc_duplicate_scalar(static_cast<int32_t>(i_rem), all32), all32);
        vector_int32_t cur = asc_loadalign(idxs_ub + i_base);
        asc_storealign(idxs_ub + i_base, asc_select(cur, neg1_32, keep32), all32);
    }
    for (uint32_t off = (i_rem != 0u) ? (i_base + 64u) : i_base; off < n_pad; off += 64u) {
        asc_storealign(idxs_ub + off, neg1_32, all32);
    }
}

__simd_vf__ inline void vf_fill_neg1_512(__ubuf__ int32_t* idxs_ub) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t neg1_32 = asc_duplicate_scalar(int32_t(-1), all32);
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        asc_storealign(idxs_ub + c * 64u, neg1_32, all32);
    }
}

// Path 1 Stage-1 pass-through (n_v <= topk): copy src_sc[0..n_v) & fill iota [base..base+n_v),
// padding [n_v..k_emit) with (score=0u, idx=-1) so k_emit is always a multiple of 16!
__simd_vf__ inline void vf_copy_sc_and_iota_pad(
        __ubuf__ uint16_t* dst_sc,
        __ubuf__ int32_t* dst_idx,
        __ubuf__ uint16_t* src_sc,
        uint32_t base,
        uint32_t n_valid,
        uint32_t k_emit) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_int16_t ar16_i = asc_arange(int16_t(0));
    vector_uint16_t ar16 = reinterpret_cast<vector_uint16_t&>(ar16_i);
    vector_uint16_t nv16 = asc_duplicate_scalar(static_cast<uint16_t>(n_valid), all16);

    uint32_t rem16 = k_emit;
    for (uint32_t i = 0u; i < k_emit; i += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem16);
        vector_uint16_t lane = asc_add_scalar(ar16, static_cast<uint16_t>(i), all16);
        vector_bool v16 = asc_lt(lane, nv16, all16);
        vector_uint16_t sc = asc_select(asc_loadalign(src_sc + i), zero16, v16);
        asc_storealign(dst_sc + i, sc, m16);
    }

    vector_int32_t ar32 = asc_arange(int32_t(0));
    vector_int32_t neg1 = asc_duplicate_scalar(int32_t(-1), all32);
    vector_int32_t nv32 = asc_duplicate_scalar(static_cast<int32_t>(n_valid), all32);
    uint32_t rem32 = k_emit;
    for (uint32_t i = 0u; i < k_emit; i += 64u) {
        vector_bool m32 = asc_update_mask_b32(rem32);
        vector_int32_t rel = asc_add_scalar(ar32, static_cast<int32_t>(i), all32);
        vector_int32_t idx = asc_add_scalar(ar32, static_cast<int32_t>(base + i), all32);
        asc_storealign(dst_idx + i, asc_select(idx, neg1, asc_lt(rel, nv32, all32)), m32);
    }
}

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

// Stage 2 helper (total_cands <= topk): compact positions with score > 0 and emit
// exact n_valid broadcast across all 64 lanes of n_valid_u32_ub (zero PIPE_V->PIPE_S stall!).
__simd_vf__ inline void vf_compact_valid_pos_and_cnt(
        __ubuf__ uint16_t* dst_pos_ub,
        __ubuf__ uint32_t* n_valid_u32_ub,
        __ubuf__ uint16_t* scores_ub,
        uint32_t count) {
    asc_mem_bar(VST_VLD);
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t one16 = asc_duplicate_scalar(uint16_t(1u), all16);
    vector_int16_t ar16_i = asc_arange(int16_t(0));
    vector_uint16_t ar16 = reinterpret_cast<vector_uint16_t&>(ar16_i);
    vector_uint16_t cnt_acc = zero16;

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign ureg;
    vector_uint16_t sq_tmp;

    uint32_t rem = count;
    for (uint32_t p = 0u; p < count; p += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem);
        vector_uint16_t sc = asc_select(asc_loadalign(scores_ub + p), zero16, m16);
        vector_bool gt0 = asc_gt(sc, zero16, all16);
        cnt_acc = asc_add(cnt_acc, asc_select(one16, zero16, gt0), all16);
        vector_uint16_t pos = asc_add_scalar(ar16, static_cast<uint16_t>(p), all16);
        asc_squeeze_and_storeunalign(dst_pos_ub, sq_tmp, ureg, pos, gt0);
    }
    asc_squeeze_and_storeunalign_finalize(dst_pos_ub, ureg);
    vector_uint32_t total_v = asc_duplicate(asc_reduce_sum(cnt_acc, all16), all32);
    asc_storealign(n_valid_u32_ub, total_v, all32);
    asc_mem_bar(VST_VLD);
}

// Stage 2 helper (total_cands <= topk): gather valid indices at compacted pos_u16[0..n_valid)
// and pad [n_valid..count) with -1 (100% dense valid prefix + -1 tail).
__simd_vf__ inline void vf_gather_i32_by_u16_pad_neg1(
        __ubuf__ int32_t* dst,
        __ubuf__ int32_t* src_tbl,
        __ubuf__ uint16_t* pos_u16,
        __ubuf__ uint32_t* n_valid_u32_ub,
        uint32_t count) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_int32_t neg1_32 = asc_duplicate_scalar(int32_t(-1), all32);
    vector_uint32_t n_valid_v = asc_loadalign(n_valid_u32_ub);
    vector_int32_t ar32_i = asc_arange(int32_t(0));
    vector_uint32_t ar32 = reinterpret_cast<vector_uint32_t&>(ar32_i);
    uint32_t rem32 = count;
    for (uint32_t i = 0u; i < count; i += 128u) {
        vector_uint16_t p16 = asc_loadalign(pos_u16 + i);
        vector_uint32_t p_lo = asc_unpack_lower(p16);
        vector_uint32_t p_hi = asc_unpack_upper(p16);

        vector_bool m0 = asc_update_mask_b32(rem32);
        vector_uint32_t lane0 = asc_add_scalar(ar32, i, all32);
        vector_bool v0 = asc_lt(lane0, n_valid_v, all32);
        vector_int32_t g0;
        asc_gather(g0, src_tbl, asc_select(p_lo, zero32, v0), m0);
        asc_storealign(dst + i, asc_select(g0, neg1_32, v0), m0);

        if (i + 64u < count) {
            vector_bool m1 = asc_update_mask_b32(rem32);
            vector_uint32_t lane1 = asc_add_scalar(ar32, i + 64u, all32);
            vector_bool v1 = asc_lt(lane1, n_valid_v, all32);
            vector_int32_t g1;
            asc_gather(g1, src_tbl, asc_select(p_hi, zero32, v1), m1);
            asc_storealign(dst + i + 64u, asc_select(g1, neg1_32, v1), m1);
        }
    }
    asc_mem_bar(VST_VLD);
}

__simd_vf__ inline void vf_gather_fast_shard_topk(
        __ubuf__ uint16_t* dst_sc,
        __ubuf__ int32_t*  dst_idx,
        __ubuf__ uint16_t* src_sc,
        __ubuf__ uint16_t* pos_u16,
        uint32_t key_base,
        uint32_t k_want,
        uint32_t k_emit) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_int16_t ar16_i = asc_arange(int16_t(0));
    vector_uint16_t ar16 = reinterpret_cast<vector_uint16_t&>(ar16_i);
    vector_uint16_t kw16 = asc_duplicate_scalar(static_cast<uint16_t>(k_want), all16);
    vector_int32_t ar32_i = asc_arange(int32_t(0));
    vector_uint32_t ar32 = reinterpret_cast<vector_uint32_t&>(ar32_i);
    vector_uint32_t kw32 = asc_duplicate_scalar(k_want, all32);
    vector_int32_t base_v = asc_duplicate_scalar(static_cast<int32_t>(key_base), all32);
    vector_int32_t neg1_32 = asc_duplicate_scalar(int32_t(-1), all32);

    uint32_t rem16 = k_emit;
    for (uint32_t i = 0u; i < k_emit; i += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem16);
        vector_uint16_t lane = asc_add_scalar(ar16, static_cast<uint16_t>(i), all16);
        vector_bool in_w = asc_lt(lane, kw16, all16);
        vector_uint16_t p16 = asc_select(asc_loadalign(pos_u16 + i), zero16, in_w);
        vector_uint16_t sc;
        asc_gather(sc, src_sc, p16, all16);
        asc_storealign(dst_sc + i, asc_select(sc, zero16, in_w), m16);
    }

    uint32_t rem32 = k_emit;
    for (uint32_t i = 0u; i < k_emit; i += 128u) {
        vector_uint16_t p16 = asc_loadalign(pos_u16 + i);
        vector_uint32_t p_lo = asc_unpack_lower(p16);
        vector_uint32_t p_hi = asc_unpack_upper(p16);

        vector_bool m0 = asc_update_mask_b32(rem32);
        vector_bool v0 = asc_lt(asc_add_scalar(ar32, i, all32), kw32, all32);
        vector_int32_t idx0 = asc_add(reinterpret_cast<vector_int32_t&>(p_lo), base_v, all32);
        asc_storealign(dst_idx + i, asc_select(idx0, neg1_32, v0), m0);

        if (i + 64u < k_emit) {
            vector_bool m1 = asc_update_mask_b32(rem32);
            vector_bool v1 = asc_lt(asc_add_scalar(ar32, i + 64u, all32), kw32, all32);
            vector_int32_t idx1 = asc_add(reinterpret_cast<vector_int32_t&>(p_hi), base_v, all32);
            asc_storealign(dst_idx + i + 64u, asc_select(idx1, neg1_32, v1), m1);
        }
    }
}

// Path 2 Stage-1 identity index reconstruction when n_keys <= topk (n_keys multiple of 128):
// dst_idx[p] = (src_sc[p] == 0) ? -1 : (union_blk_ub[p >> 3] * 8 + (p & 7)).
__simd_vf__ inline void vf_build_union_shard_idxs_identity(
        __ubuf__ int32_t* dst_idx,
        __ubuf__ uint16_t* src_sc,
        __ubuf__ uint16_t* union_blk_ub,
        uint32_t n_keys) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_int32_t neg1_32 = asc_duplicate_scalar(int32_t(-1), all32);
    vector_int16_t ar16_i = asc_arange(int16_t(0));
    vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t&>(ar16_i);
    vector_uint16_t blk_off = asc_shiftright_scalar(lane16, 3, all16);
    vector_uint16_t j16 = asc_and(lane16, asc_duplicate_scalar(uint16_t(7u), all16), all16);
    vector_uint32_t j_lo = asc_unpack_lower(j16);
    vector_uint32_t j_hi = asc_unpack_upper(j16);

    for (uint32_t i = 0u; i < n_keys; i += 128u) {
        vector_uint16_t sc = asc_loadalign(src_sc + i);
        vector_uint16_t u16 = asc_add_scalar(blk_off, static_cast<uint16_t>(i >> 3), all16);
        vector_uint16_t cb16;
        asc_gather(cb16, union_blk_ub, u16, all16);

        vector_uint32_t cb_lo = asc_unpack_lower(cb16);
        vector_uint32_t cb_hi = asc_unpack_upper(cb16);
        vector_uint32_t sc_lo = asc_unpack_lower(sc);
        vector_uint32_t sc_hi = asc_unpack_upper(sc);

        vector_uint32_t raw_lo = asc_or(asc_shiftleft_scalar(cb_lo, 3, all32), j_lo, all32);
        vector_int32_t idx_lo = asc_select(
            reinterpret_cast<vector_int32_t&>(raw_lo), neg1_32, asc_gt(sc_lo, zero32, all32));
        asc_storealign(dst_idx + i, idx_lo, all32);

        vector_uint32_t raw_hi = asc_or(asc_shiftleft_scalar(cb_hi, 3, all32), j_hi, all32);
        vector_int32_t idx_hi = asc_select(
            reinterpret_cast<vector_int32_t&>(raw_hi), neg1_32, asc_gt(sc_hi, zero32, all32));
        asc_storealign(dst_idx + i + 64u, idx_hi, all32);
    }
}

// Path 2 Stage-1 Top-K gather: gather winning scores & reconstruct exact logical index
// `(sc == 0) ? -1 : (union_blk_ub[p >> 3] * 8 + (p & 7))` in pure SIMD, padding
// [n_valid_out..k_emit) with (sc=0, idx=-1) so k_emit is always a multiple of 16 and
// valid entries form a dense strictly-ascending prefix!
__simd_vf__ inline void vf_gather_union_shard_topk(
        __ubuf__ uint16_t* dst_sc,
        __ubuf__ int32_t*  dst_idx,
        __ubuf__ uint16_t* src_sc,
        __ubuf__ uint16_t* union_blk_ub,
        __ubuf__ uint16_t* pos_u16,
        __ubuf__ uint32_t* n_valid_u32_ub,
        uint32_t k_emit) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(uint16_t(0u), all16);
    vector_uint16_t seven16 = asc_duplicate_scalar(uint16_t(7u), all16);
    vector_int16_t ar16_i = asc_arange(int16_t(0));
    vector_uint16_t ar16 = reinterpret_cast<vector_uint16_t&>(ar16_i);
    vector_uint16_t nv16 = asc_duplicate(asc_pack_to_low(asc_loadalign(n_valid_u32_ub)), all16);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_int32_t neg1_32 = asc_duplicate_scalar(int32_t(-1), all32);

    uint32_t rem16 = k_emit;
    uint32_t rem32 = k_emit;
    for (uint32_t i = 0u; i < k_emit; i += 128u) {
        vector_bool m16 = asc_update_mask_b16(rem16);
        vector_uint16_t lane = asc_add_scalar(ar16, static_cast<uint16_t>(i), all16);
        vector_bool in_w = asc_lt(lane, nv16, all16);
        vector_uint16_t p16 = asc_select(asc_loadalign(pos_u16 + i), zero16, in_w);
        vector_uint16_t sc_raw;
        asc_gather(sc_raw, src_sc, p16, all16);
        vector_uint16_t sc = asc_select(sc_raw, zero16, in_w);
        asc_storealign(dst_sc + i, sc, m16);

        vector_uint16_t u16 = asc_shiftright_scalar(p16, 3, all16);
        vector_uint16_t j16 = asc_and(p16, seven16, all16);
        vector_uint16_t cb16;
        asc_gather(cb16, union_blk_ub, u16, all16);

        vector_uint32_t cb_lo = asc_unpack_lower(cb16);
        vector_uint32_t cb_hi = asc_unpack_upper(cb16);
        vector_uint32_t j_lo = asc_unpack_lower(j16);
        vector_uint32_t j_hi = asc_unpack_upper(j16);
        vector_uint32_t sc_lo = asc_unpack_lower(sc);
        vector_uint32_t sc_hi = asc_unpack_upper(sc);

        vector_bool m0 = asc_update_mask_b32(rem32);
        vector_uint32_t raw0 = asc_or(asc_shiftleft_scalar(cb_lo, 3, all32), j_lo, all32);
        vector_int32_t idx0 = asc_select(
            reinterpret_cast<vector_int32_t&>(raw0), neg1_32, asc_gt(sc_lo, zero32, all32));
        asc_storealign(dst_idx + i, idx0, m0);

        if (i + 64u < k_emit) {
            vector_bool m1 = asc_update_mask_b32(rem32);
            vector_uint32_t raw1 = asc_or(asc_shiftleft_scalar(cb_hi, 3, all32), j_hi, all32);
            vector_int32_t idx1 = asc_select(
                reinterpret_cast<vector_int32_t&>(raw1), neg1_32, asc_gt(sc_hi, zero32, all32));
            asc_storealign(dst_idx + i + 64u, idx1, m1);
        }
    }
}

using dsv41::vf_radix_topk_u16;
using dsv41::vf_bitonic_sort_u32_512;

// Pass 1 of Path 3 chistv2 radix TopK (2-way unrolled): high byte histogram of uint16 sort keys.
__simd_vf__ inline void vf_hist_hi_u16(
        __ubuf__ uint16_t* hist_ub,
        __ubuf__ uint16_t* keys_ub,
        uint32_t n_pad) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all8 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t h0_0 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint16_t h1_0 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint16_t h0_1 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint16_t h1_1 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    auto* ku8 = reinterpret_cast<__ubuf__ uint8_t*>(keys_ub);
    const uint32_t chunks = n_pad >> 8;
    uint32_t c = 0u;
    for (; c + 1u < chunks; c += 2u) {
        vector_uint8_t b0, b1, lo0, hi0, lo1, hi1;
        b0 = asc_loadalign(ku8 + c * 512u);
        b1 = asc_loadalign(ku8 + c * 512u + 256u);
        asc_deintlv(lo0, hi0, b0, b1);
        b0 = asc_loadalign(ku8 + (c + 1u) * 512u);
        b1 = asc_loadalign(ku8 + (c + 1u) * 512u + 256u);
        asc_deintlv(lo1, hi1, b0, b1);
        asc_cumulative_histogram_bin0(h0_0, hi0, all8);
        asc_cumulative_histogram_bin1(h1_0, hi0, all8);
        asc_cumulative_histogram_bin0(h0_1, hi1, all8);
        asc_cumulative_histogram_bin1(h1_1, hi1, all8);
    }
    vector_uint16_t h0 = asc_add(h0_0, h0_1, all16);
    vector_uint16_t h1 = asc_add(h1_0, h1_1, all16);
    if (c < chunks) {
        vector_uint8_t b0 = asc_loadalign(ku8 + c * 512u);
        vector_uint8_t b1 = asc_loadalign(ku8 + c * 512u + 256u);
        vector_uint8_t lo_b, hi_b;
        asc_deintlv(lo_b, hi_b, b0, b1);
        asc_cumulative_histogram_bin0(h0, hi_b, all8);
        asc_cumulative_histogram_bin1(h1, hi_b, all8);
    }
    asc_storealign(hist_ub, h0, all16);
    asc_storealign(hist_ub + 128u, h1, all16);
}

// Pass 2 of Path 3 chistv2 radix TopK (2-way unrolled): low byte histogram masked by hi_byte == hi_target.
__simd_vf__ inline void vf_hist_lo_u16(
        __ubuf__ uint16_t* hist_ub,
        __ubuf__ uint16_t* keys_ub,
        uint32_t n_pad,
        uint8_t hi_target) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all8 = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t h0_0 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint16_t h1_0 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint16_t h0_1 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint16_t h1_1 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint8_t hi_t = asc_duplicate_scalar(hi_target, all8);
    auto* ku8 = reinterpret_cast<__ubuf__ uint8_t*>(keys_ub);
    const uint32_t chunks = n_pad >> 8;
    uint32_t c = 0u;
    for (; c + 1u < chunks; c += 2u) {
        vector_uint8_t b0, b1, lo0, hi0, lo1, hi1;
        b0 = asc_loadalign(ku8 + c * 512u);
        b1 = asc_loadalign(ku8 + c * 512u + 256u);
        asc_deintlv(lo0, hi0, b0, b1);
        b0 = asc_loadalign(ku8 + (c + 1u) * 512u);
        b1 = asc_loadalign(ku8 + (c + 1u) * 512u + 256u);
        asc_deintlv(lo1, hi1, b0, b1);
        vector_bool eq0 = asc_eq(hi0, hi_t, all8);
        vector_bool eq1 = asc_eq(hi1, hi_t, all8);
        asc_cumulative_histogram_bin0(h0_0, lo0, eq0);
        asc_cumulative_histogram_bin1(h1_0, lo0, eq0);
        asc_cumulative_histogram_bin0(h0_1, lo1, eq1);
        asc_cumulative_histogram_bin1(h1_1, lo1, eq1);
    }
    vector_uint16_t h0 = asc_add(h0_0, h0_1, all16);
    vector_uint16_t h1 = asc_add(h1_0, h1_1, all16);
    if (c < chunks) {
        vector_uint8_t b0 = asc_loadalign(ku8 + c * 512u);
        vector_uint8_t b1 = asc_loadalign(ku8 + c * 512u + 256u);
        vector_uint8_t lo_b, hi_b;
        asc_deintlv(lo_b, hi_b, b0, b1);
        vector_bool eq_hi = asc_eq(hi_b, hi_t, all8);
        asc_cumulative_histogram_bin0(h0, lo_b, eq_hi);
        asc_cumulative_histogram_bin1(h1, lo_b, eq_hi);
    }
    asc_storealign(hist_ub, h0, all16);
    asc_storealign(hist_ub + 128u, h1, all16);
}

// Compact positions p in [0, n_pad) where keys[p] > kth (IsGt=true) or keys[p] == kth (IsGt=false).
template <bool IsGt>
__simd_vf__ inline void vf_compact_pos_u16(
        __ubuf__ uint16_t* dst_pos_ub,
        __ubuf__ uint16_t* keys_ub,
        uint32_t n_pad,
        uint16_t kth) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t kth_v = asc_duplicate_scalar(kth, all16);
    asc_squeeze_and_storeunalign_init();
    vector_store_unalign ureg;
    vector_uint16_t sq_tmp;
    const uint32_t chunks = n_pad >> 7;
    for (uint32_t c = 0u; c < chunks; ++c) {
        vector_uint16_t keys = asc_loadalign(keys_ub + c * 128u);
        vector_int16_t pos_i = asc_arange(static_cast<int16_t>(c * 128u));
        vector_uint16_t pos = reinterpret_cast<vector_uint16_t&>(pos_i);
        vector_bool m = IsGt ? asc_gt(keys, kth_v, all16) : asc_eq(keys, kth_v, all16);
        asc_squeeze_and_storeunalign(dst_pos_ub, sq_tmp, ureg, pos, m);
    }
    asc_squeeze_and_storeunalign_finalize(dst_pos_ub, ureg);
    asc_mem_bar(VST_VLD);
}

// Gather tied logical indices eq_val_ub[i] = idxs_ub[eq_pos_ub[i]] for i < n_eq; pad tail with 0x7FFFFFFF.
__simd_vf__ inline void vf_gather_eq_vals(
        __ubuf__ int32_t* eq_val_ub,
        __ubuf__ int32_t* idxs_ub,
        __ubuf__ uint16_t* eq_pos_ub,
        uint32_t n_eq,
        uint32_t n_eq_pad128) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_int32_t big32 = asc_duplicate_scalar(int32_t(0x7FFFFFFF), all32);
    vector_uint32_t n_eq_v = asc_duplicate_scalar(n_eq, all32);
    const uint32_t pairs = n_eq_pad128 >> 7;
    for (uint32_t p = 0u; p < pairs; ++p) {
        vector_uint16_t pos128 = asc_loadalign(eq_pos_ub + p * 128u);
        vector_uint32_t pos_lo = asc_unpack_lower(pos128);
        vector_uint32_t pos_hi = asc_unpack_upper(pos128);

        vector_int32_t idx_lo_i = asc_arange(static_cast<int32_t>(p * 128u));
        vector_uint32_t idx_lo = reinterpret_cast<vector_uint32_t&>(idx_lo_i);
        vector_bool v_lo = asc_lt(idx_lo, n_eq_v, all32);
        vector_uint32_t safe_lo = asc_select(pos_lo, zero32, v_lo);
        vector_int32_t g_lo;
        asc_gather(g_lo, idxs_ub, safe_lo, all32);
        vector_int32_t val_lo = asc_select(g_lo, big32, v_lo);
        asc_storealign(eq_val_ub + p * 128u, val_lo, all32);

        vector_int32_t idx_hi_i = asc_arange(static_cast<int32_t>(p * 128u + 64u));
        vector_uint32_t idx_hi = reinterpret_cast<vector_uint32_t&>(idx_hi_i);
        vector_bool v_hi = asc_lt(idx_hi, n_eq_v, all32);
        vector_uint32_t safe_hi = asc_select(pos_hi, zero32, v_hi);
        vector_int32_t g_hi;
        asc_gather(g_hi, idxs_ub, safe_hi, all32);
        vector_int32_t val_hi = asc_select(g_hi, big32, v_hi);
        asc_storealign(eq_val_ub + p * 128u + 64u, val_hi, all32);
    }
    asc_mem_bar(VST_VLD);
}

// 1-byte chistv2 histogram over eq_val_ub[0..n_eq_pad128-1] for exact 32-bit radix-min tie-breaking.
__simd_vf__ inline void vf_hist_u32_byte(
        __ubuf__ uint16_t* hist_ub,
        __ubuf__ int32_t* eq_val_ub,
        uint32_t n_eq_vecs64,
        uint32_t prefix,
        uint32_t prefix_mask,
        int16_t shift) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m64_b8 = asc_create_mask_b8(PAT_VL64);
    vector_uint16_t h0 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint16_t h1 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint32_t pfx_v = asc_duplicate_scalar(prefix, all32);
    vector_uint32_t pmsk_v = asc_duplicate_scalar(prefix_mask, all32);
    vector_uint32_t one32 = asc_duplicate_scalar(1u, all32);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_uint8_t one8 = asc_duplicate_scalar(static_cast<uint8_t>(1u), m64_b8);

    for (uint32_t v = 0u; v < n_eq_vecs64; ++v) {
        vector_uint32_t val = asc_loadalign(reinterpret_cast<__ubuf__ uint32_t*>(eq_val_ub) + v * 64u);
        vector_bool act32 = asc_eq(asc_and(val, pmsk_v, all32), pfx_v, all32);
        vector_uint32_t shifted = asc_shiftright_scalar(val, shift, all32);
        vector_uint8_t bytes64 = asc_pack_to_low(asc_pack_to_low(shifted));
        vector_uint32_t act_u32 = asc_select(one32, zero32, act32);
        vector_uint8_t act_u8 = asc_pack_to_low(asc_pack_to_low(act_u32));
        vector_bool mask8 = asc_eq(act_u8, one8, m64_b8);
        asc_cumulative_histogram_bin0(h0, bytes64, mask8);
        asc_cumulative_histogram_bin1(h1, bytes64, mask8);
    }
    asc_storealign(hist_ub, h0, all16);
    asc_storealign(hist_ub + 128u, h1, all16);
}

// Compact tied positions in eq_pos_ub[0..n_eq-1]: first eq_val < thresh, then eq_val == thresh.
__simd_vf__ inline void vf_compact_eq_pos_tiebreak(
        __ubuf__ uint16_t* dst_pos_ub,
        __ubuf__ uint16_t* eq_pos_ub,
        __ubuf__ int32_t* eq_val_ub,
        uint32_t n_eq_pad128,
        int32_t thresh) {
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool m64_b16 = asc_create_mask_b16(PAT_VL64);
    vector_int32_t th_v = asc_duplicate_scalar(thresh, all32);
    vector_uint32_t one32 = asc_duplicate_scalar(1u, all32);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_uint16_t one16 = asc_duplicate_scalar(static_cast<uint16_t>(1u), all16);
    vector_int16_t ar16_i = asc_arange(int16_t(0));
    vector_uint16_t hi_idx = asc_and(
        reinterpret_cast<vector_uint16_t&>(ar16_i),
        asc_duplicate_scalar(static_cast<uint16_t>(63u), all16), all16);
    const uint32_t pairs = n_eq_pad128 >> 7;

    asc_squeeze_and_storeunalign_init();
    vector_store_unalign ureg;
    vector_uint16_t sq_tmp;

    for (uint32_t p = 0u; p < pairs; ++p) {
        vector_int32_t v_lo = asc_loadalign(eq_val_ub + p * 128u);
        vector_int32_t v_hi = asc_loadalign(eq_val_ub + p * 128u + 64u);
        vector_uint32_t m_lo32 = asc_select(one32, zero32, asc_lt(v_lo, th_v, all32));
        vector_uint32_t m_hi32 = asc_select(one32, zero32, asc_lt(v_hi, th_v, all32));
        vector_uint16_t m16_u = pack_two_u32_to_u16(m_lo32, m_hi32, hi_idx, m64_b16);
        vector_bool m16 = asc_eq(m16_u, one16, all16);
        vector_uint16_t pos = asc_loadalign(eq_pos_ub + p * 128u);
        asc_squeeze_and_storeunalign(dst_pos_ub, sq_tmp, ureg, pos, m16);
    }
    for (uint32_t p = 0u; p < pairs; ++p) {
        vector_int32_t v_lo = asc_loadalign(eq_val_ub + p * 128u);
        vector_int32_t v_hi = asc_loadalign(eq_val_ub + p * 128u + 64u);
        vector_uint32_t m_lo32 = asc_select(one32, zero32, asc_eq(v_lo, th_v, all32));
        vector_uint32_t m_hi32 = asc_select(one32, zero32, asc_eq(v_hi, th_v, all32));
        vector_uint16_t m16_u = pack_two_u32_to_u16(m_lo32, m_hi32, hi_idx, m64_b16);
        vector_bool m16 = asc_eq(m16_u, one16, all16);
        vector_uint16_t pos = asc_loadalign(eq_pos_ub + p * 128u);
        asc_squeeze_and_storeunalign(dst_pos_ub, sq_tmp, ureg, pos, m16);
    }
    asc_squeeze_and_storeunalign_finalize(dst_pos_ub, ureg);
    asc_mem_bar(VST_VLD);
}

// Gather winning (keys, idxs) at positions win_pos_ub[0..valid_out-1]; pad [valid_out..511] with (0, -1).
template <bool WriteKeys>
__simd_vf__ inline void vf_gather_topk_outputs(
        __ubuf__ uint16_t* out_keys_ub,
        __ubuf__ int32_t* out_idxs_ub,
        __ubuf__ uint16_t* keys_ub,
        __ubuf__ int32_t* idxs_ub,
        __ubuf__ uint16_t* win_pos_ub,
        uint32_t valid_out) {
    vector_bool all16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16 = asc_duplicate_scalar(static_cast<uint16_t>(0u), all16);
    vector_uint32_t zero32 = asc_duplicate_scalar(0u, all32);
    vector_int32_t neg1_32 = asc_duplicate_scalar(int32_t(-1), all32);
    vector_uint16_t vo16 = asc_duplicate_scalar(static_cast<uint16_t>(valid_out), all16);
    vector_uint32_t vo32 = asc_duplicate_scalar(valid_out, all32);

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        vector_uint16_t pos128 = asc_loadalign(win_pos_ub + c * 128u);
        if constexpr (WriteKeys) {
            vector_int16_t lane16_i = asc_arange(static_cast<int16_t>(c * 128u));
            vector_uint16_t lane16 = reinterpret_cast<vector_uint16_t&>(lane16_i);
            vector_bool v16 = asc_lt(lane16, vo16, all16);
            vector_uint16_t safe16 = asc_select(pos128, zero16, v16);
            vector_uint16_t gk_raw;
            asc_gather(gk_raw, keys_ub, safe16, all16);
            vector_uint16_t gk = asc_select(gk_raw, zero16, v16);
            asc_storealign(out_keys_ub + c * 128u, gk, all16);
        }

        vector_uint32_t pos_lo = asc_unpack_lower(pos128);
        vector_int32_t l_lo_i = asc_arange(static_cast<int32_t>(c * 128u));
        vector_uint32_t l_lo = reinterpret_cast<vector_uint32_t&>(l_lo_i);
        vector_bool v_lo = asc_lt(l_lo, vo32, all32);
        vector_uint32_t safe_lo = asc_select(pos_lo, zero32, v_lo);
        vector_int32_t gi_lo_raw;
        asc_gather(gi_lo_raw, idxs_ub, safe_lo, all32);
        vector_int32_t gi_lo = asc_select(gi_lo_raw, neg1_32, v_lo);
        asc_storealign(out_idxs_ub + c * 128u, gi_lo, all32);

        vector_uint32_t pos_hi = asc_unpack_upper(pos128);
        vector_int32_t l_hi_i = asc_arange(static_cast<int32_t>(c * 128u + 64u));
        vector_uint32_t l_hi = reinterpret_cast<vector_uint32_t&>(l_hi_i);
        vector_bool v_hi = asc_lt(l_hi, vo32, all32);
        vector_uint32_t safe_hi = asc_select(pos_hi, zero32, v_hi);
        vector_int32_t gi_hi_raw;
        asc_gather(gi_hi_raw, idxs_ub, safe_hi, all32);
        vector_int32_t gi_hi = asc_select(gi_hi_raw, neg1_32, v_hi);
        asc_storealign(out_idxs_ub + c * 128u + 64u, gi_hi, all32);
    }
    asc_mem_bar(VST_VLD);
}

__aicore__ inline uint32_t bsearch_hist256(__ubuf__ const uint16_t* hist_ub, uint32_t target) {
    uint32_t lo = 0u;
    uint32_t hi = 255u;
    #pragma unroll
    for (uint32_t step = 0u; step < 8u; ++step) {
        const uint32_t mid = (lo + hi) >> 1;
        if (static_cast<uint32_t>(hist_ub[mid]) >= target) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

// Exact 2-pass chistv2 Top-K over N_pad (multiple of 256, max(256, topk) <= N_pad <= 8192)
// with exact smaller-logical-index tie-breaking (for arbitrary unordered candidate blocks).
template <bool WriteKeys>
__aicore__ inline void radix_topk_exact(
        __ubuf__ uint16_t* out_keys_ub,
        __ubuf__ int32_t* out_idxs_ub,
        __ubuf__ uint16_t* keys_ub,
        __ubuf__ int32_t* idxs_ub,
        uint32_t n_pad,
        uint32_t topk,
        __ubuf__ uint16_t* hist_ub,
        __ubuf__ uint16_t* gt_pos_ub,
        __ubuf__ uint16_t* eq_pos_ub,
        __ubuf__ int32_t* eq_val_ub,
        __ubuf__ uint16_t* win_eq_pos_ub) {
    vf_hist_hi_u16(hist_ub, keys_ub, n_pad);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID4);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID4);

    const uint32_t bottom_k = n_pad - topk + 1u;
    const uint32_t hi_t = bsearch_hist256(hist_ub, bottom_k);
    const uint32_t total_le_hi = static_cast<uint32_t>(hist_ub[hi_t]);
    const uint32_t total_lt_hi = (hi_t == 0u) ? 0u : static_cast<uint32_t>(hist_ub[hi_t - 1u]);
    const uint32_t next_k = bottom_k - total_lt_hi;
    const uint32_t count_gt_hi = n_pad - total_le_hi;

    vf_hist_lo_u16(hist_ub, keys_ub, n_pad, static_cast<uint8_t>(hi_t));
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID4);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID4);

    const uint32_t lo_t = bsearch_hist256(hist_ub, next_k);
    const uint16_t kth = static_cast<uint16_t>((hi_t << 8) | lo_t);
    const uint32_t eq_hi_total = static_cast<uint32_t>(hist_ub[255]);
    const uint32_t eq_hi_le_lo = static_cast<uint32_t>(hist_ub[lo_t]);
    const uint32_t eq_hi_lt_lo = (lo_t == 0u) ? 0u : static_cast<uint32_t>(hist_ub[lo_t - 1u]);
    const uint32_t n_gt = count_gt_hi + (eq_hi_total - eq_hi_le_lo);
    const uint32_t n_eq = eq_hi_le_lo - eq_hi_lt_lo;

    if (n_gt > 0u) {
        vf_compact_pos_u16<true>(gt_pos_ub, keys_ub, n_pad, kth);
        asc_sync_pipe(PIPE_V);
    }

    if (kth == 0u) {
        vf_gather_topk_outputs<WriteKeys>(out_keys_ub, out_idxs_ub, keys_ub, idxs_ub, gt_pos_ub, n_gt);
        return;
    }

    const uint32_t rem = topk - n_gt;
    vf_compact_pos_u16<false>(eq_pos_ub, keys_ub, n_pad, kth);
    __ubuf__ uint16_t* tie_src = eq_pos_ub;

    if (n_eq > rem) {
        const uint32_t n_eq_pad128 = (n_eq + 127u) & ~127u;
        const uint32_t n_eq_vecs64 = n_eq_pad128 >> 6;
        asc_sync_pipe(PIPE_V);
        vf_gather_eq_vals(eq_val_ub, idxs_ub, eq_pos_ub, n_eq, n_eq_pad128);
        asc_sync_pipe(PIPE_V);

        uint32_t prefix = 0u;
        uint32_t prefix_mask = 0u;
        uint32_t need = rem;
        for (int bp = 3; bp >= 0; --bp) {
            const int16_t shift = static_cast<int16_t>(bp * 8);
            vf_hist_u32_byte(hist_ub, eq_val_ub, n_eq_vecs64, prefix, prefix_mask, shift);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID4);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID4);
            const uint32_t b_t = bsearch_hist256(hist_ub, need);
            const uint32_t prev = (b_t == 0u) ? 0u : static_cast<uint32_t>(hist_ub[b_t - 1u]);
            need -= prev;
            prefix |= (b_t << static_cast<uint32_t>(shift));
            prefix_mask |= (0xFFu << static_cast<uint32_t>(shift));
        }
        vf_compact_eq_pos_tiebreak(
            win_eq_pos_ub, eq_pos_ub, eq_val_ub, n_eq_pad128, static_cast<int32_t>(prefix));
        tie_src = win_eq_pos_ub;
    }

    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID4);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID4);
    for (uint32_t i = 0u; i < rem; ++i) {
        gt_pos_ub[n_gt + i] = tie_src[i];
    }
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID4);
    vf_gather_topk_outputs<WriteKeys>(out_keys_ub, out_idxs_ub, keys_ub, idxs_ub, gt_pos_ub, topk);
}

// Coalesced + paired strided (`burst_count=2`) `NORMAL_LAST_VICTIM` MTE2 gather of `NBlocks` (8 or 16)
// K FP4 + raw ND E8M0 scale blocks on 64 AIVs (halves random-block DMA issue count; AIC uses 1x nd2nz + dn2nz!).
template <uint32_t NBlocks>
__aicore__ inline void aiv_issue_coalesced_k_dma(
        __ubuf__ uint8_t* k_gath_ub,
        __ubuf__ uint8_t* sc_gath_ub,
        __gm__ uint8_t* k_gm,
        __gm__ uint8_t* descale_k_gm,
        const uint64_t (&row0_arr)[NBlocks],
        uint32_t valid_mask) {
    constexpr auto ld_lv = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr uint32_t full_mask = (1u << NBlocks) - 1u;
    if (valid_mask != full_mask) {
        vf_zero_256b<(NBlocks * kBlockFp4Bytes) / 256u>(k_gath_ub);
        vf_zero_256b<(NBlocks * kBlockScaleBytes) / 256u>(sc_gath_ub);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
    }
    uint32_t m = 0u;
    while (m < NBlocks) {
        if ((valid_mask & (1u << m)) == 0u) {
            ++m;
            continue;
        }
        const uint64_t r0 = row0_arr[m];
        uint32_t run = 1u;
        while (m + run < NBlocks &&
               ((valid_mask & (1u << (m + run))) != 0u) &&
               row0_arr[m + run] == r0 + static_cast<uint64_t>(run) * kCandBlockSize) {
            ++run;
        }
        if (run >= 2u) {
            const uint32_t k_bytes = run * kBlockFp4Bytes;
            const uint32_t sc_bytes = run * kBlockScaleBytes;
            asc_copy_gm2ub_align(
                k_gath_ub + m * kBlockFp4Bytes, k_gm + r0 * kPackedDimBytes,
                1u, k_bytes, 0u, 0u, false, ld_lv, k_bytes, k_bytes);
            asc_copy_gm2ub_align(
                sc_gath_ub + m * kBlockScaleBytes, descale_k_gm + r0 * kScaleBytesPerTok,
                1u, sc_bytes, 0u, 0u, false, ld_lv, sc_bytes, sc_bytes);
            m += run;
        } else if (m + 1u < NBlocks &&
                   ((valid_mask & (1u << (m + 1u))) != 0u) &&
                   row0_arr[m + 1u] > r0) {
            const uint64_t delta_rows = row0_arr[m + 1u] - r0;
            asc_copy_gm2ub_align(
                k_gath_ub + m * kBlockFp4Bytes, k_gm + r0 * kPackedDimBytes,
                2u, kBlockFp4Bytes, 0u, 0u, false, ld_lv,
                delta_rows * kPackedDimBytes, kBlockFp4Bytes);
            asc_copy_gm2ub_align(
                sc_gath_ub + m * kBlockScaleBytes, descale_k_gm + r0 * kScaleBytesPerTok,
                2u, kBlockScaleBytes, 0u, 0u, false, ld_lv,
                delta_rows * kScaleBytesPerTok, kBlockScaleBytes);
            m += 2u;
        } else {
            asc_copy_gm2ub_align(
                k_gath_ub + m * kBlockFp4Bytes, k_gm + r0 * kPackedDimBytes,
                1u, kBlockFp4Bytes, 0u, 0u, false, ld_lv, kBlockFp4Bytes, kBlockFp4Bytes);
            asc_copy_gm2ub_align(
                sc_gath_ub + m * kBlockScaleBytes, descale_k_gm + r0 * kScaleBytesPerTok,
                1u, kBlockScaleBytes, 0u, 0u, false, ld_lv, kBlockScaleBytes, kBlockScaleBytes);
            ++m;
        }
    }
}

// Path 2 (Request-Union) cooperative 8-block (64-key: 4,096 B FP4 + 256 B raw scale) gather.
__aicore__ inline void aiv_issue_gather_union_64(
        __ubuf__ uint8_t* k_gath_ub,
        __ubuf__ uint8_t* sc_gath_ub,
        __ubuf__ const int32_t* bt_ub,
        __ubuf__ const uint16_t* union_blk_ub,
        __ubuf__ const uint16_t* union_mask_ub,
        __gm__ uint8_t* k_gm,
        __gm__ uint8_t* descale_k_gm,
        uint32_t u_base,
        uint32_t shard_blks,
        uint32_t pg128_beg,
        uint32_t bt_slice_pages,
        uint32_t max_idx_pages) {
    uint64_t row0_arr[kHalfTileBlocks];
    uint32_t valid_mask = 0u;
    for (uint32_t m = 0u; m < kHalfTileBlocks; ++m) {
        const uint32_t u = u_base + m;
        bool valid = false;
        uint64_t key_row0 = 0ull;
        if (u < shard_blks && union_mask_ub[u] != 0u) {
            const uint32_t cb = static_cast<uint32_t>(union_blk_ub[u]);
            const uint32_t page64 = cb >> 3;
            const uint32_t blk_in_page = cb & 7u;
            const uint32_t page128 = page64 >> 1;
            const uint32_t half64 = page64 & 1u;
            if (page128 >= pg128_beg && (page128 - pg128_beg) < bt_slice_pages) {
                const int32_t phys128 = bt_ub[page128 - pg128_beg];
                if (phys128 >= 0) {
                    const uint32_t phys_page64 = static_cast<uint32_t>(phys128) * 2u + half64;
                    if (phys_page64 < max_idx_pages) {
                        key_row0 = static_cast<uint64_t>(phys_page64) * 64ull
                            + static_cast<uint64_t>(blk_in_page) * 8ull;
                        valid = true;
                    }
                }
            }
        }
        row0_arr[m] = key_row0;
        if (valid) {
            valid_mask |= (1u << m);
        }
    }
    aiv_issue_coalesced_k_dma<kHalfTileBlocks>(
        k_gath_ub, sc_gath_ub, k_gm, descale_k_gm, row0_arr, valid_mask);
}

// Path 3 (General Sparse) full 16-block (128-key: 8,192 B FP4 + 512 B raw scale) gather,
// populating `blk_valid_cnt_ub[0..15]` and `blk_base_idx_ub[0..15]` in this 4-slot ring entry.
__aicore__ inline void aiv_issue_gather_general_128(
        __ubuf__ uint8_t* k_gath_ub,
        __ubuf__ uint8_t* sc_gath_ub,
        __ubuf__ int32_t* blk_valid_cnt_ub,
        __ubuf__ int32_t* blk_base_idx_ub,
        __ubuf__ const int32_t* bt_ub,
        __ubuf__ const int32_t* cand_ub,
        __gm__ uint8_t* k_gm,
        __gm__ uint8_t* descale_k_gm,
        uint32_t cpos_base,
        uint32_t blk_end,
        uint32_t cand_dma_beg,
        int64_t eff_t,
        uint32_t max_pages,
        uint32_t max_idx_pages) {
    uint64_t row0_arr[kTileCandBlocks];
    uint32_t valid_mask = 0u;
    for (uint32_t m = 0u; m < kTileCandBlocks; ++m) {
        const uint32_t cpos = cpos_base + m;
        int32_t cand_blk = -1;
        if (cpos < blk_end) {
            cand_blk = cand_ub[cpos - cand_dma_beg];
        }
        bool valid = false;
        uint32_t phys_page64 = 0u;
        uint32_t blk_in_page = 0u;
        int32_t vcnt = 0;
        if (cand_blk >= 0) {
            const int64_t base_tok =
                static_cast<int64_t>(cand_blk) * static_cast<int64_t>(kCandBlockSize);
            if (base_tok < eff_t) {
                const uint32_t ucb = static_cast<uint32_t>(cand_blk);
                const uint32_t page64 = ucb >> 3;
                blk_in_page = ucb & 7u;
                const uint32_t page128 = page64 >> 1;
                const uint32_t half64 = page64 & 1u;
                if (page128 < max_pages) {
                    const int32_t phys128 = bt_ub[page128];
                    if (phys128 >= 0) {
                        phys_page64 = static_cast<uint32_t>(phys128) * 2u + half64;
                        if (phys_page64 < max_idx_pages) {
                            const int64_t rem_tok = eff_t - base_tok;
                            vcnt = (rem_tok >= static_cast<int64_t>(kCandBlockSize))
                                ? static_cast<int32_t>(kCandBlockSize)
                                : static_cast<int32_t>(rem_tok);
                            valid = (vcnt > 0);
                        }
                    }
                }
            }
        }
        blk_valid_cnt_ub[m] = vcnt;
        blk_base_idx_ub[m] = valid ? (cand_blk * static_cast<int32_t>(kCandBlockSize)) : -1;
        row0_arr[m] = valid
            ? (static_cast<uint64_t>(phys_page64) * 64ull + static_cast<uint64_t>(blk_in_page) * 8ull)
            : 0ull;
        if (valid) {
            valid_mask |= (1u << m);
        }
    }
    aiv_issue_coalesced_k_dma<kTileCandBlocks>(
        k_gath_ub, sc_gath_ub, k_gm, descale_k_gm, row0_arr, valid_mask);
}

// Shared Stage 2 Final Merge for Path 1 (allow_iota_shortcut=true) and Path 2 (allow_iota_shortcut=false).
// All shards emit 16-aligned counts -> 100% back-to-back PIPE_MTE2 DMA (ZERO scalar staging/copy!).
// UB usage: 135,936 B = 132.75 KiB / 192 KiB (all 256B-aligned).
__aicore__ inline void aiv_req_stage2_final_merge(
        unsigned pid,
        __ubuf__ uint8_t* ub,
        __gm__ uint8_t* ws_s1_handoff,
        __gm__ int32_t* cu_seqlens_q,
        __gm__ int32_t* seqused_q,
        __gm__ const void* positions_or_seqk,
        __gm__ int32_t* out_indices,
        uint32_t T,
        uint32_t bs,
        uint32_t topk,
        uint32_t mode_flag,
        bool allow_iota_shortcut) {
    if (pid >= T) {
        return;
    }
    auto* s2_cnt_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 0u);         // 1,024 B (32 x 32 B)
    auto* s2_sc_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 1024u);       // 33,280 B (16640 u16)
    auto* s2_idx_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 34304u);      // 66,048 B (16512 i32)
    auto* s2_pos_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 100352u);    // 33,280 B (16640 u16)
    auto* s2_out_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 133632u);     // 2,048 B (512 i32)
    auto* s2_vsum_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 135680u);   // 256 B (64 u32)

    uint32_t tok_b = 0u, tok_r = 0u;
    for (uint32_t b = 0u; b < bs; ++b) {
        const uint32_t qb = static_cast<uint32_t>(cu_seqlens_q[b]);
        const uint32_t qe = static_cast<uint32_t>(cu_seqlens_q[b + 1u]);
        if (pid >= qb && pid < qe) {
            tok_b = b;
            tok_r = pid - qb;
            break;
        }
    }
    const int64_t eff_i64 = compute_req_tok_eff(
        pid, tok_b, static_cast<int32_t>(tok_r), seqused_q[tok_b], mode_flag, positions_or_seqk);
    const uint32_t eff_t = (eff_i64 > 0) ? static_cast<uint32_t>(eff_i64) : 0u;

    if (allow_iota_shortcut && eff_t <= topk) {
        vf_fill_iota_or_neg1(s2_out_ub, eff_t, topk);
    } else if (eff_t == 0u) {
        vf_fill_neg1_512(s2_out_ub);
    } else {
        uint32_t s_beg = 0u, s_cnt = 1u;
        resolve_req_shards(tok_b, bs, s_beg, s_cnt);
        const uint32_t r_sub = (tok_r < kFastMaxLocalToks) ? 0u : 1u;
        const uint32_t r_lt = (tok_r < kFastMaxLocalToks) ? tok_r : (tok_r - kFastMaxLocalToks);

        for (uint32_t s = 0u; s < s_cnt; ++s) {
            auto* sh_ws = ws_s1_handoff
                + (static_cast<uint64_t>(s_beg + s) * 2ull + r_sub) * kReqSubSliceBytes;
            auto* sh_cn = reinterpret_cast<__gm__ uint32_t*>(sh_ws + kReqSubOffCounts);
            asc_copy_gm2ub_align(
                reinterpret_cast<__ubuf__ uint8_t*>(s2_cnt_ub + s * 8u),
                reinterpret_cast<__gm__ uint8_t*>(sh_cn + r_lt * 8u),
                32u);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

        uint32_t total_cands = 0u;
        for (uint32_t s = 0u; s < s_cnt; ++s) {
            const uint32_t c = s2_cnt_ub[s * 8u];
            if (c == 0u) continue;
            auto* sh_ws = ws_s1_handoff
                + (static_cast<uint64_t>(s_beg + s) * 2ull + r_sub) * kReqSubSliceBytes;
            auto* sh_sc = reinterpret_cast<__gm__ uint16_t*>(sh_ws + kReqSubOffScores);
            auto* sh_ix = reinterpret_cast<__gm__ int32_t*>(sh_ws + kReqSubOffIndices);
            // Every shard emits a multiple of 16 -> total_cands*2 is 32B-aligned, total_cands*4 is 64B-aligned!
            asc_copy_gm2ub_align(
                reinterpret_cast<__ubuf__ uint8_t*>(s2_sc_ub + total_cands),
                reinterpret_cast<__gm__ uint8_t*>(sh_sc + r_lt * kMaxTopk),
                c * 2u);
            asc_copy_gm2ub_align(
                reinterpret_cast<__ubuf__ uint8_t*>(s2_idx_ub + total_cands),
                reinterpret_cast<__gm__ uint8_t*>(sh_ix + r_lt * kMaxTopk),
                c * 4u);
            total_cands += c;
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

        if (total_cands == 0u) {
            vf_fill_neg1_512(s2_out_ub);
        } else if (total_cands <= topk) {
            // Compact valid (score > 0) entries into a 100% dense valid prefix followed by -1 tail.
            vf_compact_valid_pos_and_cnt(s2_pos_ub, s2_vsum_ub, s2_sc_ub, total_cands);
            asc_sync_pipe(PIPE_V);
            vf_gather_i32_by_u16_pad_neg1(s2_out_ub, s2_idx_ub, s2_pos_ub, s2_vsum_ub, kMaxTopk);
            asc_sync_pipe(PIPE_V);
            vf_bitonic_sort_u32_512(s2_out_ub);
        } else {
            // Fast 2-pass radix Top-K + 1x register-resident 512-elem bitonic sort (valid asc first, -1 last).
            vf_radix_topk_u16<true>(s2_pos_ub, s2_vsum_ub, s2_sc_ub, total_cands, topk);
            asc_sync_pipe(PIPE_V);
            vf_gather_i32_by_u16_pad_neg1(s2_out_ub, s2_idx_ub, s2_pos_ub, s2_vsum_ub, kMaxTopk);
            asc_sync_pipe(PIPE_V);
            vf_bitonic_sort_u32_512(s2_out_ub);
        }
    }
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(
        reinterpret_cast<__gm__ uint8_t*>(out_indices + static_cast<uint64_t>(pid) * topk),
        reinterpret_cast<__ubuf__ uint8_t*>(s2_out_ub),
        topk * static_cast<uint32_t>(sizeof(int32_t)));
}

#endif  // __DAV_C310_VEC__

__aicore__ inline void dsv41_qsli_body(
        unsigned blk,
        unsigned sub,
        __gm__ uint8_t* q,
        __gm__ uint8_t* descale_q,
        __gm__ float* w,
        __gm__ uint8_t* k,
        __gm__ uint8_t* descale_k,
        __gm__ int32_t* block_tables,
        __gm__ int32_t* candidate_block_indices,
        __gm__ int32_t* candidate_block_lengths,
        __gm__ int32_t* cu_seqlens_q,
        __gm__ int32_t* seqused_q,
        __gm__ const void* positions_or_seqk,
        __gm__ int32_t* out_indices,
        __gm__ uint8_t* ws,
        uint32_t T,
        uint32_t bs,
        uint32_t max_pages,
        uint32_t topk,
        uint32_t cand_block_size,
        uint32_t max_cand_blocks,
        uint32_t mode_flag,
        uint32_t max_idx_pages) {
    if (T == 0u || T > kMaxT || bs == 0u || bs > kMaxBs ||
        max_pages == 0u || max_pages > kMaxPagesUb ||
        topk == 0u || topk > kMaxTopk || (topk & 7u) != 0u || cand_block_size != kCandBlockSize ||
        max_cand_blocks == 0u || max_cand_blocks > kMaxCandBlocks || max_idx_pages == 0u) {
        return;
    }

    const uint32_t S = choose_shards_per_tok(T);
    const uint32_t total_work = T * S;
    const bool maybe_contig = check_maybe_contig(
        T, bs, max_pages, max_cand_blocks, mode_flag,
        cu_seqlens_q, seqused_q, positions_or_seqk, candidate_block_lengths);
    const bool maybe_union = check_maybe_union(
        maybe_contig, T, bs, max_cand_blocks, mode_flag,
        cu_seqlens_q, seqused_q, positions_or_seqk, candidate_block_lengths);

    const bool gen_dbuf = (2u * total_work <= kGen2MaxHalfShards);
    auto* ws_mode_flags = reinterpret_cast<__gm__ uint32_t*>(ws + kOffModeFlags);
    auto* ws_fast_s1 = ws + kFastOffS1Handoff;
    auto* ws_union_bm = ws + kUnionOffBm;
    auto* ws_union_blks = reinterpret_cast<__gm__ uint16_t*>(ws + kUnionOffBlks);
    auto* ws_union_masks = reinterpret_cast<__gm__ uint16_t*>(ws + kUnionOffMasks);
    auto* ws_union_k_fp4 = ws + kUnionOffKFp4;
    auto* ws_union_k_sc = ws + kUnionOffKSc;
    auto* ws_union_s1 = ws + kUnionOffS1Handoff;
    auto* ws_gen_k_fp4 = ws + (gen_dbuf ? kGen2OffKFp4 : kGen1OffKFp4);
    auto* ws_gen_k_sc = ws + (gen_dbuf ? kGen2OffKSc : kGen1OffKSc);
    auto* ws_gen_shard_keys = reinterpret_cast<__gm__ uint16_t*>(
        ws + (gen_dbuf ? kGen2OffShardKeys : kGen1OffShardKeys));
    auto* ws_gen_shard_idxs = reinterpret_cast<__gm__ int32_t*>(
        ws + (gen_dbuf ? kGen2OffShardIndices : kGen1OffShardIndices));

#if !defined(__DAV_C310_CUBE__) && !defined(__DAV_C310_VEC__)
    (void)blk; (void)sub; (void)q; (void)descale_q; (void)w; (void)k; (void)descale_k;
    (void)block_tables; (void)candidate_block_indices; (void)out_indices;
    (void)S; (void)total_work; (void)maybe_contig; (void)maybe_union; (void)gen_dbuf;
    (void)ws_mode_flags; (void)ws_fast_s1;
    (void)ws_union_bm; (void)ws_union_blks; (void)ws_union_masks;
    (void)ws_union_k_fp4; (void)ws_union_k_sc; (void)ws_union_s1;
    (void)ws_gen_k_fp4; (void)ws_gen_k_sc; (void)ws_gen_shard_keys; (void)ws_gen_shard_idxs;
#endif

    // ==================================================================================================
    // STAGE 0: Zero-Cost Skip when !maybe_contig && !maybe_union; Otherwise Contig Check OR Union Build
    //          (overlapped with AIC Q + descale_q L1 preload via nd2nz + dn2nz!)
    // ==================================================================================================
#ifdef __DAV_C310_CUBE__
    uint32_t req_my_b = 0u, req_shard_beg = 0u, req_my_shards = 1u, req_local_s = 0u;
    uint32_t req_q_beg = 0u, req_q_len = 0u, req_n0 = 0u, req_n1 = 0u;
    uint32_t fast_pg_beg = 0u, fast_pg_end = 0u, fast_my_tiles = 0u;

    // Shared Path 1 & Path 2 AIC L1 layout (33.0 KiB / 512 KiB; all 512B-aligned).
    auto* req_q_l1_0 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(0u));       // 6,144 B
    auto* req_q_l1_1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(6144u));    // 6,144 B
    auto* req_qs_l1_0 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(12288u));  // 512 B (384 B)
    auto* req_qs_l1_1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(12800u));  // 512 B (384 B)
    auto* req_k_l1_0 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(16384u));   // 8,192 B
    auto* req_k_l1_1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(24576u));   // 8,192 B
    auto* req_ks_l1_0 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(32768u));  // 512 B
    auto* req_ks_l1_1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(33280u));  // 512 B

    if (maybe_contig || maybe_union) {
        resolve_shard_assignment(blk, bs, req_my_b, req_shard_beg, req_my_shards, req_local_s);
        (void)req_shard_beg;
        req_q_beg = static_cast<uint32_t>(cu_seqlens_q[req_my_b]);
        const uint32_t req_q_end = static_cast<uint32_t>(cu_seqlens_q[req_my_b + 1u]);
        req_q_len = (req_q_end > req_q_beg) ? (req_q_end - req_q_beg) : 0u;
        req_n0 = (req_q_len < kFastMaxLocalToks) ? req_q_len : kFastMaxLocalToks;
        req_n1 = (req_q_len > kFastMaxLocalToks) ? (req_q_len - kFastMaxLocalToks) : 0u;

        if (maybe_contig) {
            const int32_t uq_b = seqused_q[req_my_b];
            uint32_t max_eff_b = 0u;
            for (uint32_t r = 0u; r < req_q_len; ++r) {
                const int64_t e = compute_req_tok_eff(
                    req_q_beg + r, req_my_b, static_cast<int32_t>(r), uq_b, mode_flag, positions_or_seqk);
                if (e > static_cast<int64_t>(max_eff_b)) {
                    max_eff_b = static_cast<uint32_t>(e);
                }
            }
            const uint32_t total_pages64_b = (max_eff_b <= topk)
                ? 0u : ((max_eff_b + kFastIdxPageKeys - 1u) / kFastIdxPageKeys);
            const uint32_t total_tiles128_b = (total_pages64_b + 1u) >> 1;
            const uint32_t base_ti = total_tiles128_b / req_my_shards;
            const uint32_t rem_ti = total_tiles128_b % req_my_shards;
            const uint32_t ti_beg = req_local_s * base_ti + ((req_local_s < rem_ti) ? req_local_s : rem_ti);
            fast_my_tiles = base_ti + ((req_local_s < rem_ti) ? 1u : 0u);
            fast_pg_beg = ti_beg * 2u;
            const uint32_t pg_end_raw = (ti_beg + fast_my_tiles) * 2u;
            fast_pg_end = (pg_end_raw < total_pages64_b) ? pg_end_raw : total_pages64_b;

            if (fast_my_tiles > 0u && req_q_len > 0u) {
                aic_preload_req_q_to_l1(
                    req_q_l1_0, req_q_l1_1, req_qs_l1_0, req_qs_l1_1,
                    q, descale_q, req_q_beg, req_n0, req_n1);
                const uint32_t bt_beg = fast_pg_beg >> 1;
                const uint32_t bt_end_raw = (fast_pg_end + 1u) >> 1;
                const uint32_t bt_end = (bt_end_raw < max_pages) ? bt_end_raw : max_pages;
                if (bt_end > bt_beg) {
                    dcci_gm_range(
                        block_tables + static_cast<uint64_t>(req_my_b) * max_pages + bt_beg,
                        static_cast<uint64_t>(bt_end - bt_beg) * 4ull);
                    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
                }
            }
        } else {
            // maybe_union: overlap Q + descale_q L1 preload with AIV Stage 0a + 0b union build!
            if (req_q_len > 0u) {
                aic_preload_req_q_to_l1(
                    req_q_l1_0, req_q_l1_1, req_qs_l1_0, req_qs_l1_1,
                    q, descale_q, req_q_beg, req_n0, req_n1);
            }
        }
    }
#endif

#ifdef __DAV_C310_VEC__
    constexpr auto st_lv_s0 = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;
    const unsigned pid = blk * 2u + sub;
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0u));

    if (maybe_contig) {
        if (pid < T) {
            // Stage 0 Contig UB map (9,216 B = 9.0 KiB / 192 KiB; all 256B-aligned).
            auto* s0_ok_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 0u);       // 256 B
            auto* s0_flag_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 256u);  // 256 B
            auto* s0_cand_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 512u);   // 8,192 B
            auto* s0_bt_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 8704u);    // 512 B (<=128 pages)

            uint32_t s0_b_id = 0u;
            int64_t s0_eff = 0;
            uint32_t s0_clen = 0u;
            compute_token_bounds(
                pid, bs, max_cand_blocks, mode_flag,
                cu_seqlens_q, seqused_q, positions_or_seqk, candidate_block_lengths,
                s0_b_id, s0_eff, s0_clen);
            uint32_t tok_ok = 1u;
            if (s0_eff > 0 && s0_clen > 0u) {
                const uint32_t s0_pages128 = static_cast<uint32_t>((s0_eff + 127) / 128);
                const uint32_t cand_b = ((s0_clen * 4u) + 31u) & ~31u;
                const uint32_t bt_b = ((s0_pages128 * 4u) + 31u) & ~31u;
                asc_copy_gm2ub_align(
                    reinterpret_cast<__ubuf__ uint8_t*>(s0_cand_ub),
                    reinterpret_cast<__gm__ uint8_t*>(
                        candidate_block_indices + static_cast<uint64_t>(pid) * max_cand_blocks),
                    cand_b);
                asc_copy_gm2ub_align(
                    reinterpret_cast<__ubuf__ uint8_t*>(s0_bt_ub),
                    reinterpret_cast<__gm__ uint8_t*>(
                        block_tables + static_cast<uint64_t>(s0_b_id) * max_pages),
                    bt_b);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vf_check_iota_i32(s0_ok_ub, s0_cand_ub, s0_clen);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

                const uint32_t pages64 = static_cast<uint32_t>((s0_eff + 63) / 64);
                for (uint32_t p128 = 0u; p128 < s0_pages128; ++p128) {
                    const int32_t phys128 = s0_bt_ub[p128];
                    if (phys128 < 0) {
                        tok_ok = 0u;
                        break;
                    }
                    const uint32_t hi_half = (p128 * 2u + 1u < pages64) ? 1u : 0u;
                    if (static_cast<uint64_t>(phys128) * 2ull + hi_half
                            >= static_cast<uint64_t>(max_idx_pages)) {
                        tok_ok = 0u;
                        break;
                    }
                }
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
                if (s0_ok_ub[0] == 0) {
                    tok_ok = 0u;
                }
            }
            s0_flag_ub[0] = tok_ok;
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID1);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID1);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(ws_mode_flags + static_cast<uint64_t>(pid) * 16ull),
                reinterpret_cast<__ubuf__ uint8_t*>(s0_flag_ub),
                1u, 32u, st_lv_s0, 32u, 32u);
        }
    } else if (maybe_union) {
        // Stage 0a (<=48 AIVs in parallel, 1 AIV per token): vectorized asc_scatter +
        // 4-stage asc_deintlv 1-bit/block bitmap packing + exact duplicate detection.
        if (pid < T) {
            auto* s0_cand_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 0u);        // 8,192 B
            auto* s0_bm_ub = ub + 8192u;                                            // 2,304 B (9 x 256 B)
            auto* s0_cnt_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 10496u);    // 512 B (valid, distinct)
            auto* s0_flag_u16 = reinterpret_cast<__ubuf__ uint16_t*>(ub + 11008u);  // 36,864 B (18,432 u16)
            // Stage 0a UB peak = 47,872 B = 46.75 KiB / 192 KiB.

            uint32_t s0_b_id = 0u;
            int64_t s0_eff = 0;
            uint32_t s0_clen = 0u;
            compute_token_bounds(
                pid, bs, max_cand_blocks, mode_flag,
                cu_seqlens_q, seqused_q, positions_or_seqk, candidate_block_lengths,
                s0_b_id, s0_eff, s0_clen);
            (void)s0_b_id;
            if (s0_eff > 0 && s0_clen > 0u) {
                const uint32_t max_valid_cb = static_cast<uint32_t>(
                    (s0_eff + static_cast<int64_t>(kCandBlockSize) - 1)
                    / static_cast<int64_t>(kCandBlockSize));
                const uint32_t n_chunks = (max_valid_cb + 2047u) >> 11;  // 1..9
                const uint32_t cand_b = ((s0_clen * 4u) + 31u) & ~31u;
                asc_copy_gm2ub_align(
                    reinterpret_cast<__ubuf__ uint8_t*>(s0_cand_ub),
                    reinterpret_cast<__gm__ uint8_t*>(
                        candidate_block_indices + static_cast<uint64_t>(pid) * max_cand_blocks),
                    cand_b);
                // Overlap zeroing s0_flag_u16[0..n_chunks*2048) with candidate DMA on PIPE_MTE2.
                vf_zero_u16_vecs(s0_flag_u16, n_chunks * 16u);
                asc_sync_pipe(PIPE_V);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

                vf_stage0a_scatter_and_pack_bm(
                    reinterpret_cast<__ubuf__ uint16_t*>(s0_bm_ub),
                    s0_cnt_ub, s0_flag_u16, s0_cand_ub,
                    s0_clen, max_valid_cb, n_chunks);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

                const uint32_t dup_flag = (s0_cnt_ub[0] != s0_cnt_ub[64]) ? 1u : 0u;
                reinterpret_cast<__ubuf__ uint32_t*>(s0_bm_ub + kUnionBmBytes)[0] = dup_flag;
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm_align(
                    ws_union_bm + static_cast<uint64_t>(pid) * kUnionBmStrideBytes,
                    s0_bm_ub,
                    1u, kUnionBmBytes + 32u, st_lv_s0, kUnionBmBytes + 32u, kUnionBmBytes + 32u);
            }
        }

        // Inter-AIV Barrier (Flag 9) between Stage 0a (token bitmaps) and Stage 0b (32-shard unions).
        asc_sync_pipe(PIPE_ALL);
        asc_sync_inter_arrive(PIPE_MTE3, kSyncInterAivBarrier);
        asc_sync_inter_wait(PIPE_MTE2, kSyncInterAivBarrier);

        // Stage 0b (ALL 32 AIC shards in parallel via sub == 0!): each shard processes ONLY its
        // disjoint 256-block bitmap slice (4x-32x faster than serial 8-AIV Stage 0b!).
        if (sub == 0u) {
            // Stage 0b UB map (15,872 B = 15.5 KiB / 192 KiB; all 256B-aligned).
            auto* bit_lut_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 0u);          // 256 B
            auto* nib_lut_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 256u);        // 256 B
            auto* cnt_out_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 512u);        // 256 B
            auto* pop_out_u32 = reinterpret_cast<__ubuf__ uint32_t*>(ub + 768u);       // 256 B
            auto* dup_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 1024u);           // 256 B (6 x 32 B)
            auto* or_bm_u16 = reinterpret_cast<__ubuf__ uint16_t*>(ub + 1280u);        // 768 B (3 x 256 B)
            auto* bm_base_ub = ub + 2048u;                                             // 4,608 B (6 x 768 B)
            auto* bt_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 6656u);             // 2,048 B (<=272 pages)
            auto* union_blk_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 8704u);     // 3,584 B (1536+256 u16)
            auto* union_mask_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 12288u);   // 3,584 B (1536+256 u16)
            // End = 15,872 B == kUnionStage0bUbPeakBytes <= 192 KiB.

            uint32_t s0b_b = 0u, s0b_sbeg = 0u, s0b_shards = 1u, s0b_ls = 0u;
            resolve_shard_assignment(blk, bs, s0b_b, s0b_sbeg, s0b_shards, s0b_ls);
            (void)s0b_sbeg;

            const uint32_t qb = static_cast<uint32_t>(cu_seqlens_q[s0b_b]);
            const uint32_t qe = static_cast<uint32_t>(cu_seqlens_q[s0b_b + 1u]);
            const uint32_t q_len = (qe > qb) ? (qe - qb) : 0u;
            const int32_t uq_b = seqused_q[s0b_b];

            uint32_t max_eff_b = 0u;
            uint32_t active_tok_mask = 0u;
            for (uint32_t r = 0u; r < q_len; ++r) {
                const uint32_t t = qb + r;
                const int64_t eff = compute_req_tok_eff(
                    t, s0b_b, static_cast<int32_t>(r), uq_b, mode_flag, positions_or_seqk);
                if (eff <= 0) continue;
                const int32_t raw_clen = candidate_block_lengths[t];
                if (raw_clen <= 0) continue;
                if (static_cast<uint32_t>(eff) > max_eff_b) {
                    max_eff_b = static_cast<uint32_t>(eff);
                }
                active_tok_mask |= (1u << r);
            }

            uint32_t pub_u_cnt = 0u;
            if (active_tok_mask != 0u) {
                const uint32_t num_total_blks =
                    (max_eff_b + kCandBlockSize - 1u) / kCandBlockSize;
                uint32_t c256_beg = 0u, c256_cnt = 0u;
                resolve_union_c256_shard(num_total_blks, s0b_shards, s0b_ls, c256_beg, c256_cnt);
                if (c256_cnt > 0u) {
                    const uint32_t slice_bm_bytes = c256_cnt * 32u;
                    const uint64_t slice_bm_off = static_cast<uint64_t>(c256_beg) * 32ull;
                    for (uint32_t r = 0u; r < q_len; ++r) {
                        if ((active_tok_mask & (1u << r)) == 0u) continue;
                        const uint32_t t = qb + r;
                        const uint64_t t_bm_base =
                            static_cast<uint64_t>(t) * kUnionBmStrideBytes;
                        asc_copy_gm2ub_align(
                            bm_base_ub + r * kUnionSliceBmStrideBytes,
                            ws_union_bm + t_bm_base + slice_bm_off,
                            slice_bm_bytes);
                        asc_copy_gm2ub_align(
                            reinterpret_cast<__ubuf__ uint8_t*>(dup_ub + r * 8u),
                            ws_union_bm + t_bm_base + kUnionBmBytes,
                            32u);
                    }

                    const uint32_t pg128_beg = c256_beg * 16u;
                    const uint32_t pg128_end_raw = (c256_beg + c256_cnt) * 16u;
                    const uint32_t pg128_end =
                        (pg128_end_raw < max_pages) ? pg128_end_raw : max_pages;
                    const uint32_t bt_slice_pages =
                        (pg128_end > pg128_beg) ? (pg128_end - pg128_beg) : 0u;
                    if (bt_slice_pages > 0u) {
                        const uint32_t bt_bytes = ((bt_slice_pages * 4u) + 31u) & ~31u;
                        asc_copy_gm2ub_align(
                            reinterpret_cast<__ubuf__ uint8_t*>(bt_ub),
                            reinterpret_cast<__gm__ uint8_t*>(
                                block_tables + static_cast<uint64_t>(s0b_b) * max_pages + pg128_beg),
                            bt_bytes);
                    }

                    for (uint32_t k_i = 0u; k_i < 16u; ++k_i) {
                        bit_lut_ub[k_i] = static_cast<uint16_t>(1u << k_i);
                        nib_lut_ub[k_i] = static_cast<uint16_t>(
                            ((k_i >> 0) & 1u) + ((k_i >> 1) & 1u) +
                            ((k_i >> 2) & 1u) + ((k_i >> 3) & 1u));
                    }
                    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
                    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
                    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

                    const uint32_t n_words16 = c256_cnt * 16u;
                    vf_union_or_popcount_slice(
                        or_bm_u16, pop_out_u32,
                        reinterpret_cast<__ubuf__ uint16_t*>(bm_base_ub),
                        nib_lut_ub, active_tok_mask, n_words16);
                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
                    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);

                    bool dup_any = false;
                    for (uint32_t r = 0u; r < q_len; ++r) {
                        if ((active_tok_mask & (1u << r)) == 0u) continue;
                        if (dup_ub[r * 8u] != 0u) {
                            dup_any = true;
                            break;
                        }
                    }
                    const uint32_t u_cnt = pop_out_u32[0];
                    if (dup_any || u_cnt > kUnionMaxBlksPerShard) {
                        pub_u_cnt = kUnionFailSentinel;
                    } else {
                        pub_u_cnt = u_cnt;
                        if (u_cnt > 0u) {
                            const uint16_t cb_base = static_cast<uint16_t>(c256_beg * 256u);
                            vf_union_squeeze_or(
                                union_blk_ub, or_bm_u16, bit_lut_ub, c256_cnt * 2u, cb_base);
                            asc_sync_pipe(PIPE_V);
                            vf_union_build_masks_bt(
                                union_mask_ub, union_blk_ub,
                                reinterpret_cast<__ubuf__ uint16_t*>(bm_base_ub),
                                bit_lut_ub, bt_ub, q_len, active_tok_mask, u_cnt,
                                cb_base, bt_slice_pages, max_idx_pages);
                            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
                            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
                            const uint32_t u_bytes = ((u_cnt * 2u) + 31u) & ~31u;
                            asc_copy_ub2gm_align(
                                reinterpret_cast<__gm__ uint8_t*>(
                                    ws_union_blks + static_cast<uint64_t>(blk) * kUnionMaxBlksPerShard),
                                reinterpret_cast<__ubuf__ uint8_t*>(union_blk_ub),
                                1u, u_bytes, st_lv_s0, u_bytes, u_bytes);
                            asc_copy_ub2gm_align(
                                reinterpret_cast<__gm__ uint8_t*>(
                                    ws_union_masks + static_cast<uint64_t>(blk) * kUnionMaxBlksPerShard),
                                reinterpret_cast<__ubuf__ uint8_t*>(union_mask_ub),
                                1u, u_bytes, st_lv_s0, u_bytes, u_bytes);
                        }
                    }
                }
            }
            cnt_out_ub[0] = pub_u_cnt;
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID2);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID2);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(ws_mode_flags + static_cast<uint64_t>(blk) * 16ull),
                reinterpret_cast<__ubuf__ uint8_t*>(cnt_out_ub),
                1u, 32u, st_lv_s0, 32u, 32u);
        }
    }
#endif

    if (maybe_contig || maybe_union) {
        rendezvous();
    }

    // ==================== Uniform Lockstep Branch Decision (all 32 AICs + 64 AIVs) ====================
#ifdef __DAV_C310_CUBE__
    bool all_contig = maybe_contig;
    bool all_union = maybe_union;
    uint32_t my_shard_union_blks = 0u;
    if (maybe_contig) {
        dcci_gm_range(ws_mode_flags, static_cast<uint64_t>(T) * 64ull);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        for (uint32_t t = 0u; t < T; ++t) {
            if (ws_mode_flags[t * 16u] == 0u) {
                all_contig = false;
                break;
            }
        }
    } else if (maybe_union) {
        dcci_gm_range(ws_mode_flags, static_cast<uint64_t>(kWorkers) * 64ull);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        for (uint32_t k_w = 0u; k_w < kWorkers; ++k_w) {
            const uint32_t u_s = ws_mode_flags[k_w * 16u];
            if (u_s > kUnionMaxBlksPerShard) {
                all_union = false;
                break;
            }
            if (k_w == blk) {
                my_shard_union_blks = u_s;
            }
        }
    }
#endif
#ifdef __DAV_C310_VEC__
    bool all_contig = maybe_contig;
    bool all_union = maybe_union;
    uint32_t my_shard_union_blks = 0u;
    uint32_t req_my_b_v = 0u, req_shard_beg_v = 0u, req_my_shards_v = 1u, req_local_s_v = 0u;
    if (maybe_contig || maybe_union) {
        resolve_shard_assignment(blk, bs, req_my_b_v, req_shard_beg_v, req_my_shards_v, req_local_s_v);
        (void)req_shard_beg_v;
        // Place flags_ub at [188,416 .. 192,512) (top 4 KiB window of UB), strictly disjoint
        // from AIC FixPipe direct L0C->UB region [0 .. 49,152) after rendezvous()!
        auto* flags_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 188416u);  // <= 4,096 B
        const uint32_t n_flags = maybe_contig ? T : kWorkers;
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t*>(flags_ub),
            reinterpret_cast<__gm__ uint8_t*>(ws_mode_flags),
            n_flags * 64u);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        if (maybe_contig) {
            for (uint32_t t = 0u; t < T; ++t) {
                if (flags_ub[t * 16u] == 0u) {
                    all_contig = false;
                    break;
                }
            }
        } else {
            for (uint32_t k_w = 0u; k_w < kWorkers; ++k_w) {
                const uint32_t u_s = flags_ub[k_w * 16u];
                if (u_s > kUnionMaxBlksPerShard) {
                    all_union = false;
                    break;
                }
                if (k_w == blk) {
                    my_shard_union_blks = u_s;
                }
            }
        }
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
#endif

    // ==================================================================================================
    // PATH 1: Contiguous Fast Path (Direct GM->L1 nd2nz/dn2nz + Batched M=96 Cube + Direct L0C->UB)
    // ==================================================================================================
#ifdef __DAV_C310_CUBE__
    if (all_contig) {
        (void)sub;
        (void)w;
        (void)candidate_block_indices;
        (void)out_indices;
        (void)ws_fast_s1;
        (void)ws_union_bm; (void)ws_union_blks; (void)ws_union_masks;
        (void)ws_union_k_fp4; (void)ws_union_k_sc; (void)ws_union_s1;
        (void)ws_gen_k_fp4; (void)ws_gen_k_sc; (void)ws_gen_shard_keys; (void)ws_gen_shard_idxs;

        if (fast_my_tiles > 0u && req_q_len > 0u) {
            auto* l0a_0 = reinterpret_cast<__ca__ fp4x2_e2m1_t*>(asc_get_phy_buf_addr(0u));
            auto* l0a_1 = reinterpret_cast<__ca__ fp4x2_e2m1_t*>(asc_get_phy_buf_addr(8192u));
            aic_load_req_q_l1_to_l0a(
                l0a_0, l0a_1, req_q_l1_0, req_q_l1_1, req_qs_l1_0, req_qs_l1_1, req_n0, req_n1);
            asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID6);
            asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID6);

            const auto* bt_row = block_tables + static_cast<uint64_t>(req_my_b) * max_pages;
            constexpr auto ld_nc = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            const uint16_t m0 = static_cast<uint16_t>(req_n0 * kHeads);
            const uint16_t m1 = static_cast<uint16_t>(req_n1 * kHeads);

            for (uint32_t ti = 0u; ti < fast_my_tiles; ++ti) {
                const uint32_t slot = ti & 1u;
                const event_t ev_k = slot ? EVENT_ID1 : EVENT_ID0;
                const event_t ev_m = slot ? EVENT_ID3 : EVENT_ID2;
                const event_t ev_f = slot ? EVENT_ID5 : EVENT_ID4;
                const uint32_t pg0 = fast_pg_beg + ti * 2u;
                const uint32_t phys0 = static_cast<uint32_t>(bt_row[pg0 >> 1]) * 2u + (pg0 & 1u);
                const uint32_t phys1 = (pg0 + 1u < fast_pg_end)
                    ? (static_cast<uint32_t>(bt_row[(pg0 + 1u) >> 1]) * 2u + ((pg0 + 1u) & 1u))
                    : phys0;

                __cbuf__ uint8_t* k_slot_l1 = slot ? req_k_l1_1 : req_k_l1_0;
                __cbuf__ uint8_t* ks_slot_l1 = slot ? req_ks_l1_1 : req_ks_l1_0;

                constexpr uint64_t kCfgNd128 = (128ull << 32) | 0x10001ull;
                constexpr uint64_t kCfgDn2 = (2ull << 32) | 0x10001ull;
                const bool contig_128 = (pg0 + 1u < fast_pg_end) && (phys1 == phys0 + 1u);

                if (ti >= 2u) {
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev_k);
                }
                if (contig_128) {
                    asc_set_gm2l1_nz_para(kCfgNd128);
                    asc_copy_gm2l1_nd2nz(
                        k_slot_l1, k + static_cast<uint64_t>(phys0) * 4096ull,
                        64ull, ld_nc, 128u, 64u, 0ull, false);
                    asc_set_gm2l1_nz_para(kCfgDn2);
                    asc_copy_gm2l1_dn2nz(
                        reinterpret_cast<__cbuf__ int16_t*>(ks_slot_l1),
                        reinterpret_cast<__gm__ int16_t*>(descale_k + static_cast<uint64_t>(phys0) * 256ull),
                        4ull, ld_nc, 2u, 128u, 0ull, false);
                } else {
                    asc_set_gm2l1_nz_para(kCfgNd128);
                    asc_copy_gm2l1_nd2nz(
                        k_slot_l1, k + static_cast<uint64_t>(phys0) * 4096ull,
                        64ull, ld_nc, 64u, 64u, 0ull, false);
                    asc_copy_gm2l1_nd2nz(
                        k_slot_l1 + 2048u, k + static_cast<uint64_t>(phys1) * 4096ull,
                        64ull, ld_nc, 64u, 64u, 0ull, false);
                    asc_set_gm2l1_nz_para(kCfgDn2);
                    asc_copy_gm2l1_dn2nz(
                        reinterpret_cast<__cbuf__ int16_t*>(ks_slot_l1),
                        reinterpret_cast<__gm__ int16_t*>(descale_k + static_cast<uint64_t>(phys0) * 256ull),
                        4ull, ld_nc, 2u, 64u, 0ull, false);
                    asc_copy_gm2l1_dn2nz(
                        reinterpret_cast<__cbuf__ int16_t*>(ks_slot_l1 + 256u),
                        reinterpret_cast<__gm__ int16_t*>(descale_k + static_cast<uint64_t>(phys1) * 256ull),
                        4ull, ld_nc, 2u, 64u, 0ull, false);
                }
                finish_qk_tile(k_slot_l1, ks_slot_l1, l0a_0, l0a_1, req_n0, req_n1, m0, m1,
                               ti, fast_my_tiles, slot, ev_k, ev_m, ev_f);
            }
        }
        rendezvous();
        return;
    }
#endif  // __DAV_C310_CUBE__ (Path 1)

#ifdef __DAV_C310_VEC__
    if (all_contig) {
        (void)q; (void)descale_q; (void)k; (void)descale_k;
        (void)ws_union_bm; (void)ws_union_blks; (void)ws_union_masks;
        (void)ws_union_k_fp4; (void)ws_union_k_sc; (void)ws_union_s1;
        (void)ws_gen_k_fp4; (void)ws_gen_k_sc; (void)ws_gen_shard_keys; (void)ws_gen_shard_idxs;
        constexpr auto st_lv = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;

        const uint32_t my_b = req_my_b_v;
        const uint32_t my_shards = req_my_shards_v;
        const uint32_t local_s = req_local_s_v;

        const uint32_t q_beg = static_cast<uint32_t>(cu_seqlens_q[my_b]);
        const uint32_t q_end = static_cast<uint32_t>(cu_seqlens_q[my_b + 1u]);
        const uint32_t q_len = (q_end > q_beg) ? (q_end - q_beg) : 0u;
        const int32_t uq_b = seqused_q[my_b];

        const uint32_t my_r_beg = sub * kFastMaxLocalToks;
        uint32_t my_n_toks = 0u;
        if (my_r_beg < q_len) {
            my_n_toks = q_len - my_r_beg;
            if (my_n_toks > kFastMaxLocalToks) my_n_toks = kFastMaxLocalToks;
        }
        uint32_t my_eff[kFastMaxLocalToks] = {0u, 0u, 0u};
        uint32_t max_eff_b = 0u;
        for (uint32_t r = 0u; r < q_len; ++r) {
            const int64_t e = compute_req_tok_eff(
                q_beg + r, my_b, static_cast<int32_t>(r), uq_b, mode_flag, positions_or_seqk);
            const uint32_t ue = (e > 0) ? static_cast<uint32_t>(e) : 0u;
            if (ue > max_eff_b) max_eff_b = ue;
            if (r >= my_r_beg && r < my_r_beg + my_n_toks) {
                my_eff[r - my_r_beg] = ue;
            }
        }

        const uint32_t total_pages64_b = (max_eff_b <= topk)
            ? 0u : ((max_eff_b + kFastIdxPageKeys - 1u) / kFastIdxPageKeys);
        const uint32_t total_tiles128_b = (total_pages64_b + 1u) >> 1;
        const uint32_t base_ti = total_tiles128_b / my_shards;
        const uint32_t rem_ti = total_tiles128_b % my_shards;
        const uint32_t ti_beg = local_s * base_ti + ((local_s < rem_ti) ? local_s : rem_ti);
        const uint32_t my_tiles = base_ti + ((local_s < rem_ti) ? 1u : 0u);
        const uint32_t shard_key_base = ti_beg * kTileKeys;

        // Path 1 Stage 1 per-AIV UB map (93,184 B = 91.0 KiB / 192 KiB; all 256B-aligned).
        // [0 .. 49,152) is written directly by AIC FixPipe `copy_matrix_cc_to_ub`!
        auto* qk_tile_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 0u);    // 49,152 B (2 x 24,576 B)
        auto* w_f32_tmp = reinterpret_cast<__ubuf__ float*>(ub + 49152u);      // 512 B (384 B used)
        auto* w_bf16_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 49664u); // 768 B (3 x 256 B)
        auto* tok_sc_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 50432u);   // 24,576 B (3 x 4096 x 2 B)
        auto* merge_pos_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 75008u);// 8,704 B (4096+256 u16)
        auto* out_sc_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 83712u);   // 3,072 B (3 x 512 x 2 B)
        auto* out_idx_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 86784u);   // 6,144 B (3 x 512 x 4 B)
        auto* cnt_stage_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 92928u);// 256 B (3 x 32 B)

        uint32_t run_cnt[kFastMaxLocalToks] = {0u, 0u, 0u};

        if (my_tiles > 0u && q_len > 0u) {
            if (my_n_toks > 0u) {
                asc_copy_gm2ub_align(
                    reinterpret_cast<__ubuf__ uint8_t*>(w_f32_tmp),
                    reinterpret_cast<__gm__ uint8_t*>(
                        w + static_cast<uint64_t>(q_beg + my_r_beg) * kHeads),
                    my_n_toks * kHeads * static_cast<uint32_t>(sizeof(float)));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
                vf_cvt_w_batch_f32_to_bf16(w_bf16_ub, w_f32_tmp, my_n_toks);
                asc_sync_pipe(PIPE_V);
            }

            // ZERO PIPE_MTE2 in tile loop! Pure direct L0C->UB consume + 128-lane 3-tok SIMD!
            for (uint32_t ti = 0u; ti < my_tiles; ++ti) {
                const uint32_t slot = ti & 1u;
                asc_sync_intra_wait(PIPE_V, kSyncUbReady0 + static_cast<uint64_t>(slot));
                if (my_n_toks > 0u) {
                    vf_reduce_128_contig(
                        tok_sc_ub,
                        qk_tile_ub + slot * kFastQkSlotElems,
                        w_bf16_ub,
                        ti,
                        my_n_toks);
                }
                if (ti + 2u < my_tiles) {
                    asc_sync_intra_arrive(PIPE_V, kSyncUbFree0 + static_cast<uint64_t>(slot));
                }
            }

            asc_sync_pipe(PIPE_V);
            const uint32_t shard_max_keys = my_tiles * kTileKeys;
            const uint32_t topk_emit = (topk + 15u) & ~15u;
            for (uint32_t lt = 0u; lt < my_n_toks; ++lt) {
                if (my_eff[lt] <= shard_key_base) {
                    run_cnt[lt] = 0u;
                    continue;
                }
                uint32_t n_v = my_eff[lt] - shard_key_base;
                if (n_v > shard_max_keys) n_v = shard_max_keys;
                if (n_v <= topk) {
                    const uint32_t k_emit = (n_v + 15u) & ~15u;
                    vf_copy_sc_and_iota_pad(
                        out_sc_ub + lt * kMaxTopk,
                        out_idx_ub + lt * kMaxTopk,
                        tok_sc_ub + lt * kFastMaxKeysPerShard,
                        shard_key_base,
                        n_v,
                        k_emit);
                    run_cnt[lt] = k_emit;
                } else {
                    vf_radix_topk_u16<false>(merge_pos_ub, nullptr, tok_sc_ub + lt * kFastMaxKeysPerShard, n_v, topk);
                    asc_sync_pipe(PIPE_V);
                    vf_gather_fast_shard_topk(
                        out_sc_ub + lt * kMaxTopk,
                        out_idx_ub + lt * kMaxTopk,
                        tok_sc_ub + lt * kFastMaxKeysPerShard,
                        merge_pos_ub,
                        shard_key_base,
                        topk,
                        topk_emit);
                    run_cnt[lt] = topk_emit;
                }
            }
        }

        asc_sync_pipe(PIPE_ALL);
        auto* my_sub_ws = ws_fast_s1
            + (static_cast<uint64_t>(blk) * 2ull + sub) * kReqSubSliceBytes;
        auto* my_ws_sc = reinterpret_cast<__gm__ uint16_t*>(my_sub_ws + kReqSubOffScores);
        auto* my_ws_ix = reinterpret_cast<__gm__ int32_t*>(my_sub_ws + kReqSubOffIndices);
        auto* my_ws_cn = reinterpret_cast<__gm__ uint32_t*>(my_sub_ws + kReqSubOffCounts);

        for (uint32_t lt = 0u; lt < my_n_toks; ++lt) {
            const uint32_t cnt = run_cnt[lt];
            cnt_stage_ub[lt * 8u] = cnt;
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID7);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID7);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(my_ws_cn + lt * 8u),
                reinterpret_cast<__ubuf__ uint8_t*>(cnt_stage_ub + lt * 8u),
                1u, 32u, st_lv, 32u, 32u);
            if (cnt > 0u) {
                const uint32_t sc_bytes = cnt * 2u;
                const uint32_t ix_bytes = cnt * 4u;
                asc_copy_ub2gm_align(
                    reinterpret_cast<__gm__ uint8_t*>(my_ws_sc + lt * kMaxTopk),
                    reinterpret_cast<__ubuf__ uint8_t*>(out_sc_ub + lt * kMaxTopk),
                    1u, sc_bytes, st_lv, sc_bytes, sc_bytes);
                asc_copy_ub2gm_align(
                    reinterpret_cast<__gm__ uint8_t*>(my_ws_ix + lt * kMaxTopk),
                    reinterpret_cast<__ubuf__ uint8_t*>(out_idx_ub + lt * kMaxTopk),
                    1u, ix_bytes, st_lv, ix_bytes, ix_bytes);
            }
        }

        asc_sync_pipe(PIPE_ALL);
        asc_sync_inter_arrive(PIPE_MTE3, kSyncInterAivBarrier);
        asc_sync_inter_wait(PIPE_MTE2, kSyncInterAivBarrier);

        aiv_req_stage2_final_merge(
            pid, ub, ws_fast_s1, cu_seqlens_q, seqused_q, positions_or_seqk, out_indices,
            T, bs, topk, mode_flag, true);
        rendezvous();
        return;
    }
#endif  // __DAV_C310_VEC__ (Path 1)

    // ==================================================================================================
    // PATH 2: Adaptive Request-Union M<=6 Sparse Path (|Union_b| <= 4,096 for all b)
    //         Loads each unique K block 1x instead of 6x + Batched M=96 Cube + Direct L0C->UB!
    // ==================================================================================================
#ifdef __DAV_C310_CUBE__
    if (all_union) {
        (void)sub;
        (void)w;
        (void)k;
        (void)descale_k;
        (void)block_tables;
        (void)candidate_block_indices;
        (void)out_indices;
        (void)ws_fast_s1;
        (void)ws_union_bm; (void)ws_union_blks; (void)ws_union_masks; (void)ws_union_s1;
        (void)ws_gen_k_fp4; (void)ws_gen_k_sc; (void)ws_gen_shard_keys; (void)ws_gen_shard_idxs;

        const uint32_t uni_my_tiles =
            (my_shard_union_blks + kTileCandBlocks - 1u) / kTileCandBlocks;

        if (uni_my_tiles > 0u && req_q_len > 0u) {
            auto* l0a_0 = reinterpret_cast<__ca__ fp4x2_e2m1_t*>(asc_get_phy_buf_addr(0u));
            auto* l0a_1 = reinterpret_cast<__ca__ fp4x2_e2m1_t*>(asc_get_phy_buf_addr(8192u));
            aic_load_req_q_l1_to_l0a(
                l0a_0, l0a_1, req_q_l1_0, req_q_l1_1, req_qs_l1_0, req_qs_l1_1, req_n0, req_n1);

            asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID6);
            asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID6);

            constexpr auto ld_lv = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            constexpr uint64_t kCfgK128 = (static_cast<uint64_t>(kTileKeys) << 32) | 0x10001ull;
            constexpr uint64_t kCfgDn2 = (2ull << 32) | 0x10001ull;
            const uint16_t m0 = static_cast<uint16_t>(req_n0 * kHeads);
            const uint16_t m1 = static_cast<uint16_t>(req_n1 * kHeads);

            for (uint32_t ti = 0u; ti < uni_my_tiles; ++ti) {
                const uint32_t slot = ti & 1u;
                const event_t ev_k = slot ? EVENT_ID1 : EVENT_ID0;
                const event_t ev_m = slot ? EVENT_ID3 : EVENT_ID2;
                const event_t ev_f = slot ? EVENT_ID5 : EVENT_ID4;
                const uint64_t slot_idx = static_cast<uint64_t>(blk) * 2ull + static_cast<uint64_t>(slot);
                const uint64_t k_ready_flag = kSyncKReady0 + static_cast<uint64_t>(slot);

                __cbuf__ uint8_t* k_slot_l1 = slot ? req_k_l1_1 : req_k_l1_0;
                __cbuf__ uint8_t* ks_slot_l1 = slot ? req_ks_l1_1 : req_ks_l1_0;
                __gm__ uint8_t* k_fp4_src = ws_union_k_fp4 + slot_idx * kTileFp4Bytes;
                __gm__ uint8_t* k_sc_src = ws_union_k_sc + slot_idx * kTileScaleBytes;

                if (ti >= 2u) {
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev_k);
                }
                // Wait for cooperative 64-AIV L2-hot K FP4 + raw scale tile, then 1x nd2nz + 1x dn2nz!
                asc_sync_intra_wait(PIPE_MTE2, k_ready_flag);
                asc_sync_intra_wait(PIPE_MTE2, k_ready_flag + 16ull);
                asc_set_gm2l1_nz_para(kCfgK128);
                asc_copy_gm2l1_nd2nz(
                    k_slot_l1, k_fp4_src, kPackedDimBytes, ld_lv,
                    kTileKeys, kPackedDimBytes, 0ull, false);
                asc_set_gm2l1_nz_para(kCfgDn2);
                asc_copy_gm2l1_dn2nz(
                    reinterpret_cast<__cbuf__ int16_t*>(ks_slot_l1),
                    reinterpret_cast<__gm__ int16_t*>(k_sc_src),
                    kScaleBytesPerTok, ld_lv, 2u, kTileKeys, 0ull, false);
                finish_qk_tile(k_slot_l1, ks_slot_l1, l0a_0, l0a_1, req_n0, req_n1, m0, m1,
                               ti, uni_my_tiles, slot, ev_k, ev_m, ev_f);
            }
        }
        rendezvous();
        return;
    }
#endif  // __DAV_C310_CUBE__ (Path 2)

#ifdef __DAV_C310_VEC__
    if (all_union) {
        (void)q; (void)descale_q; (void)ws_fast_s1; (void)ws_union_bm;
        (void)ws_gen_k_fp4; (void)ws_gen_k_sc; (void)ws_gen_shard_keys; (void)ws_gen_shard_idxs;
        constexpr auto st_lv = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;

        const uint32_t my_b = req_my_b_v;
        const uint32_t my_shards = req_my_shards_v;
        const uint32_t local_s = req_local_s_v;

        const uint32_t q_beg = static_cast<uint32_t>(cu_seqlens_q[my_b]);
        const uint32_t q_end = static_cast<uint32_t>(cu_seqlens_q[my_b + 1u]);
        const uint32_t q_len = (q_end > q_beg) ? (q_end - q_beg) : 0u;
        const int32_t uq_b = seqused_q[my_b];

        const uint32_t my_r_beg = sub * kFastMaxLocalToks;
        uint32_t my_n_toks = 0u;
        if (my_r_beg < q_len) {
            my_n_toks = q_len - my_r_beg;
            if (my_n_toks > kFastMaxLocalToks) my_n_toks = kFastMaxLocalToks;
        }
        uint32_t my_eff[kFastMaxLocalToks] = {0u, 0u, 0u};
        uint32_t max_eff_b = 0u;
        for (uint32_t r = 0u; r < q_len; ++r) {
            const int64_t e = compute_req_tok_eff(
                q_beg + r, my_b, static_cast<int32_t>(r), uq_b, mode_flag, positions_or_seqk);
            const uint32_t ue = (e > 0) ? static_cast<uint32_t>(e) : 0u;
            if (ue > max_eff_b) max_eff_b = ue;
            if (r >= my_r_beg && r < my_r_beg + my_n_toks) {
                my_eff[r - my_r_beg] = ue;
            }
        }

        const uint32_t shard_blks = my_shard_union_blks;
        const uint32_t my_tiles = (shard_blks + kTileCandBlocks - 1u) / kTileCandBlocks;

        // Path 2 Stage 1 per-AIV UB map (175,872 B = 171.75 KiB / 192 KiB; all 256B-aligned).
        // [0 .. 49,152) is written directly by AIC FixPipe `copy_matrix_cc_to_ub`!
        auto* qk_tile_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 0u);        // 49,152 B (2 x 24,576 B)
        auto* bt_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 49152u);            // 2,048 B (<=272 slice pages)
        auto* u_blk_raw = reinterpret_cast<__ubuf__ uint16_t*>(ub + 51200u);       // 3,072 B (<=1536 u16)
        auto* u_msk_raw = reinterpret_cast<__ubuf__ uint16_t*>(ub + 54272u);       // 3,072 B (<=1536 u16)
        auto* w_f32_tmp = reinterpret_cast<__ubuf__ float*>(ub + 57344u);          // 512 B
        auto* w_bf16_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 57856u);     // 768 B (3 x 256 B)
        auto* k_gath_base = ub + 58624u;                                           // 8,192 B (2 x 4,096 B)
        auto* sc_gath_base = ub + 66816u;                                          // 512 B (2 x 256 B)
        auto* tok_sc_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 67328u);       // 73,728 B (3 x 12288 x 2 B)
        auto* merge_pos_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 141056u);   // 25,088 B (12288+256 u16)
        auto* out_sc_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 166144u);      // 3,072 B (3 x 512 x 2 B)
        auto* out_idx_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 169216u);      // 6,144 B (3 x 512 x 4 B)
        auto* cnt_stage_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 175360u);   // 256 B (3 x 32 B)
        auto* n_valid_u32_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub + 175616u); // 256 B (64 u32)
        // End = 175,872 B == kUnionStage1UbPeakBytes = 171.75 KiB / 192 KiB (20.25 KiB headroom).

        uint32_t run_cnt[kFastMaxLocalToks] = {0u, 0u, 0u};
        const uint32_t n_keys_union = my_tiles * kTileKeys;

        if (my_tiles > 0u && q_len > 0u) {
            const uint32_t num_total_blks =
                (max_eff_b + kCandBlockSize - 1u) / kCandBlockSize;
            uint32_t c256_beg = 0u, c256_cnt = 0u;
            resolve_union_c256_shard(num_total_blks, my_shards, local_s, c256_beg, c256_cnt);
            const uint32_t pg128_beg = c256_beg * 16u;
            const uint32_t pg128_end_raw = (c256_beg + c256_cnt) * 16u;
            const uint32_t pg128_end =
                (pg128_end_raw < max_pages) ? pg128_end_raw : max_pages;
            const uint32_t bt_slice_pages =
                (pg128_end > pg128_beg) ? (pg128_end - pg128_beg) : 0u;
            if (bt_slice_pages > 0u) {
                const uint32_t bt_bytes = ((bt_slice_pages * 4u) + 31u) & ~31u;
                asc_copy_gm2ub_align(
                    reinterpret_cast<__ubuf__ uint8_t*>(bt_ub),
                    reinterpret_cast<__gm__ uint8_t*>(
                        block_tables + static_cast<uint64_t>(my_b) * max_pages + pg128_beg),
                    bt_bytes);
            }

            const uint32_t u_dma_bytes = ((shard_blks * 2u) + 31u) & ~31u;
            asc_copy_gm2ub_align(
                reinterpret_cast<__ubuf__ uint8_t*>(u_blk_raw),
                reinterpret_cast<__gm__ uint8_t*>(
                    ws_union_blks + static_cast<uint64_t>(blk) * kUnionMaxBlksPerShard),
                u_dma_bytes);
            asc_copy_gm2ub_align(
                reinterpret_cast<__ubuf__ uint8_t*>(u_msk_raw),
                reinterpret_cast<__gm__ uint8_t*>(
                    ws_union_masks + static_cast<uint64_t>(blk) * kUnionMaxBlksPerShard),
                u_dma_bytes);
            if (my_n_toks > 0u) {
                asc_copy_gm2ub_align(
                    reinterpret_cast<__ubuf__ uint8_t*>(w_f32_tmp),
                    reinterpret_cast<__gm__ uint8_t*>(
                        w + static_cast<uint64_t>(q_beg + my_r_beg) * kHeads),
                    my_n_toks * kHeads * static_cast<uint32_t>(sizeof(float)));
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID6);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
            if (my_n_toks > 0u) {
                vf_cvt_w_batch_f32_to_bf16(w_bf16_ub, w_f32_tmp, my_n_toks);
                asc_sync_pipe(PIPE_V);
            }
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID6);

            // bt_ub validity masking was already completed in Stage 0b; only zero-pad <= 15 tail entries!
            const uint32_t pad_blks = my_tiles * kTileCandBlocks;
            if (shard_blks < pad_blks) {
                for (uint32_t u = shard_blks; u < pad_blks; ++u) {
                    u_blk_raw[u] = 0u;
                    u_msk_raw[u] = 0u;
                }
                asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID6);
                asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID6);
            }

            auto gather_and_pub_prologue = [&](uint32_t ti) __aicore__ {
                const uint32_t sl = ti & 1u;
                const event_t ev_g = sl ? EVENT_ID1 : EVENT_ID0;
                const uint64_t slot_idx = static_cast<uint64_t>(blk) * 2ull + static_cast<uint64_t>(sl);
                const uint64_t half_slot = slot_idx * 2ull + static_cast<uint64_t>(sub);
                __ubuf__ uint8_t* k_g = k_gath_base + sl * kHalfTileFp4Bytes;
                __ubuf__ uint8_t* sc_g = sc_gath_base + sl * kHalfTileScaleBytes;
                aiv_issue_gather_union_64(
                    k_g, sc_g, bt_ub, u_blk_raw, u_msk_raw, k, descale_k,
                    ti * kTileCandBlocks + sub * kHalfTileBlocks,
                    shard_blks, pg128_beg, bt_slice_pages, max_idx_pages);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev_g);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev_g);
                asc_copy_ub2gm_align(
                    ws_union_k_fp4 + half_slot * kHalfTileFp4Bytes, k_g,
                    1u, kHalfTileFp4Bytes, st_lv, kHalfTileFp4Bytes, kHalfTileFp4Bytes);
                asc_copy_ub2gm_align(
                    ws_union_k_sc + half_slot * kHalfTileScaleBytes, sc_g,
                    1u, kHalfTileScaleBytes, st_lv, kHalfTileScaleBytes, kHalfTileScaleBytes);
                asc_sync_intra_arrive(PIPE_MTE3, kSyncKReady0 + static_cast<uint64_t>(sl));
                if (ti + 2u < my_tiles) {
                    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev_g);
                    asc_sync_notify(PIPE_MTE3, PIPE_V, ev_g);
                }
            };

            gather_and_pub_prologue(0u);
            if (my_tiles > 1u) {
                gather_and_pub_prologue(1u);
            }

            // Main decoupled pipeline: MTE2 gather(ti+2) -> direct MTE3 publish(ti+2) in parallel with
            // PIPE_V vf_reduce(ti) (ZERO vf_pack_k_scale_nz! AIC uses hardware dn2nz!).
            for (uint32_t ti = 0u; ti < my_tiles; ++ti) {
                const uint32_t slot = ti & 1u;
                const event_t ev_g = slot ? EVENT_ID1 : EVENT_ID0;
                const event_t ev_w = slot ? EVENT_ID3 : EVENT_ID2;
                const uint64_t slot_idx = static_cast<uint64_t>(blk) * 2ull + static_cast<uint64_t>(slot);
                const uint64_t half_slot = slot_idx * 2ull + static_cast<uint64_t>(sub);
                __ubuf__ uint8_t* k_g = k_gath_base + slot * kHalfTileFp4Bytes;
                __ubuf__ uint8_t* sc_g = sc_gath_base + slot * kHalfTileScaleBytes;

                if (ti + 2u < my_tiles) {
                    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev_g);
                    asc_sync_wait(PIPE_MTE3, PIPE_V, ev_g);
                    aiv_issue_gather_union_64(
                        k_g, sc_g, bt_ub, u_blk_raw, u_msk_raw, k, descale_k,
                        (ti + 2u) * kTileCandBlocks + sub * kHalfTileBlocks,
                        shard_blks, pg128_beg, bt_slice_pages, max_idx_pages);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev_g);
                }

                asc_sync_intra_wait(PIPE_V, kSyncUbReady0 + static_cast<uint64_t>(slot));
                if (ti + 2u < my_tiles) {
                    // Receiving UbReady[slot] for tile `ti` proves AIC finished reading ws_union_k[slot]!
                    asc_sync_notify(PIPE_V, PIPE_MTE3, ev_w);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, ev_w);
                    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev_g);
                    asc_copy_ub2gm_align(
                        ws_union_k_fp4 + half_slot * kHalfTileFp4Bytes, k_g,
                        1u, kHalfTileFp4Bytes, st_lv, kHalfTileFp4Bytes, kHalfTileFp4Bytes);
                    asc_copy_ub2gm_align(
                        ws_union_k_sc + half_slot * kHalfTileScaleBytes, sc_g,
                        1u, kHalfTileScaleBytes, st_lv, kHalfTileScaleBytes, kHalfTileScaleBytes);
                    asc_sync_intra_arrive(PIPE_MTE3, kSyncKReady0 + static_cast<uint64_t>(slot));
                    if (ti + 4u < my_tiles) {
                        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev_g);
                        asc_sync_notify(PIPE_MTE3, PIPE_V, ev_g);
                    }
                }
                if (my_n_toks > 0u) {
                    vf_reduce_128_union(
                        tok_sc_ub,
                        qk_tile_ub + slot * kFastQkSlotElems,
                        w_bf16_ub,
                        u_blk_raw,
                        u_msk_raw,
                        ti,
                        my_n_toks,
                        my_r_beg,
                        my_eff[0], my_eff[1], my_eff[2]);
                }
                if (ti + 2u < my_tiles) {
                    asc_sync_intra_arrive(PIPE_V, kSyncUbFree0 + static_cast<uint64_t>(slot));
                }
            }

            // Stage-1 local Top-K over <= 8,192 ascending-index keys per token (16-aligned output!).
            asc_sync_pipe(PIPE_V);
            const uint32_t topk_emit = (topk + 15u) & ~15u;
            for (uint32_t lt = 0u; lt < my_n_toks; ++lt) {
                if (my_eff[lt] == 0u) {
                    run_cnt[lt] = 0u;
                    continue;
                }
                __ubuf__ uint16_t* sc_lt = tok_sc_ub + lt * kUnionMaxKeysPerShard;
                if (n_keys_union <= topk) {
                    vf_build_union_shard_idxs_identity(
                        out_idx_ub + lt * kMaxTopk, sc_lt, u_blk_raw, n_keys_union);
                    run_cnt[lt] = n_keys_union;
                } else {
                    vf_radix_topk_u16<true>(merge_pos_ub, n_valid_u32_ub, sc_lt, n_keys_union, topk);
                    asc_sync_pipe(PIPE_V);
                    vf_gather_union_shard_topk(
                        out_sc_ub + lt * kMaxTopk,
                        out_idx_ub + lt * kMaxTopk,
                        sc_lt,
                        u_blk_raw,
                        merge_pos_ub,
                        n_valid_u32_ub,
                        topk_emit);
                    asc_sync_pipe(PIPE_V);
                    run_cnt[lt] = topk_emit;
                }
            }
        }

        asc_sync_pipe(PIPE_ALL);
        auto* my_sub_ws = ws_union_s1
            + (static_cast<uint64_t>(blk) * 2ull + sub) * kReqSubSliceBytes;
        auto* my_ws_sc = reinterpret_cast<__gm__ uint16_t*>(my_sub_ws + kReqSubOffScores);
        auto* my_ws_ix = reinterpret_cast<__gm__ int32_t*>(my_sub_ws + kReqSubOffIndices);
        auto* my_ws_cn = reinterpret_cast<__gm__ uint32_t*>(my_sub_ws + kReqSubOffCounts);

        for (uint32_t lt = 0u; lt < my_n_toks; ++lt) {
            const uint32_t cnt = run_cnt[lt];
            cnt_stage_ub[lt * 8u] = cnt;
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID7);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID7);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(my_ws_cn + lt * 8u),
                reinterpret_cast<__ubuf__ uint8_t*>(cnt_stage_ub + lt * 8u),
                1u, 32u, st_lv, 32u, 32u);
            if (cnt > 0u) {
                const uint32_t sc_bytes = cnt * 2u;
                const uint32_t ix_bytes = cnt * 4u;
                __ubuf__ uint16_t* src_sc = (n_keys_union <= topk)
                    ? (tok_sc_ub + lt * kUnionMaxKeysPerShard)
                    : (out_sc_ub + lt * kMaxTopk);
                asc_copy_ub2gm_align(
                    reinterpret_cast<__gm__ uint8_t*>(my_ws_sc + lt * kMaxTopk),
                    reinterpret_cast<__ubuf__ uint8_t*>(src_sc),
                    1u, sc_bytes, st_lv, sc_bytes, sc_bytes);
                asc_copy_ub2gm_align(
                    reinterpret_cast<__gm__ uint8_t*>(my_ws_ix + lt * kMaxTopk),
                    reinterpret_cast<__ubuf__ uint8_t*>(out_idx_ub + lt * kMaxTopk),
                    1u, ix_bytes, st_lv, ix_bytes, ix_bytes);
            }
        }

        asc_sync_pipe(PIPE_ALL);
        asc_sync_inter_arrive(PIPE_MTE3, kSyncInterAivBarrier);
        asc_sync_inter_wait(PIPE_MTE2, kSyncInterAivBarrier);

        aiv_req_stage2_final_merge(
            pid, ub, ws_union_s1, cu_seqlens_q, seqused_q, positions_or_seqk, out_indices,
            T, bs, topk, mode_flag, false);
        rendezvous();
        return;
    }
#endif  // __DAV_C310_VEC__ (Path 2)

    // ==================================================================================================
    // PATH 3: General Sparse Path (Request-Contiguous Work Split + Even/Odd 128-Key Tiles +
    //         Direct L0C->UB + Decoupled NOTALLOC_KEEP Gather + 4-Slot Ring + Full 128-Lane SIMD)
    // ==================================================================================================
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    const uint32_t w_base = total_work / kWorkers;
    const uint32_t w_rem = total_work - w_base * kWorkers;
    const uint32_t w_beg = blk * w_base + ((blk < w_rem) ? blk : w_rem);
    const uint32_t w_cnt = w_base + ((blk < w_rem) ? 1u : 0u);
#endif

#ifdef __DAV_C310_CUBE__
    (void)sub;
    (void)w;
    (void)k;
    (void)descale_k;
    (void)block_tables;
    (void)candidate_block_indices;
    (void)out_indices;
    (void)ws_fast_s1;
    (void)ws_union_bm; (void)ws_union_blks; (void)ws_union_masks;
    (void)ws_union_k_fp4; (void)ws_union_k_sc; (void)ws_union_s1;
    (void)ws_gen_shard_keys; (void)ws_gen_shard_idxs;

    // Path 3 AIC L1/L0 layout (19.75 KiB L1 / 512 KiB, 16 KiB L0B, 32 KiB L0C).
    auto* g_q_l1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(0u));        // 2,048 B
    auto* g_qs_l1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(2048u));    // 256 B (128 B)
    auto* g_k_l1_0 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(4096u));   // 8,192 B
    auto* g_k_l1_1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(12288u));  // 8,192 B
    auto* g_ks_l1_0 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(20480u)); // 512 B
    auto* g_ks_l1_1 = reinterpret_cast<__cbuf__ uint8_t*>(asc_get_phy_buf_addr(20992u)); // 512 B

    auto* g_l0a = reinterpret_cast<__ca__ fp4x2_e2m1_t*>(asc_get_phy_buf_addr(0u));      // 2,048 B
    auto* g_l0b_0 = reinterpret_cast<__cb__ fp4x2_e2m1_t*>(asc_get_phy_buf_addr(0u));    // 8,192 B
    auto* g_l0b_1 = reinterpret_cast<__cb__ fp4x2_e2m1_t*>(asc_get_phy_buf_addr(8192u)); // 8,192 B
    auto* g_acc_0 = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(0u));           // 16,384 B
    auto* g_acc_1 = reinterpret_cast<__cc__ float*>(asc_get_phy_buf_addr(16384u));       // 16,384 B
    constexpr auto ld_lv_g = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    constexpr uint64_t kCfgGenK128 = (static_cast<uint64_t>(kTileKeys) << 32) | 0x10001ull;
    constexpr uint64_t kCfgGenDn2 = (2ull << 32) | 0x10001ull;

    for (uint32_t w_idx = w_beg; w_idx < w_beg + w_cnt; ++w_idx) {
        const uint32_t t = w_idx / S;
        const uint32_t s = w_idx - t * S;

        uint32_t b_id = 0u;
        int64_t eff_t = 0;
        uint32_t cand_len = 0u;
        compute_token_bounds(
            t, bs, max_cand_blocks, mode_flag,
            cu_seqlens_q, seqused_q, positions_or_seqk, candidate_block_lengths,
            b_id, eff_t, cand_len);
        (void)b_id;

        const uint32_t base_b = cand_len / S;
        const uint32_t rem_b = cand_len - base_b * S;
        const uint32_t blk_cnt = base_b + ((s < rem_b) ? 1u : 0u);
        const uint32_t n_tiles = (blk_cnt + kTileCandBlocks - 1u) / kTileCandBlocks;
        if (n_tiles == 0u) {
            continue;
        }

        // Load token t's Q[32, 64B] + raw ND descale_q[32, 4B] (`dn2nz`) into L1 -> L0A ONCE!
        asc_set_gm2l1_nz_para((32ull << 32) | 0x10001ull);
        asc_copy_gm2l1_nd2nz(
            g_q_l1, q + static_cast<uint64_t>(t) * 2048ull,
            64ull, ld_lv_g, 32u, 64u, 0ull, false);
        asc_set_gm2l1_nz_para(kCfgGenDn2);
        asc_copy_gm2l1_dn2nz(
            reinterpret_cast<__cbuf__ int16_t*>(g_qs_l1),
            reinterpret_cast<__gm__ int16_t*>(descale_q + static_cast<uint64_t>(t) * 128ull),
            4ull, ld_lv_g, 2u, 32u, 0ull, false);

        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        asc_copy_l12l0a(g_l0a, reinterpret_cast<__cbuf__ fp4x2_e2m1_t*>(g_q_l1), 0, 0, 2, 2, 2, 2);
        asc_copy_l12l0a_mx(
            reinterpret_cast<uint64_t>(g_l0a) / 16u,
            reinterpret_cast<__cbuf__ fp8_e8m0_t*>(g_qs_l1), 0, 0, 2, 2, 2, 2);
        asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID6);
        asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID6);

        // Even tiles (it & 1 == 0) served by sub0, odd tiles (it & 1 == 1) served by sub1!
        for (uint32_t it = 0u; it < n_tiles; ++it) {
            const uint32_t cur_sub = it & 1u;
            const uint32_t sub_it = it >> 1;
            const uint32_t ub_slot = sub_it & 1u;
            const uint32_t aic_slot = it & 1u;
            const uint32_t k_slot = gen_dbuf ? ub_slot : 0u;
            const uint64_t sub_off = cur_sub ? 16ull : 0ull;
            const event_t ev_k = aic_slot ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_m = aic_slot ? EVENT_ID3 : EVENT_ID2;
            const event_t ev_f = aic_slot ? EVENT_ID5 : EVENT_ID4;
            const uint64_t sub_base_idx = static_cast<uint64_t>(blk) * 2ull + static_cast<uint64_t>(cur_sub);
            const uint64_t sub_ws_idx = gen_dbuf
                ? (sub_base_idx * 2ull + static_cast<uint64_t>(k_slot))
                : sub_base_idx;
            const uint64_t k_ready_flag = kSyncKReady0 + static_cast<uint64_t>(k_slot) + sub_off;

            __cbuf__ uint8_t* k_l1 = aic_slot ? g_k_l1_1 : g_k_l1_0;
            __cbuf__ uint8_t* ks_l1 = aic_slot ? g_ks_l1_1 : g_ks_l1_0;
            __cb__ fp4x2_e2m1_t* l0b = aic_slot ? g_l0b_1 : g_l0b_0;
            __cc__ float* acc = aic_slot ? g_acc_1 : g_acc_0;

            // 1. MTE2: wait for AIV's L2-hot K FP4 + raw scale tile -> 1x 8,192B nd2nz + 1x 512B dn2nz!
            if (it >= 2u) {
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev_k);
            }
            asc_sync_intra_wait(PIPE_MTE2, k_ready_flag);
            asc_set_gm2l1_nz_para(kCfgGenK128);
            asc_copy_gm2l1_nd2nz(
                k_l1, ws_gen_k_fp4 + sub_ws_idx * kTileFp4Bytes,
                kPackedDimBytes, ld_lv_g, kTileKeys, kPackedDimBytes, 0ull, false);
            asc_set_gm2l1_nz_para(kCfgGenDn2);
            asc_copy_gm2l1_dn2nz(
                reinterpret_cast<__cbuf__ int16_t*>(ks_l1),
                reinterpret_cast<__gm__ int16_t*>(ws_gen_k_sc + sub_ws_idx * kTileScaleBytes),
                kScaleBytesPerTok, ld_lv_g, 2u, kTileKeys, 0ull, false);
            if (!gen_dbuf && it + 2u < n_tiles) {
                asc_sync_intra_arrive(PIPE_MTE2, kSyncKConsumed + sub_off);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev_k);

            // 2. MTE1: move 128 keys L1 -> L0B in 1 call!
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, ev_k);
            if (it >= 2u) {
                asc_sync_wait(PIPE_M, PIPE_MTE1, ev_m);
            }
            asc_copy_l12l0b_mx(
                reinterpret_cast<uint64_t>(l0b) / 16u,
                reinterpret_cast<__cbuf__ fp8_e8m0_t*>(ks_l1), 0, 0, 8, 2, 2, 2);
            asc_copy_l12l0b(
                l0b, reinterpret_cast<__cbuf__ fp4x2_e2m1_t*>(k_l1), 0, 0, 8, 2, 8, 8);
            if (it + 2u < n_tiles) {
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, ev_k);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, ev_m);

            // 3. M: 1x [32, 128] x [128, 128] MXFP4 MMAD!
            asc_sync_wait(PIPE_MTE1, PIPE_M, ev_m);
            if (it >= 2u) {
                asc_sync_wait(PIPE_FIX, PIPE_M, ev_f);
            }
            asc_mmad_mx(
                acc, g_l0a, l0b, kHeads, 128u, kTileKeys,
                asc_unit_flag_mode::DISABLE, true, false, true);
            if (it + 2u < n_tiles) {
                asc_sync_notify(PIPE_M, PIPE_MTE1, ev_m);
            }
            asc_sync_notify(PIPE_M, PIPE_FIX, ev_f);

            // 4. FIX: direct L0C -> cur_sub's UB[ub_slot] (`copy_matrix_cc_to_ub`)!
            asc_sync_wait(PIPE_M, PIPE_FIX, ev_f);
            if (sub_it >= 2u) {
                asc_sync_intra_wait(PIPE_FIX, kSyncUbFree0 + static_cast<uint64_t>(ub_slot) + sub_off);
            }
            auto* ub_dst = reinterpret_cast<__ubuf__ bfloat16_t*>(
                asc_get_phy_buf_addr(ub_slot * (kHeads * kTileKeys * 2u)));
            qsli_copy_l0c2ub_bf16(
                ub_dst, acc, kTileKeys, kHeads, kTileKeys, kHeads, cur_sub != 0u);
            asc_sync_intra_arrive(PIPE_FIX, kSyncUbReady0 + static_cast<uint64_t>(ub_slot) + sub_off);
            if (it + 2u < n_tiles) {
                asc_sync_notify(PIPE_FIX, PIPE_M, ev_f);
            }
        }
        asc_sync_pipe(PIPE_ALL);
    }
    rendezvous();
#endif  // __DAV_C310_CUBE__ (Path 3)

#ifdef __DAV_C310_VEC__
    (void)q; (void)descale_q; (void)ws_fast_s1;
    (void)ws_union_bm; (void)ws_union_blks; (void)ws_union_masks;
    (void)ws_union_k_fp4; (void)ws_union_k_sc; (void)ws_union_s1;
    constexpr auto st_lv = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;

    // Path 3 Stage 1 per-AIV UB map (123,648 B = 120.75 KiB / 192 KiB; all 256B-aligned, zero aliasing).
    // [0 .. 16,384) is written directly by AIC FixPipe `copy_matrix_cc_to_ub`!
    auto* qk_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 0u);          // 16,384 B (2 x 8,192 B)
    auto* bt_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 16384u);         // 8,192 B (<=2048 pages)
    auto* cand_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 24576u);       // 8,192 B (<=2048 blks)
    auto* w_f32_ub = reinterpret_cast<__ubuf__ float*>(ub + 32768u);        // 256 B
    auto* w_bf16_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(ub + 33024u);  // 256 B
    auto* k_gath_base = ub + 33280u;                                        // 16,384 B (2 x 8,192 B)
    auto* sc_gath_base = ub + 49664u;                                       // 1,024 B (2 x 512 B)
    auto* blk_vcnt_ring = reinterpret_cast<__ubuf__ int32_t*>(ub + 51712u); // 1,024 B (4 x 256 B)
    auto* blk_base_ring = reinterpret_cast<__ubuf__ int32_t*>(ub + 52736u); // 1,024 B (4 x 256 B)
    auto* my_keys_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 53760u);   // 8,192 B (<=4096 u16)
    auto* my_idxs_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 61952u);    // 16,384 B (<=4096 i32)
    auto* s1_hist_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 78336u);   // 512 B
    auto* s1_gt_pos_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 78848u); // 8,448 B (4096+128 u16)
    auto* s1_eq_pos_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 87296u); // 8,448 B (4096+128 u16)
    auto* s1_eq_val_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 95744u);  // 16,384 B
    auto* s1_win_eq_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 112128u);// 8,448 B (4096+128 u16)
    auto* s1_out_keys = reinterpret_cast<__ubuf__ uint16_t*>(ub + 120576u); // 1,024 B
    auto* s1_out_idxs = reinterpret_cast<__ubuf__ int32_t*>(ub + 121600u);  // 2,048 B

    auto ev_ring4 = [](uint32_t s4) __aicore__ -> event_t {
        switch (s4 & 3u) {
            case 0u: return EVENT_ID4;
            case 1u: return EVENT_ID5;
            case 2u: return EVENT_ID6;
            default: return EVENT_ID7;
        }
    };

    uint32_t prev_b_id = ~0u;
    uint32_t prev_bt_pages = 0u;
    const uint32_t min_pad = (topk + 255u) & ~255u;
    const uint64_t my_ws_idx = static_cast<uint64_t>(blk) * 2ull + static_cast<uint64_t>(sub);

    for (uint32_t w_idx = w_beg; w_idx < w_beg + w_cnt; ++w_idx) {
        const uint32_t t = w_idx / S;
        const uint32_t s = w_idx - t * S;
        const uint64_t half_shard_id = static_cast<uint64_t>(w_idx) * 2ull + static_cast<uint64_t>(sub);

        uint32_t b_id = 0u;
        int64_t eff_t = 0;
        uint32_t cand_len = 0u;
        compute_token_bounds(
            t, bs, max_cand_blocks, mode_flag,
            cu_seqlens_q, seqused_q, positions_or_seqk, candidate_block_lengths,
            b_id, eff_t, cand_len);

        const uint32_t base_b = cand_len / S;
        const uint32_t rem_b = cand_len - base_b * S;
        const uint32_t blk_beg = s * base_b + ((s < rem_b) ? s : rem_b);
        const uint32_t blk_cnt = base_b + ((s < rem_b) ? 1u : 0u);
        const uint32_t blk_end = blk_beg + blk_cnt;
        const uint32_t my_sub_tiles = half_shard_sub_tiles(blk_cnt, sub);
        if (my_sub_tiles == 0u) {
            continue;
        }
        const uint32_t pub_cnt = half_shard_pub_cnt(cand_len, S, s, sub, topk);

        uint32_t need_pages = static_cast<uint32_t>((eff_t + 127) / 128);
        if (need_pages > max_pages) need_pages = max_pages;
        if (need_pages == 0u) need_pages = 1u;
        if (b_id != prev_b_id || need_pages > prev_bt_pages) {
            const uint32_t bt_bytes = ((need_pages * 4u) + 31u) & ~31u;
            asc_copy_gm2ub_align(
                reinterpret_cast<__ubuf__ uint8_t*>(bt_ub),
                reinterpret_cast<__gm__ uint8_t*>(block_tables + static_cast<uint64_t>(b_id) * max_pages),
                bt_bytes);
            prev_b_id = b_id;
            prev_bt_pages = need_pages;
        }
        const uint32_t cand_dma_beg = blk_beg & ~7u;
        const uint32_t cand_bytes = (((blk_end - cand_dma_beg) * 4u) + 31u) & ~31u;
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t*>(cand_ub),
            reinterpret_cast<__gm__ uint8_t*>(
                candidate_block_indices + static_cast<uint64_t>(t) * max_cand_blocks + cand_dma_beg),
            cand_bytes);
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t*>(w_f32_ub),
            reinterpret_cast<__gm__ uint8_t*>(w + static_cast<uint64_t>(t) * kHeads),
            kHeads * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
        vf_cvt_w_f32_to_bf16(w_bf16_ub, w_f32_ub);
        asc_sync_pipe(PIPE_V);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);

        auto gather_and_pub_prologue_gen = [&](uint32_t sub_it) __aicore__ {
            const uint32_t sl = sub_it & 1u;
            const uint32_t s4 = sub_it & 3u;
            const event_t ev_g = sl ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_r = ev_ring4(s4);
            const uint32_t k_slot = gen_dbuf ? sl : 0u;
            const uint64_t dst_ws_idx = gen_dbuf
                ? (my_ws_idx * 2ull + static_cast<uint64_t>(k_slot))
                : my_ws_idx;
            __ubuf__ uint8_t* k_g = k_gath_base + sl * kTileFp4Bytes;
            __ubuf__ uint8_t* sc_g = sc_gath_base + sl * kTileScaleBytes;
            const uint32_t cpos_base = blk_beg + (sub_it * 2u + sub) * kTileCandBlocks;

            aiv_issue_gather_general_128(
                k_g, sc_g, blk_vcnt_ring + s4 * 64u, blk_base_ring + s4 * 64u,
                bt_ub, cand_ub, k, descale_k,
                cpos_base, blk_end, cand_dma_beg, eff_t, max_pages, max_idx_pages);
            asc_sync_notify(PIPE_S, PIPE_V, ev_r);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev_g);
            if (!gen_dbuf && sub_it >= 1u) {
                asc_sync_intra_wait(PIPE_MTE3, kSyncKConsumed);
            }
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev_g);
            asc_copy_ub2gm_align(
                ws_gen_k_fp4 + dst_ws_idx * kTileFp4Bytes, k_g,
                1u, kTileFp4Bytes, st_lv, kTileFp4Bytes, kTileFp4Bytes);
            asc_copy_ub2gm_align(
                ws_gen_k_sc + dst_ws_idx * kTileScaleBytes, sc_g,
                1u, kTileScaleBytes, st_lv, kTileScaleBytes, kTileScaleBytes);
            asc_sync_intra_arrive(PIPE_MTE3, kSyncKReady0 + static_cast<uint64_t>(k_slot));
            if (sub_it + 2u < my_sub_tiles) {
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev_g);
                asc_sync_notify(PIPE_MTE3, PIPE_V, ev_g);
            }
        };

        gather_and_pub_prologue_gen(0u);
        if (my_sub_tiles > 1u) {
            gather_and_pub_prologue_gen(1u);
        }

        // Decoupled main loop: MTE2 gather -> direct MTE3 publish overlapped with PIPE_V vf_reduce!
        for (uint32_t sub_it = 0u; sub_it < my_sub_tiles; ++sub_it) {
            const uint32_t ub_slot = sub_it & 1u;
            const uint32_t s4 = sub_it & 3u;
            const event_t ev_g = ub_slot ? EVENT_ID1 : EVENT_ID0;
            const event_t ev_w = ub_slot ? EVENT_ID3 : EVENT_ID2;
            const event_t ev_r = ev_ring4(s4);
            const uint32_t k_slot = gen_dbuf ? ub_slot : 0u;
            const uint64_t dst_ws_idx = gen_dbuf
                ? (my_ws_idx * 2ull + static_cast<uint64_t>(k_slot))
                : my_ws_idx;

            if (sub_it + 2u < my_sub_tiles) {
                const uint32_t next_it = sub_it + 2u;
                const uint32_t ns4 = next_it & 3u;
                const event_t ev_nr = ev_ring4(ns4);
                __ubuf__ uint8_t* k_g = k_gath_base + ub_slot * kTileFp4Bytes;
                __ubuf__ uint8_t* sc_g = sc_gath_base + ub_slot * kTileScaleBytes;
                const uint32_t cpos_base = blk_beg + (next_it * 2u + sub) * kTileCandBlocks;

                if (next_it >= 4u) {
                    asc_sync_wait(PIPE_V, PIPE_S, ev_nr);
                }
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev_g);
                asc_sync_wait(PIPE_MTE3, PIPE_V, ev_g);
                aiv_issue_gather_general_128(
                    k_g, sc_g, blk_vcnt_ring + ns4 * 64u, blk_base_ring + ns4 * 64u,
                    bt_ub, cand_ub, k, descale_k,
                    cpos_base, blk_end, cand_dma_beg, eff_t, max_pages, max_idx_pages);
                asc_sync_notify(PIPE_S, PIPE_V, ev_nr);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev_g);
            }

            asc_sync_intra_wait(PIPE_V, kSyncUbReady0 + static_cast<uint64_t>(ub_slot));
            if (sub_it + 2u < my_sub_tiles) {
                __ubuf__ uint8_t* k_g = k_gath_base + ub_slot * kTileFp4Bytes;
                __ubuf__ uint8_t* sc_g = sc_gath_base + ub_slot * kTileScaleBytes;
                if (gen_dbuf) {
                    // Receiving UbReady[ub_slot] for `sub_it` proves AIC finished reading ws_gen_k[ub_slot]!
                    asc_sync_notify(PIPE_V, PIPE_MTE3, ev_w);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, ev_w);
                } else {
                    asc_sync_intra_wait(PIPE_MTE3, kSyncKConsumed);
                }
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev_g);
                asc_copy_ub2gm_align(
                    ws_gen_k_fp4 + dst_ws_idx * kTileFp4Bytes, k_g,
                    1u, kTileFp4Bytes, st_lv, kTileFp4Bytes, kTileFp4Bytes);
                asc_copy_ub2gm_align(
                    ws_gen_k_sc + dst_ws_idx * kTileScaleBytes, sc_g,
                    1u, kTileScaleBytes, st_lv, kTileScaleBytes, kTileScaleBytes);
                asc_sync_intra_arrive(PIPE_MTE3, kSyncKReady0 + static_cast<uint64_t>(k_slot));
                if (sub_it + 4u < my_sub_tiles) {
                    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev_g);
                    asc_sync_notify(PIPE_MTE3, PIPE_V, ev_g);
                }
            }
            asc_sync_wait(PIPE_S, PIPE_V, ev_r);
            vf_reduce_128_general(
                my_keys_ub, my_idxs_ub,
                qk_ub + ub_slot * (kHeads * kTileKeys),
                w_bf16_ub,
                blk_vcnt_ring + s4 * 64u,
                blk_base_ring + s4 * 64u,
                sub_it);
            if (sub_it + 4u < my_sub_tiles) {
                asc_sync_notify(PIPE_V, PIPE_S, ev_r);
            }
            if (sub_it + 2u < my_sub_tiles) {
                asc_sync_intra_arrive(PIPE_V, kSyncUbFree0 + static_cast<uint64_t>(ub_slot));
            }
        }

        if (pub_cnt == 0u) {
            asc_sync_pipe(PIPE_ALL);
            continue;
        }

        const uint32_t my_keys_cnt = my_sub_tiles * kTileKeys;
        __ubuf__ uint16_t* pub_keys = s1_out_keys;
        __ubuf__ int32_t* pub_idxs = s1_out_idxs;
        if (my_keys_cnt <= topk) {
            pub_keys = my_keys_ub;
            pub_idxs = my_idxs_ub;
        } else {
            uint32_t n_pad = (my_keys_cnt + 255u) & ~255u;
            if (n_pad < min_pad) n_pad = min_pad;
            asc_sync_pipe(PIPE_V);
            vf_pad_keys_idxs_128(my_keys_ub, my_idxs_ub, my_sub_tiles, n_pad);
            asc_sync_pipe(PIPE_V);
            radix_topk_exact<true>(
                s1_out_keys, s1_out_idxs, my_keys_ub, my_idxs_ub,
                n_pad, topk, s1_hist_ub, s1_gt_pos_ub, s1_eq_pos_ub, s1_eq_val_ub, s1_win_eq_ub);
        }

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(ws_gen_shard_keys + half_shard_id * kMaxTopk),
            reinterpret_cast<__ubuf__ uint8_t*>(pub_keys),
            1u, pub_cnt * 2u, st_lv, pub_cnt * 2u, pub_cnt * 2u);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(ws_gen_shard_idxs + half_shard_id * kMaxTopk),
            reinterpret_cast<__ubuf__ uint8_t*>(pub_idxs),
            1u, pub_cnt * 4u, st_lv, pub_cnt * 4u, pub_cnt * 4u);
        asc_sync_pipe(PIPE_ALL);
    }

    // ==================== Inter-AIV Barrier (Flag 9) -> Stage 2: Exact-Count Final Merge ====================
    asc_sync_pipe(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, kSyncInterAivBarrier);
    asc_sync_inter_wait(PIPE_MTE2, kSyncInterAivBarrier);

    // General Stage 2 per-AIV UB map (134,400 B = 131.25 KiB / 192 KiB; all 256B-aligned).
    if (pid < T) {
        auto* m_keys_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 0u);          // 16,384 B (<=8192 u16)
        auto* m_idxs_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 16384u);       // 32,768 B (<=8192 i32)
        auto* s2_hist_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 49152u);     // 512 B
        auto* s2_gt_pos_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 49664u);   // 16,640 B (8192+128 u16)
        auto* s2_eq_pos_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 66304u);   // 16,640 B (8192+128 u16)
        auto* s2_eq_val_ub = reinterpret_cast<__ubuf__ int32_t*>(ub + 82944u);    // 32,768 B
        auto* s2_win_eq_ub = reinterpret_cast<__ubuf__ uint16_t*>(ub + 115712u);  // 16,640 B (8192+128 u16)
        auto* s2_out_idxs = reinterpret_cast<__ubuf__ int32_t*>(ub + 132352u);    // 2,048 B

        uint32_t b_id = 0u;
        int64_t eff_t = 0;
        uint32_t cand_len = 0u;
        compute_token_bounds(
            pid, bs, max_cand_blocks, mode_flag,
            cu_seqlens_q, seqused_q, positions_or_seqk, candidate_block_lengths,
            b_id, eff_t, cand_len);
        (void)b_id;

        if (cand_len == 0u || eff_t <= 0) {
            vf_fill_neg1_512(s2_out_idxs);
        } else {
            const uint32_t n_half_shards = 2u * S;
            const uint64_t hs_base = static_cast<uint64_t>(pid) * static_cast<uint64_t>(n_half_shards);
            uint32_t sum_cnt = 0u;
            for (uint32_t s = 0u; s < S; ++s) {
                for (uint32_t su = 0u; su < 2u; ++su) {
                    const uint32_t c = half_shard_pub_cnt(cand_len, S, s, su, topk);
                    if (c == 0u) continue;
                    const uint64_t hs_id = hs_base + static_cast<uint64_t>(s) * 2ull + static_cast<uint64_t>(su);
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ uint8_t*>(m_keys_ub + sum_cnt),
                        reinterpret_cast<__gm__ uint8_t*>(ws_gen_shard_keys + hs_id * kMaxTopk),
                        c * 2u);
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ uint8_t*>(m_idxs_ub + sum_cnt),
                        reinterpret_cast<__gm__ uint8_t*>(ws_gen_shard_idxs + hs_id * kMaxTopk),
                        c * 4u);
                    sum_cnt += c;
                }
            }
            if (sum_cnt == 0u) {
                vf_fill_neg1_512(s2_out_idxs);
            } else {
                uint32_t n_merge = (sum_cnt + 255u) & ~255u;
                if (n_merge < min_pad) n_merge = min_pad;
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (sum_cnt < n_merge) {
                    vf_pad_tail_zero_neg1(m_keys_ub, m_idxs_ub, sum_cnt, n_merge);
                    asc_sync_pipe(PIPE_V);
                }
                radix_topk_exact<false>(
                    nullptr, s2_out_idxs, m_keys_ub, m_idxs_ub,
                    n_merge, topk, s2_hist_ub, s2_gt_pos_ub, s2_eq_pos_ub, s2_eq_val_ub, s2_win_eq_ub);
                asc_sync_pipe(PIPE_V);
                vf_bitonic_sort_u32_512(s2_out_idxs);
            }
        }

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const uint32_t out_bytes = topk * static_cast<uint32_t>(sizeof(int32_t));
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(out_indices + static_cast<uint64_t>(pid) * topk),
            reinterpret_cast<__ubuf__ uint8_t*>(s2_out_idxs),
            out_bytes);
    }

    rendezvous();
#endif  // __DAV_C310_VEC__
}

}  // namespace dsv41_qsli_op
