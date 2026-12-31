// SPDX-License-Identifier: Apache-2.0
// Ascend 950DT (dav-3510) Disjoint RING=4 0xFFFF Data-In-Band Sentinel Direct PUSH
// UB_MEM window layout & SIMD helpers shared by:
//   - moe_host.cpp (v41_init pre-fill & checkStream diagnostics)
//   - attn_common.h / draft_ffn_kernel.h (16-lane SB Attn & Draft FFN AllReduce)
//   - moe_kernel.h (64-lane SB MoE AllReduce)
//   - mte64_common.h (64-lane MB Attn & MoE AllReduce, BS=2/4/8 rows <= 48)
//   - quant_lightning_indexer_kernel.h (TP8 S/8 sequence-sharded Indexer AllGather)
//
// Occupies [16.0 MiB .. 54.01 MiB) inside the 512 MiB HCCL UB_MEM symmetric window,
// completely disjoint from legacy tpot_mte [0..2.54 MiB) and tpot_mte64 [3.0..4.45 MiB).
#pragma once

#include <cstdint>
#if defined(__CCE_AICORE__) && !defined(V41_AG_CPU_SIM) && !defined(V41_AG_HOST_ONLY)
#include "c_api/asc_simd.h"
#endif

namespace dsv41_sent {

constexpr uint32_t kWorld         = 8u;
constexpr uint32_t kRing          = 4u;
constexpr uint32_t kSelfSlotWords = 8u; // 32 B per lane

// 1. SB Attn + Draft FFN domain [16.0 MiB .. 18.5 MiB):
//    16 lanes x 8 peers x 1,920 BF16 (960 u32 = 3,840 B, covers rows <= 6 x 320 cols) x RING=4
//    Exact 3,840 B = 15 x 256 B stride gives 100% contiguous 2-DMA poll & 2-DMA re-arm at rows == 6!
namespace sb_attn {
constexpr uint32_t kBaseWords    = 4194304u; // 16.0 MiB
constexpr uint32_t kLanes        = 16u;
constexpr uint32_t kSelfWords    = 1024u;    // 4 KiB self-epoch/status table (zeroed)
constexpr uint32_t kPayloadBase  = kBaseWords + kSelfWords;
constexpr uint32_t kSliceWords   = 960u;     // 1,920 BF16 = 3,840 B (exact 256B multiple)
constexpr uint32_t kSliceBytes   = kSliceWords * 4u;
constexpr uint32_t kLaneWords    = kWorld * kSliceWords; // 7,680 words (30 KiB)
constexpr uint32_t kBankWords    = kLanes * kLaneWords;  // 122,880 words (480 KiB)
constexpr uint32_t kPayloadWords = kRing * kBankWords;   // 491,520 words (1,920 KiB)
constexpr uint32_t kEndWords     = kPayloadBase + kPayloadWords;
static_assert(kEndWords <= 4980736u, "sb_attn must fit in [16.0 MiB .. 19.0 MiB)");
} // namespace sb_attn

// 2. SB MoE domain [19.0 MiB .. 21.5 MiB):
//    64 lanes x 8 peers x 480 BF16 (240 u32 = 960 B, covers rows <= 6 x 80 cols) x RING=4
namespace sb_moe {
constexpr uint32_t kBaseWords    = 4980736u; // 19.0 MiB
constexpr uint32_t kLanes        = 64u;
constexpr uint32_t kSelfWords    = 1024u;    // 4 KiB self-epoch/status table (zeroed)
constexpr uint32_t kPayloadBase  = kBaseWords + kSelfWords;
constexpr uint32_t kSliceWords   = 240u;     // 480 BF16 = 960 B
constexpr uint32_t kSliceBytes   = kSliceWords * 4u;
constexpr uint32_t kLaneWords    = kWorld * kSliceWords; // 1,920 words (7,680 B)
constexpr uint32_t kBankWords    = kLanes * kLaneWords;  // 122,880 words (480 KiB)
constexpr uint32_t kPayloadWords = kRing * kBankWords;   // 491,520 words (1,920 KiB)
constexpr uint32_t kEndWords     = kPayloadBase + kPayloadWords;
static_assert(kEndWords <= 5636096u, "sb_moe must fit in [19.0 MiB .. 21.5 MiB)");
} // namespace sb_moe

// 3. MB64 1-Hop A2A domain [21.5 MiB .. 32.0 MiB):
//    64 lanes x 8 peers x 2,560 BF16 (1,280 u32 = 5,120 B, covers rows <= 24 BS=2/4) x RING=4
namespace mb64 {
constexpr uint32_t kBaseWords    = 5636096u; // 21.5 MiB
constexpr uint32_t kLanes        = 64u;
constexpr uint32_t kSelfWords    = 1024u;    // 4 KiB self-epoch/status table (zeroed)
constexpr uint32_t kPayloadBase  = kBaseWords + kSelfWords;
constexpr uint32_t kSliceBf16    = 2560u;    // 2 quarters x 1,280 BF16 = 5,120 B (256B aligned)
constexpr uint32_t kSliceWords   = 1280u;    // 5,120 B
constexpr uint32_t kSliceBytes   = kSliceWords * 4u;
constexpr uint32_t kLaneWords    = kWorld * kSliceWords; // 10,240 words (40 KiB)
constexpr uint32_t kBankWords    = kLanes * kLaneWords;  // 655,360 words (2.50 MiB)
constexpr uint32_t kPayloadWords = kRing * kBankWords;   // 2,621,440 words (10.0 MiB)
constexpr uint32_t kEndWords     = kPayloadBase + kPayloadWords;
static_assert(kEndWords <= 8388608u, "mb64 must fit in [21.5 MiB .. 32.0 MiB)");
} // namespace mb64

// 3b. MB64 2-Hop RS+AG domain [32.0 MiB .. 37.5 MiB):
//     Covers 24 < rows <= 64 (BS=8 rows=48, Draft rows=40, Prefill rows=64) with 3.7x less HCCS
//     wire traffic than 1-Hop A2A and 2 RTTs instead of 4 RTTs (zero remote flags, zero DSB_DDR).
//     RS inbox: RING=4 x 8 c8 groups x 8 peers x 10,240 B (2.50 MiB)
//     AG inbox: RING=4 x 64 lanes x 10,240 B contiguous 8*sub (2.50 MiB)
namespace mb64_rsag {
constexpr uint32_t kBaseWords      = 8388608u; // 32.0 MiB
constexpr uint32_t kLanes          = 64u;
constexpr uint32_t kSelfWords      = 1024u;    // 4 KiB self-epoch/status table (zeroed)
constexpr uint32_t kRsPayloadBase  = kBaseWords + kSelfWords;
constexpr uint32_t kRsPeerWords    = 2560u;    // 5,120 BF16 = 10,240 B (up to 4 quarters)
constexpr uint32_t kRsPeerBytes    = kRsPeerWords * 4u;
constexpr uint32_t kRsC8Words      = kWorld * kRsPeerWords; // 20,480 words (80 KiB)
constexpr uint32_t kRsBankWords    = 8u * kRsC8Words;       // 163,840 words (640 KiB)
constexpr uint32_t kRsPayloadWords = kRing * kRsBankWords;  // 655,360 words (2.50 MiB)
constexpr uint32_t kAgPayloadBase  = kRsPayloadBase + kRsPayloadWords;
constexpr uint32_t kAgLaneWords    = 2560u;    // 5,120 BF16 = 10,240 B contiguous
constexpr uint32_t kAgLaneBytes    = kAgLaneWords * 4u;
constexpr uint32_t kAgBankWords    = kLanes * kAgLaneWords; // 163,840 words (640 KiB)
constexpr uint32_t kAgPayloadWords = kRing * kAgBankWords;  // 655,360 words (2.50 MiB)
constexpr uint32_t kPayloadWords   = kRsPayloadWords + kAgPayloadWords; // 1,310,720 words (5.00 MiB)
constexpr uint32_t kEndWords       = kRsPayloadBase + kPayloadWords;
static_assert(kEndWords <= 9830400u, "mb64_rsag must fit in [32.0 MiB .. 37.5 MiB)");
} // namespace mb64_rsag

// 4. QLI TP8 S/8 domain [38.0 MiB .. 54.5 MiB):
//    64 lanes (T <= 64) x 8 peers x 8,192 B (2,048 u32) x RING=4
//    Packet layout (8,192 B, all sub-fields 256B-aligned for pure SIMD load/store):
//      [0..256)     : header (hdr[0]=loc_cnt, hdr[1]=bmax_cnt, rest 0)
//      [256..1280)  : 512 x u16 sortable scores (<= 0xFFFE)
//      [1280..2304) : 512 x u16 key offsets relative to the sender's first tile
//      [2304..6912) : optional <= 2,304 x u16 candidate block maxima
//    Keep the 8 KiB GM slot stride independent of the actual transfer size.
namespace qli_s8 {
constexpr uint32_t kBaseWords       = 9961472u; // 38.0 MiB
constexpr uint32_t kLanes           = 64u;
constexpr uint32_t kSelfWords       = 1024u;    // 4 KiB self-epoch/status table (zeroed)
constexpr uint32_t kPayloadBase     = kBaseWords + kSelfWords;
constexpr uint32_t kSliceWords      = 2048u;    // 8,192 B
constexpr uint32_t kSliceBytes      = kSliceWords * 4u;
constexpr uint32_t kMaxBmaxPerRank  = 2304u;    // 4,608 B -> 8 ranks cover 18,432 blocks (147,456 keys)
constexpr uint32_t kPktHdrBytes     = 256u;
constexpr uint32_t kPktScOff        = 256u;
constexpr uint32_t kPktIdxOff       = 1280u;
constexpr uint32_t kPktBmaxOff      = kPktIdxOff + 512u * sizeof(uint16_t);
constexpr uint32_t kPktNoBmaxBytes  = kPktBmaxOff;
static_assert(kPktBmaxOff % 256u == 0u && kPktBmaxOff + 2u * kMaxBmaxPerRank <= kSliceBytes);
constexpr uint32_t kLaneWords       = kWorld * kSliceWords; // 16,384 words (64 KiB)
constexpr uint32_t kBankWords       = kLanes * kLaneWords;  // 1,048,576 words (4.0 MiB)
constexpr uint32_t kPayloadWords    = kRing * kBankWords;   // 4,194,304 words (16.0 MiB)
constexpr uint32_t kEndWords        = kPayloadBase + kPayloadWords;
static_assert(kEndWords <= 14286848u, "qli_s8 must fit in [38.0 MiB .. 54.5 MiB)");
} // namespace qli_s8

constexpr uint64_t kSentEndBytes = uint64_t(qli_s8::kEndWords) * sizeof(uint32_t); // ~54.004 MiB

#if defined(__CCE_AICORE__) && !defined(V41_AG_CPU_SIM) && !defined(V41_AG_HOST_ONLY)

// Fill `vecs128 * 128` uint16_t elements (vecs128 * 256 B) with 0xFFFF.
__simd_vf__ inline void fill_ffff_u16_vf(__ubuf__ uint16_t* dst, uint16_t vecs128) {
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t ff = asc_duplicate_scalar(uint16_t(0xFFFFu), m16);
    for (uint16_t v = 0u; v < vecs128; ++v) {
        asc_storealign(dst + static_cast<unsigned>(v) * 128u, ff, m16);
    }
}

// Zero `vecs256 * 256` bytes in UB.
__simd_vf__ inline void zero_u8_256_vf(__ubuf__ uint8_t* dst, uint16_t vecs256) {
    vector_bool m8 = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t z = asc_duplicate_scalar(uint8_t(0u), m8);
    for (uint16_t v = 0u; v < vecs256; ++v) {
        asc_storealign(dst + static_cast<unsigned>(v) * 256u, z, m8);
    }
}

// Map every uint16_t word x -> (0x3F800000u | x) in [1.0f, 1.0078125f) and reduce max.
// `verdict[0] < 0x3F80FFFFu` <=> ZERO 0xFFFF sentinel words remain across all `vecs128 * 256 B`!
__simd_vf__ inline void check_max_u16_fp32_vf(
        __ubuf__ uint32_t* verdict, __ubuf__ uint32_t* buf32, uint16_t vecs128) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask16 = asc_duplicate_scalar(0xFFFFu, m32);
    vector_uint32_t exp1   = asc_duplicate_scalar(0x3F800000u, m32);
    vector_float acc = asc_duplicate_scalar(1.0f, m32);
    for (uint16_t v = 0u; v < vecs128; ++v) {
        vector_uint32_t w  = asc_loadalign(buf32 + static_cast<unsigned>(v) * 64u);
        vector_uint32_t lo = asc_or(asc_and(w, mask16, m32), exp1, m32);
        vector_uint32_t hi = asc_or(asc_shiftright_scalar(w, 16, m32), exp1, m32);
        vector_float mx = asc_max(reinterpret_cast<vector_float&>(lo),
                                  reinterpret_cast<vector_float&>(hi), m32);
        acc = asc_max(acc, mx, m32);
    }
    vector_float f_max = asc_reduce_max(acc, m32);
    asc_storealign(reinterpret_cast<__ubuf__ float*>(verdict), f_max, m32);
}

// Replace any exact 0xFFFF uint16_t (BF16 quiet -NaN) with 0x7FFF so valid sender payloads
// can never leave a false 0xFFFF sentinel word in a peer's inbox.
__simd_vf__ inline void sanitize_no_ffff_u16_vf(__ubuf__ uint32_t* buf32, uint16_t vecs128) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask16 = asc_duplicate_scalar(0xFFFFu, m32);
    vector_uint32_t repl16 = asc_duplicate_scalar(0x7FFFu, m32);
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

// Single-pass copy + sanitize (`0xFFFF -> 0x7FFF`) from `src32` to `dst32` across `vecs128 * 256 B`.
__simd_vf__ inline void copy_sanitize_no_ffff_u16_vf(
        __ubuf__ uint32_t* dst32, __ubuf__ uint32_t* src32, uint16_t vecs128) {
    vector_bool m32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t mask16 = asc_duplicate_scalar(0xFFFFu, m32);
    vector_uint32_t repl16 = asc_duplicate_scalar(0x7FFFu, m32);
    for (uint16_t v = 0u; v < vecs128; ++v) {
        vector_uint32_t w  = asc_loadalign(src32 + static_cast<unsigned>(v) * 64u);
        vector_uint32_t lo = asc_and(w, mask16, m32);
        vector_uint32_t hi = asc_shiftright_scalar(w, 16, m32);
        lo = asc_select(repl16, lo, asc_eq(reinterpret_cast<vector_int32_t&>(lo),
                                           reinterpret_cast<vector_int32_t&>(mask16), m32));
        hi = asc_select(repl16, hi, asc_eq(reinterpret_cast<vector_int32_t&>(hi),
                                           reinterpret_cast<vector_int32_t&>(mask16), m32));
        asc_storealign(dst32 + static_cast<unsigned>(v) * 64u,
                       asc_or(lo, asc_shiftleft_scalar(hi, 16, m32), m32), m32);
    }
}

#endif // __CCE_AICORE__ && !V41_AG_CPU_SIM && !V41_AG_HOST_ONLY

} // namespace dsv41_sent
