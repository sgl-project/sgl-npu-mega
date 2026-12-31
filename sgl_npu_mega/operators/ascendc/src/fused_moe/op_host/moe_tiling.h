// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_FUSED_MOE_TILING_H
#define DSV41_FUSED_MOE_TILING_H

#include <cstddef>
#include <cstdint>

#ifndef V41_MTE_BLOCKS
#define V41_MTE_BLOCKS 16
#endif
#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608
#endif
#ifndef V41_MTE_BANKS
#define V41_MTE_BANKS 1
#endif

namespace tpot_mte {

constexpr uint32_t kBanks = V41_MTE_BANKS;
static_assert(kBanks == 1 || kBanks == 2);
constexpr uint32_t kWorld = 8;
constexpr uint32_t kBlocks = V41_MTE_BLOCKS;
constexpr uint32_t kPollLimit = V41_MTE_POLL_LIMIT;
static_assert(kPollLimit > 0 && kPollLimit < 0x80000000U);
constexpr uint32_t kRow = 5120;
constexpr uint32_t kRows = 9;
constexpr uint32_t kFlagWords = 8;  // one 32-byte DMA granule per writer
constexpr uint32_t kGroup = kWorld * kFlagWords;
constexpr uint32_t kFlags = 2 * kBlocks * kGroup;
constexpr uint32_t kSlice = kRow * kRows / kBlocks;
constexpr uint32_t kBytes = (kFlags + kBanks * kRow * kRows) * sizeof(uint32_t);
static_assert(kBlocks >= 16 && kBlocks <= 64 && kRow % (8 * kBlocks) == 0);

constexpr uint32_t kLanes64 = 64u;
constexpr uint32_t kFlagWords64 = 8u;
constexpr uint32_t kGroup64 = kWorld * kFlagWords64;            // 64 words
constexpr uint32_t kFlagsWords64 = 2u * kLanes64 * kGroup64;    // 8,192 words (32 KiB)

// `tpot_mte_rs7_ag1` Phase-A + Self-State (`[384 KiB .. 2.131 MiB)`):
constexpr uint32_t kSelfBaseRs64 = 98304u;                      // 384 KiB
constexpr uint32_t kSelfWordsRs64 = kLanes64 * kFlagWords64;    // 512 words (2 KiB)
constexpr uint32_t kFlagsWordsRsA = 2u * 8u * kGroup64;         // 1,024 words (4 KiB)
constexpr uint32_t kZeroWordsRsA = kSelfWordsRs64 + kFlagsWordsRsA; // 1,536 words (6 KiB)

// `tpot_mte_fast64` (`[2.1875 MiB .. 2.469 MiB)`):
constexpr uint32_t kBaseWordsFast64 = 573440u;
constexpr uint32_t kSliceWordsFast64 = 512u;
constexpr uint32_t kEndWordsFast64 = kBaseWordsFast64 + kFlagsWords64 + 2u * kLanes64 * kSliceWordsFast64; // 647,168

// `tpot_mte_rs7_ag1` Phase-B (`[2.469 MiB .. 2.53125 MiB)`):
constexpr uint32_t kInboxBaseRsB = kEndWordsFast64;             // 647,168
constexpr uint32_t kFlagsWordsRsB = kFlagsWords64;              // 8,192 words (32 KiB)
constexpr uint32_t kPayloadWordsRsB = 2u * 8u * 512u;           // 8,192 words (32 KiB)
constexpr uint64_t kEndBytesAll64 =
    uint64_t(kInboxBaseRsB + kFlagsWordsRsB + kPayloadWordsRsB) * sizeof(uint32_t); // 2,654,208 B (2.53125 MiB)

// `tpot_mte64` Multi-Batch 64-AIV Direct RS+AG BF16 AllReduce (`[3.0 MiB .. 4.443 MiB)`):
constexpr uint32_t kMb64BaseWords  = 786432u;                   // 3.0 MiB
constexpr uint32_t kMb64FlagsWords = kSelfWordsRs64 + kFlagsWordsRsA + kFlagsWords64; // 9,728 words (38 KiB)
constexpr uint32_t kMb64SliceWords = 2560u;                     // 10 KiB per lane per bank (64*80 BF16)
constexpr uint64_t kMb64EndBytes =
    uint64_t(kMb64BaseWords + kMb64FlagsWords + 2u * (kLanes64 + 8u) * kMb64SliceWords) * sizeof(uint32_t); // 4,659,200 B

}  // namespace tpot_mte

constexpr unsigned Workers = 32u;

namespace moe_tiling {

constexpr uint32_t kBlockDim = Workers;
constexpr uint32_t kExpectedRows = 6u;
constexpr uint32_t kWorld = tpot_mte::kWorld;
constexpr uint32_t kPtrCount = 39u;

struct MoeTilingData {
    uint32_t block_dim;
    uint32_t rows;
    uint32_t rank;
};

inline int compute_moe_tiling(
        void** ptr, unsigned rows, unsigned rank, float temp, MoeTilingData& tiling) {
    if (rows != kExpectedRows || rank >= kWorld || !ptr || !(temp > 0.f)) return -1;
    for (unsigned i = 0; i < kPtrCount; ++i) {
        uintptr_t a = reinterpret_cast<uintptr_t>(ptr[i]);
        unsigned align = (i == 2u || i == 14u) ? 63u : 31u;
        if (!a || (a & align)) return -1;
    }
    tiling.block_dim = kBlockDim;
    tiling.rows = rows;
    tiling.rank = rank;
    return 0;
}

}  // namespace moe_tiling

#endif  // DSV41_FUSED_MOE_TILING_H
