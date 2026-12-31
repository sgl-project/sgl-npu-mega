// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_DSPARK_DRAFT_TAIL_TILING_H
#define DSV41_DSPARK_DRAFT_TAIL_TILING_H

#include <cstddef>
#include <cstdint>

namespace ag_epilogue {

constexpr unsigned kWorkers = 32u;          // 32 AIC + 64 AIV (__mix__(1, 2))
constexpr unsigned kAivCount = 64u;
constexpr unsigned kDim = 5120u;

// Exact DirectReduce / UB_MEM window constants (shared across all MTE collectives)
constexpr unsigned kWorld = 8u;
constexpr unsigned kLanes = 16u;
constexpr unsigned kSlotWords = 8u;                        // 32B DMA granule per rank
constexpr unsigned kTableWords = kWorld * kSlotWords;      // 64 uint32 = 256B per bank/lane
constexpr unsigned kFlagsWords = 2u * kLanes * kTableWords;// 2048 uint32 = 8,192B flag region
constexpr unsigned kSliceWords = (9u * 5120u) / kLanes;    // 2880 uint32 = 11,520B/lane/bank

// Unified Persistent Workspace Layout (all offsets 512B-aligned):
constexpr uint64_t EPI_WS_HEAD_SSQ   = 0ull;
constexpr uint64_t EPI_WS_X_HEAD     = 32ull * 1024ull;
constexpr uint64_t EPI_WS_SCORES     = 256ull * 1024ull;
constexpr uint64_t EPI_WS_PART_VAL   = 768ull * 1024ull;
constexpr uint64_t EPI_WS_PART_IDX   = 848ull * 1024ull;
constexpr uint64_t EPI_WS_CAND_BLK   = 928ull * 1024ull;
constexpr uint64_t EPI_WS_A_MX8      = 960ull * 1024ull;
constexpr uint64_t EPI_WS_SA_MX8     = 1056ull * 1024ull;
constexpr uint64_t EPI_WS_CTRL       = 1088ull * 1024ull;
constexpr uint64_t EPI_WS_MARKOV_BUF = 1120ull * 1024ull;
constexpr uint64_t EPI_WS_MARKOV_SC  = 1152ull * 1024ull;
constexpr uint64_t EPI_WS_DRAFT_LGT  = 1280ull * 1024ull;
// Multi-batch Draft Tail (2 <= bs <= 8, steps <= 8, T = bs * steps <= 40) disjoint workspace offsets (< 4.5 MiB)
constexpr uint64_t MB_WS_SSQ         = 0ull;                 // 40 * 512 * 4 = 81,920 B (<= 96 KiB)
constexpr uint64_t MB_WS_A_MX        = 96ull * 1024ull;      // 3 * 20 * 4096 = 245,760 B (<= 256 KiB)
constexpr uint64_t MB_WS_SA_MX       = 352ull * 1024ull;     // 3 * 20 * 128 = 7,680 B (<= 32 KiB)
constexpr uint64_t MB_WS_MARKOV_BUF  = 384ull * 1024ull;     // [2][8][64][8] f32 = 32 KiB + [2][16][256] bf16 = 16 KiB
constexpr uint64_t MB_WS_MARKOV_SC   = 448ull * 1024ull;     // [2][8][16384] f32 = 1.0 MiB
constexpr uint64_t MB_WS_DRAFT_LGT   = 1536ull * 1024ull;    // [40][16384] f32 = 2.5 MiB (ends at 4.0 MiB)
constexpr uint64_t EPI_WS_BYTES      = 4608ull * 1024ull;    // 4.5 MiB

// Multi-Batch MXFP4 Draft Tail (1 <= bs <= 8, 1 <= steps <= 8, T = bs * steps <= 64, N <= 16384)
constexpr uint64_t MX4_MB_WS_SSQ         = 0ull;
constexpr uint64_t MX4_MB_WS_A           = 128ull * 1024ull;
constexpr uint64_t MX4_MB_WS_SA          = 288ull * 1024ull;
constexpr uint64_t MX4_MB_WS_X_BF16      = 300ull * 1024ull;
constexpr uint64_t MX4_MB_WS_MARKOV_BUF  = 940ull * 1024ull;
constexpr uint64_t MX4_MB_WS_MARKOV_SC   = 1024ull * 1024ull;
constexpr uint64_t MX4_MB_WS_LGT_BF16    = 2048ull * 1024ull;
constexpr uint64_t MX4_MB_WS_END         = 4096ull * 1024ull;

static_assert((MX4_MB_WS_A & 511ull) == 0ull, "MX4_MB_WS_A alignment");
static_assert((MX4_MB_WS_SA & 511ull) == 0ull, "MX4_MB_WS_SA alignment");
static_assert((MX4_MB_WS_X_BF16 & 511ull) == 0ull, "MX4_MB_WS_X_BF16 alignment");
static_assert((MX4_MB_WS_MARKOV_BUF & 511ull) == 0ull, "MX4_MB_WS_MARKOV_BUF alignment");
static_assert((MX4_MB_WS_MARKOV_SC & 511ull) == 0ull, "MX4_MB_WS_MARKOV_SC alignment");
static_assert((MX4_MB_WS_LGT_BF16 & 511ull) == 0ull, "MX4_MB_WS_LGT_BF16 alignment");
static_assert(MX4_MB_WS_MARKOV_BUF + 53248ull <= MX4_MB_WS_MARKOV_SC, "MX4_MB_WS_MARKOV_BUF overlap");
static_assert(MX4_MB_WS_END <= EPI_WS_BYTES, "MX4_MB workspace must fit inside EPI_WS_BYTES");

constexpr uint32_t MX4_FLAG_EMBED_FP32          = 1u << 16;
constexpr uint32_t MX4_FLAG_NORM_BF16           = 1u << 17;
constexpr uint32_t MX4_FLAG_TOP16               = 1u << 18;
constexpr uint32_t MX4_FLAG_ANCHOR_STRIDE_STEPS = 1u << 20;
constexpr uint32_t MX4_FLAG_ANCHOR_I32          = 1u << 21;


}  // namespace ag_epilogue

#endif  // DSV41_DSPARK_DRAFT_TAIL_TILING_H
