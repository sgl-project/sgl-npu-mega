// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_SHARDED_EMBED_COMM_TILING_H
#define DSV41_SHARDED_EMBED_COMM_TILING_H

#include <cstddef>
#include <cstdint>

namespace ag_comm {

// Exact window layout matching UB_MEM direct-reduce windows
constexpr unsigned kWorld = 8u;
constexpr unsigned kLanes = 16u;
constexpr unsigned kMte64Lanes = 64u;
constexpr unsigned kSlotWords = 8u;                              // 32B DMA granule per writer
constexpr unsigned kTableWords = kWorld * kSlotWords;            // 64 uint32 = 256B per bank per lane
constexpr unsigned kFlagsWords = 2u * kLanes * kTableWords;      // 2048 uint32 = 8,192B total flag region
constexpr unsigned kSliceWords = (9u * 5120u) / kLanes;          // 2880 uint32 = 11,520B per lane per bank
constexpr unsigned kSliceBytes = kSliceWords * sizeof(uint32_t); // 11,520B per lane per bank
constexpr unsigned kMaxBf16PerLane = kSliceBytes / sizeof(uint16_t);     // 5,760 BF16 elements/lane/wave
constexpr unsigned kMaxBlocks16PerLane = kMaxBf16PerLane / 16u;          // 360 32B-blocks/lane/wave
constexpr unsigned kWaveBf16Elems = kLanes * kMaxBf16PerLane;            // 92,160 BF16 = 184,320 B/wave
constexpr unsigned kWaveBlocks16 = kLanes * kMaxBlocks16PerLane;         // 5,760 32B-blocks/wave
constexpr unsigned kPeerStrideBf16 = kMaxBf16PerLane;                    // 5,760 BF16 = 11,520B (256B aligned!)
constexpr unsigned kTotalWindowBytes = (kFlagsWords + 2u * kLanes * kSliceWords) * sizeof(uint32_t); // 376,832 B

constexpr unsigned kMixWorkers = 32u; // 32 AIC + 64 AIV for fused Markov propose
constexpr unsigned kMarkovScratchBytes = 4096u;

static_assert((kPeerStrideBf16 * sizeof(uint16_t)) % 256u == 0u, "UB peer stride must be 256B aligned");
static_assert(kTotalWindowBytes == 376832u, "Window byte size must match comm/mte/layout.h (kBanks=2)");


}  // namespace ag_comm

#endif  // DSV41_SHARDED_EMBED_COMM_TILING_H
