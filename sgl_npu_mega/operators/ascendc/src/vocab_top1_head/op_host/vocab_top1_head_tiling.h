// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_VOCAB_TOP1_HEAD_TILING_H
#define DSV41_VOCAB_TOP1_HEAD_TILING_H

#include <cstddef>
#include <cstdint>

namespace ag_vocab {

constexpr uint32_t kWorkers = 32u;
constexpr uint32_t kHiddenDim = 5120u;

// Workspace layout (1.125 MiB total)
constexpr uint64_t TOP1_WS_X_PAD    = 0;
constexpr uint64_t TOP1_WS_SCORES   = 256 * 1024;  // 32 blocks * 4 slots * 16 * 64 * 4 B = 512 KiB
constexpr uint64_t TOP1_WS_PART_VAL = 768 * 1024;  // 9 * 64 * 128 B = 72 KiB
constexpr uint64_t TOP1_WS_PART_IDX = 848 * 1024;  // 9 * 64 * 128 B = 72 KiB
constexpr uint64_t TOP1_WS_CAND_BLK = 928 * 1024;  // 32 blocks * 256 B = 8 KiB (all B Top-2 idx+val)
constexpr uint64_t TOP1_WS_A_MX8    = 960 * 1024;  // 20 * 4096 B = 80 KiB
constexpr uint64_t TOP1_WS_SA_MX8   = 1056 * 1024; // 20 * 128 B = 2.5 KiB
constexpr uint64_t TOP1_WS_BYTES    = 1152 * 1024; // 1.125 MiB

constexpr uint64_t MX4_MB_WS_A        = 0ull;
constexpr uint64_t MX4_MB_WS_SA       = 163840ull;
constexpr uint64_t MX4_MB_WS_X_BF16   = 174080ull;
constexpr uint64_t MX4_MB_WS_CAND_BLK = 829440ull;
constexpr uint64_t MX4_MB_WS_SHARED   = 894976ull;
constexpr uint64_t MX4_MB_WS_BYTES    = TOP1_WS_BYTES; // 1,179,648 B (1.125 MiB; peak live 1,157,120 B)

static_assert((MX4_MB_WS_SA & 511ull) == 0ull, "MX4_MB_WS_SA must be 512B aligned");
static_assert((MX4_MB_WS_X_BF16 & 511ull) == 0ull, "MX4_MB_WS_X_BF16 must be 512B aligned");
static_assert((MX4_MB_WS_CAND_BLK & 511ull) == 0ull, "MX4_MB_WS_CAND_BLK must be 512B aligned");
static_assert((MX4_MB_WS_SHARED & 511ull) == 0ull, "MX4_MB_WS_SHARED must be 512B aligned");
static_assert(MX4_MB_WS_SHARED + 32ull * 2ull * 16ull * 64ull * 4ull <= MX4_MB_WS_BYTES,
              "MX4_MB workspace must fit inside MX4_MB_WS_BYTES");

// Exact UB_MEM window constants (shared with sharded_embed_comm & dspark_draft_tail)
constexpr unsigned MX4_MTE_WORLD       = 8u;
constexpr unsigned MX4_MTE_LANES       = 16u;
constexpr unsigned MX4_MTE_SLOT_WORDS  = 8u;                                   // 32B DMA granule per rank
constexpr unsigned MX4_MTE_TABLE_WORDS = MX4_MTE_WORLD * MX4_MTE_SLOT_WORDS;   // 64 uint32 = 256B per bank/lane
constexpr unsigned MX4_MTE_FLAGS_WORDS = 2u * MX4_MTE_LANES * MX4_MTE_TABLE_WORDS; // 2048 uint32 = 8,192B
constexpr unsigned MX4_MTE_SLICE_WORDS = (9u * 5120u) / MX4_MTE_LANES;         // 2880 uint32 = 11,520B/lane/bank

constexpr uint64_t PAIR_WS_XS    = 0;
constexpr uint64_t PAIR_WS_ACC   = 12 * 1024 * 1024;
constexpr uint64_t PAIR_WS_BYTES = 16 * 1024 * 1024; // 16 MiB


}  // namespace ag_vocab

#endif  // DSV41_VOCAB_TOP1_HEAD_TILING_H
