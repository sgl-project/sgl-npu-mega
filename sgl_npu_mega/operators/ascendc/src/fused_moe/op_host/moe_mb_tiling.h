// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_FUSED_MOE_MB_TILING_H
#define DSV41_FUSED_MOE_MB_TILING_H

#include <cstddef>
#include <cstdint>

namespace moe_mb {

constexpr unsigned Workers = 32u;
constexpr unsigned D = 5120u;
constexpr unsigned H_LOCAL = 288u;
constexpr unsigned E_TARGET = 384u;
constexpr unsigned MAX_ROWS = 64u;
constexpr unsigned MAX_PAIRS = MAX_ROWS * 6u; // 384
constexpr unsigned MAX_TASKS = MAX_PAIRS;     // <= 384 (every task has 1..16 pairs)
constexpr unsigned TM = 16u;
constexpr unsigned TK = 256u;
constexpr unsigned AX = TM * TK;              // 4,096 B

// Wave-10B Single-Weight Hybrid W13 6-Way FP4 (reuses existing unused ws_a_task: 8.25 MiB <= 15 MiB Draft / 30 MiB Target)
constexpr unsigned kFlagW13HybridFp4   = (1u << 13);
constexpr unsigned kHybridFp4MaxM      = 5u;
constexpr uint64_t OFF_FP4_A6_TOK      = 0ull;          // 64 * 6 * 2560 = 983,040 B (1.0 MiB reserved)
constexpr uint64_t OFF_FP4_SA6_TASK    = 1048576ull;    // 384 * 2 * 2560 = 1,966,080 B (2.0 MiB reserved, m6t<=2!)
constexpr uint64_t OFF_FP4_PART6       = 3145728ull;    // 384 * 6 * 576 * 4 = 5,308,416 B (5.25 MiB reserved)

// 16-lane MTE window constants matching sharded_embed_comm & UB_MEM layout
constexpr unsigned kWorld = 8u;
constexpr unsigned kLanes = 16u;
constexpr unsigned kSlotWords = 8u;
constexpr unsigned kTableWords = kWorld * kSlotWords;            // 64 u32
constexpr unsigned kFlagsWords = 2u * kLanes * kTableWords;      // 2048 u32
constexpr unsigned kSliceWords = (9u * 5120u) / kLanes;          // 2880 u32 (11,520 B)
constexpr unsigned kSliceBytes = kSliceWords * sizeof(uint32_t); // 11,520 B
constexpr unsigned kMaxBf16PerLane = kSliceBytes / 2u;           // 5,760 BF16
constexpr unsigned kMaxBlocks16PerLane = kMaxBf16PerLane / 16u;  // 360
constexpr unsigned kWaveBlocks16 = kLanes * kMaxBlocks16PerLane; // 5,760
constexpr unsigned kPeerStrideBf16 = kMaxBf16PerLane;            // 5,760 (256B aligned)

// Static byte offsets inside shared ws_misc buffer (all 64B-aligned, total ~11.3 MiB across all 40 layers)
constexpr uint64_t OFF_RAW         = 0ull;                                // 64 * 5120 * 2 = 655,360
constexpr uint64_t OFF_TMP_SS_RES  = OFF_RAW + 655360ull;                 // 64 * 64 * 4 = 16,384
constexpr uint64_t OFF_TMP_SS_RAW  = OFF_TMP_SS_RES + 16384ull;           // 64 * 64 * 4 = 16,384
constexpr uint64_t OFF_PART_CUBE   = OFF_TMP_SS_RAW + 16384ull;           // 32 * 64 * 48 * 4 = 393,216
constexpr uint64_t OFF_X           = OFF_PART_CUBE + 393216ull;           // 64 * 5120 * 2 = 655,360
constexpr uint64_t OFF_XQ          = OFF_X + 655360ull;                   // 64 * 5120 * 2 = 655,360
constexpr uint64_t OFF_TOK_CODE    = OFF_XQ + 655360ull;                  // 64 * 5120 = 327,680 (contiguous!)
constexpr uint64_t OFF_TOK_SCALE   = OFF_TOK_CODE + 327680ull;            // 64 * 10 * 256 = 163,840
constexpr uint64_t OFF_LOGITS      = OFF_TOK_SCALE + 163840ull;           // 64 * 384 * 4 = 98,304
constexpr uint64_t OFF_SHARED_UP   = OFF_LOGITS + 98304ull;               // 64 * 576 * 4 = 147,456
constexpr uint64_t OFF_MID         = OFF_SHARED_UP + 147456ull;           // 64 * 288 * 2 = 36,864
constexpr uint64_t OFF_SHARED_R    = OFF_MID + 36864ull;                  // 64 * 5120 * 4 = 1,310,720
constexpr uint64_t OFF_IDS         = OFF_SHARED_R + 1310720ull;           // 64 * 8 * 4 = 2,048
constexpr uint64_t OFF_COEFF       = OFF_IDS + 2048ull;                   // 64 * 8 * 4 = 2,048
constexpr uint64_t OFF_PLAN        = OFF_COEFF + 2048ull;                 // 4,096 B
constexpr uint64_t OFF_UP_PAIR     = OFF_PLAN + 4096ull;                  // 384 * 576 * 4 = 884,736
constexpr uint64_t OFF_DA_TASK     = OFF_UP_PAIR + 884736ull;             // 384 * 5120 = 1,966,080
constexpr uint64_t OFF_DSA_TASK    = OFF_DA_TASK + 1966080ull;            // 384 * 160 = 61,440
constexpr uint64_t OFF_DOWN_PAIR   = OFF_DSA_TASK + 61440ull;             // 384 * 5120 * 2 = 3,932,160 (BF16)
constexpr uint64_t WS_MISC_BYTES   = OFF_DOWN_PAIR + 3932160ull;          // 11,329,536 B

// PlanGM layout (4,096 B contiguous, 64B-aligned)
struct PlanLayout {
    uint32_t n_tasks;
    uint32_t n_pairs;
    uint32_t pad[14];
    uint16_t task_e[MAX_TASKS];     // offset 64,   768 B
    uint16_t task_start[MAX_TASKS]; // offset 832,  768 B
    uint8_t  task_m[MAX_TASKS];     // offset 1600, 384 B
    uint8_t  pair_tok[MAX_PAIRS];   // offset 1984, 384 B
    uint8_t  pair_slot[MAX_PAIRS];  // offset 2368, 384 B
    uint16_t tok_pairs[MAX_PAIRS];  // offset 2752, 768 B (0xffff = invalid)
    uint8_t  tail_pad[576];         // total 4,096 B
};
static_assert(sizeof(PlanLayout) == 4096u, "PlanLayout must be 4096 bytes");

struct MoeMbTilingData {
    uint32_t block_dim;
    uint32_t rows;
    uint32_t rank;
    uint32_t flags;
    bool with_mhc;
    bool has_next_attn_ws;
};

inline int compute_moe_mb_tiling(
        void** ptrs, unsigned rows, unsigned rank, unsigned flags,
        float temp, void** windows, MoeMbTilingData& tiling) {
    if (!ptrs || rows < 1u || rows > MAX_ROWS || rank >= kWorld || !(temp > 0.f)) {
        return -1;
    }
    if ((flags & 4u) && !windows) return -2;
    for (unsigned i = 0u; i < 26u; ++i) {
        uintptr_t a = reinterpret_cast<uintptr_t>(ptrs[i]);
        if (!a || (a & 31u)) return -3;
    }
    const bool has_next_attn_ws = (flags & (1u << 4)) != 0u;
    if (has_next_attn_ws) {
        uintptr_t a26 = reinterpret_cast<uintptr_t>(ptrs[26]);
        if (!a26 || (a26 & 31u)) return -4;
    }
    tiling.block_dim = Workers;
    tiling.rows = rows;
    tiling.rank = rank;
    tiling.flags = flags;
    tiling.with_mhc = (flags & 1u) != 0u;
    tiling.has_next_attn_ws = has_next_attn_ws;
    return 0;
}

}  // namespace moe_mb

#endif  // DSV41_FUSED_MOE_MB_TILING_H
