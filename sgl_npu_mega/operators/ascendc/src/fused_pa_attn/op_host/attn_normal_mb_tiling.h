// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_ATTN_NORMAL_MB_TILING_H
#define DSV41_ATTN_NORMAL_MB_TILING_H

#include <cstddef>
#include <cstdint>

namespace ag_attn_mb {

constexpr unsigned kWorkers  = 32u;
constexpr unsigned kAivs     = 64u;
constexpr unsigned kMaxT     = 64u;
constexpr unsigned kMaxBS    = 8u;
constexpr unsigned kMaxNTok  = 8u;
constexpr unsigned kD        = 5120u;
constexpr float    kAttnScale = 0.04419417382415922f; // 1 / sqrt(512)
constexpr uint32_t kFlagSkipWqa = 1u << 13;

// Shared 22 MiB workspace offsets (all 64 KiB aligned; zero-initialized once at allocation!)
constexpr uint64_t OFF_A_IN       = 0ull;                   // 4 * 20 * 4096 = 327,680 B
constexpr uint64_t OFF_SA_IN      = 384ull * 1024ull;       // 4 * 20 * 128  = 10,240 B
constexpr uint64_t OFF_BOTH_F32   = 448ull * 1024ull;       // 64 * 1792 * 4 = 458,752 B
constexpr uint64_t OFF_QNORM_BF16 = 960ull * 1024ull;       // 64 * 1280 * 2 = 163,840 B
constexpr uint64_t OFF_A_Q        = 1152ull * 1024ull;      // 4 * 5 * 4096  = 81,920 B
constexpr uint64_t OFF_SA_Q       = 1280ull * 1024ull;      // 4 * 5 * 128   = 2,560 B
constexpr uint64_t OFF_NEW_KV     = 1344ull * 1024ull;      // 64 * 512 * 2  = 65,536 B
constexpr uint64_t OFF_Q_F32      = 1408ull * 1024ull;      // 64 * 4096 * 4 = 1,048,576 B
constexpr uint64_t OFF_Q_ROT16    = 2432ull * 1024ull;      // 64 * 8 * 512 * 2 = 524,288 B
constexpr uint64_t OFF_RING       = 2944ull * 1024ull;      // 8 * 128 * 512 * 2 = 1,048,576 B
constexpr uint64_t OFF_WIN_MASK   = 3968ull * 1024ull;      // 8 * 128 * 4   = 4,096 B
constexpr uint64_t OFF_S4_PLAN    = OFF_WIN_MASK + 4096ull; // 32 * 64 B     = 2,048 B (inside 64 KiB block!)
constexpr uint64_t OFF_CP_SLOT    = 4032ull * 1024ull;      // 32 * 2 * 128 * 512 * 2 = 8,388,608 B (ping-pong L2-hot!)
constexpr uint64_t OFF_CMP_MASK   = 12224ull * 1024ull;     // 32 * 2 * 128 * 4  = 32,768 B
constexpr uint64_t OFF_P_BUF      = 12288ull * 1024ull;     // 32 * 16 * 128 * 4 = 262,144 B
constexpr uint64_t OFF_P_BF16     = 12544ull * 1024ull;     // 32 * 16 * 128 * 2 = 131,072 B
constexpr uint64_t OFF_ML         = 12672ull * 1024ull;     // 64 * 5 * 8 * 16 * 4 = 163,840 B
constexpr uint64_t OFF_PART_ACC   = 12864ull * 1024ull;     // 64 * 5 * 8 * 512 * 4 = 5,242,880 B
constexpr uint64_t OFF_NEW_ACC    = 17984ull * 1024ull;     // 64 * 8 * 512 * 4 = 1,048,576 B
constexpr uint64_t OFF_MIXED_BF16 = 19008ull * 1024ull;     // 64 * 4096 * 2 = 524,288 B
constexpr uint64_t OFF_A_WOA      = 19520ull * 1024ull;     // 4 * 16 * 4096 = 262,144 B
constexpr uint64_t OFF_SA_WOA     = 19776ull * 1024ull;     // 4 * 16 * 128  = 8,192 B
constexpr uint64_t OFF_DOWN_F32   = 19840ull * 1024ull;     // 64 * 1024 * 4 = 262,144 B
constexpr uint64_t OFF_A_WOB         = 20096ull * 1024ull;     // 4 * 4 * 4096  = 65,536 B
constexpr uint64_t OFF_SA_WOB        = 20160ull * 1024ull;     // 4 * 4 * 128   = 2,048 B
// W8c-3a: Dedicated PreCollapsed buffers (written by previous moe_mb Stage 7c; never aliased by Stages 0..6!)
constexpr uint64_t OFF_PRE_RAW       = 20480ull * 1024ull;     // 64 * 5120 * 2 = 655,360 B (640 KiB)
constexpr uint64_t OFF_PRE_SS        = 21120ull * 1024ull;     // 64 * 4 * 32   = 8,192 B (32B/quarter: [0]=ss_res,[1]=ss_raw)
constexpr uint64_t OFF_PRE_PART_CUBE = 21184ull * 1024ull;     // 64 * 32 * 48 * 4 = 393,216 B (contiguous [T, 32, 48])
constexpr uint64_t OFF_PRE_TAP       = 21568ull * 1024ull;     // 64 * 5120 * 2 = 655,360 B (640 KiB)
constexpr uint64_t WS_TOTAL_BYTES    = 22ull * 1024ull * 1024ull; // 22 MiB


}  // namespace ag_attn_mb

#endif  // DSV41_ATTN_NORMAL_MB_TILING_H
