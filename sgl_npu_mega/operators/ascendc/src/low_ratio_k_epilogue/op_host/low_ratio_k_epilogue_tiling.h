// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_LOW_RATIO_K_EPILOGUE_TILING_H
#define DSV41_LOW_RATIO_K_EPILOGUE_TILING_H

#include <cstddef>
#include <cstdint>

namespace ag_low_ratio_k_mb {

constexpr unsigned kWorkers = 32u;
constexpr unsigned kMaxT    = 64u;
constexpr unsigned kCmpRowBytes = 320u; // 256 B packed FP4 + 32 * 2 B BF16 scales

// Workspace layout (all 64B / 4 KiB aligned; total = 128 KiB <= 256 KiB, L2-resident!)
constexpr uint64_t OFF_LATENT_BF16       = 0ull;          // [64, 512] BF16 = 65,536 B
constexpr uint64_t OFF_K_PROJ_F32        = 65536ull;      // [64, 128] FP32 = 32,768 B
constexpr uint64_t OFF_IDX_SCALE_STAGING = 98304ull;      // [64, 16] u32   =  4,096 B (64B/row)
constexpr uint64_t WS_TOTAL_BYTES        = 131072ull;     // 128 KiB

constexpr uint32_t kFlagLocIsI64 = 1u << 0;


}  // namespace ag_low_ratio_k_mb

#endif  // DSV41_LOW_RATIO_K_EPILOGUE_TILING_H
