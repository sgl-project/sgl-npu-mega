// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_DRAFT_ATTN_TILING_H
#define DSV41_DRAFT_ATTN_TILING_H

#include <cstddef>
#include <cstdint>

namespace draft_mx8 {

constexpr uint32_t kWorkers = 32u;
constexpr uint32_t kWorld = 8u;
constexpr uint32_t kMaxRows = 8u;

constexpr unsigned kHcD = 5120u;
constexpr unsigned kHcAivs = 40u;          // 40 * 128 = 5120
constexpr unsigned kHcCols = 128u;         // 2 x 64 floats
constexpr unsigned kTmpSsq16Offset = 16384u;

// Disjoint L1 layout constants (512 KiB private L1 per AIC):
constexpr unsigned kWqMidW234Offset = 94720u;  // 98,304 B [94,720 .. 193,023]
constexpr unsigned kRingL1Offset    = 196608u; // 131,072 B [196,608 .. 327,679]
constexpr unsigned kWbHighSBOffset  = 337920u; // 5,120 B (2 waves x 2,560 B)
constexpr unsigned kWbHighWOffset   = 343040u; // 163,840 B (2 waves x 81,920 B)
constexpr unsigned kWqHighSBOffset  = 422400u; // 5,120 B
constexpr unsigned kWqHighW01Offset = 427520u; // 65,536 B [427,520 .. 493,055]

constexpr unsigned kHcMode0PreSteps = 13u;
constexpr unsigned kHcMode1PreSteps = 13u;


}  // namespace draft_mx8

#endif  // DSV41_DRAFT_ATTN_TILING_H
