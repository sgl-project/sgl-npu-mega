// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_DSPARK_SEED_HEAD_TILING_H
#define DSV41_DSPARK_SEED_HEAD_TILING_H

#include <cstddef>
#include <cstdint>

namespace dspark_seed_head {

constexpr unsigned kWorkers = 32u;  // 32 AIC + 64 AIV (__mix__(1, 2))
constexpr unsigned kMaxHeadB = 8u;
constexpr unsigned kMaxSeedT = 6u;
constexpr unsigned kMaxSeedMbT = 64u;


}  // namespace dspark_seed_head

constexpr unsigned AG_SPEC_WORKERS = dspark_seed_head::kWorkers;

#endif  // DSV41_DSPARK_SEED_HEAD_TILING_H
