// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_DRAFT_FFN_TILING_H
#define DSV41_DRAFT_FFN_TILING_H

#include <cstddef>
#include <cstdint>

constexpr unsigned Workers = 32u;

namespace draft_ffn_tiling {

constexpr uint32_t kBlockDim = Workers;
constexpr uint32_t kMaxRows = 5u;
constexpr uint32_t kWorld = 8u;


}  // namespace draft_ffn_tiling

#endif  // DSV41_DRAFT_FFN_TILING_H
