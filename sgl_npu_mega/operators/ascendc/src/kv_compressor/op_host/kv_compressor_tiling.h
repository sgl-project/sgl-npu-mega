// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_KV_COMPRESSOR_TILING_H
#define DSV41_KV_COMPRESSOR_TILING_H

#include <cstdint>

namespace dsv41_kv_cmp {

constexpr unsigned kWorkers = 32u;
constexpr unsigned kMaxBs = 8u;
constexpr unsigned kMaxT = 64u;
constexpr unsigned kMaxTCmp = 64u;
constexpr unsigned kHidden = 5120u;
constexpr unsigned kDim = 512u;
constexpr unsigned kStateRowFloats = 1024u;  // [0:512] kv_fp32, [512:1024] score_fp32
constexpr uint64_t kWsBytes = static_cast<uint64_t>(kMaxT) * kStateRowFloats * sizeof(float);  // 262,144 B


}  // namespace dsv41_kv_cmp

#endif  // DSV41_KV_COMPRESSOR_TILING_H
