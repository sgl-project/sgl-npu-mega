// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_MHC_BOUNDARY_TILING_H
#define DSV41_MHC_BOUNDARY_TILING_H

#include <cstddef>
#include <cstdint>

namespace ag_hc {

constexpr unsigned AG_HC_WORKERS = 32u;  // 32 AIC + 64 AIV (__mix__(1, 2))
constexpr unsigned AG_HC_D = 5120u;
constexpr unsigned AG_HC_COLS = 80u;     // 64 * 80 = 5120 (32B aligned in BF16 and FP32!)
constexpr unsigned AG_HC_STRIDE = 128u;  // Padded UB stride in floats (512B, 256B aligned)
constexpr unsigned AG_HC_MAX_T = 8u;
constexpr unsigned AG_HC_MAX_T_MB = 64u;
constexpr float AG_HC_INV_SQRT_D = 0.013975424859373686f; // 5120^-0.5

struct MhcBoundaryTilingData {
    uint32_t block_dim;
    uint32_t T;
    uint32_t merge;
    bool is_mb;
};

inline int compute_mhc_boundary_tiling(
        const void* h, const void* pre, const void* fn_dual,
        const void* tmp, const void* base, const void* scale, const void* norm,
        const void* y, const void* next, const void* post, const void* comb,
        unsigned T, unsigned merge, MhcBoundaryTilingData& tiling) {
    if (!h || !pre || !fn_dual || !tmp || !base || !scale || !norm || !y || !next || !post || !comb) {
        return -1;
    }
    if (T == 0u || T > AG_HC_MAX_T_MB) return -2;
    const bool is_mb = (T > AG_HC_MAX_T);
    if (is_mb) {
        if (merge != 0u) return -3;
    } else if (merge > 1u) {
        return -3;
    }
    tiling.block_dim = AG_HC_WORKERS;
    tiling.T = T;
    tiling.merge = merge;
    tiling.is_mb = is_mb;
    return 0;
}

inline int compute_mhc_boundary_engram_tiling(
        const void* h, const void* pre, const void* fn_dual,
        const void* x, const void* post_in, const void* comb_in,
        const void* res, const void* tmp,
        const void* base, const void* scale, const void* norm,
        const void* y, const void* next, const void* post, const void* comb,
        const void* kv, const void* qk,
        unsigned T, MhcBoundaryTilingData& tiling) {
    if (!h || !pre || !fn_dual || !res || !tmp || !base || !scale || !norm ||
        !y || !next || !post || !comb || !kv || !qk) {
        return -1;
    }
    if (T == 0u || T > AG_HC_MAX_T_MB) return -2;
    const bool is_mb = (T > AG_HC_MAX_T);
    if (!is_mb && (!x || !post_in || !comb_in)) return -1;
    tiling.block_dim = AG_HC_WORKERS;
    tiling.T = T;
    tiling.merge = 2u;
    tiling.is_mb = is_mb;
    return 0;
}

}  // namespace ag_hc

#endif  // DSV41_MHC_BOUNDARY_TILING_H
