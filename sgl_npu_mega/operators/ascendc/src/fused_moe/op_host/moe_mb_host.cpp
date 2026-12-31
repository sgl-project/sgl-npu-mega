// SPDX-License-Identifier: Apache-2.0
#include "moe_mb_tiling.h"
#include "../op_kernel/moe_mb_kernel.h"

namespace {

template <unsigned NumExperts, unsigned TopK>
int launch_moe_mb(
        void** ptrs, unsigned rows, unsigned rank, unsigned flags,
        float temp, float scale, float eps, float rms,
        void** windows, aclrtStream stream) {
    moe_mb::MoeMbTilingData tiling{};
    const int rc = moe_mb::compute_moe_mb_tiling(ptrs, rows, rank, flags, temp, windows, tiling);
    if (rc != 0) return rc;

    using BF = bfloat16_t*;
    using FP = float*;
    using U8 = uint8_t*;
    using W  = uint32_t*;
    U8 next_attn_ws = tiling.has_next_attn_ws ? static_cast<U8>(ptrs[26]) : nullptr;
    W w0 = windows ? static_cast<W>(windows[0]) : nullptr;
    W w1 = windows ? static_cast<W>(windows[1]) : nullptr;
    W w2 = windows ? static_cast<W>(windows[2]) : nullptr;
    W w3 = windows ? static_cast<W>(windows[3]) : nullptr;
    W w4 = windows ? static_cast<W>(windows[4]) : nullptr;
    W w5 = windows ? static_cast<W>(windows[5]) : nullptr;
    W w6 = windows ? static_cast<W>(windows[6]) : nullptr;
    W w7 = windows ? static_cast<W>(windows[7]) : nullptr;

    if (tiling.with_mhc) {
        moe_mb::moe_mb_kernel<true, NumExperts, TopK><<<tiling.block_dim, 0, stream>>>(
            (BF)ptrs[0],  (FP)ptrs[1],  (BF)ptrs[2],  (BF)ptrs[3],
            (U8)ptrs[4],  (U8)ptrs[5],  (U8)ptrs[6],  (U8)ptrs[7],  (U8)ptrs[8],
            (BF)ptrs[9],  (FP)ptrs[10], (FP)ptrs[11], (FP)ptrs[12],
            (BF)ptrs[13], (U8)ptrs[14], (FP)ptrs[15], (FP)ptrs[16], (FP)ptrs[17],
            (BF)ptrs[18], (BF)ptrs[19], (FP)ptrs[20], (FP)ptrs[21], (FP)ptrs[22],
            (U8)ptrs[23], (U8)ptrs[24], (U8)ptrs[25],
            rows, rank, flags, temp, scale, eps, rms,
            w0, w1, w2, w3, w4, w5, w6, w7, next_attn_ws);
    } else {
        moe_mb::moe_mb_kernel<false, NumExperts, TopK><<<tiling.block_dim, 0, stream>>>(
            (BF)ptrs[0],  (FP)ptrs[1],  (BF)ptrs[2],  (BF)ptrs[3],
            (U8)ptrs[4],  (U8)ptrs[5],  (U8)ptrs[6],  (U8)ptrs[7],  (U8)ptrs[8],
            (BF)ptrs[9],  (FP)ptrs[10], (FP)ptrs[11], (FP)ptrs[12],
            (BF)ptrs[13], (U8)ptrs[14], (FP)ptrs[15], (FP)ptrs[16], (FP)ptrs[17],
            (BF)ptrs[18], (BF)ptrs[19], (FP)ptrs[20], (FP)ptrs[21], (FP)ptrs[22],
            (U8)ptrs[23], (U8)ptrs[24], (U8)ptrs[25],
            rows, rank, flags, temp, scale, eps, rms,
            w0, w1, w2, w3, w4, w5, w6, w7, next_attn_ws);
    }
    return 0;
}

}  // namespace

extern "C" {

uint64_t moe_mb_ws_misc_bytes() {
    return moe_mb::WS_MISC_BYTES;
}

int project_ffn_tp8_mb(
        void** ptrs, unsigned rows, unsigned rank, unsigned flags,
        float temp, float scale, float eps, float rms,
        void** windows, aclrtStream stream) {
    return launch_moe_mb<moe_mb::E_TARGET, 6u>(
        ptrs, rows, rank, flags, temp, scale, eps, rms, windows, stream);
}

int project_draft_ffn_tp8_mb(
        void** ptrs, unsigned rows, unsigned rank, unsigned flags,
        float temp, float scale, float eps, float rms,
        void** windows, aclrtStream stream) {
    return launch_moe_mb<128u, 3u>(
        ptrs, rows, rank, flags, temp, scale, eps, rms, windows, stream);
}

}  // extern "C"
