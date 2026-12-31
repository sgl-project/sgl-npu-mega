// SPDX-License-Identifier: Apache-2.0
#include "pa_kv_bridge_tiling.h"
#include "../op_kernel/pa_kv_bridge_kernel.h"

extern "C" {

int run_pa_assign_extend_uniform(
        void** ptrs7,
        uint32_t bs, uint32_t width, uint32_t pool_len, uint32_t anchor_stride,
        uint32_t dtype_flags, aclrtStream stream) {
    pa_kv_tiling::PaKvTilingData tiling{};
    if (pa_kv_tiling::compute_assign_extend_uniform_tiling(ptrs7, bs, width, pool_len, tiling) != 0) {
        return -1;
    }
    void* d_loc = (dtype_flags & (1u << 7)) ? ptrs7[7] : nullptr;
    void* d_pos = (dtype_flags & (1u << 7)) ? ptrs7[8] : nullptr;
    pa_assign_extend_uniform_kernel<<<tiling.block_dim, 0, stream>>>(
        ptrs7[0], ptrs7[1], ptrs7[2], ptrs7[3], ptrs7[4], ptrs7[5], ptrs7[6], d_loc, d_pos,
        bs, width, pool_len, anchor_stride, dtype_flags);
    return 0;
}

}  // extern "C"
