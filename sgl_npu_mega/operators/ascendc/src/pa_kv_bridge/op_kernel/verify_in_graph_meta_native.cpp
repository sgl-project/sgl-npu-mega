// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash In-Graph Verify Metadata
// (`dsv41_verify_in_graph_meta`, Ascend 950DT / dav-3510, blocks=32 MIX wrapper executing on AIV 0).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. Zero hardware FFTS+ flags used internally; AIC and AIV pid != 0 return immediately.
// 3. ios[0..14] (7 inputs + 8 outputs = 15 slots << PK_IO_CAPACITY=32):
//      0: positions             [T] INT32/INT64
//      1: out_cache_loc         [T] INT32/INT64
//      2: live_mask             [T] UINT8/BOOL/INT32/INT64 (ignored if dtype_flags & (1<<18))
//      3: block_tables          [bs, max_pages] INT32/INT64
//      4: actual_seq_lengths_kv [bs] INT32/INT64
//      5: seqused               [bs] INT32/INT64
//      6: desc_u64              [16] INT64 (optional aux ptrs + packed scalars; DCCI-invalidated on entry)
//      7: pos_c1                [T] INT32/INT64
//      8: loc_c1                [T] INT32/INT64
//      9: topk_len_c1           [T] INT32
//     10: pos_c2                [cap_c2] INT32/INT64
//     11: loc_c2                [cap_c2] INT32/INT64
//     12: topk_len_c2           [T] INT32
//     13: cmp_lens_c2           [bs] INT32
//     14: cmp_res_c2            [bs] INT32
// 4. desc_u64[0..15] layout:
//      [0]  idx_pt_c1       (optional legacy output, 0)
//      [1]  idx_pt_c2       (optional legacy output, 0)
//      [2]  kv_lens_c1      (optional output, 0)
//      [3]  vis_blocks_c1   (optional output, 0)
//      [4]  T_packed | (cap_c2 << 32)       // T_packed = T | (bs << 16)
//      [5]  page_size | (max_pages << 32)
//      [6]  index_topk | (cand_step << 32)
//      [7]  cand_topk_blocks | (dtype_flags << 32)  // bit 18 = ignore live_mask
//      [8..15] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "pa_kv_bridge_kernel.h"

namespace {
constexpr uint64_t kVerifyMetaDescWords = 16ull;
constexpr uint32_t kFlagIgnoreLiveMask  = 1u << 18;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_verify_in_graph_meta_impl(
        __gm__ const uint64_t* ios) {
#ifdef __DAV_C310_CUBE__
    (void)ios;
    return;
#endif
#ifdef __DAV_C310_VEC__
    if (get_block_idx() != 0 || get_subblockid() != 0 || ios == nullptr) {
        return;
    }

    auto* positions             = reinterpret_cast<__gm__ const void*>(ios[0]);
    auto* out_cache_loc         = reinterpret_cast<__gm__ const void*>(ios[1]);
    auto* live_mask_raw         = reinterpret_cast<__gm__ const void*>(ios[2]);
    auto* block_tables          = reinterpret_cast<__gm__ const void*>(ios[3]);
    auto* actual_seq_lengths_kv = reinterpret_cast<__gm__ const void*>(ios[4]);
    auto* seqused               = reinterpret_cast<__gm__ const void*>(ios[5]);
    auto* desc                  = reinterpret_cast<__gm__ const uint64_t*>(ios[6]);
    auto* pos_c1                = reinterpret_cast<__gm__ void*>(ios[7]);
    auto* loc_c1                = reinterpret_cast<__gm__ void*>(ios[8]);
    auto* topk_len_c1           = reinterpret_cast<__gm__ void*>(ios[9]);
    auto* pos_c2                = reinterpret_cast<__gm__ void*>(ios[10]);
    auto* loc_c2                = reinterpret_cast<__gm__ void*>(ios[11]);
    auto* topk_len_c2           = reinterpret_cast<__gm__ void*>(ios[12]);
    auto* cmp_lens_c2           = reinterpret_cast<__gm__ void*>(ios[13]);
    auto* cmp_res_c2            = reinterpret_cast<__gm__ void*>(ios[14]);

    if (positions == nullptr || out_cache_loc == nullptr || desc == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kVerifyMetaDescWords * sizeof(uint64_t));

    auto* idx_pt_c1     = reinterpret_cast<__gm__ void*>(desc[0]);
    auto* idx_pt_c2     = reinterpret_cast<__gm__ void*>(desc[1]);
    auto* kv_lens_c1    = reinterpret_cast<__gm__ void*>(desc[2]);
    auto* vis_blocks_c1 = reinterpret_cast<__gm__ void*>(desc[3]);

    const uint64_t w4 = desc[4];
    const uint64_t w5 = desc[5];
    const uint64_t w6 = desc[6];
    const uint64_t w7 = desc[7];

    const uint32_t T_packed         = static_cast<uint32_t>(w4 & 0xffffffffull);
    const uint32_t cap_c2           = static_cast<uint32_t>(w4 >> 32);
    const uint32_t page_size        = static_cast<uint32_t>(w5 & 0xffffffffull);
    const uint32_t max_pages        = static_cast<uint32_t>(w5 >> 32);
    const uint32_t index_topk       = static_cast<uint32_t>(w6 & 0xffffffffull);
    const uint32_t cand_step        = static_cast<uint32_t>(w6 >> 32);
    const uint32_t cand_topk_blocks = static_cast<uint32_t>(w7 & 0xffffffffull);
    const uint32_t dtype_flags      = static_cast<uint32_t>(w7 >> 32);

    const uint32_t T  = T_packed & 0xffffu;
    const uint32_t bs = (T_packed >> 16) ? (T_packed >> 16) : 1u;
    if (T == 0u || T > 64u || bs > 16u || page_size == 0u) {
        return;
    }

    __gm__ const void* live_mask = ((dtype_flags & kFlagIgnoreLiveMask) != 0u) ? nullptr : live_mask_raw;
    pa_opt41_verify_in_graph_meta_body(
        positions, out_cache_loc, live_mask, block_tables, actual_seq_lengths_kv, seqused,
        pos_c1, loc_c1, topk_len_c1, idx_pt_c1, pos_c2, loc_c2, topk_len_c2, idx_pt_c2,
        kv_lens_c1, cmp_lens_c2, cmp_res_c2, vis_blocks_c1,
        T_packed, cap_c2, page_size, max_pages, index_topk, cand_step, cand_topk_blocks,
        dtype_flags & ~kFlagIgnoreLiveMask);
#endif
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_verify_in_graph_meta() {
    dsv41_verify_in_graph_meta_impl(nullptr);
}
