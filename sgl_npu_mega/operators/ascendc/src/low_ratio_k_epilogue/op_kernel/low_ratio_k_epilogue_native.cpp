// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash Low-Ratio K-Epilogue
// (Ascend 950DT / dav-3510, 32 AIC + 64 AIV, 1 <= t_cmp <= 64, ZERO C++ MK_DEFINE_OP!).
//
// ios[0..11] (12 slots <= PK_IO_CAPACITY=32):
//   0: kv_in           [t_cmp, 512] BF16
//   1: positions_cmp   [t_cmp] INT64
//   2: cmp_loc         [t_cmp] INT32 or INT64
//   3: idx_loc         [t_cmp] INT32 or INT64 (may alias cmp_loc)
//   4: cmp_kv_in       [max_cmp_slots, 320] UINT8 (in-place compressed KV pool)
//   5: index_k_in      [max_idx_slots, 64] UINT8 (in-place index K pool)
//   6: index_scale_in  [max_idx_slots, 4] UINT8 (in-place index scale pool)
//   7: desc_u64        [16] INT64 (packed uint64 descriptor; DCCI invalidated on entry)
//   8: cmp_kv_out      [max_cmp_slots, 320] UINT8 (detached alias of cmp_kv_in)
//   9: index_k_out     [max_idx_slots, 64] UINT8 (detached alias of index_k_in)
//  10: index_scale_out [max_idx_slots, 4] UINT8 (detached alias of index_scale_in)
//  11: ws              [131072] UINT8 (recyclable workspace, ag_low_ratio_k_mb::WS_TOTAL_BYTES)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "low_ratio_k_epilogue_kernel.h"

namespace {
constexpr uint64_t kLowRatioKDescWords = 16ull;

__aicore__ inline float u32_bits_to_f32(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } cvt{};
    cvt.u = bits;
    return cvt.f;
}
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_low_ratio_k_epilogue_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* kv_in_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* positions_cmp_i64 = reinterpret_cast<__gm__ int64_t*>(ios[1]);
    auto* cmp_loc = reinterpret_cast<__gm__ void*>(ios[2]);
    auto* idx_loc = reinterpret_cast<__gm__ void*>(ios[3]);
    auto* cmp_kv_in = reinterpret_cast<__gm__ uint8_t*>(ios[4]);
    auto* index_k_in = reinterpret_cast<__gm__ uint8_t*>(ios[5]);
    auto* index_scale_in = reinterpret_cast<__gm__ uint8_t*>(ios[6]);
    auto* desc = reinterpret_cast<__gm__ const uint64_t*>(ios[7]);
    auto* cmp_kv_out = reinterpret_cast<__gm__ uint8_t*>(ios[8]);
    auto* index_k_out = reinterpret_cast<__gm__ uint8_t*>(ios[9]);
    auto* index_scale_out = reinterpret_cast<__gm__ uint8_t*>(ios[10]);
    auto* ws = reinterpret_cast<__gm__ uint8_t*>(ios[11]);

    if (desc == nullptr || ws == nullptr || kv_in_bf16 == nullptr ||
        positions_cmp_i64 == nullptr || cmp_loc == nullptr) {
        return;
    }

    // Coherent scalar load of desc_u64 across mutated replays under no_dcci=True.
    dsv41::dcci_range(desc, kLowRatioKDescWords * sizeof(uint64_t));

    auto* kv_norm_w_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(desc[0]);
    auto* rope_table_f32 = reinterpret_cast<__gm__ float*>(desc[1]);
    auto* wk_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(desc[2]);
    auto* k_norm_w_f32 = reinterpret_cast<__gm__ float*>(desc[3]);

    const uint32_t t_cmp = static_cast<uint32_t>(desc[4]);
    const uint32_t max_cmp_slots = static_cast<uint32_t>(desc[5]);
    const uint32_t max_idx_slots = static_cast<uint32_t>(desc[6]);
    const float kv_eps = u32_bits_to_f32(static_cast<uint32_t>(desc[7]));
    const float k_norm_eps = u32_bits_to_f32(static_cast<uint32_t>(desc[8]));
    const uint32_t flags = static_cast<uint32_t>(desc[9]);

    if (t_cmp == 0u || t_cmp > ag_low_ratio_k_mb::kMaxT ||
        kv_norm_w_bf16 == nullptr || rope_table_f32 == nullptr ||
        wk_bf16 == nullptr || k_norm_w_f32 == nullptr) {
        return;
    }

    auto* cmp_dst = (cmp_kv_out != nullptr) ? cmp_kv_out : cmp_kv_in;
    auto* idx_k_dst = (index_k_out != nullptr) ? index_k_out : index_k_in;
    auto* idx_sc_dst = (index_scale_out != nullptr) ? index_scale_out : index_scale_in;

    const unsigned blk = static_cast<unsigned>(get_block_idx());
    unsigned lane = 0u;
#ifdef __DAV_C310_VEC__
    lane = static_cast<unsigned>(get_subblockid());
#endif

    ag_low_ratio_k_mb::low_ratio_k_epilogue_mb_body(
        blk, lane,
        kv_in_bf16, kv_norm_w_bf16, rope_table_f32, positions_cmp_i64, cmp_loc,
        wk_bf16, k_norm_w_f32, ws, cmp_dst, idx_k_dst, idx_sc_dst,
        t_cmp, max_cmp_slots, max_idx_slots, kv_eps, k_norm_eps, flags, idx_loc);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_low_ratio_k_epilogue() {
    dsv41_low_ratio_k_epilogue_impl(nullptr);
}
