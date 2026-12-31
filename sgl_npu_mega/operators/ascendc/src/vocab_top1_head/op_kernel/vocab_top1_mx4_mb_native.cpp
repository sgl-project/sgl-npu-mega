// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash MXFP4 Top-1 Vocab Head
// (Ascend 950DT / dav-3510, 32 AIC + 64 AIV, 1 <= B <= 64, fused L39 mHC+RMSNorm or standalone x_f32).
//
// ios[0..6] (7 slots <= PK_IO_CAPACITY=32):
//   0: x_f32         [B, 5120] FP32 (or [1] FP32 dummy when is_fused == 1)
//   1: h_res_bf16    [B, 4, 5120] BF16 (or [1] BF16 dummy when is_fused == 0)
//   2: pre_f32       [B, 4] FP32 (or [1] FP32 dummy when is_fused == 0)
//   3: desc_u64      [24] INT64 (packed uint64 descriptor; DCCI invalidated on entry)
//   4: out_ids_i64   [B] INT64
//   5: out_pairs_f32 [B, 2] FP32 (written when write_pairs == 1)
//   6: ws            [1179648] UINT8 (recyclable workspace, ag_vocab::MX4_MB_WS_BYTES)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "vocab_top1_head_kernel.h"

namespace {
constexpr uint64_t kVocabDescWords = 24ull;
constexpr uint64_t kVocabModeFused = 1ull << 0;
constexpr uint64_t kVocabModeWithComm = 1ull << 1;
constexpr uint64_t kVocabModeWritePairs = 1ull << 2;

__aicore__ inline float u32_bits_to_f32(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } cvt{};
    cvt.u = bits;
    return cvt.f;
}
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_vocab_top1_mx4_mb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* x_f32_in = reinterpret_cast<__gm__ float*>(ios[0]);
    auto* h_res_in = reinterpret_cast<__gm__ bfloat16_t*>(ios[1]);
    auto* pre_in = reinterpret_cast<__gm__ float*>(ios[2]);
    auto* desc = reinterpret_cast<__gm__ const uint64_t*>(ios[3]);
    auto* out_ids_i64 = reinterpret_cast<__gm__ int64_t*>(ios[4]);
    auto* out_pairs_in = reinterpret_cast<__gm__ float*>(ios[5]);
    auto* ws = reinterpret_cast<__gm__ uint8_t*>(ios[6]);

    if (desc == nullptr || out_ids_i64 == nullptr || ws == nullptr) {
        return;
    }

    // Coherent scalar load of desc_u64 across mutated replays under no_dcci=True.
    dsv41::dcci_range(desc, kVocabDescWords * sizeof(uint64_t));

    auto* norm_w_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(desc[0]);
    auto* b_mx4 = reinterpret_cast<__gm__ uint8_t*>(desc[1]);
    auto* w_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(desc[2]);
    auto* p0 = reinterpret_cast<__gm__ uint32_t*>(desc[3]);
    auto* p1 = reinterpret_cast<__gm__ uint32_t*>(desc[4]);
    auto* p2 = reinterpret_cast<__gm__ uint32_t*>(desc[5]);
    auto* p3 = reinterpret_cast<__gm__ uint32_t*>(desc[6]);
    auto* p4 = reinterpret_cast<__gm__ uint32_t*>(desc[7]);
    auto* p5 = reinterpret_cast<__gm__ uint32_t*>(desc[8]);
    auto* p6 = reinterpret_cast<__gm__ uint32_t*>(desc[9]);
    auto* p7 = reinterpret_cast<__gm__ uint32_t*>(desc[10]);

    const unsigned B_flags = static_cast<unsigned>(desc[11]);
    const unsigned N = static_cast<unsigned>(desc[12]);
    const unsigned offset = static_cast<unsigned>(desc[13]);
    const unsigned rank = static_cast<unsigned>(desc[14]);
    const float eps = u32_bits_to_f32(static_cast<uint32_t>(desc[15]));
    const uint64_t mode_flags = desc[16];

    const unsigned B = B_flags & 0xffu;
    const bool is_fused = (mode_flags & kVocabModeFused) != 0ull;
    const bool with_comm = (mode_flags & kVocabModeWithComm) != 0ull;
    const bool write_pairs = (mode_flags & kVocabModeWritePairs) != 0ull;

    if (b_mx4 == nullptr || w_bf16 == nullptr || B == 0u || B > 64u ||
        N < 32u || (N % 32u) != 0u) {
        return;
    }
    if (is_fused) {
        if (h_res_in == nullptr || pre_in == nullptr || norm_w_bf16 == nullptr) {
            return;
        }
    } else if (x_f32_in == nullptr) {
        return;
    }
    if (with_comm && rank >= ag_vocab::MX4_MTE_WORLD) {
        return;
    }

    auto* x_f32 = is_fused ? nullptr : x_f32_in;
    auto* h_res = is_fused ? h_res_in : nullptr;
    auto* pre_f32 = is_fused ? pre_in : nullptr;
    auto* norm_w = is_fused ? norm_w_bf16 : nullptr;
    auto* out_pairs = write_pairs ? out_pairs_in : nullptr;

    const unsigned blk = static_cast<unsigned>(get_block_idx());
    unsigned sub = 0u;
#ifdef __DAV_C310_VEC__
    sub = static_cast<unsigned>(get_subblockid());
#endif

    if (with_comm) {
        ag_vocab::ag_kernel_head_top1_mx4_mb_body<true>(
            blk, sub,
            x_f32, h_res, pre_f32, norm_w, eps,
            b_mx4, w_bf16, out_pairs, out_ids_i64, ws,
            B_flags, N, offset, rank, p0, p1, p2, p3, p4, p5, p6, p7);
    } else {
        ag_vocab::ag_kernel_head_top1_mx4_mb_body<false>(
            blk, sub,
            x_f32, h_res, pre_f32, norm_w, eps,
            b_mx4, w_bf16, out_pairs, out_ids_i64, ws,
            B_flags, N, offset, rank, p0, p1, p2, p3, p4, p5, p6, p7);
    }
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_vocab_top1_mx4_mb() {
    dsv41_vocab_top1_mx4_mb_impl(nullptr);
}
