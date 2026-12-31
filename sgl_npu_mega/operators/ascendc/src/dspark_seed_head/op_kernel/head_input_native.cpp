// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash BS=1 (T=6)
// Fused L39 Deferred MoE Post-Merge + mHC Combine + Final RMSNorm (`dsv41_head_input`,
// Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// Outputs x_f32 [B, 5120] FP32 feeding dsv41_vocab_top1_mx4_mb(is_fused=False).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..7] (6 inputs + 1 output + 1 recyclable workspace = 8 slots <= 16 << PK_IO_CAPACITY=32):
//      0: h_in      [B, 4, 5120] BF16
//      1: x_in      [B, 5120] FP32 (or BF16 if x_is_fp32 == 0)
//      2: post_in   [B, 4] FP32
//      3: comb_in   [B, 4, 4] FP32
//      4: pre_in    [B, 4] FP32
//      5: desc_u64  [16] INT64 (norm_f32 + scalars; DCCI on entry)
//      6: out_f32   [B, 5120] FP32
//      7: ws_ssq    [16,384] UINT8 (8 * 512 * 4 B recyclable workspace)
// 4. desc_u64[0..15] layout:
//      [0]      norm_f32
//      [1]      B | (ffn_slots << 32)
//      [2]      x_is_fp32 | (bits(eps) << 32)
//      [3..15]  reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "dspark_seed_head_kernel.h"

namespace {
constexpr uint64_t kHeadInputDescWords = 16ull;
constexpr uint64_t kHeadInputWsBytes = 8ull * 512ull * sizeof(float);  // 16,384 B
static_assert(kHeadInputWsBytes == 16384ull, "kHeadInputWsBytes must match target_aux_native.py");
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_head_input_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_u8    = reinterpret_cast<__gm__ uint8_t*>(ios[0]);
    auto* x_u8    = reinterpret_cast<__gm__ uint8_t*>(ios[1]);
    auto* post_gm = reinterpret_cast<__gm__ float*>(ios[2]);
    auto* comb_gm = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* pre_gm  = reinterpret_cast<__gm__ float*>(ios[4]);
    auto* desc    = reinterpret_cast<__gm__ const uint64_t*>(ios[5]);
    auto* out_gm  = reinterpret_cast<__gm__ float*>(ios[6]);
    auto* tmp_ssq = reinterpret_cast<__gm__ float*>(ios[7]);

    if (h_u8 == nullptr || x_u8 == nullptr || post_gm == nullptr ||
        comb_gm == nullptr || pre_gm == nullptr || desc == nullptr ||
        out_gm == nullptr || tmp_ssq == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kHeadInputDescWords * sizeof(uint64_t));

    auto* norm_gm = reinterpret_cast<__gm__ float*>(desc[0]);
    const uint64_t w1 = desc[1];
    const uint64_t w2 = desc[2];

    const unsigned B         = static_cast<unsigned>(w1 & 0xffffffffull);
    const unsigned ffn_slots = static_cast<unsigned>(w1 >> 32);
    const unsigned x_is_fp32 = static_cast<unsigned>(w2 & 0xffffffffull);
    const float eps          = dsv41::u32_as_f32(static_cast<uint32_t>(w2 >> 32));

    if (norm_gm == nullptr || B == 0u || B > 8u || (ffn_slots != 1u && ffn_slots != 7u)) {
        return;
    }

    ag_head_input_body(
        h_u8, x_u8, post_gm, comb_gm, pre_gm, norm_gm, out_gm, tmp_ssq,
        B, ffn_slots, x_is_fp32, eps);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_head_input() {
    dsv41_head_input_impl(nullptr);
}
