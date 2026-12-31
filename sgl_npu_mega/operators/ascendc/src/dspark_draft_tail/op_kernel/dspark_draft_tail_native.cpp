// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash MXFP4 Multi-Batch Draft Tail
// (`dsv41_draft_tail_mx4_mb`, Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// Supports BOTH TP8 MTE (`with_mte == 1`) AND single-rank local (`with_mte == 0`) modes via
// `desc_u64[19]` using a single compiled instantiation of `draft_tail_mx4_mb_body<true>`.
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..6] (4 inputs + 2 outputs + 1 recyclable workspace = 7 slots << PK_IO_CAPACITY=32):
//      0: h_in       [T, 4, 5120] BF16
//      1: pre_in     [T, 4] FP32
//      2: anchor     [bs] INT64
//      3: desc_u64   [24] INT64 (weights + windows[0..7] + scalars; DCCI-invalidated on entry)
//      4: proposed   [bs, steps] INT64
//      5: verify_ids [bs, 1 + steps] INT64 (written when flags & (1 << 19))
//      6: ws         [EPI_WS_BYTES = 4,718,592] UINT8 (recyclable workspace)
// 4. desc_u64[0..23] layout:
//      [0]      norm (FP32 or BF16 if flags & MX4_FLAG_NORM_BF16)
//      [1]      b_mx4 (packed MXFP4 lm_head)
//      [2]      w_bf16 (optional BF16 lm_head for exact rescore, 0 to disable)
//      [3]      markov_embed (BF16 or FP32 if flags & MX4_FLAG_EMBED_FP32)
//      [4]      markov_head_bf16 (padded [16384, 256] BF16)
//      [5]      opt_out_head (optional, 0)
//      [6]      opt_out_logits (optional, 0)
//      [7]      opt_out_pairs (optional, 0)
//      [8..15]  windows[0..7] (0 when with_mte == 0)
//      [16]     bs | (steps << 32)
//      [17]     flags | (N << 32)   // bit 16=embed_fp32, 17=norm_bf16, 18=top16, 19=write_verify_ids
//      [18]     offset | (bits(eps) << 32)
//      [19]     rank | (with_mte << 32)
//      [20..23] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "dspark_draft_tail_kernel.h"

namespace {
constexpr uint64_t kDraftTailDescWords = 24ull;
constexpr uint32_t kFlagWriteVerifyIds = 1u << 19;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_draft_tail_mx4_mb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_u8        = reinterpret_cast<__gm__ uint8_t*>(ios[0]);
    auto* pre_gm      = reinterpret_cast<__gm__ float*>(ios[1]);
    auto* anchor_gm   = reinterpret_cast<__gm__ int64_t*>(ios[2]);
    auto* desc        = reinterpret_cast<__gm__ const uint64_t*>(ios[3]);
    auto* proposed_gm = reinterpret_cast<__gm__ int64_t*>(ios[4]);
    auto* verify_gm   = reinterpret_cast<__gm__ int64_t*>(ios[5]);
    auto* ws          = reinterpret_cast<__gm__ uint8_t*>(ios[6]);

    if (h_u8 == nullptr || pre_gm == nullptr || anchor_gm == nullptr ||
        desc == nullptr || proposed_gm == nullptr || ws == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kDraftTailDescWords * sizeof(uint64_t));

    auto* norm_u8             = reinterpret_cast<__gm__ uint8_t*>(desc[0]);
    auto* b_mx4               = reinterpret_cast<__gm__ uint8_t*>(desc[1]);
    auto* w_bf16              = reinterpret_cast<__gm__ bfloat16_t*>(desc[2]);
    auto* markov_embed_u8     = reinterpret_cast<__gm__ uint8_t*>(desc[3]);
    auto* markov_head_bf16_u8 = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* opt_out_head_gm     = reinterpret_cast<__gm__ float*>(desc[5]);
    auto* opt_out_logits_gm   = reinterpret_cast<__gm__ float*>(desc[6]);
    auto* opt_out_pairs_gm    = reinterpret_cast<__gm__ float*>(desc[7]);

    const uint64_t w16 = desc[16];
    const uint64_t w17 = desc[17];
    const uint64_t w18 = desc[18];
    const uint64_t w19 = desc[19];

    const unsigned bs        = static_cast<unsigned>(w16 & 0xffffffffull);
    const unsigned steps     = static_cast<unsigned>(w16 >> 32);
    const uint32_t raw_flags = static_cast<uint32_t>(w17 & 0xffffffffull);
    const unsigned N         = static_cast<unsigned>(w17 >> 32);
    const unsigned offset    = static_cast<unsigned>(w18 & 0xffffffffull);
    const float eps          = dsv41::u32_as_f32(static_cast<uint32_t>(w18 >> 32));
    const unsigned rank      = static_cast<unsigned>(w19 & 0xffffffffull);
    const bool with_mte      = ((w19 >> 32) != 0ull);

    if (norm_u8 == nullptr || b_mx4 == nullptr || markov_embed_u8 == nullptr ||
        markov_head_bf16_u8 == nullptr || bs == 0u || bs > 8u ||
        steps == 0u || steps > 8u || bs * steps > 64u ||
        N < 32u || (N & 31u) != 0u || N > 16384u) {
        return;
    }

    auto* w0 = with_mte ? reinterpret_cast<__gm__ uint32_t*>(desc[8])  : nullptr;
    auto* w1 = with_mte ? reinterpret_cast<__gm__ uint32_t*>(desc[9])  : nullptr;
    auto* w2 = with_mte ? reinterpret_cast<__gm__ uint32_t*>(desc[10]) : nullptr;
    auto* w3 = with_mte ? reinterpret_cast<__gm__ uint32_t*>(desc[11]) : nullptr;
    auto* w4 = with_mte ? reinterpret_cast<__gm__ uint32_t*>(desc[12]) : nullptr;
    auto* w5 = with_mte ? reinterpret_cast<__gm__ uint32_t*>(desc[13]) : nullptr;
    auto* w6 = with_mte ? reinterpret_cast<__gm__ uint32_t*>(desc[14]) : nullptr;
    auto* w7 = with_mte ? reinterpret_cast<__gm__ uint32_t*>(desc[15]) : nullptr;
    if (with_mte && (rank >= ag_epilogue::kWorld || w0 == nullptr)) {
        return;
    }

    const uint32_t body_flags = raw_flags & (
        ag_epilogue::MX4_FLAG_EMBED_FP32
        | ag_epilogue::MX4_FLAG_NORM_BF16
        | ag_epilogue::MX4_FLAG_TOP16
        | ag_epilogue::MX4_FLAG_ANCHOR_STRIDE_STEPS
        | ag_epilogue::MX4_FLAG_ANCHOR_I32);
    __gm__ int64_t* opt_block_gm = ((raw_flags & kFlagWriteVerifyIds) != 0u) ? verify_gm : nullptr;

    ag_epilogue::draft_tail_mx4_mb_body<true>(
        h_u8, pre_gm, norm_u8, b_mx4, w_bf16,
        anchor_gm, markov_embed_u8, markov_head_bf16_u8,
        proposed_gm, opt_block_gm,
        opt_out_head_gm, opt_out_logits_gm, opt_out_pairs_gm, ws,
        bs, steps, body_flags, N, offset, eps,
        rank, w0, w1, w2, w3, w4, w5, w6, w7);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_draft_tail_mx4_mb() {
    dsv41_draft_tail_mx4_mb_impl(nullptr);
}
