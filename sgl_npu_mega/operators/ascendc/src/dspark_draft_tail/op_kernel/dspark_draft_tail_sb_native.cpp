// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash BS=1 (T=5)
// Fused Stage-2 Deferred FFN Post-Merge + MXFP8 Vocab + 5-Step Markov Cube Draft Tail
// (`dsv41_draft_tail_sb`, Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..9] (7 inputs + 2 outputs + 1 recyclable workspace = 10 slots <= 16 << PK_IO_CAPACITY=32):
//      0: h_in          [5, 4, 5120] BF16
//      1: x_pend_in     [5, 5120] FP32 (or BF16 if x_is_fp32 == 0)
//      2: post_pend_in  [6, 4] FP32 (6 rows padded for 24-float aligned load)
//      3: comb_pend_in  [5, 4, 4] FP32
//      4: pre_in        [6, 4] FP32 (6 rows padded for 24-float aligned load)
//      5: anchor        [1 or 5] INT64 or INT32 (reads element [0])
//      6: desc_u64      [24] INT64 (weights + windows + scalars; DCCI on entry)
//      7: proposed      [1, steps] INT64
//      8: verify_ids    [1, 1 + steps] INT64 (written when flags & (1 << 3))
//      9: ws            [EPI_WS_BYTES = 4,718,592] UINT8 (recyclable workspace)
// 4. desc_u64[0..23] layout:
//      [0]      norm_f32
//      [1..2]   b_mx (tail_lm_b), sb_mx (tail_lm_sb)
//      [3..4]   markov_embed, markov_head_bf16
//      [5..6]   opt_out_head (0), opt_out_logits (0)
//      [7..14]  windows[0..7] (0 when with_comm == 0)
//      [15]     B_in | (steps << 32)
//      [16]     ffn_slots | (flags << 32)
//               flags: bit 0=with_comm, bit 1=x_is_fp32, bit 2=embed_is_fp32,
//                      bit 3=write_verify_ids, bit 4=anchor_is_i32
//      [17]     N | (offset << 32)
//      [18]     rank | (bits(eps) << 32)
//      [19..23] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "dspark_draft_tail_kernel.h"

namespace {
constexpr uint64_t kDraftTailSbDescWords = 24ull;
constexpr uint32_t kSbTailFlagWithComm       = 1u << 0;
constexpr uint32_t kSbTailFlagXIsFp32        = 1u << 1;
constexpr uint32_t kSbTailFlagEmbedIsFp32    = 1u << 2;
constexpr uint32_t kSbTailFlagWriteVerifyIds = 1u << 3;
constexpr uint32_t kSbTailFlagAnchorIsI32    = 1u << 4;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_draft_tail_sb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_u8        = reinterpret_cast<__gm__ uint8_t*>(ios[0]);
    auto* x_u8        = reinterpret_cast<__gm__ uint8_t*>(ios[1]);
    auto* post_gm     = reinterpret_cast<__gm__ float*>(ios[2]);
    auto* comb_gm     = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* pre_gm      = reinterpret_cast<__gm__ float*>(ios[4]);
    auto* anchor_gm   = reinterpret_cast<__gm__ int64_t*>(ios[5]);
    auto* desc        = reinterpret_cast<__gm__ const uint64_t*>(ios[6]);
    auto* proposed_gm = reinterpret_cast<__gm__ int64_t*>(ios[7]);
    auto* verify_gm   = reinterpret_cast<__gm__ int64_t*>(ios[8]);
    auto* ws          = reinterpret_cast<__gm__ uint8_t*>(ios[9]);

    if (h_u8 == nullptr || x_u8 == nullptr || post_gm == nullptr ||
        comb_gm == nullptr || pre_gm == nullptr || anchor_gm == nullptr ||
        desc == nullptr || proposed_gm == nullptr || ws == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kDraftTailSbDescWords * sizeof(uint64_t));

    auto* norm_gm             = reinterpret_cast<__gm__ float*>(desc[0]);
    auto* b_mx                = reinterpret_cast<__gm__ uint8_t*>(desc[1]);
    auto* sb_mx               = reinterpret_cast<__gm__ uint8_t*>(desc[2]);
    auto* markov_embed_u8     = reinterpret_cast<__gm__ uint8_t*>(desc[3]);
    auto* markov_head_bf16_u8 = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* opt_out_head_gm     = reinterpret_cast<__gm__ float*>(desc[5]);
    auto* opt_out_logits_gm   = reinterpret_cast<__gm__ float*>(desc[6]);

    const uint64_t w15 = desc[15];
    const uint64_t w16 = desc[16];
    const uint64_t w17 = desc[17];
    const uint64_t w18 = desc[18];

    const unsigned B_in       = static_cast<unsigned>(w15 & 0xffffffffull);
    const unsigned steps      = static_cast<unsigned>(w15 >> 32);
    const unsigned ffn_slots  = static_cast<unsigned>(w16 & 0xffffffffull);
    const uint32_t flags      = static_cast<uint32_t>(w16 >> 32);
    const unsigned N          = static_cast<unsigned>(w17 & 0xffffffffull);
    const unsigned offset     = static_cast<unsigned>(w17 >> 32);
    const unsigned rank       = static_cast<unsigned>(w18 & 0xffffffffull);
    const float eps           = dsv41::u32_as_f32(static_cast<uint32_t>(w18 >> 32));

    const bool with_comm      = (flags & kSbTailFlagWithComm) != 0u;
    const unsigned x_is_fp32  = (flags & kSbTailFlagXIsFp32) != 0u ? 1u : 0u;
    const unsigned emb_is_f32 = (flags & kSbTailFlagEmbedIsFp32) != 0u ? 1u : 0u;
    const bool write_vids     = (flags & kSbTailFlagWriteVerifyIds) != 0u;
    const bool anchor_is_i32  = (flags & kSbTailFlagAnchorIsI32) != 0u;

    if (norm_gm == nullptr || b_mx == nullptr || sb_mx == nullptr ||
        markov_embed_u8 == nullptr || markov_head_bf16_u8 == nullptr ||
        B_in == 0u || B_in > 9u || steps == 0u || steps > 8u ||
        (ffn_slots != 1u && ffn_slots != 7u) ||
        N < 32u || (N & 31u) != 0u || N > 16384u) {
        return;
    }

    auto* w0 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[7])  : nullptr;
    auto* w1 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[8])  : nullptr;
    auto* w2 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[9])  : nullptr;
    auto* w3 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[10]) : nullptr;
    auto* w4 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[11]) : nullptr;
    auto* w5 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[12]) : nullptr;
    auto* w6 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[13]) : nullptr;
    auto* w7 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[14]) : nullptr;
    if (with_comm && (rank >= ag_epilogue::kWorld || w0 == nullptr)) {
        return;
    }

    __gm__ int64_t* opt_block_gm = write_vids ? verify_gm : nullptr;
    if (with_comm) {
        ag_epilogue::draft_tail_body<true>(
            h_u8, x_u8, post_gm, comb_gm, pre_gm, norm_gm,
            b_mx, sb_mx, anchor_gm, markov_embed_u8, markov_head_bf16_u8,
            proposed_gm, opt_block_gm, opt_out_head_gm, opt_out_logits_gm, ws,
            B_in, steps, ffn_slots, x_is_fp32, eps, N, offset, emb_is_f32, rank,
            w0, w1, w2, w3, w4, w5, w6, w7, anchor_is_i32);
    } else {
        ag_epilogue::draft_tail_body<false>(
            h_u8, x_u8, post_gm, comb_gm, pre_gm, norm_gm,
            b_mx, sb_mx, anchor_gm, markov_embed_u8, markov_head_bf16_u8,
            proposed_gm, opt_block_gm, opt_out_head_gm, opt_out_logits_gm, ws,
            B_in, steps, ffn_slots, x_is_fp32, eps, N, offset, emb_is_f32, 0u,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            anchor_is_i32);
    }
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_draft_tail_sb() {
    dsv41_draft_tail_sb_impl(nullptr);
}
