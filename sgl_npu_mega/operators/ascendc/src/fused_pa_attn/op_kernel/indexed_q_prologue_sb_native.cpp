// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash BS=1 (T=6)
// Fused Indexed MLA Q-Prologue (mHC + wq_a + q_norm + weights_proj + idx_wq_b + RoPE + MXFP4)
// (`dsv41_indexed_q_prologue_sb`, Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// Dispatches all 3 MergeModes via desc_u64[13]:
//   - merge_mode == 0: Stage-0 mHC (no deferred MoE pending) -> `<0u>`
//   - merge_mode == 1: Stage-0 mHC fusing prev MoE deferred pending (L2/8/20/24/28/32/36) -> `<1u>`
//   - merge_mode == 2: Pre-computed y from Engram mhc_boundary (L14) -> `<2u>`
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..14] (7 inputs + 8 outputs = 15 slots <= 16 << PK_IO_CAPACITY=32):
//      0: h_in          [6, 4, 5120] BF16 ([1] dummy when merge_mode == 2)
//      1: pre_in        [6, 4] FP32 ([1] dummy when merge_mode == 2)
//      2: x_or_y_in     [6, 5120] FP32 (x_pend when mm==1) or BF16 (y_in when mm==2) or [1] dummy (mm==0)
//      3: post_pend_in  [6, 4] FP32 ([1] dummy when merge_mode != 1)
//      4: comb_pend_in  [6, 4, 4] FP32 ([1] dummy when merge_mode != 1)
//      5: positions     [6] INT64
//      6: desc_u64      [24] INT64 (weights + pa_attn_ws + hc_tmp + scalars; DCCI on entry)
//      7: res_out       [6, 4, 5120] BF16 (written when mm==1; [1] dummy otherwise)
//      8: y_out         [6, 5120] BF16 (written when mm<2; [1] dummy when mm==2)
//      9: next_pre_out  [6, 4] FP32 (written when mm<2; [1] dummy when mm==2)
//     10: next_post_out [6, 4] FP32 (written when mm<2; [1] dummy when mm==2)
//     11: next_comb_out [6, 4, 4] FP32 (written when mm<2; [1] dummy when mm==2)
//     12: q_packed_out  [6, 32, 64] UINT8
//     13: descale_q_out [6, 32, 4] UINT8
//     14: head_w_out    [6, 32] FP32
// 4. desc_u64[0..23] layout:
//      [0..6]   b_in, sb_in, qn, b_idx_q, sb_idx_q, w_proj, rope_table
//      [7..10]  fn_dual, hc_base, hc_scale, hc_norm (0 when merge_mode == 2)
//      [11..12] ws (pa_attn_ws 6 MiB), tmp_hc (hc_tmp 106,496 f32)
//      [13]     merge_mode | (x_is_fp32 << 32)
//      [14]     bits(eps) | (bits(hc_eps) << 32)
//      [15]     bits(hc_rms_eps) | (hc_rounds << 32)
//      [16]     bits(hw_scale) | (0 << 32)
//      [17..23] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "attn_normal_kernel.h"

namespace {
constexpr uint64_t kIdxQPrologueSbDescWords = 24ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_indexed_q_prologue_sb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_gm          = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* pre_gm        = reinterpret_cast<__gm__ float*>(ios[1]);
    auto* x_or_y_u8     = reinterpret_cast<__gm__ uint8_t*>(ios[2]);
    auto* post_pend_gm  = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* comb_pend_gm  = reinterpret_cast<__gm__ float*>(ios[4]);
    auto* pos_i64       = reinterpret_cast<__gm__ int64_t*>(ios[5]);
    auto* desc          = reinterpret_cast<__gm__ const uint64_t*>(ios[6]);
    auto* res_out       = reinterpret_cast<__gm__ bfloat16_t*>(ios[7]);
    auto* y_out         = reinterpret_cast<__gm__ bfloat16_t*>(ios[8]);
    auto* next_pre_out  = reinterpret_cast<__gm__ float*>(ios[9]);
    auto* next_post_out = reinterpret_cast<__gm__ float*>(ios[10]);
    auto* next_comb_out = reinterpret_cast<__gm__ float*>(ios[11]);
    auto* q_packed_out  = reinterpret_cast<__gm__ uint8_t*>(ios[12]);
    auto* descale_q_out = reinterpret_cast<__gm__ uint8_t*>(ios[13]);
    auto* head_w_out    = reinterpret_cast<__gm__ float*>(ios[14]);

    if (pos_i64 == nullptr || desc == nullptr ||
        q_packed_out == nullptr || descale_q_out == nullptr || head_w_out == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kIdxQPrologueSbDescWords * sizeof(uint64_t));

    auto* b_in     = reinterpret_cast<__gm__ uint8_t*>(desc[0]);
    auto* sb_in    = reinterpret_cast<__gm__ uint8_t*>(desc[1]);
    auto* qn       = reinterpret_cast<__gm__ bfloat16_t*>(desc[2]);
    auto* b_idx_q  = reinterpret_cast<__gm__ uint8_t*>(desc[3]);
    auto* sb_idx_q = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* w_proj   = reinterpret_cast<__gm__ bfloat16_t*>(desc[5]);
    auto* table    = reinterpret_cast<__gm__ float*>(desc[6]);
    auto* fn_dual  = reinterpret_cast<__gm__ bfloat16_t*>(desc[7]);
    auto* hc_base  = reinterpret_cast<__gm__ float*>(desc[8]);
    auto* hc_scale = reinterpret_cast<__gm__ float*>(desc[9]);
    auto* hc_norm  = reinterpret_cast<__gm__ float*>(desc[10]);
    auto* ws       = reinterpret_cast<__gm__ uint8_t*>(desc[11]);
    auto* tmp_hc   = reinterpret_cast<__gm__ float*>(desc[12]);

    const uint64_t w13 = desc[13];
    const uint64_t w14 = desc[14];
    const uint64_t w15 = desc[15];
    const uint64_t w16 = desc[16];

    const unsigned merge_mode = static_cast<unsigned>(w13 & 0xffffffffull);
    const unsigned x_is_fp32  = static_cast<unsigned>(w13 >> 32);
    const float eps           = dsv41::u32_as_f32(static_cast<uint32_t>(w14 & 0xffffffffull));
    const float hc_eps        = dsv41::u32_as_f32(static_cast<uint32_t>(w14 >> 32));
    const float hc_rms_eps    = dsv41::u32_as_f32(static_cast<uint32_t>(w15 & 0xffffffffull));
    const unsigned hc_rounds  = static_cast<unsigned>(w15 >> 32);
    const float hw_scale      = dsv41::u32_as_f32(static_cast<uint32_t>(w16 & 0xffffffffull));

    if (merge_mode > 2u || ws == nullptr || b_in == nullptr || sb_in == nullptr ||
        qn == nullptr || b_idx_q == nullptr || sb_idx_q == nullptr ||
        w_proj == nullptr || table == nullptr) {
        return;
    }

    if (merge_mode == 2u) {
        auto* y_in_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(x_or_y_u8);
        if (y_in_bf16 == nullptr) {
            return;
        }
        ag_normal::run_indexed_q_prologue_body<2u>(
            b_in, sb_in, qn, b_idx_q, sb_idx_q, w_proj, table, pos_i64, ws,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, y_in_bf16,
            nullptr, nullptr, nullptr, nullptr,
            q_packed_out, descale_q_out, head_w_out,
            0u, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale);
        return;
    }

    if (h_gm == nullptr || pre_gm == nullptr || fn_dual == nullptr ||
        hc_base == nullptr || hc_scale == nullptr || hc_norm == nullptr ||
        tmp_hc == nullptr || y_out == nullptr || next_pre_out == nullptr ||
        next_post_out == nullptr || next_comb_out == nullptr) {
        return;
    }

    if (merge_mode == 0u) {
        ag_normal::run_indexed_q_prologue_body<0u>(
            b_in, sb_in, qn, b_idx_q, sb_idx_q, w_proj, table, pos_i64, ws,
            h_gm, pre_gm, fn_dual, nullptr, nullptr, nullptr,
            hc_base, hc_scale, hc_norm, nullptr, y_out,
            next_pre_out, next_post_out, next_comb_out, tmp_hc,
            q_packed_out, descale_q_out, head_w_out,
            0u, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale);
        return;
    }

    if (x_or_y_u8 == nullptr || post_pend_gm == nullptr || comb_pend_gm == nullptr ||
        res_out == nullptr) {
        return;
    }
    ag_normal::run_indexed_q_prologue_body<1u>(
        b_in, sb_in, qn, b_idx_q, sb_idx_q, w_proj, table, pos_i64, ws,
        h_gm, pre_gm, fn_dual, x_or_y_u8, post_pend_gm, comb_pend_gm,
        hc_base, hc_scale, hc_norm, res_out, y_out,
        next_pre_out, next_post_out, next_comb_out, tmp_hc,
        q_packed_out, descale_q_out, head_w_out,
        x_is_fp32, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_indexed_q_prologue_sb() {
    dsv41_indexed_q_prologue_sb_impl(nullptr);
}
