// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash Multi-Batch Indexed Q-Prologue
// (`dsv41_indexed_q_prologue_mb`, Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// Dispatches all 3 Target Verify `with_hc` modes via `desc_u64[11]`:
//   - with_hc == 0: L14 Engram (x already prepared in y_io_in; no mHC) -> `<false, false>`
//   - with_hc == 1: full mHC + wq_a + weights_proj + RoPE + MXFP4      -> `<true, false>`
//   - with_hc == 2: PreCollapsed FuseCol (L2/8/20/24/28/32/36)         -> `<true, true>`
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..13] (6 inputs + 8 outputs = 14 slots << PK_IO_CAPACITY=32):
//      0: h_in          [T, 4, 5120] BF16
//      1: pre_in        [T, 4] FP32
//      2: pos_t         [T] INT64
//      3: attn_ws_in    [WS_TOTAL_BYTES] UINT8 (carries FuseCol pre_raw/pre_ss when with_hc==2)
//      4: y_io_in       [T, 5120] BF16 (input x when with_hc==0; in-place output when with_hc in {1,2})
//      5: desc_u64      [24] INT64 (packed weights + scalars; DCCI-invalidated on entry)
//      6: y_io_out      [T, 5120] BF16 (detached alias of y_io_in)
//      7: hc_nxt        [T, 4] FP32
//      8: hc_post       [T, 4] FP32
//      9: hc_comb       [T, 4, 4] FP32
//     10: q_packed_out  [T, 32, 64] UINT8
//     11: descale_q_out [T, 32, 4] UINT8
//     12: head_w_out    [T, 32] FP32
//     13: attn_ws_out   [WS_TOTAL_BYTES] UINT8 (detached alias of attn_ws_in; carries a_in/both_f32 to attn)
// 4. desc_u64[0..23] layout:
//      [0..1]   b_in, sb_in
//      [2]      qn
//      [3..4]   b_idx_q, sb_idx_q
//      [5]      w_proj
//      [6]      rope_table
//      [7..10]  fn_dual, hc_base, hc_scale, hc_norm
//      [11]     T | (with_hc << 32)
//      [12]     bits(eps) | (bits(hc_eps) << 32)
//      [13]     bits(hc_rms_eps) | (hc_rounds << 32)
//      [14]     bits(hw_scale) | (0 << 32)
//      [15..23] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "attn_normal_mb_kernel.h"

namespace {
constexpr uint64_t kIdxQPrologueDescWords = 24ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_indexed_q_prologue_mb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_gm          = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* pre_gm        = reinterpret_cast<__gm__ float*>(ios[1]);
    auto* pos_i64       = reinterpret_cast<__gm__ int64_t*>(ios[2]);
    auto* attn_ws_in    = reinterpret_cast<__gm__ uint8_t*>(ios[3]);
    auto* y_io_in       = reinterpret_cast<__gm__ bfloat16_t*>(ios[4]);
    auto* desc          = reinterpret_cast<__gm__ const uint64_t*>(ios[5]);
    auto* y_io_out      = reinterpret_cast<__gm__ bfloat16_t*>(ios[6]);
    auto* next_gm       = reinterpret_cast<__gm__ float*>(ios[7]);
    auto* post_gm       = reinterpret_cast<__gm__ float*>(ios[8]);
    auto* comb_gm       = reinterpret_cast<__gm__ float*>(ios[9]);
    auto* q_packed_out  = reinterpret_cast<__gm__ uint8_t*>(ios[10]);
    auto* descale_q_out = reinterpret_cast<__gm__ uint8_t*>(ios[11]);
    auto* head_w_out    = reinterpret_cast<__gm__ float*>(ios[12]);
    auto* attn_ws_out   = reinterpret_cast<__gm__ uint8_t*>(ios[13]);

    if (pos_i64 == nullptr || desc == nullptr ||
        q_packed_out == nullptr || descale_q_out == nullptr || head_w_out == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kIdxQPrologueDescWords * sizeof(uint64_t));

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

    const uint64_t w11 = desc[11];
    const uint64_t w12 = desc[12];
    const uint64_t w13 = desc[13];
    const uint64_t w14 = desc[14];

    const unsigned T         = static_cast<unsigned>(w11 & 0xffffffffull);
    const unsigned with_hc   = static_cast<unsigned>(w11 >> 32);
    const float eps          = dsv41::u32_as_f32(static_cast<uint32_t>(w12 & 0xffffffffull));
    const float hc_eps       = dsv41::u32_as_f32(static_cast<uint32_t>(w12 >> 32));
    const float hc_rms_eps   = dsv41::u32_as_f32(static_cast<uint32_t>(w13 & 0xffffffffull));
    const unsigned hc_rounds = static_cast<unsigned>(w13 >> 32);
    const float hw_scale     = dsv41::u32_as_f32(static_cast<uint32_t>(w14 & 0xffffffffull));

    __gm__ uint8_t* ws        = (attn_ws_out != nullptr) ? attn_ws_out : attn_ws_in;
    __gm__ bfloat16_t* y_io   = (y_io_out != nullptr) ? y_io_out : y_io_in;

    if (T == 0u || T > ag_attn_mb::kMaxT || with_hc > 2u || ws == nullptr || y_io == nullptr ||
        b_in == nullptr || sb_in == nullptr || qn == nullptr ||
        b_idx_q == nullptr || sb_idx_q == nullptr || w_proj == nullptr || table == nullptr) {
        return;
    }

    if (with_hc == 0u) {
        ag_attn_mb::indexed_q_prologue_mb_body<false, false>(
            b_in, sb_in, qn, b_idx_q, sb_idx_q, w_proj, table, pos_i64, ws,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            y_io, nullptr, nullptr, nullptr,
            q_packed_out, descale_q_out, head_w_out,
            T, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale);
        return;
    }

    if (h_gm == nullptr || fn_dual == nullptr || hc_base == nullptr || hc_scale == nullptr ||
        hc_norm == nullptr || next_gm == nullptr || post_gm == nullptr || comb_gm == nullptr) {
        return;
    }
    if (with_hc == 2u) {
        ag_attn_mb::indexed_q_prologue_mb_body<true, true>(
            b_in, sb_in, qn, b_idx_q, sb_idx_q, w_proj, table, pos_i64, ws,
            h_gm, pre_gm, fn_dual, hc_base, hc_scale, hc_norm,
            y_io, next_gm, post_gm, comb_gm,
            q_packed_out, descale_q_out, head_w_out,
            T, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale);
    } else {
        if (pre_gm == nullptr) {
            return;
        }
        ag_attn_mb::indexed_q_prologue_mb_body<true, false>(
            b_in, sb_in, qn, b_idx_q, sb_idx_q, w_proj, table, pos_i64, ws,
            h_gm, pre_gm, fn_dual, hc_base, hc_scale, hc_norm,
            y_io, next_gm, post_gm, comb_gm,
            q_packed_out, descale_q_out, head_w_out,
            T, eps, hc_eps, hc_rms_eps, hc_rounds, hw_scale);
    }
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_indexed_q_prologue_mb() {
    dsv41_indexed_q_prologue_mb_impl(nullptr);
}
