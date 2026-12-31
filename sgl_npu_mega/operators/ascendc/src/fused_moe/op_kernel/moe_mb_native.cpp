// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash Multi-Batch MoE + mHC
// (Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// Compile-time variant selection:
//   - Default (`!defined(DSV41_MOE_TARGET)`):
//       `dsv41_draft_moe_mb` -> Draft MoE (`<true, 128u, 3u>`)
//   - With `-DDSV41_MOE_TARGET=1`:
//       `dsv41_target_moe_mb` -> Target MoE (`<true, moe_mb::E_TARGET, 6u>` = `<true, 384u, 6u>`)
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..12] (9 inputs + 4 outputs = 13 slots << PK_IO_CAPACITY=32):
//      0: h_in             [rows, 4, 5120] BF16
//      1: attn_in          [rows, 5120] BF16
//      2: hc_post          [rows, 4] FP32
//      3: hc_comb          [rows, 4, 4] FP32
//      4: hc_pre           [rows, 4] FP32
//      5: out_res_in       [rows, 4, 5120] BF16 (carries FuseExpand result; updated in-place)
//      6: moe_ws_misc_in   [WS_MISC_BYTES] UINT8 (carries FuseExpand raw/ss)
//      7: next_attn_ws_in  [WS_TOTAL_BYTES] UINT8 (carries FuseCol target for next attn)
//      8: desc_u64         [32] INT64 (weights + scratch + windows[0..7] + scalars; DCCI on entry)
//      9: out_res_out      [rows, 4, 5120] BF16 (detached alias of out_res_in)
//     10: out_pre          [rows, 4] FP32
//     11: moe_ws_misc_out  [WS_MISC_BYTES] UINT8 (detached alias of moe_ws_misc_in)
//     12: next_attn_ws_out [WS_TOTAL_BYTES] UINT8 (detached alias of next_attn_ws_in)
// 4. desc_u64[0..31] layout:
//      [0..3]   gate, bias, shup, shdown
//      [4..8]   b, sb, db, dsb, table (mx4 lut)
//      [9..12]  fn_dual, base, hc_scale, norm
//      [13..15] out_bf16, next_post, next_comb (scratch / optional parity buffers)
//      [16..17] ws_a_task, ws_sa_task
//      [18..25] windows[0..7] (0 when with_comm == 0)
//      [26]     rows | (rank << 32)
//      [27]     flags | (bits(temp) << 32)
//      [28]     bits(scale) | (bits(eps) << 32)
//      [29]     bits(rms) | (0 << 32)
//      [30..31] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "moe_mb_kernel.h"

#ifdef DSV41_MOE_TARGET
#define DSV41_MOE_EXPERTS    moe_mb::E_TARGET
#define DSV41_MOE_TOPK       6u
#define DSV41_MOE_IMPL_NAME  dsv41_target_moe_mb_impl
#define DSV41_MOE_ENTRY_NAME dsv41_target_moe_mb
#else
#define DSV41_MOE_EXPERTS    128u
#define DSV41_MOE_TOPK       3u
#define DSV41_MOE_IMPL_NAME  dsv41_draft_moe_mb_impl
#define DSV41_MOE_ENTRY_NAME dsv41_draft_moe_mb
#endif

namespace {
constexpr uint64_t kMoeDescWords = 32ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void DSV41_MOE_IMPL_NAME(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h                = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* attn_u8          = reinterpret_cast<__gm__ uint8_t*>(ios[1]);
    auto* post             = reinterpret_cast<__gm__ float*>(ios[2]);
    auto* comb             = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* pre              = reinterpret_cast<__gm__ float*>(ios[4]);
    auto* out_res_in       = reinterpret_cast<__gm__ bfloat16_t*>(ios[5]);
    auto* moe_ws_misc_in   = reinterpret_cast<__gm__ uint8_t*>(ios[6]);
    auto* next_attn_ws_in  = reinterpret_cast<__gm__ uint8_t*>(ios[7]);
    auto* desc             = reinterpret_cast<__gm__ const uint64_t*>(ios[8]);
    auto* out_res_out      = reinterpret_cast<__gm__ bfloat16_t*>(ios[9]);
    auto* next_pre         = reinterpret_cast<__gm__ float*>(ios[10]);
    auto* moe_ws_misc_out  = reinterpret_cast<__gm__ uint8_t*>(ios[11]);
    auto* next_attn_ws_out = reinterpret_cast<__gm__ uint8_t*>(ios[12]);

    if (h == nullptr || attn_u8 == nullptr || post == nullptr || comb == nullptr ||
        pre == nullptr || desc == nullptr || next_pre == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kMoeDescWords * sizeof(uint64_t));

    auto* gate       = reinterpret_cast<__gm__ bfloat16_t*>(desc[0]);
    auto* bias       = reinterpret_cast<__gm__ float*>(desc[1]);
    auto* shup       = reinterpret_cast<__gm__ bfloat16_t*>(desc[2]);
    auto* shdown     = reinterpret_cast<__gm__ bfloat16_t*>(desc[3]);
    auto* b          = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* sb         = reinterpret_cast<__gm__ uint8_t*>(desc[5]);
    auto* db         = reinterpret_cast<__gm__ uint8_t*>(desc[6]);
    auto* dsb        = reinterpret_cast<__gm__ uint8_t*>(desc[7]);
    auto* table      = reinterpret_cast<__gm__ uint8_t*>(desc[8]);
    auto* fn_dual    = reinterpret_cast<__gm__ bfloat16_t*>(desc[9]);
    auto* base       = reinterpret_cast<__gm__ float*>(desc[10]);
    auto* hc_scale   = reinterpret_cast<__gm__ float*>(desc[11]);
    auto* norm       = reinterpret_cast<__gm__ float*>(desc[12]);
    auto* out_bf16   = reinterpret_cast<__gm__ bfloat16_t*>(desc[13]);
    auto* next_post  = reinterpret_cast<__gm__ float*>(desc[14]);
    auto* next_comb  = reinterpret_cast<__gm__ float*>(desc[15]);
    auto* ws_a_task  = reinterpret_cast<__gm__ uint8_t*>(desc[16]);
    auto* ws_sa_task = reinterpret_cast<__gm__ uint8_t*>(desc[17]);

    const uint64_t w26 = desc[26];
    const uint64_t w27 = desc[27];
    const uint64_t w28 = desc[28];
    const uint64_t w29 = desc[29];

    const unsigned rows  = static_cast<unsigned>(w26 & 0xffffffffull);
    const unsigned rank  = static_cast<unsigned>(w26 >> 32);
    const unsigned flags = static_cast<unsigned>(w27 & 0xffffffffull);
    const float temp     = dsv41::u32_as_f32(static_cast<uint32_t>(w27 >> 32));
    const float scale    = dsv41::u32_as_f32(static_cast<uint32_t>(w28 & 0xffffffffull));
    const float eps      = dsv41::u32_as_f32(static_cast<uint32_t>(w28 >> 32));
    const float rms      = dsv41::u32_as_f32(static_cast<uint32_t>(w29 & 0xffffffffull));

    if (rows == 0u || rows > moe_mb::MAX_ROWS || rank >= moe_mb::kWorld || !(temp > 0.f)) {
        return;
    }

    const bool with_comm = (flags & 4u) != 0u;
    auto* w0 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[18]) : nullptr;
    auto* w1 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[19]) : nullptr;
    auto* w2 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[20]) : nullptr;
    auto* w3 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[21]) : nullptr;
    auto* w4 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[22]) : nullptr;
    auto* w5 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[23]) : nullptr;
    auto* w6 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[24]) : nullptr;
    auto* w7 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[25]) : nullptr;
    if (with_comm && w0 == nullptr) {
        return;
    }

    __gm__ bfloat16_t* out_res = (out_res_out != nullptr) ? out_res_out : out_res_in;
    __gm__ uint8_t* ws_misc = (moe_ws_misc_out != nullptr) ? moe_ws_misc_out : moe_ws_misc_in;
    const bool has_next_attn_ws = (flags & (1u << 4)) != 0u;
    __gm__ uint8_t* next_attn_ws = has_next_attn_ws
        ? ((next_attn_ws_out != nullptr) ? next_attn_ws_out : next_attn_ws_in)
        : nullptr;

    if (out_res == nullptr || ws_misc == nullptr || ws_a_task == nullptr || ws_sa_task == nullptr ||
        out_bf16 == nullptr || next_post == nullptr || next_comb == nullptr) {
        return;
    }

    moe_mb::moe_mb_body<true, DSV41_MOE_EXPERTS, DSV41_MOE_TOPK>(
        gate, bias, shup, shdown, b, sb, db, dsb, table,
        fn_dual, base, hc_scale, norm,
        h, attn_u8, post, comb, pre,
        out_res, out_bf16, next_pre, next_post, next_comb,
        ws_misc, ws_a_task, ws_sa_task,
        rows, rank, flags, temp, scale, eps, rms,
        w0, w1, w2, w3, w4, w5, w6, w7, next_attn_ws);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void DSV41_MOE_ENTRY_NAME() {
    DSV41_MOE_IMPL_NAME(nullptr);
}
