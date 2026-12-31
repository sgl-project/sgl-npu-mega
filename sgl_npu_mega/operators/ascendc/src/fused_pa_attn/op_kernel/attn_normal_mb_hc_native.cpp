// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash Multi-Batch mHC + Attention
// (Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// Compile-time variant selection (1 instantiation per .o -> minimal AIV ICache & fast compile):
//   - Default (`!defined(DSV41_ATTN_TARGET)`):
//       `dsv41_attn_normal_mb_hc` -> Draft 608B Ori-KV + WoA TN=64 (`<true, true, true>`)
//   - With `-DDSV41_ATTN_TARGET=1`:
//       `dsv41_target_attn_normal_mb_hc` -> Target 544B Ori-KV + WoA TN=32 (`<true, false, false>`)
// Both variants dynamically support `with_comm=1` (TP8 MTE64 + FuseExpand) AND `with_comm=0`
// (single-rank local mode) via `flags & 1u` inside `attn_normal_mb_hc_body`.
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..15] (9 inputs + 7 outputs = 16 slots << PK_IO_CAPACITY=32):
//      0: h_in            [T, 4, 5120] BF16
//      1: pre_in          [T, 4] FP32
//      2: pos_t           [T] INT64
//      3: ori_kv          [num_pages, page_size, 608 or 544] UINT8
//      4: swa_pt          [bs, swa_pt_stride] INT32
//      5: attn_ws_in      [WS_TOTAL_BYTES] UINT8 (carries FuseCol pre_raw/pre_ss from prev MoE)
//      6: moe_ws_misc_in  [WS_MISC_BYTES] UINT8 (in-place target for FuseExpand)
//      7: out_res_in      [T, 4, 5120] BF16 (in-place target for FuseExpand)
//      8: desc_u64        [48] INT64 (weights + windows[0..7] + scalars; DCCI-invalidated on entry)
//      9: attn_out        [T, 5120] BF16
//     10: hc_nxt          [T, 4] FP32
//     11: hc_post         [T, 4] FP32
//     12: hc_comb         [T, 4, 4] FP32
//     13: out_res_out     [T, 4, 5120] BF16 (detached alias of out_res_in)
//     14: moe_ws_misc_out [WS_MISC_BYTES] UINT8 (detached alias of moe_ws_misc_in)
//     15: attn_ws_out     [WS_TOTAL_BYTES] UINT8 (detached alias of attn_ws_in)
// 4. desc_u64[0..47] layout:
//      [0..1]   b_in, sb_in
//      [2..3]   qn, kn
//      [4..5]   b_q, sb_q
//      [6..7]   b_a, sb_a
//      [8..9]   b_b, sb_b
//      [10..11] table (rope_table), sink
//      [12]     lut_fp8
//      [13]     swa_loc (optional, 0 for Draft)
//      [14..18] cmp_kv, cmp_pt, cmp_topk, cmp_topk_len, lut_fp4 (optional, 0 for Draft)
//      [19..22] fn_dual, hc_base, hc_scale, hc_norm
//      [23]     tap_gm (optional, 0 for Draft)
//      [24..31] windows[0..7] (0 when with_comm == 0)
//      [32]     bs | (n_tok << 32)
//      [33]     swa_pt_stride | (swa_max_pages << 32)
//      [34]     max_ori_slots
//      [35]     ncp | (cmp_page_size << 32)
//      [36]     cmp_pt_stride | (cmp_max_pages << 32)
//      [37]     bits(eps) | (bits(hc_eps) << 32)
//      [38]     bits(hc_rms_eps) | (hc_rounds << 32)
//      [39]     rank | (flags << 32)
//      [40..47] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "attn_normal_mb_kernel.h"

#ifdef DSV41_ATTN_TARGET
#define DSV41_ATTN_IS_V4_608 false
#define DSV41_ATTN_WOA_TN64  false
#define DSV41_ATTN_IMPL_NAME dsv41_target_attn_normal_mb_hc_impl
#define DSV41_ATTN_ENTRY_NAME dsv41_target_attn_normal_mb_hc
#else
#define DSV41_ATTN_IS_V4_608 true
#define DSV41_ATTN_WOA_TN64  true
#define DSV41_ATTN_IMPL_NAME dsv41_attn_normal_mb_hc_impl
#define DSV41_ATTN_ENTRY_NAME dsv41_attn_normal_mb_hc
#endif

namespace {
constexpr uint64_t kAttnDescWords = 48ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void DSV41_ATTN_IMPL_NAME(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_gm            = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* pre_gm          = reinterpret_cast<__gm__ float*>(ios[1]);
    auto* positions_i64   = reinterpret_cast<__gm__ int64_t*>(ios[2]);
    auto* ori_kv          = reinterpret_cast<__gm__ uint8_t*>(ios[3]);
    auto* swa_pt          = reinterpret_cast<__gm__ int32_t*>(ios[4]);
    auto* attn_ws_in      = reinterpret_cast<__gm__ uint8_t*>(ios[5]);
    auto* moe_ws_misc_in  = reinterpret_cast<__gm__ uint8_t*>(ios[6]);
    auto* out_res_in      = reinterpret_cast<__gm__ bfloat16_t*>(ios[7]);
    auto* desc            = reinterpret_cast<__gm__ const uint64_t*>(ios[8]);
#ifdef DSV41_ATTN_TARGET
    auto* cmp_topk_io     = reinterpret_cast<__gm__ int32_t*>(ios[9]);
    auto* out_bf16        = reinterpret_cast<__gm__ bfloat16_t*>(ios[10]);
    auto* next_gm         = reinterpret_cast<__gm__ float*>(ios[11]);
    auto* post_gm         = reinterpret_cast<__gm__ float*>(ios[12]);
    auto* comb_gm         = reinterpret_cast<__gm__ float*>(ios[13]);
    auto* out_res_out     = reinterpret_cast<__gm__ bfloat16_t*>(ios[14]);
    auto* moe_ws_misc_out = reinterpret_cast<__gm__ uint8_t*>(ios[15]);
    auto* attn_ws_out     = reinterpret_cast<__gm__ uint8_t*>(ios[16]);
#else
    __gm__ int32_t* cmp_topk_io = nullptr;
    auto* out_bf16        = reinterpret_cast<__gm__ bfloat16_t*>(ios[9]);
    auto* next_gm         = reinterpret_cast<__gm__ float*>(ios[10]);
    auto* post_gm         = reinterpret_cast<__gm__ float*>(ios[11]);
    auto* comb_gm         = reinterpret_cast<__gm__ float*>(ios[12]);
    auto* out_res_out     = reinterpret_cast<__gm__ bfloat16_t*>(ios[13]);
    auto* moe_ws_misc_out = reinterpret_cast<__gm__ uint8_t*>(ios[14]);
    auto* attn_ws_out     = reinterpret_cast<__gm__ uint8_t*>(ios[15]);
#endif

    if (h_gm == nullptr || pre_gm == nullptr || positions_i64 == nullptr ||
        ori_kv == nullptr || swa_pt == nullptr || desc == nullptr ||
        out_bf16 == nullptr || next_gm == nullptr || post_gm == nullptr || comb_gm == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kAttnDescWords * sizeof(uint64_t));

    auto* b_in         = reinterpret_cast<__gm__ uint8_t*>(desc[0]);
    auto* sb_in        = reinterpret_cast<__gm__ uint8_t*>(desc[1]);
    auto* qn           = reinterpret_cast<__gm__ bfloat16_t*>(desc[2]);
    auto* kn           = reinterpret_cast<__gm__ bfloat16_t*>(desc[3]);
    auto* b_q          = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* sb_q         = reinterpret_cast<__gm__ uint8_t*>(desc[5]);
    auto* b_a          = reinterpret_cast<__gm__ uint8_t*>(desc[6]);
    auto* sb_a         = reinterpret_cast<__gm__ uint8_t*>(desc[7]);
    auto* b_b          = reinterpret_cast<__gm__ uint8_t*>(desc[8]);
    auto* sb_b         = reinterpret_cast<__gm__ uint8_t*>(desc[9]);
    auto* table        = reinterpret_cast<__gm__ float*>(desc[10]);
    auto* sink         = reinterpret_cast<__gm__ float*>(desc[11]);
    auto* lut_fp8      = reinterpret_cast<__gm__ float*>(desc[12]);
    auto* swa_loc      = reinterpret_cast<__gm__ void*>(desc[13]);
    auto* cmp_kv       = reinterpret_cast<__gm__ uint8_t*>(desc[14]);
    auto* cmp_pt       = reinterpret_cast<__gm__ int32_t*>(desc[15]);
    auto* cmp_topk     = reinterpret_cast<__gm__ int32_t*>(desc[16]);
    auto* cmp_topk_len = reinterpret_cast<__gm__ int32_t*>(desc[17]);
    auto* lut_fp4      = reinterpret_cast<__gm__ float*>(desc[18]);
    auto* fn_dual      = reinterpret_cast<__gm__ bfloat16_t*>(desc[19]);
    auto* hc_base      = reinterpret_cast<__gm__ float*>(desc[20]);
    auto* hc_scale     = reinterpret_cast<__gm__ float*>(desc[21]);
    auto* hc_norm      = reinterpret_cast<__gm__ float*>(desc[22]);
    auto* tap_gm       = reinterpret_cast<__gm__ bfloat16_t*>(desc[23]);

    const uint64_t w32 = desc[32];
    const uint64_t w33 = desc[33];
    const uint64_t max_ori_slots = desc[34];
    const uint64_t w35 = desc[35];
    const uint64_t w36 = desc[36];
    const uint64_t w37 = desc[37];
    const uint64_t w38 = desc[38];
    const uint64_t w39 = desc[39];

    const unsigned bs            = static_cast<unsigned>(w32 & 0xffffffffull);
    const unsigned n_tok         = static_cast<unsigned>(w32 >> 32);
    const unsigned swa_pt_stride = static_cast<unsigned>(w33 & 0xffffffffull);
    const unsigned swa_max_pages = static_cast<unsigned>(w33 >> 32);
    const unsigned ncp           = static_cast<unsigned>(w35 & 0xffffffffull);
    const unsigned cmp_page_size = static_cast<unsigned>(w35 >> 32);
    const unsigned cmp_pt_stride = static_cast<unsigned>(w36 & 0xffffffffull);
    const unsigned cmp_max_pages = static_cast<unsigned>(w36 >> 32);
    const float eps              = dsv41::u32_as_f32(static_cast<uint32_t>(w37 & 0xffffffffull));
    const float hc_eps           = dsv41::u32_as_f32(static_cast<uint32_t>(w37 >> 32));
    const float hc_rms_eps       = dsv41::u32_as_f32(static_cast<uint32_t>(w38 & 0xffffffffull));
    const unsigned hc_rounds     = static_cast<unsigned>(w38 >> 32);
    const unsigned rank          = static_cast<unsigned>(w39 & 0xffffffffull);
    const unsigned flags         = static_cast<unsigned>(w39 >> 32);

    if (bs == 0u || bs > ag_attn_mb::kMaxBS || n_tok == 0u || n_tok > ag_attn_mb::kMaxNTok ||
        bs * n_tok > ag_attn_mb::kMaxT) {
        return;
    }
    const bool is_v4_608 = (flags & (1u << 1)) != 0u;
    const bool woa_tn64  = (flags & (1u << 5)) != 0u;
    if (is_v4_608 != DSV41_ATTN_IS_V4_608 || woa_tn64 != DSV41_ATTN_WOA_TN64) {
        return;
    }

    const bool with_comm = (flags & (1u << 0)) != 0u;
    const bool fuse_exp  = with_comm && ((flags & (1u << 7)) != 0u);
    auto* w0 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[24]) : nullptr;
    auto* w1 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[25]) : nullptr;
    auto* w2 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[26]) : nullptr;
    auto* w3 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[27]) : nullptr;
    auto* w4 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[28]) : nullptr;
    auto* w5 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[29]) : nullptr;
    auto* w6 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[30]) : nullptr;
    auto* w7 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[31]) : nullptr;
    if (with_comm && (rank >= 8u || w0 == nullptr)) {
        return;
    }

    __gm__ uint8_t* ws = (attn_ws_out != nullptr) ? attn_ws_out : attn_ws_in;
    if (ws == nullptr) {
        return;
    }
    __gm__ bfloat16_t* out_res_exp =
        fuse_exp ? ((out_res_out != nullptr) ? out_res_out : out_res_in) : nullptr;
    __gm__ uint8_t* moe_ws_misc_exp =
        fuse_exp ? ((moe_ws_misc_out != nullptr) ? moe_ws_misc_out : moe_ws_misc_in) : nullptr;

    __gm__ int32_t* cmp_topk_eff = (ncp > 0u && cmp_topk_io != nullptr) ? cmp_topk_io : cmp_topk;

    ag_attn_mb::attn_normal_mb_hc_body<true, DSV41_ATTN_IS_V4_608, DSV41_ATTN_WOA_TN64>(
        h_gm, b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b, table, sink,
        out_bf16, ws, positions_i64, ori_kv, swa_pt, lut_fp8, swa_loc,
        cmp_kv, cmp_pt, cmp_topk_eff, cmp_topk_len, lut_fp4,
        pre_gm, fn_dual, hc_base, hc_scale, hc_norm, next_gm, post_gm, comb_gm, tap_gm,
        bs, n_tok, swa_pt_stride, swa_max_pages, max_ori_slots,
        ncp, cmp_page_size, cmp_pt_stride, cmp_max_pages,
        eps, hc_eps, hc_rms_eps, hc_rounds, rank, flags,
        w0, w1, w2, w3, w4, w5, w6, w7, out_res_exp, moe_ws_misc_exp);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void DSV41_ATTN_ENTRY_NAME() {
    DSV41_ATTN_IMPL_NAME(nullptr);
}
