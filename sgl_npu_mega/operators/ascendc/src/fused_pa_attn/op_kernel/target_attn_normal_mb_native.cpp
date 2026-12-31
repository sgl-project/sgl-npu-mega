// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash Target Multi-Batch Attention
// WITHOUT inline mHC (for L1/L14 Engram & L2/8/14/20/24/28/32/36 Indexed-Q Prologue layers).
//
// ios[0..16] (13 inputs + 4 outputs = 17 slots << PK_IO_CAPACITY=32):
//   0: x_bf16          [T, 5120] BF16 (already mHC-combined by mhc_boundary / indexed_q_prologue_mb)
//   1: h_exp           [T, 4, 5120] BF16 (residual input for FuseExpand)
//   2: post_exp        [T, 4] FP32
//   3: comb_exp        [T, 4, 4] FP32
//   4: pre_exp         [T, 4] FP32
//   5: pos_t           [T] INT64
//   6: ori_kv          [num_pages, page_size, 544] UINT8
//   7: swa_pt          [bs, swa_pt_stride] INT32
//   8: cmp_topk        [T, 512] INT32 (or [1] INT32 dummy when ncp == 0; explicit QLI/QSLI edge)
//   9: attn_ws_in      [WS_TOTAL_BYTES] UINT8 (carries a_in/both_f32 when skip_wqa == 1)
//  10: moe_ws_misc_in  [WS_MISC_BYTES] UINT8
//  11: out_res_in      [T, 4, 5120] BF16
//  12: desc_u64        [48] INT64 (same layout as attn_normal_mb_hc_native.cpp; DCCI on entry)
//  13: attn_out        [T, 5120] BF16
//  14: out_res_out     [T, 4, 5120] BF16 (detached alias of out_res_in)
//  15: moe_ws_misc_out [WS_MISC_BYTES] UINT8 (detached alias of moe_ws_misc_in)
//  16: attn_ws_out     [WS_TOTAL_BYTES] UINT8 (detached alias of attn_ws_in)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "attn_normal_mb_kernel.h"

namespace {
constexpr uint64_t kTargetAttnDescWords = 48ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_target_attn_normal_mb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* x_bf16          = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* h_exp           = reinterpret_cast<__gm__ bfloat16_t*>(ios[1]);
    auto* post_exp        = reinterpret_cast<__gm__ float*>(ios[2]);
    auto* comb_exp        = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* pre_exp         = reinterpret_cast<__gm__ float*>(ios[4]);
    auto* positions_i64   = reinterpret_cast<__gm__ int64_t*>(ios[5]);
    auto* ori_kv          = reinterpret_cast<__gm__ uint8_t*>(ios[6]);
    auto* swa_pt          = reinterpret_cast<__gm__ int32_t*>(ios[7]);
    auto* cmp_topk_io     = reinterpret_cast<__gm__ int32_t*>(ios[8]);
    auto* attn_ws_in      = reinterpret_cast<__gm__ uint8_t*>(ios[9]);
    auto* moe_ws_misc_in  = reinterpret_cast<__gm__ uint8_t*>(ios[10]);
    auto* out_res_in      = reinterpret_cast<__gm__ bfloat16_t*>(ios[11]);
    auto* desc            = reinterpret_cast<__gm__ const uint64_t*>(ios[12]);
    auto* out_bf16        = reinterpret_cast<__gm__ bfloat16_t*>(ios[13]);
    auto* out_res_out     = reinterpret_cast<__gm__ bfloat16_t*>(ios[14]);
    auto* moe_ws_misc_out = reinterpret_cast<__gm__ uint8_t*>(ios[15]);
    auto* attn_ws_out     = reinterpret_cast<__gm__ uint8_t*>(ios[16]);

    if (x_bf16 == nullptr || positions_i64 == nullptr || ori_kv == nullptr ||
        swa_pt == nullptr || desc == nullptr || out_bf16 == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kTargetAttnDescWords * sizeof(uint64_t));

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
    auto* cmp_topk_d   = reinterpret_cast<__gm__ int32_t*>(desc[16]);
    auto* cmp_topk_len = reinterpret_cast<__gm__ int32_t*>(desc[17]);
    auto* lut_fp4      = reinterpret_cast<__gm__ float*>(desc[18]);

    const uint64_t w32 = desc[32];
    const uint64_t w33 = desc[33];
    const uint64_t max_ori_slots = desc[34];
    const uint64_t w35 = desc[35];
    const uint64_t w36 = desc[36];
    const uint64_t w37 = desc[37];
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
    const unsigned rank          = static_cast<unsigned>(w39 & 0xffffffffull);
    const unsigned flags         = static_cast<unsigned>(w39 >> 32);

    if (bs == 0u || bs > ag_attn_mb::kMaxBS || n_tok == 0u || n_tok > ag_attn_mb::kMaxNTok ||
        bs * n_tok > ag_attn_mb::kMaxT) {
        return;
    }
    const bool is_v4_608 = (flags & (1u << 1)) != 0u;
    const bool woa_tn64  = (flags & (1u << 5)) != 0u;
    if (is_v4_608 || woa_tn64) {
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
    __gm__ int32_t* cmp_topk_eff = (ncp > 0u && cmp_topk_io != nullptr) ? cmp_topk_io : cmp_topk_d;

    ag_attn_mb::attn_normal_mb_body<true, false, false>(
        x_bf16, b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b, table, sink,
        out_bf16, ws, positions_i64, ori_kv, swa_pt, lut_fp8, swa_loc,
        cmp_kv, cmp_pt, cmp_topk_eff, cmp_topk_len, lut_fp4,
        bs, n_tok, swa_pt_stride, swa_max_pages, max_ori_slots,
        ncp, cmp_page_size, cmp_pt_stride, cmp_max_pages,
        eps, rank, flags, w0, w1, w2, w3, w4, w5, w6, w7,
        fuse_exp ? h_exp : nullptr,
        fuse_exp ? post_exp : nullptr,
        fuse_exp ? comb_exp : nullptr,
        fuse_exp ? pre_exp : nullptr,
        out_res_exp, moe_ws_misc_exp);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_target_attn_normal_mb() {
    dsv41_target_attn_normal_mb_impl(nullptr);
}
