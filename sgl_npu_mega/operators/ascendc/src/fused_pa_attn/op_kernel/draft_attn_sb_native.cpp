// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash BS=1 (T=5)
// Fused Stage-0 mHC + Native MXFP8 Draft Attention with Inline PA ori-KV Gather
// (`dsv41_draft_attn_sb`, Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..13] (9 inputs + 5 outputs = 14 slots <= 16 << PK_IO_CAPACITY=32):
//      0: h_in          [rows, 4, 5120] BF16
//      1: pre_in        [rows or 6, 4] FP32
//      2: x_pend_in     [rows, 5120] FP32 ([1] dummy when merge_mode == 0)
//      3: post_pend_in  [rows or 6, 4] FP32 ([1] dummy when merge_mode == 0)
//      4: comb_pend_in  [rows, 4, 4] FP32 ([1] dummy when merge_mode == 0)
//      5: positions     [rows] INT64
//      6: ori_kv        [num_pages, page_size, 608] UINT8
//      7: swa_pt        [1, max_pages] INT32
//      8: desc_u64      [48] INT64 (weights + attn_shared + windows + scalars; DCCI on entry)
//      9: res_out       [rows, 4, 5120] BF16 ([1] dummy when merge_mode == 0)
//     10: attn_out_f32  [rows, 5120] FP32
//     11: next_pre_out  [rows, 4] FP32
//     12: next_post_out [rows, 4] FP32
//     13: next_comb_out [rows, 4, 4] FP32
// 4. desc_u64[0..47] layout:
//      [0..9]   b_in, sb_in, q_norm (f32), kv_norm (f32), b_q, sb_q, b_a, sb_a, b_b, sb_b
//      [10..12] rope_table, sink, lut_fp8
//      [13..16] fn_dual, hc_base, hc_scale, hc_norm
//      [17..18] pa_ring, win_mask
//      [19..24] a_x, sa_x, both_f32, a_qr, sa_qr, q_f32
//      [25..30] new_kv, tmp_attn, a_mix, sa_mix, down_f32, a_down
//      [31..32] sa_down, tmp_hc
//      [33..40] windows[0..7] (0 when with_comm == 0)
//      [41]     rows | (max_pos << 32)
//      [42]     max_pages | (rank << 32)
//      [43]     flags | (hc_rounds << 32)   // bit 0=with_comm, bit 1=merge_mode
//      [44]     bits(eps) | (bits(hc_eps) << 32)
//      [45]     bits(hc_rms_eps) | (0 << 32)
//      [46..47] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "draft_attn_kernel.h"

namespace {
constexpr uint64_t kDraftAttnSbDescWords = 48ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_draft_attn_sb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_gm          = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* pre_gm        = reinterpret_cast<__gm__ float*>(ios[1]);
    auto* x_pend_gm     = reinterpret_cast<__gm__ float*>(ios[2]);
    auto* post_pend_gm  = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* comb_pend_gm  = reinterpret_cast<__gm__ float*>(ios[4]);
    auto* positions_i64 = reinterpret_cast<__gm__ int64_t*>(ios[5]);
    auto* ori_kv        = reinterpret_cast<__gm__ uint8_t*>(ios[6]);
    auto* swa_pt        = reinterpret_cast<__gm__ int32_t*>(ios[7]);
    auto* desc          = reinterpret_cast<__gm__ const uint64_t*>(ios[8]);
    auto* res_out       = reinterpret_cast<__gm__ bfloat16_t*>(ios[9]);
    auto* attn_out_f32  = reinterpret_cast<__gm__ float*>(ios[10]);
    auto* next_pre_out  = reinterpret_cast<__gm__ float*>(ios[11]);
    auto* next_post_out = reinterpret_cast<__gm__ float*>(ios[12]);
    auto* next_comb_out = reinterpret_cast<__gm__ float*>(ios[13]);

    if (h_gm == nullptr || pre_gm == nullptr || positions_i64 == nullptr ||
        ori_kv == nullptr || swa_pt == nullptr || desc == nullptr ||
        attn_out_f32 == nullptr || next_pre_out == nullptr ||
        next_post_out == nullptr || next_comb_out == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kDraftAttnSbDescWords * sizeof(uint64_t));

    auto* b_in     = reinterpret_cast<__gm__ uint8_t*>(desc[0]);
    auto* sb_in    = reinterpret_cast<__gm__ uint8_t*>(desc[1]);
    auto* q_norm   = reinterpret_cast<__gm__ float*>(desc[2]);
    auto* kv_norm  = reinterpret_cast<__gm__ float*>(desc[3]);
    auto* b_q      = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* sb_q     = reinterpret_cast<__gm__ uint8_t*>(desc[5]);
    auto* b_a      = reinterpret_cast<__gm__ uint8_t*>(desc[6]);
    auto* sb_a     = reinterpret_cast<__gm__ uint8_t*>(desc[7]);
    auto* b_b      = reinterpret_cast<__gm__ uint8_t*>(desc[8]);
    auto* sb_b     = reinterpret_cast<__gm__ uint8_t*>(desc[9]);
    auto* table    = reinterpret_cast<__gm__ float*>(desc[10]);
    auto* sink     = reinterpret_cast<__gm__ float*>(desc[11]);
    auto* lut_fp8  = reinterpret_cast<__gm__ float*>(desc[12]);
    auto* fn_dual  = reinterpret_cast<__gm__ bfloat16_t*>(desc[13]);
    auto* hc_base  = reinterpret_cast<__gm__ float*>(desc[14]);
    auto* hc_scale = reinterpret_cast<__gm__ float*>(desc[15]);
    auto* hc_norm  = reinterpret_cast<__gm__ float*>(desc[16]);

    auto* ring     = reinterpret_cast<__gm__ bfloat16_t*>(desc[17]);
    auto* win_mask = reinterpret_cast<__gm__ float*>(desc[18]);
    auto* a_x      = reinterpret_cast<__gm__ uint8_t*>(desc[19]);
    auto* sa_x     = reinterpret_cast<__gm__ uint8_t*>(desc[20]);
    auto* both_f32 = reinterpret_cast<__gm__ float*>(desc[21]);
    auto* a_qr     = reinterpret_cast<__gm__ uint8_t*>(desc[22]);
    auto* sa_qr    = reinterpret_cast<__gm__ uint8_t*>(desc[23]);
    auto* q_f32    = reinterpret_cast<__gm__ float*>(desc[24]);
    auto* new_kv   = reinterpret_cast<__gm__ bfloat16_t*>(desc[25]);
    auto* tmp_attn = reinterpret_cast<__gm__ float*>(desc[26]);
    auto* a_mix    = reinterpret_cast<__gm__ uint8_t*>(desc[27]);
    auto* sa_mix   = reinterpret_cast<__gm__ uint8_t*>(desc[28]);
    auto* down_f32 = reinterpret_cast<__gm__ float*>(desc[29]);
    auto* a_down   = reinterpret_cast<__gm__ uint8_t*>(desc[30]);
    auto* sa_down  = reinterpret_cast<__gm__ uint8_t*>(desc[31]);
    auto* tmp_hc   = reinterpret_cast<__gm__ float*>(desc[32]);

    const uint64_t w41 = desc[41];
    const uint64_t w42 = desc[42];
    const uint64_t w43 = desc[43];
    const uint64_t w44 = desc[44];
    const uint64_t w45 = desc[45];

    const unsigned rows      = static_cast<unsigned>(w41 & 0xffffffffull);
    const unsigned max_pos   = static_cast<unsigned>(w41 >> 32);
    const unsigned max_pages = static_cast<unsigned>(w42 & 0xffffffffull);
    const unsigned rank      = static_cast<unsigned>(w42 >> 32);
    const unsigned flags     = static_cast<unsigned>(w43 & 0xffffffffull);
    const unsigned hc_rounds = static_cast<unsigned>(w43 >> 32);
    const float eps          = dsv41::u32_as_f32(static_cast<uint32_t>(w44 & 0xffffffffull));
    const float hc_eps       = dsv41::u32_as_f32(static_cast<uint32_t>(w44 >> 32));
    const float hc_rms_eps   = dsv41::u32_as_f32(static_cast<uint32_t>(w45 & 0xffffffffull));

    const bool with_comm = (flags & (1u << 0)) != 0u;
    const unsigned mm    = (flags >> 1) & 1u;

    if (rows == 0u || rows > draft_mx8::kMaxRows ||
        b_in == nullptr || sb_in == nullptr || q_norm == nullptr || kv_norm == nullptr ||
        b_q == nullptr || sb_q == nullptr || b_a == nullptr || sb_a == nullptr ||
        b_b == nullptr || sb_b == nullptr || table == nullptr || sink == nullptr ||
        lut_fp8 == nullptr || fn_dual == nullptr || hc_base == nullptr ||
        hc_scale == nullptr || hc_norm == nullptr || ring == nullptr || win_mask == nullptr ||
        a_x == nullptr || sa_x == nullptr || both_f32 == nullptr || a_qr == nullptr ||
        sa_qr == nullptr || q_f32 == nullptr || new_kv == nullptr || tmp_attn == nullptr ||
        a_mix == nullptr || sa_mix == nullptr || down_f32 == nullptr || a_down == nullptr ||
        sa_down == nullptr || tmp_hc == nullptr) {
        return;
    }

    auto* p0 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[33]) : nullptr;
    auto* p1 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[34]) : nullptr;
    auto* p2 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[35]) : nullptr;
    auto* p3 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[36]) : nullptr;
    auto* p4 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[37]) : nullptr;
    auto* p5 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[38]) : nullptr;
    auto* p6 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[39]) : nullptr;
    auto* p7 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[40]) : nullptr;
    if (with_comm && (rank >= draft_mx8::kWorld || p0 == nullptr)) {
        return;
    }

    auto* cursor = reinterpret_cast<__gm__ int32_t*>(positions_i64);
    if (mm == 0u) {
        if (with_comm) {
            draft_attn_hc_body<0u, true, true, true>(
                nullptr, b_in, sb_in, q_norm, kv_norm, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, table, sink, attn_out_f32, a_x, sa_x, both_f32, a_qr, sa_qr, q_f32,
                new_kv, tmp_attn, a_mix, sa_mix, down_f32, a_down, sa_down,
                h_gm, pre_gm, fn_dual, nullptr, nullptr, nullptr,
                hc_base, hc_scale, hc_norm, nullptr, next_pre_out, next_post_out, next_comb_out, tmp_hc,
                rows, eps, hc_eps, hc_rms_eps, hc_rounds, cursor, 0u, rank,
                p0, p1, p2, p3, p4, p5, p6, p7, max_pos, win_mask, ori_kv, swa_pt, lut_fp8, max_pages);
        } else {
            draft_attn_hc_body<0u, false, true, true>(
                nullptr, b_in, sb_in, q_norm, kv_norm, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, table, sink, attn_out_f32, a_x, sa_x, both_f32, a_qr, sa_qr, q_f32,
                new_kv, tmp_attn, a_mix, sa_mix, down_f32, a_down, sa_down,
                h_gm, pre_gm, fn_dual, nullptr, nullptr, nullptr,
                hc_base, hc_scale, hc_norm, nullptr, next_pre_out, next_post_out, next_comb_out, tmp_hc,
                rows, eps, hc_eps, hc_rms_eps, hc_rounds, cursor, 0u, 0u,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                max_pos, win_mask, ori_kv, swa_pt, lut_fp8, max_pages);
        }
    } else {
        if (x_pend_gm == nullptr || post_pend_gm == nullptr || comb_pend_gm == nullptr ||
            res_out == nullptr) {
            return;
        }
        if (with_comm) {
            draft_attn_hc_body<1u, true, true, true>(
                nullptr, b_in, sb_in, q_norm, kv_norm, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, table, sink, attn_out_f32, a_x, sa_x, both_f32, a_qr, sa_qr, q_f32,
                new_kv, tmp_attn, a_mix, sa_mix, down_f32, a_down, sa_down,
                h_gm, pre_gm, fn_dual, x_pend_gm, post_pend_gm, comb_pend_gm,
                hc_base, hc_scale, hc_norm, res_out, next_pre_out, next_post_out, next_comb_out, tmp_hc,
                rows, eps, hc_eps, hc_rms_eps, hc_rounds, cursor, 0u, rank,
                p0, p1, p2, p3, p4, p5, p6, p7, max_pos, win_mask, ori_kv, swa_pt, lut_fp8, max_pages);
        } else {
            draft_attn_hc_body<1u, false, true, true>(
                nullptr, b_in, sb_in, q_norm, kv_norm, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, table, sink, attn_out_f32, a_x, sa_x, both_f32, a_qr, sa_qr, q_f32,
                new_kv, tmp_attn, a_mix, sa_mix, down_f32, a_down, sa_down,
                h_gm, pre_gm, fn_dual, x_pend_gm, post_pend_gm, comb_pend_gm,
                hc_base, hc_scale, hc_norm, res_out, next_pre_out, next_post_out, next_comb_out, tmp_hc,
                rows, eps, hc_eps, hc_rms_eps, hc_rounds, cursor, 0u, 0u,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                max_pos, win_mask, ori_kv, swa_pt, lut_fp8, max_pages);
        }
    }
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_draft_attn_sb() {
    dsv41_draft_attn_sb_impl(nullptr);
}
