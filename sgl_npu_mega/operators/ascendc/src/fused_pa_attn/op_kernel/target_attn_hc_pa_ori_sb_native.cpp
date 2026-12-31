// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash BS=1 (T=6)
// Fused Stage-0 mHC + PA_BBND Normal Attention with inline ori-KV gather/scatter
// (`dsv41_target_attn_hc_pa_ori_sb`, Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..15] (10 inputs + 6 outputs = 16 slots <= 16 << PK_IO_CAPACITY=32):
//      0: h_in           [6, 4, 5120] BF16
//      1: pre_in         [6, 4] FP32
//      2: x_pend_in      [6, 5120] FP32 (or BF16; [1] dummy when merge_mode == 0)
//      3: post_pend_in   [6, 4] FP32 ([1] dummy when merge_mode == 0)
//      4: comb_pend_in   [6, 4, 4] FP32 ([1] dummy when merge_mode == 0)
//      5: positions      [6] INT64
//      6: ori_kv         [num_pages, page_size, 544] UINT8 (in-place scatter)
//      7: swa_pt         [1, swa_max_pages] INT32
//      8: attn_ws_in     [6,291,456] UINT8 (6 MiB; DAG-orders pa_cp/pa_cmp_mask reuse)
//      9: desc_u64       [48] INT64 (packed weights/scratch/windows/scalars; DCCI on entry)
//     10: res_out        [6, 4, 5120] BF16 ([1] dummy when merge_mode == 0)
//     11: attn_out_f32   [6, 5120] FP32
//     12: next_pre_out   [6, 4] FP32
//     13: next_post_out  [6, 4] FP32
//     14: next_comb_out  [6, 4, 4] FP32
//     15: attn_ws_out    [6,291,456] UINT8 (detached alias of attn_ws_in)
// 4. Shared desc_u64[0..47] layout (shared with dsv41_target_attn_pa_ori_sb):
//      [0..9]   b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b
//      [10..15] pa_ring, pa_cp, rope_table, sink, win_mask, cmp_mask
//      [16..17] pa_lut_fp8, pa_swa_loc
//      [18..21] fn_dual, hc_base, hc_scale, hc_norm
//      [22..25] pa_cmp_kv, pa_cmp_pt, pa_lut_fp4, tap_gm
//      [26..33] windows[0..7] (0 when with_comm == 0)
//      [34]     (pa_max_pages | (pa_loc_is_i64 << 31)) | (ncp << 32)
//      [35]     pa_max_slots
//      [36]     cp_stride | (T << 32)
//      [37]     pa_cmp_page_size | (pa_cmp_max_pages << 32)
//      [38]     bits(eps) | (bits(hc_eps) << 32)
//      [39]     bits(hc_rms_eps) | (hc_rounds << 32)
//      [40]     rank | (flags << 32)
//               flags: bit 0=with_comm, bit 1=merge_mode, bit 2=x_is_fp32, bit 3=inline_pa_cmp
//      [41..47] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "attn_normal_kernel.h"

namespace {
constexpr uint64_t kTargetAttnSbDescWords = 48ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_target_attn_hc_pa_ori_sb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_gm          = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* pre_gm        = reinterpret_cast<__gm__ float*>(ios[1]);
    auto* x_pend_u8     = reinterpret_cast<__gm__ uint8_t*>(ios[2]);
    auto* post_pend_gm  = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* comb_pend_gm  = reinterpret_cast<__gm__ float*>(ios[4]);
    auto* positions_i64 = reinterpret_cast<__gm__ int64_t*>(ios[5]);
    auto* ori_kv        = reinterpret_cast<__gm__ uint8_t*>(ios[6]);
    auto* swa_pt        = reinterpret_cast<__gm__ int32_t*>(ios[7]);
    auto* attn_ws_in    = reinterpret_cast<__gm__ uint8_t*>(ios[8]);
    auto* desc          = reinterpret_cast<__gm__ const uint64_t*>(ios[9]);
    auto* res_out       = reinterpret_cast<__gm__ bfloat16_t*>(ios[10]);
    auto* attn_out_f32  = reinterpret_cast<__gm__ float*>(ios[11]);
    auto* next_pre_out  = reinterpret_cast<__gm__ float*>(ios[12]);
    auto* next_post_out = reinterpret_cast<__gm__ float*>(ios[13]);
    auto* next_comb_out = reinterpret_cast<__gm__ float*>(ios[14]);
    auto* attn_ws_out   = reinterpret_cast<__gm__ uint8_t*>(ios[15]);

    if (h_gm == nullptr || pre_gm == nullptr || positions_i64 == nullptr ||
        ori_kv == nullptr || swa_pt == nullptr || desc == nullptr ||
        attn_out_f32 == nullptr || next_pre_out == nullptr ||
        next_post_out == nullptr || next_comb_out == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kTargetAttnSbDescWords * sizeof(uint64_t));

    auto* b_in       = reinterpret_cast<__gm__ uint8_t*>(desc[0]);
    auto* sb_in      = reinterpret_cast<__gm__ uint8_t*>(desc[1]);
    auto* qn         = reinterpret_cast<__gm__ uint8_t*>(desc[2]);
    auto* kn         = reinterpret_cast<__gm__ uint8_t*>(desc[3]);
    auto* b_q        = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* sb_q       = reinterpret_cast<__gm__ uint8_t*>(desc[5]);
    auto* b_a        = reinterpret_cast<__gm__ uint8_t*>(desc[6]);
    auto* sb_a       = reinterpret_cast<__gm__ uint8_t*>(desc[7]);
    auto* b_b        = reinterpret_cast<__gm__ uint8_t*>(desc[8]);
    auto* sb_b       = reinterpret_cast<__gm__ uint8_t*>(desc[9]);
    auto* ring       = reinterpret_cast<__gm__ uint8_t*>(desc[10]);
    auto* cp         = reinterpret_cast<__gm__ uint8_t*>(desc[11]);
    auto* table      = reinterpret_cast<__gm__ float*>(desc[12]);
    auto* sink       = reinterpret_cast<__gm__ float*>(desc[13]);
    auto* win_mask   = reinterpret_cast<__gm__ float*>(desc[14]);
    auto* cmp_mask   = reinterpret_cast<__gm__ float*>(desc[15]);
    auto* pa_lut_fp8 = reinterpret_cast<__gm__ float*>(desc[16]);
    auto* pa_swa_loc = reinterpret_cast<__gm__ void*>(desc[17]);
    auto* fn_dual    = reinterpret_cast<__gm__ bfloat16_t*>(desc[18]);
    auto* hc_base    = reinterpret_cast<__gm__ float*>(desc[19]);
    auto* hc_scale   = reinterpret_cast<__gm__ float*>(desc[20]);
    auto* hc_norm    = reinterpret_cast<__gm__ float*>(desc[21]);
    auto* tap_gm     = reinterpret_cast<__gm__ bfloat16_t*>(desc[25]);

    const uint64_t w34          = desc[34];
    const uint64_t pa_max_slots = desc[35];
    const uint64_t w36          = desc[36];
    const uint64_t w38          = desc[38];
    const uint64_t w39          = desc[39];
    const uint64_t w40          = desc[40];

    const unsigned pa_max_pages_flags = static_cast<unsigned>(w34 & 0xffffffffull);
    const unsigned pa_max_pages       = pa_max_pages_flags & 0x7fffffffu;
    const unsigned pa_loc_is_i64      = (pa_max_pages_flags >> 31) & 1u;
    const unsigned ncp                = static_cast<unsigned>(w34 >> 32);
    const unsigned cp_stride          = static_cast<unsigned>(w36 & 0xffffffffull);
    const unsigned T                  = static_cast<unsigned>(w36 >> 32);
    const float eps                   = dsv41::u32_as_f32(static_cast<uint32_t>(w38 & 0xffffffffull));
    const float hc_eps                = dsv41::u32_as_f32(static_cast<uint32_t>(w38 >> 32));
    const float hc_rms_eps            = dsv41::u32_as_f32(static_cast<uint32_t>(w39 & 0xffffffffull));
    const unsigned hc_rounds          = static_cast<unsigned>(w39 >> 32);
    const unsigned rank               = static_cast<unsigned>(w40 & 0xffffffffull);
    const unsigned flags              = static_cast<unsigned>(w40 >> 32);

    const bool with_comm    = (flags & (1u << 0)) != 0u;
    const unsigned mm       = (flags >> 1) & 1u;
    const unsigned x_is_f32 = (flags >> 2) & 1u;

    __gm__ uint8_t* ws = (attn_ws_out != nullptr) ? attn_ws_out : attn_ws_in;
    if (T != 6u || ws == nullptr || b_in == nullptr || sb_in == nullptr ||
        qn == nullptr || kn == nullptr || b_q == nullptr || sb_q == nullptr ||
        b_a == nullptr || sb_a == nullptr || b_b == nullptr || sb_b == nullptr ||
        ring == nullptr || table == nullptr || sink == nullptr || win_mask == nullptr ||
        pa_lut_fp8 == nullptr || fn_dual == nullptr || hc_base == nullptr ||
        hc_scale == nullptr || hc_norm == nullptr ||
        (ncp > 0u && (cp == nullptr || cmp_mask == nullptr))) {
        return;
    }

    __gm__ uint32_t* wins[8] = {
        with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[26]) : nullptr,
        with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[27]) : nullptr,
        with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[28]) : nullptr,
        with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[29]) : nullptr,
        with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[30]) : nullptr,
        with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[31]) : nullptr,
        with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[32]) : nullptr,
        with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[33]) : nullptr,
    };
    if (with_comm && (rank >= ag_normal::kWorld || wins[0] == nullptr)) {
        return;
    }

    if (mm == 0u) {
        if (with_comm) {
            ag_normal::run_fused_hc_mx8_body<0u, true, true, true, true>(
                b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, cp, table, sink, attn_out_f32, ws,
                h_gm, pre_gm, fn_dual, nullptr, nullptr, nullptr,
                hc_base, hc_scale, hc_norm, nullptr, nullptr, nullptr,
                next_pre_out, next_post_out, next_comb_out,
                reinterpret_cast<__gm__ int32_t*>(positions_i64), 0u, ncp, cp_stride,
                T, eps, 0u, hc_eps, hc_rms_eps, hc_rounds, 9u, rank, wins,
                win_mask, cmp_mask, ori_kv, swa_pt, pa_lut_fp8, pa_swa_loc,
                pa_max_pages, pa_loc_is_i64, pa_max_slots);
        } else {
            ag_normal::run_fused_hc_mx8_body<0u, false, true, true, true>(
                b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, cp, table, sink, attn_out_f32, ws,
                h_gm, pre_gm, fn_dual, nullptr, nullptr, nullptr,
                hc_base, hc_scale, hc_norm, nullptr, nullptr, nullptr,
                next_pre_out, next_post_out, next_comb_out,
                reinterpret_cast<__gm__ int32_t*>(positions_i64), 0u, ncp, cp_stride,
                T, eps, 0u, hc_eps, hc_rms_eps, hc_rounds, 9u, 0u, nullptr,
                win_mask, cmp_mask, ori_kv, swa_pt, pa_lut_fp8, pa_swa_loc,
                pa_max_pages, pa_loc_is_i64, pa_max_slots);
        }
    } else {
        if (x_pend_u8 == nullptr || post_pend_gm == nullptr || comb_pend_gm == nullptr ||
            res_out == nullptr) {
            return;
        }
        if (with_comm) {
            ag_normal::run_fused_hc_mx8_body<1u, true, true, true, true>(
                b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, cp, table, sink, attn_out_f32, ws,
                h_gm, pre_gm, fn_dual, x_pend_u8, post_pend_gm, comb_pend_gm,
                hc_base, hc_scale, hc_norm, res_out, nullptr, tap_gm,
                next_pre_out, next_post_out, next_comb_out,
                reinterpret_cast<__gm__ int32_t*>(positions_i64), 0u, ncp, cp_stride,
                T, eps, x_is_f32, hc_eps, hc_rms_eps, hc_rounds, 9u, rank, wins,
                win_mask, cmp_mask, ori_kv, swa_pt, pa_lut_fp8, pa_swa_loc,
                pa_max_pages, pa_loc_is_i64, pa_max_slots);
        } else {
            ag_normal::run_fused_hc_mx8_body<1u, false, true, true, true>(
                b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, cp, table, sink, attn_out_f32, ws,
                h_gm, pre_gm, fn_dual, x_pend_u8, post_pend_gm, comb_pend_gm,
                hc_base, hc_scale, hc_norm, res_out, nullptr, tap_gm,
                next_pre_out, next_post_out, next_comb_out,
                reinterpret_cast<__gm__ int32_t*>(positions_i64), 0u, ncp, cp_stride,
                T, eps, x_is_f32, hc_eps, hc_rms_eps, hc_rounds, 9u, 0u, nullptr,
                win_mask, cmp_mask, ori_kv, swa_pt, pa_lut_fp8, pa_swa_loc,
                pa_max_pages, pa_loc_is_i64, pa_max_slots);
        }
    }
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_target_attn_hc_pa_ori_sb() {
    dsv41_target_attn_hc_pa_ori_sb_impl(nullptr);
}
