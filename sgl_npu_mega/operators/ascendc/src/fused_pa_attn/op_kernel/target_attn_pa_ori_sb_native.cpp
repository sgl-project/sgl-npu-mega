// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash BS=1 (T=6)
// Non-HC PA_BBND Normal Attention with inline ori-KV (+ optional inline cmp-KV) gather/scatter
// (`dsv41_target_attn_pa_ori_sb`, Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// Used on L1 (Engram, InlinePaCmp=false, ncp=0) and the 8 index-source layers
// L2/8/14/20/24/28/32/36 (InlinePaCmp=true, ncp=512, populates shared pa_cp/pa_cmp_mask).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. ios[0..9] (8 inputs + 2 outputs = 10 slots <= 16 << PK_IO_CAPACITY=32):
//      0: x_bf16        [6, 5120] BF16 (already mHC-combined by mhc_boundary / indexed_q_prologue_sb)
//      1: positions     [6] INT64
//      2: ori_kv        [num_pages, page_size, 544] UINT8 (in-place scatter)
//      3: swa_pt        [1, swa_max_pages] INT32
//      4: cmp_topk      [6, 512] INT32 (explicit QLI/QSLI edge; [1] dummy when inline_pa_cmp == 0)
//      5: cmp_topk_len  [6] INT32 (explicit verify_in_graph_meta edge; [1] dummy when inline_pa_cmp == 0)
//      6: attn_ws_in    [6,291,456] UINT8 (6 MiB; DAG-orders pa_cp/pa_cmp_mask reuse)
//      7: desc_u64      [48] INT64 (same layout as dsv41_target_attn_hc_pa_ori_sb; DCCI on entry)
//      8: attn_out_f32  [6, 5120] FP32
//      9: attn_ws_out   [6,291,456] UINT8 (detached alias of attn_ws_in)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "attn_normal_kernel.h"

namespace {
constexpr uint64_t kTargetAttnSbDescWords = 48ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_target_attn_pa_ori_sb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* x_u8          = reinterpret_cast<__gm__ uint8_t*>(ios[0]);
    auto* positions_i64 = reinterpret_cast<__gm__ int64_t*>(ios[1]);
    auto* ori_kv        = reinterpret_cast<__gm__ uint8_t*>(ios[2]);
    auto* swa_pt        = reinterpret_cast<__gm__ int32_t*>(ios[3]);
    auto* cmp_topk      = reinterpret_cast<__gm__ int32_t*>(ios[4]);
    auto* cmp_topk_len  = reinterpret_cast<__gm__ int32_t*>(ios[5]);
    auto* attn_ws_in    = reinterpret_cast<__gm__ uint8_t*>(ios[6]);
    auto* desc          = reinterpret_cast<__gm__ const uint64_t*>(ios[7]);
    auto* attn_out_f32  = reinterpret_cast<__gm__ float*>(ios[8]);
    auto* attn_ws_out   = reinterpret_cast<__gm__ uint8_t*>(ios[9]);

    if (x_u8 == nullptr || positions_i64 == nullptr || ori_kv == nullptr ||
        swa_pt == nullptr || desc == nullptr || attn_out_f32 == nullptr) {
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
    auto* pa_cmp_kv  = reinterpret_cast<__gm__ uint8_t*>(desc[22]);
    auto* pa_cmp_pt  = reinterpret_cast<__gm__ int32_t*>(desc[23]);
    auto* pa_lut_fp4 = reinterpret_cast<__gm__ float*>(desc[24]);

    const uint64_t w34          = desc[34];
    const uint64_t pa_max_slots = desc[35];
    const uint64_t w36          = desc[36];
    const uint64_t w37          = desc[37];
    const uint64_t w38          = desc[38];
    const uint64_t w40          = desc[40];

    const unsigned pa_max_pages_flags = static_cast<unsigned>(w34 & 0xffffffffull);
    const unsigned pa_max_pages       = pa_max_pages_flags & 0x7fffffffu;
    const unsigned pa_loc_is_i64      = (pa_max_pages_flags >> 31) & 1u;
    const unsigned ncp                = static_cast<unsigned>(w34 >> 32);
    const unsigned cp_stride          = static_cast<unsigned>(w36 & 0xffffffffull);
    const unsigned T                  = static_cast<unsigned>(w36 >> 32);
    const unsigned pa_cmp_page_size   = static_cast<unsigned>(w37 & 0xffffffffull);
    const unsigned pa_cmp_max_pages   = static_cast<unsigned>(w37 >> 32);
    const float eps                   = dsv41::u32_as_f32(static_cast<uint32_t>(w38 & 0xffffffffull));
    const unsigned rank               = static_cast<unsigned>(w40 & 0xffffffffull);
    const unsigned flags              = static_cast<unsigned>(w40 >> 32);

    const bool with_comm     = (flags & (1u << 0)) != 0u;
    const bool inline_pa_cmp = ((flags & (1u << 3)) != 0u) && (ncp > 0u) && (pa_cmp_kv != nullptr);

    __gm__ uint8_t* ws = (attn_ws_out != nullptr) ? attn_ws_out : attn_ws_in;
    if (T != 6u || ws == nullptr || b_in == nullptr || sb_in == nullptr ||
        qn == nullptr || kn == nullptr || b_q == nullptr || sb_q == nullptr ||
        b_a == nullptr || sb_a == nullptr || b_b == nullptr || sb_b == nullptr ||
        ring == nullptr || table == nullptr || sink == nullptr || win_mask == nullptr ||
        pa_lut_fp8 == nullptr || (ncp > 0u && (cp == nullptr || cmp_mask == nullptr))) {
        return;
    }
    if (inline_pa_cmp && (pa_cmp_pt == nullptr || cmp_topk == nullptr ||
                          pa_lut_fp4 == nullptr || pa_cmp_page_size == 0u)) {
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

    if (inline_pa_cmp) {
        if (with_comm) {
            ag_normal::run_fused_mx8_body<true, true, true, true, true>(
                x_u8, b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, cp, table, sink, attn_out_f32, ws,
                reinterpret_cast<__gm__ int32_t*>(positions_i64), 0u, ncp, cp_stride,
                T, eps, 9u, rank, wins, win_mask, cmp_mask,
                ori_kv, swa_pt, pa_lut_fp8, pa_swa_loc, pa_max_pages, pa_loc_is_i64, pa_max_slots,
                pa_cmp_kv, pa_cmp_pt, cmp_topk, cmp_topk_len,
                pa_lut_fp4, pa_cmp_page_size, pa_cmp_max_pages);
        } else {
            ag_normal::run_fused_mx8_body<false, true, true, true, true>(
                x_u8, b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, cp, table, sink, attn_out_f32, ws,
                reinterpret_cast<__gm__ int32_t*>(positions_i64), 0u, ncp, cp_stride,
                T, eps, 9u, 0u, nullptr, win_mask, cmp_mask,
                ori_kv, swa_pt, pa_lut_fp8, pa_swa_loc, pa_max_pages, pa_loc_is_i64, pa_max_slots,
                pa_cmp_kv, pa_cmp_pt, cmp_topk, cmp_topk_len,
                pa_lut_fp4, pa_cmp_page_size, pa_cmp_max_pages);
        }
    } else {
        if (with_comm) {
            ag_normal::run_fused_mx8_body<true, true, true, true, false>(
                x_u8, b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, cp, table, sink, attn_out_f32, ws,
                reinterpret_cast<__gm__ int32_t*>(positions_i64), 0u, ncp, cp_stride,
                T, eps, 9u, rank, wins, win_mask, cmp_mask,
                ori_kv, swa_pt, pa_lut_fp8, pa_swa_loc, pa_max_pages, pa_loc_is_i64, pa_max_slots);
        } else {
            ag_normal::run_fused_mx8_body<false, true, true, true, false>(
                x_u8, b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
                ring, cp, table, sink, attn_out_f32, ws,
                reinterpret_cast<__gm__ int32_t*>(positions_i64), 0u, ncp, cp_stride,
                T, eps, 9u, 0u, nullptr, win_mask, cmp_mask,
                ori_kv, swa_pt, pa_lut_fp8, pa_swa_loc, pa_max_pages, pa_loc_is_i64, pa_max_slots);
        }
    }
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_target_attn_pa_ori_sb() {
    dsv41_target_attn_pa_ori_sb_impl(nullptr);
}
