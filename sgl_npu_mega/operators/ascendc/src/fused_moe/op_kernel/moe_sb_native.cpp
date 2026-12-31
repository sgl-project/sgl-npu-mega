// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash BS=1 (T=6)
// Target MoE + mHC + 64-lane 1-RTT BF16-wire MTE AllReduce (`dsv41_target_moe_sb`,
// Ascend 950DT / dav-3510, 32 AIC + 64 AIV).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. All internal FFTS+ flags are remapped off BladeRT-reserved {11, 12, 13, 14} / {27..30}.
// 3. Must compile with V41_MTE_BLOCKS=16, V41_MTE_BANKS=2, V41_MTE_POLL_LIMIT=8388608
//    to match libmoe.so DirectReduce window bank geometry.
// 4. ios[0..10] (6 inputs + 5 outputs = 11 slots <= 16 << PK_IO_CAPACITY=32):
//      0: h_in          [rows, 4, 5120] BF16
//      1: attn_in       [rows, 5120] FP32
//      2: post_in       [rows, 4] FP32
//      3: comb_in       [rows, 4, 4] FP32
//      4: pre_in        [rows, 4] FP32
//      5: desc_u64      [48] INT64 (weights + scratch + windows + scalars; DCCI on entry)
//      6: res_out       [rows, 4, 5120] BF16
//      7: moe_out_f32   [rows, 5120] FP32
//      8: next_pre_out  [rows, 4] FP32
//      9: next_post_out [rows, 4] FP32
//     10: next_comb_out [rows, 4, 4] FP32
// 5. Shared desc_u64[0..47] layout (shared with dsv41_draft_ffn_sb):
//      [0..3]   gate, bias, shup, shdown
//      [4..8]   b, sb, db, dsb, table (mx4 lut)
//      [9..12]  fn, base, hc_scale, norm
//      [13..18] x, a, sa, da, dsa, ids
//      [19..24] coeff, up, down, logits, xq, shared_up
//      [25..28] mid, shared, raw, tmp
//      [29..36] windows[0..7] (0 when with_comm == 0)
//      [37]     rows | (rank << 32)
//      [38]     flags | (bits(temp) << 32)   // flags bit 0 = with_comm
//      [39]     bits(scale) | (bits(eps) << 32)
//      [40]     bits(rms) | (0 << 32)
//      [41..47] reserved (0)

#define DSV41_BLADERT_NATIVE 1
#ifndef V41_MTE_BLOCKS
#define V41_MTE_BLOCKS 16
#endif
#ifndef V41_MTE_BANKS
#define V41_MTE_BANKS 2
#endif
#ifndef V41_MTE_POLL_LIMIT
#define V41_MTE_POLL_LIMIT 8388608
#endif

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "moe_kernel.h"

namespace {
constexpr uint64_t kMoeSbDescWords = 48ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_target_moe_sb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_gm          = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* attn_gm       = reinterpret_cast<__gm__ float*>(ios[1]);
    auto* post_gm       = reinterpret_cast<__gm__ float*>(ios[2]);
    auto* comb_gm       = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* pre_gm        = reinterpret_cast<__gm__ float*>(ios[4]);
    auto* desc          = reinterpret_cast<__gm__ const uint64_t*>(ios[5]);
    auto* res_out       = reinterpret_cast<__gm__ bfloat16_t*>(ios[6]);
    auto* moe_out_f32   = reinterpret_cast<__gm__ float*>(ios[7]);
    auto* next_pre_out  = reinterpret_cast<__gm__ float*>(ios[8]);
    auto* next_post_out = reinterpret_cast<__gm__ float*>(ios[9]);
    auto* next_comb_out = reinterpret_cast<__gm__ float*>(ios[10]);

    if (h_gm == nullptr || attn_gm == nullptr || post_gm == nullptr ||
        comb_gm == nullptr || pre_gm == nullptr || desc == nullptr ||
        res_out == nullptr || moe_out_f32 == nullptr || next_pre_out == nullptr ||
        next_post_out == nullptr || next_comb_out == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kMoeSbDescWords * sizeof(uint64_t));

    auto* gate      = reinterpret_cast<__gm__ bfloat16_t*>(desc[0]);
    auto* bias      = reinterpret_cast<__gm__ float*>(desc[1]);
    auto* shup      = reinterpret_cast<__gm__ bfloat16_t*>(desc[2]);
    auto* shdown    = reinterpret_cast<__gm__ bfloat16_t*>(desc[3]);
    auto* b         = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* sb        = reinterpret_cast<__gm__ uint8_t*>(desc[5]);
    auto* db        = reinterpret_cast<__gm__ uint8_t*>(desc[6]);
    auto* dsb       = reinterpret_cast<__gm__ uint8_t*>(desc[7]);
    auto* table     = reinterpret_cast<__gm__ uint8_t*>(desc[8]);
    auto* fn        = reinterpret_cast<__gm__ float*>(desc[9]);
    auto* base      = reinterpret_cast<__gm__ float*>(desc[10]);
    auto* hc_scale  = reinterpret_cast<__gm__ float*>(desc[11]);
    auto* norm      = reinterpret_cast<__gm__ float*>(desc[12]);

    auto* x         = reinterpret_cast<__gm__ bfloat16_t*>(desc[13]);
    auto* a         = reinterpret_cast<__gm__ uint8_t*>(desc[14]);
    auto* sa        = reinterpret_cast<__gm__ uint8_t*>(desc[15]);
    auto* da        = reinterpret_cast<__gm__ uint8_t*>(desc[16]);
    auto* dsa       = reinterpret_cast<__gm__ uint8_t*>(desc[17]);
    auto* ids       = reinterpret_cast<__gm__ int32_t*>(desc[18]);
    auto* coeff     = reinterpret_cast<__gm__ float*>(desc[19]);
    auto* up        = reinterpret_cast<__gm__ float*>(desc[20]);
    auto* down      = reinterpret_cast<__gm__ float*>(desc[21]);
    auto* logits    = reinterpret_cast<__gm__ float*>(desc[22]);
    auto* xq        = reinterpret_cast<__gm__ bfloat16_t*>(desc[23]);
    auto* shared_up = reinterpret_cast<__gm__ float*>(desc[24]);
    auto* mid       = reinterpret_cast<__gm__ bfloat16_t*>(desc[25]);
    auto* shared    = reinterpret_cast<__gm__ float*>(desc[26]);
    auto* raw       = reinterpret_cast<__gm__ bfloat16_t*>(desc[27]);
    auto* tmp       = reinterpret_cast<__gm__ float*>(desc[28]);

    const uint64_t w37 = desc[37];
    const uint64_t w38 = desc[38];
    const uint64_t w39 = desc[39];
    const uint64_t w40 = desc[40];

    const unsigned rows  = static_cast<unsigned>(w37 & 0xffffffffull);
    const unsigned rank  = static_cast<unsigned>(w37 >> 32);
    const unsigned flags = static_cast<unsigned>(w38 & 0xffffffffull);
    const float temp     = dsv41::u32_as_f32(static_cast<uint32_t>(w38 >> 32));
    const float scale    = dsv41::u32_as_f32(static_cast<uint32_t>(w39 & 0xffffffffull));
    const float eps      = dsv41::u32_as_f32(static_cast<uint32_t>(w39 >> 32));
    const float rms      = dsv41::u32_as_f32(static_cast<uint32_t>(w40 & 0xffffffffull));

    const bool with_comm = (flags & (1u << 0)) != 0u;
    if (rows == 0u || rows > 6u || gate == nullptr || bias == nullptr ||
        shup == nullptr || shdown == nullptr || b == nullptr || sb == nullptr ||
        db == nullptr || dsb == nullptr || table == nullptr || fn == nullptr ||
        base == nullptr || hc_scale == nullptr || norm == nullptr ||
        x == nullptr || a == nullptr || sa == nullptr || da == nullptr ||
        dsa == nullptr || ids == nullptr || coeff == nullptr || up == nullptr ||
        down == nullptr || logits == nullptr || xq == nullptr || shared_up == nullptr ||
        mid == nullptr || shared == nullptr || raw == nullptr || tmp == nullptr) {
        return;
    }

    auto* w0 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[29]) : nullptr;
    auto* w1 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[30]) : nullptr;
    auto* w2 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[31]) : nullptr;
    auto* w3 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[32]) : nullptr;
    auto* w4 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[33]) : nullptr;
    auto* w5 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[34]) : nullptr;
    auto* w6 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[35]) : nullptr;
    auto* w7 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[36]) : nullptr;
    if (with_comm && (rank >= 8u || w0 == nullptr)) {
        return;
    }

    if (with_comm) {
        mx_mega_tp8_tp8_body<true, false, true>(
            x, gate, bias, shup, shdown, a, b, sa, sb, da, db, dsa, dsb,
            table, ids, coeff, up, down, logits, xq, shared_up, mid, shared, moe_out_f32,
            rows, rank, temp, scale, h_gm, attn_gm, post_gm, comb_gm, pre_gm,
            fn, base, hc_scale, norm, res_out, raw, tmp,
            next_pre_out, next_post_out, next_comb_out, eps, rms,
            w0, w1, w2, w3, w4, w5, w6, w7);
    } else {
        mx_mega_tp8_tp8_body<false, false, false>(
            x, gate, bias, shup, shdown, a, b, sa, sb, da, db, dsa, dsb,
            table, ids, coeff, up, down, logits, xq, shared_up, mid, shared, moe_out_f32,
            rows, 0u, temp, scale, h_gm, attn_gm, post_gm, comb_gm, pre_gm,
            fn, base, hc_scale, norm, res_out, raw, tmp,
            next_pre_out, next_post_out, next_comb_out, eps, rms,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_target_moe_sb() {
    dsv41_target_moe_sb_impl(nullptr);
}
