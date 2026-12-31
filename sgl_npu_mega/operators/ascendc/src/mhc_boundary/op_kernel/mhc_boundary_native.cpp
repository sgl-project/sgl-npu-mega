// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash mHC Boundary
// (Ascend 950DT / dav-3510, 32 AIC + 64 AIV; modes 0..4 cover SB/MB standard + Engram).
//
// ios[0..13] (14 slots <= PK_IO_CAPACITY=32):
//   0: h             [T, 4, 5120] BF16
//   1: pre           [T, 4] FP32
//   2: x             [T, 5120] BF16/FP32 or [T, 7, 5120] FP32 (or dummy in M0/MB)
//   3: post_in       [T, 4] FP32 (or dummy in M0/MB)
//   4: comb_in       [T, 4, 4] FP32 (or dummy in M0/MB)
//   5: kv            [T, 25600] BF16 (or dummy in non-Engram)
//   6: desc_u64      [16] INT64 (packed uint64 descriptor; DCCI invalidated on entry)
//   7: res_out       [T, 4, 5120] BF16 (or [1] BF16 dummy in M0/M0_MB)
//   8: y_out         [T, 5120] BF16
//   9: next_pre_out  [T, 4] FP32
//  10: next_post_out [T, 4] FP32
//  11: next_comb_out [T, 4, 4] FP32
//  12: tap_out       [T, 3, 5120] BF16 (or [1] BF16 dummy when has_tap == 0)
//  13: ws_tmp        [425984] UINT8 (106,496 FP32 recyclable workspace)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "mhc_boundary_kernel.h"

namespace {
constexpr uint64_t kMhcDescWords = 16ull;

enum MhcBoundaryMode : uint32_t {
    kModeM0Sb = 0u,
    kModeM1Sb = 1u,
    kModeM2EngramSb = 2u,
    kModeM0Mb = 3u,
    kModeM2EngramMb = 4u,
};

__aicore__ inline float u32_bits_to_f32(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } cvt{};
    cvt.u = bits;
    return cvt.f;
}
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_mhc_boundary_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* h_u8 = reinterpret_cast<__gm__ uint8_t*>(ios[0]);
    auto* pre_gm = reinterpret_cast<__gm__ float*>(ios[1]);
    auto* x_u8 = reinterpret_cast<__gm__ uint8_t*>(ios[2]);
    auto* post_in_gm = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* comb_in_gm = reinterpret_cast<__gm__ float*>(ios[4]);
    auto* kv_u8 = reinterpret_cast<__gm__ uint8_t*>(ios[5]);
    auto* desc = reinterpret_cast<__gm__ const uint64_t*>(ios[6]);
    auto* res_u8 = reinterpret_cast<__gm__ uint8_t*>(ios[7]);
    auto* y_u8 = reinterpret_cast<__gm__ uint8_t*>(ios[8]);
    auto* next_gm = reinterpret_cast<__gm__ float*>(ios[9]);
    auto* post_gm = reinterpret_cast<__gm__ float*>(ios[10]);
    auto* comb_gm = reinterpret_cast<__gm__ float*>(ios[11]);
    auto* tap_u8 = reinterpret_cast<__gm__ uint8_t*>(ios[12]);
    auto* tmp_gm = reinterpret_cast<__gm__ float*>(ios[13]);

    if (desc == nullptr || tmp_gm == nullptr || h_u8 == nullptr || pre_gm == nullptr ||
        y_u8 == nullptr || next_gm == nullptr || post_gm == nullptr || comb_gm == nullptr) {
        return;
    }

    // Coherent scalar load of desc_u64 across mutated replays under no_dcci=True.
    dsv41::dcci_range(desc, kMhcDescWords * sizeof(uint64_t));

    auto* fn_dual_u8 = reinterpret_cast<__gm__ uint8_t*>(desc[0]);
    auto* base_gm = reinterpret_cast<__gm__ float*>(desc[1]);
    auto* scale_gm = reinterpret_cast<__gm__ float*>(desc[2]);
    auto* norm_gm = reinterpret_cast<__gm__ float*>(desc[3]);
    auto* qk_gm = reinterpret_cast<__gm__ float*>(desc[4]);

    const uint32_t mode = static_cast<uint32_t>(desc[5]);
    const unsigned T = static_cast<unsigned>(desc[6]);
    const unsigned ffn_slots = static_cast<unsigned>(desc[7]);
    const unsigned x_is_fp32 = static_cast<unsigned>(desc[8]);
    const unsigned has_tap = static_cast<unsigned>(desc[9]);
    const unsigned tap_slot = static_cast<unsigned>(desc[10]);
    const float eps = u32_bits_to_f32(static_cast<uint32_t>(desc[11]));
    const float rms_eps = u32_bits_to_f32(static_cast<uint32_t>(desc[12]));
    const unsigned rounds = static_cast<unsigned>(desc[13]);
    const unsigned kv_slot = static_cast<unsigned>(desc[14]);

    if (fn_dual_u8 == nullptr || base_gm == nullptr || scale_gm == nullptr || norm_gm == nullptr ||
        T == 0u || T > ag_hc::AG_HC_MAX_T_MB) {
        return;
    }
    __gm__ uint8_t* kv_ptr = (kv_u8 != nullptr)
        ? (kv_u8 + static_cast<uint64_t>(kv_slot) * static_cast<uint64_t>(T) * 25600ull * sizeof(bfloat16_t))
        : nullptr;

    switch (mode) {
        case kModeM0Sb:
            if (T > ag_hc::AG_HC_MAX_T) return;
            ag_hc::ag_hc_boundary_cube_body<0u>(
                h_u8, pre_gm, fn_dual_u8,
                nullptr, nullptr, nullptr,
                nullptr, tmp_gm, base_gm, scale_gm, norm_gm,
                y_u8, next_gm, post_gm, comb_gm, nullptr,
                T, ffn_slots, x_is_fp32, 0u, eps, rms_eps, rounds);
            return;
        case kModeM1Sb: {
            if (T > ag_hc::AG_HC_MAX_T || res_u8 == nullptr ||
                x_u8 == nullptr || post_in_gm == nullptr || comb_in_gm == nullptr) {
                return;
            }
            __gm__ uint8_t* tap_dst = nullptr;
            if (has_tap != 0u) {
                if (tap_u8 == nullptr || tap_slot >= 3u) return;
                tap_dst = tap_u8 + static_cast<uint64_t>(tap_slot) * ag_hc::AG_HC_D * sizeof(bfloat16_t);
            }
            ag_hc::ag_hc_boundary_cube_body<1u>(
                h_u8, pre_gm, fn_dual_u8,
                x_u8, post_in_gm, comb_in_gm,
                res_u8, tmp_gm, base_gm, scale_gm, norm_gm,
                y_u8, next_gm, post_gm, comb_gm, tap_dst,
                T, ffn_slots, x_is_fp32, has_tap, eps, rms_eps, rounds);
            return;
        }
        case kModeM2EngramSb:
            if (T > ag_hc::AG_HC_MAX_T || res_u8 == nullptr ||
                x_u8 == nullptr || post_in_gm == nullptr || comb_in_gm == nullptr ||
                kv_u8 == nullptr || qk_gm == nullptr) {
                return;
            }
            ag_hc::ag_hc_boundary_cube_body<2u>(
                h_u8, pre_gm, fn_dual_u8,
                x_u8, post_in_gm, comb_in_gm,
                res_u8, tmp_gm, base_gm, scale_gm, norm_gm,
                y_u8, next_gm, post_gm, comb_gm, nullptr,
                T, ffn_slots, x_is_fp32, 0u, eps, rms_eps, rounds, kv_ptr, qk_gm);
            return;
        case kModeM0Mb:
            ag_hc::ag_hc_boundary_cube_m0_mb_body(
                h_u8, pre_gm, fn_dual_u8, tmp_gm, base_gm, scale_gm, norm_gm,
                y_u8, next_gm, post_gm, comb_gm, T, eps, rms_eps, rounds);
            return;
        case kModeM2EngramMb:
            if (res_u8 == nullptr || kv_ptr == nullptr || qk_gm == nullptr) {
                return;
            }
            ag_hc::ag_hc_boundary_cube_m2_mb_body(
                h_u8, pre_gm, fn_dual_u8, res_u8, tmp_gm, base_gm, scale_gm, norm_gm,
                y_u8, next_gm, post_gm, comb_gm, kv_ptr, qk_gm, T, eps, rms_eps, rounds);
            return;
        default:
            return;
    }
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_mhc_boundary() {
    dsv41_mhc_boundary_impl(nullptr);
}
