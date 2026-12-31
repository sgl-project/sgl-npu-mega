// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash DSPARK Static Epilogue
// (`dsv41_dspark_static_epilogue`, Ascend 950DT / dav-3510, blocks=32 MIX wrapper executing on AIV 0).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. Zero hardware FFTS+ flags used internally; AIC and AIV pid != 0 return immediately.
// 3. ios[0..15] (8 inputs + 8 outputs = 16 slots << PK_IO_CAPACITY=32):
//      0: candidates             [bs, 6] INT64/INT32
//      1: target_predict         [bs * 6] INT64/INT32 (from dsv41_vocab_top1_mx4_mb)
//      2: seq_lens               [bs] INT32/INT64
//      3: req_pool_indices       [bs] INT32/INT64
//      4: out_cache_loc          [bs * 6] INT32/INT64
//      5: full_to_swa            [map_len] INT32/INT64
//      6: engram_history_in      [pool, hist_width] INT64/INT32 (in-place updated state)
//      7: desc_u64               [16] INT64 (optional aux ptrs + scalars; DCCI-invalidated on entry)
//      8: num_correct_drafts_out [bs] INT32/INT64
//      9: bonus_out              [bs] INT64
//     10: cap_trim_lens_out      [bs] INT32
//     11: accept_lens_out        [bs] INT32
//     12: new_seq_lens_out       [bs] INT32/INT64
//     13: out_tokens_out         [bs, 6] INT64
//     14: committed_swa_loc_out  [bs * 6] INT32 (fed into dsv41_dspark_seed_mx8_mb as swa_loc)
//     15: engram_history_out     [pool, hist_width] INT64/INT32 (detached alias of engram_history_in)
// 4. desc_u64[0..15] layout:
//      [0]  verify_lens                (optional, 0 -> 6)
//      [1]  inject_gate                (optional, 0 -> 1)
//      [2]  block_accept_lens_out      (optional, 0)
//      [3]  future_relay_new_seq_lens  (optional, 0)
//      [4]  future_relay_output_tokens (optional, 0)
//      [5]  gated_commit_lens_out      (optional, 0)
//      [6]  bs | (hist_stride << 32)
//      [7]  hist_width | (map_len << 32)
//      [8]  dtype_flags | (ctrl_flags << 32)   // ctrl bit 0 = disable_swa, bit 1 = disable_engram
//      [9..15] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "pa_kv_bridge_kernel.h"

namespace {
constexpr uint64_t kStaticEpiDescWords = 16ull;
constexpr uint32_t kCtrlDisableSwa     = 1u << 0;
constexpr uint32_t kCtrlDisableEngram  = 1u << 1;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_dspark_static_epilogue_impl(
        __gm__ const uint64_t* ios) {
#ifdef __DAV_C310_CUBE__
    (void)ios;
    return;
#endif
#ifdef __DAV_C310_VEC__
    if (get_block_idx() != 0 || get_subblockid() != 0 || ios == nullptr) {
        return;
    }

    auto* desc = reinterpret_cast<__gm__ const uint64_t*>(ios[7]);
    if (desc == nullptr || ios[0] == 0ull || ios[1] == 0ull || ios[2] == 0ull || ios[3] == 0ull ||
        ios[8] == 0ull || ios[9] == 0ull || ios[10] == 0ull || ios[11] == 0ull ||
        ios[12] == 0ull || ios[13] == 0ull) {
        return;
    }

    dsv41::dcci_range(desc, kStaticEpiDescWords * sizeof(uint64_t));

    const uint64_t w6 = desc[6];
    const uint64_t w7 = desc[7];
    const uint64_t w8 = desc[8];

    const uint32_t bs          = static_cast<uint32_t>(w6 & 0xffffffffull);
    const uint32_t hist_stride = static_cast<uint32_t>(w6 >> 32);
    const uint32_t hist_width  = static_cast<uint32_t>(w7 & 0xffffffffull);
    const uint32_t map_len     = static_cast<uint32_t>(w7 >> 32);
    const uint32_t dtype_flags = static_cast<uint32_t>(w8 & 0xffffffffull);
    const uint32_t ctrl_flags  = static_cast<uint32_t>(w8 >> 32);

    if (bs == 0u || bs > 64u) {
        return;
    }

    const bool disable_swa    = (ctrl_flags & kCtrlDisableSwa) != 0u;
    const bool disable_engram = (ctrl_flags & kCtrlDisableEngram) != 0u || hist_width == 0u;

    PaDsparkEpilogueDesc epi{};
    epi.candidates                 = ios[0];
    epi.target_predict             = ios[1];
    epi.seq_lens                   = ios[2];
    epi.req_pool_indices           = ios[3];
    epi.out_cache_loc              = disable_swa ? 0ull : ios[4];
    epi.full_to_swa                = disable_swa ? 0ull : ios[5];
    epi.verify_lens                = desc[0];
    epi.inject_gate                = desc[1];
    epi.num_correct_drafts_out     = ios[8];
    epi.bonus_out                  = ios[9];
    epi.cap_trim_lens_out          = ios[10];
    epi.accept_lens_out            = ios[11];
    epi.new_seq_lens_out           = ios[12];
    epi.out_tokens_out             = ios[13];
    epi.block_accept_lens_out      = desc[2];
    epi.engram_history             = disable_engram ? 0ull : ((ios[15] != 0ull) ? ios[15] : ios[6]);
    epi.future_relay_new_seq_lens  = desc[3];
    epi.future_relay_output_tokens = desc[4];
    epi.committed_swa_loc_out      = disable_swa ? 0ull : ios[14];
    epi.gated_commit_lens_out      = desc[5];

    pa_dspark_static_epilogue_body(epi, bs, hist_stride, hist_width, map_len, dtype_flags);
#endif
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_dspark_static_epilogue() {
    dsv41_dspark_static_epilogue_impl(nullptr);
}
