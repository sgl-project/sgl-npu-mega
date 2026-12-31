// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash Multi-Batch Replay Metadata
// (`dsv41_replay_meta_batch`, Ascend 950DT / dav-3510, blocks=32 MIX wrapper executing on AIV 0).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. Zero hardware FFTS+ flags used internally; AIC and AIV pid != 0 return immediately.
// 3. ios[0..6] (7 slots << PK_IO_CAPACITY=32):
//      0: req_to_token       [num_reqs, req_stride] INT32/INT64
//      1: req_pool_indices   [bs] INT32/INT64
//      2: full_to_swa_mapping[map_len] INT32/INT64
//      3: seq_lens_dev       [bs] INT32/INT64
//      4: swa_page_table_in  [bs, bt_stride] INT32/INT64
//      5: desc_u64           [16] INT64 (packed uint64 descriptor; DCCI-invalidated on entry)
//      6: swa_page_table_out [bs, bt_stride] INT32/INT64 (detached alias of swa_page_table_in)
// 4. desc_u64[0..15] layout:
//      [0]  out_cache_loc         (optional, 0)
//      [1]  block_tables          (optional, 0)
//      [2]  block_tables_swa      (optional, 0)
//      [3]  cycle_tbl             (optional, 0)
//      [4]  actual_seq_lengths_kv (optional, 0)
//      [5]  start_pos             (optional, 0)
//      [6]  seqused               (optional, 0)
//      [7]  live_mask_buf         (optional, 0)
//      [8]  swa_loc_out           (optional, 0)
//      [9]  bs | (req_stride << 32)
//      [10] bt_stride | (page_size << 32)
//      [11] max_seq_pages_packed | (map_len << 32)
//      [12] n_loc_packed | (n_tok << 32)
//      [13] dtype_flags | (0 << 32)
//      [14..15] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "pa_kv_bridge_kernel.h"

namespace {
constexpr uint64_t kReplayMetaDescWords = 16ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_replay_meta_batch_impl(
        __gm__ const uint64_t* ios) {
#ifdef __DAV_C310_CUBE__
    (void)ios;
    return;
#endif
#ifdef __DAV_C310_VEC__
    if (get_block_idx() != 0 || get_subblockid() != 0 || ios == nullptr) {
        return;
    }

    auto* req_to_token        = reinterpret_cast<__gm__ const void*>(ios[0]);
    auto* req_pool_indices    = reinterpret_cast<__gm__ const void*>(ios[1]);
    auto* full_to_swa_mapping = reinterpret_cast<__gm__ const void*>(ios[2]);
    auto* seq_lens_dev        = reinterpret_cast<__gm__ const void*>(ios[3]);
    auto* swa_page_table_in   = reinterpret_cast<__gm__ void*>(ios[4]);
    auto* desc                = reinterpret_cast<__gm__ const uint64_t*>(ios[5]);
    auto* swa_page_table_out  = reinterpret_cast<__gm__ void*>(ios[6]);
    if (req_to_token == nullptr || req_pool_indices == nullptr ||
        full_to_swa_mapping == nullptr || seq_lens_dev == nullptr || desc == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kReplayMetaDescWords * sizeof(uint64_t));

    auto* out_cache_loc         = reinterpret_cast<__gm__ const void*>(desc[0]);
    auto* block_tables          = reinterpret_cast<__gm__ void*>(desc[1]);
    auto* block_tables_swa      = reinterpret_cast<__gm__ void*>(desc[2]);
    auto* cycle_tbl             = reinterpret_cast<__gm__ void*>(desc[3]);
    auto* actual_seq_lengths_kv = reinterpret_cast<__gm__ void*>(desc[4]);
    auto* start_pos             = reinterpret_cast<__gm__ void*>(desc[5]);
    auto* seqused               = reinterpret_cast<__gm__ void*>(desc[6]);
    auto* live_mask_buf         = reinterpret_cast<__gm__ void*>(desc[7]);
    auto* swa_loc_out           = reinterpret_cast<__gm__ void*>(desc[8]);

    const uint64_t w9  = desc[9];
    const uint64_t w10 = desc[10];
    const uint64_t w11 = desc[11];
    const uint64_t w12 = desc[12];
    const uint64_t w13 = desc[13];

    const uint32_t bs                   = static_cast<uint32_t>(w9 & 0xffffffffull);
    const uint32_t req_stride           = static_cast<uint32_t>(w9 >> 32);
    const uint32_t bt_stride            = static_cast<uint32_t>(w10 & 0xffffffffull);
    const uint32_t page_size            = static_cast<uint32_t>(w10 >> 32);
    const uint32_t max_seq_pages_packed = static_cast<uint32_t>(w11 & 0xffffffffull);
    const uint32_t map_len              = static_cast<uint32_t>(w11 >> 32);
    const uint32_t n_loc_packed         = static_cast<uint32_t>(w12 & 0xffffffffull);
    const uint32_t n_tok                = static_cast<uint32_t>(w12 >> 32);
    const uint32_t dtype_flags          = static_cast<uint32_t>(w13 & 0xffffffffull);

    if (bs == 0u || bs > 64u || page_size == 0u) {
        return;
    }

    __gm__ void* swa_pt = (swa_page_table_out != nullptr) ? swa_page_table_out : swa_page_table_in;
    pa_opt41_replay_meta_batch_body(
        req_to_token, req_pool_indices, full_to_swa_mapping, out_cache_loc,
        block_tables, block_tables_swa, swa_pt, cycle_tbl,
        actual_seq_lengths_kv, start_pos, seqused, live_mask_buf, swa_loc_out, seq_lens_dev,
        bs, req_stride, bt_stride, page_size, max_seq_pages_packed, map_len,
        n_loc_packed, n_tok, dtype_flags);
#endif
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_replay_meta_batch() {
    dsv41_replay_meta_batch_impl(nullptr);
}
