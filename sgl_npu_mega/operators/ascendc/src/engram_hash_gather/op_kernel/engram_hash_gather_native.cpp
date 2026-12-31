// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash Engram Hash+Gather+WKV
// (Ascend 950DT / dav-3510, 32 AIC + 64 AIV, bs=1..8, T <= 64).
//
// ios[0..6] (7 slots <= PK_IO_CAPACITY=32):
//   0: ids              [T] INT32 or INT64
//   1: positions        [T] INT64
//   2: req_pool_indices [bs] INT32 or INT64
//   3: history          [max_reqs, 3] INT32
//   4: desc_u64         [32] INT64 (packed uint64 descriptor; DCCI invalidated on entry)
//   5: out_kv           [2, T, 25600] BF16
//   6: ws               [4194304] UINT8 (recyclable workspace, ag_input::WS_BYTES)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "engram_hash_gather_kernel.h"

namespace {
constexpr uint64_t kEngramDescWords = 32ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_engram_hash_gather_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* ids_gm = reinterpret_cast<__gm__ uint8_t*>(ios[0]);
    auto* pos_gm = reinterpret_cast<__gm__ int64_t*>(ios[1]);
    auto* req_slot_gm = reinterpret_cast<__gm__ uint8_t*>(ios[2]);
    auto* history_gm = reinterpret_cast<__gm__ int32_t*>(ios[3]);
    auto* desc = reinterpret_cast<__gm__ const uint64_t*>(ios[4]);
    auto* out_assembled = reinterpret_cast<__gm__ bfloat16_t*>(ios[5]);
    auto* ws = reinterpret_cast<__gm__ uint8_t*>(ios[6]);

    if (desc == nullptr || out_assembled == nullptr || ws == nullptr) {
        return;
    }

    // Coherent scalar load of desc_u64 across mutated replays under no_dcci=True.
    dsv41::dcci_range(desc, kEngramDescWords * sizeof(uint64_t));

    auto* token_map_gm = reinterpret_cast<__gm__ int64_t*>(desc[0]);
    auto* mult_gm = reinterpret_cast<__gm__ int64_t*>(desc[1]);
    auto* primes_gm = reinterpret_cast<__gm__ int64_t*>(desc[2]);
    auto* offsets_gm = reinterpret_cast<__gm__ int64_t*>(desc[3]);
    auto* t0_gm = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* s0_gm = reinterpret_cast<__gm__ uint8_t*>(desc[5]);
    auto* t1_gm = reinterpret_cast<__gm__ uint8_t*>(desc[6]);
    auto* s1_gm = reinterpret_cast<__gm__ uint8_t*>(desc[7]);
    auto* b0 = reinterpret_cast<__gm__ uint8_t*>(desc[8]);
    auto* b1 = reinterpret_cast<__gm__ uint8_t*>(desc[9]);
    auto* g0_bounds_gm = reinterpret_cast<__gm__ int32_t*>(desc[10]);
    auto* g1_bounds_gm = reinterpret_cast<__gm__ int32_t*>(desc[11]);
    auto* w0 = reinterpret_cast<__gm__ uint32_t*>(desc[12]);
    auto* w1 = reinterpret_cast<__gm__ uint32_t*>(desc[13]);
    auto* w2 = reinterpret_cast<__gm__ uint32_t*>(desc[14]);
    auto* w3 = reinterpret_cast<__gm__ uint32_t*>(desc[15]);
    auto* w4 = reinterpret_cast<__gm__ uint32_t*>(desc[16]);
    auto* w5 = reinterpret_cast<__gm__ uint32_t*>(desc[17]);
    auto* w6 = reinterpret_cast<__gm__ uint32_t*>(desc[18]);
    auto* w7 = reinterpret_cast<__gm__ uint32_t*>(desc[19]);

    const unsigned T = static_cast<unsigned>(desc[20]);
    const unsigned bs_raw = static_cast<unsigned>(desc[21]);
    const unsigned rank = static_cast<unsigned>(desc[22]);
    const unsigned vocab_size = static_cast<unsigned>(desc[23]);
    const unsigned flags = static_cast<unsigned>(desc[24]);
    const int64_t pad_id = static_cast<int64_t>(desc[25]);
    const int64_t image_token_id = static_cast<int64_t>(desc[26]);
    const int64_t mm_pad_shift = static_cast<int64_t>(desc[27]);

    if (T == 0u || rank >= ag_input::kWorld) {
        return;
    }

    const unsigned blk = static_cast<unsigned>(get_block_idx());
    unsigned sub = 0u;
#ifdef __DAV_C310_VEC__
    sub = static_cast<unsigned>(get_subblockid());
#endif

    if (bs_raw > 1u || T > 9u) {
        const unsigned bs = (bs_raw > 0u) ? bs_raw : 1u;
        if (bs > 8u || T > 64u || (T % bs) != 0u) {
            return;
        }
        const unsigned n_tok = T / bs;
        if (n_tok == 0u || n_tok > 8u) {
            return;
        }
        ag_input::ag_input_engram_sgl_hash_mte_mb_body(
            blk, sub,
            ids_gm, pos_gm, req_slot_gm, history_gm,
            token_map_gm, mult_gm, primes_gm, offsets_gm,
            t0_gm, s0_gm, t1_gm, s1_gm, b0, b1, g0_bounds_gm, g1_bounds_gm,
            out_assembled, ws,
            bs, n_tok, rank, pad_id, image_token_id, mm_pad_shift, vocab_size, flags,
            w0, w1, w2, w3, w4, w5, w6, w7);
        return;
    }

    ag_input::ag_input_engram_sgl_hash_mte_body(
        blk, sub,
        ids_gm, pos_gm, req_slot_gm, history_gm,
        token_map_gm, mult_gm, primes_gm, offsets_gm,
        t0_gm, s0_gm, t1_gm, s1_gm, b0, b1, g0_bounds_gm, g1_bounds_gm,
        out_assembled, ws,
        T, rank, pad_id, image_token_id, mm_pad_shift, vocab_size, flags,
        w0, w1, w2, w3, w4, w5, w6, w7);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_engram_hash_gather() {
    dsv41_engram_hash_gather_impl(nullptr);
}
