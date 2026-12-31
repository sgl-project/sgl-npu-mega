// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash MTE64 Sharded Embedding
// (`dsv41_sharded_embed_mte64`, Ascend 950DT / dav-3510, blocks=32 MIX wrapper over 64 AIVs).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. Zero hardware FFTS+ flags used internally; AIC returns immediately, 64 AIVs run body
//    with `lane = get_block_idx() * 2 + get_subblockid()`.
// 3. ios[0..3] (4 slots << PK_IO_CAPACITY=32):
//      0: ids          [n_tokens] INT32 or INT64
//      1: w_local_bf16 [rows_per_rank, 5120] BF16
//      2: desc_u64     [16] INT64 (packed uint64 descriptor; DCCI-invalidated on entry)
//      3: out_bf16     [n_tokens, repeat_rows, 5120] or [n_tokens, 5120] BF16
// 4. desc_u64[0..15] layout:
//      [0..7]  windows[0..7] (0 when with_comm == 0)
//      [8]     n_tokens | (rows_per_rank << 32)
//      [9]     repeat_rows | (id_is_i32 << 32)
//      [10]    rank | (with_comm << 32)
//      [11..15] reserved (0)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "sharded_embed_comm_kernel.h"

namespace {
constexpr uint64_t kEmbedDescWords = 16ull;
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_sharded_embed_mte64_impl(
        __gm__ const uint64_t* ios) {
#ifdef __DAV_C310_CUBE__
    (void)ios;
    return;
#endif
#ifdef __DAV_C310_VEC__
    if (ios == nullptr) {
        return;
    }
    auto* ids_gm       = reinterpret_cast<__gm__ uint8_t*>(ios[0]);
    auto* w_local_bf16 = reinterpret_cast<__gm__ bfloat16_t*>(ios[1]);
    auto* desc         = reinterpret_cast<__gm__ const uint64_t*>(ios[2]);
    auto* out_bf16     = reinterpret_cast<__gm__ bfloat16_t*>(ios[3]);
    if (ids_gm == nullptr || w_local_bf16 == nullptr || desc == nullptr || out_bf16 == nullptr) {
        return;
    }

    dsv41::dcci_range(desc, kEmbedDescWords * sizeof(uint64_t));

    const uint64_t w8  = desc[8];
    const uint64_t w9  = desc[9];
    const uint64_t w10 = desc[10];
    const unsigned n_tokens      = static_cast<unsigned>(w8 & 0xffffffffull);
    const unsigned rows_per_rank = static_cast<unsigned>(w8 >> 32);
    const unsigned repeat_rows   = static_cast<unsigned>(w9 & 0xffffffffull);
    const unsigned id_is_i32     = static_cast<unsigned>(w9 >> 32);
    const unsigned rank          = static_cast<unsigned>(w10 & 0xffffffffull);
    const bool with_comm         = ((w10 >> 32) != 0ull);

    if (n_tokens == 0u || n_tokens > 64u || rows_per_rank == 0u ||
        (repeat_rows != 1u && repeat_rows != 4u) || id_is_i32 > 1u) {
        return;
    }
    auto* w0 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[0]) : nullptr;
    auto* w1 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[1]) : nullptr;
    auto* w2 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[2]) : nullptr;
    auto* w3 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[3]) : nullptr;
    auto* w4 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[4]) : nullptr;
    auto* w5 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[5]) : nullptr;
    auto* w6 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[6]) : nullptr;
    auto* w7 = with_comm ? reinterpret_cast<__gm__ uint32_t*>(desc[7]) : nullptr;
    if (with_comm && (rank >= ag_comm::kWorld || w0 == nullptr)) {
        return;
    }

    const unsigned lane =
        static_cast<unsigned>(get_block_idx()) * 2u + static_cast<unsigned>(get_subblockid());
    ag_comm::ag_comm_sharded_embed_mte64_body(
        lane, out_bf16, ids_gm, w_local_bf16,
        n_tokens, rows_per_rank, repeat_rows, id_is_i32, rank, with_comm,
        w0, w1, w2, w3, w4, w5, w6, w7);
#endif
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_sharded_embed_mte64() {
    dsv41_sharded_embed_mte64_impl(nullptr);
}
