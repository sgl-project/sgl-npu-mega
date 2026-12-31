// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash
// Quantized Sparse Lightning Indexer (`dsv41_quant_sparse_lightning_indexer`)
// (Ascend 950DT / dav-3510, 32 AIC + 64 AIV, cmp_ratio = 1).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. ios[0..13]:
//      0: q                       [T, 32, 64] UINT8 (fp4x2_e2m1_t)
//      1: descale_q               [T, 32, 4]  UINT8 (fp8_e8m0_t)
//      2: w                       [T, 32]     FP32
//      3: k                       [P_idx, 64, 64] UINT8 (native split index K pool)
//      4: descale_k               [P_idx, 64, 4]  UINT8 (native split index scale pool)
//      5: block_tables            [bs, max_pages] INT32 (direct page_size=128 block table)
//      6: candidate_block_indices [T, max_cand_blocks] INT32
//      7: candidate_block_lengths [T] INT32
//      8: cu_seqlens_q            [bs + 1] INT32
//      9: seqused_q               [bs] INT32
//     10: positions_or_seqk       [T] INT64 (mode_flag & 1) or [bs] INT32 ((mode_flag & 1) == 0)
//     11: params_i32              [16] INT32
//     12: out_indices             [T, topk] INT32
//     13: ws                      [kWsBytes] UINT8 (recyclable workspace)
// 3. Invalidates scalar-read metadata cache lines via asc_dcci_single + DSB_DDR so mutated
//    replays stay coherent even when registered with no_dcci=True.

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "quant_sparse_lightning_indexer_kernel.h"

extern "C" __attribute__((noinline)) __aicore__ void dsv41_quant_sparse_lightning_indexer_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* q = reinterpret_cast<__gm__ uint8_t*>(ios[0]);
    auto* descale_q = reinterpret_cast<__gm__ uint8_t*>(ios[1]);
    auto* w = reinterpret_cast<__gm__ float*>(ios[2]);
    auto* k = reinterpret_cast<__gm__ uint8_t*>(ios[3]);
    auto* descale_k = reinterpret_cast<__gm__ uint8_t*>(ios[4]);
    auto* block_tables = reinterpret_cast<__gm__ int32_t*>(ios[5]);
    auto* candidate_block_indices = reinterpret_cast<__gm__ int32_t*>(ios[6]);
    auto* candidate_block_lengths = reinterpret_cast<__gm__ int32_t*>(ios[7]);
    auto* cu_seqlens_q = reinterpret_cast<__gm__ int32_t*>(ios[8]);
    auto* seqused_q = reinterpret_cast<__gm__ int32_t*>(ios[9]);
    auto* positions_or_seqk = reinterpret_cast<__gm__ const void*>(ios[10]);
    auto* params_i32 = reinterpret_cast<__gm__ const int32_t*>(ios[11]);
    auto* out_indices = reinterpret_cast<__gm__ int32_t*>(ios[12]);
    auto* ws = reinterpret_cast<__gm__ uint8_t*>(ios[13]);

    if (params_i32 == nullptr || ws == nullptr) {
        return;
    }

    // Coherent scalar load of params_i32 under no_dcci=True.
    dsv41_qsli_op::dcci_gm_range(params_i32, 64ull);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    const uint32_t T = static_cast<uint32_t>(params_i32[0]);
    const uint32_t bs = static_cast<uint32_t>(params_i32[1]);
    const uint32_t max_pages = static_cast<uint32_t>(params_i32[2]);
    const uint32_t topk = static_cast<uint32_t>(params_i32[3]);
    const uint32_t cand_block_size = static_cast<uint32_t>(params_i32[4]);
    const uint32_t max_cand_blocks = static_cast<uint32_t>(params_i32[5]);
    const uint32_t mode_flag = static_cast<uint32_t>(params_i32[6]);
    const uint32_t max_idx_pages = static_cast<uint32_t>(params_i32[7]);

    if (T == 0u || T > dsv41_qsli_op::kMaxT || bs == 0u || bs > dsv41_qsli_op::kMaxBs) {
        return;
    }

    // Coherent scalar loads of tiny per-step metadata arrays under mutated replays.
    dsv41_qsli_op::dcci_gm_range(candidate_block_lengths, static_cast<uint64_t>(T) * 4ull);
    dsv41_qsli_op::dcci_gm_range(cu_seqlens_q, static_cast<uint64_t>(bs + 1u) * 4ull);
    dsv41_qsli_op::dcci_gm_range(seqused_q, static_cast<uint64_t>(bs) * 4ull);
    const uint64_t pos_bytes = ((mode_flag & dsv41_qsli_op::kModeFlagPositionsI64) != 0u)
        ? (static_cast<uint64_t>(T) * 8ull)
        : (static_cast<uint64_t>(bs) * 4ull);
    dsv41_qsli_op::dcci_gm_range(positions_or_seqk, pos_bytes);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    const unsigned blk = static_cast<unsigned>(get_block_idx());
    unsigned sub = 0u;
#ifdef __DAV_C310_VEC__
    sub = static_cast<unsigned>(get_subblockid());
#endif

    dsv41_qsli_op::dsv41_qsli_body(
        blk, sub,
        q, descale_q, w, k, descale_k,
        block_tables, candidate_block_indices, candidate_block_lengths,
        cu_seqlens_q, seqused_q, positions_or_seqk,
        out_indices, ws,
        T, bs, max_pages, topk, cand_block_size, max_cand_blocks, mode_flag, max_idx_pages);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_quant_sparse_lightning_indexer() {
    dsv41_quant_sparse_lightning_indexer_impl(nullptr);
}
