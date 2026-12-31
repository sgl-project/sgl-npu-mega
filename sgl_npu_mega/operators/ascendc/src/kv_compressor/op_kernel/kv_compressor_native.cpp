// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash KV Compressor
// (Ascend 950DT / dav-3510, 32 AIC + 64 AIV, cmp_ratio = 2).
//
// BladeRT contracts:
// 1. Do NOT call asc_init() or use __schedmode__(1): BladeRT configures FFTS/atomic.
// 2. ios[0..11]:
//      0: x                 [T, 5120] BF16
//      1: wkv               [512, 5120] BF16
//      2: wgate             [512, 5120] BF16
//      3: state_cache_in    [num_banks, ring_size, 1024] FP32
//      4: state_block_table [bs] INT32
//      5: cu_seqlens        [bs + 1] INT32
//      6: seqused           [bs] INT32
//      7: start_pos         [bs] INT32
//      8: params_i32        [8] INT32 {T, bs, t_cmp, ring_size, num_banks, cmp_ratio, 0, 0}
//      9: out_kv            [t_cmp, 512] BF16
//     10: state_cache_out   [num_banks, ring_size, 1024] FP32 (detached alias of state_cache_in)
//     11: ws_kv_gate        [262144] UINT8 (recyclable workspace)
// 3. Invalidates params_i32 cache line via asc_dcci_single + DSB_DDR so mutated replays stay
//    coherent even when registered with no_dcci=True.

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "kv_compressor_kernel.h"

extern "C" __attribute__((noinline)) __aicore__ void dsv41_kv_compressor_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* x = reinterpret_cast<__gm__ bfloat16_t*>(ios[0]);
    auto* wkv = reinterpret_cast<__gm__ bfloat16_t*>(ios[1]);
    auto* wgate = reinterpret_cast<__gm__ bfloat16_t*>(ios[2]);
    auto* state_cache_in = reinterpret_cast<__gm__ float*>(ios[3]);
    auto* state_block_table = reinterpret_cast<__gm__ int32_t*>(ios[4]);
    auto* cu_seqlens = reinterpret_cast<__gm__ int32_t*>(ios[5]);
    auto* seqused = reinterpret_cast<__gm__ int32_t*>(ios[6]);
    auto* start_pos = reinterpret_cast<__gm__ int32_t*>(ios[7]);
    auto* params_i32 = reinterpret_cast<__gm__ const int32_t*>(ios[8]);
    auto* out_kv = reinterpret_cast<__gm__ bfloat16_t*>(ios[9]);
    auto* state_cache_out = reinterpret_cast<__gm__ float*>(ios[10]);
    auto* ws_kv_gate = reinterpret_cast<__gm__ float*>(ios[11]);

    if (params_i32 == nullptr || ws_kv_gate == nullptr) {
        return;
    }

    // Coherent scalar load of params_i32 across mutated replays under no_dcci=True.
    const uint64_t p_beg = reinterpret_cast<uint64_t>(params_i32) & ~63ull;
    const uint64_t p_end = (reinterpret_cast<uint64_t>(params_i32) + 32ull + 63ull) & ~63ull;
    for (uint64_t addr = p_beg; addr < p_end; addr += 64ull) {
        asc_dcci_single(reinterpret_cast<__gm__ void*>(addr));
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    const uint32_t T = static_cast<uint32_t>(params_i32[0]);
    const uint32_t bs = static_cast<uint32_t>(params_i32[1]);
    const uint32_t t_cmp = static_cast<uint32_t>(params_i32[2]);
    const uint32_t ring_size = static_cast<uint32_t>(params_i32[3]);
    const uint32_t num_banks = static_cast<uint32_t>(params_i32[4]);
    const uint32_t cmp_ratio = static_cast<uint32_t>(params_i32[5]);

    const unsigned blk = static_cast<unsigned>(get_block_idx());
    unsigned lane = 0u;
#ifdef __DAV_C310_VEC__
    lane = static_cast<unsigned>(get_subblockid());
#endif

    dsv41_kv_cmp::dsv41_kv_compressor_body(
        blk, lane,
        x, wkv, wgate,
        state_cache_in, state_block_table, cu_seqlens, seqused, start_pos,
        out_kv,
        (state_cache_out != nullptr) ? state_cache_out : state_cache_in,
        ws_kv_gate,
        T, bs, t_cmp, ring_size, num_banks, cmp_ratio);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_kv_compressor() {
    dsv41_kv_compressor_impl(nullptr);
}
