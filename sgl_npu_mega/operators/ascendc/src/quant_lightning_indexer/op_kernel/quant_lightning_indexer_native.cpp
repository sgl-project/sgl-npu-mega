// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry point for DeepSeek-V4.1-Flash
// Quantized Lightning Indexer (`dsv41_quant_lightning_indexer`).
//
// Emits ELF EXEC with required BladeRT MIX symbol trio:
//   dsv41_quant_lightning_indexer_mix_aic,
//   dsv41_quant_lightning_indexer_impl.cube,
//   dsv41_quant_lightning_indexer_impl.vector
// No asc_init() or __schedmode__(1): BladeRT persistent kernel configures FFTS/atomic.

#define DSV41_BLADERT_NATIVE 1
#include <stdint.h>
#include "quant_lightning_indexer_kernel.h"

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_quant_lightning_indexer_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }
    // ABI-4 ios layout: 11 inputs [0..10], 3 outputs [11..13], 1 recyclable workspace [14].
    dsv41_qli_detail::qli_device_body(
        reinterpret_cast<__gm__ const uint8_t*>(ios[0]),
        reinterpret_cast<__gm__ const uint8_t*>(ios[1]),
        reinterpret_cast<__gm__ const float*>(ios[2]),
        reinterpret_cast<__gm__ const uint8_t*>(ios[3]),
        reinterpret_cast<__gm__ const uint8_t*>(ios[4]),
        reinterpret_cast<__gm__ const int32_t*>(ios[5]),
        reinterpret_cast<__gm__ const int32_t*>(ios[6]),
        reinterpret_cast<__gm__ const int32_t*>(ios[7]),
        reinterpret_cast<__gm__ const void*>(ios[8]),
        reinterpret_cast<__gm__ const int32_t*>(ios[9]),
        reinterpret_cast<__gm__ const int32_t*>(ios[10]),
        reinterpret_cast<__gm__ int32_t*>(ios[11]),
        reinterpret_cast<__gm__ int32_t*>(ios[12]),
        reinterpret_cast<__gm__ int32_t*>(ios[13]),
        reinterpret_cast<__gm__ uint8_t*>(ios[14]));
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_quant_lightning_indexer() {
    dsv41_quant_lightning_indexer_impl(nullptr);
}
