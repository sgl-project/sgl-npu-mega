#pragma once

#include <cstdint>

namespace mk::operators {

// MIX 模式下每颗 AIC 配对 2 颗 AIV (subBlockIdx 0/1)，每 1 个 MIX tile 处理 2 个 KDA head 任务。
constexpr uint16_t kdaFgMixBlocks(uint32_t batch, uint32_t phase)
{
    if (phase == 1U) {
        return 16U;  // 16 AIC + 32 AIV (BS=1 4-lane V-split)
    }
    if (phase == 2U) {
        return 4U;   // 4 AIC + 8 AIV (BS=1 GatedNorm & conv commit)
    }
    const uint32_t pairs = batch * 4U;
    return static_cast<uint16_t>(pairs < 32U ? pairs : 32U);
}

struct KdaFgDirectTiling {
    uint32_t batch;
    uint32_t width;
    uint32_t convSlots;
    uint32_t stateSlots;
    uint32_t temporalSlots;
    uint32_t phase;
};

}  // namespace mk::operators
