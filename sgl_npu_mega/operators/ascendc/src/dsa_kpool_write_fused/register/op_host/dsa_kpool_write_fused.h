#pragma once
#include <cstdint>

namespace mk::operators {
struct DsaKpoolWriteFusedTiling {
    uint32_t indexSlots;
    uint32_t tailSlots;
    uint32_t totalTokens;
    uint32_t totalPools;
};
}
