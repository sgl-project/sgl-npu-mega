#include "pk_kernel.h"
#include "kernel_operator.h"
using namespace AscendC;
namespace RoutingSparse {
constexpr uint32_t Experts = 288;
constexpr uint32_t Width = 4096;
constexpr uint32_t ScaleBytes = 128;
constexpr uint32_t MaxRoutes = 64;

// High bits map to smaller expert IDs. Initialize only seen counts and emit in set-bit order across 9 words without scanning empty experts.
// Caller has already vector-zeroed the upper half-words and tail of the table.
__aicore__ inline void BuildGroups(__ubuf__ int32_t *ids, __ubuf__ int32_t *pairs,
                                   uint32_t routes)
{
    uint16_t counts[Experts];
    uint32_t active[9] = {};
    for (uint32_t i = 0; i < routes; ++i) {
        const uint32_t raw = static_cast<uint32_t>(ids[i]);
        const uint32_t e = raw < Experts ? raw : Experts - 1;
        const uint32_t bit = 0x80000000u >> (e % 32);
        const uint32_t word = active[e / 32];
        counts[e] = (word & bit) ? counts[e] + 1 : 1;
        active[e / 32] = word | bit;
    }
    uint32_t group = 0;
    for (uint32_t i = 0; i < 9; ++i) {
        uint32_t bits = active[i];
        while (bits) {
            const uint32_t index = __builtin_clz(bits);
            const uint32_t expert = 32 * i + index;
            const uint32_t count = counts[expert];
            pairs[group * 4] = expert;
            pairs[group * 4 + 2] = count;
            ++group;
            bits ^= 0x80000000u >> index;
        }
    }
}
}

namespace RoutingSparse {
struct RoutingArgs {
    uint32_t routes;
    uint32_t scatterBlocks;
};

// Low 6 bits encode original position (routes <= 64) for stable ordering across equal experts and all invalid rows.
__simd_vf__ inline void RankToken(__ubuf__ int32_t *ids, __ubuf__ float *dst, uint32_t routes, uint32_t posStart)
{
    using namespace AscendC::Reg;
    auto active = UpdateMask<int32_t>(routes);
    RegTensor<int32_t> raw, sentinel, key, index;
    RegTensor<float> one, zero, hits, sum;
    MaskReg positive, valid, before;
    LoadAlign(raw, ids);
    Compares<int32_t, CMPMODE::GE>(positive, raw, 0, active);
    Compares<int32_t, CMPMODE::LT>(valid, raw, int32_t(Experts), positive);
    Duplicate(sentinel, int32_t(Experts));
    Select(key, raw, sentinel, valid);
    ShiftLefts(key, key, int16_t(6), active);
    Arange(index, int32_t(0));
    Add(key, key, index, active);
    Duplicate(one, 1.0f);
    Duplicate(zero, 0.0f);
    StoreAlign(ids + 64, key, active);
    LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    auto first = CreateMask<float, MaskPattern::VL1>();
    for (uint16_t i = 0; i < 8; ++i) {
        RegTensor<int32_t> pivot;
        LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(pivot, ids + 64 + posStart + i);
        Compare<int32_t, CMPMODE::LT>(before, key, pivot, active);
        Select(hits, one, zero, before);
        ReduceSum(sum, hits, active);
        AscendC::Reg::DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst + i, sum, first);
    }
}

template<uint16_t Vectors>
__simd_vf__ inline void ClearBlocks(__ubuf__ int32_t *dst)
{
    using namespace AscendC::Reg;
    auto all = CreateMask<int32_t, MaskPattern::ALL>();
    RegTensor<int32_t> zero;
    Duplicate(zero, 0);
    for (uint16_t i = 0; i < Vectors; ++i) {
        StoreAlign(dst + i * 64, zero, all);
    }
}

__aicore__ inline void TokenOwnerFast(const __gm__ uint64_t *ios, LocalTensor<int32_t> ids,
                                      uint32_t token, uint32_t routes)
{
    GlobalTensor<uint8_t> x, scale, expanded, expandedScale;
    GlobalTensor<int32_t> invGm;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[0]));
    scale.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[1]));
    expanded.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[3]));
    expandedScale.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[4]));
    invGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ios[5]));

    LocalTensor<float> ranks(TPosition::VECCALC, 512, 64);
    LocalTensor<int32_t> invUb(TPosition::VECCALC, 768, 8);
    LocalTensor<uint8_t> row(TPosition::VECCALC, 1024, 17 * 256);
    LocalTensor<uint8_t> zeroRow(TPosition::VECCALC, 5632, 17 * 256);

    // Load token activation and scale once and reuse across all 8 routes, overlapped with vectorized stable ranking.
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(row, x[token * Width], Width);
    DataCopy(row[Width], scale[token * ScaleBytes], ScaleBytes);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

    const uint32_t posStart = token * 8U;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    RankToken(reinterpret_cast<__ubuf__ int32_t *>(ids.GetPhyAddr()),
              reinterpret_cast<__ubuf__ float *>(ranks.GetPhyAddr()), routes, posStart);
    SetFlag<HardEvent::V_S>(EVENT_ID0);

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    bool hasInvalid = false;
    uint32_t exps[8];
    for (uint32_t i = 0; i < 8; ++i) {
        exps[i] = static_cast<uint32_t>(ids.GetValue(posStart + i));
        if (exps[i] >= Experts) {
            hasInvalid = true;
        }
    }
    if (hasInvalid) {
        ClearBlocks<17>(reinterpret_cast<__ubuf__ int32_t *>(zeroRow.GetPhyAddr()));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    }

    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    uint32_t dsts[8];
    for (uint32_t i = 0; i < 8; ++i) {
        dsts[i] = static_cast<uint32_t>(ranks.GetValue(i));
        invUb.SetValue(i, static_cast<int32_t>(dsts[i]));
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(invGm[posStart], invUb, 8);

    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    if (hasInvalid) {
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    }
    for (uint32_t i = 0; i < 8; ++i) {
        if (exps[i] >= Experts) {
            DataCopy(expanded[dsts[i] * Width], zeroRow, Width);
            DataCopy(expandedScale[dsts[i] * ScaleBytes], zeroRow[Width], ScaleBytes);
        } else {
            DataCopy(expanded[dsts[i] * Width], row, Width);
            DataCopy(expandedScale[dsts[i] * ScaleBytes], row[Width], ScaleBytes);
        }
    }
}

__aicore__ inline void Metadata(const __gm__ uint64_t *ios, LocalTensor<int32_t> ids,
                                uint32_t routes, uint32_t workOffset)
{
    GlobalTensor<int32_t> pairsGm;
    pairsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ios[6]));
    LocalTensor<int32_t> work(TPosition::VECCALC, workOffset, 1152);
    auto pairs = reinterpret_cast<__ubuf__ int32_t *>(work.GetPhyAddr());
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    ClearBlocks<18>(pairs);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    BuildGroups(reinterpret_cast<__ubuf__ int32_t *>(ids.GetPhyAddr()), pairs, routes);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(pairsGm, work, 1152);
}

__aicore__ inline void Run(__gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t tId, uint16_t tCnt)
{
    if (!args || tId >= tCnt) {
        return;
    }
    const auto *tiling = reinterpret_cast<__gm__ const RoutingArgs *>(args);
    const uint32_t routes = tiling->routes;
    const uint32_t scatterBlocks = tiling->scatterBlocks;
    if (routes < 8 || routes > MaxRoutes || (routes & 7u) != 0 ||
        scatterBlocks != (routes >> 3) || static_cast<uint32_t>(tCnt) != scatterBlocks + 1u) {
        return;
    }
    GlobalTensor<int32_t> expertIds;
    expertIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ios[2]));
    LocalTensor<int32_t> ids(TPosition::VECCALC, 0, 128);
    DataCopy(ids, expertIds, routes);
    if (tId < scatterBlocks) {
        TokenOwnerFast(ios, ids, tId, routes);
    } else if (tId == scatterBlocks) {
        Metadata(ios, ids, routes, 256);
    }
    PipeBarrier<PIPE_ALL>();
}
}

extern "C" __attribute__((noinline)) __aicore__ void moe_init_routing_sparse_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t tId, uint16_t tCnt)
{
    RoutingSparse::Run(ios, args, tId, tCnt);
}

extern "C" __global__ __aicore__ void moe_init_routing_sparse()
{
    moe_init_routing_sparse_impl_v2(nullptr, nullptr, 0, 0);
}
