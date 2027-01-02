/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MoeInitRouting Kernel - stable small-batch expert routing for static A5 capture.
 */
#ifndef MOE_INIT_ROUTING_H
#define MOE_INIT_ROUTING_H

#include "kernel_operator.h"
#include "../op_host/moe_init_routing_tiling.h"

using namespace AscendC;
using namespace mk::operators;

constexpr uint32_t kMoeSimdLanes = 64;
constexpr uint32_t kMoeSimdMaxQueries = 64;

__simd_vf__ inline void SimdComputeRanksAndCounts(
    __ubuf__ int32_t* keys,
    __ubuf__ int32_t* idx64,
    __ubuf__ int32_t* qPos,
    __ubuf__ int32_t* qExp,
    uint32_t numRankQ,
    uint32_t countBegin,
    uint32_t numCountQ,
    uint32_t routes,
    int32_t experts,
    __ubuf__ float* outBlocks)
{
    using namespace AscendC::MicroAPI;
    MaskReg full = CreateMask<int32_t, MaskPattern::ALL>();
    MaskReg fullF = CreateMask<float, MaskPattern::ALL>();
    RegTensor<int32_t> laneIdx;
    LoadAlign(laneIdx, idx64);

    RegTensor<float> oneF, zeroF;
    Duplicate(oneF, 1.0f, fullF);
    Duplicate(zeroF, 0.0f, fullF);

    const uint32_t numChunks = (routes + kMoeSimdLanes - 1u) / kMoeSimdLanes;

    // 1) Compute dstRow for each requested route position:
    //    valid:   #{j : 0<=keys[j]<e} + #{j < pos : keys[j]==e}
    //    invalid: #{j : 0<=keys[j]<experts} + #{j < pos : keys[j]<0 || keys[j]>=experts}
    for (uint32_t q = 0; q < numRankQ; ++q) {
        const int32_t pos = qPos[q];
        const int32_t e = qExp[q];
        const bool validE = static_cast<uint32_t>(e) < static_cast<uint32_t>(experts);
        RegTensor<float> acc, inc, sumF;
        Duplicate(acc, 0.0f, fullF);
        for (uint32_t c = 0; c < numChunks; ++c) {
            const uint32_t base = c * kMoeSimdLanes;
            MaskReg cMask = full;
            if (base + kMoeSimdLanes > routes) {
                Compares<int32_t, CMPMODE::LT>(cMask, laneIdx, static_cast<int32_t>(routes - base), full);
            }
            RegTensor<int32_t> kv;
            LoadAlign(kv, keys + base);
            MaskReg mGe0, mValid;
            Compares<int32_t, CMPMODE::GE>(mGe0, kv, 0, cMask);
            Compares<int32_t, CMPMODE::LT>(mValid, kv, experts, mGe0);
            MaskReg mHit = mValid;
            if (validE) {
                Compares<int32_t, CMPMODE::LT>(mHit, kv, e, mValid);
            }
            if (static_cast<int32_t>(base) < pos) {
                MaskReg baseMask = validE ? mValid : cMask;
                MaskReg preMask = baseMask;
                if (static_cast<int32_t>(base + kMoeSimdLanes) > pos) {
                    Compares<int32_t, CMPMODE::LT>(preMask, laneIdx, pos - static_cast<int32_t>(base), baseMask);
                }
                if (validE) {
                    MaskReg mEq;
                    Compares<int32_t, CMPMODE::EQ>(mEq, kv, e, preMask);
                    Or(mHit, mHit, mEq, mValid);
                } else {
                    MaskReg mLt0, mGeE, mInvPre;
                    Compares<int32_t, CMPMODE::LT>(mLt0, kv, 0, preMask);
                    Compares<int32_t, CMPMODE::GE>(mGeE, kv, experts, preMask);
                    Or(mInvPre, mLt0, mGeE, preMask);
                    Or(mHit, mHit, mInvPre, cMask);
                }
            }
            Select(inc, oneF, zeroF, mHit);
            Add(acc, acc, inc, fullF);
        }
        ReduceSum(sumF, acc, fullF);
        StoreAlign(outBlocks + q * kMoeSimdLanes, sumF, fullF);
    }

    // 2) Compute expert_counts for [countBegin, countBegin + numCountQ).
    for (uint32_t cIdx = 0; cIdx < numCountQ; ++cIdx) {
        const int32_t e = static_cast<int32_t>(countBegin + cIdx);
        const bool isLastExpert = (e == experts - 1);
        RegTensor<float> acc, inc, sumF;
        Duplicate(acc, 0.0f, fullF);
        for (uint32_t c = 0; c < numChunks; ++c) {
            const uint32_t base = c * kMoeSimdLanes;
            MaskReg cMask = full;
            if (base + kMoeSimdLanes > routes) {
                Compares<int32_t, CMPMODE::LT>(cMask, laneIdx, static_cast<int32_t>(routes - base), full);
            }
            RegTensor<int32_t> kv;
            LoadAlign(kv, keys + base);
            MaskReg mEq;
            Compares<int32_t, CMPMODE::EQ>(mEq, kv, e, cMask);
            if (isLastExpert) {
                MaskReg mLt0, mGeE, mInv;
                Compares<int32_t, CMPMODE::LT>(mLt0, kv, 0, cMask);
                Compares<int32_t, CMPMODE::GE>(mGeE, kv, experts, cMask);
                Or(mInv, mLt0, mGeE, cMask);
                Or(mEq, mEq, mInv, cMask);
            }
            Select(inc, oneF, zeroF, mEq);
            Add(acc, acc, inc, fullF);
        }
        ReduceSum(sumF, acc, fullF);
        StoreAlign(outBlocks + (numRankQ + cIdx) * kMoeSimdLanes, sumF, fullF);
    }
}

class KernelMoeInitRouting {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
        GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
        const __gm__ MoeInitRoutingTilingData* tiling, uint16_t tId, uint16_t tCnt)
    {
        rows = tiling->rows;
        width = tiling->width;
        topk = tiling->topk;
        experts = tiling->experts;
        routes = tiling->routes;
        scaleBytes = tiling->scaleBytes;
        groupTile = tiling->groupTile == 0 ? kMoeInitRoutingGroupTile : tiling->groupTile;
        blockIdx = tId;
        blockDim = tCnt == 0 ? 1 : tCnt;

        xGm.SetGlobalBuffer((__gm__ uint8_t*)x, rows * width);
        scaleGm.SetGlobalBuffer((__gm__ uint8_t*)scale, rows * scaleBytes);
        expertIdsGm.SetGlobalBuffer((__gm__ int32_t*)expertIds, routes);
        expandedXGm.SetGlobalBuffer((__gm__ uint8_t*)expandedX, routes * width);
        expandedScaleGm.SetGlobalBuffer((__gm__ uint8_t*)expandedScale, routes * scaleBytes);
        inverseGm.SetGlobalBuffer((__gm__ int32_t*)inverse, routes);
        countsGm.SetGlobalBuffer((__gm__ int64_t*)counts, experts);

        // Allocate 256B-aligned buffers first (TPipe starts at UB offset 0).
        pipe.InitBuffer(keysBuf, Align256(routes * sizeof(int32_t)));
        pipe.InitBuffer(simdScratchBuf, Align256(768 + kMoeSimdMaxQueries * 256));
        pipe.InitBuffer(rankBuf, AlignUp(routes * sizeof(int32_t)));
        pipe.InitBuffer(activationBuf, 2 * AlignUp(width));
        pipe.InitBuffer(scaleBuf, 2 * AlignUp(scaleBytes));
        pipe.InitBuffer(countBuf, AlignUp(experts * sizeof(int64_t)));
    }

    __aicore__ inline void Process();

private:
    __aicore__ inline static uint32_t AlignUp(uint32_t value)
    {
        return (value + kMoeInitRoutingDmaAlign - 1u) & ~(kMoeInitRoutingDmaAlign - 1u);
    }

    __aicore__ inline static uint32_t Align256(uint32_t value) { return (value + 255u) & ~255u; }

    __aicore__ inline static void AwaitScalarStores()
    {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    }

    __aicore__ inline static void ZeroUb(LocalTensor<uint8_t> act, LocalTensor<uint8_t> scl,
                                         uint32_t w, uint32_t sb)
    {
        PipeBarrier<PIPE_ALL>();
        auto* actPtr = reinterpret_cast<__ubuf__ uint8_t*>(act.GetPhyAddr());
        auto* sclPtr = reinterpret_cast<__ubuf__ uint8_t*>(scl.GetPhyAddr());
        for (uint32_t b = 0; b < w; ++b) actPtr[b] = 0;
        for (uint32_t b = 0; b < sb; ++b) sclPtr[b] = 0;
        AwaitScalarStores();
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> keysBuf, activationBuf, scaleBuf, countBuf, rankBuf, simdScratchBuf;
    GlobalTensor<uint8_t> xGm, scaleGm, expandedXGm, expandedScaleGm;
    GlobalTensor<int32_t> expertIdsGm, inverseGm;
    GlobalTensor<int64_t> countsGm;
    uint32_t rows, width, topk, experts, routes, scaleBytes, groupTile, blockIdx, blockDim;
};

__aicore__ inline void KernelMoeInitRouting::Process()
{
    if (routes == 0) {
        pipe.Destroy();
        return;
    }

    auto localKeys = keysBuf.Get<int32_t>();
    auto localRank = rankBuf.Get<int32_t>();
    auto activation = activationBuf.Get<uint8_t>();
    auto scale = scaleBuf.Get<uint8_t>();
    auto counts = countBuf.Get<int64_t>();

    DataCopy(localKeys, expertIdsGm, routes);

    const uint32_t routeBegin = routes * blockIdx / blockDim;
    const uint32_t routeEnd = routes * (blockIdx + 1) / blockDim;
    const uint32_t firstTok = routeBegin < routeEnd ? routeBegin / topk : 0;
    const uint32_t tokSpan = routeBegin < routeEnd ? ((routeEnd - 1) / topk - firstTok + 1) : 0;
    const uint32_t countBegin = (experts / groupTile * blockIdx / blockDim) * groupTile;
    const uint32_t countEnd = (experts / groupTile * (blockIdx + 1) / blockDim) * groupTile;
    const uint32_t numCountQ = countEnd - countBegin;

    auto scratch = simdScratchBuf.Get<uint8_t>();
    uint64_t scratchAddr = scratch.GetPhyAddr();
    __ubuf__ int32_t* ubIdx64 = reinterpret_cast<__ubuf__ int32_t*>(scratchAddr);
    __ubuf__ int32_t* ubQPos = reinterpret_cast<__ubuf__ int32_t*>(scratchAddr + 256);
    __ubuf__ int32_t* ubQExp = reinterpret_cast<__ubuf__ int32_t*>(scratchAddr + 512);
    __ubuf__ float* ubOutBlocks = reinterpret_cast<__ubuf__ float*>(scratchAddr + 768);

    for (uint32_t i = 0; i < kMoeSimdLanes; ++i) {
        ubIdx64[i] = static_cast<int32_t>(i);
    }

    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const uint32_t initialPrefetch = tokSpan < 2 ? tokSpan : 2;
    for (uint32_t p = 0; p < initialPrefetch; ++p) {
        const auto ready = (p & 1) ? EVENT_ID1 : EVENT_ID0;
        const uint32_t token = firstTok + p;
        DataCopy(activation[(p & 1) * width], xGm[token * width], width);
        DataCopy(scale[(p & 1) * scaleBytes], scaleGm[token * scaleBytes], scaleBytes);
        SetFlag<HardEvent::MTE2_MTE3>(ready);
    }

    __ubuf__ int32_t* ubKeys = reinterpret_cast<__ubuf__ int32_t*>(localKeys.GetPhyAddr());
    __ubuf__ int32_t* ubRank = reinterpret_cast<__ubuf__ int32_t*>(localRank.GetPhyAddr());
    __ubuf__ int64_t* ubCounts = reinterpret_cast<__ubuf__ int64_t*>(counts.GetPhyAddr());

    const uint32_t qCnt = routeEnd - routeBegin;
    // 主线 64-AIV 满足 qCnt + numCountQ <= 64（单遍执行零额外开销）；低核数小单测自动按 64-query 分批兼容。
    if (qCnt + numCountQ <= kMoeSimdMaxQueries) {
        for (uint32_t i = 0; i < qCnt; ++i) {
            const uint32_t pos = routeBegin + i;
            ubQPos[i] = static_cast<int32_t>(pos);
            ubQExp[i] = ubKeys[pos];
        }
        if (qCnt > 0 || numCountQ > 0) {
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SimdComputeRanksAndCounts(
                ubKeys, ubIdx64, ubQPos, ubQExp, qCnt, countBegin, numCountQ,
                routes, static_cast<int32_t>(experts), ubOutBlocks);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < qCnt; ++i) {
                ubRank[i] = static_cast<int32_t>(ubOutBlocks[i * kMoeSimdLanes]);
            }
            for (uint32_t i = 0; i < numCountQ; ++i) {
                ubCounts[i] = static_cast<int64_t>(ubOutBlocks[(qCnt + i) * kMoeSimdLanes]);
            }
        }
    } else {
        for (uint32_t off = 0; off < qCnt; off += kMoeSimdMaxQueries) {
            const uint32_t batch = (qCnt - off) < kMoeSimdMaxQueries ? (qCnt - off) : kMoeSimdMaxQueries;
            for (uint32_t i = 0; i < batch; ++i) {
                const uint32_t pos = routeBegin + off + i;
                ubQPos[i] = static_cast<int32_t>(pos);
                ubQExp[i] = ubKeys[pos];
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SimdComputeRanksAndCounts(
                ubKeys, ubIdx64, ubQPos, ubQExp, batch, 0, 0,
                routes, static_cast<int32_t>(experts), ubOutBlocks);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < batch; ++i) {
                ubRank[off + i] = static_cast<int32_t>(ubOutBlocks[i * kMoeSimdLanes]);
            }
        }
        for (uint32_t off = 0; off < numCountQ; off += kMoeSimdMaxQueries) {
            const uint32_t batch = (numCountQ - off) < kMoeSimdMaxQueries ? (numCountQ - off) : kMoeSimdMaxQueries;
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SimdComputeRanksAndCounts(
                ubKeys, ubIdx64, ubQPos, ubQExp, 0, countBegin + off, batch,
                routes, static_cast<int32_t>(experts), ubOutBlocks);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < batch; ++i) {
                ubCounts[off + i] = static_cast<int64_t>(ubOutBlocks[i * kMoeSimdLanes]);
            }
        }
    }

    if (countEnd > countBegin || qCnt > 0) {
        AwaitScalarStores();
        if (countEnd > countBegin) {
            DataCopy(countsGm[countBegin], counts, countEnd - countBegin);
        }
        if (qCnt > 0) {
            DataCopyPad(inverseGm[routeBegin], localRank,
                        DataCopyExtParams{1, qCnt * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0});
        }
    }

    for (uint32_t i = 0; i < tokSpan; ++i) {
        const uint32_t token = firstTok + i;
        const auto slot = i & 1;
        const auto event = slot ? EVENT_ID1 : EVENT_ID0;
        auto data = activation[slot * width];
        auto mx = scale[slot * scaleBytes];
        WaitFlag<HardEvent::MTE2_MTE3>(event);

        const uint32_t tokRouteBegin = token * topk;
        const uint32_t tokRouteEnd = tokRouteBegin + topk;
        const uint32_t posBegin = tokRouteBegin > routeBegin ? tokRouteBegin : routeBegin;
        const uint32_t posEnd = tokRouteEnd < routeEnd ? tokRouteEnd : routeEnd;
        bool hasInvalid = false;
        for (uint32_t pos = posBegin; pos < posEnd; ++pos) {
            const uint32_t e = static_cast<uint32_t>(ubKeys[pos]);
            const int32_t dstRow = ubRank[pos - routeBegin];
            if (e < experts && dstRow >= 0 && static_cast<uint32_t>(dstRow) < routes) {
                const uint32_t dst = static_cast<uint32_t>(dstRow);
                DataCopy(expandedXGm[dst * width], data, width);
                DataCopy(expandedScaleGm[dst * scaleBytes], mx, scaleBytes);
            } else if (e >= experts && dstRow >= 0 && static_cast<uint32_t>(dstRow) < routes) {
                hasInvalid = true;
            }
        }
        if (hasInvalid) {
            ZeroUb(data, mx, width, scaleBytes);
            for (uint32_t pos = posBegin; pos < posEnd; ++pos) {
                const uint32_t e = static_cast<uint32_t>(ubKeys[pos]);
                const int32_t dstRow = ubRank[pos - routeBegin];
                if (e >= experts && dstRow >= 0 && static_cast<uint32_t>(dstRow) < routes) {
                    const uint32_t dst = static_cast<uint32_t>(dstRow);
                    DataCopy(expandedXGm[dst * width], data, width);
                    DataCopy(expandedScaleGm[dst * scaleBytes], mx, scaleBytes);
                }
            }
        }

        if (i + 2 < tokSpan) {
            SetFlag<HardEvent::MTE3_MTE2>(event);
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            const uint32_t nextTok = firstTok + i + 2;
            DataCopy(activation[slot * width], xGm[nextTok * width], width);
            DataCopy(scale[slot * scaleBytes], scaleGm[nextTok * scaleBytes], scaleBytes);
            SetFlag<HardEvent::MTE2_MTE3>(event);
        }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
}

__aicore__ inline void RunMoeInitRouting(
    GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
    GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
    const __gm__ MoeInitRoutingTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    KernelMoeInitRouting op;
    op.Init(x, scale, expertIds, expandedX, expandedScale, inverse, counts, tiling, tId, tCnt);
    op.Process();
}

#endif  // MOE_INIT_ROUTING_H
