#include "pk_kernel.h"
#include "../../../common/mx_quant.h"

namespace {
using namespace AscendC;
using namespace MxQuant;

struct AttentionLseMergeArgs {
    uint32_t rows;
    uint32_t heads;
    uint32_t dim;
    uint32_t parts;
    uint32_t preloadWeights;
};

// Full-SIMD normalized LSE weights across parts (2..16):
// weightsOut[p] = (sm[p] > 0) ? exp(mx[p] - gMax) * sm[p] / sum_w : 0, strictly NaN-free with no <cmath> dependency.
__simd_vf__ inline void ComputeNormWeights(__ubuf__ float *mxDiffUb, __ubuf__ float *smValidUb,
                                           __ubuf__ float *wFlatUb, __ubuf__ float *tmpUb, uint32_t parts)
{
    uint32_t c = parts;
    auto m = Reg::UpdateMask<float>(c);
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();

    F d, s, w, sw, inv, one, zero;
    Reg::Duplicate(one, 1.0f);
    Reg::Duplicate(zero, 0.0f);
    Reg::LoadAlign(d, mxDiffUb);
    Reg::LoadAlign(s, smValidUb);
    Reg::Exp(w, d, m);
    Reg::Mul(w, w, s, m);
    Reg::ReduceSum(sw, w, m);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmpUb, sw, first);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sw, tmpUb);
    Reg::Div(inv, one, sw, m);
    Reg::Mul(w, w, inv, m);
    Reg::StoreAlign(wFlatUb, w, m);
}

// 固定分片全有效场景专用：预加载 Parts 个广播权重至寄存器，严格保持首乘 + (Parts-1) 次有序 FMA 的 0-ULP 舍入顺序。
template <uint32_t Parts>
__simd_vf__ inline void MergeFixed(__ubuf__ BF *partsUb, __ubuf__ float *weights, __ubuf__ BF *outUb)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    F w[Parts];
#pragma unroll
    for (uint32_t p = 0; p < Parts; ++p) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w[p], weights + p);
    }
    for (uint16_t v = 0; v < 8; ++v) {
        const uint32_t off = v * 64;
        F acc, x;
        LoadBF(x, partsUb + off, all);
        Reg::Mul(acc, x, w[0], all);
#pragma unroll
        for (uint32_t p = 1; p < Parts; ++p) {
            LoadBF(x, partsUb + p * 512 + off, all);
            Reg::Mula(acc, x, w[p], all);
        }
        B rounded;
        Reg::Cast<BF, float, ToBF>(rounded, acc, all);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(outUb + off, rounded, all);
    }
}

// Full-SIMD FP32 online LSE merge of valid splits for one (row, head) (skips empty sm <= 0 splits, broadcasts directly from wFlatUb).
__simd_vf__ inline void WeightedMerge512(__ubuf__ BF *partsUb, __ubuf__ float *wFlatUb,
                                         __ubuf__ BF *outUb, uint32_t parts, uint32_t validMask)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t v = 0; v < 8; ++v) {
        const uint32_t off = v * 64;
        F acc;
        Reg::Duplicate(acc, 0.0f);
        bool started = false;
        for (uint32_t p = 0; p < parts; ++p) {
            if (((validMask >> p) & 1u) == 0u) {
                continue;
            }
            F wp, xp;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(wp, wFlatUb + p);
            LoadBF(xp, partsUb + p * 512 + off, all);
            if (!started) {
                Reg::Mul(acc, xp, wp, all);
                started = true;
            } else {
                Reg::Mula(acc, xp, wp, all);
            }
        }
        B rounded;
        Reg::Cast<BF, float, ToBF>(rounded, acc, all);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(outUb + off, rounded, all);
    }
}
}

// Generic Split-KV attention LSE merge kernel (1..8 rows x 1..16 heads x 512 dim x 2..16 parts, directly consuming NTG [1, P*T, H] layout):
// Strictly filters empty sm <= 0 splits to stay NaN-free for any short sequence with kv_len < parts.
extern "C" __attribute__((noinline)) __aicore__ void attention_lse_merge_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (!args || lanes == 0 || lane >= lanes) {
        return;
    }
    const auto *t = reinterpret_cast<__gm__ const AttentionLseMergeArgs *>(args);
    const uint32_t rows = t->rows;
    const uint32_t heads = t->heads;
    const uint32_t dim = t->dim;
    const uint32_t parts = t->parts;
    const bool preload = t->preloadWeights != 0U;
    if (rows == 0 || rows > 8 || heads == 0 || heads > 16 || dim != 512 || parts < 2 || parts > 16) {
        return;
    }

    const uint32_t total = rows * heads;
    if (lane >= total) {
        return;
    }

    GlobalTensor<BF> partOutGm, outGm;
    GlobalTensor<float> maxGm, sumGm;
    partOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[0]));
    maxGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[1]));
    sumGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[2]));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[3]));

    // All UB buffers are 32B-aligned (total < 36 KiB).
    LocalTensor<BF> partUb(TPosition::VECCALC, 0, 16 * 512);
    LocalTensor<BF> outUb(TPosition::VECCALC, 16384, 512);
    LocalTensor<float> maxUb(TPosition::VECCALC, 17408, 2048);
    LocalTensor<float> sumUb(TPosition::VECCALC, 25600, 2048);
    // Weight computation loads full registers while the mask restricts active splits.
    LocalTensor<float> mxDiffUb(TPosition::VECCALC, 33792, 64);
    LocalTensor<float> smValidUb(TPosition::VECCALC, 34048, 64);
    LocalTensor<float> wFlatUb(TPosition::VECCALC, 34304, 16);
    LocalTensor<float> tmpUb(TPosition::VECCALC, 34368, 16);

    const uint32_t statElems = parts * rows * heads;
    const DataCopyPadExtParams<float> padF{false, 0, 0, 0};
    DataCopyPad(maxUb, maxGm, DataCopyExtParams{1, static_cast<uint32_t>(statElems * sizeof(float)), 0, 0, 0}, padF);
    DataCopyPad(sumUb, sumGm, DataCopyExtParams{1, static_cast<uint32_t>(statElems * sizeof(float)), 0, 0, 0}, padF);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);

    auto *partPtr = reinterpret_cast<__ubuf__ BF *>(partUb.GetPhyAddr());
    auto *outPtr = reinterpret_cast<__ubuf__ BF *>(outUb.GetPhyAddr());
    auto *mxDiffPtr = reinterpret_cast<__ubuf__ float *>(mxDiffUb.GetPhyAddr());
    auto *smValidPtr = reinterpret_cast<__ubuf__ float *>(smValidUb.GetPhyAddr());
    auto *wFlatPtr = reinterpret_cast<__ubuf__ float *>(wFlatUb.GetPhyAddr());
    auto *tmpPtr = reinterpret_cast<__ubuf__ float *>(tmpUb.GetPhyAddr());

    for (uint32_t task = lane; task < total; task += lanes) {
        if (task != lane) {
            // Cross-iteration UB reuse loop: wait for prior MTE3 read of outUb (and V read of partUb) before next MTE2/V,
            // and wait for prior PIPE_V read of mxDiffUb/smValidUb/wFlatUb before PIPE_S overwrites the next LSE scalar inputs.
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }
        // 各分片 (row, head) 间距恒定为 total * 512 BF16，单次跨步 DMA 载入全部分片并与统计等待重叠。
        DataCopy(partUb, partOutGm[task * dim], DataCopyParams{
            static_cast<uint16_t>(parts), static_cast<uint16_t>(512U / 16U),
            static_cast<uint16_t>((total - 1U) * 512U / 16U), 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (task == lane) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        }
        uint32_t validMask = 0u;
        float mxArr[16], smArr[16];
        float gMax = -1e30f;
        for (uint32_t p = 0; p < parts; ++p) {
            const uint32_t sIdx = p * total + task;
            mxArr[p] = maxUb.GetValue(sIdx);
            smArr[p] = sumUb.GetValue(sIdx);
            if (smArr[p] > 0.0f) {
                if (validMask == 0u || mxArr[p] > gMax) {
                    gMax = mxArr[p];
                }
                validMask |= (1u << p);
            }
        }
        if (validMask != 0u) {
            for (uint32_t p = 0; p < parts; ++p) {
                mxDiffUb.SetValue(p, smArr[p] > 0.0f ? mxArr[p] - gMax : -88.0f);
                smValidUb.SetValue(p, smArr[p] > 0.0f ? smArr[p] : 0.0f);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
            ComputeNormWeights(mxDiffPtr, smValidPtr, wFlatPtr, tmpPtr, parts);
            PipeBarrier<PIPE_V>();
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (preload && parts == 5U && validMask == 31U) {
            MergeFixed<5U>(partPtr, wFlatPtr, outPtr);
        } else if (preload && parts == 8U && validMask == 255U) {
            MergeFixed<8U>(partPtr, wFlatPtr, outPtr);
        } else {
            WeightedMerge512(partPtr, wFlatPtr, outPtr, parts, validMask);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[task * dim], outUb, dim);
    }

    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void attention_lse_merge()
{
    attention_lse_merge_impl_v2(nullptr, nullptr, 0, 0);
}
