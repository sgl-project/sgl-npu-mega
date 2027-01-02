#pragma once

#include "pk_kernel.h"
#include "kernel_operator.h"
#include <type_traits>

// KDA 卷积 + 状态递推 + 门控 RMSNorm 公共设备原语与显式 UB 排布（供直连 VEC 核与 MIX FG 核共享）。
// dav-c310 has 64 FP32 lanes. Even/odd pairs keep the CANN V-first reduction
// order (even product, odd FMA, then one reduction over 64 lanes).
namespace mk::operators::kda_common {

using namespace AscendC;
using namespace AscendC::MicroAPI;
using BF = bfloat16_t;
using F = RegTensor<float>;

constexpr uint32_t D = 128;
constexpr uint32_t W = 8;
constexpr uint32_t HEADS = 8;
constexpr uint32_t PLANE = HEADS * D;
constexpr uint32_t CHANNELS = 3 * PLANE;          // 3072
constexpr uint32_t MATRIX = D * D;                // 16384
constexpr uint32_t ROW = D * sizeof(BF);          // 256 B

// 显式 UB 字节偏移（全部 256B 对齐，零 TPipe 分配）。
constexpr uint32_t RAW = 2 * MATRIX * sizeof(float);       // 131072: two FP32 state banks
constexpr uint32_t WEIGHTS = RAW + 3 * (W + 3) * ROW;      // 139520: raw history + input
constexpr uint32_t QKV = WEIGHTS + 3 * 4 * ROW;            // 142592: four taps
constexpr uint32_t GATE = QKV + 3 * W * ROW;               // 148736: decay gate (f_b)
constexpr uint32_t G = GATE + W * ROW;                     // 150784: output gate (g_b)
constexpr uint32_t OUT = G + W * ROW;                      // 152832: recurrence / norm output
constexpr uint32_t NORM = OUT + W * ROW;                   // 154880: RMS weight
constexpr uint32_t BIAS = NORM + ROW;                      // 155136: dt_bias
constexpr uint32_t BETA = BIAS + D * sizeof(float);        // 155648: beta
constexpr uint32_t UB_BYTES = BETA + W * HEADS * sizeof(float);
constexpr uint32_t NEXT_BANK = (UB_BYTES + 255U) & ~255U;  // 155904: 256B-aligned 3rd 64 KiB prefetch bank
constexpr uint32_t UB_TOTAL_BYTES = NEXT_BANK + MATRIX * sizeof(float);
static_assert(UB_BYTES == 155904 && UB_TOTAL_BYTES == 221440 && UB_TOTAL_BYTES <= 224 * 1024, "KDA UB budget");

constexpr CastTrait EVEN = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait ODD = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait PACK_ODD = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait PACK_EVEN = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING, RoundMode::CAST_RINT};

template <typename T>
__aicore__ inline GlobalTensor<T> Global(__gm__ const uint64_t *args, uint32_t index)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(args[index]));
    return tensor;
}

template <typename T>
__aicore__ inline LocalTensor<T> Local(uint32_t offset, uint32_t count)
{
    return LocalTensor<T>(TPosition::VECCALC, offset, count);
}

template <typename T>
__aicore__ inline __ubuf__ T *Ptr(LocalTensor<T> x)
{
    return reinterpret_cast<__ubuf__ T *>(x.GetPhyAddr());
}

__aicore__ inline DataCopyParams Rows(uint16_t count, uint32_t stride, bool store)
{
    const uint16_t gap = static_cast<uint16_t>((stride - D) * sizeof(BF) / 32U);
    return DataCopyParams{count, static_cast<uint16_t>(ROW / 32U),
                          static_cast<uint16_t>(store ? 0 : gap),
                          static_cast<uint16_t>(store ? gap : 0)};
}

__simd_callee__ inline void LoadBF(F &a, F &b, __ubuf__ BF *src, MaskReg &full)
{
    RegTensor<BF> data;
    LoadAlign(data, src);
    Cast<float, BF, EVEN>(a, data, full);
    Cast<float, BF, ODD>(b, data, full);
}

__simd_callee__ inline void SaveBF(__ubuf__ BF *dst, F &a, F &b, MaskReg &mask, MaskReg &full)
{
    RegTensor<BF> data;
    Cast<BF, float, PACK_ODD>(data, b, mask);
    Cast<BF, float, PACK_EVEN>(data, a, mask);
    StoreAlign(dst, data, full);
}

__simd_callee__ inline void Logistic(F &y, F &x, MaskReg &mask)
{
    F one;
    Muls(y, x, -1.0f, mask);
    Exp(y, y, mask);
    Adds(y, y, 1.0f, mask);
    Duplicate(one, 1.0f, mask);
    Div(y, one, y, mask);
}

__simd_vf__ inline void Convolve(__ubuf__ BF *raw, __ubuf__ BF *weights, __ubuf__ BF *out, uint16_t width)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg full = CreateMask<half, MaskPattern::ALL>();
    for (uint16_t plane = 0; plane < 3; ++plane) {
        for (uint16_t t = 0; t < width; ++t) {
            F a, b, x, y, u, v;
            Duplicate(a, 0.0f, mask);
            Duplicate(b, 0.0f, mask);
#pragma unroll 4
            for (uint16_t tap = 0; tap < 4; ++tap) {
                LoadBF(x, y, raw + (plane * (W + 3) + t + tap) * D, full);
                LoadBF(u, v, weights + (plane * 4 + tap) * D, full);
                MulAddDst(a, x, u, mask);
                MulAddDst(b, y, v, mask);
            }
            Logistic(x, a, mask);
            Logistic(y, b, mask);
            Mul(a, a, x, mask);
            Mul(b, b, y, mask);
            SaveBF(out + (plane * W + t) * D, a, b, mask, full);
        }
    }
}

__simd_callee__ inline void Dot(F &out, F &a, F &b, F &x, F &y, MaskReg &mask)
{
    F sum;
    Mul(sum, a, x, mask);
    MulAddDst(sum, b, y, mask);
    ReduceSum(out, sum, mask);
}

template <bool RMS>
__simd_callee__ inline void Normalize(F &a, F &b, MaskReg &mask)
{
    F norm, one;
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    Dot(norm, a, b, a, b, mask);
    if constexpr (RMS) {
        Muls(norm, norm, 1.0f / D, first);
    }
    Adds(norm, norm, RMS ? 1.0e-5f : 1.0e-12f, first);
    Sqrt(norm, norm, first);
    Duplicate(one, 1.0f, mask);
    Div(norm, one, norm, first);
    Duplicate(norm, norm, mask);
    Mul(a, a, norm, mask);
    Mul(b, b, norm, mask);
}

__simd_callee__ inline void Decay(F &gate, F &bias, F &expA, MaskReg &mask)
{
    Add(gate, gate, bias, mask);
    Mul(gate, gate, expA, mask);
    Logistic(gate, gate, mask);
    Muls(gate, gate, -5.0f, mask);
    Exp(gate, gate, mask);
}

template <typename Beta>
__simd_callee__ inline void PrepareStepInputs(
    __ubuf__ BF *qkv, __ubuf__ BF *gate, __ubuf__ Beta *betaIn, __ubuf__ float *bias, float aLog,
    F &q0, F &q1, F &k0, F &k1, F &d0, F &d1, F &beta, MaskReg &mask, MaskReg &full)
{
    F b0, b1, expA;
    LoadBF(q0, q1, qkv, full);
    LoadBF(k0, k1, qkv + W * D, full);
    Normalize<false>(q0, q1, mask);
    Normalize<false>(k0, k1, mask);
    Muls(q0, q0, 0.08838834764831845f, mask);
    Muls(q1, q1, 0.08838834764831845f, mask);
    LoadBF(d0, d1, gate, full);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(b0, b1, bias);
    Duplicate(expA, aLog, mask);
    Exp(expA, expA, mask);
    Decay(d0, b0, expA, mask);
    Decay(d1, b1, expA, mask);
    RegTensor<BF> packed;
    LoadAlign<BF, LoadDist::DIST_BRC_B16>(packed, betaIn);
    Cast<float, BF, EVEN>(beta, packed, full);
    Logistic(beta, beta, mask);
}

template <typename Beta, uint16_t VRows = D>
__simd_vf__ inline void Step(__ubuf__ float *dst, __ubuf__ float *src, __ubuf__ BF *qkv,
                             __ubuf__ BF *gate, __ubuf__ Beta *betaIn, __ubuf__ float *bias,
                             float aLog, __ubuf__ BF *out, uint16_t vStart = 0)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg full = CreateMask<half, MaskPattern::ALL>();
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    F q0, q1, k0, k1, d0, d1, beta;
    PrepareStepInputs<Beta>(qkv, gate, betaIn, bias, aLog, q0, q1, k0, k1, d0, d1, beta, mask, full);

    UnalignRegForStore store;
    __ubuf__ BF *cursor = out;
#pragma unroll 1
    for (uint16_t r = 0; r < VRows; ++r) {
        F s0, s1, prediction, value, result;
        RegTensor<BF> packed;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, src + r * D);
        Mul(s0, s0, d0, mask);
        Mul(s1, s1, d1, mask);
        Dot(prediction, s0, s1, k0, k1, mask);
        LoadAlign<BF, LoadDist::DIST_BRC_B16>(packed, qkv + 2 * W * D + vStart + r);
        Cast<float, BF, EVEN>(value, packed, full);
        Duplicate(prediction, prediction, mask);
        Sub(value, value, prediction, mask);
        Mul(value, value, beta, mask);
        MulAddDst(s0, value, k0, mask);
        MulAddDst(s1, value, k1, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + r * D, s0, s1, mask);
        Dot(result, s0, s1, q0, q1, mask);
        Cast<BF, float, PACK_EVEN>(packed, result, first);
        StoreUnAlign(cursor, packed, store, 1);
    }
    StoreUnAlignPost(cursor, store, 0);
}

__simd_vf__ inline void GatedNorm(__ubuf__ BF *out, __ubuf__ BF *g, __ubuf__ BF *norm, uint16_t width)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg full = CreateMask<half, MaskPattern::ALL>();
    F w0, w1;
    LoadBF(w0, w1, norm, full);
    for (uint16_t t = 0; t < width; ++t) {
        F a, b, x, y;
        LoadBF(a, b, out + t * D, full);
        LoadBF(x, y, g + t * D, full);
        Normalize<true>(a, b, mask);
        Logistic(x, x, mask);
        Logistic(y, y, mask);
        Mul(a, a, w0, mask);
        Mul(b, b, w1, mask);
        Mul(a, a, x, mask);
        Mul(b, b, y, mask);
        SaveBF(out + t * D, a, b, mask, full);
    }
}

__aicore__ inline bool DecodeTaskInitial(
    uint32_t t, uint32_t width, uint32_t convSlots, uint32_t stateSlots, uint32_t temporalSlots,
    const GlobalTensor<int64_t> &slots, const GlobalTensor<uint8_t> &invalid,
    const GlobalTensor<int32_t> &bounds, const GlobalTensor<int32_t> &indices,
    const GlobalTensor<int64_t> &sourceSlots,
    uint64_t &initOff, uint32_t &outB, uint32_t &outH,
    uint32_t &outToken, int64_t &outSlot, uint64_t *outOffsets)
{
    outB = t / HEADS;
    outH = t % HEADS;
    outToken = outB * width;
    outSlot = slots.GetValue(outB);
    bool ok = !invalid.GetValue(outB) && outSlot >= 0 && outSlot < static_cast<int64_t>(convSlots) &&
              bounds.GetValue(outB) == int32_t(outToken) && bounds.GetValue(outB + 1) == int32_t(outToken + width);
    for (uint32_t s = 0; ok && s < width; ++s) {
        const int32_t rawIndex = indices.GetValue(outToken + s);
        ok = rawIndex >= 0 && static_cast<uint32_t>(rawIndex) < stateSlots;
        if (ok && outOffsets != nullptr) {
            outOffsets[s] = (uint64_t(static_cast<uint32_t>(rawIndex)) * HEADS + outH) * MATRIX;
        }
    }
    initOff = 0;
    if (ok) {
        const int64_t source = sourceSlots.GetValue(outB);
        ok = source >= 0 && source < static_cast<int64_t>(temporalSlots);
        if (ok) {
            initOff = (uint64_t(source) * HEADS + outH) * MATRIX;
        }
    }
    return ok;
}

__aicore__ inline uint32_t HistoryStart(int32_t count, uint32_t width)
{
    return count <= 1 ? 0U : (static_cast<uint32_t>(count) > width ? width - 1U : static_cast<uint32_t>(count - 1));
}

__aicore__ inline void LoadSplitConvAndTaps(
    LocalTensor<BF> &raw, LocalTensor<BF> &weights,
    const GlobalTensor<BF> &conv, const GlobalTensor<BF> &x, const GlobalTensor<BF> &taps,
    uint64_t history, uint32_t start, uint32_t base, uint16_t width, uint32_t xStride, bool loadWeights)
{
    const DataCopyExtParams xCopy{width, ROW, static_cast<uint32_t>((xStride - D) * sizeof(BF)), 0, 0};
    const DataCopyPadExtParams<BF> xPad{false, 0, 0, 0};
    for (uint32_t p = 0; p < 3U; ++p) {
        const uint32_t ch = p * PLANE + base;
        const uint32_t pos = p * (W + 3U) * D;
        DataCopy(raw[pos], conv[history + start * CHANNELS + p * PLANE], Rows(3, CHANNELS, false));
        DataCopyPad(raw[pos + 3 * D], x[ch], xCopy, xPad);
        if (loadWeights) {
            DataCopy(weights[p * 4U * D], taps[ch], Rows(4, CHANNELS, false));
        }
    }
}

__aicore__ inline void CommitConvHistory(
    GlobalTensor<BF> &convRef, const LocalTensor<BF> &raw, uint64_t history, uint32_t width)
{
    for (uint32_t p = 0; p < 3U; ++p) {
        DataCopy(convRef[history + p * PLANE], raw[(p * (W + 3U) + 1U) * D],
                 Rows(static_cast<uint16_t>(width + 2U), CHANNELS, true));
    }
}

__aicore__ inline void LoadWaveConvAndTaps(
    LocalTensor<BF> &raw, LocalTensor<BF> &weights,
    const GlobalTensor<BF> &conv, const GlobalTensor<BF> &x, const GlobalTensor<BF> &taps,
    uint64_t history, uint32_t start, uint32_t token, uint32_t h, uint32_t width, uint32_t qkvStride)
{
    const DataCopyExtParams fusedQkvCopy{
        static_cast<uint16_t>(width), ROW, static_cast<uint32_t>((qkvStride - D) * sizeof(BF)), 0, 0};
    const DataCopyPadExtParams<BF> fusedQkvPad{false, 0, 0, 0};
    for (uint32_t p = 0; p < 3U; ++p) {
        const uint32_t ch = p * PLANE + h * D;
        const uint32_t pos = p * (W + 3U) * D;
        DataCopy(raw[pos], conv[history + start * CHANNELS + p * PLANE], Rows(3, CHANNELS, false));
        if (qkvStride == CHANNELS) {
            DataCopy(raw[pos + 3 * D], x[token * CHANNELS + ch], Rows(static_cast<uint16_t>(width), CHANNELS, false));
        } else {
            DataCopyPad(raw[pos + 3 * D], x[token * qkvStride + ch], fusedQkvCopy, fusedQkvPad);
        }
        DataCopy(weights[p * 4U * D], taps[ch], Rows(4, CHANNELS, false));
    }
}

__aicore__ inline void PrefetchNextState(
    uint32_t nextTask, uint32_t width, uint32_t convSlots, uint32_t stateSlots, uint32_t temporalSlots,
    const GlobalTensor<int64_t> &slots, const GlobalTensor<uint8_t> &invalid,
    const GlobalTensor<int32_t> &bounds, const GlobalTensor<int32_t> &indices,
    const GlobalTensor<int64_t> &sourceSlots, const GlobalTensor<float> &initial,
    LocalTensor<float> &nextBank, bool usePrefetched, bool &hasPrefetched)
{
    uint32_t nb = 0, nh = 0, ntok = 0;
    int64_t nslot = -1;
    uint64_t nInitOff = 0;
    if (DecodeTaskInitial(
            nextTask, width, convSlots, stateSlots, temporalSlots,
            slots, invalid, bounds, indices, sourceSlots,
            nInitOff, nb, nh, ntok, nslot, nullptr)) {
        if (usePrefetched) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        }
        DataCopy(nextBank, initial[nInitOff], MATRIX);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        hasPrefetched = true;
    }
}

__aicore__ inline void DrainKdaPending(
    bool hasPrefetched, bool workPending, bool bankPending0, bool bankPending1, bool outPending)
{
    if (hasPrefetched) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    }
    if (workPending) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }
    if (bankPending0) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    if (bankPending1) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
    if (outPending) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void WriteSplitNormed(
    GlobalTensor<BF> &normed, const LocalTensor<BF> &out,
    uint32_t base, uint32_t v, uint16_t width, bool finish)
{
    constexpr uint32_t V = D / 4U;
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (finish) {
        DataCopy(normed[base], out, Rows(width, PLANE, true));
    } else {
        DataCopy(normed[base + v], out,
                 DataCopyParams{width, static_cast<uint16_t>(V / 16U), 0, static_cast<uint16_t>((PLANE - V) / 16U)});
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace mk::operators::kda_common
