#include "pk_kernel.h"
#include "../../../common/mx_quant.h"
#include "../op_host/dsa_kpool_write_fused.h"

namespace {
using namespace AscendC;
using namespace MxQuant;

constexpr Reg::DivSpecificMode Precise = {Reg::MaskMergeMode::ZEROING, true};

// 4x128 FP32 softmax pooling, preserving the graph's BF16 rounding point before converting back to FP32 for FWHT.
__simd_vf__ inline void SoftmaxPool4x128(__ubuf__ BF *kUb, __ubuf__ BF *sUb,
                                         __ubuf__ float *apeUb, __ubuf__ float *outUb)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t col = half * 64u;
        F k[4], s[4], a[4], w[4], p[4];
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            LoadBF(k[r], kUb + r * 128u + col, all);
            LoadBF(s[r], sUb + r * 128u + col, all);
            Reg::LoadAlign(a[r], apeUb + r * 128u + col);
            Reg::Add(s[r], s[r], a[r], all);
        }

        F m01, m23, mx;
        Reg::Max(m01, s[0], s[1], all);
        Reg::Max(m23, s[2], s[3], all);
        Reg::Max(mx, m01, m23, all);

#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            Reg::Sub(w[r], s[r], mx, all);
            Reg::Exp(w[r], w[r], all);
        }

        // Normalize each weight before row-wise accumulation to preserve SoftmaxV2 and ReduceSum rounding boundaries.
        F den, pooled;
        Reg::Add(den, w[0], w[1], all);
        Reg::Add(den, den, w[2], all);
        Reg::Add(den, den, w[3], all);
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            Reg::Div<float, &Precise>(p[r], w[r], den, all);
            Reg::Mul(p[r], k[r], p[r], all);
        }
        Reg::Add(pooled, p[0], p[1], all);
        Reg::Add(pooled, pooled, p[2], all);
        Reg::Add(pooled, pooled, p[3], all);
        B rounded;
        Reg::Cast<BF, float, ToBF>(rounded, pooled, all);
        Reg::Cast<float, BF, Even>(pooled, rounded, all);
        Reg::StoreAlign(outUb + col, pooled, all);
    }
}

// Unrolled scalar execution of the first 3 stages of 128-point Sylvester FWHT (strides 1, 2, 4; 16 blocks x 8 floats).
__aicore__ inline void FwhtStage124(LocalTensor<float> &buf)
{
    for (uint32_t g = 0; g < 16u; ++g) {
        const uint32_t b = g * 8u;
        float v0 = buf.GetValue(b + 0u);
        float v1 = buf.GetValue(b + 1u);
        float v2 = buf.GetValue(b + 2u);
        float v3 = buf.GetValue(b + 3u);
        float v4 = buf.GetValue(b + 4u);
        float v5 = buf.GetValue(b + 5u);
        float v6 = buf.GetValue(b + 6u);
        float v7 = buf.GetValue(b + 7u);
        // Stride 1
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        float a4 = v4 + v5, a5 = v4 - v5;
        float a6 = v6 + v7, a7 = v6 - v7;
        // Stride 2
        float b0 = a0 + a2, b2 = a0 - a2;
        float b1 = a1 + a3, b3 = a1 - a3;
        float b4 = a4 + a6, b6 = a4 - a6;
        float b5 = a5 + a7, b7 = a5 - a7;
        // Stride 4
        buf.SetValue(b + 0u, b0 + b4);
        buf.SetValue(b + 4u, b0 - b4);
        buf.SetValue(b + 1u, b1 + b5);
        buf.SetValue(b + 5u, b1 - b5);
        buf.SetValue(b + 2u, b2 + b6);
        buf.SetValue(b + 6u, b2 - b6);
        buf.SetValue(b + 3u, b3 + b7);
        buf.SetValue(b + 7u, b3 - b7);
    }
}

__simd_callee__ inline void RotateHalf(F &acc, F &values, F &peak, Reg::MaskReg &all)
{
    F magnitude;
    B rounded;
    // 128^-0.5 = 0x3DB504F3; preserve the post-normalization BF16 rounding point.
    Reg::Muls(acc, acc, 0x1.6a09e6p-4f, all);
    Reg::Cast<BF, float, ToBF>(rounded, acc, all);
    Reg::Cast<float, BF, Even>(values, rounded, all);
    Reg::Abs(magnitude, values, all);
    Reg::ReduceMax(peak, magnitude, all);
}

template<uint32_t Step>
__simd_callee__ inline void FwhtButterfly(__ubuf__ float *u)
{
    uint32_t count = Step;
    auto mask = Reg::UpdateMask<float>(count);
    for (uint32_t g = 0; g < 64u / Step; ++g) {
        const uint32_t base = g * (Step * 2u);
        F a, b, s, d;
        Reg::LoadAlign(a, u + base);
        Reg::LoadAlign(b, u + base + Step);
        Reg::Add(s, a, b, mask);
        Reg::Sub(d, a, b, mask);
        Reg::StoreAlign(u + base, s, mask);
        Reg::StoreAlign(u + base + Step, d, mask);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Pure SIMD execution of the last 4 stages of 128-point Sylvester FWHT (strides 8, 16, 32, 64) with scaling and peak tracking.
__simd_vf__ inline void FwhtStage8to64AndMeasure(__ubuf__ float *u, __ubuf__ float *values,
                                                 __ubuf__ float *maximum)
{
    FwhtButterfly<8u>(u);
    FwhtButterfly<16u>(u);
    FwhtButterfly<32u>(u);

    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    F lo, hi, accL, accR, valL, valR, pL, pR, peak;
    Reg::LoadAlign(lo, u);
    Reg::LoadAlign(hi, u + 64u);
    Reg::Add(accL, lo, hi, all);
    Reg::Sub(accR, lo, hi, all);
    RotateHalf(accL, valL, pL, all);
    RotateHalf(accR, valR, pR, all);
    Reg::Max(peak, pL, pR, all);
    Reg::StoreAlign(values, valL, all);
    Reg::StoreAlign(values + 64u, valR, all);
    Reg::StoreAlign(maximum, peak, all);
}

__aicore__ inline float RowScale(float peak)
{
    const volatile float divisor = 0x1.cp8f;
    return (peak < 0x1.a36e2ep-14f ? 0x1.a36e2ep-14f : peak) / divisor;
}

__simd_callee__ inline void EncodeHalf(__ubuf__ uint8_t *dst, F &values, F &scale, Reg::MaskReg &all)
{
    F low, quotient;
    Reg::RegTensor<fp8_e4m3fn_t> packed;
    Reg::Duplicate(low, -0x1.cp8f);
    Reg::Div<float, &Precise>(quotient, values, scale, all);
    Reg::Max(values, quotient, low, all);
    Reg::Neg(values, values, all);
    Reg::Max(values, values, low, all);
    Reg::Neg(values, values, all);
    Reg::Cast<fp8_e4m3fn_t, float, ToBF>(packed, values, all);
    Reg::StoreAlign<uint8_t, Reg::StoreDist::DIST_PACK4_B32>(
        dst, reinterpret_cast<Reg::RegTensor<uint8_t> &>(packed), all);
}

__simd_vf__ inline void Quantize128(__ubuf__ float *values, __ubuf__ uint8_t *out, float scale)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    F left, right, factor;
    Reg::LoadAlign(left, values);
    Reg::LoadAlign(right, values + 64u);
    Reg::Duplicate(factor, scale);
    EncodeHalf(out, left, factor, all);
    EncodeHalf(out + 64u, right, factor, all);
}

// Out-of-range source slots invalidate the whole pool and must not mask an earlier valid write to the same target slot.
__aicore__ inline bool ValidPool(LocalTensor<int64_t> rows, uint32_t p, uint32_t pools, uint32_t slots)
{
    for (uint32_t r = 0; r < 4u; ++r) {
        const int64_t slot = rows.GetValue(r * pools + p);
        if (slot < 0 || slot >= static_cast<int64_t>(slots)) {
            return false;
        }
    }
    return true;
}
}

// Read the last active input when hitting a slot written in this round; read historical tail ring otherwise (no cross-core barrier).
extern "C" __attribute__((noinline)) __aicore__ void dsa_kpool_write_fused_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (!args || lanes == 0 || lane >= lanes) {
        return;
    }
    const auto *t = reinterpret_cast<__gm__ const mk::operators::DsaKpoolWriteFusedTiling *>(args);
    const uint32_t indexSlots = t->indexSlots;
    const uint32_t tailSlots = t->tailSlots;
    const uint32_t totalTokens = t->totalTokens;
    const uint32_t totalPools = t->totalPools;
    if (indexSlots == 0 || tailSlots == 0 || totalTokens == 0 || totalTokens > 128u ||
        totalPools == 0 || totalPools > 64u) {
        return;
    }

    GlobalTensor<uint8_t> indexKOut, indexScaleOut;
    GlobalTensor<BF> tailKIn, tailSIn, keyIn, scoreIn, tailKOut, tailSOut;
    GlobalTensor<float> apeIn;
    GlobalTensor<uint8_t> tailRowsIn, activeIn, poolRowsIn, cacheRowsIn, completedIn;

    tailKIn.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[2]));
    tailSIn.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[3]));
    keyIn.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[4]));
    scoreIn.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[5]));
    apeIn.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[6]));
    tailRowsIn.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[7]));
    activeIn.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[8]));
    poolRowsIn.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[9]));
    cacheRowsIn.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[10]));
    completedIn.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[11]));
    indexKOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[12]));
    indexScaleOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[13]));
    tailKOut.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[14]));
    tailSOut.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[15]));

    // All UB allocations are 64B-aligned, 10112 bytes total.
    LocalTensor<uint8_t> tailRowsRaw(TPosition::VECCALC, 0, 1024);
    LocalTensor<uint8_t> poolRowsRaw(TPosition::VECCALC, 1024, 2048);
    LocalTensor<uint8_t> cacheRowsRaw(TPosition::VECCALC, 3072, 512);
    LocalTensor<uint8_t> activeUb(TPosition::VECCALC, 3584, 128);
    LocalTensor<uint8_t> completedUb(TPosition::VECCALC, 3712, 64);
    LocalTensor<float> apeUb(TPosition::VECCALC, 3840, 512);
    LocalTensor<BF> kUb(TPosition::VECCALC, 5888, 512);
    LocalTensor<BF> sUb(TPosition::VECCALC, 6912, 512);
    // At butterfly stride 8, the last full-register load reads [120, 184) with only the low 8 lanes active.
    LocalTensor<float> fwhtUb(TPosition::VECCALC, 7936, 192);
    LocalTensor<float> valuesUb(TPosition::VECCALC, 8704, 128);
    LocalTensor<uint8_t> fp8OutUb(TPosition::VECCALC, 9216, 128);
    LocalTensor<uint8_t> scaleRaw(TPosition::VECCALC, 9344, 256);
    LocalTensor<BF> tailKUb(TPosition::VECCALC, 9600, 128);
    LocalTensor<BF> tailSUb(TPosition::VECCALC, 9856, 128);

    const DataCopyPadExtParams<uint8_t> pad8{false, 0, 0, 0};
    DataCopyPad(tailRowsRaw, tailRowsIn, DataCopyExtParams{1, totalTokens * 8u, 0, 0, 0}, pad8);
    DataCopyPad(activeUb, activeIn, DataCopyExtParams{1, totalTokens, 0, 0, 0}, pad8);
    if (lane < totalPools) {
        DataCopyPad(poolRowsRaw, poolRowsIn, DataCopyExtParams{1, totalPools * 4u * 8u, 0, 0, 0}, pad8);
        DataCopyPad(cacheRowsRaw, cacheRowsIn, DataCopyExtParams{1, totalPools * 8u, 0, 0, 0}, pad8);
        DataCopyPad(completedUb, completedIn, DataCopyExtParams{1, totalPools, 0, 0, 0}, pad8);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);

    auto tailRows = tailRowsRaw.ReinterpretCast<int64_t>();
    auto poolRows = poolRowsRaw.ReinterpretCast<int64_t>();
    auto cacheRows = cacheRowsRaw.ReinterpretCast<int64_t>();
    auto scaleF32 = scaleRaw.ReinterpretCast<float>();

    auto *kPtr = reinterpret_cast<__ubuf__ BF *>(kUb.GetPhyAddr());
    auto *sPtr = reinterpret_cast<__ubuf__ BF *>(sUb.GetPhyAddr());
    auto *apePtr = reinterpret_cast<__ubuf__ float *>(apeUb.GetPhyAddr());
    auto *fwhtPtr = reinterpret_cast<__ubuf__ float *>(fwhtUb.GetPhyAddr());
    auto *valuesPtr = reinterpret_cast<__ubuf__ float *>(valuesUb.GetPhyAddr());
    auto *fp8Ptr = reinterpret_cast<__ubuf__ uint8_t *>(fp8OutUb.GetPhyAddr());
    auto *scalePtr = reinterpret_cast<__ubuf__ float *>(scaleRaw.GetPhyAddr());

    bool poolWritten = false;
    for (uint32_t p = lane; p < totalPools; p += lanes) {
        if (!completedUb.GetValue(p)) {
            continue;
        }
        const int64_t dstSlot = cacheRows.GetValue(p);
        if (dstSlot < 0 || dstSlot >= static_cast<int64_t>(indexSlots) ||
            !ValidPool(poolRows, p, totalPools, tailSlots)) {
            continue;
        }
        bool overridden = false;
        for (uint32_t q = p + 1u; q < totalPools; ++q) {
            if (completedUb.GetValue(q) && cacheRows.GetValue(q) == dstSlot &&
                ValidPool(poolRows, q, totalPools, tailSlots)) {
                overridden = true;
                break;
            }
        }
        if (overridden) {
            continue;
        }
        if (poolWritten) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        } else {
            DataCopy(apeUb, apeIn, 512);
        }
        for (uint32_t r = 0; r < 4u; ++r) {
            const int64_t slot = poolRows.GetValue(r * totalPools + p);
            int32_t hit = -1;
            for (int32_t j = static_cast<int32_t>(totalTokens) - 1; j >= 0; --j) {
                if (activeUb.GetValue(static_cast<uint32_t>(j)) &&
                    tailRows.GetValue(static_cast<uint32_t>(j)) == slot) {
                    hit = j;
                    break;
                }
            }
            if (hit >= 0) {
                const uint32_t tokOff = static_cast<uint32_t>(hit) * 128u;
                DataCopy(kUb[r * 128u], keyIn[tokOff], 128);
                DataCopy(sUb[r * 128u], scoreIn[tokOff], 128);
            } else {
                const uint64_t slotOff = static_cast<uint64_t>(slot) * 128u;
                DataCopy(kUb[r * 128u], tailKIn[slotOff], 128);
                DataCopy(sUb[r * 128u], tailSIn[slotOff], 128);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        SoftmaxPool4x128(kPtr, sPtr, apePtr, fwhtPtr);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        FwhtStage124(fwhtUb);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        FwhtStage8to64AndMeasure(fwhtPtr, valuesPtr, scalePtr);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        const float factor = RowScale(scaleF32.GetValue(0));
        scaleF32.SetValue(0, factor);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        Quantize128(valuesPtr, fp8Ptr, factor);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        DataCopy(indexKOut[static_cast<uint64_t>(dstSlot) * 128u], fp8OutUb, 128);
        DataCopyPad(indexScaleOut[static_cast<uint64_t>(dstSlot) * 4u], scaleRaw,
                    DataCopyExtParams{1, 4, 0, 0, 0});
        poolWritten = true;
    }

    // Tail ring uses the same last-valid-writer rule as pooling.
    bool tailWritten = false;
    for (uint32_t j = lane; j < totalTokens; j += lanes) {
        if (!activeUb.GetValue(j)) {
            continue;
        }
        const int64_t dstSlot = tailRows.GetValue(j);
        if (dstSlot < 0 || dstSlot >= static_cast<int64_t>(tailSlots)) {
            continue;
        }
        bool overridden = false;
        for (uint32_t k = j + 1u; k < totalTokens; ++k) {
            if (activeUb.GetValue(k) && tailRows.GetValue(k) == dstSlot) {
                overridden = true;
                break;
            }
        }
        if (overridden) {
            continue;
        }
        if (tailWritten) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        }
        const uint32_t tokOff = j * 128u;
        DataCopy(tailKUb, keyIn[tokOff], 128);
        DataCopy(tailSUb, scoreIn[tokOff], 128);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        const uint64_t dstOff = static_cast<uint64_t>(dstSlot) * 128u;
        DataCopy(tailKOut[dstOff], tailKUb, 128);
        DataCopy(tailSOut[dstOff], tailSUb, 128);
        tailWritten = true;
    }

    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void dsa_kpool_write_fused()
{
    dsa_kpool_write_fused_impl_v2(nullptr, nullptr, 0, 0);
}
