#include "pk_kernel.h"
#include "../../../common/mhc_reduce.h"

namespace MhcSinkhorn {
using namespace AscendC;
using namespace MxQuant;
using mk::operators::mhc_reduce::ReducePartials;
using mk::operators::mhc_reduce::ReducePreOnlyRuntime;

struct SinkhornArgs {
    float normEps;
    float hcEps;
    float rmsEps;
    uint32_t rows;
    uint32_t projBlocks;
    uint32_t partWidth;
};

struct PostSinkhornArgs {
    float normEps;
    float hcEps;
    uint32_t rows;
    uint32_t projBlocks;
};

// Side-path reduction: compute logits[4..23] and sig[4..7] for h_post and 20-iter Sinkhorn.
__simd_vf__ inline void ReducePostAndRes(__ubuf__ float *part, __ubuf__ float *alphaVec, __ubuf__ float *bias,
                                         __ubuf__ float *logitsOut, __ubuf__ float *sigOut,
                                         uint32_t projBlocks, float normEps)
{
    ReducePartials(part, projBlocks);
    uint32_t c24 = 24u, c8 = 8u;
    auto m24 = Reg::UpdateMask<float>(c24);
    auto m8 = Reg::UpdateMask<float>(c8);
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    F var, inv, proj, aVec, bVec, logits, sig, one;
    Reg::Duplicate(one, 1.0f);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(var, part + 24);
    InverseRms<16384>(inv, var, normEps, all);
    Reg::LoadAlign(proj, part);
    Reg::LoadAlign(aVec, alphaVec);
    Reg::LoadAlign(bVec, bias);
    Reg::Mul(proj, proj, inv, m24);
    Reg::Mul(logits, proj, aVec, m24);
    Reg::Add(logits, logits, bVec, m24);
    Reg::StoreAlign(logitsOut, logits, m24);

    Reg::Muls(sig, logits, -1.0f, m8);
    Reg::Exp(sig, sig, m8);
    Reg::Adds(sig, sig, 1.0f, m8);
    Reg::Div(sig, one, sig, m8);
    Reg::StoreAlign(sigOut, sig, m8);
}

// Fully vectorized 20-iter 4x4 Sinkhorn (eliminates 160 scalar FP divisions):
// First iter matches native MhcPreSinkhorn (softmax(-1) + hcEps then col norm), followed by 19 alternating row/col iters.
__simd_vf__ inline void Sinkhorn20Vec(__ubuf__ float *rows4, __ubuf__ float *tmp, float hcEps)
{
    uint32_t c4 = 4u;
    auto m4 = Reg::UpdateMask<float>(c4);
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();

    F r[4], mx[4];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        Reg::LoadAlign(r[i], rows4 + i * 8u);
        Reg::ReduceMax(mx[i], r[i], m4);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmp + i * 8u, mx[i], first);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(mx[i], tmp + i * 8u);
        Reg::Sub(r[i], r[i], mx[i], m4);
        Reg::Exp(r[i], r[i], m4);
    }

    F one;
    Reg::Duplicate(one, 1.0f);
    for (uint32_t iter = 0; iter < 20; ++iter) {
        F s[4];
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            Reg::ReduceSum(s[i], r[i], m4);
            Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmp + i * 8u, s[i], first);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s[i], tmp + i * 8u);
            if (iter > 0) {
                Reg::Adds(s[i], s[i], hcEps, m4);
            }
            Reg::Div(r[i], r[i], s[i], m4);
            if (iter == 0) {
                Reg::Adds(r[i], r[i], hcEps, m4);
            }
        }

        F c01, c23, colSum, colInv;
        Reg::Add(c01, r[0], r[1], m4);
        Reg::Add(c23, r[2], r[3], m4);
        Reg::Add(colSum, c01, c23, m4);
        Reg::Adds(colSum, colSum, hcEps, m4);
        Reg::Div(colInv, one, colSum, m4);
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            Reg::Mul(r[i], r[i], colInv, m4);
        }
    }

#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        Reg::StoreAlign(rows4 + i * 8u, r[i], m4);
    }
}

// Weighted sum of 4 streams by UB h_pre[0..3] into 4096-wide BF16 (direct UB broadcast avoids V->S scalar drain).
__simd_vf__ inline void MixStreamsFromUb(__ubuf__ BF *x, __ubuf__ float *prePtr, __ubuf__ BF *dst)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    F p0, p1, p2, p3;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(p0, prePtr + 0);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(p1, prePtr + 1);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(p2, prePtr + 2);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(p3, prePtr + 3);
    for (uint16_t i = 0; i < 64; ++i) {
        F s0, s1, s2, s3, acc;
        B rounded;
        LoadBF(s0, x + i * 64, all);
        LoadBF(s1, x + 4096 + i * 64, all);
        LoadBF(s2, x + 8192 + i * 64, all);
        LoadBF(s3, x + 12288 + i * 64, all);
        Reg::Mul(acc, s0, p0, all);
        Reg::Mula(acc, s1, p1, all);
        Reg::Mula(acc, s2, p2, all);
        Reg::Mula(acc, s3, p3, all);
        Reg::Cast<BF, float, ToBF>(rounded, acc, all);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(dst + i * 64, rounded, all);
    }
}

// Hot-path main kernel: h_pre + MixStreams + optional RMSNorm(4096), without blocking on Sinkhorn20.
__aicore__ inline void RunPre(__gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (!args || lanes == 0 || lane >= lanes) {
        return;
    }
    const auto *tiling = reinterpret_cast<__gm__ const SinkhornArgs *>(args);
    const float normEps = tiling->normEps;
    const float hcEps = tiling->hcEps;
    const float rmsEps = tiling->rmsEps;
    const uint32_t rows = tiling->rows;
    const uint32_t projBlocks = tiling->projBlocks;
    const uint32_t partWidth = tiling->partWidth;
    if (rows == 0 || rows > 128 || (projBlocks != 16 && projBlocks != 32 && projBlocks != 64) ||
        (partWidth != 8u && partWidth != 32u) || lane >= rows) {
        return;
    }
    const uint32_t begin = rows * lane / lanes;
    const uint32_t end = rows * (lane + 1) / lanes;
    if (begin >= end) {
        return;
    }

    GlobalTensor<BF> xGm, gammaGm, outGm;
    GlobalTensor<float> partialsGm, alphaGm, biasGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[0]));
    partialsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[1]));
    alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[2]));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[3]));
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[4]));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[5]));

    LocalTensor<float> alphaUb(TPosition::VECCALC, 0, 8);
    LocalTensor<float> preUb(TPosition::VECCALC, 64, 8);
    LocalTensor<BF> gammaUb(TPosition::VECCALC, 128, 4096);
    LocalTensor<float> partUb(TPosition::VECCALC, 8320, 64 * 32);
    LocalTensor<BF> xUb(TPosition::VECCALC, 16512, 4 * 4096);
    LocalTensor<BF> hinUb(TPosition::VECCALC, 49280, 4096);
    LocalTensor<BF> normUb(TPosition::VECCALC, 57472, 4096);
    LocalTensor<float> workF(TPosition::VECCALC, 65664, 64);
    LocalTensor<float> biasUb(TPosition::VECCALC, 65920, 64);

    const DataCopyPadExtParams<float> padF{false, 0, 0, 0};
    const bool needGamma = (rmsEps > 0.0f);
    DataCopyPad(alphaUb, alphaGm, DataCopyExtParams{1, 12, 0, 0, 0}, padF);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    DataCopyPad(biasUb, biasGm, DataCopyExtParams{1, 16, 0, 0, 0}, padF);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if (needGamma) {
        DataCopy(gammaUb, gammaGm, 4096);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    const float a0 = alphaUb.GetValue(0);

    auto *biasPtr = reinterpret_cast<__ubuf__ float *>(biasUb.GetPhyAddr());
    auto *prePtr = reinterpret_cast<__ubuf__ float *>(preUb.GetPhyAddr());
    auto *gammaPtr = reinterpret_cast<__ubuf__ BF *>(gammaUb.GetPhyAddr());
    auto *partPtr = reinterpret_cast<__ubuf__ float *>(partUb.GetPhyAddr());
    auto *xPtr = reinterpret_cast<__ubuf__ BF *>(xUb.GetPhyAddr());
    auto *hinPtr = reinterpret_cast<__ubuf__ BF *>(hinUb.GetPhyAddr());
    auto *normPtr = reinterpret_cast<__ubuf__ BF *>(normUb.GetPhyAddr());
    auto *workPtr = reinterpret_cast<__ubuf__ float *>(workF.GetPhyAddr());

    for (uint32_t row = begin; row < end; ++row) {
        if (row != begin) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        DataCopy(partUb, partialsGm[row * projBlocks * partWidth], projBlocks * partWidth);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        DataCopy(xUb, xGm[row * 16384u], 16384u);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (row == begin) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

        ReducePreOnlyRuntime(partPtr, biasPtr, prePtr, projBlocks, partWidth, a0, normEps, hcEps);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        MixStreamsFromUb(xPtr, prePtr, hinPtr);

        if (needGamma) {
            if (row == begin) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
            PipeBarrier<PIPE_V>();
            Normalize<4096>(hinPtr, gammaPtr, workPtr, normPtr, 0, 64, rmsEps);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[row * 4096u], needGamma ? normUb : hinUb, 4096u);
    }

    PipeBarrier<PIPE_ALL>();
}

// Standalone side-path kernel: reads neither x nor gamma (UB < 10 KiB), hidden in parallel with layer Attention / MoE.
__aicore__ inline void RunPost(__gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (!args || lanes == 0 || lane >= lanes) {
        return;
    }
    const auto *tiling = reinterpret_cast<__gm__ const PostSinkhornArgs *>(args);
    const float normEps = tiling->normEps;
    const float hcEps = tiling->hcEps;
    const uint32_t rows = tiling->rows;
    const uint32_t projBlocks = tiling->projBlocks;
    if (rows == 0 || rows > 128 || (projBlocks != 16 && projBlocks != 32 && projBlocks != 64) || lane >= rows) {
        return;
    }
    const uint32_t begin = rows * lane / lanes;
    const uint32_t end = rows * (lane + 1) / lanes;
    if (begin >= end) {
        return;
    }

    GlobalTensor<float> partialsGm, alphaGm, biasGm, postGm, resGm;
    partialsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[0]));
    alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[1]));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[2]));
    postGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[3]));
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[4]));

    LocalTensor<float> alphaUb(TPosition::VECCALC, 0, 8);
    LocalTensor<float> alphaVecUb(TPosition::VECCALC, 32, 64);
    LocalTensor<float> biasUb(TPosition::VECCALC, 288, 64);
    LocalTensor<float> logitsUb(TPosition::VECCALC, 544, 32);
    LocalTensor<float> sigUb(TPosition::VECCALC, 672, 8);
    LocalTensor<float> postUb(TPosition::VECCALC, 704, 8);
    LocalTensor<float> rows4Ub(TPosition::VECCALC, 736, 24 + 64);
    LocalTensor<float> workF(TPosition::VECCALC, 1088, 64);
    LocalTensor<float> partUb(TPosition::VECCALC, 1344, 64 * 32);

    const DataCopyPadExtParams<float> padF{false, 0, 0, 0};
    DataCopyPad(alphaUb, alphaGm, DataCopyExtParams{1, 12, 0, 0, 0}, padF);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    DataCopyPad(biasUb, biasGm, DataCopyExtParams{1, 96, 0, 0, 0}, padF);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    const float a0 = alphaUb.GetValue(0);
    const float a1 = alphaUb.GetValue(1);
    const float a2 = alphaUb.GetValue(2);
    for (uint32_t i = 0; i < 4; ++i) alphaVecUb.SetValue(i, a0);
    for (uint32_t i = 4; i < 8; ++i) alphaVecUb.SetValue(i, a1);
    for (uint32_t i = 8; i < 24; ++i) alphaVecUb.SetValue(i, a2);
    SetFlag<HardEvent::S_V>(EVENT_ID1);

    auto *alphaVecPtr = reinterpret_cast<__ubuf__ float *>(alphaVecUb.GetPhyAddr());
    auto *biasPtr = reinterpret_cast<__ubuf__ float *>(biasUb.GetPhyAddr());
    auto *logitsPtr = reinterpret_cast<__ubuf__ float *>(logitsUb.GetPhyAddr());
    auto *sigPtr = reinterpret_cast<__ubuf__ float *>(sigUb.GetPhyAddr());
    auto *rows4Ptr = reinterpret_cast<__ubuf__ float *>(rows4Ub.GetPhyAddr());
    auto *workPtr = reinterpret_cast<__ubuf__ float *>(workF.GetPhyAddr());
    auto *partPtr = reinterpret_cast<__ubuf__ float *>(partUb.GetPhyAddr());

    for (uint32_t row = begin; row < end; ++row) {
        if (row != begin) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        DataCopy(partUb, partialsGm[row * projBlocks * 32], projBlocks * 32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (row == begin) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        ReducePostAndRes(partPtr, alphaVecPtr, biasPtr, logitsPtr, sigPtr, projBlocks, normEps);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        for (uint32_t i = 0; i < 4; ++i) {
            postUb.SetValue(i, 2.0f * sigUb.GetValue(4 + i));
        }
        for (uint32_t r = 0; r < 4; ++r) {
            for (uint32_t c = 0; c < 4; ++c) {
                rows4Ub.SetValue(r * 8 + c, logitsUb.GetValue(8 + r * 4 + c));
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        Sinkhorn20Vec(rows4Ptr, workPtr, hcEps);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(postGm[row * 4u], postUb, DataCopyExtParams{1, 16, 0, 0, 0});
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(resGm[row * 16u], rows4Ub, DataCopyExtParams{4, 16, 0, 0, 0});
    }

    PipeBarrier<PIPE_ALL>();
}
}

#if MK_MHC_MODE == 0
extern "C" __attribute__((noinline)) __aicore__ void mhc_sinkhorn_rms_norm_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    MhcSinkhorn::RunPre(ios, args, lane, lanes);
}

extern "C" __global__ __aicore__ void mhc_sinkhorn_rms_norm()
{
    mhc_sinkhorn_rms_norm_impl_v2(nullptr, nullptr, 0, 0);
}
#elif MK_MHC_MODE == 2
extern "C" __attribute__((noinline)) __aicore__ void mhc_post_sinkhorn_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    MhcSinkhorn::RunPost(ios, args, lane, lanes);
}

extern "C" __global__ __aicore__ void mhc_post_sinkhorn()
{
    mhc_post_sinkhorn_impl_v2(nullptr, nullptr, 0, 0);
}
#else
#error "MK_MHC_MODE must be 0 or 2"
#endif
