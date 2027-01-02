#include "pk_kernel.h"
#include "../../../common/mx_quant.h"

namespace {
using namespace AscendC;
using namespace MxQuant;

struct MhcPreProjArgs {
    uint32_t rows;
    uint32_t blocks;
    uint32_t phiStart;
    uint32_t phiRows;
};

template<uint32_t R, uint16_t Vecs>
__simd_callee__ inline void DotRows(__ubuf__ float *xFp, __ubuf__ float *phiRow, __ubuf__ float *out,
                                    uint32_t rowBase, uint32_t outStride, uint32_t dstJ,
                                    Reg::MaskReg &all, Reg::MaskReg &first)
{
    constexpr uint32_t K = Vecs * 64;
    F a[R];
#pragma unroll 4
    for (uint16_t v = 0; v < Vecs; ++v) {
        const uint32_t off = v * 64;
        F pv, xv[R];
        Reg::LoadAlign(pv, phiRow + off);
#pragma unroll
        for (uint32_t k = 0; k < R; ++k) {
            Reg::LoadAlign(xv[k], xFp + (rowBase + k) * K + off);
        }
#pragma unroll
        for (uint32_t k = 0; k < R; ++k) {
            if (v == 0) {
                Reg::Mul(a[k], xv[k], pv, all);
            } else {
                Reg::Mula(a[k], xv[k], pv, all);
            }
        }
    }
#pragma unroll
    for (uint32_t k = 0; k < R; ++k) {
        F s;
        Reg::ReduceSum(s, a[k], all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(out + (rowBase + k) * outStride + dstJ, s, first);
    }
}

template<uint16_t Vecs>
__simd_callee__ inline void Dot1Row(__ubuf__ float *rx, __ubuf__ float *phiRow, __ubuf__ float *dst,
                                    Reg::MaskReg &all, Reg::MaskReg &first)
{
    F acc0, acc1;
    for (uint16_t v = 0; v < Vecs; v += 2) {
        F x0, x1, p0, p1;
        Reg::LoadAlign(x0, rx + v * 64);
        Reg::LoadAlign(p0, phiRow + v * 64);
        Reg::LoadAlign(x1, rx + (v + 1) * 64);
        Reg::LoadAlign(p1, phiRow + (v + 1) * 64);
        if (v == 0) {
            Reg::Mul(acc0, x0, p0, all);
            Reg::Mul(acc1, x1, p1, all);
        } else {
            Reg::Mula(acc0, x0, p0, all);
            Reg::Mula(acc1, x1, p1, all);
        }
    }
    F res;
    Reg::Add(acc0, acc0, acc1, all);
    Reg::ReduceSum(res, acc0, all);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dst, res, first);
}

__simd_callee__ inline void ResidentPost(__ubuf__ float *x, __ubuf__ float *phi,
                                       __ubuf__ float *out, Reg::MaskReg &all, Reg::MaskReg &first)
{
    // Reuse each group of three K256 inputs for all 20 projection rows.
    constexpr uint16_t R = 3;
    for (uint16_t base = 0; base < 6; base += R) {
        F rx[R][4];
#pragma unroll
        for (uint16_t row = 0; row < R; ++row) {
#pragma unroll
            for (uint16_t i = 0; i < 4; ++i) {
                Reg::LoadAlign(rx[row][i], x + (base + row) * 256U + i * 64U);
            }
        }
        for (uint16_t j = 0; j < 20; ++j) {
            F acc[R], p;
#pragma unroll
            for (uint16_t i = 0; i < 4; ++i) {
                Reg::LoadAlign(p, phi + j * 256U + i * 64U);
#pragma unroll
                for (uint16_t row = 0; row < R; ++row) {
                    if (i == 0) {
                        Reg::Mul(acc[row], rx[row][i], p, all);
                    } else {
                        Reg::Mula(acc[row], rx[row][i], p, all);
                    }
                }
            }
#pragma unroll
            for (uint16_t row = 0; row < R; ++row) {
                F sum;
                Reg::ReduceSum(sum, acc[row], all);
                Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                    out + (base + row) * 32U + j + 4U, sum, first);
            }
        }
    }
}

// Batch-convert xBf -> xFp and accumulate squared sums first, then loop over phi row j outer / v inner to share pv loads across rows;
// supports full 24 rows, hot-path Pre4 (phiStart=0, phiRows=4, stride=8, 6x less traffic), and side-path Post20 (phiStart=4, phiRows=20, stride=32).
template<uint16_t Vecs, bool PostSix = false>
__simd_vf__ inline void ProjectChunk(__ubuf__ BF *xBf, __ubuf__ float *xFp, __ubuf__ float *phi,
                                     __ubuf__ float *out, uint32_t curRows,
                                     uint32_t phiStart, uint32_t phiRows, uint32_t outStride, uint32_t sqIdx)
{
    constexpr uint32_t K = Vecs * 64;
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    uint32_t outMaskLen = outStride;
    auto outMask = Reg::UpdateMask<float>(outMaskLen);
    F zero;
    Reg::Duplicate(zero, 0.0f);

    for (uint32_t r = 0; r < curRows; ++r) {
        Reg::StoreAlign(out + r * outStride, zero, outMask);
        __ubuf__ BF *rowX = xBf + r * K;
        __ubuf__ float *rowFp = xFp + r * K;
        F sqAcc0, sqAcc1;
        for (uint16_t v = 0; v < Vecs; v += 2) {
            F xv0, xv1;
            LoadBF(xv0, rowX + v * 64, all);
            LoadBF(xv1, rowX + (v + 1) * 64, all);
            Reg::StoreAlign(rowFp + v * 64, xv0, all);
            Reg::StoreAlign(rowFp + (v + 1) * 64, xv1, all);
            if (v == 0) {
                Reg::Mul(sqAcc0, xv0, xv0, all);
                Reg::Mul(sqAcc1, xv1, xv1, all);
            } else {
                Reg::Mula(sqAcc0, xv0, xv0, all);
                Reg::Mula(sqAcc1, xv1, xv1, all);
            }
        }
        F sqSum;
        Reg::Add(sqAcc0, sqAcc0, sqAcc1, all);
        Reg::ReduceSum(sqSum, sqAcc0, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(out + r * outStride + sqIdx, sqSum, first);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    if constexpr (PostSix) {
        static_assert(Vecs == 4, "Post20 requires K256 slices");
        ResidentPost(xFp, phi, out, all, first);
        return;
    }

    for (uint32_t j = 0; j < phiRows; ++j) {
        __ubuf__ float *phiRow = phi + j * K;
        const uint32_t dstJ = phiStart + j;
        if (curRows == 6) {
            DotRows<6, Vecs>(xFp, phiRow, out, 0, outStride, dstJ, all, first);
            continue;
        }
        uint32_t r = 0;
        for (; r + 3 < curRows; r += 4) {
            DotRows<4, Vecs>(xFp, phiRow, out, r, outStride, dstJ, all, first);
        }
        for (; r < curRows; ++r) {
            Dot1Row<Vecs>(xFp + r * K, phiRow, out + r * outStride + dstJ, all, first);
        }
    }
}
}

extern "C" __attribute__((noinline)) __aicore__ void mhc_pre_proj_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (!args || lanes == 0 || lane >= lanes) {
        return;
    }
    const auto *tiling = reinterpret_cast<__gm__ const MhcPreProjArgs *>(args);
    const uint32_t rows = tiling->rows;
    const uint32_t blocks = tiling->blocks;
    const uint32_t phiStart = tiling->phiStart;
    const uint32_t phiRows = tiling->phiRows;
    const bool compactPre = (phiStart == 0u && phiRows == 4u);
    const bool post20Folded = (phiStart == 4u && phiRows == 20u && blocks == 32u);
    const bool validSlice = compactPre || (phiStart == 4u && phiRows == 20u) || (phiStart == 0u && phiRows == 24u);
    if (rows == 0 || rows > 128 || (blocks != 16 && blocks != 32 && blocks != 64) || lanes != blocks || !validSlice) {
        return;
    }
    // Post20 emits 2 partials per core across 32 physical cores over 64 logical K256 slices, preserving the exact 64-way FP32 reduction order (0-ULP).
    const uint32_t logicBlocks = post20Folded ? 64u : blocks;
    const uint32_t subCount = post20Folded ? 2u : 1u;
    const uint32_t K = 16384u / logicBlocks;
    const uint32_t outStride = compactPre ? 8u : 32u;
    const uint32_t sqIdx = compactPre ? 4u : 24u;

    GlobalTensor<BF> xGm;
    GlobalTensor<float> phiGm, partialsGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[0]));
    phiGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[1]));
    partialsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[2]));

    // Total UB footprint: 160 KiB (< 192 KiB).
    LocalTensor<float> phiUb(TPosition::VECCALC, 0, 24 * 1024);
    LocalTensor<BF> xBfUb(TPosition::VECCALC, 98304, 8 * 1024);
    LocalTensor<float> xFpUb(TPosition::VECCALC, 114688, 8 * 1024);
    LocalTensor<float> outUb(TPosition::VECCALC, 147456, 128 * 32);

    auto *phiPtr = reinterpret_cast<__ubuf__ float *>(phiUb.GetPhyAddr());
    auto *xBfPtr = reinterpret_cast<__ubuf__ BF *>(xBfUb.GetPhyAddr());
    auto *xFpPtr = reinterpret_cast<__ubuf__ float *>(xFpUb.GetPhyAddr());
    auto *outPtr = reinterpret_cast<__ubuf__ float *>(outUb.GetPhyAddr());

    const uint16_t blk32 = static_cast<uint16_t>(outStride / 8u);
    DataCopyParams outParams{static_cast<uint16_t>(rows), blk32, 0, static_cast<uint16_t>((logicBlocks - 1u) * blk32)};
    DataCopyParams phiParams{static_cast<uint16_t>(phiRows), static_cast<uint16_t>(K / 8),
                             static_cast<uint16_t>((16384u - K) / 8), 0};

    if (post20Folded && rows <= 8) {
        // Preload adjacent K256 slices into disjoint UB banks for rows<=8 (MTP=1..7 BS=1). Preserve both FP32 partials.
        const uint32_t xStep = rows * 256u;
        const uint32_t outStep = rows * 32u;
        const DataCopyParams xDoubleParams{static_cast<uint16_t>(rows), 16, 1008, 0};
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t col = (lane * 2u + i) * 256u;
            DataCopy(phiUb[i * 5120], phiGm[4 * 16384u + col], phiParams);
            DataCopy(xBfUb[i * xStep], xGm[col], xDoubleParams);
            SetFlag<HardEvent::MTE2_V>(i ? EVENT_ID1 : EVENT_ID0);
        }
        for (uint32_t i = 0; i < 2; ++i) {
            WaitFlag<HardEvent::MTE2_V>(i ? EVENT_ID1 : EVENT_ID0);
            if (rows == 6U) {
                ProjectChunk<4, true>(xBfPtr + i * xStep, xFpPtr + i * xStep, phiPtr + i * 5120,
                                      outPtr + i * outStep, 6, 4, 20, 32, 24);
            } else {
                ProjectChunk<4>(xBfPtr + i * xStep, xFpPtr + i * xStep, phiPtr + i * 5120,
                                outPtr + i * outStep, rows, 4, 20, 32, 24);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(partialsGm[(lane * 2u + i) * 32], outUb[i * outStep], outParams);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    constexpr uint32_t BatchRows = 8;
    for (uint32_t sub = 0; sub < subCount; ++sub) {
        if (sub > 0) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        const uint32_t logicLane = post20Folded ? (lane * 2u + sub) : lane;
        const uint32_t colStart = logicLane * K;
        DataCopy(phiUb, phiGm[phiStart * 16384u + colStart], phiParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        for (uint32_t r0 = 0; r0 < rows; r0 += BatchRows) {
            const uint32_t cur = (rows - r0) < BatchRows ? (rows - r0) : BatchRows;
            if (r0 > 0) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            DataCopyParams xParams{static_cast<uint16_t>(cur), static_cast<uint16_t>(K / 16),
                                   static_cast<uint16_t>((16384u - K) / 16), 0};
            DataCopy(xBfUb, xGm[r0 * 16384u + colStart], xParams);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (r0 == 0) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (logicBlocks == 64u) {
                ProjectChunk<4>(xBfPtr, xFpPtr, phiPtr, outPtr + r0 * outStride, cur, phiStart, phiRows, outStride, sqIdx);
            } else if (logicBlocks == 32u) {
                ProjectChunk<8>(xBfPtr, xFpPtr, phiPtr, outPtr + r0 * outStride, cur, phiStart, phiRows, outStride, sqIdx);
            } else {
                ProjectChunk<16>(xBfPtr, xFpPtr, phiPtr, outPtr + r0 * outStride, cur, phiStart, phiRows, outStride, sqIdx);
            }
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(partialsGm[logicLane * outStride], outUb, outParams);
    }
    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void mhc_pre_proj()
{
    mhc_pre_proj_impl_v2(nullptr, nullptr, 0, 0);
}
