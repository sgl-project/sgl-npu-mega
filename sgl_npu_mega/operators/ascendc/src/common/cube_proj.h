#pragma once

#include "pk_kernel.h"
#include "tensor_api/tensor.h"

// Ascend 950 (dav-c310-cube) 32-AIC 零 Workspace 高带宽投影公共模板（供 BF16 kda_qkvbfg_proj 与 MXFP8 mx_linear_cube 共享）。
namespace mk::operators::cube_proj {

namespace te = asc::te;
using AscendC::HardEvent;
using AscendC::SetFlag;
using AscendC::WaitFlag;
using BF = bfloat16_t;

constexpr uint64_t kL0PingPongBytes = 32768ULL;
constexpr uint64_t kL0ScalePingPongBytes = 2048ULL;

__aicore__ constexpr uint64_t Align512(uint64_t bytes)
{
    return (bytes + 511ULL) & ~511ULL;
}

template <class Format, int C0, class T>
__aicore__ inline auto GmMatrix(uint64_t base, int64_t offset, int64_t rows, int64_t cols)
{
    auto shape = te::frame_layout_format<Format, AscendC::Std::Int<C0>>{}(rows, cols);
    auto addr = reinterpret_cast<__gm__ T *>(base) + offset;
    return te::make_tensor(te::make_mem_ptr<te::location::gm>(addr), shape);
}

template <typename Layout, int C0, typename Location, typename T>
__aicore__ inline auto LocalMatrix(uint64_t offset, int64_t rows, int64_t cols)
{
    return te::make_tensor(te::make_mem_ptr<Location, T>(offset),
                           te::make_frame_layout<Layout, AscendC::Std::Int<C0>>(rows, cols));
}

// 32-AIC 词表投影均衡 N 切分（K=4096, N=19360 -> 26*608 + 6*592，全部 16 对齐）。
__aicore__ inline void PartitionLmHeadN(uint32_t tileId, int64_t &colStart, int64_t &colLen)
{
    if (tileId < 26U) {
        colStart = static_cast<int64_t>(tileId) * 608;
        colLen = 608;
    } else {
        colStart = 26 * 608 + static_cast<int64_t>(tileId - 26U) * 592;
        colLen = 592;
    }
}

// Trait 契约：
// - static constexpr bool kIsMx;
// - using ElemT; using ScaleT;
// - static constexpr int kC0; (BF16=16, FP8=32)
// - using GmBFormat; (BF16=te::dn_ext_layout_ptn, MX=te::zn_layout_ptn)
// - static constexpr auto MakeMmad();
// - static constexpr int kOutArgIdx; (BF16=2, MX=4)
// - static constexpr int kBArgIdx;   (BF16=1, MX=2)

template <typename Trait, int64_t kK, int64_t kN, int64_t kNPad, int64_t MaxMAlign, int64_t MaxNAlign,
          int64_t KL1, int64_t KL0, int Stages, bool FullLoadA>
__attribute__((noinline)) __aicore__ void RunProj(
    const __gm__ uint64_t *args, int64_t colStart, int64_t colPad, int64_t colWrite, int64_t m)
{
    using ElemT = typename Trait::ElemT;
    constexpr bool kIsMx = Trait::kIsMx;
    constexpr int kC0 = Trait::kC0;
    constexpr int64_t kElemBytes = static_cast<int64_t>(sizeof(ElemT));
    constexpr int64_t kScale = kK / 32;
    constexpr int64_t kNumK = kK / KL1;
    constexpr int64_t kSubSteps = KL1 / KL0;
    constexpr int64_t kTotalL0 = kK / KL0;

    static_assert(kK % KL1 == 0 && KL1 % KL0 == 0);
    static_assert(Stages >= 2 && Stages <= 8 && Stages <= kNumK);
    static_assert(MaxMAlign * KL0 * kElemBytes <= kL0PingPongBytes, "L0A ping-pong budget");
    static_assert(MaxNAlign * KL0 * kElemBytes <= kL0PingPongBytes, "L0B ping-pong budget");
    static_assert(MaxMAlign * MaxNAlign * 4 <= AscendC::TOTAL_L0C_SIZE, "L0C budget");

    constexpr uint64_t kActSlotBytes = kIsMx ? Align512(static_cast<uint64_t>(MaxMAlign * KL1))
                                             : static_cast<uint64_t>(MaxMAlign * KL1 * kElemBytes);
    constexpr uint64_t kActFullBytes = kIsMx ? Align512(static_cast<uint64_t>(MaxMAlign * kK))
                                             : static_cast<uint64_t>(MaxMAlign * kK * kElemBytes);
    constexpr uint64_t kWeightSlotBytes = kIsMx ? Align512(static_cast<uint64_t>(KL1 * MaxNAlign))
                                                : static_cast<uint64_t>(MaxNAlign * KL1 * kElemBytes);
    constexpr uint64_t kScaleABytes = kIsMx ? Align512(static_cast<uint64_t>(MaxMAlign * kScale)) : 0ULL;
    constexpr uint64_t kScaleBBytes = kIsMx ? Align512(static_cast<uint64_t>(kScale * MaxNAlign)) : 0ULL;

    constexpr uint64_t kOffA = 0ULL;
    constexpr uint64_t kOffSA = FullLoadA ? kActFullBytes : (static_cast<uint64_t>(Stages) * kActSlotBytes);
    constexpr uint64_t kOffSB = kOffSA + kScaleABytes;
    constexpr uint64_t kOffB = kIsMx ? (kOffSB + kScaleBBytes) : (FullLoadA ? kActFullBytes : kActSlotBytes);
    constexpr uint64_t kTotalL1 = kIsMx
        ? (kOffB + static_cast<uint64_t>(Stages) * kWeightSlotBytes)
        : (FullLoadA ? (kActFullBytes + static_cast<uint64_t>(Stages) * kWeightSlotBytes)
                     : (static_cast<uint64_t>(Stages) * (kActSlotBytes + kWeightSlotBytes)));
    static_assert(kTotalL1 <= AscendC::TOTAL_L1_SIZE, "L1 budget");

    auto gmA = GmMatrix<te::nd_ext_layout_ptn, kC0, ElemT>(args[0], 0, m, kK);
    auto gmB = GmMatrix<typename Trait::GmBFormat, kC0, ElemT>(args[Trait::kBArgIdx], 0, kK, kNPad);
    gmB.set_l2_cache_hint(te::cache_mode::disable);
    auto gmBCol = gmB.slice(te::make_coord(int64_t(0), colStart), te::make_shape(kK, colPad));
    auto gmC = GmMatrix<te::nd_ext_layout_ptn, 16, BF>(args[Trait::kOutArgIdx], 0, m, kN);
    auto gmCCol = gmC.slice(te::make_coord(int64_t(0), colStart), te::make_shape(m, colWrite));

    constexpr auto copyGm2L1 = te::make_copy(te::copy_gm_to_l1{});
    constexpr auto copyL12L0A = te::make_copy(te::copy_l1_to_l0a{});
    constexpr auto copyL12L0B = te::make_copy(te::copy_l1_to_l0b{});
    constexpr auto mmadAtom = Trait::MakeMmad();
    constexpr auto copyL0C2Gm = te::make_copy(te::copy_l0c_to_gm{});

    auto aSlotOff = [](int32_t slot) __aicore__ -> uint64_t {
        if constexpr (kIsMx) {
            return kOffA + static_cast<uint64_t>(slot) * kActSlotBytes;
        } else {
            return static_cast<uint64_t>(slot) * (kActSlotBytes + kWeightSlotBytes);
        }
    };
    auto bSlotOff = [](int32_t slot) __aicore__ -> uint64_t {
        if constexpr (kIsMx) {
            return kOffB + static_cast<uint64_t>(slot) * kWeightSlotBytes;
        } else if constexpr (FullLoadA) {
            return kActFullBytes + static_cast<uint64_t>(slot) * kWeightSlotBytes;
        } else {
            return static_cast<uint64_t>(slot) * (kActSlotBytes + kWeightSlotBytes) + kActSlotBytes;
        }
    };

    AscendC::SetMMLayoutTransform(true);

    if constexpr (kIsMx) {
        using ScaleT = typename Trait::ScaleT;
        auto sa = GmMatrix<te::scalea_nd_layout_ptn, 2, ScaleT>(args[1], 0, m, kScale);
        auto sb = GmMatrix<te::scaleb_dn_layout_ptn, 2, ScaleT>(args[3], 0, kScale, kNPad);
        sb.set_l2_cache_hint(te::cache_mode::disable);
        auto sbCol = sb.slice(te::make_coord(int64_t(0), colStart), te::make_shape(kScale, colPad));
        te::copy(copyGm2L1, LocalMatrix<te::zz_layout_ptn, 2, te::location::l1, ScaleT>(kOffSA, m, kScale), sa);
        te::copy(copyGm2L1, LocalMatrix<te::nn_layout_ptn, 2, te::location::l1, ScaleT>(kOffSB, kScale, colPad), sbCol);
    }

    auto tensorAL1Full = LocalMatrix<te::nz_layout_ptn, kC0, te::location::l1, ElemT>(kOffA, m, kK);
    if constexpr (FullLoadA) {
        te::copy(copyGm2L1, tensorAL1Full, gmA);
        if constexpr (!kIsMx) {
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        }
    }

    auto issueL1Stage = [&](int64_t kIter, int32_t slot) __aicore__ {
        if constexpr (!FullLoadA) {
            auto tensorAL1 = LocalMatrix<te::nz_layout_ptn, kC0, te::location::l1, ElemT>(aSlotOff(slot), m, KL1);
            te::copy(copyGm2L1, tensorAL1, gmA.slice(te::make_coord(int64_t(0), kIter * KL1), te::make_shape(m, KL1)));
        }
        auto tensorBL1 = LocalMatrix<te::zn_layout_ptn, kC0, te::location::l1, ElemT>(bSlotOff(slot), KL1, colPad);
        te::copy(copyGm2L1, tensorBL1, gmBCol.slice(te::make_coord(kIter * KL1, int64_t(0)), te::make_shape(KL1, colPad)));
        SetFlag<HardEvent::MTE2_MTE1>(slot);
    };

    int64_t kLoad = 0;
    for (; kLoad < Stages && kLoad < kNumK; ++kLoad) {
        issueL1Stage(kLoad, static_cast<int32_t>(kLoad));
    }
    if constexpr (FullLoadA && !kIsMx) {
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    }

    auto tensorL0C = LocalMatrix<te::nz_layout_ptn, 16, te::location::l0c, float>(0ULL, m, colPad);
    int64_t l0Step = 0;
    for (int64_t kIter = 0; kIter < kNumK; ++kIter) {
        const int32_t slot = static_cast<int32_t>(kIter % Stages);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        auto tensorBL1 = LocalMatrix<te::zn_layout_ptn, kC0, te::location::l1, ElemT>(bSlotOff(slot), KL1, colPad);
        auto tensorAL1 = LocalMatrix<te::nz_layout_ptn, kC0, te::location::l1, ElemT>(aSlotOff(slot), m, KL1);

        for (int64_t sub = 0; sub < kSubSteps; ++sub) {
            const int64_t k = kIter * KL1 + sub * KL0;
            const int32_t l0Slot = static_cast<int32_t>(l0Step & 1);
            if (l0Step >= 2) {
                WaitFlag<HardEvent::M_MTE1>(l0Slot);
            }
            auto tensorAL0 = LocalMatrix<te::nz_layout_ptn, kC0, te::location::l0a, ElemT>(
                kL0PingPongBytes * static_cast<uint64_t>(l0Slot), m, KL0);
            auto tensorBL0 = LocalMatrix<te::zn_layout_ptn, kC0, te::location::l0b, ElemT>(
                kL0PingPongBytes * static_cast<uint64_t>(l0Slot), KL0, colPad);

            if constexpr (FullLoadA) {
                te::copy(copyL12L0A, tensorAL0, tensorAL1Full.slice(te::make_coord(int64_t(0), k), te::make_shape(m, KL0)));
            } else {
                te::copy(copyL12L0A, tensorAL0, tensorAL1.slice(te::make_coord(int64_t(0), sub * KL0), te::make_shape(m, KL0)));
            }
            if constexpr (kIsMx) {
                using ScaleT = typename Trait::ScaleT;
                auto as = LocalMatrix<te::zz_layout_ptn, 2, te::location::l1, ScaleT>(kOffSA, m, kScale);
                auto bs = LocalMatrix<te::nn_layout_ptn, 2, te::location::l1, ScaleT>(kOffSB, kScale, colPad);
                auto xs = LocalMatrix<te::zz_layout_ptn, 2, te::location::l0scalea, ScaleT>(
                    kL0ScalePingPongBytes * static_cast<uint64_t>(l0Slot), m, KL0 / 32);
                auto ws = LocalMatrix<te::nn_layout_ptn, 2, te::location::l0scaleb, ScaleT>(
                    kL0ScalePingPongBytes * static_cast<uint64_t>(l0Slot), KL0 / 32, colPad);
                te::copy(te::make_copy(te::copy_l1_to_l0scalea{}), xs,
                         as.slice(te::make_coord(int64_t(0), k / 32), te::make_shape(m, KL0 / 32)));
                te::copy(copyL12L0B, tensorBL0, tensorBL1.slice(te::make_coord(sub * KL0, int64_t(0)), te::make_shape(KL0, colPad)));
                te::copy(te::make_copy(te::copy_l1_to_l0scaleb{}), ws,
                         bs.slice(te::make_coord(k / 32, int64_t(0)), te::make_shape(KL0 / 32, colPad)));
            } else {
                te::copy(copyL12L0B, tensorBL0, tensorBL1.slice(te::make_coord(sub * KL0, int64_t(0)), te::make_shape(KL0, colPad)));
            }
            SetFlag<HardEvent::MTE1_M>(l0Slot);

            if (sub + 1 == kSubSteps && kLoad < kNumK) {
                SetFlag<HardEvent::MTE1_MTE2>(slot);
                WaitFlag<HardEvent::MTE1_MTE2>(slot);
                issueL1Stage(kLoad, slot);
                ++kLoad;
            }

            WaitFlag<HardEvent::MTE1_M>(l0Slot);
            const te::unit_flag_mode uFlag = (l0Step + 1 == kTotalL0) ? te::unit_flag_mode::enable_update
                                                                      : te::unit_flag_mode::enable_keep;
            te::mmad_params mp{static_cast<uint16_t>(m), static_cast<uint16_t>(colPad),
                               static_cast<uint16_t>(KL0), uFlag, l0Step == 0};
            te::mmad(mmadAtom.with(mp), tensorL0C, tensorAL0, tensorBL0);
            if (l0Step + 2 < kTotalL0) {
                SetFlag<HardEvent::M_MTE1>(l0Slot);
            }
            ++l0Step;
        }
    }

    const te::l0c_to_gm_params fpParams{te::unit_flag_mode::enable_update};
    if (colWrite == colPad) {
        te::copy(copyL0C2Gm.with(fpParams), gmCCol, tensorL0C);
    } else {
        te::copy(copyL0C2Gm.with(fpParams), gmCCol,
                 tensorL0C.slice(te::make_coord(int64_t(0), int64_t(0)), te::make_shape(m, colWrite)));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetMMLayoutTransform(false);
}

// 大 N 词表投影公共模板 (K=4096, N=19360, M<=16)：5 个 N-subtile 跨块预取 + 双槽 L0C 重叠写回。
template <typename Trait, int64_t KL1, int64_t KL0, int Stages>
__attribute__((noinline)) __aicore__ void RunProjLmHead(const __gm__ uint64_t *args, uint32_t tileId, int64_t m)
{
    using ElemT = typename Trait::ElemT;
    constexpr bool kIsMx = Trait::kIsMx;
    constexpr int kC0 = Trait::kC0;
    constexpr int64_t kK = 4096;
    constexpr int64_t kN = 19360;
    constexpr int64_t kScale = kK / 32;
    constexpr int64_t kNTile = 128;
    constexpr int64_t kNumNTiles = 5;
    constexpr int64_t kNumK = kK / KL1;
    constexpr int64_t kSubSteps = KL1 / KL0;
    constexpr int64_t kTotalFlat = kNumNTiles * kNumK;
    constexpr int64_t kTotalL0 = kTotalFlat * kSubSteps;
    constexpr uint64_t kHalfL0C = static_cast<uint64_t>(AscendC::TOTAL_L0C_SIZE / 2);

    constexpr uint64_t kOffA = 0ULL;
    constexpr uint64_t kAL1Bytes = kIsMx ? Align512(16ULL * kK) : (16ULL * kK * 2ULL);
    constexpr uint64_t kOffSA = kAL1Bytes;
    constexpr uint64_t kOffSB = kOffSA + (kIsMx ? Align512(16ULL * kScale) : 0ULL);
    constexpr uint64_t kOffB = kOffSB + (kIsMx ? Align512(kScale * 608ULL) : 0ULL);
    constexpr uint64_t kBL1Bytes = kIsMx ? Align512(static_cast<uint64_t>(KL1 * kNTile))
                                         : static_cast<uint64_t>(kNTile * KL1 * 2ULL);
    static_assert(kOffB + static_cast<uint64_t>(Stages) * kBL1Bytes <= AscendC::TOTAL_L1_SIZE, "L1 budget");
    static_assert(16 * kNTile * 4 <= AscendC::TOTAL_L0C_SIZE / 2, "L0C ping-pong budget");

    int64_t colStart = 0, colLen = 0;
    PartitionLmHeadN(tileId, colStart, colLen);
    const int64_t tailN = colLen - 4 * kNTile;

    auto gmA = GmMatrix<te::nd_ext_layout_ptn, kC0, ElemT>(args[0], 0, m, kK);
    auto gmB = GmMatrix<typename Trait::GmBFormat, kC0, ElemT>(args[Trait::kBArgIdx], 0, kK, kN);
    gmB.set_l2_cache_hint(te::cache_mode::disable);
    auto gmBCol = gmB.slice(te::make_coord(int64_t(0), colStart), te::make_shape(kK, colLen));
    auto gmC = GmMatrix<te::nd_ext_layout_ptn, 16, BF>(args[Trait::kOutArgIdx], 0, m, kN);
    auto gmCCol = gmC.slice(te::make_coord(int64_t(0), colStart), te::make_shape(m, colLen));

    constexpr auto copyGm2L1 = te::make_copy(te::copy_gm_to_l1{});
    constexpr auto copyL12L0A = te::make_copy(te::copy_l1_to_l0a{});
    constexpr auto copyL12L0B = te::make_copy(te::copy_l1_to_l0b{});
    constexpr auto mmadAtom = Trait::MakeMmad();
    constexpr auto copyL0C2Gm = te::make_copy(te::copy_l0c_to_gm{});

    auto tensorAL1Full = LocalMatrix<te::nz_layout_ptn, kC0, te::location::l1, ElemT>(kOffA, m, kK);
    AscendC::SetMMLayoutTransform(true);
    te::copy(copyGm2L1, tensorAL1Full, gmA);
    if constexpr (kIsMx) {
        using ScaleT = typename Trait::ScaleT;
        auto sa = GmMatrix<te::scalea_nd_layout_ptn, 2, ScaleT>(args[1], 0, m, kScale);
        auto sb = GmMatrix<te::scaleb_dn_layout_ptn, 2, ScaleT>(args[3], 0, kScale, kN);
        sb.set_l2_cache_hint(te::cache_mode::disable);
        auto sbCol = sb.slice(te::make_coord(int64_t(0), colStart), te::make_shape(kScale, colLen));
        te::copy(copyGm2L1, LocalMatrix<te::zz_layout_ptn, 2, te::location::l1, ScaleT>(kOffSA, m, kScale), sa);
        te::copy(copyGm2L1, LocalMatrix<te::nn_layout_ptn, 2, te::location::l1, ScaleT>(kOffSB, kScale, colLen), sbCol);
    } else {
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    }

    auto issueB = [&](int64_t flatIdx, int32_t slot) __aicore__ {
        const int64_t nIdx = flatIdx / kNumK;
        const int64_t kIter = flatIdx % kNumK;
        const int64_t nOff = nIdx * kNTile;
        const int64_t nCur = (nIdx < 4) ? kNTile : tailN;
        auto tensorBL1 = LocalMatrix<te::zn_layout_ptn, kC0, te::location::l1, ElemT>(
            kOffB + static_cast<uint64_t>(slot) * kBL1Bytes, KL1, nCur);
        te::copy(copyGm2L1, tensorBL1, gmBCol.slice(te::make_coord(kIter * KL1, nOff), te::make_shape(KL1, nCur)));
        SetFlag<HardEvent::MTE2_MTE1>(slot);
    };

    int64_t flatLoad = 0;
    for (; flatLoad < Stages && flatLoad < kTotalFlat; ++flatLoad) {
        issueB(flatLoad, static_cast<int32_t>(flatLoad));
    }
    if constexpr (!kIsMx) {
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    }

    int64_t l0Step = 0;
    for (int64_t nIdx = 0; nIdx < kNumNTiles; ++nIdx) {
        const int64_t nOff = nIdx * kNTile;
        const int64_t nCur = (nIdx < 4) ? kNTile : tailN;
        const int32_t cSlot = static_cast<int32_t>(nIdx & 1);
        if (nIdx >= 2) {
            WaitFlag<HardEvent::FIX_M>(cSlot);
        }
        auto tensorL0C = LocalMatrix<te::nz_layout_ptn, 16, te::location::l0c, float>(
            cSlot == 0 ? 0ULL : kHalfL0C, m, nCur);

        for (int64_t kIter = 0; kIter < kNumK; ++kIter) {
            const int64_t flatCur = nIdx * kNumK + kIter;
            const int32_t slot = static_cast<int32_t>(flatCur % Stages);
            WaitFlag<HardEvent::MTE2_MTE1>(slot);
            auto tensorBL1 = LocalMatrix<te::zn_layout_ptn, kC0, te::location::l1, ElemT>(
                kOffB + static_cast<uint64_t>(slot) * kBL1Bytes, KL1, nCur);

            for (int64_t sub = 0; sub < kSubSteps; ++sub) {
                const int64_t k = kIter * KL1 + sub * KL0;
                const int32_t l0Slot = static_cast<int32_t>(l0Step & 1);
                if (l0Step >= 2) {
                    WaitFlag<HardEvent::M_MTE1>(l0Slot);
                }
                auto tensorAL0 = LocalMatrix<te::nz_layout_ptn, kC0, te::location::l0a, ElemT>(
                    kL0PingPongBytes * static_cast<uint64_t>(l0Slot), m, KL0);
                auto tensorBL0 = LocalMatrix<te::zn_layout_ptn, kC0, te::location::l0b, ElemT>(
                    kL0PingPongBytes * static_cast<uint64_t>(l0Slot), KL0, nCur);
                te::copy(copyL12L0A, tensorAL0, tensorAL1Full.slice(te::make_coord(int64_t(0), k), te::make_shape(m, KL0)));
                if constexpr (kIsMx) {
                    using ScaleT = typename Trait::ScaleT;
                    auto as = LocalMatrix<te::zz_layout_ptn, 2, te::location::l1, ScaleT>(kOffSA, m, kScale);
                    auto bs = LocalMatrix<te::nn_layout_ptn, 2, te::location::l1, ScaleT>(kOffSB, kScale, colLen);
                    auto xs = LocalMatrix<te::zz_layout_ptn, 2, te::location::l0scalea, ScaleT>(
                        kL0ScalePingPongBytes * static_cast<uint64_t>(l0Slot), m, KL0 / 32);
                    auto ws = LocalMatrix<te::nn_layout_ptn, 2, te::location::l0scaleb, ScaleT>(
                        kL0ScalePingPongBytes * static_cast<uint64_t>(l0Slot), KL0 / 32, nCur);
                    te::copy(te::make_copy(te::copy_l1_to_l0scalea{}), xs,
                             as.slice(te::make_coord(int64_t(0), k / 32), te::make_shape(m, KL0 / 32)));
                    te::copy(copyL12L0B, tensorBL0, tensorBL1.slice(te::make_coord(sub * KL0, int64_t(0)), te::make_shape(KL0, nCur)));
                    te::copy(te::make_copy(te::copy_l1_to_l0scaleb{}), ws,
                             bs.slice(te::make_coord(k / 32, nOff), te::make_shape(KL0 / 32, nCur)));
                } else {
                    te::copy(copyL12L0B, tensorBL0, tensorBL1.slice(te::make_coord(sub * KL0, int64_t(0)), te::make_shape(KL0, nCur)));
                }
                SetFlag<HardEvent::MTE1_M>(l0Slot);

                if (sub + 1 == kSubSteps && flatLoad < kTotalFlat) {
                    SetFlag<HardEvent::MTE1_MTE2>(slot);
                    WaitFlag<HardEvent::MTE1_MTE2>(slot);
                    issueB(flatLoad, slot);
                    ++flatLoad;
                }

                WaitFlag<HardEvent::MTE1_M>(l0Slot);
                te::mmad_params mp{static_cast<uint16_t>(m), static_cast<uint16_t>(nCur),
                                   static_cast<uint16_t>(KL0), te::unit_flag_mode::disable, k == 0};
                te::mmad(mmadAtom.with(mp), tensorL0C, tensorAL0, tensorBL0);
                if (l0Step + 2 < kTotalL0) {
                    SetFlag<HardEvent::M_MTE1>(l0Slot);
                }
                ++l0Step;
            }
        }

        SetFlag<HardEvent::M_FIX>(cSlot);
        WaitFlag<HardEvent::M_FIX>(cSlot);
        te::copy(copyL0C2Gm.with(te::l0c_to_gm_params{te::unit_flag_mode::disable}),
                 gmCCol.slice(te::make_coord(int64_t(0), nOff), te::make_shape(m, nCur)),
                 tensorL0C);
        if (nIdx + 2 < kNumNTiles) {
            SetFlag<HardEvent::FIX_M>(cSlot);
        }
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::SetMMLayoutTransform(false);
}

}  // namespace mk::operators::cube_proj
