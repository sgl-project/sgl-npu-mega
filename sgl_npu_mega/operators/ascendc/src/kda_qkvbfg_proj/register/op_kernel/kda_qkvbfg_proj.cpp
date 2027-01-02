#include "../../../common/cube_proj.h"

// Ascend 950 (dav-c310-cube) 32-AIC 零 Workspace 高带宽 BF16 投影核，消费 [x, weight, y]。
namespace {

using namespace mk::operators::cube_proj;

struct KdaQkvbfgProjArgs {
    uint32_t rows;
    uint32_t k;
    uint32_t n;
};

struct Bf16ProjTrait {
    static constexpr bool kIsMx = false;
    static constexpr int kC0 = 16;
    static constexpr int kBArgIdx = 1;
    static constexpr int kOutArgIdx = 2;
    using ElemT = bfloat16_t;
    using ScaleT = uint8_t;
    using GmBFormat = te::dn_ext_layout_ptn;
    static __aicore__ constexpr auto MakeMmad()
    {
        return te::make_mmad(te::mmad_operation{}, te::mmad_trait_default{});
    }
};

// 32-AIC 均衡 N 维切分：N=3336 切为 8*105 + 24*104；N=4096 整除切为 32*128。
template <int64_t kN>
__aicore__ inline void PartitionN(uint32_t tileId, int64_t &colStart, int64_t &colLen)
{
    if constexpr (kN == 3336) {
        if (tileId < 8U) {
            colStart = static_cast<int64_t>(tileId) * 105;
            colLen = 105;
        } else {
            colStart = 840 + static_cast<int64_t>(tileId - 8U) * 104;
            colLen = 104;
        }
    } else {
        static_assert(kN % 32 == 0);
        constexpr int64_t kColsPerCore = kN / 32;
        colStart = static_cast<int64_t>(tileId) * kColsPerCore;
        colLen = kColsPerCore;
    }
}

template <int64_t kK, int64_t kN, int64_t MaxMAlign, int64_t MaxNAlign,
          int64_t KL1, int64_t KL0, int Stages, bool FullLoadA>
__aicore__ inline void DispatchProj(const __gm__ uint64_t *args, uint32_t tileId, int64_t m)
{
    int64_t colStart = 0, colLen = 0;
    PartitionN<kN>(tileId, colStart, colLen);
    RunProj<Bf16ProjTrait, kK, kN, kN, MaxMAlign, MaxNAlign, KL1, KL0, Stages, FullLoadA>(
        args, colStart, colLen, colLen, m);
}

}  // namespace

extern "C" __attribute__((noinline)) __aicore__ void kda_qkvbfg_proj_impl_v2(
    const __gm__ uint64_t *packedArgs, const __gm__ uint8_t *tiling,
    uint16_t tileId, uint16_t tileCnt)
{
    if (!packedArgs || !tiling || tileCnt != 32U || tileId >= tileCnt) {
        return;
    }
    const auto *args = reinterpret_cast<const __gm__ KdaQkvbfgProjArgs *>(tiling);
    const int64_t m = static_cast<int64_t>(args->rows);
    const uint32_t k = args->k;
    const uint32_t n = args->n;
    if (m <= 0 || m > 128) {
        return;
    }
    if (k == 4096U && n == 3336U) {
        if (m <= 32) {
            DispatchProj<4096, 3336, 32, 112, 256, 128, 4, true>(packedArgs, tileId, m);
        } else if (m <= 48) {
            DispatchProj<4096, 3336, 48, 112, 128, 128, 4, true>(packedArgs, tileId, m);
        } else {
            DispatchProj<4096, 3336, 128, 112, 128, 64, 4, false>(packedArgs, tileId, m);
        }
    } else if (k == 1024U && n == 4096U) {
        if (m <= 96) {
            DispatchProj<1024, 4096, 96, 128, 128, 128, 4, true>(packedArgs, tileId, m);
        } else {
            DispatchProj<1024, 4096, 128, 128, 128, 128, 4, false>(packedArgs, tileId, m);
        }
    } else if (k == 8192U && n == 4096U) {
        if (m <= 16) {
            DispatchProj<8192, 4096, 16, 128, 128, 128, 4, true>(packedArgs, tileId, m);
        } else {
            DispatchProj<8192, 4096, 128, 128, 128, 64, 4, false>(packedArgs, tileId, m);
        }
    } else if (k == 4096U && n == 19360U && m <= 16) {
        RunProjLmHead<Bf16ProjTrait, 256, 128, 4>(packedArgs, tileId, m);
    }
}

extern "C" __global__ __aicore__ void kda_qkvbfg_proj()
{
    kda_qkvbfg_proj_impl_v2(nullptr, nullptr, 0, 0);
}
