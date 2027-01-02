#include "../../../common/cube_proj.h"
#include "blaze/gemm/block/block_mmad_qgmm_mx.h"

// Ascend 950 (dav-c310-cube) 32-AIC 零 Workspace 高带宽 MXFP8 投影核。
namespace {

using namespace mk::operators::cube_proj;

struct MxLinearCubeArgs {
    uint32_t rows;
    uint32_t k;
    uint32_t n;
    uint32_t nPad;
};

struct MxProjTrait {
    static constexpr bool kIsMx = true;
    static constexpr int kC0 = 32;
    static constexpr int kBArgIdx = 2;
    static constexpr int kOutArgIdx = 4;
    using ElemT = fp8_e4m3fn_t;
    using ScaleT = fp8_e8m0_t;
    using GmBFormat = te::zn_layout_ptn;
    static __aicore__ constexpr auto MakeMmad()
    {
        return te::make_mmad(te::mmad_operation{}, Blaze::Gemm::Tile::MmadTraitMX{});
    }
};

// 32-AIC 均衡 N 维切分（全部 16 对齐满足 NZ/MMAD 契约；N=3336 打包为 NPad=3344，末核写前 88 列）。
template <int64_t kN, int64_t kNPad>
__aicore__ inline void PartitionN(uint32_t tileId, int64_t &colStart, int64_t &colPad, int64_t &colWrite)
{
    if constexpr (kN == 3336 && kNPad == 3344) {
        if (tileId < 17U) {
            colStart = static_cast<int64_t>(tileId) * 112;
            colPad = 112;
            colWrite = 112;
        } else {
            colStart = 17 * 112 + static_cast<int64_t>(tileId - 17U) * 96;
            colPad = 96;
            colWrite = (tileId == 31U) ? 88 : 96;
        }
    } else {
        static_assert(kN == kNPad && (kN % 32) == 0 && ((kN / 32) % 16) == 0);
        constexpr int64_t kCols = kN / 32;
        colStart = static_cast<int64_t>(tileId) * kCols;
        colPad = kCols;
        colWrite = kCols;
    }
}

template <int64_t kK, int64_t kN, int64_t kNPad, int64_t MaxMAlign, int64_t MaxNAlign,
          int64_t Step, int64_t Sub, int Depth, bool FullLoadA>
__aicore__ inline void DispatchMxProj(const __gm__ uint64_t *args, uint32_t tileId, int64_t m)
{
    int64_t colStart = 0, colPad = 0, colWrite = 0;
    PartitionN<kN, kNPad>(tileId, colStart, colPad, colWrite);
    RunProj<MxProjTrait, kK, kN, kNPad, MaxMAlign, MaxNAlign, Step, Sub, Depth, FullLoadA>(
        args, colStart, colPad, colWrite, m);
}

}  // namespace

extern "C" __attribute__((noinline)) __aicore__ void mx_linear_cube_impl_v2(
    const __gm__ uint64_t *packedArgs, const __gm__ uint8_t *tiling,
    uint16_t tileId, uint16_t tileCnt)
{
    if (!packedArgs || !tiling || tileCnt != 32U || tileId >= tileCnt) {
        return;
    }
    const auto *args = reinterpret_cast<const __gm__ MxLinearCubeArgs *>(tiling);
    const int64_t m = static_cast<int64_t>(args->rows);
    const uint32_t k = args->k;
    const uint32_t n = args->n;
    const uint32_t nPad = args->nPad;
    if (m <= 0 || m > 128) {
        return;
    }
    if (k == 4096U && n == 3336U && nPad == 3344U) {
        if (m <= 16) {
            DispatchMxProj<4096, 3336, 3344, 16, 112, 512, 128, 6, true>(packedArgs, tileId, m);
        } else if (m <= 48) {
            DispatchMxProj<4096, 3336, 3344, 48, 112, 256, 128, 6, true>(packedArgs, tileId, m);
        } else {
            DispatchMxProj<4096, 3336, 3344, 128, 112, 256, 64, 4, false>(packedArgs, tileId, m);
        }
    } else if (k == 8192U && n == 4096U && nPad == 4096U && m <= 16) {
        DispatchMxProj<8192, 4096, 4096, 16, 128, 512, 128, 5, true>(packedArgs, tileId, m);
    } else if (k == 4096U && n == 19360U && nPad == 19360U && m <= 16) {
        RunProjLmHead<MxProjTrait, 512, 128, 5>(packedArgs, tileId, m);
    }
}

extern "C" __global__ __aicore__ void mx_linear_cube()
{
    mx_linear_cube_impl_v2(nullptr, nullptr, 0, 0);
}
