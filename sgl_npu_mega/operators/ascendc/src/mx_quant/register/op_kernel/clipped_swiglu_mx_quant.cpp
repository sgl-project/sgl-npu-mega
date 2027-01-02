#include "pk_kernel.h"
#include "../../../common/mx_quant.h"

namespace {
using namespace MxQuant;
// Process up to 16 contiguous rows per chunk (total UB ~21 KiB << 248 KiB) so BS=4/8/16 fits in a single contiguous DMA per core.
constexpr uint32_t kMaxChunkRows = 16;

// Strictly follow post4 VFSwiGlu order and standard vector division, then multiply by clipped up-projection and round.
__simd_vf__ inline void Activate(__ubuf__ BF *src, __ubuf__ BF *dst)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < 4; ++i) {
        B result;
        F gate, up, tmp;
        LoadBF(gate, src + i * 64, mask);
        LoadBF(up, src + 256 + i * 64, mask);
        Reg::Mins(gate, gate, 10.0f, mask);
        Reg::Maxs(up, up, -10.0f, mask);
        Reg::Mins(up, up, 10.0f, mask);
        Reg::Muls(tmp, gate, -1.0f, mask);
        Reg::Exp(tmp, tmp, mask);
        Reg::Adds(tmp, tmp, 1.0f, mask);
        Reg::Div(tmp, gate, tmp, mask);
        Reg::Mul(tmp, tmp, up, mask);
        Reg::Cast<BF, float, ToBF>(result, tmp, mask);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(dst + i * 64, result, mask);
    }
}

__simd_vf__ inline void Quantize(__ubuf__ BF *src, __ubuf__ uint8_t *q, __ubuf__ uint8_t *s)
{
    B even, odd;
    U peak, scale, inverse;
    Groups(src, even, odd, peak);
    Ocp(peak, scale, inverse);
    Emit(even, odd, scale, inverse, q, s);
}
}

extern "C" __attribute__((noinline)) __aicore__ void clipped_swiglu_mx_quant_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (!args || lanes == 0 || lane >= lanes) {
        return;
    }
    const uint32_t rows = *reinterpret_cast<__gm__ const uint32_t *>(args);
    const uint32_t begin = rows * lane / lanes;
    const uint32_t end = rows * (lane + 1) / lanes;
    if (begin >= end) {
        return;
    }
    const int64_t previous = EnableMxSaturation();
    GlobalTensor<BF> input;
    GlobalTensor<uint8_t> output, scales;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[0]));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[1]));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[2]));
    LocalTensor<BF> x(TPosition::VECCALC, 0, kMaxChunkRows * 512);
    LocalTensor<BF> y(TPosition::VECCALC, 16384, 256);
    LocalTensor<uint8_t> q(TPosition::VECCALC, 16896, kMaxChunkRows * 256);
    LocalTensor<uint8_t> s(TPosition::VECCALC, 20992, kMaxChunkRows * 32);
    auto *xPtr = reinterpret_cast<__ubuf__ BF *>(x.GetPhyAddr());
    auto *tmp = reinterpret_cast<__ubuf__ BF *>(y.GetPhyAddr());
    auto *qPtr = reinterpret_cast<__ubuf__ uint8_t *>(q.GetPhyAddr());
    auto *sPtr = reinterpret_cast<__ubuf__ uint8_t *>(s.GetPhyAddr());
    for (uint32_t row = begin; row < end; row += kMaxChunkRows) {
        const uint32_t count = (end - row < kMaxChunkRows) ? (end - row) : kMaxChunkRows;
        if (row != begin) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        DataCopy(x, input[row * 512], count * 512);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t i = 0; i < count; ++i) {
            Activate(xPtr + i * 512, tmp);
            PipeBarrier<PIPE_V>();
            Quantize(tmp, qPtr + i * 256, sPtr + i * 32);
            if (i + 1 < count) {
                PipeBarrier<PIPE_V>();
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[row * 256], q, count * 256);
        DataCopyPad(scales[row * 8], s, DataCopyExtParams{static_cast<uint16_t>(count), 8, 0, 0, 0});
    }
    PipeBarrier<PIPE_ALL>();
    RestoreMxOverflow(previous);
}

extern "C" __global__ __aicore__ void clipped_swiglu_mx_quant()
{
    clipped_swiglu_mx_quant_impl_v2(nullptr, nullptr, 0, 0);
}
