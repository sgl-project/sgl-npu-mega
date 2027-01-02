#include "pk_kernel.h"
#include "kernel_operator.h"
#include "../op_host/dsa_masked_scatter_tiling.h"

namespace mk::operators::dsa {
using namespace AscendC;

// Allow only the last valid row targeting a slot to write back, preventing cross-core overwrites.
template <typename Index>
__aicore__ inline int64_t LastWriter(LocalTensor<Index> rows, LocalTensor<uint8_t> mask, uint32_t row,
                                     const __gm__ DsaMaskedScatterTiling *tiling)
{
    if (!mask.GetValue(row)) {
        return -1;
    }
    const int64_t slot = rows.GetValue(row);
    if (slot < int64_t(tiling->protectZero) || slot >= tiling->slots) {
        return -1;
    }
    for (uint32_t next = row + 1; next < tiling->rows; ++next) {
        if (mask.GetValue(next) && rows.GetValue(next) == slot) {
            return -1;
        }
    }
    return slot;
}

template <typename Index, bool PackRope0 = false>
__aicore__ inline void Scatter(__gm__ const uint64_t *args, const __gm__ DsaMaskedScatterTiling *tiling,
                               uint16_t lane, uint16_t lanes)
{
    GlobalTensor<uint8_t> rows, mask, values, out;
    rows.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(args[1]));
    mask.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(args[2]));
    values.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(args[3]));
    GlobalTensor<uint8_t> scales;
    if constexpr (PackRope0) {
        scales.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(args[4]));
    }
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(args[PackRope0 ? 5 : 4]));

    // Read only routing metadata up front. Inactive rows never access the table.
    constexpr uint32_t maskOffset = kDsaScatterMaxRows * sizeof(int64_t);
    constexpr uint32_t valueOffset = maskOffset + kDsaScatterMaxRows;
    LocalTensor<uint8_t> rowBytes(TPosition::VECCALC, 0, maskOffset);
    auto localRows = rowBytes.ReinterpretCast<Index>();
    LocalTensor<uint8_t> localMask(TPosition::VECCALC, maskOffset, kDsaScatterMaxRows);
    LocalTensor<uint8_t> localValue(TPosition::VECCALC, valueOffset, kDsaScatterMaxRowBytes);
    const uint32_t n = tiling->rows;
    const uint32_t bytes = tiling->rowBytes;
    const DataCopyExtParams record{1, bytes, 0, 0, 0};
    const DataCopyPadExtParams<uint8_t> bytePad{false, 0, 0, 0};
    DataCopyPad(rowBytes, rows, DataCopyExtParams{1, uint32_t(n * sizeof(Index)), 0, 0, 0}, bytePad);
    DataCopyPad(localMask, mask, DataCopyExtParams{1, n, 0, 0, 0}, bytePad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    bool wrote = false;
    for (uint32_t row = lane; row < n; row += lanes) {
        const int64_t slot = LastWriter(localRows, localMask, row, tiling);
        if (slot < 0) {
            continue;
        }
        if (wrote) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        if constexpr (PackRope0) {
            // Pack latent vector and four scale factors in one UB buffer, writing back only the valid 528 bytes.
            DataCopyPad(localValue, values[row * 512], DataCopyExtParams{1, 512, 0, 0, 0}, bytePad);
            DataCopyPad(localValue[512], scales[row * 16], DataCopyExtParams{1, 16, 0, 0, 0}, bytePad);
        } else {
            DataCopyPad(localValue, values[uint64_t(row) * bytes], record, bytePad);
        }
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        // Byte count also covers unaligned FP32 scalars without touching neighbors.
        DataCopyPad(out[uint64_t(slot) * bytes], localValue, record);
        wrote = true;
    }
    if (wrote) {
        PipeBarrier<PIPE_ALL>();
    }
}
}  // namespace mk::operators::dsa

#ifdef MK_PACK_ROPE0
extern "C" __attribute__((noinline)) __aicore__ void pack_scatter_dsa_fp8_rope0_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (args == nullptr || lane >= lanes) {
        return;
    }
    const auto *tiling = reinterpret_cast<const __gm__ mk::operators::DsaMaskedScatterTiling *>(args);
    if (tiling->indexBytes == sizeof(int64_t)) {
        mk::operators::dsa::Scatter<int64_t, true>(ios, tiling, lane, lanes);
    } else {
        mk::operators::dsa::Scatter<int32_t, true>(ios, tiling, lane, lanes);
    }
}

extern "C" __global__ __aicore__ void pack_scatter_dsa_fp8_rope0()
{
    pack_scatter_dsa_fp8_rope0_impl_v2(nullptr, nullptr, 0, 0);
}
#else
extern "C" __attribute__((noinline)) __aicore__ void dsa_masked_scatter_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (args == nullptr || lane >= lanes) {
        return;
    }
    const auto *tiling = reinterpret_cast<const __gm__ mk::operators::DsaMaskedScatterTiling *>(args);
    if (tiling->indexBytes == sizeof(int64_t)) {
        mk::operators::dsa::Scatter<int64_t>(ios, tiling, lane, lanes);
    } else {
        mk::operators::dsa::Scatter<int32_t>(ios, tiling, lane, lanes);
    }
}

extern "C" __global__ __aicore__ void dsa_masked_scatter()
{
    dsa_masked_scatter_impl_v2(nullptr, nullptr, 0, 0);
}
#endif
