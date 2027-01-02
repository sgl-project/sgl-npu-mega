#include "pk_kernel.h"
#include "kernel_operator.h"
#include "../op_host/dual_branch.h"
#include "../../../common/mx_quant.h"

namespace mk::operators::dsa {
using namespace AscendC;
using F32 = Reg::RegTensor<float>;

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

__simd_callee__ inline void EncodeHalfBlock(__ubuf__ fp8_e4m3fn_t *dst, F32 &value, F32 &scale, Reg::MaskReg &mask)
{
    F32 quotient;
    Reg::RegTensor<fp8_e4m3fn_t> encoded;
    Reg::Div(quotient, value, scale, mask);
    Reg::Cast<fp8_e4m3fn_t, float, MxQuant::ToFp8>(encoded, quotient, mask);
    Reg::StoreAlign<fp8_e4m3fn_t, Reg::StoreDist::DIST_PACK4_B32>(dst, encoded, mask);
}

__simd_vf__ inline void QuantizeRow(__ubuf__ bfloat16_t *src, __ubuf__ uint8_t *record)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto *dst = reinterpret_cast<__ubuf__ fp8_e4m3fn_t *>(record);
    auto *scales = reinterpret_cast<__ubuf__ float *>(record + 512);
    Reg::UnalignRegForStore tail;
    F32 zero, one;
    Reg::Duplicate(zero, 0.0f);
    Reg::Duplicate(one, 1.0f);
    for (uint16_t i = 0; i < 4; ++i) {
        F32 left, right, magnitude, maxima, peak, scale, broadcast;
        MxQuant::LoadBF(left, src + i * 128, mask);
        MxQuant::LoadBF(right, src + i * 128 + 64, mask);
        Reg::Abs(maxima, left, mask);
        Reg::Abs(magnitude, right, mask);
        Reg::Max(maxima, magnitude, maxima, mask);
        Reg::Reduce<Reg::ReduceType::MAX>(peak, maxima, mask);
        Reg::Muls(scale, peak, 1.0f / 448.0f, mask);
        Reg::Duplicate(broadcast, scale, mask);
        Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(scales, scale, tail, 1);
        // Preserve the original zero scale in the cache while sharing a safe divisor across both halves.
        Reg::MaskReg empty;
        Reg::Compare<float, CMPMODE::EQ>(empty, broadcast, zero, mask);
        Reg::Select(broadcast, one, broadcast, empty);
        EncodeHalfBlock(dst + i * 128, left, broadcast, mask);
        EncodeHalfBlock(dst + i * 128 + 64, right, broadcast, mask);
    }
    Reg::StoreUnAlignPost(scales, tail, 0);
}

// Unified 1536-col Q-branch RMSNorm+MXFP8: TilesPerRow=1 (full-row cached weights) and TilesPerRow=4 (384-col tiles).
template<uint32_t TilesPerRow>
__aicore__ inline void NormalizeQTiles(const __gm__ uint64_t *io, float eps, uint32_t rows,
                                       uint32_t lane, uint32_t cores)
{
    const uint32_t totalTiles = rows * TilesPerRow;
    if (lane >= totalTiles) {
        return;
    }
    using BF = bfloat16_t;
    constexpr uint32_t width = 1536;
    constexpr uint32_t cols = width / TilesPerRow;
    constexpr uint16_t chunks = (cols + 255) / 256;
    constexpr uint16_t fullChunks = cols / 256;
    GlobalTensor<BF> input, weight, output;
    GlobalTensor<uint8_t> payload, scales;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(io[0]));
    weight.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(io[1]));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(io[6]));
    payload.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(io[7]));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(io[8]));

    // Normalize<1536> appends 128 BF16 zero-padding elements; each scale group occupies a 32B-aligned slot.
    LocalTensor<BF> x(TPosition::VECCALC, 0, width);
    LocalTensor<BF> gamma(TPosition::VECCALC, 3072, cols);
    LocalTensor<BF> norm(TPosition::VECCALC, 6144, cols + 128);
    LocalTensor<float> partial(TPosition::VECCALC, 9472, 64);
    LocalTensor<uint8_t> q(TPosition::VECCALC, 9728, chunks * 256);
    LocalTensor<uint8_t> s(TPosition::VECCALC, 11264, chunks * 32);
    auto *rounded = reinterpret_cast<__ubuf__ BF *>(norm.GetPhyAddr());
    const int64_t previous = MxQuant::EnableMxSaturation();
    if constexpr (TilesPerRow == 1) {
        DataCopy(gamma, weight, cols);
    }
    for (uint32_t tile = lane; tile < totalTiles; tile += cores) {
        const uint32_t row = tile / TilesPerRow;
        const uint32_t col = (tile % TilesPerRow) * cols;
        const uint32_t offset = row * width + col;
        if (tile != lane) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        DataCopy(x, input[row * 2048], width);
        if constexpr (TilesPerRow > 1) {
            DataCopy(gamma, weight[col], cols);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        MxQuant::Normalize<width>(reinterpret_cast<__ubuf__ BF *>(x.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ BF *>(gamma.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ float *>(partial.GetPhyAddr()),
                                  rounded, col, cols / 64, eps);
        PipeBarrier<PIPE_V>();
        MxQuant::Single(rounded, reinterpret_cast<__ubuf__ uint8_t *>(q.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint8_t *>(s.GetPhyAddr()), chunks);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[offset], norm, cols);
        DataCopy(payload[offset], q, cols);
        DataCopyPad(scales[offset / 32], s, DataCopyExtParams{fullChunks, 8, 0, 0, 0});
        if constexpr (cols % 256 != 0) {
            DataCopyPad(scales[offset / 32 + fullChunks * 8], s[fullChunks * 32],
                        DataCopyExtParams{1, (cols % 256) / 32, 0, 0, 0});
        }
    }
    PipeBarrier<PIPE_ALL>();
    MxQuant::RestoreMxOverflow(previous);
}

template<class Index>
__aicore__ inline void NormalizeScatter(const __gm__ uint64_t *io, const __gm__ DualBranchParams *cfg,
                                        uint32_t kvLane, uint32_t kvCores)
{
    using BF = bfloat16_t;
    GlobalTensor<BF> x, weight;
    GlobalTensor<uint8_t> ids, mask, table;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(io[0]));
    weight.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(io[2]));
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(io[4]));
    mask.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(io[5]));
    table.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(io[9]));

    // 1024B slots + 128B mask cover 1..128 raw INT64 slots; weights and metadata are loaded once per core.
    LocalTensor<uint8_t> slots(TPosition::VECCALC, 0, 1024);
    LocalTensor<uint8_t> live(TPosition::VECCALC, 1024, 128);
    LocalTensor<BF> input(TPosition::VECCALC, 1152, 512);
    LocalTensor<BF> gamma(TPosition::VECCALC, 2176, 512);
    LocalTensor<BF> norm(TPosition::VECCALC, 3200, 512);
    LocalTensor<float> partial(TPosition::VECCALC, 4224, 64);
    LocalTensor<uint8_t> record(TPosition::VECCALC, 4480, 544);
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    const uint32_t n = cfg->scatter.rows;
    DataCopyPad(slots, ids, DataCopyExtParams{1, uint32_t(n * sizeof(Index)), 0, 0, 0}, pad);
    DataCopyPad(live, mask, DataCopyExtParams{1, n, 0, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    DataCopy(gamma, weight, 512);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

    const int64_t previous = MxQuant::EnableMxSaturation();
    auto *rounded = reinterpret_cast<__ubuf__ BF *>(norm.GetPhyAddr());
    bool written = false;
    for (uint32_t row = kvLane; row < n; row += kvCores) {
        // Validate bounds and last-valid-writer at native index width without narrowing; skip GM reads for invalid rows.
        const int64_t slot = LastWriter(slots.ReinterpretCast<Index>(), live, row, &cfg->scatter);
        if (slot < 0) {
            continue;
        }
        // After skipping invalid rows, wait only when reusing the buffer from a previous valid row.
        if (written) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        DataCopy(input, x[uint64_t(row) * 2048 + 1536], 512);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        MxQuant::Normalize<512>(reinterpret_cast<__ubuf__ BF *>(input.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ BF *>(gamma.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ float *>(partial.GetPhyAddr()), rounded, 0, 8, cfg->kvEps);
        PipeBarrier<PIPE_V>();
        QuantizeRow(rounded, reinterpret_cast<__ubuf__ uint8_t *>(record.GetPhyAddr()));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(table[uint64_t(slot) * 528], record, DataCopyExtParams{1, 528, 0, 0, 0});
        written = true;
    }
    PipeBarrier<PIPE_ALL>();
    MxQuant::RestoreMxOverflow(previous);
}
}  // namespace mk::operators::dsa

extern "C" __attribute__((noinline)) __aicore__ void dual_branch_rms_mx_fp8_kv_scatter_impl_v2(
    __gm__ const uint64_t *io, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (args == nullptr || lane >= lanes) {
        return;
    }
    const auto *cfg = reinterpret_cast<const __gm__ mk::operators::DualBranchParams *>(args);
    const uint32_t rows = cfg->scatter.rows;
    // Small batches (rows <= 8) keep a 1:1 mapping of 4*rows Q cores + rows KV cores; larger batches split all cores 3:1.
    const uint16_t qCores = (rows <= 8 && lanes == rows * 5) ? uint16_t(rows * 4) : uint16_t((lanes * 3) / 4);
    const uint16_t kvCores = lanes - qCores;
    if (lane < qCores && rows >= 16) {
        mk::operators::dsa::NormalizeQTiles<1>(io, cfg->qEps, rows, lane, qCores);
    } else if (lane < qCores) {
        mk::operators::dsa::NormalizeQTiles<4>(io, cfg->qEps, rows, lane, qCores);
    } else if (cfg->scatter.indexBytes == 8) {
        mk::operators::dsa::NormalizeScatter<int64_t>(io, cfg, lane - qCores, kvCores);
    } else {
        mk::operators::dsa::NormalizeScatter<int32_t>(io, cfg, lane - qCores, kvCores);
    }
}

extern "C" __global__ __aicore__ void dual_branch_rms_mx_fp8_kv_scatter()
{
    dual_branch_rms_mx_fp8_kv_scatter_impl_v2(nullptr, nullptr, 0, 0);
}
