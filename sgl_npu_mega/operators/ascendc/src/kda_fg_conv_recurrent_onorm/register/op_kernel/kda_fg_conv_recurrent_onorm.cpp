#include "../../../common/kda_common.h"
#include "../op_host/kda_fg_conv_recurrent_onorm_tiling.h"

// Ascend 950 (dav-c310) 同步态 MIX KDA 算子：
// AIC 直接从 packed [T, 3336] 跨步读取 f_a (offset 3080) 与 g_a (offset 3208)，
// 计算 per-head BF16 投影 f_b / g_b 并经 Fixpipe L0C->UB (DUAL_DST_SPLIT_N / 定向 subBlockId)
// 直通写入配对双 AIV 的 GATE / G UB 槽位，完全省去 2xSlice + 2xMatMul 共 4 个静态图节点与 HBM 落盘。
namespace mk::operators::kda_fg {

using namespace mk::operators::kda_common;

constexpr uint32_t PACKED_STRIDE = 3336;          // 3072 (qkv) + 8 (beta) + 128 (f_a) + 128 (g_a)
constexpr uint32_t FA_OFFSET = 3080;
constexpr uint32_t GA_OFFSET = 3208;

// AIC 片上固定偏移（零 TPipe）。
constexpr uint32_t kL1AOffset = 0U;          // 16 * 128 * 2B = 4 KiB
constexpr uint32_t kL1BOffset = 4096U;       // 256 * 128 * 2B = 64 KiB
constexpr uint32_t kL0AOffset = 0U;          // 16 * 64 * 2B = 2 KiB
constexpr uint32_t kL0BOffset = 0U;          // 256 * 64 * 2B = 32 KiB
constexpr uint32_t kL0COffset = 0U;          // 16 * 256 * 4B = 16 KiB

// AIC <-> 双 AIV 跨核同步 Flag（模式 4；退出前严格成对排空）。
constexpr uint8_t kSyncMode = 4;
constexpr uint16_t kFgReadyFlag = 8;
constexpr uint16_t kForgetReadyFlag = 9;
constexpr uint16_t kFgConsumedFlag = 10;
constexpr uint16_t kSecondSubcore = 16;

constexpr FixpipeConfig kCfgRowMajorUb(CO2Layout::ROW_MAJOR, true);

// AIC 与 AIV 共享的提前发遗忘门判定，防止双侧分支漂移导致跨核死锁。
__aicore__ inline bool UseEarlyForget(uint32_t width, uint32_t totalPairs)
{
    return width == 6U && (totalPairs == 16U || totalPairs == 32U || totalPairs == 64U);
}

// ---------- AIC 侧：极简原生 BF16 GEMM + Fixpipe L0C->UB 直通 ----------

// 计算 C[width, N] = A[width, 128] @ B[N, 128]^T 并直接经 Fixpipe F32->BF16 写入配对 AIV UB。
// SplitN=true 时 N=256，规避 Ascend 950 Fixpipe dualDstCtl!=0 与 F322BF16 硬件互斥，
// 背靠背定向发射两次 Fixpipe（subBlockId=0 写前 128 列，subBlockId=1 写后 128 列）；
// SplitN=false 时 N=128，顺序写入 subBlockId=0 与 subBlockId=1 的同一目标 UB 偏移。
template <bool SplitN>
__aicore__ inline void GemmToUb(
    const GlobalTensor<BF> &gmA, uint64_t aOffset,
    const GlobalTensor<BF> &gmB, uint64_t bOffset,
    uint32_t width, uint32_t ubByteOffset)
{
    if ASCEND_IS_AIC {
    constexpr uint32_t N = SplitN ? 256U : 128U;
    constexpr uint16_t nFractals = static_cast<uint16_t>(N / 16U);

    LocalTensor<BF> l1A(TPosition::A1, kL1AOffset, 16U * D);
    LocalTensor<BF> l1B(TPosition::A1, kL1BOffset, N * D);
    LocalTensor<BF> l0A(TPosition::A2, kL0AOffset, 16U * 64U);
    LocalTensor<BF> l0B(TPosition::B2, kL0BOffset, N * 64U);
    LocalTensor<float> l0C(TPosition::CO1, kL0COffset, 16U * N);
    LocalTensor<BF> ubDst(TPosition::VECCALC, ubByteOffset, W * D);

    // 1. GM -> L1 (ND -> NZ)：A 从 packed [T, 3336] 跨步搬入，B 从 [1024, 128] 连续搬入。
    Nd2NzParams aNd2Nz{};
    aNd2Nz.ndNum = 1;
    aNd2Nz.nValue = static_cast<uint16_t>(width);
    aNd2Nz.dValue = D;
    aNd2Nz.srcNdMatrixStride = 0;
    aNd2Nz.srcDValue = PACKED_STRIDE;
    aNd2Nz.dstNzC0Stride = 16;
    aNd2Nz.dstNzNStride = 1;
    aNd2Nz.dstNzMatrixStride = 0;
    DataCopy(l1A, gmA[aOffset], aNd2Nz);

    Nd2NzParams bNd2Nz{};
    bNd2Nz.ndNum = 1;
    bNd2Nz.nValue = static_cast<uint16_t>(N);
    bNd2Nz.dValue = D;
    bNd2Nz.srcNdMatrixStride = 0;
    bNd2Nz.srcDValue = D;
    bNd2Nz.dstNzC0Stride = static_cast<uint16_t>(N);
    bNd2Nz.dstNzNStride = 1;
    bNd2Nz.dstNzMatrixStride = 0;
    DataCopy(l1B, gmB[bOffset], bNd2Nz);

    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    // 2. 分两段 K=64 加载至 L0A/L0B 并执行 Mmad 累加至 FP32 L0C（每段 L0B 仅占 32 KiB）。
    LoadData2DParamsV2 loadA{};
    loadA.mStartPosition = 0;
    loadA.kStartPosition = 0;
    loadA.mStep = 1;
    loadA.kStep = 4;
    loadA.srcStride = 1;
    loadA.dstStride = 1;
    loadA.ifTranspose = false;

    LoadData2DParamsV2 loadB{};
    loadB.mStartPosition = 0;
    loadB.kStartPosition = 0;
    loadB.mStep = nFractals;
    loadB.kStep = 4;
    loadB.srcStride = nFractals;
    loadB.dstStride = nFractals;
    loadB.ifTranspose = false;

    MmadParams mmad0{};
    mmad0.m = 16;
    mmad0.n = N;
    mmad0.k = 64;
    mmad0.cmatrixInitVal = true;
    mmad0.disableGemv = true;

    LoadData(l0A, l1A, loadA);
    LoadData(l0B, l1B, loadB);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    Mmad(l0C, l0A, l0B, mmad0);
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);

    MmadParams mmad1 = mmad0;
    mmad1.cmatrixInitVal = false;
    LoadData(l0A, l1A[16U * 64U], loadA);
    LoadData(l0B, l1B[N * 64U], loadB);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    Mmad(l0C, l0A, l0B, mmad1);
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

    // 3. Fixpipe L0C (FP32) -> UB (BF16, RowMajor) 直通写入配对双 AIV。
    // 注：Ascend 950 硬件限制 dualDstCtl!=0 时禁止开启 quantPre=F322BF16，
    // 因此 SplitN 模式使用 dualDstCtl=0 背靠背定向写入 AIV0 (前 128 列) 与 AIV1 (后 128 列)。
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp{};
    fp.nSize = static_cast<uint16_t>(D);
    fp.mSize = static_cast<uint16_t>(width);
    fp.srcStride = 16;
    fp.dstStride = D;
    fp.quantPre = QuantMode_t::F322BF16;
    fp.dualDstCtl = 0U;
    if constexpr (SplitN) {
        fp.subBlockId = false;
        Fixpipe<BF, float, kCfgRowMajorUb>(ubDst, l0C, fp);
        fp.subBlockId = true;
        Fixpipe<BF, float, kCfgRowMajorUb>(ubDst, l0C[16U * D], fp);
    } else {
        fp.subBlockId = false;
        Fixpipe<BF, float, kCfgRowMajorUb>(ubDst, l0C, fp);
        fp.subBlockId = true;
        Fixpipe<BF, float, kCfgRowMajorUb>(ubDst, l0C, fp);
    }
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    }
}

__aicore__ inline void AicPublishFg()
{
    CrossCoreSetFlag<kSyncMode, PIPE_FIX>(kFgReadyFlag);
    CrossCoreSetFlag<kSyncMode, PIPE_FIX>(static_cast<uint16_t>(kFgReadyFlag + kSecondSubcore));
}

__aicore__ inline void AicWaitFgConsumed()
{
    CrossCoreWaitFlag<kSyncMode, PIPE_FIX>(kFgConsumedFlag);
    CrossCoreWaitFlag<kSyncMode, PIPE_FIX>(static_cast<uint16_t>(kFgConsumedFlag + kSecondSubcore));
}

__aicore__ inline void AivWaitFgReady()
{
    CrossCoreWaitFlag<kSyncMode, PIPE_V>(kFgReadyFlag);
}

__aicore__ inline void AivReleaseFg()
{
    CrossCoreSetFlag<kSyncMode, PIPE_V>(kFgConsumedFlag);
}

__attribute__((noinline)) __aicore__ void RunAicPhase0(
    __gm__ const uint64_t *args, const __gm__ KdaFgDirectTiling *tiling, uint16_t tileId, uint16_t tileCnt)
{
    if ASCEND_IS_AIC {
    const uint32_t width = tiling->width;
    const uint32_t totalPairs = tiling->batch * 4U;
    const bool earlyForget = UseEarlyForget(width, totalPairs);
    auto packed = Global<BF>(args, 0);
    auto fbW = Global<BF>(args, 1);
    auto gbW = Global<BF>(args, 2);

    bool launched = false;
    for (uint32_t pair = tileId; pair < totalPairs; pair += tileCnt) {
        if (launched) {
            AicWaitFgConsumed();
        }
        const uint32_t b = pair / 4U;
        const uint32_t h0 = (pair % 4U) * 2U;
        const uint64_t rowBase = static_cast<uint64_t>(b) * width * PACKED_STRIDE;
        const uint64_t wOff = static_cast<uint64_t>(h0) * D * D;
        GemmToUb<true>(packed, rowBase + FA_OFFSET, fbW, wOff, width, GATE);
        // 遗忘门先到，递推可以和输出门的投影并行。槽位仍须等两者都消费后才释放。
        if (earlyForget) {
            CrossCoreSetFlag<kSyncMode, PIPE_FIX>(kForgetReadyFlag);
            CrossCoreSetFlag<kSyncMode, PIPE_FIX>(kForgetReadyFlag + kSecondSubcore);
        }
        GemmToUb<true>(packed, rowBase + GA_OFFSET, gbW, wOff, width, G);
        AicPublishFg();
        launched = true;
    }
    if (launched) {
        AicWaitFgConsumed();
    }
    PipeBarrier<PIPE_ALL>();
    }
}

__attribute__((noinline)) __aicore__ void RunAicSplit(
    __gm__ const uint64_t *args, const __gm__ KdaFgDirectTiling *tiling, uint16_t tileId)
{
    if ASCEND_IS_AIC {
    const uint32_t width = tiling->width;
    auto packed = Global<BF>(args, 0);
    if (tiling->phase == 1U) {
        // 16 AIC + 32 AIV: 每颗 AIC 服务同一 head 的 2 条 V-slice lane。
        auto fbW = Global<BF>(args, 1);
        const uint32_t head = tileId / 2U;
        GemmToUb<false>(packed, FA_OFFSET, fbW, static_cast<uint64_t>(head) * D * D, width, GATE);
    } else {
        // phase == 2: 4 AIC + 8 AIV，每颗 AIC 服务相邻 2 个 head 的 G 投影。
        auto gbW = Global<BF>(args, 2);
        const uint32_t h0 = static_cast<uint32_t>(tileId) * 2U;
        GemmToUb<true>(packed, GA_OFFSET, gbW, static_cast<uint64_t>(h0) * D * D, width, G);
    }
    AicPublishFg();
    AicWaitFgConsumed();
    PipeBarrier<PIPE_ALL>();
    }
}

// ---------- AIV 侧：卷积 + 递推状态更新 + 门控 RMSNorm（复用 kda_common 原语） ----------

__attribute__((noinline)) __aicore__ void RunAivSplit(
    __gm__ const uint64_t *args, const __gm__ KdaFgDirectTiling *tiling, uint16_t tileId)
{
    if ASCEND_IS_AIV {
    constexpr uint32_t V = D / 4U;
    const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
    const uint32_t lane = static_cast<uint32_t>(tileId) * 2U + sub;
    const uint32_t N = tiling->width;
    const uint16_t n16 = static_cast<uint16_t>(N);
    const bool finish = (tiling->phase == 2U);
    const uint32_t head = finish ? lane : lane / 4U;
    const uint32_t v = finish ? 0U : (lane % 4U) * V;
    const uint32_t base = head * D;

    auto packed = Global<BF>(args, 0);
    auto out = Local<BF>(OUT, W * D);
    auto normed = Global<BF>(args, 16);
    auto raw = Local<BF>(RAW, 3 * (W + 3) * D);
    auto weights = Local<BF>(WEIGHTS, 12 * D);

    uint32_t b = 0, h = 0, token = 0;
    int64_t slot = -1;
    uint64_t initialOffset = 0;
    uint64_t offsets[W];
    const bool valid = DecodeTaskInitial(
        head, N, tiling->convSlots, tiling->stateSlots, tiling->temporalSlots, Global<int64_t>(args, 7), Global<uint8_t>(args, 11),
        Global<int32_t>(args, 9), Global<int32_t>(args, 10), Global<int64_t>(args, 15),
        initialOffset, b, h, token, slot, offsets);

    if (!valid) {
        AivWaitFgReady();
        AivReleaseFg();
        Duplicate(out.ReinterpretCast<uint16_t>(), uint16_t(0), N * D);
    } else {
        auto conv = Global<BF>(args, 12);
        // Six 32-row slices plus the initial state fit below RAW. No bank
        // is reused while DMA reads it. PIPE_ALL drains every store on exit.
        static_assert(7U * V * D * sizeof(float) <= RAW, "split state exceeds UB");
        auto banks = Local<float>(0, 7U * V * D);
        const uint32_t start = HistoryStart(Global<int32_t>(args, 8).GetValue(0), N);
        const uint64_t history = uint64_t(slot) * (N + 2U) * CHANNELS + base;
        if (!finish) {
            DataCopy(banks, Global<float>(args, 14)[initialOffset + v * D], V * D);
        }
        LoadSplitConvAndTaps(raw, weights, conv, packed, Global<BF>(args, 3), history, start, base, n16, PACKED_STRIDE, !finish);
        if (finish) {
            auto rawIn = Global<BF>(args, 1);
            auto g = Local<BF>(G, W * D);
            auto norm = Local<BF>(NORM, D);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(out, rawIn[base], Rows(n16, PLANE, false));
            DataCopy(norm, Global<BF>(args, 4), D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            auto convRef = Global<BF>(args, 17);
            CommitConvHistory(convRef, raw, history, N);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            // AIC 已通过 Fixpipe L0C->UB 将 g_b 写入 UB 偏移 G。
            AivWaitFgReady();
            GatedNorm(Ptr(out), Ptr(g), Ptr(norm), n16);
            AivReleaseFg();
        } else {
            auto qkv = Local<BF>(QKV, 3 * W * D);
            auto gate = Local<BF>(GATE, W * D);
            auto bias = Local<float>(BIAS, D);
            auto beta = Local<BF>(BETA, N * 16U);
            auto stateRef = Global<float>(args, 18);
            DataCopy(bias, Global<float>(args, 6)[base], D);
            DataCopyPad(beta, packed[CHANNELS],
                        DataCopyExtParams{n16, 32, (PACKED_STRIDE - 16U) * 2U, 0, 0},
                        DataCopyPadExtParams<BF>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            const float logA = Global<float>(args, 5).GetValue(head);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Convolve(Ptr(raw), Ptr(weights), Ptr(qkv), n16);
            // 等待 AIC 将 f_b 写入 GATE UB 后执行递推步进。
            AivWaitFgReady();
            if (N == 6U) {
                for (uint32_t t = 0; t < 6U; ++t) {
                    PipeBarrier<PIPE_V>();
                    Step<BF, V>(Ptr(banks[(t + 1U) * V * D]), Ptr(banks[t * V * D]), Ptr(qkv[t * D]),
                                Ptr(gate[t * D]), Ptr(beta[t * 16U + head]), Ptr(bias), logA,
                                Ptr(out[t * V]), static_cast<uint16_t>(v));
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopy(stateRef[offsets[t] + v * D], banks[(t + 1U) * V * D], V * D);
                }
                AivReleaseFg();
            } else {
                for (uint32_t t = 0; t < N; ++t) {
                    const uint32_t src = (t & 1U) * V * D;
                    const uint32_t dst = V * D - src;
                    if (t >= 2U) {
                        if (dst != 0U) {
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                        } else {
                            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    Step<BF, V>(Ptr(banks[dst]), Ptr(banks[src]), Ptr(qkv[t * D]), Ptr(gate[t * D]),
                                Ptr(beta[t * 16U + head]), Ptr(bias), logA, Ptr(out[t * V]), static_cast<uint16_t>(v));
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopy(stateRef[offsets[t] + v * D], banks[dst], V * D);
                    if (dst != 0U) {
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    } else {
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    }
                }
                AivReleaseFg();
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }
    }
    WriteSplitNormed(normed, out, base, v, n16, finish);
    }
}

__attribute__((noinline)) __aicore__ void RunAivPhase0(
    __gm__ const uint64_t *args, const __gm__ KdaFgDirectTiling *tiling, uint16_t tileId, uint16_t tileCnt)
{
    if ASCEND_IS_AIV {
    const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
    const uint32_t width = tiling->width;
    const uint16_t w16 = static_cast<uint16_t>(width);

    auto packed = Global<BF>(args, 0);
    auto taps = Global<BF>(args, 3);
    auto normIn = Global<BF>(args, 4);
    auto aLog = Global<float>(args, 5);
    auto dtBias = Global<float>(args, 6);
    auto slots = Global<int64_t>(args, 7);
    auto accepted = Global<int32_t>(args, 8);
    auto bounds = Global<int32_t>(args, 9);
    auto indices = Global<int32_t>(args, 10);
    auto invalid = Global<uint8_t>(args, 11);
    auto conv = Global<BF>(args, 12);
    auto initial = Global<float>(args, 14);
    auto sourceSlots = Global<int64_t>(args, 15);
    auto normed = Global<BF>(args, 16);
    auto convRef = Global<BF>(args, 17);
    auto stateRef = Global<float>(args, 18);

    auto banks = Local<float>(0, 2 * MATRIX);
    auto raw = Local<BF>(RAW, 3 * (W + 3) * D);
    auto weights = Local<BF>(WEIGHTS, 12 * D);
    auto qkv = Local<BF>(QKV, 3 * W * D);
    auto gate = Local<BF>(GATE, W * D);
    auto g = Local<BF>(G, W * D);
    auto out = Local<BF>(OUT, W * D);
    auto norm = Local<BF>(NORM, D);
    auto bias = Local<float>(BIAS, D);
    auto beta = Local<BF>(BETA, W * HEADS);
    auto nextBank = Local<float>(NEXT_BANK, MATRIX);

    const uint32_t totalPairs = tiling->batch * 4U;
    const bool earlyForget = UseEarlyForget(width, totalPairs);
    // 全标量状态标记（无栈数组），彻底规避编译器栈址寄存器复用问题。
    bool bankPending0 = false;
    bool bankPending1 = false;
    bool outPending = false;
    bool workPending = false;
    bool hasPrefetched = false;

    for (uint32_t pair = tileId; pair < totalPairs; pair += tileCnt) {
        const uint32_t task = pair * 2U + sub;
        uint32_t b = 0, h = 0, token = 0;
        int64_t slot = -1;
        uint64_t initialOffset = 0;
        uint64_t offsets[W];
        const bool valid = DecodeTaskInitial(
            task, width, tiling->convSlots, tiling->stateSlots, tiling->temporalSlots, slots, invalid, bounds, indices, sourceSlots,
            initialOffset, b, h, token, slot, offsets);
        const uint64_t base = uint64_t(token) * PLANE + h * D;
        const bool usePrefetched = hasPrefetched;
        hasPrefetched = false;

        if (valid) {
            if (workPending) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_S>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                workPending = false;
            }
            const uint32_t start = HistoryStart(accepted.GetValue(b), width);
            const uint64_t history = uint64_t(slot) * (width + 2U) * CHANNELS + h * D;
            if (!usePrefetched) {
                if (bankPending0) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    bankPending0 = false;
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopy(banks, initial[initialOffset], MATRIX);
            }
            LoadWaveConvAndTaps(raw, weights, conv, packed, taps, history, start, token, h, width, PACKED_STRIDE);
            DataCopy(norm, normIn, D);
            DataCopy(bias, dtBias[h * D], D);
            for (uint32_t t = 0; t < width; ++t) {
                beta.SetValue(t * HEADS + h, packed.GetValue((token + t) * PACKED_STRIDE + CHANNELS + h));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            CommitConvHistory(convRef, raw, history, width);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Convolve(Ptr(raw), Ptr(weights), Ptr(qkv), w16);
            const float logA = aLog.GetValue(h);
            if (outPending) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                outPending = false;
            }
            if (earlyForget) {
                CrossCoreWaitFlag<kSyncMode, PIPE_V>(kForgetReadyFlag);
            } else {
                AivWaitFgReady();
            }
            for (uint32_t t = 0; t < width; ++t) {
                const uint32_t srcIdx = t & 1U;
                const uint32_t dstIdx = 1U - srcIdx;
                if (t == 0U && usePrefetched) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
                if (dstIdx != 0U) {
                    if (bankPending1) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                        bankPending1 = false;
                    }
                } else {
                    if (bankPending0) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        bankPending0 = false;
                    }
                }
                PipeBarrier<PIPE_V>();
                __ubuf__ float *srcPtr = (t == 0U && usePrefetched) ? Ptr(nextBank) : Ptr(banks[srcIdx * MATRIX]);
                Step<BF>(Ptr(banks[dstIdx * MATRIX]), srcPtr, Ptr(qkv[t * D]), Ptr(gate[t * D]),
                         Ptr(beta[t * HEADS + h]), Ptr(bias), logA, Ptr(out[t * D]));
                if (t == 0U && pair + tileCnt < totalPairs) {
                    PrefetchNextState(
                        (pair + tileCnt) * 2U + sub, width, tiling->convSlots, tiling->stateSlots, tiling->temporalSlots,
                        slots, invalid, bounds, indices, sourceSlots, initial, nextBank,
                        usePrefetched, hasPrefetched);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(stateRef[offsets[t]], banks[dstIdx * MATRIX], MATRIX);
                if (dstIdx != 0U) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    bankPending1 = true;
                } else {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    bankPending0 = true;
                }
            }
            PipeBarrier<PIPE_V>();
            if (earlyForget) {
                AivWaitFgReady();
            }
            GatedNorm(Ptr(out), Ptr(g), Ptr(norm), w16);
            // GATE 与 G 已全部消费完毕，立即释放槽位让 AIC 提前预计算下一波。
            AivReleaseFg();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            workPending = true;
        } else {
            // 无效行也要消费本轮的两次通知，防止下一波误收旧标志。
            if (earlyForget) {
                CrossCoreWaitFlag<kSyncMode, PIPE_V>(kForgetReadyFlag);
            }
            AivWaitFgReady();
            AivReleaseFg();
            if (usePrefetched) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (outPending) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                outPending = false;
            }
            Duplicate(out.ReinterpretCast<uint16_t>(), uint16_t(0), width * D);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(normed[base], out, Rows(w16, PLANE, true));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        outPending = true;
    }

    DrainKdaPending(hasPrefetched, workPending, bankPending0, bankPending1, outPending);
    }
}

}  // namespace mk::operators::kda_fg

extern "C" __attribute__((noinline)) __aicore__ void kda_fg_conv_recurrent_onorm_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t tId, uint16_t tCnt)
{
    if (ios == nullptr || args == nullptr || tId >= tCnt) {
        return;
    }
    const auto *tiling = reinterpret_cast<const __gm__ mk::operators::KdaFgDirectTiling *>(args);
    const uint32_t phase = tiling->phase;
    const uint32_t batch = tiling->batch;
    const uint32_t width = tiling->width;
    const uint32_t expectedCnt =
        phase == 1U ? 16U : (phase == 2U ? 4U : (batch * 4U < 32U ? batch * 4U : 32U));
    if (phase > 2U || batch == 0U || batch > 16U || width < 2U || width > mk::operators::kda_common::W ||
        (phase != 0U && batch != 1U) || tCnt != expectedCnt) {
        return;
    }
    if (phase != 0U) {
        if ASCEND_IS_AIC {
            mk::operators::kda_fg::RunAicSplit(ios, tiling, tId);
        }
        if ASCEND_IS_AIV {
            mk::operators::kda_fg::RunAivSplit(ios, tiling, tId);
        }
    } else {
        if ASCEND_IS_AIC {
            mk::operators::kda_fg::RunAicPhase0(ios, tiling, tId, tCnt);
        }
        if ASCEND_IS_AIV {
            mk::operators::kda_fg::RunAivPhase0(ios, tiling, tId, tCnt);
        }
    }
}

extern "C" __global__ __aicore__ void kda_fg_conv_recurrent_onorm()
{
    kda_fg_conv_recurrent_onorm_impl_v2(nullptr, nullptr, 0, 0);
}
