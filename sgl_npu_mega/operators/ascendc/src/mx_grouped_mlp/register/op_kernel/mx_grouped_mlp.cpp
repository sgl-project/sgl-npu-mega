#include "pk_kernel.h"
#include "blaze/gemm/block/block_mmad_qgmm_mx.h"
#include "../../../common/mx_quant.h"

namespace {
namespace te = asc::te;
using ND = te::nd_ext_layout_ptn;
using Policy = Blaze::Gemm::GroupedMatmulWithScaleMx<0, false, Blaze::Gemm::KernelGroupedMmadWithScaleMx>;
using DotW2 = Blaze::Gemm::Block::BlockMmad<Policy, fp8_e4m3fn_t, ND, fp8_e4m3fn_t, te::zn_layout_ptn, bfloat16_t, ND, float, ND>;

struct MxGroupedMlpArgs {
    uint32_t sparse;
    uint32_t numExperts;
    uint32_t rows;
};

// 通用路由专家几何常量：W13 (4096 -> 512) -> ClippedSwiGLU(10.0)+MXFP8 (256) -> W2 (256 -> 4096)。
constexpr int64_t kBM = 32;
constexpr int64_t kW13K = 4096;
constexpr int64_t kW13N = 512;
constexpr int64_t kHalfN = 256;
constexpr int64_t kW13ScaleK = kW13K / 32;  // 128

constexpr int64_t kW2K = 256;
constexpr int64_t kW2N = 4096;
constexpr int64_t kW2BN = 512;
constexpr int64_t kW2ScaleK = kW2K / 32;    // 8

// 双槽 UB 布局（每 AIV 子核，总占用 73.5 KiB << 248 KiB）：
// 每次 W13 单发 BN=512 直出 [copyRows, 512] FP32 到双 AIV 槽内（每行前 256 列 Gate、后 256 列 Up）。
constexpr uint32_t kSlotBytes = 16U * kW13N * sizeof(float);       // 32768 B
constexpr uint32_t kHalfSlotBytes = kSlotBytes / 2U;               // 16384 B
constexpr uint32_t kUbQBase = 2U * kSlotBytes;                     // 65536 B
constexpr uint32_t kUbQStride = 16U * kHalfN;                      // 4096 B
constexpr uint32_t kUbSBase = kUbQBase + 2U * kUbQStride;          // 73728 B
constexpr uint32_t kUbSStride = 16U * 32U;                         // 512 B
constexpr uint32_t kUbTmpBase = kUbSBase + 2U * kUbSStride;        // 74752 B

// AIC <-> 配对双 AIV 跨核同步 Flag（mode=4，与运行时 mode=2 物理隔离，退出前严格排空）。
constexpr uint8_t kSyncMode = 4;
constexpr uint16_t kW13ReadyFlag = 8;
constexpr uint16_t kW13ConsumedFlag = 10;
constexpr uint16_t kPrefixAivDoneFlag = 12;
constexpr uint16_t kTailAivDoneFlag = 13;
constexpr uint16_t kSecondSubcore = 16;

// 全 64 AIV 硬件栅栏 Flag（mode=0，避开运行时保留的 11..14）。
constexpr uint16_t kAivW1AllFlag = 5;
constexpr uint16_t kAivW2PartFlag = 6;
constexpr uint16_t kAivW2ReadyAllFlag = 7;

// 尾波展宽（P=4/P=2）隔离缩放暂存区：最多 32 个尾波行 × 4 分片 × 32B = 4096 B，后接 256 B 连续尾波缩放区 wsS2。
constexpr uint64_t kWsSPartBytes = 32ULL * 4ULL * 32ULL;           // 4096 B

struct TileTask {
    int64_t expert;
    int64_t row;
    int64_t r;
};

// 288 个专家、最多 1024 行。每个非空专家先占一个任务，每增加一个任务至少再消耗 32 行。
// 全图至多 288 + 31 个任务，按 32 核轮转，每核最多 10 项，仅在当前 AIC 调用内有效。
struct DensePlan {
    uint32_t entries[10];

    __aicore__ inline void Save(uint32_t i, const TileTask &task)
    {
        entries[i] = (static_cast<uint32_t>(task.expert) << 16) |
                     (static_cast<uint32_t>(task.row) << 6) | static_cast<uint32_t>(task.r);
    }

    __aicore__ inline TileTask Load(uint32_t i) const
    {
        const uint32_t code = entries[i];
        return {code >> 16, (code >> 6) & 1023U, code & 63U};
    }
};

// 确定性每核路由任务迭代器：AIC（Phase 1 / Phase 2）与配对双 AIV 枚举完全一致的任务序列，零跨核通信与全局栅栏。
template <bool Sparse>
struct TaskIter {
    const __gm__ int64_t *counts;
    uint32_t tileId;
    uint32_t numExperts;
    uint32_t maxRows;
    int limit;
    int j;
    int scanned;
    int64_t row;
    uint32_t todo;
    int64_t curExpert;
    int64_t curRowBase;
    int64_t curM;
    uint32_t curTasks;
    bool inExpert;
    bool done;

    __aicore__ inline TaskIter(const __gm__ int64_t *cnt, uint32_t tid, uint32_t experts, uint32_t rows)
        : counts(cnt), tileId(tid), numExperts(experts), maxRows(rows),
          limit(Sparse ? static_cast<int>(rows < experts ? rows : experts) : static_cast<int>(experts)),
          j(Sparse ? static_cast<int>(tid) : 0),
          scanned(0), row(0), todo(Sparse ? 0U : tid),
          curExpert(0), curRowBase(0), curM(0), curTasks(0), inExpert(false), done(false) {}

    __aicore__ inline bool Next(TileTask &out)
    {
        if (done) {
            return false;
        }
        while (true) {
            if (inExpert) {
                if (todo < curTasks) {
                    const int64_t offset = static_cast<int64_t>(todo) * kBM;
                    const int64_t r = (curM - offset > kBM) ? kBM : (curM - offset);
                    out = {curExpert, curRowBase + offset, r};
                    todo += Sparse ? 1U : 32U;
                    return true;
                }
                inExpert = false;
                if constexpr (Sparse) {
                    todo = 0U;
                    j += 32;
                } else {
                    todo -= curTasks;
                    row += curM;
                    ++j;
                }
            }
            if (j >= limit) {
                done = true;
                return false;
            }
            const int64_t m = counts[Sparse ? 2 * j + 1 : j];
            if (m < 0) {
                done = true;
                return false;
            }
            if (m == 0) {
                if constexpr (Sparse) {
                    done = true;
                    return false;
                }
                ++j;
                continue;
            }
            if constexpr (Sparse) {
                for (; scanned < j; ++scanned) {
                    const int64_t prevM = counts[2 * scanned + 1];
                    if (prevM <= 0 || row > static_cast<int64_t>(maxRows) - prevM) {
                        done = true;
                        return false;
                    }
                    row += prevM;
                }
            }
            const int64_t e64 = Sparse ? counts[2 * j] : static_cast<int64_t>(j);
            if (e64 < 0 || e64 >= static_cast<int64_t>(numExperts) ||
                row < 0 || m > static_cast<int64_t>(maxRows) - row) {
                done = true;
                return false;
            }
            curExpert = e64;
            curRowBase = row;
            curM = m;
            curTasks = static_cast<uint32_t>((m + kBM - 1) / kBM);
            inExpert = true;
        }
    }
};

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

__aicore__ inline void PublishW13(uint16_t slot)
{
    if (slot == 0U) {
        AscendC::CrossCoreSetFlag<kSyncMode, PIPE_FIX>(kW13ReadyFlag);
        AscendC::CrossCoreSetFlag<kSyncMode, PIPE_FIX>(static_cast<uint16_t>(kW13ReadyFlag + kSecondSubcore));
    } else {
        AscendC::CrossCoreSetFlag<kSyncMode, PIPE_FIX>(static_cast<uint16_t>(kW13ReadyFlag + 1U));
        AscendC::CrossCoreSetFlag<kSyncMode, PIPE_FIX>(static_cast<uint16_t>(kW13ReadyFlag + 1U + kSecondSubcore));
    }
}

__aicore__ inline void WaitW13Consumed(uint16_t slot)
{
    if (slot == 0U) {
        AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_FIX>(kW13ConsumedFlag);
        AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_FIX>(static_cast<uint16_t>(kW13ConsumedFlag + kSecondSubcore));
    } else {
        AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_FIX>(static_cast<uint16_t>(kW13ConsumedFlag + 1U));
        AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_FIX>(static_cast<uint16_t>(kW13ConsumedFlag + 1U + kSecondSubcore));
    }
}

__aicore__ inline void WaitAivFlagBoth(uint16_t flag)
{
    AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_MTE2>(flag);
    AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_MTE2>(static_cast<uint16_t>(flag + kSecondSubcore));
}

__aicore__ inline void WaitW13Ready(uint16_t slot)
{
    if (slot == 0U) {
        AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_V>(kW13ReadyFlag);
    } else {
        AscendC::CrossCoreWaitFlag<kSyncMode, PIPE_V>(static_cast<uint16_t>(kW13ReadyFlag + 1U));
    }
}

__aicore__ inline void ReleaseW13(uint16_t slot)
{
    if (slot == 0U) {
        AscendC::CrossCoreSetFlag<kSyncMode, PIPE_V>(kW13ConsumedFlag);
    } else {
        AscendC::CrossCoreSetFlag<kSyncMode, PIPE_V>(static_cast<uint16_t>(kW13ConsumedFlag + 1U));
    }
}

// 通用 W13（Dense 6-stage 分块 A / Sparse 全载 A 4-stage）/ 常驻激活 3-stage W2 显式预取投影模板（0-ULP 同源）。
template <bool Gate, bool WaitTailAiv = !Gate, bool ToggleLayout = true, bool FullA = false>
__aicore__ inline void Pipe6Projection(const __gm__ uint64_t *args, const TileTask &task,
                                       uint32_t slot, uint32_t maxRows, bool direct = false)
{
    using namespace AscendC;
    using Q = fp8_e4m3fn_t;
    using S = fp8_e8m0_t;
    using NZ = te::nz_layout_ptn;
    using ZN = te::zn_layout_ptn;
    using ZZ = te::zz_layout_ptn;
    using NN = te::nn_layout_ptn;
    constexpr bool UseFullA = Gate && FullA;
    constexpr int64_t K = Gate ? kW13K : kW2K;
    constexpr int64_t N = Gate ? kW13N : kW2N;
    constexpr int64_t BlockN = kW2BN;
    constexpr int64_t Step = Gate ? 128 : K;
    constexpr int64_t Depth = Gate ? (UseFullA ? 4 : 6) : 3;
    constexpr int64_t Tiles = Gate ? K / Step : N / BlockN;
    constexpr int64_t Sub = 64;
    constexpr int64_t Scale = K / 32;
    constexpr int64_t ActBytes = kBM * Step;
    constexpr int64_t WeightBytes = Depth * Step * BlockN;
    constexpr int64_t ScaleA = Gate ? ((UseFullA ? kBM * K : Depth * ActBytes) + WeightBytes) : ActBytes;
    constexpr int64_t ScaleB = ScaleA + (Gate ? kBM * Scale : ActBytes);
    constexpr int64_t Weight = Gate ? (UseFullA ? kBM * K : Depth * ActBytes) : ScaleB + Scale * N;
    constexpr int64_t TotalBytes = Gate ? ScaleB + Scale * N : Weight + WeightBytes;
    static_assert(TotalBytes <= TOTAL_L1_SIZE);
    static_assert(ScaleB - ScaleA >= kBM * Scale);
    static_assert(Step % (2 * Sub) == 0 && Sub * BlockN <= 32768);
    static_assert(kBM * BlockN * sizeof(float) <= TOTAL_L0C_SIZE / 2);
    static_assert(Gate ? (K % Step == 0 && N == BlockN) : N % BlockN == 0);
    static_assert(Depth <= 8 && Depth <= Tiles);

    const int64_t m = task.r;
    const uint64_t x = Gate ? args[0] : args[8];
    const uint64_t sx = Gate ? args[1] : args[8] + static_cast<uint64_t>(maxRows) * kW2K;
    auto a = GmMatrix<ND, 32, Q>(x, task.row * K, m, K);
    auto sa = GmMatrix<te::scalea_nd_layout_ptn, 2, S>(sx, task.row * Scale, m, Scale);
    auto b = GmMatrix<ZN, 32, Q>(args[Gate ? 2 : 4], task.expert * N * K, K, N);
    auto sb = GmMatrix<te::scaleb_dn_layout_ptn, 2, S>(args[Gate ? 3 : 5], task.expert * N * Scale, Scale, N);
    b.set_l2_cache_hint(te::cache_mode::disable);
    sb.set_l2_cache_hint(te::cache_mode::disable);
    constexpr auto load = te::make_copy(te::copy_gm_to_l1{});
    constexpr auto cube = te::make_mmad(te::mmad_operation{}, Blaze::Gemm::Tile::MmadTraitMX{});
    auto as = LocalMatrix<ZZ, 2, te::location::l1, S>(ScaleA, m, Scale);
    auto bs = LocalMatrix<NN, 2, te::location::l1, S>(ScaleB, Scale, N);
    if constexpr (ToggleLayout) {
        SetMMLayoutTransform(true);
    }
    if constexpr (Gate) {
        if constexpr (UseFullA) {
            auto allx = LocalMatrix<NZ, 32, te::location::l1, Q>(0, m, K);
            te::copy(load, allx, a);
        }
        te::copy(load, as, sa);
        te::copy(load, bs, sb);
    } else {
        // W2 权重缩放与首块权重不依赖 AIV 量化输出，提前预取隐藏 AIV 激活量化延迟。
        te::copy(load, bs, sb);
        if constexpr (WaitTailAiv) {
            auto firstW = LocalMatrix<ZN, 32, te::location::l1, Q>(Weight, Step, BlockN);
            te::copy(load, firstW, b.slice(te::make_coord(int64_t(0), int64_t(0)), te::make_shape(Step, BlockN)));
            WaitAivFlagBoth(kTailAivDoneFlag);
        }
        static_assert(ScaleA == 8192 && ScaleB == 16384);
        if (!direct || m != 1) {
            te::copy(load, as, sa);
        }
        if (!direct) {
            auto act = LocalMatrix<NZ, 32, te::location::l1, Q>(0, m, K);
            te::copy(load, act, a);
        }
    }

    auto prefetch = [&](int64_t i, int lane) __aicore__ {
        if constexpr (Gate && !UseFullA) {
            auto act = LocalMatrix<NZ, 32, te::location::l1, Q>(lane * ActBytes, m, Step);
            te::copy(load, act, a.slice(te::make_coord(0, i * Step), te::make_shape(m, Step)));
        }
        auto wt = LocalMatrix<ZN, 32, te::location::l1, Q>(Weight + lane * Step * BlockN, Step, BlockN);
        te::copy(load, wt, b.slice(te::make_coord(Gate ? i * Step : 0, Gate ? 0 : i * BlockN),
                                   te::make_shape(Step, BlockN)));
        SetFlag<HardEvent::MTE2_MTE1>(lane);
    };
    constexpr bool EarlyB = !Gate && WaitTailAiv;
    if constexpr (EarlyB) {
        SetFlag<HardEvent::MTE2_MTE1>(0);
    }
    for (int i = EarlyB ? 1 : 0; i < Depth; ++i) {
        prefetch(i, i);
    }
    const int64_t copyRows = Gate ? ((m + 1) & ~int64_t(1)) : m;
    for (int64_t i = 0; i < Tiles; ++i) {
        const int lane = i % Depth;
        const int64_t col = Gate ? 0 : i * BlockN;
        const uint64_t offset = (Gate ? slot : (i & 1)) * (TOTAL_L0C_SIZE / 2);
        auto acc = LocalMatrix<NZ, 16, te::location::l0c, float>(offset, copyRows, BlockN);
        WaitFlag<HardEvent::MTE2_MTE1>(lane);
        auto wt = LocalMatrix<ZN, 32, te::location::l1, Q>(Weight + lane * Step * BlockN, Step, BlockN);
        auto act = LocalMatrix<NZ, 32, te::location::l1, Q>((Gate && !UseFullA) ? lane * ActBytes : 0, m, UseFullA || !Gate ? K : Step);
        for (int64_t j = 0; j < Step; j += Sub) {
            const int64_t k = Gate ? i * Step + j : j;
            const int bank = (j / Sub) & 1;
            if (i > 0 || j >= 2 * Sub) {
                WaitFlag<HardEvent::M_MTE1>(bank);
            }
            auto xa = LocalMatrix<NZ, 32, te::location::l0a, Q>(32768 * bank, m, Sub);
            auto wb = LocalMatrix<ZN, 32, te::location::l0b, Q>(32768 * bank, Sub, BlockN);
            auto xs = LocalMatrix<ZZ, 2, te::location::l0scalea, S>(2048 * bank, m, Sub / 32);
            auto ws = LocalMatrix<NN, 2, te::location::l0scaleb, S>(2048 * bank, Sub / 32, BlockN);
            te::copy(te::make_copy(te::copy_l1_to_l0a{}), xa,
                     act.slice(te::make_coord(0, (UseFullA || !Gate) ? k : j), te::make_shape(m, Sub)));
            te::copy(te::make_copy(te::copy_l1_to_l0scalea{}), xs,
                     as.slice(te::make_coord(0, k / 32), te::make_shape(m, Sub / 32)));
            te::copy(te::make_copy(te::copy_l1_to_l0b{}), wb,
                     wt.slice(te::make_coord(j, 0), te::make_shape(Sub, BlockN)));
            te::copy(te::make_copy(te::copy_l1_to_l0scaleb{}), ws,
                     bs.slice(te::make_coord(k / 32, col), te::make_shape(Sub / 32, BlockN)));
            SetFlag<HardEvent::MTE1_M>(bank);
            if (j + Sub == Step && i + Depth < Tiles) {
                SetFlag<HardEvent::MTE1_MTE2>(lane);
                WaitFlag<HardEvent::MTE1_MTE2>(lane);
                prefetch(i + Depth, lane);
            }
            WaitFlag<HardEvent::MTE1_M>(bank);
            auto mode = k + Sub == K ? te::unit_flag_mode::enable_update : te::unit_flag_mode::enable_keep;
            te::mmad_params mp{static_cast<uint16_t>(m), BlockN, Sub, mode, k == 0};
            te::mmad(cube.with(mp), acc, xa, wb);
            SetFlag<HardEvent::M_MTE1>(bank);
        }
        if constexpr (Gate) {
            if (i + 1 == Tiles) {
                constexpr auto fix = te::make_copy(te::copy_l0c_to_ub{}, Blaze::Gemm::Tile::CopyL0C2UBTraitMixSplitM{});
                auto out = LocalMatrix<ND, 8, te::location::ub, float>(slot * kSlotBytes, copyRows, BlockN);
                te::copy(fix.with(te::l0c_to_ub_params(te::unit_flag_mode::enable_update)), out, acc);
            }
        } else {
            constexpr auto fix = te::make_copy(te::copy_l0c_to_gm{});
            auto c = GmMatrix<ND, 16, bfloat16_t>(args[7], task.row * N, m, N);
            auto out = c.slice(te::make_coord(0, col), te::make_shape(m, BlockN));
            te::copy(fix.with(te::l0c_to_gm_params(te::unit_flag_mode::enable_update)), out, acc);
        }
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    if constexpr (ToggleLayout) {
        SetMMLayoutTransform(false);
    }
}

// Phase 1：复用 Pipe6Projection 6-Stage W13 流水直出 UB 到双 AIV，返回本核任务总数（UsePlan=true 时同步记录 DensePlan）。
template <bool Sparse, bool UsePlan = false>
__attribute__((noinline)) __aicore__ uint32_t RunAicPhase1(
    const __gm__ uint64_t *args, uint32_t tileId, uint32_t numExperts, uint32_t maxRows,
    DensePlan *plan = nullptr)
{
    if ASCEND_IS_AIC {
        auto *counts = reinterpret_cast<const __gm__ int64_t *>(args[6]);
        AscendC::SetMMLayoutTransform(true);
        TaskIter<Sparse> iter(counts, tileId, numExperts, maxRows);
        TileTask task{};
        uint32_t item = 0U;
        while (iter.Next(task)) {
            const uint16_t slot = static_cast<uint16_t>(item & 1U);
            if (item >= 2U) {
                WaitW13Consumed(slot);
            }
            // 仅 Sparse 48-route 路径使用全载 A 4-stage，Dense (BS=8 384 routes) 保持 6-stage 分块 A 流水。
            Pipe6Projection<true, false, false, Sparse>(args, task, slot, maxRows);
            if constexpr (UsePlan) {
                plan->Save(item, task);
            }
            PublishW13(slot);
            ++item;
        }
        AscendC::SetMMLayoutTransform(false);
        return item;
    }
    return 0U;
}

// Phase 2：零 32 核全局 Barrier 单核自闭环 W2，复用 Pipe6Projection 常驻激活 3-Stage 流水。
template <bool Sparse, bool UsePlan = false>
__attribute__((noinline)) __aicore__ void RunAicPhase2Local(
    const __gm__ uint64_t *args, uint32_t tileId, uint32_t numExperts, uint32_t maxRows,
    uint32_t totalItems, const DensePlan *plan = nullptr)
{
    if ASCEND_IS_AIC {
        if (totalItems == 0U) {
            WaitAivFlagBoth(kTailAivDoneFlag);
            return;
        }
        if (totalItems >= 2U) {
            WaitAivFlagBoth(kPrefixAivDoneFlag);
        } else {
            WaitAivFlagBoth(kTailAivDoneFlag);
        }
        AscendC::SetMMLayoutTransform(true);
        auto emit = [&](uint32_t idx, const TileTask &task) __aicore__ {
            if (totalItems >= 2U && idx == totalItems - 1U) {
                WaitAivFlagBoth(kTailAivDoneFlag);
            }
            Pipe6Projection<false, false, false>(args, task, 0U, maxRows);
            if (idx + 1U < totalItems) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
            }
        };
        if constexpr (UsePlan) {
            for (uint32_t idx = 0U; idx < totalItems; ++idx) {
                emit(idx, plan->Load(idx));
            }
        } else {
            auto *counts = reinterpret_cast<const __gm__ int64_t *>(args[6]);
            TaskIter<Sparse> iter(counts, tileId, numExperts, maxRows);
            TileTask task{};
            uint32_t idx = 0U;
            while (iter.Next(task)) {
                emit(idx++, task);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetMMLayoutTransform(false);
        if (totalItems > 0U) {
            WaitW13Consumed(0U);
        }
        if (totalItems > 1U) {
            WaitW13Consumed(1U);
        }
    }
}

// 逐位对齐 W13 BF16 输出与 ClippedSwiGLU(limit=10.0) 语义，支持整行 (256) 与尾波展宽分片 (64/128)。
template <uint32_t C>
__simd_vf__ inline void ActivateSlice(__ubuf__ float *gatePtr, __ubuf__ float *upPtr, __ubuf__ MxQuant::BF *dst)
{
    using namespace MxQuant;
    static_assert(C == 64U || C == 128U || C == 256U);
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    constexpr uint16_t kIters = static_cast<uint16_t>(C / 64U);
    for (uint16_t i = 0; i < kIters; ++i) {
        B rounded;
        F gate, up, tmp;
        Reg::LoadAlign(gate, gatePtr + i * 64);
        Reg::LoadAlign(up, upPtr + i * 64);
        Reg::Cast<BF, float, ToBF>(rounded, gate, mask);
        Reg::Cast<float, BF, Even>(gate, rounded, mask);
        Reg::Cast<BF, float, ToBF>(rounded, up, mask);
        Reg::Cast<float, BF, Even>(up, rounded, mask);
        Reg::Mins(gate, gate, 10.0f, mask);
        Reg::Maxs(up, up, -10.0f, mask);
        Reg::Mins(up, up, 10.0f, mask);
        Reg::Muls(tmp, gate, -1.0f, mask);
        Reg::Exp(tmp, tmp, mask);
        Reg::Adds(tmp, tmp, 1.0f, mask);
        Reg::Div(tmp, gate, tmp, mask);
        Reg::Mul(tmp, tmp, up, mask);
        Reg::Cast<BF, float, ToBF>(rounded, tmp, mask);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(dst + i * 64, rounded, mask);
    }
}

__simd_vf__ inline void QuantizeRow(__ubuf__ MxQuant::BF *src, __ubuf__ uint8_t *q, __ubuf__ uint8_t *s)
{
    using namespace MxQuant;
    B even, odd;
    U peak, scale, inverse;
    Groups(src, even, odd, peak);
    Ocp(peak, scale, inverse);
    Emit(even, odd, scale, inverse, q, s);
}

__aicore__ inline void DrainAivMte3(bool &p0, bool &p1)
{
    if (p0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        p0 = false;
    }
    if (p1) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        p1 = false;
    }
}

__simd_vf__ inline void PackSingletonScales(__ubuf__ uint16_t *src, __ubuf__ uint16_t *dst)
{
    using namespace AscendC::MicroAPI;
    RegTensor<uint16_t> x, index, result;
    RegTensor<int16_t> lane;
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t count = 64U;
    auto first64 = UpdateMask<uint16_t>(count);
    LoadAlign(x, src);
    Arange(lane, int16_t(0));
    ShiftRights(index, reinterpret_cast<RegTensor<uint16_t> &>(lane), int16_t(4), all);
    Gather(result, x, index);
    StoreAlign(dst, result, first64);
}

__aicore__ inline void ProcessAivTask(
    uint16_t slot, uint32_t sub, const TileTask &task,
    AscendC::GlobalTensor<uint8_t> &wsQ, AscendC::GlobalTensor<uint8_t> &wsS,
    AscendC::LocalTensor<uint8_t> &ubQ0, AscendC::LocalTensor<uint8_t> &ubQ1,
    AscendC::LocalTensor<uint8_t> &ubS0, AscendC::LocalTensor<uint8_t> &ubS1,
    __ubuf__ bfloat16_t *tmpPtr,
    __ubuf__ uint8_t *qPtrs0, __ubuf__ uint8_t *qPtrs1,
    __ubuf__ uint8_t *sPtrs0, __ubuf__ uint8_t *sPtrs1,
    bool &p0, bool &p1, bool direct = false)
{
    using namespace AscendC;
    WaitW13Ready(slot);
    const int64_t halfM = (task.r + 1) / 2;
    const int64_t localM = (sub == 0U) ? halfM : (task.r - halfM);
    const int64_t mOff = static_cast<int64_t>(sub) * halfM;
    if (localM > 0) {
        if (slot == 0U && p0) {
            WaitFlag<HardEvent::MTE3_V>(0);
            p0 = false;
        } else if (slot == 1U && p1) {
            WaitFlag<HardEvent::MTE3_V>(1);
            p1 = false;
        }
        LocalTensor<float> ubSlot(TPosition::VECCALC, static_cast<uint32_t>(slot) * kSlotBytes, 16 * kW13N);
        auto *slotBase = reinterpret_cast<__ubuf__ float *>(ubSlot.GetPhyAddr());
        auto *qBase = (slot == 0U) ? qPtrs0 : qPtrs1;
        auto *sBase = (slot == 0U) ? sPtrs0 : sPtrs1;
        for (int64_t i = 0; i < localM; ++i) {
            ActivateSlice<256U>(slotBase + i * kW13N, slotBase + i * kW13N + kHalfN, tmpPtr);
            PipeBarrier<PIPE_V>();
            QuantizeRow(tmpPtr, qBase + i * kHalfN, sBase + i * 32);
            PipeBarrier<PIPE_V>();
        }
    }
    ReleaseW13(slot);
    if (localM > 0) {
        const int64_t dstRow = task.row + mOff;
        if (slot == 0U) {
            if (direct && task.r == 1) {
                PackSingletonScales(reinterpret_cast<__ubuf__ uint16_t *>(sPtrs0),
                                    reinterpret_cast<__ubuf__ uint16_t *>(sPtrs1));
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            if (direct) {
                for (int64_t i = 0; i < localM; ++i) {
                    auto *ptr = reinterpret_cast<__cbuf__ void *>(static_cast<uint64_t>(mOff + i) * 32U);
                    asc_copy_ub2l1(ptr, reinterpret_cast<__ubuf__ void *>(qPtrs0 + i * 256), 8, 1, 0, 15);
                }
            } else {
                DataCopy(wsQ[dstRow * kW2K], ubQ0, static_cast<uint32_t>(localM * kW2K));
            }
            if (direct && task.r == 1) {
                asc_copy_ub2l1(reinterpret_cast<__cbuf__ void *>(8192ULL),
                               reinterpret_cast<__ubuf__ void *>(sPtrs1), 1, 4, 0, 0);
            } else {
                DataCopyPad(wsS[dstRow * 8], ubS0, DataCopyExtParams{static_cast<uint16_t>(localM), 8, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE3_V>(0);
            p0 = true;
        } else {
            SetFlag<HardEvent::V_MTE3>(1);
            WaitFlag<HardEvent::V_MTE3>(1);
            DataCopy(wsQ[dstRow * kW2K], ubQ1, static_cast<uint32_t>(localM * kW2K));
            DataCopyPad(wsS[dstRow * 8], ubS1, DataCopyExtParams{static_cast<uint16_t>(localM), 8, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(1);
            p1 = true;
        }
    }
}

template <bool Sparse>
__attribute__((noinline)) __aicore__ void RunAiv(
    const __gm__ uint64_t *args, uint32_t tileId, uint32_t numExperts, uint32_t maxRows)
{
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
        const int64_t prevCtrl = MxQuant::EnableMxSaturation();

        const uint64_t wsBase = args[8];
        GlobalTensor<uint8_t> wsQ, wsS;
        wsQ.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(wsBase));
        wsS.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(wsBase + static_cast<uint64_t>(maxRows) * static_cast<uint64_t>(kW2K)));

        LocalTensor<uint8_t> ubQ0(TPosition::VECCALC, kUbQBase, kUbQStride);
        LocalTensor<uint8_t> ubQ1(TPosition::VECCALC, kUbQBase + kUbQStride, kUbQStride);
        LocalTensor<uint8_t> ubS0(TPosition::VECCALC, kUbSBase, kUbSStride);
        LocalTensor<uint8_t> ubS1(TPosition::VECCALC, kUbSBase + kUbSStride, kUbSStride);
        LocalTensor<bfloat16_t> ubTmp(TPosition::VECCALC, kUbTmpBase, kHalfN);
        auto *tmpPtr = reinterpret_cast<__ubuf__ bfloat16_t *>(ubTmp.GetPhyAddr());
        auto *qPtrs0 = reinterpret_cast<__ubuf__ uint8_t *>(ubQ0.GetPhyAddr());
        auto *qPtrs1 = reinterpret_cast<__ubuf__ uint8_t *>(ubQ1.GetPhyAddr());
        auto *sPtrs0 = reinterpret_cast<__ubuf__ uint8_t *>(ubS0.GetPhyAddr());
        auto *sPtrs1 = reinterpret_cast<__ubuf__ uint8_t *>(ubS1.GetPhyAddr());

        auto *counts = reinterpret_cast<const __gm__ int64_t *>(args[6]);
        TaskIter<Sparse> iter(counts, tileId, numExperts, maxRows);
        TileTask curTask{}, nextTask{};
        bool hasCur = iter.Next(curTask);
        uint32_t item = 0U;
        bool mte3Pending0 = false;
        bool mte3Pending1 = false;

        while (hasCur) {
            const bool hasNext = iter.Next(nextTask);
            if (!hasNext && item >= 1U) {
                DrainAivMte3(mte3Pending0, mte3Pending1);
                PipeBarrier<PIPE_ALL>();
                dsb(DSB_ALL);
                CrossCoreSetFlag<kSyncMode, PIPE_MTE3>(kPrefixAivDoneFlag);
            }
            ProcessAivTask(static_cast<uint16_t>(item & 1U), sub, curTask,
                           wsQ, wsS, ubQ0, ubQ1, ubS0, ubS1, tmpPtr,
                           qPtrs0, qPtrs1, sPtrs0, sPtrs1, mte3Pending0, mte3Pending1);
            curTask = nextTask;
            hasCur = hasNext;
            ++item;
        }

        DrainAivMte3(mte3Pending0, mte3Pending1);
        PipeBarrier<PIPE_ALL>();
        dsb(DSB_ALL);
        CrossCoreSetFlag<kSyncMode, PIPE_MTE3>(kTailAivDoneFlag);
        MxQuant::RestoreMxOverflow(prevCtrl);
    }
}

#ifndef MK_MLP_DENSE_PLAN
// 稀疏两波展宽路由表（活跃专家数 33 <= U <= 64 且总行数 40 <= rows <= 64，每专家必满足 1 <= m <= 32 仅 1 个 M-tile）：
// - 1 <= R <= 8  (U=33..40): P=4 (C=64, BK=256, KL=1024) 尾波 W13 列展宽 + 加权 W1-W2 + 均分 W2-W2；
// - 9 <= R <= 13 (U=41..45): P=2 (C=128, BK=256, KL=512) 尾波 W13 列展宽 + 加权 W1-W2 + 均分 W2-W2；
// - 14 <= R <= 32 (U=46..64): P=1 单发 BN=512（复用 Wave 1 DotW13，零 wsSPart、零第 3 栅栏）+ 联合加权 W2。
struct TailPlan {
    uint32_t u;
    uint32_t totalRows;
    uint32_t w2RowStart;
    // 压缩编码：[31:14] expert (<=262143), [13:7] rowBase (<=63), [6:0] rowCnt (<=32)。
    uint32_t entries[64];

    __aicore__ inline TileTask Load(uint32_t idx) const
    {
        const uint32_t code = entries[idx];
        return {static_cast<int64_t>(code >> 14),
                static_cast<int64_t>((code >> 7) & 0x7fU),
                static_cast<int64_t>(code & 0x7fU)};
    }
};

__aicore__ inline uint32_t SelectWave2Split(uint32_t r)
{
    if (r <= 8U) {
        return 4U;
    }
    if (r <= 13U) {
        return 2U;
    }
    return 1U;
}

__aicore__ inline bool ScanSparseTail(
    const __gm__ int64_t *counts, uint32_t numExperts, uint32_t maxRows, TailPlan &plan)
{
    if (maxRows < 40U || maxRows > 64U || (maxRows & 7U) != 0U || numExperts <= 32U || numExperts > 262143U) {
        return false;
    }
    const uint32_t limit = (maxRows < numExperts) ? maxRows : numExperts;
    int64_t row = 0;
    uint32_t u = 0U;
    for (uint32_t j = 0U; j < limit; ++j) {
        const int64_t m = counts[2U * j + 1U];
        if (m == 0) {
            break;
        }
        if (m < 0) {
            return false;
        }
        const int64_t e = counts[2U * j];
        if (e < 0 || e >= static_cast<int64_t>(numExperts) || m > static_cast<int64_t>(maxRows) - row) {
            return false;
        }
        plan.entries[j] = (static_cast<uint32_t>(e) << 14) |
                          (static_cast<uint32_t>(row) << 7) |
                          static_cast<uint32_t>(m);
        row += m;
        u = j + 1U;
    }
    if (u <= 32U) {
        return false;
    }
    plan.u = u;
    plan.totalRows = static_cast<uint32_t>(row);
    plan.w2RowStart = (plan.entries[32] >> 7) & 0x7fU;
    return true;
}

// 尾波展宽 Wave 2 W13 显式全载 A + 4-Stage 大 Sub (256) 双路 Gate/Up 流水（复用 L0A/L0ScaleA，双 L0C 槽直出 UB）。
template <int64_t C, int64_t Step, int64_t Sub, int Depth>
__aicore__ inline void RunWave2W13SliceExplicit(
    const __gm__ uint64_t *args, const TileTask &task, int64_t cStart)
{
    using namespace AscendC;
    using Q = fp8_e4m3fn_t;
    using S = fp8_e8m0_t;
    using NZ = te::nz_layout_ptn;
    using ZN = te::zn_layout_ptn;
    using ZZ = te::zz_layout_ptn;
    using NN = te::nn_layout_ptn;

    constexpr int64_t kTiles = kW13K / Step;
    constexpr uint64_t kOffA = 0ULL;
    constexpr uint64_t kOffSA = static_cast<uint64_t>(kBM * kW13K);
    constexpr uint64_t kOffSBG = kOffSA + static_cast<uint64_t>(kBM * kW13ScaleK);
    constexpr uint64_t kOffSBU = kOffSBG + static_cast<uint64_t>(kW13ScaleK * C);
    constexpr uint64_t kOffWBase = kOffSBU + static_cast<uint64_t>(kW13ScaleK * C);
    constexpr uint64_t kHalfStageBytes = static_cast<uint64_t>(Step * C);
    constexpr uint64_t kStageBytes = 2ULL * kHalfStageBytes;
    static_assert(kW13K % Step == 0 && Step % Sub == 0 && Sub % 64 == 0);
    static_assert(kBM * Sub <= 32768 && Sub * C <= 32768);
    static_assert(kBM * (Sub / 32) <= 2048 && (Sub / 32) * C <= 2048);
    static_assert(Depth >= 2 && Depth <= 8 && Depth <= kTiles);
    static_assert(kOffWBase + static_cast<uint64_t>(Depth) * kStageBytes <= TOTAL_L1_SIZE);
    static_assert(kBM * C * sizeof(float) <= TOTAL_L0C_SIZE / 2);

    const int64_t m = task.r;
    const int64_t copyRows = (m + 1) & ~int64_t(1);

    auto a = GmMatrix<ND, 32, Q>(args[0], task.row * kW13K, m, kW13K);
    auto sa = GmMatrix<te::scalea_nd_layout_ptn, 2, S>(args[1], task.row * kW13ScaleK, m, kW13ScaleK);
    auto b = GmMatrix<ZN, 32, Q>(args[2], task.expert * kW13N * kW13K, kW13K, kW13N);
    auto sb = GmMatrix<te::scaleb_dn_layout_ptn, 2, S>(args[3], task.expert * kW13N * kW13ScaleK, kW13ScaleK, kW13N);
    b.set_l2_cache_hint(te::cache_mode::disable);
    sb.set_l2_cache_hint(te::cache_mode::disable);

    auto bGate = b.slice(te::make_coord(int64_t(0), cStart), te::make_shape(kW13K, C));
    auto sbGate = sb.slice(te::make_coord(int64_t(0), cStart), te::make_shape(kW13ScaleK, C));
    auto bUp = b.slice(te::make_coord(int64_t(0), kHalfN + cStart), te::make_shape(kW13K, C));
    auto sbUp = sb.slice(te::make_coord(int64_t(0), kHalfN + cStart), te::make_shape(kW13ScaleK, C));

    constexpr auto load = te::make_copy(te::copy_gm_to_l1{});
    constexpr auto cube = te::make_mmad(te::mmad_operation{}, Blaze::Gemm::Tile::MmadTraitMX{});

    auto actFull = LocalMatrix<NZ, 32, te::location::l1, Q>(kOffA, m, kW13K);
    auto as = LocalMatrix<ZZ, 2, te::location::l1, S>(kOffSA, m, kW13ScaleK);
    auto bsg = LocalMatrix<NN, 2, te::location::l1, S>(kOffSBG, kW13ScaleK, C);
    auto bsu = LocalMatrix<NN, 2, te::location::l1, S>(kOffSBU, kW13ScaleK, C);

    SetMMLayoutTransform(true);
    te::copy(load, actFull, a);
    te::copy(load, as, sa);
    te::copy(load, bsg, sbGate);
    te::copy(load, bsu, sbUp);

    auto prefetch = [&](int64_t i, int lane) __aicore__ {
        const uint64_t base = kOffWBase + static_cast<uint64_t>(lane) * kStageBytes;
        auto wg = LocalMatrix<ZN, 32, te::location::l1, Q>(base, Step, C);
        auto wu = LocalMatrix<ZN, 32, te::location::l1, Q>(base + kHalfStageBytes, Step, C);
        te::copy(load, wg, bGate.slice(te::make_coord(i * Step, int64_t(0)), te::make_shape(Step, C)));
        te::copy(load, wu, bUp.slice(te::make_coord(i * Step, int64_t(0)), te::make_shape(Step, C)));
        SetFlag<HardEvent::MTE2_MTE1>(lane);
    };

    for (int i = 0; i < Depth; ++i) {
        prefetch(i, i);
    }

    auto accGate = LocalMatrix<NZ, 16, te::location::l0c, float>(0ULL, copyRows, C);
    auto accUp = LocalMatrix<NZ, 16, te::location::l0c, float>(TOTAL_L0C_SIZE / 2, copyRows, C);

    int64_t stepIdx = 0;
    for (int64_t i = 0; i < kTiles; ++i) {
        const int lane = static_cast<int>(i % Depth);
        const uint64_t base = kOffWBase + static_cast<uint64_t>(lane) * kStageBytes;
        WaitFlag<HardEvent::MTE2_MTE1>(lane);
        auto wg = LocalMatrix<ZN, 32, te::location::l1, Q>(base, Step, C);
        auto wu = LocalMatrix<ZN, 32, te::location::l1, Q>(base + kHalfStageBytes, Step, C);

        for (int64_t j = 0; j < Step; j += Sub) {
            const int64_t k = i * Step + j;
            const int ab = static_cast<int>(stepIdx & 1);
            if (stepIdx >= 1) {
                WaitFlag<HardEvent::M_MTE1>(0);
            }
            auto xa = LocalMatrix<NZ, 32, te::location::l0a, Q>(32768ULL * ab, m, Sub);
            auto xs = LocalMatrix<ZZ, 2, te::location::l0scalea, S>(2048ULL * ab, m, Sub / 32);
            auto wbg = LocalMatrix<ZN, 32, te::location::l0b, Q>(0ULL, Sub, C);
            auto wsg = LocalMatrix<NN, 2, te::location::l0scaleb, S>(0ULL, Sub / 32, C);
            te::copy(te::make_copy(te::copy_l1_to_l0a{}), xa,
                     actFull.slice(te::make_coord(int64_t(0), k), te::make_shape(m, Sub)));
            te::copy(te::make_copy(te::copy_l1_to_l0scalea{}), xs,
                     as.slice(te::make_coord(int64_t(0), k / 32), te::make_shape(m, Sub / 32)));
            te::copy(te::make_copy(te::copy_l1_to_l0b{}), wbg,
                     wg.slice(te::make_coord(j, int64_t(0)), te::make_shape(Sub, C)));
            te::copy(te::make_copy(te::copy_l1_to_l0scaleb{}), wsg,
                     bsg.slice(te::make_coord(k / 32, int64_t(0)), te::make_shape(Sub / 32, C)));
            SetFlag<HardEvent::MTE1_M>(0);

            if (stepIdx >= 1) {
                WaitFlag<HardEvent::M_MTE1>(1);
            }
            auto wbu = LocalMatrix<ZN, 32, te::location::l0b, Q>(32768ULL, Sub, C);
            auto wsu = LocalMatrix<NN, 2, te::location::l0scaleb, S>(2048ULL, Sub / 32, C);
            te::copy(te::make_copy(te::copy_l1_to_l0b{}), wbu,
                     wu.slice(te::make_coord(j, int64_t(0)), te::make_shape(Sub, C)));
            te::copy(te::make_copy(te::copy_l1_to_l0scaleb{}), wsu,
                     bsu.slice(te::make_coord(k / 32, int64_t(0)), te::make_shape(Sub / 32, C)));
            SetFlag<HardEvent::MTE1_M>(1);

            if (j + Sub == Step && i + Depth < kTiles) {
                SetFlag<HardEvent::MTE1_MTE2>(lane);
                WaitFlag<HardEvent::MTE1_MTE2>(lane);
                prefetch(i + Depth, lane);
            }

            const auto uMode = (k + Sub == kW13K) ? te::unit_flag_mode::enable_update
                                                  : te::unit_flag_mode::enable_keep;
            te::mmad_params mp{static_cast<uint16_t>(m), static_cast<uint16_t>(C), static_cast<uint16_t>(Sub), uMode, k == 0};
            WaitFlag<HardEvent::MTE1_M>(0);
            te::mmad(cube.with(mp), accGate, xa, wbg);
            SetFlag<HardEvent::M_MTE1>(0);

            WaitFlag<HardEvent::MTE1_M>(1);
            te::mmad(cube.with(mp), accUp, xa, wbu);
            SetFlag<HardEvent::M_MTE1>(1);
            ++stepIdx;
        }
    }

    constexpr auto fix = te::make_copy(te::copy_l0c_to_ub{}, Blaze::Gemm::Tile::CopyL0C2UBTraitMixSplitM{});
    const auto ubLayout = te::make_frame_layout<ND, AscendC::Std::Int<8>>(
        static_cast<uint64_t>(copyRows), static_cast<uint64_t>(C));
    auto ubGate = te::make_tensor(te::make_mem_ptr<te::location::ub, float>(kSlotBytes), ubLayout);
    auto ubUp = te::make_tensor(te::make_mem_ptr<te::location::ub, float>(kSlotBytes + kHalfSlotBytes), ubLayout);
    te::copy(fix.with(te::l0c_to_ub_params(te::unit_flag_mode::enable_update)), ubGate, accGate);
    te::copy(fix.with(te::l0c_to_ub_params(te::unit_flag_mode::enable_update)), ubUp, accUp);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    SetMMLayoutTransform(false);
    PublishW13(1U);
}

__simd_vf__ inline void ZeroBf16Row256(__ubuf__ MxQuant::BF *dst)
{
    using namespace MxQuant;
    auto full = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    U zero;
    Reg::Duplicate(zero, uint16_t(0));
    Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t *>(dst), zero, full);
    Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t *>(dst + 128), zero, full);
}

// 尾波展宽 Phase 2（AIC）：按 W13 负载反向加权分配 256 个 Wave 1 W2 列块，再分配 R*8 个 Wave 2 W2 列块，
// 末尾严格排空全部 mode=4 slot 消费标志。
__attribute__((noinline)) __aicore__ void RunTailSpreadPhase2Aic(
    const __gm__ uint64_t *args, uint32_t tileId, uint32_t maxRows, const TailPlan &plan,
    uint32_t pSplit, bool hasWave2)
{
    if ASCEND_IS_AIC {
        const uint32_t r = plan.u - 32U;
        const uint32_t activeAics = r * pSplit;
        const uint64_t wsBase = args[8];
        const uint64_t wsQBase = wsBase;
        const uint64_t wsSBase = wsBase + static_cast<uint64_t>(maxRows) * static_cast<uint64_t>(kW2K);
        const uint64_t wsS2Base = wsBase + static_cast<uint64_t>(maxRows) * 264ULL + kWsSPartBytes;

        uint32_t w1Start = 0U;
        uint32_t w1Count = 0U;
        uint32_t w2Start = 0U;
        uint32_t w2Count = 0U;
        if (pSplit == 1U && r < 15U) {
            // R == 14 (U == 46)：闲核先全额接管 256 个 Wave 1 W2 列块，再以 112 个 Wave 2 W2 列块联合拉平 32 核总访存。
            const uint32_t idleN = 32U - r;
            const uint32_t idleBase = 256U / idleN;
            const uint32_t idleRem = 256U % idleN;
            const uint32_t totalAll = 256U + r * 24U;
            const uint32_t tgtAll = totalAll >> 5;
            const uint32_t remAll = totalAll & 31U;
            const uint32_t idleIdx = tileId > r ? tileId - r : 0U;
            w1Start = idleIdx * idleBase + (idleIdx < idleRem ? idleIdx : idleRem);
            w1Count = tileId >= r ? idleBase + (idleIdx < idleRem ? 1U : 0U) : 0U;
            const uint32_t prefix = tileId * tgtAll + (tileId < remAll ? tileId : remAll);
            w2Start = prefix - 16U * (tileId < r ? tileId : r) - w1Start;
            w2Count = tgtAll + (tileId < remAll ? 1U : 0U) - (tileId < r ? 16U : w1Count);
        } else {
            // P=4 (1<=R<=8), P=2 (9<=R<=13), P=1 (15<=R<=32)：所有 t < activeAics 恒满足 eq >= wEquiv，零下溢且精准平衡。
            const uint32_t wEquiv = 16U / pSplit;
            const uint32_t tot1 = 256U + activeAics * wEquiv;
            const uint32_t tgt1 = tot1 >> 5;
            const uint32_t rem1 = tot1 & 31U;
            const uint32_t busyBefore = tileId < activeAics ? tileId : activeAics;
            w1Start = tileId * tgt1 + (tileId < rem1 ? tileId : rem1) - busyBefore * wEquiv;
            w1Count = tgt1 + (tileId < rem1 ? 1U : 0U) - (tileId < activeAics ? wEquiv : 0U);
            const uint32_t w2Tot = r << 3;
            const uint32_t w2Base = w2Tot >> 5;
            const uint32_t w2Rem = w2Tot & 31U;
            const uint32_t w2Rank = (tileId + 32U - rem1) & 31U;
            w2Count = w2Base + (w2Rank < w2Rem ? 1U : 0U);
            w2Start = w2Rank * w2Base + (w2Rank < w2Rem ? w2Rank : w2Rem);
        }

        {
            constexpr int64_t kW2KL = 128;
            constexpr int kW2Stages = 3;
            DotW2 dotW2;
            dotW2.Init({kBM, kW2N, kW2K, 0}, {{kBM, kW2BN, 64, 0}, {kW2KL, kW2KL, 256}, false, true, kW2Stages});
            auto bias = GmMatrix<ND, 8, float>(args[0], 0, 1, kW2BN);

            auto runW2Range = [&](uint32_t startBlk, uint32_t countBlk, uint32_t planBase,
                                  uint64_t scaleAddr, int64_t rowBias) __aicore__ {
                uint32_t curBlk = startBlk;
                const uint32_t endBlk = startBlk + countBlk;
                while (curBlk < endBlk) {
                    const uint32_t expOff = curBlk >> 3;
                    const uint32_t expEndBlk = (expOff + 1U) << 3;
                    const uint32_t segEnd = (expEndBlk < endBlk) ? expEndBlk : endBlk;
                    const TileTask task = plan.Load(planBase + expOff);
                    dotW2.UpdateParamsForNextProblem({task.r, kW2N, kW2K, 0});
                    auto a = GmMatrix<ND, 32, fp8_e4m3fn_t>(wsQBase, task.row * kW2K, task.r, kW2K);
                    auto sa = GmMatrix<te::scalea_nd_layout_ptn, 2, fp8_e8m0_t>(
                        scaleAddr, (task.row - rowBias) * kW2ScaleK, task.r, kW2ScaleK);
                    auto b = GmMatrix<te::zn_layout_ptn, 32, fp8_e4m3fn_t>(args[4], task.expert * kW2N * kW2K, kW2K, kW2N);
                    auto sb = GmMatrix<te::scaleb_dn_layout_ptn, 2, fp8_e8m0_t>(args[5], task.expert * kW2N * kW2ScaleK, kW2ScaleK, kW2N);
                    b.set_l2_cache_hint(te::cache_mode::disable);
                    sb.set_l2_cache_hint(te::cache_mode::disable);
                    auto c = GmMatrix<ND, 16, bfloat16_t>(args[7], task.row * kW2N, task.r, kW2N);
                    for (uint32_t blk = curBlk; blk < segEnd; ++blk) {
                        const int64_t col = static_cast<int64_t>(blk & 7U) * kW2BN;
                        auto right = b.slice(te::make_coord(int64_t(0), col), te::make_shape(kW2K, kW2BN));
                        auto scales = sb.slice(te::make_coord(int64_t(0), col), te::make_shape(kW2ScaleK, kW2BN));
                        auto out = c.slice(te::make_coord(int64_t(0), col), te::make_shape(task.r, kW2BN));
                        dotW2(a, right, sa, scales, bias, out, {task.r, kW2BN, kW2K, 0});
                    }
                    curBlk = segEnd;
                }
            };

            // 等待配对 AIV 转交的全 64 AIV Wave 1 落盘完成信号。
            WaitAivFlagBoth(kPrefixAivDoneFlag);
            runW2Range(w1Start, w1Count, 0U, wsSBase, 0);

            // 等待配对 AIV 转交的全 64 AIV Wave 2 落盘及缩放拼装完成信号。
            WaitAivFlagBoth(kTailAivDoneFlag);
            runW2Range(w2Start, w2Count, 32U, wsS2Base, static_cast<int64_t>(plan.w2RowStart));
        }
        WaitW13Consumed(0U);
        if (hasWave2) {
            WaitW13Consumed(1U);
        }
    }
}

template <bool Gate>
__aicore__ inline void SparseProjection(const __gm__ uint64_t *args, const TileTask &task,
                                        uint32_t slot, uint32_t maxRows)
{
    Pipe6Projection<Gate, !Gate, true, Gate>(args, task, slot, maxRows);
}


__aicore__ inline bool DecodeFirstSparseTask(
    const __gm__ int64_t *counts, uint32_t tileId, uint32_t numExperts, uint32_t maxRows,
    TileTask &task0, int64_t &m0)
{
    m0 = counts[2U * tileId + 1U];
    if (m0 <= 0) {
        return false;
    }
    int64_t row0 = 0;
    for (uint32_t k = 0U; k < tileId; ++k) {
        const int64_t pm = counts[2U * k + 1U];
        if (pm <= 0 || row0 > static_cast<int64_t>(maxRows) - pm) {
            return false;
        }
        row0 += pm;
    }
    const int64_t e0 = counts[2U * tileId];
    if (e0 < 0 || e0 >= static_cast<int64_t>(numExperts) || m0 > static_cast<int64_t>(maxRows) - row0) {
        return false;
    }
    task0 = {e0, row0, (m0 > kBM) ? kBM : m0};
    return true;
}

// 稀疏窗口 (40 <= rows <= 64, numExperts > 32) 影子扫描统一 AIC 入口：
// 立即发射 Wave 1（与原单波路径同周期启动，U<=32 不预先读 counts[65]），
// 在 Wave 1 FIX 排空与 AIV 计算空档完成路由表扫描，使 U<=32 零回归且 U=33..64 隐藏全表扫描延迟。
__attribute__((noinline)) __aicore__ void RunSparseUnifiedAic(
    const __gm__ uint64_t *args, uint32_t tileId, uint32_t numExperts, uint32_t maxRows)
{
    if ASCEND_IS_AIC {
        const auto *counts = reinterpret_cast<const __gm__ int64_t *>(args[6]);
        TileTask task0{};
        int64_t m0 = 0;
        if (!DecodeFirstSparseTask(counts, tileId, numExperts, maxRows, task0, m0)) {
            WaitAivFlagBoth(kTailAivDoneFlag);
            return;
        }

        TailPlan plan;
        bool useTail = false;
        uint32_t pSplit = 1U;
        bool hasWave2 = false;
        uint32_t totalItems = 1U;

        {
            SparseProjection<true>(args, task0, 0U, maxRows);
            PublishW13(0U);

            const int64_t c65 = (m0 <= kBM) ? counts[65] : int64_t(0);
            if (c65 > 0 && ScanSparseTail(counts, numExperts, maxRows, plan)) {
                useTail = true;
                const uint32_t r = plan.u - 32U;
                pSplit = SelectWave2Split(r);
                hasWave2 = (tileId < r * pSplit);
                if (pSplit == 1U && hasWave2) {
                    const TileTask w2Task = plan.Load(32U + tileId);
                    SparseProjection<true>(args, w2Task, 1U, maxRows);
                    PublishW13(1U);
                }
            } else if (m0 > kBM || c65 > 0) {
                // 单专家 m0>32 或非紧致表尾：沿用原 TaskIter 补跑剩余 M-tile。
                TaskIter<true> iter(counts, tileId, numExperts, maxRows);
                TileTask task{};
                (void)iter.Next(task);
                while (iter.Next(task)) {
                    const uint16_t slot = static_cast<uint16_t>(totalItems & 1U);
                    if (totalItems >= 2U) {
                        WaitW13Consumed(slot);
                    }
                    SparseProjection<true>(args, task, slot, maxRows);
                    PublishW13(slot);
                    ++totalItems;
                }
            }
        }

        if (useTail) {
            if (pSplit > 1U && hasWave2) {
                const uint32_t expOff = tileId / pSplit;
                const uint32_t partIdx = tileId % pSplit;
                const TileTask w2Task = plan.Load(32U + expOff);
                if (pSplit == 4U) {
                    RunWave2W13SliceExplicit<64, 512, 256, 4>(args, w2Task, static_cast<int64_t>(partIdx) * 64);
                } else {
                    RunWave2W13SliceExplicit<128, 256, 256, 4>(args, w2Task, static_cast<int64_t>(partIdx) * 128);
                }
            }
            RunTailSpreadPhase2Aic(args, tileId, maxRows, plan, pSplit, hasWave2);
            return;
        }

        if (totalItems == 1U) {
            // U<=32 单任务极速路径：直接复用寄存器中的 task0，并启用 UB->L1 直传免 GM 往返。
            const bool direct = (maxRows == 48U && m0 <= 6 && counts[65] <= 0);
            Pipe6Projection<false, true, true, false>(args, task0, 0U, maxRows, direct);
            WaitW13Consumed(0U);
            return;
        }
        RunAicPhase2Local<true>(args, tileId, numExperts, maxRows, totalItems);
    }
}

// 尾波展宽 Wave 2（AIV）：活跃核处理 slot 1 并写出 32B 对齐的 wsQ 分片及隔离缩放区 wsSPart，
// P>1 时由 aivId==0 在 Wave 1 W2 期间拼装为连续 32B 对齐的 wsS2，随后全核发 Wave 2 完成标志。
__attribute__((noinline)) __aicore__ void RunTailSpreadWave2Aiv(
    const __gm__ uint64_t *args, uint32_t tileId, uint32_t sub, uint32_t maxRows, const TailPlan &plan)
{
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const uint32_t aivId = tileId * 2U + sub;
        const uint32_t r = plan.u - 32U;
        const uint32_t pSplit = SelectWave2Split(r);
        const uint32_t activeAics = r * pSplit;
        const bool hasWave2 = (tileId < activeAics);
        const uint32_t w2TotalRows = plan.totalRows - plan.w2RowStart;

        const uint64_t wsBase = args[8];
        const uint64_t wsSPartBase = wsBase + static_cast<uint64_t>(maxRows) * 264ULL;
        const uint64_t wsS2Base = wsSPartBase + kWsSPartBytes;
        GlobalTensor<uint8_t> wsQ, wsSPart, wsS2;
        wsQ.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(wsBase));
        wsSPart.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(wsSPartBase));
        wsS2.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(wsS2Base));

        LocalTensor<uint8_t> ubQ1(TPosition::VECCALC, kUbQBase + kUbQStride, kUbQStride);
        LocalTensor<uint8_t> ubS1(TPosition::VECCALC, kUbSBase + kUbSStride, kUbSStride);
        LocalTensor<bfloat16_t> ubTmp(TPosition::VECCALC, kUbTmpBase, kHalfN);
        auto *tmpPtr = reinterpret_cast<__ubuf__ bfloat16_t *>(ubTmp.GetPhyAddr());
        auto *qPtrs1 = reinterpret_cast<__ubuf__ uint8_t *>(ubQ1.GetPhyAddr());
        auto *sPtrs1 = reinterpret_cast<__ubuf__ uint8_t *>(ubS1.GetPhyAddr());

        if (hasWave2) {
            const uint32_t expOff = tileId / pSplit;
            const uint32_t partIdx = tileId % pSplit;
            const uint32_t sliceCols = 256U / pSplit;
            const TileTask w2Task = plan.Load(32U + expOff);
            WaitW13Ready(1U);
            const int64_t halfM = (w2Task.r + 1) / 2;
            const int64_t localM = (sub == 0U) ? halfM : (w2Task.r - halfM);
            const int64_t mOff = static_cast<int64_t>(sub) * halfM;
            if (localM > 0) {
                if (pSplit == 1U) {
                    LocalTensor<float> ubSlot(TPosition::VECCALC, kSlotBytes, 16 * kW13N);
                    auto *slotBase = reinterpret_cast<__ubuf__ float *>(ubSlot.GetPhyAddr());
                    for (int64_t i = 0; i < localM; ++i) {
                        ActivateSlice<256U>(slotBase + i * kW13N, slotBase + i * kW13N + kHalfN, tmpPtr);
                        PipeBarrier<PIPE_V>();
                        QuantizeRow(tmpPtr, qPtrs1 + i * kHalfN, sPtrs1 + i * 32);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    LocalTensor<float> ubGate(TPosition::VECCALC, kSlotBytes, 16 * kHalfN);
                    LocalTensor<float> ubUp(TPosition::VECCALC, kSlotBytes + kHalfSlotBytes, 16 * kHalfN);
                    auto *gateBase = reinterpret_cast<__ubuf__ float *>(ubGate.GetPhyAddr());
                    auto *upBase = reinterpret_cast<__ubuf__ float *>(ubUp.GetPhyAddr());
                    ZeroBf16Row256(tmpPtr);
                    PipeBarrier<PIPE_V>();
                    for (int64_t i = 0; i < localM; ++i) {
                        if (pSplit == 4U) {
                            ActivateSlice<64U>(gateBase + i * 64, upBase + i * 64, tmpPtr);
                        } else {
                            ActivateSlice<128U>(gateBase + i * 128, upBase + i * 128, tmpPtr);
                        }
                        PipeBarrier<PIPE_V>();
                        QuantizeRow(tmpPtr, qPtrs1 + i * kHalfN, sPtrs1 + i * 32);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            ReleaseW13(1U);

            if (localM > 0) {
                const int64_t dstRow = w2Task.row + mOff;
                const int64_t w2DstRow = dstRow - static_cast<int64_t>(plan.w2RowStart);
                SetFlag<HardEvent::V_MTE3>(1);
                WaitFlag<HardEvent::V_MTE3>(1);
                if (pSplit == 1U) {
                    DataCopy(wsQ[dstRow * kW2K], ubQ1, static_cast<uint32_t>(localM * kW2K));
                    DataCopyPad(wsS2[w2DstRow * 8], ubS1, DataCopyExtParams{static_cast<uint16_t>(localM), 8, 0, 0, 0});
                } else {
                    const uint16_t qBlkLen = static_cast<uint16_t>(sliceCols / 32U);
                    const uint16_t qStride = static_cast<uint16_t>((256U - sliceCols) / 32U);
                    DataCopyParams qParams{static_cast<uint16_t>(localM), qBlkLen, qStride, qStride};
                    DataCopy(wsQ[dstRow * kW2K + static_cast<int64_t>(partIdx * sliceCols)], ubQ1, qParams);
                    DataCopyParams spParams{static_cast<uint16_t>(localM), 1U, 0U, 3U};
                    DataCopy(wsSPart[w2DstRow * 128 + static_cast<int64_t>(partIdx) * 32], ubS1, spParams);
                }
                SetFlag<HardEvent::MTE3_V>(1);
                WaitFlag<HardEvent::MTE3_V>(1);
            }
        }

        PipeBarrier<PIPE_ALL>();
        dsb(DSB_ALL);
        CrossCoreSetFlag<0, PIPE_MTE3>(kAivW2PartFlag);
        CrossCoreWaitFlag<0, PIPE_S>(kAivW2PartFlag);

        if (pSplit > 1U) {
            if (aivId == 0U && w2TotalRows > 0U) {
                LocalTensor<uint8_t> ubPart(TPosition::VECCALC, kUbQBase, 4096U);
                LocalTensor<uint8_t> ubOut(TPosition::VECCALC, kUbSBase, 512U);
                DataCopy(ubPart, wsSPart[0], static_cast<uint32_t>(w2TotalRows * 128U));
                SetFlag<HardEvent::MTE2_S>(0);
                WaitFlag<HardEvent::MTE2_S>(0);
                if (pSplit == 4U) {
                    auto *srcU16 = reinterpret_cast<__ubuf__ uint16_t *>(ubPart.GetPhyAddr());
                    auto *dstU16 = reinterpret_cast<__ubuf__ uint16_t *>(ubOut.GetPhyAddr());
                    for (uint32_t rowIdx = 0U; rowIdx < w2TotalRows; ++rowIdx) {
                        dstU16[rowIdx * 4U + 0U] = srcU16[rowIdx * 64U + 0U];
                        dstU16[rowIdx * 4U + 1U] = srcU16[rowIdx * 64U + 16U];
                        dstU16[rowIdx * 4U + 2U] = srcU16[rowIdx * 64U + 32U];
                        dstU16[rowIdx * 4U + 3U] = srcU16[rowIdx * 64U + 48U];
                    }
                } else {
                    auto *srcU32 = reinterpret_cast<__ubuf__ uint32_t *>(ubPart.GetPhyAddr());
                    auto *dstU32 = reinterpret_cast<__ubuf__ uint32_t *>(ubOut.GetPhyAddr());
                    for (uint32_t rowIdx = 0U; rowIdx < w2TotalRows; ++rowIdx) {
                        dstU32[rowIdx * 2U + 0U] = srcU32[rowIdx * 32U + 0U];
                        dstU32[rowIdx * 2U + 1U] = srcU32[rowIdx * 32U + 8U];
                    }
                }
                const uint32_t copyBytes = (w2TotalRows * 8U + 31U) & ~31U;
                SetFlag<HardEvent::S_MTE3>(0);
                WaitFlag<HardEvent::S_MTE3>(0);
                DataCopy(wsS2[0], ubOut, copyBytes);
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
                PipeBarrier<PIPE_ALL>();
                dsb(DSB_ALL);
            }
            CrossCoreSetFlag<0, PIPE_MTE3>(kAivW2ReadyAllFlag);
            CrossCoreWaitFlag<0, PIPE_S>(kAivW2ReadyAllFlag);
        }

        CrossCoreSetFlag<kSyncMode, PIPE_MTE3>(kTailAivDoneFlag);
    }
}

// 稀疏窗口影子扫描统一 AIV 入口：利用 AIC 执行 Wave 1 DotW13 的空档完成路由表扫描，零关键路径开销。
__attribute__((noinline)) __aicore__ void RunSparseUnifiedAiv(
    const __gm__ uint64_t *args, uint32_t tileId, uint32_t numExperts, uint32_t maxRows)
{
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const auto *counts = reinterpret_cast<const __gm__ int64_t *>(args[6]);
        TileTask task0{};
        int64_t m0 = 0;
        if (!DecodeFirstSparseTask(counts, tileId, numExperts, maxRows, task0, m0)) {
            PipeBarrier<PIPE_ALL>();
            dsb(DSB_ALL);
            CrossCoreSetFlag<kSyncMode, PIPE_MTE3>(kTailAivDoneFlag);
            return;
        }

        const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
        const int64_t prevCtrl = MxQuant::EnableMxSaturation();
        const uint64_t wsBase = args[8];
        GlobalTensor<uint8_t> wsQ, wsS;
        wsQ.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(wsBase));
        wsS.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(wsBase + static_cast<uint64_t>(maxRows) * static_cast<uint64_t>(kW2K)));

        LocalTensor<uint8_t> ubQ0(TPosition::VECCALC, kUbQBase, kUbQStride);
        LocalTensor<uint8_t> ubQ1(TPosition::VECCALC, kUbQBase + kUbQStride, kUbQStride);
        LocalTensor<uint8_t> ubS0(TPosition::VECCALC, kUbSBase, kUbSStride);
        LocalTensor<uint8_t> ubS1(TPosition::VECCALC, kUbSBase + kUbSStride, kUbSStride);
        LocalTensor<bfloat16_t> ubTmp(TPosition::VECCALC, kUbTmpBase, kHalfN);
        auto *tmpPtr = reinterpret_cast<__ubuf__ bfloat16_t *>(ubTmp.GetPhyAddr());
        auto *qPtrs0 = reinterpret_cast<__ubuf__ uint8_t *>(ubQ0.GetPhyAddr());
        auto *qPtrs1 = reinterpret_cast<__ubuf__ uint8_t *>(ubQ1.GetPhyAddr());
        auto *sPtrs0 = reinterpret_cast<__ubuf__ uint8_t *>(ubS0.GetPhyAddr());
        auto *sPtrs1 = reinterpret_cast<__ubuf__ uint8_t *>(ubS1.GetPhyAddr());

        TailPlan plan;
        const int64_t c65 = (m0 <= kBM) ? counts[65] : int64_t(0);
        const bool useTail = (c65 > 0 && ScanSparseTail(counts, numExperts, maxRows, plan));

        bool mte3Pending0 = false;
        bool mte3Pending1 = false;
        ProcessAivTask(0U, sub, task0,
                       wsQ, wsS, ubQ0, ubQ1, ubS0, ubS1, tmpPtr,
                       qPtrs0, qPtrs1, sPtrs0, sPtrs1, mte3Pending0, mte3Pending1,
                       maxRows == 48U && m0 <= 6 && c65 <= 0);

        if (useTail) {
            DrainAivMte3(mte3Pending0, mte3Pending1);
            PipeBarrier<PIPE_ALL>();
            dsb(DSB_ALL);
            CrossCoreSetFlag<0, PIPE_MTE3>(kAivW1AllFlag);
            CrossCoreWaitFlag<0, PIPE_S>(kAivW1AllFlag);
            CrossCoreSetFlag<kSyncMode, PIPE_MTE3>(kPrefixAivDoneFlag);
            RunTailSpreadWave2Aiv(args, tileId, sub, maxRows, plan);
            MxQuant::RestoreMxOverflow(prevCtrl);
            return;
        }

        if (m0 <= kBM && c65 <= 0) {
            DrainAivMte3(mte3Pending0, mte3Pending1);
            PipeBarrier<PIPE_ALL>();
            dsb(DSB_ALL);
            CrossCoreSetFlag<kSyncMode, PIPE_MTE3>(kTailAivDoneFlag);
            MxQuant::RestoreMxOverflow(prevCtrl);
            return;
        }

        TaskIter<true> iter(counts, tileId, numExperts, maxRows);
        TileTask curTask{}, nextTask{};
        (void)iter.Next(curTask);
        bool hasCur = iter.Next(curTask);
        uint32_t item = 1U;
        while (hasCur) {
            const bool hasNext = iter.Next(nextTask);
            if (!hasNext && item >= 1U) {
                DrainAivMte3(mte3Pending0, mte3Pending1);
                PipeBarrier<PIPE_ALL>();
                dsb(DSB_ALL);
                CrossCoreSetFlag<kSyncMode, PIPE_MTE3>(kPrefixAivDoneFlag);
            }
            ProcessAivTask(static_cast<uint16_t>(item & 1U), sub, curTask,
                           wsQ, wsS, ubQ0, ubQ1, ubS0, ubS1, tmpPtr,
                           qPtrs0, qPtrs1, sPtrs0, sPtrs1, mte3Pending0, mte3Pending1);
            curTask = nextTask;
            hasCur = hasNext;
            ++item;
        }
        DrainAivMte3(mte3Pending0, mte3Pending1);
        PipeBarrier<PIPE_ALL>();
        dsb(DSB_ALL);
        CrossCoreSetFlag<kSyncMode, PIPE_MTE3>(kTailAivDoneFlag);
        MxQuant::RestoreMxOverflow(prevCtrl);
    }
}
#endif

}  // namespace

#ifdef MK_MLP_DENSE_PLAN
// 大批次单独编译，避免额外任务表与显式流水代码影响短路由核的指令缓存与二进制哈希。
extern "C" __attribute__((noinline)) __aicore__ void mx_grouped_mlp_dense_impl_v2(
    const __gm__ uint64_t *packedArgs, const __gm__ uint8_t *tiling,
    uint16_t tileId, uint16_t tileCnt)
{
    if (!packedArgs || !tiling || tileCnt != 32U || tileId >= tileCnt) {
        return;
    }
    const auto *args = reinterpret_cast<const __gm__ MxGroupedMlpArgs *>(tiling);
    const uint32_t rows = args->rows;
    if (args->sparse != 0U || args->numExperts != 288U || (rows != 384U && rows != 768U && rows != 1024U)) {
        return;
    }
    if ASCEND_IS_AIC {
        DensePlan plan;
        const uint32_t n = RunAicPhase1<false, true>(packedArgs, tileId, 288U, rows, &plan);
        RunAicPhase2Local<false, true>(packedArgs, tileId, 288U, rows, n, &plan);
    }
    if ASCEND_IS_AIV {
        RunAiv<false>(packedArgs, tileId, 288U, rows);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void mx_grouped_mlp_dense()
{
    mx_grouped_mlp_dense_impl_v2(nullptr, nullptr, 0, 0);
}
#else
extern "C" __attribute__((noinline)) __aicore__ void mx_grouped_mlp_impl_v2(
    const __gm__ uint64_t *packedArgs, const __gm__ uint8_t *tiling,
    uint16_t tileId, uint16_t tileCnt)
{
    if (!packedArgs || !tiling || tileCnt != 32U || tileId >= tileCnt) {
        return;
    }
    const auto *args = reinterpret_cast<const __gm__ MxGroupedMlpArgs *>(tiling);
    if (args->sparse == 1U) {
        if (args->rows >= 40U && args->rows <= 64U && args->numExperts > 32U) {
            if ASCEND_IS_AIC {
                RunSparseUnifiedAic(packedArgs, tileId, args->numExperts, args->rows);
            }
            if ASCEND_IS_AIV {
                RunSparseUnifiedAiv(packedArgs, tileId, args->numExperts, args->rows);
            }
        } else {
            if ASCEND_IS_AIC {
                const uint32_t n = RunAicPhase1<true>(packedArgs, tileId, args->numExperts, args->rows);
                RunAicPhase2Local<true>(packedArgs, tileId, args->numExperts, args->rows, n);
            }
            if ASCEND_IS_AIV {
                RunAiv<true>(packedArgs, tileId, args->numExperts, args->rows);
            }
        }
    } else if (args->sparse == 0U) {
        if ASCEND_IS_AIC {
            const uint32_t n = RunAicPhase1<false>(packedArgs, tileId, args->numExperts, args->rows);
            RunAicPhase2Local<false>(packedArgs, tileId, args->numExperts, args->rows, n);
        }
        if ASCEND_IS_AIV {
            RunAiv<false>(packedArgs, tileId, args->numExperts, args->rows);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void mx_grouped_mlp()
{
    mx_grouped_mlp_impl_v2(nullptr, nullptr, 0, 0);
}
#endif
