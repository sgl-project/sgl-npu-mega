#include "pk_kernel.h"
#include "tensor_api/tensor.h"
#include "../../../common/mx_quant.h"

// Ascend 950 (dav-c310) 32-AIC Hi+Lo Dual-BF16 Split-K + 64-AIV 融合 mHC 超级核（V2，零 sync_all）：
// - Phase 1（AIC || AIV 全并行）：
//   * 32 颗 AIC 沿 K=16384 均分 K_slice=512，执行 BF16 Cube GEMM: x[M, k:k+512] @ phi_hilo[tileId, 48, 512]^T -> FP32 L0C，
//     直写 L2 私有工作区 wsProj[M, 32, 48]；对冷权重 phi_hilo 启用 cache_mode::disable 防冲刷 L2；
//     当 M > 64（如 BS=16 M=96/128）时将 48 KiB phi_hilo 一次性常驻 L1 并复用于两段 M-chunk，彻底免读第二遍权重。
//   * 64 颗 AIV 同步预载首行 x[aivId, 0..16383] 到 UB 并完成平方和 sqSum，xUb 驻留免 Phase 2 二次读。
// - 单次同步：AIC dsb -> mode=4 (flag 8/+16) 通知配对双 AIV -> 全 64 AIV 过一次 mode=0 硬件栅栏 (flag 5，避开运行时 11..14)。
// - Phase 2（64 AIV 按行并行，BS=8 每核仅 1 行）：
//   * 连续读 6 KiB wsProj[row] -> 5 级树归约 + Hi+Lo FP32 合并 -> logits/h_pre/h_post；
//   * 复用驻留 xUb 单遍完成四流加权混合并同步累加 hin 平方和，使片上 RMSNorm(4096) 砍半 UB 读取；
//   * 可选单/双路 MXFP8 量化写出，与列主序 20 步向量化 Sinkhorn（VDIV 100->40、零分支）重叠发射。
namespace MhcCube {

namespace te = asc::te;
using namespace AscendC;
using namespace MxQuant;

struct MhcCubeArgs {
    float normEps;
    float hcEps;
    float rmsEps;
    uint32_t rows;
    uint32_t dualMx;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

constexpr int64_t kFullK = 16384;
constexpr int64_t kSliceK = 512;
constexpr int64_t kPackN = 48;
constexpr int64_t kTotalPartCols = 32 * kPackN;  // 1536

constexpr uint64_t kL0ABase0 = 0ULL;
constexpr uint64_t kL0ABase1 = 32768ULL;
constexpr uint64_t kL0BBase0 = 0ULL;
constexpr uint64_t kL0BBase1 = 32768ULL;

constexpr uint8_t kIntraMode = 4;
constexpr uint16_t kCubeDoneFlag = 8;
constexpr uint16_t kAivDoneFlag = 9;
constexpr uint16_t kSecondSubcore = 16;
constexpr uint16_t kAivAllFlag = 5;      // 避开 BladeRT 占用的 11..14
constexpr uint16_t kAivDoneAllFlag = 6;  // 保证全部 64 AIV 读完 wsProj 并落盘后再释放 AIC

// 单块 M <= 64 路径：2-stage L1 流水（KL1 = KL0 = 256）直接发射 2 步 MMAD 并经 unit_flag 直写 wsProj。
__aicore__ inline void RunCubeSplitK(
    uint64_t xAddr, uint64_t phiAddr, uint32_t tileId, int64_t m, uint64_t wsProjAddr)
{
    if ASCEND_IS_AIC {
        constexpr int64_t kMaxMAlign = 64;
        constexpr int64_t kKL = 256;
        constexpr uint64_t kAL1Bytes = static_cast<uint64_t>(kMaxMAlign * kKL * 2);
        constexpr uint64_t kBL1Bytes = static_cast<uint64_t>(kPackN * kKL * 2);
        static_assert(kMaxMAlign * kKL * 2 <= 32768, "L0A ping-pong budget");
        static_assert(kPackN * kKL * 2 <= 32768, "L0B ping-pong budget");
        static_assert(kMaxMAlign * kPackN * 4 <= AscendC::TOTAL_L0C_SIZE, "L0C budget");
        static_assert(2ULL * (kAL1Bytes + kBL1Bytes) <= AscendC::TOTAL_L1_SIZE, "L1 budget");

        AscendC::SetMMLayoutTransform(true);

        const int64_t kBase = static_cast<int64_t>(tileId) * kSliceK;
        auto layoutGmA = te::frame_layout_format<te::nd_ext_layout_ptn, AscendC::Std::Int<16>>{}(m, kFullK);
        auto gmA = te::make_tensor(
            te::make_mem_ptr<te::location::gm>(reinterpret_cast<__gm__ BF *>(xAddr)), layoutGmA);

        // phi_hilo 物理布局 [32, 48, 512] BF16，单核连续 48 KiB 突发读取，禁用 L2 缓存防污染激活。
        auto layoutGmB = te::frame_layout_format<te::dn_ext_layout_ptn, AscendC::Std::Int<16>>{}(kSliceK, kPackN);
        auto gmB = te::make_tensor(
            te::make_mem_ptr<te::location::gm>(
                reinterpret_cast<__gm__ BF *>(phiAddr) + static_cast<int64_t>(tileId) * kPackN * kSliceK),
            layoutGmB);
        gmB.set_l2_cache_hint(te::cache_mode::disable);

        auto layoutGmC = te::frame_layout_format<te::nd_ext_layout_ptn, AscendC::Std::Int<8>>{}(m, kTotalPartCols);
        auto gmC = te::make_tensor(
            te::make_mem_ptr<te::location::gm>(reinterpret_cast<__gm__ float *>(wsProjAddr)), layoutGmC);
        auto gmCCol = gmC.slice(
            te::make_coord(int64_t(0), static_cast<int64_t>(tileId) * kPackN), te::make_shape(m, kPackN));

        constexpr auto copyGm2L1 = te::make_copy(te::copy_gm_to_l1{});
        constexpr auto copyL12L0A = te::make_copy(te::copy_l1_to_l0a{});
        constexpr auto copyL12L0B = te::make_copy(te::copy_l1_to_l0b{});
        constexpr auto mmadAtom = te::make_mmad(te::mmad_operation{}, te::mmad_trait_default{});
        constexpr auto copyL0C2Gm = te::make_copy(te::copy_l0c_to_gm{});

        auto layoutAL1Tile = te::frame_layout_format<te::nz_layout_ptn, te::layout_trait_default<BF>>{}(m, kKL);
        auto layoutBL1Tile = te::frame_layout_format<te::zn_layout_ptn, te::layout_trait_default<BF>>{}(kKL, kPackN);
        auto layoutAL0 = te::make_frame_layout<te::nz_layout_ptn, te::layout_trait_default<BF>>(m, kKL);
        auto layoutBL0 = te::make_frame_layout<te::zn_layout_ptn, te::layout_trait_default<BF>>(kKL, kPackN);
        auto layoutL0C = te::frame_layout_format<te::nz_layout_ptn, AscendC::Std::Int<16>>{}(m, kPackN);
        auto tensorL0C = te::make_tensor(te::make_mem_ptr<te::location::l0c, float>(0ULL), layoutL0C);

        for (int32_t slot = 0; slot < 2; ++slot) {
            const uint64_t base = static_cast<uint64_t>(slot) * (kAL1Bytes + kBL1Bytes);
            auto tensorAL1 = te::make_tensor(te::make_mem_ptr<te::location::l1, BF>(base), layoutAL1Tile);
            auto tensorBL1 = te::make_tensor(te::make_mem_ptr<te::location::l1, BF>(base + kAL1Bytes), layoutBL1Tile);
            te::copy(copyGm2L1, tensorAL1, gmA.slice(te::make_coord(int64_t(0), kBase + slot * kKL), te::make_shape(m, kKL)));
            te::copy(copyGm2L1, tensorBL1, gmB.slice(te::make_coord(slot * kKL, int64_t(0)), te::make_shape(kKL, kPackN)));
            AscendC::SetFlag<HardEvent::MTE2_MTE1>(slot);
        }

        for (int32_t slot = 0; slot < 2; ++slot) {
            AscendC::WaitFlag<HardEvent::MTE2_MTE1>(slot);
            const uint64_t aOff = static_cast<uint64_t>(slot) * (kAL1Bytes + kBL1Bytes);
            auto tensorAL1 = te::make_tensor(te::make_mem_ptr<te::location::l1, BF>(aOff), layoutAL1Tile);
            auto tensorBL1 = te::make_tensor(te::make_mem_ptr<te::location::l1, BF>(aOff + kAL1Bytes), layoutBL1Tile);
            auto tensorAL0 = te::make_tensor(te::make_mem_ptr<te::location::l0a, BF>(slot == 0 ? kL0ABase0 : kL0ABase1), layoutAL0);
            auto tensorBL0 = te::make_tensor(te::make_mem_ptr<te::location::l0b, BF>(slot == 0 ? kL0BBase0 : kL0BBase1), layoutBL0);
            te::copy(copyL12L0A, tensorAL0, tensorAL1);
            te::copy(copyL12L0B, tensorBL0, tensorBL1);
            AscendC::SetFlag<HardEvent::MTE1_M>(slot);
            AscendC::WaitFlag<HardEvent::MTE1_M>(slot);
            const te::unit_flag_mode uFlag = (slot == 1) ? te::unit_flag_mode::enable_update
                                                         : te::unit_flag_mode::enable_keep;
            te::mmad_params mp{static_cast<uint16_t>(m), static_cast<uint16_t>(kPackN),
                               static_cast<uint16_t>(kKL), uFlag, slot == 0};
            te::mmad(mmadAtom.with(mp), tensorL0C, tensorAL0, tensorBL0);
        }

        te::l0c_to_gm_params fpParams{te::unit_flag_mode::enable_update};
        te::copy(copyL0C2Gm.with(fpParams), gmCCol, tensorL0C);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetMMLayoutTransform(false);
    }
}

// 大批次 64 < M <= 128 路径（如 BS=16 M=96/128）：
// 将 48 KiB phi_hilo 一次性常驻 L1 [0..48 KiB) 并复用于两段 M-chunk（每段 <=64 行），彻底免读第二遍权重。
__aicore__ inline void RunCubeSplitKLargeM(
    uint64_t xAddr, uint64_t phiAddr, uint32_t tileId, int64_t m, uint64_t wsProjAddr)
{
    if ASCEND_IS_AIC {
        constexpr int64_t kChunkM = 64;
        constexpr int64_t kKL = 256;
        constexpr uint64_t kBL1Bytes = static_cast<uint64_t>(kPackN * kKL * 2);     // 24 KiB
        constexpr uint64_t kAL1Bytes = static_cast<uint64_t>(kChunkM * kKL * 2);    // 32 KiB
        constexpr uint64_t kAL1Base = 2ULL * kBL1Bytes;                              // 48 KiB
        static_assert(kAL1Base + 2ULL * kAL1Bytes <= AscendC::TOTAL_L1_SIZE, "L1 budget");

        AscendC::SetMMLayoutTransform(true);

        const int64_t kBase = static_cast<int64_t>(tileId) * kSliceK;
        auto layoutGmA = te::frame_layout_format<te::nd_ext_layout_ptn, AscendC::Std::Int<16>>{}(m, kFullK);
        auto gmA = te::make_tensor(
            te::make_mem_ptr<te::location::gm>(reinterpret_cast<__gm__ BF *>(xAddr)), layoutGmA);

        auto layoutGmB = te::frame_layout_format<te::dn_ext_layout_ptn, AscendC::Std::Int<16>>{}(kSliceK, kPackN);
        auto gmB = te::make_tensor(
            te::make_mem_ptr<te::location::gm>(
                reinterpret_cast<__gm__ BF *>(phiAddr) + static_cast<int64_t>(tileId) * kPackN * kSliceK),
            layoutGmB);
        gmB.set_l2_cache_hint(te::cache_mode::disable);

        auto layoutGmC = te::frame_layout_format<te::nd_ext_layout_ptn, AscendC::Std::Int<8>>{}(m, kTotalPartCols);
        auto gmC = te::make_tensor(
            te::make_mem_ptr<te::location::gm>(reinterpret_cast<__gm__ float *>(wsProjAddr)), layoutGmC);

        constexpr auto copyGm2L1 = te::make_copy(te::copy_gm_to_l1{});
        constexpr auto copyL12L0A = te::make_copy(te::copy_l1_to_l0a{});
        constexpr auto copyL12L0B = te::make_copy(te::copy_l1_to_l0b{});
        constexpr auto mmadAtom = te::make_mmad(te::mmad_operation{}, te::mmad_trait_default{});
        constexpr auto copyL0C2Gm = te::make_copy(te::copy_l0c_to_gm{});

        auto layoutBL1Tile = te::frame_layout_format<te::zn_layout_ptn, te::layout_trait_default<BF>>{}(kKL, kPackN);
        auto layoutBL0 = te::make_frame_layout<te::zn_layout_ptn, te::layout_trait_default<BF>>(kKL, kPackN);

        // 1. 一次性将两段 24 KiB 权重常驻 L1，两段 M-chunk 零重复读 GM。
        for (int32_t slot = 0; slot < 2; ++slot) {
            auto tensorBL1 = te::make_tensor(te::make_mem_ptr<te::location::l1, BF>(slot * kBL1Bytes), layoutBL1Tile);
            te::copy(copyGm2L1, tensorBL1, gmB.slice(te::make_coord(slot * kKL, int64_t(0)), te::make_shape(kKL, kPackN)));
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        // 2. 分两段 M-chunk（<=64 行）执行 Split-K GEMM 并经 unit_flag 直写 wsProj[m0..m0+mc)。
        for (int64_t m0 = 0; m0 < m; m0 += kChunkM) {
            const int64_t mc = (m - m0 < kChunkM) ? (m - m0) : kChunkM;
            auto layoutAL1Tile = te::frame_layout_format<te::nz_layout_ptn, te::layout_trait_default<BF>>{}(mc, kKL);
            auto layoutAL0 = te::make_frame_layout<te::nz_layout_ptn, te::layout_trait_default<BF>>(mc, kKL);
            auto layoutL0C = te::frame_layout_format<te::nz_layout_ptn, AscendC::Std::Int<16>>{}(mc, kPackN);
            auto tensorL0C = te::make_tensor(te::make_mem_ptr<te::location::l0c, float>(0ULL), layoutL0C);
            auto gmCChunk = gmC.slice(
                te::make_coord(m0, static_cast<int64_t>(tileId) * kPackN), te::make_shape(mc, kPackN));

            for (int32_t slot = 0; slot < 2; ++slot) {
                auto tensorAL1 = te::make_tensor(
                    te::make_mem_ptr<te::location::l1, BF>(kAL1Base + slot * kAL1Bytes), layoutAL1Tile);
                te::copy(copyGm2L1, tensorAL1, gmA.slice(te::make_coord(m0, kBase + slot * kKL), te::make_shape(mc, kKL)));
                AscendC::SetFlag<HardEvent::MTE2_MTE1>(slot);
            }
            for (int32_t slot = 0; slot < 2; ++slot) {
                AscendC::WaitFlag<HardEvent::MTE2_MTE1>(slot);
                auto tensorAL1 = te::make_tensor(
                    te::make_mem_ptr<te::location::l1, BF>(kAL1Base + slot * kAL1Bytes), layoutAL1Tile);
                auto tensorBL1 = te::make_tensor(
                    te::make_mem_ptr<te::location::l1, BF>(slot * kBL1Bytes), layoutBL1Tile);
                auto tensorAL0 = te::make_tensor(
                    te::make_mem_ptr<te::location::l0a, BF>(slot == 0 ? kL0ABase0 : kL0ABase1), layoutAL0);
                auto tensorBL0 = te::make_tensor(
                    te::make_mem_ptr<te::location::l0b, BF>(slot == 0 ? kL0BBase0 : kL0BBase1), layoutBL0);
                te::copy(copyL12L0A, tensorAL0, tensorAL1);
                te::copy(copyL12L0B, tensorBL0, tensorBL1);
                AscendC::SetFlag<HardEvent::MTE1_M>(slot);
                AscendC::WaitFlag<HardEvent::MTE1_M>(slot);
                const te::unit_flag_mode uFlag = (slot == 1) ? te::unit_flag_mode::enable_update
                                                             : te::unit_flag_mode::enable_keep;
                te::mmad_params mp{static_cast<uint16_t>(mc), static_cast<uint16_t>(kPackN),
                                   static_cast<uint16_t>(kKL), uFlag, slot == 0};
                te::mmad(mmadAtom.with(mp), tensorL0C, tensorAL0, tensorBL0);
            }
            te::l0c_to_gm_params fpParams{te::unit_flag_mode::enable_update};
            te::copy(copyL0C2Gm.with(fpParams), gmCChunk, tensorL0C);
            if (m0 + kChunkM < m) {
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetMMLayoutTransform(false);
    }
}

// 4 路累加向量计算单行 16384 个 BF16 元素的 FP32 平方和（Phase 1 与 AIC Cube 100% 重叠隐藏）。
__simd_vf__ inline void ComputeSqSum16384(__ubuf__ BF *xPtr, __ubuf__ float *sqOut)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    F a0, a1, a2, a3;
    for (uint16_t v = 0; v < 256; v += 4) {
        F x0, x1, x2, x3;
        LoadBF(x0, xPtr + (v + 0) * 64, all);
        LoadBF(x1, xPtr + (v + 1) * 64, all);
        LoadBF(x2, xPtr + (v + 2) * 64, all);
        LoadBF(x3, xPtr + (v + 3) * 64, all);
        if (v == 0) {
            Reg::Mul(a0, x0, x0, all);
            Reg::Mul(a1, x1, x1, all);
            Reg::Mul(a2, x2, x2, all);
            Reg::Mul(a3, x3, x3, all);
        } else {
            Reg::Mula(a0, x0, x0, all);
            Reg::Mula(a1, x1, x1, all);
            Reg::Mula(a2, x2, x2, all);
            Reg::Mula(a3, x3, x3, all);
        }
    }
    Reg::Add(a0, a0, a1, all);
    Reg::Add(a2, a2, a3, all);
    Reg::Add(a0, a0, a2, all);
    F sum;
    Reg::ReduceSum(sum, a0, all);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(sqOut, sum, first);
}

// 5 级树归约 32×48 FP32 分片并合并 Hi+Lo -> logits[0..23] + h_pre[0..3] + sig[0..7]。
__simd_vf__ inline void ReduceCubeAndLogits(
    __ubuf__ float *part, __ubuf__ float *sqPtr, __ubuf__ float *alphaVec, __ubuf__ float *bias,
    __ubuf__ float *logitsOut, __ubuf__ float *sigOut, __ubuf__ float *preOut,
    float normEps, float hcEps)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint32_t step = 16u; step >= 4u; step >>= 1) {
        const uint32_t elems = step * 48u;
        for (uint32_t off = 0u; off < elems; off += 64u) {
            F a, b;
            Reg::LoadAlign(a, part + off);
            Reg::LoadAlign(b, part + elems + off);
            Reg::Add(a, a, b, all);
            Reg::StoreAlign(part + off, a, all);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
    {
        F a0, b0, a1, b1;
        uint32_t c32 = 32u;
        auto m32 = Reg::UpdateMask<float>(c32);
        Reg::LoadAlign(a0, part);
        Reg::LoadAlign(b0, part + 96);
        Reg::Add(a0, a0, b0, all);
        Reg::StoreAlign(part, a0, all);
        Reg::LoadAlign(a1, part + 64);
        Reg::LoadAlign(b1, part + 160);
        Reg::Add(a1, a1, b1, m32);
        Reg::StoreAlign(part + 64, a1, m32);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
    {
        uint32_t c48 = 48u;
        auto m48 = Reg::UpdateMask<float>(c48);
        F a, b;
        Reg::LoadAlign(a, part);
        Reg::LoadAlign(b, part + 48);
        Reg::Add(a, a, b, m48);
        Reg::StoreAlign(part, a, m48);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    uint32_t c24 = 24u, c8 = 8u, c4 = 4u;
    auto m24 = Reg::UpdateMask<float>(c24);
    auto m8 = Reg::UpdateMask<float>(c8);
    auto m4 = Reg::UpdateMask<float>(c4);

    // part[0..23] 为 phi_hi 累加值，part[24..47] 为 phi_lo 累加值（24*4=96B 严格 32B 对齐）。
    F hi, lo, proj, var, inv, aVec, bVec, logits, sig, pre, one;
    Reg::Duplicate(one, 1.0f);
    Reg::LoadAlign(hi, part);
    Reg::LoadAlign(lo, part + 24);
    Reg::Add(proj, hi, lo, m24);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(var, sqPtr);
    InverseRms<16384>(inv, var, normEps, all);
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
    Reg::Adds(pre, sig, hcEps, m4);
    Reg::StoreAlign(preOut, pre, m4);
}

// 列归一化公共过程：4 路 ReduceSum -> 1 次向量 VDIV -> 4 路广播乘法。
__simd_callee__ inline void NormSinkhornCols(
    F &c0, F &c1, F &c2, F &c3, F &one, __ubuf__ float *tmp, float hcEps,
    Reg::MaskReg &m4, Reg::MaskReg &first)
{
    F s0, s1, s2, s3, colSum, colInv, k0, k1, k2, k3;
    Reg::ReduceSum(s0, c0, m4);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmp + 0u, s0, first);
    Reg::ReduceSum(s1, c1, m4);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmp + 1u, s1, first);
    Reg::ReduceSum(s2, c2, m4);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmp + 2u, s2, first);
    Reg::ReduceSum(s3, c3, m4);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmp + 3u, s3, first);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign(colSum, tmp);
    Reg::Adds(colSum, colSum, hcEps, m4);
    Reg::Div(colInv, one, colSum, m4);
    Reg::StoreAlign(tmp, colInv, m4);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(k0, tmp + 0u);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(k1, tmp + 1u);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(k2, tmp + 2u);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(k3, tmp + 3u);
    Reg::Mul(c0, c0, k0, m4);
    Reg::Mul(c1, c1, k1, m4);
    Reg::Mul(c2, c2, k2, m4);
    Reg::Mul(c3, c3, k3, m4);
}

// V2 列主序 20 步向量化 Sinkhorn：
// cols4 布局为 4 个 4 元列向量 cols4[j*8 + r] (j=0..3, r=0..3)，行归约纯向量 0 ReduceSum，
// 剥离 iter=0 消除全部循环分支，总 VDIV 由 100 压降至 40。
__simd_vf__ inline void Sinkhorn20ColMajor(__ubuf__ float *cols4, __ubuf__ float *tmp, float hcEps)
{
    uint32_t c4 = 4u;
    auto m4 = Reg::UpdateMask<float>(c4);
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();

    F c0, c1, c2, c3, one;
    Reg::Duplicate(one, 1.0f);
    Reg::LoadAlign(c0, cols4 + 0u);
    Reg::LoadAlign(c1, cols4 + 8u);
    Reg::LoadAlign(c2, cols4 + 16u);
    Reg::LoadAlign(c3, cols4 + 24u);

    // 3 条 VMAX 计算全部 4 行最大值（零 ReduceMax、零 LocalMemBar），随后 exp(x - rowMax)。
    F mx01, mx23, rowMax;
    Reg::Max(mx01, c0, c1, m4);
    Reg::Max(mx23, c2, c3, m4);
    Reg::Max(rowMax, mx01, mx23, m4);
    Reg::Sub(c0, c0, rowMax, m4);
    Reg::Sub(c1, c1, rowMax, m4);
    Reg::Sub(c2, c2, rowMax, m4);
    Reg::Sub(c3, c3, rowMax, m4);
    Reg::Exp(c0, c0, m4);
    Reg::Exp(c1, c1, m4);
    Reg::Exp(c2, c2, m4);
    Reg::Exp(c3, c3, m4);

    // iter == 0（剥离循环外，无分支）：r = r / rowSum + hcEps，再做列归一化。
    {
        F s01, s23, rSum, rInv;
        Reg::Add(s01, c0, c1, m4);
        Reg::Add(s23, c2, c3, m4);
        Reg::Add(rSum, s01, s23, m4);
        Reg::Div(rInv, one, rSum, m4);
        Reg::Mul(c0, c0, rInv, m4);
        Reg::Mul(c1, c1, rInv, m4);
        Reg::Mul(c2, c2, rInv, m4);
        Reg::Mul(c3, c3, rInv, m4);
        Reg::Adds(c0, c0, hcEps, m4);
        Reg::Adds(c1, c1, hcEps, m4);
        Reg::Adds(c2, c2, hcEps, m4);
        Reg::Adds(c3, c3, hcEps, m4);
        NormSinkhornCols(c0, c1, c2, c3, one, tmp, hcEps, m4, first);
    }

    // iter == 1..19（零分支）：r = r / (rowSum + hcEps)，再做列归一化。
    for (uint32_t iter = 1u; iter < 20u; ++iter) {
        F s01, s23, rSum, rInv;
        Reg::Add(s01, c0, c1, m4);
        Reg::Add(s23, c2, c3, m4);
        Reg::Add(rSum, s01, s23, m4);
        Reg::Adds(rSum, rSum, hcEps, m4);
        Reg::Div(rInv, one, rSum, m4);
        Reg::Mul(c0, c0, rInv, m4);
        Reg::Mul(c1, c1, rInv, m4);
        Reg::Mul(c2, c2, rInv, m4);
        Reg::Mul(c3, c3, rInv, m4);
        NormSinkhornCols(c0, c1, c2, c3, one, tmp, hcEps, m4, first);
    }

    Reg::StoreAlign(cols4 + 0u, c0, m4);
    Reg::StoreAlign(cols4 + 8u, c1, m4);
    Reg::StoreAlign(cols4 + 16u, c2, m4);
    Reg::StoreAlign(cols4 + 24u, c3, m4);
}

// V2 四流混合并单遍同步累计 BF16 hin 平方和，省去下游 Normalize<4096> 的整遍 UB 读取与归约。
__simd_vf__ inline void MixStreamsFromUb(
    __ubuf__ BF *x, __ubuf__ float *prePtr, __ubuf__ BF *dst, __ubuf__ float *hinSqOut)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    F p0, p1, p2, p3;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(p0, prePtr + 0);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(p1, prePtr + 1);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(p2, prePtr + 2);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(p3, prePtr + 3);
    F sq0, sq1;
    for (uint16_t i = 0; i < 64; ++i) {
        F s0, s1, s2, s3, acc, rf;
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
        // 与下游读取 BF16 hin 算平方和完全等价，零额外 UB 读。
        Reg::Cast<float, BF, Even>(rf, rounded, all);
        if (i == 0) {
            Reg::Mul(sq0, rf, rf, all);
        } else if (i == 1) {
            Reg::Mul(sq1, rf, rf, all);
        } else if ((i & 1u) == 0u) {
            Reg::Mula(sq0, rf, rf, all);
        } else {
            Reg::Mula(sq1, rf, rf, all);
        }
    }
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    F sum;
    Reg::Add(sq0, sq0, sq1, all);
    Reg::ReduceSum(sum, sq0, all);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(hinSqOut, sum, first);
}

// 消费 MixStreamsFromUb 已预累计的 hinSqOut，单遍完成 4096 列 RMSNorm。
__simd_vf__ inline void NormalizeFromSqSum4096(
    __ubuf__ BF *hin, __ubuf__ BF *weight, __ubuf__ float *hinSqPtr, __ubuf__ BF *norm, float eps)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    F var, inv;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(var, hinSqPtr);
    InverseRms<4096>(inv, var, eps, all);
    for (uint16_t i = 0; i < 64; ++i) {
        F a, b;
        B rounded;
        LoadBF(a, hin + i * 64, all);
        LoadBF(b, weight + i * 64, all);
        Reg::Mul(a, a, inv, all);
        Reg::Mul(a, a, b, all);
        Reg::Cast<BF, float, ToBF>(rounded, a, all);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(norm + i * 64, rounded, all);
    }
}

__aicore__ inline void RunAivFused(
    const __gm__ uint64_t *ios, uint32_t tileId, const MhcCubeArgs &cfg, uint64_t wsProjAddr)
{
    if ASCEND_IS_AIV {
        const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
        const uint32_t aivId = tileId * 2U + sub;
        const uint32_t rows = cfg.rows;
        const bool writeRouted = (cfg.dualMx != 0U);

        GlobalTensor<BF> xGm, gammaGm, outGm;
        GlobalTensor<float> alphaGm, biasGm, wsProjGm, postGm, resGm;
        GlobalTensor<uint8_t> sharedGm, sharedScaleGm, routedGm, routedScaleGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[0]));
        alphaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[2]));
        biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[3]));
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[4]));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[5]));
        sharedGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[6]));
        sharedScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[7]));
        routedGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[8]));
        routedScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[9]));
        postGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[10]));
        resGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ios[11]));
        wsProjGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(wsProjAddr));

        // 紧凑 UB 排布（总占用 ~73 KiB << 248 KiB，全部 32B 对齐）。
        LocalTensor<float> alphaUb(TPosition::VECCALC, 0, 8);
        LocalTensor<float> alphaVecUb(TPosition::VECCALC, 32, 64);
        LocalTensor<float> biasUb(TPosition::VECCALC, 288, 64);
        LocalTensor<float> preUb(TPosition::VECCALC, 544, 8);
        LocalTensor<float> logitsUb(TPosition::VECCALC, 576, 64);
        LocalTensor<float> sigUb(TPosition::VECCALC, 832, 64);
        LocalTensor<float> postUb(TPosition::VECCALC, 1088, 8);
        LocalTensor<float> cols4Ub(TPosition::VECCALC, 1120, 64);
        LocalTensor<float> workF(TPosition::VECCALC, 1376, 64);
        LocalTensor<float> sqUb(TPosition::VECCALC, 1632, 32);
        LocalTensor<float> resOutUb(TPosition::VECCALC, 1760, 32);  // 连续 16 float 输出缓冲（64B）
        LocalTensor<BF> gammaUb(TPosition::VECCALC, 1888, 4096);
        LocalTensor<float> partUb(TPosition::VECCALC, 10080, 1536);
        LocalTensor<BF> xUb(TPosition::VECCALC, 16224, 16384);
        LocalTensor<BF> hinUb(TPosition::VECCALC, 48992, 4096);
        LocalTensor<BF> normUb(TPosition::VECCALC, 57184, 4096);

        auto *alphaVecPtr = reinterpret_cast<__ubuf__ float *>(alphaVecUb.GetPhyAddr());
        auto *biasPtr = reinterpret_cast<__ubuf__ float *>(biasUb.GetPhyAddr());
        auto *prePtr = reinterpret_cast<__ubuf__ float *>(preUb.GetPhyAddr());
        auto *logitsPtr = reinterpret_cast<__ubuf__ float *>(logitsUb.GetPhyAddr());
        auto *sigPtr = reinterpret_cast<__ubuf__ float *>(sigUb.GetPhyAddr());
        auto *cols4Ptr = reinterpret_cast<__ubuf__ float *>(cols4Ub.GetPhyAddr());
        auto *workPtr = reinterpret_cast<__ubuf__ float *>(workF.GetPhyAddr());
        auto *sqPtr = reinterpret_cast<__ubuf__ float *>(sqUb.GetPhyAddr());
        auto *gammaPtr = reinterpret_cast<__ubuf__ BF *>(gammaUb.GetPhyAddr());
        auto *partPtr = reinterpret_cast<__ubuf__ float *>(partUb.GetPhyAddr());
        auto *xPtr = reinterpret_cast<__ubuf__ BF *>(xUb.GetPhyAddr());
        auto *hinPtr = reinterpret_cast<__ubuf__ BF *>(hinUb.GetPhyAddr());
        auto *normPtr = reinterpret_cast<__ubuf__ BF *>(normUb.GetPhyAddr());

        // Phase 1（与 32 AIC Cube GEMM 100% 重叠）：预载参数与首行 x[aivId] 并完成平方和计算。
        const bool hasFirstRow = (aivId < rows);
        const DataCopyPadExtParams<float> padF{false, 0, 0, 0};
        if (hasFirstRow) {
            DataCopyPad(alphaUb, alphaGm, DataCopyExtParams{1, 12, 0, 0, 0}, padF);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            DataCopyPad(biasUb, biasGm, DataCopyExtParams{1, 96, 0, 0, 0}, padF);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            DataCopy(gammaUb, gammaGm, 4096);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            DataCopy(xUb, xGm[aivId * 16384u], 16384u);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            const float a0 = alphaUb.GetValue(0);
            const float a1 = alphaUb.GetValue(1);
            const float a2 = alphaUb.GetValue(2);
            for (uint32_t i = 0; i < 4; ++i) alphaVecUb.SetValue(i, a0);
            for (uint32_t i = 4; i < 8; ++i) alphaVecUb.SetValue(i, a1);
            for (uint32_t i = 8; i < 24; ++i) alphaVecUb.SetValue(i, a2);
            SetFlag<HardEvent::S_V>(EVENT_ID1);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ComputeSqSum16384(xPtr, sqPtr);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }

        // 等待配对 AIC 完成 wsProj 落盘与 dsb -> 全 64 AIV 过单次 mode=0 硬件栅栏 (flag 5)。
        CrossCoreWaitFlag<kIntraMode, PIPE_MTE2>(kCubeDoneFlag);
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<0, PIPE_MTE3>(kAivAllFlag);
        CrossCoreWaitFlag<0, PIPE_S>(kAivAllFlag);

        const int64_t prevOverflow = hasFirstRow ? EnableMxSaturation() : 0;
        const DataCopyExtParams scaleRecords{16, 8, 0, 0, 0};

        if (hasFirstRow) {
            for (uint32_t row = aivId; row < rows; row += 64U) {
                if (row != aivId) {
                    // 仅 rows > 64（如 BS=16）触发第二行：排空上一行写回后再重读 x[row] 并算平方和。
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(xUb, xGm[row * 16384u], 16384u);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    ComputeSqSum16384(xPtr, sqPtr);
                    PipeBarrier<PIPE_V>();
                }
                DataCopy(partUb, wsProjGm[row * static_cast<uint32_t>(kTotalPartCols)], static_cast<uint32_t>(kTotalPartCols));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

                ReduceCubeAndLogits(partPtr, sqPtr, alphaVecPtr, biasPtr, logitsPtr, sigPtr, prePtr,
                                    cfg.normEps, cfg.hcEps);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                PipeBarrier<PIPE_V>();

                // 热路径：MixStreams + 同步累加 hinSq -> 单遍 RMSNorm + 单/双路 MXFP8 并先发 MTE3 写出。
                MixStreamsFromUb(xPtr, prePtr, hinPtr, workPtr);
                LocalTensor<uint8_t> q0Ub(TPosition::VECCALC, 65376, 4096);
                LocalTensor<uint8_t> q1Ub(TPosition::VECCALC, 69472, 4096);
                LocalTensor<uint8_t> s0Ub(TPosition::VECCALC, 73568, 512);
                LocalTensor<uint8_t> s1Ub(TPosition::VECCALC, 74080, 512);
                PipeBarrier<PIPE_V>();
                NormalizeFromSqSum4096(hinPtr, gammaPtr, workPtr, normPtr, cfg.rmsEps);
                PipeBarrier<PIPE_V>();
                if (writeRouted) {
                    Dual(normPtr, reinterpret_cast<__ubuf__ uint8_t *>(q0Ub.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint8_t *>(s0Ub.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint8_t *>(q1Ub.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint8_t *>(s1Ub.GetPhyAddr()), 16);
                } else {
                    Single(normPtr, reinterpret_cast<__ubuf__ uint8_t *>(q0Ub.GetPhyAddr()),
                           reinterpret_cast<__ubuf__ uint8_t *>(s0Ub.GetPhyAddr()), 16);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(outGm[row * 4096u], normUb, 4096u);
                DataCopy(sharedGm[row * 4096u], q0Ub, 4096u);
                DataCopyPad(sharedScaleGm[row * 128u], s0Ub, scaleRecords);
                if (writeRouted) {
                    DataCopy(routedGm[row * 4096u], q1Ub, 4096u);
                    DataCopyPad(routedScaleGm[row * 128u], s1Ub, scaleRecords);
                }

                // 主路径已发射 MTE3，复用 workPtr 执行列主序 20 步向量化 Sinkhorn 并连续 64B 写回 h_res。
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for (uint32_t i = 0; i < 4; ++i) {
                    postUb.SetValue(i, 2.0f * sigUb.GetValue(4 + i));
                }
                for (uint32_t c = 0; c < 4; ++c) {
                    for (uint32_t r = 0; r < 4; ++r) {
                        cols4Ub.SetValue(c * 8u + r, logitsUb.GetValue(8u + r * 4u + c));
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                Sinkhorn20ColMajor(cols4Ptr, workPtr, cfg.hcEps);
                SetFlag<HardEvent::V_S>(EVENT_ID1);

                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                DataCopyPad(postGm[row * 4u], postUb, DataCopyExtParams{1, 16, 0, 0, 0});

                WaitFlag<HardEvent::V_S>(EVENT_ID1);
                for (uint32_t r = 0; r < 4; ++r) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        resOutUb.SetValue(r * 4u + c, cols4Ub.GetValue(c * 8u + r));
                    }
                }
                SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
                DataCopy(resGm[row * 16u], resOutUb, 16u);
            }
        }

        PipeBarrier<PIPE_ALL>();
        if (hasFirstRow) {
            RestoreMxOverflow(prevOverflow);
        }
        // 确保写回 GM 全局可见，全 64 AIV 汇聚后通知配对 AIC 退出，避免下层复用 wsProj 或串层碰撞。
        dsb(DSB_ALL);
        CrossCoreSetFlag<0, PIPE_MTE3>(kAivDoneAllFlag);
        CrossCoreWaitFlag<0, PIPE_S>(kAivDoneAllFlag);
        CrossCoreSetFlag<kIntraMode, PIPE_MTE3>(kAivDoneFlag);
    }
}

__aicore__ inline void RunEntry(
    const __gm__ uint64_t *ios, const __gm__ uint8_t *args, uint16_t tileId, uint16_t tileCnt)
{
    if (!ios || !args || tileCnt != 32U || tileId >= tileCnt) {
        return;
    }
    const auto *tiling = reinterpret_cast<const __gm__ MhcCubeArgs *>(args);
    const MhcCubeArgs cfg{tiling->normEps, tiling->hcEps, tiling->rmsEps, tiling->rows, tiling->dualMx, 0U, 0U, 0U};
    if (cfg.rows == 0U || cfg.rows > 128U) {
        return;
    }
    // ios 末尾（5 in + 7 out 之后）为 scratch 工作区指针 ios[12]。
    const uint64_t wsProjAddr = ios[12];
    if ASCEND_IS_AIC {
        if (cfg.rows <= 64U) {
            RunCubeSplitK(ios[0], ios[1], tileId, static_cast<int64_t>(cfg.rows), wsProjAddr);
        } else {
            RunCubeSplitKLargeM(ios[0], ios[1], tileId, static_cast<int64_t>(cfg.rows), wsProjAddr);
        }
        dsb(DSB_ALL);
        AscendC::CrossCoreSetFlag<kIntraMode, PIPE_FIX>(kCubeDoneFlag);
        AscendC::CrossCoreSetFlag<kIntraMode, PIPE_FIX>(static_cast<uint16_t>(kCubeDoneFlag + kSecondSubcore));
        AscendC::CrossCoreWaitFlag<kIntraMode, PIPE_MTE2>(kAivDoneFlag);
        AscendC::CrossCoreWaitFlag<kIntraMode, PIPE_MTE2>(static_cast<uint16_t>(kAivDoneFlag + kSecondSubcore));
    }
    if ASCEND_IS_AIV {
        RunAivFused(ios, tileId, cfg, wsProjAddr);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace MhcCube

extern "C" __attribute__((noinline)) __aicore__ void mhc_cube_dual_mx_impl_v2(
    const __gm__ uint64_t *ios, const __gm__ uint8_t *args, uint16_t tileId, uint16_t tileCnt)
{
    MhcCube::RunEntry(ios, args, tileId, tileCnt);
}

extern "C" __global__ __aicore__ void mhc_cube_dual_mx()
{
    mhc_cube_dual_mx_impl_v2(nullptr, nullptr, 0, 0);
}
