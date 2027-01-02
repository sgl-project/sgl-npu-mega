/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * BladeRT is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of the Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

// 1-Barrier Leader 尾融合辅助实现：在行对齐 AllReduce+MhcPost+Pre4（rows=4..8, 64 AIV）尾部
// 复用 6 MiB 对称缓冲区末尾 24 KiB 本地双槽乒乓区，通过无环多对一轻量自旋 + dsb(DSB_ALL)
// （保持 BladeRT fixed_vector_lanes=True, sync_all=False 零死锁契约），由每行 lane==0 重负载核作 Leader
// （与同批重负载核同周期汇合，避免轻负载核提前自旋冲击 L2），复用 phi_ub_buf (32 KiB) 读取 L2 热残差并直接完成 ReducePre16 + MixStreams + RMSNorm + [Single/Dual MXFP8]（0-ULP）。
#ifndef MK_P2P_MHC_SINKHORN_TAIL_H
#define MK_P2P_MHC_SINKHORN_TAIL_H

#include "p2p_channel_layout.h"
#include "mhc_reduce.h"

namespace p2p_tail {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using MxQuant::BF;
using MxQuant::B;
using MxQuant::F;
using MxQuant::EnableMxSaturation;
using MxQuant::RestoreMxOverflow;
using MxQuant::LoadBF;
using MxQuant::InverseRms;
using MxQuant::Single;
using MxQuant::Dual;
using mk::operators::mhc_reduce::ReducePreOnly;

using p2p_chan::kTailPreDataOff;
using p2p_chan::kTailFlagOff;
using p2p_chan::BitsToFloat;

// 整行 4096 维 RMSNorm（2048-pair 折半平方和 + CANN 9.2 InverseRms<4096>，支持 BF16 或 FP32 输入，0-ULP 对齐）。
template <typename InT>
__simd_callee__ inline void RmsNormFromPartial4096(
    __ubuf__ InT *xIn, __ubuf__ BF *gamma, __ubuf__ float *partial,
    __ubuf__ BF *normDst, float rmsEps)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    uint32_t count = 32U;
    MaskReg active = UpdateMask<float>(count);
    F a, sum, var, inv;
    LoadAlign(a, partial);
    ReduceSum(sum, a, active);
    Duplicate(var, sum, all);
    InverseRms<4096>(inv, var, rmsEps, all);

    for (uint16_t i = 0U; i < 64U; i += 2U) {
        const uint32_t o0 = i * 64U;
        const uint32_t o1 = o0 + 64U;
        F x0, x1, w0, w1;
        B r0, r1;
        if constexpr (sizeof(InT) == sizeof(float)) {
            LoadAlign(x0, xIn + o0);
            LoadBF(w0, gamma + o0, all);
            LoadAlign(x1, xIn + o1);
            LoadBF(w1, gamma + o1, all);
        } else {
            LoadBF(x0, xIn + o0, all);
            LoadBF(w0, gamma + o0, all);
            LoadBF(x1, xIn + o1, all);
            LoadBF(w1, gamma + o1, all);
        }
        Mul(x0, x0, inv, all);
        Mul(x1, x1, inv, all);
        Mul(x0, x0, w0, all);
        Mul(x1, x1, w1, all);
        Cast<BF, float, MxQuant::ToBF>(r0, x0, all);
        Cast<BF, float, MxQuant::ToBF>(r1, x1, all);
        StoreAlign<BF, StoreDist::DIST_PACK_B32>(normDst + o0, r0, all);
        StoreAlign<BF, StoreDist::DIST_PACK_B32>(normDst + o1, r1, all);
    }
}

// 单遍融合 4 流混合 + 2048 成对折半平方和 + RMSNorm（省去 1 次 hin 重读与 PipeBarrier，保持 0-ULP）
template <bool DoRms>
__simd_vf__ inline void MixAndNormalizeFull4096(
    __ubuf__ BF *yFull, __ubuf__ float *prePtr, __ubuf__ BF *gamma,
    __ubuf__ float *partial, __ubuf__ BF *hinUb, __ubuf__ BF *normDst, float rmsEps)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    F p0, p1, p2, p3;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(p0, prePtr + 0U);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(p1, prePtr + 1U);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(p2, prePtr + 2U);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(p3, prePtr + 3U);

    for (uint16_t i = 0; i < 32U; ++i) {
        const uint32_t o0 = i * 64U;
        const uint32_t o1 = 2048U + o0;
        F s0, s1, s2, s3, acc0, acc1, hf0, hf1, sum;
        B r0, r1;

        LoadBF(s0, yFull + o0, all);
        LoadBF(s1, yFull + 4096U + o0, all);
        LoadBF(s2, yFull + 8192U + o0, all);
        LoadBF(s3, yFull + 12288U + o0, all);
        Mul(acc0, s0, p0, all);
        Mula(acc0, s1, p1, all);
        Mula(acc0, s2, p2, all);
        Mula(acc0, s3, p3, all);
        Cast<BF, float, MxQuant::ToBF>(r0, acc0, all);
        StoreAlign<BF, StoreDist::DIST_PACK_B32>(hinUb + o0, r0, all);

        LoadBF(s0, yFull + o1, all);
        LoadBF(s1, yFull + 4096U + o1, all);
        LoadBF(s2, yFull + 8192U + o1, all);
        LoadBF(s3, yFull + 12288U + o1, all);
        Mul(acc1, s0, p0, all);
        Mula(acc1, s1, p1, all);
        Mula(acc1, s2, p2, all);
        Mula(acc1, s3, p3, all);
        Cast<BF, float, MxQuant::ToBF>(r1, acc1, all);
        StoreAlign<BF, StoreDist::DIST_PACK_B32>(hinUb + o1, r1, all);

        if constexpr (DoRms) {
            Cast<float, BF, MxQuant::Even>(hf0, r0, all);
            Cast<float, BF, MxQuant::Even>(hf1, r1, all);
            Mul(hf0, hf0, hf0, all);
            Mul(hf1, hf1, hf1, all);
            Add(hf0, hf0, hf1, all);
            ReduceSum(sum, hf0, all);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(partial + i, sum, first);
        }
    }
    if constexpr (DoRms) {
        RmsNormFromPartial4096(hinUb, gamma, partial, normDst, rmsEps);
    }
}

// 尾融合 Leader 核 UB 布局（RmsNorm +26688B，Single +31296B，Dual +35904B；总 UB <= 90.3 KiB / 248 KiB）
struct MhcSinkhornTailUb {
    AscendC::TBuf<AscendC::TPosition::VECCALC> alpha_buf, bias_buf, pre_buf, part_buf, row_poll_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gamma_buf, hin_buf, norm_buf, work_buf;
    AscendC::LocalTensor<float> alpha, bias, pre, part, work;
    AscendC::LocalTensor<bfloat16_t> gamma, hin, norm;
    AscendC::LocalTensor<uint64_t> row_poll;
#if MK_FUSE_MHC_SINKHORN >= 2
    AscendC::TBuf<AscendC::TPosition::VECCALC> q0_buf, s0_buf;
    AscendC::LocalTensor<uint8_t> q0, s0;
#if MK_FUSE_MHC_SINKHORN == 3
    AscendC::TBuf<AscendC::TPosition::VECCALC> q1_buf, s1_buf;
    AscendC::LocalTensor<uint8_t> q1, s1;
#endif
#endif

    __aicore__ inline void Init(AscendC::TPipe &pipe)
    {
        pipe.InitBuffer(alpha_buf, 32U);
        pipe.InitBuffer(bias_buf, 64U * sizeof(float));
        pipe.InitBuffer(pre_buf, 8U * sizeof(float));
        pipe.InitBuffer(part_buf, 16U * 8U * sizeof(float));
        pipe.InitBuffer(row_poll_buf, 16U * 64U);
        pipe.InitBuffer(gamma_buf, 4096U * sizeof(bfloat16_t));
        pipe.InitBuffer(hin_buf, 4096U * sizeof(bfloat16_t));
        pipe.InitBuffer(norm_buf, 4096U * sizeof(bfloat16_t));
        pipe.InitBuffer(work_buf, 64U * sizeof(float));
        alpha = alpha_buf.Get<float>();
        bias = bias_buf.Get<float>();
        pre = pre_buf.Get<float>();
        part = part_buf.Get<float>();
        row_poll = row_poll_buf.Get<uint64_t>();
        gamma = gamma_buf.Get<bfloat16_t>();
        hin = hin_buf.Get<bfloat16_t>();
        norm = norm_buf.Get<bfloat16_t>();
        work = work_buf.Get<float>();
#if MK_FUSE_MHC_SINKHORN >= 2
        pipe.InitBuffer(q0_buf, 4096U);
        pipe.InitBuffer(s0_buf, 512U);
        q0 = q0_buf.Get<uint8_t>();
        s0 = s0_buf.Get<uint8_t>();
#if MK_FUSE_MHC_SINKHORN == 3
        pipe.InitBuffer(q1_buf, 4096U);
        pipe.InitBuffer(s1_buf, 512U);
        q1 = q1_buf.Get<uint8_t>();
        s1 = s1_buf.Get<uint8_t>();
#endif
#endif
    }
};

// 1-Barrier Leader 行内同步：选取本行 lane==0 作 Leader（与重负载核同步到达，避免提前自旋冲击 L2）；
// 非 leader 核经 PipeBarrier<PIPE_MTE3>() + dsb(DSB_ALL) 保证 y_ptr + pre_wr_gm 先于 64B 隔离 flag 落盘后立即退出；
// Leader 轮询 1..n_cores-1 全部到达后执行 MTE3_MTE2(0) 排空自身 MTE3 写入，杜绝自读旧残差与跨核弱序竞争。
static __aicore__ inline bool SyncPre4ToRowLeader(
    uint64_t local_base, uint32_t slot, uint32_t row_start,
    uint32_t lane, uint32_t n_cores, uint32_t k0, uint32_t k_cnt, uint64_t epoch,
    AscendC::LocalTensor<float> pre_out_ub_lt,
    AscendC::LocalTensor<uint64_t> flag_ub,
    AscendC::LocalTensor<uint64_t> row_poll_ub)
{
    const uint64_t row_pre_addr =
        local_base + kTailPreDataOff + static_cast<uint64_t>(slot) * 4096ULL +
        static_cast<uint64_t>(row_start) * 512ULL;
    AscendC::GlobalTensor<float> pre_wr_gm;
    pre_wr_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ float *>(row_pre_addr + static_cast<uint64_t>(k0) * 32ULL), k_cnt * 8U);
    AscendC::DataCopy(pre_wr_gm, pre_out_ub_lt, k_cnt * 8U);
    AscendC::PipeBarrier<PIPE_MTE3>();
    dsb(DSB_ALL);

    return p2p_chan::SyncRowCoresToLeader<1>(
        local_base, slot, row_start, lane, n_cores, epoch, flag_ub, row_poll_ub);
}

// 公共单/双路 MXFP8 饱和量化与 4096B+128B 写回封装（供 mhc_sinkhorn_tail 与 add_rms 尾核共享）。
template <bool DualMode, int Mte3EventId>
static __aicore__ inline void QuantizeAndStoreMx4096(
    AscendC::LocalTensor<bfloat16_t> norm_ub,
    AscendC::LocalTensor<uint8_t> q0_ub, AscendC::LocalTensor<uint8_t> s0_ub,
    __gm__ uint8_t *q0_ptr, __gm__ uint8_t *s0_ptr,
    AscendC::LocalTensor<uint8_t> q1_ub, AscendC::LocalTensor<uint8_t> s1_ub,
    __gm__ uint8_t *q1_ptr, __gm__ uint8_t *s1_ptr,
    uint32_t row)
{
    const int64_t prev_overflow = EnableMxSaturation();
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (DualMode) {
        Dual(
            (__ubuf__ bfloat16_t *)norm_ub.GetPhyAddr(),
            (__ubuf__ uint8_t *)q0_ub.GetPhyAddr(),
            (__ubuf__ uint8_t *)s0_ub.GetPhyAddr(),
            (__ubuf__ uint8_t *)q1_ub.GetPhyAddr(),
            (__ubuf__ uint8_t *)s1_ub.GetPhyAddr(), 16U);
    } else {
        Single(
            (__ubuf__ bfloat16_t *)norm_ub.GetPhyAddr(),
            (__ubuf__ uint8_t *)q0_ub.GetPhyAddr(),
            (__ubuf__ uint8_t *)s0_ub.GetPhyAddr(), 16U);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Mte3EventId);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Mte3EventId);
    const AscendC::DataCopyExtParams scale_rec{16, 8, 0, 0, 0};
    {
        AscendC::GlobalTensor<uint8_t> q0_gm, s0_gm;
        q0_gm.SetGlobalBuffer(q0_ptr + row * 4096U, 4096U);
        s0_gm.SetGlobalBuffer(s0_ptr + row * 128U, 128U);
        AscendC::DataCopy(q0_gm, q0_ub, 4096U);
        AscendC::DataCopyPad(s0_gm, s0_ub, scale_rec);
    }
    if constexpr (DualMode) {
        AscendC::GlobalTensor<uint8_t> q1_gm, s1_gm;
        q1_gm.SetGlobalBuffer(q1_ptr + row * 4096U, 4096U);
        s1_gm.SetGlobalBuffer(s1_ptr + row * 128U, 128U);
        AscendC::DataCopy(q1_gm, q1_ub, 4096U);
        AscendC::DataCopyPad(s1_gm, s1_ub, scale_rec);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    RestoreMxOverflow(prev_overflow);
}

}  // namespace p2p_tail

#endif  // MK_P2P_MHC_SINKHORN_TAIL_H
