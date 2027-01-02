/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * BladeRT is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

// 共享 6 MiB OneShot P2P 对称通道内存排布与跨核/行内同步公共原语。
#ifndef MK_P2P_CHANNEL_LAYOUT_H
#define MK_P2P_CHANNEL_LAYOUT_H

#include "p2p_mhc_post_common.h"

namespace p2p_chan {

// 6 MiB 对称缓冲区固定布局：
//   [0, 4096 KiB)      : 2 个 2 MiB ping-pong 数据槽；每个槽尾部 [1536 KiB, 2048 KiB) 为 Direct-Push 行对齐区
//   [4096, 4352 KiB)   : 跨卡 64-lane 双槽 flag 区
//   [4352, 4416 KiB)   : 本卡 64-lane 单调 epoch 区
//   [4416, 4480 KiB)   : 行内 Pre4 部分和双槽乒乓区（8 KiB）
//   [4480, 4544 KiB)   : 行内 Leader 本地双槽同步 flag 区（16 KiB）
//   [4544, 4800 KiB)   : 行内双槽 FP32 残差和缓冲区（256 KiB）
static constexpr uint64_t kSlotStrideBytes   = 2048ULL * 1024ULL;
static constexpr uint64_t kRowAlignBaseBytes = 1536ULL * 1024ULL;
static constexpr uint64_t kFlagBaseOffset    = 4096ULL * 1024ULL;
static constexpr uint64_t kEpochBaseOffset   = 4352ULL * 1024ULL;
static constexpr uint64_t kTailPreDataOff    = 4416ULL * 1024ULL;
static constexpr uint64_t kTailFlagOff       = 4480ULL * 1024ULL;
static constexpr uint64_t kAddF32Off         = 4544ULL * 1024ULL;

static __aicore__ inline float BitsToFloat(uint32_t bits)
{
    union {
        uint32_t u;
        float f;
    } v;
    v.u = bits;
    return v.f;
}

// 缩宽核的非活跃 lane 同步递增本地 epoch 以维持全部 64 lane 的 slot 奇偶一致。
// 安全契约：该优化依赖 BladeRT OpNode 之间的全 64 核栅栏，确保上一节点全部 64 lane
// 完成后才进入下一节点的同 slot 复用。
static __aicore__ inline void AdvanceInactiveEpoch(uint64_t my_base, uint32_t bid)
{
    AscendC::LocalTensor<uint64_t> epoch_ub(AscendC::TPosition::VECCALC, 0U, 8U);
    AscendC::GlobalTensor<uint64_t> epoch_gm;
    epoch_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint64_t *>(my_base + kEpochBaseOffset + bid * 64ULL), 8U);
    AscendC::DataCopy(epoch_ub, epoch_gm, 4U);
    CommitEpoch(epoch_ub);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopy(epoch_gm, epoch_ub, 4U);
    AscendC::PipeBarrier<PIPE_ALL>();
}

static __aicore__ inline void DirectPushPeers(
    const uint64_t *peer_base, uint32_t world, uint32_t my_rank,
    uint64_t push_off, AscendC::LocalTensor<bfloat16_t> src_ub, uint32_t chunk)
{
    if (world == kP2pMaxWorld) {
#pragma unroll
        for (uint32_t step = 1U; step < kP2pMaxWorld; ++step) {
            const uint32_t dst = (my_rank + step) & 7U;
            AscendC::GlobalTensor<bfloat16_t> peer_dst_gm;
            peer_dst_gm.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t *>(peer_base[dst] + push_off), chunk);
            AscendC::DataCopy(peer_dst_gm, src_ub, chunk);
        }
    } else {
        for (uint32_t step = 1U; step < world; ++step) {
            const uint32_t dst = (my_rank + step) % world;
            AscendC::GlobalTensor<bfloat16_t> peer_dst_gm;
            peer_dst_gm.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t *>(peer_base[dst] + push_off), chunk);
            AscendC::DataCopy(peer_dst_gm, src_ub, chunk);
        }
    }
}

static __aicore__ inline void ReadLocalPeersRange(
    uint64_t my_base, uint64_t slot_row_base, uint64_t rank_stride_bytes,
    uint32_t elem_off, uint32_t numel, uint32_t chunk,
    uint32_t begin, uint32_t count, AscendC::LocalTensor<bfloat16_t> in_lt)
{
    if (count == 0U) {
        return;
    }
    const uint64_t offset = slot_row_base + static_cast<uint64_t>(begin) * rank_stride_bytes +
                            static_cast<uint64_t>(elem_off) * sizeof(bfloat16_t);
    AscendC::GlobalTensor<bfloat16_t> src;
    src.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t *>(my_base + offset),
        (count - 1U) * numel + chunk);
    AscendC::DataCopy(
        in_lt[begin * chunk], src,
        AscendC::DataCopyParams{
            static_cast<uint16_t>(count),
            static_cast<uint16_t>(chunk / 16U),
            static_cast<uint16_t>((numel - chunk) / 16U),
            0U,
        });
}

static __aicore__ inline void LoadPeerBases(const __gm__ uint64_t *meta, uint32_t world, uint64_t *peer_base)
{
    for (uint32_t r = 0U; r < world; ++r) {
        peer_base[r] = meta[r];
    }
}

static __aicore__ inline void ReadAllOtherLocalPeers(
    uint64_t my_base, uint64_t slot_row_base, uint64_t rank_stride_bytes,
    uint32_t elem_off, uint32_t numel, uint32_t chunk,
    uint32_t my_rank, uint32_t world, AscendC::LocalTensor<bfloat16_t> in_lt)
{
    ReadLocalPeersRange(my_base, slot_row_base, rank_stride_bytes, elem_off, numel, chunk, 0U, my_rank, in_lt);
    ReadLocalPeersRange(my_base, slot_row_base, rank_stride_bytes, elem_off, numel, chunk,
                        my_rank + 1U, world - my_rank - 1U, in_lt);
}

// 行对齐 Direct-Push 发布：推送本卡分片至 peer 本地对称槽，排空 MTE3 后广播隔离 flag 并更新本核 epoch。
static __aicore__ inline void PushRowAlignAndSignal(
    const uint64_t *peer_base, uint32_t world, uint32_t my_rank,
    uint64_t push_off, uint64_t flag_row_off,
    AscendC::LocalTensor<bfloat16_t> src_ub, uint32_t chunk,
    AscendC::LocalTensor<uint64_t> flag_ub, AscendC::GlobalTensor<uint64_t> &epoch_gm)
{
    DirectPushPeers(peer_base, world, my_rank, push_off, src_ub, chunk);
    AscendC::PipeBarrier<PIPE_MTE3>();
    PushPeerFlags(peer_base, world, my_rank, flag_row_off, flag_ub);
    AscendC::DataCopy(epoch_gm, flag_ub, 4U);
}

// 行内无环多对一同步至 lane==0 Leader；调用前须已通过 PipeBarrier<PIPE_MTE3>() + dsb(DSB_ALL) 落盘数据。
// 非 Leader 核写入隔离 flag 后返回 false；Leader 核轮询到齐并排空自身 MTE3->MTE2 后返回 true。
template <int EventId>
static __aicore__ inline bool SyncRowCoresToLeader(
    uint64_t local_base, uint32_t slot, uint32_t row, uint32_t lane, uint32_t n_cores, uint64_t epoch,
    AscendC::LocalTensor<uint64_t> flag_ub, AscendC::LocalTensor<uint64_t> row_poll_ub)
{
    const uint64_t row_flag_addr =
        local_base + kTailFlagOff + static_cast<uint64_t>(slot) * 8192ULL +
        static_cast<uint64_t>(row) * 1024ULL;
    if (lane != 0U) {
        AscendC::GlobalTensor<uint64_t> my_flag_gm;
        my_flag_gm.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint64_t *>(row_flag_addr + static_cast<uint64_t>(lane) * 64ULL), 4U);
        AscendC::DataCopy(my_flag_gm, flag_ub, 4U);
        return false;
    }

    AscendC::GlobalTensor<uint64_t> peer_flags_gm;
    peer_flags_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint64_t *>(row_flag_addr + 64ULL), (n_cores - 1U) * 8U);
    while (true) {
        AscendC::DataCopy(row_poll_ub, peer_flags_gm, (n_cores - 1U) * 8U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EventId);
        bool ready = true;
        if (n_cores == 8U) {
            uint32_t done = 0U;
#pragma unroll
            for (uint32_t l = 0U; l < 7U; ++l) {
                done |= static_cast<uint32_t>(row_poll_ub.GetValue(l * 8U) >= epoch) << l;
            }
            ready = (done == 127U);
        } else {
            for (uint32_t l = 0U; l < n_cores - 1U; ++l) {
                if (row_poll_ub.GetValue(l * 8U) < epoch) {
                    ready = false;
                    break;
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EventId);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EventId);
        if (ready) {
            break;
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    return true;
}

}  // namespace p2p_chan

#endif  // MK_P2P_CHANNEL_LAYOUT_H
