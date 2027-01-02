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

// Shared P2P OneShot / Direct-Push TwoShot synchronization primitives and fused 4-stream MhcPost epilogue (0-ULP).
#ifndef MK_P2P_MHC_POST_COMMON_H
#define MK_P2P_MHC_POST_COMMON_H

#include "kernel_operator.h"

namespace p2p_reg {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using BF = bfloat16_t;
using F = RegTensor<float>;
constexpr CastTrait WIDEN = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait RNE = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_callee__ inline void Load64(F &x, __ubuf__ BF *src, MaskReg &mask)
{
    RegTensor<BF> packed;
    LoadAlign<BF, LoadDist::DIST_UNPACK_B16>(packed, src);
    Cast<float, BF, WIDEN>(x, packed, mask);
}

__simd_callee__ inline void Save64(__ubuf__ BF *dst, F &x, MaskReg &mask)
{
    RegTensor<BF> packed;
    Cast<BF, float, RNE>(packed, x, mask);
    StoreAlign<BF, StoreDist::DIST_PACK_B32>(dst, packed, mask);
}

// 严格按 rank 0..world-1 顺序做 BF16 舍入规约，与 Eager HCCL 逐比特 0-ULP 对齐。
__simd_callee__ inline void ReducePeersSeq64(
    F &sum, __ubuf__ BF *src, uint16_t world, uint32_t chunk, uint32_t off, MaskReg &mask)
{
    F next;
    RegTensor<BF> packed;
    LoadAlign<BF, LoadDist::DIST_UNPACK_B16>(packed, src + off);
    for (uint16_t r = 1U; r < world; ++r) {
        Cast<float, BF, WIDEN>(sum, packed, mask);
        Load64(next, src + r * chunk + off, mask);
        Add(sum, sum, next, mask);
        Cast<BF, float, RNE>(packed, sum, mask);
    }
    Cast<float, BF, WIDEN>(sum, packed, mask);
}

#ifdef MK_FUSE_MHC_POST
#define MK_MHC_COEFF_PARAMS                                                                       \
    float p0, float p1, float p2, float p3,                                                       \
    float h00, float h01, float h02, float h03, float h10, float h11, float h12, float h13,       \
    float h20, float h21, float h22, float h23, float h30, float h31, float h32, float h33
#define MK_MHC_COEFF_ARGS(p, r)                                                                   \
    (p)[0], (p)[1], (p)[2], (p)[3],                                                               \
    (r)[0][0], (r)[0][1], (r)[0][2], (r)[0][3], (r)[1][0], (r)[1][1], (r)[1][2], (r)[1][3],       \
    (r)[2][0], (r)[2][1], (r)[2][2], (r)[2][3], (r)[3][0], (r)[3][1], (r)[3][2], (r)[3][3]
#define MK_MHC_COEFF_PASS                                                                         \
    p0, p1, p2, p3, h00, h01, h02, h03, h10, h11, h12, h13, h20, h21, h22, h23, h30, h31, h32, h33

__simd_callee__ inline void Accumulate(F &a, F &b, F &c, F &d, __ubuf__ BF *src,
                                       float ha, float hb, float hc, float hd, MaskReg &mask)
{
    F x;
    Load64(x, src, mask);
    // CANN 9.2 FP32 Axpy emits vaxpy directly on dav-c310, avoiding double rounding.
    Axpy(a, x, ha, mask);
    Axpy(b, x, hb, mask);
    Axpy(c, x, hc, mask);
    Axpy(d, x, hd, mask);
}

template <uint32_t TileStride>
__simd_callee__ inline void MhcPostStep64(
    F &sum, __ubuf__ BF *x, __ubuf__ BF *y, uint32_t chunk, uint32_t off, MaskReg &mask,
    MK_MHC_COEFF_PARAMS)
{
    F a, b, c, d;
    Muls(a, sum, p0, mask);
    Muls(b, sum, p1, mask);
    Muls(c, sum, p2, mask);
    Muls(d, sum, p3, mask);
    Accumulate(a, b, c, d, x + off, h00, h01, h02, h03, mask);
    Accumulate(a, b, c, d, x + chunk + off, h10, h11, h12, h13, mask);
    Accumulate(a, b, c, d, x + 2U * chunk + off, h20, h21, h22, h23, mask);
    Accumulate(a, b, c, d, x + 3U * chunk + off, h30, h31, h32, h33, mask);
    Save64(y + off, a, mask);
    Save64(y + TileStride + off, b, mask);
    Save64(y + 2U * TileStride + off, c, mask);
    Save64(y + 3U * TileStride + off, d, mask);
}

#ifdef MK_FUSE_MOE_FINALIZE
// 在寄存器中以 FP32 顺序执行 shared + sum_{k=0..7}(Muls(routed[dst_k], w_k)) 并舍入回 BF16，
// 采用分步 Muls+Add（非融合 Axpy/FMA），严格匹配 CANN npu_moe_finalize_routing (drop_pad_mode=2) 的逐比特 0-ULP 舍入语义；
// 主循环按 2x64 元素双路展开以隐藏向量流水线 RAW 延迟（逐元素算术顺序完全不变）。
#define MK_MOE_STEP2(K, W)                                                                       \
    Load64(r0, routed + (K) * TileStride + off0, mask);                                          \
    Load64(r1, routed + (K) * TileStride + off1, mask);                                          \
    Muls(r0, r0, (W), mask);                                                                     \
    Muls(r1, r1, (W), mask);                                                                     \
    Add(acc0, acc0, r0, mask);                                                                   \
    Add(acc1, acc1, r1, mask)

template <uint32_t TileStride>
__simd_vf__ inline void MoeFinalize64AllValid(
    __ubuf__ BF *dst, __ubuf__ BF *routed, uint16_t groups,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    uint16_t g = 0;
    for (; g + 1U < groups; g += 2U) {
        const uint32_t off0 = g * 64U;
        const uint32_t off1 = off0 + 64U;
        F acc0, acc1, r0, r1;
        Load64(acc0, dst + off0, mask);
        Load64(acc1, dst + off1, mask);
        MK_MOE_STEP2(0U, w0);
        MK_MOE_STEP2(1U, w1);
        MK_MOE_STEP2(2U, w2);
        MK_MOE_STEP2(3U, w3);
        MK_MOE_STEP2(4U, w4);
        MK_MOE_STEP2(5U, w5);
        MK_MOE_STEP2(6U, w6);
        MK_MOE_STEP2(7U, w7);
        Save64(dst + off0, acc0, mask);
        Save64(dst + off1, acc1, mask);
    }
    if (g < groups) {
        const uint32_t off = g * 64U;
        const float ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
        F acc, r;
        Load64(acc, dst + off, mask);
#pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            Load64(r, routed + k * TileStride + off, mask);
            Muls(r, r, ws[k], mask);
            Add(acc, acc, r, mask);
        }
        Save64(dst + off, acc, mask);
    }
}
#undef MK_MOE_STEP2

template <uint32_t TileStride>
__simd_vf__ inline void MoeFinalize64Masked(
    __ubuf__ BF *dst, __ubuf__ BF *routed, uint16_t groups, uint8_t validMask,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    const float ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
    for (uint16_t g = 0; g < groups; ++g) {
        const uint32_t off = g * 64U;
        F acc, r;
        Load64(acc, dst + off, mask);
#pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            if (validMask & (1U << k)) {
                Load64(r, routed + k * TileStride + off, mask);
                Muls(r, r, ws[k], mask);
                Add(acc, acc, r, mask);
            }
        }
        Save64(dst + off, acc, mask);
    }
}
#endif
#endif
}  // namespace p2p_reg

#define MK_DEFINE_AIV_ENTRY_IMPL(entry, impl)                                                     \
    extern "C" __global__ __aicore__ void entry(GM_ADDR, GM_ADDR, GM_ADDR) {}                     \
    static const FunLevelKType mkType __attribute__((used, section(".ascend.meta." #entry))) = {  \
        {{F_TYPE_KTYPE, sizeof(unsigned int)}, K_TYPE_AIV}};                                      \
    SK_BIND(entry, 0, impl, impl, impl, impl)
#define MK_DEFINE_AIV_ENTRY(entry, impl) MK_DEFINE_AIV_ENTRY_IMPL(entry, impl)

static constexpr uint32_t kP2pMaxWorld = 8;

static __aicore__ inline uint64_t CommitEpoch(AscendC::LocalTensor<uint64_t> flag_ub)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    const uint64_t epoch = flag_ub.GetValue(0) + 1ULL;
    flag_ub.SetValue(0, epoch);
    return epoch;
}

static __aicore__ inline void PushPeerFlags(
    const uint64_t *peer_base, uint32_t world, uint32_t my_rank,
    uint64_t flag_offset, AscendC::LocalTensor<uint64_t> flag_ub)
{
    const uint64_t off = flag_offset + my_rank * 64ULL;
    for (uint32_t step = 1; step < world; ++step) {
        const uint32_t r = (my_rank + step) % world;
        AscendC::GlobalTensor<uint64_t> pflag;
        pflag.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(peer_base[r] + off), 4);
        AscendC::DataCopy(pflag, flag_ub, 4);
    }
}

template <int EventId>
static __aicore__ inline void PollPeerFlags(
    uint64_t local_flags, uint32_t world, uint32_t my_rank, uint64_t epoch,
    AscendC::LocalTensor<uint64_t> poll_ub)
{
    AscendC::GlobalTensor<uint64_t> flags_gm;
    flags_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(local_flags), kP2pMaxWorld * 8);
    while (true) {
        AscendC::DataCopy(poll_ub, flags_gm, kP2pMaxWorld * 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EventId);
        bool ready = true;
#ifdef MK_MHC_ROW_ALIGN
        if (world == kP2pMaxWorld) {
            uint32_t done = 1U << my_rank;
#pragma unroll
            for (uint32_t r = 0; r < kP2pMaxWorld; ++r) {
                done |= static_cast<uint32_t>(poll_ub.GetValue(r * 8U) >= epoch) << r;
            }
            ready = (done == 255U);
        } else
#endif
        {
            for (uint32_t r = 0; r < world; ++r) {
                if (r != my_rank && poll_ub.GetValue(r * 8) < epoch) {
                    ready = false;
                    break;
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EventId);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EventId);
        if (ready) break;
    }
}

#ifdef MK_FUSE_MHC_POST
static constexpr uint32_t kMhcHidden = 4096;
static constexpr uint32_t kMhcStreams = 4;
static constexpr uint32_t kMhcMaxRowsPerCore = 4;

static __aicore__ inline void LoadMhcPostCoeffsMte2(
    const __gm__ float *hres_ptr, const __gm__ float *hpost_ptr,
    uint32_t row_start, uint32_t n_rows,
    AscendC::LocalTensor<float> hres_ub, AscendC::LocalTensor<float> hpost_ub)
{
    AscendC::GlobalTensor<float> hres_gm, hpost_gm;
    hres_gm.SetGlobalBuffer(const_cast<__gm__ float *>(hres_ptr + row_start * 16U), n_rows * 16U);
    AscendC::DataCopy(hres_ub, hres_gm, n_rows * 16U);
    hpost_gm.SetGlobalBuffer(const_cast<__gm__ float *>(hpost_ptr + row_start * 4U), n_rows * 4U);
    AscendC::DataCopyPad(
        hpost_ub, hpost_gm,
        {1, static_cast<uint32_t>(n_rows * 4U * sizeof(float)), 0, 0, 0},
        {false, 0, 0, 0});
}

static __aicore__ inline void UnpackMhcPostCoeffs(
    uint32_t n_rows,
    AscendC::LocalTensor<float> hres_ub, AscendC::LocalTensor<float> hpost_ub,
    float hr[kMhcMaxRowsPerCore][kMhcStreams][kMhcStreams],
    float hp[kMhcMaxRowsPerCore][kMhcStreams])
{
    for (uint32_t ri = 0; ri < n_rows; ++ri) {
        for (uint32_t j = 0; j < kMhcStreams; ++j) {
            for (uint32_t i = 0; i < kMhcStreams; ++i) {
                hr[ri][j][i] = hres_ub.GetValue(ri * 16U + j * 4U + i);
            }
        }
        for (uint32_t i = 0; i < kMhcStreams; ++i) {
            hp[ri][i] = hpost_ub.GetValue(ri * 4U + i);
        }
    }
}

static __aicore__ inline void PrefetchXRange(
    const __gm__ bfloat16_t *x_ptr,
    uint32_t elem_off, uint32_t chunk,
    uint32_t off_begin, uint32_t off_end,
    AscendC::LocalTensor<bfloat16_t> x_ub_lt)
{
    for (uint32_t off = off_begin; off < off_end;) {
        const uint32_t g_pos = elem_off + off;
        const uint32_t row = g_pos / kMhcHidden;
        const uint32_t col = g_pos - row * kMhcHidden;
        uint32_t seg = off_end - off;
        const uint32_t row_rem = kMhcHidden - col;
        if (seg > row_rem) seg = row_rem;
        const uint64_t row_base = static_cast<uint64_t>(row) * (kMhcStreams * kMhcHidden) + col;
        for (uint32_t j = 0; j < kMhcStreams; ++j) {
            AscendC::GlobalTensor<bfloat16_t> x_gm;
            x_gm.SetGlobalBuffer(
                const_cast<__gm__ bfloat16_t *>(x_ptr + row_base + static_cast<uint64_t>(j) * kMhcHidden), seg);
            AscendC::DataCopy(x_ub_lt[j * chunk + off], x_gm, seg);
        }
        off += seg;
    }
}

// Shared 4-stream MhcPost UB buffers; RowAlign uses the register epilogue only and skips fallback FP32 buffers (saving 10 KiB UB).
template <uint32_t TileElems>
struct MhcPostUbBase {
    AscendC::TBuf<AscendC::TPosition::VECCALC> hres_buf, hpost_buf, x_buf, tile_bf16_buf;
    AscendC::LocalTensor<float> hres, hpost;
    AscendC::LocalTensor<bfloat16_t> x, tile_bf16;

    __aicore__ inline void Init(AscendC::TPipe &pipe, uint32_t chunk)
    {
        pipe.InitBuffer(hres_buf, kMhcMaxRowsPerCore * 16U * sizeof(float));
        pipe.InitBuffer(hpost_buf, kMhcMaxRowsPerCore * 8U * sizeof(float));
        pipe.InitBuffer(x_buf, kMhcStreams * chunk * sizeof(bfloat16_t));
        pipe.InitBuffer(tile_bf16_buf, kMhcStreams * TileElems * sizeof(bfloat16_t));
        hres = hres_buf.Get<float>();
        hpost = hpost_buf.Get<float>();
        x = x_buf.Get<bfloat16_t>();
        tile_bf16 = tile_bf16_buf.Get<bfloat16_t>();
    }
};

template <uint32_t TileElems>
struct MhcPostUb : MhcPostUbBase<TileElems> {
    AscendC::TBuf<AscendC::TPosition::VECCALC> y_f32_buf, tile_f32_buf;
    AscendC::LocalTensor<float> y_f32, tile_f32;

    __aicore__ inline void Init(AscendC::TPipe &pipe, uint32_t chunk)
    {
        MhcPostUbBase<TileElems>::Init(pipe, chunk);
        pipe.InitBuffer(y_f32_buf, kMhcStreams * TileElems * sizeof(float));
        pipe.InitBuffer(tile_f32_buf, TileElems * sizeof(float));
        y_f32 = y_f32_buf.Get<float>();
        tile_f32 = tile_f32_buf.Get<float>();
    }
};

template <uint32_t TileStride>
static __aicore__ inline void StoreMhcStreams(
    __gm__ bfloat16_t *y_ptr, uint32_t row, uint32_t col, uint32_t seg,
    AscendC::LocalTensor<bfloat16_t> tile)
{
    const uint64_t base = static_cast<uint64_t>(row) * (kMhcStreams * kMhcHidden) + col;
    for (uint32_t i = 0; i < kMhcStreams; ++i) {
        AscendC::GlobalTensor<bfloat16_t> y_gm;
        y_gm.SetGlobalBuffer(y_ptr + base + static_cast<uint64_t>(i) * kMhcHidden, seg);
        AscendC::DataCopy(y_gm, tile[i * TileStride], seg);
    }
}

// OneShot shares the same segmented store across the register path and generic epilogue.
template <uint32_t TileElems>
static __aicore__ inline void StoreMhcSegment(
    __gm__ bfloat16_t *y_ptr, uint32_t row, uint32_t col, uint32_t seg,
    AscendC::LocalTensor<bfloat16_t> tile, bool more)
{
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
    StoreMhcStreams<TileElems>(y_ptr, row, col, seg, tile);
    if (more) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
    }
}

template <uint32_t TileElems>
static __aicore__ inline void RunMhcPostEpilogue(
    __gm__ bfloat16_t *y_ptr,
    uint32_t elem_off, uint32_t chunk, uint32_t row_start,
    const float hr[kMhcMaxRowsPerCore][kMhcStreams][kMhcStreams],
    const float hp[kMhcMaxRowsPerCore][kMhcStreams],
    AscendC::LocalTensor<bfloat16_t> reduced_lt,
    AscendC::LocalTensor<bfloat16_t> x_ub_lt,
    AscendC::LocalTensor<float> y_f32_lt,
    AscendC::LocalTensor<bfloat16_t> tile_bf16_lt,
    AscendC::LocalTensor<float> tile_f32_lt)
{
    // Perform the residual update in UB matching the exact CANN MhcPost FMA order (0-ULP parity).
    for (uint32_t off = 0; off < chunk;) {
        const uint32_t g_pos = elem_off + off;
        const uint32_t row = g_pos / kMhcHidden;
        const uint32_t col = g_pos - row * kMhcHidden;
        const uint32_t ri = row - row_start;
        uint32_t seg = chunk - off;
        const uint32_t row_rem = kMhcHidden - col;
        if (seg > row_rem) seg = row_rem;
        if (seg > TileElems) seg = TileElems;

        AscendC::Cast(tile_f32_lt, reduced_lt[off], AscendC::RoundMode::CAST_NONE, seg);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < kMhcStreams; ++i) {
            AscendC::Muls(y_f32_lt[i * TileElems], tile_f32_lt, hp[ri][i], seg);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < kMhcStreams; ++j) {
            AscendC::Cast(tile_f32_lt, x_ub_lt[j * chunk + off], AscendC::RoundMode::CAST_NONE, seg);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < kMhcStreams; ++i) {
                AscendC::Axpy(y_f32_lt[i * TileElems], tile_f32_lt, hr[ri][j][i], seg);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t i = 0; i < kMhcStreams; ++i) {
            AscendC::Cast(tile_bf16_lt[i * TileElems], y_f32_lt[i * TileElems], AscendC::RoundMode::CAST_RINT, seg);
        }
        off += seg;
        StoreMhcSegment<TileElems>(y_ptr, row, col, seg, tile_bf16_lt, off < chunk);
    }
}

template <AscendC::HardEvent Event, int BaseId = 0>
static __aicore__ inline void SetSlotFlag(uint32_t slot)
{
    if (slot == 0U) {
        AscendC::SetFlag<Event>(BaseId);
    } else {
        AscendC::SetFlag<Event>(BaseId + 1);
    }
}

template <AscendC::HardEvent Event, int BaseId = 0>
static __aicore__ inline void WaitSlotFlag(uint32_t slot)
{
    if (slot == 0U) {
        AscendC::WaitFlag<Event>(BaseId);
    } else {
        AscendC::WaitFlag<Event>(BaseId + 1);
    }
}

#ifdef MK_FUSE_MOE_FINALIZE
static constexpr uint32_t kMoeTopK = 8;
static constexpr uint32_t kMoeFinalizeTileElems = 512;
static constexpr uint32_t kMoeFinalizeChunkTileElems = 1024;

// 融合 MoE Finalize 所需的 UB 元数据（inverse/weights）与分块路由缓存（Slots=1 单缓冲，Slots=2 双缓冲）
template <uint32_t TileElems, uint32_t Slots = 1>
struct MoeFinalizeUb {
    AscendC::TBuf<AscendC::TPosition::VECCALC> inv_buf, weight_buf, routed_buf;
    AscendC::LocalTensor<int32_t> inv;
    AscendC::LocalTensor<float> weight;
    AscendC::LocalTensor<bfloat16_t> routed;

    __aicore__ inline void Init(AscendC::TPipe &pipe)
    {
        pipe.InitBuffer(inv_buf, kMhcMaxRowsPerCore * kMoeTopK * sizeof(int32_t));
        pipe.InitBuffer(weight_buf, kMhcMaxRowsPerCore * kMoeTopK * sizeof(float));
        pipe.InitBuffer(routed_buf, Slots * kMoeTopK * TileElems * sizeof(bfloat16_t));
        inv = inv_buf.Get<int32_t>();
        weight = weight_buf.Get<float>();
        routed = routed_buf.Get<bfloat16_t>();
    }
};

// 每行 topk=8 个 int32 / float 恰好占 32 字节，n_rows 行连续搬运天然满足 32B 对齐
static __aicore__ inline void LoadMoeFinalizeMetaMte2(
    const __gm__ int32_t *inv_ptr, const __gm__ float *weight_ptr,
    uint32_t row_start, uint32_t n_rows,
    AscendC::LocalTensor<int32_t> inv_ub, AscendC::LocalTensor<float> weight_ub)
{
    AscendC::GlobalTensor<int32_t> inv_gm;
    AscendC::GlobalTensor<float> weight_gm;
    inv_gm.SetGlobalBuffer(const_cast<__gm__ int32_t *>(inv_ptr + row_start * kMoeTopK), n_rows * kMoeTopK);
    weight_gm.SetGlobalBuffer(const_cast<__gm__ float *>(weight_ptr + row_start * kMoeTopK), n_rows * kMoeTopK);
    AscendC::DataCopy(inv_ub, inv_gm, n_rows * kMoeTopK);
    AscendC::DataCopy(weight_ub, weight_gm, n_rows * kMoeTopK);
}

// 解包各行 8 路路由目标行号与权重，并对越界索引打掩码保护（禁止越界 GM 访存）
static __aicore__ inline void UnpackMoeFinalizeMeta(
    uint32_t n_rows, uint32_t routes,
    AscendC::LocalTensor<int32_t> inv_ub, AscendC::LocalTensor<float> weight_ub,
    uint32_t dst_rows[kMhcMaxRowsPerCore][kMoeTopK],
    float moe_w[kMhcMaxRowsPerCore][kMoeTopK],
    uint8_t valid_mask[kMhcMaxRowsPerCore])
{
    for (uint32_t ri = 0; ri < n_rows; ++ri) {
        uint8_t mask = 0U;
        for (uint32_t k = 0; k < kMoeTopK; ++k) {
            const int32_t raw_dst = inv_ub.GetValue(ri * kMoeTopK + k);
            const uint32_t dst = static_cast<uint32_t>(raw_dst);
            dst_rows[ri][k] = dst;
            moe_w[ri][k] = weight_ub.GetValue(ri * kMoeTopK + k);
            if (dst < routes) {
                mask |= static_cast<uint8_t>(1U << k);
            }
        }
        valid_mask[ri] = mask;
    }
}

template <uint32_t TileElems>
static __aicore__ inline void LoadMoeRoutedTileMte2(
    const __gm__ bfloat16_t *routed_ptr,
    const uint32_t dst_row[kMoeTopK], uint8_t valid_mask,
    uint32_t col, uint32_t seg,
    AscendC::LocalTensor<bfloat16_t> routed_tile_ub)
{
    for (uint32_t k = 0; k < kMoeTopK; ++k) {
        if (valid_mask & (1U << k)) {
            AscendC::GlobalTensor<bfloat16_t> r_gm;
            r_gm.SetGlobalBuffer(
                const_cast<__gm__ bfloat16_t *>(
                    routed_ptr + static_cast<uint64_t>(dst_row[k]) * kMhcHidden + col),
                seg);
            AscendC::DataCopy(routed_tile_ub[k * TileElems], r_gm, seg);
        }
    }
}

template <uint32_t TileElems>
static __aicore__ inline void RunMoeFinalizeReg(
    __ubuf__ bfloat16_t *dst, __ubuf__ bfloat16_t *routed,
    uint16_t groups, uint8_t valid_mask, const float w[kMoeTopK])
{
    if (valid_mask == 0xFFU) {
        p2p_reg::MoeFinalize64AllValid<TileElems>(
            dst, routed, groups, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    } else {
        p2p_reg::MoeFinalize64Masked<TileElems>(
            dst, routed, groups, valid_mask, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    }
}

template <uint32_t TileElems>
static __aicore__ inline void RunMoeFinalizeFallback(
    AscendC::LocalTensor<bfloat16_t> dst_seg,
    AscendC::LocalTensor<bfloat16_t> routed_tile,
    AscendC::LocalTensor<float> acc_f32,
    AscendC::LocalTensor<float> tmp_f32,
    uint32_t seg, uint8_t valid_mask, const float w[kMoeTopK])
{
    AscendC::Cast(acc_f32, dst_seg, AscendC::RoundMode::CAST_NONE, seg);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t k = 0; k < kMoeTopK; ++k) {
        if (valid_mask & (1U << k)) {
            AscendC::Cast(tmp_f32, routed_tile[k * TileElems], AscendC::RoundMode::CAST_NONE, seg);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(tmp_f32, tmp_f32, w[k], seg);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(acc_f32, acc_f32, tmp_f32, seg);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
    AscendC::Cast(dst_seg, acc_f32, AscendC::RoundMode::CAST_RINT, seg);
}

template <uint32_t TileElems>
static __aicore__ inline void CalcMoeFinalizeTile(
    uint32_t elem_off, uint32_t chunk, uint32_t pos,
    uint32_t &row, uint32_t &col, uint32_t &seg)
{
    const uint32_t g_pos = elem_off + pos;
    row = g_pos / kMhcHidden;
    col = g_pos - row * kMhcHidden;
    seg = chunk - pos;
    const uint32_t row_rem = kMhcHidden - col;
    if (seg > row_rem) seg = row_rem;
    if (seg > TileElems) seg = TileElems;
}

template <uint32_t TileElems>
static __aicore__ inline void LoadMoeFinalizeTileMte2(
    const __gm__ bfloat16_t *routed_ptr, const __gm__ bfloat16_t *shared_ptr,
    uint32_t elem_off, uint32_t pos, uint32_t row, uint32_t col, uint32_t seg, uint32_t row_start,
    const uint32_t dst_rows[kMhcMaxRowsPerCore][kMoeTopK], const uint8_t valid_mask[kMhcMaxRowsPerCore],
    AscendC::LocalTensor<bfloat16_t> dst_lt, AscendC::LocalTensor<bfloat16_t> routed_slot_ub, uint32_t slot)
{
    AscendC::GlobalTensor<bfloat16_t> sh_gm;
    sh_gm.SetGlobalBuffer(const_cast<__gm__ bfloat16_t *>(shared_ptr + elem_off + pos), seg);
    AscendC::DataCopy(dst_lt[pos], sh_gm, seg);
    LoadMoeRoutedTileMte2<TileElems>(
        routed_ptr, dst_rows[row - row_start], valid_mask[row - row_start], col, seg, routed_slot_ub);
    SetSlotFlag<AscendC::HardEvent::MTE2_V>(slot);
}

// 通用分块双缓冲 MoE Finalize（支持跨行切片、安全边界截断与 MTE2/PIPE_V 流水重叠）。
// 按块交错发射 shared 与 8 路 routed 的 MTE2 加载，使首块尽早启动 PIPE_V 并用双缓冲隐藏后续 MTE2 访存。
template <uint32_t TileElems>
static __aicore__ inline void RunMoeFinalizeChunk(
    const __gm__ bfloat16_t *routed_ptr,
    const __gm__ bfloat16_t *shared_ptr,
    uint32_t elem_off, uint32_t chunk, uint32_t row_start,
    const uint32_t dst_rows[kMhcMaxRowsPerCore][kMoeTopK],
    const float moe_w[kMhcMaxRowsPerCore][kMoeTopK],
    const uint8_t valid_mask[kMhcMaxRowsPerCore],
    AscendC::LocalTensor<bfloat16_t> dst_lt,
    AscendC::LocalTensor<bfloat16_t> routed_ub,
    AscendC::LocalTensor<float> acc_f32_lt,
    AscendC::LocalTensor<float> tmp_f32_lt)
{
    constexpr uint32_t kSlotElems = kMoeTopK * TileElems;

    uint32_t off = 0U, cur_row = 0U, cur_col = 0U, cur_seg = 0U;
    CalcMoeFinalizeTile<TileElems>(elem_off, chunk, 0U, cur_row, cur_col, cur_seg);
    LoadMoeFinalizeTileMte2<TileElems>(
        routed_ptr, shared_ptr, elem_off, 0U, cur_row, cur_col, cur_seg, row_start,
        dst_rows, valid_mask, dst_lt, routed_ub[0], 0U);

    bool v_done[2] = {false, false};
    uint32_t iter = 0U;
    while (off < chunk) {
        const uint32_t s = iter & 1U;
        const uint32_t next_off = off + cur_seg;
        uint32_t nxt_row = 0U, nxt_col = 0U, nxt_seg = 0U;
        if (next_off < chunk) {
            const uint32_t ns = (iter + 1U) & 1U;
            CalcMoeFinalizeTile<TileElems>(elem_off, chunk, next_off, nxt_row, nxt_col, nxt_seg);
            if (v_done[ns]) {
                WaitSlotFlag<AscendC::HardEvent::V_MTE2>(ns);
                v_done[ns] = false;
            }
            LoadMoeFinalizeTileMte2<TileElems>(
                routed_ptr, shared_ptr, elem_off, next_off, nxt_row, nxt_col, nxt_seg, row_start,
                dst_rows, valid_mask, dst_lt, routed_ub[ns * kSlotElems], ns);
        }

        WaitSlotFlag<AscendC::HardEvent::MTE2_V>(s);

        const uint32_t ri = cur_row - row_start;
        AscendC::LocalTensor<bfloat16_t> tile_ub = routed_ub[s * kSlotElems];
        const bool dst_aligned = ((reinterpret_cast<uintptr_t>(dst_lt[off].GetPhyAddr()) & 127U) == 0U);
        if ((cur_seg & 63U) == 0U && (off & 63U) == 0U && dst_aligned) {
            RunMoeFinalizeReg<TileElems>(
                (__ubuf__ bfloat16_t *)dst_lt[off].GetPhyAddr(),
                (__ubuf__ bfloat16_t *)tile_ub.GetPhyAddr(),
                static_cast<uint16_t>(cur_seg / 64U), valid_mask[ri], moe_w[ri]);
        } else {
            RunMoeFinalizeFallback<TileElems>(
                dst_lt[off], tile_ub, acc_f32_lt, tmp_f32_lt,
                cur_seg, valid_mask[ri], moe_w[ri]);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if (next_off < chunk) {
            SetSlotFlag<AscendC::HardEvent::V_MTE2>(s);
            v_done[s] = true;
        }
        off = next_off;
        cur_row = nxt_row;
        cur_col = nxt_col;
        cur_seg = nxt_seg;
        ++iter;
    }
    AscendC::PipeBarrier<PIPE_V>();
    // 排空尾部可能残留的 V_MTE2 事件，保证后续通信阶段事件队列干净
    for (uint32_t s = 0U; s < 2U; ++s) {
        if (v_done[s]) WaitSlotFlag<AscendC::HardEvent::V_MTE2>(s);
    }
}
#endif
#endif

#endif  // MK_P2P_MHC_POST_COMMON_H
