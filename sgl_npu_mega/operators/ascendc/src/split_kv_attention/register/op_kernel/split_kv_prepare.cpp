#include "pk_kernel.h"

namespace {
using namespace AscendC;

struct SplitKvPrepareArgs {
    uint32_t rows;
    uint32_t heads;
    uint32_t dim;
    uint32_t sparseSize;
    uint32_t chunk;
    uint32_t parts;
    uint32_t pageSlots;
    uint32_t skipMeta;
};

// Full-SIMD 64-element block-interleaved split: 5-9 vector instructions per part, replacing a 411-iteration scalar loop.
__simd_vf__ inline void CopyBlockInterleaved(__ubuf__ int32_t *idxIn, __ubuf__ int32_t *idxOut,
                                             uint32_t sparseSize, uint32_t chunk, uint32_t parts, uint32_t p)
{
    using V = Reg::RegTensor<int32_t>;
    auto all = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    V negOne;
    Reg::Duplicate(negOne, int32_t(-1));

    const uint32_t numBlocks = chunk >> 6;
    for (uint32_t b = 0; b < numBlocks; ++b) {
        const uint32_t srcOff = (b * parts + p) << 6;
        const uint32_t dstOff = b << 6;
        if (srcOff + 64u <= sparseSize) {
            V v;
            Reg::LoadAlign(v, idxIn + srcOff);
            Reg::StoreAlign(idxOut + dstOff, v, all);
        } else if (srcOff >= sparseSize) {
            Reg::StoreAlign(idxOut + dstOff, negOne, all);
        } else {
            uint32_t rem = sparseSize - srcOff;
            auto mRem = Reg::UpdateMask<int32_t>(rem);
            V v;
            Reg::StoreAlign(idxOut + dstOff, negOne, all);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            Reg::LoadAlign(v, idxIn + srcOff);
            Reg::StoreAlign(idxOut + dstOff, v, mRem);
        }
    }
}
}

// Generic virtual-batch Split-KV prepare kernel (30-AIV parallel + 64-element block-interleaved split):
// Each core task = p * rows + r independently copies Q and splits 64-element block-interleaved indices for its part.
extern "C" __attribute__((noinline)) __aicore__ void split_kv_prepare_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (!args || lanes == 0 || lane >= lanes) {
        return;
    }
    const auto *t = reinterpret_cast<__gm__ const SplitKvPrepareArgs *>(args);
    const uint32_t rows = t->rows;
    const uint32_t heads = t->heads;
    const uint32_t dim = t->dim;
    const uint32_t sparseSize = t->sparseSize;
    const uint32_t chunk = t->chunk;
    const uint32_t parts = t->parts;
    const uint32_t pageSlots = t->pageSlots;
    const bool skipMeta = (t->skipMeta != 0u);
    if (rows == 0 || rows > 8 || heads == 0 || heads > 16 || dim != 512 ||
        sparseSize == 0 || sparseSize > 4096 || chunk == 0 || (chunk & 63u) != 0 || chunk > 1024 ||
        parts < 2 || parts > 16 || pageSlots == 0 || pageSlots > 4096) {
        return;
    }

    GlobalTensor<bfloat16_t> qGm, qRepGm;
    GlobalTensor<int32_t> idxGm, pagesGm, kvLenGm, idxSpGm, pagesSpGm, kvLenSpGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ios[0]));
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ios[1]));
    pagesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ios[2]));
    kvLenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ios[3]));
    qRepGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ios[4]));
    idxSpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ios[5]));
    pagesSpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ios[6]));
    kvLenSpGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ios[7]));

    // UB allocations (all 32B-aligned, total < 40 KiB).
    LocalTensor<bfloat16_t> qUb(TPosition::VECCALC, 0, 16 * 512);
    LocalTensor<int32_t> idxInUb(TPosition::VECCALC, 16384, 4096 + 64);
    LocalTensor<int32_t> idxOutUb(TPosition::VECCALC, 33024, 1024);
    LocalTensor<int32_t> kvUb(TPosition::VECCALC, 37120, 32);

    const DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
    const uint32_t rowElems = heads * dim;
    const uint32_t totalTasks = parts * rows;
    auto *idxInPtr = reinterpret_cast<__ubuf__ int32_t *>(idxInUb.GetPhyAddr());
    auto *idxOutPtr = reinterpret_cast<__ubuf__ int32_t *>(idxOutUb.GetPhyAddr());

    // Each task = p * rows + r runs in parallel across AIVs, prefetching Q and indices concurrently with no serial bottleneck.
    for (uint32_t task = lane; task < totalTasks; task += lanes) {
        const uint32_t p = task / rows;
        const uint32_t r = task % rows;
        if (task != lane) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        DataCopy(qUb, qGm[r * rowElems], rowElems);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        if (!skipMeta) {
            DataCopyPad(idxInUb, idxGm[r * sparseSize],
                        DataCopyExtParams{1, static_cast<uint32_t>(sparseSize * sizeof(int32_t)), 0, 0, 0}, padI32);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(qRepGm[task * rowElems], qUb, rowElems);

        if (!skipMeta) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            CopyBlockInterleaved(idxInPtr, idxOutPtr, sparseSize, chunk, parts, p);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(idxSpGm[task * chunk], idxOutUb, chunk);
        }
    }

    // lane == 0 also replicates pages and kv_lens across parts (only a few hundred bytes).
    if (!skipMeta && lane == 0) {
        const DataCopyExtParams pageCopy{1, static_cast<uint32_t>(pageSlots * sizeof(int32_t)), 0, 0, 0};
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        DataCopyPad(idxInUb, pagesGm, pageCopy, padI32);
        DataCopyPad(kvUb, kvLenGm, DataCopyExtParams{1, 4, 0, 0, 0}, padI32);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        const int32_t kvVal = kvUb.GetValue(0);
        for (uint32_t p = 0; p < parts; ++p) kvUb.SetValue(p, kvVal);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        for (uint32_t p = 0; p < parts; ++p) DataCopyPad(pagesSpGm[p * pageSlots], idxInUb, pageCopy);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        DataCopyPad(kvLenSpGm, kvUb, DataCopyExtParams{1, static_cast<uint32_t>(parts * sizeof(int32_t)), 0, 0, 0});
    }

    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void split_kv_prepare()
{
    split_kv_prepare_impl_v2(nullptr, nullptr, 0, 0);
}
