// SPDX-License-Identifier: Apache-2.0
#include "moe_tiling.h"
#include "mte_sentinel_common.h"
#include "../op_kernel/moe_kernel.h"

#define MEGA_TP8_V22_LAUNCH(BlockDim, WithComm, Exact7Slot, BF16Wire, w0, w1, w2, w3, w4, w5, w6, w7) \
    mx_mega_tp8_tp8_kernel<WithComm, Exact7Slot, BF16Wire><<<BlockDim, 0, stream>>>( \
        (BF)ptr[0],  (BF)ptr[1],  (FP)ptr[2],  (BF)ptr[3],  (BF)ptr[4], \
        (U8)ptr[5],  (U8)ptr[6],  (U8)ptr[7],  (U8)ptr[8],  (U8)ptr[9], \
        (U8)ptr[10], (U8)ptr[11], (U8)ptr[12], (U8)ptr[13], (I32)ptr[14], \
        (FP)ptr[15], (FP)ptr[16], (FP)ptr[17], (FP)ptr[18], (BF)ptr[19], \
        (FP)ptr[20], (BF)ptr[21], (FP)ptr[22], (FP)ptr[23], rows, rank, temp, scale, \
        (BF)ptr[24], (FP)ptr[25], (FP)ptr[26], (FP)ptr[27], (FP)ptr[28], \
        (FP)ptr[29], (FP)ptr[30], (FP)ptr[31], (FP)ptr[32], (BF)ptr[33], \
        (BF)ptr[34], (FP)ptr[35], (FP)ptr[36], (FP)ptr[37], (FP)ptr[38], \
        eps, rms, w0, w1, w2, w3, w4, w5, w6, w7)

extern "C" int mega_tp8_launch_comm_bf16(void** ptr, unsigned rows, unsigned rank,
                                         float temp, float scale, float eps, float rms,
                                         void** windows, aclrtStream stream) {
    moe_tiling::MoeTilingData tiling{};
    if (!windows || moe_tiling::compute_moe_tiling(ptr, rows, rank, temp, tiling) != 0) return -1;
    using BF = bfloat16_t*; using FP = float*; using U8 = uint8_t*; using I32 = int32_t*; using W = uint32_t*;
    MEGA_TP8_V22_LAUNCH(tiling.block_dim, true, false, true,
                        (W)windows[0], (W)windows[1], (W)windows[2], (W)windows[3],
                        (W)windows[4], (W)windows[5], (W)windows[6], (W)windows[7]);
    return 0;
}

extern "C" int project_ffn_tp8_local(void** ptr, unsigned rows, unsigned rank,
                                     float temp, float scale, float eps, float rms,
                                     aclrtStream stream) {
    moe_tiling::MoeTilingData tiling{};
    if (moe_tiling::compute_moe_tiling(ptr, rows, rank, temp, tiling) != 0) return -1;
    using BF = bfloat16_t*; using FP = float*; using U8 = uint8_t*; using I32 = int32_t*;
    MEGA_TP8_V22_LAUNCH(tiling.block_dim, false, false, false,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    return 0;
}

#undef MEGA_TP8_V22_LAUNCH

#ifndef __CCE_AICORE__
#include <hccl/hccl_comm.h>
#include <hccl/hccl_channel.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

using namespace tpot_mte;

std::mutex g_lock;
struct Context {
    HcclComm comm = nullptr;
    uint32_t rank = 0;
    void* windows[kWorld] = {};
    void* stream = nullptr;
    uint64_t min_window_bytes = 0;
    bool has_all64 = false;
    bool has_mb64 = false;
    bool has_sent = false;
};
Context g_ctx;

int report(const char* op, int rc) {
    if (rc != 0) std::fprintf(stderr, "v41 mega_tp8_tp8 %s failed, rc=%d\n", op, rc);
    return rc;
}
#define CHECK(call) do { const int rc = (call); if (rc != 0) return report(#call, rc); } while (0)

bool valid(void* base, uint64_t bytes) {
    return base && !(reinterpret_cast<uintptr_t>(base) & 31U) && bytes >= kBytes;
}

int checkSelfRs64() {
    uint32_t self64[kSelfWordsRs64];
    const void* src = static_cast<const uint32_t*>(g_ctx.windows[g_ctx.rank]) + kSelfBaseRs64;
    CHECK(aclrtMemcpy(self64, sizeof(self64), src, sizeof(self64), ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < kLanes64; ++lane) {
        const uint32_t* p = self64 + lane * kFlagWords64;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 mega_tp8_tp8 rs7_ag1 timeout rank=%u lane=%u epoch=%u phase=%u status=0x%08x\n",
                         g_ctx.rank, lane, p[0], (p[1] >> 8) & 3U, p[1]);
            return -11;
        }
    }
    return 0;
}

int checkFlags64(uint32_t base_words, const char* tag) {
    uint32_t flags64[kFlagsWords64];
    const void* src = static_cast<const uint32_t*>(g_ctx.windows[g_ctx.rank]) + base_words;
    CHECK(aclrtMemcpy(flags64, sizeof(flags64), src, sizeof(flags64), ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < kLanes64; ++lane) {
        const uint32_t* p = flags64 + lane * 2 * kGroup64 + g_ctx.rank * kFlagWords64;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 mega_tp8_tp8 %s timeout rank=%u lane=%u epoch=%u status=0x%08x\n",
                         tag, g_ctx.rank, lane, p[0], p[1]);
            return -11;
        }
    }
    return 0;
}

int checkSelfSent(uint32_t base_words, uint32_t lanes, const char* tag) {
    uint32_t self_tbl[1024u];
    const void* src = static_cast<const uint32_t*>(g_ctx.windows[g_ctx.rank]) + base_words;
    CHECK(aclrtMemcpy(self_tbl, sizeof(self_tbl), src, sizeof(self_tbl), ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const uint32_t* p = self_tbl + lane * 8u;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 mega_tp8_tp8 %s timeout rank=%u lane=%u epoch=%u status=0x%08x\n",
                         tag, g_ctx.rank, lane, p[0], p[1]);
            return -11;
        }
    }
    return 0;
}

int checkStream() {
    CHECK(aclrtSynchronizeStream(g_ctx.stream));
    uint32_t flags[kFlags];
    CHECK(aclrtMemcpy(flags, sizeof(flags), g_ctx.windows[g_ctx.rank], sizeof(flags),
                      ACL_MEMCPY_DEVICE_TO_HOST));
    for (uint32_t lane = 0; lane < kBlocks; ++lane) {
        const uint32_t* p = flags + lane * 2 * kGroup + g_ctx.rank * kFlagWords;
        if (p[1] != 0) {
            std::fprintf(stderr, "v41 mega_tp8_tp8 timeout rank=%u block=%u epoch=%u phase=%u missing=0x%02x\n",
                         g_ctx.rank, lane, p[0], (p[1] >> 8) & 3U, p[1] & 255U);
            return -10;
        }
    }
    if (g_ctx.has_all64) {
        const int rc_rs = checkSelfRs64();
        if (rc_rs != 0) return rc_rs;
        const int rc_fast = checkFlags64(kBaseWordsFast64, "fast64");
        if (rc_fast != 0) return rc_fast;
    }
    if (g_ctx.has_sent) {
        int rc = checkSelfSent(dsv41_sent::sb_attn::kBaseWords, dsv41_sent::sb_attn::kLanes, "sent_sb_attn");
        if (rc != 0) return rc;
        rc = checkSelfSent(dsv41_sent::sb_moe::kBaseWords, dsv41_sent::sb_moe::kLanes, "sent_sb_moe");
        if (rc != 0) return rc;
        rc = checkSelfSent(dsv41_sent::mb64::kBaseWords, dsv41_sent::mb64::kLanes, "sent_mb64");
        if (rc != 0) return rc;
        rc = checkSelfSent(dsv41_sent::mb64_rsag::kBaseWords, dsv41_sent::mb64_rsag::kLanes, "sent_mb64_rsag");
        if (rc != 0) return rc;
        rc = checkSelfSent(dsv41_sent::qli_s8::kBaseWords, dsv41_sent::qli_s8::kLanes, "sent_qli_s8");
        if (rc != 0) return rc;
    }
    return 0;
}

}  // namespace

extern "C" int v41_init(void* comm, int rank, int world, void* stream) {
    using namespace tpot_mte;
    std::lock_guard<std::mutex> guard(g_lock);
    if (g_ctx.comm) return report("already initialized", -1);
    if (!comm || world != int(kWorld) || rank < 0 || rank >= world) return report("arguments", -2);
    Context next;
    next.comm = comm;
    next.stream = stream;
    uint32_t size = 0;
    CHECK(HcclGetRankId(next.comm, &next.rank));
    CHECK(HcclGetRankSize(next.comm, &size));
    if (next.rank != uint32_t(rank) || size != kWorld) return report("communicator ranks", -3);
    uint64_t bytes = 0;
    CHECK(HcclGetHcclBuffer(next.comm, &next.windows[rank], &bytes));
    if (!valid(next.windows[rank], bytes)) return report("local buffer", -4);
    next.min_window_bytes = bytes;
    CHECK(aclrtMemsetAsync(next.windows[rank], bytes, 0, kFlags * sizeof(uint32_t), stream));
    if (bytes >= kEndBytesAll64) {
        void* rs_a_flags = static_cast<uint32_t*>(next.windows[rank]) + kSelfBaseRs64;
        CHECK(aclrtMemsetAsync(rs_a_flags, bytes - kSelfBaseRs64 * sizeof(uint32_t),
                               0, kZeroWordsRsA * sizeof(uint32_t), stream));
        void* fast_flags = static_cast<uint32_t*>(next.windows[rank]) + kBaseWordsFast64;
        CHECK(aclrtMemsetAsync(fast_flags, bytes - kBaseWordsFast64 * sizeof(uint32_t),
                               0, kFlagsWords64 * sizeof(uint32_t), stream));
        void* rs_b_flags = static_cast<uint32_t*>(next.windows[rank]) + kInboxBaseRsB;
        CHECK(aclrtMemsetAsync(rs_b_flags, bytes - kInboxBaseRsB * sizeof(uint32_t),
                               0, kFlagsWordsRsB * sizeof(uint32_t), stream));
    }
    if (bytes >= kMb64EndBytes) {
        void* mb64_flags = static_cast<uint32_t*>(next.windows[rank]) + kMb64BaseWords;
        CHECK(aclrtMemsetAsync(mb64_flags, bytes - kMb64BaseWords * sizeof(uint32_t),
                               0, kMb64FlagsWords * sizeof(uint32_t), stream));
    }
    if (bytes >= dsv41_sent::kSentEndBytes) {
        auto init_sent_domain = [&](uint32_t base_w, uint32_t self_w, uint32_t pay_w) -> int {
            auto* win_u32 = static_cast<uint32_t*>(next.windows[rank]);
            CHECK(aclrtMemsetAsync(win_u32 + base_w,
                                   bytes - uint64_t(base_w) * sizeof(uint32_t),
                                   0, uint64_t(self_w) * sizeof(uint32_t), stream));
            CHECK(aclrtMemsetAsync(win_u32 + base_w + self_w,
                                   bytes - uint64_t(base_w + self_w) * sizeof(uint32_t),
                                   0xFF, uint64_t(pay_w) * sizeof(uint32_t), stream));
            return 0;
        };
        CHECK(init_sent_domain(dsv41_sent::sb_attn::kBaseWords,
                               dsv41_sent::sb_attn::kSelfWords,
                               dsv41_sent::sb_attn::kPayloadWords));
        CHECK(init_sent_domain(dsv41_sent::sb_moe::kBaseWords,
                               dsv41_sent::sb_moe::kSelfWords,
                               dsv41_sent::sb_moe::kPayloadWords));
        CHECK(init_sent_domain(dsv41_sent::mb64::kBaseWords,
                               dsv41_sent::mb64::kSelfWords,
                               dsv41_sent::mb64::kPayloadWords));
        CHECK(init_sent_domain(dsv41_sent::mb64_rsag::kBaseWords,
                               dsv41_sent::mb64_rsag::kSelfWords,
                               dsv41_sent::mb64_rsag::kPayloadWords));
        CHECK(init_sent_domain(dsv41_sent::qli_s8::kBaseWords,
                               dsv41_sent::qli_s8::kSelfWords,
                               dsv41_sent::qli_s8::kPayloadWords));
    }
    CHECK(aclrtSynchronizeStream(stream));

    HcclChannelDesc desc[kWorld - 1]{};
    ChannelHandle channels[kWorld - 1]{};
    CHECK(HcclChannelDescInit(desc, kWorld - 1));
    uint32_t* layers = nullptr;
    uint32_t layerCount = 0;
    CHECK(HcclRankGraphGetLayers(next.comm, &layers, &layerCount));
    uint32_t j = 0;
    for (uint32_t peer = 0; peer < kWorld; ++peer) {
        if (peer == next.rank) continue;
        auto& d = desc[j];
        d.remoteRank = peer;
        bool linked = false;
        for (uint32_t l = 0; l < layerCount && !linked; ++l) {
            CommLink* links = nullptr;
            uint32_t n = 0;
            CHECK(HcclRankGraphGetLinks(next.comm, layers[l], rank, peer, &links, &n));
            for (uint32_t i = 0; i < n; ++i) {
                auto& link = links[i];
                if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM) continue;
                d.channelProtocol = link.linkAttr.linkProtocol;
                d.localEndpoint = link.srcEndpointDesc;
                d.remoteEndpoint = link.dstEndpointDesc;
                linked = true;
                break;
            }
        }
        if (!linked) {
            std::fprintf(stderr, "v41 mega_tp8_tp8: no UB_MEM link from %d to %u\n", rank, peer);
            return -9;
        }
        ++j;
    }
    CHECK(HcclChannelAcquire(next.comm, CommEngine::COMM_ENGINE_AIV, desc, kWorld - 1, channels));
    for (uint32_t i = 0; i < kWorld - 1; ++i) {
        const uint32_t peer = desc[i].remoteRank;
        uint64_t n = 0;
        CHECK(HcclChannelGetHcclBuffer(next.comm, channels[i], &next.windows[peer], &n));
        if (!valid(next.windows[peer], n)) return report("remote buffer", -5);
        if (n < next.min_window_bytes) next.min_window_bytes = n;
    }
    next.has_all64 = (next.min_window_bytes >= kEndBytesAll64);
    next.has_mb64  = (next.min_window_bytes >= kMb64EndBytes);
    next.has_sent  = (next.min_window_bytes >= dsv41_sent::kSentEndBytes);
    if (!next.has_sent && next.rank == 0u) {
        std::fprintf(stderr, "v41 mega_tp8_tp8 WARNING: HCCL window %.2f MiB < %.2f MiB required for sentinel domains\n",
                     double(next.min_window_bytes) / (1024.0 * 1024.0),
                     double(dsv41_sent::kSentEndBytes) / (1024.0 * 1024.0));
    }
    g_ctx = next;
    return 0;
}

extern "C" int v41_has_mb64() {
    std::lock_guard<std::mutex> guard(g_lock);
    return (g_ctx.comm && g_ctx.has_mb64) ? 1 : 0;
}

extern "C" int v41_has_sent() {
    std::lock_guard<std::mutex> guard(g_lock);
    return (g_ctx.comm && g_ctx.has_sent) ? 1 : 0;
}

extern "C" int project_ffn_tp8_bf16(void** ptr, unsigned rows, unsigned rank,
                                    float temp, float scale, float eps, float rms,
                                    aclrtStream stream) {
    using namespace tpot_mte;
    std::lock_guard<std::mutex> guard(g_lock);
    if (!g_ctx.comm) return report("not initialized", -6);
    if (rank != g_ctx.rank) return report("rank mismatch", -7);
    if (!ptr || !ptr[23]) return report("null out", -8);
    if (!g_ctx.has_all64) return report("HCCL window < 2.54 MiB for 64-lane mega_tp8_tp8", -12);
    const auto first = reinterpret_cast<uintptr_t>(ptr[23]);
    const auto base = reinterpret_cast<uintptr_t>(g_ctx.windows[g_ctx.rank]);
    if (first < base + kEndBytesAll64 && base < first + size_t(rows) * kRow * sizeof(float))
        return report("window alias", -8);
    g_ctx.stream = stream;
    CHECK(mega_tp8_launch_comm_bf16(ptr, rows, rank, temp, scale, eps, rms, g_ctx.windows, stream));
    return report("launch", aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL));
}

extern "C" int v41_windows(void** out_ptrs, uint32_t* out_rank) {
    using namespace tpot_mte;
    std::lock_guard<std::mutex> guard(g_lock);
    if (!g_ctx.comm || !out_ptrs) return -6;
    for (uint32_t i = 0; i < kWorld; ++i) out_ptrs[i] = g_ctx.windows[i];
    if (out_rank) *out_rank = g_ctx.rank;
    return 0;
}

extern "C" int v41_close() {
    std::lock_guard<std::mutex> guard(g_lock);
    if (!g_ctx.comm) return 0;
    const int rc = checkStream();
    g_ctx = Context{};
    return report("stream synchronization", rc);
}

#undef CHECK
#endif  // !__CCE_AICORE__
