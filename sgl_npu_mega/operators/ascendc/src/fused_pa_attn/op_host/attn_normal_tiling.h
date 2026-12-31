// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_ATTN_NORMAL_TILING_H
#define DSV41_ATTN_NORMAL_TILING_H

#include <cstddef>
#include <cstdint>

namespace ag_normal {

constexpr uint32_t kWorkers = 32u;
constexpr uint32_t kWorld = 8u;
constexpr uint32_t kMaxT = 6u;

// Byte offsets inside the shared 6 MiB L2-hot workspace buffer (all 4 KiB-aligned)
constexpr uint64_t WS_X_PAD        = 0;              // 16 * 5120 * 2 = 163,840 B
constexpr uint64_t WS_BOTH_F32     = 256 * 1024;     // 16 * 1792 * 4 = 114,688 B
constexpr uint64_t WS_QR_PAD       = 384 * 1024;     // 16 * 1280 * 2 = 40,960 B
constexpr uint64_t WS_NEW_KV       = 448 * 1024;     // 6 * 512 * 2 = 6,144 B
constexpr uint64_t WS_Q_F32        = 512 * 1024;     // 16 * 4096 * 4 = 262,144 B
constexpr uint64_t WS_Q_ROT16      = 768 * 1024;     // 30 * 16 * 512 * 2 = 491,520 B
constexpr uint64_t WS_P_BUF        = 1280 * 1024;    // 30 * 16 * 128 * 4 = 245,760 B
constexpr uint64_t WS_P_BF16       = 1536 * 1024;    // 30 * 16 * 128 * 2 = 122,880 B
constexpr uint64_t WS_ML           = 1664 * 1024;    // 30 * 8 * 16 * 4 = 15,360 B
constexpr uint64_t WS_PART_ACC     = 1792 * 1024;    // 30 * 16 * 512 * 4 = 983,040 B
constexpr uint64_t WS_NEW_ACC      = 2816 * 1024;    // 6 * 8 * 512 * 4 = 98,304 B
constexpr uint64_t WS_MIXED_PAD    = 2944 * 1024;    // 16 * 4096 * 2 = 131,072 B
constexpr uint64_t WS_DOWN_F32     = 3072 * 1024;    // 16 * 1024 * 4 = 65,536 B
constexpr uint64_t WS_DOWN_PAD     = 3136 * 1024;    // 16 * 1024 * 2 = 32,768 B
constexpr uint64_t WS_OUT_F32_PAD  = 3328 * 1024;    // 16 * 5120 * 4 = 327,680 B
// MXFP8 activation & scale panels
constexpr uint64_t WS_A_IN         = 3840 * 1024;    // 20 * 4096 = 81,920 B
constexpr uint64_t WS_SA_IN        = 3936 * 1024;    // 20 * 128 = 2,560 B (128B-exclusive per kt!)
constexpr uint64_t WS_A_Q          = 3952 * 1024;    // 5 * 4096 = 20,480 B
constexpr uint64_t WS_SA_Q         = 3984 * 1024;    // 5 * 128 = 640 B
constexpr uint64_t WS_A_WOA        = 4000 * 1024;    // 16 * 4096 = 65,536 B
constexpr uint64_t WS_SA_WOA       = 4080 * 1024;    // 16 * 128 = 2,048 B
constexpr uint64_t WS_A_WOB        = 4096 * 1024;    // 4 * 4096 = 16,384 B
constexpr uint64_t WS_SA_WOB       = 4128 * 1024;    // 4 * 128 = 512 B (128B-exclusive per kt!)
constexpr uint64_t WS_SA_SCRATCH   = 4160 * 1024;    // 48 * 256 = 12,288 B
constexpr uint64_t WS_SA_WOA_PRIV  = 4224 * 1024;    // 32 * 2048 = 65,536 B
constexpr uint64_t WS_SA_Q_SCRATCH = 4288 * 1024;    // 6 * 640 = 3,840 B
constexpr uint64_t WS_SA_Q_PRIV    = 4304 * 1024;    // 32 * 640 = 20,480 B
// Reserved for fused Stage-0 mHC scratch
constexpr uint64_t WS_HC_TMP       = 4480 * 1024;    // 32,768 floats = 128 KiB
constexpr uint64_t WS_HC_Y         = 4608 * 1024;    // 8 * 5120 * 2 = 80 KiB
constexpr uint64_t WS_TOTAL_BYTES  = 6 * 1024 * 1024;


}  // namespace ag_normal

#endif  // DSV41_ATTN_NORMAL_TILING_H
