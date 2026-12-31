// SPDX-License-Identifier: Apache-2.0
// BladeRT ABI-4 native_kernel_bundle MIX entry for DeepSeek-V4.1-Flash DSPARK Seed Head
// (Ascend 950DT / dav-3510, 32 AIC + 64 AIV, 1 <= T <= 64).
//
// ios[0..10] (11 slots <= PK_IO_CAPACITY=32):
//   0: main_hidden [T, 15360] BF16
//   1: positions   [T] INT64
//   2: swa_loc     [T] INT32
//   3: ori0_in     [max_slots, 608] UINT8 (in-place Draft stage-0 SWA pool)
//   4: ori1_in     [max_slots, 608] UINT8 (in-place Draft stage-1 SWA pool)
//   5: ori2_in     [max_slots, 608] UINT8 (in-place Draft stage-2 SWA pool)
//   6: desc_u64    [16] INT64 (packed uint64 descriptor; DCCI invalidated on entry)
//   7: ori0_out    [max_slots, 608] UINT8 (detached alias of ori0_in)
//   8: ori1_out    [max_slots, 608] UINT8 (detached alias of ori1_in)
//   9: ori2_out    [max_slots, 608] UINT8 (detached alias of ori2_in)
//  10: ws          [3057664] UINT8 (recyclable workspace packing all 7 scratch buffers)

#define DSV41_BLADERT_NATIVE 1

#include <stdint.h>
#include "c_api/asc_simd.h"
#include "dspark_seed_head_kernel.h"

namespace {
constexpr uint64_t kSeedDescWords = 16ull;

// Recyclable workspace byte layout (all 512B/2048B-aligned; total = 3,057,664 B ~= 2.92 MiB).
constexpr uint64_t kWsAXOff      = 0ull;                                // 4 * 60 * 4096 = 983,040 B
constexpr uint64_t kWsSaXOff     = kWsAXOff + 983040ull;                // 4 * 60 * 128  =  30,720 B
constexpr uint64_t kWsMainF32Off = kWsSaXOff + 30720ull;                // 64 * 5120 * 4 = 1,310,720 B
constexpr uint64_t kWsAMainOff   = kWsMainF32Off + 1310720ull;          // 4 * 40 * 2048 = 327,680 B
constexpr uint64_t kWsSaMainOff  = kWsAMainOff + 327680ull;             // 4 * 40 * 64   =  10,240 B
constexpr uint64_t kWsSaTmpOff   = kWsSaMainOff + 10240ull;             // 64 * 32       =   2,048 B
constexpr uint64_t kWsKvF32Off   = kWsSaTmpOff + 2048ull;               // 64 * 1536 * 4 = 393,216 B
constexpr uint64_t kWsTotalBytes = kWsKvF32Off + 393216ull;             // 3,057,664 B

static_assert((kWsSaXOff & 511ull) == 0ull, "kWsSaXOff must be 512B aligned");
static_assert((kWsMainF32Off & 511ull) == 0ull, "kWsMainF32Off must be 512B aligned");
static_assert((kWsAMainOff & 511ull) == 0ull, "kWsAMainOff must be 512B aligned");
static_assert((kWsSaMainOff & 511ull) == 0ull, "kWsSaMainOff must be 512B aligned");
static_assert((kWsSaTmpOff & 511ull) == 0ull, "kWsSaTmpOff must be 512B aligned");
static_assert((kWsKvF32Off & 511ull) == 0ull, "kWsKvF32Off must be 512B aligned");
static_assert(kWsTotalBytes == 3057664ull, "kWsTotalBytes must match target_aux_native.py");

__aicore__ inline float u32_bits_to_f32(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } cvt{};
    cvt.u = bits;
    return cvt.f;
}
}  // namespace

extern "C" __attribute__((noinline, used)) __aicore__ void dsv41_dspark_seed_mx8_mb_impl(
        __gm__ const uint64_t* ios) {
    if (ios == nullptr) {
        return;
    }

    auto* hidden_u8 = reinterpret_cast<__gm__ uint8_t*>(ios[0]);
    auto* positions_i64 = reinterpret_cast<__gm__ int64_t*>(ios[1]);
    auto* swa_loc_i32 = reinterpret_cast<__gm__ int32_t*>(ios[2]);
    auto* ori0_in = reinterpret_cast<__gm__ uint8_t*>(ios[3]);
    auto* ori1_in = reinterpret_cast<__gm__ uint8_t*>(ios[4]);
    auto* ori2_in = reinterpret_cast<__gm__ uint8_t*>(ios[5]);
    auto* desc = reinterpret_cast<__gm__ const uint64_t*>(ios[6]);
    auto* ori0_out = reinterpret_cast<__gm__ uint8_t*>(ios[7]);
    auto* ori1_out = reinterpret_cast<__gm__ uint8_t*>(ios[8]);
    auto* ori2_out = reinterpret_cast<__gm__ uint8_t*>(ios[9]);
    auto* ws = reinterpret_cast<__gm__ uint8_t*>(ios[10]);

    if (desc == nullptr || ws == nullptr || hidden_u8 == nullptr ||
        positions_i64 == nullptr || swa_loc_i32 == nullptr) {
        return;
    }

    // Coherent scalar load of desc_u64 across mutated replays under no_dcci=True.
    dsv41::dcci_range(desc, kSeedDescWords * sizeof(uint64_t));

    auto* b_wm = reinterpret_cast<__gm__ uint8_t*>(desc[0]);
    auto* sb_wm = reinterpret_cast<__gm__ uint8_t*>(desc[1]);
    auto* mn_f32 = reinterpret_cast<__gm__ float*>(desc[2]);
    auto* b_wk = reinterpret_cast<__gm__ uint8_t*>(desc[3]);
    auto* sb_wk = reinterpret_cast<__gm__ uint8_t*>(desc[4]);
    auto* kn_f32 = reinterpret_cast<__gm__ float*>(desc[5]);
    auto* table_f32 = reinterpret_cast<__gm__ float*>(desc[6]);

    const unsigned T = static_cast<unsigned>(desc[7]);
    const float eps_main = u32_bits_to_f32(static_cast<uint32_t>(desc[8]));
    const float eps_kv = u32_bits_to_f32(static_cast<uint32_t>(desc[9]));
    const uint64_t max_slots = desc[10];

    if (T == 0u || T > dspark_seed_head::kMaxSeedMbT ||
        b_wm == nullptr || sb_wm == nullptr || mn_f32 == nullptr ||
        b_wk == nullptr || sb_wk == nullptr || kn_f32 == nullptr || table_f32 == nullptr) {
        return;
    }

    auto* ori0_u8 = (ori0_out != nullptr) ? ori0_out : ori0_in;
    auto* ori1_u8 = (ori1_out != nullptr) ? ori1_out : ori1_in;
    auto* ori2_u8 = (ori2_out != nullptr) ? ori2_out : ori2_in;
    if (ori0_u8 == nullptr || ori1_u8 == nullptr || ori2_u8 == nullptr) {
        return;
    }

    auto* a_x = ws + kWsAXOff;
    auto* sa_x = ws + kWsSaXOff;
    auto* main_f32 = reinterpret_cast<__gm__ float*>(ws + kWsMainF32Off);
    auto* a_main = ws + kWsAMainOff;
    auto* sa_main = ws + kWsSaMainOff;
    auto* sa_tmp = ws + kWsSaTmpOff;
    auto* kv_f32 = reinterpret_cast<__gm__ float*>(ws + kWsKvF32Off);

    const unsigned blk = static_cast<unsigned>(get_block_idx());
    unsigned sub = 0u;
#ifdef __DAV_C310_VEC__
    sub = static_cast<unsigned>(get_subblockid());
#endif

    ag_seed_sgl_mx8_mb_body(
        blk, sub,
        hidden_u8,
        b_wm, sb_wm, mn_f32,
        b_wk, sb_wk, kn_f32, table_f32,
        ori0_u8, ori1_u8, ori2_u8,
        a_x, sa_x, main_f32, a_main, sa_main, sa_tmp, kv_f32,
        positions_i64, swa_loc_i32,
        T, eps_main, eps_kv, max_slots);
}

extern "C" __global__ __aicore__ __mix__(1, 2) void dsv41_dspark_seed_mx8_mb() {
    dsv41_dspark_seed_mx8_mb_impl(nullptr);
}
