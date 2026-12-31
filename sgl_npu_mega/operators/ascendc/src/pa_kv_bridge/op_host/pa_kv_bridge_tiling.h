// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_PA_KV_BRIDGE_TILING_H
#define DSV41_PA_KV_BRIDGE_TILING_H

#include <cstddef>
#include <cstdint>

// Wave-14D #3: 1-AIV fused DsparkVerifyEpilogue._static_epilogue (stride=6, gamma=5, bs in [1..64]).
struct PaDsparkEpilogueDesc {
    uint64_t candidates;                 // [0]  [bs, 6] int64 (or int32 via flag bit 10)
    uint64_t target_predict;             // [1]  [bs*6]  int64 (or int32 via flag bit 11)
    uint64_t seq_lens;                   // [2]  [bs]    int32/int64 (bit 0)
    uint64_t req_pool_indices;           // [3]  [bs]    int32/int64 (bit 1)
    uint64_t out_cache_loc;              // [4]  [bs*6]  int32/int64 (bit 2), nullable
    uint64_t full_to_swa;                // [5]  [map_len] int32 (or int64 via bit 9), nullable
    uint64_t verify_lens;                // [6]  [bs]    int32/int64 (bit 3), nullable -> 6
    uint64_t inject_gate;                // [7]  [1]     int32/int64 (bit 4), nullable -> 1
    uint64_t num_correct_drafts_out;     // [8]  [bs]    int32 (or int64 via bit 7)
    uint64_t bonus_out;                  // [9]  [bs]    int64
    uint64_t cap_trim_lens_out;          // [10] [bs]    int32
    uint64_t accept_lens_out;            // [11] [bs]    int32
    uint64_t new_seq_lens_out;           // [12] [bs]    int32/int64 (bit 5)
    uint64_t out_tokens_out;             // [13] [bs, 6] int64
    uint64_t block_accept_lens_out;      // [14] [bs]    int32, nullable
    uint64_t engram_history;             // [15] [pool, hist_width] int64 (or int32 via bit 8), nullable
    uint64_t future_relay_new_seq_lens;  // [16] [pool]  int32/int64 (bit 6), nullable
    uint64_t future_relay_output_tokens; // [17] [pool]  int64, nullable
    uint64_t committed_swa_loc_out;      // [18] [bs*6]  int32, nullable
    uint64_t gated_commit_lens_out;      // [19] [bs]    int32, nullable
};
static_assert(sizeof(PaDsparkEpilogueDesc) == 160u, "PaDsparkEpilogueDesc layout mismatch");

namespace pa_kv_tiling {

constexpr uint32_t kMetaBlockDim = 1u;
constexpr uint32_t kGatherBlockDim = 64u;

struct PaKvTilingData {
    uint32_t block_dim;
};


inline int compute_assign_extend_uniform_tiling(
        void** ptrs7, uint32_t bs, uint32_t width, uint32_t pool_len, PaKvTilingData& tiling) {
    if (!ptrs7 || !ptrs7[0] || !ptrs7[1] || !ptrs7[2] || !ptrs7[3] ||
        bs == 0u || bs > 64u || width == 0u || width > 64u || pool_len == 0u) return -1;
    tiling.block_dim = kMetaBlockDim;
    return 0;
}


}  // namespace pa_kv_tiling

#endif  // DSV41_PA_KV_BRIDGE_TILING_H
