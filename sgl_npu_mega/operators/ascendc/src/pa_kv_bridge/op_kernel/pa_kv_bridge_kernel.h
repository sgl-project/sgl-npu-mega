#pragma once
#include "../op_host/pa_kv_bridge_tiling.h"

// SPDX-License-Identifier: Apache-2.0
// Ascend 950DT (dav-3510) SGLang PA_BBND Metadata & Out-of-Graph Extend Kernel:
//   - BladeRT native bodies: pa_opt41_replay_meta_batch_body,
//     pa_opt41_verify_in_graph_meta_body, pa_dspark_static_epilogue_body
//   - Host runtime kernel (libpa_kv_bridge.so): pa_assign_extend_uniform_kernel

#ifndef DSV41_BLADERT_NATIVE
#include "acl/acl.h"
#endif
#include "pa_kv_common.h"
#include "sync_common.h"

// 1-AIV OPT-41B SGLang Replay / Verify / Epilogue Metadata helpers
namespace opt41_meta {

__aicore__ inline void dcci_range(__gm__ const void* ptr, uint64_t nbytes) {
    dsv41::dcci_no_dsb(ptr, nbytes);
}

__aicore__ inline int64_t read_idx_raw(__gm__ const void* base, uint64_t off, bool is_i64) {
    if (is_i64) {
        return *reinterpret_cast<__gm__ const volatile int64_t*>(
            reinterpret_cast<__gm__ const int64_t*>(base) + off);
    }
    return static_cast<int64_t>(*reinterpret_cast<__gm__ const volatile int32_t*>(
        reinterpret_cast<__gm__ const int32_t*>(base) + off));
}

__aicore__ inline uint8_t read_u8_raw(__gm__ const void* base, uint64_t off) {
    return *reinterpret_cast<__gm__ const volatile uint8_t*>(
        reinterpret_cast<__gm__ const uint8_t*>(base) + off);
}

__aicore__ inline void write_idx(__gm__ void* base, uint64_t off, int64_t val, bool is_i64) {
    if (is_i64) {
        reinterpret_cast<__gm__ int64_t*>(base)[off] = val;
    } else {
        reinterpret_cast<__gm__ int32_t*>(base)[off] = static_cast<int32_t>(val);
    }
}

__aicore__ inline int64_t floor_div_pos(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a - q * b;
    return (r < 0) ? (q - 1) : q;
}

__aicore__ inline int64_t floor_div_pos(int64_t a, int64_t b, bool b_pow2, unsigned b_shift) {
    if (b_pow2) {
        return (a >= 0)
            ? static_cast<int64_t>(static_cast<uint64_t>(a) >> b_shift)
            : static_cast<int64_t>(~((~static_cast<uint64_t>(a)) >> b_shift));
    }
    return floor_div_pos(a, b);
}

} // namespace opt41_meta

// 1-AIV OPT-41B SGLang Multi-Batch (1 <= bs <= 64) Replay Metadata body.
// Single-AIV avoids 64B DCache false sharing across adjacent batch rows for any bt_stride
// (including non-multiple-of-16 widths such as 66 pages) while collapsing ~30 PyTorch ops into 1 launch.
// Caller must gate execution to AIV 0 (standalone `block_idx == 0`; BladeRT MIX `blk == 0 && sub == 0`).
__aicore__ inline void pa_opt41_replay_meta_batch_body(
        __gm__ const void* req_to_token,
        __gm__ const void* req_pool_indices,
        __gm__ const void* full_to_swa_mapping,
        __gm__ const void* out_cache_loc,
        __gm__ void* block_tables,
        __gm__ void* block_tables_swa,
        __gm__ void* swa_page_table,
        __gm__ void* cycle_tbl,
        __gm__ void* actual_seq_lengths_kv,
        __gm__ void* start_pos,
        __gm__ void* seqused,
        __gm__ void* live_mask_buf,
        __gm__ void* swa_loc_out,
        __gm__ const void* seq_lens_dev,
        uint32_t bs,
        uint32_t req_stride,
        uint32_t bt_stride,
        uint32_t page_size,
        uint32_t max_seq_pages_packed,
        uint32_t map_len,
        uint32_t n_loc_packed,
        uint32_t n_tok,
        uint32_t dtype_flags) {

    const bool rtt_i64 = (dtype_flags & (1u << 0)) != 0u;
    const bool rpi_i64 = (dtype_flags & (1u << 1)) != 0u;
    const bool map_i64 = (dtype_flags & (1u << 2)) != 0u;
    const bool loc_i64 = (dtype_flags & (1u << 3)) != 0u;
    const bool bt_i64  = (dtype_flags & (1u << 4)) != 0u;
    const bool bts_i64 = (dtype_flags & (1u << 5)) != 0u;
    const bool spt_i64 = (dtype_flags & (1u << 6)) != 0u;
    const bool cyc_i64 = (dtype_flags & (1u << 7)) != 0u;
    const bool act_i64 = (dtype_flags & (1u << 8)) != 0u;
    const bool sp_i64  = (dtype_flags & (1u << 9)) != 0u;
    const bool su_i64  = (dtype_flags & (1u << 10)) != 0u;
    const bool lm_i64  = (dtype_flags & (1u << 11)) != 0u;
    const bool slo_i64 = (dtype_flags & (1u << 12)) != 0u;
    const bool lm_u8   = (dtype_flags & (1u << 16)) != 0u;
    const bool sl_i64  = (dtype_flags & (1u << 17)) != 0u;

    const int64_t ps = static_cast<int64_t>(page_size);
    const bool ps_pow2 = (page_size & (page_size - 1u)) == 0u;
    const unsigned ps_shift = ps_pow2 ? static_cast<unsigned>(__builtin_ctz(page_size)) : 0u;
    const int64_t n_tok_i64 = static_cast<int64_t>(n_tok);
    const uint32_t active_max_pages = max_seq_pages_packed & 0xffffu;
    uint32_t clear_to_pages = (max_seq_pages_packed >> 16) & 0xffffu;
    if (clear_to_pages == 0u) clear_to_pages = active_max_pages;
    if (bt_stride > 0u && clear_to_pages > bt_stride) clear_to_pages = bt_stride;
    const uint32_t req_pages = (req_stride == 0u) ? 0u : ((req_stride - 1u) / page_size + 1u);
    uint32_t cap_pages = (active_max_pages < req_pages) ? active_max_pages : req_pages;
    if (bt_stride > 0u && cap_pages > bt_stride) cap_pages = bt_stride;
    const int64_t cap_tokens = static_cast<int64_t>(cap_pages) * ps;

    // Batched upfront DCCI + single DSB_DDR eliminates ~250 per-element DDR barriers (64 us -> ~8 us).
    const uint32_t n_loc = n_loc_packed & 0xffffu;
    uint32_t swa_loc_cap = (n_loc_packed >> 16) & 0xffffu;
    if (swa_loc_cap < n_loc) swa_loc_cap = n_loc;
    opt41_meta::dcci_range(req_pool_indices, static_cast<uint64_t>(bs) * (rpi_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(seq_lens_dev, static_cast<uint64_t>(bs) * (sl_i64 ? 8ull : 4ull));
    if (out_cache_loc != nullptr && n_loc > 0u) {
        opt41_meta::dcci_range(out_cache_loc, static_cast<uint64_t>(n_loc) * (loc_i64 ? 8ull : 4ull));
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    // Store per-batch metadata & dynamic fl_ub [1024..132096) (128 KiB = 16,384 int64) in UB
    // and batch all bs rows' req_to_token + full_to_swa DCCIs per chunk (128K BS=8: 66 -> 2 DSB_DDR).
    __ubuf__ uint8_t*  ub         = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
    __ubuf__ int64_t*  req_ub     = reinterpret_cast<__ubuf__ int64_t*>(ub);             // 64 * 8 = 512 B
    __ubuf__ uint32_t* peff_ub    = reinterpret_cast<__ubuf__ uint32_t*>(ub + 512u);    // 64 * 4 = 256 B
    __ubuf__ int64_t*  fl_ub      = reinterpret_cast<__ubuf__ int64_t*>(ub + 1024u);   // 16,384 * 8 = 131,072 B
    const uint64_t rtt_elem_sz = rtt_i64 ? 8ull : 4ull;
    const uint64_t map_elem_sz = map_i64 ? 8ull : 4ull;

    uint32_t max_peff = 0u;
    for (uint32_t b = 0u; b < bs; ++b) {
        const int64_t req_idx = opt41_meta::read_idx_raw(req_pool_indices, b, rpi_i64);
        int64_t live_dev = opt41_meta::read_idx_raw(seq_lens_dev, b, sl_i64);
        if (live_dev < 0) live_dev = 0;
        int64_t final_dev = (live_dev > 0) ? (live_dev + n_tok_i64) : 0;
        if (cap_tokens > 0 && final_dev > cap_tokens) final_dev = cap_tokens;

        uint32_t pages_eff = 0u;
        if (final_dev > 0 && req_idx >= 0) {
            const int64_t need_pages = (final_dev + ps - 1) / ps;
            pages_eff = (static_cast<uint32_t>(need_pages) < cap_pages)
                            ? static_cast<uint32_t>(need_pages)
                            : cap_pages;
        }
        req_ub[b] = req_idx;
        peff_ub[b] = pages_eff;
        if (pages_eff > max_peff) max_peff = pages_eff;

        if (cycle_tbl != nullptr) {
            opt41_meta::write_idx(cycle_tbl, b, req_idx, cyc_i64);
        }
        if (actual_seq_lengths_kv != nullptr) {
            opt41_meta::write_idx(actual_seq_lengths_kv, b, (final_dev > 0) ? final_dev : 1LL, act_i64);
        }
        if (start_pos != nullptr) {
            opt41_meta::write_idx(start_pos, b, live_dev, sp_i64);
        }
        if (seqused != nullptr) {
            opt41_meta::write_idx(seqused, b, (live_dev > 0) ? n_tok_i64 : 0LL, su_i64);
        }
        if (live_mask_buf != nullptr && n_tok > 0u) {
            const int64_t mv = (final_dev > n_tok_i64) ? 1LL : 0LL;
            const uint64_t base_m = static_cast<uint64_t>(b) * static_cast<uint64_t>(n_tok);
            if (lm_u8) {
                __gm__ uint8_t* dst = reinterpret_cast<__gm__ uint8_t*>(live_mask_buf);
                const uint8_t v = (mv != 0) ? 1u : 0u;
                for (uint32_t k = 0u; k < n_tok; ++k) dst[base_m + k] = v;
            } else {
                for (uint32_t k = 0u; k < n_tok; ++k) opt41_meta::write_idx(live_mask_buf, base_m + k, mv, lm_i64);
            }
        }
    }

    if (bt_stride > 0u && (clear_to_pages > 0u || max_peff > 0u)) {
        uint32_t chunk = 16384u / bs;
        if (max_peff > 0u && chunk > max_peff) chunk = max_peff;
        if (chunk == 0u) chunk = 1u;
        for (uint32_t p0 = 0u; p0 < max_peff; p0 += chunk) {
            bool any_rtt = false;
            for (uint32_t b = 0u; b < bs; ++b) {
                const uint32_t peff = peff_ub[b];
                if (p0 >= peff) continue;
                const uint32_t cnt = ((peff - p0) < chunk) ? (peff - p0) : chunk;
                const uint64_t src_row = static_cast<uint64_t>(req_ub[b]) * static_cast<uint64_t>(req_stride);
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint64_t off = src_row + static_cast<uint64_t>(p0 + k) * page_size;
                    const uint64_t addr = reinterpret_cast<uint64_t>(req_to_token) + off * rtt_elem_sz;
                    asc_dcci_single(reinterpret_cast<__gm__ void*>(addr & ~63ull));
                    any_rtt = true;
                }
            }
            if (any_rtt) asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
            bool any_map = false;
            for (uint32_t b = 0u; b < bs; ++b) {
                const uint32_t peff = peff_ub[b];
                if (p0 >= peff) continue;
                const uint32_t cnt = ((peff - p0) < chunk) ? (peff - p0) : chunk;
                const uint64_t src_row = static_cast<uint64_t>(req_ub[b]) * static_cast<uint64_t>(req_stride);
                const uint32_t fl_base = b * chunk;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint64_t off = src_row + static_cast<uint64_t>(p0 + k) * page_size;
                    const int64_t full_loc = opt41_meta::read_idx_raw(req_to_token, off, rtt_i64);
                    fl_ub[fl_base + k] = full_loc;
                    if (full_loc >= 0 && static_cast<uint64_t>(full_loc) < map_len) {
                        const uint64_t maddr = reinterpret_cast<uint64_t>(full_to_swa_mapping) +
                                               static_cast<uint64_t>(full_loc) * map_elem_sz;
                        asc_dcci_single(reinterpret_cast<__gm__ void*>(maddr & ~63ull));
                        any_map = true;
                    }
                }
            }
            if (any_map) asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
            for (uint32_t b = 0u; b < bs; ++b) {
                const uint32_t peff = peff_ub[b];
                if (p0 >= peff) continue;
                const uint32_t cnt = ((peff - p0) < chunk) ? (peff - p0) : chunk;
                const uint64_t dst_row = static_cast<uint64_t>(b) * static_cast<uint64_t>(bt_stride);
                const uint32_t fl_base = b * chunk;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t p = p0 + k;
                    const int64_t full_loc = fl_ub[fl_base + k];
                    if (block_tables != nullptr) {
                        opt41_meta::write_idx(
                            block_tables, dst_row + p,
                            opt41_meta::floor_div_pos(full_loc, ps, ps_pow2, ps_shift), bt_i64);
                    }
                    const int64_t swa_tok = (full_loc >= 0 && static_cast<uint64_t>(full_loc) < map_len)
                        ? opt41_meta::read_idx_raw(full_to_swa_mapping, static_cast<uint64_t>(full_loc), map_i64)
                        : -1LL;
                    const int64_t swa_pg = opt41_meta::floor_div_pos(swa_tok, ps, ps_pow2, ps_shift);
                    if (block_tables_swa != nullptr) {
                        opt41_meta::write_idx(block_tables_swa, dst_row + p, swa_pg, bts_i64);
                    }
                    if (swa_page_table != nullptr) {
                        opt41_meta::write_idx(swa_page_table, dst_row + p, swa_pg, spt_i64);
                    }
                }
            }
        }
        for (uint32_t b = 0u; b < bs; ++b) {
            const uint32_t peff = peff_ub[b];
            const uint32_t row_clear = (clear_to_pages < peff) ? peff : clear_to_pages;
            const uint64_t dst_row = static_cast<uint64_t>(b) * static_cast<uint64_t>(bt_stride);
            for (uint32_t p = peff; p < row_clear; ++p) {
                if (block_tables != nullptr) opt41_meta::write_idx(block_tables, dst_row + p, 0LL, bt_i64);
                if (block_tables_swa != nullptr) opt41_meta::write_idx(block_tables_swa, dst_row + p, 0LL, bts_i64);
                if (swa_page_table != nullptr) opt41_meta::write_idx(swa_page_table, dst_row + p, 0LL, spt_i64);
            }
        }
    }

    if (bt_stride > 0u && clear_to_pages > 0u) {
        const uint64_t total_elems = static_cast<uint64_t>(bs) * static_cast<uint64_t>(bt_stride);
        if (block_tables != nullptr) opt41_meta::dcci_range(block_tables, total_elems * (bt_i64 ? 8ull : 4ull));
        if (block_tables_swa != nullptr) opt41_meta::dcci_range(block_tables_swa, total_elems * (bts_i64 ? 8ull : 4ull));
        if (swa_page_table != nullptr) opt41_meta::dcci_range(swa_page_table, total_elems * (spt_i64 ? 8ull : 4ull));
    }
    if (cycle_tbl != nullptr) opt41_meta::dcci_range(cycle_tbl, static_cast<uint64_t>(bs) * (cyc_i64 ? 8ull : 4ull));
    if (actual_seq_lengths_kv != nullptr) opt41_meta::dcci_range(actual_seq_lengths_kv, static_cast<uint64_t>(bs) * (act_i64 ? 8ull : 4ull));
    if (start_pos != nullptr) opt41_meta::dcci_range(start_pos, static_cast<uint64_t>(bs) * (sp_i64 ? 8ull : 4ull));
    if (seqused != nullptr) opt41_meta::dcci_range(seqused, static_cast<uint64_t>(bs) * (su_i64 ? 8ull : 4ull));
    if (live_mask_buf != nullptr && n_tok > 0u) {
        const uint64_t n_lm = static_cast<uint64_t>(bs) * static_cast<uint64_t>(n_tok);
        opt41_meta::dcci_range(live_mask_buf, lm_u8 ? n_lm : (n_lm * (lm_i64 ? 8ull : 4ull)));
    }

    if (swa_loc_out != nullptr && swa_loc_cap > 0u) {
        if (out_cache_loc != nullptr && n_loc > 0u) {
            for (uint32_t i0 = 0u; i0 < n_loc; i0 += 16384u) {
                const uint32_t cnt = ((n_loc - i0) < 16384u) ? (n_loc - i0) : 16384u;
                bool any_map = false;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const int64_t fl = opt41_meta::read_idx_raw(out_cache_loc, i0 + k, loc_i64);
                    fl_ub[k] = fl;
                    if (fl >= 0 && static_cast<uint64_t>(fl) < map_len) {
                        const uint64_t maddr = reinterpret_cast<uint64_t>(full_to_swa_mapping) +
                                               static_cast<uint64_t>(fl) * map_elem_sz;
                        asc_dcci_single(reinterpret_cast<__gm__ void*>(maddr & ~63ull));
                        any_map = true;
                    }
                }
                if (any_map) asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const int64_t fl = fl_ub[k];
                    const int64_t sl = (fl >= 0 && static_cast<uint64_t>(fl) < map_len)
                        ? opt41_meta::read_idx_raw(full_to_swa_mapping, static_cast<uint64_t>(fl), map_i64)
                        : -1LL;
                    opt41_meta::write_idx(swa_loc_out, i0 + k, sl, slo_i64);
                }
            }
        }
        const uint32_t zero_beg = (out_cache_loc != nullptr) ? n_loc : 0u;
        for (uint32_t i = zero_beg; i < swa_loc_cap; ++i) {
            opt41_meta::write_idx(swa_loc_out, i, 0LL, slo_i64);
        }
        opt41_meta::dcci_range(swa_loc_out, static_cast<uint64_t>(swa_loc_cap) * (slo_i64 ? 8ull : 4ull));
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    asc_sync_pipe(PIPE_ALL);
}

// 1-AIV Stage 6E-2a in-graph verify metadata body (supports 1 <= bs <= 16, T <= 64 via T_packed = T | (bs << 16))
__aicore__ inline void pa_opt41_verify_in_graph_meta_body(
        __gm__ const void* positions,
        __gm__ const void* out_cache_loc,
        __gm__ const void* live_mask,
        __gm__ const void* block_tables,
        __gm__ const void* actual_seq_lengths_kv,
        __gm__ const void* seqused,
        __gm__ void* pos_c1,
        __gm__ void* loc_c1,
        __gm__ void* topk_len_c1,
        __gm__ void* idx_pt_c1,
        __gm__ void* pos_c2,
        __gm__ void* loc_c2,
        __gm__ void* topk_len_c2,
        __gm__ void* idx_pt_c2,
        __gm__ void* kv_lens_c1,
        __gm__ void* cmp_lens_c2,
        __gm__ void* cmp_res_c2,
        __gm__ void* vis_blocks_c1,
        uint32_t T_packed,
        uint32_t cap_c2,
        uint32_t page_size,
        uint32_t max_pages,
        uint32_t index_topk,
        uint32_t cand_step,
        uint32_t cand_topk_blocks,
        uint32_t dtype_flags) {

    const uint32_t T  = T_packed & 0xffffu;
    const uint32_t bs = (T_packed >> 16) ? (T_packed >> 16) : 1u;

    const bool pos_i64 = (dtype_flags & (1u << 0)) != 0u;
    const bool loc_i64 = (dtype_flags & (1u << 1)) != 0u;
    const bool lm_i64  = (dtype_flags & (1u << 2)) != 0u;
    const bool bt_i64  = (dtype_flags & (1u << 3)) != 0u;
    const bool act_i64 = (dtype_flags & (1u << 4)) != 0u;
    const bool su_i64  = (dtype_flags & (1u << 5)) != 0u;
    const bool pc1_i64 = (dtype_flags & (1u << 6)) != 0u;
    const bool lc1_i64 = (dtype_flags & (1u << 7)) != 0u;
    const bool pc2_i64 = (dtype_flags & (1u << 10)) != 0u;
    const bool lc2_i64 = (dtype_flags & (1u << 11)) != 0u;
    const bool lm_u8   = (dtype_flags & (1u << 16)) != 0u;

    const int64_t ps = static_cast<int64_t>(page_size);
    const int64_t topk_lim = static_cast<int64_t>(index_topk);
    const int64_t cstep = static_cast<int64_t>(cand_step > 0u ? cand_step : 1u);
    const int64_t cmax = static_cast<int64_t>(cand_topk_blocks > 0u ? cand_topk_blocks : 1u);

    // Batched upfront DCCI + single DSB_DDR eliminates ~650 per-element DDR barriers (118.5 us -> ~6 us!).
    const uint64_t total_pages = static_cast<uint64_t>(bs) * static_cast<uint64_t>(max_pages);
    __gm__ int32_t* pt1 = reinterpret_cast<__gm__ int32_t*>(idx_pt_c1);
    __gm__ int32_t* pt2 = reinterpret_cast<__gm__ int32_t*>(idx_pt_c2);
    const bool need_idx_pt =
        (pt1 != nullptr || pt2 != nullptr) &&
        (block_tables != nullptr) && (total_pages > 0ull);
    const bool can_dma_bt = (need_idx_pt && !bt_i64 &&
                             (reinterpret_cast<uint64_t>(block_tables) & 31ull) == 0ull &&
                             (pt1 == nullptr || (reinterpret_cast<uint64_t>(pt1) & 31ull) == 0ull) &&
                             (pt2 == nullptr || (reinterpret_cast<uint64_t>(pt2) & 31ull) == 0ull));
    const uint64_t aligned_pg = can_dma_bt ? (total_pages & ~15ull) : 0ull;

    opt41_meta::dcci_range(positions, static_cast<uint64_t>(T) * (pos_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(out_cache_loc, static_cast<uint64_t>(T) * (loc_i64 ? 8ull : 4ull));
    if (live_mask != nullptr) {
        opt41_meta::dcci_range(live_mask, static_cast<uint64_t>(T) * (lm_u8 ? 1ull : (lm_i64 ? 8ull : 4ull)));
    }
    if (need_idx_pt && total_pages > aligned_pg) {
        const uint64_t bt_es = bt_i64 ? 8ull : 4ull;
        opt41_meta::dcci_range(
            reinterpret_cast<__gm__ const uint8_t*>(block_tables) + aligned_pg * bt_es,
            (total_pages - aligned_pg) * bt_es);
    }
    if (actual_seq_lengths_kv != nullptr) {
        opt41_meta::dcci_range(actual_seq_lengths_kv, static_cast<uint64_t>(bs) * (act_i64 ? 8ull : 4ull));
    }
    if (seqused != nullptr) {
        opt41_meta::dcci_range(seqused, static_cast<uint64_t>(bs) * (su_i64 ? 8ull : 4ull));
    }
#ifdef DSV41_BLADERT_NATIVE
    // Pre-invalidate scalar output buffers for no_dcci=True partial-cacheline safety across replays.
    if (pos_c1 != nullptr) opt41_meta::dcci_range(pos_c1, static_cast<uint64_t>(T) * (pc1_i64 ? 8ull : 4ull));
    if (loc_c1 != nullptr) opt41_meta::dcci_range(loc_c1, static_cast<uint64_t>(T) * (lc1_i64 ? 8ull : 4ull));
    if (topk_len_c1 != nullptr) opt41_meta::dcci_range(topk_len_c1, static_cast<uint64_t>(T) * 4ull);
    if (pos_c2 != nullptr && cap_c2 > 0u) opt41_meta::dcci_range(pos_c2, static_cast<uint64_t>(cap_c2) * (pc2_i64 ? 8ull : 4ull));
    if (loc_c2 != nullptr && cap_c2 > 0u) opt41_meta::dcci_range(loc_c2, static_cast<uint64_t>(cap_c2) * (lc2_i64 ? 8ull : 4ull));
    if (topk_len_c2 != nullptr) opt41_meta::dcci_range(topk_len_c2, static_cast<uint64_t>(T) * 4ull);
    if (kv_lens_c1 != nullptr) opt41_meta::dcci_range(kv_lens_c1, static_cast<uint64_t>(bs) * 4ull);
    if (cmp_lens_c2 != nullptr) opt41_meta::dcci_range(cmp_lens_c2, static_cast<uint64_t>(bs) * 4ull);
    if (cmp_res_c2 != nullptr) opt41_meta::dcci_range(cmp_res_c2, static_cast<uint64_t>(bs) * 4ull);
    if (vis_blocks_c1 != nullptr) opt41_meta::dcci_range(vis_blocks_c1, static_cast<uint64_t>(T) * 4ull);
#endif
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    uint32_t kept2 = 0u;
    for (uint32_t i = 0u; i < T; ++i) {
        const int64_t p = opt41_meta::read_idx_raw(positions, i, pos_i64);
        const int64_t l = opt41_meta::read_idx_raw(out_cache_loc, i, loc_i64);
        bool live = true;
        if (live_mask != nullptr) {
            live = lm_u8 ? (opt41_meta::read_u8_raw(live_mask, i) != 0u)
                         : (opt41_meta::read_idx_raw(live_mask, i, lm_i64) > 0);
        }
        const bool keep1 = live && (l >= ps);
        if (pos_c1 != nullptr) opt41_meta::write_idx(pos_c1, i, keep1 ? p : 0LL, pc1_i64);
        if (loc_c1 != nullptr) opt41_meta::write_idx(loc_c1, i, keep1 ? l : -1LL, lc1_i64);

        const bool keep2 = live && (l >= ps) && ((p & 1LL) == 1LL);
        if (keep2 && kept2 < cap_c2) {
            if (pos_c2 != nullptr) opt41_meta::write_idx(pos_c2, kept2, opt41_meta::floor_div_pos(p, 2LL, true, 1u) * 2LL, pc2_i64);
            if (loc_c2 != nullptr) opt41_meta::write_idx(loc_c2, kept2, opt41_meta::floor_div_pos(l, 2LL, true, 1u), lc2_i64);
            ++kept2;
        }

        if (topk_len_c1 != nullptr) {
            int64_t tl1 = live ? (p + 1LL) : 0LL;
            if (tl1 < 0LL) tl1 = 0LL;
            if (tl1 > topk_lim) tl1 = topk_lim;
            opt41_meta::write_idx(topk_len_c1, i, tl1, false);
        }
        if (topk_len_c2 != nullptr) {
            int64_t tl2 = live ? opt41_meta::floor_div_pos(p + 1LL, 2LL, true, 1u) : 0LL;
            if (tl2 < 0LL) tl2 = 0LL;
            if (tl2 > topk_lim) tl2 = topk_lim;
            opt41_meta::write_idx(topk_len_c2, i, tl2, false);
        }
        if (vis_blocks_c1 != nullptr) {
            int64_t vb = opt41_meta::floor_div_pos(p + cstep, cstep);
            if (vb < 1LL) vb = 1LL;
            if (vb > cmax) vb = cmax;
            opt41_meta::write_idx(vis_blocks_c1, i, vb, false);
        }
    }
    for (uint32_t k = kept2; k < cap_c2; ++k) {
        if (pos_c2 != nullptr) opt41_meta::write_idx(pos_c2, k, 0LL, pc2_i64);
        if (loc_c2 != nullptr) opt41_meta::write_idx(loc_c2, k, -1LL, lc2_i64);
    }

    if (need_idx_pt) {
        // Chunked 4,096-page UB DMA fast path (handles arbitrary total_pages, e.g. 128K BS=8 = 8,448 pages).
        if (aligned_pg > 0ull) {
            __ubuf__ int32_t* bt_ub  = reinterpret_cast<__ubuf__ int32_t*>(asc_get_phy_buf_addr(0));      // 16 KiB
            __ubuf__ int32_t* pt1_ub = reinterpret_cast<__ubuf__ int32_t*>(asc_get_phy_buf_addr(16384u)); // 32 KiB
            __gm__ int32_t* bt_gm = const_cast<__gm__ int32_t*>(reinterpret_cast<__gm__ const int32_t*>(block_tables));
            for (uint64_t pg0 = 0ull; pg0 + 16ull <= total_pages; ) {
                const uint64_t rem = total_pages - pg0;
                const uint64_t chunk = ((rem > 4096ull) ? 4096ull : rem) & ~15ull;
                if (pg0 > 0ull) {
                    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
                }
                asc_copy_gm2ub_align(bt_ub, bt_gm + pg0, static_cast<uint32_t>(chunk * 4ull));
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
                if (pt1 != nullptr) {
                    for (uint64_t pg = 0ull; pg < chunk; ++pg) {
                        const int32_t b = bt_ub[pg];
                        pt1_ub[pg * 2ull + 0ull] = b * 2;
                        pt1_ub[pg * 2ull + 1ull] = b * 2 + 1;
                    }
                }
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                if (pt1 != nullptr) {
                    asc_copy_ub2gm_align(pt1 + pg0 * 2ull, pt1_ub, static_cast<uint32_t>(chunk * 8ull));
                }
                if (pt2 != nullptr) {
                    asc_copy_ub2gm_align(pt2 + pg0, bt_ub, static_cast<uint32_t>(chunk * 4ull));
                }
                pg0 += chunk;
            }
            if (total_pages > aligned_pg) {
                asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
                if (pt1 != nullptr) opt41_meta::dcci_range(pt1 + aligned_pg * 2ull, (total_pages - aligned_pg) * 8ull);
                if (pt2 != nullptr) opt41_meta::dcci_range(pt2 + aligned_pg, (total_pages - aligned_pg) * 4ull);
                asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
            }
        }
        for (uint64_t pg = aligned_pg; pg < total_pages; ++pg) {
            const int32_t b = static_cast<int32_t>(opt41_meta::read_idx_raw(block_tables, pg, bt_i64));
            if (pt1 != nullptr) {
                pt1[pg * 2ull + 0ull] = b * 2;
                pt1[pg * 2ull + 1ull] = b * 2 + 1;
            }
            if (pt2 != nullptr) {
                pt2[pg] = b;
            }
        }
    }

    if (actual_seq_lengths_kv != nullptr && seqused != nullptr) {
        for (uint32_t b = 0u; b < bs; ++b) {
            const int64_t su = opt41_meta::read_idx_raw(seqused, b, su_i64);
            const int64_t kv = (su == 0LL) ? 0LL : opt41_meta::read_idx_raw(actual_seq_lengths_kv, b, act_i64);
            const int64_t q2 = opt41_meta::floor_div_pos(kv, 2LL, true, 1u);
            const int64_t r2 = kv - q2 * 2LL;
            if (kv_lens_c1 != nullptr) opt41_meta::write_idx(kv_lens_c1, b, kv, false);
            if (cmp_lens_c2 != nullptr) opt41_meta::write_idx(cmp_lens_c2, b, q2, false);
            if (cmp_res_c2 != nullptr) opt41_meta::write_idx(cmp_res_c2, b, r2, false);
        }
    }

    if (pos_c1 != nullptr) opt41_meta::dcci_range(pos_c1, static_cast<uint64_t>(T) * (pc1_i64 ? 8ull : 4ull));
    if (loc_c1 != nullptr) opt41_meta::dcci_range(loc_c1, static_cast<uint64_t>(T) * (lc1_i64 ? 8ull : 4ull));
    if (topk_len_c1 != nullptr) opt41_meta::dcci_range(topk_len_c1, static_cast<uint64_t>(T) * 4ull);
    if (need_idx_pt && pt1 != nullptr && total_pages > aligned_pg) {
        opt41_meta::dcci_range(pt1 + aligned_pg * 2ull, (total_pages - aligned_pg) * 8ull);
    }
    if (pos_c2 != nullptr && cap_c2 > 0u) opt41_meta::dcci_range(pos_c2, static_cast<uint64_t>(cap_c2) * (pc2_i64 ? 8ull : 4ull));
    if (loc_c2 != nullptr && cap_c2 > 0u) opt41_meta::dcci_range(loc_c2, static_cast<uint64_t>(cap_c2) * (lc2_i64 ? 8ull : 4ull));
    if (topk_len_c2 != nullptr) opt41_meta::dcci_range(topk_len_c2, static_cast<uint64_t>(T) * 4ull);
    if (need_idx_pt && pt2 != nullptr && total_pages > aligned_pg) {
        opt41_meta::dcci_range(pt2 + aligned_pg, (total_pages - aligned_pg) * 4ull);
    }
    if (kv_lens_c1 != nullptr) opt41_meta::dcci_range(kv_lens_c1, static_cast<uint64_t>(bs) * 4ull);
    if (cmp_lens_c2 != nullptr) opt41_meta::dcci_range(cmp_lens_c2, static_cast<uint64_t>(bs) * 4ull);
    if (cmp_res_c2 != nullptr) opt41_meta::dcci_range(cmp_res_c2, static_cast<uint64_t>(bs) * 4ull);
    if (vis_blocks_c1 != nullptr) opt41_meta::dcci_range(vis_blocks_c1, static_cast<uint64_t>(T) * 4ull);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    asc_sync_pipe(PIPE_ALL);
}

#ifndef DSV41_BLADERT_NATIVE
// W8b-1 + W8c-3b: 1-AIV Fused assign_extend_cache_locs_uniform (+ optional contiguous draft_loc/pos slices!)
__global__ __vector__ void pa_assign_extend_uniform_kernel(
        __gm__ const void* req_pool_indices,
        __gm__ const void* req_to_token,
        __gm__ const void* start_offset,
        __gm__ void* out_cache_loc,
        __gm__ void* positions_out,
        __gm__ const void* anchor_src,
        __gm__ void* anchor_out,
        __gm__ void* draft_loc_out,
        __gm__ void* draft_pos_out,
        uint32_t bs,
        uint32_t width,
        uint32_t pool_len,
        uint32_t anchor_stride,
        uint32_t dtype_flags) {
    asc_init();
    if (static_cast<unsigned>(block_idx) != 0u) return;

    const bool rpi_i64 = (dtype_flags & (1u << 0)) != 0u;
    const bool rtt_i64 = (dtype_flags & (1u << 1)) != 0u;
    const bool st_i64  = (dtype_flags & (1u << 2)) != 0u;
    const bool out_i64 = (dtype_flags & (1u << 3)) != 0u;
    const bool pos_i64 = (dtype_flags & (1u << 4)) != 0u;
    const bool as_i64  = (dtype_flags & (1u << 5)) != 0u;
    const bool ao_i64  = (dtype_flags & (1u << 6)) != 0u;

    __ubuf__ int64_t* req_ub = reinterpret_cast<__ubuf__ int64_t*>(asc_get_phy_buf_addr(0));        // 64 * 8 = 512 B
    __ubuf__ int64_t* st_ub  = reinterpret_cast<__ubuf__ int64_t*>(asc_get_phy_buf_addr(512u));     // 64 * 8 = 512 B

    opt41_meta::dcci_range(req_pool_indices, static_cast<uint64_t>(bs) * (rpi_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(start_offset, static_cast<uint64_t>(bs) * (st_i64 ? 8ull : 4ull));
    if (anchor_src != nullptr && anchor_out != nullptr) {
        opt41_meta::dcci_range(anchor_src, static_cast<uint64_t>(bs) * (as_i64 ? 8ull : 4ull));
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    const uint64_t rtt_elem_sz = rtt_i64 ? 8ull : 4ull;
    const uint64_t row_bytes = static_cast<uint64_t>(width) * rtt_elem_sz;
    for (uint32_t b = 0u; b < bs; ++b) {
        const int64_t ridx = opt41_meta::read_idx_raw(req_pool_indices, b, rpi_i64);
        const int64_t st   = opt41_meta::read_idx_raw(start_offset, b, st_i64);
        req_ub[b] = ridx;
        st_ub[b]  = st;
        if (ridx >= 0 && st >= 0) {
            const uint64_t off = static_cast<uint64_t>(ridx) * static_cast<uint64_t>(pool_len) + static_cast<uint64_t>(st);
            opt41_meta::dcci_range(
                reinterpret_cast<__gm__ const uint8_t*>(req_to_token) + off * rtt_elem_sz, row_bytes);
        }
    }
    // Pre-invalidate output cachelines so partial/strided writes (e.g. anchor_out) never flush stale D-cache data.
    {
        const uint64_t n_tot = static_cast<uint64_t>(bs) * static_cast<uint64_t>(width);
        opt41_meta::dcci_range(out_cache_loc, n_tot * (out_i64 ? 8ull : 4ull));
        if (positions_out != nullptr) opt41_meta::dcci_range(positions_out, n_tot * (pos_i64 ? 8ull : 4ull));
        if (width > 1u) {
            const uint64_t n_d = static_cast<uint64_t>(bs) * static_cast<uint64_t>(width - 1u);
            if (draft_loc_out != nullptr) opt41_meta::dcci_range(draft_loc_out, n_d * (out_i64 ? 8ull : 4ull));
            if (draft_pos_out != nullptr) opt41_meta::dcci_range(draft_pos_out, n_d * (pos_i64 ? 8ull : 4ull));
        }
        if (anchor_out != nullptr && anchor_src != nullptr) {
            const uint64_t aspan = static_cast<uint64_t>(bs) * static_cast<uint64_t>(anchor_stride > 0u ? anchor_stride : 1u);
            opt41_meta::dcci_range(anchor_out, aspan * (ao_i64 ? 8ull : 4ull));
        }
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    for (uint32_t b = 0u; b < bs; ++b) {
        const int64_t ridx = req_ub[b];
        const int64_t st   = st_ub[b];
        const uint64_t base_out = static_cast<uint64_t>(b) * static_cast<uint64_t>(width);
        const uint64_t base_in  = static_cast<uint64_t>(ridx) * static_cast<uint64_t>(pool_len) + static_cast<uint64_t>(st);
        for (uint32_t k = 0u; k < width; ++k) {
            const int64_t loc = (ridx >= 0 && st >= 0)
                ? opt41_meta::read_idx_raw(req_to_token, base_in + k, rtt_i64)
                : 0LL;
            const int64_t pos_v = st + static_cast<int64_t>(k);
            opt41_meta::write_idx(out_cache_loc, base_out + k, loc, out_i64);
            if (positions_out != nullptr) {
                opt41_meta::write_idx(positions_out, base_out + k, pos_v, pos_i64);
            }
            if (width > 1u && k + 1u < width) {
                const uint64_t d_idx = static_cast<uint64_t>(b) * static_cast<uint64_t>(width - 1u) + k;
                if (draft_loc_out != nullptr) opt41_meta::write_idx(draft_loc_out, d_idx, loc, out_i64);
                if (draft_pos_out != nullptr) opt41_meta::write_idx(draft_pos_out, d_idx, pos_v, pos_i64);
            }
        }
        if (anchor_out != nullptr && anchor_src != nullptr) {
            const int64_t av = opt41_meta::read_idx_raw(anchor_src, b, as_i64);
            opt41_meta::write_idx(anchor_out, static_cast<uint64_t>(b) * static_cast<uint64_t>(anchor_stride), av, ao_i64);
        }
    }

    const uint64_t n_tot = static_cast<uint64_t>(bs) * static_cast<uint64_t>(width);
    opt41_meta::dcci_range(out_cache_loc, n_tot * (out_i64 ? 8ull : 4ull));
    if (positions_out != nullptr) {
        opt41_meta::dcci_range(positions_out, n_tot * (pos_i64 ? 8ull : 4ull));
    }
    if (width > 1u) {
        const uint64_t n_d = static_cast<uint64_t>(bs) * static_cast<uint64_t>(width - 1u);
        if (draft_loc_out != nullptr) opt41_meta::dcci_range(draft_loc_out, n_d * (out_i64 ? 8ull : 4ull));
        if (draft_pos_out != nullptr) opt41_meta::dcci_range(draft_pos_out, n_d * (pos_i64 ? 8ull : 4ull));
    }
    if (anchor_out != nullptr && anchor_src != nullptr) {
        const uint64_t aspan = static_cast<uint64_t>(bs) * static_cast<uint64_t>(anchor_stride > 0u ? anchor_stride : 1u);
        opt41_meta::dcci_range(anchor_out, aspan * (ao_i64 ? 8ull : 4ull));
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    asc_sync_pipe(PIPE_ALL);
}
#endif  // !DSV41_BLADERT_NATIVE

__aicore__ inline __gm__ void* pa_u64_to_gm(uint64_t addr) {
    return (addr != 0ull) ? reinterpret_cast<__gm__ void*>(addr) : nullptr;
}

__aicore__ inline void pa_dspark_static_epilogue_body(
        PaDsparkEpilogueDesc desc,
        uint32_t bs,
        uint32_t hist_stride,
        uint32_t hist_width,
        uint32_t map_len,
        uint32_t dtype_flags) {
    if (bs == 0u || bs > 64u) {
        asc_sync_pipe(PIPE_ALL);
        return;
    }

    const bool seq_i64    = (dtype_flags & (1u << 0)) != 0u;
    const bool rpi_i64    = (dtype_flags & (1u << 1)) != 0u;
    const bool loc_i64    = (dtype_flags & (1u << 2)) != 0u;
    const bool vlen_i64   = (dtype_flags & (1u << 3)) != 0u;
    const bool gate_i64   = (dtype_flags & (1u << 4)) != 0u;
    const bool new_sl_i64 = (dtype_flags & (1u << 5)) != 0u;
    const bool fr_sl_i64  = (dtype_flags & (1u << 6)) != 0u;
    const bool ncd_i64    = (dtype_flags & (1u << 7)) != 0u;
    const bool hist_i64   = (dtype_flags & (1u << 8)) == 0u;
    const bool map_i64    = (dtype_flags & (1u << 9)) != 0u;
    const bool cand_i64   = (dtype_flags & (1u << 10)) == 0u;
    const bool tpred_i64  = (dtype_flags & (1u << 11)) == 0u;

    __gm__ void* candidates                 = pa_u64_to_gm(desc.candidates);
    __gm__ void* target_predict             = pa_u64_to_gm(desc.target_predict);
    __gm__ void* seq_lens                   = pa_u64_to_gm(desc.seq_lens);
    __gm__ void* req_pool_indices           = pa_u64_to_gm(desc.req_pool_indices);
    __gm__ void* out_cache_loc              = pa_u64_to_gm(desc.out_cache_loc);
    __gm__ void* full_to_swa                = pa_u64_to_gm(desc.full_to_swa);
    __gm__ void* verify_lens                = pa_u64_to_gm(desc.verify_lens);
    __gm__ void* inject_gate                = pa_u64_to_gm(desc.inject_gate);
    __gm__ void* num_correct_drafts_out     = pa_u64_to_gm(desc.num_correct_drafts_out);
    __gm__ void* bonus_out                  = pa_u64_to_gm(desc.bonus_out);
    __gm__ void* cap_trim_lens_out          = pa_u64_to_gm(desc.cap_trim_lens_out);
    __gm__ void* accept_lens_out            = pa_u64_to_gm(desc.accept_lens_out);
    __gm__ void* new_seq_lens_out           = pa_u64_to_gm(desc.new_seq_lens_out);
    __gm__ void* out_tokens_out             = pa_u64_to_gm(desc.out_tokens_out);
    __gm__ void* block_accept_lens_out      = pa_u64_to_gm(desc.block_accept_lens_out);
    __gm__ void* engram_history             = pa_u64_to_gm(desc.engram_history);
    __gm__ void* future_relay_new_seq_lens  = pa_u64_to_gm(desc.future_relay_new_seq_lens);
    __gm__ void* future_relay_output_tokens = pa_u64_to_gm(desc.future_relay_output_tokens);
    __gm__ void* committed_swa_loc_out      = pa_u64_to_gm(desc.committed_swa_loc_out);
    __gm__ void* gated_commit_lens_out      = pa_u64_to_gm(desc.gated_commit_lens_out);

    const bool do_swa = (committed_swa_loc_out != nullptr && out_cache_loc != nullptr && full_to_swa != nullptr);
    const bool do_fr  = (future_relay_new_seq_lens != nullptr || future_relay_output_tokens != nullptr);
    const uint64_t bs64 = static_cast<uint64_t>(bs);

    // Phase 1A: Batch-invalidate all contiguous inputs & outputs (prevents partial-cacheline stale merge on write).
    opt41_meta::dcci_range(candidates, bs64 * 6ull * (cand_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(target_predict, bs64 * 6ull * (tpred_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(seq_lens, bs64 * (seq_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(req_pool_indices, bs64 * (rpi_i64 ? 8ull : 4ull));
    if (do_swa) {
        opt41_meta::dcci_range(out_cache_loc, bs64 * 6ull * (loc_i64 ? 8ull : 4ull));
        opt41_meta::dcci_range(committed_swa_loc_out, bs64 * 6ull * 4ull);
    }
    if (verify_lens != nullptr) {
        opt41_meta::dcci_range(verify_lens, bs64 * (vlen_i64 ? 8ull : 4ull));
    }
    if (inject_gate != nullptr) {
        opt41_meta::dcci_range(inject_gate, gate_i64 ? 8ull : 4ull);
    }
    opt41_meta::dcci_range(num_correct_drafts_out, bs64 * (ncd_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(bonus_out, bs64 * 8ull);
    opt41_meta::dcci_range(cap_trim_lens_out, bs64 * 4ull);
    opt41_meta::dcci_range(accept_lens_out, bs64 * 4ull);
    opt41_meta::dcci_range(new_seq_lens_out, bs64 * (new_sl_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(out_tokens_out, bs64 * 6ull * 8ull);
    if (block_accept_lens_out != nullptr) {
        opt41_meta::dcci_range(block_accept_lens_out, bs64 * 4ull);
    }
    if (gated_commit_lens_out != nullptr) {
        opt41_meta::dcci_range(gated_commit_lens_out, bs64 * 4ull);
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    // UB scratch (5,248 B total, zero dav-3510 scalar stack arrays).
    __ubuf__ uint8_t* ub             = reinterpret_cast<__ubuf__ uint8_t*>(asc_get_phy_buf_addr(0));
    __ubuf__ int64_t* slot_ub        = reinterpret_cast<__ubuf__ int64_t*>(ub + 0u);
    __ubuf__ int64_t* new_sl_ub      = reinterpret_cast<__ubuf__ int64_t*>(ub + 512u);
    __ubuf__ int64_t* bonus_ub       = reinterpret_cast<__ubuf__ int64_t*>(ub + 1024u);
    __ubuf__ int32_t* commit_ub      = reinterpret_cast<__ubuf__ int32_t*>(ub + 1536u);
    __ubuf__ int32_t* gated_ub       = reinterpret_cast<__ubuf__ int32_t*>(ub + 1792u);
    __ubuf__ uint8_t* live_engram_ub = reinterpret_cast<__ubuf__ uint8_t*>(ub + 2048u);
    __ubuf__ int64_t* old_h_ub       = reinterpret_cast<__ubuf__ int64_t*>(ub + 2112u);
    __ubuf__ int64_t* fl_ub          = reinterpret_cast<__ubuf__ int64_t*>(ub + 2176u);

    const int64_t gate_v = (inject_gate != nullptr) ? opt41_meta::read_idx_raw(inject_gate, 0ull, gate_i64) : 1LL;
    const bool do_engram = (engram_history != nullptr && hist_width > 0u && hist_width <= 8u &&
                            hist_stride >= hist_width && gate_v != 0LL);
    const uint64_t hist_elem_sz = hist_i64 ? 8ull : 4ull;
    const uint64_t map_elem_sz  = map_i64 ? 8ull : 4ull;
    const uint64_t fr_sl_sz     = fr_sl_i64 ? 8ull : 4ull;

    // Phase 1B: Greedy verify + contiguous outputs + batch indirect DCCIs.
    bool any_indirect_dcci = false;
    for (uint32_t r = 0u; r < bs; ++r) {
        const uint64_t r64 = static_cast<uint64_t>(r);
        const uint64_t row_off = r64 * 6ull;

        int32_t c = 0;
        while (c < 5 &&
               opt41_meta::read_idx_raw(candidates, row_off + static_cast<uint64_t>(c + 1), cand_i64) ==
               opt41_meta::read_idx_raw(target_predict, row_off + static_cast<uint64_t>(c), tpred_i64)) {
            ++c;
        }
        const int64_t bonus  = opt41_meta::read_idx_raw(target_predict, row_off + static_cast<uint64_t>(c), tpred_i64);
        const int32_t commit = c + 1;
        const int64_t prefix = opt41_meta::read_idx_raw(seq_lens, r64, seq_i64);
        const int64_t new_sl = prefix + static_cast<int64_t>(commit);

        opt41_meta::write_idx(num_correct_drafts_out, r64, static_cast<int64_t>(c), ncd_i64);
        reinterpret_cast<__gm__ int64_t*>(bonus_out)[r64] = bonus;
        reinterpret_cast<__gm__ int32_t*>(cap_trim_lens_out)[r64] = 0;
        reinterpret_cast<__gm__ int32_t*>(accept_lens_out)[r64] = commit;
        opt41_meta::write_idx(new_seq_lens_out, r64, new_sl, new_sl_i64);
        if (block_accept_lens_out != nullptr) {
            reinterpret_cast<__gm__ int32_t*>(block_accept_lens_out)[r64] = commit;
        }

        __gm__ int64_t* out_tok_row = reinterpret_cast<__gm__ int64_t*>(out_tokens_out) + row_off;
        for (int32_t k = 0; k < 6; ++k) {
            int64_t tok = 0LL;
            if (k < c) {
                tok = opt41_meta::read_idx_raw(candidates, row_off + static_cast<uint64_t>(k + 1), cand_i64);
            } else if (k == c) {
                tok = bonus;
            }
            out_tok_row[k] = tok;
        }

        const int64_t vlen = (verify_lens != nullptr) ? opt41_meta::read_idx_raw(verify_lens, r64, vlen_i64) : 6LL;
        const int32_t vlen_i32 = static_cast<int32_t>(vlen);
        const int32_t min_cv = (commit < vlen_i32) ? commit : vlen_i32;
        const int32_t gated = min_cv * static_cast<int32_t>(gate_v);
        if (gated_commit_lens_out != nullptr) {
            reinterpret_cast<__gm__ int32_t*>(gated_commit_lens_out)[r64] = gated;
        }

        const int64_t slot = opt41_meta::read_idx_raw(req_pool_indices, r64, rpi_i64);
        const uint8_t do_eng_r = (do_engram && vlen != 0LL && slot >= 0LL) ? 1u : 0u;
        slot_ub[r] = slot;
        new_sl_ub[r] = new_sl;
        bonus_ub[r] = bonus;
        commit_ub[r] = commit;
        gated_ub[r] = gated;
        live_engram_ub[r] = do_eng_r;

        if (do_eng_r != 0u) {
            const uint64_t h_off = static_cast<uint64_t>(slot) * static_cast<uint64_t>(hist_stride) * hist_elem_sz;
            opt41_meta::dcci_range(
                reinterpret_cast<__gm__ uint8_t*>(engram_history) + h_off,
                static_cast<uint64_t>(hist_width) * hist_elem_sz);
            any_indirect_dcci = true;
        }
        if (do_fr && slot >= 0LL) {
            if (future_relay_new_seq_lens != nullptr) {
                opt41_meta::dcci_range(
                    reinterpret_cast<__gm__ uint8_t*>(future_relay_new_seq_lens) + static_cast<uint64_t>(slot) * fr_sl_sz,
                    fr_sl_sz);
                any_indirect_dcci = true;
            }
            if (future_relay_output_tokens != nullptr) {
                opt41_meta::dcci_range(
                    reinterpret_cast<__gm__ uint8_t*>(future_relay_output_tokens) + static_cast<uint64_t>(slot) * 8ull,
                    8ull);
                any_indirect_dcci = true;
            }
        }
        if (do_swa) {
            for (int32_t k = 0; k < 6; ++k) {
                if (k < gated) {
                    const int64_t fl = opt41_meta::read_idx_raw(out_cache_loc, row_off + static_cast<uint64_t>(k), loc_i64);
                    fl_ub[row_off + static_cast<uint64_t>(k)] = fl;
                    if (fl >= 0LL && static_cast<uint64_t>(fl) < static_cast<uint64_t>(map_len)) {
                        opt41_meta::dcci_range(
                            reinterpret_cast<__gm__ uint8_t*>(full_to_swa) + static_cast<uint64_t>(fl) * map_elem_sz,
                            map_elem_sz);
                        any_indirect_dcci = true;
                    }
                } else {
                    fl_ub[row_off + static_cast<uint64_t>(k)] = -1LL;
                }
            }
        }
    }
    if (any_indirect_dcci) {
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    }

    // Phase 2: Indirect updates (engram history commit, future relay scatter, committed SWA loc).
    for (uint32_t r = 0u; r < bs; ++r) {
        const uint64_t row_off = static_cast<uint64_t>(r) * 6ull;
        const int64_t slot = slot_ub[r];

        if (live_engram_ub[r] != 0u) {
            const int32_t commit = commit_ub[r];
            const uint64_t h_base = static_cast<uint64_t>(slot) * static_cast<uint64_t>(hist_stride);
            for (uint32_t col = 0u; col < hist_width; ++col) {
                old_h_ub[col] = opt41_meta::read_idx_raw(engram_history, h_base + static_cast<uint64_t>(col), hist_i64);
            }
            for (uint32_t col = 0u; col < hist_width; ++col) {
                const int32_t src_col = commit + static_cast<int32_t>(col);
                int64_t val = 0LL;
                if (src_col < static_cast<int32_t>(hist_width)) {
                    val = old_h_ub[src_col];
                } else {
                    const int32_t t_idx = src_col - static_cast<int32_t>(hist_width);
                    if (t_idx >= 0 && t_idx < 6) {
                        val = opt41_meta::read_idx_raw(candidates, row_off + static_cast<uint64_t>(t_idx), cand_i64);
                    }
                }
                opt41_meta::write_idx(engram_history, h_base + static_cast<uint64_t>(col), val, hist_i64);
            }
        }

        if (slot >= 0LL) {
            if (future_relay_new_seq_lens != nullptr) {
                opt41_meta::write_idx(future_relay_new_seq_lens, static_cast<uint64_t>(slot), new_sl_ub[r], fr_sl_i64);
            }
            if (future_relay_output_tokens != nullptr) {
                reinterpret_cast<__gm__ int64_t*>(future_relay_output_tokens)[static_cast<uint64_t>(slot)] = bonus_ub[r];
            }
        }

        if (do_swa) {
            const int32_t gated = gated_ub[r];
            __gm__ int32_t* swa_row = reinterpret_cast<__gm__ int32_t*>(committed_swa_loc_out) + row_off;
            for (int32_t k = 0; k < 6; ++k) {
                int32_t swa = -1;
                if (k < gated) {
                    const int64_t fl = fl_ub[row_off + static_cast<uint64_t>(k)];
                    if (fl >= 0LL && static_cast<uint64_t>(fl) < static_cast<uint64_t>(map_len)) {
                        swa = static_cast<int32_t>(opt41_meta::read_idx_raw(full_to_swa, static_cast<uint64_t>(fl), map_i64));
                    }
                }
                swa_row[k] = swa;
            }
        }
    }

    // Phase 3: Flush all written contiguous & indirect GM outputs with a single DDR barrier.
    opt41_meta::dcci_range(num_correct_drafts_out, bs64 * (ncd_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(bonus_out, bs64 * 8ull);
    opt41_meta::dcci_range(cap_trim_lens_out, bs64 * 4ull);
    opt41_meta::dcci_range(accept_lens_out, bs64 * 4ull);
    opt41_meta::dcci_range(new_seq_lens_out, bs64 * (new_sl_i64 ? 8ull : 4ull));
    opt41_meta::dcci_range(out_tokens_out, bs64 * 6ull * 8ull);
    if (block_accept_lens_out != nullptr) {
        opt41_meta::dcci_range(block_accept_lens_out, bs64 * 4ull);
    }
    if (gated_commit_lens_out != nullptr) {
        opt41_meta::dcci_range(gated_commit_lens_out, bs64 * 4ull);
    }
    if (do_swa) {
        opt41_meta::dcci_range(committed_swa_loc_out, bs64 * 6ull * 4ull);
    }
    for (uint32_t r = 0u; r < bs; ++r) {
        const int64_t slot = slot_ub[r];
        if (live_engram_ub[r] != 0u) {
            const uint64_t h_off = static_cast<uint64_t>(slot) * static_cast<uint64_t>(hist_stride) * hist_elem_sz;
            opt41_meta::dcci_range(
                reinterpret_cast<__gm__ uint8_t*>(engram_history) + h_off,
                static_cast<uint64_t>(hist_width) * hist_elem_sz);
        }
        if (do_fr && slot >= 0LL) {
            if (future_relay_new_seq_lens != nullptr) {
                opt41_meta::dcci_range(
                    reinterpret_cast<__gm__ uint8_t*>(future_relay_new_seq_lens) + static_cast<uint64_t>(slot) * fr_sl_sz,
                    fr_sl_sz);
            }
            if (future_relay_output_tokens != nullptr) {
                opt41_meta::dcci_range(
                    reinterpret_cast<__gm__ uint8_t*>(future_relay_output_tokens) + static_cast<uint64_t>(slot) * 8ull,
                    8ull);
            }
        }
    }
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    asc_sync_pipe(PIPE_ALL);
}
