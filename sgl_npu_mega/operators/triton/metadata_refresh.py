"""Generic NPU Triton pure-tensor metadata refresh and draft staging operators (100% BIT_EXACT).

All public entry points take only tensors and scalars with no model-layer dependencies,
falling back to PyTorch automatically when the device is unsupported or initial compilation fails.
"""

import errno
import logging
import subprocess

import torch

from .._device import is_fatal_device_error

tl = None
logger = logging.getLogger(__name__)
_TRITON_READY: bool | None = None
_TRITON_KERNELS: dict[str, object] = {}
_COMPILED_KEYS: set[tuple[str, str, tuple]] = set()
_DISABLED_KEYS: set[tuple[str, str, tuple]] = set()
_INT_DTYPES = (torch.int32, torch.int64)
_TRITON_COMPILE_ERROR_NAMES = frozenset({
    "CompilationError",
    "CompileTimeAssertionFailure",
    "UnsupportedLanguageConstruct",
    "MLIRCompilationError",
    "PTXASError",
    "OutOfResources",
})


def _is_stream_capturing() -> bool:
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    return bool(probe is not None and probe())


def _is_triton_compile_error(exc: BaseException) -> bool:
    """Identify deterministic Triton frontend/NPU backend compilation failures; propagate OOM, fatal device errors, and generic RuntimeErrors."""
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if isinstance(exc, MemoryError) or (oom_type is not None and isinstance(exc, oom_type)) or is_fatal_device_error(exc):
        return False
    if isinstance(exc, (subprocess.CalledProcessError, FileNotFoundError, PermissionError)):
        return True
    if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EROFS, errno.ENOENT, errno.EEXIST):
        return True
    exc_type = type(exc)
    exc_mod = getattr(exc_type, "__module__", "") or ""
    if exc_mod.startswith("triton.backends."):
        return True
    return exc_type.__name__ in _TRITON_COMPILE_ERROR_NAMES and (
        exc_mod in ("triton.compiler.errors", "triton.runtime.errors", "triton.errors", "triton")
        or exc_mod.startswith(("triton.compiler.", "triton.runtime."))
    )


def _load_triton_kernels():
    global _TRITON_READY, tl
    if _TRITON_READY is not None:
        return _TRITON_KERNELS if _TRITON_READY else None
    try:
        import triton
        import triton.language as _tl
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if is_fatal_device_error(exc):
            raise
        logger.debug("[sgl_npu_mega] Triton unavailable for metadata refresh: %s", exc)
        _TRITON_READY = False
        return None
    tl = _tl

    @triton.jit
    def _floor_div(a, d):
        return tl.where(a >= 0, a, a - d + 1) // d

    @triton.jit
    def _kda_refresh_body(
        working_ptr, scratch_ptr, query_ptr,
        out_valid_ptr, out_invalid_ptr, out_conv_ptr, out_lengths_ptr,
        out_bounds_ptr, out_source_ptr, out_dest_ptr, out_indices_ptr,
        batch_size: tl.constexpr, width: tl.constexpr, working_slots, scratch_slots, live_bs, has_query: tl.constexpr,
    ):
        q0_ok = tl.where(tl.load(query_ptr).to(tl.int64) == 0, 1, 0) if has_query else tl.full([], 1, tl.int32)
        active_end = tl.full([], 0, tl.int32)
        used_mask = tl.full([], 0, tl.int32)
        valid_mask = tl.full([], 0, tl.int32)
        cand_lim = tl.minimum(batch_size, scratch_slots)

        for r in tl.static_range(batch_size):
            w_raw = tl.load(working_ptr + r).to(tl.int64)
            w = tl.where(r < live_bs, w_raw, -1)
            s = tl.load(scratch_ptr + r).to(tl.int64)
            ok = (w >= 0) & (w < working_slots) & (s >= 0) & (s < scratch_slots)
            if has_query:
                qa, qb = tl.load(query_ptr + r).to(tl.int64), tl.load(query_ptr + r + 1).to(tl.int64)
                ok = ok & (q0_ok != 0) & ((qb - qa) == width)
            dup = tl.full([], 0, tl.int32)
            if r > 0:
                for p in tl.static_range(r):
                    p_ok = ((valid_mask >> p) & 1) != 0
                    pw = tl.where(p < live_bs, tl.load(working_ptr + p).to(tl.int64), -1)
                    ps = tl.load(scratch_ptr + p).to(tl.int64)
                    dup = dup | tl.where(p_ok & ok & ((pw == w) | (ps == s)), 1, 0)
            ok = ok & (dup == 0)
            valid_mask = valid_mask | tl.where(ok, 1 << r, 0)
            tl.store(out_valid_ptr + r, ok)
            tl.store(out_invalid_ptr + r, ~ok)
            tl.store(out_conv_ptr + r, tl.where(ok, w, -1).to(tl.int64))
            tl.store(out_source_ptr + r, tl.where(ok, tl.minimum(tl.maximum(w, 0), working_slots - 1), 0).to(tl.int64))
            active_end = tl.where(ok, r + 1, active_end)
            s_ok = ok & (s >= 0) & (s < cand_lim)
            used_mask = used_mask | tl.where(s_ok, 1 << tl.where(s_ok, s.to(tl.int32), 0), 0)

        safe_slot, found = (scratch_slots - 1).to(tl.int64), tl.full([], 0, tl.int32)
        for c in tl.static_range(batch_size):
            is_free = (c < cand_lim) & (((used_mask >> c) & 1) == 0) & (found == 0)
            safe_slot = tl.where(is_free, c, safe_slot).to(tl.int64)
            found = tl.where(is_free, 1, found)

        tl.store(out_bounds_ptr, tl.full([], 0, tl.int32))
        for r in tl.static_range(batch_size):
            tl.store(out_lengths_ptr + r, tl.where(r < active_end, width, 0).to(tl.int32))
            tl.store(out_bounds_ptr + r + 1, (tl.minimum(r + 1, active_end) * width).to(tl.int32))
            ok = ((valid_mask >> r) & 1) != 0
            s_c = tl.minimum(tl.maximum(tl.load(scratch_ptr + r).to(tl.int64), 0), scratch_slots - 1)
            d_start = tl.where(ok, s_c, safe_slot) * width
            tl.store(out_dest_ptr + r, d_start.to(tl.int64))
            d_i32 = d_start.to(tl.int32)
            for k in tl.static_range(width):
                tl.store(out_indices_ptr + r * width + k, d_i32 + k)

    @triton.jit
    def _kpool_write_common(
        req_ptr, start_ptr, output_slots_ptr,
        token_pages_ptr, out_rpt_ptr, plan_wl_ptr,
        vec_tail_ptr, vec_pool_ptr, vec_active_ptr, vec_cache_ptr, vec_comp_ptr,
        batch_size: tl.constexpr, width: tl.constexpr, pool_size: tl.constexpr, cand_pools: tl.constexpr,
        index_page_size: tl.constexpr, request_slots, cache_slots, live_bs,
        max_seq_pages, rpt_cols, num_req_rows, page_size, tp_s0, tp_s1, rpt_s0, wl_s0,
    ):
        tail_size: tl.constexpr = width + pool_size
        req_mask = tl.full([], 0, tl.int32)
        cmask_lo, cmask_hi = tl.full([], 0, tl.int32), tl.full([], 0, tl.int32)

        for b in tl.static_range(batch_size):
            b64 = tl.full([], b, tl.int64)
            slot0 = tl.where(b < live_bs, tl.load(output_slots_ptr + b * width).to(tl.int64), 0)
            req_raw = tl.load(req_ptr + b).to(tl.int64)
            act = (slot0 > 0) & (req_raw >= 0) & (req_raw < request_slots)
            req_c = tl.minimum(tl.maximum(req_raw, 0), request_slots - 1)
            st = tl.load(start_ptr + b).to(tl.int32).to(tl.int64)
            base_pool = _floor_div(st, pool_size)
            closed = tl.minimum(tl.maximum(_floor_div(st + width, pool_size) - base_pool, 0), cand_pools)

            for w in tl.static_range(width):
                tl.store(vec_active_ptr + b * width + w, act)

            req_ok = act & (req_c >= 0) & (req_c <= batch_size)
            req_mask = req_mask | tl.where(req_ok, 1 << tl.where(req_ok, req_c.to(tl.int32), 0), 0)
            for p in tl.static_range(cand_pools):
                wl = _compute_write_loc_elem(
                    token_pages_ptr, out_rpt_ptr, req_raw, b64, base_pool, p,
                    max_seq_pages, rpt_cols, num_req_rows, page_size, tp_s0, tp_s1, rpt_s0,
                    pool_size, index_page_size,
                )
                tl.store(plan_wl_ptr + b64 * wl_s0 + p, wl)
                done = act & (p < closed) & (wl >= 0) & (wl < cache_slots)
                wl_c = tl.minimum(tl.maximum(wl, 0), cache_slots - 1)
                tl.store(vec_comp_ptr + b * cand_pools + p, done)
                lo_ok = done & (wl_c >= 0) & (wl_c < 31)
                hi_ok = done & (wl_c >= 31) & (wl_c <= batch_size * cand_pools)
                cmask_lo = cmask_lo | tl.where(lo_ok, 1 << tl.where(lo_ok, wl_c.to(tl.int32), 0), 0)
                cmask_hi = cmask_hi | tl.where(hi_ok, 1 << tl.where(hi_ok, (wl_c - 31).to(tl.int32), 0), 0)

        safe_req, req_found = tl.full([], 0, tl.int64), tl.full([], 0, tl.int32)
        for c in tl.static_range(batch_size + 1):
            is_free = (((req_mask >> c) & 1) == 0) & (req_found == 0)
            safe_req = tl.where(is_free, c, safe_req).to(tl.int64)
            req_found = tl.where(is_free, 1, req_found)

        safe_cache, cache_found = tl.full([], 0, tl.int64), tl.full([], 0, tl.int32)
        for c in tl.static_range(batch_size * cand_pools + 1):
            used_c = ((cmask_lo >> c) & 1) if c < 31 else ((cmask_hi >> (c - 31)) & 1)
            is_free = (used_c == 0) & (cache_found == 0)
            safe_cache = tl.where(is_free, c, safe_cache).to(tl.int64)
            cache_found = tl.where(is_free, 1, cache_found)

        for b in tl.static_range(batch_size):
            b64 = tl.full([], b, tl.int64)
            slot0 = tl.where(b < live_bs, tl.load(output_slots_ptr + b * width).to(tl.int64), 0)
            req_raw = tl.load(req_ptr + b).to(tl.int64)
            act = (slot0 > 0) & (req_raw >= 0) & (req_raw < request_slots)
            req_c = tl.minimum(tl.maximum(req_raw, 0), request_slots - 1)
            st = tl.load(start_ptr + b).to(tl.int32).to(tl.int64)
            base_pool = _floor_div(st, pool_size)
            ts = base_pool * pool_size
            sbase = tl.where(act, req_c, safe_req) * tail_size
            for w in tl.static_range(width):
                tidx = (st + w) % tail_size
                tl.store(vec_tail_ptr + b * width + w, sbase + tl.where(tidx < 0, tidx + tail_size, tidx))
            for r in tl.static_range(pool_size):
                for p in tl.static_range(cand_pools):
                    pidx = (ts + p * pool_size + r) % tail_size
                    tl.store(vec_pool_ptr + (r * batch_size + b) * cand_pools + p, sbase + tl.where(pidx < 0, pidx + tail_size, pidx))
            for p in tl.static_range(cand_pools):
                # 直接回读第一遍已写出的 plan_wl 与 vec_comp，避免重复计算 _compute_write_loc_elem
                wl = tl.load(plan_wl_ptr + b64 * wl_s0 + p).to(tl.int64)
                done = tl.load(vec_comp_ptr + b * cand_pools + p)
                wl_c = tl.minimum(tl.maximum(wl, 0), cache_slots - 1)
                tl.store(vec_cache_ptr + b * cand_pools + p, tl.where(done, wl_c, safe_cache))

    @triton.jit
    def _write_verify_row_indices(
        pos_ptr, out_keep_ptr, out_repl_ptr, row, end_total,
        cols: tl.constexpr, topk: tl.constexpr, pool_size: tl.constexpr, is_short: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pos = tl.load(pos_ptr + row).to(tl.int64)
        valid = row < end_total
        row_off = row * cols
        if is_short:
            ok = valid & (pos >= 0)
            for base in tl.static_range(0, cols, BLOCK_C):
                col = base + tl.arange(0, BLOCK_C)
                tl.store(out_repl_ptr + row_off + col, tl.where(ok & (col <= pos), col, -1), mask=col < cols)
        else:
            visible = tl.where(valid, pos, 0) + 1
            tail_start = _floor_div(visible, pool_size) * pool_size
            history = tl.minimum(tail_start, topk)
            diff_i32, tail_len = (tail_start - history).to(tl.int32), visible - tail_start
            for base in tl.static_range(0, cols, BLOCK_C):
                c = base + tl.arange(0, BLOCK_C)
                m = c < cols
                tl.store(out_keep_ptr + row_off + c, valid & (c < history), mask=m)
                tail_c = c.to(tl.int64) - history
                tl.store(out_repl_ptr + row_off + c, tl.where(valid & (tail_c >= 0) & (tail_c < tail_len), diff_i32 + c.to(tl.int32), -1), mask=m)

    @triton.jit
    def _stage_step(slot_ptr, kv_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps: tl.constexpr, step_idx: tl.constexpr, slot_is_i32: tl.constexpr):
        v64 = tl.load(out_cache_loc_ptr + r * steps + step_idx).to(tl.int64)
        if slot_is_i32:
            slot_ok = row_ok & (v64 > 0) & (v64 <= 2147483647)
            tl.store(slot_ptr + r, tl.where(slot_ok, v64, 0).to(tl.int32))
        else:
            slot_ok = row_ok & (v64 > 0)
            tl.store(slot_ptr + r, tl.where(slot_ok, v64, 0))
        tl.store(kv_ptr + r, tl.where(row_ok, base_kv + (step_idx + 1), 1).to(tl.int32))

    @triton.jit
    def _draft_fast_stage_kernel(
        token_pages_ptr, req_idx_ptr, seq_lens_ptr, out_cache_loc_ptr, dst_pages_ptr,
        s0_ptr, s1_ptr, s2_ptr, s3_ptr, s4_ptr, s5_ptr,
        kv0_ptr, kv1_ptr, kv2_ptr, kv3_ptr, kv4_ptr, kv5_ptr,
        rows: tl.constexpr, steps: tl.constexpr, inner_steps: tl.constexpr,
        live_rows, num_req_rows, page_size, page_cols, tp_s0, tp_s1, dst_s0, slot_is_i32: tl.constexpr, BLOCK_P: tl.constexpr,
    ):
        r, tile = tl.program_id(0), tl.program_id(1)
        if r >= rows:
            return
        req_row = tl.load(req_idx_ptr + r).to(tl.int64)
        row_ok = (r < live_rows) & (req_row >= 0) & (req_row < num_req_rows)

        if tile == 0:
            base_kv = tl.load(seq_lens_ptr + r).to(tl.int32)
            if inner_steps >= 1:
                _stage_step(s0_ptr, kv0_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 0, slot_is_i32)
            if inner_steps >= 2:
                _stage_step(s1_ptr, kv1_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 1, slot_is_i32)
            if inner_steps >= 3:
                _stage_step(s2_ptr, kv2_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 2, slot_is_i32)
            if inner_steps >= 4:
                _stage_step(s3_ptr, kv3_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 3, slot_is_i32)
            if inner_steps >= 5:
                _stage_step(s4_ptr, kv4_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 4, slot_is_i32)
            if inner_steps >= 6:
                _stage_step(s5_ptr, kv5_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 5, slot_is_i32)

        safe_row = tl.where(row_ok, req_row, 0)
        offs = tile * BLOCK_P + tl.arange(0, BLOCK_P)
        col_m = offs < page_cols
        pv = tl.load(token_pages_ptr + safe_row * tp_s0 + offs * tp_s1, mask=row_ok & col_m, other=0).to(tl.int64)
        page_idx = _floor_div(pv, page_size)
        tl.store(dst_pages_ptr + r * dst_s0 + offs, tl.where(row_ok, page_idx.to(tl.int32), 0), mask=col_m)

    @triton.jit
    def _compute_write_loc_elem(
        token_pages_ptr, out_rpt_ptr, req_row, b, base_pool, p_idx,
        max_seq_pages, rpt_cols, num_req_rows, page_size, tp_s0, tp_s1, rpt_s0,
        pool_size: tl.constexpr, index_page_size: tl.constexpr,
    ):
        pool_id = base_pool + p_idx
        pg = _floor_div(pool_id, index_page_size)
        tp_row = tl.minimum(tl.maximum(pg * pool_size, 0), rpt_cols - 1)
        row_ok = (req_row >= 0) & (req_row < num_req_rows)
        use_tp = tp_row < max_seq_pages
        safe_row = tl.where(row_ok, req_row, 0)
        safe_col = tl.where(use_tp, tp_row, 0)
        pv = tl.load(token_pages_ptr + safe_row * tp_s0 + safe_col * tp_s1, mask=use_tp & row_ok, other=0).to(tl.int64)
        tp_val = _floor_div(pv, page_size).to(tl.int32).to(tl.int64)
        old_val = tl.load(out_rpt_ptr + b * rpt_s0 + tp_row, mask=~use_tp, other=0).to(tl.int64)
        rpt_v = tl.where(use_tp, tp_val, old_val)
        return _floor_div(rpt_v, pool_size) * index_page_size + (pool_id - pg * index_page_size)

    @triton.jit
    def _dsa_page_table_tile_body(
        token_pages_ptr, in_req_ptr, out_bt_ptr, out_rpt_ptr, out_ppt_ptr, out_pages_ptr,
        rem, num_page_tiles, max_seq_pages, num_req_rows, page_size,
        tp_s0, tp_s1, bt_cols, bt_s0, rpt_cols, rpt_s0, ppt_cols, ppt_s0, out_pages_s0,
        batch_size: tl.constexpr, pool_size: tl.constexpr, write_out_pages: tl.constexpr,
        BLOCK_P: tl.constexpr, BLOCK_POOL: tl.constexpr,
    ):
        b = rem // num_page_tiles
        tile = rem - b * num_page_tiles
        if b < batch_size:
            b64 = b.to(tl.int64)
            req_row = tl.load(in_req_ptr + b).to(tl.int64)
            row_ok = (req_row >= 0) & (req_row < num_req_rows)
            safe_row = tl.where(row_ok, req_row, 0)
            offs = (tile * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
            active_m = offs < max_seq_pages
            pv = tl.load(token_pages_ptr + safe_row * tp_s0 + tl.where(active_m, offs, 0) * tp_s1, mask=active_m & row_ok, other=0).to(tl.int64)
            page_val = _floor_div(pv, page_size).to(tl.int32)
            tl.store(out_bt_ptr + b64 * bt_s0 + offs, tl.where(active_m, page_val, 0), mask=offs < bt_cols)
            tl.store(out_rpt_ptr + b64 * rpt_s0 + offs, page_val, mask=active_m & (offs < rpt_cols))
            p_offs = (tile * BLOCK_POOL + tl.arange(0, BLOCK_POOL)).to(tl.int64)
            p_m = p_offs < ppt_cols
            rcol = p_offs * pool_size
            in_new = p_m & (rcol < max_seq_pages)
            in_old = p_m & (rcol >= max_seq_pages) & (rcol < rpt_cols)
            pv_p = tl.load(token_pages_ptr + safe_row * tp_s0 + tl.where(in_new, rcol, 0) * tp_s1, mask=in_new & row_ok, other=0).to(tl.int64)
            new_rpt = _floor_div(pv_p, page_size).to(tl.int32)
            old_rpt = tl.load(out_rpt_ptr + b64 * rpt_s0 + tl.where(in_old, rcol, 0), mask=in_old, other=0)
            ppt_val = _floor_div(tl.where(in_new, new_rpt, old_rpt).to(tl.int64), pool_size).to(tl.int32)
            tl.store(out_ppt_ptr + b64 * ppt_s0 + p_offs, ppt_val, mask=p_m)
            if write_out_pages:
                tl.store(out_pages_ptr + b64 * out_pages_s0 + p_offs, ppt_val, mask=p_m)

    @triton.jit
    def _dsa_meta_row_store(
        b, in_seq_ptr, in_req_ptr, real_batch,
        out_seq_ptr, out_cache_ptr, out_pqe_ptr, out_pkl_ptr, out_ptl_ptr,
        plan_req_ptr, plan_ws_ptr, plan_tls_ptr,
        width: tl.constexpr, pool_size: tl.constexpr,
        out_seq_is_i32: tl.constexpr, plan_req_is_i32: tl.constexpr,
    ):
        seq64 = tl.load(in_seq_ptr + b).to(tl.int64)
        req64 = tl.load(in_req_ptr + b).to(tl.int64)
        ws = seq64.to(tl.int32)
        cl = ws + width
        out_seq = seq64 + width
        q_end = (tl.minimum(b + 1, real_batch) * width).to(tl.int64)
        klen = _floor_div(cl.to(tl.int64), pool_size)
        tlen = cl.to(tl.int64) - klen * pool_size
        base_pool = _floor_div(ws.to(tl.int64), pool_size)
        tl.store(out_seq_ptr + b, out_seq.to(tl.int32) if out_seq_is_i32 else out_seq)
        tl.store(out_cache_ptr + b, cl)
        tl.store(out_pqe_ptr + b, q_end)
        tl.store(out_pkl_ptr + b, klen)
        tl.store(out_ptl_ptr + b, tlen)
        tl.store(plan_req_ptr + b, req64.to(tl.int32) if plan_req_is_i32 else req64)
        tl.store(plan_ws_ptr + b, ws)
        tl.store(plan_tls_ptr + b, (base_pool * pool_size).to(tl.int32))
        return req64, q_end, klen, tlen, base_pool

    @triton.jit
    def _verify_dsa_prepare_fused_kernel(
        token_pages_ptr, in_req_ptr, in_seq_ptr, ctrl_ptr,
        out_bt_ptr, out_seq_ptr, out_cache_ptr, out_rpt_ptr,
        out_pqe_ptr, out_pkl_ptr, out_ptl_ptr, out_ppt_ptr,
        plan_req_ptr, plan_ws_ptr, plan_tls_ptr, plan_wl_ptr,
        working_ptr, scratch_ptr, query_ptr,
        out_valid_ptr, out_invalid_ptr, out_conv_ptr, out_lengths_ptr,
        out_bounds_ptr, out_source_ptr, out_dest_ptr, out_indices_ptr,
        output_slots_ptr, vec_tail_ptr, vec_pool_ptr, vec_active_ptr, vec_cache_ptr, vec_comp_ptr,
        pos_ptr, kv_mask_ptr,
        out_ends_ptr, out_lens_ptr, out_tails_ptr, out_pages_ptr, out_keep_ptr, out_repl_ptr,
        working_slots, scratch_slots, request_slots, cache_slots,
        num_req_rows, page_size, tp_s0, tp_s1,
        bt_cols, bt_s0, rpt_cols, rpt_s0, ppt_cols, ppt_s0, wl_s0, out_pages_s0, num_page_tiles,
        batch_size: tl.constexpr, width: tl.constexpr, pool_size: tl.constexpr, cand_pools: tl.constexpr,
        index_page_size: tl.constexpr, rows: tl.constexpr, cols: tl.constexpr, topk: tl.constexpr,
        is_short: tl.constexpr, has_query: tl.constexpr, has_kv_mask: tl.constexpr,
        out_seq_is_i32: tl.constexpr, plan_req_is_i32: tl.constexpr,
        BLOCK_C: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_POOL: tl.constexpr,
    ):
        """单核融合刷新页表/压缩池计划/线性缓存/短长索引准备张量（通过静态 4 元控制缓冲实现零重捕 Entry NPUGraph 重放）。"""
        pid = tl.program_id(0)
        max_seq_pages = tl.load(ctrl_ptr + 0).to(tl.int64)
        real_batch = tl.load(ctrl_ptr + 1).to(tl.int64)
        live_bs = tl.load(ctrl_ptr + 2).to(tl.int64)
        eff_end_total = tl.load(ctrl_ptr + 3).to(tl.int64)

        if pid == 0:
            _kda_refresh_body(
                working_ptr, scratch_ptr, query_ptr,
                out_valid_ptr, out_invalid_ptr, out_conv_ptr, out_lengths_ptr,
                out_bounds_ptr, out_source_ptr, out_dest_ptr, out_indices_ptr,
                batch_size, width, working_slots, scratch_slots, live_bs, has_query,
            )
            live_tok = live_bs * width
            for b in tl.static_range(batch_size):
                _, q_end, klen, tlen, _ = _dsa_meta_row_store(
                    b, in_seq_ptr, in_req_ptr, real_batch,
                    out_seq_ptr, out_cache_ptr, out_pqe_ptr, out_pkl_ptr, out_ptl_ptr,
                    plan_req_ptr, plan_ws_ptr, plan_tls_ptr,
                    width, pool_size, out_seq_is_i32, plan_req_is_i32,
                )
                if not is_short:
                    tl.store(out_ends_ptr + b, tl.minimum(q_end, live_tok) if batch_size > 1 else q_end)
                    tl.store(out_lens_ptr + b, tl.maximum(klen, 1))
                    tl.store(out_tails_ptr + b, tlen)
                if has_kv_mask:
                    mv = tl.where(b < live_bs, 1, 0).to(tl.uint8)
                    for w in tl.static_range(width):
                        tl.store(kv_mask_ptr + b * width + w, mv)
        elif pid == 1:
            _kpool_write_common(
                in_req_ptr, in_seq_ptr, output_slots_ptr,
                token_pages_ptr, out_rpt_ptr, plan_wl_ptr,
                vec_tail_ptr, vec_pool_ptr, vec_active_ptr, vec_cache_ptr, vec_comp_ptr,
                batch_size, width, pool_size, cand_pools, index_page_size, request_slots, cache_slots, live_bs,
                max_seq_pages, rpt_cols, num_req_rows, page_size, tp_s0, tp_s1, rpt_s0, wl_s0,
            )
        elif pid < 2 + rows:
            _write_verify_row_indices(pos_ptr, out_keep_ptr, out_repl_ptr, pid - 2, eff_end_total, cols, topk, pool_size, is_short, BLOCK_C)
        else:
            _dsa_page_table_tile_body(
                token_pages_ptr, in_req_ptr, out_bt_ptr, out_rpt_ptr, out_ppt_ptr, out_pages_ptr,
                pid - 2 - rows, num_page_tiles, max_seq_pages, num_req_rows, page_size,
                tp_s0, tp_s1, bt_cols, bt_s0, rpt_cols, rpt_s0, ppt_cols, ppt_s0, out_pages_s0,
                batch_size, pool_size, not is_short, BLOCK_P, BLOCK_POOL,
            )

    globals().update({
        "_floor_div": _floor_div,
        "_kda_refresh_body": _kda_refresh_body,
        "_kpool_write_common": _kpool_write_common,
        "_write_verify_row_indices": _write_verify_row_indices,
        "_stage_step": _stage_step,
        "_compute_write_loc_elem": _compute_write_loc_elem,
        "_dsa_page_table_tile_body": _dsa_page_table_tile_body,
        "_dsa_meta_row_store": _dsa_meta_row_store,
    })
    _TRITON_KERNELS.update({
        "draft_stage": _draft_fast_stage_kernel,
        "verify_dsa_prepare_fused": _verify_dsa_prepare_fused_kernel,
    })
    _TRITON_READY = True
    return _TRITON_KERNELS


def _launch_triton(name: str, device, compile_key: tuple, grid: tuple[int, ...], *args, **kwargs) -> bool:
    """Launch a Triton kernel keyed by (name, device, compile_key); cache deterministic first-compile failures and fall back to PyTorch."""
    key = (name, str(device), compile_key)
    if key in _DISABLED_KEYS or device.type != "npu" or (kernels := _load_triton_kernels()) is None:
        return False
    kernel = kernels[name]
    if key in _COMPILED_KEYS:
        kernel[grid](*args, **kwargs)
        return True
    if _is_stream_capturing():
        return False
    try:
        kernel[grid](*args, **kwargs)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if _is_stream_capturing() or not _is_triton_compile_error(exc):
            raise
        logger.warning(
            "[sgl_npu_mega] Triton kernel %s compile failed (%s); disabling for key=%s and falling back to PyTorch",
            name, exc, compile_key,
        )
        _DISABLED_KEYS.add(key)
        return False
    _COMPILED_KEYS.add(key)
    return True


def _dtypes(*tensors) -> tuple:
    return tuple(None if t is None else t.dtype for t in tensors)


def _all_contig(*tensors) -> bool:
    return all(t is None or t.is_contiguous() for t in tensors)


def try_triton_stage_draft_fast(
    token_pages: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    dst_pages: torch.Tensor,
    slot_targets: tuple[torch.Tensor, ...],
    kv_targets: tuple[torch.Tensor, ...],
    *,
    rows: int,
    steps: int,
    page_size: int,
    live_rows: int | None = None,
) -> bool:
    """Pure-tensor entry point: refresh draft write slots, lengths, and page tables in one parallel Triton kernel."""
    inner_steps = len(slot_targets)
    eff_live = rows if live_rows is None else int(live_rows)
    if (
        token_pages.ndim != 2 or dst_pages.ndim != 2
        or int(token_pages.shape[0]) <= 0 or int(token_pages.shape[1]) <= 0 or int(page_size) <= 0
        or not (1 <= rows <= 16 and 0 <= eff_live <= rows and 1 <= inner_steps <= 6)
        or len(kv_targets) != inner_steps or steps < inner_steps + 1
        or int(dst_pages.shape[0]) < rows or int(dst_pages.shape[1]) < int(token_pages.shape[1])
        or not _all_contig(req_pool_indices, seq_lens, out_cache_loc, *slot_targets, *kv_targets)
        or dst_pages.stride(1) != 1
        or req_pool_indices.numel() < rows or seq_lens.numel() < rows or out_cache_loc.numel() < rows * steps
        or req_pool_indices.dtype not in _INT_DTYPES or seq_lens.dtype not in _INT_DTYPES
        or out_cache_loc.dtype not in _INT_DTYPES or token_pages.dtype not in _INT_DTYPES or dst_pages.dtype != torch.int32
        or slot_targets[0].dtype not in _INT_DTYPES
        or any(t.dtype != slot_targets[0].dtype or t.numel() < rows or t.device != dst_pages.device for t in slot_targets)
        or any(t.dtype != torch.int32 or t.numel() < rows or t.device != dst_pages.device for t in kv_targets)
        or any(t.device != dst_pages.device for t in (token_pages, req_pool_indices, seq_lens, out_cache_loc))
    ):
        return False
    num_req_rows = int(token_pages.shape[0])
    slot_ptrs = list(slot_targets) + [slot_targets[0]] * (6 - inner_steps)
    kv_ptrs = list(kv_targets) + [kv_targets[0]] * (6 - inner_steps)
    ckey = (rows, steps, inner_steps, *_dtypes(
        slot_targets[0], req_pool_indices, seq_lens, out_cache_loc, token_pages, dst_pages, *kv_targets,
    ))
    page_cols = int(token_pages.shape[1])
    return _launch_triton(
        "draft_stage", dst_pages.device, ckey, (rows, max(1, (page_cols + 255) // 256)),
        token_pages, req_pool_indices, seq_lens, out_cache_loc, dst_pages, *slot_ptrs, *kv_ptrs,
        rows=rows, steps=steps, inner_steps=inner_steps, live_rows=eff_live, num_req_rows=num_req_rows,
        page_size=int(page_size), page_cols=page_cols, tp_s0=int(token_pages.stride(0)),
        tp_s1=int(token_pages.stride(1)), dst_s0=int(dst_pages.stride(0)),
        slot_is_i32=(slot_targets[0].dtype == torch.int32), BLOCK_P=256,
    )


def _validate_verify_kda_kpool_outs(
    working, scratch, query, kda_outs, output_slots, vec_tensors, positions, out_repl, *,
    dev, batch: int, rows: int, pool_size: int, cand_pools: int,
    extra_checks=(), extra_i64=(), extra_i32=(),
) -> bool:
    """公共校验：Verify 融合核共享的 KDA、KPool 向量化输出、positions 与 out_repl 布局和 dtype。"""
    if (
        len(kda_outs) != 8 or len(vec_tensors) != 5
        or out_repl is None or out_repl.ndim != 2 or int(out_repl.shape[0]) != rows or int(out_repl.shape[1]) <= 0
    ):
        return False
    out_valid, out_invalid, out_conv, out_lengths, out_bounds, out_source, out_dest, out_indices = kda_outs
    v_tail, v_pool, v_active, v_cache, v_comp = vec_tensors
    pool_elems, cand_elems = batch * pool_size * cand_pools, batch * cand_pools
    checks = (
        *extra_checks, (working, batch), (scratch, batch), (output_slots, rows), (positions, rows), (out_repl, rows),
        *([(query, batch + 1)] if query is not None else []),
        (out_conv, batch), (out_lengths, batch), (out_bounds, batch + 1), (out_source, batch), (out_dest, batch),
        (out_indices, rows), (v_tail, rows), (v_pool, pool_elems), (v_cache, cand_elems),
    )
    bchecks = ((out_valid, batch), (out_invalid, batch), (v_active, rows), (v_comp, cand_elems))
    return not (
        any(t is None or t.device != dev or not t.is_contiguous() or t.dtype not in _INT_DTYPES or t.numel() < n for t, n in checks)
        or any(t is None or t.device != dev or not t.is_contiguous() or t.dtype != torch.bool or t.numel() < n for t, n in bchecks)
        or any(t.dtype != torch.int64 for t in (*extra_i64, out_conv, out_source, out_dest, v_tail, v_pool, v_cache))
        or any(t.dtype != torch.int32 for t in (*extra_i32, out_lengths, out_bounds, out_indices, out_repl))
    )


def _validate_dsa_page_refresh(
    tp, req, seq, ctrl, bt, oseq, ocache, rpt, pqe, pkl, ptl, ppt, plan_outs, *,
    dev, batch: int, width: int, pool_size: int, page_size: int, index_page_size: int,
    max_seq_pages: int, real_batch: int,
):
    """公共校验：Verify 图外 DSA 页表与写计划刷新布局及别名防护。"""
    if (
        not (1 <= batch <= 16 and 1 <= width <= 8 and pool_size in (2, 4, 8, 16))
        or page_size <= 0 or index_page_size <= 0 or max_seq_pages <= 0
        or not (0 <= real_batch <= batch) or len(plan_outs) != 4
    ):
        return None
    cand_pools = (width + pool_size - 1) // pool_size
    plan_req, plan_ws, plan_tls, plan_wl = plan_outs
    if (
        cand_pools <= 0 or batch * cand_pools > 61
        or any(t is None or t.ndim != 2 for t in (tp, bt, rpt, ppt, plan_wl))
        or int(tp.shape[0]) <= 0 or int(tp.shape[1]) < max_seq_pages
        or any(int(t.shape[0]) != batch for t in (bt, rpt, ppt))
        or tuple(plan_wl.shape) != (batch, cand_pools)
    ):
        return None
    bt_cols, rpt_cols, ppt_cols = int(bt.shape[1]), int(rpt.shape[1]), int(ppt.shape[1])
    if (
        dev.type != "npu" or max_seq_pages > bt_cols or max_seq_pages > rpt_cols
        or ppt_cols <= 0 or ppt_cols != (rpt_cols + pool_size - 1) // pool_size
        or ctrl is None or ctrl.device != dev or not ctrl.is_contiguous() or ctrl.dtype != torch.int32 or ctrl.numel() < 4
        or tp.device != dev or tp.dtype not in _INT_DTYPES
        or plan_wl.device != dev or plan_wl.dtype != torch.int64 or plan_wl.stride(1) != 1
        or any(t.device != dev or t.dtype != torch.int32 or t.stride(1) != 1 for t in (bt, rpt, ppt))
        or seq.data_ptr() in (oseq.data_ptr(), ocache.data_ptr(), plan_ws.data_ptr(), plan_tls.data_ptr(), ctrl.data_ptr())
        or req.data_ptr() == plan_req.data_ptr() or rpt.data_ptr() in (bt.data_ptr(), ppt.data_ptr(), tp.data_ptr())
    ):
        return None
    block_p, block_pool = 256, 256 // pool_size
    num_page_tiles = max(1, (max(bt_cols, rpt_cols, ppt_cols * pool_size) + block_p - 1) // block_p)
    return cand_pools, plan_req, plan_ws, plan_tls, plan_wl, bt_cols, rpt_cols, ppt_cols, block_p, block_pool, num_page_tiles


def _validate_dsa_read_outs(
    is_short: bool, read_outs, fallback, *, dev, batch: int, rows: int, cols: int,
    ppt_cols: int, topk: int, pool_size: int,
):
    """公共校验：DSA 长路径 read_outs 张量布局，短路径返回占位引用。"""
    if is_short:
        return fallback, fallback, fallback, fallback, fallback, 0, ()
    if read_outs is None or len(read_outs) != 5 or topk <= 0 or cols != topk + pool_size - 1:
        return None
    out_ends, out_lens, out_tails, out_pages, out_keep = read_outs
    if (
        not _all_contig(out_ends, out_lens, out_tails, out_keep)
        or out_pages is None or out_pages.ndim != 2 or int(out_pages.shape[0]) < batch
        or int(out_pages.shape[1]) != ppt_cols or out_pages.stride(1) != 1
        or any(t.device != dev for t in (out_ends, out_lens, out_tails, out_pages, out_keep))
        or any(t.dtype != torch.int64 or t.numel() < batch for t in (out_ends, out_lens, out_tails))
        or out_pages.dtype != torch.int32 or out_keep.dtype != torch.bool or out_keep.numel() < rows * cols
    ):
        return None
    return out_ends, out_lens, out_tails, out_pages, out_keep, int(out_pages.stride(0)), _dtypes(
        out_ends, out_lens, out_tails, out_pages,
    )


def try_triton_verify_dsa_prepare_fused(
    token_pages: torch.Tensor,
    in_req_indices: torch.Tensor,
    in_seq_lens: torch.Tensor,
    ctrl_tensor: torch.Tensor,
    out_block_tables: torch.Tensor,
    out_seq_lens: torch.Tensor,
    out_cache_lens: torch.Tensor,
    out_real_page_table: torch.Tensor,
    out_pool_query_ends: torch.Tensor,
    out_pool_key_lens: torch.Tensor,
    out_pool_tail_lens: torch.Tensor,
    out_pool_page_table: torch.Tensor,
    plan_outs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    working: torch.Tensor | None,
    scratch: torch.Tensor | None,
    query: torch.Tensor | None,
    kda_outs: tuple[torch.Tensor | None, ...],
    output_slots: torch.Tensor,
    vec_tensors: tuple[torch.Tensor, ...],
    positions: torch.Tensor,
    out_repl: torch.Tensor,
    *,
    batch: int,
    width: int,
    pool_size: int,
    page_size: int,
    index_page_size: int,
    max_seq_pages: int,
    real_batch: int,
    live_bs: int,
    working_slots: int,
    scratch_slots: int,
    request_slots: int,
    cache_slots: int,
    dsa_kv_mask: torch.Tensor | None = None,
    is_short: bool = True,
    read_outs: tuple[torch.Tensor, ...] | None = None,
    topk: int = 0,
) -> bool:
    """纯张量入口：单核融合刷新图外页表/计划与 Verify 准备缓冲区（支持零重捕 Entry NPUGraph 重放）。"""
    if (
        working is None or scratch is None or not (1 <= live_bs <= batch)
        or min(working_slots, scratch_slots, request_slots, cache_slots) <= 0
    ):
        return False
    dev = working.device
    meta = _validate_dsa_page_refresh(
        token_pages, in_req_indices, in_seq_lens, ctrl_tensor,
        out_block_tables, out_seq_lens, out_cache_lens, out_real_page_table,
        out_pool_query_ends, out_pool_key_lens, out_pool_tail_lens, out_pool_page_table, plan_outs,
        dev=dev, batch=batch, width=width, pool_size=pool_size, page_size=page_size,
        index_page_size=index_page_size, max_seq_pages=max_seq_pages, real_batch=real_batch,
    )
    if meta is None:
        return False
    rows = batch * width
    cand_pools, plan_req, plan_ws, plan_tls, plan_wl, bt_cols, rpt_cols, ppt_cols, block_p, block_pool, num_page_tiles = meta
    if (
        scratch_slots < batch or request_slots <= batch or cache_slots <= batch * cand_pools
        or not _validate_verify_kda_kpool_outs(
            working, scratch, query, kda_outs, output_slots, vec_tensors, positions, out_repl,
            dev=dev, batch=batch, rows=rows, pool_size=pool_size, cand_pools=cand_pools,
            extra_checks=(
                (in_req_indices, batch), (in_seq_lens, batch), (out_seq_lens, batch), (out_cache_lens, batch),
                (out_pool_query_ends, batch), (out_pool_key_lens, batch), (out_pool_tail_lens, batch),
                (plan_req, batch), (plan_ws, batch), (plan_tls, batch),
            ),
            extra_i64=(out_pool_query_ends, out_pool_key_lens, out_pool_tail_lens),
            extra_i32=(out_cache_lens, plan_ws, plan_tls),
        )
        or (dsa_kv_mask is not None and (dsa_kv_mask.device != dev or not dsa_kv_mask.is_contiguous() or dsa_kv_mask.dtype != torch.uint8 or dsa_kv_mask.numel() < rows))
    ):
        return False
    out_valid, out_invalid, out_conv, out_lengths, out_bounds, out_source, out_dest, out_indices = kda_outs
    cols = int(out_repl.shape[1])
    read_spec = _validate_dsa_read_outs(
        is_short, read_outs, out_pool_query_ends,
        dev=dev, batch=batch, rows=rows, cols=cols, ppt_cols=ppt_cols, topk=topk, pool_size=pool_size,
    )
    if read_spec is None:
        return False
    out_ends, out_lens, out_tails, out_pages, out_keep, out_pages_s0, extra_dtypes = read_spec
    out_seq_is_i32, plan_req_is_i32 = out_seq_lens.dtype == torch.int32, plan_req.dtype == torch.int32
    ckey = (
        is_short, batch, width, pool_size, cand_pools, index_page_size, cols, 0 if is_short else topk,
        query is not None, dsa_kv_mask is not None, out_seq_is_i32, plan_req_is_i32,
        *_dtypes(token_pages, in_req_indices, in_seq_lens, out_seq_lens, plan_req, working, scratch, query, output_slots, positions),
        *extra_dtypes,
    )
    return _launch_triton(
        "verify_dsa_prepare_fused", dev, ckey, (2 + rows + batch * num_page_tiles,),
        token_pages, in_req_indices, in_seq_lens, ctrl_tensor,
        out_block_tables, out_seq_lens, out_cache_lens, out_real_page_table,
        out_pool_query_ends, out_pool_key_lens, out_pool_tail_lens, out_pool_page_table,
        plan_req, plan_ws, plan_tls, plan_wl,
        working, scratch, query if query is not None else working,
        out_valid, out_invalid, out_conv, out_lengths, out_bounds, out_source, out_dest, out_indices,
        output_slots, *vec_tensors, positions, dsa_kv_mask if dsa_kv_mask is not None else out_valid,
        out_ends, out_lens, out_tails, out_pages, out_keep, out_repl,
        working_slots, scratch_slots, request_slots, cache_slots,
        int(token_pages.shape[0]), int(page_size), int(token_pages.stride(0)), int(token_pages.stride(1)),
        bt_cols, int(out_block_tables.stride(0)), rpt_cols, int(out_real_page_table.stride(0)),
        ppt_cols, int(out_pool_page_table.stride(0)), int(plan_wl.stride(0)), out_pages_s0, num_page_tiles,
        batch_size=batch, width=width, pool_size=pool_size, cand_pools=cand_pools, index_page_size=int(index_page_size),
        rows=rows, cols=cols, topk=topk, is_short=is_short, has_query=query is not None,
        has_kv_mask=dsa_kv_mask is not None, out_seq_is_i32=out_seq_is_i32, plan_req_is_i32=plan_req_is_i32,
        BLOCK_C=256, BLOCK_P=block_p, BLOCK_POOL=block_pool,
    )
