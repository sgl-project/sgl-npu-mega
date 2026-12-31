# SPDX-License-Identifier: Apache-2.0
"""Weight packing, safetensors streaming, ctypes loaders, and TP8 UB_MEM reduction for DeepSeek-V4.1-Flash."""

from __future__ import annotations

import atexit
import ctypes as ct
import hashlib
import json
import logging
import math
import os
import struct
from collections import deque
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.distributed as dist
import torch.nn.functional as F

logger = logging.getLogger(__name__)

WORLD = 8
D = 5120
H = 2304
H_LOCAL = H // WORLD  # 288
E_TARGET = 384
E_DRAFT = 128
_ROOT_BYTES = 4108
_PTR = ct.c_void_p
_WIN_ARRAY = _PTR * WORLD

_SAFETENSOR_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E8M0": torch.uint8,
    "F8_E4M3": torch.uint8,
    "I8": torch.int8,
    "U8": torch.uint8,
    "F16": torch.float16,
}

_DIRECT_REDUCE_SINGLETON: Dsv41DirectReduce | None = None


class _OpCmdKeepalive:
    """Keep OpCommand-referenced tensors alive across eager queues and captured graphs.

    Outside graph capture, retains a bounded ring buffer for in-flight async
    launches. During graph capture, retains an unbounded per-shape list that is
    replaced only on re-capture of that shape or cleared on graph cleanup,
    preventing allocator reuse while captured graphs hold raw ``data_ptr()``s.
    """

    def __init__(self, eager_maxlen: int):
        self._eager: deque[Any] = deque(maxlen=eager_maxlen)
        self._captured: dict[Any, list[Any]] = {}
        self._capture_key: Any = None
        self._capturing: bool = False

    def begin_capture(self, shape_key: Any) -> None:
        self._capture_key = shape_key
        self._capturing = True
        self._captured[shape_key] = []

    def reset_capture(self, shape_key: Any) -> None:
        if self._capturing and self._capture_key == shape_key:
            self._captured[shape_key] = []

    def end_capture(self) -> None:
        self._capturing = False
        self._capture_key = None

    def clear_captures(self) -> None:
        self._captured.clear()
        self._capturing = False
        self._capture_key = None

    def append(self, item: Any) -> None:
        if self._capturing:
            self._captured[self._capture_key].append(item)
        else:
            self._eager.append(item)

    def extend(self, items: Iterable[Any]) -> None:
        if self._capturing:
            self._captured[self._capture_key].extend(items)
        else:
            self._eager.extend(items)


def resolve_fused_ops_dir() -> Path:
    """Locate compiled DeepSeek-V4.1-Flash ``lib*.so`` fused megakernel libraries."""
    import sgl_npu_mega

    pkg_root = Path(sgl_npu_mega.__file__).resolve().parent
    repo_root = pkg_root.parent
    candidates: list[Path] = []
    env_dir = os.environ.get("SGLANG_NPU_DSV41_LIB_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(pkg_root / "operators" / "runtime" / "fused_ops")
    candidates.append(repo_root / "output" / "ascendc" / "fused_ops")

    for cand in candidates:
        if (cand / "libmoe.so").is_file() and (cand / "libmoe_mb.so").is_file():
            return cand.resolve()

    raise FileNotFoundError(
        "DeepSeek-V4.1-Flash fused megakernel libraries (libmoe.so, libmoe_mb.so) not found. "
        "Install a platform wheel or run scripts/build.sh. "
        f"Looked in: {[str(c) for c in candidates]}"
    )


def _alloc_aligned(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, align: int = 64
) -> torch.Tensor:
    elem = torch.empty((), dtype=dtype).element_size()
    pad_elems = align // elem + 1
    numel = 1
    for s in shape:
        numel *= s
    raw = torch.empty((numel + pad_elems,), dtype=dtype, device=device)
    rem = raw.data_ptr() % align
    off = 0 if rem == 0 else (align - rem) // elem
    return raw[off : off + numel].view(shape)


def _mx4_lut(device: torch.device) -> torch.Tensor:
    pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cpu")
    codes = torch.cat((pos, -pos)).to(torch.float8_e4m3fn).view(torch.uint8)
    byte = torch.arange(256, device="cpu")
    return torch.stack((codes[byte & 15], codes[byte >> 4])).to(device).contiguous()


def _quantize_e2m1_e8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP32 ``[N, K]`` (``K % 32 == 0``) to hardware MXFP4 (packed E2M1 + E8M0)."""
    y = x.float().contiguous().unflatten(-1, (-1, 32))
    mag = y.abs()
    peak = mag.amax(-1, keepdim=True).clamp_min_(1.0e-4)
    q_bits = (peak * (1.0 / 6.0)).view(torch.int32)
    exps = (q_bits + 0x7FFFFF) >> 23
    inv = ((254 - exps) << 23).view(torch.float32)
    a = mag * inv
    c = (
        (a >= 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a >= 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a >= 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a >= 5.0).to(torch.uint8)
    )
    sign = (y < 0.0).to(torch.uint8) << 3
    nib = (c | sign).reshape(x.shape[0], -1, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    return packed, exps.squeeze(-1).to(torch.uint8).contiguous()


def _quantize_e4m3_e8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    y = x.float().contiguous().unflatten(-1, (-1, 32))
    mag = y.abs()
    peak = mag.amax(-1, keepdim=True).clamp_min_(1.0e-4).view(torch.int32)
    scale = (peak >> 23) - 8 + ((peak & 0x7FFFFF) > 0x600000).int()
    bits = mag.view(torch.int32)
    nearest = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20
    normal = nearest - ((scale - 7) << 3)
    spacing = ((scale - 9) << 23).view(torch.float32)
    small = (mag / spacing).round().int()
    code = torch.where((bits >> 23) < scale - 6, small, normal)
    sign = (y.view(torch.int32) >> 24) & 128
    return (code | sign).to(torch.uint8).reshape_as(x), scale.squeeze(-1).to(torch.uint8)


@torch.no_grad()
def _pack_codes_scales_nz(
    raw: torch.Tensor, scales: torch.Tensor, tn: int
) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = raw.shape
    nt, kt, n16 = n // tn, k // 256, tn // 16
    b = (
        raw.reshape(nt, n16, 16, kt, 8, 32)
        .permute(0, 3, 4, 1, 2, 5)
        .contiguous()
        .view(nt, kt, tn * 256)
    )
    sb = (
        scales.reshape(nt, n16, 16, kt, 4, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
        .view(nt, kt, (tn * 256) // 32)
    )
    return b, sb


@torch.no_grad()
def _pack_head_mx8(weight: torch.Tensor, n_local: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a local LM-head weight slice ``[n_local, D]`` into interleaved MXFP8 NZ tiles."""
    w_local = weight[:n_local].to(torch.float32)
    raw, scales = _quantize_e4m3_e8m0(w_local)
    nt, kt, n16 = n_local // 32, D // 256, 2
    b_mx = (
        raw.reshape(nt, n16, 16, kt, 8, 32)
        .permute(0, 3, 4, 1, 2, 5)
        .contiguous()
        .view(nt, kt * 32 * 256)
    )
    sb_mx = (
        scales.reshape(nt, n16, 16, kt, 4, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
        .view(nt, kt * (32 * 256) // 32)
    )
    packed = torch.cat([sb_mx, b_mx], dim=1).contiguous()
    return packed, packed[:, : sb_mx.size(1)]


@torch.no_grad()
def _pack_head_mx4(weight: torch.Tensor, n_local: int) -> torch.Tensor:
    """Pack a local LM-head weight slice ``[n_local, D]`` into interleaved MXFP4 NZ tiles."""
    n_pad4 = ((n_local + 63) // 64) * 64
    w_pad4 = weight[:n_local].to(torch.float32)
    if n_pad4 != n_local:
        w_pad4 = F.pad(w_pad4, (0, 0, 0, n_pad4 - n_local))
    raw4, sc4 = _quantize_e2m1_e8m0(w_pad4)
    nt4, kt4 = n_pad4 // 64, D // 512
    wb4 = (
        raw4.reshape(nt4, 4, 16, kt4, 8, 32)
        .permute(0, 3, 4, 1, 2, 5)
        .contiguous()
        .view(nt4, kt4 * 16384)
    )
    ws4 = (
        sc4.reshape(nt4, 4, 16, kt4, 8, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
        .view(nt4, kt4 * 1024)
    )
    return torch.cat([ws4, wb4], dim=1).contiguous()


def _resolve_max_rope_len(cfg: Any, context_len: int | None = None) -> int:
    """Size precomputed RoPE tables to cover active ``context_len`` up to model max."""
    max_pos = int(getattr(cfg, "max_position_embeddings", 131072))
    want = max(131072, int(context_len) + 64) if context_len and int(context_len) > 0 else 131072
    return min(max_pos, want)


def _build_rope_table(
    cfg: Any, compressed: bool, max_len: int, device: torch.device
) -> torch.Tensor:
    d = int(getattr(cfg, "qk_rope_head_dim", 64))
    theta = float(
        getattr(cfg, "compress_rope_theta", 160000.0)
        if compressed
        else getattr(cfg, "rope_theta", 10000.0)
    )
    lane = torch.arange(d // 2, dtype=torch.float32, device=device)
    freq = 1.0 / (theta ** (lane * 2.0 / d))
    rs = getattr(cfg, "rope_scaling", None) or {}
    orig_len = int(rs.get("original_max_position_embeddings", 0)) if isinstance(rs, dict) else 0
    if compressed and orig_len > 0:
        factor = float(rs.get("factor", 16.0))
        beta_fast = float(rs.get("beta_fast", 32.0))
        beta_slow = float(rs.get("beta_slow", 1.0))

        def _cutoff(turns: float) -> float:
            return d * math.log(orig_len / (2.0 * math.pi * turns)) / (2.0 * math.log(theta))

        lo = max(math.floor(_cutoff(beta_fast)), 0)
        hi = min(math.ceil(_cutoff(beta_slow)), d - 1)
        ramp = ((lane - lo) / max(hi - lo, 1e-3)).clamp(0.0, 1.0)
        freq = freq * (1.0 - ramp) + (freq / factor) * ramp
    pos = torch.arange(int(max_len) + 8, dtype=torch.float32, device=device)
    phase = torch.outer(pos, freq)
    return torch.stack((phase.cos(), phase.sin()), dim=1).contiguous()


@torch.no_grad()
def _pack_fn_dual(fn: torch.Tensor) -> torch.Tensor:
    f32 = fn.float().contiguous()
    hi = f32.to(torch.bfloat16)
    lo = (f32 - hi.float()).to(torch.bfloat16)
    return torch.cat([hi, lo], dim=0).contiguous()


def _dequant_fp8_slice(raw: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = raw.shape
    r, c = scale.shape
    block = n // r
    if block not in (32, 128) or n != r * block or k != c * block:
        raise ValueError(
            f"Unsupported FP8 block geometry: raw={tuple(raw.shape)}, scale={tuple(scale.shape)}"
        )
    factors = torch.exp2(scale.float() - 127.0).masked_fill_(scale == 255, float("nan"))
    x = raw.view(torch.float8_e4m3fn).float().reshape(r, block, c, block)
    return (x * factors[:, None, :, None]).reshape(n, k).to(torch.bfloat16).contiguous()


@torch.no_grad()
def redistribute_sym288(
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    group: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Redistribute 48 rank-local experts into uniform 288-channel TP8 sym-288 NZ panels."""
    ep = int(w13_q.shape[0])
    u8_13, s8_13 = w13_q.view(torch.uint8), w13_s.view(torch.uint8)
    wq2 = u8_13.view(ep, 2, WORLD, H_LOCAL, D // 2).permute(2, 0, 1, 3, 4).contiguous()
    ws2 = s8_13.view(ep, 2, WORLD, H_LOCAL, D // 32).permute(2, 0, 1, 3, 4).contiguous()

    wqm = wq2[:, :, :, :256, :].reshape(WORLD * ep * 4, 8, 2, 8, 20, 8, 16).permute(0, 4, 5, 1, 3, 6, 2).contiguous()
    lo, hi = wqm[..., 0], wqm[..., 1]
    bm_s = torch.stack(((lo & 15) | ((hi & 15) << 4), ((lo >> 4) & 15) | (hi & 240)), dim=-1).reshape(WORLD, -1).contiguous()
    del wqm, lo, hi
    bm_r = torch.empty_like(bm_s)
    dist.all_to_all_single(bm_r, bm_s, group=group)
    del bm_s

    wqt = wq2[:, :, :, 256:, :].reshape(WORLD * ep, 4, 2, 8, 20, 8, 16).permute(0, 4, 5, 1, 3, 6, 2).contiguous()
    del wq2
    lot, hit = wqt[..., 0], wqt[..., 1]
    bt_s = torch.stack(((lot & 15) | ((hit & 15) << 4), ((lot >> 4) & 15) | (hit & 240)), dim=-1).reshape(WORLD, -1).contiguous()
    del wqt, lot, hit
    bt_r = torch.empty_like(bt_s)
    dist.all_to_all_single(bt_r, bt_s, group=group)
    del bt_s
    b = torch.cat([bm_r.reshape(-1), bt_r.reshape(-1)], dim=0).view(ep, 2 * H // 64, D // 256, 8192).contiguous()
    del bm_r, bt_r

    sbm_s = ws2[:, :, :, :256, :].reshape(WORLD, ep, 4, 8, 16, 20, 4, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(WORLD, -1).contiguous()
    sbm_r = torch.empty_like(sbm_s)
    dist.all_to_all_single(sbm_r, sbm_s, group=group)
    del sbm_s
    sbt_s = ws2[:, :, :, 256:, :].reshape(WORLD, ep, 1, 4, 16, 20, 4, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(WORLD, -1).contiguous()
    del ws2
    sbt_r = torch.empty_like(sbt_s)
    dist.all_to_all_single(sbt_r, sbt_s, group=group)
    del sbt_s
    sb = torch.cat([sbm_r.reshape(-1), sbt_r.reshape(-1)], dim=0).view(ep, 2 * H // 64, D // 256, 512).contiguous()
    del sbm_r, sbt_r

    u8_2, s8_2 = w2_q.view(torch.uint8), w2_s.view(torch.uint8)
    w2q = u8_2.view(ep, 64, 5, 2, 8, WORLD, 9, 16).permute(5, 0, 1, 6, 2, 4, 7, 3).contiguous()
    lo2, hi2 = w2q[..., 0], w2q[..., 1]
    db_s = torch.stack(((lo2 & 15) | ((hi2 & 15) << 4), ((lo2 >> 4) & 15) | (hi2 & 240)), dim=-1).reshape(WORLD, -1).contiguous()
    del w2q, lo2, hi2
    db_r = torch.empty_like(db_s)
    dist.all_to_all_single(db_r, db_s, group=group)
    del db_s
    db = db_r.view(ep, D // 64, H // 256, 8192).contiguous()

    w2s = F.pad(s8_2.view(ep, D, WORLD, 9).permute(2, 0, 1, 3), (0, 1), value=127).contiguous()
    dsb_s = w2s.view(WORLD, ep, 64, 5, 16, 5, 2).permute(0, 1, 2, 3, 5, 4, 6).reshape(WORLD, -1).contiguous()
    del w2s
    dsb_r = torch.empty_like(dsb_s)
    dist.all_to_all_single(dsb_r, dsb_s, group=group)
    del dsb_s
    dsb = dsb_r.view(ep * WORLD, 64, 800).contiguous()
    return b, sb, db, dsb


@torch.no_grad()
def pack_sym288_local(
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack rank-local Pure-TP8 MXFP4 slices directly into DeepSeek-V4.1-Flash sym-288 NZ layout."""
    e = int(w13_q.shape[0])
    assert w13_q.shape == (e, 2, H_LOCAL, D // 2), f"bad w13_q shape {tuple(w13_q.shape)}"
    assert w13_s.shape == (e, 2, H_LOCAL, D // 32), f"bad w13_s shape {tuple(w13_s.shape)}"
    assert w2_q.shape == (e, D, H_LOCAL // 2), f"bad w2_q shape {tuple(w2_q.shape)}"
    assert w2_s.shape == (e, D, H_LOCAL // 32), f"bad w2_s shape {tuple(w2_s.shape)}"

    wqm = (
        w13_q[:, :, :256, :]
        .reshape(e * 4, 8, 2, 8, 20, 8, 16)
        .permute(0, 4, 5, 1, 3, 6, 2)
        .contiguous()
    )
    lo, hi = wqm[..., 0], wqm[..., 1]
    bm = torch.stack(
        ((lo & 15) | ((hi & 15) << 4), ((lo >> 4) & 15) | (hi & 240)), dim=-1
    ).reshape(-1)
    del wqm, lo, hi

    wqt = (
        w13_q[:, :, 256:, :]
        .reshape(e, 4, 2, 8, 20, 8, 16)
        .permute(0, 4, 5, 1, 3, 6, 2)
        .contiguous()
    )
    lot, hit = wqt[..., 0], wqt[..., 1]
    bt = torch.stack(
        ((lot & 15) | ((hit & 15) << 4), ((lot >> 4) & 15) | (hit & 240)), dim=-1
    ).reshape(-1)
    del wqt, lot, hit
    b = torch.cat([bm, bt], dim=0).view(e // 8, 2 * H // 64, D // 256, 8192).contiguous()
    del bm, bt

    sbm = (
        w13_s[:, :, :256, :]
        .reshape(e, 4, 8, 16, 20, 4, 2)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .reshape(-1)
    )
    sbt = (
        w13_s[:, :, 256:, :]
        .reshape(e, 1, 4, 16, 20, 4, 2)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .reshape(-1)
    )
    sb = torch.cat([sbm, sbt], dim=0).view(e // 8, 2 * H // 64, D // 256, 512).contiguous()
    del sbm, sbt

    w2q = (
        w2_q.view(e, 64, 5, 2, 8, 9, 16)
        .permute(0, 1, 5, 2, 4, 6, 3)
        .contiguous()
    )
    lo2, hi2 = w2q[..., 0], w2q[..., 1]
    db = (
        torch.stack(
            ((lo2 & 15) | ((hi2 & 15) << 4), ((lo2 >> 4) & 15) | (hi2 & 240)), dim=-1
        )
        .reshape(e // 8, D // 64, H // 256, 8192)
        .contiguous()
    )
    del w2q, lo2, hi2

    w2s = F.pad(w2_s, (0, 1), value=127).contiguous()
    dsb = (
        w2s.view(e, 64, 5, 16, 5, 2)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(e, 64, 800)
        .contiguous()
    )
    del w2s
    return b, sb, db, dsb


@torch.no_grad()
def _draft_nd_to_mx80(w: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e, n, kh = w.shape
    wu = w.view(torch.uint8)
    t = wu.view(e, n // 64, 4, 2, 8, kh // 128, 8, 16).permute(0, 1, 5, 6, 2, 4, 7, 3).contiguous()
    lo, hi = t[..., 0].contiguous(), t[..., 1].contiguous()
    even = (lo & 15) | ((hi & 15) << 4)
    odd = ((lo >> 4) & 15) | (hi & 240)
    b = torch.stack((even, odd), dim=-1).reshape(e, n, kh).contiguous()
    sb = (
        s.view(e, n // 64, 4, 16, kh // 128, 4, 2)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .reshape(e, n, kh // 16)
        .contiguous()
    )
    return b, sb


@torch.no_grad()
def _draft_redistribute_bank(
    x: torch.Tensor,
    local_experts: int,
    total_experts: int,
    up: bool,
    is_scale: bool,
    rank: int,
    group: Any,
) -> torch.Tensor:
    panels_per_rank = local_experts * 9
    channels = 2 if up else x.shape[1]
    ids = []
    for lane in range(WORLD):
        for e in range(local_experts):
            extra = e % WORLD
            first = lane + int(lane > extra)
            cnt = 1 + int(lane == extra)
            for c in range(channels):
                start = (e * channels + c) * 9 + first
                ids.extend(range(start, start + cnt))
    perm = torch.tensor(ids, device=x.device, dtype=torch.long)
    records = x.contiguous().view(torch.int8).view(len(perm), -1)
    send = records.index_select(0, perm)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv.view(WORLD, -1), send.view(WORLD, -1), group=group)
    t = recv.view(torch.uint8).view_as(x)
    if up:
        if is_scale:
            y = t.view(panels_per_rank, 4, 2, 20, 4, 128).permute(0, 1, 3, 2, 4, 5).contiguous()
        else:
            y = t.view(panels_per_rank, 4, 2, 20, 8, 4, 256).permute(0, 1, 3, 4, 2, 5, 6).contiguous()
        return y.view_as(x)
    pperm_l = [0] * (panels_per_rank * 80)
    for e in range(total_experts):
        prefix = e + (e >> 3) + int((e & 7) > rank)
        blocks = 1 + int((e & 7) == rank)
        for n in range(80):
            for sub in range(blocks):
                pperm_l[(prefix + sub) * 80 + n] = prefix * 80 + n * blocks + sub
    pperm = torch.tensor(pperm_l, dtype=torch.long, device=x.device)
    pm = t.view(panels_per_rank * 80, -1).index_select(0, pperm)
    if is_scale:
        return pm.view(panels_per_rank, 64, 5, 128).contiguous().view_as(x)
    return (
        pm.view(panels_per_rank, 80, 8, 4, 256)
        .permute(0, 2, 1, 3, 4)
        .reshape(panels_per_rank, 8, 64, 5, 256)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .view_as(x)
    )


class _SafetensorSliceReader:
    """Minimal mmap reader pulling only a rank's TP8 slice from safetensors."""

    def __init__(self, model_dir: str | Path):
        self.root = Path(model_dir)
        idx_path = self.root / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing {idx_path}")
        raw_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        # Canonicalize keys (strip optional 'model.', unify 'mlp' -> 'ffn', 'weight_scale_inv' -> 'scale')
        self.key_map: dict[str, tuple[str, str]] = {}
        for orig_k, fname in raw_map.items():
            ck = (
                orig_k.removeprefix("model.")
                .replace("self_attn", "attn")
                .replace("mlp", "ffn")
                .replace("weight_scale_inv", "scale")
            )
            self.key_map[ck] = (fname, orig_k)
        self._files: dict[str, torch.Tensor] = {}
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def _open(self, fname: str) -> None:
        if fname in self._files:
            return
        p = self.root / fname
        size = p.stat().st_size
        with p.open("rb") as fp:
            (hlen,) = struct.unpack("<Q", fp.read(8))
            header = json.loads(fp.read(hlen))
        header.pop("__metadata__", None)
        self._headers[fname] = (8 + hlen, header)
        self._files[fname] = torch.from_file(str(p), shared=False, size=size, dtype=torch.uint8)

    def get(self, canonical_key: str) -> tuple[torch.Tensor, str]:
        fname, orig_k = self.key_map[canonical_key]
        self._open(fname)
        offset, header = self._headers[fname]
        entry = header[orig_k]
        typ, shape = entry["dtype"], entry["shape"]
        start, end = entry["data_offsets"]
        t = self._files[fname][offset + start : offset + end].view(_SAFETENSOR_DTYPES[typ]).view(shape)
        return t, typ

    def _load_shared_expert(
        self, prefix: str, rank: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load shared expert BF16 shards: ``shup [576, 5120]``, ``shdown [5120, 288]``."""
        lo, hi = rank * H_LOCAL, (rank + 1) * H_LOCAL
        sh_parts = []
        for wn in ("w1", "w3"):
            sw, styp = self.get(f"{prefix}{wn}.weight")
            if styp == "F8_E4M3":
                ssc, _ = self.get(f"{prefix}{wn}.scale")
                blk = sw.shape[0] // ssc.shape[0]
                row_lo = (lo // blk) * blk
                row_hi = ((hi + blk - 1) // blk) * blk
                span = _dequant_fp8_slice(
                    sw[row_lo:row_hi].contiguous().to(device),
                    ssc[row_lo // blk : row_hi // blk].contiguous().to(device),
                )
                sh_parts.append(span[lo - row_lo : hi - row_lo].contiguous())
            else:
                sh_parts.append(sw[lo:hi].to(torch.bfloat16).contiguous().to(device))
        shup = torch.cat(sh_parts, dim=0).contiguous()

        sw2, styp2 = self.get(f"{prefix}w2.weight")
        if styp2 == "F8_E4M3":
            ssc2, _ = self.get(f"{prefix}w2.scale")
            blk2 = sw2.shape[1] // ssc2.shape[1]
            col_lo = (lo // blk2) * blk2
            col_hi = ((hi + blk2 - 1) // blk2) * blk2
            full_span = _dequant_fp8_slice(
                sw2[:, col_lo:col_hi].contiguous().to(device),
                ssc2[:, col_lo // blk2 : col_hi // blk2].contiguous().to(device),
            )
            shdown = full_span[:, lo - col_lo : hi - col_lo].contiguous()
        else:
            shdown = sw2[:, lo:hi].to(torch.bfloat16).contiguous().to(device)
        return shup, shdown

    def load_layer_tp8_moe(
        self,
        layer_id: int,
        rank: int,
        device: torch.device,
        group: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load one layer's TP8 MXFP4 sym-288 experts plus BF16 shared expert shards."""
        lo = rank * H_LOCAL
        hi = lo + H_LOCAL
        pfx = f"layers.{layer_id}.ffn.experts."

        if group is not None:
            ep = E_TARGET // WORLD
            first_e = rank * ep
            w13_q_cpu = torch.empty((ep, 2, H, D // 2), dtype=torch.uint8)
            w13_s_cpu = torch.empty((ep, 2, H, D // 32), dtype=torch.uint8)
            w2_q_cpu = torch.empty((ep, D, H // 2), dtype=torch.uint8)
            w2_s_cpu = torch.empty((ep, D, H // 32), dtype=torch.uint8)
            for j in range(ep):
                e = first_e + j
                w13_q_cpu[j, 0].copy_(self.get(f"{pfx}{e}.w1.weight")[0].view(torch.uint8))
                w13_q_cpu[j, 1].copy_(self.get(f"{pfx}{e}.w3.weight")[0].view(torch.uint8))
                w13_s_cpu[j, 0].copy_(self.get(f"{pfx}{e}.w1.scale")[0].view(torch.uint8))
                w13_s_cpu[j, 1].copy_(self.get(f"{pfx}{e}.w3.scale")[0].view(torch.uint8))
                w2_q_cpu[j].copy_(self.get(f"{pfx}{e}.w2.weight")[0].view(torch.uint8))
                w2_s_cpu[j].copy_(self.get(f"{pfx}{e}.w2.scale")[0].view(torch.uint8))
            b, sb, db, dsb = redistribute_sym288(
                w13_q_cpu.to(device),
                w13_s_cpu.to(device),
                w2_q_cpu.to(device),
                w2_s_cpu.to(device),
                group,
            )
            del w13_q_cpu, w13_s_cpu, w2_q_cpu, w2_s_cpu
        else:
            lo_b, hi_b = rank * (H_LOCAL // 2), (rank + 1) * (H_LOCAL // 2)
            lo_s, hi_s = rank * (H_LOCAL // 32), (rank + 1) * (H_LOCAL // 32)
            w13_q_cpu = torch.empty((E_TARGET, 2, H_LOCAL, D // 2), dtype=torch.uint8)
            w13_s_cpu = torch.empty((E_TARGET, 2, H_LOCAL, D // 32), dtype=torch.uint8)
            w2_q_cpu = torch.empty((E_TARGET, D, H_LOCAL // 2), dtype=torch.uint8)
            w2_s_cpu = torch.empty((E_TARGET, D, H_LOCAL // 32), dtype=torch.uint8)
            for e in range(E_TARGET):
                w13_q_cpu[e, 0].copy_(self.get(f"{pfx}{e}.w1.weight")[0].view(torch.uint8)[lo:hi])
                w13_q_cpu[e, 1].copy_(self.get(f"{pfx}{e}.w3.weight")[0].view(torch.uint8)[lo:hi])
                w13_s_cpu[e, 0].copy_(self.get(f"{pfx}{e}.w1.scale")[0].view(torch.uint8)[lo:hi])
                w13_s_cpu[e, 1].copy_(self.get(f"{pfx}{e}.w3.scale")[0].view(torch.uint8)[lo:hi])
                w2_q_cpu[e].copy_(self.get(f"{pfx}{e}.w2.weight")[0].view(torch.uint8)[:, lo_b:hi_b])
                w2_s_cpu[e].copy_(self.get(f"{pfx}{e}.w2.scale")[0].view(torch.uint8)[:, lo_s:hi_s])
            b, sb, db, dsb = pack_sym288_local(
                w13_q_cpu.to(device),
                w13_s_cpu.to(device),
                w2_q_cpu.to(device),
                w2_s_cpu.to(device),
            )
            del w13_q_cpu, w13_s_cpu, w2_q_cpu, w2_s_cpu

        shup, shdown = self._load_shared_expert(
            f"layers.{layer_id}.ffn.shared_experts.", rank, device
        )
        return b, sb, db, dsb, shup, shdown

    def _load_proj_mx8_slice(
        self,
        keys: tuple[str, ...],
        axis: int | None,
        rank: int,
        tn: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load FP8 (or BF16) projection slices directly into DeepSeek-V4.1-Flash MXFP8 NZ ``(b, sb)``."""
        raws, scs = [], []
        all_fp8 = True
        for k in keys:
            w, typ = self.get(f"{k}.weight")
            if axis is not None:
                span = w.size(axis) // WORLD
                w = w.narrow(axis, rank * span, span)
            if typ == "F8_E4M3":
                sc, _ = self.get(f"{k}.scale")
                if axis is not None:
                    sc_span = sc.size(axis) // WORLD
                    sc = sc.narrow(axis, rank * sc_span, sc_span)
                bn = w.size(0) // sc.size(0)
                if bn not in (32, 128) or w.shape != (sc.size(0) * bn, sc.size(1) * bn):
                    raise ValueError(
                        f"Unsupported FP8 scale geometry for {k}: {w.shape} vs {sc.shape}"
                    )
                s32 = sc.contiguous().repeat_interleave(bn, dim=0)
                if bn != 32:
                    s32 = s32.repeat_interleave(bn // 32, dim=1)
                raws.append(w.contiguous())
                scs.append(s32)
            else:
                all_fp8 = False
                raws.append(w.contiguous())
        if all_fp8:
            raw_cat = raws[0] if len(raws) == 1 else torch.cat(raws, dim=0).contiguous()
            sc_cat = scs[0] if len(scs) == 1 else torch.cat(scs, dim=0).contiguous()
            return _pack_codes_scales_nz(raw_cat.to(device), sc_cat.to(device), tn)
        w_cat = (raws[0] if len(raws) == 1 else torch.cat(raws, dim=0)).contiguous()
        raw_q, sc_q = _quantize_e4m3_e8m0(w_cat)
        return _pack_codes_scales_nz(raw_q.to(device), sc_q.to(device), tn)

    def load_layer_tp8_normal_attn(
        self, layer_id: int, rank: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Pack one Target attention layer's MXFP8 weights from safetensors."""
        pfx = f"layers.{layer_id}.attn."
        b_in, sb_in = self._load_proj_mx8_slice((f"{pfx}wq_a", f"{pfx}wkv"), None, rank, 64, device)
        b_q, sb_q = self._load_proj_mx8_slice((f"{pfx}wq_b",), 0, rank, 128, device)
        b_a, sb_a = self._load_proj_mx8_slice((f"{pfx}wo_a",), 0, rank, 32, device)
        b_b, sb_b = self._load_proj_mx8_slice((f"{pfx}wo_b",), 1, rank, 80, device)
        return dict(
            b_in=b_in, sb_in=sb_in,
            b_q=b_q, sb_q=sb_q,
            b_a=b_a, sb_a=sb_a,
            b_b=b_b, sb_b=sb_b,
        )

    def load_draft_stage_tp8(
        self, stage_id: int, rank: int, device: torch.device, group: Any
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Load one DSPARK draft stage's TP8 DraftMoE (128E) and DraftAttn MXFP8 weights."""
        ep = E_DRAFT // WORLD
        first_e = rank * ep
        pfx = f"mtp.{stage_id}.ffn.experts."
        w13_q = torch.empty((ep, 2, H, D // 2), dtype=torch.uint8)
        w13_s = torch.empty((ep, 2, H, D // 32), dtype=torch.uint8)
        w2_q = torch.empty((ep, D, H // 2), dtype=torch.uint8)
        w2_s = torch.empty((ep, D, H // 32), dtype=torch.uint8)
        for j in range(ep):
            e = first_e + j
            w13_q[j, 0].copy_(self.get(f"{pfx}{e}.w1.weight")[0].view(torch.uint8))
            w13_q[j, 1].copy_(self.get(f"{pfx}{e}.w3.weight")[0].view(torch.uint8))
            w13_s[j, 0].copy_(self.get(f"{pfx}{e}.w1.scale")[0].view(torch.uint8))
            w13_s[j, 1].copy_(self.get(f"{pfx}{e}.w3.scale")[0].view(torch.uint8))
            w2_q[j].copy_(self.get(f"{pfx}{e}.w2.weight")[0].view(torch.uint8))
            w2_s[j].copy_(self.get(f"{pfx}{e}.w2.scale")[0].view(torch.uint8))

        b_mx, sb_mx = _draft_nd_to_mx80(
            w13_q.view(ep, 2 * H, D // 2).to(device), w13_s.view(ep, 2 * H, D // 32).to(device)
        )
        del w13_q, w13_s
        b = _draft_redistribute_bank(
            b_mx.view(ep, 2 * H // 64, D // 256, 8192), ep, E_DRAFT, True, False, rank, group
        )
        del b_mx
        sb = _draft_redistribute_bank(
            sb_mx.view(ep, 2 * H // 64, D // 256, 512), ep, E_DRAFT, True, True, rank, group
        )
        del sb_mx

        db_mx, dsb_mx = _draft_nd_to_mx80(w2_q.to(device), w2_s.to(device))
        del w2_q, w2_s
        db = _draft_redistribute_bank(
            db_mx.view(ep, D // 64, 9, 8192), ep, E_DRAFT, False, False, rank, group
        )
        del db_mx
        dsb = _draft_redistribute_bank(
            dsb_mx.view(ep, D // 64, 9, 512), ep, E_DRAFT, False, True, rank, group
        )
        del dsb_mx

        shup, shdown = self._load_shared_expert(
            f"mtp.{stage_id}.ffn.shared_experts.", rank, device
        )
        apfx = f"mtp.{stage_id}.attn."
        b_in, sb_in = self._load_proj_mx8_slice((f"{apfx}wq_a", f"{apfx}wkv"), None, rank, 64, device)
        b_q, sb_q = self._load_proj_mx8_slice((f"{apfx}wq_b",), 0, rank, 128, device)
        b_a, sb_a = self._load_proj_mx8_slice((f"{apfx}wo_a",), 0, rank, 64, device)
        b_b, sb_b = self._load_proj_mx8_slice((f"{apfx}wo_b",), 1, rank, 80, device)
        moe_w = dict(b=b, sb=sb, db=db, dsb=dsb, shup=shup, shdown=shdown)
        attn_w = dict(b_in=b_in, sb_in=sb_in, b_q=b_q, sb_q=sb_q, b_a=b_a, sb_a=sb_a, b_b=b_b, sb_b=sb_b)
        return moe_w, attn_w

    def load_draft_stage_sym288_mb(
        self, stage_id: int, rank: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Pack one Draft stage's 128 experts into rank-local sym-288 MXFP4 for multi-batch MoE."""
        lo, hi = rank * H_LOCAL, (rank + 1) * H_LOCAL
        lo_b, hi_b = rank * (H_LOCAL // 2), (rank + 1) * (H_LOCAL // 2)
        lo_s, hi_s = rank * (H_LOCAL // 32), (rank + 1) * (H_LOCAL // 32)
        pfx = f"mtp.{stage_id}.ffn.experts."
        w13_q = torch.empty((E_DRAFT, 2, H_LOCAL, D // 2), dtype=torch.uint8)
        w13_s = torch.empty((E_DRAFT, 2, H_LOCAL, D // 32), dtype=torch.uint8)
        w2_q = torch.empty((E_DRAFT, D, H_LOCAL // 2), dtype=torch.uint8)
        w2_s = torch.empty((E_DRAFT, D, H_LOCAL // 32), dtype=torch.uint8)
        for e in range(E_DRAFT):
            w13_q[e, 0].copy_(self.get(f"{pfx}{e}.w1.weight")[0].view(torch.uint8)[lo:hi])
            w13_q[e, 1].copy_(self.get(f"{pfx}{e}.w3.weight")[0].view(torch.uint8)[lo:hi])
            w13_s[e, 0].copy_(self.get(f"{pfx}{e}.w1.scale")[0].view(torch.uint8)[lo:hi])
            w13_s[e, 1].copy_(self.get(f"{pfx}{e}.w3.scale")[0].view(torch.uint8)[lo:hi])
            w2_q[e].copy_(self.get(f"{pfx}{e}.w2.weight")[0].view(torch.uint8)[:, lo_b:hi_b])
            w2_s[e].copy_(self.get(f"{pfx}{e}.w2.scale")[0].view(torch.uint8)[:, lo_s:hi_s])
        b, sb, db, dsb = pack_sym288_local(
            w13_q.to(device), w13_s.to(device), w2_q.to(device), w2_s.to(device)
        )
        return dict(b=b, sb=sb, db=db, dsb=dsb)

    def close(self) -> None:
        self._files.clear()
        self._headers.clear()


class _OpCmdBridge:
    """Routes DeepSeek-V4.1-Flash runtime AscendC ops through ``torch_npu`` OpCommand async queue."""

    def __init__(self, build_dir: Path):
        want = os.environ.get("TASK_QUEUE_ENABLE", "2") != "0"
        so_path = build_dir / "libdsv41_opcmd.so"
        self.enabled = False
        self.lib = None
        self.drain_task_queue = None
        self.has_moe_mb = False
        self.has_pa_assign_extend_uniform = False
        if not want or not so_path.is_file():
            return
        lib = ct.CDLL(str(so_path.resolve(strict=True)))
        u32, i32, f32 = ct.c_uint32, ct.c_int, ct.c_float
        pp = ct.POINTER(_PTR)

        def _bind(name: str, argtypes: list[Any]) -> bool:
            fn = getattr(lib, name, None)
            if fn is None:
                return False
            fn.argtypes = argtypes
            fn.restype = i32
            return True

        self.has_moe_mb = _bind(
            "opcmd_moe_ffn_mb", [_PTR, pp, u32, u32, u32, f32, f32, f32, f32, pp]
        )
        self.has_pa_assign_extend_uniform = _bind(
            "opcmd_pa_assign_extend_uniform", [_PTR, pp, u32, u32, u32, u32, u32]
        )
        if _bind("opcmd_drain_task_queue", []):
            self.drain_task_queue = lib.opcmd_drain_task_queue

        self.lib = lib
        self.enabled = True


class Dsv41DirectReduce:
    """Private 8-rank HCCL UB_MEM window domain backed by ``libmoe.so`` inside SGLang TP8."""

    def __init__(self, build_dir: Path, tp_group: Any, hccl_path: str = "libhccl.so"):
        self.opcmd = _OpCmdBridge(build_dir)
        if os.environ.get("TASK_QUEUE_ENABLE", "2") != "0" and not self.opcmd.enabled:
            raise RuntimeError(
                "DeepSeek-V4.1-Flash native AscendC kernels require either libdsv41_opcmd.so "
                "(when TASK_QUEUE_ENABLE != 0) or TASK_QUEUE_ENABLE=0 before importing torch_npu"
            )
        if int(tp_group.world_size) != WORLD:
            raise RuntimeError(
                f"Dsv41DirectReduce requires TP8 (got world_size={tp_group.world_size})"
            )

        self.rank = int(tp_group.rank_in_group)
        self.device_group = tp_group.device_group
        self.device = torch.device(f"npu:{torch.npu.current_device()}")
        torch.npu.synchronize()
        bound_stream = int(torch.npu.current_stream(self.device).npu_stream)

        moe_so = (build_dir / "libmoe.so").resolve(strict=True)
        digest = hashlib.sha256(moe_so.read_bytes()).digest()

        self._hccl = ct.CDLL(hccl_path)
        get_root = self._hccl.HcclGetRootInfo
        get_root.argtypes = [_PTR]
        get_root.restype = ct.c_int
        init_root = self._hccl.HcclCommInitRootInfo
        init_root.argtypes = [ct.c_uint32, _PTR, ct.c_uint32, ct.POINTER(_PTR)]
        init_root.restype = ct.c_int
        self._destroy = self._hccl.HcclCommDestroy
        self._destroy.argtypes = [_PTR]
        self._destroy.restype = ct.c_int

        self.moe_lib = ct.CDLL(str(moe_so))
        if not hasattr(self.moe_lib, "v41_has_sent"):
            raise RuntimeError("Rebuild libmoe.so with sentinel support before using these BladeRT kernels")
        self._init = self.moe_lib.v41_init
        self._init.argtypes = [_PTR, ct.c_int, ct.c_int, _PTR]
        self._init.restype = ct.c_int
        self._close = self.moe_lib.v41_close
        self._close.argtypes = []
        self._close.restype = ct.c_int
        self._windows_fn = self.moe_lib.v41_windows
        self._windows_fn.argtypes = [ct.POINTER(_PTR), ct.POINTER(ct.c_uint32)]
        self._windows_fn.restype = ct.c_int

        root = torch.zeros(_ROOT_BYTES + len(digest), dtype=torch.uint8, device="cpu")
        if self.rank == 0:
            rc = get_root(root.data_ptr())
            if rc != 0:
                raise RuntimeError(f"HcclGetRootInfo failed ({rc})")
            root[_ROOT_BYTES:] = torch.tensor(list(digest), dtype=torch.uint8)
        pkt = root.to(self.device)
        dist.broadcast(pkt, src=tp_group.ranks[0], group=self.device_group)
        root.copy_(pkt.cpu())
        if bytes(root[_ROOT_BYTES:].tolist()) != digest:
            raise RuntimeError("libmoe.so digest mismatch across TP8 ranks")

        comm = _PTR()
        rc = init_root(WORLD, root.data_ptr(), self.rank, ct.byref(comm))
        if rc != 0 or not comm.value:
            raise RuntimeError(f"HcclCommInitRootInfo failed ({rc})")
        self._comm = comm

        rc = self._init(self._comm, self.rank, WORLD, bound_stream)
        if rc != 0:
            self._destroy(self._comm)
            self._comm = _PTR()
            raise RuntimeError(f"v41_init failed ({rc})")
        atexit.register(self.close)
        torch.npu.synchronize()
        dist.barrier(group=self.device_group)
        torch.npu.synchronize()

        arr = _WIN_ARRAY()
        rk = ct.c_uint32(0)
        rc = self._windows_fn(arr, ct.byref(rk))
        if rc != 0 or int(rk.value) != self.rank:
            raise RuntimeError(f"v41_windows failed ({rc})")
        self._win_arr = arr
        has_mb64_fn = getattr(self.moe_lib, "v41_has_mb64", None)
        if has_mb64_fn is not None:
            has_mb64_fn.argtypes = []
            has_mb64_fn.restype = ct.c_int
            self.has_mb64 = bool(has_mb64_fn())
        else:
            self.has_mb64 = False
        self.moe_lib.v41_has_sent.argtypes = []
        self.moe_lib.v41_has_sent.restype = ct.c_int
        self.has_sent = bool(self.moe_lib.v41_has_sent())

    def windows(self) -> tuple[int, Any]:
        return self.rank, self._win_arr

    def close(self) -> None:
        if getattr(self, "_comm", None) is not None and self._comm.value:
            try:
                torch.npu.synchronize()
                self._close()
                self._destroy(self._comm)
            except Exception:  # pylint: disable=broad-exception-caught
                pass
            self._comm = _PTR()


def get_or_init_direct_reduce(build_dir: Path) -> Dsv41DirectReduce:
    global _DIRECT_REDUCE_SINGLETON
    if _DIRECT_REDUCE_SINGLETON is None:
        from sglang.srt.runtime_context import get_parallel

        tp_group = get_parallel().tp_group
        _DIRECT_REDUCE_SINGLETON = Dsv41DirectReduce(build_dir, tp_group)
    return _DIRECT_REDUCE_SINGLETON
