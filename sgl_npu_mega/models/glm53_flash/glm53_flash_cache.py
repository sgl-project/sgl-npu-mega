"""GLM-5.3-Flash cache storage guards and KDA metadata plans for Decode and Verify."""

import weakref
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import torch

from sgl_npu_mega.integration.tensor_bind import AddressChangedError
from sgl_npu_mega.operators.ascendc._payload import make_tensor_attr_guard, make_tensor_layout_guard


def tensor_layout_meta(tensor: torch.Tensor | None):
    """Include strides and device for contracts that bind an exact tensor view."""
    if tensor is None:
        return None
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device


def valid_padding(num_padding, rows: int, raw_bs=None) -> bool:
    """Validate static-bucket padding count (and optional raw_bs) strictly satisfies 0 <= num_padding < rows."""
    if type(num_padding) is not int or not 0 <= num_padding < rows:
        return False
    if raw_bs is None:
        return True
    return type(raw_bs) is int and 1 <= raw_bs <= rows and (num_padding == 0 or raw_bs + num_padding == rows)


def cast_tensor(x, dtype):
    """Use the shared NPU Cast ABI: one dimension for IDs, two for activations."""
    if x.dtype == dtype:
        return x
    if x.device.type != "npu":
        return x.to(dtype)
    import torch_npu

    ids = x.dtype in (torch.int32, torch.int64)
    if x.ndim == (1 if ids else 2):
        return torch_npu.npu_dtype_cast(x, dtype)
    operand = x.view(-1) if ids else x.view(-1, x.shape[-1])
    return torch_npu.npu_dtype_cast(operand, dtype).view(x.shape)


def mask_glm53_flash_kda(output, invalid, zero):
    return torch.where(invalid[:, None], zero, output.flatten(1)).view_as(output)


_STORAGE_CHANGED = "GLM-5.3-Flash KV/KPool/KDA storage changed, rebuild graph"
_UNBOUND = object()


def validate_kv(pool, layer):
    kv, _ = pool.get_kv_buffer(layer)
    fp8 = getattr(pool, "dsa_kv_cache_store_fp8", False)
    dtype, width = (torch.float8_e4m3fn, 528) if fp8 else (torch.bfloat16, 512)
    if (
        not isinstance(kv, torch.Tensor) or kv.dtype != dtype or not kv.numel()
        or not kv.is_contiguous() or kv.ndim != 4 or kv.shape[2:] != (1, width)
        or kv.shape[1] not in (128, 512) or getattr(pool, "kv_cache_dim", width) != width
        or (fp8 and getattr(pool, "quant_block_size", 128) != 128)
        or getattr(pool, "dsa_kv_cache_store_c8", fp8) != fp8
    ):
        raise ValueError(f"layer {layer} requires contiguous paged {dtype} MLA KV with width {width}")
    return kv


def _index_quant_buffers(view, idx):
    getter = getattr(view, "get_index_k_scale_buffer", None)
    return (getter(idx) if callable(getter) else None, getattr(view, "indexer_hadamard_128", None))


def _kpool_buffers(pool, layer, expected=_UNBOUND):
    router = getattr(pool, "layer_router", None)
    if router is not None:
        route = router.read(layer)
        view, idx = route.view, route.view_layer_id
    else:
        view, idx = pool, layer
    if expected is not _UNBOUND and idx != expected:
        raise AddressChangedError(_STORAGE_CHANGED)
    if idx not in view.indexer_layer_id_to_slot or not view.kpool_use_compress:
        if expected is _UNBOUND:
            raise ValueError(f"layer {layer} requires compressed KPool")
        raise AddressChangedError(_STORAGE_CHANGED)
    tails = view.get_compress_tail_buffers(idx)
    index = view.get_index_k_buffer(idx)
    quant = isinstance(index, torch.Tensor) and index.dtype == torch.float8_e4m3fn
    if (
        not isinstance(index, torch.Tensor) or not isinstance(tails, (tuple, list))
        or len(tails) != 2 or not all(isinstance(t, torch.Tensor) for t in tails)
        or any(getattr(owner, "indexer_kv_store_int8", False) or getattr(owner, "indexer_quant", quant) != quant
               for owner in (pool, view))
    ):
        if expected is _UNBOUND:
            raise ValueError("invalid KPool buffers or unsupported quantization (INT8)")
        raise AddressChangedError(_STORAGE_CHANGED)
    extras = _index_quant_buffers(view, idx) if quant else ()
    return idx, index, *tails, *extras


_SYLVESTER_HADAMARD_128_CACHE: torch.Tensor | None = None
_VALIDATED_HADAMARDS = weakref.WeakKeyDictionary()


def _sylvester_hadamard_128() -> torch.Tensor:
    global _SYLVESTER_HADAMARD_128_CACHE
    if _SYLVESTER_HADAMARD_128_CACHE is None:
        h = torch.ones((1, 1), dtype=torch.float32)
        base = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
        for _ in range(7):
            h = torch.kron(h, base)
        _SYLVESTER_HADAMARD_128_CACHE = (h / (128.0 ** 0.5)).to(torch.bfloat16)
    return _SYLVESTER_HADAMARD_128_CACHE


def _validate_sylvester_hadamard(hadamard: torch.Tensor, seen, layer: int) -> None:
    """Reuse validation only for the same live tensor and storage layout."""
    key = (hadamard.untyped_storage().data_ptr(), hadamard.storage_offset(), hadamard.shape,
           hadamard.stride(), hadamard.dtype, hadamard.device)
    if seen.get(key) is hadamard:
        return
    ref = _sylvester_hadamard_128()
    if not torch.allclose(hadamard.detach().to("cpu", dtype=torch.bfloat16), ref, atol=1e-3, rtol=0.0):
        raise ValueError(f"layer {layer} indexer_hadamard_128 does not match standard Sylvester Hadamard")
    seen[key] = hadamard


def validate_target_pool(pool, layer_ids):
    """Return validated KV and KPool tensors in model layer order for binding."""
    if not layer_ids or set(getattr(pool, "full_attention_layer_id_mapping", None) or ()) != set(layer_ids):
        raise ValueError("incomplete Target KV layer mapping")
    buffers = []
    checked_hadamards = None
    for layer in layer_ids:
        kv = validate_kv(pool, layer)
        _, index, key, score, *extras = _kpool_buffers(pool, layer)
        if (
            index.dtype != kv.dtype or not index.numel() or not index.is_contiguous()
            or index.ndim != 4 or index.shape[1:] != (128, 1, 128)
            or key.ndim != 3 or key.shape != score.shape or any(
                not t.numel() or t.dtype != torch.bfloat16 or not t.is_contiguous() or t.shape[-1] != 128
                for t in (key, score)
            ) or any(t.device != kv.device for t in (index, key, score))
        ):
            raise ValueError(f"layer {layer} requires matching KPool keys and contiguous BF16 tails with head_dim=128")
        if extras:
            scale, hadamard = extras
            if (
                index.shape[1:] != (128, 1, 128)
                or not isinstance(scale, torch.Tensor) or scale.shape != index.shape[:-1] or scale.dtype != torch.float32
                or not isinstance(hadamard, torch.Tensor) or hadamard.shape != (128, 128) or hadamard.dtype != torch.bfloat16
                or any(not t.is_contiguous() or t.device != kv.device for t in extras)
            ):
                raise ValueError(f"layer {layer} requires FP8 KPool pages, FP32 scales and BF16 Hadamard")
            if checked_hadamards is None:
                try:
                    checked_hadamards = _VALIDATED_HADAMARDS.setdefault(pool, weakref.WeakValueDictionary())
                except TypeError:
                    # Non-weakrefable pool adapters can only reuse checks within this call.
                    checked_hadamards = {}
            _validate_sylvester_hadamard(hadamard, checked_hadamards, layer)
        buffers.append((kv, index, key, score, *extras))
    return buffers


def _rows(buffer):
    # len() on plain tensors triggers Python dispatch; preserve subclass and host container length semantics.
    return buffer.shape[0] if type(buffer) is torch.Tensor else len(buffer)


def _spec(t):
    return None if t is None else (t, *tensor_layout_meta(t), t.storage_offset())


def _spec_matches(t, spec) -> bool:
    if spec is None:
        return t is None
    c, p, s, st, dt, dv, off = spec
    return (
        (t is c or isinstance(t, torch.Tensor))
        and t.data_ptr() == p and t.shape == s and t.stride() == st
        and t.dtype == dt and t.device == dv and t.storage_offset() == off
    )


def _quant_matches(view, idx, specs):
    try:
        scale, hadamard = _index_quant_buffers(view, idx)
    except (AttributeError, LookupError, TypeError):
        return False
    return _spec_matches(scale, specs[0]) and _spec_matches(hadamard, specs[1])


def _require_specs(*pairs) -> None:
    for t, spec in pairs:
        if spec is not None and not _spec_matches(t, spec):
            raise AddressChangedError(_STORAGE_CHANGED)


class _KVBuffers:
    """Bind a physical KV view to its backing tensor once, without bypassing load-back waits."""

    def __init__(self, pool):
        self.inner = getattr(pool, "full_kv_pool", None)
        self.owner = kv = self.inner if self.inner is not None else pool
        self.buffers = getattr(kv, "k_buffer", None)
        self.compressed = getattr(kv, "kpool_use_compress", None)
        self.pps = getattr(kv, "physical_page_size", None)
        self.dtype = getattr(kv, "store_dtype", None)
        self.start = getattr(kv, "start_layer", None)

    def matches(self, pool):
        kv = self.owner
        return (
            getattr(pool, "full_kv_pool", None) is self.inner
            and getattr(pool, "layer_transfer_counter", None) is None
            and getattr(kv, "layer_transfer_counter", None) is None
            and getattr(kv, "k_buffer", None) is self.buffers
            and getattr(kv, "kpool_use_compress", None) is self.compressed
            and (not self.compressed or getattr(kv, "physical_page_size", None) == self.pps)
            and getattr(kv, "store_dtype", None) == self.dtype == getattr(kv, "dtype", None)
            and getattr(kv, "start_layer", None) == self.start
            and callable(getattr(kv, "_kv_local_offset", None))
        )

    def bind(self, pool, layer, spec):
        if not isinstance(self.buffers, (list, tuple, torch.Tensor)) or not isinstance(self.compressed, bool) or self.dtype is None:
            return None
        if self.inner is not None:
            mapping = getattr(pool, "full_attention_layer_id_mapping", None)
            if not isinstance(mapping, dict) or layer not in mapping:
                return None
            layer = mapping[layer]
        off = self.owner._kv_local_offset(layer)
        if not isinstance(off, int) or not 0 <= off < len(self.buffers):
            return None
        raw = self.buffers[off]
        if not isinstance(raw, torch.Tensor) or raw.dtype != self.dtype:
            return None
        physical = raw
        if self.compressed:
            shape = spec[2]
            if (
                not isinstance(self.pps, int) or self.pps <= 0 or raw.ndim != 4 or not raw.is_contiguous()
                or len(shape) != 4 or shape[1] != self.pps or raw.shape[2:] != shape[2:]
                or raw.shape[0] * raw.shape[1] != shape[0] * self.pps
            ):
                return None
            # Only at bind time: prove the getter's exact strides, including singleton axes.
            physical = raw.view(shape)
        return (layer, off, _spec(raw)) if _spec_matches(physical, spec) else None


def _build_root_attr_guard(roots):
    """为一组 (owner, attr_name, spec) 去重构造 owner 元组与 C++ TensorAttrGuard。"""
    owner_ids: dict[int, int] = {}
    root_owners: list[object] = []
    attr_entries = []
    for owner, name, spec in roots:
        oid = owner_ids.get(id(owner))
        if oid is None:
            oid = len(root_owners)
            owner_ids[id(owner)] = oid
            root_owners.append(owner)
        attr_entries.append((oid, name, spec[0]))
    return tuple(root_owners), (make_tensor_attr_guard(attr_entries) if attr_entries else None)


class TargetCacheGuard:
    """Views can be recreated by getters. Compare their layouts with minimal per-step overhead."""

    _VIEW_BUFFERS = ("index_k_buffer", "_compress_tail_k", "_compress_tail_score")

    def __init__(self, full, linear, *, decode):
        self.full, self.linear = full, linear
        self.pool, self.requests = full.token_to_kv_pool, linear.req_to_token_pool
        full_map, mamba_map = self.pool.full_attention_layer_id_mapping, self.requests.mamba_map
        self._n_full, self._n_mamba = len(full_map), len(mamba_map)
        self._full_entries = tuple(
            (layer, _spec(self.pool.get_kv_buffer(layer)[0]), idx, _spec(index), _spec(key), _spec(score), tuple(map(_spec, extras)))
            for layer in full_map
            for idx, index, key, score, *extras in (_kpool_buffers(self.pool, layer),)
        )
        lin_entries = []
        for layer in mamba_map:
            state = linear.state_layer_cache(layer)
            if len(state.conv) != 1:
                raise ValueError(f"layer {layer} requires one KDA convolution state")
            lin_entries.append((layer, _spec(state.conv[0]), _spec(state.temporal), None if decode else _spec(state.intermediate_ssm)))
        self._lin_entries = tuple(lin_entries)
        self._fast_full = self._build_fast_full(self.pool, self._full_entries)
        self._fast_lin = self._build_fast_lin(linear, lin_entries, decode=decode)

    @classmethod
    def _full_view_attrs(cls, view):
        slots, start, dtype = getattr(view, "indexer_layer_id_to_slot", None), getattr(view, "start_layer", None), getattr(view, "store_dtype", None)
        bufs = tuple(getattr(view, n, None) for n in cls._VIEW_BUFFERS)
        if (
            getattr(view, "layer_transfer_counter", None) is not None or not getattr(view, "kpool_use_compress", False)
            or dtype is None or dtype != getattr(view, "dtype", None) or not isinstance(slots, dict)
            or not isinstance(start, int) or not all(isinstance(b, (list, tuple, torch.Tensor)) for b in bufs)
        ):
            return None
        return start, dtype, slots, *bufs

    @classmethod
    def _build_fast_full(cls, pool, full_entries):
        kv = _KVBuffers(pool)
        mapping, router = pool.full_attention_layer_id_mapping, pool.layer_router
        if not full_entries or not kv.compressed or not kv.matches(pool) or not isinstance(mapping, dict):
            return None
        layers = getattr(router, "_layers", None)
        if not isinstance(layers, dict) or len(layers) != len(full_entries):
            layers = None
        roots = [
            (kv.owner, name, _spec(t))
            for name in ("k_buffer", "v_buffer")
            if isinstance(kv.buffers, torch.Tensor) and isinstance(t := getattr(kv.owner, name, None), torch.Tensor)
        ]
        views = {}
        for layer, kv_spec, exp_idx, idx_spec, key_spec, score_spec, extras in full_entries:
            if (binding := kv.bind(pool, layer, kv_spec)) is None:
                return None
            route = router.read(layer)
            if layers is not None and layers.get(layer) is not route:
                layers = None
            view, idx = route.view, route.view_layer_id
            if idx != exp_idx or (attrs := cls._full_view_attrs(view)) is None:
                return None
            start_layer, dtype, slot_map, *vbufs = attrs
            if idx not in slot_map:
                return None
            slot, tail_idx = slot_map[idx], idx - start_layer
            vspecs = (idx_spec, key_spec, score_spec)
            if any(not (0 <= p < len(b)) or not _spec_matches(b[p], s) for b, p, s in zip(vbufs, (slot, tail_idx, tail_idx), vspecs)):
                return None
            scale = getattr(view, "index_k_scale_buffer", None)
            batched_scale = bool(extras) and isinstance(scale, torch.Tensor)
            if batched_scale and (
                not 0 <= slot < len(scale) or not _spec_matches(scale[slot], extras[0])
                or not _spec_matches(getattr(view, "indexer_hadamard_128", None), extras[1])
            ):
                return None
            if id(view) not in views:
                roots.extend((view, name, _spec(b)) for name, b in zip(cls._VIEW_BUFFERS, vbufs) if isinstance(b, torch.Tensor))
                if batched_scale:
                    roots.extend(((view, "index_k_scale_buffer", _spec(scale)), (view, "indexer_hadamard_128", extras[1])))
                views[id(view)] = (view, start_layer, dtype, tuple(vbufs), batched_scale, bool(extras), [])
            group = views[id(view)]
            if group[4:6] != (batched_scale, bool(extras)):
                return None
            group[-1].append((layer, route, idx, binding[0], binding[1], slot, tail_idx, extras))
        kv_guard = make_tensor_layout_guard(kv.buffers) if type(kv.buffers) in (list, tuple) else None
        if type(kv.buffers) in (list, tuple) and kv_guard is None:
            return None
        root_owners, root_guard = _build_root_attr_guard(tuple(roots))
        if root_guard is None and roots:
            return None
        guarded_views = []
        for group in views.values():
            index, tail_key, tail_score = group[3]
            if not isinstance(index, torch.Tensor):
                return None
            key_guard = make_tensor_layout_guard(tail_key) if type(tail_key) in (list, tuple) else None
            score_guard = make_tensor_layout_guard(tail_score) if type(tail_score) in (list, tuple) else None
            if (type(tail_key) in (list, tuple) and key_guard is None) or (type(tail_score) in (list, tuple) and score_guard is None):
                return None
            guarded_views.append((*group, key_guard, score_guard))
        return kv, kv_guard, mapping.copy(), router, layers, tuple(guarded_views), root_owners, root_guard

    @staticmethod
    def _build_fast_lin(linear, lin_entries, *, decode: bool):
        if not lin_entries or not hasattr(linear, "state_layer") or not hasattr(linear, "token_to_kv_pool"):
            return None
        lin_pool, shared_view = linear.token_to_kv_pool, linear.state_layer(lin_entries[0][0]).view
        mc = getattr(shared_view, "mamba_cache", None)
        convs = getattr(mc, "conv", None)
        if not isinstance(convs, (list, tuple)) or len(convs) != 1:
            return None
        roots = (convs[0], getattr(mc, "temporal", None)) + (() if decode else (getattr(mc, "intermediate_ssm", None),))
        if not all(isinstance(t, torch.Tensor) for t in roots) or (lin_guard := make_tensor_layout_guard(roots)) is None:
            return None
        pairs = []
        for layer, *specs in lin_entries:
            route = linear.state_layer(layer)
            idx = route.view_layer_id
            if route.view is not shared_view or any(not 0 <= idx < t.shape[0] or t[idx].data_ptr() != spec[1] for t, spec in zip(roots, specs)):
                return None
            pairs.append((layer, idx))
        mamba_map = getattr(linear.req_to_token_pool, "mamba_map", None)
        lr = getattr(lin_pool, "layer_router", None)
        pl = getattr(lr, "_part_layers", None)
        ps = dict(pl) if isinstance(pl, dict) and len(pl) >= len(pairs) and not getattr(lr, "_parts_load_layer_wise", False) else None
        return (lin_pool, shared_view, mc, decode, tuple(pairs), dict(mamba_map) if isinstance(mamba_map, dict) else None, lr, pl, ps, lin_guard)

    def _verify_fast_full(self, pool, full_map) -> bool:
        if self._fast_full is None:
            return False
        kv, kv_guard, map_snap, router, layers, views, root_owners, root_guard = self._fast_full
        if root_guard is not None and root_guard.check_tuple(root_owners) != 1:
            raise AddressChangedError(_STORAGE_CHANGED)
        if (
            not kv.matches(pool) or not isinstance(full_map, dict) or full_map != map_snap
            or pool.layer_router is not router or getattr(router, "_pool", pool) is not pool
            or (layers is not None and (getattr(router, "_layers", None) is not layers or len(layers) != len(map_snap)))
        ):
            return False
        if kv_guard is not None and kv_guard.check_many(kv.buffers) != 1:
            raise AddressChangedError(_STORAGE_CHANGED)
        kv_off = kv.owner._kv_local_offset
        kv_rows = kv.buffers.shape[0] if isinstance(kv.buffers, torch.Tensor) else _rows(kv.buffers)
        for view, start, dtype, vbufs, batched_scale, quant, items, key_guard, score_guard in views:
            if any(getattr(o, "indexer_kv_store_int8", False) or getattr(o, "indexer_quant", quant) != quant for o in (pool, view)):
                raise AddressChangedError(_STORAGE_CHANGED)
            attrs = self._full_view_attrs(view)
            if attrs is None or attrs[0] != start or attrs[1] != dtype or any(a is not b for a, b in zip(attrs[3:], vbufs, strict=True)):
                return False
            slots = attrs[2]
            index, tail_key, tail_score = vbufs
            if (key_guard is not None and key_guard.check_many(tail_key) != 1) or (
                score_guard is not None and score_guard.check_many(tail_score) != 1
            ):
                raise AddressChangedError(_STORAGE_CHANGED)
            n_index, n_key, n_score = _rows(index), _rows(tail_key), _rows(tail_score)
            for layer, original, idx, kv_layer, off, slot, tail_idx, extras in items:
                route = layers.get(layer) if layers is not None else router.read(layer)
                if (
                    (layers is not None and route is not original) or route.view is not view or route.view_layer_id != idx
                    or kv_off(kv_layer) != off or slots.get(idx) != slot
                    or off >= kv_rows or slot >= n_index or tail_idx >= n_key or tail_idx >= n_score
                ):
                    return False
                if extras and not batched_scale and not _quant_matches(view, idx, extras):
                    raise AddressChangedError(_STORAGE_CHANGED)
        return True

    def _verify_fast_lin(self, linear, mamba_map) -> bool:
        if self._fast_lin is None:
            return False
        lin_pool, exp_view, exp_mc, decode, route_pairs, map_snap, lr, pl, ps, lin_guard = self._fast_lin
        if linear.token_to_kv_pool is not lin_pool:
            return False
        if not (
            map_snap is not None and isinstance(mamba_map, dict) and mamba_map == map_snap
            and ps is not None and getattr(lin_pool, "layer_router", None) is lr
            and getattr(lin_pool, "layer_transfer_counter", None) is None
            and not getattr(lr, "_parts_load_layer_wise", False) and getattr(lr, "_part_layers", None) is pl and pl == ps
        ):
            for layer, exp_idx in route_pairs:
                if layer not in mamba_map:
                    raise AddressChangedError(_STORAGE_CHANGED)
                route = linear.state_layer(layer)
                if route.view is not exp_view or route.view_layer_id != exp_idx:
                    return False
        mc = exp_view.mamba_cache
        if mc is not exp_mc or len(mc.conv) != 1:
            return False
        cur = (mc.conv[0], mc.temporal) if decode else (mc.conv[0], mc.temporal, mc.intermediate_ssm)
        rc = lin_guard.check_many(cur)
        if rc == 0:
            raise AddressChangedError(_STORAGE_CHANGED)
        return rc == 1

    def verify(self, backend):
        full, linear = getattr(backend, "full_attn_backend", None), getattr(backend, "linear_attn_backend", None)
        if full is not self.full or linear is not self.linear:
            raise AddressChangedError("GLM-5.3-Flash Target attention backend changed, rebuild graph")
        pool, requests = self.pool, self.requests
        if full.token_to_kv_pool is not pool or linear.req_to_token_pool is not requests:
            raise AddressChangedError("GLM-5.3-Flash Target cache pool changed, rebuild graph")
        full_map, mamba_map = pool.full_attention_layer_id_mapping, requests.mamba_map
        if len(full_map) != self._n_full or len(mamba_map) != self._n_mamba:
            raise AddressChangedError(_STORAGE_CHANGED)
        if not self._verify_fast_full(pool, full_map):
            for layer, kv, exp_idx, index, key, score, extras in self._full_entries:
                if layer not in full_map:
                    raise AddressChangedError(_STORAGE_CHANGED)
                _require_specs((pool.get_kv_buffer(layer)[0], kv))
                try:
                    _, live_index, live_key, live_score, *live = _kpool_buffers(pool, layer, expected=exp_idx)
                except (AttributeError, LookupError, TypeError) as exc:
                    raise AddressChangedError(_STORAGE_CHANGED) from exc
                if len(live) != len(extras) or any(not _spec_matches(t, s) for t, s in zip(live, extras)):
                    raise AddressChangedError(_STORAGE_CHANGED)
                _require_specs((live_index, index), (live_key, key), (live_score, score))
        if not self._verify_fast_lin(linear, mamba_map):
            for layer, conv, temporal, inter in self._lin_entries:
                if layer not in mamba_map:
                    raise AddressChangedError(_STORAGE_CHANGED)
                st = linear.state_layer_cache(layer)
                if len(st.conv) != 1:
                    raise AddressChangedError(_STORAGE_CHANGED)
                _require_specs((st.conv[0], conv), (st.temporal, temporal), (st.intermediate_ssm if inter is not None else None, inter))


class DraftCacheGuard:
    def __init__(self, pool, layer, latent):
        self.pool, self.layer, self.layout = pool, layer, tensor_layout_meta(latent)
        self._kv = _KVBuffers(pool)
        self._binding = self._kv.bind(pool, layer, _spec(latent)) if self._kv.matches(pool) else None
        self._root_guard = (
            make_tensor_layout_guard((self._kv.buffers,))
            if self._binding is not None and type(self._kv.buffers) is torch.Tensor else None
        )

    def verify(self, pool):
        kv = self._kv
        if (
            pool is self.pool and self._binding is not None and self._root_guard is not None and kv.matches(pool)
            and (kv.inner is None or pool.full_attention_layer_id_mapping.get(self.layer) == self._binding[0])
            and kv.owner._kv_local_offset(self._binding[0]) == self._binding[1]
            and self._root_guard.check_many((kv.buffers,)) == 1
        ):
            return
        if pool is not self.pool or self.layout != tensor_layout_meta(pool.get_kv_buffer(self.layer)[0]):
            raise AddressChangedError("GLM-5.3-Flash Draft KV pool or storage changed, rebuild graph")



class KdaVerifyMetadata(NamedTuple):
    query_start: torch.Tensor
    accepted: torch.Tensor
    conv_slots: torch.Tensor
    valid: torch.Tensor
    invalid: torch.Tensor | None
    lengths: torch.Tensor
    bounds: torch.Tensor | None
    source: torch.Tensor | None
    dest: torch.Tensor | None
    indices: torch.Tensor
    token_order: torch.Tensor
    inverse_order: torch.Tensor


def _host_prefix(src, count):
    if isinstance(src, torch.Tensor):
        if type(src) is torch.Tensor and src.shape == (count,):
            return src.tolist()
        return src[:count].tolist()
    return src[:count] if type(src) in (list, tuple) else list(src)[:count]


def validate_host_kda_slots(working, scratch, *, batch_size: int, working_slots: int, scratch_slots: int) -> None:
    """Validate uniqueness of host-provided CPU KDA active slots for the first ``batch_size`` active requests without triggering device D2H."""
    if working is None or scratch is None or batch_size <= 0:
        return
    for name, src in (("working", working), ("scratch", scratch)):
        if isinstance(src, torch.Tensor) and src.device.type != "cpu":
            raise TypeError(f"GLM-5.3-Flash host KDA {name} slot mirror must reside on CPU, got {src.device}")
    if batch_size == 1:
        # 单请求批次绝不可能存在跨请求重复 slot，快速完成长度校验避免 .tolist()/set 开销。
        for name, src in (("working", working), ("scratch", scratch)):
            n = src.numel() if isinstance(src, torch.Tensor) else len(src)
            if n < 1:
                raise ValueError(f"GLM-5.3-Flash Verify KDA host slot mirror shorter than batch_size=1 ({name}=0)")
        return
    w_vals, s_vals = _host_prefix(working, batch_size), _host_prefix(scratch, batch_size)
    if len(w_vals) < batch_size or len(s_vals) < batch_size:
        raise ValueError(
            f"GLM-5.3-Flash Verify KDA host slot mirror shorter than batch_size={batch_size} "
            f"(working={len(w_vals)}, scratch={len(s_vals)})"
        )
    seen_w: set[int] = set()
    seen_s: set[int] = set()
    for w_raw, s_raw in zip(w_vals, s_vals, strict=True):
        w, s = int(w_raw), int(s_raw)
        if 0 <= w < working_slots and 0 <= s < scratch_slots:
            if w in seen_w or s in seen_s:
                raise ValueError(
                    f"GLM-5.3-Flash Verify KDA received duplicate active slot (working={w}, scratch={s})"
                )
            seen_w.add(w)
            seen_s.add(s)


class KdaVerifyMetadataPlan:
    """Unified KDA entry metadata plan supporting both Verify (width>1) and non-MTP Decode (width=1).

    Contract (M2): the host scheduler must assign disjoint working/scratch slots to distinct active requests.
    When CPU slot mirrors are provided, ``validate_host_kda_slots`` rejects conflicts upfront;
    device-side ``_valid_rows`` and in-kernel Triton sequential deduplication serve as a zero-D2H last line of defense against cross-lane state write races.
    """

    def __init__(self, template, batch_size, width, working_slots, scratch_slots, *, decode_mode: bool = False):
        if not decode_mode and scratch_slots < batch_size:
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture("GLM-5.3-Flash Verify KDA requires at least one scratch slot per batch row")
        self.width = width
        self.working_slots = working_slots
        self.scratch_slots = scratch_slots
        self.decode_mode = decode_mode
        dev = template.device
        self.query_start = torch.arange(batch_size + 1, dtype=torch.int64, device=dev) * width
        self.accepted = torch.full((batch_size,), width, dtype=torch.int32, device=dev)
        self.prefix_zero = torch.zeros(1, dtype=torch.int32, device=dev)
        self.offsets = torch.arange(width, device=dev, dtype=torch.int32)
        self.rows = torch.arange(batch_size, device=dev)
        self.bounds_range = torch.arange(1, batch_size + 1, device=dev, dtype=torch.int32)
        self.token_order = self.rows if decode_mode else torch.arange(batch_size * width, device=dev, dtype=torch.int64)
        self.inverse_order = self.rows
        dest_slots = working_slots if decode_mode else scratch_slots
        self.slot_candidates = torch.arange(min(batch_size, dest_slots), device=dev, dtype=torch.int64)

    def _valid_rows(self, working, scratch, query):
        valid = (working >= 0) & (working < self.working_slots)
        if query is not None:
            valid = valid & (query[:1] == 0) & (query[1:] - query[:-1] == self.width)
        if not self.decode_mode:
            valid = valid & (scratch >= 0) & (scratch < self.scratch_slots)
        if self.rows.numel() > 1:
            # Match per-row valid_mask semantics (zero D2H sync): mask duplicate working (and Verify scratch) slots.
            eff_valid = valid.clone()
            for r in range(1, self.rows.numel()):
                same = working[:r] == working[r]
                if not self.decode_mode:
                    same = same | (scratch[:r] == scratch[r])
                eff_valid[r] = eff_valid[r] & ~(eff_valid[:r] & same).any()
            valid = eff_valid
        return valid

    def __call__(self, working, scratch, query):
        valid = self._valid_rows(working, scratch, query)
        order, inverse = self.token_order, self.inverse_order
        if self.decode_mode and self.rows.numel() > 1:
            # RecurrentKda accepts only a valid prefix. Pack all live requests on
            # device and undo this permutation before the next residual update.
            order = torch.argsort(torch.where(valid, self.rows, self.rows + self.rows.numel()))
            inverse = torch.argsort(order)
            working = working.index_select(0, order)
            valid = valid.index_select(0, order)
        conv_slots = torch.where(valid, working, -1).to(torch.int64)
        active_end = torch.where(valid, self.rows + 1, 0).max()
        run_rows = self.rows < active_end
        lengths = torch.where(run_rows, self.width, 0).to(torch.int32)
        bounds = torch.cat((self.prefix_zero, torch.minimum(self.bounds_range, active_end.to(torch.int32)) * self.width))
        if self.decode_mode:
            source = dest = None
            indices = working.clamp(0, self.working_slots - 1).to(torch.int32)
        else:
            source = torch.where(valid, working.clamp(0, self.working_slots - 1), 0).long()
            cand = self.slot_candidates
            scratch_i64 = scratch.long()
            used = ((cand[:, None] == scratch_i64[None, :]) & valid[None, :]).any(dim=1)
            # With at least batch_size candidates, any invalid row leaves a free slot.
            safe_slot = torch.where(used, self.scratch_slots, cand).min().clamp(max=self.scratch_slots - 1)
            dest_slot = torch.where(valid, scratch_i64.clamp(0, self.scratch_slots - 1), safe_slot)
            start = dest_slot * self.width
            dest, indices = start.long(), (start[:, None].int() + self.offsets).flatten()
        return KdaVerifyMetadata(
            self.query_start, self.accepted, conv_slots, valid, ~valid,
            lengths, bounds, source, dest, indices, order, inverse,
        )


def KdaDecodeMetadataPlan(template, batch_size, working_slots):
    """KDA metadata plan for non-MTP Decode (width=1), reusing the unified implementation."""
    return KdaVerifyMetadataPlan(template, batch_size, 1, working_slots, working_slots, decode_mode=True)


def _detach_layer_view(tensor: torch.Tensor) -> torch.Tensor:
    """Detach ``_base`` view chains on multi-layer pools while preserving zero-copy offsets and tensor identity."""
    return tensor.detach() if getattr(tensor, "_base", None) is not None else tensor


def _validate_kda_base_cache(cache, role: str):
    if getattr(cache, "replayssm_rawv", None) is not None or len(cache.conv) != 1:
        raise ValueError(f"GLM-5.3-Flash Ascend {role} requires native KDA conv and SSM state")
    conv, temporal = cache.conv[0], cache.temporal
    if (
        conv.ndim != 3 or not conv.shape[0] or conv.dtype != torch.bfloat16
        or temporal.ndim != 4 or temporal.dtype != torch.float32
        or conv.shape[0] != temporal.shape[0] or temporal.shape[-1] != temporal.shape[-2]
        or conv.shape[-1] != 3 * temporal.shape[1] * temporal.shape[2] or temporal.device != conv.device
    ):
        raise ValueError(f"GLM-5.3-Flash Ascend {role} KDA cache geometry is unsupported")
    return conv, temporal


@dataclass(frozen=True)
class AscendVerifyKDALayer:
    """Bind Verify-mode conv history, FP32 recurrent states, and speculative draft scratch buffers."""

    conv: torch.Tensor
    temporal: torch.Tensor
    temporal_scratch: torch.Tensor

    @classmethod
    def from_native_cache(cls, cache):
        scratch = getattr(cache, "intermediate_ssm", None)
        if scratch is None:
            raise ValueError("GLM-5.3-Flash Ascend Verify requires full SSM scratch")
        conv, temporal = _validate_kda_base_cache(cache, "Verify")
        if (
            scratch.ndim != 5 or not scratch.is_contiguous() or scratch.shape[2:] != temporal.shape[1:]
            or not scratch.shape[0] or not scratch.shape[1] or conv.shape[1] != scratch.shape[1] + 2
            or scratch.dtype != temporal.dtype or scratch.device != conv.device
        ):
            raise ValueError("GLM-5.3-Flash Ascend Verify cache geometry is unsupported")
        return cls(_detach_layer_view(conv), _detach_layer_view(temporal), _detach_layer_view(scratch))


@dataclass(frozen=True)
class AscendDecodeKDALayer:
    """Bind non-MTP Decode conv history and FP32 recurrent state pools (no scratch buffer)."""

    conv: torch.Tensor
    temporal: torch.Tensor

    @classmethod
    def from_native_cache(cls, cache):
        conv, temporal = _validate_kda_base_cache(cache, "Decode")
        if conv.shape[1] < 3:
            raise ValueError("GLM-5.3-Flash Ascend Decode KDA cache geometry is unsupported")
        return cls(_detach_layer_view(conv), _detach_layer_view(temporal))


FP8 = torch.float8_e4m3fn


class WrittenKV(NamedTuple):
    """Carry an in-place written KV cache output so attention and subsequent draft steps keep SSA dependencies."""

    cache: torch.Tensor


def dynamic_quant_128(x):
    import torch_npu

    return torch_npu.npu_dynamic_quant(x.reshape(-1, 128), dst_type=FP8)


def masked_write(table, rows, mask, values, *, protect_zero=False):
    # Reference and eager execution only. Deduplicate target rows before scatter so invalid rows cannot overwrite valid ones.
    rows = rows.long().flatten()
    valid = mask.flatten().bool() & (rows >= int(protect_zero)) & (rows < table.shape[0])
    order = torch.arange(rows.numel(), device=rows.device)
    later = (rows[:, None] == rows[None, :]) & valid[None, :] & (order[:, None] < order[None, :])
    keep = valid & ~later.any(dim=1)
    dest, src = (t.view(torch.uint8) for t in (table, values)) if table.dtype == FP8 else (table, values)
    dest.index_copy_(0, rows[keep], src[keep])
    return table


def write_fp8_kv(capture, kv, slots, mask, update):
    count = slots.numel()
    if (
        mask is None or mask.numel() != count or mask.dtype not in (torch.bool, torch.uint8)
        or slots.dtype not in (torch.int32, torch.int64) or update.dtype != torch.bfloat16
        or update.numel() != count * 512 or kv.dtype != FP8 or kv.shape[-1] != 528
    ):
        raise ValueError("invalid FP8 KV write buffers or mask")
    from bladert.graph.capture import UnsupportedNativeCapture
    from sgl_npu_mega.operators.ascendc.dsa_masked_scatter import pack_scatter_rope0

    if capture is None:
        raise UnsupportedNativeCapture("GLM-5.3-Flash FP8 KV write requires active static capture")
    table = kv.view(-1, 528)
    latent, scale = dynamic_quant_128(update)
    written = pack_scatter_rope0(capture, table, slots, mask, latent.view(-1, 512), scale.view(-1, 4))
    if written is None:
        raise UnsupportedNativeCapture("GLM-5.3-Flash FP8 KV capture requires pack_scatter_dsa_fp8_rope0")
    return written.view_as(kv)


def write_bf16_masked_kv(capture, table_2d, slots, mask, update_2d, *, context: str):
    """Write BF16 KV slots in a static graph with protect_zero=True; decline capture to fall back to Native if the kernel is unavailable."""
    from .glm53_flash_ops import try_record_dsa_masked_scatter

    written = try_record_dsa_masked_scatter(capture, table_2d, slots, mask, update_2d, protect_zero=True)
    if written is None:
        from bladert.graph.capture import UnsupportedNativeCapture

        raise UnsupportedNativeCapture(f"{context} requires dsa_masked_scatter with protect_zero")
    return written


_SPLIT_KV_CONSTS: dict[tuple[object, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def clear_split_kv_consts() -> None:
    """Clear the module-level Split-KV constant device tensor cache during backend cleanup."""
    _SPLIT_KV_CONSTS.clear()


def _split_kv_consts(device, rows: int, heads: int, parts: int) -> tuple[torch.Tensor, torch.Tensor]:
    from .glm53_flash_session import record_captured_constant

    key = (device, rows, heads, parts)
    cached = _SPLIT_KV_CONSTS.get(key)
    if cached is None:
        from torch.utils._mode_utils import no_dispatch

        with no_dispatch():
            q_ends = torch.arange(1, parts + 1, dtype=torch.int32, device=device) * rows
            zrope = torch.zeros((parts * rows, heads, 64), dtype=torch.bfloat16, device=device)
        cached = (q_ends, zrope)
        _SPLIT_KV_CONSTS[key] = cached
    record_captured_constant(*cached)
    return cached


def split_kv_parts_for_rows(rows: int) -> int:
    """Model-side Split-KV partitioning policy: pick virtual split count from 32-AIC waves and workspace budget (supports 1..8 rows for MTP=1..7)."""
    if rows in (1, 2):
        return 8
    if rows in (3, 4, 7, 8):
        return 4
    if rows in (5, 6):
        return 5
    return 1


def fp8_sparse_mla(capture, query, kv, indices, pages, ends, lengths, *, scale, zero_rope=None, split_meta_cache=None, preload_weights=False):
    packed = kv.view(torch.uint8)
    if capture is not None:
        from sgl_npu_mega.operators.native.sgl_sparse_flash_attention import sgl_sparse_flash_attention_fp8_rope0

        if (query.device.type == "npu" and query.ndim == 3 and pages.ndim == 2
                and pages.size(0) == 1 and ends.shape == (1,) and lengths.shape == (1,)):
            parts = split_kv_parts_for_rows(int(query.size(0)))
            if parts >= 2:
                from sgl_npu_mega.operators.ascendc.split_kv_attention import attention_lse_merge, try_split_kv_prepare

                # Resolve the native SFA contract before emitting split_kv_prepare so an unsupported vendor build never leaves orphan nodes in the graph.
                sfa_lse = sgl_sparse_flash_attention_fp8_rope0(return_softmax_lse=True)
                cache_key = (id(indices), id(pages), id(lengths), parts)
                cached_meta = None
                if split_meta_cache is not None and (entry := split_meta_cache.get(cache_key)) is not None:
                    c_idx, c_pages, c_lens, c_meta = entry
                    if c_idx is indices and c_pages is pages and c_lens is lengths:
                        cached_meta = c_meta
                prepared = try_split_kv_prepare(
                    capture, query, indices, pages, lengths, parts=parts, cached_meta=cached_meta,
                )
                if prepared is not None:
                    q_rep, idx_sp, pages_sp, kv_l_sp, merge_blocks = prepared
                    if split_meta_cache is not None and cached_meta is None:
                        split_meta_cache[cache_key] = (indices, pages, lengths, (idx_sp, pages_sp, kv_l_sp))
                    q_ends_const, zrope_const = _split_kv_consts(query.device, int(query.size(0)), int(query.size(1)), parts)
                    partial_out, s_max, s_sum = sfa_lse.capture_inputs(
                        capture, (q_rep, packed, packed, idx_sp, pages_sp, q_ends_const, kv_l_sp, zrope_const),
                        attributes={"scale_value": scale},
                    )
                    return attention_lse_merge(
                        partial_out, s_max, s_sum, rows=int(query.size(0)), parts=parts, blocks=merge_blocks,
                        preload_weights=preload_weights,
                    )

        return sgl_sparse_flash_attention_fp8_rope0().capture_inputs(
            capture, (query, packed, packed, indices, pages, ends, lengths, zero_rope),
            attributes={"scale_value": scale},
        )[0]
    if query.device.type != "npu":
        from bladert.graph.capture import UnsupportedNativeCapture

        raise UnsupportedNativeCapture("fp8_sparse_mla requires NPU execution")
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    return kv_quant_sparse_flash_attention(
        query, query.new_empty((*query.shape[:-1], 0)), packed, indices, pages, ends, lengths, scale,
        return_softmax_lse=False,
    )[0]


# --- KPool read/write plans and indexer capture ops ---




class KPoolReadState(NamedTuple):
    ends: torch.Tensor
    lengths: torch.Tensor
    tails: torch.Tensor
    pages: torch.Tensor
    keep_history: torch.Tensor
    replacement: torch.Tensor


def prepare_glm53_flash_kpool_read(positions, ends, lengths, tails, pages, row_ids, columns, *, topk, pool_size, out=None):
    rows = positions.numel()
    valid = (row_ids < ends[-1])[:, None]
    visible = (torch.where(valid[:, 0], positions, 0).long() + 1)[:, None]
    tail_start = (visible // pool_size) * pool_size
    history = tail_start.clamp_max(topk)
    tail_col = columns - history
    keep_tail = valid & (tail_col >= 0) & (tail_col < visible - tail_start)
    if out is not None:
        out.ends[:-1].copy_(ends)
        torch.clamp_min(lengths, 1, out=out.lengths[:-1])
        out.tails[:-1].copy_(tails)
        out.pages[:-1].copy_(pages)
        torch.logical_and(valid, columns < history, out=out.keep_history)
        torch.add((tail_start - history).int(), columns, out=out.replacement)
        out.replacement.masked_fill_(~keep_tail, -1)
        return out
    return KPoolReadState(
        torch.cat((ends, ends.new_full((1,), rows + 1))),
        torch.cat((lengths.clamp_min(1), lengths.new_ones(1))),
        torch.cat((tails, tails.new_zeros(1))),
        torch.cat((pages, pages.new_zeros((1, pages.shape[1])))),
        valid & (columns < history),
        torch.where(keep_tail, tail_start + tail_col, -1).int(),
    )


def _require_kpool(cond: bool, msg: str) -> None:
    if not cond:
        from bladert.graph.capture import UnsupportedNativeCapture

        raise UnsupportedNativeCapture(msg)


class KPoolReadBinding:
    """Maintain fixed-address KPool read sentinels, history masks, and causal tails per Verify/Decode bucket."""

    def __init__(self, metadata, positions, *, batch, topk, pool_size):
        self.batch, self.rows, self.topk, self.pool_size = batch, positions.numel(), topk, pool_size
        dev = positions.device
        self.row_ids = torch.arange(self.rows, device=dev)
        self.columns = torch.arange(topk + pool_size - 1, dtype=torch.int32, device=dev)
        self.query_zero = torch.zeros((1, 4096), dtype=torch.bfloat16, device=dev)
        self.weights_zero = torch.zeros((1, 32), dtype=torch.bfloat16, device=dev)
        self.state = self._prepare(positions, self._validate_inputs(metadata, positions))

    def _validate_inputs(self, metadata, positions, *, out=None):
        ends, lengths, tails, pages = (getattr(metadata, n, None) for n in ("pool_query_ends", "pool_key_lens", "pool_tail_lens", "pool_page_table"))
        _require_kpool(
            getattr(metadata, "cp_read_metadata", None) is None and getattr(metadata, "cp_query_num_tokens", None) is None
            and positions.shape == (self.rows,) and positions.dtype in (torch.int32, torch.int64)
            and all(isinstance(t, torch.Tensor) and t.device == positions.device and t.dtype == torch.int64 and t.shape == (self.batch,) for t in (ends, lengths, tails))
            and isinstance(pages, torch.Tensor) and pages.device == positions.device
            and pages.dtype == torch.int32 and pages.ndim == 2 and pages.shape[0] == self.batch and bool(pages.shape[1])
            and (out is None or pages.shape[1] == out.pages.shape[1]),
            "GLM-5.3-Flash KPool read metadata does not match bucket",
        )
        return ends, lengths, tails, pages

    def _prepare(self, positions, inputs, *, out=None):
        return prepare_glm53_flash_kpool_read(positions, *inputs, self.row_ids, self.columns, topk=self.topk, pool_size=self.pool_size, out=out)

    @property
    def roots(self):
        return (*self.state, self.query_zero, self.weights_zero)

    def refresh(self, metadata, positions, *, live_tokens=None):
        inputs = self._validate_inputs(metadata, positions, out=self.state)
        if live_tokens is not None:
            inputs = (torch.minimum(inputs[0], live_tokens), *inputs[1:])
        self._prepare(positions, inputs, out=self.state)


class KPoolVerifyVectorizedBuffers(NamedTuple):
    tail_rows: torch.Tensor
    pool_rows: torch.Tensor
    active: torch.Tensor
    cache_rows: torch.Tensor
    completed: torch.Tensor


def _alloc_vectorized_kpool_buffers(batch: int, width: int, pool_size: int, cand_pools: int, dev) -> KPoolVerifyVectorizedBuffers:
    return KPoolVerifyVectorizedBuffers(
        torch.empty((batch * width,), dtype=torch.int64, device=dev),
        torch.empty((pool_size * batch * cand_pools,), dtype=torch.int64, device=dev),
        torch.empty((batch * width, 1), dtype=torch.bool, device=dev),
        torch.empty((batch * cand_pools,), dtype=torch.int64, device=dev),
        torch.empty((batch * cand_pools, 1), dtype=torch.bool, device=dev),
    )


def _safe_inactive_slot(indices_1d, valid_1d, cand):
    return (~((cand[:, None] == indices_1d[None, :]) & valid_1d[None, :]).any(dim=1)).to(torch.int64).argmax()


class _KPoolWriteBindingBase:
    """KPool Decode/Verify 固定地址向量化写绑定公共基类。"""

    def _init_write_buffers(self, dev, *, batch: int, width: int, pool_size: int, cand_pools: int,
                            request_slots: int, cache_slots: int) -> None:
        self.batch, self.width, self.pool_size, self.cand_pools = batch, width, pool_size, cand_pools
        self.request_slots, self.cache_slots = request_slots, cache_slots
        self._req_cand = torch.arange(batch + 1, device=dev, dtype=torch.int64)
        self._cache_cand = torch.arange(batch * cand_pools + 1, device=dev, dtype=torch.int64)
        self.vectorized_buffers = _alloc_vectorized_kpool_buffers(batch, width, pool_size, cand_pools, dev)
        self._capture_cache_rows: torch.Tensor | None = None

    def bind_capture_cache_rows(self):
        """Point every masked scatter lane at borrowed KPool pages during capture and warmup."""
        if self._capture_cache_rows is not None:
            self.vectorized_buffers.cache_rows.copy_(self._capture_cache_rows)

    @property
    def roots(self):
        return tuple(self.vectorized_buffers)

    def triton_args(self):
        return tuple(self.vectorized_buffers)

    def _commit_write_buffers(self, tail_rows, pool_rows, active, cache_raw, completed) -> None:
        self._capture_cache_rows = cache_raw
        vb = self.vectorized_buffers
        vb.tail_rows.copy_(tail_rows)
        vb.pool_rows.copy_(pool_rows)
        vb.active.copy_(active)
        vb.cache_rows.copy_(torch.where(completed, cache_raw, _safe_inactive_slot(cache_raw, completed, self._cache_cand)))
        vb.completed.copy_(completed[:, None])


class KPoolDecodeBinding(_KPoolWriteBindingBase):
    """Maintain fixed-address vectorized KPool write metadata for a non-MTP Decode bucket (width=1, cand_pools=1)."""

    def __init__(self, pages, requests, positions, lengths, output_slots, *, batch, pool_size, request_slots, tail_size, cache_pages):
        self.tail_size, self.cache_pages = tail_size, cache_pages
        cache_slots = cache_pages * 128
        _require_kpool(
            pool_size == 4 and tail_size >= 4 and cache_pages > 0
            and request_slots > batch and cache_slots > batch,
            "GLM-5.3-Flash Decode KPool requires valid pool geometry and spare request/cache slots",
        )
        dev = output_slots.device
        self._init_write_buffers(dev, batch=batch, width=1, pool_size=pool_size, cand_pools=1,
                                 request_slots=request_slots, cache_slots=cache_slots)
        self.history_offsets = torch.arange(-(pool_size - 1), 1, dtype=torch.int64, device=dev)
        self.refresh(pages, requests, positions, lengths, output_slots)

    def refresh(self, pages, requests, positions, lengths, output_slots):
        _require_kpool(
            isinstance(pages, torch.Tensor) and pages.ndim == 2 and pages.shape[0] == self.batch
            and bool(pages.shape[1]) and pages.dtype in (torch.int32, torch.int64) and pages.device == output_slots.device
            and all(isinstance(t, torch.Tensor) and t.shape == (self.batch,) and t.device == output_slots.device and t.dtype in (torch.int32, torch.int64)
                    for t in (requests, positions, lengths, output_slots)),
            "GLM-5.3-Flash KPool Decode write metadata does not match bucket",
        )
        pos = positions.long().clamp_min(0)
        req_raw = requests.long()
        live = (req_raw >= 0) & (req_raw < self.request_slots) & (positions >= 0) & (positions < lengths) & (output_slots > 0)
        req_c = req_raw.clamp(0, self.request_slots - 1)
        ring_base = torch.where(live, req_c, _safe_inactive_slot(req_c, live, self._req_cand)) * self.tail_size
        hist_off = (pos[:, None] + self.history_offsets) % self.tail_size
        pool = pos // 4
        page_col = (pool // 128) * 4
        token_page = pages.gather(1, page_col.clamp_max(pages.shape[1] - 1)[:, None]).squeeze(1).long()
        page = token_page // 4
        cache_raw = page.clamp(0, self.cache_pages - 1) * 128 + (pool % 128)
        comp = live & ((pos % 4) == 3) & (page_col < pages.shape[1]) & (token_page >= 0) & (page < self.cache_pages)
        self._commit_write_buffers(
            ring_base + hist_off[:, -1],
            (ring_base[:, None] + hist_off).transpose(0, 1).reshape(-1),
            live[:, None], cache_raw, comp,
        )


class KPoolVerifyBinding(_KPoolWriteBindingBase):
    """Maintain fixed-address vectorized KPool write buffers for a Verify bucket."""

    def __init__(self, plan, output_slots, *, batch, width, pool_size, request_slots, cache_slots):
        cand_pools, dev = (width + pool_size - 1) // pool_size, output_slots.device
        _require_kpool(request_slots > batch and cache_slots > batch * cand_pools,
                       "GLM-5.3-Flash Verify KPool requires spare request and cache slots")
        self._init_write_buffers(dev, batch=batch, width=width, pool_size=pool_size, cand_pools=cand_pools,
                                 request_slots=request_slots, cache_slots=cache_slots)
        self.offsets = tuple(torch.arange(n, device=dev) for n in (width, cand_pools, pool_size))
        self.refresh(plan, output_slots)

    def _validate_inputs(self, plan, output_slots):
        width = getattr(plan, "num_draft_tokens", None)
        _require_kpool(
            isinstance(width, int) and width == self.width and plan.write_loc.shape == (self.batch, self.cand_pools)
            and output_slots.shape == (self.batch * self.width,),
            "GLM-5.3-Flash KPool write plan does not match Verify bucket",
        )
        vectors = (plan.req, plan.write_start, plan.tail_logical_start, *(t for t in (plan.effective_n_per_batch,) if t is not None))
        _require_kpool(
            all(t.ndim == 1 and t.numel() >= self.batch for t in vectors)
            and all(t.device == output_slots.device and t.dtype in (torch.int32, torch.int64) for t in (*vectors, plan.write_loc, output_slots)),
            "GLM-5.3-Flash KPool write plan has incompatible metadata tensors",
        )

    def refresh(self, plan, output_slots):
        self._validate_inputs(plan, output_slots)
        batch, width, pool_size, cand_pools = self.batch, self.width, self.pool_size, self.cand_pools
        tail_size = width + pool_size
        req_raw = plan.req[:batch].long()
        active_1d = (output_slots[:batch * width:width] > 0) & (req_raw >= 0) & (req_raw < self.request_slots)
        req_c = req_raw.clamp(0, self.request_slots - 1)
        safe_base = torch.where(active_1d, req_c, _safe_inactive_slot(req_c, active_1d, self._req_cand)) * tail_size
        start, tail_start = plan.write_start[:batch].long(), plan.tail_logical_start[:batch].long()
        token_off, pool_off, row_off = self.offsets
        tail_idx = (start[:, None] + token_off) % tail_size
        pool_idx = ((tail_start[:, None] + pool_off * pool_size)[:, None, :] + row_off[:, None]) % tail_size
        eff_n = plan.effective_n_per_batch
        effective = width if eff_n is None else eff_n[:batch].long().clamp(0, width)
        closed = ((start + effective) // pool_size - start // pool_size).clamp(0, cand_pools)
        write_loc = plan.write_loc
        cache_raw = write_loc.long().clamp(0, self.cache_slots - 1).reshape(-1)
        comp_flat = (active_1d[:, None] & (pool_off < closed[:, None]) & (write_loc >= 0) & (write_loc < self.cache_slots)).reshape(-1)
        active_tok = (
            active_1d[:, None].expand(-1, width)
            if eff_n is None
            else (active_1d[:, None] & (token_off[None, :] < effective[:, None]))
        )
        self._commit_write_buffers(
            (safe_base[:, None] + tail_idx).reshape(-1),
            (safe_base[:, None, None] + pool_idx).permute(1, 0, 2).reshape(-1),
            active_tok.reshape(batch * width, 1), cache_raw, comp_flat,
        )


def _tree_reduce(items, op):
    level = list(items)
    while len(level) > 1:
        level = [op(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)] + ([level[-1]] if len(level) % 2 else [])
    return level[0]


def _kpool_softmax_ops(capture):
    if capture is None:
        return (lambda v, to_fp32: v.float() if to_fp32 else v.bfloat16(), torch.add, torch.sub, torch.mul,
                torch.div, torch.maximum, torch.exp, lambda t, start, count: t[start:start + count])
    from .glm53_flash_ops import (
        record_glm53_flash_kpool_binary,
        record_glm53_flash_kpool_cast,
        record_glm53_flash_kpool_exp,
        slice_glm53_flash_kpool_rows,
    )

    return (
        partial(record_glm53_flash_kpool_cast, capture),
        *(partial(record_glm53_flash_kpool_binary, capture, n) for n in ("Add", "Sub", "Mul", "Div", "Maximum")),
        partial(record_glm53_flash_kpool_exp, capture),
        partial(slice_glm53_flash_kpool_rows, capture),
    )


def _reduce_kpool_fp32(k_rows, s_rows, ape, ops, ape_rows):
    cast, add, sub, mul, div, maximum, exp, row_slice = ops
    rows = len(k_rows)
    ape_parts = ape_rows if ape_rows is not None else [row_slice(ape, r, 1) for r in range(rows)]
    shifted = [add(s_rows[r], ape_parts[r]) for r in range(rows)]
    peak = _tree_reduce(shifted, maximum)
    weights = [exp(sub(s, peak)) for s in shifted]
    return cast(div(_tree_reduce([mul(k_rows[r], weights[r]) for r in range(rows)], add), _tree_reduce(weights, add)), to_fp32=False)


def _pool_glm53_flash_fp32_online(keys, scores, ape, *, capture=None, ape_rows=None):
    rows, count, _ = scores.shape
    ops = _kpool_softmax_ops(capture)
    cast, row_slice = ops[0], ops[-1]
    kf, sf = (cast(t.flatten(0, 1), to_fp32=True) for t in (keys, scores))
    k_rows, s_rows = ([row_slice(t, r * count, count) for r in range(rows)] for t in (kf, sf))
    return _reduce_kpool_fp32(k_rows, s_rows, ape, ops, ape_rows)


def _write_ops(capture):
    if capture is None:
        return (lambda t, r: t.index_select(0, r)), _update_rows
    from .glm53_flash_ops import gather_glm53_flash_kpool_rows, update_glm53_flash_kpool_rows

    return partial(gather_glm53_flash_kpool_rows, capture), partial(update_glm53_flash_kpool_rows, capture)


def _update_rows(table, rows, valid, values, *, previous=None):
    return table.index_copy_(0, rows, torch.where(valid, values, table.index_select(0, rows) if previous is None else previous))


def apply_glm53_flash_kpool_write(index, key, score, tail_key, tail_score, ape, kpool, *, capture=None, ape_rows=None,
                                 index_scale=None, hadamard=None):
    """Write Verify or non-MTP Decode KPool rows using fixed-address vectorized buffers."""
    vb = getattr(kpool, "vectorized_buffers", None)
    _require_kpool(vb is not None, "GLM-5.3-Flash KPool capture requires vectorized_buffers")
    batch, width, pool_size, cand_pools = kpool.batch, kpool.width, kpool.pool_size, kpool.cand_pools
    cols, index_shape = key.shape[-1], index.shape
    index, tail_key, tail_score = index.view(-1, cols), tail_key.view(-1, cols), tail_score.view(-1, cols)
    key_2d, score_2d = key.view(batch * width, cols), score.view(batch * width, cols)
    if index.dtype == FP8:
        from bladert.graph.capture import UnsupportedNativeCapture
        from sgl_npu_mega.operators.ascendc.dsa_masked_scatter import try_kpool_write_fused

        if not (capture is not None and index_scale is not None and hadamard is not None and pool_size == 4 and cols == 128
                and ape.shape == (4, 128) and ape.dtype == torch.float32
                and ape.is_contiguous() and index_scale.is_contiguous()):
            raise UnsupportedNativeCapture("FP8 KPool write inputs do not match fused kernel contract")
        fused = try_kpool_write_fused(
            capture, index, index_scale.view(-1, 1), tail_key, tail_score, key_2d, score_2d, ape,
            vb.tail_rows, vb.active, vb.pool_rows, vb.cache_rows, vb.completed,
        )
        if fused is None:
            raise UnsupportedNativeCapture("FP8 KPool write requires dsa_kpool_write_fused AscendC kernel")
        return fused[0].view(index_shape), fused[1].view_as(index_scale)
    gather, update = _write_ops(capture)
    # Inactive rows may point into another request's tail ring in the shared pool.
    tail_key = update(tail_key, vb.tail_rows, vb.active, key_2d)
    tail_score = update(tail_score, vb.tail_rows, vb.active, score_2d)
    shape = (pool_size, batch * cand_pools, cols)
    keys, scores = gather(tail_key, vb.pool_rows).view(shape), gather(tail_score, vb.pool_rows).view(shape)
    pooled = _pool_glm53_flash_fp32_online(keys, scores, ape, capture=capture, ape_rows=ape_rows)
    return update(index, vb.cache_rows, vb.completed, pooled).view(index_shape)


def add_glm53_flash_indexer_capture_ops(operators):
    """Add the KPool indexer projection limits ahead of generic MatMul."""
    from .glm53_flash_ops import Glm53FlashDraftIndexerQueryMatMul, Glm53FlashDraftIndexerSmallMatMul

    for name in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype"):
        operators[name] = [Glm53FlashDraftIndexerQueryMatMul, *Glm53FlashDraftIndexerSmallMatMul, *operators[name]]


UNSUPPORTED_DSA_HOST_FLAGS = (
    "use_sliding_window_kv_pool", "is_hybrid_swa", "prefill_aware_swa", "ring_swa",
    "dense_mla_dcp_target", "dsa_dcp_target",
    "use_flash_mla", "use_paged_mtp", "use_quant_flash_attn", "use_flash_attn",
)


def is_stream_capturing() -> bool:
    """Return whether the active NPU stream is currently capturing a graph."""
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    return bool(probe is not None and probe())


def host_dsa_flags_compatible(attn) -> bool:
    """Return ``True`` when the host attention backend enables no unsupported DSA metadata branches."""
    for flag in UNSUPPORTED_DSA_HOST_FLAGS:
        if getattr(attn, flag, False):
            return False
    return True


def parse_out_graph_args(args, kwargs):
    """Parse positional/keyword ``init_forward_metadata_out_graph(forward_batch, in_capture=False)`` arguments."""
    if len(args) == 1 and not kwargs:
        return args[0], False
    if len(args) == 2 and not kwargs:
        return args[0], bool(args[1])
    if len(args) == 1 and set(kwargs) == {"in_capture"}:
        return args[0], bool(kwargs["in_capture"])
    if not args and set(kwargs) <= {"forward_batch", "in_capture"} and "forward_batch" in kwargs:
        return kwargs["forward_batch"], bool(kwargs.get("in_capture", False))
    return None, True


def validate_dsa_out_graph_md(full, fb, bs: int, *, add_width_to_max_len: bool, forbid_effective_n: bool, layout_cache):
    """Validate each live batch. Only the layout, page capacity and pointer alias checks are reusable."""
    md = getattr(full, "graph_metadata", None)
    md = md.get(bs) if isinstance(md, dict) else None
    plan = getattr(md, "kpool_write_plan", None)
    req_to_token = getattr(getattr(full, "req_to_token_pool", None), "req_to_token", None)
    host_req_to_token = getattr(full, "req_to_token", None)
    if req_to_token is None:
        req_to_token = host_req_to_token
    elif host_req_to_token is not None and host_req_to_token is not req_to_token:
        return None
    page_size, ratio = getattr(full, "page_size", 0), getattr(full, "dsa_index_kpool", 0)
    width = getattr(full, "speculative_num_draft_tokens", 0)
    idx_page = getattr(getattr(full, "token_to_kv_pool", None), "index_page_size", 0)
    fb_req, fb_seq, seq_cpu = getattr(fb, "req_pool_indices", None), getattr(fb, "seq_lens", None), getattr(fb, "seq_lens_cpu", None)
    if (
        md is None or plan is None or not getattr(full, "needs_cpu_seq_lens", True)
        or not (isinstance(page_size, int) and page_size > 0 and ratio in (2, 4, 8, 16))
        or not (isinstance(width, int) and 1 <= width <= 8 and getattr(plan, "num_draft_tokens", None) == width)
        or not (isinstance(idx_page, int) and idx_page > 0)
        or not isinstance(seq_cpu, torch.Tensor) or seq_cpu.device.type != "cpu" or seq_cpu.numel() < bs
        or getattr(md, "cp_read_metadata", None) is not None or getattr(md, "cp_query_num_tokens", None) is not None
        or (forbid_effective_n and getattr(plan, "effective_n_per_batch", None) is not None)
        or getattr(plan, "pool_seqlens_per_q", None) is not None or getattr(plan, "seqlens_per_q", None) is not None
        or getattr(plan, "pool_context_lens_per_req", None) is not None
        or getattr(plan, "pool_schedule_metadata", None) is not None or getattr(plan, "pool_topk_v2_plan", None) is not None
    ):
        return None
    bt, rpt, ppt = getattr(md, "block_tables", None), getattr(md, "real_page_table", None), getattr(md, "pool_page_table", None)
    req_tensors = (
        req_to_token, fb_req, fb_seq, bt, getattr(md, "seq_lens", None), getattr(md, "cache_lens_int32", None),
        rpt, getattr(md, "pool_query_ends", None), getattr(md, "pool_key_lens", None), getattr(md, "pool_tail_lens", None),
        ppt, getattr(plan, "req", None), getattr(plan, "write_start", None),
        getattr(plan, "tail_logical_start", None), getattr(plan, "write_loc", None),
    )
    cached = layout_cache.get(bs)
    if cached is not None and cached[0] == page_size and cached[1].check_many(req_tensors) == 1:
        _, _, capacity, can_defer = cached
    else:
        if (
            any(not isinstance(t, torch.Tensor) or t.device.type != "npu" for t in req_tensors)
            or req_to_token.ndim != 2 or bt.ndim != 2 or rpt.ndim != 2 or ppt.ndim != 2
        ):
            return None
        req_pages = (int(req_to_token.shape[1]) + page_size - 1) // page_size
        capacity = min(int(bt.shape[1]), int(rpt.shape[1]), req_pages)
        can_defer = (
            fb_seq.data_ptr() not in (md.seq_lens.data_ptr(), md.cache_lens_int32.data_ptr(),
                                      plan.write_start.data_ptr(), plan.tail_logical_start.data_ptr())
            and fb_req.data_ptr() != plan.req.data_ptr()
            and rpt.data_ptr() not in (bt.data_ptr(), ppt.data_ptr(), req_to_token.data_ptr())
        )
        # A miss may be a transient batch. Keep the admitted layout until the adapter is detached.
        if cached is None and (guard := make_tensor_layout_guard(req_tensors)) is not None:
            layout_cache[bs] = (page_size, guard, capacity, can_defer)
    max_len = int(max(_host_prefix(seq_cpu, bs))) + (width if add_width_to_max_len else 0)
    if max_len < 1:
        return None
    max_seq_pages = (max_len + page_size - 1) // page_size
    if max_seq_pages <= 0 or max_seq_pages > capacity:
        return None
    return md, plan, req_to_token, fb_req, fb_seq, req_tensors, page_size, ratio, width, idx_page, max_seq_pages, can_defer
