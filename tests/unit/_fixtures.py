"""Shared ServerArgs-like config and lightweight module-patching helpers for unit tests."""

import importlib
import importlib.util
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch


def require_modules(*names: str) -> None:
    """Skip the current unit test when optional NPU/SGLang dependencies are absent."""
    missing = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            missing.append(f"{name} ({type(exc).__name__})")
    if missing:
        raise unittest.SkipTest("requires " + ", ".join(missing))


@contextmanager
def patch_modules(stubs: dict[str, object]):
    """Install fake parent packages alongside dotted module stubs in ``sys.modules``."""
    installed = dict(stubs)
    for name in tuple(stubs):
        parts = name.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            if parent not in installed and parent not in sys.modules:
                pkg = ModuleType(parent)
                pkg.__path__ = []
                installed[parent] = pkg
    with patch.dict(sys.modules, installed):
        yield


@contextmanager
def ascendc_module(name: str):
    """Import an AscendC Python wrapper with lightweight bladert stubs when bladert is absent."""
    full = f"sgl_npu_mega.operators.ascendc.{name}"
    if importlib.util.find_spec("bladert") is not None:
        yield importlib.import_module(full)
        return
    ops = NS(
        AscendCOp=object,
        CaptureResult=NS,
        KernelType=NS(AscendC_VEC=1, AscendC_MIX=2, AscendC_CUBE=3),
        OpType=NS(register=str),
        register=lambda *_a, **_kw: (lambda cls: cls),
    )
    repo_root = Path(__file__).resolve().parents[2]
    ascendc_dir = repo_root / "sgl_npu_mega" / "operators" / "ascendc"
    ascendc_pkg = ModuleType("sgl_npu_mega.operators.ascendc")
    ascendc_pkg.__path__ = [str(ascendc_dir)]
    stubs = {
        "bladert.graph.ops": ops,
        "torch_npu": NS(),
        "sgl_npu_mega.operators.ascendc": ascendc_pkg,
        "sgl_npu_mega.operators.ascendc._payload": NS(
            ASCENDC_OPS=None, has_kernels=lambda *_: False, has_kernels_or_warn=lambda *_, **__: False,
        ),
        "sgl_npu_mega.operators.ascendc.pack_scatter_dsa_c8_kv": NS(),
    }
    prev = sys.modules.pop(full, None)
    try:
        with patch_modules(stubs):
            yield importlib.import_module(full)
    finally:
        sys.modules.pop(full, None)
        if prev is not None:
            sys.modules[full] = prev


def make_server_cfg(**overrides):
    base = dict(
        device="npu",
        enable_npu_megakernel=True,
        max_running_requests=1,
        page_size=128,
        kv_cache_dtype="fp8_e4m3",
        disaggregation_mode="null",
        disable_overlap_schedule=False,
        attn_dp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        attn_cp_size=1,
        moe_dp_size=1,
        dcp_size=1,
        tp_size=8,
        enable_return_routed_experts=False,
        enable_return_indexer_topk=False,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        enable_lora=False,
        enable_two_batch_overlap=False,
        speculative_adaptive=False,
        enable_multi_layer_eagle=False,
        speculative_use_rejection_sampling=False,
        return_hidden_states_mode=None,
        speculative_algorithm=None,
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=None,
        cuda_graph_config=NS(decode=NS(backend="full")),
        _model_config=NS(hf_config=NS(architectures=["GlmMoeDsaForCausalLM"])),
    )
    base.update(overrides)
    return NS(**base)


def _tensor_spec(tensor):
    if tensor is None:
        return None
    return (
        tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()),
        tensor.dtype, tensor.device, tensor.storage_offset(),
    )


def _tensor_spec_matches(tensor, spec) -> bool:
    if spec is None:
        return tensor is None
    return tensor is not None and _tensor_spec(tensor) == spec


class FakeAttrGuard:
    """CPU-side stand-in for C++ TensorAttrGuard in unit tests."""

    def __init__(self, entries):
        self.expected = [(idx, name, _tensor_spec(t)) for idx, name, t in entries]
        self.owners = None

    def check_tuple(self, owners) -> int:
        self.owners = owners
        return int(all(_tensor_spec_matches(getattr(owners[i], a, None), s) for i, a, s in self.expected))


def make_layout_guard(tensors, *, on_check=None):
    """CPU-side stand-in for C++ TensorLayoutGuard supporting check_layout/check_many/check_bound."""
    specs = tuple(_tensor_spec(t) for t in tensors)
    shapes = tuple((t.shape, t.stride(), t.dtype, t.device) for t in tensors)
    storages = tuple(t.untyped_storage() for t in tensors)

    def check_many(live) -> int:
        if on_check is not None:
            on_check(live)
        return int(len(live) == len(specs) and all(_tensor_spec_matches(t, s) for t, s in zip(live, specs, strict=True)))

    def check_bound(live, refs) -> int:
        return int(all(
            t is ref and _tensor_spec_matches(t, s) and t.untyped_storage() is st
            for t, ref, s, st in zip(live, refs, specs, storages, strict=True)
        ))

    def check_layout(live) -> bool:
        return tuple((t.shape, t.stride(), t.dtype, t.device) for t in live) == shapes

    return NS(check_many=check_many, check_bound=check_bound, check_layout=check_layout)


def make_flash_draft_batch(bs: int, steps: int = 5, *, padding: int = 0, hidden_size: int = 4096, carry_w: int = 2051, **overrides):
    """Construct a minimal GLM-5.3-Flash draft ForwardBatch stub."""
    import torch

    base = dict(
        batch_size=bs, num_padding=padding, attn_cp_metadata=None, out_cache_loc_is_physical=True,
        forward_mode=NS(is_decode=lambda: True, is_idle=lambda: False),
        positions=torch.arange(bs, dtype=torch.int64),
        out_cache_loc=torch.arange(bs * steps, dtype=torch.int64),
        req_pool_indices=torch.arange(bs, dtype=torch.int32),
        seq_lens=torch.full((bs,), 16, dtype=torch.int32),
        seq_lens_cpu=[16] * bs,
        spec_info=NS(
            topk_index=torch.zeros(bs, 1, dtype=torch.int64),
            hidden_states=torch.zeros(bs, hidden_size, dtype=torch.bfloat16),
            dsa_topk_indices=torch.full((bs, carry_w), -1, dtype=torch.int32),
            accept_length=None,
        ),
    )
    base.update(overrides)
    return NS(**base)
