"""CPU reference cases for GLM expert pooling."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sgl_npu_mega.integration.policy import expert_pool_config, serving_config_failures
from sgl_npu_mega.integration.supported_models import GLM52
from tests.unit._fixtures import make_server_cfg


@pytest.fixture
def pool_op(monkeypatch):
    # Importing the operators package would register BladeRT handlers on CPU CI.
    path = Path(__file__).resolve().parents[2] / "sgl_npu_mega/operators/ascendc/expert_pool.py"
    spec = importlib.util.spec_from_file_location("_expert_pool_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    capture = SimpleNamespace(current_capture=lambda: None, UnsupportedNativeCapture=RuntimeError)
    monkeypatch.setitem(sys.modules, "bladert.graph.capture", capture)
    return module


def test_capture_checks_kernel_contract_before_compiling(pool_op, monkeypatch):
    device = SimpleNamespace(type="npu", index=0)

    def tensor(shape, dtype, contiguous=True):
        return SimpleNamespace(shape=shape, ndim=len(shape), dtype=dtype, device=device,
                               is_contiguous=lambda: contiguous)

    ids = tensor((6, 8), torch.int32)
    weights = tensor((6, 8), torch.float32)
    votes = tensor((6,), torch.int32)
    bias = tensor((256,), torch.float32)
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    monkeypatch.delenv("ASCEND_TOOLKIT_HOME", raising=False)
    for bad_ids in (tensor((0, 8), torch.int32), tensor((6, 7), torch.int32), weights,
                    tensor((6, 8), torch.int32, contiguous=False)):
        with pytest.raises(RuntimeError, match="nonempty|expert_ids"):
            pool_op._record(None, (bad_ids, votes, bias), (bias,), select=False)
    with pytest.raises(RuntimeError, match="restricted_ids"):
        pool_op._record(None, (weights, ids, weights, weights, votes, bias), (weights, ids), select=True)
    with pytest.raises(RuntimeError, match="ASCEND_HOME_PATH"):
        pool_op._record(None, (ids, votes, bias), (bias,), select=False)
    votes.device = SimpleNamespace(type="npu", index=1)
    with pytest.raises(RuntimeError, match="votes"):
        pool_op._record(None, (ids, votes, bias), (bias,), select=False)


def test_expert_pool_config(monkeypatch):
    name = "SGLANG_NPU_MK_EXPERT_POOL"
    monkeypatch.delenv(name, raising=False)
    assert expert_pool_config(constraints=GLM52) is None
    cases = {"0": None, "1": (2, 2), "P1E0": (1, 0), "p3e2": (3, 2), "P10E8": (10, 8)}
    for value, expected in cases.items():
        monkeypatch.setenv(name, value)
        assert expert_pool_config(constraints=GLM52) == expected
    for value in ("2", "P0E2", "P2E-1", "P1E9", "P1", "P1E1x"):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            expert_pool_config(constraints=GLM52)
    monkeypatch.setenv(name, "P7E2")
    with pytest.raises(ValueError, match="protected_positions"):
        expert_pool_config(constraints=GLM52, steps=5)


def test_pool_requires_speculation_and_model_support(monkeypatch):
    name = "SGLANG_NPU_MK_EXPERT_POOL"
    cfg = make_server_cfg()
    for value in ("1", "invalid"):
        monkeypatch.setenv(name, value)
        assert name in serving_config_failures(cfg, constraints=GLM52)[0]
    cfg = make_server_cfg(speculative_algorithm="NEXTN", speculative_num_steps=5,
                          speculative_eagle_topk=1, speculative_num_draft_tokens=6)
    monkeypatch.setenv(name, "1")
    assert not serving_config_failures(cfg, constraints=GLM52)
    unsupported = replace(GLM52, expert_pool_top_k=None)
    assert "not supported" in serving_config_failures(cfg, constraints=unsupported)[0]
    monkeypatch.setenv(name, "P1E5")
    assert "0..4" in serving_config_failures(cfg, constraints=replace(GLM52, expert_pool_top_k=4))[0]
    monkeypatch.setenv(name, "0")
    assert not serving_config_failures(cfg, constraints=unsupported)


@pytest.mark.parametrize("config", [
    "not-json", "[]", "{}", '{"protected_positions":1,"suffix_experts":2,"other":3}',
    '{"protected_positions":0,"suffix_experts":2}', '{"protected_positions":2,"suffix_experts":9}',
    '{"protected_positions":true,"suffix_experts":2}', '{"protected_positions":1,"suffix_experts":1.5}',
])
def test_expert_pool_rejects_invalid_launch_config(config):
    with pytest.raises(ValueError, match="--speculative-expert-pool-config"):
        expert_pool_config(constraints=GLM52, config=config, steps=5)


def native_route(logits, bias, scale):
    scores = logits.sigmoid()
    ids = (scores + bias).topk(8, dim=-1).indices
    weights = scores.gather(1, ids)
    return weights / weights.sum(1, keepdim=True) * scale, ids.int()


def apply_pool(pool_op, logits, bias, votes, native_weights, native_ids, scale):
    masked_bias = pool_op.pool_bias(native_ids, votes, bias)
    restricted_weights, restricted_ids = native_route(logits, masked_bias, scale)
    weights, ids = pool_op.select_restricted(
        native_weights, native_ids, restricted_weights, restricted_ids, votes, masked_bias
    )
    return weights, ids, masked_bias


@pytest.mark.parametrize("p,e", [(1, 0), (1, 1), (2, 2), (3, 1), (1, 7)])
def test_expert_pool_keeps_prefix_and_pools_corrected_suffix_experts(pool_op, p, e):
    logits = torch.full((7, 256), -9.0)
    for row in range(7):
        logits[row, row * 8:(row + 1) * 8] = torch.linspace(9, 1, 8)
    bias = torch.zeros(256)
    bias[18] = 0.1  # The third expert in row 2 ranks first after correction.
    scale = 2.5
    native_weights, native_ids = native_route(logits, bias, scale)
    votes = torch.tensor([8] * p + [e] * (6 - p) + [-1], dtype=torch.int32)
    weights, ids, masked = apply_pool(pool_op, logits, bias, votes, native_weights, native_ids, scale)

    pool = set(native_ids[:p].flatten().tolist()) | set(native_ids[p:6, :e].flatten().tolist())
    assert set(torch.isfinite(masked).nonzero().flatten().tolist()) == pool
    for tensor, native in ((ids, native_ids), (weights, native_weights)):
        torch.testing.assert_close(tensor[:p], native[:p])
        torch.testing.assert_close(tensor[6], native[6])  # Padding never votes or reroutes.
    for row in range(p, 6):
        assert set(ids[row].tolist()).issubset(pool)
        assert len(set(ids[row].tolist())) == 8
        torch.testing.assert_close(ids[row, :e], native_ids[row, :e])
        selected = logits[row].sigmoid()[ids[row].long()]
        torch.testing.assert_close(weights[row], selected / selected.sum() * scale)


def test_expert_pool_falls_back_when_the_pool_is_too_small(pool_op):
    logits = torch.arange(256, dtype=torch.float32).neg().expand(3, 256)
    bias = torch.zeros(256)
    native_weights, native_ids = native_route(logits, bias, 2.5)
    votes = torch.tensor([2, 2, -1], dtype=torch.int32)
    weights, ids, _ = apply_pool(pool_op, logits, bias, votes, native_weights, native_ids, 2.5)
    torch.testing.assert_close(ids, native_ids)
    torch.testing.assert_close(weights, native_weights)
