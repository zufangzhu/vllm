# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise a plugin through Qwen3 MoE and the existing model-state API."""

import pytest
import torch
from torch import nn
from transformers import Qwen3MoeConfig

from tests.config_utils import create_test_vllm_config
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import ParallelConfig, set_current_vllm_config
from vllm.model_executor import specialized_decode as sd
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.model_executor.models.qwen3_moe import Qwen3MoeModel
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.model_states import init_model_state, resolve_model_state_cls
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

ARCH = "Qwen3MoeForCausalLM"
DEVICE = torch.device(current_platform.device_type)


@pytest.fixture(autouse=True)
def isolated_providers(monkeypatch):
    monkeypatch.setattr(sd, "_providers", {})


def config(backend, *, layers=2, pp=1):
    return create_test_vllm_config(
        Qwen3MoeConfig(
            architectures=[ARCH],
            hidden_size=128,
            intermediate_size=128,
            moe_intermediate_size=128,
            num_hidden_layers=layers,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=64,
            vocab_size=512,
            num_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=128,
        ),
        model_config_kwargs={"enforce_eager": True},
        parallel_config=ParallelConfig(
            pipeline_parallel_size=pp, distributed_executor_backend="mp"
        ),
        additional_config={"decode_backend": backend},
    )


class Executor:
    def __init__(self, model, config):
        self.model = model
        self.bindings = []
        self.outputs = 0

    def bind_caches(self):
        self.bindings.append(self.model.model.layers[0].self_attn.attn.kv_cache)

    def after_step(self):
        self.outputs += 1

    def plan(self, positions, intermediate_tensors):
        return self if positions.numel() == 1 else None

    def layer(self, idx):
        if idx == 0:
            return lambda positions, hidden, residual: (-hidden, hidden * 0)
        return None


def register(name, **kwargs):
    provider = sd.DecodeProvider(name, build=Executor, **kwargs)
    sd.register_decode_provider(ARCH, DEVICE.type, provider)
    return provider


def test_named_refusal_before_model_construction():
    register("bad", config_reasons=lambda cfg: ["requires TP4"])
    register("other")
    with pytest.raises(ValueError, match="requires TP4"):
        initialize_model(config("bad"))
    with pytest.raises(ValueError, match="no matching provider"):
        initialize_model(config("unknown"))


def test_refuse_pipelined_output_updates():
    register("test")
    with pytest.raises(ValueError, match="specialized decode requires PP=1"):
        initialize_model(config("test", pp=2))


def test_automatic_selection_is_scoped_and_deterministic():
    register("bad", priority=10, config_reasons=lambda cfg: ["not supported"])
    register("manual", auto=False, priority=20)
    register("z")
    winner = register("a")
    other = sd.DecodeProvider("other", build=Executor, priority=30)
    sd.register_decode_provider(ARCH, "other-platform", other)
    assert sd.resolve_decode_provider(config("latency_specialized")) is winner


@pytest.mark.parametrize(
    "backend,prefix", [("auto", ""), ("stock", ""), ("bad", "draft_model")]
)
@override_parallel_groups(SingleRankGroup())
def test_default_and_draft_keep_stock_state(backend, prefix):
    register("bad", config_reasons=lambda cfg: pytest.fail("unexpected probe"))
    cfg = config(backend)
    with torch.device(DEVICE):
        model = initialize_model(cfg, prefix=prefix)
    assert resolve_model_state_cls(cfg, model) is DefaultModelState
    assert model.model.specialized_decode_executor is None


@override_parallel_groups(SingleRankGroup())
def test_state_builds_once_and_rebinds_every_cache():
    register("test")
    cfg = config("test", layers=1)
    with torch.device(DEVICE):
        model = initialize_model(cfg)
    assert model.model.specialized_decode_executor is None
    state = init_model_state(cfg, model, None, DEVICE)
    executor = model.model.specialized_decode_executor
    if current_platform.is_cpu():
        from vllm.v1.worker.cpu.block_table import CPUBlockTables

        tables = CPUBlockTables([32], 1, 1, [2], DEVICE)
    else:
        tables = BlockTables([32], 1, 1, [2], DEVICE)
    for blocks in (1, 2):
        kv = torch.empty(blocks, 32, device=DEVICE)
        model.model.layers[0].self_attn.attn.bind_kv_cache(kv)
        state.initialize_kv_cache(KVCacheConfig(blocks, [], []), tables)
        assert executor.bindings[-1] is kv
    assert len(executor.bindings) == 2
    with set_current_vllm_config(cfg), torch.device(DEVICE):
        out = model(None, torch.arange(1), inputs_embeds=torch.ones(1, 128))
        assert (out < 0).all()
    assert executor.outputs == 0
    state.postprocess_state(torch.tensor([0]), torch.tensor([1]))
    assert executor.outputs == 1
    # Output processing does not depend on Python forward being re-entered.
    state.postprocess_state(torch.tensor([0]), torch.tensor([1]))
    assert executor.outputs == 2


class StockLayer(nn.Module):
    def __init__(self, *, vllm_config, prefix):
        super().__init__()

    def forward(self, positions, hidden, residual):
        return hidden + 1, torch.zeros_like(hidden)


@override_parallel_groups(SingleRankGroup())
def test_partial_layer_replacement_and_whole_forward_fallback():
    cfg = config("test")
    with set_current_vllm_config(cfg), torch.device(DEVICE):
        model = Qwen3MoeModel(vllm_config=cfg, decoder_layer_type=StockLayer)
        sd.attach_executor(model, Executor(model, cfg))
        for n, sign in [(1, -1), (2, 1)]:
            x = torch.full((n, 128), 2.0)
            out = model(None, torch.arange(n), inputs_embeds=x)
            assert (out.sign() == sign).all()
