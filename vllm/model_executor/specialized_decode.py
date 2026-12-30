# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-side decode providers registered in tree or by `vllm.general_plugins`."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors


class Step(Protocol):
    def layer(self, idx: int) -> Callable | None:
        """Return a replacement decoder layer, or None to use the original."""


class DecodeExecutor(Protocol):
    def plan(
        self, positions: torch.Tensor, intermediate_tensors: IntermediateTensors | None
    ) -> Step | None:
        """None keeps the stock forward. FULL graphs plan at capture, not replay."""

    def bind_caches(self) -> None:
        """Refresh bindings on every KV init, including temporary profiling caches."""

    def after_step(self) -> None:
        """After sampled state updates (including FULL replay), not inside forward."""


@dataclass(frozen=True)
class DecodeProvider:
    name: str
    config_reasons: Callable[[VllmConfig], list[str]] = lambda config: []
    build: Callable[[nn.Module, VllmConfig], DecodeExecutor] = field(kw_only=True)
    priority: int = 0
    auto: bool = True
    description: str = ""


_providers: dict[tuple[str, str], dict[str, DecodeProvider]] = {}


def register_decode_provider(
    arch: str, platform: str, provider: DecodeProvider
) -> None:
    """Register before model construction. Re-registration replaces the same name."""
    _providers.setdefault((arch, platform), {})[provider.name] = provider


def resolve_decode_provider(config: VllmConfig) -> DecodeProvider | None:
    """Validate the requested implementation before allocating model weights."""
    extra = config.additional_config
    backend = extra.get("decode_backend") if isinstance(extra, dict) else None
    if backend in (None, "auto", "stock"):
        return None

    arch = config.model_config.architecture
    platform = current_platform.device_type
    providers = _providers.get((arch, platform), {})
    if backend == "latency_specialized":
        candidates = sorted(
            (p for p in providers.values() if p.auto),
            key=lambda p: (-p.priority, p.name),
        )
    else:
        candidates = [providers[backend]] if backend in providers else []

    failures = []
    for provider in candidates:
        reasons = provider.config_reasons(config)
        if not reasons:
            return provider
        failures.append(f"[{provider.name}] {', '.join(reasons)}")
    detail = "; ".join(failures) or "no matching provider registered"
    raise ValueError(f"decode_backend={backend!r} for {arch} on {platform}: {detail}")


def attach_executor(backbone: nn.Module, executor: DecodeExecutor) -> None:
    backbone.specialized_decode_executor = executor
