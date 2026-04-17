"""EMA for LoRA/PEFT training.

This follows the current production pattern used by modern timm-style EMA:
- power-law warmup for short-run stability
- batched `_foreach_lerp_` updates when available
- explicit raw/EMA swap support for evaluation

For Stage 1 PEFT we intentionally track trainable parameters only. That covers
LoRA adapters and the classifier head without mixing in frozen-backbone buffers.
"""

from __future__ import annotations

import torch
from torch import nn


class EMA:
    """EMA over trainable parameters only."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        min_decay: float = 0.0,
        warmup_gamma: float = 1.0,
        warmup_power: float = 0.75,
        update_after_step: int = 100,
    ) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = decay
        self.min_decay = min_decay
        self.warmup_gamma = warmup_gamma
        self.warmup_power = warmup_power
        self.update_after_step = update_after_step
        self.num_updates: int = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def _effective_decay(self) -> float:
        step = max(0, self.num_updates - self.update_after_step - 1)
        if step <= 0:
            return 0.0
        warmed = 1.0 - (1.0 + step / self.warmup_gamma) ** (-self.warmup_power)
        return float(max(min(warmed, self.decay), self.min_decay))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        decay = self._effective_decay()
        ema_tensors: list[torch.Tensor] = []
        model_tensors: list[torch.Tensor] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            cpu_param = param.detach().cpu()
            if name not in self.shadow:
                self.shadow[name] = cpu_param.clone()
                continue
            ema_tensors.append(self.shadow[name])
            model_tensors.append(cpu_param.to(self.shadow[name].device))
        if not ema_tensors:
            return
        if hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(ema_tensors, model_tensors, weight=1.0 - decay)
            return
        for ema_tensor, model_tensor in zip(ema_tensors, model_tensors):
            ema_tensor.lerp_(model_tensor, weight=1.0 - decay)

    def state_dict(self) -> dict[str, object]:
        return {
            "shadow": {name: tensor.detach().cpu().clone() for name, tensor in self.shadow.items()},
            "num_updates": self.num_updates,
            "decay": self.decay,
            "min_decay": self.min_decay,
            "warmup_gamma": self.warmup_gamma,
            "warmup_power": self.warmup_power,
            "update_after_step": self.update_after_step,
        }

    def load_state_dict(self, state: dict[str, object], strict: bool = True) -> None:
        shadow = state.get("shadow", {})
        if not isinstance(shadow, dict):
            raise TypeError("EMA state_dict['shadow'] must be a dict")
        missing = set(self.shadow) - set(shadow)
        unexpected = set(shadow) - set(self.shadow)
        if strict and (missing or unexpected):
            raise RuntimeError(f"EMA key mismatch. Missing={sorted(missing)} Unexpected={sorted(unexpected)}")
        self.shadow = {name: tensor.detach().clone() for name, tensor in shadow.items()}
        self.num_updates = int(state.get("num_updates", 0))
        self.decay = float(state.get("decay", self.decay))
        self.min_decay = float(state.get("min_decay", self.min_decay))
        self.warmup_gamma = float(state.get("warmup_gamma", self.warmup_gamma))
        self.warmup_power = float(state.get("warmup_power", self.warmup_power))
        self.update_after_step = int(state.get("update_after_step", self.update_after_step))

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        params = dict(model.named_parameters())
        for name, tensor in self.shadow.items():
            if name in params:
                params[name].data.copy_(tensor.to(params[name].device, dtype=params[name].dtype))

    @torch.no_grad()
    def store(self, model: nn.Module) -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if name in self.shadow
        }

    @torch.no_grad()
    def restore(self, model: nn.Module, stored: dict[str, torch.Tensor]) -> None:
        params = dict(model.named_parameters())
        for name, tensor in stored.items():
            if name in params:
                params[name].data.copy_(tensor.to(params[name].device, dtype=params[name].dtype))
