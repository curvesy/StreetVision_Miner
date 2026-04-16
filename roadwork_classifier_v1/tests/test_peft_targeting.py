from __future__ import annotations

import pytest
import torch
from torch import nn

from roadwork_classifier_v1.models.peft.targeting import (
    assert_no_text_lora,
    assert_nonzero_lora,
    resolve_target_modules,
)


class ToyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(4, 4)
        self.attn.proj = nn.Linear(4, 4)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(4, 4)
        self.mlp.fc2 = nn.Linear(4, 4)


class ToyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.blocks = nn.ModuleList([ToyBlock()])
        self.adaptors = nn.Module()
        self.adaptors.siglip = nn.Module()
        self.adaptors.siglip.text_model = nn.Module()
        self.adaptors.siglip.text_model.encoder = nn.Module()
        self.adaptors.siglip.text_model.encoder.mlp = nn.Module()
        self.adaptors.siglip.text_model.encoder.mlp.fc1 = nn.Linear(4, 4)
        self.adaptors.siglip.text_model.encoder.mlp.fc2 = nn.Linear(4, 4)


def test_resolve_target_modules_excludes_text_modules() -> None:
    resolved = resolve_target_modules(ToyBackbone(), ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"])
    assert isinstance(resolved, list)
    assert "model.blocks.0.attn.qkv" in resolved
    assert "model.blocks.0.mlp.fc1" in resolved
    assert not any("text_model" in name for name in resolved)


class ToyLoraModel(nn.Module):
    def __init__(self, with_text: bool = False) -> None:
        super().__init__()
        self.vision = nn.Module()
        self.vision.lora_A = nn.Parameter(torch.ones(1))
        if with_text:
            self.text_model = nn.Module()
            self.text_model.lora_A = nn.Parameter(torch.ones(1))


def test_lora_guards_accept_vision_lora() -> None:
    model = ToyLoraModel()
    assert_nonzero_lora(model)
    assert_no_text_lora(model)


def test_lora_guards_reject_text_lora() -> None:
    model = ToyLoraModel(with_text=True)
    with pytest.raises(RuntimeError):
        assert_no_text_lora(model)

