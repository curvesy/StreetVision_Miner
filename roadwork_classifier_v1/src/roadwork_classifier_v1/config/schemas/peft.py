"""PEFT config schema."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PeftConfig(BaseModel):
    method: Literal["lora", "gralora", "delora", "aurora", "dora"] = "lora"
    r: int = Field(default=64, ge=1)
    alpha: int = Field(default=64, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    target_modules: list[str] = Field(default_factory=lambda: ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"])
    exclude_modules: list[str] = Field(default_factory=lambda: ["text_model"])
    init_lora_weights: str = "pissa_niter_16"
    modules_to_save: list[str] = Field(default_factory=lambda: ["classification_head"])
    use_rslora: bool = False
    use_dora: bool = False
