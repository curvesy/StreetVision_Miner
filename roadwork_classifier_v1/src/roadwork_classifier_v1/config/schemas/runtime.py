"""Run/runtime config schema."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RuntimeSafetyConfig(BaseModel):
    min_free_disk_gb: float = Field(default=25.0, ge=0.0)
    min_free_vram_gb: float = Field(default=18.0, ge=0.0)
    stage_start_reserved_headroom_gb: float = Field(default=5.0, ge=0.0)
    torch_empty_cache_steps: int | None = Field(default=4, ge=1)
    eval_accumulation_steps: int | None = Field(default=1, ge=1)
    auto_find_batch_size: bool = True


class RunConfig(BaseModel):
    name: str
    output_root: str = "runs_v1"
    safety: RuntimeSafetyConfig = Field(default_factory=RuntimeSafetyConfig)
