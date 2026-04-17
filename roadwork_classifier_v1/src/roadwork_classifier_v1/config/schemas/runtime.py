"""Run/runtime config schema."""

from __future__ import annotations

from pydantic import BaseModel


class RunConfig(BaseModel):
    name: str
    output_root: str = "runs_v1"
