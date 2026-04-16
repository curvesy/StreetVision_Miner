"""Runtime stack verification."""

from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch


PACKAGES = ("torch", "torchvision", "transformers", "peft", "datasets", "albumentations", "safetensors")


def collect_versions() -> dict[str, str]:
    versions = {"python_torch_cuda": str(torch.version.cuda), "torch": torch.__version__}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "missing"
    return versions


def write_stack_report(path: Path) -> dict[str, str]:
    report = collect_versions()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report

