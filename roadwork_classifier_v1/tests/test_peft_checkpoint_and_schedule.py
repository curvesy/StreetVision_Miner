from __future__ import annotations

from pathlib import Path

import torch

from roadwork_classifier_v1.models.peft.checkpoint import is_valid_peft_checkpoint
from roadwork_classifier_v1.train.schedules import build_wsd_scheduler


def test_valid_peft_checkpoint_requires_config_and_nonempty_weights(tmp_path: Path) -> None:
    ckpt = tmp_path / "adapter"
    ckpt.mkdir()
    (ckpt / "adapter_config.json").write_text("{}")
    (ckpt / "adapter_model.safetensors").write_bytes(b"x" * 2048)
    assert is_valid_peft_checkpoint(ckpt)


def test_wsd_scheduler_has_floor() -> None:
    param = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([param], lr=1.0)
    sched = build_wsd_scheduler(opt, total_steps=10, min_lr_ratio=0.01)
    values = []
    for _ in range(12):
        opt.step()
        sched.step()
        values.append(opt.param_groups[0]["lr"])
    assert min(values) >= 0.01

