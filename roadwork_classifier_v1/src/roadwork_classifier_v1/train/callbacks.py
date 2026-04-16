"""Small training callbacks and audits."""

from __future__ import annotations

from torch import nn
from transformers import TrainerCallback

from roadwork_classifier_v1.train.ema import EMA


def lora_grad_audit(model: nn.Module) -> dict[str, object]:
    missing = []
    present = 0
    for name, param in model.named_parameters():
        if "lora_" in name or "lora_magnitude_vector" in name:
            if param.grad is None:
                missing.append(name)
            else:
                present += 1
    return {"present": present, "missing": missing, "ok": not missing and present > 0}


def rank_collapse_report(model: nn.Module) -> dict[str, float]:
    """Report top-1 singular energy for LoRA B@A matrices where possible."""
    report: dict[str, float] = {}
    modules = dict(model.named_modules())
    for name, module in modules.items():
        lora_a = getattr(module, "lora_A", None)
        lora_b = getattr(module, "lora_B", None)
        if not lora_a or not lora_b:
            continue
        try:
            a = next(iter(lora_a.values())).weight.detach().float()
            b = next(iter(lora_b.values())).weight.detach().float()
            s = (b @ a).svd().S
            report[name] = float((s[0] / s.sum()).item()) if s.numel() and s.sum() > 0 else 0.0
        except Exception:
            continue
    return report


class EMACallback(TrainerCallback):
    """Hugging Face Trainer callback that updates EMA after optimizer steps."""

    def __init__(self, ema: EMA) -> None:
        self.ema = ema

    def on_optimizer_step(self, args, state, control, model=None, **kwargs):
        del args, state, control, kwargs
        if model is not None:
            self.ema.update(model)
