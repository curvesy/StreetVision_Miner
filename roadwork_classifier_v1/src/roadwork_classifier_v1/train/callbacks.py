"""Small training callbacks and audits."""

from __future__ import annotations

from torch import nn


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

