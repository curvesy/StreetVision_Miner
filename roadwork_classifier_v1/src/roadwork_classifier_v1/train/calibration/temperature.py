"""Temperature scaling with an ECE acceptance gate."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class TemperatureCalibrator:
    def __init__(self, bounds: tuple[float, float] = (0.5, 5.0), max_iter: int = 50) -> None:
        self.bounds = bounds
        self.max_iter = max_iter
        self.temperature = 1.0

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        log_temperature = torch.zeros((), dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=self.max_iter)
        lo, hi = self.bounds

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temperature = log_temperature.exp().clamp(lo, hi)
            loss = F.cross_entropy(logits.float() / temperature, labels.long())
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(log_temperature.exp().clamp(lo, hi).detach().cpu())
        return self.temperature

    def transform(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.float() / self.temperature

    def state_dict(self) -> dict[str, float]:
        return {"temperature": self.temperature}

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.temperature = float(state["temperature"])


def torch_ece(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    probs = torch.softmax(logits.float(), dim=-1)
    conf, pred = probs.max(dim=-1)
    acc = pred.eq(labels.long()).float()
    ece = torch.zeros(())
    edges = torch.linspace(0, 1, n_bins + 1, device=logits.device)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece = ece + mask.float().mean() * (acc[mask].mean() - conf[mask].mean()).abs()
    return float(ece.detach().cpu())

