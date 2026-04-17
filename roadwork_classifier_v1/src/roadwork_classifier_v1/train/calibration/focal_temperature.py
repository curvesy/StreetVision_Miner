"""Focal temperature scaling."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class FocalTemperatureCalibrator:
    def __init__(
        self,
        bounds: tuple[float, float] = (0.5, 5.0),
        max_iter: int = 50,
        gamma: float = 2.0,
    ) -> None:
        self.bounds = bounds
        self.max_iter = max_iter
        self.gamma = gamma
        self.temperature = 1.0

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        log_temperature = torch.zeros((), dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=self.max_iter)
        lo, hi = self.bounds

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temperature = log_temperature.exp().clamp(lo, hi)
            scaled = logits.float() / temperature
            losses = F.cross_entropy(scaled, labels.long(), reduction="none")
            true_probs = torch.softmax(scaled, dim=-1).gather(1, labels.long().unsqueeze(1)).squeeze(1)
            weights = (1.0 - true_probs).clamp_min(1e-6).pow(self.gamma)
            loss = (weights * losses).mean()
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(log_temperature.exp().clamp(lo, hi).detach().cpu())
        return self.temperature

    def transform(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.float() / self.temperature

    def state_dict(self) -> dict[str, float]:
        return {"temperature": self.temperature, "gamma": self.gamma}
