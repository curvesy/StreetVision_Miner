"""Platt scaling for binary calibration."""

from __future__ import annotations

import numpy as np


class PlattCalibrator:
    def __init__(self, max_iter: int = 1000) -> None:
        self.max_iter = max_iter
        self.coef_: float = 1.0
        self.intercept_: float = 0.0

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
        from sklearn.linear_model import LogisticRegression

        margin = _margin(logits).reshape(-1, 1)
        clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=self.max_iter)
        clf.fit(margin, labels.astype(int))
        self.coef_ = float(clf.coef_[0, 0])
        self.intercept_ = float(clf.intercept_[0])
        return self.coef_, self.intercept_

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        margin = _margin(logits)
        score = self.coef_ * margin + self.intercept_
        prob_pos = 1.0 / (1.0 + np.exp(-score))
        return prob_pos.astype(np.float64)

    def state_dict(self) -> dict[str, float]:
        return {"coef": self.coef_, "intercept": self.intercept_}

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.coef_ = float(state["coef"])
        self.intercept_ = float(state["intercept"])


def _margin(logits: np.ndarray) -> np.ndarray:
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(f"PlattCalibrator expects binary logits with shape [N, 2], got {tuple(logits.shape)}")
    return logits[:, 1] - logits[:, 0]
