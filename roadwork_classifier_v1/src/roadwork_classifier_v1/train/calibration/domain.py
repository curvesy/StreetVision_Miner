"""Domain-aware calibration utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from roadwork_classifier_v1.train.calibration.pipeline import fit_temperature_and_threshold


def fit_domain_aware_calibration(
    logits: np.ndarray,
    labels: np.ndarray,
    domains: list[str] | np.ndarray,
    output_dir: Path,
    min_domain_samples: int = 32,
    ece_gate: float = 0.05,
    *,
    method: str = "temperature",
    objective: str = "mcc",
) -> dict[str, Any]:
    """Fit global calibration plus safe per-domain overrides.

    The global calibrator is always present. A domain-specific calibrator is only
    accepted when there are enough samples to avoid unstable temperatures.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "method": f"domain_aware_{method}",
        "global": fit_temperature_and_threshold(
            logits,
            labels,
            output_dir / "global",
            ece_gate=ece_gate,
            method=method,
            objective=objective,
        ),
        "domains": {},
    }
    domains_arr = np.asarray(domains)
    for domain in sorted(set(domains_arr.tolist())):
        mask = domains_arr == domain
        if int(mask.sum()) < min_domain_samples:
            state["domains"][domain] = {"accepted": False, "reason": "too_few_samples", "count": int(mask.sum())}
            continue
        state["domains"][domain] = fit_temperature_and_threshold(
            logits[mask],
            labels[mask],
            output_dir / f"domain_{domain}",
            ece_gate=ece_gate,
            method=method,
            objective=objective,
        )
    return state
