"""Hard-example mining."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def mine_hard_examples(
    sample_ids: list[str],
    probs_pos: np.ndarray,
    labels: np.ndarray,
    output_csv: Path,
    uncertainty_margin: float = 0.15,
    top_k_fp: int = 100,
    top_k_fn: int = 100,
) -> Path:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required for hard-example mining. Install the base v1 environment or add pandas.") from exc
    preds = (probs_pos >= 0.5).astype(int)
    margin = np.abs(probs_pos - 0.5)
    rows = []
    for sample_id, prob, label, pred, m in zip(sample_ids, probs_pos, labels, preds, margin):
        reason = None
        if m <= uncertainty_margin:
            reason = "uncertain"
        elif pred == 1 and label == 0:
            reason = "false_positive"
        elif pred == 0 and label == 1:
            reason = "false_negative"
        if reason:
            rows.append({"sample_id": sample_id, "prob_pos": float(prob), "label": int(label), "pred": int(pred), "reason": reason})
    df = pd.DataFrame(rows)
    if not df.empty:
        fp = df[df.reason == "false_positive"].sort_values("prob_pos", ascending=False).head(top_k_fp)
        fn = df[df.reason == "false_negative"].sort_values("prob_pos", ascending=True).head(top_k_fn)
        uncertain = df[df.reason == "uncertain"]
        df = pd.concat([uncertain, fp, fn]).drop_duplicates("sample_id")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return output_csv
