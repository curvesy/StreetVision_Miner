"""Find permanently misclassified samples for label cleaning.

Usage:
    python -m roadwork_classifier.tools.find_errors --run runs/dinov3h_final --split train
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..config.base import TrainConfig
from ..data.datasets import load_natix_dataset as load_natix
from ..data.transforms import build_eval_transform
from ..model.registry import build_model
from ..model.adapters import load_peft_model


def _collect_predictions_and_embeddings(model, split_ds, eval_tf, device, batch_size=32):
    """Single pass: collect logits, CLS embeddings, and labels from a split.

    Returns:
        probs_pos: (N,) array of positive-class probabilities
        embeddings: (N, D) array of CLS embeddings
        labels: (N,) array of ground-truth labels
    """
    all_probs_pos = []
    all_embeddings = []
    all_labels = []

    for i in range(0, len(split_ds), batch_size):
        end = min(i + batch_size, len(split_ds))
        batch_tensors = []
        for j in range(i, end):
            sample = split_ds[j]
            img = sample["image"].convert("RGB")
            img_array = np.array(img)
            augmented = eval_tf(image=img_array)
            batch_tensors.append(augmented["image"])
            all_labels.append(sample["label"])

        pixel_values = torch.stack(batch_tensors).to(device)

        with torch.no_grad():
            # Get backbone CLS embeddings
            backbone_out = model.backbone(pixel_values=pixel_values)
            cls_emb = backbone_out.last_hidden_state[:, 0].float().cpu().numpy()
            all_embeddings.append(cls_emb)

            # Get full model logits → probabilities
            outputs = model(pixel_values=pixel_values)
            probs = torch.softmax(outputs.logits, dim=-1)
            all_probs_pos.append(probs[:, 1].cpu().numpy())

    return (
        np.concatenate(all_probs_pos),
        np.concatenate(all_embeddings),
        np.array(all_labels),
    )


def find_errors(run_dir: str, threshold: float = 0.5, split: str = "train"):
    run_dir = Path(run_dir)

    with open(run_dir / "config_resolved.json") as f:
        config = TrainConfig.from_dict(json.load(f))

    # Load model
    processor, model = build_model(config)

    # Try stage2 first, then stage1
    if (run_dir / "stage2_partial" / "full_model.pt").exists():
        state = torch.load(run_dir / "stage2_partial" / "full_model.pt", weights_only=True)
        model.load_state_dict(state)
        print("Loaded Stage 2 model")
    elif (run_dir / "stage1_best").exists():
        model = load_peft_model(model, str(run_dir / "stage1_best"))
        print("Loaded Stage 1 model")
    else:
        print("No saved model found")
        return

    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load data
    ds = load_natix(config)
    eval_tf = build_eval_transform(processor.image_mean, processor.image_std, config.image_size)

    if split not in ds:
        available = list(ds.keys())
        print(f"Split '{split}' not found. Available: {available}")
        return
    split_ds = ds[split]
    print(f"Evaluating {len(split_ds)} {split} samples...")

    # === Single-pass inference: predictions + embeddings ===
    probs_pos, embeddings, labels = _collect_predictions_and_embeddings(
        model, split_ds, eval_tf, device
    )

    # === Error analysis ===
    preds = (probs_pos > threshold).astype(int)
    wrong = preds != labels

    errors = []
    for i in np.where(wrong)[0]:
        errors.append({
            "index": int(i),
            "label": int(labels[i]),
            "predicted": int(preds[i]),
            "prob_positive": round(float(probs_pos[i]), 4),
            "confidence": round(float(abs(probs_pos[i] - 0.5) * 2), 4),
        })

    # Sort by confidence (lowest = most uncertain = likely mislabeled)
    errors.sort(key=lambda x: x["confidence"])

    print(f"\n{'='*60}")
    print(f"Total errors: {len(errors)} / {len(labels)} ({100*len(errors)/len(labels):.1f}%)")
    print(f"{'='*60}")

    fn = [e for e in errors if e["label"] == 1 and e["predicted"] == 0]
    fp = [e for e in errors if e["label"] == 0 and e["predicted"] == 1]

    print(f"\nFalse Negatives (labeled roadwork, predicted not): {len(fn)}")
    for e in fn[:20]:
        print(f"  idx={e['index']} prob={e['prob_positive']:.3f} conf={e['confidence']:.3f}")

    print(f"\nFalse Positives (labeled not-roadwork, predicted roadwork): {len(fp)}")
    for e in fp[:20]:
        print(f"  idx={e['index']} prob={e['prob_positive']:.3f} conf={e['confidence']:.3f}")

    out_path = run_dir / "error_analysis.json"
    with open(out_path, "w") as f:
        json.dump({"threshold": threshold, "total_errors": len(errors),
                    "fn_count": len(fn), "fp_count": len(fp), "errors": errors}, f, indent=2)
    print(f"\nFull error list saved to {out_path}")
    print("Inspect these samples — low-confidence errors are likely mislabeled.")

    # === Cleanlab Confident Learning (cross-validated, unbiased) ===
    try:
        from cleanlab.filter import find_label_issues
        from cleanlab.rank import get_label_quality_scores
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_predict

        print(f"\nRunning cleanlab on {split} ({embeddings.shape[0]} samples, "
              f"dim={embeddings.shape[1]})...")

        # 5-fold cross-validated predictions on CLS embeddings (out-of-sample)
        clf = LogisticRegression(max_iter=2000, C=0.1, solver="lbfgs")
        pred_probs = cross_val_predict(clf, embeddings, labels, cv=5, method="predict_proba")

        issue_indices = find_label_issues(
            labels=labels,
            pred_probs=pred_probs,
            return_indices_ranked_by="self_confidence",
        )
        quality_scores = get_label_quality_scores(
            labels=labels,
            pred_probs=pred_probs,
        )

        cleanlab_results = {
            "method": "cross_validated_cls_embeddings",
            "cv_folds": 5,
            "split": split,
            "num_issues": int(len(issue_indices)),
            "mislabel_rate": f"{100 * len(issue_indices) / len(labels):.1f}%",
            "issue_indices": issue_indices.tolist(),
            "lowest_quality_indices": np.argsort(quality_scores)[:50].tolist(),
        }

        cl_path = run_dir / "cleanlab_issues.json"
        with open(cl_path, "w") as f:
            json.dump(cleanlab_results, f, indent=2)

        print(f"Cleanlab: {len(issue_indices)} label issues "
              f"({100 * len(issue_indices) / len(labels):.1f}% mislabel rate)")
        print(f"Saved to {cl_path}")

    except ImportError:
        print("\ncleanlab not installed — run: pip install cleanlab>=2.7.0 scikit-learn")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Run directory")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--split", default="train",
                        help="Dataset split to analyze (train, val_model, test)")
    args = parser.parse_args()
    find_errors(args.run, args.threshold, args.split)
