"""Find permanently misclassified samples for label cleaning.

Usage:
    python -m roadwork_classifier.tools.find_errors --run runs/dinov3h_max
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..config.base import TrainConfig
from ..data.datasets import load_natix_dataset as load_natix
from ..data.transforms import build_eval_transform, make_transform_fn
from ..model.registry import build_model
from ..model.adapters import load_peft_model
from ..train.metrics import _softmax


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

    # Load data (raw, no transforms yet)
    ds = load_natix(config)
    size = config.image_size
    eval_tf = build_eval_transform(processor.image_mean, processor.image_std, size)

    if split not in ds:
        available = list(ds.keys())
        print(f"Split '{split}' not found. Available: {available}")
        return
    split_ds = ds[split]
    print(f"Evaluating {len(split_ds)} {split} samples...")

    errors = []
    for i in range(len(split_ds)):
        sample = split_ds[i]
        img = sample["image"].convert("RGB")
        label = sample["label"]

        img_array = np.array(img)
        augmented = eval_tf(image=img_array)
        pixel_values = augmented["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)
            probs = torch.softmax(outputs.logits, dim=-1)
            prob_positive = probs[0, 1].item()

        pred = 1 if prob_positive > threshold else 0
        if pred != label:
            errors.append({
                "index": i,
                "label": label,
                "predicted": pred,
                "prob_positive": round(prob_positive, 4),
                "confidence": round(abs(prob_positive - 0.5) * 2, 4),
            })

    # Sort by confidence (lowest = most uncertain = likely mislabeled)
    errors.sort(key=lambda x: x["confidence"])

    print(f"\n{'='*60}")
    print(f"Total errors: {len(errors)} / {len(split_ds)} ({100*len(errors)/len(split_ds):.1f}%)")
    print(f"{'='*60}")

    fn = [e for e in errors if e["label"] == 1 and e["predicted"] == 0]
    fp = [e for e in errors if e["label"] == 0 and e["predicted"] == 1]

    print(f"\nFalse Negatives (labeled roadwork, predicted not): {len(fn)}")
    for e in fn[:20]:
        print(f"  idx={e['index']} prob={e['prob_positive']:.3f} conf={e['confidence']:.3f}")

    print(f"\nFalse Positives (labeled not-roadwork, predicted roadwork): {len(fp)}")
    for e in fp[:20]:
        print(f"  idx={e['index']} prob={e['prob_positive']:.3f} conf={e['confidence']:.3f}")

    # Save full error list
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

        # Step 1: Extract frozen CLS embeddings from backbone
        print("\nExtracting CLS embeddings for cleanlab (cross-validated)...")
        all_embeddings = []
        all_labels = []
        batch_size = 32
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
                backbone_out = model.backbone(pixel_values=pixel_values)
                cls_emb = backbone_out.last_hidden_state[:, 0].float().cpu().numpy()
                all_embeddings.append(cls_emb)

        X = np.concatenate(all_embeddings)
        y = np.array(all_labels)
        print(f"  Embeddings: {X.shape}, labels: {y.shape}")

        # Step 2: 5-fold cross-validated predictions (out-of-sample, unbiased)
        print("  Running 5-fold cross-validated predictions...")
        clf = LogisticRegression(max_iter=2000, C=0.1, solver="lbfgs")
        pred_probs = cross_val_predict(clf, X, y, cv=5, method="predict_proba")

        # Step 3: Find label issues with unbiased probabilities
        issue_indices = find_label_issues(
            labels=y,
            pred_probs=pred_probs,
            return_indices_ranked_by="self_confidence",
        )
        quality_scores = get_label_quality_scores(
            labels=y,
            pred_probs=pred_probs,
        )

        cleanlab_results = {
            "method": "cross_validated_cls_embeddings",
            "cv_folds": 5,
            "num_issues": int(len(issue_indices)),
            "mislabel_rate": f"{100 * len(issue_indices) / len(y):.1f}%",
            "issue_indices": issue_indices.tolist(),
            "lowest_quality_indices": np.argsort(quality_scores)[:50].tolist(),
        }

        cl_path = run_dir / "cleanlab_issues.json"
        with open(cl_path, "w") as f:
            json.dump(cleanlab_results, f, indent=2)

        print(f"\nCleanlab: {len(issue_indices)} label issues "
              f"({100 * len(issue_indices) / len(y):.1f}% mislabel rate)")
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
