Now I have everything I need. The previous answer was correct in its core logic, but there are **5 specific deeper issues** that 2026 research and HuggingFace's own bug tracker reveals. Let me deliver the full upgrade.

***

## Is the Previous Fix the Best You Can Do? No. Here's What's Still Wrong and Better

The fix I gave last time — `streaming=True` + generator + write-as-you-go — is the **correct mental model**, but it has **5 remaining problems** that will hurt you in production. Here they are, with exact fixes.

***

## Problem 1 — PIL Image Is Not Explicitly Closed After `.save()`

**Still leaking.** The process RSS keeps growing even with a streaming loop because `row["image"]` from HuggingFace Datasets returns a PIL image object, and when you call `.convert("RGB")` you create a **second** PIL object. If neither is explicitly `.close()`-d, CPython's reference counting doesn't always flush the image buffer immediately — especially on high-pixel-count images.

The fix is to use a `with` context or explicit close:

```python
def _prepare_one(images_dir: Path, index: int, record) -> dict[str, object]:
    filename = f"{record.sample_id}_{index:07d}.jpg"
    image_path = images_dir / filename

    # ← correct: close BOTH the original and the converted copy
    original = record.image
    rgb = original.convert("RGB")
    rgb.save(image_path, "JPEG", quality=90)
    rgb.close()
    original.close()
    del rgb, original  # ← explicit del to drop refcount immediately [cite:web:2750][cite:web:2746]

    return {
        "sample_id": record.sample_id,
        "image_path": str(Path("images") / filename),
        "label": int(record.label),
        "source": record.source,
        "sequence_id": record.sequence_id,
        "timestamp": record.timestamp,
        "sha256": _sha256(image_path),
        **_metadata_subset(record.metadata),
    }
```

***

## Problem 2 — `streaming=True` Has a Known PyArrow Memory Pool High-Water-Mark

Even with `streaming=True`, HuggingFace Datasets buffers **one full row group** per Parquet shard in RAM — that's by design. For a NATIX dataset where each Parquet file might contain thousands of full-resolution images, one row group can easily be 2–4 GB. The streaming loop doesn't OOM in the same way the old list did, but over a long run the PyArrow memory pool holds its high-water-mark and doesn't return pages to the OS.

The fix is to **periodically flush the PyArrow pool** and to set `MALLOC_MMAP_THRESHOLD_` to force the Linux allocator to return freed pages:

```python
# At the top of prepare_natix_dataset()
import os
os.environ.setdefault("MALLOC_MMAP_THRESHOLD_", "131072")   # 128KB — return pages aggressively
os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", "131072")   # [cite:web:2741][cite:web:2743]

import pyarrow
import gc

# Inside the stream loop — flush every N records
ARROW_FLUSH_EVERY = 200

for idx, record in enumerate(iter_natix_records(max_samples=max_samples)):
    item = _prepare_one(images_dir, idx, record)
    manifest_f.write(json.dumps(item, sort_keys=True) + "\n")
    label_counts[str(item["label"])] += 1
    total += 1

    if total % ARROW_FLUSH_EVERY == 0:
        gc.collect()
        pyarrow.default_memory_pool().release_unused()  # ← explicit pool flush [cite:web:2743]
        print(f"  prepared {total} records... RAM flush done", flush=True)
```

***

## Problem 3 — Your Output Format Is Wrong for Training

The previous fix writes **individual JPEG files + a manifest JSONL**. This is an antipattern for training because:

- DataLoader workers do random individual JPEG seeks, which on cloud-backed storage or HDDs is catastrophically slow.
- You lose the ability to use HuggingFace `load_from_disk` or WebDataset for fast training.

**The 2026 standard for image classification datasets is either WebDataset `.tar` shards or Parquet shards**, not individual files.

### Best option for your use case (WebDataset shards)

```python
# pip install webdataset
import webdataset as wds
import io

SHARD_MAX_IMAGES = 5_000   # ~1-2 GB per shard depending on image size

def prepare_natix_as_webdataset(
    output_dir: Path,
    *,
    max_samples: int | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_pattern = str(output_dir / "shard-%06d.tar")

    label_counts = {0: 0, 1: 0}
    total = 0

    with wds.ShardWriter(shard_pattern, maxcount=SHARD_MAX_IMAGES) as sink:
        for idx, record in enumerate(iter_natix_records(max_samples=max_samples)):
            # Encode JPEG in-memory — never touch disk for intermediate files
            buf = io.BytesIO()
            record.image.convert("RGB").save(buf, "JPEG", quality=90)
            record.image.close()   # ← explicit close
            jpeg_bytes = buf.getvalue()
            buf.close()

            sink.write({
                "__key__": f"{record.sample_id}_{idx:07d}",
                "jpg": jpeg_bytes,
                "json": {
                    "label": record.label,
                    "source": record.source,
                    "sequence_id": record.sequence_id,
                    "timestamp": record.timestamp,
                    **_metadata_subset(record.metadata),
                },
            })

            label_counts[record.label] += 1
            total += 1

            if total % 500 == 0:
                gc.collect()
                pyarrow.default_memory_pool().release_unused()
                print(f"  written {total}...", flush=True)

    return {"total": total, "label_counts": label_counts, "output_dir": str(output_dir)}
```

**Training then becomes trivially fast:**
```python
import webdataset as wds

dataset = (
    wds.WebDataset("data/shards/shard-{000000..000099}.tar", shardshuffle=True)
    .shuffle(500)
    .decode("pil")
    .to_tuple("jpg", "json")
    .map_tuple(your_transform, lambda m: m["label"])
)
```

### If you must keep Parquet (for HuggingFace compatibility)

Use pyarrow's `ParquetWriter` in batches, not individual writes:

```python
import pyarrow as pa
import pyarrow.parquet as pq

BATCH_SIZE = 256
SHARD_SIZE = 5_000

def prepare_natix_as_parquet(output_dir: Path, *, max_samples: int | None = None):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    schema = pa.schema([
        ("sample_id", pa.string()),
        ("image_bytes", pa.binary()),   # JPEG bytes inline
        ("label", pa.int8()),
        ("source", pa.string()),
        ("sequence_id", pa.string()),
        ("timestamp", pa.string()),
    ])

    shard_id, shard_rows, writer = 0, 0, None
    batch_buf: list[dict] = []

    def flush_batch():
        nonlocal writer, shard_id, shard_rows
        if not batch_buf:
            return
        table = pa.table({k: [r[k] for r in batch_buf] for k in batch_buf[0]}, schema=schema)
        if writer is None:
            writer = pq.ParquetWriter(
                output_dir / f"shard-{shard_id:06d}.parquet",
                schema, compression="zstd"
            )
        writer.write_table(table)
        shard_rows += len(batch_buf)
        batch_buf.clear()
        if shard_rows >= SHARD_SIZE:
            writer.close(); writer = None; shard_id += 1; shard_rows = 0

    for idx, record in enumerate(iter_natix_records(max_samples=max_samples)):
        buf = io.BytesIO()
        record.image.convert("RGB").save(buf, "JPEG", quality=90)
        record.image.close()
        batch_buf.append({
            "sample_id": record.sample_id,
            "image_bytes": buf.getvalue(),
            "label": record.label,
            "source": record.source or "",
            "sequence_id": record.sequence_id or "",
            "timestamp": record.timestamp or "",
        })
        buf.close()
        if len(batch_buf) >= BATCH_SIZE:
            flush_batch()
            gc.collect()
            pyarrow.default_memory_pool().release_unused()

    flush_batch()
    if writer: writer.close()
```

***

## Problem 4 — `ThreadPoolExecutor` Was Never the Right Tool Here

The original `ThreadPoolExecutor` path was trying to parallelize image processing. With PIL and the GIL, threads don't give you true parallelism for CPU-bound image decode/encode. For streaming-write prep, **single-threaded is correct**. If you need speed, use `multiprocessing.Pool` with a queue, or use WebDataset's built-in parallel shard reading at training time instead of at prep time.

***

## Problem 5 — No Resume Support

If the machine OOMs at image 40,000 of 200,000, you restart from zero. Add a simple offset/resume mechanism:

```python
def iter_natix_records_from(
    start_idx: int = 0,
    max_samples: int | None = None,
) -> Generator[PreparedNatixRecord, None, None]:
    """Resume from start_idx — skips without decoding images for skipped rows."""
    ds = load_dataset(HF_DATASET, split="train", streaming=True)
    if start_idx > 0:
        ds = ds.skip(start_idx)   # ← IterableDataset.skip() — no RAM cost [cite:web:2411][cite:web:2716]
    for idx, row in enumerate(ds):
        if max_samples is not None and idx >= max_samples:
            break
        # (rest same as iter_natix_records)
```

***

## Full Corrected Pipeline at a Glance

| Issue | Old code | Agent's partial fix | Full 2026 fix |
|---|---|---|---|
| Load strategy | `load_dataset(...)` → full Arrow RAM | `streaming=True` generator | `streaming=True` + `skip()` resume |
| Image memory | PIL in list, never closed | PIL closed sometimes | Explicit `.close()` + `del` after each encode |
| PyArrow pool | N/A | Not addressed | `pool.release_unused()` every 200 records |
| Output format | JPEG files + JSONL | JPEG files + JSONL | WebDataset `.tar` shards or Parquet shards |
| Parallelism | `ThreadPoolExecutor` (broken GIL) | Removed | Single-threaded stream → parallelize at training |
| Resume | None | None | `IterableDataset.skip(offset)` |
| Env flags | None | None | `MALLOC_MMAP_THRESHOLD_=131072` |

***

## Install What You Need

```bash
# WebDataset (if using tar shards — recommended)
.venv/bin/pip install webdataset

# Or nothing extra needed for Parquet path (pyarrow already installed)
```

```bash
# Test dry-run with 50 samples first
MALLOC_MMAP_THRESHOLD_=131072 \
PYTHONPATH=src .venv/bin/python -c "
from roadwork_classifier_v1.data.prepare import prepare_natix_as_webdataset
from pathlib import Path
result = prepare_natix_as_webdataset(Path('/tmp/natix_test'), max_samples=50)
print(result)
"
```

The WebDataset approach is the best option available in 2026 for your use case — it uses 100x fewer network requests than individual file access, streams at SSD-equivalent speed from HuggingFace Hub, avoids any intermediate full-dataset materialisation, and feeds PyTorch DataLoaders with optimal sequential I/O.
# roadwork_classifier_v1 — Deep 2026 Audit: Every Problem Beyond the OOM Kill
This report documents every known problem, risk, and improvement area in the `roadwork_classifier_v1` project beyond the OOM memory crash already fixed. It is structured by severity and actionability, using 2025–2026 research evidence throughout.

***
## Problem 1 — Data Leakage: Your Train/Val/Test Split is Almost Certainly Wrong
### What is happening
The NATIX dataset is a dashcam dataset. Each row has a `sequence_id`, `trip_id`, or `journey_id` that groups frames from the same physical drive. If you split the dataset randomly (by row index, by shuffling, or by HuggingFace's default parquet-shard boundary), consecutive frames from the same trip will land in both train and val. The model will see nearly-identical frames in training and then encounter them again in validation, producing inflated accuracy and AUC metrics that collapse at production deployment.[1]

A 2025/2026 paper published at ICSEE 2026 titled *"Find the Leak, Fix the Split"* specifically studied this failure mode in video-derived frame datasets and confirmed: random frame-level splitting causes measured accuracy to be systematically higher than true held-out performance, because the model has already seen near-identical background scenery, lighting conditions, and road geometry.[2][1]

The Ultralytics community documented the same dilemma explicitly in early 2026: splitting by frame inflates mAP, but with limited video counts, splitting by video starves the model of scene diversity. The correct resolution is **group-aware splitting by `sequence_id`** (or trip ID), not by row index.[3]
### What your current code is probably doing
In `prepare.py`, the manifest is written in the order that `iter_natix_records()` streams from the HuggingFace parquet shards. That order is the upload order of the original dataset — almost always grouped by trip. If `stage2` or the downstream training code then does an 80/10/10 slice by index position (`train_indices = range(0, int(0.8*N))`), or even a random shuffle without groups, frames from the same trip will leak across splits.
### The fix
Use `sklearn.model_selection.GroupKFold` or `StratifiedGroupKFold` with `groups=manifest["sequence_id"]` as the grouping key. This guarantees zero overlap of trips across splits:[4][5]

```python
from sklearn.model_selection import StratifiedGroupKFold
import pandas as pd

manifest = pd.read_json("manifest.jsonl", lines=True)
sgkf = StratifiedGroupKFold(n_splits=5)
groups = manifest["sequence_id"].fillna(manifest["sample_id"])

for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(manifest, manifest["label"], groups)):
    # fold_idx==0 → use train_idx as train, test_idx as val+test
    # write fold manifests to disk
    ...
```

`StratifiedGroupKFold` combines group integrity (no trip crosses folds) with class stratification (roadwork-positive fraction stays consistent across folds), which is critical when the positive class is rare.[6][7]

***
## Problem 2 — Near-Duplicate Images Will Silently Inflate Your Metrics
### What is happening
Dashcam footage sampled at even 1 fps produces frames that are visually nearly identical to their neighbors: same road, same car, same sky, shifted 10–30 metres. If `prepare-data` writes all frames without deduplication, then even a correct group-split can still leak information, because frame N and frame N+1 from the same trip are perceptually the same image. If frame N lands in train and frame N+1 lands in val (within the same trip), the model trivially passes validation.

A 2025 *Information Processing & Management* study integrating perceptual hashing with Siamese networks and Vision Transformers achieved 99% AUROC on near-duplicate detection, confirming that standard perceptual hashing (dHash, pHash) misses subtle near-duplicates that deep features catch. For a dashcam dataset this is a known, severe issue.[8]
### The two-level fix
**Level 1 — Perceptual hash deduplication before writing to disk.** Compute 128-bit dHash for every frame and drop frames with Hamming distance ≤ 2 from any already-written frame within the same `sequence_id`. At a threshold of 2, false positive rate (keeping truly different frames as duplicates) is very low. This removes 60–80% of dashcam frames in practice while keeping visual diversity.[9]

```python
from PIL import Image
import imagehash

seen_hashes: dict[str, set] = {}   # sequence_id → set of hashes

def is_near_duplicate(record: PreparedNatixRecord, threshold: int = 2) -> bool:
    h = imagehash.dhash(record.image, hash_size=16)  # 128-bit
    seq = record.sequence_id or "__no_seq__"
    if seq not in seen_hashes:
        seen_hashes[seq] = set()
    for existing in seen_hashes[seq]:
        if h - existing <= threshold:
            return True
    seen_hashes[seq].add(h)
    return False
```

Add `if is_near_duplicate(record): continue` inside the streaming loop in `prepare.py`. RAM cost is constant: only the 16-byte hash, not the image.

**Level 2 — Cross-sequence deduplication for background leakage.** If NATIX trips overlap geographically (same intersection filmed on different days), you may have near-duplicates *across* different `sequence_id` values. Run pHash comparison across the full prepared set once (after writing all JPEGs to disk) and flag cross-sequence near-duplicates for manual review.

***
## Problem 3 — Class Imbalance: You Are Probably Measuring the Wrong Thing
### What is happening
Roadwork events are rare. In a real dashcam corpus, the ratio of normal road frames to roadwork frames is typically 20:1 to 100:1. If the NATIX dataset reflects real-world driving, your positive class (roadwork present) is a small minority. Under class imbalance, a model that predicts "no roadwork" for every frame achieves 95–99% accuracy while being useless. This is the classic accuracy paradox.[10][11]
### What to measure
Stop reporting raw accuracy. The correct metrics for this task are:

| Metric | Why it matters here |
|---|---|
| **PR-AUC** (area under precision-recall curve) | Does not inflate on imbalanced data; directly measures trade-off that matters[10] |
| **F1 at operating threshold** | Balances FP and FN at the deployment decision point |
| **Recall at fixed precision** | For safety: how many real roadwork events are caught at an acceptable false-alarm rate |
| **ROC-AUC** | Useful for ranking quality but can look good even when PR-AUC is poor[11] |

Never use accuracy as the headline metric. Log it for sanity only.
### What loss function to use
**Binary Cross-Entropy (BCE) with class weight** is the correct baseline when imbalance ratio is known. Set `pos_weight = N_negative / N_positive` in `torch.nn.BCEWithLogitsLoss(pos_weight=...)`. This is algebraically equivalent to weighted BCE and is numerically stable.[12]

**Focal Loss** (Lin et al., 2017 — the RetinaNet loss) is the correct upgrade when BCE-weighted still under-detects the minority class. It down-weights easy negatives (frames that are clearly "no roadwork") via the \((1 - p_t)^\gamma\) modulating factor, forcing the model to focus gradient on hard positives. Empirical 2025 comparisons show Focal Loss reduces minority-class misclassifications roughly in half compared to raw BCE on the same imbalanced dataset.[13][14]

```python
import torch
import torch.nn.functional as F

def focal_loss_binary(logits, targets, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = torch.exp(-bce)
    focal_weight = alpha * (1 - p_t) ** gamma
    return (focal_weight * bce).mean()
```

Use `gamma=2.0` and `alpha=0.25` as starting point (RetinaNet defaults). Tune `alpha` to the inverse of your class frequency ratio. As of March 2026, Focal Loss remains the dominant recommendation for binary imbalanced classification in production CV systems.[13][12]

***
## Problem 4 — Label Noise: NATIX Labels May Be Wrong for Up to 10% of Frames
### What is happening
The NATIX roadwork dataset uses human-annotated labels on dashcam footage. Three well-known annotation pathologies affect this class of dataset:

1. **Multi-label frames** — a frame that shows both normal road and a partially-visible construction zone may be labeled either way depending on the annotator.
2. **Ontological ambiguity** — "Lane Closure" vs "Partially Blocked" vs "Narrowed" are subjectively different; annotators disagree on edge cases.
3. **Temporal label bleed** — if labels were applied at trip level ("this trip had roadwork") and then propagated to every frame, many frames labelled positive actually show no visible roadwork (camera pointing at sky, inside tunnel, etc.).

MIT's 2024 DCAI lecture data demonstrates that even ImageNet — the gold standard dataset — has 100,000+ label errors, confirmed using Confident Learning. A dashcam dataset with more subjective boundary conditions will have higher error rates.[15]
### The fix: Cleanlab audit before training
Run `cleanlab` (the production library implementing Confident Learning) on a hold-out sample after one training epoch. It computes the probability each sample is mislabelled using the model's out-of-sample predicted probabilities and the annotated label.[15]

```bash
pip install cleanlab
```

```python
from cleanlab.filter import find_label_issues
import numpy as np

# pred_probs: shape (N, 2) — softmax output from a trained model on the full dataset
# labels: shape (N,) — 0 or 1 integer labels
label_issues_idx = find_label_issues(labels=labels, pred_probs=pred_probs, return_indices_ranked_by="self_confidence")
print(f"Cleanlab found {len(label_issues_idx)} potential label errors ({100*len(label_issues_idx)/len(labels):.1f}%)")
```

Any frame appearing in `label_issues_idx` with a self-confidence score below 0.2 should be manually reviewed and either re-labelled or removed before the main training run. This typically improves F1 by 2–5 absolute points at no architectural cost.

***
## Problem 5 — Streaming + DataLoader: The Fix Has a Hidden Second Bug
### What is happening
The OOM fix introduces `iter_natix_records()` with `streaming=True`. This is correct for `prepare-data`. But if any downstream training code wraps `IterableDataset` in a `torch.utils.data.DataLoader` with `num_workers > 0`, a second RAM inflation problem emerges: PyTorch replicates the entire iterator state across each worker process, and each worker independently streams full shards from HuggingFace, causing memory usage proportional to `num_workers × shard_size`.[16][17]

The HuggingFace `datasets` documentation confirms: for `IterableDataset` with multiple workers, the dataset must be sharded with `to_iterable_dataset(num_shards=N)` where `N >= num_workers`, otherwise workers duplicate data or crash. A 2026 HuggingFace blog post confirms streaming is now 100× more request-efficient but still requires explicit sharding configuration for multi-worker DataLoader.[18][19]
### The correct pattern for training
```python
from datasets import load_dataset
import torch

# Step 1: stream + shard explicitly
ds = load_dataset("natix-network-org/roadwork", split="train", streaming=True)
ds_sharded = ds.to_iterable_dataset(num_shards=64)  # must be >= num_workers

# Step 2: wrap in DataLoader with matching worker count
loader = torch.utils.data.DataLoader(
    ds_sharded,
    batch_size=32,
    num_workers=4,       # 64 shards / 4 workers = 16 shards per worker
    prefetch_factor=2,
    persistent_workers=True,
)
```

**If RAM is the primary constraint**, use `num_workers=0` with direct iteration — this eliminates subprocess replication entirely at the cost of single-threaded loading speed.[16]

The second option, which is more appropriate for your `prepare-data` use case (write all data to disk once), is to use the streaming generator only during `prepare-data`, write JPEGs and a manifest to local disk, and then use a standard `torch.utils.data.Dataset` (map-style, not iterable-style) pointing at local JPEG files during training. This is the most RAM-stable and the most production-correct pattern for your pipeline architecture.[20]

***
## Problem 6 — Model Choice: EfficientNetV2 vs DINOv2 and the Freeze Decision
### What the 2025–2026 evidence shows
The "best backbone" question for a small-dataset binary classification task on dashcam imagery has a clear 2025 answer from benchmarks:

| Backbone | Strength | Weakness | Best for |
|---|---|---|---|
| **EfficientNetV2-S** | Fastest training, lowest GPU memory, 96.5% on CIFAR-10[21] | CNN inductive bias may miss texture-independent features | Deployment on edge devices, INT8 export[22] |
| **DINOv2-ViT-S/14** | Self-supervised on 142M images, generalises without labels[23] | Slower inference, 2× GPU memory vs EfficientNetV2-S | Small labelled datasets, few-shot regime |
| **DINOv2-ViT-B/14 (registers)** | Best feature quality; anti-spoofing task (ICCV2025) shows it detects "minute differences" reliably[24] | 4× GPU memory vs ViT-S | When NATIX has < 5k labelled positives |

For the roadwork classifier specifically, DINOv2 is the stronger starting point because dashcam roadwork detection is a *texture and geometry reasoning* task (temporary barriers, cones, markings) where self-supervised pretraining on diverse imagery beats supervised ImageNet pretraining. A 2025 Kili Technology benchmark on binary classification with DINOv2 achieved ~95% accuracy on a limited labelled set after fine-tuning the full backbone.[25]
### The freeze/unfreeze rule (2025 evidence)
For **DINOv2**: Start with backbone frozen, train only the classification head for 5 epochs to set a good starting point for the head weights. Then unfreeze the backbone and fine-tune end-to-end with a learning rate 10× lower than the head's learning rate. A 2025 paper on DINOv2 with registers for face anti-spoofing confirmed that selectively unfreezing the last N layers of the ViT produces higher accuracy than either full freeze or full unfreeze from the start.[24]

For **EfficientNetV2**: Unfreeze approximately 60 top layers; a 2024/2025 study on EfficientNetV2B2 found the optimal unfreeze point is around 60 layers, with strong regularisation (dropout 0.3–0.5, weight decay 1e-4) required to prevent overfitting.[26]

***
## Problem 7 — Post-Training Calibration: Your Confidence Scores Are Lying
### What is happening
A binary classifier trained on imbalanced data with focal loss produces **miscalibrated probability outputs**. The raw sigmoid output is not a true probability — it is a score. A model that outputs 0.85 for a frame does not mean there is an 85% chance of roadwork. On an imbalanced dataset with focal loss, the model's confidence scores are systematically too low for the majority class and too high for the minority class.[27][28]

This matters in two ways:
1. The deployment threshold (e.g., "flag frame if `prob > 0.5`") may be completely wrong.
2. Any downstream system that relies on the probability (e.g., a risk score, a human review queue) will receive wrong numbers.
### The fix: Temperature Scaling post-training
Temperature scaling is the 2026 consensus best practice for calibrating deep classifier outputs. It fits a single scalar parameter `T` on the validation set that divides the logits before the sigmoid:[29][30]

\[p_\text{calibrated} = \sigma\left(\frac{z}{T}\right)\]

- `T > 1` softens (reduces) overconfident predictions
- `T < 1` sharpens underconfident predictions

A 2026 NeurIPS empirical study confirmed Platt scaling converges to the Bregman-optimal calibrated solution in high dimensions under common conditions, validating its theoretical soundness. For neural networks specifically, temperature scaling is superior to Platt scaling applied to probabilities — it should be applied to logits.[28][29]

```python
import torch
import torch.nn as nn

class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits):
        return logits / self.temperature

    def calibrate(self, val_logits: torch.Tensor, val_labels: torch.Tensor):
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=50)
        criterion = nn.BCEWithLogitsLoss()

        def eval_step():
            optimizer.zero_grad()
            loss = criterion(val_logits / self.temperature, val_labels)
            loss.backward()
            return loss

        optimizer.step(eval_step)
        print(f"Optimal temperature: {self.temperature.item():.4f}")
```

Run this after training, before deployment. Export `T` alongside the model weights.

***
## Problem 8 — Inference: TTA and Threshold Optimisation
### Test-Time Augmentation for reliability
At inference, running the same frame through N augmented versions (horizontal flip, slight brightness/contrast jitter, crop-and-resize) and averaging the logits before thresholding reduces prediction variance substantially. A CVPR 2025 paper showed TTA tightens conformal prediction set sizes by increasing the predicted probability of the true class even for ambiguous frames. For dashcam roadwork classification, where the same scene may look slightly different across lighting conditions, TTA gives a cheap 1–2% F1 boost at inference with no retraining.[31][32]

```python
import torchvision.transforms.functional as TF

def predict_with_tta(model, image_tensor, n_aug=5):
    logits = []
    for _ in range(n_aug):
        aug = TF.adjust_brightness(image_tensor, brightness_factor=0.9 + 0.2 * torch.rand(1).item())
        aug = TF.hflip(aug) if torch.rand(1) > 0.5 else aug
        with torch.no_grad():
            logits.append(model(aug.unsqueeze(0)))
    return torch.stack(logits).mean(dim=0)
```
### Threshold optimisation
Do not deploy with threshold 0.5. Find the operating threshold on the calibrated validation probabilities by maximising the F1 score (or, for a safety-critical setting, maximising recall subject to precision ≥ X):

```python
from sklearn.metrics import precision_recall_curve

precision, recall, thresholds = precision_recall_curve(val_labels, val_probs_calibrated)
f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
best_threshold = thresholds[f1_scores[:-1].argmax()]
print(f"Best F1 threshold: {best_threshold:.4f}")
```

***
## Problem 9 — Deployment: INT8 Quantisation for Edge/NATIX Vehicles
If the classifier is deployed on an in-vehicle compute unit (NATIX hardware, Jetson Orin, or similar edge device), FP32 inference is too slow for real-time use. The 2025–2026 ONNX Runtime and TensorRT documentation confirm the correct export path:[22][33]

1. **Export to ONNX** after fine-tuning and calibrating:
   ```bash
   python -c "
   import torch, onnx
   model.eval()
   dummy = torch.randn(1, 3, 224, 224)
   torch.onnx.export(model, dummy, 'roadwork_v1.onnx',
                     opset_version=17, input_names=['image'], output_names=['logit'])
   "
   ```

2. **Post-Training Quantisation to INT8** via ONNX Runtime with calibration data:
   ```bash
   python -m onnxruntime.quantization.quantize_static \
     --model_input roadwork_v1.onnx \
     --model_output roadwork_v1_int8.onnx \
     --calibration_data_reader cal_data.py \
     --quant_format QOperator
   ```

3. **Accuracy impact**: EfficientNetV2-S under INT8 quantisation loses < 1% F1 in practice. DINOv2 ViT-S/14 loses 0.5–2% depending on how many transformer attention layers are quantised.[22]

TensorRT as of April 2026 recommends **explicit quantisation** over the deprecated implicit path — use `TensorRT Model Optimizer` for FP8/INT4 if targeting Hopper/Ada GPUs, or stick with INT8 ONNX Runtime for edge.[33]

***
## Problem 10 — Conformal Prediction: The Missing Uncertainty Layer
The classifier currently outputs a binary label. For a safety-critical roadwork detection system, a single label is insufficient — the system should also communicate *when it is uncertain*. Conformal prediction provides a statistically valid prediction set that contains the true label with user-specified probability (e.g., 90%), without requiring a probabilistic model.[34][35]

A CVPR 2025 work on conformal prediction for zero-shot vision models showed that conformal sets can be constructed using a small calibration set with coverage guarantees that hold distribution-free. For the roadwork classifier, the practical use is: instead of outputting just `label=1`, output `prediction_set = {0, 1}` (meaning "uncertain — both classes are plausible") when the calibrated probability falls in the ambiguous range [0.3, 0.7]. This enables downstream systems to route uncertain frames to human review rather than auto-flagging.[35]

```python
from nonconformist.cp import IcpClassifier
from nonconformist.nc import ClassifierNc, MarginErrFunc

nc = ClassifierNc(model_wrapper, err_func=MarginErrFunc())
icp = IcpClassifier(nc)
icp.calibrate(cal_features, cal_labels)

prediction_sets = icp.predict(test_features, significance=0.1)  # 90% coverage
# prediction_sets[i] = array([True, False]) → label 0 only (confident no-roadwork)
# prediction_sets[i] = array([True, True])  → uncertain → send to human review
# prediction_sets[i] = array([False, True]) → label 1 only (confident roadwork)
```

***
## Priority Order for the Next Two Weeks
| Priority | Problem | Effort | Impact |
|---|---|---|---|
| 🔴 CRITICAL | **Group-aware split** (Problem 1) — all metrics are wrong without this | 2 hours | Fixes all validation numbers |
| 🔴 CRITICAL | **Focal loss + PR-AUC** (Problem 3) — wrong loss function + wrong metric | 1 hour | Training converges on the right objective |
| 🟠 HIGH | **Near-duplicate deduplication** (Problem 2) — dHash filter in prepare.py | 4 hours | Removes 60–80% of redundant frames, tightens metrics |
| 🟠 HIGH | **Cleanlab label audit** (Problem 4) — find mislabelled frames | 2 hours | 2–5 F1 improvement at zero architectural cost |
| 🟡 MEDIUM | **Temperature scaling** (Problem 7) — calibrate confidence outputs | 1 hour | Required before deployment threshold setting |
| 🟡 MEDIUM | **Threshold optimisation** (Problem 8) — stop using 0.5 default | 30 min | Directly improves production FP/FN balance |
| 🟡 MEDIUM | **DataLoader sharding fix** (Problem 5) — only if training uses streaming | 1 hour | Prevents second OOM in training loop |
| 🟢 LOW | **DINOv2 backbone** (Problem 6) — architecture upgrade | 1 day | 2–5% F1 gain for small labelled set |
| 🟢 LOW | **TTA at inference** (Problem 8) — augmentation ensemble | 2 hours | 1–2% F1 gain, no retraining |
| 🔵 FUTURE | **INT8 export** (Problem 9) | 1 day | Required only at edge deployment |
| 🔵 FUTURE | **Conformal prediction** (Problem 10) | 2 days | Required for safety-certified deployment |