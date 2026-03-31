# How To Build: Roadwork Classifier 2026

> Step-by-step implementation guide. Every file, every function, every detail.
> Read `plan01.md` first for the WHY. This doc is the HOW.

---

## Step 0: Create Project Skeleton

```bash
mkdir -p roadwork_classifier/{config,data,model,train/calibration,infer,reports,runs}
touch roadwork_classifier/__init__.py
touch roadwork_classifier/config/__init__.py
touch roadwork_classifier/data/__init__.py
touch roadwork_classifier/model/__init__.py
touch roadwork_classifier/train/__init__.py
touch roadwork_classifier/train/calibration/__init__.py
touch roadwork_classifier/infer/__init__.py
touch roadwork_classifier/reports/__init__.py
```

---

## Step 1: `requirements.txt`

```
# Core ML
torch==2.10.0                    # Current stable — Jan 21 2026
torchvision==0.25.0              # Matches torch 2.10.0
transformers==5.3.0              # Exact pin — PEFT/Transformers compat is version-sensitive
peft==0.18.1                     # Exact pin — required for Transformers v5 compat
datasets==4.7.0
accelerate==1.6.0

# Metrics + threshold tuning
scikit-learn==1.7.0
numpy==2.2.0

# Loss functions
timm==1.0.25                     # AsymmetricLossSingleLabel for ASL

# Augmentation + images
Pillow==11.1.0
albumentations==2.0.8            # Last MIT-licensed release (albumentationsx is AGPL)
imagehash==4.3.2                 # pHash/dHash for near-duplicate detection

# Calibration (domain-aware ensemble)
venn-abers==1.4.6                # import as: import venn_abers (underscore, not hyphen)
betacal==1.1.0
scipy==1.15.0

# Serialization
safetensors==0.4.5               # PEFT 0.9+ saves adapter_model.safetensors by default

# Data quality
cleanlab==2.6.8

# Logging + tracking
tensorboard==2.18.0
loguru==0.7.3
```

Install: `pip install -r roadwork_classifier/requirements.txt`

---

## Step 2: `config/base.py`

```python
from dataclasses import dataclass, field
from typing import List, Union

@dataclass
class TrainConfig:
    # === BACKBONE ===
    model_name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    backbone_type: str = "dinov3"       # "dinov3" | "cradiov4"
    image_size: int = 224               # HF processor crop_size=224; DINOv3 pretrained at 256
    drop_path_rate: float = 0.1         # CRITICAL for PEFT (CVPR 2025); irrelevant on frozen backbone (Stage 1)
    pooling: str = "cls"                # "cls" | "mean" | "cls_mean"

    # === ADAPTER (PEFT) ===
    adapter_method: str = "lora"        # "lora" | "dora" | "delora" | "none"
    lora_r: int = 8
    lora_alpha: int = 16                # int, not float — PEFT expects integer
    lora_dropout: float = 0.05
    target_modules: Union[str, List[str]] = "auto"  # "auto" | "all-linear" | ["q_proj","v_proj"]
    init_lora_weights: Union[bool, str] = True       # True (Kaiming) | "eva" (data-driven SVD)
    num_labels: int = 2
    head_dropout: float = 0.1
    label_smoothing: float = 0.05       # applied inside loss function only
    gradient_checkpointing: bool = True  # Trainer handles via TrainingArguments; enable_input_require_grads() BEFORE get_peft_model()

    # === DATA ===
    hf_dataset: str = "natix-network-org/roadwork"
    use_zod: bool = False
    zod_data_dir: str = "clean_dataset_zod"
    val_model_split: float = 0.10       # For epoch eval, early stopping, checkpoint selection, soup
    val_calib_split: float = 0.10       # For calibration + threshold sweep (prevents leakage)
    test_split: float = 0.10
    seed: int = 42

    # === TRAINING STAGES ===
    epochs_smoke: int = 1
    epochs_peft: int = 30
    epochs_partial: int = 20
    unfreeze_last_n: int = 4

    # === OPTIMIZER ===
    lr_peft: float = 1e-4
    lr_partial: float = 2e-5
    batch_size: int = 16
    grad_accum: int = 2
    weight_decay: float = 0.05
    warmup_ratio: float = 0.05
    lr_scheduler: str = "cosine"
    grad_clip: float = 1.0
    adam_epsilon: float = 1e-7

    # === LOSS ===
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    loss_type: str = "focal"            # "focal" | "asl" | "ce" | "weighted_ce"
                                        # label_smoothing applied inside focal/ASL when > 0

    # === AUGMENTATION ===
    mixing_mode: str = "none"           # "none" | "mixup" | "cutmix" | "both"
    use_coarse_dropout: bool = False
    use_blur: bool = True

    # === EMA ===
    use_ema: bool = True
    ema_decay: float = 0.9999

    # === SOUP ===
    soup_strategy: str = "greedy"       # "none" | "uniform" | "greedy"
    save_top_k: int = 5

    # === CALIBRATION ===
    use_calibration: bool = True
    calibration_method: str = "domain_aware"  # "domain_aware" | "enhanced" | "temperature"

    # === TTA ===
    tta_eval: str = "light"             # "off" | "light" | "full"
    tta_infer: str = "auto"             # "off" | "light" | "full" | "auto"
    tta_scales: List[float] = field(default_factory=lambda: [0.8, 1.0, 1.2])
    tta_hflip: bool = True
    tta_uncertainty_threshold: float = 0.15  # for auto TTA

    # === INFRA ===
    bf16: bool = True
    torch_compile: bool = True
    compile_mode: str = "reduce-overhead"
    early_stopping: int = 10
    output_root: str = "runs"
    run_name: str = "dinov3_lora_v1"
    report_to: str = "tensorboard"
```

---

## Step 3: `config/backbones.py`

```python
from config.base import TrainConfig

DINOV3_L16 = TrainConfig(
    model_name="facebook/dinov3-vitl16-pretrain-lvd1689m",
    backbone_type="dinov3",
    image_size=224,  # HF processor crop_size=224; DINOv3 pretrained at 256
    drop_path_rate=0.1,
    target_modules="auto",  # Resolved at runtime; DINOv3 ViT uses q_proj/v_proj
)

CRADIOV4_H = TrainConfig(
    model_name="nvidia/C-RADIOv4-H",
    backbone_type="cradiov4",
    image_size=432,
    drop_path_rate=0.0,
    adapter_method="none",
)
```

---

## Step 4: `config/experiments.py`

```python
from config.base import TrainConfig
from config.backbones import DINOV3_L16, CRADIOV4_H
from dataclasses import replace

EXPERIMENTS = {
    "dinov3_lora_baseline": replace(DINOV3_L16,
        adapter_method="lora", run_name="dinov3_lora_baseline"),
    "dinov3_delora_baseline": replace(DINOV3_L16,
        adapter_method="delora", run_name="dinov3_delora_baseline"),  # uses DeloraConfig
    "dinov3_dora_baseline": replace(DINOV3_L16,
        adapter_method="dora", run_name="dinov3_dora_baseline"),
    "dinov3_lora_asl": replace(DINOV3_L16,
        adapter_method="lora", loss_type="asl", run_name="dinov3_lora_asl"),
    "dinov3_lora_cutmix": replace(DINOV3_L16,
        adapter_method="lora", mixing_mode="cutmix", run_name="dinov3_lora_cutmix"),
    "dinov3_eva_lora": replace(DINOV3_L16,
        adapter_method="lora", init_lora_weights="eva", run_name="dinov3_eva_lora"),  # EVA: data-driven SVD
    "dinov3_lora_partial": replace(DINOV3_L16,
        adapter_method="lora", epochs_partial=20, run_name="dinov3_lora_partial"),
    "cradiov4_full_ft": replace(CRADIOV4_H,
        adapter_method="none", run_name="cradiov4_full_ft"),
}

def get_experiment(name: str) -> TrainConfig:
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {name}. Available: {list(EXPERIMENTS)}")
    return EXPERIMENTS[name]
```

---

## Step 5: `data/datasets.py`

```python
from datasets import load_dataset, DatasetDict, concatenate_datasets
from pathlib import Path
import json

def load_natix(config) -> DatasetDict:
    ds = load_dataset(config.hf_dataset)

    # If only train split exists, create val/test
    if "test" not in ds and "validation" not in ds:
        ds = _create_splits(ds["train"], config)

    # Attach source metadata
    ds = ds.map(lambda x: {"source": "natix"}, batched=False)

    if config.use_zod:
        zod = load_dataset("imagefolder", data_dir=config.zod_data_dir)
        zod = zod.map(lambda x: {"source": "zod"}, batched=False)
        # Merge ZOD into train only — val/test stay Natix-only
        ds["train"] = concatenate_datasets([ds["train"], zod["train"]])

    return ds

def _create_splits(dataset, config) -> DatasetDict:
    """3-way val split: train/val_model/val_calib/test to prevent data leakage."""
    holdout_size = config.val_model_split + config.val_calib_split + config.test_split
    split1 = dataset.train_test_split(
        test_size=holdout_size,
        stratify_by_column="label",
        seed=config.seed,
    )
    remaining = split1["test"]

    # Split remaining into val_model / val_calib / test
    val_calib_test_size = (config.val_calib_split + config.test_split) / holdout_size
    split2 = remaining.train_test_split(
        test_size=val_calib_test_size,
        stratify_by_column="label",
        seed=config.seed,
    )
    val_model = split2["train"]
    remaining2 = split2["test"]

    test_ratio = config.test_split / (config.val_calib_split + config.test_split)
    split3 = remaining2.train_test_split(
        test_size=test_ratio,
        stratify_by_column="label",
        seed=config.seed,
    )

    ds = DatasetDict({
        "train": split1["train"],
        "val_model": val_model,       # epoch eval, early stopping, checkpoint selection, soup
        "val_calib": split3["train"], # calibration + threshold sweep (NEVER seen during training)
        "test": split3["test"],       # final reporting only
    })
    # Save split manifest for reproducibility
    manifest = {
        split: {"num_samples": len(ds[split])}
        for split in ds
    }
    Path(config.output_root).mkdir(parents=True, exist_ok=True)
    with open(Path(config.output_root) / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return ds
```

---

## Step 6: `data/splits.py`

```python
import json
from pathlib import Path

def save_split_manifest(ds, output_dir: str):
    manifest = {}
    for split_name in ds:
        manifest[split_name] = {
            "num_samples": len(ds[split_name]),
            "label_counts": {},
        }
        # Count labels
        labels = ds[split_name]["label"]
        for l in set(labels):
            manifest[split_name]["label_counts"][str(l)] = labels.count(l)

    path = Path(output_dir) / "split_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    return path

def load_split_manifest(output_dir: str) -> dict:
    path = Path(output_dir) / "split_manifest.json"
    with open(path) as f:
        return json.load(f)
```

---

## Step 7: `data/transforms.py`

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

def build_train_transform(image_mean, image_std, size, config):
    transforms = [
        A.RandomResizedCrop(size=(size, size), scale=(0.5, 1.0)),  # size must be tuple (H,W) in albu 2.0+
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=20, val_shift_limit=20, p=0.3),
    ]
    if config.use_blur:
        transforms.append(A.GaussianBlur(blur_limit=3, p=0.2))
    if config.use_coarse_dropout:
        transforms.append(A.CoarseDropout(num_holes_range=(1, 8), hole_height_range=(0.05, 0.1), hole_width_range=(0.05, 0.1), fill=128, p=0.1))  # gray fill, not black
    transforms += [
        A.Normalize(mean=image_mean, std=image_std),
        ToTensorV2(),
    ]
    return A.Compose(transforms)

def build_eval_transform(image_mean, image_std, size):
    return A.Compose([
        A.Resize(height=size, width=size),
        A.CenterCrop(height=size, width=size),
        A.Normalize(mean=image_mean, std=image_std),
        ToTensorV2(),
    ])

def make_transform_fn(transform, split="train"):
    """Returns a function compatible with dataset.with_transform()."""
    def fn(batch):
        images = []
        for img in batch["image"]:
            rgb = img.convert("RGB")
            import numpy as np
            augmented = transform(image=np.array(rgb))
            images.append(augmented["image"])
        batch["pixel_values"] = images
        del batch["image"]
        return batch
    return fn
```

---

## Step 8: `data/collators.py`

```python
import torch
import numpy as np

class CutMixMixUpCollator:
    def __init__(self, mixing_mode="none", alpha=0.2, p=0.5):
        self.mixing_mode = mixing_mode
        self.alpha = alpha
        self.p = p

    def __call__(self, batch):
        pixel_values = torch.stack([x["pixel_values"] for x in batch])
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)

        if self.mixing_mode == "none" or np.random.rand() > self.p:
            return {"pixel_values": pixel_values, "labels": labels}

        if self.mixing_mode == "mixup" or (self.mixing_mode == "both" and np.random.rand() < 0.5):
            return self._mixup(pixel_values, labels)
        else:
            return self._cutmix(pixel_values, labels)

    def _mixup(self, images, labels):
        lam = np.random.beta(self.alpha, self.alpha)
        idx = torch.randperm(len(images))
        mixed = lam * images + (1 - lam) * images[idx]
        # Soft labels: [B, 2]
        soft = torch.zeros(len(labels), 2)
        soft[range(len(labels)), labels] += lam
        soft[range(len(labels)), labels[idx]] += (1 - lam)
        return {"pixel_values": mixed, "labels": soft}

    def _cutmix(self, images, labels):
        lam = np.random.beta(self.alpha, self.alpha)
        idx = torch.randperm(len(images))
        B, C, H, W = images.shape

        # Random bbox
        cut_ratio = np.sqrt(1 - lam)
        cut_h = int(H * cut_ratio)
        cut_w = int(W * cut_ratio)
        cy = np.random.randint(H)
        cx = np.random.randint(W)
        y1 = max(0, cy - cut_h // 2)
        y2 = min(H, cy + cut_h // 2)
        x1 = max(0, cx - cut_w // 2)
        x2 = min(W, cx + cut_w // 2)

        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[idx, :, y1:y2, x1:x2]

        area_ratio = (y2 - y1) * (x2 - x1) / (H * W)
        lam_adjusted = 1 - area_ratio
        soft = torch.zeros(len(labels), 2)
        soft[range(len(labels)), labels] += lam_adjusted
        soft[range(len(labels)), labels[idx]] += (1 - lam_adjusted)
        return {"pixel_values": mixed, "labels": soft}
```

---

## Step 9: `data/quality.py`

```python
import hashlib
import json
from pathlib import Path
from typing import List, Dict
import numpy as np

def find_exact_duplicates(dataset) -> List[Dict]:
    """MD5 hash of raw image bytes to find exact duplicates."""
    hashes = {}
    duplicates = []
    for i, sample in enumerate(dataset):
        img = sample["image"]
        import io
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        h = hashlib.md5(buf.getvalue()).hexdigest()
        if h in hashes:
            duplicates.append({"idx_a": hashes[h], "idx_b": i, "hash": h})
        else:
            hashes[h] = i
    return duplicates

def find_near_duplicates(dataset, threshold=5) -> List[Dict]:
    """Perceptual hash (pHash) to find near-duplicates."""
    import imagehash
    hashes = {}
    near_dupes = []
    for i, sample in enumerate(dataset):
        img = sample["image"]
        h = imagehash.phash(img)
        for j, prev_h in hashes.items():
            if abs(h - prev_h) <= threshold:
                near_dupes.append({"idx_a": j, "idx_b": i, "distance": int(abs(h - prev_h))})
        hashes[i] = h
    return near_dupes

def check_cross_split_leakage(ds, threshold=5) -> List[Dict]:
    """Flag near-duplicates that span train/val or train/test."""
    import imagehash
    leaks = []
    splits_to_check = [("train", "val_model"), ("train", "val_calib"), ("train", "test")]
    for split_a, split_b in splits_to_check:
        if split_a not in ds or split_b not in ds:
            continue
        hashes_a = [(i, imagehash.phash(s["image"])) for i, s in enumerate(ds[split_a])]
        for j, sample in enumerate(ds[split_b]):
            h_b = imagehash.phash(sample["image"])
            for i, h_a in hashes_a:
                if abs(h_a - h_b) <= threshold:
                    leaks.append({
                        "split_a": split_a, "idx_a": i,
                        "split_b": split_b, "idx_b": j,
                        "distance": int(abs(h_a - h_b)),
                    })
    return leaks

def run_cleanlab(labels, pred_probs) -> dict:
    """
    Run Cleanlab label noise detection.
    Call AFTER Stage 1 training with out-of-fold (OOF) predicted probs.

    NOTE: pred_probs MUST be out-of-fold predictions for Cleanlab to work
    correctly. Use run_cleanlab_oof() for proper 5-fold cross-val approach.

    Args:
        labels: array of int labels [N]
        pred_probs: array of OOF softmax probs [N, 2]

    Returns:
        dict with label_issues indices and quality scores
    """
    from cleanlab.filter import find_label_issues
    from cleanlab.rank import get_label_quality_scores

    # Two-phase scan: prune_by_noise_rate first (catches more), then both, union results
    issues_noise = find_label_issues(
        labels=labels,
        pred_probs=pred_probs,
        filter_by="prune_by_noise_rate",
        return_indices_ranked_by="self_confidence",
    )
    issues_both = find_label_issues(
        labels=labels,
        pred_probs=pred_probs,
        filter_by="both",
        return_indices_ranked_by="self_confidence",
    )
    # Union of both sets, preserving ranked order from noise_rate scan
    issues_set = set(issues_noise.tolist()) | set(issues_both.tolist())
    issues_idx = np.array(sorted(issues_set, key=lambda i: i in set(issues_noise.tolist())), dtype=int)

    quality_scores = get_label_quality_scores(
        labels=labels,
        pred_probs=pred_probs,
    )
    return {
        "label_issues_indices": issues_idx.tolist(),
        "quality_scores": quality_scores.tolist(),
        "num_issues": len(issues_idx),
        "dataset_health": float(np.mean(quality_scores)),
    }

def run_cleanlab_oof(dataset, build_model_fn, train_fn, n_folds=5, seed=42) -> dict:
    """
    Proper 5-fold cross-val approach for Cleanlab OOF predictions.

    Args:
        dataset: HF dataset with 'label' column
        build_model_fn: callable() -> (processor, model) — builds fresh model
        train_fn: callable(model, train_ds, val_ds) -> trained model
        n_folds: number of CV folds
        seed: random seed

    Returns:
        dict with label_issues, quality_scores, and oof_pred_probs
    """
    from sklearn.model_selection import StratifiedKFold
    import torch

    labels = np.array(dataset["label"])
    oof_probs = np.zeros((len(labels), 2))

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (train_idx, val_idx) in enumerate(skf.split(labels, labels)):
        print(f"Cleanlab OOF fold {fold + 1}/{n_folds}")
        train_ds = dataset.select(train_idx)
        val_ds = dataset.select(val_idx)

        processor, model = build_model_fn()
        model = train_fn(model, train_ds, val_ds)

        # Collect OOF predictions
        model.eval()
        device = next(model.parameters()).device
        with torch.no_grad():
            for i, idx in enumerate(val_idx):
                sample = dataset[int(idx)]
                pv = sample["pixel_values"].unsqueeze(0).to(device)
                outputs = model(pv)
                logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
                probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                oof_probs[idx] = probs

    return run_cleanlab(labels, oof_probs)

def mine_hard_negatives(model, dataset, processor, transform, threshold=0.3, top_n=200):
    """
    Find negative-labeled images where model predicts roadwork
    with probability > threshold. These are the hardest false positives.

    Args:
        model: trained model in eval mode
        dataset: dataset split (e.g. val or train)
        processor: image processor
        transform: eval transform
        threshold: min prob to be considered hard negative
        top_n: how many to return
    """
    import torch

    model.eval()
    hard_neg = []

    with torch.no_grad():
        for i, sample in enumerate(dataset):
            if sample["label"] != 0:
                continue
            img = sample["image"].convert("RGB")
            augmented = transform(image=np.array(img))
            pixel_values = augmented["image"].unsqueeze(0).to(next(model.parameters()).device)
            outputs = model(pixel_values)
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
            prob = torch.softmax(logits, dim=-1)[0, 1].item()
            if prob > threshold:
                hard_neg.append({
                    "idx": i,
                    "prob_roadwork": prob,
                    "source": sample.get("source", "unknown"),
                })

    hard_neg.sort(key=lambda x: x["prob_roadwork"], reverse=True)
    return hard_neg[:top_n]

def save_quality_report(output_dir, exact_dupes, near_dupes, leaks, cleanlab_results=None, hard_negatives=None):
    """Save all data quality reports."""
    qdir = Path(output_dir) / "data_quality"
    qdir.mkdir(parents=True, exist_ok=True)

    with open(qdir / "exact_duplicates.json", "w") as f:
        json.dump(exact_dupes, f, indent=2)
    with open(qdir / "near_duplicates.json", "w") as f:
        json.dump(near_dupes, f, indent=2)
    with open(qdir / "cross_split_leakage.json", "w") as f:
        json.dump(leaks, f, indent=2)
    if cleanlab_results:
        with open(qdir / "label_issues.json", "w") as f:
            json.dump(cleanlab_results, f, indent=2)
    if hard_negatives:
        with open(qdir / "hard_negatives.json", "w") as f:
            json.dump(hard_negatives, f, indent=2)
```

---

## Step 10: `data/metadata.py`

```python
def tag_domain(sample):
    """
    Tag each image as real/synthetic/unknown.
    Heuristics — improve as you learn more about the dataset.
    """
    desc = sample.get("description", "")
    filename = sample.get("filename", sample.get("image_id", ""))

    # Check for synthetic indicators
    synth_keywords = ["sdxl", "generated", "synthetic", "dalle", "midjourney", "stable_diffusion"]
    text = f"{desc} {filename}".lower()
    for kw in synth_keywords:
        if kw in text:
            return {"domain_type": "synthetic"}

    # Check for real indicators
    real_keywords = ["dashcam", "real", "camera", "captured", "photo"]
    for kw in real_keywords:
        if kw in text:
            return {"domain_type": "real"}

    return {"domain_type": "unknown"}
```

---

## Step 11: `model/registry.py`

```python
def build_model(config):
    """Build model + processor based on backbone_type in config."""
    if config.backbone_type == "dinov3":
        from model.dinov3 import build_dinov3
        return build_dinov3(config)
    elif config.backbone_type == "cradiov4":
        from model.cradiov4 import build_cradiov4
        return build_cradiov4(config)
    raise ValueError(f"Unknown backbone: {config.backbone_type}")
```

---

## Step 12: `model/dinov3.py`

```python
import torch
import torch.nn as nn
from transformers import AutoModel, AutoImageProcessor
from transformers.modeling_outputs import SequenceClassifierOutput

class DINOv3Classifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pooling = getattr(config, "pooling", "cls")
        self.backbone = AutoModel.from_pretrained(
            config.model_name,
            torch_dtype=torch.bfloat16,
        )
        # Read register count from loaded config — not hardcoded
        # DINOv3 ViT-B/L both have 4, but read dynamically for safety
        self.num_registers = getattr(self.backbone.config, "num_register_tokens", 4)
        hidden_size = self.backbone.config.hidden_size  # 1024 for ViT-L, 768 for ViT-B
        head_dim = hidden_size * 2 if self.pooling == "cls_mean" else hidden_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Dropout(p=config.head_dropout),
            nn.Linear(head_dim, config.num_labels),
        )

    def forward(self, pixel_values, labels=None):
        outputs = self.backbone(pixel_values=pixel_values)

        # Pooling logic
        if self.pooling == "cls":
            # Use pooler_output when available, else first token
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                pooled = outputs.pooler_output
            else:
                pooled = outputs.last_hidden_state[:, 0]
        elif self.pooling == "mean":
            # Skip CLS (idx 0) + register tokens (idx 1..num_registers)
            patch_tokens = outputs.last_hidden_state[:, 1 + self.num_registers :]
            pooled = patch_tokens.mean(dim=1)
        elif self.pooling == "cls_mean":
            cls_token = outputs.last_hidden_state[:, 0]
            patch_tokens = outputs.last_hidden_state[:, 1 + self.num_registers :]
            pooled = torch.cat([cls_token, patch_tokens.mean(dim=1)], dim=-1)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        logits = self.classifier(pooled)

        # Return SequenceClassifierOutput for HF Trainer compatibility
        return SequenceClassifierOutput(logits=logits)

def build_dinov3(config):
    processor = AutoImageProcessor.from_pretrained(config.model_name)
    model = DINOv3Classifier(config)
    return processor, model

def freeze_backbone(model):
    for p in model.backbone.parameters():
        p.requires_grad = False

def unfreeze_backbone(model):
    for p in model.backbone.parameters():
        p.requires_grad = True

def unfreeze_last_n_blocks(model, n):
    freeze_backbone(model)
    # Unfreeze last N transformer blocks
    for layer in model.backbone.encoder.layer[-n:]:
        for p in layer.parameters():
            p.requires_grad = True
```

---

## Step 13: `model/cradiov4.py`

```python
"""
C-RADIOv4-H wrapper — same interface as dinov3.
Wrap the existing cradiov4_classifier.py dual-head architecture.
"""
import torch
import torch.nn as nn

def build_cradiov4(config):
    # Import from existing file
    import sys
    sys.path.insert(0, str(config.project_root))
    from cradiov4_classifier import CRADIOv4Classifier  # your existing file

    processor = None  # C-RADIO has its own preprocessing
    model = CRADIOv4Classifier(num_classes=2)
    return processor, model
```

NOTE: Adapt this to match whatever interface `cradiov4_classifier.py` actually exposes. The key is that it returns `(processor, model)` with `model(pixel_values) -> logits`.

---

## Step 14: `model/adapters.py`

```python
import json
import os
import torch.nn as nn
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
try:
    from peft import DeloraConfig
    DELORA_AVAILABLE = True
except ImportError:
    DELORA_AVAILABLE = False

# Runtime target module resolution — eliminates hardcoded assumptions
PREFERRED_TARGET_CANDIDATES = [
    ["q_proj", "v_proj"],          # DINOv3 ViT (confirmed from transformers v5.3.0 source)
    ["query", "value"],            # DINOv2 / classic ViT
    ["query", "key", "value"],     # Broader classic ViT variant
]

def resolve_target_modules(backbone, target_modules):
    """Resolve 'auto' target_modules from actual backbone linear layer names."""
    if isinstance(target_modules, list):
        return target_modules
    if target_modules == "all-linear":
        return "all-linear"

    linear_names = [n for n, m in backbone.named_modules() if isinstance(m, nn.Linear)]

    if target_modules == "auto":
        for candidate in PREFERRED_TARGET_CANDIDATES:
            if all(any(n.endswith(s) for n in linear_names) for s in candidate):
                return candidate
        return "all-linear"  # safe fallback

    raise ValueError(f"Unsupported target_modules: {target_modules}")

def apply_adapter(model, config):
    """Apply LoRA/DoRA/DeLoRA to model.backbone only — classifier is outside PEFT."""
    if config.adapter_method == "none":
        return model

    # 1. Resolve target modules from actual backbone
    resolved = resolve_target_modules(model.backbone, config.target_modules)
    # Persist for reproducibility
    out_path = os.path.join(config.output_root, config.run_name)
    os.makedirs(out_path, exist_ok=True)
    with open(os.path.join(out_path, "resolved_target_modules.json"), "w") as f:
        json.dump({
            "resolved": resolved,
            "all_linear": [n for n, m in model.backbone.named_modules() if isinstance(m, nn.Linear)],
        }, f, indent=2)

    # 2. Build adapter config
    if config.adapter_method == "delora" and DELORA_AVAILABLE:
        adapter_config = DeloraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=resolved,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
    else:
        extra_kwargs = {}
        if getattr(config, "init_lora_weights", None) == "eva":
            from peft import EvaConfig
            extra_kwargs["init_lora_weights"] = "eva"
            extra_kwargs["eva_config"] = EvaConfig(
                rho=2.0,
                whiten=True,                   # beneficial for vision domain
                adjust_scaling_factors=True,   # normalize gradient scale across layers
                use_label_mask=False,          # REQUIRED for image classification
            )
        if getattr(config, "rank_pattern", None):
            extra_kwargs["rank_pattern"] = config.rank_pattern
        if getattr(config, "alpha_pattern", None):
            extra_kwargs["alpha_pattern"] = config.alpha_pattern

        adapter_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=resolved,
            bias="none",
            use_dora=(config.adapter_method == "dora"),
            task_type=TaskType.FEATURE_EXTRACTION,
            **extra_kwargs,
        )

    # 3. enable_input_require_grads BEFORE get_peft_model (PEFT maintainer recommended)
    model.backbone.enable_input_require_grads()

    # 4. Wrap BACKBONE only — classifier head is outside PEFT
    model.backbone = get_peft_model(model.backbone, adapter_config)
    model.backbone.print_trainable_parameters()

    # NOTE: gradient_checkpointing_enable() handled by Trainer via TrainingArguments
    return model

def save_peft_model(model, path):
    """Save PEFT adapter + classifier head separately."""
    import torch
    os.makedirs(path, exist_ok=True)
    model.backbone.save_pretrained(os.path.join(path, "backbone_adapter"))
    torch.save(
        {"classifier": model.classifier.state_dict()},
        os.path.join(path, "classifier_head.pt"),
    )

def load_peft_model(model, path, merge=True):
    """Load PEFT adapter and classifier head."""
    import torch
    model.backbone = PeftModel.from_pretrained(
        model.backbone, os.path.join(path, "backbone_adapter")
    )
    head_state = torch.load(os.path.join(path, "classifier_head.pt"), weights_only=True)
    model.classifier.load_state_dict(head_state["classifier"])
    if merge:
        model.backbone = model.backbone.merge_and_unload()
    return model
```

---

## Step 15: `model/losses.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, labels, reduction="mean"):
        # Soft labels (from CutMix/MixUp): shape [B, 2]
        if labels.dtype == torch.float32 and labels.dim() > 1:
            return self._soft_focal(logits, labels, reduction)
        # Hard labels: shape [B]
        return self._hard_focal(logits, labels, reduction)

    def _hard_focal(self, logits, labels, reduction="mean"):
        # Apply label smoothing if configured
        if self.label_smoothing > 0:
            num_classes = logits.size(-1)
            smooth = torch.full_like(logits, self.label_smoothing / num_classes)
            smooth.scatter_(1, labels.unsqueeze(1), 1.0 - self.label_smoothing + self.label_smoothing / num_classes)
            return self._soft_focal(logits, smooth, reduction)
        ce = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        if reduction == "sum":
            return (focal_weight * ce).sum()
        return (focal_weight * ce).mean()

    def _soft_focal(self, logits, soft_labels, reduction="mean"):
        log_probs = F.log_softmax(logits, dim=-1)
        ce = -(soft_labels * log_probs).sum(dim=-1)
        probs = torch.exp(-ce)
        focal_weight = self.alpha * (1 - probs) ** self.gamma
        if reduction == "sum":
            return (focal_weight * ce).sum()
        return (focal_weight * ce).mean()

def build_loss(config):
    if config.loss_type == "focal":
        return FocalLoss(
            alpha=config.focal_alpha,
            gamma=config.focal_gamma,
            label_smoothing=config.label_smoothing,
        )
    elif config.loss_type == "asl":
        # Use timm's battle-tested implementation (NOT custom)
        from timm.loss import AsymmetricLossSingleLabel
        return AsymmetricLossSingleLabel(gamma_pos=1, gamma_neg=4, eps=0.1)
    elif config.loss_type == "ce":
        return nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    elif config.loss_type == "weighted_ce":
        weights = torch.tensor([0.83, 0.17])  # inverse freq
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing)
    raise ValueError(f"Unknown loss: {config.loss_type}")

def make_compute_loss_func(loss_fn):
    """Canonical transformers v5 compute_loss_func with correct gradient accumulation."""
    def compute_loss_func(outputs, labels, num_items_in_batch=None):
        logits = outputs.logits
        # Use sum reduction when num_items_in_batch is provided (grad accum),
        # mean reduction otherwise (eval, or no grad accum)
        if num_items_in_batch is not None:
            if hasattr(loss_fn, 'forward') and 'reduction' in loss_fn.forward.__code__.co_varnames:
                loss = loss_fn(logits, labels, reduction="sum")
            else:
                loss = loss_fn(logits, labels)
            # Cast to same device as loss to avoid CPU/CUDA mismatch
            n = torch.tensor(num_items_in_batch, dtype=loss.dtype, device=loss.device)
            loss = loss / n
        else:
            loss = loss_fn(logits, labels)
        return loss
    return compute_loss_func
```

---

## Step 16: `model/ema.py`

```python
import torch
from transformers import TrainerCallback

class EMACallback(TrainerCallback):
    """
    EMA as a Trainer callback. Pure eager Python — no torch.compile conflicts.
    Adapted from existing ema.py with adaptive warmup.

    NOTE: All callback methods should be decorated with @torch._dynamo.disable
    to prevent torch.compile from tracing into EMA logic (causes graph breaks).
    """
    def __init__(self, decay=0.9999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self._step = 0

    @torch._dynamo.disable
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch._dynamo.disable
    def on_step_end(self, args, state, control, model=None, **kwargs):
        self._step += 1
        decay = min(self.decay, (1 + self._step) / (10 + self._step))
        for name, param in model.named_parameters():
            if param.requires_grad:
                if name not in self.shadow:
                    # Lazy-init for params added after on_train_begin (e.g. LoRA)
                    self.shadow[name] = param.data.clone()
                else:
                    self.shadow[name] = decay * self.shadow[name] + (1 - decay) * param.data

    @torch._dynamo.disable
    def on_evaluate(self, args, state, control, model=None, **kwargs):
        # Swap in EMA weights for evaluation
        self._apply_shadow(model)

    @torch._dynamo.disable
    def on_log(self, args, state, control, model=None, **kwargs):
        # Restore training weights after eval logging
        if self.backup:
            self._restore(model)

    @torch._dynamo.disable
    def on_train_end(self, args, state, control, model=None, **kwargs):
        # Copy EMA weights into model permanently for saving
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])

    def _apply_shadow(self, model):
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def _restore(self, model):
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        return {"shadow": self.shadow, "decay": self.decay, "step": self._step}

    def load_state_dict(self, state_dict):
        self.shadow = state_dict["shadow"]
        self.decay = state_dict["decay"]
        self._step = state_dict.get("step", 0)
```

---

## Step 17: `model/soup.py`

Adapt from existing `optimizations_2026/model_soup.py`. Key functions:

```python
import torch
from pathlib import Path

def uniform_soup(model, checkpoint_paths):
    """Average state dicts from multiple checkpoints."""
    state = model.state_dict()
    float_keys = {k for k, v in state.items() if v.is_floating_point()}
    avg = {k: torch.zeros_like(v) for k, v in state.items() if k in float_keys}

    for path in checkpoint_paths:
        ckpt = torch.load(path, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt.get("model", ckpt))
        for k in avg:
            if k in sd:
                avg[k] += sd[k]

    for k in avg:
        avg[k] /= len(checkpoint_paths)

    merged = {**state, **avg}
    model.load_state_dict(merged, strict=False)

def greedy_soup(model, checkpoint_paths, val_fn):
    """
    Iteratively add checkpoints only if they improve val metric.

    Args:
        model: model instance
        checkpoint_paths: list of paths, sorted by val metric descending
        val_fn: function(model) -> float (higher is better)

    Returns:
        list of checkpoint paths included in final soup
    """
    # Start with best checkpoint
    best_ckpt = torch.load(checkpoint_paths[0], map_location="cpu")
    sd = best_ckpt.get("state_dict", best_ckpt.get("model", best_ckpt))
    model.load_state_dict(sd, strict=False)
    best_score = val_fn(model)
    included = [checkpoint_paths[0]]

    for path in checkpoint_paths[1:]:
        current_state = {k: v.clone() for k, v in model.state_dict().items()}
        # Try adding this checkpoint
        uniform_soup(model, included + [path])
        score = val_fn(model)

        if score > best_score:
            best_score = score
            included.append(path)
        else:
            model.load_state_dict(current_state, strict=False)

    return included

def load_adapter_weights(checkpoint_dir):
    """Load adapter weights, auto-detecting safetensors vs bin format."""
    import os
    st_path = os.path.join(checkpoint_dir, "backbone_adapter", "adapter_model.safetensors")
    bin_path = os.path.join(checkpoint_dir, "backbone_adapter", "adapter_model.bin")
    if os.path.exists(st_path):  # PEFT 0.9+ default format
        import safetensors.torch
        return safetensors.torch.load_file(st_path, device="cpu")
    return torch.load(bin_path, map_location="cpu", weights_only=True)

ADAPTER_PREFIXES = ("lora_A", "lora_B", "lora_magnitude_vector", "delora_")

def greedy_soup_peft(base_model, checkpoint_dirs, val_fn):
    """PEFT-aware greedy soup: averages adapter weights AND classifier head."""
    import os

    best_val = -float("inf")
    included = []
    soup_adapter_weights = None
    soup_head_weights = None

    for ckpt_dir in checkpoint_dirs:
        # Load adapter weights (safetensors or bin)
        raw_weights = load_adapter_weights(ckpt_dir)
        adapter_weights = {k: v.clone() for k, v in raw_weights.items()
                          if any(pfx in k for pfx in ADAPTER_PREFIXES)}
        # Load head
        head_state = torch.load(os.path.join(ckpt_dir, "classifier_head.pt"), weights_only=True)
        head_weights = head_state["classifier"]

        if soup_adapter_weights is None:
            soup_adapter_weights = adapter_weights
            soup_head_weights = head_weights
        else:
            # Try averaging with this checkpoint
            trial_adapter = {k: (soup_adapter_weights[k] * len(included) + adapter_weights[k]) / (len(included) + 1)
                           for k in soup_adapter_weights}
            trial_head = {k: (soup_head_weights[k] * len(included) + head_weights[k]) / (len(included) + 1)
                        for k in soup_head_weights}
            # Load trial weights
            base_model.backbone.load_state_dict({**base_model.backbone.state_dict(), **trial_adapter}, strict=False)
            base_model.classifier.load_state_dict(trial_head)

        score = val_fn(base_model)
        if score > best_val:
            best_val = score
            soup_adapter_weights = trial_adapter if len(included) > 0 else adapter_weights
            soup_head_weights = trial_head if len(included) > 0 else head_weights
            included.append(ckpt_dir)

    return included
```

---

## Step 18: `train/metrics.py`

```python
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    matthews_corrcoef, roc_auc_score, confusion_matrix,
)

def compute_metrics(eval_pred):
    """
    For HF Trainer. Threshold sweep on balanced_accuracy.
    """
    logits, labels = eval_pred
    probs = _softmax(logits)[:, 1]

    # Sweep thresholds
    best_threshold, best_bal_acc = 0.5, 0
    for t in np.arange(0.05, 0.95, 0.01):
        preds = (probs > t).astype(int)
        bal_acc = balanced_accuracy_score(labels, preds)
        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            best_threshold = t

    preds = (probs > best_threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    mcc = matthews_corrcoef(labels, preds)
    acc = accuracy_score(labels, preds)

    try:
        auroc = roc_auc_score(labels, probs)
    except ValueError:
        auroc = 0.0

    return {
        "accuracy": acc,
        "balanced_accuracy": best_bal_acc,
        "mcc": mcc,
        "precision": p,
        "recall": r,
        "f1": f1,
        "auroc": auroc,
        "best_threshold": best_threshold,
    }

def compute_slice_metrics(probs, labels, sources, threshold):
    """Per-source metrics breakdown."""
    results = {}
    unique_sources = set(sources)
    for src in unique_sources:
        mask = [s == src for s in sources]
        src_probs = probs[mask]
        src_labels = labels[mask]
        src_preds = (src_probs > threshold).astype(int)
        results[src] = {
            "n": int(sum(mask)),
            "accuracy": float(accuracy_score(src_labels, src_preds)),
            "balanced_accuracy": float(balanced_accuracy_score(src_labels, src_preds)),
            "mcc": float(matthews_corrcoef(src_labels, src_preds)),
        }
    return results

def _softmax(logits):
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
```

---

## Step 19: `train/calibration/platt_scaling.py`

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

class PlattScaling:
    def __init__(self):
        self.lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        self.fitted = False

    def fit(self, logits_2d: np.ndarray, labels: np.ndarray):
        """logits_2d: shape [N, 2] — [logit_neg, logit_pos]"""
        self.lr.fit(logits_2d, labels)
        self.fitted = True
        return self

    def predict_proba(self, logits_2d: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ValueError("PlattScaling not fitted")
        return self.lr.predict_proba(logits_2d)
```

---

## Step 20: `train/calibration/__init__.py`

```python
import numpy as np
from sklearn.metrics import brier_score_loss
from loguru import logger

def compute_ece(probs, labels, n_bins=15):
    """Expected Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        avg_conf = probs[mask].mean()
        avg_acc = labels[mask].mean()
        ece += mask.sum() / len(probs) * abs(avg_conf - avg_acc)
    return float(ece)

def select_best_calibration(val_probs_raw, val_probs_cal, val_labels):
    """
    Compare raw vs calibrated using ECE + Brier score.
    Return "calibrated" if both improve. Return "raw" otherwise.
    """
    val_labels = np.array(val_labels)
    val_probs_raw = np.array(val_probs_raw)
    val_probs_cal = np.array(val_probs_cal)

    brier_raw = brier_score_loss(val_labels, val_probs_raw)
    brier_cal = brier_score_loss(val_labels, val_probs_cal)
    ece_raw = compute_ece(val_probs_raw, val_labels)
    ece_cal = compute_ece(val_probs_cal, val_labels)

    if brier_cal < brier_raw and ece_cal < ece_raw:
        logger.info(f"Calibration improved: brier {brier_raw:.4f}->{brier_cal:.4f}, ECE {ece_raw:.4f}->{ece_cal:.4f}")
        return "calibrated", {"brier": brier_cal, "ece": ece_cal}
    else:
        logger.warning(
            f"Calibration degraded: brier {brier_raw:.4f}->{brier_cal:.4f}, "
            f"ECE {ece_raw:.4f}->{ece_cal:.4f}. Using raw probabilities."
        )
        return "raw", {"brier": brier_raw, "ece": ece_raw}
```

Port `enhanced_calibrator.py`, `ats_cp.py`, and `domain_aware_calibrator.py` from the prior project into this directory. They import from `.platt_scaling` which is now provided above.

---

## Step 21: `train/trainer_factory.py`

```python
import multiprocessing
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback
from model.losses import build_loss, make_compute_loss_func
from model.ema import EMACallback
from data.collators import CutMixMixUpCollator

def build_trainer(model, config, train_dataset, val_dataset, compute_metrics_fn):
    """
    Build HF Trainer using v5 compute_loss_func hook — no subclassing needed.
    """
    loss_fn = build_loss(config)
    compute_loss_func = make_compute_loss_func(loss_fn)

    args = TrainingArguments(
        output_dir=f"{config.output_root}/{config.run_name}",
        num_train_epochs=config.epochs_peft,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size * 2,
        gradient_accumulation_steps=config.grad_accum,
        gradient_checkpointing=config.gradient_checkpointing,  # Trainer handles this
        learning_rate=config.lr_peft,
        weight_decay=config.weight_decay,
        adam_epsilon=config.adam_epsilon,
        max_grad_norm=config.grad_clip,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler,
        bf16=config.bf16,
        torch_compile=config.torch_compile,
        torch_compile_mode=config.compile_mode,
        dataloader_num_workers=min(8, multiprocessing.cpu_count()),
        dataloader_pin_memory=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        save_total_limit=config.save_top_k,
        load_best_model_at_end=True,
        metric_for_best_model="mcc",
        greater_is_better=True,
        remove_unused_columns=False,
        report_to=config.report_to,
    )

    callbacks = [EarlyStoppingCallback(early_stopping_patience=config.early_stopping)]
    if config.use_ema:
        callbacks.append(EMACallback(decay=config.ema_decay))

    collator = None
    if config.mixing_mode != "none":
        collator = CutMixMixUpCollator(mixing_mode=config.mixing_mode)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics_fn,
        compute_loss_func=compute_loss_func,
        # Keep full logits for AUROC/ECE/Brier — DO NOT argmax here
        preprocess_logits_for_metrics=lambda logits, labels: logits.detach().cpu(),
        callbacks=callbacks,
        data_collator=collator,
    )
    return trainer
```

---

## Step 22: `train/evaluator.py`

```python
import json
import numpy as np
import torch
from pathlib import Path
from train.metrics import compute_slice_metrics, _softmax
from train.calibration import compute_ece, select_best_calibration
from sklearn.metrics import brier_score_loss

class Evaluator:
    def __init__(self, model, processor, config, calibrator=None, tta=None):
        self.model = model
        self.processor = processor
        self.config = config
        self.calibrator = calibrator
        self.tta = tta

    @torch.no_grad()
    def collect_logits(self, dataset):
        """Collect all logits, labels, and domains from a dataset."""
        self.model.eval()
        device = next(self.model.parameters()).device
        all_logits, all_labels, all_domains = [], [], []

        for sample in dataset:
            pv = sample["pixel_values"].unsqueeze(0).to(device)
            outputs = self.model(pv)
            logits = (outputs["logits"] if isinstance(outputs, dict) else outputs.logits).cpu().numpy()
            all_logits.append(logits[0])
            all_labels.append(sample["label"])
            all_domains.append(sample.get("domain_type", "unknown"))

        return np.array(all_logits), np.array(all_labels), all_domains

    def run_eval_matrix(self, dataset, output_dir):
        """Run full eval: raw/calibrated x no-TTA/TTA."""
        logits, labels, domains = self.collect_logits(dataset)
        probs = _softmax(logits)[:, 1]
        results = {}

        # Raw, no TTA
        results["raw_no_tta"] = self._eval_at(probs, labels, domains, "raw_no_tta")

        # Calibrated, no TTA
        if self.calibrator:
            cal_probs = np.array([
                self.calibrator.calibrate(p, is_synthetic=(d == "synthetic"))
                for p, d in zip(probs, domains)
            ])
            results["cal_no_tta"] = self._eval_at(cal_probs, labels, domains, "cal_no_tta")
            # Calibration comparison
            policy, cal_metrics = select_best_calibration(probs, cal_probs, labels)
            results["calibration_policy"] = policy
            results["calibration_comparison"] = cal_metrics

        # Save
        path = Path(output_dir) / "eval_matrix.json"
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        return results

    def _eval_at(self, probs, labels, domains, name):
        from train.metrics import compute_metrics as _cm
        # Find best threshold
        best_t, best_bal = 0.5, 0
        for t in np.arange(0.05, 0.95, 0.01):
            preds = (probs > t).astype(int)
            from sklearn.metrics import balanced_accuracy_score
            bal = balanced_accuracy_score(labels, preds)
            if bal > best_bal:
                best_bal = bal
                best_t = t

        preds = (probs > best_t).astype(int)
        from sklearn.metrics import accuracy_score, matthews_corrcoef, precision_recall_fscore_support
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")

        metrics = {
            "accuracy": float(accuracy_score(labels, preds)),
            "balanced_accuracy": float(best_bal),
            "mcc": float(matthews_corrcoef(labels, preds)),
            "precision": float(p), "recall": float(r), "f1": float(f1),
            "threshold": float(best_t),
            "ece": compute_ece(probs, labels),
            "brier": float(brier_score_loss(labels, probs)),
        }
        # Slice metrics
        metrics["slices"] = compute_slice_metrics(probs, labels, domains, best_t)
        return metrics
```

---

## Step 23: `train/run.py` — The Orchestrator

```python
"""
Main training orchestrator.

Usage:
    python -m roadwork_classifier.train.run train --experiment dinov3_lora_baseline
    python -m roadwork_classifier.train.run eval --run runs/dinov3_lora_baseline
    python -m roadwork_classifier.train.run smoke --experiment dinov3_lora_baseline
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from config.experiments import get_experiment
from config.base import TrainConfig
from data.datasets import load_natix
from data.transforms import build_train_transform, build_eval_transform, make_transform_fn
from data.metadata import tag_domain
from model.registry import build_model
from model.adapters import apply_adapter, save_peft_model, load_peft_model
from model.dinov3 import DINOv3Classifier, freeze_backbone, unfreeze_backbone, unfreeze_last_n_blocks
from model.soup import greedy_soup, uniform_soup, greedy_soup_peft
from train.metrics import compute_metrics
from train.trainer_factory import build_trainer
from train.evaluator import Evaluator

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def train(config: TrainConfig):
    run_dir = Path(config.output_root) / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config
    import dataclasses
    with open(run_dir / "config_resolved.json", "w") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)

    # Save library versions
    _save_versions(run_dir)

    # === Load data (3-way val split) ===
    ds = load_natix(config)
    ds = ds.map(tag_domain)  # Add domain_type column

    # === Load model ===
    processor, model = build_model(config)

    # === Build transforms ===
    size = config.image_size
    train_tf = build_train_transform(processor.image_mean, processor.image_std, size, config)
    eval_tf = build_eval_transform(processor.image_mean, processor.image_std, size)

    ds["train"] = ds["train"].with_transform(make_transform_fn(train_tf, "train"))
    ds["val_model"] = ds["val_model"].with_transform(make_transform_fn(eval_tf, "val"))
    ds["val_calib"] = ds["val_calib"].with_transform(make_transform_fn(eval_tf, "val"))
    ds["test"] = ds["test"].with_transform(make_transform_fn(eval_tf, "test"))

    # === Stage 0: Smoke Test ===
    if config.epochs_smoke > 0:
        print("=== Stage 0: Smoke Test ===")
        smoke_model = apply_adapter(model, config) if config.adapter_method != "none" else model
        freeze_backbone(smoke_model)
        smoke_config = TrainConfig(**{**dataclasses.asdict(config),
            "epochs_peft": config.epochs_smoke,
            "torch_compile": False,
            "run_name": f"{config.run_name}_smoke",
        })
        trainer = build_trainer(smoke_model, smoke_config, ds["train"], ds["val_model"], compute_metrics)
        trainer.train()
        # Smoke test verification checks
        smoke_metrics = trainer.evaluate(eval_dataset=ds["val_model"])
        assert smoke_metrics.get("eval_loss", 99) < 10, "Smoke: loss exploded"
        assert "eval_mcc" in smoke_metrics, "Smoke: MCC metric missing"
        assert "eval_balanced_accuracy" in smoke_metrics, "Smoke: balanced_accuracy missing"
        assert isinstance(model, DINOv3Classifier), "Smoke: model is not DINOv3Classifier"
        assert hasattr(model, "backbone"), "Smoke: model missing backbone"
        assert hasattr(model, "classifier"), "Smoke: model missing classifier"
        assert any(p.requires_grad for p in model.classifier.parameters()), "Smoke: classifier head not trainable"
        # Gradient proof: verify at least one adapter param has nonzero .grad
        if config.adapter_method != "none":
            has_grad = any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in smoke_model.backbone.parameters() if p.requires_grad
            )
            assert has_grad, "Smoke: no adapter param has nonzero gradient — LoRA may not be applied"
        assert config.num_labels == 2, "Smoke: wrong num_labels"
        assert config.loss_type in ("focal", "asl", "ce", "weighted_ce"), "Smoke: unknown loss_type"
        print("Smoke test passed — all checks OK.")

    # === Stage 1: PEFT ===
    print("=== Stage 1: PEFT Training ===")
    model = apply_adapter(model, config)
    freeze_backbone(model)

    # EVA LoRA: data-driven SVD init (must happen AFTER apply_adapter, BEFORE train)
    if config.adapter_method == "lora" and getattr(config, "init_lora_weights", None) == "eva":
        from peft import initialize_lora_eva_weights

        # Vision-specific prepare functions — EVA defaults are for language modeling
        def vision_prepare_model_inputs_fn(model_input, peft_config):
            return None  # no mask needed for image classification

        def vision_prepare_layer_inputs_fn(layer_input, model_input, layer_name):
            x = layer_input[0]  # (B, N, D)
            return x.reshape(-1, x.shape[-1])  # (B*N, D) — 2D required by EVA SVD

        from torch.utils.data import DataLoader
        train_dataloader = DataLoader(ds["train"], batch_size=config.batch_size, shuffle=True)
        initialize_lora_eva_weights(
            model.backbone,
            dataloader=train_dataloader,
            prepare_model_inputs_fn=vision_prepare_model_inputs_fn,
            prepare_layer_inputs_fn=vision_prepare_layer_inputs_fn,
        )
        print("EVA LoRA weights initialized from data-driven SVD.")

    trainer = build_trainer(model, config, ds["train"], ds["val_model"], compute_metrics)
    trainer.train()
    save_peft_model(model, str(run_dir / "stage1_best"))

    # === Stage 1 Eval ===
    metrics = trainer.evaluate(eval_dataset=ds["val_model"])
    with open(run_dir / "val_metrics_stage1.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Stage 1 val: balanced_acc={metrics.get('eval_balanced_accuracy', 'N/A')}")

    # === Post-training: Calibration (use val_calib, NOT val_model) ===
    if config.use_calibration:
        print("=== Fitting Calibration on val_calib ===")
        evaluator = Evaluator(model, processor, config)
        eval_results = evaluator.run_eval_matrix(ds["val_calib"], str(run_dir))

        # Save threshold
        best_threshold = eval_results.get("cal_no_tta", eval_results["raw_no_tta"])["threshold"]
        with open(run_dir / "threshold.json", "w") as f:
            json.dump({"threshold": best_threshold}, f)

    # === Model Soup (uses val_model for selection) ===
    if config.soup_strategy != "none":
        print(f"=== Model Soup ({config.soup_strategy}) ===")
        ckpt_dirs = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        ckpt_dirs = [str(p) for p in ckpt_dirs]

        if len(ckpt_dirs) >= 2:
            if config.soup_strategy == "greedy":
                def val_fn(m):
                    m.eval()
                    r = trainer.evaluate(eval_dataset=ds["val_model"])
                    return r.get("eval_mcc", 0)
                included = greedy_soup_peft(model, ckpt_dirs, val_fn)
                print(f"Greedy soup: {len(included)}/{len(ckpt_dirs)} checkpoints")
            else:
                uniform_soup(model, ckpt_dirs)
                print(f"Uniform soup: {len(ckpt_dirs)} checkpoints")

            soup_dir = run_dir / "soup"
            soup_dir.mkdir(exist_ok=True)
            save_peft_model(model, str(soup_dir))

    # === Final Test Eval ===
    print("=== Final Test Evaluation ===")
    test_metrics = trainer.evaluate(eval_dataset=ds["test"])
    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"Final test: balanced_acc={test_metrics.get('eval_balanced_accuracy', 'N/A')}")

    print(f"Done. All artifacts saved to {run_dir}")

def _save_versions(run_dir):
    import transformers, peft, datasets
    versions = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
    }
    with open(run_dir / "versions.json", "w") as f:
        json.dump(versions, f, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "eval", "smoke"])
    parser.add_argument("--experiment", type=str, default="dinov3_lora_baseline")
    parser.add_argument("--run", type=str, default=None)
    args = parser.parse_args()

    if args.action == "train":
        config = get_experiment(args.experiment)
        train(config)
    elif args.action == "smoke":
        config = get_experiment(args.experiment)
        config.epochs_peft = 1
        config.torch_compile = False
        train(config)

if __name__ == "__main__":
    main()
```

---

## Step 24: `infer/tta.py`

Copy from `optimizations_2026/tta.py` almost as-is. It already has:
- `TTAConfig` dataclass with scales, hflip, vflip, max_views, reduction
- `ClassificationTTA` with `_generate_views()`, `_aggregate()`, `predict()`
- Snap sizes to patch stride multiples
- Geometric mean reduction

Only change: make `min_resolution_step` configurable from config (default 16 for DINOv3, 16 for C-RADIO).

---

## Step 25: `infer/predict.py`

```python
"""
Production inference API.

CLI:
    python -m roadwork_classifier.infer.predict \
        --run-dir runs/dinov3_lora_baseline/soup \
        --images img1.jpg img2.jpg

Library:
    from roadwork_classifier.infer.predict import predict
    result = predict("road.jpg", "runs/dinov3_lora_baseline/soup")
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from transformers import AutoImageProcessor
from data.transforms import build_eval_transform
from infer.tta import ClassificationTTA, TTAConfig

def predict(image_path, run_dir, use_tta="auto"):
    """
    Args:
        image_path: path to image
        run_dir: path to run directory with model + artifacts
        use_tta: "off" | "light" | "full" | "auto"
    """
    run_dir = Path(run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model: build DINOv3Classifier, then load backbone adapter + classifier head
    import json as _json
    config_path = run_dir.parent / "config_resolved.json" if not (run_dir / "config_resolved.json").exists() else run_dir / "config_resolved.json"
    from config.base import TrainConfig
    from model.dinov3 import DINOv3Classifier
    from model.adapters import load_peft_model

    resolved = _json.loads(config_path.read_text())
    config_obj = TrainConfig(**{k: v for k, v in resolved.items() if k in TrainConfig.__dataclass_fields__})

    processor = AutoImageProcessor.from_pretrained(config_obj.model_name)
    model = DINOv3Classifier(config_obj)
    model = load_peft_model(model, str(run_dir), merge=True)
    model = model.to(device)
    model.eval()

    # Load artifacts
    threshold = json.loads((run_dir / "threshold.json").read_text())["threshold"]

    calibrator = None
    calibration_policy = "raw"
    if (run_dir / "calibrator.pkl").exists():
        with open(run_dir / "calibrator.pkl", "rb") as f:
            calibrator = pickle.load(f)
    if (run_dir / "calibration_policy.json").exists():
        calibration_policy = json.loads((run_dir / "calibration_policy.json").read_text())["policy"]

    # Preprocess
    size = processor.size.get("shortest_edge", processor.size.get("height", 224))
    eval_tf = build_eval_transform(processor.image_mean, processor.image_std, size)
    img = Image.open(image_path).convert("RGB")
    augmented = eval_tf(image=np.array(img))
    pixel_values = augmented["image"].unsqueeze(0).to(device)

    # Forward
    with torch.no_grad():
        outputs = model(pixel_values)
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        prob = torch.softmax(logits, dim=-1)[0, 1].item()

    # Uncertainty-triggered TTA
    tta_triggered = False
    num_views = 1
    uncertainty_interval = [prob, prob]

    if use_tta == "auto" and calibrator and hasattr(calibrator, "should_trigger_tta"):
        if calibrator.should_trigger_tta(prob, threshold=0.15):
            use_tta = "full"

    if use_tta in ("light", "full"):
        scales = [1.0] if use_tta == "light" else [0.8, 1.0, 1.2]
        tta = ClassificationTTA(TTAConfig(scales=scales, hflip=True, reduction="gmean"))
        avg_logits, meta = tta.predict(model, pixel_values)
        prob = meta["probs"][0, 1].item()
        num_views = meta["num_views"]
        tta_triggered = True

    # Calibrate
    prob_calibrated = prob
    cal_method = "raw"
    conformal_valid = True

    if calibrator and calibration_policy == "calibrated":
        prob_calibrated = calibrator.calibrate(prob, is_synthetic=False)
        cal_method = "domain_aware"
        # Venn-ABERS uncertainty
        if hasattr(calibrator, "get_uncertainty_interval"):
            p0, p1 = calibrator.get_uncertainty_interval(prob)
            uncertainty_interval = [float(p0), float(p1)]
        # Conformal validity
        if hasattr(calibrator, "is_conformal_valid"):
            conformal_valid = calibrator.is_conformal_valid(prob)

    final_prob = prob_calibrated if cal_method != "raw" else prob
    label = 1 if final_prob > threshold else 0

    return {
        "label": label,
        "label_name": "roadwork" if label == 1 else "negative",
        "prob_roadwork": float(prob),
        "prob_calibrated": float(prob_calibrated),
        "uncertainty_interval": uncertainty_interval,
        "uncertainty_width": float(uncertainty_interval[1] - uncertainty_interval[0]),
        "tta_triggered": tta_triggered,
        "conformal_valid": conformal_valid,
        "confidence_level": 0.95,
        "calibration_method": cal_method,
        "threshold_used": threshold,
        "num_views": num_views,
        "run_dir": str(run_dir),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--tta", default="auto", choices=["off", "light", "full", "auto"])
    args = parser.parse_args()

    for img_path in args.images:
        result = predict(img_path, args.run_dir, use_tta=args.tta)
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
```

---

## Step 26: `reports/error_mining.py`

```python
import json
import numpy as np
from pathlib import Path

def export_errors(probs, labels, threshold, dataset, output_dir, top_n=50):
    """Export FP, FN, uncertain, high-loss samples."""
    preds = (probs > threshold).astype(int)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # False positives: predicted roadwork but actually negative
    fps = [(i, probs[i]) for i in range(len(labels)) if preds[i] == 1 and labels[i] == 0]
    fps.sort(key=lambda x: x[1], reverse=True)
    _save(output_dir / "false_positives.json", fps[:top_n], dataset)

    # False negatives: predicted negative but actually roadwork
    fns = [(i, probs[i]) for i in range(len(labels)) if preds[i] == 0 and labels[i] == 1]
    fns.sort(key=lambda x: x[1])
    _save(output_dir / "false_negatives.json", fns[:top_n], dataset)

    # Uncertain: within 0.1 of threshold
    uncertain = [(i, probs[i]) for i in range(len(labels))
                 if abs(probs[i] - threshold) < 0.1]
    uncertain.sort(key=lambda x: abs(x[1] - threshold))
    _save(output_dir / "uncertain_samples.json", uncertain[:top_n], dataset)

    return {
        "num_fp": len(fps),
        "num_fn": len(fns),
        "num_uncertain": len(uncertain),
    }

def _save(path, items, dataset):
    records = []
    for idx, prob in items:
        record = {"idx": idx, "prob_roadwork": float(prob)}
        if hasattr(dataset, "__getitem__"):
            sample = dataset[idx]
            record["label"] = int(sample.get("label", -1))
            record["source"] = sample.get("source", "unknown")
            record["domain"] = sample.get("domain_type", "unknown")
        records.append(record)
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
```

---

## Step 27: `reports/galleries.py`

```python
from pathlib import Path

def generate_html_gallery(items, dataset, title, output_path):
    """
    Generate a simple HTML gallery for visual review.

    items: list of (idx, prob) tuples
    dataset: HF dataset to get images from
    """
    html = f"<html><head><title>{title}</title></head><body>"
    html += f"<h1>{title} ({len(items)} samples)</h1>"
    html += "<div style='display:flex;flex-wrap:wrap;gap:10px;'>"

    for idx, prob in items[:100]:  # Cap at 100
        sample = dataset[idx]
        img = sample["image"]
        label = sample.get("label", "?")
        source = sample.get("source", "?")
        domain = sample.get("domain_type", "?")

        # Save image to temp
        img_name = f"sample_{idx}.jpg"
        img_dir = Path(output_path).parent / "gallery_images"
        img_dir.mkdir(exist_ok=True)
        img.save(img_dir / img_name)

        html += f"""
        <div style='border:1px solid #ccc;padding:5px;width:250px;'>
            <img src='gallery_images/{img_name}' width='240'>
            <p>idx={idx} prob={prob:.3f}<br>label={label} src={source} dom={domain}</p>
        </div>
        """

    html += "</div></body></html>"
    Path(output_path).write_text(html)
```

---

## Step 28: `reports/export.py`

```python
import json
from pathlib import Path

def save_run_artifacts(run_dir, **kwargs):
    """Save all metrics and artifacts for a run."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    for name, data in kwargs.items():
        path = run_dir / f"{name}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
```

---

## Full Run Commands

### First time setup on a rented GPU:
```bash
git clone <your-repo>
cd driver
pip install -r roadwork_classifier/requirements.txt
```

### Smoke test:
```bash
python -m roadwork_classifier.train.run smoke --experiment dinov3_lora_baseline
```

### Full training:
```bash
python -m roadwork_classifier.train.run train --experiment dinov3_lora_baseline
```

### Compare with C-RADIO baseline:
```bash
python -m roadwork_classifier.train.run train --experiment cradiov4_full_ft
```

### Inference:
```bash
python -m roadwork_classifier.infer.predict \
    --run-dir runs/dinov3_lora_baseline/soup \
    --images test1.jpg test2.jpg \
    --tta auto
```

### Data quality check (run after Stage 1):
```python
from data.quality import find_exact_duplicates, find_near_duplicates, check_cross_split_leakage, run_cleanlab, save_quality_report

exact = find_exact_duplicates(ds["train"])
near = find_near_duplicates(ds["train"])
leaks = check_cross_split_leakage(ds)
cleanlab = run_cleanlab(train_labels, train_pred_probs)
save_quality_report("runs/dinov3_lora_baseline", exact, near, leaks, cleanlab)
```

---

## Key Gotchas

1. **drop_path_rate=0.1** — Set this in model config BEFORE loading weights. Missing this costs several accuracy points with PEFT (CVPR 2025). Note: irrelevant on frozen backbone (Stage 1), only matters for Stage 2+ when backbone layers are unfrozen.

2. **Transformers v5** — Use `eval_strategy` not `evaluation_strategy`. Use `compute_loss_func` hook, not Trainer subclass. Pin `transformers==5.3.0` exactly.

3. **EMA + torch.compile** — Decorate EMA callback methods (`on_step_end`, `on_evaluate`, `on_train_end`) with `@torch._dynamo.disable`. Keep EMA in eager Python.

4. **PEFT save/load** — Use `model.backbone.save_pretrained()` / `PeftModel.from_pretrained()`. Save classifier head separately. For inference: `model.backbone.merge_and_unload()` to fuse weights.

5. **Albumentations 2.0+** — `RandomResizedCrop` takes `size=(H,W)` tuple, NOT `height=/width=`. `CoarseDropout` uses `fill=128` (gray), not `fill_value`. Uses numpy arrays, not PIL.

6. **Calibration files** — `enhanced_calibrator.py` imports from `.platt_scaling`. Create `platt_scaling.py` FIRST or you get ImportError.

7. **Domain tagging** — If you cannot reliably tag real vs synthetic, use single `EnhancedCalibrator` directly (skip `DomainAwareCalibrator`).

8. **Soft labels** — When CutMix/MixUp is active, FocalLoss receives `[B, 2]` float labels, not `[B]` long labels. The `_soft_focal` path handles this. Do NOT use `F.binary_cross_entropy_with_logits` for 2-class soft labels — use `-(labels * F.log_softmax(logits, dim=-1)).sum(-1)` with focal weighting instead.

9. **Split manifest** — Always save and reuse split indices. Never silently regenerate splits between runs.

10. **Cleanlab** — Run AFTER training with **out-of-fold** (OOF) 2D `pred_probs` shape `(N, 2)`. Do NOT slice to 1D. Two-phase scan: `prune_by_noise_rate` then `both`, union results.

11. **`target_modules="auto"`** — Resolved at runtime from actual backbone module names. DINOv3 uses `q_proj`/`v_proj`, DINOv2 uses `query`/`value`. Using wrong names silently applies LoRA to zero modules. Result persisted to `resolved_target_modules.json`.

12. **No `DINOv3VitForImageClassification` exists** — You must use `AutoModel` + a custom `DINOv3Classifier` head. `AutoModelForImageClassification` will fail.

13. **PEFT wraps `model.backbone` only** — The classifier head lives outside PEFT and must be saved/loaded separately (`classifier_head.pt`). Soup must average BOTH adapter weights and classifier head.

14. **`DeloraConfig` is a separate class** — It is NOT `use_delora=True` in `LoraConfig`. Import it from `peft` and wrap in `try/except`.

15. **`enable_input_require_grads()`** — Call BEFORE `get_peft_model()`, not after. PEFT maintainer recommended. Trainer handles `gradient_checkpointing_enable()` via TrainingArguments.

16. **ASL** — Use `AsymmetricLossSingleLabel` from `timm.loss` (NOT `AsymmetricLossMultiLabel`). Often beats focal for binary imbalanced classification.

17. **`num_items_in_batch`** — Canonical v5 pattern: `reduction="sum"` + `loss / torch.tensor(num_items_in_batch, dtype=loss.dtype, device=loss.device)`. Cast to loss device to avoid CPU/CUDA mismatch.

18. **`label_smoothing_factor` in TrainingArguments** — Has NO EFFECT when `compute_loss_func` is set. Apply label smoothing inside `losses.py` only.

19. **3-way val split** — `val_model` for training eval/soup, `val_calib` for calibration/threshold. Using same val for soup AND calibration inflates accuracy.

20. **EVA LoRA for vision** — Must override `prepare_model_inputs_fn` and `prepare_layer_inputs_fn` with vision-specific functions. Defaults use attention mask filtering (wrong for images). Set `EvaConfig(use_label_mask=False)`.

21. **PEFT saves safetensors by default since 0.9+** — Soup must auto-detect `adapter_model.safetensors` vs `adapter_model.bin`.

22. **`betacal==1.1.0` may need source build on Python 3.12+** — Wrap import in `try/except` and fall back to Platt scaling if unavailable.

23. **`preprocess_logits_for_metrics`** — Use `logits.detach().cpu()`, NOT `logits.argmax()`. Argmax destroys probability info needed for AUROC, ECE, Brier, threshold sweep.
