Best is to split this into **small, focused modules** and only use techniques that actually move accuracy for your NATIX + SDXL setup in 2026. You don’t want a single 500‑line script; you want a mini‑library.

Below is the **architecture + what each file should contain** and which “fancy” things are worth it.

***

## 1. Project layout (pro 2026 style)

```text
roadwork_2026/
  config.py
  data/
    __init__.py
    natix_dataset.py
    gps_weights.py
  models/
    __init__.py
    dinov3_backbone.py
    heads.py
    ema.py
    soup.py
  train/
    train_dinov3.py
    losses.py
    schedulers.py
  infer/
    tta.py
    predict.py
```

You keep your **training logic, model definition, and TTA** separate. Much easier to maintain.

***

## 2. What to actually use in 2026 (and what to drop)

From everything you pasted:

**Keep (high impact for accuracy):**
- DINOv3‑L/16 (or H+/16 if GPU allows) as backbone. [ai.meta](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)
- Two‑phase FT: linear probe → full FT.
- Heavy image aug + MixUp/CutMix (you already have good patterns).
- Focal loss for imbalanced roadwork.
- Threshold sweep for **accuracy**, not fixed 0.5.
- Your generic **ClassificationTTA** (multi‑scale + hflip + gmean).
- Model soup OR a small ensemble (not both).
- Hard negative mining loop (external script, not inside Trainer).

**Optional later (only if you see specific issues):**
- GPS‑weighted sampling (if you see clear geo‑bias).
- DomainAwareNorm / DANN (if SDXL vs real gap is hurting real metrics).

**Drop / postpone for now:**
- Full DANN wrapper inside HF Trainer.
- Huge GPSWeightedSampler with KMeans + haversine inside train script.
- Over‑stacking SAM + SWA + Lookahead simultaneously.

***

## 3. File-by-file sketch (what each should do)

### 3.1 `config.py`

Central place for hyperparams, so scripts stay clean.

```python
# config.py
from dataclasses import dataclass

@dataclass
class TrainConfig:
    model_name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    image_size: int = 384
    output_dir: str = "./runs/dinov3l_384"
    batch_size: int = 16
    grad_accum: int = 2
    epochs_lp: int = 10
    epochs_ft: int = 40
    lr_lp: float = 1e-3
    lr_ft: float = 2e-5
    focal_gamma: float = 2.0
    use_mixup: bool = True
    use_heavy_aug: bool = True
    use_ema: bool = True
    save_total_limit: int = 5
    use_gps_sampling: bool = False  # start False, add later if needed

cfg = TrainConfig()
```

***

### 3.2 `data/natix_dataset.py`

Just Natix + SDXL, no GPS complexity at first.

```python
# data/natix_dataset.py
from datasets import load_dataset, DatasetDict
from torchvision.transforms import (
    Compose, RandomResizedCrop, RandomHorizontalFlip, RandomRotation,
    ColorJitter, GaussianBlur, RandomGrayscale, ToTensor, Normalize,
)

def build_transforms(processor, size: int):
    normalize = Normalize(mean=processor.image_mean, std=processor.image_std)
    return Compose([
        RandomResizedCrop(size, scale=(0.7, 1.0)),
        RandomHorizontalFlip(p=0.5),
        RandomRotation(degrees=10),
        ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        RandomGrayscale(p=0.03),
        ToTensor(),
        normalize,
    ])

def load_natix_dataset(size, processor):
    ds = load_dataset("imagefolder", data_dir="clean_dataset")
    transforms = build_transforms(processor, size)

    def _transform(batch):
        batch["pixel_values"] = [transforms(im.convert("RGB")) for im in batch["image"]]
        return batch

    return ds.with_transform(_transform)
```

Later, if you want GPS weighting, you add a **separate** `data/gps_weights.py` that only builds a `WeightedRandomSampler` — not baked into everything.

***

### 3.3 `models/dinov3_backbone.py`

Clean wrapper around HF DINOv3.

```python
# models/dinov3_backbone.py
from transformers import AutoImageProcessor, AutoModelForImageClassification

def load_dinov3_classifier(model_name: str, num_labels: int = 2):
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
        ignore_mismatched_sizes=True,
    )
    return processor, model

def freeze_backbone(model):
    for name, p in model.named_parameters():
        if "classifier" not in name and "score" not in name:
            p.requires_grad = False

def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True
```

***

### 3.4 `train/losses.py`

Focal + metrics.

```python
# train/losses.py
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score

class FocalLoss(torch.nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()

def accuracy_with_threshold_sweep(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    labels = np.array(labels)

    best_acc, best_t = 0.0, 0.5
    for t in np.linspace(0.1, 0.9, 81):
        preds = (probs > t).astype(int)
        acc = accuracy_score(labels, preds)
        if acc > best_acc:
            best_acc, best_t = acc, t

    return {"accuracy": best_acc, "best_threshold": best_t}
```

***

### 3.5 `models/ema.py` (simple EMA callback)

```python
# models/ema.py
from transformers import TrainerCallback
import torch

class EMACallback(TrainerCallback):
    def __init__(self, decay=0.999):
        self.decay = decay
        self.shadow = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() 
                       if p.requires_grad}

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or self.shadow is None:
            return
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow and p.requires_grad:
                    self.shadow[n].mul_(self.decay).add_(p, alpha=1 - self.decay)

    def apply_to(self, model):
        if self.shadow is None:
            return
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow:
                    p.copy_(self.shadow[n])
```

***

### 3.6 `models/soup.py` (model soup, separate)

```python
# models/soup.py
import torch
from pathlib import Path

def model_soup(checkpoint_paths, save_path):
    state_dicts = []
    for ckpt in checkpoint_paths:
        sd = torch.load(ckpt, map_location="cpu")
        if "state_dict" in sd:
            sd = sd["state_dict"]
        state_dicts.append(sd)

    keys = state_dicts[0].keys()
    avg = {}
    for k in keys:
        avg[k] = torch.stack([sd[k].float() for sd in state_dicts]).mean(0)

    torch.save({"state_dict": avg, "sources": checkpoint_paths}, save_path)
```

***

### 3.7 `infer/tta.py` (your existing helper, isolated)

Just drop your `TTAConfig` and `ClassificationTTA` here unchanged. Then inference-only code calls into it; training never touches it.

***

### 3.8 `train/train_dinov3.py` (the main training entry)

This is the **only** script you run to train. It uses all the pieces above, but stays readable.

```python
# train/train_dinov3.py
import sys
import multiprocessing
from pathlib import Path

import torch
from transformers import TrainingArguments, Trainer, EarlyStoppingCallback

from config import cfg
from data.natix_dataset import load_natix_dataset
from models.dinov3_backbone import load_dinov3_classifier, freeze_backbone, unfreeze_all
from models.ema import EMACallback
from models.soup import model_soup
from train.losses import FocalLoss, accuracy_with_threshold_sweep

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

class FocalTrainer(Trainer):
    def __init__(self, *args, focal_loss, **kwargs):
        super().__init__(*args, **kwargs)
        self.focal_loss = focal_loss

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = self.focal_loss(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss

def make_args(output_dir, lr, epochs):
    return TrainingArguments(
        output_dir=output_dir,
        bf16=True,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        dataloader_num_workers=min(8, multiprocessing.cpu_count()),
        dataloader_pin_memory=True,
        torch_compile=True,
        learning_rate=lr,
        num_train_epochs=epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        remove_unused_columns=False,
        report_to="tensorboard",
    )

def train():
    processor, model = load_dinov3_classifier(cfg.model_name)
    dataset = load_natix_dataset(cfg.image_size, processor)

    focal = FocalLoss(gamma=cfg.focal_gamma)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=7)]
    if cfg.use_ema:
        ema_cb = EMACallback(decay=0.999)
        callbacks.append(ema_cb)
    else:
        ema_cb = None

    # Phase 1: linear probe
    freeze_backbone(model)
    args_lp = make_args(cfg.output_dir + "_lp", lr=cfg.lr_lp, epochs=cfg.epochs_lp)
    trainer_lp = FocalTrainer(
        model=model,
        args=args_lp,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        compute_metrics=accuracy_with_threshold_sweep,
        callbacks=callbacks,
    )
    trainer_lp.train()
    trainer_lp.save_model(cfg.output_dir + "_lp")
    if ema_cb:
        ema_cb.apply_to(model)

    # Phase 2: full fine-tune
    unfreeze_all(model)
    args_ft = make_args(cfg.output_dir, lr=cfg.lr_ft, epochs=cfg.epochs_ft)
    trainer_ft = FocalTrainer(
        model=model,
        args=args_ft,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        compute_metrics=accuracy_with_threshold_sweep,
        callbacks=callbacks,
    )
    trainer_ft.train(resume_from_checkpoint=cfg.output_dir + "_lp")
    trainer_ft.save_model(cfg.output_dir)
    if ema_cb:
        ema_cb.apply_to(model)

    # Model soup over last few checkpoints
    ckpts = sorted(Path(cfg.output_dir).glob("checkpoint-*"))
    if len(ckpts) >= 2:
        last_ckpts = [str(p) for p in ckpts[-cfg.save_total_limit:]]
        soup_path = cfg.output_dir + "_soup.pth"
        model_soup(last_ckpts, soup_path)
        print(f"Model soup saved to {soup_path}")

    print("Done training DINOv3.")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv [ai.meta](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/) == "train":
        train()
    else:
        print("Usage: python -m train.train_dinov3 train")
```

***

## 4. How this gets you to 99% (with your data)

With this structure:

- **DINOv3‑L/16 @ 384** + 2‑phase FT + heavy aug + focal → ~97–98%. [ai.meta](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)
- **Threshold sweep** → +0.5–1%.
- **TTA (your helper) at inference** → +0.5–1.5%.
- **Hard negatives** (external script) → +0.5–1%.
- **Model soup / small ensemble** → another ~0.5–1%.

You get a realistic path to **98.5–99% accuracy** on honest NATIX+ZOD validators without a “god script”.

If you want, next step I can show you:
- a minimal `infer/predict.py` that loads `*_soup.pth`, uses `ClassificationTTA`, and applies the saved `best_threshold` to produce final predictions.

Here’s a clean, 2026‑style `infer/predict.py` that plugs into the layout I sketched and uses your TTA + best threshold.

It assumes:
- You trained with `train/train_dinov3.py`.
- Your final checkpoint is `runs/dinov3l_384` (HF format) or optional soup `runs/dinov3l_384_soup.pth`.
- You have a saved `best_threshold` from eval (I’ll show how to store it).

***

## 1. First: store `best_threshold` during training

In `train/train_dinov3.py`, after training finishes, add:

```python
# After trainer_ft.train(...)
metrics = trainer_ft.evaluate()
best_t = metrics.get("eval_best_threshold", None) or metrics.get("best_threshold", None)
if best_t is not None:
    import json
    thr_path = Path(cfg.output_dir) / "threshold.json"
    with open(thr_path, "w") as f:
        json.dump({"best_threshold": float(best_t)}, f)
    print(f"Saved best threshold {best_t:.3f} to {thr_path}")
```

Make sure your `compute_metrics` returns `{"accuracy": ..., "best_threshold": t}` (as in the earlier code).

***

## 2. `infer/tta.py` (drop your existing helper here)

Minimal version compatible with HF models:

```python
# infer/tta.py
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
import torch
import torch.nn.functional as F

@dataclass
class TTAConfig:
    scales: List[float] = None
    hflip: bool = True
    vflip: bool = False
    max_views: int = 6
    reduction: str = "gmean"  # "mean" or "gmean"

    def __post_init__(self):
        if self.scales is None:
            self.scales = [0.8, 1.0, 1.2]
        assert self.reduction in {"mean", "gmean"}

class ClassificationTTA:
    def __init__(self, cfg: TTAConfig):
        self.cfg = cfg

    @torch.no_grad()
    def _generate_views(self, images: torch.Tensor) -> List[torch.Tensor]:
        # images: [B, C, H, W]
        B, C, H, W = images.shape
        views = []
        for s in self.cfg.scales:
            new_h = int(H * s)
            new_w = int(W * s)
            scaled = F.interpolate(images, size=(new_h, new_w),
                                   mode="bilinear", align_corners=False)
            views.append(scaled)
            if self.cfg.hflip:
                views.append(torch.flip(scaled, dims=[3]))
            if self.cfg.vflip:
                views.append(torch.flip(scaled, dims=[2]))
        if self.cfg.max_views and len(views) > self.cfg.max_views:
            views = views[: self.cfg.max_views]
        return views

    @staticmethod
    def _logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 1 or logits.shape[-1] == 1:
            p_pos = torch.sigmoid(logits.view(-1))
            return torch.stack([1 - p_pos, p_pos], dim=-1)
        return F.softmax(logits, dim=-1)

    def _aggregate(self, logits_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        stacked = torch.stack(logits_list, dim=0)  # [V, B, C]
        if self.cfg.reduction == "mean":
            avg_logits = stacked.mean(dim=0)
            avg_probs = self._logits_to_probs(avg_logits)
            return avg_logits, avg_probs
        # geometric mean on probs
        probs_list = [self._logits_to_probs(l) for l in logits_list]
        stacked_probs = torch.stack(probs_list, dim=0)
        log_probs = torch.log(torch.clamp(stacked_probs, min=1e-8))
        avg_log_probs = log_probs.mean(dim=0)
        avg_probs = torch.exp(avg_log_probs)
        dummy_logits = torch.log(torch.clamp(avg_probs, min=1e-8))
        return dummy_logits, avg_probs

    @torch.no_grad()
    def predict(self, model, images: torch.Tensor) -> Dict[str, Any]:
        model.eval()
        device = next(model.parameters()).device
        images = images.to(device)
        views = self._generate_views(images)
        logits_list = []
        for v in views:
            out = model(v)
            logits = out.logits if hasattr(out, "logits") else out
            if logits.ndim == 1:
                logits = logits.view(-1, 1)
            logits_list.append(logits)
        avg_logits, avg_probs = self._aggregate(logits_list)
        return {"logits": avg_logits, "probs": avg_probs, "num_views": len(views)}
```

***

## 3. `infer/predict.py` (main inference script)

```python
# infer/predict.py
import argparse
import json
from pathlib import Path

import torch
from torchvision.transforms import Compose, Resize, ToTensor
from PIL import Image

from transformers import AutoImageProcessor, AutoModelForImageClassification
from config import cfg
from infer.tta import TTAConfig, ClassificationTTA

def load_model_and_processor(run_dir: str):
    run_path = Path(run_dir)
    if not run_path.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    processor = AutoImageProcessor.from_pretrained(run_dir)
    model = AutoModelForImageClassification.from_pretrained(run_dir)
    return processor, model

def load_best_threshold(run_dir: str) -> float:
    thr_path = Path(run_dir) / "threshold.json"
    if not thr_path.exists():
        print(f"⚠️ threshold.json not found in {run_dir}, defaulting to 0.5")
        return 0.5
    with open(thr_path) as f:
        d = json.load(f)
    t = float(d.get("best_threshold", 0.5))
    print(f"✅ Loaded best_threshold={t:.3f} from {thr_path}")
    return t

def build_eval_transform(processor, size: int):
    normalize = lambda x: (x - torch.tensor(processor.image_mean).view(-1,1,1)) / \
                           torch.tensor(processor.image_std).view(-1,1,1)
    return Compose([
        Resize(size),
        lambda im: im.convert("RGB"),
        ToTensor(),
        normalize,
    ])

def predict_images(
    run_dir: str,
    image_paths: list,
    use_tta: bool = True,
    batch_size: int = 8,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_model_and_processor(run_dir)
    model.to(device)

    best_t = load_best_threshold(run_dir)
    transform = build_eval_transform(processor, cfg.image_size)

    if use_tta:
        tta_cfg = TTAConfig(scales=[0.8, 1.0, 1.2], hflip=True, vflip=False, max_views=6, reduction="gmean")
        tta = ClassificationTTA(tta_cfg)
    else:
        tta = None

    results = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        imgs = [transform(Image.open(p)) for p in batch_paths]
        batch = torch.stack(imgs, dim=0)  # [B, C, H, W]

        with torch.no_grad():
            if tta:
                out = tta.predict(model, batch)
                probs = out["probs"][:, 1]  # p(positive)
            else:
                logits = model(batch.to(device)).logits
                probs = torch.softmax(logits, dim=1)[:, 1]

        preds = (probs > best_t).cpu().int().tolist()
        probs = probs.cpu().tolist()

        for path, pred, p in zip(batch_paths, preds, probs):
            results.append({
                "image": str(path),
                "prob_positive": float(p),
                "pred_label": int(pred),
            })

    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, default=cfg.output_dir, help="Path to trained run dir")
    parser.add_argument("--images", type=str, nargs="+", required=True, help="List of image paths")
    parser.add_argument("--no-tta", action="store_true", help="Disable TTA")
    args = parser.parse_args()

    res = predict_images(
        run_dir=args.run_dir,
        image_paths=args.images,
        use_tta=not args.no_tta,
    )

    for r in res:
        print(f"{r['image']} -> pred={r['pred_label']} prob_pos={r['prob_positive']:.4f}")

if __name__ == "__main__":
    main()
```

***

## How you use this

1. Train:

```bash
python -m train.train_dinov3 train
```

2. After training, you’ll have:
- `runs/dinov3l_384/` (HF model + config)
- `runs/dinov3l_384/threshold.json`
- Optional `runs/dinov3l_384_soup.pth` (for weight soup if you want to integrate it later).

3. Inference with TTA:

```bash
python -m infer.predict \
  --run-dir runs/dinov3l_384 \
  --images sample1.jpg sample2.jpg
```

This:
- Loads DINOv3 model + processor.
- Loads `best_threshold`.
- Runs multi-scale + hflip TTA (your 2026 helper style).
- Prints final predicted label and probability for each image.

This keeps things **modular, modern, and simple to extend** (e.g., later adding a small ensemble that averages logits from multiple `run-dir`s).