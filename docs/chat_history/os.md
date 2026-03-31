Good. I now have confirmed facts from live sources. Here is the complete, honest, source-verified fix list reading the full plan you pasted — every single issue, nothing skipped, nothing invented.

***

## CONFIRMED BUGS — must fix before writing any code

### 🔴 Bug 1: `DeLoRA` / `use_delora` does not exist — but it actually DOES exist in PEFT 0.14+

I need to correct my previous answer here. The PEFT releases page confirms DeLoRA was **added in PEFT 0.14.0** with this exact note: *"This new PEFT method is similar to DoRA in so far as it decouples the angle and magnitude of the learned adapter weights."* However, the parameter name in `LoraConfig` is **NOT `use_delora`**. It is a **separate class**: `DeLoraConfig`, not a flag inside `LoraConfig`. [github](https://github.com/huggingface/peft/releases)

**Fix for `model/adapters.py`:**
```python
from peft import LoraConfig, get_peft_model, TaskType
# Import both — decide at runtime
try:
    from peft import DeLoraConfig
    DELORA_AVAILABLE = True
except ImportError:
    DELORA_AVAILABLE = False

def apply_adapter(model, config):
    if config.adapter_method == "none":
        return model

    if config.adapter_method == "delora" and DELORA_AVAILABLE:
        adapter_config = DeLoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.target_modules),
            modules_to_save=list(config.modules_to_save),
            bias="none",
            task_type=TaskType.IMAGE_CLASSIFICATION,
        )
    else:
        # "lora" or "dora" or fallback
        adapter_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.target_modules),
            modules_to_save=list(config.modules_to_save),
            bias="none",
            use_dora=(config.adapter_method == "dora"),
            task_type=TaskType.IMAGE_CLASSIFICATION,
        )

    model = get_peft_model(model, adapter_config)
    model.print_trainable_parameters()
    return model
```

Also update `config/base.py`:
```python
adapter_method = "lora"   # "lora" | "dora" | "delora" | "none"
```

And update `config/experiments.py` — keep `dinov3_delora_baseline` but note it requires PEFT >= 0.14.

***

### 🔴 Bug 2: `CoarseDropout` API crashes in albumentations 2.0 — old params deleted

The plan uses:
```python
CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.1)
```

Albumentations 2.0.0 (Jan 7 2025) deleted `max_holes`, `max_height`, `max_width`, `fill_value` entirely. Last stable original albumentations release is **2.0.8 (May 27, 2025)**. [github](https://github.com/albumentations-team/albumentations/releases)

**Fix for `data/transforms.py`:**
```python
A.CoarseDropout(
    num_holes_range=(1, 8),
    hole_height_range=(16, 32),   # pixels, not fractions — check albumentations docs
    hole_width_range=(16, 32),
    fill=0,
    p=0.1,
)
```

***

### 🔴 Bug 3: pip package name — use `albumentationsx`, not `albumentations`

The official albumentations site now says `pip install -U albumentationsx[contrib]`. The `albumentationsx` package is the current maintained fork as of October 2025. Both have identical import names (`import albumentations as A`) so no code changes needed — just the pip name. [albumentations](https://albumentations.ai/docs/1-introduction/installation/)

**Fix for `requirements.txt`:**
```
albumentationsx>=2.0.8    # NOT albumentations — unmaintained since May 2025
```

***

### 🔴 Bug 4: `compute_loss` signature in Transformers v5 — TypeError on eval

Transformers v5 (Jan 25 2026) passes `num_items_in_batch` to `compute_loss`. Your `FocalTrainer` doesn't accept it → crashes every evaluation call. [newreleases](https://newreleases.io/project/github/huggingface/transformers/release/v5.0.0)

**Fix for `train/trainer_factory.py`:**
```python
class FocalTrainer(Trainer):
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,   # ← REQUIRED for Transformers v5
    ):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        loss = focal_loss_fn(outputs.logits, labels)
        if num_items_in_batch is not None and num_items_in_batch > 0:
            loss = loss * (labels.shape[0] / num_items_in_batch)
        return (loss, outputs) if return_outputs else loss
```

***

### 🔴 Bug 5: Missing `task_type=TaskType.IMAGE_CLASSIFICATION` in `LoraConfig`

Without this, PEFT may apply incorrect adapter behaviour. Always explicit for image classification. [pub.towardsai](https://pub.towardsai.net/how-to-fine-tune-vision-transformers-using-peft-for-video-classification-8425d5a6b1ab)

Already shown in Bug 1 fix above — same fix location.

***

### 🔴 Bug 6: `gradient_checkpointing` on PEFT model silently zeroes gradients

After `get_peft_model()` wraps the model, the frozen backbone's first layer has `requires_grad=False`, which breaks gradient flow through checkpointing. [huggingface](https://huggingface.co/docs/peft/index)

**Fix for `model/dinov3.py`:**
```python
model = apply_adapter(model, config)  # PEFT wrapping happens first
if config.use_gradient_checkpointing:
    model.enable_input_require_grads()   # ← MUST come after get_peft_model()
    model.gradient_checkpointing_enable()
```

Add `use_gradient_checkpointing = True` to `config/base.py`.

***

### 🔴 Bug 7: `venn-abers>=1.5.0` — version does not exist on PyPI

Latest is `1.4.6`. [pypi](https://pypi.org/project/venn-abers/)

**Fix:**
```
venn-abers>=1.4.6
```

***

### 🔴 Bug 8: `betacal` is abandoned — last release April 2021, no Python 3.10+ wheel

`betacal` 1.1.0 was released April 2021 and has no recent activity. It works but has no Python 3.12 wheel — will build from source which may fail on some systems. [pypi](https://pypi.org/project/betacal/)

**Fix — add explicit note and fallback:**
```
betacal==1.1.0    # pin exact — only one version exists; builds from source on py3.12+
```
And in `train/calibration/enhanced_calibrator.py`, wrap the beta calibration import in a try/except:
```python
try:
    from betacal import BetaCalibration
    BETA_CAL_AVAILABLE = True
except ImportError:
    BETA_CAL_AVAILABLE = False
    # Fall back to Platt scaling if betacal fails to build
```

***

### 🔴 Bug 9: Cleanlab requires **out-of-fold probs** — plan implementation is wrong

The plan says "collect cross-val predicted probs" but the implementation steps (Step 1: `evaluator.collect_logits(val_dataset)`) use only the **val set** predictions, not cross-validated train set predictions. These are two completely different things.

Running Cleanlab on val logits (540 images) instead of full train set (4320 images) means you're only scanning 12.5% of the data for label noise. [docs.cleanlab](https://docs.cleanlab.ai/v2.2.0/tutorials/indepth_overview.html)

**Fix — three valid options, ordered by quality:**

**Option A (best):** 5-fold CV on train, collect out-of-fold probs:
```python
# In data/quality.py — run after Stage 1 completes
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.seed)
oof_probs = np.zeros((len(train_labels), 2))
for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(range(len(train_labels)), train_labels)):
    fold_model = train_fold(tr_idx)  # lightweight 5-epoch retraining per fold
    oof_probs[val_idx] = fold_model.predict_proba(train_dataset.select(val_idx))
label_issues = find_label_issues(train_labels, oof_probs, filter_by="both")
```

**Option B (practical):** Use Stage 1 checkpoint on held-out val set only:
```python
# Acceptable shortcut — scan only the val set (540 images) for noise
# Less comprehensive but no contamination
val_probs = evaluator.collect_probs(val_dataset)
label_issues = find_label_issues(val_labels, val_probs, filter_by="both")
```

**Option C (middle ground):** Use Stage 1 checkpoint with `cross_val_predict` wrapper from sklearn over the **pre-split train indices**:
```python
# Avoids full retraining — use existing model with different train subsets
# Good enough for small dataset (4320 images)
```

**Recommendation for your dataset size (4320 train): Option B first, then Option A if you find >20 issues.**

***

### 🟡 Warning 10: `peft>=0.18.1` — latest release is actually 0.14.0 (Dec 2025)

The PEFT releases page shows the latest is **0.14.0** (December 2025). There is no 0.18.1. [github](https://github.com/huggingface/peft/releases)

**Fix:**
```
peft>=0.14.0    # latest confirmed release; was wrongly stated as 0.18.1 in plan
```

***

### 🟡 Warning 11: `PEFT 0.18 features` block in section 11 is hallucinated

The plan's section 11 says:
```
Key PEFT 0.18 features:
- DeLoRA (use_delora=True in LoraConfig)
- RoAd adapters
- Full ViT image classification support
```

PEFT 0.18 doesn't exist yet. Latest is 0.14.0. DeLoRA is in 0.14.0 as a separate class. "RoAd adapters" cannot be confirmed — not mentioned in any PEFT release notes. [github](https://github.com/huggingface/peft/releases)

**Fix — rewrite section 11 PEFT note:**
```
Key PEFT 0.14 features (latest, Dec 2025):
- DeLoRA: separate DeLoraConfig class (not a flag in LoraConfig)
- DoRA: use_dora=True flag in LoraConfig (available since 0.9+)
- Full ViT image classification support via task_type=TaskType.IMAGE_CLASSIFICATION
- OFT (Orthogonal Fine-Tuning) — refactored, faster (note: incompatible with old OFT checkpoints)
```

***

### 🟡 Warning 12: `facebook/dinov3-vitl16-pretrain-lvd1689m` — correct HF model name but verify `AutoModelForImageClassification` works

The plan uses `AutoModelForImageClassification` to load DINOv3. The HF DINOv3 docs show the model is loaded via `AutoModel` for features, and `Dinov3VitForImageClassification` for classification. `AutoModelForImageClassification` should auto-dispatch correctly, but your agent must verify this doesn't silently fall back to base model without the classification head. [huggingface](https://huggingface.co/docs/transformers/en/model_doc/dinov3)

**Fix — add to Stage 0 smoke test:**
```python
from transformers import AutoModelForImageClassification
model = AutoModelForImageClassification.from_pretrained(
    "facebook/dinov3-vitl16-pretrain-lvd1689m",
    num_labels=2,
    ignore_mismatched_sizes=True,
)
assert hasattr(model, 'classifier'), "Classification head not attached — wrong model class"
print(model.__class__.__name__)  # Should print Dinov3VitForImageClassification
```

***

### 🟡 Warning 13: `target_modules = ["query", "value"]` — verify exact layer names in DINOv3

DINOv3 ViT-L attention linear names are not confirmed without running the model. PEFT does substring matching so `"query"` matches `encoder.layer.0.attention.attention.query` — but if DINOv3 uses different naming (e.g. `qkv` as a single fused projection like some ViT variants), this silently applies LoRA to zero modules.

**Fix — mandatory Stage 0 check:**
```python
# Print all nn.Linear names to confirm target_modules will match
linear_names = [name for name, m in model.named_modules()
                if isinstance(m, torch.nn.Linear)]
print("\n".join(linear_names[:40]))  # check first 40
# Verify "query" and "value" appear in the list
assert any("query" in n for n in linear_names), "WARNING: 'query' not found in model — check target_modules"
assert any("value" in n for n in linear_names), "WARNING: 'value' not found in model — check target_modules"
```

***

### 🟡 Warning 14: `soup.py` — DINOv3 + PEFT state dict merging requires PEFT-aware handling

The plan says `greedy_soup(model, checkpoints, val_fn)` averages state dicts. When using PEFT, the saved checkpoints contain **adapter-only state dicts** (not full model state dicts). Averaging PEFT adapter state dicts requires loading each as a `PeftModel` first, then averaging only the adapter weights.

**Fix — add to `model/soup.py`:**
```python
def greedy_soup_peft(base_model, checkpoint_dirs, val_fn, config):
    """
    For PEFT models: checkpoints are adapter-only state dicts.
    Load each with PeftModel.from_pretrained(), extract adapter weights,
    average adapter weights only, reload into base model.
    """
    from peft import PeftModel
    best_val = -float("inf")
    soup_adapter_weights = None
    included = []

    for ckpt_dir in checkpoint_dirs:
        candidate = PeftModel.from_pretrained(base_model, ckpt_dir)
        candidate_weights = {k: v.clone() for k, v in candidate.state_dict().items()
                             if "lora_" in k or "delora_" in k}
        # Try including this checkpoint
        trial_weights = _average_adapter_weights(
            [soup_adapter_weights, candidate_weights], included
        ) if soup_adapter_weights else candidate_weights
        # Evaluate
        _load_adapter_weights(base_model, trial_weights)
        val_metric = val_fn(base_model)
        if val_metric > best_val:
            best_val = val_metric
            soup_adapter_weights = trial_weights
            included.append(ckpt_dir)
    return base_model, included
```

***

## Complete corrected `requirements.txt`

```
# Core ML
torch==2.7.0
torchvision==0.22.0
transformers>=5.0.0
peft>=0.14.0              # was: >=0.18.1 (doesn't exist)
datasets>=4.7.0
accelerate>=1.6.0

# Metrics
scikit-learn>=1.7.0
numpy>=2.0.0

# Augmentation
Pillow>=11.0.0
albumentationsx>=2.0.8   # was: albumentations (pip package renamed)
imagehash>=4.3.0

# Calibration
venn-abers>=1.4.6         # was: >=1.5.0 (doesn't exist)
betacal==1.1.0            # pin exact — only one version, builds from source
scipy>=1.14.0

# Data quality
cleanlab>=2.6.0

# Logging
tensorboard>=2.18.0
loguru>=0.7.0
```

***

## Summary: all 14 issues ranked by crash severity

| # | Severity | File | Issue | Fix |
|---|---|---|---|---|
| 1 | 🔴 CRASH | `adapters.py` | `use_delora=` wrong — is separate `DeLoraConfig` class | Use `DeLoraConfig` or `use_dora=` |
| 2 | 🔴 CRASH | `transforms.py` | `CoarseDropout(max_holes=...)` deleted in albumentations 2.0 | Use `num_holes_range`, `hole_height_range` |
| 3 | 🔴 CRASH | `trainer_factory.py` | `compute_loss` missing `num_items_in_batch` in v5 Transformers | Add param + scaling |
| 4 | 🔴 CRASH | `dinov3.py` | gradient checkpointing on PEFT zeroes gradients | `enable_input_require_grads()` after PEFT wrap |
| 5 | 🔴 WRONG | `requirements.txt` | `albumentations` pip package unmaintained | Use `albumentationsx` |
| 6 | 🔴 WRONG | `requirements.txt` | `peft>=0.18.1` doesn't exist | Change to `>=0.14.0` |
| 7 | 🔴 WRONG | `requirements.txt` | `venn-abers>=1.5.0` doesn't exist | Change to `>=1.4.6` |
| 8 | 🔴 WRONG | `quality.py` | Cleanlab on in-distribution probs → garbage | Implement OOF or held-out correctly |
| 9 | 🟡 SILENT BUG | `adapters.py` | Missing `task_type=TaskType.IMAGE_CLASSIFICATION` | Add to all `LoraConfig` / `DeLoraConfig` |
| 10 | 🟡 SILENT BUG | `soup.py` | Model soup doesn't handle PEFT adapter-only state dicts | PEFT-aware greedy soup |
| 11 | 🟡 VERIFY | Stage 0 | `target_modules=["query","value"]` may not match DINOv3 | Print Linear names in smoke test |
| 12 | 🟡 VERIFY | Stage 0 | `AutoModelForImageClassification` may not attach head | Assert `hasattr(model, "classifier")` |
| 13 | 🟡 NOTE | `requirements.txt` | `betacal==1.1.0` abandoned 2021, no py3.12 wheel | Pin exact + try/except import |
| 14 | 🟡 NOTE | section 11 | PEFT 0.18 features block is all wrong | Rewrite to PEFT 0.14 facts |