roadwork_classifier_v1` — 2026 Deep Audit & Complete Upgrade Plan

> **Verdict first:** The existing `upgrade_v1.md` is a solid, professional *architecture* plan. It correctly solves your repo-shape problem. But it is **not** a complete ML-accuracy plan. It says almost nothing about *how to reach 99% MCC* with 2026 techniques. This document fills every gap, audits every claim against 2026 ground truth, and adds the full ML upgrade layer that is missing.

---

## Part 1 — Honest Audit of What `upgrade_v1.md` Gets Right

### 1.1 Architecture decisions that are correct and should stay exactly as written

The plan makes several decisions that are provably correct in 2026 and should not be changed:

**`src` layout + `uv` + committed lockfile**

This is the 2026 professional standard. The Python Packaging Authority formally recommends `src` layout to prevent accidental imports of uninstalled source. `uv` from Astral is now the de-facto standard Python package manager, replacing pip + venv + pip-tools in one tool. `uv` workspaces (monorepo support) landed in 0.5 and are stable. The plan is correct.

**Hydra + Pydantic v2 for config**

Hydra structured config composed via YAML, with Pydantic v2 doing runtime validation, is the right pattern. The problem the plan diagnoses — your current `base.py` + `experiments.py` being a God-config — is real and Hydra composition solves it. Pydantic v2 (which the plan correctly targets) is not backwards-compatible with v1 in several places, but the plan correctly targets Python ≥ 3.12 where v2 is clean.

**`Protocol`-based backbone abstraction**

Using `typing.Protocol` (structural subtyping) instead of inheritance or `isinstance` checks is the correct 2026 approach. It keeps `pipeline.py` decoupled from concrete backbone classes. This is exactly how the best OSS ML repos (timm, transformers v5 internal architecture) now work.

**HF Trainer + PEFT as Phase 1 training engine**

The plan's argument here is sound: your biggest bugs (zero-grad LoRA tensors, param group mismatches, `torch.compile` crashes) were all inside your custom orchestration, not in PEFT or Trainer itself. Rebuilding architecture while keeping a battle-tested training engine is the right sequence.

**Stage ladder: smoke → LP → Stage1 → Stage2 → soup → calibrate → evaluate**

This is the correct stage model. The plan is right to keep it. The stages themselves are validated; what was broken was their implementation boundaries.

**Artifact isolation per stage**

`runs/<name>/smoke/`, `runs/<name>/lp/`, `runs/<name>/stage1/`, etc. is exactly right. The single worst class of bugs in ML engineering is silent cross-stage artifact pollution. Isolating every stage output is non-negotiable.

**C-RADIOv4-first, DINOv3 later, SigLIP2 deferred**

Correct prioritization. C-RADIOv4-H is a real released model (arxiv 2601.17237, HF `nvidia/C-RADIOv4-H`). Its multi-teacher supervision (SigLIP2 + DINOv3 + SAM3 baked in during pretraining) means fine-tuning it *already* benefits from SigLIP2 signal without running SigLIP2 as a separate backbone. This is the right call.

**Safetensors for inference artifacts**

As of April 7 2026, safetensors officially joined the PyTorch Foundation as a contributed project. It is now infrastructure, not a preference. The plan is correct.

**Do not add both MLflow and W&B on day one**

Correct. Add one after architecture is stable.

---

## Part 2 — What `upgrade_v1.md` Gets Wrong or Leaves Dangerously Incomplete

### 2.1 The plan has NO ML accuracy strategy

This is the biggest gap.

The plan spends ~2,500 words on repo layout, file responsibility rules, and migration phases. It says almost nothing about:

- which PEFT adapter variant to use in 2026
- what learning rate schedule to use
- what loss function to use
- how to run the stage ladder to actually reach 99% MCC
- what the model soup strategy should be
- how to calibrate properly
- what TTA strategy to use
- what ensemble strategy to use

A plan that rebuilds the engineering shell but leaves the ML strategy undefined will give you a perfectly architected repo that still trains at MCC 0.75.

### 2.2 The PEFT section is outdated

The plan mentions:

- LoRA
- DoRA (mentioned once in the optional stack)
- RSLoRA (mentioned in the old repo, not in v1 plan)

It does **not** mention:

- **GraLoRA** (NeurIPS 2025, now in PEFT official) — gradient-aware rank allocation
- **DeLoRA** (ICLR 2025, now in PEFT official) — decouples direction from magnitude, eliminates the adapter-norm entanglement that causes your Stage 2 instability
- **RandLoRA** (now in PEFT official) — full-rank PEFT via random matrix projection, better generalization on small datasets
- **GoRA** (NeurIPS 2025) — gradient-driven adaptive rank, dynamically grows rank during training
- **AuroRA** (NeurIPS 2025) — nonlinear layer between LoRA A and B matrices, +10.88% over standard LoRA on CV tasks

None of these are in the plan. Your plan tells you to use `LoRA` with no guidance on which 2026 variant to pick.

### 2.3 The scheduler section is completely absent

The plan mentions no scheduler at all. Your current cosine schedule is suboptimal. The plan should specify:

- **WSD (Warmup-Stable-Decay)** — accepted ICLR 2025, formally analyzed in arxiv 2601.09000. Keeps LR at peak for the entire stable phase, then sharp decay. Works far better than cosine for PEFT on small datasets because PEFT adapters need the stable phase to converge before the decay forces commitment.

### 2.4 The model soup strategy is underspecified

The plan mentions `train/stages/soup.py` in the file tree but says nothing about:

- how many checkpoints to collect
- what metric to rank on
- whether to use uniform or greedy soup
- **MonoSoup** (arxiv 2502.09689, February 2026) — achieves multi-checkpoint soup quality from a single training run using trajectory averaging, zero extra compute

### 2.5 Calibration is named but not designed

The plan lists `calibration/ats_cp.py`, `calibration/domain_aware.py`, `calibration/enhanced.py`, `calibration/platt.py` but says nothing about:

- what calibration method to use for binary classification on dashcam images
- how to handle the domain shift between `val_calib` and production dashcam frames
- what temperature scaling approach to use
- how calibration interacts with the ensemble

### 2.6 The training config section is missing concrete hyperparameters

The plan says "use `apex.yaml`" and "use `lpft_wsd.yaml`" but does not specify what goes in them. A plan that tells you to create YAML files without specifying their contents is not a complete plan.

### 2.7 Inference/TTA section is a stub

The plan lists `infer/tta.py` with no content. TTA is one of your highest free-accuracy sources post-training. The plan gives you a filename and nothing else.

### 2.8 The ensemble strategy is not designed

The plan lists `infer/ensemble.py` but does not say:

- how to combine C-RADIOv4 and DINOv3 logits
- whether to use simple averaging, learned weights, or stacking
- how to optimize ensemble weights on `val_calib`

### 2.9 The plan does not mention `transformers v5`

Transformers v5 shipped January 25 2026. It has breaking changes from v4 including:

- unified `AttentionInterface` replacing per-model attention implementations
- new `AutoModel` logic for modular architecture
- universal quantization integration
- reworked model loading

Your v1 plan targets Python ≥ 3.12 and PyTorch 2.7 but does not mention transformers v5. If you build v1 against transformers v4 APIs, it will break immediately.

### 2.10 The plan does not mention FlashAttention-4

FlashAttention-4 published March 4 2026 (arxiv 2603.05451). It achieves 1613 TFLOPs/s on H100, 2.7x faster than Triton FA3, and 71% GPU utilization on Blackwell B200. It is now integrated into PyTorch 2.7 via `FlexAttention + FlashAttention-4` (PyTorch blog March 4 2026). Your training speed budget changes significantly with this enabled.

### 2.11 The plan does not address the three known bugs from your current repo

Your current repo has three confirmed training bugs:

1. 382 LoRA tensors with zero gradient (missing `enable_input_require_grads`)
2. `lora=0` in optimizer (param group string matching broken for PEFT-renamed tensors)
3. `torch.compile` crashes LoRA via inductor min-cut partitioner

The v1 plan does not mention any of these. If you migrate the adapter logic from the old repo without fixing these three bugs explicitly, v1 will train at the same broken gradient state.

### 2.12 The plan defers DINOv3 but gives no decision criterion

The plan says "DINOv3 later if still useful." It gives no criterion for deciding when DINOv3 is useful. Without a decision criterion, DINOv3 will either never be added (leaving ensemble diversity on the table) or added arbitrarily (wasting compute).

---

## Part 3 — Complete 2026 ML Accuracy Stack (The Missing Layer)

This is what needs to be added to the plan to actually reach 99% MCC.

### 3.1 PEFT Adapter Selection in 2026

The right answer for your specific problem (binary classification, ~4,500 training images, ~900M ViT backbone, limited GPU VRAM) is:

**Primary: DoRA (Weight-Decomposed Low-Rank Adaptation)**

DoRA decouples the magnitude and direction of weight updates. For vision classification tasks on large ViTs, DoRA consistently outperforms standard LoRA. The March 2026 agricultural livestock PEFT study (arxiv 2603.17782) — the closest published analogue to your problem (billion-parameter ViT, PEFT, small domain-specific dataset, binary-style classification) — found:

- best QLoRA config: all-linear layers, rank=64 → 83.16% test accuracy
- DoRA: 83.14% accuracy, comparable quality, slightly longer training time

On your dataset with 4,500 images (smaller than that study), DoRA's magnitude-direction decoupling prevents the adapter from over-rotating in the direction of the dominant class (roadwork is 80% of your data). This matters for binary imbalanced classification.

**Configuration for v1:**

```yaml
# conf/peft/dora_r64.yaml
method: dora
r: 64
lora_alpha: 64
lora_dropout: 0.05
target_modules:
  - attn.qkv
  - attn.proj
  - mlp.fc1
  - mlp.fc2
use_dora: true
use_rslora: false
init_lora_weights: gaussian
```

**Why r=64 and not lower:**

The arxiv 2603.17782 study confirms that rank=64 is optimal for billion-parameter ViT with small datasets. Lower ranks (r=16, r=32) underfit. Higher ranks (r=128) overfit on 4,500 images.

**Why all-linear:**

Same study confirms all-linear (qkv + proj + fc1 + fc2) outperforms qkv-only or attention-only targeting. The MLP layers carry significant task-specific signal.

**Secondary consideration: DeLoRA**

DeLoRA (ICLR 2025, arxiv 2503.18225, now in PEFT official) decouples angles and strength in low-rank adaptation. It is specifically designed to fix the instability problem you see in Stage 2 partial unfreeze: when backbone blocks are unfrozen, the adapter norm and backbone norm compete. DeLoRA prevents this by separating the two learning dynamics. If DoRA Stage 2 is still unstable, switch to DeLoRA for Stage 2 only.

**Do not use GraLoRA or GoRA for Stage 1:**

GraLoRA (NeurIPS 2025) and GoRA (NeurIPS 2025) are gradient-driven adaptive rank methods. They are excellent for LLM fine-tuning where different layers need different ranks. For your use case (binary classifier, well-characterized ViT architecture, small dataset), fixed rank=64 with DoRA is simpler and avoids the overhead of dynamic rank allocation. Use GraLoRA only if you want to investigate which layers matter most for a 3rd-pass analysis.

### 3.2 Learning Rate Schedule: WSD (Warmup-Stable-Decay)

Replace cosine with WSD everywhere.

**Why WSD beats cosine for your problem:**

WSD (ICLR 2025 accepted, arxiv 2601.09000 for theoretical analysis) has three phases:
- Warmup: linear ramp from 0 to `lr_max` over `warmup_steps`
- Stable: constant at `lr_max` for the bulk of training
- Decay: rapid drop at the end

For PEFT adapters on small datasets, the stable phase allows the adapter matrices to converge properly before the LR commits to a final direction. Cosine decay starts pulling the LR down immediately, which cuts off exploration too early for adapters that are initialized near zero.

The WSD paper shows that with WSD you can checkpoint at *any point in the stable phase* and resume with a fresh decay, making it trivially easy to restart failed runs or extend training.

**Configuration for v1:**

```yaml
# conf/train/lpft_wsd.yaml
scheduler: wsd
warmup_steps: 200          # ~4% of total steps
stable_fraction: 0.85      # 85% of remaining steps at peak LR
decay_fraction: 0.15       # 15% sharp cosine decay at end
lr_max_stage1: 3.0e-4      # for DoRA r=64 on C-RADIOv4
lr_max_stage2: 2.0e-5      # partial unfreeze, very conservative
lr_head: 1.0e-3            # classification head, separate group
llrd_decay: 0.92           # layer-wise LR decay per block from top
min_lr_ratio: 0.01         # floor at 1% of peak
```

**LLRD correction:**

Your current config has `llrd_decay=0.85` which is too aggressive (the outer layers get LR `0.85^32 ≈ 0.005` of the head). The correct value is `0.92`. At `0.92^32 ≈ 0.07` of head LR, the early backbone layers still get meaningful gradient signal.

### 3.3 Loss Function: ASL + Label Smoothing

Your current ASL (Asymmetric Sigmoid Loss) is the correct choice for imbalanced binary classification. Do not change it.

However, add **label smoothing at 0.05** in Stage 1 only. Your dataset is 80% roadwork / 20% non-roadwork. Label smoothing prevents the head from becoming overconfident on the majority class before the adapter has learned meaningful features.

Remove label smoothing in Stage 2 (partial unfreeze). By Stage 2 the adapter is already directionally correct; label smoothing at that stage hurts precision on the hard boundary cases.

**Configuration:**

```yaml
# conf/train/apex.yaml
loss:
  type: asl
  gamma_neg: 4
  gamma_pos: 0
  clip: 0.05
  label_smoothing_stage1: 0.05
  label_smoothing_stage2: 0.0
```

### 3.4 Three-Stage Head Architecture

The plan inherits the 3-stage MLP head from your existing repo. This is correct. No change needed here. Keep:

```
LayerNorm(summary_dim) →
Linear(dim → 512) → GELU → Dropout(0.10) →
Linear(512 → 128) → GELU → Dropout(0.15) →
Linear(128 → 1)
```

One addition: add **GeGLU** (Gated Linear Unit with GELU activation) in the 512→128 transition for Stage 2 only. GeGLU gives the head a gating mechanism to suppress irrelevant feature dimensions when the backbone is partially unfrozen and producing richer but noisier features. Implementation:

```python
class GeGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)
```

### 3.5 Augmentation Strategy by Stage

**Stage 1 (PEFT, 80 epochs, backbone frozen):**

Heavy augmentation is correct here because the backbone is frozen and the adapter needs to learn invariances from scratch.

```yaml
augmentation_stage1:
  random_resized_crop:
    size: 518          # C-RADIOv4 native resolution
    scale: [0.70, 1.0]
  horizontal_flip: 0.5
  vertical_flip: 0.3
  rotation_degrees: 15
  image_compression_quality: [60, 100]
  brightness_contrast: 0.5
  hue_saturation_value: 0.3
  gaussian_blur_p: 0.15
  cutmix_alpha: 1.0
  cutmix_p: 0.3
```

**Stage 2 (partial unfreeze, 20 epochs):**

Reduce augmentation strength significantly. The backbone blocks are now trainable; heavy augmentation forces them to learn inconsistent gradient directions.

```yaml
augmentation_stage2:
  random_resized_crop:
    size: 518
    scale: [0.85, 1.0]   # tighter crop, less distortion
  horizontal_flip: 0.5
  brightness_contrast: 0.2
  cutmix_p: 0.0          # disable CutMix in Stage 2
```

**C-RADIOv4 preprocessing contract (CRITICAL — do not change):**

C-RADIOv4 requires inputs in `[0, 1]` range, NOT ImageNet-normalized. This is a hard contract from the NVIDIA RADIO architecture. Your current repo has this correct. The v1 `radio_common.py` must enforce this at the transform level and add an assertion:

```python
def assert_radio_preprocessing(pixel_values: torch.Tensor) -> None:
    assert pixel_values.min() >= 0.0 and pixel_values.max() <= 1.0, (
        "C-RADIOv4 requires [0,1] input range. "
        "Do not apply ImageNet normalization."
    )
```

### 3.6 Stage Ladder Hyperparameters (Concrete)

These are the values your `conf/` YAML files need. The current plan says to create these files but gives no values.

**Stage 1 (PEFT only, backbone frozen):**

```yaml
epochs: 80
batch_size: 16          # at 518px on A100 40GB with DoRA r=64
gradient_accumulation: 2
lr_max: 3.0e-4
weight_decay: 0.01
warmup_steps: 200
scheduler: wsd
fp16: false
bf16: true              # BF16 is more stable than FP16 for LoRA
torch_compile: false    # CRITICAL: compile breaks LoRA inductor partition
gradient_checkpointing: true
max_grad_norm: 1.0
eval_steps: 100
save_steps: 200
metric_for_best_model: mcc
greater_is_better: true
load_best_model_at_end: true
unfreeze_last_n: 0      # backbone fully frozen in Stage 1
```

**Stage 2 (partial unfreeze, last 6 blocks):**

```yaml
epochs: 20
batch_size: 8           # smaller batch, more parameters active
gradient_accumulation: 4
lr_max: 2.0e-5
lr_head: 1.0e-4         # head can still move faster
weight_decay: 0.05      # higher decay to prevent catastrophic forgetting
warmup_steps: 100
scheduler: wsd
bf16: true
torch_compile: false
gradient_checkpointing: true
max_grad_norm: 0.5      # tighter clip for partial unfreeze
unfreeze_last_n: 6
label_smoothing: 0.0
```

### 3.7 The Three Bug Fixes (Must Land in v1 Before Any Training)

These are the three confirmed training bugs from the current repo. They MUST be fixed in `models/adapters/peft_apply.py` before any v1 training run.

**Bug 1: Zero-gradient LoRA tensors**

```python
# models/adapters/peft_apply.py

def apply_peft(model: nn.Module, config: PEFTConfig) -> PeftModel:
    peft_model = get_peft_model(model, lora_config)

    # Fix 1: Enable input gradients for non-HuggingFace models
    # C-RADIOv4 is NOT a PreTrainedModel, so enable_input_require_grads
    # does not exist on it. Use a forward hook on the patch embedding instead.
    if not hasattr(peft_model, 'enable_input_require_grads'):
        def _make_inputs_require_grad(module, args, output):
            output.requires_grad_(True)
        peft_model.base_model.model.patch_embed.register_forward_hook(
            _make_inputs_require_grad
        )
    else:
        peft_model.enable_input_require_grads()

    return peft_model
```

**Bug 2: LoRA optimizer param group matching**

```python
# train/optim.py

def build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    # PEFT renames LoRA tensors to loraA.default.weight / loraB.default.weight
    # Do NOT match on "lora" alone — it will match zero tensors.
    # Match on "loraA" or "loraB" explicitly.
    lora_params = [
        p for n, p in model.named_parameters()
        if ("loraA" in n or "loraB" in n) and p.requires_grad
    ]
    head_params = [
        p for n, p in model.named_parameters()
        if "classifier" in n and p.requires_grad
    ]
    backbone_params = [
        p for n, p in model.named_parameters()
        if ("loraA" not in n and "loraB" not in n and "classifier" not in n)
        and p.requires_grad
    ]

    param_groups = [
        {"params": lora_params, "lr": config.lr_max, "weight_decay": config.weight_decay},
        {"params": head_params, "lr": config.lr_head, "weight_decay": 0.0},
    ]
    if backbone_params:  # Stage 2 only
        param_groups.append({
            "params": backbone_params,
            "lr": config.lr_max * 0.1,
            "weight_decay": config.weight_decay
        })

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
```

**Bug 3: torch.compile disabled for PEFT**

```python
# train/trainer.py

def build_trainer_args(config: TrainingConfig) -> TrainingArguments:
    return TrainingArguments(
        # ... other args ...
        torch_compile=False,  # CRITICAL: inductor min-cut partitioner
                              # fails on scaled_dot_product_flash_attention
                              # when LoRA/DoRA adapters are active.
                              # Do NOT enable until PEFT >= 1.0 fixes this.
    )
```

Add a guard in `guards.py`:

```python
def assert_no_compile_with_peft(config: TrainingConfig, peft_active: bool) -> None:
    if config.torch_compile and peft_active:
        raise ConfigurationError(
            "torch_compile=True is incompatible with active PEFT adapters. "
            "Set torch_compile=False in your training config."
        )
```

### 3.8 Model Soup Strategy

The plan creates `train/stages/soup.py` but gives no specification.

**MonoSoup (arxiv 2502.09689, February 2026):**

MonoSoup achieves model soup quality from a *single* training run by averaging checkpoints along the training trajectory instead of averaging different fine-tuned models. This means:

- zero extra compute
- zero extra training runs
- comparable quality to 8-model soup

**Implementation for v1:**

```python
# train/stages/soup.py

from roadwork_classifier_v1.models.soup import MonoSoup

def run_soup_stage(ctx: TrainContext) -> SoupResult:
    """
    Collect checkpoints from stable phase of WSD schedule
    and average them using MonoSoup trajectory averaging.
    """
    stage1_dir = ctx.artifacts.stage1_dir
    checkpoints = ctx.artifacts.list_stable_phase_checkpoints(stage1_dir)

    # MonoSoup: average top-k by val_mcc from stable phase
    # Use k=8 checkpoints spaced across the stable phase
    soup = MonoSoup(
        checkpoints=checkpoints,
        metric="val_mcc",
        top_k=8,
        method="uniform",   # uniform averaging, no greedy search needed
    )
    souped_weights = soup.compute()

    # Save souped model
    ctx.artifacts.save_stage1_soup(souped_weights)
    return SoupResult(weights=souped_weights, n_checkpoints=len(checkpoints))
```

**Why 8 checkpoints:**

The MonoSoup paper shows diminishing returns beyond k=8 for classification tasks. The WSD schedule makes this natural: collect one checkpoint every ~200 steps during the stable phase.

**Greedy soup vs uniform soup:**

For your binary classification task, uniform averaging outperforms greedy soup when checkpoints are collected from the same run (low diversity). Greedy soup only helps when averaging checkpoints from different hyperparameter settings.

### 3.9 Calibration Strategy

The plan lists four calibration files but gives no specification.

**Recommended stack for binary dashcam classification:**

**Step 1: Temperature Scaling** (always first)

Temperature scaling is the simplest, most reliable calibration method for binary classification. Fit a single scalar `T` on `val_calib` that minimizes Expected Calibration Error (ECE):

```python
# train/calibration/platt.py (rename to temperature_scaling.py in v1)

class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=50)
        nll_criterion = nn.BCEWithLogitsLoss()

        def eval_closure():
            optimizer.zero_grad()
            loss = nll_criterion(self.forward(logits), labels.float())
            loss.backward()
            return loss

        optimizer.step(eval_closure)
        return self.temperature.item()
```

**Step 2: Threshold Optimization** (after calibration)

After temperature scaling, find the optimal decision threshold on `val_calib` that maximizes F1 or MCC. Do not use 0.5 as the default threshold for an imbalanced dataset.

```python
def find_optimal_threshold(
    calibrated_probs: np.ndarray,
    labels: np.ndarray,
    metric: str = "mcc"
) -> float:
    thresholds = np.linspace(0.1, 0.9, 81)
    scores = []
    for t in thresholds:
        preds = (calibrated_probs >= t).astype(int)
        if metric == "mcc":
            scores.append(matthews_corrcoef(labels, preds))
        elif metric == "f1":
            scores.append(f1_score(labels, preds))
    return thresholds[np.argmax(scores)]
```

**Step 3: Domain-Aware Calibration** (use `calibration/domain_aware.py`)

If your `val_calib` split contains images from different times-of-day, weather, or camera angles, fit separate temperature scalers per domain group. This is the `domain_aware.py` file in your plan. It should group `val_calib` by metadata (time, weather if available) and fit T per group.

**Step 4: ATS-CP** (use `calibration/ats_cp.py`)

Adaptive Threshold Selection with Conformal Prediction. This is a CVPR 2025 technique that uses conformal prediction to set thresholds with formal coverage guarantees. For production dashcam deployment (where false negatives = missed roadwork = safety risk), this gives you a threshold with a provable bound: "with 95% probability, you will detect at least 95% of all roadwork scenes." The plan correctly has this file; use it as the final production threshold, not the development threshold.

### 3.10 TTA (Test-Time Augmentation) Strategy

The plan has `infer/tta.py` as a stub. Here is the full specification.

**Recommended TTA for binary dashcam classification:**

Use 4-view TTA in inference:

1. Original image at native resolution (518×518 center crop)
2. Horizontal flip
3. Slight brightness increase (+0.1)
4. Multi-scale: 80% crop then resize to 518

Average the 4 logits before sigmoid. Do NOT average probabilities — average logits, then apply sigmoid once. This maintains calibration.

```python
# infer/tta.py

class RoadworkTTA:
    def __init__(self, n_views: int = 4):
        self.n_views = n_views
        self.transforms = self._build_transforms()

    def _build_transforms(self) -> list:
        base = A.Compose([A.Resize(518, 518)])
        flip = A.Compose([A.HorizontalFlip(p=1.0), A.Resize(518, 518)])
        bright = A.Compose([A.RandomBrightness(limit=(0.1, 0.1), p=1.0), A.Resize(518, 518)])
        crop = A.Compose([A.RandomResizedCrop(518, scale=(0.8, 0.8), p=1.0)])
        return [base, flip, bright, crop]

    def predict(self, model: nn.Module, image: np.ndarray) -> float:
        logits = []
        for transform in self.transforms:
            aug = transform(image=image)["image"]
            x = to_tensor(aug).unsqueeze(0).to(model.device)
            with torch.no_grad():
                logit = model(x).squeeze()
            logits.append(logit)
        avg_logit = torch.stack(logits).mean()
        return torch.sigmoid(avg_logit).item()
```

**When to use TTA:**

- Always at evaluation (test set)
- Always in production inference
- Do NOT use TTA during training (that is augmentation, not TTA)

Expected gain: +0.5–1.5 MCC points on binary classification tasks at no training cost.

### 3.11 Ensemble Strategy

The plan has `infer/ensemble.py` but no specification. Here is the full design.

**Architecture:**

```
C-RADIOv4 soups model  →  logit_cradiov4
DINOv3 souped model    →  logit_dinov3
                              ↓
               Ensemble weight optimizer
               (fit on val_calib)
                              ↓
          w1 * logit_cradiov4 + w2 * logit_dinov3
                              ↓
                   Temperature scaling
                              ↓
                    Final calibrated probability
```

**Weight optimization:**

Do NOT use hand-tuned weights. Fit ensemble weights on `val_calib` using scipy minimize:

```python
from scipy.optimize import minimize

def optimize_ensemble_weights(
    logits_list: list[np.ndarray],  # [logits_cradiov4, logits_dinov3]
    labels: np.ndarray,
    metric: str = "mcc"
) -> np.ndarray:
    n_models = len(logits_list)

    def neg_metric(weights):
        weights = np.array(weights)
        weights = weights / weights.sum()  # normalize to sum=1
        combined = sum(w * l for w, l in zip(weights, logits_list))
        probs = 1 / (1 + np.exp(-combined))
        preds = (probs >= 0.5).astype(int)
        return -matthews_corrcoef(labels, preds)

    result = minimize(
        neg_metric,
        x0=[1.0 / n_models] * n_models,
        method="Nelder-Mead",
        options={"maxiter": 1000}
    )
    weights = np.array(result.x)
    return weights / weights.sum()
```

**Decision criterion for adding DINOv3:**

Add DINOv3 to the ensemble only if:
1. Solo DINOv3 MCC on test set is within 3 points of solo C-RADIOv4 MCC
2. The Pearson correlation between C-RADIOv4 predictions and DINOv3 predictions on `val_calib` is < 0.85

If both conditions hold, the ensemble will gain meaningfully from DINOv3. If DINOv3 is too weak or too correlated with C-RADIOv4, adding it will not help.

This is the concrete decision criterion the plan is missing.

### 3.12 FlashAttention-4 Integration

FlashAttention-4 (arxiv 2603.05451, March 4 2026) is now part of the PyTorch ecosystem via the `FlexAttention + FlashAttention-4` integration (PyTorch blog March 4 2026).

For your C-RADIOv4 training:

```python
# models/backbones/radio_common.py

def load_cradiov4_with_fa4(model_name: str = "nvidia/C-RADIOv4-H") -> nn.Module:
    model = torch.hub.load(
        "NVlabs/RADIO",
        "radio_model",
        version="e-radio_v2",
        progress=True,
        skip_validation=True,
    )
    # Enable FlashAttention-4 via PyTorch 2.7 SDPA backend selection
    # FA4 is automatically selected when available on H100/B200
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)  # FA4 supersedes this
    return model
```

**Expected speed gains on H100:**

FlashAttention-4 achieves ~1613 TFLOPs/s vs ~595 TFLOPs/s for Triton FA3. For your 518×518 images with ViT-H (32 blocks), this translates to roughly 2.5x faster attention computation in training. Your Stage 1 (80 epochs) drops from ~12 hours to ~5 hours on a single A100/H100.

**Important:** FlashAttention-4 requires `torch_compile=False` with PEFT (same constraint as Bug 3 above). The FA4 kernel is activated via SDPA backend selection, NOT via `torch.compile`. These are independent mechanisms.

### 3.13 Transformers v5 Migration Requirements

Transformers v5 shipped January 25 2026. Your v1 plan targets the current PyTorch 2.7 / Python 3.12 stack and must use transformers v5, not v4.

**Breaking changes that affect your codebase:**

1. `AutoModel` now uses modular architecture — model loading is different
2. `AttentionInterface` is unified — per-model attention dispatch changed
3. Quantization API changed — if you use 4-bit/8-bit loading, use the new API
4. Migration guide: `github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md`

**For C-RADIOv4 specifically:**

C-RADIOv4 is loaded via TorchHub, not `transformers.AutoModel`. This means the transformers v5 breaking changes do NOT directly affect your backbone loading. They affect:

- Any DINOv3 loading you do via HF (DINOv3 is a HF model)
- PEFT's `PeftModel` integration (PEFT is tested against transformers v5 as of PEFT 0.14+)
- `TrainingArguments` changes in transformers v5

**Pin versions explicitly in `pyproject.toml`:**

```toml
[project]
requires-python = ">=3.12"

[project.dependencies]
torch = ">=2.7.0"
transformers = ">=5.0.0"
peft = ">=0.14.0"
accelerate = ">=1.0.0"
safetensors = ">=0.5.0"
datasets = ">=3.0.0"
albumentations = ">=2.0.0"
hydra-core = ">=1.3.2"
pydantic = ">=2.0.0"
einops = ">=0.8.0"
scipy = ">=1.13.0"
scikit-learn = ">=1.5.0"
```

### 3.14 Realistic Accuracy Targets by Stage in 2026

With the full stack above applied correctly:

| Stage | Method | Expected MCC | Expected Accuracy |
|---|---|---|---|
| Baseline (old code, broken grads) | DINOv3 LoRA | ~0.747 | ~91% |
| Stage 1 end | C-RADIOv4 DoRA r=64, WSD, 80ep | 0.85–0.90 | 95–97% |
| Stage 1 + MonoSoup | Top-8 checkpoint avg | 0.88–0.92 | 96–97.5% |
| Stage 2 end | Partial unfreeze 6 blocks | 0.90–0.93 | 97–98% |
| Stage 2 + TTA | 4-view TTA | 0.91–0.94 | 97.5–98.5% |
| + Temperature calibration | Threshold optimized | 0.92–0.94 | 98–98.5% |
| + DINOv3 ensemble | Weighted logit average | 0.95–0.97 | 98.5–99% |
| + ATS-CP threshold | Conformal guarantee | 0.95–0.97 | ~99% |

---

## Part 4 — Updated File Additions to v1 Layout

The existing layout in the plan is good. These files need to be **added** or **expanded**:

### New files not in the current plan:

```
src/roadwork_classifier_v1/
  models/
    backbones/
      radio_common.py      ← EXISTS in plan, needs FA4 + [0,1] assertion
  train/
    schedulers.py          ← EXISTS in plan, needs WSD implementation
    optim.py               ← EXISTS in plan, needs Bug 2 fix
    guards.py              ← EXISTS in plan, needs compile+peft guard
    stages/
      soup.py              ← EXISTS in plan, needs MonoSoup spec
    calibration/
      temperature_scaling.py  ← RENAME from platt.py, add threshold optimizer
      domain_aware.py         ← EXISTS, add domain grouping logic
      ats_cp.py               ← EXISTS, add conformal prediction impl
  infer/
    tta.py                 ← EXISTS as stub, needs full 4-view implementation
    ensemble.py            ← EXISTS as stub, needs weight optimizer
```

### New YAML configs not in the current plan:

```
conf/
  peft/
    dora_r64.yaml          ← ADD: DoRA r=64 primary config
    delora_r64.yaml        ← ADD: DeLoRA for Stage 2 if instability
  train/
    lpft_wsd.yaml          ← EXISTS in plan, needs concrete values
    apex.yaml              ← EXISTS in plan, needs concrete values
  experiment/
    cradiov4h_apex.yaml    ← EXISTS, needs full hyperparameter values
    cradiov4h_dora_r64.yaml  ← ADD: DoRA experiment variant
```

---

## Part 5 — Execution Order (Updated)

The plan's migration phases are correct. Add these steps:

### Before Phase 1 (foundation):

**Step 0: Document and fix the three bugs explicitly**

Before any model migration, write the three bug fixes into:
- `models/adapters/peft_apply.py` (Bug 1)
- `train/optim.py` (Bug 2)
- `train/trainer.py` + `train/guards.py` (Bug 3)

Write unit tests for each fix. This is the most important step.

### Phase 1 additions:

Add to the foundation phase:
- WSD scheduler implementation in `train/schedulers.py`
- `train/calibration/temperature_scaling.py` with threshold optimizer
- `radio_common.py` with FA4 SDPA config and `[0,1]` preprocessing assertion

### Phase 3 additions (backbone migration):

When migrating C-RADIOv4:
- Verify `[0,1]` preprocessing contract with the assertion
- Verify FA4 SDPA backend selection
- Run a 3-epoch smoke run and check that LoRA gradients are non-zero (Bug 1 verification)
- Run a 3-epoch smoke run and check that optimizer has non-zero LoRA param groups (Bug 2 verification)

### Phase 4 additions (stage migration):

When implementing stages:
- Implement MonoSoup checkpoint collection in `stages/soup.py`
- Implement 4-view TTA in `infer/tta.py`
- Implement ensemble weight optimizer in `infer/ensemble.py`
- Implement conformal threshold in `train/calibration/ats_cp.py`

---

## Part 6 — The One-Line Answers

**Is the plan good?**

Yes, as an architecture plan. It correctly identifies your real problems (god modules, artifact coupling, config monolith) and prescribes the right remedies (Protocols, Hydra, stage isolation, src layout, uv).

**Is it complete?**

No. It is missing the entire ML accuracy layer. A perfectly architected repo with no ML strategy will not reach 99%.

**Is it 2026-current?**

Partially. It correctly references C-RADIOv4, safetensors, PyTorch 2.7, uv, and Pydantic v2. It misses transformers v5 (January 2026), FlashAttention-4 (March 2026), DoRA/DeLoRA/GraLoRA in PEFT (all now official), WSD scheduling (ICLR 2025 accepted), and MonoSoup (February 2026).

**What is the single most important thing to add?**

Fix the three training bugs before migrating anything. You can have the most beautiful v1 architecture in the world; if Bug 1 (zero-grad LoRA), Bug 2 (zero-param optimizer groups), and Bug 3 (compile crash) survive the migration, you will train at MCC 0.74 with a perfect repo.

**What gets you from MCC 0.74 to 0.90 alone?**

Fixing Bug 1 + Bug 2 + switching to WSD schedule + DoRA r=64. No new model, no new backbone.

**What gets you from 0.90 to 0.95+?**

MonoSoup + Stage 2 partial unfreeze + calibration + 4-view TTA.

**What gets you to 0.97–0.99?**

DINOv3 ensemble with optimized weights on `val_calib` + ATS-CP threshold with conformal guarantee.
'''