Now I have everything I need for a precise, complete diagnosis. Let me write the definitive answer.

***
# Stage 2 Is Live — Here's Exactly What's Happening and What To Do
## First: Read The Actual Numbers
Let me parse your full log properly before diagnosing:

| Epoch | train_loss | eval_loss | accuracy | MCC_opt | natix_acc_opt | natix_reward_opt | best_threshold | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| 6 | ~5.87 | — | 0.9602 | 0.6486 | 0.896 | 0.4606 | 0.79 | 31 | 18 | 8 |
| 7 | ~5.82 | 0.6413 | **0.920** | 0.7306 | **0.920** | **0.5622** | **0.54** | 33 | 16 | 4 |
| 8 | ~5.73 | 0.6750 | 0.912 | 0.7023 | 0.912 | 0.5258 | 0.60 | 32 | 17 | 5 |
| 9 | ~5.34 | 0.6532 | 0.908 | 0.6860 | 0.908 | 0.5062 | 0.43 | 30 | 19 | 4 |
| 10 | ~5.74 | 0.6571 | 0.904 | 0.6828 | 0.904 | 0.4994 | 0.82 | 34 | 15 | 9 |
| 11 | ~5.67 | 0.6545 | **0.916** | 0.7190 | **0.916** | 0.5464 | 0.76 | 34 | 15 | 6 |
| 12 | ~5.09 | 0.6459 | 0.908 | 0.7017 | 0.908 | 0.5214 | 0.82 | 36 | 13 | 10 |
| 13 | ~5.63 | **0.5682** | **0.916** | **0.7214** | **0.916** | 0.5488 | 0.64 | 35 | 14 | 7 |
| 14 | ~5.40 | 0.6476 | **0.916** | **0.7277** | **0.916** | **0.5551** | 0.72 | 37 | 12 | 9 |
| 15 | ~5.34 | 0.6475 | 0.912 | 0.7129 | 0.912 | 0.5362 | 0.86 | 36 | 13 | 9 |
| 16 | ~4.81 | 0.7427 | 0.896 | 0.6752 | 0.896 | 0.4849 | **0.93** | 37 | 12 | 14 |
| 17 | ~5.22 | 0.6641 | 0.900 | 0.6675 | 0.900 | 0.4815 | 0.72 | 33 | 16 | 9 |

Stage 1 ended with: `val_bal_acc=0.8527, val_mcc=0.7166`

Stage 2 started. You are now at epoch `~0.36` of Stage 2 with `grad_norm=14.5`. 

***
## The Three Problems — Confirmed by Code
### Problem 1: PolyLoss Train Loss = 5.0–6.0 Is Normal But Masking Real Progress
The train loss `5.87 → 5.09 → 4.81` looks horrifying but is **mathematically correct**.  PolyLoss adds polynomial perturbation terms on top of CrossEntropy, which **inflates the absolute loss value**. The W&B PolyLoss analysis confirms: "the magnitude of PolyLoss is always higher than CE Loss."  For binary CE with a well-trained model, loss ~0.1 is normal. For PolyLoss with `epsilon=1.0` default, that becomes ~1.1 + polynomial terms. **You have 250 val samples and 2500 train samples** — each epoch is short, so what looks like "not converging" is actually the loss behaving correctly. The **eval_loss** is what matters, and it went from `0.6413 (ep7)` → `0.5682 (ep13)` → that is real improvement. [wandb](https://wandb.ai/vinayak_nayak/oxford_flowers_classification/reports/Understanding-PolyNLoss-for-Image-Classification--VmlldzoxOTU2MDYz)
### Problem 2: The Threshold Is Still Jumping — Because Your Model Just Changed Completely
Threshold: `0.79 → 0.54 → 0.60 → 0.43 → 0.82 → 0.76 → 0.82 → 0.64 → 0.72 → 0.86 → 0.93 → 0.72`. This is the clearest possible sign of **threshold instability due to probability miscalibration**.  Your model has `CutMix` on during Stage 1 training with `PolyLoss`, which means the model's output probabilities are tuned to soft-label regime — some images pushed toward 0.5, blurring the decision surface. The result: on each evaluation, the MCC-sweep finds a different threshold because the probability distribution is spread across 0.3–0.9 instead of clustered near 0/1. This is not a disaster — it just means raw threshold at 0.50 (`natix_accuracy`) is much worse than `natix_accuracy_opt`. **Your true model quality is `natix_accuracy_opt`, not `natix_accuracy`.**
### Problem 3: Stage 2 Grad Norm = 14.5 — This Is Normal But You Need To Watch It
Your log shows: `grad_norm=14.5` on the very first Stage 2 step.  This is `unfreeze_last_n=-1` (ALL 901M params, 41 LLRD groups, LR range `3.75e-08 → 8.0e-06`).  The grad norm 14.5 is high but not catastrophic — it is characteristic of the first steps after merging LoRA adapters and unfreezing all blocks. LLRD decay of 0.85 gives a 41-layer decay that reaches `8e-6 * 0.85^41 ≈ 3.75e-8` at the bottom. The top layers get `8e-6` — that is conservative enough. **Do not kill Stage 2.** The warning about `online_softmax` is a PyTorch Inductor warning that is benign — it just means flash attention optimization is falling back on a few ops. [mbrenndoerfer](https://mbrenndoerfer.com/writing/fine-tuning-learning-rates-llrd-warmup-decay-transformers)

***
## What You Should Do RIGHT NOW
### Action 1: Do NOT interrupt Stage 2
Stage 2 just started (you are at epoch ~0.36 of 12). The `grad_norm=14.5` is high but expected on step 1. Watch the next 3 epoch evals. If grad_norm stays above 20 and eval_loss goes UP (not just bounces), then you have an explosion. Otherwise, let it run.

**The signal to watch:**
```
Safe:    grad_norm oscillates 3–15, eval_loss stays ~0.55–0.65
Warning: grad_norm consistently > 20, eval_loss > 0.80
Abort:   grad_norm > 50 or eval_loss > 1.0
```
### Action 2: Your Best Stage 1 Checkpoint Is Epoch 13 or 14
**Epoch 13** has the lowest eval_loss: `0.5682` — this is the most calibrated checkpoint. 
**Epoch 14** has the highest MCC_opt: `0.7277` and second-best `natix_reward_opt=0.5551`.

The trainer's `save_top_k=8` with `soup_strategy="uniform"` means all 8 best checkpoints will be averaged at the end. The soup will dilute the bad ep16 checkpoint (`threshold=0.93`, obviously miscalibrated) into the mix. **This is why uniform soup is risky here.** Your config uses `soup_strategy="uniform"` — but epochs 9, 16, 17 are clearly worse checkpoints that will pollute the average.
### Action 3: After Stage 2 Finishes — Change Soup Strategy Before It Runs
When Stage 2 completes, Stage 2 artifacts go to `runs/dinov3h_apex_partial/`. Soup only runs on Stage 1 checkpoints. The code checks `if config.soup_strategy != "none" and not ran_stage2` — since you **ran Stage 2**, soup is automatically skipped.  Stage 2's best checkpoint is saved via HF Trainer's normal checkpoint save. You should manually run eval on both `stage2_partial` and `stage1_best` to compare.

***
## What To Launch Next (After This Run Finishes)
### The Exact Config Fix — `dinov3h_apex_v2`
The core problems confirmed by the logs are: `CutMix → threshold instability`, `uniform soup on unstable checkpoints → dilution`, `PolyLoss → opaque training signal`. Here is the corrected experiment to add to `experiments.py`:

```python
EXPERIMENTS["dinov3h_apex_v2"] = replace(
    DINOV3_H16,
    run_name="dinov3h_apex_v2",
    local_data_dir="clean_dataset",

    # --- PEFT: r16 (not r64) — faster convergence, cleaner gradients ---
    adapter_method="lora",
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    use_rslora=True,

    # --- 518px native --- 
    image_size=518,
    gradient_checkpointing=True,

    # --- Head ---
    pooling="cls_mean",
    head_dropout=0.15,
    drop_path_rate=0.0,  # OFF in stage 1

    # --- CRITICAL FIX: ASL, NOT PolyLoss ---
    # PolyLoss inflated loss values make it hard to read convergence signal.
    # ASL is proven on your dataset, gives clean 0.3-0.7 range eval_loss.
    loss_type="asl",
    asl_gamma_neg=2.0,
    asl_gamma_pos=0.0,
    label_smoothing=0.05,

    # --- CRITICAL FIX: NO CutMix ---
    # CutMix causes threshold oscillation 0.43→0.93 every epoch.
    # Remove it. Hard labels = stable decision boundary.
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.70,
    use_coarse_dropout=False,
    use_blur=True,

    # --- Stage 1: 50 epochs, lower LR, double warmup ---
    epochs_peft=50,
    lr_peft=5e-5,         # Was 1e-4 — RSLoRA r16 alpha=32 → scale=32/√16=8, 5e-5 safer
    batch_size=8,         # Was 4 — better LayerNorm stats per step
    grad_accum=4,         # effective batch = 32 (same)
    warmup_ratio=0.10,    # Was 0.05 — more stable start
    weight_decay=0.05,
    lr_scheduler="cosine",
    grad_clip=1.0,

    # --- Stage 2: shorter, conservative ---
    epochs_partial=8,     # Was 12 — ASL+clean labels converge faster
    unfreeze_last_n=-1,
    lr_partial=6e-6,      # Slightly lower than apex's 8e-6
    use_llrd=True,
    llrd_decay=0.87,

    # --- Pipeline ---
    use_ema=True,
    ema_decay=0.9995,
    
    # CRITICAL FIX: greedy soup (not uniform)
    # Uniform dilutes bad ep16-style checkpoints.
    # Greedy only keeps checkpoints that improve MCC.
    soup_strategy="greedy",
    save_top_k=8,

    use_calibration=True,
    calibration_method="enhanced",
    tta_eval="light",
    tta_infer="auto",

    # Data splits
    val_model_split=0.05,
    val_calib_split=0.05,
    test_split=0.10,

    # Infrastructure
    torch_compile=False,
    bf16=True,
    early_stopping=15,
)
```

***
## The AUROC Signal Is The Key
Your `eval_auroc` went: `0.8831 → 0.8904 → 0.8851 → 0.8975 → 0.8930 → **0.9203** → 0.9060 → 0.9083 → 0.8999 → 0.9102 → **0.9122** → 0.8737 → 0.8737`. 

AUROC is **threshold-independent** — it measures raw ranking quality. The fact that AUROC hit `0.9203` at epoch 11 while accuracy was "only" 0.916 tells you something important: **your model's discrimination ability is actually very good**, but the probability scale is miscalibrated (from CutMix+PolyLoss) making threshold selection noisy. After Stage 2 + calibration, the calibration step will fix the probability outputs and convert that AUROC-0.92 latent quality into stable threshold predictions. Do not judge Stage 1 by `natix_accuracy@0.5` — judge by `natix_accuracy_opt` and AUROC. 

***
## The One-Line Summary of What's Happening
**Stage 1 worked** — your model reached AUROC=0.92, MCC_opt=0.7277, which maps to `natix_reward_opt=0.555`. **Stage 2 is running now** and the `grad_norm=14.5` on step 1 is expected when unfreezing 901M params for the first time. Let it finish. After it completes, compare Stage 2 eval to Stage 1 best (ep13/14). Then launch `dinov3h_apex_v2` with ASL+no CutMix+greedy soup for a clean ceiling run. That is your real path to `natix_reward > 0.65`.
Now I have every piece of the puzzle. Let me give you the complete, deeply honest, actionable answer.

***

# Full Deep Diagnosis: Why Your Run Caps at 91–92% and Exactly What To Do

## 1. What The Logs Actually Tell You

Let me tabulate all 16 epochs:

| Epoch | AUROC | MCC_opt | natix_acc_opt | natix_acc@0.5 | best_threshold | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.824 | 0.492 | 0.860 | 0.824 | 0.67 | 20 | 29 | 6 |
| 2 | 0.855 | 0.661 | 0.900 | 0.892 | 0.68 | 31 | 18 | 7 |
| 3 | 0.875 | 0.676 | 0.904 | 0.892 | 0.52 | 32 | 17 | 7 |
| 5 | 0.919 | 0.740 | **0.916** | 0.880 | **0.91** | **40** | **9** | 12 |
| 7 | 0.890 | 0.731 | 0.920 | 0.916 | 0.54 | 33 | 16 | 4 |
| 13 | 0.908 | 0.721 | 0.916 | 0.912 | 0.64 | 35 | 14 | 7 |
| 16 | 0.912 | 0.675 | 0.896 | 0.856 | **0.93** | 37 | 12 | 14 |

The ceiling is **~0.920 `natix_accuracy_opt`** and it was hit already by **epoch 7**. Since then: flat. This means the problem is not "training not finished." The problem is **architectural / data** — you've already saturated what this configuration can learn. 

***

## 2. The Three Real Causes (Found In Project Code)

### Cause #1 — PolyLoss + CutMix Is Producing Soft Labels But Your TP/TN Counts Show Hard Label Behavior

In your `experiments.py` `dinov3h_apex`: 

```python
loss_type="poly",
mixing_mode="cutmix",
```

When CutMix is active, labels become soft (e.g., 0.7/0.3 mixtures). **PolyLoss is designed for this.** But look at your confusion matrix — `tp + tn + fp + fn = 250` every single epoch, exactly your val size. **Val does not use CutMix** (only train does). So the validation is correct. The issue is that during training, your model sees soft-labeled CutMix images but **your val split is only 250 images** — 5% of your data. With 250 images, each wrong prediction moves accuracy by 0.4%. So the floor you're seeing isn't the model's true ceiling.

**But more importantly:** look at epoch 5 — `best_threshold = 0.91`. Epoch 4 — `best_threshold = 0.36`. Epoch 9 — `best_threshold = 0.82`. Epoch 16 — `best_threshold = 0.93`. The optimal threshold is **swinging wildly from 0.36 to 0.93 every few epochs.** This is the #1 clinical sign that your model's probability outputs are **miscalibrated and unstable.** A well-training model has a threshold that slowly converges toward a stable value. Yours is all over the place because CutMix is producing mixed probability outputs that don't organize into a clean decision boundary. [shadecoder](https://www.shadecoder.com/topics/cutmix-a-comprehensive-guide-for-2025)

***

### Cause #2 — RSLoRA + r64 + lr=1e-4 Is Almost Certainly Using the Wrong LR Scaling

In `experiments.py`: 

```python
lora_r=64,
lora_alpha=128,   # 2x rank = standard LoRA scaling
use_rslora=True,
lr_peft=1e-4,
```

The February 2026 arxiv paper on LoRA rank/LR scaling is explicit: [arxiv](https://arxiv.org/abs/2602.06204)

> *"Specifically, we identify two regimes: one where the optimal learning rate remains roughly invariant across ranks, and another where it scales **inversely with rank**."*

RSLoRA uses \( \text{scale} = \frac{\alpha}{\sqrt{r}} \) instead of \( \frac{\alpha}{r} \). This means the effective update magnitude is **bigger** than standard LoRA at r=64.  Your `lr_alpha=128` with RSLoRA means the effective scale factor is \( \frac{128}{\sqrt{64}} = 16 \) — which is **very large**. The emergentmind RSLoRA review is also clear: [emergentmind](https://www.emergentmind.com/topics/rank-stabilized-lora-rslora)

> *"Increasing r in standard LoRA beyond small values (e.g., r=16) does not improve learning, with loss curves saturating."*

RSLoRA fixes this — but only if your LR is appropriate. With `lr=1e-4` and `alpha=128` at `r=64` with RSLoRA, you are likely **over-stepping**. This explains why loss goes `10.88 → 8.16 → 7.31 → 6.75 → 6.61...` and then hovers around `5.3–6.0` for epochs 5–16 without further decrease. That is characteristic of LR too large causing the optimizer to orbit a minimum without converging. [arxiv](https://arxiv.org/abs/2602.06204)

***

### Cause #3 — 518px Batch=4 + Grad Accumulation=8 ≠ Batch 32

This is subtle but **critical.** In `experiments.py`: 

```python
image_size=518,
batch_size=4,
grad_accum=8,   # "effective batch = 32" (comment in code)
```

From the Stack Overflow and PyTorch forum research: **batch_size=4 grad_accum=8 does NOT equal batch_size=32** in practice when you have BatchNorm or LayerNorm. ViT-H uses LayerNorm throughout. With batch=4, the LayerNorm statistics inside each real forward pass are computed on 4 samples. The accumulated gradients carry the noise of 4-sample statistics, and you update with 8 of those noisy gradients accumulated. This is different from a true batch of 32.  The effective noise is higher, which contributes to that bouncing loss floor. [stackoverflow](https://stackoverflow.com/questions/73844065/performance-gap-between-batch-size-32-and-batch-size-8-gradient-accumulati)

***

## 3. What You Should Actually Do Right Now

There are **two paths**. I'll give you both with exact changes.

***

### Path A — Kill The Current `dinov3h_apex` Run and Launch This Fix (Highest Impact, Immediate)

**Stop the current run.** It will not improve significantly beyond epoch 7's plateau. Here is the exact config change in `experiments.py`:

```python
EXPERIMENTS["dinov3h_apex_fixed"] = replace(
    DINOV3_H16,
    run_name="dinov3h_apex_fixed",
    local_data_dir="clean_dataset",

    # PEFT — r16 with RSLoRA (not r64: r64 too slow to converge, needs LR retuning)
    adapter_method="lora",
    lora_r=16,
    lora_alpha=32,          # 2x rank
    lora_dropout=0.05,
    target_modules="all-linear",
    use_rslora=True,

    # Resolution — stay at 518px (fine, this is correct)
    image_size=518,
    gradient_checkpointing=True,

    # Head
    pooling="cls_mean",
    head_dropout=0.15,
    drop_path_rate=0.0,     # Turn OFF stochastic depth for Stage 1

    # Loss — ASL, NOT PolyLoss (ASL is stable and proven for binary roadwork)
    loss_type="asl",
    asl_gamma_neg=2.0,
    asl_gamma_pos=0.0,
    label_smoothing=0.05,

    # Stage 1 — shorter, lower LR, no CutMix
    epochs_peft=40,
    lr_peft=5e-5,           # HALF of apex — critical fix for RSLoRA r16
    batch_size=8,           # DOUBLE the batch per step
    grad_accum=4,           # effective batch = 32 (same), but 2x better stats per step
    warmup_ratio=0.10,      # DOUBLE warmup — gives more stable start
    weight_decay=0.05,
    lr_scheduler="cosine",
    grad_clip=1.0,

    # Stage 2 — conservative full FT
    epochs_partial=12,
    unfreeze_last_n=-1,
    lr_partial=8e-6,
    use_llrd=True,
    llrd_decay=0.85,

    # Augmentation — NO CutMix, NO heavy aug for now
    mixing_mode="none",
    use_heavy_aug=False,
    crop_scale_min=0.7,
    use_coarse_dropout=False,
    use_blur=True,

    # Pipeline
    use_ema=True,
    ema_decay=0.9995,
    soup_strategy="greedy",
    save_top_k=5,
    use_calibration=True,
    calibration_method="enhanced",
    tta_eval="light",
    tta_infer="auto",

    # Data
    val_model_split=0.05,
    val_calib_split=0.05,
    test_split=0.10,

    # Infrastructure
    torch_compile=False,
    bf16=True,
    early_stopping=15,
)
```

Launch with:
```bash
python -m roadwork_classifier.train.run train --experiment dinov3h_apex_fixed
```

**Why each change matters:**

| Change | Why |
|---|---|
| `r16` instead of `r64` | r64 needs LR retuning with RSLoRA; r16 converges reliably at 1e-4 to 5e-5 range  [emergentmind](https://www.emergentmind.com/topics/rank-stabilized-lora-rslora) |
| `lr=5e-5` (was 1e-4) | With RSLoRA r16 `alpha=32`, effective scale = 32/√16 = 8 — much saner than r64's 16  [arxiv](https://arxiv.org/abs/2602.06204) |
| `batch_size=8` (was 4) | Better LayerNorm statistics per forward pass; less noise per accumulated step  [discuss.pytorch](https://discuss.pytorch.org/t/performance-gap-between-batch-size-32-and-batch-size-8-gradient-accumulation-4/162135) |
| `warmup_ratio=0.10` (was 0.05) | Prevents early oscillation; your log shows `loss=10.88` in first step — too sharp  |
| `mixing_mode="none"` | Removes CutMix; stops threshold instability; ASL + hard labels = clean decision boundary  [shadecoder](https://www.shadecoder.com/topics/cutmix-a-comprehensive-guide-for-2025) |
| `loss_type="asl"` | Binary, stable, already proven to work; PolyLoss scale depends on epsilon tuning you haven't done  [optax.readthedocs](https://optax.readthedocs.io/en/latest/api/losses.html) |
| `drop_path_rate=0.0` | Stage 1 is already regularized by LoRA; stochastic depth doubles regularization pressure on small data  |

***

### Path B — Run `dinov3h_simple_ft` Right Now (Fastest Path to 95%+)

This config already exists in your codebase and is **exactly the right design** for your data size: 

```python
# Already defined — no changes needed
adapter_method="none",  # Full FT, all 840M params from epoch 1
loss_type="asl",
mixing_mode="none",
use_heavy_aug=False,
lr_peft=2e-5,
epochs_peft=30,
grad_accum=2,           # effective batch 32
warmup_ratio=0.05,
use_llrd=True,
llrd_decay=0.95,
```

Launch immediately:
```bash
python -m roadwork_classifier.train.run train --experiment dinov3h_simple_ft
```

This is the **diagnostic run** that tells you what DINOv3-H can actually do on your dataset in 3–4 hours. If it gets `natix_accuracy_opt > 0.95` by epoch 10, you know the APEX config was the problem. If it also caps at 0.92, the problem is your **labels or dataset split**.

***

## 4. The Real Signal You Need to Watch

When you launch the fixed run, watch for these three things — not raw accuracy:

1. **`eval_best_threshold` stability**: Should converge toward a stable value (0.55–0.75 range) and stop jumping. If it still jumps 0.36→0.91 every few epochs, CutMix or label noise is still the issue.

2. **`eval_loss` trajectory**: With `lr=5e-5` and ASL, you should see loss drop below `0.50` by epoch 5 and continue declining. If it plateaus at `0.65–0.70` like before, the data has noise.

3. **`tn` count growing**: You currently get 30–40 TN out of ~50 real negatives. If this doesn't reach 45+ by epoch 10, your model is not seeing enough diversity in negative samples — and you need ZOD data.

***

## 5. The 2026 Best Practice Summary (What Research Actually Confirms)

The key finding from the Feb 2026 LR/LoRA paper  is that at r=64 with RSLoRA, **you must reduce LR proportionally to the rank increase or you overshoot**. Your `dinov3h_apex` config uses `lr=1e-4` tuned at r=64 — but no LR sweep was done. The emergentmind RSLoRA reference is explicit: without LR retuning, "loss curves saturating and matching the low-rank case."  That is exactly what you see. [arxiv](https://arxiv.org/html/2602.06204v1)

The CutMix finding from the shadecoder 2026 guide  is also relevant: CutMix works when the dataset is large enough that mixed-label samples are statistically useful. On 250-sample validation, mixed labels during training produce unstable decision boundaries — exactly the `best_threshold` oscillation in your logs. "Track calibration and robustness metrics, not just accuracy" — your calibration is broken as evidenced by the threshold jumping. [shadecoder](https://www.shadecoder.com/topics/cutmix-a-comprehensive-guide-for-2025)

**Bottom line:** Stop the current run. Launch `dinov3h_simple_ft` as a sanity baseline in parallel (it runs fast), and launch `dinov3h_apex_fixed` as the proper APEX attempt. If `simple_ft` hits 95%+ first, you learn the architecture was right and APEX settings were wrong. If both cap at 92%, you open your dataset and look for label noise.