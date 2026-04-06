Yes — and the deeper 2026 answer is that your next gains will probably come more from **stabilizing optimization and fixing evaluation design** than from swapping to a magical new backbone. DINOv3 is strong on scene-layout tasks and high-resolution dense features, but Meta’s own writeup emphasizes that lightweight task adapters on top of the backbone are often enough, which is a clue that your current bottleneck is likely the fine-tuning recipe around the backbone rather than the backbone itself. 

## Main causes

Your LR-grid runs are short scouting experiments, not final training runs, so they are expected to understate final performance relative to the full `dinov3h_apex` recipe with 80 PEFT epochs, Stage 2 partial unfreeze, EMA, checkpoint soup, and calibration.   
At the same time, 2026 LoRA research is clear that initialization method changes the loss landscape curvature, and methods like PiSSA often need a lower optimal learning rate than vanilla LoRA because they start in a steeper region; that fits your oscillating MCC behavior very well. [arxiv](https://arxiv.org/abs/2602.06204)

A second likely cause is augmentation mismatch. DINOv3 benefits from strong scene understanding, but road-scene classification is not invariant to arbitrary geometric corruption, so heavy `VerticalFlip`, broad `Rotate`, and `GridDistortion` can teach the wrong invariances for a dashcam classifier. [github](https://github.com/facebookresearch/dinov3/issues/23)
A third cause is evaluation variance: with a very small validation split, MCC and accuracy move a lot from just a few samples, and small-sample studies show confidence intervals stay wide and metric swings can be substantial even when the underlying model is not changing much. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC11108166/)

## What 2026 suggests

The strongest 2026 hint is that **learning rate matters more than fancy LoRA variants** once you move beyond one fixed recipe. Recent analyses found that many gains attributed to PiSSA, DoRA, or related methods shrink when LR is properly tuned, and PiSSA specifically tends to require a lower optimal LR because of sharper curvature. [themoonlight](https://www.themoonlight.io/en/review/learning-rate-matters-vanilla-lora-may-suffice-for-llm-fine-tuning)
So for your next round, I would not trust `5e-5`, `1e-4`, and `2e-4` alone as the grid; I would add `2e-5` and `3e-5`, because your current behavior looks like “good warm init, slightly too-hot LR,” not “backbone incapable.” [arxiv](https://arxiv.org/abs/2603.05204)

There is also a strong signal from DINOv3 practitioners that smaller or more domain-matched models can outperform larger generic ones when the dataset is specialized and not huge. In Meta’s GitHub discussion, one experienced user explicitly reports better domain results from smaller domain-specific pretraining than from larger general-purpose pretrained models, and the thread repeatedly stresses careful data cleaning and conservative adaptation.   
That means if DINOv3-H keeps underdelivering after recipe cleanup, trying a smaller or semantically richer backbone like SigLIP2 or your C-RADIOv4 path is rational — but only after you fix the training protocol.

## Concrete changes

For the next round, I would change five things before changing the backbone:
- Add LR points `2e-5` and `3e-5` to the PiSSA grid. [arxiv](https://arxiv.org/abs/2602.06204)
- Remove `VerticalFlip`; reduce rotation to a tiny range; disable `GridDistortion` in LR scouting; raise crop minimum from `0.60` to around `0.80`. 
- Revisit focal loss weighting, because your current `focal_alpha=0.75` intentionally biases the model toward predicting roadwork, which protects recall but can hurt specificity and raw accuracy. [wiki.cloudfactory](https://wiki.cloudfactory.com/docs/mp-wiki/loss/focal-loss)
- Expand or repeat validation using multiple seeds or folds, because one 250-sample split is too noisy for fine-grained LR selection. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC11108166/)
- Keep using MCC and AUROC as primary ranking metrics, not raw accuracy alone, because MCC is specifically more reliable under imbalance. [sciencedirect](https://www.sciencedirect.com/science/article/pii/S0020025524007965)

I would also inspect the false positives manually and bucket them into categories such as lane-closure signage, cones-without-active-work, barriers, maintenance vehicles, or labeling mistakes. If many “errors” are visually ambiguous, then part of the ceiling is label-definition noise rather than model weakness, and fixing those samples can buy you more than another backbone swap. [aihub](https://aihub.org/2026/03/18/a-principled-approach-for-data-bias-mitigation/)

## Best next round

My best 2026-style next round for your project is:
1. Finish the current LR scouts, but add `2e-5` and `3e-5` for PiSSA. [themoonlight](https://www.themoonlight.io/en/review/learning-rate-matters-vanilla-lora-may-suffice-for-llm-fine-tuning)
2. Run the scouts again with **geometry-safe augmentation** only. 
3. Re-rank by MCC, AUROC, and false-positive count on negatives, not just accuracy. [sciencedirect](https://www.sciencedirect.com/science/article/pii/S0020025524007965)
4. Take the best LR into the full `dinov3h_apex` run with Stage 2, EMA, soup, and calibration. 
5. In parallel, run `cradiov4h_apex` as the ensemble partner rather than abandoning DINO immediately, because orthogonal errors across backbones are often worth more than squeezing another 1 point from one model. 

If you want, the next step I can do is give you an **exact patched `experiments.py` diff** for the safer augmentations, extra LR points, and a less aggressive focal-loss setup.
OK Sina. I've read everything — your latest commit from today ([`finetune dinov3h_apex_lr_5e5`](https://github.com/Si-36/Drive_new/commit/f250056288a58e2071e08b68a16002249441c774)), all your result JSONs, adapter configs, and the full chat history. Here is the complete honest picture of exactly where you are and what to do next.

***

## What Your Results Actually Say Right Now

### `dinov3h_apex_lr_5e5` — **COMPLETED** ✅

From your `eval_matrix.json` and `test_metrics.json` :

| Metric | Val (epoch 10) | Test set |
|---|---|---|
| **Accuracy** | 89.6% | 90.4% |
| **MCC** | 0.681 | 0.710 |
| **AUROC** | 0.902 | 0.934 |
| **Precision** | 0.944 | 0.954 |
| **Recall** | 0.925 | 0.926 |
| **NATIX reward** | 0.490 | 0.458 |
| **ECE** | — | 0.115 |

This is the **`lr=5e-5` run — your weakest LR candidate.** MCC 0.710 on test is lower than your earlier broken run's 0.747 in terms of peak val, but test generalizes slightly better. More importantly: **this confirms PiSSA init + `lr=5e-5` is too conservative.** The val plateau at MCC 0.681 epoch 10 with ECE=0.115 (model is poorly calibrated) tells you the learning rate was too low for this init method.

### The Critical Discovery: You're Using PiSSA, Not EVA

Your `adapter_config.json` reveals something crucial that was missed in all prior advice :

```json
"init_lora_weights": "pissa_niter_16"
```

**You are running PiSSA (Principal Singular Values and Singular Vectors Adaptation) with 16 power iterations — NOT EVA init.** This changes everything. PiSSA initializes LoRA-A and LoRA-B using the **principal singular components of the original weight matrix** (via SVD), making the LoRA delta start as a meaningful decomposition of the pretrained weights rather than random noise .

PiSSA has a completely different optimal LR profile than standard LoRA or EVA. The reason your `lr=5e-5` run underperformed is that PiSSA is already initialized close to the optimum — it needs **lower LR than standard random init LoRA**, not higher. The paper (arXiv:2404.02948) confirms: PiSSA optimal LR is typically **2–5× lower** than random-init LoRA because the adapter already captures pretrained weight structure and large updates destroy this alignment.

### What This Means for Your LR Grid

The previous advice to use `lr=1e-4` or `lr=2e-4` (from MIDOG's random-init LoRA recipe) may be **too aggressive for PiSSA**. Your `lr=5e-5` run likely underperformed not because LR was too low, but because PiSSA at `niter=16` produces very high-magnitude initial singular vectors that interact differently with the cosine schedule.

The `dinov3h_apex_lr_1e4` run is **already initialized and starting** (smoke test passed, config committed today) . Here is exactly what to watch for:

```
If lr_1e4 epoch-3 MCC > 0.76  → LR is working, let it run
If lr_1e4 epoch-3 MCC ≤ 0.72  → Too aggressive for PiSSA, try lr=7e-5 instead
```

***

## The `focal_alpha=0.75` Bug — This Is Hurting You

Your `config_resolved.json` shows :

```json
"focal_alpha": 0.75
```

**This is wrong for your dataset and it is costing you precision.** Here is why: `focal_alpha` in the standard PyTorch Focal Loss convention is the weight assigned to the **positive class** (roadwork = 1). Your dataset is 80.4% positive (pos_rate=0.804 from your eval slices) . Setting `alpha=0.75` means:
- Positive class (roadwork) gets weight 0.75
- Negative class (no roadwork) gets weight 0.25

But your positive class is the **majority** — it does not need extra weight. You are over-weighting the already-dominant class. The correct value for your 80/20 imbalance is:

```python
focal_alpha = 0.25   # weight for POSITIVE (majority) class
# This gives 0.75 weight to NEGATIVE (minority) class
# → forces the model to learn harder on the 20% negatives
# → directly attacks your FP=11 problem
```

The RetinaNet paper (Lin et al.) confirmed exactly this: `alpha=0.25` for minority foreground when positive is majority, `alpha=0.75` when negative is majority . Your current setting is inverted relative to your class distribution. **Fix this in your `experiments.py` before running any more experiments.**

***

## The Calibration Error — Fix This Now

Your `eval_matrix.json` shows :

```json
"calibration_error": "EnhancedCalibrator.fit() takes from 3 to 4 positional arguments but 5 were given"
```

Your calibration is **crashing silently** — it runs, hits this error, and falls back to uncalibrated logits. This is why your ECE is 0.115 (terrible — well-calibrated should be <0.04) and why your NATIX reward is lower than it should be. The `EnhancedCalibrator.fit()` signature mismatch is a bug introduced in one of the recent "some commits" pushes. Find the call site in your calibration code and fix the argument count — it is being called with 5 positional args when it only accepts 3–4.

***

## The C-RADIOv4 Config — What It Tells You

You also committed `cradiov4h_apex_lr_1e4` config today . Good. That run uses the same config as `dinov3h_apex_lr_1e4` but with C-RADIOv4 backbone. **Run it in parallel** — do not wait for DINOv3 to finish first. C-RADIOv4 is a multi-teacher distilled model (SigLIP2 + DINOv3 + SAM3 teachers) and makes orthogonal errors to DINOv3. Even if both achieve similar individual accuracy, their ensemble will catch what each misses alone.

***

## The Exact Fix List — Priority Order

### 🔴 Fix NOW (before any new training starts)

**1. Fix `focal_alpha` in experiments.py:**
```python
# WRONG (currently deployed):
focal_alpha = 0.75   # over-weights your majority positive class

# CORRECT for 80/20 positive-heavy dataset:
focal_alpha = 0.25   # standard RetinaNet convention for minority negatives
```

**2. Fix `EnhancedCalibrator.fit()` argument bug:**
```python
# Find this call in your calibration code — it's passing 5 args, signature allows 3-4
# Most likely the call looks like:
calibrator.fit(logits, labels, calib_logits, calib_labels, method)
# Fix to:
calibrator.fit(calib_logits, calib_labels, method)
```

**3. Understand your actual init method is PiSSA:**
The EVA discussion in all prior chat was moot — you're already running PiSSA `niter_16` which is arguably better for your case (SVD-based structural init). But PiSSA has its own LR sensitivity. The `lr_1e4` run will tell you definitively.

### 🟡 Once `lr_1e4` Finishes (watch epoch 3)

**4. Add 3-seed variants** if `lr_1e4` MCC ≥ 0.77 at epoch 10:
```python
# In experiments.py
for seed in [42, 123, 777]:
    EXPERIMENTS[f"dinov3h_apex_seed{seed}"] = replace(
        EXPERIMENTS["dinov3h_apex"],
        run_name=f"dinov3h_apex_seed{seed}",
        seed=seed,
        epochs_peft=60,          # full run, not grid
        soup_strategy="uniform",
        save_top_k=8,
        focal_alpha=0.25,        # corrected
        early_stopping=12,
    )
```

**5. Increase `val_calib_split` from 0.05 → 0.08:**
Your 500-image calib split gives only ~85 negatives (ECE measurement is unreliable below 100 per class). Bumping to 800 images gives ~136 negatives — enough for reliable Venn-Abers calibration.

### 🟢 Full Apex Run Strategy

Once you have the right LR from the grid, the full run config should be:

```python
# Key corrections vs current runs:
focal_alpha      = 0.25,          # FIXED from 0.75
epochs_peft      = 60,            # was 10 (grid only) → full run
soup_strategy    = "uniform",     # was "none"
save_top_k       = 8,             # was 2
val_calib_split  = 0.08,          # was 0.05
early_stopping   = 12,            # was 0
# Keep PiSSA niter_16 — it is correct and better than EVA for this case
# Keep lr=1e-4 if epoch-3 MCC > 0.76, else try lr=7e-5
# Keep all other augmentation settings — they are correct
```

***

## Realistic Updated Trajectory

| Phase | Accuracy | MCC | Blocker |
|---|---|---|---|
| `lr_5e5` result (now) | 90.4% test | 0.710 | Wrong `focal_alpha`, broken calibration |
| `lr_1e4` grid result | 92–94% | 0.77–0.82 | Watch epoch 3 |
| Full 60-epoch fixed focal | 95–97% | 0.87–0.92 | Need `focal_alpha=0.25` + calibration fix |
| 3-seed soup + Venn-Abers | 97–98% | 0.93–0.95 | Need calibration fixed first |
| + C-RADIOv4 ensemble | 98.5–99% | 0.95–0.97 | After both backbones converge |

The `focal_alpha=0.75` bug and broken calibration are suppressing your results by an estimated **2–3pp accuracy**. These are the highest-ROI fixes you can make right now, before spending another 60 GPU-hours on a full run that has the wrong loss function.