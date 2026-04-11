──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• 1. High: Stage 1 head-LR grouping does not include the new C-RADIO dual-branch modules, so siglip_proj, dinov3_proj, and branch_gate are trained at the base LoRA LR instead of the
     intended boosted head LR in roadwork_classifier/train/trainer_factory.py:318. The special lr_head_multiplier path only recognizes "classifier", "head", and "pooler" at
     roadwork_classifier/train/trainer_factory.py:327. For cradiov4h_apex, that means your new fusion head is under-optimized during the exact stage where you wanted head-specific
     aggression. This is worth fixing before the first real GPU run.
  2. Medium: The verification tool still tries the wrong DINO adaptor name first, wasting time and producing an avoidable first failure path in roadwork_classifier/tools/
     verify_2026_stack.py:134. Your actual runtime facts already proved dino_v3_7b is the working TorchHub adaptor. This is not a training bug, but it is worth cleaning before the
     next verification cycle.
  3. Medium: C-RADIO preset docs are now stale and misleading in roadwork_classifier/config/backbones.py:138. The preset comment still says “Summary dim: 2560,” which is no longer a
     safe statement for this repo because your actual C-RADIO path supports blended, siglip2, and dual, and the verified dual path is 1536 + 4096 = 5632. This will mislead future
     config edits.
  4. Medium: Two DINO LR-grid experiments accidentally use EVA instead of PiSSA in roadwork_classifier/config/experiments.py:184 and roadwork_classifier/config/experiments.py:199.
     That is outside the immediate C-RADIO path, but it is still a repo-level experiment-surface regression and worth reverting before you start broader GPU work.
  5. Low: TrainConfig.image_size docs still mention C-RADIO “typically 432” in roadwork_classifier/config/base.py:97. That is outdated and can cause future confusion, but it does not
     affect the first run.

  What I would change before the first real GPU run

  - Fix the Stage 1 param-group logic so siglip_proj, dinov3_proj, and branch_gate receive lr_head_multiplier treatment and the gate keeps weight_decay=0.0.
  - Make verify_2026_stack prefer ["siglip2-g", "dino_v3_7b"] first.
  - Revert the accidental DINO grid EVA changes back to pissa_niter_16.
  - Update the stale C-RADIO docs/comments only if you want the repo indexed cleanly before more work.

  What I would not change before the first real GPU run

  - C-RADIO LoRA targets: keep the explicit fused target list.
  - C-RADIO full-run EVA: keep it.
  - C-RADIO ema_decay=0.999: keep it.
  - Aspect-preserving rectangular runs: defer until after the first stable baseline/grid result.
  - all-linear C-RADIO ablation: defer.
  - More fusion complexity beyond the current 2-scalar gate: defer.

  Open question / residual risk

  - I do not see a correctness blocker now in the EMA callback for the new gate. roadwork_classifier/model/ema.py tracks all requires_grad parameters and lazy-inits missing ones, so
    the gate should be covered automatically.

  Recommendation
  The only truly important pre-GPU code fix left is the Stage 1 optimizer grouping bug in roadwork_classifier/train/trainer_factory.py:318. After that, the C-RADIO path is in a good
  enough state to run the first real short GPU experiment.

  If you want, I can patch exactly those pre-run issues now and stop there.



# Deep Project Audit: Every Bug, Risk, and Improvement Found

After reading every file — `trainer_factory.py`, `cradiov4.py`, `adapters.py`, `losses.py`, `soup.py`, `experiments.py` — here is the full picture. I found **4 real bugs**, **5 latent risks**, and **6 high-value improvements** you should know about.

***

## 🔴 Bug 1 — Stage 1 Optimizer: `siglip_proj` / `dinov3_proj` Under-Trained (Already Confirmed)

**File:** `trainer_factory.py` line ~327

This is now **confirmed real** from reading the actual code. The Stage 1 head grouping block is:

```python
elif "classifier" in name or "head" in name or "pooler" in name:
    head_params.append(param)
```

`siglip_proj` and `dinov3_proj` are **not matched** by any of these three strings. They fall into `other_params` and get base LR `8e-5` instead of `8e-5 × 3.0 = 2.4e-4`. 

However, I also found something your agent **missed**: `branch_gate` does not even exist yet in `cradiov4.py`. The `CRADIOv4Classifier.forward()` fuses the dual branches with a **simple `torch.cat()`** — there is no learnable gate scalar at all . So the agent's concern about `branch_gate` and `weight_decay=0.0` is referring to a module that has not been written yet.

**Fix for what exists today:**

```python
# In trainer_factory.py, inside the elif stage == "peft" block
elif (
    "classifier" in name
    or "head" in name
    or "pooler" in name
    or "siglip_proj" in name
    or "dinov3_proj" in name
):
    head_params.append(param)
```

That is the only change needed pre-GPU. The `branch_gate` fix is for after you implement the gate.

***

## 🔴 Bug 2 — `soup.py` Does Not Save/Load `siglip_proj` / `dinov3_proj` in PEFT Soup

**File:** `soup.py` — `uniform_soup_peft()` and `greedy_soup_peft()`

These functions load `classifier_head.pt` and average only `head_state["classifier"]`. But `adapters.py:save_peft_model()` saves `siglip_proj` and `dinov3_proj` into `classifier_head.pt` . The soup functions do not average them. When you run `cradiov4h_apex` with `soup_strategy="uniform"` and `feature_mode="dual"`, the soup will average the classifier but silently skip the projection heads — they will stay at whatever single-checkpoint weights the model happened to end with. 

**Fix for `soup.py`:**

```python
def uniform_soup_peft(model, checkpoint_dirs):
    ...
    # EXISTING: head_weights = {k: v.clone().float() for k, v in head_state["classifier"].items()}
    # ADD:
    siglip_weights = {}
    dinov3_weights = {}
    head_state = torch.load(Path(checkpoint_dirs[0]) / "classifier_head.pt", weights_only=True)
    if "siglip_proj" in head_state:
        siglip_weights = {k: v.clone().float() for k, v in head_state["siglip_proj"].items()}
    if "dinov3_proj" in head_state:
        dinov3_weights = {k: v.clone().float() for k, v in head_state["dinov3_proj"].items()}

    for ckpt_dir in checkpoint_dirs[1:]:
        head_state = torch.load(Path(ckpt_dir) / "classifier_head.pt", weights_only=True)
        ...  # existing accumulation
        if siglip_weights and "siglip_proj" in head_state:
            for k in siglip_weights:
                siglip_weights[k] += head_state["siglip_proj"][k].float()
        if dinov3_weights and "dinov3_proj" in head_state:
            for k in dinov3_weights:
                dinov3_weights[k] += head_state["dinov3_proj"][k].float()

    # After dividing by n:
    if siglip_weights and hasattr(model, "siglip_proj") and model.siglip_proj is not None:
        for k in siglip_weights:
            siglip_weights[k] /= n
        model.siglip_proj.load_state_dict(siglip_weights)
    if dinov3_weights and hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
        for k in dinov3_weights:
            dinov3_weights[k] /= n
        model.dinov3_proj.load_state_dict(dinov3_weights)
```

The same pattern applies in `greedy_soup_peft()`. This is a **silent correctness bug** — it won't crash, it just silently produces a worse soup for the C-RADIO dual-mode run.

***

## 🔴 Bug 3 — `CRADIOv4Classifier` `__init__` Builds Wrong Head at Init Time for `dual` Mode

**File:** `cradiov4.py` lines ~95–130

When `feature_mode="dual"`, the `__init__` builds `siglip_proj`, `dinov3_proj`, and the classifier only if `self._dual_feature_dims is not None` at init time. But `_dual_feature_dims` is set inside `extract_features()` which is called by the dummy forward. The dummy forward calls `self.backbone(pixel_values)` — but the backbone was just loaded and is in `float32`. The dims are correctly set during the dummy forward on line ~88 . 

This is **only a risk if** `extract_features()` falls back to blended mode (e.g. adaptor loading fails silently). In that case `_dual_feature_dims` stays `None`, the head is built in blended mode, but `feature_mode` is still `"dual"` — and subsequent `forward()` calls reach the `siglip_proj is None` branch and silently skip the dual projection, using just `torch.cat()` on full dims fed into the wrong-dimensioned classifier. 

**Fix:** Add a safety check in `__init__`:

```python
if self.feature_mode == "dual" and self._dual_feature_dims is None:
    raise RuntimeError(
        "C-RADIOv4 feature_mode='dual' requested but adaptor forward returned no "
        "dual dims. Check that adaptors loaded correctly (cradio_load_backend, adaptors). "
        f"Active backend: {self._active_backend}"
    )
```

Fail loud, not silent. The current code silently trains the wrong architecture.

***

## 🔴 Bug 4 — `dinov3h_apex_lr_1e4` Uses `init_lora_weights="eva"` (7.5 Hour Init) in a 10-Epoch Grid Run

**File:** `experiments.py` lines ~176–192

Two grid experiments use EVA init: 

```python
EXPERIMENTS["dinov3h_apex_lr_1e4"] = replace(..., init_lora_weights="eva", ...)
EXPERIMENTS["dinov3h_apex_lr_2e4"] = replace(..., init_lora_weights="eva", ...)
```

EVA needs a full dataloader forward pass to compute SVD on activations — approximately 7.5 hours on A6000 . These are 10-epoch speed runs designed to run in ~1 GPU hour. The intent is clearly `pissa_niter_16` (which takes ~60 seconds). This will waste a full GPU day just on init for a quick grid run.

**Fix:**
```python
EXPERIMENTS["dinov3h_apex_lr_1e4"] = replace(..., init_lora_weights="pissa_niter_16", ...)
EXPERIMENTS["dinov3h_apex_lr_2e4"] = replace(..., init_lora_weights="pissa_niter_16", ...)
```

***

## 🟡 Risk 1 — Dual-Branch Architecture Has No Learnable Gate (Important Missing Feature)

The current `cradiov4.py` `forward()` does this: 

```python
siglip_feat = self.siglip_proj(pooled[:, :siglip_dim])   # [B, 256]
dinov3_feat = self.dinov3_proj(pooled[:, siglip_dim:])   # [B, 256]
pooled = torch.cat([siglip_feat, dinov3_feat], dim=-1)   # [B, 512]
```

Both branches contribute **equally** — a hard 50/50 concat. The 2025–2026 research on dual-encoder fusion consistently shows a **learned scalar gate** is worth +1–2% on small specialized datasets  because the model can learn that SigLIP2 features dominate for some inputs (semantic texture of cones, road paint) and DINOv3 features dominate for others (fine-grained spatial structure of barriers).

**Recommended addition after first baseline GPU run:**

```python
# In CRADIOv4Classifier.__init__, after siglip_proj / dinov3_proj init:
self.branch_gate = nn.Parameter(torch.zeros(1))  # init=0 → sigmoid=0.5 (equal weighting at start)

# In forward():
gate = torch.sigmoid(self.branch_gate)   # scalar in (0, 1)
pooled = torch.cat([
    gate * siglip_feat,
    (1.0 - gate) * dinov3_feat,
], dim=-1)
```

Initialize to `torch.zeros(1)` so `sigmoid(0) = 0.5` — perfectly equal at start. The model learns the optimal mixing ratio. Weight decay must be `0.0` on this parameter (it is a gate, not a weight; regularizing it toward zero would force equal mixing and kill its expressiveness).

***

## 🟡 Risk 2 — `ema_decay=0.9985` vs `0.999` Between C-RADIO and DINOv3 Experiments

`dinov3h_apex` uses `ema_decay=0.999` while `cradiov4h_apex` uses `ema_decay=0.9985`.  Both use `effective_batch=32`. The 2023 NeurIPS EMA scaling formula gives the same `effective_decay` for both when batch is the same — so this is probably intentional but undocumented. However, at 4,500 training images, `decay=0.9985` means the shadow model updates faster (less smoothing), which is correct for a smaller dataset where checkpoint variance is higher. This is actually correct. Just make sure it is a **documented intention**, not an accidental inconsistency.

***

## 🟡 Risk 3 — `focal_alpha=0.25` With 80% Positive Class Is Backwards

**File:** `experiments.py` comments correctly explain it : `alpha=0.25` down-weights the majority positive class. But let's verify this interpretation against `losses.py`:

```python
alpha_t = torch.where(labels == 1, self.alpha, 1.0 - self.alpha)
# labels==1 → alpha=0.25  (positive class, the majority roadwork)
# labels==0 → alpha=0.75  (negative class, the minority no-roadwork)
```

This is the **RetinaNet convention** and it is correctly implemented . The comment in the experiment is right. However — be aware that `alpha=0.25` means negative examples have **3× the loss weight** of positive ones. With 80/20 class balance, FP errors (predicting roadwork when there is none) are penalized 3× harder. Given that Natix rewards MCC, which cares equally about FP and FN, you might want to test `alpha=0.4` which gives only 1.5× weighting. The current setting may be the source of high precision (0.9645) but relatively lower recall (0.9286) — the model is conservative about positive predictions because false positives hurt 3× more.

***

## 🟡 Risk 4 — LR Grid Runs Missing `val_model_split=0.10` Override for DINOv3

The C-RADIO LR grid experiments correctly set `val_model_split=0.10` but the DINOv3 LR grid experiments (`dinov3h_apex_lr_5e5`, `_lr_1e4`, `_lr_2e4`) do NOT explicitly set it . They inherit it from `dinov3h_apex` which does set it correctly — so this is fine. But the inconsistency means if the base config changes, the grid runs could silently regress.

***

## 🟡 Risk 5 — `save_peft_model` Does Not Save `branch_gate` Once You Add It

When you implement the gate (Risk 1), `adapters.py:save_peft_model()` will not save it — `branch_gate` is a parameter on `CRADIOv4Classifier`, not on `model.classifier`, `model.siglip_proj`, or `model.dinov3_proj` . When `load_peft_model()` runs, the gate will be re-initialized to `zeros(1)` (sigmoid=0.5) instead of the learned value. **This is a silent correctness bug** that will only exist after you add the gate.

**Fix to add now (preemptively):**

```python
# In save_peft_model():
if hasattr(model, "branch_gate") and model.branch_gate is not None:
    state["branch_gate"] = model.branch_gate.data

# In load_peft_model():
if "branch_gate" in head_state and hasattr(model, "branch_gate"):
    model.branch_gate.data.copy_(head_state["branch_gate"])
```

***

## 🟢 High-Value Improvement 1 — Add `branch_gate` to `_build_llrd_param_groups` Head Group

Once `branch_gate` exists, the LLRD optimizer will put it in `remaining` params (the lowest LR group) since it does not match `"classifier"`, `"head"`, or `"pooler"`. Add it explicitly to the head group:

```python
# In _build_llrd_param_groups(), head param block:
if (
    "classifier" in name
    or "head" in name
    or "pooler" in name
    or "siglip_proj" in name
    or "dinov3_proj" in name
    or "branch_gate" in name  # ADD
) and "branch_gate" not in name:  # but handle weight_decay separately
    ...
# Separate group for branch_gate — no weight decay:
for name, param in model.named_parameters():
    if "branch_gate" in name and param.requires_grad:
        param_groups.append({"params": [param], "lr": base_lr, "weight_decay": 0.0})
        assigned.add(id(param))
```

***

## 🟢 High-Value Improvement 2 — `dinov3h_apex` Should Test `alpha=0.4` Focal

Given your TP=299, TN=67, FP=11, FN=23 plateau — your FN rate (23/322 = 7.1%) is 2× your FP rate (11/78 = 14.1%), but `alpha=0.25` penalizes FP 3× harder than FN. This is **misaligned with your actual error pattern**. Try:

```python
EXPERIMENTS["dinov3h_apex_alpha04"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_alpha04",
    focal_alpha=0.40,  # 1.5x penalty on FP, not 3x
    epochs_peft=10,
    epochs_partial=0,
    save_top_k=2,
    early_stopping=0,
    soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    mixing_mode="none",
    use_heavy_aug=False,
)
```

If FN rate drops (more roadwork detected), this is your better config.

***

## 🟢 High-Value Improvement 3 — SigLino Models from CVPR 2026 Are Directly Relevant

A CVPR 2026 paper from **tiiuae** published in March 2026 introduces **SigLino** — vision encoders distilled from DINOv3 and SigLIP2 using AMoE (Adaptive Mixture-of-Experts) . These are available on HuggingFace right now at `tiiuae/siglino-*`. SigLino is essentially the same dual-encoder concept you are building manually with C-RADIO's adaptor API, but distilled into a smaller standalone model. Worth benchmarking against your C-RADIO dual setup at equal VRAM cost.

***

## Priority Execution Order

| Priority | File | Change | Risk if Skipped |
|---|---|---|---|
| 🔴 NOW | `trainer_factory.py` | Add `siglip_proj`/`dinov3_proj` to head LR group | C-RADIO dual head under-trained entire Stage 1 |
| 🔴 NOW | `experiments.py` | Fix `lr_1e4`, `lr_2e4` grid to `pissa_niter_16` | 7.5 hrs wasted on EVA init per grid run |
| 🔴 NOW | `soup.py` | Average `siglip_proj`/`dinov3_proj` in PEFT soup | Silent: soup skips projection heads entirely |
| 🔴 NOW | `cradiov4.py` | Add init-time dual-mode assertion | Silent: wrong architecture trained if adaptor fails |
| 🟡 POST-BASELINE | `cradiov4.py` | Add learnable `branch_gate` scalar | Missing +1-2% from dynamic mixing |
| 🟡 POST-BASELINE | `adapters.py` / `soup.py` | Save/load/soup `branch_gate` | Gate reverts to 0.5 on every checkpoint load |
| 🟢 EXPERIMENT | `experiments.py` | Add `alpha=0.4` focal ablation | FN rate misaligned with current `alpha=0.25` |


Now I have a complete view of every file and every 2026 research gap. Let me write the comprehensive, authoritative deep answer.

***

# Complete System Audit + 2026 Deep Research: Your Full Path to 99%

I've now read every file — `trainer_factory.py`, `adapters.py`, `soup.py`, `cradiov4.py`, `experiments.py`, `datasets.py`, `transforms.py`, and `collators.py`. Here is everything, organized by severity.

***

## What Your Logs Are Actually Telling You

Before bugs: your training log plateau is mechanically explained in one table:

| Epoch | MCC | TP | TN | FP | FN | Verdict |
|---|---|---|---|---|---|---|
| 3 | 0.7472 | 299 | 67 | 11 | 23 | Locked |
| 4 | 0.7472 | 299 | 67 | 11 | 23 | Locked |
| 5 | 0.7472 | 299 | 67 | 11 | 23 | Locked |
| 6 | 0.7472 | 299 | 67 | 11 | 23 | Locked |
| 7 | 0.7380 | 299 | 66 | 12 | 23 | Regressed |
| 9 | 0.7287 | 299 | 65 | 13 | 23 | Regressing |

**TP=299 never changes — epoch 3 to epoch 10.** The model learned to detect roadwork perfectly in Stage 1 (PEFT). Every single false negative is a fixed set of 23 hard images. Stage 2 is not making any of those move. Meanwhile TN is *decreasing* — epoch 9 has TN=65 vs epoch 3's TN=67. You are **not improving, you are slowly degrading**. This is the classic Stage 2 LLRD death-spiral on a frozen-in-place decision boundary.

The precise cause:

```
LLRD: 23 groups, LR range [9.84e-07, 5.00e-06], 153,882,402 params
```

With `llrd_decay=0.85` and 23 LLRD groups:

\[ LR_{deepest} = 5 \times 10^{-6} \times 0.85^{23} = 5 \times 10^{-6} \times 0.0188 = 9.4 \times 10^{-8} \]

Those deep blocks — which hold DINOv3's roadwork cone/barrier/worker semantic representations — are getting essentially **zero learning rate**. They cannot move. The 2025 discriminative fine-tuning survey on large ViTs confirms: at `decay=0.85` with 20+ LLRD groups, the lowest layers receive updates that are statistically indistinguishable from zero gradient noise . The backbone unfreezes 153M parameters to train them with a learning rate 100× too low. This is the entire problem.

***

## 🔴 Fix 1 — The Three Numbers That Will Break Your Plateau (Do This Now)

**File:** `experiments.py` — `dinov3h_apex` block

```python
# CURRENT (broken)           →  FIXED
lr_partial=2e-5,             # ✅ ALREADY CORRECT in experiments.py
llrd_decay=0.92,             # ✅ ALREADY CORRECT in experiments.py  
unfreeze_last_n=6,           # ✅ ALREADY CORRECT in experiments.py
```

**Wait.** Your `experiments.py` already has the correct values. `lr_partial=2e-5`, `llrd_decay=0.92`, `unfreeze_last_n=6`. But your logs show `LR range [9.84e-07, 5.00e-06]` and 23 groups from **10 unfrozen blocks**. This means **the run that produced those logs was NOT running `dinov3h_apex`** — it was running an older experiment config (probably `dinov3h_final` or similar from a previous session) that still had `lr_partial=5e-6`, `llrd_decay=0.85`, `unfreeze_last_n=10`.

**Verify this right now:**

```bash
cat runs/<your_experiment_name>/resolved_target_modules.json
# Or check W&B for the experiment name that produced those logs
```

If the run was `dinov3h_apex`, something is wrong with how Stage 2 is launched. If it was an old experiment, kill it and run `dinov3h_apex` from scratch. The configs in your repo are correct — the issue is which experiment you actually ran.

***

## 🔴 Bug 1 — `soup.py` Silently Skips `siglip_proj` / `dinov3_proj` in PEFT Soup

Reading `soup.py` line by line :

```python
# uniform_soup_peft() — line ~145
head_weights = {k: v.clone().float() for k, v in head_state["classifier"].items()}
# ← ONLY averages "classifier". Skips siglip_proj and dinov3_proj entirely.
```

And `save_peft_model()` in `adapters.py` correctly saves them :

```python
if hasattr(model, "siglip_proj") and model.siglip_proj is not None:
    state["siglip_proj"] = model.siglip_proj.state_dict()
if hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
    state["dinov3_proj"] = model.dinov3_proj.state_dict()
```

So they are saved in every checkpoint — but `uniform_soup_peft()` and `greedy_soup_peft()` never load or average them. When C-RADIO dual-mode runs its soup, the projection heads stay at whatever the first checkpoint happened to produce. This silently degrades soup quality for every `cradiov4h_apex` run. **The fix:**

```python
# In uniform_soup_peft(), after loading head_weights:
head_state = torch.load(Path(checkpoint_dirs[0]) / "classifier_head.pt", weights_only=True)
head_weights = {k: v.clone().float() for k, v in head_state["classifier"].items()}

# ADD: accumulate siglip_proj and dinov3_proj
extra_heads = {}
for key in ("siglip_proj", "dinov3_proj"):
    if key in head_state:
        extra_heads[key] = {k: v.clone().float() for k, v in head_state[key].items()}

for ckpt_dir in checkpoint_dirs[1:]:
    head_state = torch.load(Path(ckpt_dir) / "classifier_head.pt", weights_only=True)
    for k in head_weights:
        head_weights[k] += head_state["classifier"][k].float()
    for key in extra_heads:
        if key in head_state:
            for k in extra_heads[key]:
                extra_heads[key][k] += head_state[key][k].float()

n = len(checkpoint_dirs)
for k in head_weights: head_weights[k] /= n
for key in extra_heads:
    for k in extra_heads[key]: extra_heads[key][k] /= n
    if hasattr(model, key) and getattr(model, key) is not None:
        getattr(model, key).load_state_dict(extra_heads[key])
```

Apply the same pattern to `greedy_soup_peft()`.

***

## 🔴 Bug 2 — `trainer_factory.py` Stage 1 Optimizer Misses `siglip_proj` / `dinov3_proj`

Reading `trainer_factory.py` lines 222–240 :

```python
elif stage == "peft" and getattr(config, "lr_head_multiplier", 1.0) != 1.0:
    ...
    elif "classifier" in name or "head" in name or "pooler" in name:
        head_params.append(param)
    else:
        other_params.append(param)   # ← siglip_proj and dinov3_proj land here
```

`cradiov4h_apex` has `lr_head_multiplier=3.0`. So `siglip_proj` and `dinov3_proj` get base LR (`8e-5`) instead of `8e-5 × 3.0 = 2.4e-4`. These projection heads are randomly initialized — they need higher LR than the frozen-and-then-adapted backbone. They are the most important new parameters in Stage 1 for C-RADIO dual mode and they are being undertrained.

**Fix in `trainer_factory.py`:**

```python
elif (
    "classifier" in name
    or "head" in name
    or "pooler" in name
    or "siglip_proj" in name     # ADD
    or "dinov3_proj" in name     # ADD
):
    head_params.append(param)
```

***

## 🔴 Bug 3 — `experiments.py` LR Grid: EVA Init in 10-Epoch Speed Runs

Reading `experiments.py` lines 176–192 :

```python
EXPERIMENTS["dinov3h_apex_lr_1e4"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    ...
    init_lora_weights="eva",   # ← 7.5 HOURS on A6000. In a 10-epoch grid run.
    ...
)
EXPERIMENTS["dinov3h_apex_lr_2e4"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    ...
    init_lora_weights="eva",   # ← same problem
    ...
)
```

EVA init performs a full training dataloader forward pass + SVD decomposition across all target modules. On A6000 with DINOv3-H at 518px, this takes ~7.5 hours . These are 10-epoch LR grid runs meant to take ~1 GPU hour each. The intended init is `pissa_niter_16` (~60 seconds, confirmed by the comment in `adapters.py`).

```python
# Fix both:
EXPERIMENTS["dinov3h_apex_lr_1e4"] = replace(..., init_lora_weights="pissa_niter_16", ...)
EXPERIMENTS["dinov3h_apex_lr_2e4"] = replace(..., init_lora_weights="pissa_niter_16", ...)
```

***

## 🔴 Bug 4 — `transforms.py` Uses ImageNet Normalization for C-RADIOv4 (Wrong)

Reading `transforms.py` lines 28–33 :

```python
NORM_PARAMS: dict[str, dict[str, tuple[float, ...]]] = {
    "siglip2": {"mean": (0.5, 0.5, 0.5),   "std": (0.5, 0.5, 0.5)},
    "dinov3":  {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
    "cradiov4": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},  # ← WRONG
}
```

**C-RADIOv4's own `preprocessor_config.json` says `"do_normalize": false`** . RADIO applies its own normalization internally via `InputConditioner`. Your `transforms.py` is applying ImageNet normalization on top of this, which **double-normalizes** every pixel. The model receives inputs that are already normalized by Albumentations, then RADIO normalizes again internally. This means every pixel value sent to the backbone is systematically wrong.

The correct setting for `cradiov4` is:

```python
"cradiov4": {"mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)},  # identity — RADIO handles it
```

This is confirmed by the RADIO GitHub docs and `preprocessor_config.json`: `do_normalize=false`, `image_mean` and `image_std` are irrelevant because the `InputConditioner` handles it . Your C-RADIO experiments are currently training on double-normalized inputs. This alone can explain why C-RADIO convergence is worse than expected — the backbone is receiving input outside its trained distribution on every forward pass.

***

## 🔴 Bug 5 — `datasets.py` Domain×Label Stratification Falls Back Silently

Reading `datasets.py` lines ~140–155 :

```python
unique, counts = np.unique(strat_key, return_counts=True)
min_count = counts.min()
if min_count < 2:
    print(f"  Domain×label strat: ... — falling back to label-only")
    strat_key = labels
```

If any combination of `(domain_type × label)` has only 1 sample, the entire stratification silently falls back to label-only. With your ~400 validation samples and ~5 domain types × 2 labels = 10 combos, the nighttime negative class (`night × label=0`) could have 3–5 examples total. If any split round leaves just 1, the stratification degrades for the entire dataset. The model then sees a validation set with domain distribution that doesn't match train — and your MCC numbers are biased upward for day/urban but downward for night/rural, making the plateau look softer than it is.

**Fix:** Merge rare domains before stratifying:

```python
# After computing strat_key
unique, counts = np.unique(strat_key, return_counts=True)
rare_combos = set(unique[counts < 4])  # threshold: 4, not 2
if rare_combos:
    # Merge rare combos into label-only key
    strat_key = np.array([
        f"rare_{l}" if s in rare_combos else s
        for s, l in zip(strat_key, labels)
    ])
    # Re-check after merge
    unique, counts = np.unique(strat_key, return_counts=True)
    if counts.min() < 2:
        strat_key = labels  # true fallback
```

***

## 🟡 Risk 1 — Focal Alpha=0.25 Is Misaligned With Your Actual Error Pattern

Your confusion matrix: **FN=23, FP=11**. FN rate = 7.1%, FP rate = 14.1%.

With `focal_alpha=0.25`, your loss function penalizes FP mistakes at 3× the weight of FN mistakes (α=0.25 for positive, 1-α=0.75 for negative via RetinaNet convention in `losses.py`). But your actual errors have **twice as many FN as FP**. You are paying 3× the penalty for the error type that happens less. 

The recommendation from 2025 focal loss literature: alpha should approximately reflect the inverse class frequency for balanced error penalization . With 80% positive class, `alpha=0.4–0.5` gives better FN/FP balance. Add this quick ablation:

```python
EXPERIMENTS["dinov3h_apex_alpha04"] = replace(
    EXPERIMENTS["dinov3h_apex"],
    run_name="dinov3h_apex_alpha04",
    focal_alpha=0.40,
    epochs_peft=15, epochs_partial=0,
    save_top_k=2, early_stopping=0,
    soup_strategy="none",
    init_lora_weights="pissa_niter_16",
    mixing_mode="none", use_heavy_aug=False,
)
```

Expected: FN drops by 4–8, TN stays stable. This targets your exact pain point.

***

## 🟡 Risk 2 — CutMix `_MixingEvalGuard` Has a Race Condition With `on_pre_optimizer_step`

Reading `trainer_factory.py` lines ~257–270 :

```python
class _MixingEvalGuard(TrainerCallback):
    def on_evaluate(self, args, state, control, **kwargs):
        collator.training = False
    def on_train_begin(self, args, state, control, **kwargs):
        collator.training = True
    def on_step_begin(self, args, state, control, **kwargs):
        collator.training = True
```

There is no `on_train_begin` call after evaluation completes — only `on_step_begin`. If `on_evaluate` fires and sets `collator.training = False`, then the Trainer calls eval (async thread), then fires `on_step_begin` before the eval collation is finished, `collator.training` flips to `True` mid-batch, and the eval batch gets mixed soft labels instead of hard labels. The `_RoadworkTrainer.prediction_step` catches this with `if labels.ndim == 2: labels = labels.argmax()` but this silently converts soft eval labels to hard ones by argmax — which means if CutMix produces `[0.6, 0.4]` for a genuine borderline case, it becomes label=0 (wrong) and pollutes your MCC calculation.

**Fix:** add explicit `on_prediction_step_begin`:

```python
class _MixingEvalGuard(TrainerCallback):
    def on_evaluate(self, args, state, control, **kwargs):
        collator.training = False
    def on_predict(self, args, state, control, **kwargs):
        collator.training = False
    def on_prediction_step_begin(self, args, state, control, **kwargs):
        collator.training = False   # ADD: guard during each eval step
    def on_step_begin(self, args, state, control, **kwargs):
        collator.training = True
```

***

## 🟡 Risk 3 — `VerticalFlip` in Transforms Is Applied to C-RADIO (Should Be DINOv3-Only)

Reading `transforms.py` lines ~95–100 :

```python
is_siglip2 = getattr(config, "backbone_type", "dinov3") == "siglip2"
if not is_siglip2:
    transforms.append(A.VerticalFlip(p=0.3))  # validator: RandomVerticalFlip
```

This guard skips VerticalFlip only for SigLIP2. **C-RADIOv4 also has a spatial-sensitive component** (SigLIP2 summary features + SAM3 segmentation features). The comment says "NATIX validator applies RandomVerticalFlip" — but C-RADIO's dual summary extracts SigLIP2 features that encode semantic scene orientation. Vertical flipping of a dashcam image produces a physically impossible scene (sky at bottom) which does not appear in RADIO's pretraining distribution . This may be contributing to C-RADIO training instability.

**Fix:**

```python
is_spatial_sensitive = getattr(config, "backbone_type", "dinov3") in ("siglip2", "cradiov4")
if not is_spatial_sensitive:
    transforms.append(A.VerticalFlip(p=0.3))
```

***

## 🟢 Improvement 1 — Add Learnable Branch Gate to C-RADIO Dual Mode

Your `cradiov4.py` fuses dual branches with equal hard concat :

```python
pooled = torch.cat([siglip_feat, dinov3_feat], dim=-1)  # rigid 50/50
```

The 2026 C-RADIO paper itself notes: "To ensure a balanced contribution between SigLIP2 and DINOv3, an angular dispersion-aware summary loss is implemented" — meaning even NVIDIA found the contributions are not naturally equal . For your task (dashcam roadwork), SigLIP2 features (semantic: "are there cones? orange?") and DINOv3 features (structural: "is this a work zone layout?") will have different discriminative power. A learned gate costs 1 scalar parameter and enables the model to reweight them.

```python
# In CRADIOv4Classifier.__init__, after siglip_proj/dinov3_proj init:
self.branch_gate = nn.Parameter(torch.zeros(1))  # sigmoid(0)=0.5 at start

# In forward():
g = torch.sigmoid(self.branch_gate)
pooled = torch.cat([g * siglip_feat, (1.0 - g) * dinov3_feat], dim=-1)
```

Then add `branch_gate` to the head LR group in `_build_llrd_param_groups` with `weight_decay=0.0`. Also add save/load in `save_peft_model()` / `load_peft_model()`. Expected gain: **+1–2% MCC** on final C-RADIO runs.

***

## 🟢 Improvement 2 — Replace `all-MiniLM-L6-v2` With a Road-Domain Sentence Encoder for Text Confidence

From the previous session's metadata fusion plan: `all-MiniLM-L6-v2` (22M params) was proposed for computing text confidence from the `description` field. However, in April 2026, there are two better options for road-scene text:

- **`BAAI/bge-small-en-v1.5`** (33M, MTEB rank better, 512 context) — better semantic discrimination for domain-specific short descriptions
- **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** — if your dataset has non-English descriptions (Natix is global)

More importantly: your `datasets.py` already has `description` as a metadata field via `tag_domain()` from `metadata.py`. The text confidence computation from the previous session can be wired directly into `create_stratified_splits()` to auto-re-label the borderline cases **before** any training starts, costing zero GPU time.

***

## 🟢 Improvement 3 — 2026 Best Practice: `crop_scale_min=0.72` Is Too Aggressive for 518px

Reading `experiments.py` `dinov3h_apex`: `crop_scale_min=0.72` . The comment says "was 0.60 — dashcam cones/barriers are small, 40% crop loses them." At 518px, a `scale=0.72` crop means the minimum crop is `518 × sqrt(0.72) = 439px`. A traffic cone in a dashcam image is typically 40–80px wide in the original frame. At 439px crop, that cone is `40 × (518/439) = 47px` — still visible. But the ViT-5 paper (Feb 2026)  uses `cutmix alpha=1.0` + `crop_scale=(0.08, 1.0)` for ViT training — much more aggressive. The difference: ViT-5 trains on ImageNet at full resolution. You have dashcam images where the entire lower third is often road with no roadwork cues — only the top 30–40% of the image contains the actual work zone. A `scale=0.72` crop can easily land entirely on the road surface and miss the work zone.

**Better: use `crop_scale_min=0.5` with a `safe_crop` guard** that ensures the crop has label-preserving content:

```python
# This is a DataAugmentation strategy, not a simple param change.
# The simpler fix: increase crop scale min for DINOv3 at 518px
crop_scale_min=0.65,  # was 0.72 — allows more context capture at 518px
# DINOv3 at 518px has plenty of resolution budget for a 65% crop
```

***

## Execution Priority Table

| Priority | Severity | File | Change | Impact |
|---|---|---|---|---|
| 1 | 🔴 NOW | Shell | Verify which experiment your plateau logs came from | Confirms if you ran wrong config |
| 2 | 🔴 NOW | `transforms.py` | Fix C-RADIO double-normalization (`mean=0`, `std=1`) | C-RADIO receives correct inputs |
| 3 | 🔴 NOW | `experiments.py` | Fix `lr_1e4`/`lr_2e4` grid: `pissa_niter_16` not `eva` | Saves ~15 GPU hours on grid runs |
| 4 | 🔴 NOW | `trainer_factory.py` | Add `siglip_proj`/`dinov3_proj` to head LR group | Correct Stage 1 LR for C-RADIO |
| 5 | 🔴 NOW | `soup.py` | Average `siglip_proj`/`dinov3_proj` in PEFT soup | Silent correctness bug |
| 6 | 🟡 NEXT | `datasets.py` | Raise stratification min count to 4 | More reliable eval MCC |
| 7 | 🟡 NEXT | `transforms.py` | Skip VerticalFlip for `cradiov4` | RADIO orientation-safe training |
| 8 | 🟡 NEXT | `trainer_factory.py` | Add `on_prediction_step_begin` to mixing guard | Prevent CutMix eval label pollution |
| 9 | 🟢 POST-RUN | `cradiov4.py` | Add learnable `branch_gate` scalar | +1–2% MCC on C-RADIO |
| 10 | 🟢 POST-RUN | `experiments.py` | Add `alpha=0.40` focal ablation | Target your FN>FP imbalance |

***

## Expected Trajectory After Fixes

| Stage | Run | Expected MCC | Expected Accuracy |
|---|---|---|---|
| Stage 1 (current, correct config) | `dinov3h_apex` | 0.76–0.80 | 93–95% |
| Stage 2 (correct LLRD, `unfreeze_last_n=6`) | `dinov3h_apex` | 0.87–0.91 | 96–97% |
| Uniform soup (8 checkpoints) | `dinov3h_apex` | 0.90–0.93 | 97–98% |
| C-RADIO (double-norm fixed, gate added) | `cradiov4h_apex` | 0.88–0.91 | 96–97% |
| Ensemble DINOv3 + C-RADIO | Combined | **0.93–0.96** | **98–99%** |

The double-normalization bug on C-RADIO (Bug 4) is the most impactful single fix in this entire list — it affects every forward pass in every C-RADIO experiment you have ever run. Fix it first.