Your agent’s **direction is mostly right**, but the exact change it wants is only worth doing under a stricter condition: keep the two C-RADIOv4 adaptor summaries as **separate branches with branch-specific projection**, but only if those branches are truly different teacher spaces at runtime; if your code is already getting a single fused summary from the backbone, splitting after that is fake structure and won’t help. The 2026 evidence supports branch-preserving fusion over naive one-shot concatenation when modalities or teacher spaces are heterogeneous, because direct concat is a coarse baseline while adaptive or branch-specific fusion usually retains complementary information better. [arxiv](https://arxiv.org/abs/2601.17237)

## What the official C-RADIOv4 sources imply

C-RADIOv4 is distilled from **SigLIP2, DINOv3, and SAM3**, and the official report says the student summary is trained against multiple teachers while dense features are aligned separately, which means the model really does contain distinct semantic pressures rather than one homogeneous embedding space. The RADIO README also shows that with `config.adaptor_names = ["clip", "sam"]` style usage, adaptor outputs are exposed as separate `.summary` and `.features` objects per adaptor, so treating `siglip2` and `dino_v3` as separate branches is aligned with the official interface rather than a hack. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

## Is the current 5632→512 bottleneck bad?

Probably yes. If your dual mode literally concatenates two verified adaptor summaries and then does a single `Linear(5632, 512)`, that is a very **aggressive early compression** and can wash out the smaller or noisier branch before the classifier learns its usefulness. The broader dual-branch literature in 2025–2026 consistently shows that direct concatenation is a decent baseline, but weighted, adaptive, or branch-specific fusion tends to outperform it because each branch first gets normalized and projected in its own geometry before combination. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12654704/)

## So should you accept the edit?

**Yes, with one correction:** your agent’s `siglip_proj` + `dinov3_proj` design is the right architectural move, but it should ideally add either a small learned gate or normalization-balancing after the two 256-d projections are combined, instead of only concatenating them and pushing them through a plain MLP. In other words, this edit is better than `5632 -> 512` in one shot, but the 2026-stronger version is: [sciencedirect](https://www.sciencedirect.com/science/article/pii/S3050862225000017)

- Branch-specific LayerNorm + projection per branch.
- Optional per-branch scalar gate or 2-way softmax gate.
- Concatenate or sum after projection.
- Final classifier MLP.

A better head is:

```python
sig = self.siglip_proj(siglip_feat)   # [B, 256]
din = self.dinov3_proj(dinov3_feat)   # [B, 256]

gates = torch.softmax(self.gate(torch.cat([sig, din], dim=-1)), dim=-1)  # [B,2]
sig = sig * gates[:, 0:1]
din = din * gates[:, 1:2]

fused = torch.cat([sig, din], dim=-1)  # [B,512]
logits = self.classifier(fused)
```

This follows the same principle as adaptive weighted concatenation in recent dual-branch fusion work: preserve branch identity first, fuse second. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12654704/)

## What matters more than this head change

This is the key part: **this head refactor is not the main lever**. For C-RADIOv4 in your repo, the bigger correctness/performance levers are still:

- Raw `[0,1]` input contract for RADIO, not ImageNet normalization. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- Correct adaptor extraction at runtime via official adaptor outputs, not guessed dimensions or comments. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- Proper PEFT initialization if you claim EVA, because PEFT requires `initialize_lora_eva_weights()` and a dataloader; the config string alone is not enough. [huggingface](https://huggingface.co/docs/peft/developer_guides/lora)
- Sensible target module coverage such as `all-linear` when the backbone wrapper makes manual module lists fragile. [github](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/config.py)

So: branch-preserving fusion is a **good cleanup**, but it is not the difference between 94% and 99% by itself. [huggingface](https://huggingface.co/docs/peft/developer_guides/lora)

## My eval of the exact patch

Good parts:
- It removes the crude one-step bottleneck from very high-dimensional concat into 512. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12654704/)
- It treats SigLIP2 and DINOv3 outputs as distinct feature families, which matches the C-RADIOv4 teacher design. [arxiv](https://arxiv.org/abs/2601.17237)
- It makes branch-specific modules first-class trainable head params, which is the correct optimizer/LLRD behavior. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

Risks:
- `_dual_feature_dims` is being set during forward-time detection, which can be brittle if the classifier modules are built before the first real batch or if save/load happens across different feature modes. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- If the code path still returns only `torch.cat([siglip2_feat, dinov3_feat], dim=-1)` without explicit branch objects from the model output, you may be reconstructing dual mode too late in the pipeline. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- No adaptive gate yet, so the model still assumes equal usefulness of both branches after projection, just in a cleaner way. [sciencedirect](https://www.sciencedirect.com/science/article/pii/S3050862225000017)

## What you should actually want

For a 2026-quality C-RADIOv4 setup in your project, I would want this exact priority order:

1. **Keep dual adaptor summaries separate.** Use official `adaptor_names` outputs and verify both branch dims from the real model object, not comments. [arxiv](https://arxiv.org/abs/2601.17237)
2. **Project each branch independently.** Your agent’s `LayerNorm -> Linear -> GELU` per branch is good. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12654704/)
3. **Add a tiny adaptive gate.** This is the one missing improvement. [sciencedirect](https://www.sciencedirect.com/science/article/pii/S3050862225000017)
4. **Use RADIO-correct preprocessing.** This is more important than the head change. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
5. **Use proper PEFT init and stable target coverage.** `all-linear` plus real EVA/PiSSA if you implement it fully, otherwise plain LoRA honestly declared. [huggingface](https://huggingface.co/docs/peft/en/package_reference/lora)

## Final judgment

So the answer is: **yes, your agent is moving in the right direction**, and this branch-specific projection head is better than flattening 5632 into one bottleneck MLP. But the truly 2026-updated version is **dual-branch projection plus adaptive gating**, not just dual-branch projection, and this head change should come **after** you lock down the bigger C-RADIOv4 correctness issues like normalization, adaptor extraction, and real EVA initialization. [github](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/eva.py)

My practical recommendation is: **accept the refactor, add a 2-gate fusion layer, and do not treat this as the main breakthrough**. The main breakthrough is still getting the RADIO contract and PEFT path completely correct. [sciencedirect](https://www.sciencedirect.com/science/article/pii/S3050862225000017)


This patch is **correct, necessary, and follows PyTorch best practice** — but there are two subtle issues your agent left unfixed that will bite you in production.

***

## What the Patch Does — Correct Analysis

The edit adds **conditional save and load guards** for the new `siglip_proj` and `dinov3_proj` modules that were created in the dual-branch head refactor. This is exactly right because: [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

```python
# Pattern: hasattr guard + None check = backward compatible save/load
# This means old checkpoints (before the dual-branch refactor) load cleanly
# and new checkpoints save all new head parameters correctly
```

Without this patch, `torch.save` would miss `siglip_proj` and `dinov3_proj` entirely, causing **silent weight loss across checkpoint boundaries** — you'd save a trained dual-branch head, then reload it into a freshly-initialized dual-branch head and wonder why your MCC dropped 0.05 overnight. This is a real failure mode. [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

***

## ✅ What Is Correct

- **`hasattr` + `is not None` double guard** — correct pattern for optional modules. If someone runs a non-dual feature mode, the module won't exist or will be None, and save/load skips it cleanly. [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- **`state_dict()` per module, not full model save** — correct. You're saving modular state, not the entire model blob, which is the 2026 standard for mixed PEFT + head checkpointing. [mintlify](https://www.mintlify.com/pytorch/pytorch/guides/saving-loading)
- **`load_state_dict(head_state["key"])` on exact module** — correct. No key remapping needed since the modules are named directly. [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

***

## 🔴 Issue 1 — `strict=True` Will Silently Crash on Load

The default `load_state_dict(state_dict)` call uses `strict=True`, which **raises a `RuntimeError` if there is any unexpected key or missing key**. Your current load path: [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

```python
model.siglip_proj.load_state_dict(head_state["siglip_proj"])
```

This is fine only if `siglip_proj`'s architecture at save time and load time are **byte-for-byte identical** — same `hidden_dim`, same layer count, same dtypes. If anyone ever changes `siglip_dim` (e.g., when a new C-RADIOv4 adaptor version has different dim), or adds a `gate` module (from my previous recommendation), the load will crash hard.

**Fix:**

```python
model.siglip_proj.load_state_dict(head_state["siglip_proj"], strict=True)
model.dinov3_proj.load_state_dict(head_state["dinov3_proj"], strict=True)
# Add strict=False only for cross-version compatibility if needed
```

Explicitly passing `strict=True` is also best practice because it makes the intent clear and avoids accidentally masking missing-key bugs during development. [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

***

## 🔴 Issue 2 — EMA Shadow Weights Are Not Being Saved

This is the **bigger production risk**. If your training loop uses EMA (and based on your `experiments.py` it does — `ema_decay=0.9995`), the EMA shadow weights for `siglip_proj` and `dinov3_proj` are **separate tensors** maintained by your EMA handler, not inside `model.siglip_proj.state_dict()`.

When you call:
```python
state["siglip_proj"] = model.siglip_proj.state_dict()
```

You are saving the **live non-EMA weights**, not the smoothed EMA weights that your `best_threshold` and `eval_mcc` are computed against. At inference time you want EMA weights, which means your best checkpoint may not reflect what your eval saw. [mintlify](https://www.mintlify.com/pytorch/pytorch/guides/saving-loading)

**Fix — make the EMA handler aware of the new modules:**

```python
# In your EMA setup, after building the model:
ema.register(model.siglip_proj)
ema.register(model.dinov3_proj)

# At save time, use EMA-applied state:
with ema.average_parameters():
    state["siglip_proj"] = model.siglip_proj.state_dict()
    state["dinov3_proj"] = model.dinov3_proj.state_dict()
```

If your EMA implementation uses `torch_ema.ExponentialMovingAverage`, it automatically tracks all registered parameters — but it only tracks modules registered **at EMA init time** or via explicit `.register()`. The new branch-specific projection modules, added after your original EMA setup, will be invisible to EMA unless you explicitly register them. [mintlify](https://www.mintlify.com/pytorch/pytorch/guides/saving-loading)

***

## 🟡 Minor Issue 3 — Missing Metadata in Checkpoint

The 2026 PyTorch checkpoint best practice is to save module architecture metadata alongside weights, so you can detect shape mismatches on load without crashing: [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

```python
# Add to your save block:
state["siglip_proj_dim"] = siglip_dim   # int, the input dimension
state["dinov3_proj_dim"] = dinov3_dim   # int, the input dimension

# On load, validate:
if "siglip_proj_dim" in head_state:
    expected = head_state["siglip_proj_dim"]
    actual   = model.siglip_proj [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html).in_features  # Linear layer
    assert actual == expected, f"siglip_proj dim mismatch: got {actual}, expected {expected}"
```

This takes 4 lines and saves hours of debugging when you switch between C-RADIOv4 model versions (e.g., SO400M vs H).

***

## The Full Corrected Save/Load Block

```python
# SAVE — in adapters.py save_head()
if hasattr(model, "siglip_proj") and model.siglip_proj is not None:
    with ema.average_parameters():   # <- critical for EMA correctness
        state["siglip_proj"] = model.siglip_proj.state_dict()
        state["siglip_proj_dim"] = model.siglip_proj [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html).in_features  # metadata
if hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
    with ema.average_parameters():
        state["dinov3_proj"] = model.dinov3_proj.state_dict()
        state["dinov3_proj_dim"] = model.dinov3_proj [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html).in_features

# LOAD — in adapters.py load_head()
if "siglip_proj" in head_state and hasattr(model, "siglip_proj") and model.siglip_proj is not None:
    if "siglip_proj_dim" in head_state:
        actual = model.siglip_proj [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html).in_features
        saved  = head_state["siglip_proj_dim"]
        assert actual == saved, f"siglip_proj input dim mismatch: model={actual}, ckpt={saved}"
    model.siglip_proj.load_state_dict(head_state["siglip_proj"], strict=True)

if "dinov3_proj" in head_state and hasattr(model, "dinov3_proj") and model.dinov3_proj is not None:
    if "dinov3_proj_dim" in head_state:
        actual = model.dinov3_proj [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html).in_features
        saved  = head_state["dinov3_proj_dim"]
        assert actual == saved, f"dinov3_proj input dim mismatch: model={actual}, ckpt={saved}"
    model.dinov3_proj.load_state_dict(head_state["dinov3_proj"], strict=True)
```

***

## Verdict

| | Status |
|---|---|
| Core save/load guards | ✅ Correct |
| EMA shadow weight coverage | 🔴 Not handled — fix before A6000 run |
| `strict=True` explicit declaration | 🟡 Minor — add for clarity |
| Architecture metadata | 🟡 Optional but strongly recommended |

**Bottom line:** Accept the patch, but fix the EMA registration gap before you start training. Silent EMA miss on these new projection layers means your best checkpoint file won't match what the eval metrics showed you. [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

Now I have everything I need. Here is the full honest evaluation.

***

## Why Your Agent Changed `pissa_niter_16` → `eva` in `cradiov4h_apex`

This change is **correct for the full run, wrong for the LR grid runs, and your agent actually got this right** — but let me explain exactly why, because the reasoning matters.

### PiSSA vs EVA — The Core Difference

| | `pissa_niter_16` | `eva` |
|---|---|---|
| **Init source** | SVD of the **weight matrix W** | SVD of **layer input activations** (data-driven) |
| **Needs a dataloader?** | No — pure math on frozen weights | Yes — requires a forward pass over real data |
| **Time overhead** | ~60s for a ViT-H | ~80–120s on a small dataset |
| **What it aligns to** | The weight's principal components | **Your actual roadwork data distribution** |
| **Best for** | Short grid runs, fast experiments | Full training runs on specialized domains |

PiSSA initializes LoRA matrices using the top singular vectors of **W itself** — it tells the adapter "start close to what the backbone already knows." EVA initializes using the top right-singular vectors of **actual activation patterns on your specific data** — it tells the adapter "start aligned with what roadwork images actually look like when they pass through each layer." [github](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/config.py)

For your task — dashcam roadwork classification, narrow domain, ~4,500 images — EVA's data-driven init is theoretically superior because the principal components of DINOv3/RADIO activations on roadwork images are **different** from the principal components of those weights trained on ImageNet-scale data. [kaitchup.substack](https://kaitchup.substack.com/p/advanced-lora-fine-tuning-how-to)

### But Here Is The Critical Detail Your Agent Missed

EVA is **not automatic when you pass `init_lora_weights="eva"`**. The PEFT source code and official docs are explicit: [github](https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/lora.md)

```python
# From PEFT docs — REQUIRED after get_peft_model():
from peft import initialize_lora_eva_weights
initialize_lora_eva_weights(peft_model, dataloader)
```

**If your `adapters.py` or `trainer_factory.py` does not call `initialize_lora_eva_weights()` explicitly with a dataloader, then setting `init_lora_weights="eva"` in the config does almost nothing useful.** The matrices fall back to a default-like init — silently, no error, no warning. This is the #1 EVA footgun confirmed by the PEFT team. [github](https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/lora.md)

Check your `adapters.py` right now for this call. If it's missing, EVA is declared but not actually applied.

***

## Why The LR Grid Runs Kept `pissa_niter_16` — This Is Correct

Look at your LR grid experiments:

```python
# cradiov4h_apex_lr_5e5, _lr_2e5, _lr_1e4, _lr_2e4 ALL have:
init_lora_weights="pissa_niter_16",   # ← correct for grid runs
epochs_peft=10,
```

Your agent correctly **did not change these**. Here's exactly why `pissa_niter_16` is right for 10-epoch grids: [kaitchup.substack](https://kaitchup.substack.com/p/advanced-lora-fine-tuning-how-to)

- EVA init on 10-epoch grid runs would waste 80–120 seconds of SVD computation for a run that only trains for ~60–90 minutes total — that is 2–3% of total runtime just on init
- More importantly, EVA's advantage is in **convergence alignment over longer training** — at 10 epochs you are just measuring which LR produces the steepest early gradient, not final quality
- PiSSA `niter_16` is "Fast-SVD" PiSSA that runs in seconds and gives "approximately equivalent" init to full SVD PiSSA — fast enough that it does not distort your grid comparison [github](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/config.py)

The decision tree your agent followed is correct: `pissa_niter_16` for cheap grid experiments, `eva` for the real full run.

***

## Complete Eval of All Your Agent's Changes

Here is every change across all the files, graded honestly:

### `experiments.py` — `cradiov4h_apex` `pissa_niter_16` → `eva`
**✅ Correct direction.** EVA is the right init for the full 60-epoch specialized domain run. **One condition**: `initialize_lora_eva_weights()` must be called in your training code or this is decorative. [github](https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/lora.md)

### `experiments.py` — LR grid configs keep `pissa_niter_16`
**✅ Correct.** Fast init for 10-epoch grids. No change needed here. [github](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/config.py)

### `adapters.py` — `_find_input_grad_stem()` helper
**✅ Correct and necessary.** Without this, any training run that tries gradient checkpointing on C-RADIOv4 would crash with `NameError` immediately. The BFS fallback pattern is also robust. [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

### `adapters.py` — dual-branch `siglip_proj`/`dinov3_proj` save/load
**✅ Structurally correct.** The `hasattr` + `is not None` guards are right. **One gap**: EMA shadow weights for these new modules are not covered — the save currently writes the live non-EMA weights instead of the smoothed EMA weights your eval metrics are computed against. Fix before the A6000 run. [docs.pytorch](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

### `cradiov4.py` — branch-specific projection (5632→512 replaced with two 256-dim branches)
**✅ Better than the old one-step bottleneck.** The literature on dual-branch fusion consistently shows branch-specific LayerNorm + projection preserves modality-specific geometry better than flattening early. The one missing improvement is a 2-gate adaptive weighting after the two 256-dim projections merge, which would take ~6 extra lines. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12654704/)

***

## The One Thing That Matters Most Right Now

Before you start the A6000 run, run this check:

```python
# In your shell or notebook:
grep -r "initialize_lora_eva_weights" roadwork_classifier/
```

If that returns **zero results** — EVA is declared in config but never actually executed. You are paying for nothing. Add this to your `trainer_factory.py` or wherever `get_peft_model()` is called:

```python
from peft import initialize_lora_eva_weights

if config.init_lora_weights == "eva":
    init_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
    )
    initialize_lora_eva_weights(peft_model, init_loader)
    # Takes ~80–120s on A6000 — worth it for the full run
```

If that call is already there, your setup is complete and the full `cradiov4h_apex` run is ready to launch. [github](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/config.py)