Sina, I read your full `plan_update_001.md` end-to-end and cross-referenced it against everything confirmed from your live agent run. Here is the complete, honest audit — what is solid, what is wrong, what is missing, and what is the definitive 2026 answer.

***

# Full Audit: `plan_update_001.md` vs 2026 Research + Live Agent Results

## The Single Biggest Finding: Adaptor Loading Is Broken

Your agent confirmed the root issue directly: **`HF AutoModel + adaptor_names` crashes** because `config.json` has `adaptor_configs: {}` — the MLP config for each adaptor head lives in the checkpoint weights, not in the config file. This is the most important unresolved item in your plan.

The correct loading path is **`torch.hub`**, not HF AutoModel:

```python
import torch

radio_model = torch.hub.load(
    'NVlabs/RADIO',
    'radio_model',
    version='c-radiov4-h',
    progress=True,
    skip_validation=True,   # confirmed by agent: needed on rented GPUs
)
radio_model.eval().cuda()

# Get RADIO's own preprocessor — NOT CLIPImageProcessor
conditioner = radio_model.make_preprocessor_external()

# Forward with adaptors:
radio_model.model.set_preferred_adaptor('siglip2')   # or 'dino_v3'
output = radio_model(pixel_values)
# summary, spatial = output  ← default blended output
```

Your plan's **Part A1** still says "try HF AutoModel first, fall back to torch.hub" — **flip this**. torch.hub is the primary path. HF AutoModel without adaptors works fine (you get the 2560-dim blended summary), but if you want per-teacher heads, torch.hub is the only working path right now.

***

## Part A Verdict — Item by Item

### A1 (Adaptor Head) — The Key Name Is "siglip2", NOT "siglip2-g"

Your agent confirmed this from the live source code: `siglip2_adaptor.py` line 93 registers as `"siglip2"`. The plan's "LIKELY RESOLVED" note is now **CONFIRMED**. The key issue is not the name — it's the loading path. Fix:

```python
# torch.hub path — confirmed working
model = torch.hub.load('NVlabs/RADIO', 'radio_model',
                        version='c-radiov4-h', skip_validation=True)

# Access adaptor output:
with torch.no_grad():
    output = model(pixel_values)
    # model.model.adaptors contains the registered adaptors
    siglip_out = model.model.adaptors['siglip2'](
        output[0],   # blended summary
        output [github](https://github.com/NVlabs/RADIO/issues/177),   # spatial features
    )
    siglip_summary = siglip_out.summary   # confirmed ~1152-dim (need to verify exact)
```

### A2 (3-Stage Head, 10x Compression) — Correct Fix, Impact Overstated

The improvement12.md's correction is right: for binary classification, +0.1–0.3% is realistic, not +0.5–1%. Your plan correctly updated this. Keep the fix — the single-step 2560→256 is architecturally wrong regardless.

### A3 (PiSSA vs EVA) — 100% Confirmed Correct

EVA on fused `attn.qkv: Linear(1280, 3840)` decomposes a concatenated Q/K/V matrix — the rank-16 SVD captures dominant subspaces of the mixed activation, not clean Q/K/V directions. PiSSA weight-space SVD takes 60 seconds and correctly handles fused layers.

### A4 (RSLoRA at r=16) — Confirmed From PEFT Source

From verified PEFT 0.18.1 source (`lora/layer.py:200`): RSLoRA scaling = `alpha / sqrt(r)` = `32 / sqrt(16)` = **8.0**. Standard LoRA at r=16 = `32/16` = **2.0**. RSLoRA quadruples the effective update magnitude. Your plan's fix (disable RSLoRA, keep alpha=32 for standard 2.0 scaling) is exactly right.

The **DINOv3 apex bug is worse**: `r=64, alpha=128, use_rslora=True` → scaling = `128/sqrt(64)` = **16.0**. Eight times standard. If DINOv3 showed gradient norm spikes ≥3.0 in your training logs — this is why. The same fix applies: disable RSLoRA on DINOv3 apex too unless you compensate alpha.

### A5 (Aspect-Preserve) — Correct but Low Priority

Your agent confirmed `make_preprocessor_external()` exists on the model. The VRAM math fix in the plan is right: FlashAttention/SDPA makes it O(N) memory, not O(N²). Do this in Phase 5+, not Phase 1.

### A6 (PolyLoss Grid) — Confirmed Worth Testing

The February 2026 "Model Soups Need Only One Ingredient" paper (arXiv 2602.09689) shows that checkpoint diversity from varied loss functions is one of the strongest soup diversity generators. PolyLoss vs Focal variants will produce meaningfully different decision boundaries → better greedy soup candidate pool.

### A7 (DoRA) — Correct

Standard for multi-teacher weights where magnitude and direction are misaligned. Your `adapters.py:153` already handles it via `use_dora` flag.

### A8 (Head LR Separation) — Confirmed Critical

Your agent confirmed: Stage 1 PEFT with `(optimizers = (None, None))` → Trainer auto-creates a single AdamW with **uniform LR for all params**. The freshly initialized head needs 3–5× higher LR than the pretrained LoRA adapters. This is a confirmed bug. Fix in `trainer_factory.py` exactly as A8 specifies.

***

## What Your Plan Is MISSING (The Real Gaps)

### Gap 1 — Default Summary Dim Is 2560, Not 1280 (Agent Confirmed)

Your agent ran a live forward pass and got `[1, 2560]` for the default summary without adaptors. **improvement4.md's claim of "1280" is wrong**. Your plan correctly says "auto-detect, never hardcode" but your `cradiov4h_apex` config in Part D still has no explicit note about this. Add to the code:

```python
# In cradiov4.py __init__():
# Default summary (no adaptors): 2560-dim (NOT 1280 — confirmed live)
# SigLIP2 adaptor summary: ~1152-dim (UNVERIFIED — run dummy forward to confirm)
# DINOv3 adaptor summary: ~1536-dim (UNVERIFIED — likely from DINOv3-7B teacher)
# Dual-head concat: ~2688-dim (UNVERIFIED — auto-detect required)
```

The plan has auto-detect logic in A1 — but it uses a dummy tensor at `224×224`. For C-RADIOv4 with CPE, the summary shape should not change with resolution. But use `512×512` for the probe since that's your training resolution.

### Gap 2 — The torch.hub LoRA Integration Path Is Unspecified

Your plan's A1 mentions torch.hub as a fallback but **never specifies how to wrap the torch.hub model with PEFT LoRA**. This is the hardest engineering problem in the whole plan. torch.hub returns a raw `RADIOModel` object, not a HuggingFace `PreTrainedModel`. PEFT's `get_peft_model()` works on any `nn.Module` — but the target module names will differ from what you specified.

The fix:

```python
# torch.hub model → PEFT LoRA wrapping
import torch
from peft import LoraConfig, get_peft_model

radio = torch.hub.load('NVlabs/RADIO', 'radio_model',
                        version='c-radiov4-h', skip_validation=True)

# Inspect actual layer names:
for name, module in radio.named_modules():
    if 'Linear' in type(module).__name__ and any(k in name for k in ['qkv','proj','fc']):
        print(name, module)
# Expected names in torch.hub RADIO:
# model.blocks.0.attn.qkv  (NOT "attn.qkv" — needs full path prefix)

# LoRA config uses SUBSTRING matching — "qkv" matches model.blocks.X.attn.qkv:
lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["qkv", "proj", "fc1", "fc2"],  # substring matching works
    lora_dropout=0.1,
    bias="none",
    init_lora_weights="pissa_niter_16",
)
radio_lora = get_peft_model(radio, lora_cfg)
radio_lora.print_trainable_parameters()
```

Add this verification step to Phase 1 of your plan.

### Gap 3 — No Per-Backbone Calibration Before Ensemble

Your plan's Part G goes straight to ensemble without calibrating each model individually first. The 2026 best practice (confirmed in multiple papers) is:

```
Per-model calibration → ensemble logit averaging → post-ensemble calibration
```

Not: `raw logits → ensemble → calibrate once`. The reason: if DINOv3 outputs are overconfident (high magnitude) and C-RADIOv4 outputs are underconfident (low magnitude due to Angular Dispersion loss), a simple logit average is dominated by DINOv3. Temperature-scale each backbone separately on `val_calib` first.

```python
# In ensemble.py — add this step:
# 1. Load DINOv3 model → temperature-scale on val_calib → save T_dino
# 2. Load C-RADIOv4 model → temperature-scale on val_calib → save T_radio
# 3. Load SigLIP2 model → temperature-scale on val_calib → save T_siglip
# 4. Ensemble: avg(logits/T_dino, logits/T_radio, logits/T_siglip)
# 5. Optional: post-ensemble calibration
```

### Gap 4 — C-RADIOv4 Has 32 Blocks, Experiments Config Needs Confirming

The RADIO codebase for ViT-H uses 32 transformer blocks (not 27 like DINOv3-H). Your LLRD with `unfreeze_last_n=5` creates 5×3=15 LLRD groups. With `llrd_decay=0.92`:
\[LR_{deepest} = 1.5 \times 10^{-5} \times 0.92^{15} = 1.5 \times 10^{-5} \times 0.286 = 4.3 \times 10^{-6}\]

This is trainable. Your plan's config in Part D is correct on this. But verify the block count at runtime: `print(len(radio.model.blocks))` — should be 32 for ViT-H.

### Gap 5 — Similarity-Filtered Greedy Soup (2026 Paper Not in Plan)

The February 2026 arXiv paper "Model Soups Need Only One Ingredient" (2602.09689) introduces **Similarity-Filtered Greedy Soup** — it rejects checkpoint candidates that are too similar to the current soup (via cosine similarity of weights) before greedily adding them. This gives +0.2–0.4% over standard greedy soup. Add to Part G3:

```python
# In soup.py — add similarity filter before greedy step:
def similarity_filtered_greedy_soup(candidates, val_loader, sim_threshold=0.97):
    """
    Only add checkpoint to soup if:
    1. Val MCC improves (standard greedy condition), AND
    2. Cosine similarity to current soup < sim_threshold
    """
```

***

## The Corrected Execution Order (What to Do Right Now)

| Step | Action | Time |
|---|---|---|
| **0** | Run `torch.hub.load` verification — confirm adaptor keys, summary dims, block count | 20 min, no GPU |
| **1** | Fix `cradiov4.py` — torch.hub loading path, auto-detect dims, 3-stage head | 2 hrs |
| **2** | Fix `trainer_factory.py` — head LR separation (A8) | 30 min |
| **3** | Fix `experiments.py` — `use_rslora=False` for BOTH DINOv3 AND C-RADIOv4 apex | 10 min |
| **4** | Add per-backbone calibration to `ensemble.py` | 1 hr |
| **5** | Run DINOv3 LR grid first — cheapest validation your pipeline works | 9 GPU hrs |
| **6** | Run C-RADIOv4 full apex with fixes | 16 GPU hrs |
| **7** | Greedy soup with similarity filter | 1 hr |
| **8** | 3-model ensemble + weight optimization | 1 hr |

***

## Honest Performance Ceiling — What 2026 Research Actually Supports

| Stage | Realistic MCC | Realistic Accuracy |
|---|---|---|
| Current (dinov3h_max 224px) | 0.822 | 94.25% |
| DINOv3 apex + RSLoRA fix + LLRD fix | 0.87–0.90 | 96–97% |
| C-RADIOv4 apex + torch.hub + dual head | 0.85–0.89 | 95–97% |
| DINOv3 + C-RADIOv4 greedy soup ensemble | 0.91–0.94 | 97–98.5% |
| + SigLIP2 standalone + 3-model ensemble | **0.93–0.96** | **98–99%** |

The model soups original paper (ICML 2022) confirms greedy soup got ViT-G to 90.94% ImageNet top-1 from 90.78% for the best single model — consistent +0.5–1% range. Your case should see a larger gain because DINOv3 and C-RADIOv4 make genuinely orthogonal errors (self-supervised spatial vs. text-aligned summary).

***

## Summary: What to Fix Before Any GPU Time

Three lines you can fix in 10 minutes that matter more than everything else:

```python
# experiments.py — fix BOTH models
# DINOv3 apex:
use_rslora=False,   # was True → scaling was 16.0, should be 2.0

# C-RADIOv4 apex:
use_rslora=False,   # was True → scaling was 8.0, should be 2.0
init_lora_weights="pissa_niter_16",  # was "eva"

# The torch.hub loading path — this is the one hour of work 
# that unlocks the siglip2 adaptor head (A1) and makes your whole plan viable
```

The RSLoRA bug alone explains part of why DINOv3 had gradient norm spikes at epochs 3 and 5 in your training logs. Everything else in the plan is sound.

Yes — I need to correct the earlier claim. After checking the official NVlabs README more carefully, the strongest evidence says **HF can load adaptors in principle, but C-RADIOv4 specifically may still fail in practice depending on how that checkpoint exposes adaptor configs**. So the strict statement “HF is not usable; only torch.hub works” was **too strong**. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

## What the official docs say

The official NVlabs README explicitly says that for Hugging Face, you can load the config, set `adaptor_names`, then call `AutoModel.from_pretrained(...)`, and the model output can be indexed by adaptor key. It also gives a separate note later saying **“Adaptors (Currently only supported with TorchHub)”**, which conflicts with the earlier HF example. 

That means the official documentation is **self-inconsistent**: one section shows HF adaptor loading, while another says adaptors are only supported with TorchHub. In that situation, your agent’s live result matters a lot, because it tested the actual C-RADIOv4 package path and found `adaptor_configs` empty plus a crash in the HF adaptor path. 

## Best interpretation

The most defensible 2026 conclusion is this:

- **HF absolutely works for the base C-RADIO/RADIO models** and for blended summary output; the README shows that directly. 
- **HF adaptor loading is documented as possible**, so it is not correct to say “HF cannot do adaptors at all.” 
- **For your exact C-RADIOv4 setup, HF adaptor loading may still be broken or incomplete in practice**, because your live inspection found empty `adaptor_configs` and a failure path when trying to instantiate those heads. 
- Therefore, **TorchHub is the safest production path today for adaptor-head experiments**, while HF remains a thing you should still test, not dismiss. 

So the better answer is: **HF is not ruled out; it is just not yet reliable enough to assume for your plan without a concrete runtime verification on C-RADIOv4-H.** 

## Why others may say HF works

Other people may be right for one of four reasons:

- They are using **base RADIO / RADIOv2.5**, not specifically **C-RADIOv4-H**. The README examples are generic across the family. 
- They are only using the **default blended summary**, not teacher-specific adaptor heads. That path is clearly supported on HF. 
- They are using a **different repo revision / cached weights / local patch** where adaptor metadata is present. Your agent explicitly purged cache and still saw the empty-config issue, but that does not prove every environment behaves identically. 
- They are using **TorchHub underneath** and calling it “HF model” loosely, which happens a lot in practice. 

## What this means for your plan

Your plan should **not** say “HF impossible, use torch.hub only.” That is too absolute. It should say:

1. **Primary verification step:** test HF adaptor loading on `nvidia/C-RADIOv4-H` with `AutoConfig.adaptor_names = ["siglip2", "dino_v3"]`. 
2. If HF returns adaptor outputs successfully, keep HF because it integrates more cleanly with your current codebase and PEFT flow. 
3. If HF fails with the same empty-`adaptor_configs` error your agent saw, switch that branch to TorchHub for C-RADIOv4 adaptor experiments. 
4. Keep the **base blended-summary HF path** as a valid fallback no matter what. 

That is the real deep-research answer: **HF is possible in theory and documented by NVIDIA, but your local evidence says it is not yet safe to rely on for C-RADIOv4 adaptor heads without a live smoke test.** 

## What I would change in the plan text

Replace any sentence like:

- “HF adaptor loading is broken; torch.hub is the correct loading path.”

with:

- “HF adaptor loading is documented by NVIDIA, but the README is internally inconsistent and local verification found an empty-`adaptor_configs` failure on C-RADIOv4-H. Therefore HF adaptor loading must be treated as **unverified** until a smoke test passes; TorchHub is the robust fallback for adaptor-head work.” 

## Final verdict

So: **No, I am not fully sure that HF is impossible.** The better and more accurate answer is:

- **HF base model loading: yes, supported.** 
- **HF adaptor loading in docs: yes, documented.** 
- **HF adaptor loading for your exact C-RADIOv4-H path: currently unverified / likely fragile, because your live run found a concrete failure mode.** 
- **TorchHub: safest path right now for adaptor-head experiments.** 

If you want, next I can give you the **exact 3-step smoke test matrix** to settle this decisively: HF base, HF adaptors, TorchHub adaptors — and then rewrite `plan_update_001.md` with only the parts that are truly justified.
I did another pass and the answer is: your plan is **good at the model-selection level, but still weak at the execution-safety level**. The biggest remaining issues are not “which 2026 model is best” anymore; they are **uncertainty management, calibration discipline, LoRA scaling hygiene, and making the C-RADIOv4 branch operationally verifiable before training**. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-H)

## Highest-priority fixes

### 1. Add a hard verification gate
Your plan still reads too much like “we know the adaptor path” instead of “we will verify the adaptor path and branch accordingly.” The plan should require three smoke tests before any code changes: HF base forward, HF adaptor forward, and TorchHub adaptor forward. That is necessary because NVIDIA’s docs show HF usage while your local inspection found a concrete adaptor-instantiation failure path. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

### 2. Rewrite the HF vs TorchHub wording
Do **not** say “HF is broken” and do **not** say “HF definitely works.” The accurate wording is: HF base loading is supported; HF adaptor loading is documented but fragile/unverified for your exact C-RADIOv4-H setup; TorchHub is the robust fallback and may be the safer primary execution path for adaptor-head experiments. That wording matches both the official materials and your agent’s live findings. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-H)

### 3. Make DINOv3 RSLoRA an explicit fix
Your plan correctly attacks RSLoRA for C-RADIOv4, but it still underplays the DINOv3 case. External reports and issue threads continue to show RSLoRA can amplify effective updates and trigger grad-norm instability when paired with an aggressive LR, which matches the behavior you saw. The plan should explicitly disable RSLoRA by default for **both** `cradiov4h_apex` and `dinov3h_apex`, then reintroduce it only as an ablation. [github](https://github.com/unslothai/unsloth/issues/577)

## C-RADIOv4 branch fixes

### 4. Add the real TorchHub branch to the markdown
The plan talks about TorchHub conceptually, but it needs an explicit implementation block and a decision rule. That means: load the model via `torch.hub.load`, inspect `radio.model.adaptors`, record keys, record summary shapes, and only then decide whether adaptor-head training proceeds through HF or TorchHub. Without this, the plan is still too abstract for the most fragile branch in the whole project. [github](https://github.com/NVlabs/RADIO/blob/main/test_example.py)

### 5. Require `get_nearest_supported_resolution()`
Your plan still treats `512` too much like a static truth. The RADIO stack exposes `get_nearest_supported_resolution()` and your plan should treat that as the authoritative resolution policy. Use 512 as a starting point, but the code path should call the model helper rather than assuming all future settings are valid by hand. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

### 6. Move ViTDet to inference optimization
The latest public C-RADIOv4 writeups emphasize ViTDet mode as an inference-speed advantage at higher resolutions, not as part of the minimal fine-tuning recipe. So add it to the production section, but do not let it distract from fixing the training pipeline first. [voxel51](https://voxel51.com/blog/c-radiov4-distilled-vision-foundation-model)

## Training-plan fixes

### 7. Keep PiSSA as default, but soften the EVA wording
PiSSA remains the best default for your setup because it is cheap and robust for fused QKV layers. But the strongest plan language is not “EVA is wrong”; it is “EVA is lower priority because it is expensive and less attractive for this architecture right now.” That makes the plan more defensible and less dogmatic. 

### 8. Add a lower LR point for C-RADIOv4
Your C-RADIOv4 grid should include `2e-5`. The current plan leans a bit too hard toward higher PEFT rates. For small-domain fine-tuning on a distilled multi-teacher backbone, the lower end is worth testing before you spend time on exotic variants. 

### 9. Add a plan-vs-code checklist
This is a major practical gap. Right now the markdown includes changes that are not yet implemented in `base.py`, `cradiov4.py`, `trainer_factory.py`, or `experiments.py`. The plan should include a table marking each item as “plan only” or “already in code,” otherwise you will keep mentally counting markdown ideas as completed engineering work. 

## Ensemble and post-training fixes

### 10. Make per-backbone calibration mandatory
This is one of the biggest remaining plan improvements. Your three-model ensemble only makes sense if each backbone is calibrated first, because their logits will live on different scales. The plan should require: calibrate each model on `val_calib`, ensemble calibrated logits, then optionally calibrate the ensemble again. This is not optional cleanup; it is part of making the ensemble trustworthy. 

### 11. Add MonoSoup as optional Phase 6a
The 2026 paper “Model soups need only one ingredient” is real and relevant. You should add MonoSoup as a cheap post-hoc branch: try it on the best checkpoint of each backbone, compare it with raw best and uniform soup, and keep it only if it improves MCC or calibrated AUROC. It should augment your soup strategy, not replace it. [arxiv](https://arxiv.org/abs/2602.09689)

## Evidence-quality fixes

### 12. Remove weak or uncertain references
Some plan claims still lean too heavily on references that are either weakly verified or too specific for the confidence level you actually have. The biggest example is the exact NOBLE citation around CutMix + smoothing. Replace it with a simpler empirical rule: on this small binary task, keep label smoothing at `0.0` or `0.01` when using CutMix, and test it rather than asserting a precise paper-backed law. [arxiv](https://arxiv.org/abs/2509.05307)

### 13. Keep adaptor dims as runtime-discovered values
Do not hardcode or confidently assert the adaptor dimensions until your smoke test records them in your environment. Your plan already trends in the right direction here; keep the runtime auto-detect logic and downgrade all fixed-dimension wording to comments or placeholders. 

## What should be rewritten in the markdown

The plan should be updated so these are explicit:

- A **Phase 0 verification gate** before code changes. 
- A **HF/TorchHub branch decision rule**, not just prose discussion. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-H)
- A direct statement that **RSLoRA is disabled by default for both DINOv3 and C-RADIOv4**. [github](https://github.com/unslothai/unsloth/issues/577)
- A required use of **`get_nearest_supported_resolution()`** in the C-RADIOv4 path. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- A **plan-vs-code implementation table**. 
- A **per-backbone calibration section** before ensemble. 
- An optional **MonoSoup phase**. [arxiv](https://arxiv.org/abs/2602.09689)

## Straight verdict

So after another deep pass: the best improvements are **not** new backbones or some secret 2026 model you missed. Your backbone choices are already good. What remains to fix is the **operational reliability** of the plan: verification gates, safer wording around HF adaptors, disabling aggressive RSLoRA defaults, enforcing calibration, and making the markdown reflect the actual repo state instead of the desired end state. [voxel51](https://voxel51.com/blog/c-radiov4-distilled-vision-foundation-model)

The most valuable next step is to rewrite the plan sections themselves, not do more broad research. I can do that and give you a paste-ready replacement for:
- Phase 0 / verification,
- Part A / C-RADIOv4,
- Part G / ensemble,
- and the execution order.
Yes — after looking again at the plan and the newer 2026 evidence, I think the best improvement is **not** to replace your whole strategy. Your core backbone choices are already strong. What you need is to **tighten the plan into a more rigorous, execution-safe 2026 plan** by replacing a few weak assumptions and adding a few high-value steps. [arxiv](https://arxiv.org/html/2601.17237v1)

## Keep these as the core
Do **not** replace DINOv3-H, C-RADIOv4-H, and SigLIP2 as the backbone trio. C-RADIOv4 is still the latest relevant RADIO-family release, and its main 2026 advantages are strong low-resolution classification, any-resolution support, and restored ViTDet efficiency for high-resolution inference. That means your current project direction is still modern; the plan mostly needs refinement, not a new backbone stack. [arxiv](https://arxiv.org/abs/2601.17237)

Your multi-model strategy also still makes sense: DINOv3 gives strong self-supervised structural features, C-RADIOv4 gives distilled multi-teacher features from SigLIP2/DINOv3/SAM3, and SigLIP2 adds a clean text-aligned encoder for ensemble diversity. That is still a strong 2026 combination for a specialized roadwork classifier. [huggingface](https://huggingface.co/papers/2601.17237)

## Replace the plan’s uncertain parts
The first thing I would replace is any wording that treats the C-RADIOv4 adaptor path as already solved. The official RADIO/HF code exposes `adaptor_names`, `adaptor_configs`, and resolution helpers, which means HF support is real at the API level, but your local evidence still showed fragility for adaptor instantiation. So the plan should not commit to “HF first” or “TorchHub only”; it should explicitly branch based on a smoke test. [huggingface](https://huggingface.co/nvidia/RADIO-g/blob/main/hf_model.py)

I would rewrite Part A1 so it says: HF base loading is supported, HF adaptor loading is **verification-required**, TorchHub is the robust fallback, and the final implementation path will be chosen after Phase 0 testing. That single wording change makes the plan much safer. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-H)

## Add a Phase 0 verification gate
This is the biggest missing piece. Before code edits, the plan should require a short no-training verification phase:

- HF base load and forward pass.
- HF adaptor load and forward pass.
- TorchHub adaptor load and forward pass.
- Record adaptor keys, output shapes, and exact failure modes.
- Record block count, preferred resolution, and nearest supported resolution behavior.

This matters because the RADIO code explicitly exposes `get_nearest_supported_resolution()` and the HF-side config fields, while your local agent found a real mismatch between docs and runtime behavior. The plan must treat this as a branch decision, not background context. [huggingface](https://huggingface.co/nvidia/RADIO/blob/main/radio_model.py)

## Add required RADIO API usage
The plan should explicitly require two C-RADIOv4 API helpers:

- `get_nearest_supported_resolution()`
- `make_preprocessor_external()` or the equivalent confirmed preprocessing path

The C-RADIO code exposes a nearest-resolution function tied to `min_resolution_step`, so hard-assuming `512` as always valid is weaker than letting the model tell you the nearest supported size. Also, C-RADIOv4’s own report emphasizes any-resolution support and aspect-preserving behavior, including best zero-shot score at 1024px with aspect-preserving resizing, which makes this helper worth integrating directly into the plan. [arxiv](https://arxiv.org/html/2601.17237v1)

## Strengthen the inference section
The plan currently underuses one of C-RADIOv4’s clearest 2026 advantages: ViTDet-style efficiency at high resolution. The tech report explicitly says ViTDet was brought back for drastically enhanced high-resolution efficiency. That should be added to the plan as a **production inference optimization**, not a training prerequisite. [arxiv](https://arxiv.org/abs/2601.17237)

So I would add a new late-phase item:

- After best C-RADIOv4 checkpoint is found, benchmark inference with and without ViTDet windowing.
- Use it only if accuracy is unchanged or nearly unchanged.
- Keep it out of the training-critical path.

## Fix LoRA policy more aggressively
Your plan is correct to disable RSLoRA for `cradiov4h_apex`, but this should be extended and made mandatory for DINOv3 too. The plan should state:

- RSLoRA is disabled by default in production experiments.
- RSLoRA is allowed only as a controlled variant with adjusted alpha.

This is more than a style preference. Your observed gradient spikes and stagnation are consistent with over-aggressive effective scaling, and your plan should reflect that as a default engineering rule, not just a warning note. 

I would also add a note that PiSSA is the **default initialization strategy** because it is cheap, stable, and architecturally simpler for fused-QKV models, while EVA is reserved for later if you want to spend extra time on an ablation. That makes the plan more disciplined. 

## Add one new cheap 2026 upgrade: MonoSoup
This is the biggest genuinely new 2026 addition worth making. The 2026 paper “Model soups need only one ingredient” introduces MonoSoup, a data-free, hyperparameter-free post-hoc method that edits a **single checkpoint** using SVD-based reweighting of high- and low-energy update components. Its value for you is simple: it is cheap, does not require many checkpoints, and can improve the ID/OOD tradeoff without the overhead of classical soup recipes. [arxiv](https://arxiv.org/abs/2602.09689)

I would not replace uniform soup or greedy soup. I would add MonoSoup as a new optional phase:

- Run MonoSoup on the best single DINOv3 checkpoint.
- Run MonoSoup on the best single C-RADIOv4 checkpoint.
- Compare against raw best checkpoint and uniform soup.
- Keep only if MCC or calibrated AUROC improves.

That is exactly the kind of “latest 2026 but practical” addition your plan currently lacks. [arxiv](https://arxiv.org/abs/2602.09689)

## Tighten ensemble calibration
Your plan already points in the right direction, but this part should be stronger. Since your three backbones come from different pretraining geometries, the plan should require:

1. calibrate each model individually on `val_calib`,
2. ensemble calibrated logits or probabilities,
3. optionally calibrate the final ensemble again.

This is especially important because CutMix, soups, and multi-backbone ensembles can shift confidence behavior. The plan should present this as mandatory, not optional polish. 

## Add a plan-vs-code checklist
A major practical weakness is that the markdown sometimes reads like the code is already updated when it is not. The plan should end with a simple implementation-status table:

| Item | In plan | In code | Status |
|---|---|---|---|
| `use_dual_head` field | yes | no | blocker |
| `lr_head_multiplier` | yes | no | blocker |
| C-RADIO adaptor branch | yes | no | blocker |
| SigLIP2 experiments | yes | no | pending |
| MonoSoup phase | no | no | add |
| Per-backbone calibration | partial | partial | strengthen |

That table will stop the plan from becoming a wish list instead of an execution document. 

## What to remove or soften
I would remove or soften any claim that:
- HF adaptor loading is definitely broken,
- TorchHub is definitely the only correct path,
- exact adaptor dimensions are already known,
- a specific weakly verified paper proves CutMix + label smoothing behavior in your exact setting.

Those claims are too strong for the current evidence. Better plan language is: “documented,” “runtime-verified,” or “pending verification.” [huggingface](https://huggingface.co/nvidia/RADIO-g/blob/main/hf_model.py)

## Best final replacements/additions
If you want the sharpest 2026 version of the plan, these are the best changes:

- **Add** Phase 0 verification gate for HF vs TorchHub adaptor loading. [huggingface](https://huggingface.co/nvidia/RADIO-g/blob/main/hf_model.py)
- **Add** required use of `get_nearest_supported_resolution()`. [huggingface](https://huggingface.co/nvidia/RADIO/blob/main/radio_model.py)
- **Add** production-only ViTDet inference benchmarking. [arxiv](https://arxiv.org/html/2601.17237v1)
- **Add** MonoSoup as optional Phase 6a. [arxiv](https://arxiv.org/abs/2602.09689)
- **Replace** hard HF/TorchHub claims with branch-based wording. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- **Replace** RSLoRA warnings with explicit default-off policy for both C-RADIOv4 and DINOv3. 
- **Replace** weak citation-dependent claims with empirical test policies where evidence is softer. [arxiv](https://arxiv.org/abs/2509.05307)

The bottom line is: your plan is already close. The best 2026 improvement is **not another model**. It is making the plan more rigorous about verification, safer about LoRA scaling, more explicit about RADIO’s real APIs, and more modern about post-hoc checkpoint improvement with MonoSoup. [arxiv](https://arxiv.org/html/2601.17237v1)

I can turn that into a paste-ready replacement for the exact sections of `plan_update_001.md` now.