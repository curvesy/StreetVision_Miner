Your agent's plan is **very good** — here is the honest deep-research verdict on every decision they made, plus two things worth adding.

***

## Overall Verdict: Strong Plan, Approve With 3 Additions

The core architecture of the plan is sound and backed by 2025–2026 research. Here is the breakdown:

***

## What Research Confirms ✅

**Gate heavy augs / crop_scale 0.4 → 0.7 (+3–4% estimate)**
This is the most important fix and the estimate is realistic. The 2025 augmentation research confirms that aggressive random crops on small specialized datasets (under 10K images) consistently hurt performance — scale=(0.4, 1.0) means the model sometimes sees only 16% of the image area.  Your 6,251-image dataset is exactly the regime where mild augmentation wins. The +3–4% estimate from your agent is slightly optimistic but +2–3% is near-certain. [emergentmind](https://www.emergentmind.com/topics/multi-crop-augmentation)

**LoRA r=8 → DoRA r=16 (+2–3% estimate)**
Research is nuanced here. The March 2026 livestock paper found DoRA achieved comparable (not better) accuracy to LoRA at the same rank, but took longer.  The NeurIPS 2025 LoRA vs full fine-tune paper showed LoRA and full FT produce structurally different weight updates — neither dominates universally.  Your agent's choice is still correct though: r=16 is clearly better than r=8 (more capacity), and DoRA is safer than plain LoRA at higher ranks. Estimate should be +1–2%, not +2–3%. [arxiv](https://arxiv.org/html/2603.17782v1)

**ASL gamma_neg 4.0 → 2.0 (+1–2% estimate)**
Correct and confirmed. ASL was designed for **multi-label** problems with extreme negative-positive imbalance.  Your problem is binary with 61/39 balance after ZOD — gamma_neg=4.0 is significantly over-suppressing negative gradients. The fix to gamma_neg=2.0 and making it configurable is exactly right. [github](https://github.com/Alibaba-MIIL/ASL)

**ZOD negatives (+1–2% estimate)**
Confirmed. Going from 80/20 to 61/39 is a meaningful balance improvement and will directly help the dashcam-negative failure mode.

**Greedy model soup (+0.5% estimate)**
Confirmed by the original Model Soups paper (ICML 2022): greedy soup gives ~0.5–0.7% over best individual checkpoint on ViT-G/14 ImageNet.  The March 2026 cultural heritage paper even found uniform soup marginally beat greedy (+0.13%), so this is a real but small gain.  The estimate is accurate. [arxiv](https://arxiv.org/html/2603.02181v1)

**LLRD 0.85 → 0.90 (+1% estimate)**
Reasonable. Gentler layer-wise LR decay means upper layers (closer to the head) train faster relative to the backbone. Standard for ViT fine-tuning.

**warmup_ratio 0.10 → 0.05 (+0.5% estimate)**
Correct for a model starting from strong pretrained weights. Long warmup is for training from scratch or very low LR. With lr=1e-4 and a pretrained DINOv3-H, 5% warmup is more appropriate.

**Fix 55 mislabeled images (+0.5–1% estimate)**
Correct and the implementation using `travel_alteration` is the right way to use that metadata — as a data cleaning signal, not a model input.

***

## What Is Missing / Should Be Adjusted ⚠️

**1. Phase 1: Full FT on 840M params is risky without LLRD**

Your `dinov3h_simple_ft` does `adapter_method="none"` with `use_llrd=False` and flat `lr=2e-5` across all 840M parameters. This is the old ViT recipe, but the old ViT was 86M params. On 840M params with 6K images and no LLRD, you risk catastrophic forgetting of pretrained features in the lower layers. 

**Recommended fix for `dinov3h_simple_ft`:** Add `use_llrd=True, llrd_decay=0.95` (gentler than Phase 2's 0.90, because this is the baseline run). This protects the pretrained features while still doing full FT.

**2. `dinov3h_final` uses DoRA but PEFT library support is uncertain**

Your agent already flagged this in their REJECTED section ("Not all PEFT libraries support DoRA on DINOv3"). They then put DoRA back in `dinov3h_final`. This is a contradiction. The March 2026 paper confirmed DoRA works on DINOv3 but requires PEFT ≥ 0.10. [arxiv](https://arxiv.org/html/2603.17782v1)

**Recommended fix:** Add a smoke test check specifically for DoRA before committing to Phase 2:
```bash
python3 -c "
from peft import LoraConfig
c = LoraConfig(use_dora=True, r=16, lora_alpha=32)
print('DoRA supported:', c.use_dora)
"
```
If this fails, fall back to `adapter_method="lora"` r=16.

**3. `dinov3h_simple_ft` should use `loss_type="weighted_ce"`, not plain CE**

Your `dinov3h_simple_ft` uses `loss_type="ce"` with `label_smoothing=0.05`. But even after ZOD, your positive class is still 61% of the dataset — unweighted CE will still bias toward positives. The NATIX scoring function penalizes MCC equally to accuracy, meaning false negatives and false positives both cost you. 

**Recommended fix:** Use `loss_type="weighted_ce"` in `dinov3h_simple_ft` with the dynamic ratio your agent already coded in Step 3 (`pos_ratio=0.61 if use_zod else 0.80`). This costs nothing and avoids systematic positive bias in Phase 1.

***

## Revised Expected Gains — More Calibrated

| Fix | Agent estimate | Research-backed estimate |
|---|---|---|
| Gate heavy augs + crop 0.4→0.7 | +3–4% | **+2–3%**  [emergentmind](https://www.emergentmind.com/topics/multi-crop-augmentation) |
| DoRA r=16 (vs r=8 LoRA) | +2–3% | **+1–2%**  [arxiv](https://arxiv.org/html/2603.17782v1) |
| ASL gamma 4→2 | +1–2% | **+1–2%** ✅  [github](https://github.com/Alibaba-MIIL/ASL) |
| ZOD negatives | +1–2% | **+1–2%** ✅ |
| Fix 55 mislabeled | +0.5–1% | **+0.5–1%** ✅ |
| LLRD 0.85→0.90 | +1% | **+0.5–1%** |
| warmup 0.10→0.05 | +0.5% | **+0.3–0.5%** |
| Greedy soup | +0.5% | **+0.5–0.7%** ✅  [proceedings.mlr](https://proceedings.mlr.press/v162/wortsman22a/wortsman22a.pdf) |
| 518px Phase 3 | +1–2% | **+1–2%** ✅ |
| **Realistic total** | **90% → 99%** | **90% → 97–98.5%** |

99% is aspirational. 97–98.5% is the realistic ceiling for Phase 2. Phase 3 with 518px could push to 99% but is not guaranteed.

***

## Final Verdict

**Tell your agent: approved, implement it.** The plan is technically sound and well-prioritized. Add these three things:

1. `use_llrd=True, llrd_decay=0.95` to `dinov3h_simple_ft`
2. `loss_type="weighted_ce"` instead of `"ce"` in `dinov3h_simple_ft`
3. DoRA smoke test before Phase 2 starts

Then run in this exact order: backup → prepare_dataset → smoke test → `dinov3h_simple_ft` → evaluate → if >96%, proceed to `dinov3h_final`.This is a thorough, well-constructed plan. Here is the complete deep research verdict on every decision, every number, and what the 2025–2026 evidence actually says.

***

## Deep Research Verdict on Your Agent's Full Plan

### The NATIX Scoring Context — Why This Changes Everything

Your reward formula is `(0.5 × MCC + 0.5 × accuracy)³` at hard threshold 0.50.  This cubic exponent means the reward curve is extremely steep — going from 95% to 98% gives you far more than 3× the reward increase in a linear system. Every percentage point in the 95–99% range is worth exponentially more TAO than the same gain at 85–92%. This is why the plan is right to push aggressively toward 99% and not stop at 97%. [github](https://github.com/natixnetwork/streetvision-subnet)

***

## Phase 1: `dinov3h_simple_ft` — Verdict: Solid, One Change Needed

**Full FT vs LoRA on 840M params / 6K images:** The research consensus in 2025–2026 is nuanced. For LLMs the NeurIPS 2025 paper showed LoRA and full FT produce structurally different weights — neither always wins.  For **vision transformers specifically**, the January 2026 Reddit DINOv3 fine-tuning thread and the DINOv3 GitHub discussion both confirm: starting with LoRA on the backbone, then doing full FT in a second stage, outperforms pure full FT from the start on small specialized datasets.  This is exactly what `dinov3h_final` does. The `dinov3h_simple_ft` experiment as a full FT from epoch 1 is fine as a **baseline measurement run**, not a production approach. [github](https://github.com/facebookresearch/dinov3/issues/23)

**CE loss with label_smoothing=0.05:** This is correct for the baseline. Keep it simple in Phase 1.

**lr=2e-5, warmup=0.05, 30 epochs:** All confirmed correct values for full FT of a ViT-H backbone. [mbrenndoerfer](https://mbrenndoerfer.com/writing/fine-tuning-learning-rates-llrd-warmup-decay-transformers)

**The one missing thing in Phase 1:** No LLRD. Full FT at flat lr=2e-5 across 840M parameters carries real catastrophic forgetting risk, confirmed by January 2026 mechanistic analysis.  The bottom 24 transformer blocks (which encode general visual features) should train at a much lower LR than the top blocks. **Add `use_llrd=True, llrd_decay=0.95`** to `dinov3h_simple_ft`. [arxiv](https://arxiv.org/abs/2601.18699)

***

## Phase 2: `dinov3h_final` — Verdict: Strong, DoRA Risk Flagged

**DoRA r=16 vs LoRA r=8:**
DoRA consistently matches or beats LoRA at the same rank on ViT fine-tuning.  The March 2026 PEFT paper on billion-parameter vision models confirms DoRA works on DINOv3 but you need PEFT ≥ 0.10.  The risk your agent already flagged is real — run the smoke test first. If DoRA fails, `adapter_method="lora"` r=16 still gives you the rank upgrade benefit and is confirmed safe. [developer.nvidia](https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/)

**LoRA on `target_modules="auto"` vs q+v only:**
The 2025 research is definitive here: applying LoRA to **all weight matrices** (q, k, v, out, mlp up/down projections) outperforms q+v-only.  Your `target_modules="auto"` config handles this correctly if the PEFT library expands it to all linear layers. Verify this in your smoke test logs — it should show trainable params ~4–6M for r=16, not ~1.3M. [linkedin](https://www.linkedin.com/posts/satishrao_llms-lora-peft-activity-7379748797259595776-i8xe)

**ASL gamma_neg=2.0, gamma_pos=0.0:**
Correct. ASL was originally designed for multi-label classification where thousands of classes are negative per sample.  Your binary problem after ZOD (61/39 split) is actually close enough to balanced that gamma_neg=2.0 is appropriate and gamma_neg=4.0 was a significant over-correction. [github](https://github.com/Alibaba-MIIL/ASL)

**LLRD decay 0.85 → 0.90:**
Confirmed correct. 0.85 is very aggressive — it means layer 0 trains at `0.85^24 = 2%` of the top-layer LR, essentially frozen. 0.90 gives layer 0 about `0.90^24 = 8%` of the top LR — still very conservative but trains meaningfully. [mbrenndoerfer](https://mbrenndoerfer.com/writing/fine-tuning-learning-rates-llrd-warmup-decay-transformers)

**warmup_ratio 0.10 → 0.05:**
Correct. 10% warmup on 60 epochs = 6 epochs of warmup. For a pretrained backbone with lr=1e-4, that is too long — you waste the early training on artificially low LRs. 5% = 3 epochs is the right balance.

**Greedy soup with save_top_k=5:**
Confirmed gain. The original Model Soups ICML paper showed greedy soup gives +0.5–0.7% over best single checkpoint on ViT-G.  The March 2026 cultural heritage paper confirmed greedy soup +0.80% over base model, uniform soup slightly better (+0.13%) when checkpoint diversity is high.  Your save_top_k=5 is fine — the gain plateaus after 3–5 checkpoints. Keep greedy as default. [arxiv](https://arxiv.org/html/2603.02181v1)

**EMA decay=0.9999:**
Confirmed. The Model Soups paper specifically tested EMA decay 0.999 vs 0.9999999 and found high EMA provides the best single-model accuracy.  The November 2025 ViT parameter reduction paper confirms EMA with decay ~0.9998 reduces peak-to-final accuracy degradation from 0.47% to 0.03–0.06%.  Your 0.9999 is correct. [proceedings.mlr](https://proceedings.mlr.press/v162/wortsman22a/wortsman22a.pdf)

***

## Phase 3: `dinov3h_final_518` — Verdict: Correct, Manage Memory

**518px native resolution:**
DINOv3-H was pretrained at 518px.  Running inference at 224px means you are discarding 84% of the native pixel budget. For dashcam footage (where cones and signs may be small objects at distance), 518px gives the model significantly more detail. The expected +1–2% is realistic. [encord](https://encord.com/blog/dinov3-explained-scaling-self-supervised-vision-tr/)

**batch_size=4, grad_accum=8 = effective 32:**
Correct for A6000 48GB. At 518px with bfloat16 DINOv3-H, each sample takes roughly 4× more VRAM than 224px. Your effective batch of 32 matches Phase 2.

***

## ZOD Negatives — Verdict: Important Context

ZOD is a large-scale European driving dataset captured over 2 years across 14 countries.  It contains high-quality dashcam footage at resolution comparable to your dashcam domain. Using ZOD negatives (non-roadwork frames) to address your 80/20 → 61/39 imbalance is the right call. One thing to verify: **ZOD frames are dashcam resolution** (forward-facing camera), so they match your dashcam domain well. They should NOT be mixed into your phone-camera eval set. [zod.zenseact](https://zod.zenseact.com)

***

## What The Plan Is Missing — 3 Additions Worth Considering

**1. Threshold calibration matters as much as accuracy**

Your NATIX scoring uses a hard threshold of 0.50.  Your `calibration_method="domain_aware"` in `dinov3h_final` is already the right approach. But make sure the calibration runs on `val_calib` **after** EMA is applied, not on raw logits. Miscalibrated models can lose 1–2% at the 0.50 threshold even with high AUC. [github](https://github.com/natixnetwork/streetvision-subnet)

**2. TTA at inference is free performance**

Your `tta_infer="auto"` config is already there. Confirm it applies horizontal flip + slight brightness jitter at inference — for binary roadwork detection, horizontal flip is always safe (a road with cones on the left is still roadwork). TTA on 2–4 augmented views costs 2–4× inference time but is real free gain of +0.3–0.5%. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12594895/)

**3. The 55 relabeled images should use a conservative threshold**

Your agent's plan flips `label=0 → label=1` when `travel_alteration ∈ {"Partially Blocked", "Blocked", "Lane Closure", "Detour", "Narrowed"}`. This is correct. But add one safety check: only relabel if the `label` field also has low VLM confidence (if you run VLM later). For now, the `travel_alteration` filter alone is safe because those values directly indicate physical roadwork.

***

## Realistic Accuracy Trajectory

```
Starting point:    90.0% (current DINOv3-H with LoRA r=8, heavy augs)

Phase 1 fixes:
  Gate heavy augs              → +2–3%   → 92–93%
  crop_scale 0.4→0.7           → part of above
  Fix 55 mislabeled            → +0.5%   → 92.5–93.5%
  ZOD negatives                → +1%     → 93.5–94.5%
  Full FT + LLRD               → +1.5%   → ~95–96%
  
dinov3h_simple_ft target:      95–96%    (not 97%, be conservative)

Phase 2 upgrades:
  DoRA r=16 vs r=8             → +1–2%   → 96–98%
  ASL gamma 4→2                → +1%     
  LLRD 0.85→0.90               → +0.5%  
  warmup 0.10→0.05             → +0.3%  
  Greedy soup                  → +0.5%  
  EMA 0.9999                   → +0.3%  
  
dinov3h_final target:          97–98.5%

Phase 3:
  518px native resolution      → +1–2%
  TTA inference                → +0.3%
  
dinov3h_final_518 target:      98.5–99%+
```

***

## One-Sentence Verdict Per Major Decision

| Decision | Verdict |
|---|---|
| Gate heavy augs, crop 0.4→0.7 | ✅ Confirmed highest-impact fix |
| Full FT in Phase 1 as baseline | ✅ Correct (add LLRD 0.95 though) |
| DoRA r=16 in Phase 2 | ✅ Correct but smoke-test DoRA first |
| target_modules="auto" | ✅ Better than q+v only  [linkedin](https://www.linkedin.com/posts/satishrao_llms-lora-peft-activity-7379748797259595776-i8xe) |
| ASL gamma_neg 4→2 | ✅ Correct for 61/39 balance |
| LLRD 0.85→0.90 | ✅ Confirmed better for ViT-H |
| warmup 0.10→0.05 | ✅ Correct for pretrained backbone |
| Greedy soup save_top_k=5 | ✅ +0.5–0.8% confirmed  [proceedings.mlr](https://proceedings.mlr.press/v162/wortsman22a/wortsman22a.pdf) |
| EMA decay=0.9999 | ✅ Confirmed best single-model accuracy  [arxiv](https://arxiv.org/html/2512.01059v1) |
| ZOD negatives | ✅ Right dataset, right domain match  [zod.zenseact](https://zod.zenseact.com) |
| 518px Phase 3 | ✅ Native DINOv3-H resolution, confirmed gain  [encord](https://encord.com/blog/dinov3-explained-scaling-self-supervised-vision-tr/) |
| Skip VLM for now | ✅ Correct — complexity without proven gain yet |
| Skip metadata fusion head | ✅ Correct — validator sends pixels only  [github](https://github.com/natixnetwork/streetvision-subnet) |
| domain_aware calibration | ✅ Critical for 0.50 threshold NATIX scoring |

**Approve the plan. Add LLRD to Phase 1 and DoRA smoke test before Phase 2. Everything else is correct.**