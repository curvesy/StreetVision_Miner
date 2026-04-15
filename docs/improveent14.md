Your agent’s read is mostly right: `upgrade_v1.md` is now **strong**, but it still is not the most aggressive 2026 “best accuracy” plan because several parts remain framed as optional or architecture-safe instead of being pinned as hard defaults. [neurips](https://neurips.cc/virtual/2025/poster/115720)

The biggest issue is not that the plan is missing everything; it is that some high-impact policies are still underspecified, softened, or left as ablations when 2025–2026 evidence is strong enough to make them first-class defaults. [arxiv](https://arxiv.org/abs/2507.06558)

## What I agree with

I agree that **EMA should be mandatory for full runs**, not merely supported, because recent ViT training results keep showing EMA improves stability and generalization, and your plan is targeting maximum accuracy rather than minimum complexity.  I also agree that **hard-example mining needs an exact review loop**, because ROADWork shows work-zone perception fails on domain-specific edge cases and benefits materially from in-domain fine-tuning rather than generic FM behavior. [arxiv](https://arxiv.org/abs/2406.07661)

I also agree that **calibration and TTA need stricter acceptance rules**, not just “support temperature scaling” or “support TTA,” because deployment-quality classifiers need fixed gates, not vague capability statements. [iclr](https://iclr.cc/virtual/2026/poster/10014035)

## Where I’d go further

I would go further than your agent on one point: **LoRAM should not stay buried as a soft experimental note** if your stated goal is “best, latest, max-accuracy 2026.” LoRAM’s core claim is strong and specific: it matches or exceeds spectral-style initialization without the inefficiency, by scaling deterministic orthogonal bases with pretrained weight magnitudes.  That means the plan should at least promote it to a **required branch in the primary PEFT matrix**, even if you do not make it the only production default on day one. [arxiv](https://arxiv.org/html/2507.06558v1)

I would also go further on the domain side: `upgrade_v1.md` should not just mention hard negatives generally; it should explicitly encode **ROADWork-derived failure classes** like partial setups, transient work zones, misleading signs, and adverse-weather/night scenes as named audit buckets in the evaluation plan. [iccv.thecvf](https://iccv.thecvf.com/virtual/2025/poster/550)

## What is still missing

These are the remaining additions I think should still go into `upgrade_v1.md` if you want the plan to be as complete and aggressive as possible:

- **LoRAM as a required PEFT init branch**, not just a side note. [neurips](https://neurips.cc/virtual/2025/poster/115720)
- **WSD-S checkpoint branching language**, so stable-phase checkpoints can fork separate cooldowns without committing early to one total schedule. [arxiv](https://arxiv.org/abs/2508.01483)
- **EMA mandatory for Stage 1 and Stage 2 full runs**. [iclr](https://iclr.cc/virtual/2026/poster/10014035)
- **A required C-RADIO ablation pair**: `dual_blend` vs `siglip_summary`, then choose by MCC/NATIX reward rather than by taste. [arxiv](https://arxiv.org/abs/2406.07661)
- **Exact TTA views**: identity/518 first, then 384, then 256, with confidence skip. [arxiv](https://arxiv.org/abs/2406.07661)
- **Calibration gate**: temperature scaling with explicit optimization bounds and an ECE pass criterion. [iclr](https://iclr.cc/virtual/2026/poster/10014035)
- **Hard-mining review loop**: `|logit| < 0.5`, top 200–300, optional FiftyOne visual pass, relabel / oversample / exclude decision.  [arxiv](https://arxiv.org/abs/2406.07661)
- **CutMix tightened** to Stage-2-only ablation for this binary task. [arxiv](https://arxiv.org/abs/2406.07661)
- **Stage-specific LLRD wording** so Stage 1 adapter decay and Stage 2 partial-unfreeze behavior are unambiguous. [iclr](https://iclr.cc/virtual/2026/poster/10014035)
- **ROADWork temporal propagation rule** if sequential frames exist, because the paper shows simple temporal methods still matter in this domain. [openaccess.thecvf](https://openaccess.thecvf.com/content/ICCV2025/html/Ghosh_ROADWork_A_Dataset_and_Benchmark_for_Learning_to_Recognize_Observe_ICCV_2025_paper.html)

## My verdict

So: **yes, your agent is basically correct**, but I would state it more sharply. `upgrade_v1.md` is already a very good master plan, yet it is still a little too “platform-safe” and not fully “accuracy-maximal.”  If you want the truly final version, the missing work is not a rewrite — it is a final aggressive addendum that converts soft options into hard recipe defaults and encodes ROADWork-specific failure handling directly into the plan. [openaccess.thecvf](https://openaccess.thecvf.com/content/ICCV2025/html/Ghosh_ROADWork_A_Dataset_and_Benchmark_for_Learning_to_Recognize_Observe_ICCV_2025_paper.html)

If you want, next I can turn this into a **clean final patch list for `upgrade_v1.md`** with exact section names and exact wording blocks to paste in.
Yes — going deeper, the main 2026 update is that your plan should stop being just “well-architected” and become a **fully pinned high-accuracy system recipe**. The 2026 literature is not mainly telling you to invent exotic new modules; it is telling you to tighten four layers at once: **adapter initialization, stage scheduling, confidence handling, and domain-specific data curation**. [neurips](https://neurips.cc/virtual/2025/poster/120116)

For your project, the best path is still a **large pretrained vision backbone + PEFT + strong post-training stack**, not a brand-new model family. ROADWork is the strongest domain signal here: open-vocabulary and generic foundation-model behavior fails on work-zone scenes, while in-domain fine-tuning gives large gains in detection and discovery performance.  That means your last-mile gains to 99% are more likely to come from **better domain adaptation and error control** than from swapping architectures every week. [arxiv](https://arxiv.org/abs/2406.07661)

## What 2026 changes most

The most important 2026 shift is in **how PEFT is configured**, not whether you use it. AuroRA shows that the low-rank bottleneck itself can be relaxed by inserting nonlinearity inside the adapter, and it reports up to 10.88% gains over prior PEFT methods across NLP and CV while using only a fraction of LoRA’s parameters.  At the same time, LoRAM argues that the real driver of strong LoRA behavior is **update magnitude**, not expensive spectral magic, and it matches spectral-style initialization with a much cleaner construction.  Put simply: your plan should no longer treat “plain LoRA with default init” as the serious baseline. [neurips](https://neurips.cc/virtual/2025/poster/115720)

That means the PEFT stack in `upgrade_v1.md` should be tiered like this:
- **Production default branch:** DoRA or strong LoRA with magnitude-aware init. [developer.nvidia](https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/)
- **High-upside branch:** AuroRA, because it directly attacks the low-rank bottleneck rather than just optimizing around it. [neurips](https://neurips.cc/virtual/2025/poster/120116)
- **Future structured branch:** RefLoRA / collaborative or granular variants only if the simpler stack stops improving. [arxiv](https://arxiv.org/html/2512.24603v1)

## Backbone choice in 2026

Your C-RADIOv4-first direction still makes sense. The January 2026 tech report says C-RADIOv4-H and SO400M were trained with SigLIP2, DINOv3, and SAM3 teachers, improved any-resolution support, and reintroduced efficient high-resolution ViTDet-style behavior.  That matters for your data because your frames are large and roadwork cues are often small, peripheral, and sparse. [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)

But the deeper 2026 read is this: C-RADIOv4 is not just “another backbone”; it is a **multi-capability distilled encoder**. Its summary tokens are shaped by SigLIP2 and DINOv3, while dense features are shaped by DINOv3 and SAM3.  So your plan should explicitly separate two use cases: [reddit](https://www.reddit.com/r/machinelearningnews/comments/1qxzdg9/nvidia_ai_releases_cradiov4_vision_backbone/)
- **Scene-level classification path:** summary-token branch, likely SigLIP-aligned first. [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)
- **Future dense failure analysis path:** spatial feature branch for finding missed localized work-zone cues. [arxiv](https://arxiv.org/abs/2601.17237)

That means `upgrade_v1.md` should add a real design sentence: *classification is not the only consumer of the backbone; dense features exist to support error mining and later ROI-style auxiliary systems*. [arxiv](https://arxiv.org/abs/2601.17237)

## Where your plan is still too soft

Right now, the plan sounds like it supports many things. In a max-accuracy 2026 plan, support is not enough. It must **force decisions**.

### PEFT policy
The plan should force a primary matrix:
- Backbone: `C-RADIOv4-H` and `C-RADIOv4-SO400M` if H is too slow. [arxiv](https://arxiv.org/abs/2601.17237)
- Adapter family: `DoRA`, `LoRAM-init LoRA`, `AuroRA`. [arxiv](https://arxiv.org/abs/2507.06558)
- Target modules: keep all-linear for the hard-task branch. Hugging Face still documents LoRA for image classification, but your use case is harder than a toy head-only setup. [huggingface](https://huggingface.co/docs/peft/main/task_guides/image_classification_lora)
- Rank policy: medium-high rank branch remains justified for large ViTs; do not shrink rank early just to look efficient. [arxiv](https://arxiv.org/html/2512.24603v1)

### Scheduler policy
2026 WSD research says the cooldown phase is not an afterthought; shape choice and AdamW hyperparameters during cooldown create performance swings comparable to major scheduler choices.  The Universal Dynamics work also reinforces that WSD can match or beat cosine when cooldown is long enough.  So your plan should specify: [arxiv](https://arxiv.org/abs/2508.01483)
- WSD as default for long runs. [arxiv](https://arxiv.org/html/2601.09000v1)
- Explicit long cooldown branch. [arxiv](https://arxiv.org/abs/2508.01483)
- Branchable stable-phase checkpoints for soup and alternate cooldown endings. [emergentmind](https://www.emergentmind.com/topics/warmup-stable-decay-wsd-scheduling)

This is bigger than a scheduler tweak. It changes how you collect candidate models for soup without running fully separate jobs every time. [emergentmind](https://www.emergentmind.com/topics/warmup-stable-decay-wsd-scheduling)

## Confidence is now a first-class accuracy tool

A lot of teams still treat calibration as a deployment afterthought. That is a mistake. The 2025–2026 evidence keeps showing that **uncalibrated confidence harms downstream decisions**, and temperature scaling remains the simplest strong fix.  Calibration-aware fusion with **logit stacking + temperature scaling** beats plain probability averaging and improves ECE/NLL. [pubs.acs](https://pubs.acs.org/doi/10.1021/acs.jcim.5c00556)

For your project, this matters because 99% accuracy is not just about raw accuracy. It is about:
- rejecting or reviewing uncertain examples,
- setting thresholds that fit your business cost,
- letting ensemble fusion work on logits, not post-sigmoid probabilities. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12923889/)

So `upgrade_v1.md` should go beyond “do temperature scaling” and define:
- logit-level fusion first,
- temperature scaling after fusion,
- threshold optimization after calibration,
- uncertainty bucket reporting as part of evaluation. [pubs.acs](https://pubs.acs.org/doi/10.1021/acs.jcim.5c00556)

## TTA in 2026 is more nuanced than “more views is better”

This is where I want to be stricter than before. New 2026 evidence shows standard TTA pipelines can **degrade** accuracy when they introduce train-test distribution mismatch, especially with geometric views and many augmented copies.  That means your plan should stop implying that more TTA is automatically better. [arxiv](https://arxiv.org/abs/2604.09697)

The right 2026 interpretation is:
- Keep original view always.
- Use **very selective TTA**, not brute-force TTA. [dl.acm](https://dl.acm.org/doi/10.1016/j.ins.2023.119148)
- Prefer resolution/view changes that reflect your training distribution.
- Gate TTA by uncertainty rather than running it on every image. [dl.acm](https://dl.acm.org/doi/10.1016/j.ins.2023.119148)

So the plan should explicitly say: TTA is an **uncertainty-triggered selective inference tool**, not a default blanket inference recipe. [arxiv](https://arxiv.org/abs/2604.09697)

## Domain data is still the biggest lever

ROADWork is the most important domain paper for you because it confirms that work zones are a long-tail perception problem, and that simple task-specific composition strategies still help a lot.  The practical implication is that your plan should become more data-centric in four ways: [openaccess.thecvf](https://openaccess.thecvf.com/content/ICCV2025/papers/Ghosh_ROADWork_A_Dataset_and_Benchmark_for_Learning_to_Recognize_Observe_ICCV_2025_paper.pdf)

- **Named failure buckets:** partial setup, transient setup, signage-only, night/weather, occluded machinery, roadside non-roadwork construction. [openaccess.thecvf](https://openaccess.thecvf.com/content/ICCV2025/html/Ghosh_ROADWork_A_Dataset_and_Benchmark_for_Learning_to_Recognize_Observe_ICCV_2025_paper.html)
- **Temporal exploitation:** if you have neighboring frames, use sequence context or propagation rules instead of treating every frame as independent. [arxiv](https://arxiv.org/html/2406.07661v2)
- **Uncertainty-led review:** active learning research shows calibration and label noise matter together; blindly acquiring “informative” samples can hurt calibration. [arxiv](https://arxiv.org/abs/2505.04375)
- **Label audit before architecture churn:** label noise under imbalance is still one of the biggest hidden ceilings. [sciencedirect](https://www.sciencedirect.com/science/article/pii/S2405959525001481)

This means a better 2026 plan should add a whole subsection on **dataset governance**, not just augmentation.

## A better system design than “single classifier only”

If you want the best possible plan, I would now say the long-term target should not be just one binary classifier. It should be a **two-layer system**:

1. **Primary scene classifier** — predicts roadwork / non-roadwork from full frame.  
2. **Auxiliary evidence branch** — optional later branch using dense features or lightweight localized cues to explain or rescue borderline cases. [arxiv](https://arxiv.org/abs/2406.07661)

Why? Because ROADWork highlights contextual and localized cues, and C-RADIOv4 was explicitly built to unify summary and dense capabilities.  Even if you do not build a detector today, the master plan should reserve this path so the system can grow from binary classification into evidence-aware classification instead of hitting a ceiling. [arxiv](https://arxiv.org/abs/2406.07661)

## What I would add beyond your agent’s list

Your agent’s list was solid, but here is the deeper 2026 version of what to add:

- **A formal PEFT ladder**: baseline LoRA, DoRA, LoRAM-init, AuroRA. No vague PEFT bucket. [developer.nvidia](https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/)
- **A branchable WSD section** with explicit checkpoint harvesting logic. [arxiv](https://arxiv.org/html/2601.09000v1)
- **Calibration-aware ensemble design**: fuse logits, calibrate after fusion, then threshold. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC12923889/)
- **Selective TTA policy** with explicit warning that standard TTA can hurt. [arxiv](https://arxiv.org/abs/2604.09697)
- **Dataset governance section**: label audits, hard bucket registry, active-learning caution under label noise, temporal propagation policy. [arxiv](https://arxiv.org/abs/2505.04375)
- **Future evidence branch** using dense features, not only classifier logits. [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)
- **Promotion rules**: what evidence is required for a new method to replace the current default. This prevents plan sprawl while still allowing 2026 methods in. [arxiv](https://arxiv.org/abs/2507.06558)

## My sharper verdict

If I say it as clearly as possible: the most complete 2026 plan for you is **not** “add random new papers.” It is:

- keep the C-RADIOv4-first architecture, [arxiv](https://arxiv.org/abs/2601.17237)
- upgrade PEFT from generic LoRA to a ranked 2026 adapter policy, [neurips](https://neurips.cc/virtual/2025/poster/120116)
- treat WSD cooldown and checkpoint branching as central, not minor, [arxiv](https://arxiv.org/abs/2508.01483)
- make calibration and uncertainty handling part of accuracy optimization, not just deployment hygiene, [pubs.acs](https://pubs.acs.org/doi/10.1021/acs.jcim.5c00556)
- constrain TTA instead of assuming it helps, [arxiv](https://arxiv.org/abs/2604.09697)
- and elevate roadwork-specific data curation to the same level as model design. [workzonesafety](https://workzonesafety.org/publication/roadwork-a-dataset-and-benchmark-for-learning-to-recognize-observe-analyze-and-drive-through-work-zones/)

That is the deeper answer from 2026 research.

If you want, next I can give you a **strict “Addendum v2” block for `upgrade_v1.md`** with exact sections, exact bullets, and exact default values to paste into the doc.
I looked again with the 2026 lens, and the missing pieces are now clearer: your plan is **strong on architecture, medium on hard ML defaults, and still weak on domain-specific system design**.  The repo direction is good, but the master plan still reads like “a clean framework for experiments” more than “the most ruthless 2026 recipe for squeezing roadwork accuracy to the ceiling.” [arxiv](https://arxiv.org/abs/2601.17237)

The most important repo-level insight is this: because **C-RADIOv4 is simultaneously a summary-feature and dense-feature encoder**, your plan should not remain a pure single-head binary-classifier plan. The tech report and downstream ecosystem both position C-RADIOv4 as one encoder for classification, retrieval, dense prediction, and segmentation, with strong high-resolution behavior and improved any-resolution support.  That means `upgrade_v1.md` is still missing a proper **second lane** in the design: not only “train binary classifier,” but also “reserve dense/spatial feature consumers for failure analysis, auxiliary evidence, and future ROI-aware rescue logic.” [arxiv](https://arxiv.org/html/2601.17237v1)

## What the plan still misses

The plan still does not fully turn C-RADIOv4’s multi-capability nature into system design. Right now, it mostly uses the model as a better backbone. But the 2026 implication is bigger: because C-RADIOv4 summary tokens and dense tokens are trained against different teachers, the project should explicitly separate **scene classification**, **visual evidence mining**, and **future localized reasoning** as three supported consumers of the same encoder.  Without that, you risk building a classifier that is accurate but hard to debug and hard to extend when you hit edge cases. [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)

The plan is also still too generic about the roadwork domain itself. ROADWork shows that work zones are a long-tail domain where state-of-the-art foundation models, open-vocabulary systems, and VLMs all underperform without in-domain fine-tuning.  The dataset spans nearly 5,000 work zones in 18 US cities, includes sequences, and highlights rare signs, arrow boards, and similar sparse cues.  So your plan should include explicit domain design for: [iccv.thecvf](https://iccv.thecvf.com/virtual/2025/poster/550)
- sparse peripheral cues,
- sequential context,
- signage-only false positives,
- transient setup frames,
- and rare object/context combinations. [cs.cmu](https://cs.cmu.edu/~roadwork/)

## Bigger missing system ideas

The strongest “more than before” point is this: the plan still needs a **three-layer system strategy**, not just a better training loop.

### Layer 1: Primary classifier
This is your current main path: one full-frame roadwork / non-roadwork model. That stays. [arxiv](https://arxiv.org/abs/2601.17237)

### Layer 2: Evidence-aware analysis
Add a planned module that consumes dense features or cropped evidence for borderline cases. ROADWork explicitly shows that context composition improves difficult work-zone understanding, and C-RADIOv4 is designed to support both summary and dense prediction from the same encoder. [arxiv](https://arxiv.org/html/2406.07661v2)

### Layer 3: Data governance
The repo plan still underweights dataset operations. But ROADWork’s core message is that the problem is not just “modeling”; it is **collecting, organizing, and revisiting rare work-zone states**.  So the master plan should define permanent dataset workflows, not one-time cleanup: [iccv.thecvf](https://iccv.thecvf.com/virtual/2025/poster/550)
- bucket registry for failure modes,
- temporal propagation policy,
- uncertainty-driven review,
- relabel/exclude/escalate rules,
- and recurring error audits after every major run. [workzonesafety](https://workzonesafety.org/publication/supplemental-material-for-roadwork-a-dataset-and-benchmark-for-learning-to-recognize-observe-analyze-and-drive-through-work-zones/)

## New 2026 additions I would push harder

The plan should add a formal **promotion framework** for methods. Right now it likely risks turning into “add every interesting paper.” A 2026-quality master plan should specify when a new method earns promotion:
- must improve MCC on `val_model`,
- must not degrade calibration beyond target,
- must survive full-test evaluation,
- must either reduce compute or increase accuracy enough to justify cost. [arxiv](https://arxiv.org/abs/2601.17237)

That matters because 2025–2026 PEFT is exploding with variants. AuroRA breaks the low-rank bottleneck with a nonlinear middle layer and reports strong gains over LoRA-like baselines.  Collaborative and granular low-rank variants are also emerging.  If your plan does not define promotion rules, it will become a paper museum instead of a training system. [neurips](https://neurips.cc/virtual/2025/poster/120116)

The plan should also add a **resolution policy** grounded in C-RADIOv4’s strengths. One of the most relevant 2026 facts is that C-RADIOv4 remains robust or improves at higher resolutions where DINOv3 begins to degrade.  That should directly shape your strategy: [arxiv](https://arxiv.org/html/2601.17237v1)
- high-resolution training is not just tolerated; it is a real competitive advantage here,
- multi-resolution inference should be selective and intentional,
- and crop strategy should preserve small roadwork cues instead of over-centering generic road texture. [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)

## Concrete missing sections for upgrade_v1.md

If you want the plan to be genuinely more complete, I would add these sections:

### Encoder consumers
State explicitly that the backbone supports:
- classification head,
- feature export for retrieval / mining,
- dense feature export for future error localization. [docs.voxel51](https://docs.voxel51.com/plugins/plugins_ecosystem/cradiov4.html)

### Resolution and cue preservation
State that roadwork cues are often small, off-center, and sparse, so preprocessing must protect them. This is especially justified because C-RADIOv4 is built for strong high-resolution behavior. [arxiv](https://arxiv.org/html/2601.17237v1)

### Sequence-aware data policy
If adjacent dashcam frames exist, define when temporal propagation is allowed and when it is blocked. ROADWork’s use of sequences means the field is already treating temporal context as first-class. [workzonesafety](https://workzonesafety.org/publication/supplemental-material-for-roadwork-a-dataset-and-benchmark-for-learning-to-recognize-observe-analyze-and-drive-through-work-zones/)

### Rare-bucket governance
Add named error buckets tied to ROADWork-like failures:
- signage only,
- cones without active work,
- night lighting artifacts,
- occluded machinery,
- edge-of-frame work zone,
- temporary lane diversion with weak visual evidence. [openaccess.thecvf](https://openaccess.thecvf.com/content/ICCV2025/html/Ghosh_ROADWork_A_Dataset_and_Benchmark_for_Learning_to_Recognize_Observe_ICCV_2025_paper.html)

### Method promotion rules
Define when LoRA, DoRA, AuroRA, or any other PEFT variant can become the new default. [neurips](https://neurips.cc/virtual/2025/poster/120116)

## My updated verdict

So after going deeper: **the plan is good, but still incomplete in a more structural way than just hyperparameters**. It is missing a fuller system view of what a 2026 roadwork classifier should be: not only a well-trained model, but a **resolution-aware, sequence-aware, evidence-aware, dataset-governed vision system** built on a multi-capability backbone. [cs.cmu](https://cs.cmu.edu/~roadwork/)

The highest-value additions are:
- a dense-feature/evidence lane in the architecture, [docs.voxel51](https://docs.voxel51.com/plugins/plugins_ecosystem/cradiov4.html)
- stronger domain workflow from ROADWork, [iccv.thecvf](https://iccv.thecvf.com/virtual/2025/poster/550)
- a resolution policy built around C-RADIOv4’s actual behavior, [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)
- and method promotion rules so the plan stays modern without becoming chaotic. [arxiv](https://arxiv.org/html/2512.24603v1)

If you want, I can now give you the **next exact missing block**: a paste-ready `Addendum v2` section for `upgrade_v1.md` with all these repo-aware additions written in your doc style.

Yes — going deeper into 2026, here is what I think you should add to the plan beyond the earlier list.

The short version is: your plan still needs to become **more opinionated in five areas**: adapter policy, scheduler policy, confidence policy, data-quality workflow, and backbone-specific system design. The 2026 literature is strong enough now that these should not be left as vague “supported options.” [neurips](https://neurips.cc/virtual/2025/poster/120116)

## Add a PEFT ladder

Your plan should no longer describe PEFT as one generic family. In 2026, the methods are separating into clear roles. **AuroRA** is the highest-upside branch because it inserts an adaptive nonlinear layer between the low-rank projections, breaking the core linear bottleneck of LoRA and reporting up to 10.88% gains over prior PEFT methods across CV and NLP while using only a fraction of LoRA’s parameters.  **LoRAM** is the best practical initialization branch because it argues the key factor is update magnitude, not expensive spectral transfer, and it achieves spectral-style gains with a much cheaper construction. [arxiv](https://arxiv.org/abs/2507.06558)

So the plan should add a section like this:
- **Tier 0 baseline:** official LoRA / DoRA branch for compatibility. [developer.nvidia](https://developer.nvidia.com/blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/)
- **Tier 1 promoted branch:** LoRAM-init LoRA for all serious runs. [arxiv](https://arxiv.org/abs/2507.06558)
- **Tier 2 high-upside branch:** AuroRA for max-accuracy experiments. [neurips](https://neurips.cc/virtual/2025/poster/120116)
- **Tier 3 future branch:** more structured variants like granular/collaborative low-rank methods only if Tier 2 stalls. [neurips](https://neurips.cc/virtual/2025/poster/119584)

That makes the plan modern without becoming random. [arxiv](https://arxiv.org/html/2512.24603v1)

## Add a real scheduler doctrine

The plan should make **WSD** more than a named scheduler. The 2026 cooldown analysis shows the final decay phase is a major source of gain, with meaningful differences across cooldown shapes and optimizer settings, and consistent gains from increasing AdamW `beta2` during cooldown.  The paper also reinforces that WSD’s stable phase is what makes flexible checkpoint branching possible. [iclr](https://iclr.cc/virtual/2026/poster/10014035)

So the plan should explicitly add:
- WSD as the default long-run scheduler. [emergentmind](https://www.emergentmind.com/topics/warmup-stable-decay-wsd-pattern)
- **Cooldown as a first-class ablation axis**, not a fixed afterthought. [iclr](https://iclr.cc/virtual/2026/poster/10014035)
- A branchable checkpoint strategy: save checkpoints through the stable phase so multiple cooldown endings can be tried without rerunning the full training budget. [arxiv](https://arxiv.org/pdf/2508.01483.pdf)
- A note that the cooldown phase is where major validation gains often appear, so the run is not “done” before cooldown. [iclr](https://iclr.cc/virtual/2026/poster/10014035)

This matters because it changes how you collect soup candidates and how you budget compute. [emergentmind](https://www.emergentmind.com/topics/model-soups-ema)

## Add a confidence policy

A 2026-quality classifier plan should have a dedicated **confidence policy** section. Standard temperature scaling still remains a powerful post-hoc calibration baseline and reduces ECE without changing the raw classifier.  But newer ViT calibration work also shows that **instance-wise calibration** is becoming practical: Calibration Attention learns a per-instance temperature from the CLS token and can reduce calibration error up to 4x while adding under 0.1% parameters. [arxiv](https://arxiv.org/abs/2508.08547)

That means your plan should explicitly separate:
- **default deployment calibration:** temperature scaling,
- **advanced branch:** instance-wise calibration if post-hoc global TS leaves high residual ECE. [pubs.acs](https://pubs.acs.org/doi/10.1021/acs.jcim.5c00556)

And it should define confidence outputs as first-class artifacts:
- calibrated score,
- uncertainty bucket,
- abstain / review flag for extreme edge cases. [emergentmind](https://www.emergentmind.com/topics/confidence-calibration-in-ai)

This is not extra polish. If you want 99%, confidence-aware thresholding and review routing are part of how you get there in practice. [pubs.acs](https://pubs.acs.org/doi/10.1021/acs.jcim.5c00556)

## Change the TTA section completely

This is one of the biggest 2026 updates. New work in April 2026 shows that **standard TTA often makes classification worse**, not better, because augmented test inputs can create distribution shift relative to training-time inputs.  The degradation is especially tied to augmentation mismatch and normalization behavior, and simply averaging many views does not solve that. [arxiv](https://arxiv.org/html/2604.09697v1)

So your plan should stop framing TTA as a likely free win. Instead, add:
- **Original image always included** in any TTA pool. [arxiv](https://arxiv.org/html/2604.09697v1)
- **Selective TTA only** for low-confidence samples. [arxiv](https://arxiv.org/abs/2006.16705)
- Prefer minimal, semantics-preserving transformations.
- Treat TTA as a confidence-estimation and rescue mechanism, not a blanket default. [emergentmind](https://www.emergentmind.com/topics/test-time-data-augmentation-methods)

This is a real change from older habits. In 2026, “use TTA” is not enough; the plan should explicitly warn that naive TTA can hurt. [arxiv](https://arxiv.org/html/2604.09697v1)

## Add a label-quality and relabeling workflow

Your plan should add a new section on **active label cleaning**, not just hard sample mining. The 2024–2026 work on noisy imbalanced image classification keeps showing that model performance and selection can be badly distorted by label noise, and expert-in-the-loop relabeling outperforms random cleanup by a large margin. [nature](https://www.nature.com/articles/s41467-022-28818-3)

That means your plan should define:
- a review budget per round,
- a ranked relabel queue,
- criteria for “likely wrong label” vs “valid hard sample,”
- retraining after each relabel round,
- and protection against throwing away minority-style true positives. [pubmed.ncbi.nlm.nih](https://pubmed.ncbi.nlm.nih.gov/40207034/)

For your roadwork dataset, this matters a lot because borderline scenes can be both **visually ambiguous and semantically ambiguous**. A weak plan only mines uncertain samples; a strong 2026 plan also distinguishes uncertainty from probable label noise. [sciencedirect](https://www.sciencedirect.com/science/article/pii/S2405959525001481)

## Add a high-resolution doctrine tied to C-RADIOv4

Your plan should become more explicit that **resolution is a strategic axis**, not just an implementation detail. C-RADIOv4’s own 2026 report emphasizes improved any-resolution support and the return of ViTDet mode for dramatically better high-resolution efficiency.  Voxel51’s documentation also emphasizes that windowed attention in ViTDet mode makes high-resolution inference practical in real use. [voxel51](https://voxel51.com/blog/c-radiov4-distilled-vision-foundation-model)

So the plan should add:
- a **resolution ladder** for training and inference,
- rules for when to run full high-resolution inference,
- and when to use ViTDet-style efficient high-res mode for mining or deployment. [arxiv](https://arxiv.org/abs/2601.17237)

For roadwork scenes, this matters because the relevant cues are often tiny and peripheral. The plan should literally say that the preprocessing pipeline is designed to **preserve sparse cues instead of maximizing central object bias**. [iccv.thecvf](https://iccv.thecvf.com/virtual/2025/poster/550)

## Add a domain structure section from ROADWork

ROADWork and its supplemental materials imply a better domain taxonomy than your plan currently has. Work zones are not one homogeneous class; they contain rare signs, arrow boards, staging vehicles, lane guidance devices, and dynamic temporal states. [workzonesafety](https://workzonesafety.org/publication/supplemental-material-for-roadwork-a-dataset-and-benchmark-for-learning-to-recognize-observe-analyze-and-drive-through-work-zones/)

So the plan should add a **roadwork ontology** section for error analysis and dataset governance:
- signage-only roadwork cues,
- cones/barrels without active work,
- workers present but sparse,
- heavy machinery present,
- lane diversion / temporary markings,
- night / rain / glare,
- edge-of-frame partial work zone,
- sequence-consistent work zone vs isolated ambiguous frame. [iccv.thecvf](https://iccv.thecvf.com/virtual/2025/poster/550)

This would make your evaluation much stronger because you stop treating all false positives and false negatives as the same kind of mistake. [cs.cmu](https://cs.cmu.edu/~roadwork/)

## Add a “promotion to default” rule

The plan should explicitly define when a method gets promoted from experiment to default. This is especially necessary now because 2025–2026 PEFT is exploding with alternatives. [neurips](https://neurips.cc/virtual/2025/poster/119584)

A good rule in the plan would be:
- improves MCC on `val_model`,
- survives full test split,
- does not worsen calibration beyond threshold,
- and provides either accuracy gain or meaningful compute reduction. [emergentmind](https://www.emergentmind.com/topics/confidence-calibration-in-ai)

Without this, the document will keep growing, but the actual system will become harder to steer. [neurips](https://neurips.cc/virtual/2025/poster/120116)

## Exact additions I would put into the plan

Here is the cleanest “what to add” list:

- **PEFT method ladder** with LoRAM-init and AuroRA explicitly named. [arxiv](https://arxiv.org/abs/2507.06558)
- **WSD doctrine** with cooldown treated as its own optimization phase. [arxiv](https://arxiv.org/pdf/2508.01483.pdf)
- **Confidence policy** with TS default and instance-wise calibration branch. [arxiv](https://arxiv.org/abs/2508.08547)
- **Selective TTA policy** with explicit warning against naive TTA. [arxiv](https://arxiv.org/abs/2006.16705)
- **Active label cleaning workflow** alongside hard sample mining. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC11981598/)
- **High-resolution / ViTDet policy** tied to C-RADIOv4 strengths. [voxel51](https://voxel51.com/blog/c-radiov4-distilled-vision-foundation-model)
- **Roadwork ontology and failure buckets** derived from ROADWork. [workzonesafety](https://workzonesafety.org/publication/supplemental-material-for-roadwork-a-dataset-and-benchmark-for-learning-to-recognize-observe-analyze-and-drive-through-work-zones/)
- **Method promotion rule** to keep the plan controlled. [emergentmind](https://www.emergentmind.com/topics/confidence-calibration-in-ai)

## Strongest final take

If I say it bluntly: the biggest missing upgrade is not one new adapter or one new scheduler. It is that the plan still behaves like a **training plan**, while the best 2026 version should be a **full decision system plan** — model, confidence, data cleaning, domain buckets, and evidence pathways all working together. [arxiv](https://arxiv.org/abs/2601.17237)

If you want, I can next turn this into a **paste-ready section list for `upgrade_v1.md`** with exact headings and short paragraphs you can insert directly.