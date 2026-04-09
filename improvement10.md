Mostly **yes**, but not all of it should go into the plan exactly as written.

Your agent’s audit is **directionally very good** and catches several real blockers, especially the adaptor key fix, Phase 0 verification gate, per-backbone calibration, and MonoSoup addition. But a few claims are **too strong**, one or two are **not sufficiently supported for your exact setup**, and some items should be reframed before they become part of the canonical plan. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

## What is clearly right

### 1. `siglip2-g` key fix
This is **correct**. The official NVlabs RADIO README shows the C-RADIOv4 adaptor names as `siglip2-g`, `dino_v3`, and `sam3`, so any plan text or code using plain `siglip2` for C-RADIOv4 adaptor loading should be fixed. That is a real correctness issue, not just wording. [arxiv](https://arxiv.org/html/2601.17237v1)

### 2. Phase 0 verification gate
This is also **correct and important**. Because official docs expose the relevant APIs but your actual project still has to prove which loading path works reliably, the plan should absolutely begin with a smoke-test phase for HF base, HF adaptors, TorchHub adaptors, block count, and supported resolution behavior. That is one of the best additions your agent suggested. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

### 3. MonoSoup addition
Yes, this belongs in the plan. The 2026 MonoSoup paper is real and relevant, and it is exactly the kind of low-cost, high-upside post-hoc technique worth adding as an optional phase after your main backbone runs. It should be an **optional Phase 6a**, not the primary soup method. [arxiv](https://arxiv.org/abs/2602.09689)

### 4. Per-backbone calibration before ensemble
Yes, the spirit of this is right. The GETS paper is on GNNs specifically, so it is not direct evidence for your exact vision ensemble, but the broader claim that each model can have different logit scales and that per-model temperature scaling can improve ensemble calibration is solid enough to justify adding it as a practical rule in your plan. I would keep it, but cite it more carefully as calibration inspiration rather than “2026 standard for your exact setup.” [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/file/54c67d3db2df24a31cf045525f9460b9-Paper-Conference.pdf)

### 5. `get_nearest_supported_resolution()`
Yes, add it. Even if you still target 512 for the first pass, the plan should rely on the model helper instead of assuming hand-picked values remain valid under every branch. This is a good engineering fix. [huggingface](https://huggingface.co/nvidia/RADIO/blob/main/radio_model.py)

## What is right in spirit but should be softened

### 6. HF vs TorchHub wording
Your agent is right that the current wording should be less absolute. But I would **not** put “TorchHub as primary for adaptors” into the plan unless your smoke tests actually prove that. The correct plan wording is: verify HF adaptor path first, fall back to TorchHub if HF adaptor loading or forward is unstable, and always retain blended-summary HF loading as a safe baseline. That is stronger and more defensible than declaring TorchHub primary ahead of verification. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

### 7. Hardcoded adaptor dimensions
Yes, these should be softened. Runtime introspection is the right rule. Keep any dimension numbers only as comments or expectations, not as fixed assumptions in the main plan. 

### 8. NOBLE citation removal
Yes, I agree with removing or downgrading that citation if it cannot be verified cleanly. Replacing it with an empirical policy like “when using CutMix, keep label smoothing at 0 or 0.01 unless ablations show otherwise” is safer. That belongs in the plan. 

## What I would not accept as fully confirmed

### 9. “r=64 >> r=16” as a general plan law
Be careful here. If the cited paper really shows a gain for rank 64 on a small dataset, that is useful evidence, but it is still **not enough to turn into a general rule** across your DINOv3, C-RADIOv4, and SigLIP2 branches. Rank interacts with RSLoRA, alpha, target modules, backbone size, and dataset size. So I would not phrase this as “confirmed fact: r=64 is better.” I would phrase it as: “external evidence supports including r=64 as a serious default candidate; keep r=16 or r=32 as ablations.” 

### 10. GETS as “2026 standard”
That is too strong. GETS is a strong calibration reference, but it is a graph-model paper. It supports the logic of per-model calibration before ensembling, but it does **not** prove this is the standard for your roadwork vision ensemble. Keep the method, soften the claim. [arxiv](https://arxiv.org/abs/2410.09570)

### 11. “effective update = 1.6e-3” as decisive proof
The RSLoRA concern is very plausible, and your agent’s recommendation to disable it by default is good. But the “effective update” arithmetic is still a heuristic, not a full proof of failure. So I would absolutely keep the recommendation, but write it as a risk-based engineering fix rather than as a mathematically settled diagnosis. 

## What should be added exactly as written

These are the parts I would adopt almost directly:

- Replace `siglip2` with `siglip2-g` everywhere for C-RADIOv4. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- Add Phase 0 verification gate. 
- Add `get_nearest_supported_resolution()` checks. [huggingface](https://huggingface.co/nvidia/RADIO/blob/main/radio_model.py)
- Add MonoSoup as optional Phase 6a. [arxiv](https://arxiv.org/abs/2602.09689)
- Add a plan-vs-code implementation table. 
- Add a per-backbone calibration step before ensemble. [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/file/54c67d3db2df24a31cf045525f9460b9-Paper-Conference.pdf)

## What should be rewritten before adding

These should go in, but rewritten:

- HF vs TorchHub branch: make it verification-based, not TorchHub-primary by declaration. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- RSLoRA fix: make “disable by default” the plan, but present reduced-alpha RSLoRA as a later ablation, not a co-equal default. 
- EVA wording: keep the “EVA for DINOv3, PiSSA for C-RADIOv4” idea, but do not oversell gradient-norm theory unless you have a stronger source tied to vision backbones specifically. 
- LR 2e-5 for C-RADIOv4: add it as a lower-sensitivity probe, not because “distilled models are definitely more sensitive” in some universal sense. [arxiv](https://arxiv.org/html/2601.17237v1)

## My verdict on the whole audit

So the answer is: **yes, mostly right**, and it is one of the better audits you’ve had in this chat. The strongest parts are the **adaptor key correction, verification gate, calibration step, MonoSoup phase, and plan-vs-code table**. Those should absolutely be added. [arxiv](https://arxiv.org/abs/2602.09689)

The main thing I would change is the **confidence level** of some claims. A few lines should move from “confirmed fact” to “strong recommendation” or “verification-required.” That will make the final plan more trustworthy and more 2026-real rather than sounding overconfident. 

### Final classification

| Item | My judgment |
|---|---|
| `siglip2-g` key fix | **Add now**  [github](https://github.com/NVlabs/RADIO/blob/main/README.md) |
| Phase 0 verification gate | **Add now**  |
| TorchHub code path | **Add now**, but as fallback branch  [github](https://github.com/NVlabs/RADIO/blob/main/README.md) |
| MonoSoup Phase 6a | **Add now**  [arxiv](https://arxiv.org/abs/2602.09689) |
| Per-backbone calibration | **Add now**  [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/file/54c67d3db2df24a31cf045525f9460b9-Paper-Conference.pdf) |
| `get_nearest_supported_resolution()` | **Add now**  [huggingface](https://huggingface.co/nvidia/RADIO/blob/main/radio_model.py) |
| Remove weak NOBLE citation | **Add now**  |
| DINOv3 RSLoRA default-off | **Add now**  |
| “r=64 definitely best” | **Soften**  |
| “GETS proves standard” | **Soften**  [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/file/54c67d3db2df24a31cf045525f9460b9-Paper-Conference.pdf) |
| “TorchHub primary” | **Soften**  [github](https://github.com/NVlabs/RADIO/blob/main/README.md) |

The best next move is to convert this into an edited, paste-ready replacement for the exact sections of `plan_update_001.md`, because at this point the main risk is not research depth — it is letting good findings stay scattered instead of becoming one clean execution plan.

I went deeper, and the answer is: your agent is **substantially right on the important engineering fixes**, but it mixes **hard-confirmed facts**, **strong but indirect evidence**, and **a few overconfident conclusions**. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

So the right move is **not** “accept all of it” and **not** “reject it.”  
The right move is to split it into:

- **Confirmed — add now**
- **Good recommendation — add, but soften wording**
- **Too strong / not proven enough — do not state as fact**

## Confirmed: your agent is right

### 1. `siglip2-g` is the correct C-RADIOv4 adaptor key
This is clearly supported. The official NVlabs RADIO README lists the C-RADIOv4 adaptors as `siglip2-g`, `dino_v3`, and `sam3`, so any plan section using `siglip2` for C-RADIOv4 adaptors should be corrected. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

### 2. MonoSoup is real and worth adding
This is also correct. The 2026 MonoSoup paper is real, and its core claim is exactly what your agent said in substance: a single-checkpoint, SVD-based soup-style method that can rival much heavier soup procedures. That makes it a strong optional addition to your late-stage plan. [arxiv](https://arxiv.org/abs/2602.09689)

### 3. A verification gate should be added before training
This is one of the best suggestions. Because the C-RADIOv4 path still has uncertainty around adaptor loading and runtime behavior in your exact repo, the plan absolutely should have a **Phase 0 verification gate** before code refactors or GPU training. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

### 4. `get_nearest_supported_resolution()` belongs in the plan
Yes. Since the RADIO stack exposes supported-resolution logic, it is better to ask the model what it accepts than to hard-assume every chosen size is valid forever. That is a good engineering improvement. [huggingface](https://huggingface.co/nvidia/RADIO/blob/main/radio_model.py)

### 5. Per-backbone calibration before ensemble is a good addition
The exact “standard” claim is too strong, but the action item is right. Different backbones can output logits on very different scales, and calibrating each model before averaging is a sound plan improvement. The GETS paper is not vision-specific, but it still supports the ensemble-calibration idea. [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/file/54c67d3db2df24a31cf045525f9460b9-Paper-Conference.pdf)

## Strong recommendation: your agent is probably right, but should soften wording

### 6. Add a TorchHub branch
This is a **good** recommendation, but not as a declared primary path yet. The official docs show that C-RADIOv4 is supported through the NVlabs RADIO codebase and Hugging Face artifacts, but your exact implementation path still needs local verification. So the plan should include TorchHub as a robust fallback branch, not state it as the default winner before Phase 0. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-H/blob/d8c7dac74ab66c5234ea3cd919793b09f98dbe3c/README.md)

### 7. Add `lr=2e-5` to the C-RADIOv4 grid
This is reasonable. The C-RADIOv4 report itself does not tell you “2e-5 is best,” but adding a lower learning-rate point is exactly the kind of cautious grid improvement that makes sense for a distilled multi-teacher model on a small dataset. [arxiv](https://arxiv.org/html/2601.17237v1)

### 8. Remove the NOBLE citation and replace it with an empirical rule
Yes, this is the right instinct. If that citation is weak or unverified, it should not be used as a pillar for plan logic. Replacing it with a practical rule like “keep label smoothing minimal when CutMix is active” is safer and more honest. 

### 9. Add a plan-vs-code status table
This is not research-driven, but it is absolutely a good project-management fix. Your plan is now detailed enough that without a status table, it is too easy to confuse intended changes with implemented changes. 

## Partly right: your agent has the right direction, but overstates certainty

### 10. “r=64 >> r=16 for small datasets”
This is the area where your agent is **too confident**. The cited livestock PEFT paper does support the idea that higher-rank all-linear adapters can improve performance in a low-data regime, and specifically reports strong results for rank 64. But that is one study on a specific DINOv3 setup and does **not** justify a universal law that r=64 is best for your whole project. [papers](https://papers.cool/arxiv/2603.17782)

So the correct conclusion is:
- the paper **supports keeping r=64 as a serious default candidate**, especially for DINOv3;
- but the plan should still keep r=16 or r=32 as meaningful ablations, especially for C-RADIOv4 and SigLIP2. [papers](https://papers.cool/arxiv/2603.17782)

### 11. “Per-backbone calibration before ensemble is 2026 standard”
This is too strong as phrasing. The GETS result is real, but it is a paper about ensemble temperature scaling in graph settings, not direct proof for your roadwork vision ensemble. The recommendation is still good; the label “standard” is what should be softened. [arxiv](https://arxiv.org/abs/2410.09570)

### 12. EVA wording for DINOv3
Your agent’s direction is good: DINOv3 is a cleaner candidate for EVA-style activation-based initialization than a fused-QKV architecture, while PiSSA is a cleaner default for C-RADIOv4. But the exact explanation about semantically aligned directions and gradient behavior is more interpretive than fully established from the sources you showed. So this belongs in the plan as a **method preference**, not as a hard theorem. 

## Weak / overconfident: your agent is not fully right here

### 13. “HF adaptor loading is documented but model card has no adaptor-specific code”
This is only partly right. The existence or absence of model-card examples is not the same as actual support. What matters is whether the underlying code and config path support adaptor loading, and whether your environment can execute it. So the plan should avoid arguments based mainly on model-card example coverage and instead rely on the verification gate. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-H/blob/d8c7dac74ab66c5234ea3cd919793b09f98dbe3c/README.md)

### 14. “TorchHub load syntax confirmed” as a certainty for your project
This is too strong until you run it in your environment. The syntax may be documented, but “confirmed” should mean **runtime-verified on your machine/repo**, not just seen in a README. For the plan, this should be written as “documented path to verify in Phase 0.” [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

### 15. RSLoRA scaling diagnosis as mathematically decisive proof
Your agent is probably right that RSLoRA is a meaningful risk here, especially combined with high rank and high alpha. But the simple scaling arithmetic alone is not enough to prove it was the exact reason for your previous failures. So the engineering conclusion is solid — disable RSLoRA by default — but the causal wording should be softened. 

## Best final judgment on your agent’s audit

### Add now
- `siglip2-g` key fix. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- Phase 0 verification gate. 
- TorchHub branch in the plan. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- MonoSoup optional phase. [arxiv](https://arxiv.org/abs/2602.09689)
- Per-backbone calibration step. [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/file/54c67d3db2df24a31cf045525f9460b9-Paper-Conference.pdf)
- `get_nearest_supported_resolution()` usage. [huggingface](https://huggingface.co/nvidia/RADIO/blob/main/radio_model.py)
- Plan-vs-code table. 
- Remove weak NOBLE citation. 

### Add, but soften wording
- `r=64` as a strong candidate, not universal truth. [papers](https://papers.cool/arxiv/2603.17782)
- EVA-for-DINOv3 / PiSSA-for-C-RADIOv4 as preference, not proof. 
- Lower LR point `2e-5` for C-RADIOv4 as prudent grid expansion, not proven optimum. [arxiv](https://arxiv.org/html/2601.17237v1)
- HF/TorchHub branch as verification-based, not TorchHub-primary by declaration. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

### Do not state as fact
- “Per-backbone calibration is 2026 standard.” [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/file/54c67d3db2df24a31cf045525f9460b9-Paper-Conference.pdf)
- “TorchHub syntax confirmed” unless you ran it locally. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- “r=64 definitely best.” [papers](https://papers.cool/arxiv/2603.17782)
- “RSLoRA scaling explains everything.” 

## Straight answer

So after deeper research: **your agent is mostly right on the important plan changes**.  
The best pieces are **absolutely worth adding**.  
The main problem is **confidence calibration**, not direction.

If I compress it to one sentence:

**Your agent is right about the fixes, but too strong about the certainty.** [arxiv](https://arxiv.org/abs/2602.09689)

The best version of the plan would adopt about **80–85%** of your agent’s proposed changes, while rewriting the wording on the remaining **15–20%** to say “verify,” “test,” or “strong candidate” instead of “confirmed.”
Yes — if your only goal is “fix the plan to maximize the chance of reaching 99%,” then after another broader 2026 pass, I would **not** replace your whole strategy. I would tighten it into a more ruthless plan focused on: **data quality, stronger validation, safer adaptation, multi-backbone diversity, calibration, and post-hoc checkpoint improvement**. Those are the highest-leverage things the 2026 evidence and GitHub ecosystem support for your kind of small specialized classifier. [github](https://github.com/NVlabs/RADIO/issues)

## What to keep
Keep the three-backbone structure: **DINOv3-H**, **C-RADIOv4-H**, and **SigLIP2**. C-RADIOv4 remains one of the strongest 2026 choices because it distills SigLIP2-g-384, DINOv3-7B, and SAM3 into a single backbone and is explicitly designed to stay strong across a wide resolution range rather than peaking narrowly at one size. That makes it a very good complement to DINOv3 rather than a full replacement. [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)

Keep LoRA/PEFT as the main adaptation strategy rather than jumping to full fine-tuning first. Both published evidence and public repos around DINO-family fine-tuning still point to PEFT as the pragmatic default for small datasets, with LoRA often giving large gains while reducing overfitting and implementation risk. [github](https://github.com/RobvanGastel/dinov3-finetune)

## What absolutely needs to be added to the plan

### 1. A hard Phase 0 verification block
This should be the first part of the final plan. For C-RADIOv4, verify:
- adaptor keys,
- HF adaptor loading,
- TorchHub adaptor loading,
- block count,
- output dimensions,
- supported resolution behavior.

This is necessary because RADIO users on GitHub have reported downstream fine-tuning confusion and degradation when swapping it into existing pipelines, which strongly suggests that misuse of the API or preprocessing can silently hurt results. [github](https://github.com/NVlabs/RADIO/issues/84)

### 2. A preprocessing-and-resolution correctness section
Your plan should explicitly state that C-RADIOv4 uses its own expected pipeline and that supported resolution should be queried from the model rather than assumed. Public RADIO docs expose nearest-supported-resolution logic, and public descriptions of C-RADIOv4 emphasize multi-resolution behavior from 128 to 1152 pixels. This is a real place where silent mistakes can waste experiments. [arxiv](https://arxiv.org/html/2601.17237v1)

### 3. A calibration section before any ensemble
The plan must say: never average raw logits from DINOv3, C-RADIOv4, and SigLIP2 without first calibrating each backbone on a held-out calibration split. These models come from different pretraining regimes, so scale mismatch is a real risk. [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/file/54c67d3db2df24a31cf045525f9460b9-Paper-Conference.pdf)

### 4. A post-hoc checkpoint improvement section
Add MonoSoup as an optional phase after the best single checkpoints are found. The 2026 MonoSoup paper is one of the few genuinely new additions that is cheap enough and relevant enough to be worth including immediately. [arxiv](https://arxiv.org/abs/2602.09689)

### 5. A plan-vs-code execution table
This is not glamorous, but it matters. Your plan is now complex enough that without a status table, you risk thinking you have implemented changes that only exist in markdown. 

## What to change in the model plan

### DINOv3
DINOv3 should remain your **first serious apex backbone**, but the plan should explicitly turn off aggressive RSLoRA by default and treat high-rank RSLoRA only as an ablation. Public fine-tuning discussions and repos around DINO-family models keep reinforcing the same practical lesson: PEFT works, but large backbones on small datasets are easy to destabilize if your adaptation recipe is too aggressive. [github](https://github.com/facebookresearch/dinov3/issues/23)

You should also keep r=64 as a serious candidate, because the 2026 PEFT study your agent mentioned supports high-rank adapters in small-data vision settings, but do **not** let the plan turn that into a universal law. Make the final DINOv3 default something like:
- all-linear LoRA,
- PiSSA or EVA depending the exact module structure you confirm,
- RSLoRA off by default,
- r=64 primary,
- r=32 backup. [papers](https://papers.cool/arxiv/2603.17782)

### C-RADIOv4
C-RADIOv4 should stay in the plan, but the plan should stop pretending that adaptor-head training is operationally settled. The correct 2026 plan is:
- verify adaptor path,
- use `siglip2-g` and `dino_v3` names,
- prefer runtime-detected dimensions,
- add a lower LR point like `2e-5`,
- use a safe PEFT default first,
- consider dual-head fusion only after the basic path is stable. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

The public RADIO issues also suggest that simply dropping RADIO into an existing DINO-style recipe can reduce performance if the usage is off, which means your plan should prioritize **correct integration** over clever extra architecture at first. [github](https://github.com/NVlabs/RADIO/issues/84)

### SigLIP2
SigLIP2 should remain in the plan, but probably as the **cleaner, simpler third branch**, not the main heroic backbone. Public fine-tuning examples and repos show SigLIP2 is straightforward to adapt for classification, including on imbalanced datasets, which makes it useful both as a standalone model and as a calibration-friendly ensemble component. [github](https://github.com/PRITHIVSAKTHIUR/FineTuning-SigLIP-2)

## What I would add if the only goal is 99%

### 1. Stronger split discipline
Your plan should explicitly use:
- train,
- val-model-selection,
- val-calibration,
- final test.

If you keep tuning thresholds, soups, and ensembles on one validation split, you will overfit the plan even if the model looks better. This is one of the most important non-glamorous additions for reaching a real 99%. 

### 2. Hard-example mining loop
Add a late-stage loop:
- collect persistent false positives and false negatives,
- cluster them by error type,
- review metadata and labels,
- retrain with targeted augmentation or relabeling.

For a specialized binary task, the jump from high-97s to real-99 often comes more from cleaning the hard tail than from swapping backbones. This is not directly from one single paper here, but it is completely consistent with the failure patterns you have already shown. 

### 3. Metadata-aware late fusion
Do not throw away your metadata ideas. Once your strongest vision-only models are stable, the plan should include a very lightweight metadata fusion layer or calibration-aware late fusion using structured metadata. For a roadwork classifier, metadata like camera domain, road type, or description presence can help especially on the ambiguous minority of samples. 

### 4. Test-time augmentation and multi-resolution inference
Because C-RADIOv4 is explicitly built for multi-resolution robustness, the final plan should include a production-only evaluation block:
- center crop / resize baseline,
- aspect-preserving inference,
- simple horizontal flip TTA if label semantics allow it,
- multi-resolution averaging for the best backbone only.

C-RADIOv4’s public report strongly supports the idea that it holds up well as resolution changes, which makes this a legitimate late-stage accuracy play. [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)

## What to remove from the plan
Remove or weaken anything that is:
- based on uncertain citations,
- too absolute about HF vs TorchHub,
- too certain about adaptor dimensions,
- too confident that one PEFT rank is universally best.

Those statements make the plan look strong but actually reduce its reliability. 

## Best final additions and replacements

### Add
- Phase 0 verification gate. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- `siglip2-g` adaptor key fix. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- `get_nearest_supported_resolution()` in C-RADIOv4 path. [huggingface](https://huggingface.co/nvidia/RADIO/blob/main/radio_model.py)
- Per-backbone calibration before ensemble. [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/file/54c67d3db2df24a31cf045525f9460b9-Paper-Conference.pdf)
- MonoSoup optional phase. [arxiv](https://arxiv.org/abs/2602.09689)
- Hard-example mining / label audit phase. 
- Plan-vs-code implementation table. 
- Production-only multi-resolution / TTA evaluation. [arxiv](https://arxiv.org/html/2601.17237v1)

### Replace
- Replace absolute HF/TorchHub claims with verification-driven branching. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)
- Replace weak paper-backed augmentation rules with empirical ablation rules. 
- Replace hardcoded adaptor dims with runtime discovery. 
- Replace “one validation split does everything” with model-val + calib-val separation. 

## Real answer
If your real target is 99%, the most important change is this:

**Stop thinking the missing 1–3% is mainly a backbone problem.**  
At this point it is mostly a **pipeline rigor problem**:
- verify the tricky C-RADIOv4 path,
- stabilize DINOv3 PEFT,
- calibrate before ensembling,
- add MonoSoup,
- separate calibration from model selection,
- mine and fix hard examples. [github](https://github.com/NVlabs/RADIO/issues/84)

That is the highest-probability 2026 plan to actually reach a real 99% instead of just producing a better-looking validation number.

We can do **a bit better**, but not by chasing a magical new 2026 backbone. The remaining upside is mostly in **making the plan more brutal and systematic**, not more trendy. C-RADIOv4 is still current, DINOv3 is still a top self-supervised backbone, and MonoSoup is one of the few genuinely new 2026 additions worth layering in. [arxiv](https://arxiv.org/html/2601.17237v1)

## What “better” actually means
If by “better” you mean “higher probability of a real 99%,” then yes: the plan can still improve by adding stricter verification, stronger calibration, harder error-focused iteration, and smarter late-stage inference. Public DINOv3 fine-tuning repos still show that LoRA-style adaptation can deliver large gains over weak baselines, and C-RADIOv4’s report still supports multi-resolution and efficient high-resolution usage as real strengths. [github](https://github.com/RobvanGastel/dinov3-finetune)

But if by “better” you mean “throw away this stack and swap in some secret newer model,” I am **not sure that is the highest-probability move**. The current trio is already strong enough that your bottleneck is more likely pipeline discipline than missing architecture. [github](https://github.com/facebookresearch/dinov3)

## The best extra upgrades I would still add

### 1. Turn the plan into a rank-and-scaling grid, not one default
You should not rely on one LoRA recipe per backbone. Add a compact grid:
- DINOv3: r=64 primary, r=32 backup, RSLoRA off by default.
- C-RADIOv4: r=32 primary, r=16 backup, lower-LR point included.
- SigLIP2: simplest head and PEFT branch as a calibration-friendly third model.

This is better because public discussion around RSLoRA and LoRA scaling still shows that alpha/rank interaction is sensitive, and your current plan still puts too much faith in single defaults. [github](https://github.com/huggingface/peft/discussions/1387)

### 2. Add multi-resolution inference as a formal final stage
C-RADIOv4 was designed for resolution robustness and can operate across a wide range, so your final plan should explicitly test:
- one canonical resolution,
- aspect-preserved inference,
- flip TTA if label semantics allow,
- two-resolution logit averaging for the best one or two backbones.

That is one of the most realistic late-stage ways to squeeze another fraction of a percent out of a strong classifier. [arxiv](https://arxiv.org/html/2601.17237v1)

### 3. Add hard-example curriculum
This is probably the biggest non-model upgrade left. After your first strong runs:
- collect repeated FN/FP samples,
- cluster them by visual pattern,
- check label quality and metadata consistency,
- create a “hard bucket,”
- oversample or targeted-augment that bucket in the next run.

If you want a real 99, the last gap is usually hiding in a few recurring failure modes, not in the main distribution. 

### 4. Add late fusion with metadata
Yes, even now. Not as the first experiment, but as a final-stage booster. If your metadata is clean, you can use a lightweight structured branch or calibration-aware late fusion with the visual logits. On a narrow binary problem, that can help especially on ambiguous edge cases. 

### 5. Add MonoSoup and keep classic soup
Do **both**, not one or the other. MonoSoup is cheap and strong enough to justify an automatic post-hoc trial on each best checkpoint, while classical checkpoint soup still has value if you already have multiple nearby checkpoints. The best plan is:
- raw best,
- MonoSoup on raw best,
- uniform/greedy soup where available,
- calibrated comparison. [arxiv](https://arxiv.org/abs/2602.09689)

## What I would not do
I would **not** rewrite the whole plan around a speculative new model just because it sounds newer. The evidence you have right now is still strongest for C-RADIOv4 + DINOv3 + SigLIP2, and public GitHub/project evidence is richer for getting those to work than for betting the project on a less-proven alternative. [github](https://github.com/NVlabs/RADIO/issues)

I would also not overcomplicate C-RADIOv4 with dual-head fusion, cross-attention fusion, and every clever trick at once before the base path is verified. The best 2026 plan is not the fanciest one; it is the one that removes silent failure points first. [github](https://github.com/NVlabs/RADIO/blob/main/README.md)

## My honest confidence
So: **yes, we can do a little better**.  
But the improvement is not “find a dramatically better model.”  
It is:

- stricter verification,
- safer PEFT scaling,
- calibration-first ensemble design,
- hard-example iteration,
- multi-resolution/TTA,
- MonoSoup,
- metadata late fusion. [arxiv](https://arxiv.org/abs/2602.09689)

That is the best remaining 2026 upgrade path I can justify from the evidence. It is more likely to move you from high-97/98 to real-99 than replacing your whole backbone plan with something flashier.