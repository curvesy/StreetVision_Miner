Now I have the full picture. Here is the complete, clear answer.

***

## First — you are right about DINOv3 and dual

You were correct. C-RADIOv4 has **THREE** teachers inside it, not two: 

```
C-RADIOv4-H (ONE model, ~631M params)
  ├── distilled from SigLIP2-g-384  → language-vision alignment
  ├── distilled from DINOv3-7B      → spatial/dense features  ✓ (you were right)
  └── distilled from SAM3           → segmentation features
```

And `dual` mode gives you **both** SigLIP2 + DINOv3 summary tokens combined — that is definitively the richest signal for classification.  You are right to stick with dual.

***

## Now the big question: what is the correct run order?

Here it is as a **simple decision tree**, step by step:

### Step 1 — Proof run (run once, cheap)
```bash
python train.py experiment=a6000_natix_proof
```
**Purpose:** Does the code run end to end without crashing? 4 epochs only. Takes ~30 min. If it crashes, fix it. If it finishes, move on. 

***

### Step 2 — LR grid (3 runs in parallel or in sequence)
```bash
python train.py experiment=a6000_lr_5e5_r64
python train.py experiment=a6000_lr_1e4_r64
python train.py experiment=a6000_lr_2e4_r64
```
**Purpose:** Find which learning rate gives the best MCC. These are shorter runs to find the winner. Compare the 3 MCC scores. Pick the winner LR. 

***

### Step 3 — Full baseline with the winning LR
```bash
python train.py experiment=a6000_natix_baseline
```
(or edit baseline to use your winning LR first)

This is the **real r64 dual** run — 60 epochs Stage 1 + 20 epochs Stage 2. This gives you your **best single-model score.** 

***

### Step 4 — Ablations (optional, run after Step 3)
Only run these if you want to confirm r64 is better than alternatives:
```bash
python train.py experiment=a6000_natix_baseline_r32   # is r32 as good?
python train.py experiment=a6000_dora_r32             # is DoRA better?
```

***

### Step 5 — `cradiov4h_dual_lora_r64_pissa_lpft_wsd` — the master config

This is **NOT a separate experiment to run**. It is the **parent/template** that all your `a6000_*` configs inherit from.  Think of it like a recipe card — you never eat the recipe card, you cook the actual dish.

The only time you directly touch `cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml` is if you want to **change something for ALL experiments at once** — for example, change the LoRA rank, change the loss function, or change the head architecture. Everything you change there automatically applies to all child configs.

***

## The complete picture in one diagram

```
cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml   ← MASTER RECIPE (never run directly)
              │
              ▼
    a6000_natix_baseline  ← inherits everything, adds correct paths
              │
    ┌─────────┼──────────────────────┐
    ▼         ▼                      ▼
  proof    lr_5e5 / lr_1e4 / lr_2e4  r32 / dora / siglip2
  (test)   (find best LR)            (optional ablations)
              │
              ▼
    Take winning LR → run full baseline → BEST SINGLE MODEL
              │
              ▼
         model soup (top-k checkpoints averaged)
              │
              ▼
         FINAL SCORE ✓
```

***

## Simple answer to "can I just run r64 for start?"

**Yes — exactly this:**
1. Run `proof` once to confirm no crashes
2. Run the 3 LR experiments to pick the best LR
3. Run `baseline` (full 60+20 epochs) with the best LR
4. That is your best model

Everything else (r32, dora, siglip2) is optional comparison work. The master config `cradiov4h_dual_lora_r64_pissa_lpft_wsd` just sits in the background powering all of them automatically — you never run it directly.

Now I have deep, thorough 2026 research. Let me write the full answer.

***

## The complete answer: what is the absolute best you can do in 2026

Here is everything, organized from **"do this first" to "do this last"**, based entirely on what the 2026 research actually says — not opinion.

***

## Part 1 — Your current setup is already very strong

Your config `cradiov4h_dual_lora_r64_pissa_lpft_wsd` is built on a genuinely excellent foundation:

- **C-RADIOv4-H** is the best single vision backbone available right now — it unifies SigLIP2, DINOv3, and SAM3 into one model and reaches **83.09% zero-shot ImageNet** , which no prior RADIO version matched
- **Dual feature mode** is the right call — it gives you both the DINOv3 and SigLIP2 summary tokens combined , which is definitively richer than either alone
- **PiSSA init** is better than random LoRA init because it starts adapters from the principal singular vectors of the weight matrix — meaning you are already in the high-signal subspace on epoch 1
- **LPFT (linear probe then fine-tune)** is research-confirmed: the two-stage approach consistently beats fine-tuning alone on both in-distribution AND out-of-distribution data because LP gives the head a strong starting norm before the backbone adapters activate 
- **WSD scheduler** is the right choice over cosine — empirically outperforms cosine for the same compute, and critically lets you branch from any stable-phase checkpoint without committing to a fixed epoch count 

**Bottom line: your base recipe is correct. The question is what to add on top.**

***

## Part 2 — The one upgrade with the clearest evidence: DoRA at r32

The 2026 research on DoRA vs LoRA is now settled: 

> **DoRA with half the rank (r=32) matches or beats LoRA at full rank (r=64)**

This is the key finding. DoRA decomposes weight updates into **magnitude** (how much to change) and **direction** (which way to change) separately, while LoRA conflates both into one matrix. The result: DoRA at r=32 uses **half the VRAM** of LoRA at r=64 and gets equal or better accuracy. 

Your `a6000_dora_r32` config exists exactly to test this. **Run it.** If it beats your r64 baseline MCC, switch everything to DoRA r32.

***

## Part 3 — TTA: be careful, 2026 research says it can hurt

This is the biggest surprise from 2026 research. A systematic study published April 2026 found: 

> **"TTA with standard augmentation pipelines consistently degrades accuracy relative to single-pass inference, with drops as severe as 31.6 percentage points"**

The reason: your training augmentation (RandomCrop, Flip, ColorJitter) creates label-preserving variations — but applying those same transforms at test time on a model that already learned rotation/flip invariance causes **prediction averaging over conflicting signal**. For dashcam binary classification (roadwork vs not), flipping or cropping could move the roadwork signs out of frame entirely.

**Recommendation: do NOT add TTA to your final inference pipeline unless you test it carefully on your val set first and confirm it actually improves MCC.**

***

## Part 4 — Model soup: do greedy, not uniform

The February 2026 "Model soups need only one ingredient" paper  confirmed:

- **Greedy soup** (add checkpoint only if it improves val MCC) is better than uniform soup
- There is now a **MonoSoup** method that achieves multi-checkpoint soup quality from a **single checkpoint** — zero extra cost
- Your config already uses `greedy_soup: true, top_k: 8` which is exactly right

The key insight from 2026: geometric alignment between checkpoint updates predicts soup quality better than individual checkpoint accuracy. So your best-k greedy strategy is the correct approach.

***

## Part 5 — Calibration + threshold tuning: the free +MCC gain

After training is done, **two post-training steps** give you free accuracy:

**Step 1 — Temperature scaling on `val_calib`:** 
Your model's raw logits are almost certainly overconfident. Temperature scaling fits a single scalar `T` on the calibration split that makes probabilities match reality. This is confirmed by the January 2026 large-scale calibration study to be the most reliable post-hoc method. You already have a `val_calib` split of 250 images — use it.

**Step 2 — MCC-optimal threshold sweep:**
The default threshold of 0.5 is almost never the MCC-optimal threshold, especially with your 80/20 class imbalance. After calibration, sweep thresholds from 0.1 to 0.9 on `val_calib` and pick the one that maximizes MCC. This alone can add +0.02 to +0.05 MCC with zero retraining. 

***

## Part 6 — The full run order, updated with all of the above

```
STEP 1: proof run (4 epochs)
   → confirm no crashes

STEP 2: LR grid (3 runs)
   → lr_5e5 / lr_1e4 / lr_2e4
   → pick best MCC winner

STEP 3: full r64 baseline (60+20 epochs)
   → your main model, best LR from Step 2

STEP 4: dora_r32 (same epochs)
   → does DoRA r32 beat LoRA r64 MCC?
   → if YES → switch to DoRA for everything

STEP 5: greedy model soup (top-k=8)
   → done automatically by your config

STEP 6: post-training calibration
   → temperature scale on val_calib
   → MCC threshold sweep on val_calib
   → apply best T and threshold to test set

STEP 7: report final test MCC
```

***

## Part 7 — What NOT to do (2026 evidence says skip these)

| Thing | Why skip |
|---|---|
| TTA (test-time augmentation) | April 2026 study shows it consistently hurts binary classifiers  |
| SigLIP2-only mode | Dual gives more features — single stream is strictly less information  |
| r32 plain LoRA | DoRA r32 dominates it — no reason to run r32 plain LoRA if you're already testing DoRA r32  |
| torch.compile with PEFT | Known crash with flash attention + LoRA — already correctly disabled in your configs |
| Uniform soup | Greedy soup consistently matches or beats it for your use case  |

***

## Summary in one sentence

**Run proof → LR grid → full r64 baseline → DoRA r32 → greedy soup → temperature calibration → MCC threshold sweep.** That is the complete 2026 state-of-the-art pipeline for your project, fully backed by published research this year.

Now I have everything I need. Here is the complete, definitive answer.

***

## The answer in one sentence first

**You never run `cradiov4h_dual_lora_r64_pissa_lpft_wsd` directly on the rental machine. You always run an `a6000_*` config. The master config only runs if you are on a local machine with a `runs_v1` folder, or if you want to test the pure recipe with no paths.** 

***

## Why — the exact difference (read from your real files)

Here is what each file actually says:

**`cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml`** :
```yaml
run:
  output_root: runs_v1       ← writes to ./runs_v1 (relative, local only)
```

**`a6000_natix_baseline.yaml`** :
```yaml
inherits: cradiov4h_dual_lora_r64_pissa_lpft_wsd   ← copies everything above
run:
  output_root: $HOME/runs/roadwork_v1   ← overwrites to correct rental path
data:
  manifest_path: $HOME/data/natix/manifest.jsonl   ← adds your real data path
```

That `$HOME` is the only reason the `a6000_` configs exist. Every single setting — model, peft, train schedule, calibration, TTA — is **identical** between the master and the baseline. The baseline just adds the correct rental machine paths on top.

***

## The complete CLI command guide — every command you will ever need

Your CLI is called `roadwork-v1` and is installed via `pyproject.toml` . Every command follows this exact pattern:

```
roadwork-v1 <subcommand> --config <path-to-yaml>
```

### Phase 0 — Before you start (run once, no GPU needed)

```bash
# Check your config parses correctly — catches typos before you waste GPU time
roadwork-v1 config-check \
  --config conf/experiments/a6000_natix_proof.yaml

# Check your GPU stack (CUDA, torch, PEFT versions)
roadwork-v1 preflight

# Validate your dataset is readable
roadwork-v1 validate-data \
  --config conf/experiments/a6000_natix_proof.yaml
```

***

### Phase 1 — Proof run (your very first GPU run)

```bash
# Run the full proof pipeline: LP → Stage1 (4 epochs only) → eval → soup
roadwork-v1 train \
  --config conf/experiments/a6000_natix_proof.yaml
```

**What `train` does internally**  — it runs ALL of these in sequence automatically:
1. `lp` — Linear Probe: trains only the head for a few epochs, backbone frozen
2. `stage1` — LoRA adapters ON, backbone still frozen, 4 epochs (proof) or 60 epochs (full)
3. `stage2` — Last N backbone blocks unfrozen, fine-tune everything together, 20 epochs
4. `eval` — runs MCC, AUROC, calibration on your val set
5. greedy soup — automatically averages your best-k checkpoints

If you want to run each phase **separately** (useful if a phase crashes and you want to resume):

```bash
# Run only linear probe
roadwork-v1 lp --config conf/experiments/a6000_natix_baseline.yaml

# Run only stage 1 (after lp is done)
roadwork-v1 stage1 --config conf/experiments/a6000_natix_baseline.yaml

# Run only stage 2 (after stage1 is done)
roadwork-v1 stage2 --config conf/experiments/a6000_natix_baseline.yaml

# Run only evaluation
roadwork-v1 eval --config conf/experiments/a6000_natix_baseline.yaml
```

***

### Phase 2 — LR grid (3 runs, find best LR)

Run these one at a time or in parallel if you have multiple GPUs:

```bash
roadwork-v1 train --config conf/experiments/a6000_lr_5e5_r64.yaml
roadwork-v1 train --config conf/experiments/a6000_lr_1e4_r64.yaml
roadwork-v1 train --config conf/experiments/a6000_lr_2e4_r64.yaml
```

Compare the MCC scores. Pick the winner.

***

### Phase 3 — Full baseline with best LR

```bash
roadwork-v1 train --config conf/experiments/a6000_natix_baseline.yaml
```

This is the **big run** — 60 epochs Stage1 + 20 epochs Stage2. Takes many hours. This gives your best single model.

***

### Phase 4 — Ablations (optional, after baseline)

```bash
# Test if DoRA r32 beats LoRA r64
roadwork-v1 train --config conf/experiments/a6000_dora_r32.yaml

# Test if r32 plain LoRA is just as good as r64
roadwork-v1 train --config conf/experiments/a6000_natix_baseline_r32.yaml
```

***

### Phase 5 — Export for production

```bash
# Export the best soup checkpoint to a deployable format
roadwork-v1 export \
  --config conf/experiments/a6000_natix_baseline.yaml \
  --export-dir $HOME/exports/roadwork_v1_final

# Validate the export works
roadwork-v1 validate-export \
  --export-dir $HOME/exports/roadwork_v1_final

# Test it on a real image
roadwork-v1 predict-export \
  --export-dir $HOME/exports/roadwork_v1_final \
  --image /path/to/test_image.jpg
```

***

## The full run order as one clean script

```bash
# ── SETUP ──────────────────────────────────────────────
roadwork-v1 config-check --config conf/experiments/a6000_natix_proof.yaml
roadwork-v1 preflight
roadwork-v1 validate-data --config conf/experiments/a6000_natix_proof.yaml

# ── PROOF (cheap, ~30 min) ─────────────────────────────
roadwork-v1 train --config conf/experiments/a6000_natix_proof.yaml

# ── LR GRID (find best LR) ────────────────────────────
roadwork-v1 train --config conf/experiments/a6000_lr_5e5_r64.yaml
roadwork-v1 train --config conf/experiments/a6000_lr_1e4_r64.yaml
roadwork-v1 train --config conf/experiments/a6000_lr_2e4_r64.yaml
# → compare MCC, pick best LR, update a6000_natix_baseline.yaml if needed

# ── FULL BASELINE (main run, many hours) ──────────────
roadwork-v1 train --config conf/experiments/a6000_natix_baseline.yaml

# ── ABLATIONS (optional) ──────────────────────────────
roadwork-v1 train --config conf/experiments/a6000_dora_r32.yaml

# ── EXPORT ────────────────────────────────────────────
roadwork-v1 export \
  --config conf/experiments/a6000_natix_baseline.yaml \
  --export-dir $HOME/exports/roadwork_v1_final
roadwork-v1 validate-export --export-dir $HOME/exports/roadwork_v1_final
```

***

## When does `cradiov4h_dual_lora_r64_pissa_lpft_wsd` run?

**Never directly** on the rental machine. It runs **indirectly** — every time you run any `a6000_*` command, Python reads the master config first (because of `inherits:`), then applies the `a6000_*` overrides on top of it. So the master config is always active, just never called by name. 

Think of it like this: the master config is the engine inside the car. The `a6000_*` configs are the car. You always drive the car, never just the engine.

pgrade to PyTorch 2.11 (released March 2026) for up to 600x performance gains in AI operations and FlexAttention with FlashAttention-4 backend on Hopper/Blackwell GPUs, delivering 1.2×–3.2× speedups over prior implementations; this directly optimizes your fine-tuning project's speed on rental H100 GPUs with minimal config changes like setting BACKEND='FLASH'.
Enable activation/gradient checkpointing in PyTorch (torch.utils.checkpoint) to reduce activation memory by 50-70% at ~33% extra compute cost, allowing larger models or batch sizes on rental GPUs; ideal for your project to fit bigger configs without OOM errors by trading compute for memory savings during training.
On Hopper/Blackwell rental GPUs, configure FlexAttention's FlashAttention-4 backend by setting BACKEND='FLASH' in a recent PyTorch nightly with updated FlashAttention install; this yields 1.2×–3.2× speedups on compute-bound attention workloads, making your attention-based fine-tuning pro-level efficient in 2026 CLI setups.


Optimize LoRA config by starting with rank=16 and alpha=32 as 2026 best practice defaults, since alpha scales LoRA updates by alpha/rank for consistent comparison across ranks; higher rank boosts capacity to capture nuances while low alpha risks underfitting, directly improving your fine-tuning efficiency on rental GPUs without extensive searches.
Use Cleanlab for automated label cleaning to boost dataset accuracy by 3.4–62.9% after cycles, addressing label noise that hurts model performance; integrate via open-source framework on your datasets before training, a key 2025-2026 step to make your project more pro by fixing data issues effortlessly.
For Vast.ai CLI on rental GPUs, run `vastai search instances --filter gpu_name:H100 --on-demand` to find H100 offers, then `vastai rent <id>` to start, SSH in, and verify with `nvidia-smi`; this cleaner workflow ensures reliable, low-cost pro setups like RTX 4090 at $0.29/hr, optimizing your project's GPU usage in 2026.





Upgrade to PEFT's orthogonal LoRA weight initialization by setting init_lora_weights='orthogonal' in LoraConfig, as the 2025 release improves performance over default Kaiming-uniform, enabling better fine-tuning efficiency on rental GPUs with minimal config changes for your 2026 project.
Switch to PiSSA initialization with init_lora_weights='pissa' for LoRA adapters, which uses principal singular values and vectors via SVD for faster convergence, superior performance, and reduced quantization error in QLoRA, directly optimizing your GPU fine-tuning steps without major overhauls.
Adopt C-RADIOv4 models like -SO400M (412M params) or -H (631M) from the January 2026 tech report, trained with SigLIP2, DINOv3, and SAM3 teachers for improved metrics, any-resolution support, and ViTDet efficiency at high-res, replacing older vision backbones in your project for pro 2026 performance.


For pro 2026 rental GPU setups, Runpod offers instant deployment of high-end H100 SXM, H100 NVL, and A100 GPUs optimized for memory-intensive LLM training and distributed inference, providing scalable cloud nodes with per-second billing and real-time monitoring to efficiently handle your fine-tuning project without long-term commitments.
Vast.ai delivers top value in 2026 with A100 SXM at $0.67/hr and 30-50% cheaper pricing than Runpod across top 20 GPUs for foundation model training, making it the best budget option to reduce costs in your project while maintaining reliable performance on par with pricier H100 rentals.
Runpod stands out among top 12 cloud GPU providers in 2026 with per-second billing, real-time GPU monitoring, and wide selection including H100, A100, MI300X, and H200 for everything from small models to massive transformer training, ideal for budget-conscious, flexible AI workloads in your rental GPU project.

Use Pruna with torch.compile on rental GPUs to slash LoRA swapping times and eliminate recompilation warmups during adapter switches, as it provides portable compilation and efficient caching for Diffusers models, directly optimizing your project's inference and fine-tuning workflow in 2026 without config overhauls.
Replace standard LoRA initialization with ConsNoTrainLoRA's data-driven weight initialization using constraints for low-rank adapters, as it outperforms random init by leveraging foundation model knowledge, speeding up convergence and improving fine-tuning efficiency on rental GPUs for your pro 2026 project.
Adopt SC-LoRA from late 2025, which applies subspace constraints to vanilla LoRA for faster convergence and reduced knowledge forgetting, balancing efficient fine-tuning with preservation better than standard methods, ideal to upgrade your project's PEFT config on limited rental GPU resources.
# Deep audit of `docs/upgrade_v1_canonical.md`
## Executive summary
The canonical document is directionally strong, but it currently mixes three different things in one place: proven repo behavior, forward-looking 2026 experiments, and speculative defaults that are not yet validated in the current codebase. The biggest practical issue is not that the document is empty or wrong overall; it is that several sections sound final while the actual repo still implements a different training/config stack, different defaults, and a narrower set of proven runtime paths.

The most important mismatch is between the v1 spec and the live old package defaults: `base.py` still defaults to `torch_compile=True`, `llrd_decay=0.85`, `asl_gamma_pos=1.0`, `loss_type="focal"`, `lora_r=8`, `lora_alpha=16`, and `soup_strategy="greedy"`, while the canonical doc says some of these are risky, outdated, or non-canonical for the intended 2026 C-RADIOv4-first path. That means the document is acting like a release-grade source of truth, but the executable source of truth still lives elsewhere, and in several cases it disagrees.

The best move for the project is not to keep adding more “best 2026” ideas into the document; it is to split every recommendation into one of three labels: **proven now**, **safe default now**, and **research lane**. Until that separation exists, the document will keep encouraging premature complexity, especially in PEFT variants, calibration methods, soup methods, and deployment branches that are not yet proven end-to-end in your repository.[1][2]
## Main problems
### Canonical doc overstates certainty
The document explicitly calls itself the canonical implementation plan and says future agents should follow it, but much of it is still a research roadmap rather than a hardened build contract. For example, it mandates `jsonargparse + Pydantic v2`, a new `src/` package, `uv`, pinned C-RADIO HF revision, WSD-first Stage 1, and a large experiment ladder, none of which are reflected in the current old package architecture shown in `base.py` and `experiments.py`.

That is dangerous because it makes implementation teams treat aspirational choices as settled operational truth. A cleaner 2026-style engineering spec should separate: **repo facts**, **migration targets**, **must-pass gates**, and **optional ablations**.[1][2]
### “Proven” and “not proven” are mixed together
Some claims in the doc are backed by live repo behavior, such as compile risk, LoRA target correctness, stage isolation, and the need to fail on empty LoRA optimizer groups. But other sections promote branches like GraLoRA, DeLoRA, AuroRA, LoRAM-style init, CalAttn, StableTTA, MonoSoup, Spectral Surgery, and multiple export backends before the repo has even completed the basic v1 package migration and end-to-end checkpoint/export roundtrip on the new stack.[2]

That creates planning debt: the document looks “deep,” but it is not prioritizing the shortest path to a reproducible strong baseline. In 2026, the stronger pattern is to keep the production baseline narrow and move advanced PEFT/optimizer/calibration ideas into an explicit experiment lane with hard promotion gates, which PEFT’s own docs also encourage by making advanced initializers and methods optional rather than default assumptions.[1][3][2]
### Current file names and recommendations are internally inconsistent
The canonical doc itself flags invalid historical public names like `dual_blend` and `siglip_summary` and says only `dual`, `siglip2`, and `blended` are valid public feature modes. But the project still has many legacy experiment names like `cradiov4h_apex`, `cradiov4h_apex_lpft_wsd`, `cradiov4h_proof`, and other names that do not map cleanly to the canonical naming grammar the doc proposes for v1.

This is not a cosmetic issue; naming inconsistencies make experiment provenance, checkpoint comparison, and registry cleanup harder. The canonical doc should impose a strict naming schema and then explicitly mark old names as legacy aliases rather than leaving both systems alive at once.
## Specific bugs and misses in the canonical doc
### The dependency policy is too aggressive and partly non-verifiable
The doc says “Target 2.11 after C-RADIO smoke validation” for PyTorch and “Transformers v5.5 after HF C-RADIO load and PEFT roundtrip validation,” while also saying to use the newest version that passes smoke. That is not a pinned compatibility matrix; it is a moving target disguised as policy.

A production-ready 2026 spec should list an exact tested tuple such as Python / torch / torchvision / transformers / peft / accelerate / CUDA, then a separate “upgrade watchlist” for future bumps.[1146] Right now, the doc tells you both to pin and not really pin.[2]
### The PEFT section is too wide for a canonical build spec
The canonical doc’s PEFT policy is thoughtful, but it includes too many branches for a first production-quality migration: LoRA, GraLoRA, DeLoRA, AuroRA, DoRA, RSLoRA, LoRAM-style init, EVA redistribution, LoRA-FA, QAT-LoRA, CoLoRA watchlist, and more. This breadth belongs in a research backlog, not in the core canonical build spec.[1][2]

PEFT documentation and package references support advanced methods and initializers, but they do not imply you should expose them all as day-one project branches. Your cleaner path is to keep only: **baseline LoRA**, **one alternate init**, **one alternate method**, and **one RSLoRA ablation** until export and resume are fully stable.[2][3][1]
### The doc is stronger on ideas than on exact CLI/run contracts
You asked especially about cleaner rental-GPU operation and CLI discipline. The canonical file gives high-level commands and repository layout, but it does not give a complete operator runbook for preflight, smoke, proof, stage1, stage2, export, and failure triage. That is a major miss because the project’s risk is operational correctness, not lack of research imagination.

A serious 2026 canonical spec should include exact commands for: environment sync, import smoke, model load smoke, PEFT injection smoke, one-batch backward, checkpoint reload, LP run, Stage 1 run, evaluation, export, and predictor roundtrip. Without that, a rental GPU session will still turn into ad hoc debugging.[1910][1914]
### It does not clearly demote old `experiments.py`
The document says not to keep expanding the old package and to build `roadwork_classifier_v1` in parallel. But it does not explicitly say whether `roadwork_classifier/config/experiments.py` remains the operational launcher during migration, or whether all new work must immediately move to YAML configs under `conf/`.

That ambiguity matters because today the real runnable recipes are still in `experiments.py`. So the doc should state a hard migration rule such as: “old registry is frozen except for safety fixes; all new experiments must be YAML-only.”
### The calibration section is too ambitious for an early baseline
The doc correctly places temperature scaling as the minimum baseline and says enhanced/domain-aware/CalAttn must fall back if they worsen ECE or reward. That part is good. The problem is that the surrounding doc still treats a large calibration zoo as part of the main canonical roadmap before the repository has a simplified export/predictor contract on the new stack.

A better order is: temperature scaling only, threshold on `val_calib`, export, predictor roundtrip, delayed-label drift logging; then only after that add Venn-Abers, domain-aware calibration, or CalAttn. Otherwise calibration complexity can mask plain data-split or score-distribution problems.
## Specific bugs and weak points in live code relative to the doc
### `torch_compile=True` in `base.py` is still the wrong default
`TrainConfig` still defaults `torch_compile=True`, while the canonical document explicitly says compile is not safe as a default for C-RADIO PEFT training and even lists this as a live old-repo quick fix to change to `False`. This is the clearest doc/code mismatch in the project.

Even PyTorch’s own `torch.compile` docs describe backend/mode sensitivity, and the canonical spec already notes that `reduce-overhead` with graph capture can clash with mutable training paths like EMA and PEFT.[1146] For your project, `False` should be the base default everywhere until a specific inference-only path proves stable.
### `llrd_decay=0.85` default is too aggressive for your stated policy
The old config default is `llrd_decay=0.85`, but the canonical doc explicitly says to move it to `0.92` and the Stage 2 section also standardizes around `0.92`. So this is not just a theoretical disagreement; the document already recognizes the old value as a problem.

If the code default stays at `0.85`, then anyone instantiating `TrainConfig()` outside named apex experiments can silently get a more aggressive Stage 2 policy than the canonical v1 design intends. This is exactly the kind of hidden foot-gun that canonical docs are supposed to eliminate.
### `asl_gamma_pos=1.0` disagrees with the canonical hard-negative ASL branch
`base.py` still defaults `asl_gamma_pos=1.0`, while the doc says the old repo quick fix is to default it to `0.0` if ASL remains in config, and the canonical ASL branch later specifies `gamma_pos: 0`. That is another direct internal contradiction.

If ASL is only a branch and not the main baseline, the safe move is to align the base default with the canonical branch or remove ASL-specific defaults from the general base object entirely and keep them in loss-specific configs.
### Base LoRA defaults still reflect generic old-package behavior, not v1 intent
The base config defaults are `lora_r=8`, `lora_alpha=16`, `target_modules="auto"`, `init_lora_weights=True`, and `use_rslora=False`. The canonical v1 PEFT baseline, by contrast, calls for C-RADIO vision-only explicit targets, `r=64`, `alpha=64`, and `pissa_niter_16` as the first baseline.

There is nothing inherently wrong with conservative base defaults, but the doc never clearly states that these old defaults are intentionally non-canonical safety placeholders. So people can easily assume the executable defaults are “recommended,” when the actual canonical plan says otherwise.
### `experiments.py` still contains non-canonical stage/loss/augmentation choices
The canonical doc itself says `cradiov4h_apex` using cosine is only a baseline and that v1 Stage 1 should be WSD-first. It also says C-RADIO apex currently uses Stage 1 CutMix while the canonical spec wants early PEFT to stay clean-label and defer CutMix to late Stage 1 or Stage 2 unless validated.

But `cradiov4h_apex` in `experiments.py` still sets `lr_scheduler="cosine"` and `mixing_mode="cutmix"` as the main recipe. So right now your main runnable old-package recipe is still in conflict with the new canonical build spec.
### `experiments.py` bakes in too much “research conclusion” as default truth
Many comments in `experiments.py` cite “2026 SOTA,” specific arXiv-style conclusions, or target accuracy claims like “96-98% NATIX accuracy” and “98-99% in ensemble,” but these claims are not enforced as gates and are mixed directly into the runnable registry. That is fragile because comments are being used as evidence, roadmap, and guarantee at the same time.

The better professional pattern is: keep the code comments short and operational, then move literature rationale and evidence into docs or experiment cards. Right now the registry reads partly like a paper summary, which makes it harder to audit actual intent.
## What is best for you now
### Best project strategy
The best strategy for you is **not** to widen the system further. The best strategy is to freeze the old package as a validated legacy runner, apply only safety fixes there, and move all new work into a narrow v1 migration path centered on C-RADIOv4-H, one clean LoRA baseline, one proof run, one Stage 1 recipe, one Stage 2 recipe, one calibration baseline, and one export path.

In other words: reduce moving parts first, then add stronger research branches only after reproducibility is boring. Your current problem is not lack of ideas; it is too many partially-proven branches competing for canonical status.[1][2]
### Best baseline recipe
For the near-term production baseline, the strongest practical choice is: **C-RADIOv4-H, feature mode `dual`, explicit vision-only LoRA targets, `pissa_niter_16`, no compile, BF16, LP enabled, Stage 1 WSD + EMA, no early CutMix, simple temperature scaling, selective TTA only after per-view validation**. This is the shortest route that matches both the canonical logic and the repo’s known failure history.[1]

Do not make EVA, DoRA, CalAttn, StableTTA, MonoSoup, or exotic PEFT methods part of your first clean v1 baseline. Those can remain in the experiment lane after the basic pipeline is rock-solid.[3][1]
## What to remove
### Remove from the canonical “main path”
These should be demoted from the main canonical path into a separate “research lane” appendix:

- GraLoRA, DeLoRA, AuroRA, CoLoRA watchlist, LoRA-FA, QAT-LoRA, WaveFT, C3A, spectral surgery, MonoSoup, CalAttn, and multiple export backends.
- Any recommendation that depends on installed PEFT support that has not yet been verified in your exact stack and roundtrip-tested locally.[1][3]
- Accuracy target claims in code comments unless they are attached to a dated benchmark report in the repo.
### Remove or rewrite in live old code
These should be changed immediately in the old package if you still use it for GPU runs:

| File | Change |
|---|---|
| `roadwork_classifier/config/base.py` | Change `torch_compile` default from `True` to `False`. |
| `roadwork_classifier/config/base.py` | Change `llrd_decay` default from `0.85` to `0.92`. |
| `roadwork_classifier/config/base.py` | Change `asl_gamma_pos` default from `1.0` to `0.0` or move ASL defaults into branch-only config. |
| `roadwork_classifier/config/experiments.py` | Stop using `cradiov4h_apex` as your implied best recipe; treat it as legacy baseline only. |
| `roadwork_classifier/config/experiments.py` | Remove early Stage 1 `cutmix` from the C-RADIO main recipe unless you have current validation proving benefit. |
| `roadwork_classifier/config/experiments.py` | Reduce research-heavy prose comments and move literature claims into docs/experiment reports. |
## What to replace with cleaner structure
### Replace one canonical file with four smaller docs
The single biggest documentation improvement is to split `upgrade_v1_canonical.md` into four files:

1. `docs/v1_scope.md` — exact migration scope, in/out, success criteria.
2. `docs/v1_baseline.md` — the only recommended baseline recipe and gates.
3. `docs/v1_runbook.md` — exact CLI commands and GPU rental workflow.
4. `docs/v1_research_backlog.md` — all advanced ablations and future lanes.

That change alone would remove most ambiguity between “must do now” and “interesting later.”
### Replace the old experiment registry as the center of gravity
Keep `experiments.py` only as a legacy compatibility layer while migration is active. New experiments should be YAML-first under `conf/`, with schema validation and a CLI that refuses unknown fields and illegal combinations, exactly as the canonical doc already intends.
### Replace open-ended feature expansion with promotion gates
For every advanced branch, define a single promotion rule: it must beat the baseline on MCC or Natix reward, preserve calibration gate, survive checkpoint/export roundtrip, and stay within a runtime budget. If it fails any of these, it stays in the backlog and does not appear in the canonical doc’s main path.
## Cleaner rental-GPU workflow
### What you should run before renting GPU
Before any rental session, the project should pass a local preflight sequence:

1. `uv sync`.
2. Import smoke for torch, torchvision, transformers, peft, accelerate, datasets, albumentations.
3. C-RADIOv4-H load smoke at pinned revision.
4. PEFT inject smoke with explicit targets.
5. One forward and one backward on a tiny batch.
6. Save and reload adapter checkpoint.
7. Run config validation on the exact recipe to be launched.

This is much cheaper than discovering environment or adapter issues after you already started paying for an A100/H100 session.[1910][1914]
### Best order of GPU jobs
For paid GPU time, the clean order is:

1. **proof run**: 1 smoke epoch + 2 PEFT epochs, no Stage 2, no soup, no calibration.
2. **LP + Stage 1 baseline**: `dual`, LoRA, PiSSA, WSD, EMA, no early CutMix.
3. **feature mode ablation**: `dual` vs `siglip2` vs `blended` only if baseline is stable.
4. **single alt init or method**: orthogonal init or one alternate method, not five at once.[1][3]
5. **Stage 2** only if Stage 1 plateaus and error analysis justifies it.
6. **temperature calibration + export + predictor roundtrip** before any fancy calibration branch.
## CLI you should have
The current canonical file is missing a practical CLI runbook, so this is the cleaner structure you should implement:

```bash
uv run roadwork-config-check --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml
uv run roadwork-preflight --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml
uv run roadwork-train smoke --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml
uv run roadwork-train lp --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml
uv run roadwork-train stage1 --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml
uv run roadwork-eval --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml --stage stage1
uv run roadwork-calibrate --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml
uv run roadwork-export --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml
uv run roadwork-predict-smoke --export-dir export/<model_version>
```

These commands are derived from the architecture your canonical doc already wants, but they need to be made explicit as a required operator interface instead of scattered across prose.
## Final recommendations
### Immediate fixes this week
- Change `torch_compile=False` by default in `base.py`.
- Change `llrd_decay=0.92` by default in `base.py`.
- Change `asl_gamma_pos=0.0` or move ASL knobs out of generic defaults.
- Freeze `experiments.py` except for safety fixes.
- Treat `cradiov4h_apex` as legacy baseline, not best recipe.
- Remove early `cutmix` from the C-RADIO main path until proven on your split.
### Best v1 baseline to build first
- C-RADIOv4-H.
- `dual` feature mode.
- explicit vision-only LoRA targets.
- `r=64`, `alpha=64`, `pissa_niter_16` baseline.
- LP separate from Stage 1.
- Stage 1 WSD + EMA.
- Stage 2 optional, not mandatory.
- temperature scaling baseline only.
- selective TTA only after per-view validation.
- single export path first: safetensors + predictor roundtrip.
### Best cleanup direction
The best cleanup is to make the project narrower, not broader. Reduce the number of default methods, reduce the number of “canonical” branches, reduce hidden old defaults, and replace the giant canonical narrative with a small baseline spec plus a strict operator runbook.

If you want, the next useful step is a **line-by-line patch plan** for exactly what to change in `base.py`, `experiments.py`, and `docs/upgrade_v1_canonical.md`, including the new cleaner YAML config set and the exact rental-GPU CLI sequence.