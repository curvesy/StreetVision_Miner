# `roadwork_classifier_v1` — 2026 Research Update & Consolidated Plan

**Date**: 2026-04-15
**Status**: Supersedes all prior upgrade docs (upgrade1–6.md) and supplements upgrade_v1.md
**Source**: Web research conducted April 15, 2026 against live PyPI, GitHub releases, arxiv, and official project pages

---

## Purpose

This document updates the `upgrade_v1.md` master plan with:

1. **Verified 2026 package versions** — what's actually available right now
2. **New PEFT methods** that landed since the plan was written
3. **New optimizer and scheduler options** with real benchmarks
4. **Corrected dependency pins** based on your installed stack vs latest
5. **Concrete decisions** on what to adopt and what to skip

This is not a rewrite. It is a **patch layer** on top of the existing `upgrade_v1.md` architecture plan. Where this document conflicts with older upgrade docs, this document wins.

---

## 1. Your Current Stack vs Latest Available (April 15, 2026)

| Package | Installed | Latest | Action |
|---|---|---|---|
| `torch` | 2.10.0 | **2.11.0** (March 23, 2026) | Upgrade — FlashAttention-4, LocalTensor debug |
| `peft` | 0.18.1 | **0.19.0** (April 14, 2026) | **Upgrade — GraLoRA is now built-in** |
| `transformers` | 5.3.0 | **5.5.0** | Upgrade — vision fixes, DETR refactor |
| `timm` | 1.0.25 | 1.0.25 | Current |
| `safetensors` | 0.7.0 | 0.7.x | Current (PyTorch Foundation project as of April 8, 2026) |
| `albumentations` | 2.0.8 | 2.0.8 | Current |
| `pydantic` | 2.12.5 | 2.12.x | Current |
| `uv` | — | **0.11.6** (April 9, 2026) | Install/upgrade |
| `ruff` | — | **0.15.10** | Install |
| `mlflow` | — | **3.11.1** (April 7, 2026) | Optional, add later |
| `pytest` | — | **9.0.3** (April 7, 2026) | Install |
| `pydantic` | 2.12.5 | **2.13.0** (April 13, 2026) | Upgrade — polymorphic_serialization |

### Critical: PEFT 0.19.0 has GraLoRA built-in

Your upgrade6.md said "check if GraLoRA is in peft>=0.15, if not vendor it." **It's now in PEFT 0.19.0** (released April 14, 2026 — yesterday). Along with 8 other new methods:

| New in 0.19.0 | What it does | Relevant to you? |
|---|---|---|
| **GraLoRA** | Block-level sub-matrix LoRA, effectively higher rank without overfitting | **Yes — primary experiment candidate** |
| BD-LoRA | Reduced communication for tensor parallelism | No (single GPU) |
| Cartridges | Context compression | No |
| PVeRA | Parameter-efficient shared LoRA | Maybe later |
| TinyLoRA | Ultra-low-param adapter | No (you want max quality) |
| AdaMSS | Adaptive matrix shard sharing | Maybe later |

### New in PEFT 0.18.0 (your current version)

| Method | What it does | Relevant? |
|---|---|---|
| **DeLoRA** | Decouples angle/magnitude like DoRA but with Frobenius boundary — prevents divergence | **Yes — worth one ablation** |
| **C3A** | Circular convolution adapter, overcomes LoRA rank limits | Maybe |
| **WaveFT** | Sparse updates in wavelet domain, very parameter-efficient | Maybe for edge |
| RoAd | 2D rotation matrices, fast unmerged inference | No (you merge for production) |
| ALoRA | Token-selective adapter activation | No |
| Arrow | Multi-adapter routing | No (single task) |

### PyTorch 2.11.0 (March 23, 2026)

Key features for your project:
- **FlashAttention-4 backend for FlexAttention** on Hopper/Blackwell — 1.2× to 3.2× speedups on compute-bound attention
- **LocalTensor** — debugging tool for distributed tensor computations
- Python 3.14 support in torch.compile (from 2.10)
- Release cadence now **every 2 months** (was quarterly)
- 2,723 commits from 432 contributors

### Transformers v5 — Breaking Changes You Must Handle

Your old upgrade4.md warned about a 4.51 regression. You're now on **5.3.0** which is v5. Key v5 breaking changes:

| Change | Impact on you |
|---|---|
| TF/Flax removed entirely | No impact (you're PyTorch-only) |
| `load_in_4bit` requires `BitsAndBytesConfig` | No impact (you don't quantize for training) |
| `TRANSFORMERS_CACHE` env var removed | Use `HF_HOME` instead |
| dtype defaults changed | **Check** — could cause silent numerical drift |
| Python 3.10+ required | Fine (you target 3.12+) |
| **PEFT 0.18.0+ required** for transformers v5 | You have 0.18.1, upgrade to 0.19.0 |

---

## 2. Updated Dependency Pins for v1

```toml
[project]
name = "roadwork-classifier-v1"
version = "0.1.0"
requires-python = ">=3.12"

dependencies = [
    # Core ML
    "torch>=2.11.0",
    "torchvision>=0.22.0",
    "transformers>=5.3.0,<6.0",
    "peft>=0.19.0",
    "datasets>=4.0.0",
    "accelerate>=1.13.0",
    # Model architectures
    "timm>=1.0.25",
    # Metrics
    "scikit-learn>=1.8.0",
    "numpy>=2.4.0",
    "scipy>=1.17.0",
    # Image processing
    "Pillow>=12.0.0",
    "albumentations>=2.0.8",
    # Calibration
    "venn-abers>=1.5.0",
    "betacal>=1.1.0",
    # Serialization
    "safetensors>=0.7.0",
    # Data quality
    "cleanlab>=2.9.0",
    # Config (NOTE: Hydra is stagnant — see §11 for alternatives)
    "hydra-core>=1.3.2",
    "pydantic>=2.13.0",
    # Logging
    "loguru>=0.7.0",
]

[project.optional-dependencies]
train = [
    "tensorboard>=2.20.0",
]
serve = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.0",
    "python-multipart>=0.0.12",
]
dev = [
    "pytest>=8.0",
    "ruff>=0.15.0",
    "pyright>=1.1.0",
]
```

### What changed from upgrade_v1.md recommendations:

1. **torch: `>=2.7` → `>=2.11.0`** — you're already on 2.10, 2.11 is out
2. **peft: `>=0.17` → `>=0.19.0`** — GraLoRA + DeLoRA + C3A
3. **transformers: `>=4.47,<4.51` → `>=5.3.0,<6.0`** — you're already on v5, the 4.51 regression is irrelevant
4. **Removed `einops`** — not needed for C-RADIOv4 or DINOv3 with current transformers
5. **Removed `open_clip_torch`** — not needed for v1 (SigLIP2 deferred)

---

## 3. PEFT Method Ladder — Updated April 2026

### Tier 1: Day-1 baseline (must work before anything else)

```yaml
peft:
  method: lora
  r: 64
  alpha: 64
  dropout: 0.05
  target_modules: ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
  exclude_modules: ["text_model"]
  init_lora_weights: pissa_niter_16
  modules_to_save: ["classification_head"]
```

### Tier 2: First ablation (run after baseline proves correct)

**DoRA** — one flag change, proven +1-4% on classification, zero inference cost after merge:

```yaml
peft:
  method: lora
  use_dora: true
  r: 32            # DoRA works better at lower rank (magnitude handles the rest)
  alpha: 64
  # ... rest same
```

### Tier 3: High-value experiments (after DoRA comparison)

**GraLoRA** (now in PEFT 0.19.0) — block-level sub-matrix adapters, effectively higher rank without overfitting:

```yaml
peft:
  method: gralora
  r: 32
  # GraLoRA partitions each weight matrix into sub-blocks
  # each with its own low-rank adapter
  # Total rank capacity = r × num_blocks, but overfitting risk stays at r
```

**DeLoRA** (in PEFT 0.18.0) — decoupled angle/magnitude with Frobenius boundary:

```yaml
peft:
  method: delora
  r: 64
  alpha: 64
  # Prevents divergence better than DoRA
  # Good candidate if DoRA shows training instability
```

### Tier 4: Experimental (only after Tiers 1-3 are compared)

- **C3A** — circular convolution, overcomes rank limits
- **WaveFT** — sparse wavelet-domain updates, ultra parameter-efficient
- **LoRA+** — different learning rates for A/B matrices (η_B/η_A = 16), up to +2%

### What to skip

- **AuroRA/MoRA** — not confirmed in PEFT 0.19, mentioned in upgrade docs but unverified
- **Null-LoRA** — not in PEFT
- **LoRA-GA init** — not in PEFT (open issue #2927), would require vendoring
- **RoAd, ALoRA, Arrow** — not relevant for single-task binary classification

### Amazon 2026 target module finding (still valid)

The upgrade docs cite Amazon Science March 2026:

| Target set | Accuracy | Params |
|---|---|---|
| `qkv` only | 95.1% | 1× |
| `qkv + attn.proj` | 96.8% | 1.5× |
| `qkv + attn.proj + fc1 + fc2` (your current) | 97.2% | 3.8× |

**Decision**: Keep all-4-target as baseline (you need max quality), but run one `qkv + proj` ablation to quantify the marginal cost of fc1+fc2 for your specific dataset size (4,500 images).

---

## 4. Optimizer & Scheduler — Updated 2026 Options

### Optimizer ladder

| Optimizer | Status | Benefit | When to use |
|---|---|---|---|
| **AdamW (fused)** | Baseline, always safe | Standard | Day 1 |
| **Schedule-Free AdamW** | Meta, won MLCommons 2024 AlgoPerf | No LR schedule needed, equal or better than scheduled | **High-value experiment** — eliminates WSD/cosine scheduler choice entirely |
| **Muon + AdamW hybrid** | "LoRA meets Riemannion" paper 2025-2026 | Consistent improvements for LoRA fine-tuning specifically | Tier 3 experiment |
| **C-AdamW** | ICLR 2026 | 1.47× speed on ViT pretraining | Less proven for LoRA fine-tuning specifically |
| **MUD** | March 2026 | 10-50% wall-clock over Muon/AdamW | Too new, wait for adoption |

**Recommendation**: Start with AdamW. Try Schedule-Free AdamW as first optimizer experiment — it removes an entire hyperparameter (schedule choice) and won the MLCommons challenge.

```python
# Schedule-Free AdamW — pip install schedulefree
from schedulefree import AdamWScheduleFree

optimizer = AdamWScheduleFree(
    model.parameters(),
    lr=1e-4,       # use 1-10× larger than normal
    warmup_steps=500,
    betas=(0.9, 0.999),
)
# No scheduler needed — that's the point
```

### Muon for LoRA specifically

The "LoRA meets Riemannion" paper (2025-2026) derived **Riemannion**, a Riemannian optimizer on the fixed-rank manifold that generalizes Muon. Key finding: consistent improvements in convergence speed and final task performance for LoRA fine-tuning on both LLMs and diffusion models.

**Important**: Muon only applies to 2D weight matrices. All other params (embeddings, biases, norms, head) must use AdamW. This matches your existing optimizer grouping pattern.

### Scheduler decision

| Schedule | Use for | Notes |
|---|---|---|
| **WSD** | Stage 1 PEFT | Stable LR plateau benefits adapters; checkpoint branchability |
| **Cosine** | Stage 2 partial unfreeze | Smoother decay for freshly unfrozen backbone params |
| **None** | If using Schedule-Free AdamW | The optimizer handles it internally |

**upgrade_v1.md's WSD + cosine split is still correct.** Schedule-Free AdamW is the only change that would affect this — and it replaces both.

---

## 5. Calibration — Updated 2026 Best Practice

### Focal Temperature Scaling (ECAI 2024)

New technique directly relevant to your pipeline: **focal temperature scaling** composes focal calibration with temperature scaling, tuning two parameters (temperature T and focal parameter γ) instead of one.

Key finding: clearly outperforms standard temperature scaling on CIFAR-10/100/TinyImageNet. For binary classification, the difference between focal calibration and temperature scaling is almost negligible when: `1/T ≈ 0.95 × γ + 0.85`.

**Implementation**: Available at https://github.com/slavikkom/focal_temperature_scaling

### DCP-AN (2026)

Dynamic Confidence Propagation with Alternating Normalization — achieves **56% reduction in ECE** compared to temperature scaling. But it's a 2026 paper, may be premature to adopt.

### Recommendation for v1

Keep your current calibration stack (temperature scaling + Venn-ABERS + Platt) as baseline. Add focal temperature scaling as a Tier 2 calibration experiment. The `1/T ≈ 0.95γ + 0.85` relation is interesting because you're already using focal loss for training — there may be a natural alignment.

---

## 6. Model Soup & Merging — 2026 Update

### TIES and DARE now available for LoRA

Both methods are in the PEFT model merging API:

```python
from peft import PeftModel

# TIES merging — trims redundant params, resolves sign conflicts
model.add_weighted_adapter(
    adapters=["ckpt_1", "ckpt_2", "ckpt_3"],
    weights=[1.0, 1.0, 1.0],
    combination_type="ties",
    density=0.5,         # trim 50% of redundant params
    adapter_name="ties_soup",
)

# DARE merging — random drop + rescale before merge
model.add_weighted_adapter(
    adapters=["ckpt_1", "ckpt_2", "ckpt_3"],
    weights=[1.0, 1.0, 1.0],
    combination_type="dare_ties",
    density=0.7,
    adapter_name="dare_soup",
)
```

### Recommendation

- **Greedy uniform soup** remains the baseline (proven in your pipeline)
- **TIES merging** is a free experiment — same API, may give better results by resolving sign conflicts between checkpoints
- **DARE + TIES** is Tier 3 — drop + rescale adds another hyperparameter (density)

### Null-Space Compression for LoRA merging (March 2026)

New paper: "Label-Free Cross-Task LoRA Merging with Null-Space Compression" — but this is for multi-task merging, not same-task checkpoint averaging. Skip for now.

---

## 7. EMA — 2026 Confirmation

Research from late 2024 (arxiv 2411.18704) confirms EMA benefits:

- Better generalization
- Robustness to noisy labels (relevant — dashcam labels can be noisy)
- Better prediction consistency
- **Better calibration** (important for your threshold optimization)
- Better transfer learning

**EMA decay=0.999** for your run lengths (~80 epochs × ~50 steps/epoch ≈ 4000 steps) is correct. The upgrade_v1.md's "EMA mandatory for full runs" decision is validated.

---

## 8. DINOv3 Fine-Tuning — 2026 Community Evidence

The MIDOG 2025 challenge winner used DINOv3-H+ with LoRA fine-tuning:
- LoRA applied to **query and value projections only** (not all-linear)
- α=8.0, dropout=0.05
- Only ~650K trainable parameters
- **Won first place** despite domain gap (natural images → histopathology)
- Used domain-weighted Focal Loss

**Implication for your project**: When you add DINOv3 later, consider the simpler `q,v` target strategy instead of all-linear. The MIDOG result proves it's competitive with far fewer parameters.

---

## 9. C-RADIOv4 — Confirmed 2026 Ground Truth

| Fact | Source |
|---|---|
| Released January 27, 2026 | [arxiv 2601.17237](https://arxiv.org/abs/2601.17237) |
| Two variants: SO400M (412M), H (631M) | [HuggingFace](https://huggingface.co/nvidia/C-RADIOv4-H) |
| Teachers: SigLIP2, DINOv3, SAM3 | Tech report |
| Permissive license | Tech report |
| Any-resolution support (stochastic multi-res training) | Tech report |
| ViTDet option for high-res efficiency | Tech report |
| At 256px, C-RADIOv4-H matches or surpasses DINOv3 | Benchmark |
| Competitive with DINOv3 on dense tasks at fraction of params | Benchmark |

**Your upgrade_v1.md's C-RADIOv4-first decision is validated.** No newer competing model has appeared since January 2026.

---

## 10. Vision Model Landscape — April 2026

| Model | Status | Role for you |
|---|---|---|
| **C-RADIOv4-H** | Latest NVIDIA agglomerative model | Primary backbone |
| **DINOv3-H+** | Meta, latest self-supervised ViT | Secondary backbone (ensemble) |
| **SigLIP2** | Google, vision-language contrastive | Deferred (already a C-RADIOv4 teacher) |
| **SAM3** | Meta, segmentation model | Deferred (already a C-RADIOv4 teacher) |

No new vision foundation model has displaced C-RADIOv4 or DINOv3 for classification since January 2026. The field is consolidating around agglomerative models (multi-teacher distillation).

---

## 11. Tooling — Updated Versions

### uv 0.11.6 (April 9, 2026)

- Cargo-style workspaces **stable**
- Automatic venv management
- `uv run` eliminates manual activation
- 10-100× faster than pip
- **De facto standard** for new Python projects in 2026

### Ruff 0.15.10

- 800+ built-in rules (412 in preview mode)
- 2026 style guide formatting
- Block suppression comments (multi-line `# noqa`)
- Replaces black + isort + flake8 entirely

### CRITICAL: Hydra Is Stagnant — Consider Alternatives

**Hydra's last stable release was 1.3.2 on February 23, 2023 — over 3 years ago.** There is a dev pre-release 1.4.0.dev1 from July 2024, but no active development. OmegaConf (Hydra's config backend) is also stalled at 2.3.0 (December 2022).

This is a significant finding because upgrade_v1.md recommends Hydra as the config system. Options:

| Tool | Latest | Date | Strength |
|---|---|---|---|
| **Hydra** | 1.3.2 | Feb 2023 | Battle-tested, widely used, but **stagnant** |
| **tyro** | **1.0.13** | Apr 14, 2026 | Hit 1.0 stable! Pure type-hint CLI, no YAML boilerplate |
| **jsonargparse** | **4.48.0** | Apr 10, 2026 | Powers Lightning CLI, full type-hint validation |
| **draccus** | 0.11.5 | Apr 2025 | Dataclass + YAML, supports `!include`, used by HF LeRobot |

**Recommendation for v1:**

- **Option A (safe)**: Keep Hydra 1.3.2. It works, it's battle-tested, and your upgrade_v1.md architecture is designed around it. The stagnation is a risk but not a blocker for the next 6-12 months.
- **Option B (modern)**: Switch to **draccus** — closest Hydra replacement with active development. Supports dataclass configs + YAML composition + `!include` for nested configs. Used by HuggingFace LeRobot.
- **Option C (simplest)**: Switch to **tyro** 1.0 — pure Python type hints, zero YAML, zero config files. Your Pydantic v2 schemas become the CLI directly. But you lose declarative experiment YAML overrides.

**My recommendation**: **Option A for Phase 1** (don't add config framework risk to the architecture migration), then evaluate draccus or tyro for Phase 2 if Hydra becomes a pain point. The Pydantic v2 schemas are the important part — they work with any config loader.

### MLflow 3.11.1 (April 7, 2026)

- **LoggedModel** as first-class entity (not just run-centric)
- `mlflow.search_logged_models()` — SQL-like model search
- Multi-workspace support
- Cost tracking for traces
- AI Gateway with budget alerts and spending limits
- Still the best self-hosted option

### W&B SDK 0.26.0 (April 13, 2026)

- **W&B LEET** — terminal UI for observing training runs without a browser (useful for SSH GPU sessions)
- Multi-video sync for qualitative evaluation
- Baseline comparison for experiments
- Regex-based multi-metric plots

### AlbumentationsX — LICENSE WARNING

AlbumentationsX is the next-gen successor, but **albumentations 2.0.8 is no longer actively maintained** (discontinued June 2025). AlbumentationsX uses **AGPL-3.0 / Commercial dual license**. Since NATIX is commercial, you either:

1. **Stay on albumentations 2.0.8** (MIT license, stable, works fine) — **recommended for now**
2. Get a commercial AlbumentationsX license
3. Fork albumentations 2.0.8 if you need bugfixes

**Do NOT pip install albumentationsx without checking the license implications.**

### safetensors (PyTorch Foundation, April 8, 2026)

Roadmap:
- Device-aware loading (direct to CUDA)
- Parallel loading for tensor/pipeline parallel
- FP8 and block-quantized format support
- PyTorch core integration planned

**Already correct in your plan.** Continue using `safetensors` for all checkpoint/export.

---

## 12. Deployment & Edge — 2026 Options

### torch.compile for inference

- 30% speedup on ViT inference on A100
- Use `mode="reduce-overhead"` for production
- **Compile once, use many times** — avoid recompilation per batch size
- Block sparsity on MLP layers is an additional optimization

### torch.export (stable in PyTorch 2.9+)

AOT export for deployment. Better than ONNX for PyTorch-native models:
```python
exported = torch.export.export(model, (dummy_input,))
torch.export.save(exported, "model.pt2")
```

### ONNX + TensorRT

Still the standard for NVIDIA edge deployment:
- Export via `torch.onnx.export` or HuggingFace Optimum
- TensorRT builds optimized engine from ONNX
- JIT compilation < 5 seconds for most models

**Recommendation**: Use `torch.compile` for server inference (simpler). Use ONNX + TensorRT only if deploying to edge devices.

---

## 13. Updated Execution Order for v1

This replaces the execution order in upgrade6.md and integrates with upgrade_v1.md's phased migration.

### Phase 0: Environment (no GPU, 1 hour)

| Step | Action |
|---|---|
| 0.1 | Install uv 0.11.6 |
| 0.2 | Create `roadwork_classifier_v1/` with `src/` layout |
| 0.3 | Create `pyproject.toml` with pins from §2 |
| 0.4 | `uv lock && git add uv.lock` |
| 0.5 | Set up Ruff 0.15 + pyright in `pyproject.toml` |
| 0.6 | Create `conf/` Hydra structure |
| 0.7 | Create `tests/` structure |

### Phase 1: Architecture foundations (no GPU, 1-2 days)

| Step | Action |
|---|---|
| 1.1 | `config/schemas/*` — Pydantic v2 frozen dataclasses |
| 1.2 | `config/loader.py` — Hydra → validated config |
| 1.3 | `models/protocol.py` — RoadworkBackbone Protocol |
| 1.4 | `models/registry.py` — protocol-based build |
| 1.5 | `models/head.py` — shared MLP head |
| 1.6 | `train/context.py` — TrainContext |
| 1.7 | `train/artifacts.py` — stage-isolated output |
| 1.8 | `train/checkpointing.py` — stage-aware validation |
| 1.9 | `train/guards.py` — preflight checks |
| 1.10 | `train/telemetry.py` — versions, memory, runtime |
| 1.11 | `cli/app.py` — CLI shell |

### Phase 2: Migrate stable utilities (no GPU, 1 day)

| Step | Source (old) | Destination (v1) |
|---|---|---|
| 2.1 | `model/losses.py` | `models/losses.py` |
| 2.2 | `model/soup.py` | `models/soup.py` (add TIES/DARE) |
| 2.3 | `model/ema.py` | `models/ema.py` |
| 2.4 | `train/evaluator.py` | `train/evaluator.py` |
| 2.5 | `train/metrics.py` | `train/metrics.py` |
| 2.6 | `train/calibration/*` | `train/calibration/*` (add focal temp scaling) |
| 2.7 | `data/transforms.py` | `data/transforms.py` |
| 2.8 | `data/splits.py` | `data/splits.py` |
| 2.9 | `data/metadata.py` | `data/metadata.py` |

### Phase 3: C-RADIOv4 backbone (GPU needed for smoke test)

| Step | Action |
|---|---|
| 3.1 | `models/backbones/radio_common.py` — RADIO runtime helpers |
| 3.2 | `models/backbones/cradiov4.py` — classifier implementation |
| 3.3 | `models/adapters/peft_apply.py` — adapter injection |
| 3.4 | `models/adapters/peft_io.py` — save/load |
| 3.5 | Smoke test: load C-RADIOv4-H, apply LoRA, forward pass |
| 3.6 | PEFT preflight guard: verify LoRA gradients |

### Phase 4: Training stages (GPU needed)

| Step | Action |
|---|---|
| 4.1 | `train/stages/smoke.py` |
| 4.2 | `train/stages/lp.py` |
| 4.3 | `train/stages/peft.py` — Stage 1 |
| 4.4 | `train/optim.py` — optimizer grouping |
| 4.5 | `train/schedulers.py` — WSD + cosine |
| 4.6 | `train/trainer.py` — HF Trainer assembly |
| 4.7 | `train/callbacks.py` — EMA, etc. |
| 4.8 | `train/pipeline.py` — stage orchestration |
| 4.9 | **Milestone**: One C-RADIOv4 smoke + LP + Stage 1 run |

### Phase 5: Complete training pipeline

| Step | Action |
|---|---|
| 5.1 | `train/stages/partial.py` — Stage 2 |
| 5.2 | `train/stages/soup.py` — greedy/uniform/TIES |
| 5.3 | `train/stages/calibrate.py` |
| 5.4 | `train/stages/evaluate.py` |
| 5.5 | **Milestone**: Full C-RADIOv4 end-to-end run |

### Phase 6: PEFT experiments (after Phase 5 baseline)

| Experiment | Config change | Expected impact |
|---|---|---|
| DoRA | `use_dora: true, r: 32` | +1-4% accuracy |
| GraLoRA | `method: gralora, r: 32` | Higher effective rank, less overfitting |
| DeLoRA | `method: delora, r: 64` | Better stability than DoRA |
| `qkv+proj` only | Drop `mlp.fc1, mlp.fc2` | -0.4% accuracy, -60% adapter params |
| Schedule-Free AdamW | Replace optimizer + scheduler | Eliminates schedule hyperparameter |

### Phase 7: Inference & export

| Step | Action |
|---|---|
| 7.1 | `infer/exporter.py` — merge LoRA → safetensors |
| 7.2 | `infer/predictor.py` — no PEFT dependency |
| 7.3 | `infer/ensemble.py` |
| 7.4 | `infer/tta.py` |

### Phase 8: Optional expansions

| Step | Action | When |
|---|---|---|
| 8.1 | DINOv3 backbone | After C-RADIOv4 plateaus |
| 8.2 | Ensemble (logit fusion) | After both backbones trained |
| 8.3 | Tracking backend (MLflow/W&B) | After pipeline is stable |
| 8.4 | `serve/` FastAPI layer | When production serving needed |
| 8.5 | torch.compile inference | When latency matters |

---

## 14. Updated pyproject.toml Pin Corrections

Your old `pyproject.toml` has these issues:

| Issue | Old | Fix |
|---|---|---|
| torch floor too low | `>=2.4.0` | `>=2.11.0` |
| peft floor too low | `>=0.14.0` | `>=0.19.0` |
| transformers range wrong | `>=4.45.0` | `>=5.3.0,<6.0` |
| Missing hydra-core | not listed | Add `hydra-core>=1.3.2` |
| Missing pydantic | not listed | Add `pydantic>=2.12.0` |
| Unnecessary `einops` | listed | Remove (not needed for C-RADIOv4/DINOv3) |
| Unnecessary `open_clip_torch` | listed | Remove (SigLIP2 deferred) |

---

## 15. What upgrade_v1.md Already Gets Right (No Changes Needed)

These decisions from upgrade_v1.md are **confirmed correct** by April 2026 research:

1. **Parallel package** — build v1 alongside old, don't rewrite in place
2. **C-RADIOv4-first** — still the best single backbone for your task
3. **HF Trainer + PEFT** — PEFT 0.19 integration with Transformers v5 is solid
4. **Hydra + Pydantic v2** — still the right config answer
5. **uv + src layout** — confirmed de facto standard
6. **Protocol-based backbone abstraction** — still the right pattern
7. **WSD for Stage 1, cosine for Stage 2** — validated by research
8. **EMA mandatory** — validated by Nov 2024 paper
9. **Greedy soup** — still correct baseline
10. **safetensors everywhere** — now PyTorch Foundation official
11. **250-line file limit** — good operational rule
12. **Stage-isolated artifacts** — correct architecture
13. **DINOv3 later only if justified** — correct priority

---

## 16. Summary of New Things to Add to the Plan

| Addition | Source | Priority |
|---|---|---|
| Upgrade PEFT to 0.19.0 (GraLoRA built-in) | PyPI April 14, 2026 | **Immediate** |
| Upgrade PyTorch to 2.11.0 | PyPI March 23, 2026 | Before first v1 run |
| GraLoRA as Tier 3 PEFT experiment | PEFT 0.19 | After baseline + DoRA |
| DeLoRA as Tier 3 PEFT experiment | PEFT 0.18 | After baseline + DoRA |
| Schedule-Free AdamW experiment | Meta, MLCommons winner | After first full run |
| Muon for LoRA ("Riemannion") | 2025-2026 paper | Tier 4 experiment |
| TIES/DARE model merging | PEFT merging API | After soup baseline |
| Focal temperature scaling | ECAI 2024 | After calibration baseline |
| torch.export for deployment | PyTorch 2.9+ | Phase 7 |
| LoRA+ (η_B/η_A = 16) | Research | Tier 4 experiment |

---

## Sources

- [PyTorch 2.11 Release](https://pytorch.org/blog/pytorch-2-11-release-blog/)
- [PEFT Releases](https://github.com/huggingface/peft/releases)
- [Transformers v5 Migration Guide](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md)
- [C-RADIOv4 Tech Report](https://arxiv.org/abs/2601.17237)
- [C-RADIOv4-H on HuggingFace](https://huggingface.co/nvidia/C-RADIOv4-H)
- [GraLoRA Paper](https://arxiv.org/abs/2505.20355)
- [DeLoRA Paper](https://arxiv.org/abs/2503.18225)
- [Schedule-Free Optimizer](https://github.com/facebookresearch/schedule_free)
- [LoRA meets Riemannion (Muon for LoRA)](https://arxiv.org/abs/2507.12142)
- [Focal Temperature Scaling](https://arxiv.org/abs/2408.11598)
- [Safetensors joins PyTorch Foundation](https://pytorch.org/projects/safetensors/)
- [uv Documentation](https://docs.astral.sh/uv/)
- [MLflow 3.10 Release](https://mlflow.org/releases/3.10.0/)
- [EMA Dynamics and Benefits](https://arxiv.org/abs/2411.18704)
- [PEFT Model Merging](https://huggingface.co/docs/peft/developer_guides/model_merging)
- [DINOv3 LoRA Fine-tuning (MIDOG Winner)](https://arxiv.org/abs/2508.21041)
- [Muon Optimizer](https://github.com/KellerJordan/Muon)
- [MUD Optimizer](https://arxiv.org/abs/2603.17970)
- [Ruff Documentation](https://docs.astral.sh/ruff/)
