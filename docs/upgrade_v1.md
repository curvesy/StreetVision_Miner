# `roadwork_classifier_v1` — Complete 2026 Redesign Plan

## Purpose

This document is the master plan for building a new package, `roadwork_classifier_v1`, instead of continuing to grow the current `roadwork_classifier` codebase in place.

This plan is:

- **C-RADIOv4-first**
- architecture-first
- explicit about what to keep from the old repo
- explicit about what to rebuild
- explicit about what libraries to adopt and what not to adopt
- explicit about migration order

This is not a random modernization checklist.

It is a system-design plan for turning the current repo from:

- working research code with production pressure

into:

- a maintainable 2026 ML engineering codebase

without losing the validated ML work that already exists.

---

## Executive Summary

### The core decision

Do **not** keep expanding the current `roadwork_classifier` package.

Build a **parallel** package:

- `roadwork_classifier_v1/`

Use the old package as:

- a reference implementation
- a source of validated ML logic
- a migration source

Do **not** use it as the long-term architecture target.

### The primary focus

The first serious v1 should be:

- **C-RADIOv4-first**
- DINOv3 later if still useful
- SigLIP2 deferred unless it earns its place again

### The primary architectural decision

Do **not** start with a full Lightning Trainer rewrite.

Start with:

- HF Trainer + PEFT for the training engine
- explicit stage pipeline under your control
- Hydra for experiment composition
- Pydantic v2 for strict validated runtime config
- `uv` for packaging and lockfiles
- `src` layout
- `Ruff` + `pytest` + static typing
- exported inference artifacts separated from training artifacts

Then, later:

- evaluate whether Lightning Fabric is worth adopting for stage execution

That is the most professional sequence.

### Why this is the right call

Your current biggest problem is not:

- lack of framework abstraction

It is:

- bad system boundaries
- oversized files
- stage logic mixed with artifact logic
- config explosion
- inference/training entanglement

So the first redesign target is **architecture**, not **framework branding**.

---

## Canonical v1 Decisions

This section is the source of truth.

If a later or older section appears softer or different, this table wins.

The rest of the document gives rationale, migration detail, and implementation notes.

### Final decision table

| Area | Canonical decision |
|---|---|
| Package strategy | Build `roadwork_classifier_v1` in parallel; do not keep expanding the old package. |
| Model priority | C-RADIOv4-first. DINOv3 only after C-RADIOv4 plateaus or error analysis proves complementary value. SigLIP2 standalone deferred. |
| C-RADIO backend | Use official Hugging Face C-RADIOv4 loading first with a pinned model revision. Keep TorchHub only as fallback/compatibility path. |
| Remote code policy | If `trust_remote_code=True` is required, pin `revision`, record commit/model revision in `run_manifest.json`, and do not use floating `main` for serious runs. |
| License/model-card policy | Capture C-RADIOv4 license/model-card metadata in exported artifacts and create a project `MODEL_CARD.md` before deployment. |
| Training engine | HF Trainer + PEFT for v1 Phase 1. Fabric only after the architecture is stable and only if it solves a concrete problem. |
| Config | `jsonargparse` + Pydantic v2 validation as canonical v1 config stack. Keep YAML experiment files. Hydra is legacy/fallback rationale only. |
| Package/runtime | `uv`, `src/` layout, locked dependencies, Python 3.12+, target PyTorch 2.11 after local C-RADIO smoke validates CUDA/runtime compatibility. |
| PEFT baseline | Official LoRA/DoRA with all-linear C-RADIO vision targets and no text-side LoRA. |
| PEFT required branches | DoRA comparison, GraLoRA/DeLoRA branches, and LoRAM-init branch are required. AuroRA is high-upside experimental branch only if implementation is reliable. |
| PEFT promotion | New PEFT method becomes default only if it improves MCC/Natix reward, preserves calibration, survives test, and does not add unacceptable complexity/cost. |
| Feature mode | Required C-RADIO ablation: `dual_blend` vs `siglip_summary`. Pick by Natix reward, MCC, ECE, FP cost, and latency. |
| Input gradients | Keep C-RADIO vision-stem input-grad hook/checkpointing guard. Invalid LoRA gradients must fail before training. |
| `torch.compile` | Default `false` for C-RADIO PEFT. No global Dynamo suppress-errors. Compile only as explicit experimental run. |
| LP | Separate LP stage directory. LP checkpoints never share Stage 1 resume namespace. |
| Stage 1 scheduler | WSD. Full runs use WSD with stable-phase checkpoint harvesting. |
| Stage 2 scheduler | Cosine by default for partial unfreeze. WSD Stage 2 only as ablation. |
| WSD-S | Planned advanced mode for branchable cooldowns from stable-phase checkpoints. |
| EMA | Mandatory for full Stage 1 and Stage 2 candidate runs. Optional only for smoke/debug. |
| Soup | Greedy soup from EMA checkpoints. Optimize Natix reward first, MCC second. |
| CutMix | Disabled for LP and Stage 1 baseline. Stage 2-only ablation with conservative alpha. |
| TTA | Selective TTA only. Identity first, exact 518/384/256 view ladder, confidence skip, logit averaging. |
| Calibration | Temperature scaling with explicit ECE gate. Threshold optimized on `val_calib`, not fixed at `0.5`. |
| Ensemble | Future only. Fuse logits, calibrate after fusion, threshold after calibration. Do not average probabilities as primary path. |
| Data versioning | Use strict dataset manifest/hash versioning on day one. Add DVC if dataset churn becomes significant. |
| Data validation | Training must fail on missing/unreadable images, invalid labels, split leakage, duplicate leakage, or missing required metadata. |
| Split policy | Split by sequence/GPS/time/source group where available. Avoid random image split if frames are correlated. |
| Leakage checks | Use path/hash checks and optional embedding/perceptual-hash neighbor checks across train/val/test. |
| Domain workflow | ROADWork-style ontology, hard mining, active label cleaning, temporal propagation candidates, and bucket metrics are first-class. |
| Evidence lane | Primary classifier first, but v1 architecture must reserve dense-feature/evidence mining path. |
| Tracking | Do not block Phase 1 on SaaS. Provide tracking interface. Local MLflow is preferred default optional backend. |
| CI | Add CI for `ruff`, type checking, unit tests, config resolution, and no-GPU smoke. GPU smoke can be scheduled/manual. |
| Export artifact | Export must include weights, preprocessing config, model revision, PEFT config, calibration, threshold, label schema, metrics, dataset version, license info, and run manifest. |
| Production monitoring | Track score drift, threshold hit rate, uncertainty buckets, calibration drift, and FP/FN review queues. |
| File size rule | No core source file over ~250 lines without a written reason. Split by responsibility. |

### Supersession rule

The document was built over several research passes.

Some older sections intentionally show the reasoning path.

When there is conflict:

1. this canonical table wins
2. `Addendum v2` wins over `Final Addendum`
3. `Final Addendum` wins over earlier architecture-only sections
4. implementation must follow the stricter guardrail

### What this means practically

The first build target is not “implement every future idea.”

The first build target is:

1. clean v1 package
2. pinned C-RADIOv4 HF load path
3. valid PEFT training with no text-side LoRA
4. isolated stages and artifacts
5. strict dataset/version/split validation
6. EMA + WSD + greedy soup + calibration
7. hard-mining and label-cleaning outputs
8. predictor/export contract that can be trusted

---

## What This Plan Reads And Consolidates

This plan synthesizes:

- [upgrade1.md](/home/sina/projects/driver/docs/upgrade1.md)
- [upgrade2.md](/home/sina/projects/driver/docs/upgrade2.md)
- [upgrade3.md](/home/sina/projects/driver/docs/upgrade3.md)
- [upgrade4.md](/home/sina/projects/driver/docs/upgrade4.md)
- [upgrade5.md](/home/sina/projects/driver/docs/upgrade5.md)
- [upgrade6.md](/home/sina/projects/driver/docs/upgrade6.md)

It also incorporates current official guidance from:

- PyTorch
- Hugging Face Transformers
- PEFT
- Lightning Fabric / Lightning
- Hydra
- Pydantic
- uv
- Ruff
- pytest
- Python packaging docs
- the official NVIDIA RADIO ecosystem sources

---

## Current 2026 Ground Truth That Matters

### 1. C-RADIOv4 is a valid first-class target

This is not speculative.

Verified sources:

- official tech report: <https://arxiv.org/abs/2601.17237>
- official HF model: <https://huggingface.co/nvidia/C-RADIOv4-H>
- official repo: <https://github.com/NVlabs/RADIO>
- FiftyOne docs: <https://docs.voxel51.com/plugins/plugins_ecosystem/cradiov4.html>

Relevant facts:

- C-RADIOv4-H is a real released model
- the official materials describe updated teacher supervision including SigLIP2, DINOv3, and SAM3
- v1 should prefer the official Hugging Face load path with pinned revision for reproducibility
- TorchHub remains a compatibility fallback because the RADIO ecosystem still has TorchHub-oriented examples
- adaptor-aware behavior still matters
- the preprocessing contract still matters
- flexible resolution support is still a feature of the RADIO family

So it is reasonable to make v1:

- NVIDIA-first
- C-RADIOv4-first

### 2. Safetensors is now official infrastructure, not just a HF preference

Source:
- <https://pytorch.org/blog/pytorch-foundation-announces-safetensors-as-newest-contributed-project-to-secure-ai-model-execution/>

Implication:

- v1 should standardize on `safetensors` for exported inference artifacts and serialized model assets wherever practical

### 3. PyTorch 2.7 is the practical baseline

Source:
- <https://pytorch.org/blog/pytorch-2-7/>

Implication:

- v1 should target current PyTorch features and not design itself around older runtime assumptions

### 4. HF Trainer still matters because PEFT integration is real

Relevant docs:
- <https://huggingface.co/docs/transformers/main_classes/trainer>
- <https://huggingface.co/docs/transformers/en/peft>
- <https://huggingface.co/docs/peft/developer_guides/checkpoint>

Implication:

- it is still rational to keep HF Trainer as the initial training engine if PEFT is central

### 5. Fabric is a real option, but not a free win

Relevant docs:
- <https://lightning.ai/docs/fabric/stable/guide/>
- <https://lightning.ai/docs/fabric/stable/api/fabric.html>

Implication:

- Fabric is a strong option **after** architecture cleanup
- it is not automatically the best first migration step

### 6. Hydra + structured config is the right answer to your config explosion

Source:
- <https://hydra.cc/docs/1.3/intro/>

Implication:

- giant experiment factory files and mega config dataclasses should not survive into v1

### 7. `uv` and `src` layout are the sane default

Sources:
- <https://docs.astral.sh/uv/concepts/projects/workspaces/>
- <https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/>

Implication:

- v1 should use:
  - `uv`
  - `pyproject.toml`
  - `src/`
  - committed lockfile

---

## Diagnosis Of The Current Repo

The current package is not bad because it has many files.

It is bad because a few files own too much of the system.

### Main oversized files

- [roadwork_classifier/train/run.py](/home/sina/projects/driver/roadwork_classifier/train/run.py)
- [roadwork_classifier/train/trainer_factory.py](/home/sina/projects/driver/roadwork_classifier/train/trainer_factory.py)
- [roadwork_classifier/config/base.py](/home/sina/projects/driver/roadwork_classifier/config/base.py)
- [roadwork_classifier/config/experiments.py](/home/sina/projects/driver/roadwork_classifier/config/experiments.py)
- [roadwork_classifier/model/cradiov4.py](/home/sina/projects/driver/roadwork_classifier/model/cradiov4.py)

### The actual architectural problems

1. **God modules**
   - one module owns many reasons to change

2. **Pipeline/artifact coupling**
   - stage execution and persistence policy are entangled

3. **Config monolith**
   - one giant schema covers everything

4. **Experiment definition in Python**
   - experiments are too code-heavy

5. **Backbone coupling**
   - implementation-specific knowledge leaks into orchestration

6. **Inference/training entanglement**
   - inference still feels too close to training concerns

7. **Weak repo hygiene**
   - embedded `.venv` in the package tree
   - no strong visible test layout
   - package and environment concerns mixed

### Important nuance

The old package still has a lot worth preserving:

- validated C-RADIOv4 PEFT path
- adapter resolution logic
- loss functions
- evaluator
- metrics
- calibration
- soup
- transforms
- LP / Stage1 / Stage2 semantics

So the answer is **not** "throw everything away".

The answer is:

- preserve the validated ML logic
- replace the architecture

---

## Design Goals For `roadwork_classifier_v1`

The v1 package should optimize for:

1. reproducibility
2. explicit stage boundaries
3. explicit artifact boundaries
4. clean config composition
5. clean backbone abstraction
6. separate inference surface
7. testable transitions
8. maintainable file sizes
9. safe resumption and evaluation
10. a clean migration path from old repo to new repo

It should **not** optimize for:

- showing off framework usage
- prematurely adopting every new PEFT paper
- one-shot giant rewrite into a different engine

---

## Framework Decision Matrix

This is the key point you pushed on, and it deserves a direct answer.

### Full Lightning Trainer

Good at:

- conventional training pipelines
- callback-driven engineering
- standard checkpoint/logging loops

Not ideal here because:

- your stage ladder is highly custom
- your artifact logic is stage-aware and safety-critical
- PEFT and stage-specific resume rules are central
- soup/calibration/final-eval are not naturally a single `fit()` lifecycle

### Lightning Fabric

Good at:

- modern custom loops
- device/precision/distributed orchestration
- explicit control over runtime

Good future candidate for this repo if:

- you want to own the loop fully
- you still want modern runtime ergonomics

### HF Trainer

Good at:

- PEFT integration
- current working parity with the old repo
- lower-risk migration

### Accelerate-only custom loop

Good at:

- explicit loops with less framework abstraction

But relative to your current codebase, it is not clearly better than:

- "HF Trainer first, modular architecture first"

### Final recommendation

For `roadwork_classifier_v1`:

#### Phase 1
- keep HF Trainer
- rebuild system boundaries

#### Phase 2
- evaluate whether Fabric is worth introducing

This is the best engineering sequence because the first problem to solve is architectural shape.

### Why this is not "forgetting Lightning"

It is not forgetting Lightning.

It is correctly sequencing decisions.

You do not gain much by replacing the trainer engine while still keeping:

- a giant orchestrator
- giant config files
- bad artifact boundaries

That would move the mess into a newer framework.

The right 2026 move is:

1. clean system shape
2. keep proven training engine initially
3. modernize runtime only when it creates real value

That is the more professional decision.

---

## Primary Scope Of v1

### First-class focus

The first serious v1 should support:

- **C-RADIOv4 first**

### Secondary focus

- DINOv3 later, if still useful for ensemble or comparison

### Deferred

- SigLIP2 as a first-class training path

Reason:

- you already know what your priority is
- the first migration wave should not be diluted
- architecture should remain generic, but implementation should stay focused

So the design should be:

- generic enough to support multiple backbones
- implemented first for C-RADIOv4

---

## The v1 Technology Stack

### Packaging and environment

- Python `>=3.12`
- `uv`
- `pyproject.toml`
- committed lockfile
- `src` layout

### Linting / formatting

- `Ruff`

### Typing

- `pyright` or `mypy`

Recommendation:
- start with `pyright` unless you already have a strong team preference otherwise

### Testing

- `pytest`

### Config

- Hydra
- Pydantic v2

### Training

- HF Trainer + PEFT initially

### Artifacts

- `safetensors`

### Optional later

- Lightning Fabric
- MLflow or W&B
- FastAPI serving
- DVC if data versioning becomes truly necessary

Do **not** treat every optional tool as mandatory on day one.

---

## Target Repository Layout

This is the recommended v1 structure.

```text
roadwork_classifier_v1/
  pyproject.toml
  uv.lock
  .python-version
  README.md
  conf/
    config.yaml
    backbone/
      cradiov4h.yaml
      dinov3h.yaml
    data/
      natix.yaml
      natix_zod.yaml
    train/
      base.yaml
      apex.yaml
      grid.yaml
      lpft_wsd.yaml
    peft/
      lora_r16.yaml
      lora_r32.yaml
      dora_r32.yaml
    runtime/
      local.yaml
      gpu.yaml
    experiment/
      cradiov4h_apex.yaml
      cradiov4h_apex_lpft_wsd.yaml
      dinov3h_apex.yaml
  src/
    roadwork_classifier_v1/
      __init__.py
      cli/
        app.py
        train.py
        eval.py
        predict.py
      config/
        __init__.py
        loader.py
        schemas/
          backbone.py
          data.py
          peft.py
          train.py
          runtime.py
          experiment.py
      data/
        __init__.py
        datamodule.py
        datasets.py
        splits.py
        transforms.py
        collators.py
        metadata.py
        quality.py
      models/
        __init__.py
        protocol.py
        head.py
        registry.py
        backbones/
          __init__.py
          cradiov4.py
          dinov3.py
          radio_common.py
        adapters/
          __init__.py
          peft_apply.py
          peft_io.py
        losses.py
        soup.py
        ema.py
      train/
        __init__.py
        context.py
        pipeline.py
        trainer.py
        optim.py
        schedulers.py
        callbacks.py
        artifacts.py
        checkpointing.py
        guards.py
        telemetry.py
        evaluator.py
        metrics.py
        stages/
          __init__.py
          smoke.py
          lp.py
          peft.py
          partial.py
          soup.py
          calibrate.py
          evaluate.py
        calibration/
          __init__.py
          ats_cp.py
          domain_aware.py
          enhanced.py
          platt.py
      infer/
        __init__.py
        exporter.py
        predictor.py
        ensemble.py
        tta.py
      serve/
        __init__.py
        app.py
        worker.py
        schemas.py
      reports/
        __init__.py
        error_mining.py
        export.py
        galleries.py
  tests/
    unit/
    integration/
    smoke/
```

---

## File Responsibility Rules

### `cli/`

Purpose:
- command entrypoints only

Should do:
- parse CLI options
- invoke config loading
- call pipeline functions

Should not do:
- stage logic
- artifact logic
- runtime policy

### `config/schemas/`

Purpose:
- validated runtime config models

Should do:
- types
- validation
- defaults

Should not do:
- compose experiments
- read files directly

### `conf/`

Purpose:
- experiment composition

Should do:
- define run variants declaratively

Should not do:
- encode Python logic

### `models/protocol.py`

Purpose:
- structural interface for all backbones

This is what removes `isinstance` coupling from the training pipeline.

### `models/backbones/radio_common.py`

Purpose:
- isolate RADIO/NVIDIA-specific runtime concerns

Examples:
- TorchHub load wrappers
- HF load wrappers if needed
- adaptor capability checks
- `[0, 1]` preprocessing contract helpers
- supported resolution helpers
- runtime version/backend normalization

This prevents NVIDIA-specific operational detail from leaking into generic pipeline code.

### `models/backbones/*`

Purpose:
- one file per backbone implementation

Should contain:
- classifier construction
- feature extraction logic
- freeze/unfreeze methods

Should not contain:
- checkpoint resume logic
- PEFT IO logic
- stage logic

### `models/adapters/*`

Purpose:
- PEFT application and IO only

Split:
- application logic
- save/load logic

### `train/stages/*`

Purpose:
- one stage file per stage

Each stage should:
- accept a `TrainContext`
- perform one stage only
- return a result object

Should not decide pipeline order.

### `train/pipeline.py`

Purpose:
- stage order and overall orchestration

This should be the only place that knows the recipe.

### `train/artifacts.py`

Purpose:
- all file layout and artifact ownership

### `train/checkpointing.py`

Purpose:
- valid checkpoint discovery
- resumability rules
- stage-aware checkpoint validation

### `train/guards.py`

Purpose:
- all run safety gates

### `train/telemetry.py`

Purpose:
- versions
- memory
- runtime snapshots

### `infer/`

Purpose:
- exported-model inference only

It should not depend on:

- Trainer
- stage sentinels
- training orchestration

### `serve/`

Purpose:
- optional serving boundary

Do not build it before exporter and predictor are clean.

---

## Config Design For v1

The old `base.py` should not survive into v1 as a giant schema.

### Correct pattern

1. Hydra composes config from YAML
2. runtime code builds a validated config object from the resolved config
3. only the validated object enters training/inference code

### Split by concern

Use distinct config schema files for:

- backbone
- data
- peft
- training
- runtime
- experiment

### Example top-level runtime config

A top-level object should compose:

- `BackboneConfig`
- `DataConfig`
- `PEFTConfig`
- `TrainingConfig`
- `RuntimeConfig`
- `ExperimentMetaConfig`

### Why this matters

Without this split:

- configs become unreviewable
- experiments become brittle
- runtime validation becomes vague

### Hydra role

Hydra should replace:

- giant Python experiment factory files

That means:

- one YAML for backbone family
- one YAML for training policy
- one YAML for PEFT policy
- one YAML for runtime profile
- small experiment override YAMLs

This makes experiment composition clean and auditable.

---

## Backbone Abstraction Design

This is the most important code-level architecture decision.

The pipeline must stop knowing about concrete classes.

### Required backbone protocol

Each backbone classifier should expose:

- `freeze_backbone()`
- `unfreeze_backbone()`
- `unfreeze_last_n(n)`
- `forward_features(pixel_values)`
- `forward(...)`
- `feature_dim`
- `backbone_name`

### Why keep the protocol even if v1 starts with C-RADIOv4 only?

Because otherwise you recreate the same trap:

- one backbone works
- orchestration learns implementation details
- later the second backbone becomes expensive to add

The protocol costs little and keeps the architecture professional.

---

## Training Architecture For v1

### Keep the stage ladder

The stage ladder itself is good:

1. smoke
2. LP
3. Stage 1 PEFT
4. Stage 2 partial
5. soup
6. calibration
7. evaluation

What was bad was the implementation shape, not the stage model.

### Stage boundaries

#### `stages/smoke.py`
- smoke run only
- smoke gate only

#### `stages/lp.py`
- LP warmup
- LP artifact handling
- LP head export
- LP gate

#### `stages/peft.py`
- adapter injection
- EVA / PiSSA init handling
- Stage 1 train/eval/save

#### `stages/partial.py`
- unfreeze policy
- Stage 2 train/eval/save
- optional Stage 2 soup checkpoint collection

#### `stages/soup.py`
- Stage 1 PEFT soup
- Stage 2 full-model soup

#### `stages/calibrate.py`
- calibrator fit
- threshold save

#### `stages/evaluate.py`
- final eval only

### TrainContext

Use one context object instead of passing many independent variables.

Suggested contents:

- `config`
- `run_dir`
- `datasets`
- `processor`
- `model`
- `artifacts`
- `runtime`
- `calibrator`

And use explicit result objects for each stage.

---

## Artifact And Checkpoint Design

This is where the old repo had some of its most painful bugs.

### Rules for v1

1. every stage gets isolated output ownership
2. every stage gets explicit completion metadata
3. resume logic is stage-aware
4. evaluation never silently falls back across stage boundaries

### Recommended artifact ownership

- `runs/<name>/smoke/`
- `runs/<name>/lp/`
- `runs/<name>/stage1/`
- `runs/<name>/stage2/`
- `runs/<name>/final/`

Do not put unrelated stage checkpoints into a shared `checkpoint-*` namespace.

### `artifacts.py`

Should know:

- where things live
- naming conventions
- how to locate stage outputs
- how to save/load stage outputs

### `checkpointing.py`

Should know:

- checkpoint validation
- PEFT checkpoint requirements
- full-model checkpoint requirements
- how to find latest valid checkpoint
- stage-specific compatibility rules

### `guards.py`

Should know:

- smoke gate
- LP gate
- PEFT trainability gate
- disk preflight
- stage artifact consistency checks

---

## Inference Design For v1

### Core rule

Inference consumes:

- exported inference artifacts

It does **not** consume:

- Trainer logic
- stage sentinels
- training orchestration
- PEFT stage policy

### Inference flow

1. export finalized model artifact
2. predictor loads exported artifact
3. ensemble combines predictor outputs
4. optional serve layer exposes predictor

### C-RADIOv4-first note

For a C-RADIOv4-first v1:

- keep RADIO-specific operational details inside the backbone implementation or a `radio_common` helper
- keep the predictor API generic
- do not let TorchHub-specific mechanics leak into `infer/predictor.py`

### Export

Use exported `safetensors` wherever practical.

Keep export separate from:

- training checkpoints
- stage artifacts

That creates a clean production boundary.

---

## Serving Design (Optional Phase)

Do not make this phase mandatory before the training/inference core is clean.

When you do build it:

- `serve/app.py`
- `serve/worker.py`
- `serve/schemas.py`

### app
- HTTP surface

### worker
- model lifecycle
- batching if needed
- actual prediction execution

### schemas
- request/response contract

### Async batching note

If you later serve continuous image streams, add batching in the worker layer, not the FastAPI route layer.

That keeps batching policy isolated and replaceable.

---

## Tracking And Experiment Logging

Do not add both MLflow and W&B on day one.

Pick one later.

### Recommendation

Architecture first.

Then add a thin tracking adapter.

### If you want infra-style control
- MLflow

### If you want team dashboard ergonomics
- W&B

For v1 architecture, the important part is:

- do not hard-code one vendor through the whole codebase before the system is stable

---

## What To Keep From The Old Repo

These should mostly be migrated, not reinvented:

- `model/losses.py`
- `model/soup.py`
- `model/ema.py`
- `train/evaluator.py`
- `train/metrics.py`
- `train/calibration/*`
- `data/transforms.py`
- `data/splits.py`
- `data/metadata.py`
- validated C-RADIOv4 adapter resolution logic
- validated PEFT save/load logic
- validated LP / Stage1 / Stage2 semantics

### What to simplify while migrating

- SigLIP2 becomes optional, not a design driver
- old config monolith goes away
- experiment factories go away
- artifact and checkpoint logic gets centralized
- CLI gets rebuilt from scratch

---

## What Not To Carry Into v1

Do not carry over:

1. giant mutable mega-config
2. giant pipeline function
3. artifact policy inline in stage code
4. backbone-specific orchestration via `isinstance`
5. mixed training and inference boundaries
6. embedded environment directories in the package tree
7. giant Python experiment factory registry

---

## Tooling Baseline For v1

### `pyproject.toml`

Use it for:

- package metadata
- dependencies
- dev dependencies
- Ruff config
- pytest config
- static typing config

Do not keep `requirements.txt` as the primary package-management story.

### `uv`

Use it for:

- env creation
- dependency resolution
- lockfiles
- script execution

### `Ruff`

Use Ruff for:

- lint
- import sort
- formatting

### Typing

Choose one primary checker:

- `pyright`
- or `mypy`

Do not run two type-checking cultures at once unless you have a very strong reason.

### Tests

At minimum:

- `tests/unit/`
- `tests/integration/`
- `tests/smoke/`

---

## Required Tests For v1

At minimum, add tests for:

1. config validation
2. Hydra experiment resolution
3. protocol-compatible model registry behavior
4. checkpoint validation
5. LP -> Stage1 handoff
6. Stage2 artifact presence safety
7. evaluation fallback safety
8. one tiny end-to-end smoke run

These tests matter more than many style-only refactors.

---

## Migration Strategy

Do not rewrite everything at once.

### Phase 0 — new repo shell

Create:

- `roadwork_classifier_v1/`
- new `pyproject.toml`
- `src/`
- `conf/`
- `tests/`

No ML migration yet.

### Phase 1 — foundations

Implement:

- config schemas
- Hydra loader
- protocol
- registry
- TrainContext
- artifacts
- checkpointing
- guards
- telemetry
- CLI shell

Still no major model migration yet.

### Phase 2 — migrate stable utility logic

Move:

- transforms
- splits
- metadata
- losses
- soup
- EMA
- evaluator
- calibration

These are low-risk and help the new package become useful quickly.

### Phase 3 — migrate backbones

Migrate in this order:

1. C-RADIOv4
2. DINOv3
3. optional SigLIP2

That matches your current priority and still leaves room for future ensemble work.

### Phase 4 — migrate stages

Implement:

- smoke
- LP
- Stage 1 PEFT
- Stage 2 partial
- soup
- calibrate
- evaluate

### Phase 5 — inference and export

Add:

- exporter
- predictor
- ensemble

### Phase 6 — optional serving

Add:

- FastAPI serving if needed

### Phase 7 — tracking and runtime modernization

Only after architecture is stable:

- choose a tracking backend
- decide whether Fabric migration is worth it

---

## First Runnable Milestone

The first real milestone should be:

1. C-RADIOv4 only
2. one experiment
3. smoke + LP + Stage 1 only
4. artifact safety and checkpoint safety working
5. tests for the critical boundaries

That proves the new architecture is real without trying to migrate the entire world at once.

### v1 is alive when it can

- load one Hydra experiment
- build one C-RADIOv4 model through the protocol registry
- run smoke
- run LP
- run Stage 1 PEFT
- save/load artifacts correctly
- resume correctly
- evaluate safely
- pass the boundary tests

---

## Cutover Criteria

Only consider moving active work from old package to v1 when v1 can:

1. run one C-RADIOv4 experiment end-to-end
2. reproduce expected stage artifacts
3. resume safely
4. evaluate safely
5. export a merged inference artifact
6. load the exported artifact for prediction
7. pass the architecture-critical tests

After that:

- add DINOv3 if still needed
- keep the old package only as fallback and reference

---

## Exact Execution Order

### Step 1
Create:

- `roadwork_classifier_v1/`
- `pyproject.toml`
- `src/`
- `conf/`
- `tests/`

### Step 2
Implement:

- config schemas
- Hydra loader
- protocol
- registry

### Step 3
Implement:

- artifacts
- checkpointing
- guards
- telemetry

### Step 4
Implement:

- pipeline
- smoke stage
- LP stage
- PEFT stage

### Step 5
Migrate C-RADIOv4 and validate one full Stage 1 run

### Step 6
Add Stage 2 + soup + calibration

### Step 7
Add exporter + predictor

### Step 8
Add DINOv3 only if you still want it

### Step 9
Add optional serve layer

### Step 10
Add optional tracking backend

---

## Final Recommendation

The best 2026-professional move for you is:

- build `roadwork_classifier_v1` in parallel
- make it **C-RADIOv4-first**
- keep HF Trainer initially
- use Hydra + Pydantic + `src` layout + `uv`
- use Protocols instead of `isinstance`
- split pipeline/artifacts/checkpointing/guards/telemetry/stages
- separate inference from training completely
- add DINOv3 later only if it still helps

This is better than:

- patching the old package forever
- rewriting everything into full Lightning immediately
- migrating every backbone at once
- adding many new model tricks before the architecture is clean

---

## Immediate Next Action

The right first implementation milestone is:

1. create `roadwork_classifier_v1/`
2. create:
   - `pyproject.toml`
   - `src/roadwork_classifier_v1/`
   - `conf/`
   - `tests/`
3. implement:
   - `models/protocol.py`
   - `models/backbones/radio_common.py`
   - `config/schemas/*`
   - `train/context.py`
   - `train/artifacts.py`
   - `train/checkpointing.py`
   - `train/guards.py`
   - `train/telemetry.py`
   - `train/pipeline.py`
   - `cli/app.py`
4. then migrate C-RADIOv4 model and Stage 1 flow

That is the correct base.

Everything else should build on top of that.

---

## What The Current Plan Still Needed

The earlier version of this document was strong on **architecture**, but too light on the **ML strategy layer**.

That gap matters because a perfect codebase shape does not guarantee a strong model.

So the v1 plan must also define:

1. the concrete C-RADIOv4-first training stack
2. the package/runtime pins
3. the PEFT decision ladder
4. the scheduler and optimizer policy
5. the checkpoint and export policy
6. the inference and serving policy
7. the experiment tracking policy
8. the rule for when DINOv3 is worth adding later

This section fills that gap.

---

## C-RADIOv4-First ML Strategy Layer

> Canonical note: this section is rationale. Final implementation follows `Canonical v1 Decisions`, `Addendum v2`, and `Addendum v3`.

### What the first serious v1 model should be

The first serious v1 model should be:

- **C-RADIOv4-H**
- image-only classifier
- PEFT-first
- LP warmup + Stage 1 PEFT + optional Stage 2 partial
- post-training soup + calibration

Do **not** begin v1 by trying to support:

- every backbone equally
- every PEFT paper variant
- every serving mode

The correct order is:

1. one first-class backbone
2. one first-class training path
3. one clean export path
4. then optional expansion

### Why C-RADIOv4-first is reasonable

Official sources support it:

- C-RADIOv4 is a real released model
- it is multi-teacher distilled from strong vision teachers
- it includes the kind of representation breadth that makes it a strong first backbone

Sources:

- <https://arxiv.org/abs/2601.17237>
- <https://huggingface.co/nvidia/C-RADIOv4-H>
- <https://github.com/NVlabs/RADIO>
- <https://docs.voxel51.com/plugins/plugins_ecosystem/cradiov4.html>

### What not to promise

No 2026 plan can honestly guarantee **99% MCC or 99% accuracy** from architecture alone.

What a correct plan can do is:

- maximize your probability of getting there
- reduce wasted runs
- avoid broken training states
- create the cleanest path to ensemble/post-training gains later

So the v1 plan should aim for:

- best single-backbone C-RADIOv4 path first
- then clean expansion if later needed

---

## Runtime And Package Baseline For v1

These should be written into the v1 implementation plan explicitly.

### Python

- `>=3.12`

Reason:
- modern typing
- cleaner tooling support
- better ecosystem alignment in 2026

### Packaging

- `uv`
- `pyproject.toml`
- committed lockfile
- `src` layout

### Core training/runtime packages

The v1 baseline should explicitly pin a modern but sane stack, not just "latest anything".

Recommended baseline policy:

- PyTorch `>=2.7`
- torchvision matched to torch
- Transformers pinned to a modern stable range that is validated against your stack
- PEFT pinned to a validated modern range
- `safetensors`
- `datasets`
- `accelerate`
- `timm`
- `albumentations`
- `scikit-learn`

### Why explicit version policy matters

Your current repo and notes already show that:

- PEFT behavior changes matter
- checkpoint format assumptions matter
- Trainer behavior matters
- `torch.compile` behavior matters

So v1 should not say only "use latest".
It should say:

- use current validated major versions
- pin where known regressions exist
- lock the environment

---

## PEFT Strategy For v1

> Canonical note: this earlier PEFT section is superseded by `Canonical v1 Decisions` and `W. PEFT Method Ladder`. Keep it as rationale only.

This is one of the most important missing pieces.

### Day-1 PEFT default

The first v1 default should **not** try to support every 2026 adapter variant.

It should start with:

- LoRA or DoRA
- explicit target module policy
- explicit rank policy
- explicit initialization policy

### Recommendation for v1 default

Use this as the first-class v1 PEFT policy:

- method: **LoRA or DoRA**
- target modules: explicit C-RADIOv4 vision blocks only
- text-side exclusion mandatory
- rank: start with your currently validated family, then compare `r=16` vs `r=32`
- broad vs `qkv+proj` comparison preserved as an experiment layer

### Why not lead with every new 2025–2026 PEFT paper

Because there are too many:

- DoRA
- DeLoRA
- GraLoRA
- GoRA
- Null-LoRA
- AuroRA
- RandLoRA

The right 2026 engineering move is:

1. preserve one stable first-class PEFT path
2. create extension points for future variants
3. do not make exotic variants mandatory in the first clean architecture milestone

### What to design for now

The architecture should make it easy to add these later.

That means:

- `PEFTConfig` must be expressive enough for:
  - method
  - rank
  - alpha
  - dropout
  - target resolution mode
  - init method
  - optional variant-specific flags

But only a small subset should be active in the first milestone.

### Practical v1 PEFT design requirement

The new PEFT application layer should be capable of supporting:

- LoRA
- DoRA
- optional future variants

without needing stage-pipeline rewrites.

That is the 2026-correct design principle.

---

## Optimizer And Scheduler Policy For v1

> Canonical note: this earlier scheduler section is superseded by `Canonical v1 Decisions`, `D. Scheduler And Optimizer Policy`, and `Y. WSD-S And Branchable Cooldown Doctrine`.

The system-design plan also needs a concrete optimization layer.

### Scheduler

The v1 plan should explicitly support:

- cosine
- linear
- constant
- WSD

And it should explicitly state:

- **WSD is the preferred PEFT schedule option**
- Stage 2 may still intentionally use cosine depending on the unfreeze policy

The architecture already has space for this, but the plan should say it clearly.

### Why WSD matters

WSD is not just a nice-to-have.

For PEFT-style training, the stable phase is useful because adapters need time at peak LR before final decay.

So the v1 plan should explicitly treat WSD as:

- a first-class scheduler in the training architecture
- not an afterthought

### Optimizer

The v1 plan should explicitly support:

- AdamW as baseline
- fused AdamW where available
- optimizer grouping as a separate design concern

Optional later:

- C-AdamW or other optimizer experiments

But those should not be required for the first architecture milestone.

### Required architectural boundary

Optimizer logic must live in:

- `train/optim.py`

Scheduler logic must live in:

- `train/schedulers.py`

not inside the trainer assembly file.

---

## Artifact Policy Must Explicitly Include These Rules

The architecture plan already says artifacts should be isolated, but it should be more explicit.

### Required artifact rules

1. no stage shares resume namespace with another stage
2. no evaluation silently falls back across stage boundaries
3. no checkpoint is treated as resumable without validation
4. exported inference artifacts are separate from training stage artifacts
5. stage completion metadata is explicit and stage-local

### Export policy

The plan should say:

- training checkpoints are for training
- exported model artifacts are for inference
- do not use raw stage checkpoints as your inference interface

That distinction is critical.

---

## Inference And Serving Strategy Should Be More Explicit

The current plan says inference is separate, which is correct, but it should specify the order of maturity.

### Phase 1 inference target

Build:

- exporter
- predictor

Do **not** build serving first.

### Phase 2 inference target

Build:

- ensemble
- optional TTA

### Phase 3 serving target

Build:

- FastAPI app
- worker abstraction
- optional batching

### C-RADIOv4-specific inference requirement

The predictor surface should remain generic, but the backbone-specific load/runtime details must stay behind:

- `models/backbones/cradiov4.py`
- `models/backbones/radio_common.py`

That is how you stop NVIDIA-specific runtime behavior from polluting the product surface.

---

## Experiment Tracking Policy Is Missing A Decision Rule

The plan says "pick one later", which is directionally right, but the final plan should include the decision rule.

### Recommendation

For v1:

- do **not** block architecture on tracking
- define a minimal tracking interface
- wire one backend after the pipeline is stable

### Decision rule

Choose **MLflow** if:

- you want infra-style control
- you want local/self-hosted artifact lineage
- you want fewer external dependencies

Choose **W&B** if:

- your priority is experiment dashboarding and run comparison speed

### Important addition to the plan

The architecture should not let tracking backend choice leak everywhere.

Use:

- a thin logging/tracking adapter layer

instead of hard-coding a vendor across the stage code.

---

## The Plan Needs An Explicit “What To Do With DINOv3 Later” Rule

Right now “DINOv3 later” is directionally right, but incomplete.

The plan should say **when** DINOv3 should be added.

### Recommended decision rule

Add DINOv3 later only if one of these becomes true:

1. the best single-backbone C-RADIOv4 path plateaus below target
2. calibrated post-training improvements stop giving meaningful returns
3. error analysis shows a complementary failure pattern that a second backbone is likely to help
4. you are ready to pursue ensemble gains

That way, DINOv3 becomes a deliberate second wave, not a vague “later”.

---

## What To Do With SigLIP2

This also needs to be more explicit in the plan.

### Recommendation

SigLIP2 should be:

- supported only as an optional future extension
- not migrated in the first serious v1 wave

### Why

- you do not want it as a priority
- it should not shape the architecture
- the first wave should stay focused on C-RADIOv4

The plan should say this directly.

---

## Missing Operational Layer

The plan is strong on architecture but should say more about operational engineering.

### Add explicit sections for:

1. repo hygiene rules
2. dependency pinning policy
3. release/cutover policy
4. migration acceptance tests
5. model export compatibility rules

### Examples of concrete operational rules to add

- no file over ~250 lines without justification
- no new god config
- no new stage-specific resume logic outside artifact/checkpoint modules
- predictor must never import Trainer
- stage code must not decide global artifact layout

These rules keep v1 from drifting back into the same shape as v0.

---

## Missing Test Strategy Depth

The current plan lists required tests, which is good, but it should distinguish:

### Unit tests

- schema validation
- protocol behavior
- checkpoint validation
- artifact path generation

### Integration tests

- LP -> Stage1 handoff
- Stage2 artifact safety
- evaluate fallback safety

### Smoke end-to-end tests

- one tiny C-RADIOv4 run path
- one export -> predictor path

This is a useful improvement to the plan because it ties tests to architectural risk.

---

## Missing Acceptance Criteria For The Architecture Itself

The plan has cutover criteria, but the architecture section should also say what success looks like structurally.

### Structural acceptance criteria to add

1. no pipeline file above the agreed line budget
2. no `isinstance` routing in orchestration
3. no cross-stage artifact pollution possible by construction
4. one command can run one experiment end-to-end from config composition
5. one command can export a trained model for inference
6. inference path can run without PEFT training internals

These are the criteria that tell you the redesign is not just “prettier code”, but a better system.

---

## Final Verdict On `upgrade_v1.md`

### What it already does well

It is already strong at:

- package structure
- system boundaries
- module responsibilities
- migration order
- toolchain direction
- C-RADIOv4-first prioritization

### What it was still missing

It was still missing:

1. explicit ML strategy layer
2. explicit optimizer/scheduler policy
3. explicit PEFT decision ladder
4. explicit export/inference maturity order
5. explicit tracking decision rule
6. explicit DINOv3-later decision criterion
7. stronger operational rules
8. clearer test stratification

### Honest final answer

So:

- **No**, the earlier version was not yet the “complete as hell” final plan.
- **Yes**, it was a strong architecture plan.
- **To become the best plan**, it needed the additions above.

That is what I would add to the plan before treating it as the final master blueprint.

---

## What I Would Add To The Plan Now

If you want the shortest exact list of what should be added to `upgrade_v1.md`, it is:

1. a new section: `C-RADIOv4-First ML Strategy Layer`
2. a new section: `Runtime And Package Baseline`
3. a new section: `PEFT Strategy For v1`
4. a new section: `Optimizer And Scheduler Policy`
5. a new section: `Inference And Serving Maturity Order`
6. a new section: `Tracking Decision Rule`
7. a new section: `When DINOv3 Gets Added`
8. a new section: `Operational Rules`
9. a new section: `Test Strategy By Risk Level`
10. a new section: `Architecture Acceptance Criteria`

Those additions would turn it from:

- “strong architecture document”

into:

- “complete v1 system + ML strategy master plan”

---

# Integrated Final v1 Additions

The sections below are part of the final v1 plan. They are not optional notes.

They define the missing ML strategy, runtime policy, operational policy, and acceptance criteria that must sit alongside the architecture plan.

---

## 1. C-RADIOv4-First ML Strategy Layer

### Primary objective

The first `roadwork_classifier_v1` training target is:

- C-RADIOv4-H
- image-only binary classifier
- C-RADIOv4 feature path with strict image preprocessing contract
- PEFT-first adaptation
- LP warmup
- Stage 1 PEFT
- optional Stage 2 partial unfreeze
- soup
- calibration
- final export

### Why this is the correct first target

C-RADIOv4 already bundles multiple strong teacher signals into one NVIDIA backbone family. That means the initial v1 should exploit that first rather than spending migration energy on multiple parallel backbones immediately.

The first target is not:

- DINOv3
- SigLIP2
- ensemble
- serving

Those can come later.

### First v1 C-RADIOv4 recipe

The first runnable recipe should preserve the known-good old behavior:

- TorchHub or official C-RADIOv4 load path behind a clean backbone interface
- feature mode equivalent to the current dual/adaptor path if available
- `[0, 1]` image input contract
- nearest supported resolution handling
- vision-only PEFT target resolution
- explicit text-side exclusion
- PEFT trainability guard
- gradient audit guard

### What must not regress

The v1 C-RADIOv4 path must preserve these validated old-repo fixes:

- no text-side LoRA leakage
- no `lora=0` optimizer state
- no wrong input-grad hook target
- no silent missing LoRA gradients
- no shared LP/Stage1 checkpoint namespace
- no silent Stage2 fallback to Stage1 artifacts

### Success metric hierarchy

For all C-RADIOv4 runs, select by:

1. `eval_mcc`
2. `eval_natix_reward_opt`
3. `eval_balanced_accuracy`
4. `eval_auroc`
5. runtime stability

Do not select by plain accuracy alone.

### Target realism

Do not write the plan as if 99% is guaranteed.

The right goal is:

- maximize the single C-RADIOv4 result first
- then add post-training improvements
- then decide whether a second backbone is worth the cost

---

## 2. Runtime And Package Baseline

### Required baseline

`roadwork_classifier_v1` should start with:

- Python `>=3.12`
- `uv`
- `pyproject.toml`
- committed lockfile
- `src` layout
- `Ruff`
- `pytest`
- one static type checker
- `safetensors`

### Dependency policy

Do not use unbounded "latest everything" as the package policy.

Use:

- modern version ranges
- explicit compatibility constraints
- lockfile
- reproducible environment

### Package groups

Use dependency groups:

- core
- train
- infer
- serve
- dev

Recommended shape:

```toml
[project.optional-dependencies]
train = [
  "torch",
  "torchvision",
  "transformers",
  "peft",
  "accelerate",
  "datasets",
  "timm",
  "albumentations",
]
infer = [
  "torch",
  "safetensors",
  "pillow",
]
serve = [
  "fastapi",
  "uvicorn[standard]",
  "python-multipart",
]
dev = [
  "ruff",
  "pytest",
  "pyright",
]
```

The key principle:

- inference installs should not require the entire training stack unless absolutely necessary

### Repo hygiene rules

v1 must not include:

- `.venv`
- `.ruff_cache`
- egg-info
- generated checkpoints
- run artifacts
- local dataset copies
- stale research notes inside the importable package tree

---

## 3. PEFT Strategy For v1

### First-class supported methods

v1 should support these first:

- LoRA
- DoRA

The config should be extensible for:

- DeLoRA
- GraLoRA
- other future PEFT variants

but those should not be day-one required methods.

### Why not make every new adapter variant first-class immediately

Because v1’s first job is to establish:

- clean architecture
- clean C-RADIOv4 path
- safe artifacts
- reproducible runs

Adding many PEFT variants before that increases the search space and slows the migration.

### PEFT config schema requirements

`PEFTConfig` must include:

- `method`
- `r`
- `alpha`
- `dropout`
- `target_modules`
- `target_resolution_mode`
- `exclude_modules`
- `init_lora_weights`
- `use_rslora`
- `use_dora`
- `modules_to_save`

Optional future fields:

- `variant`
- `rank_pattern`
- `alpha_pattern`
- `eva_config`
- `loftq_config`
- `variant_kwargs`

### C-RADIOv4 target resolution policy

For C-RADIOv4:

- never use naive broad suffix matching across the whole model
- resolve exact targets inside the intended vision transformer path
- exclude text modules defensively
- fail loudly if trainable LoRA lands under text modules

### PEFT preflight

Before training starts, assert:

- LoRA tensors exist
- trainable LoRA tensors exist
- LoRA tensors are in optimizer groups
- no trainable text-side LoRA exists
- hook target is valid if gradient checkpointing needs it

### PEFT grad audit

During first optimizer step:

- audit LoRA gradients
- fail or warn loudly depending on config

For production v1:

- prefer fail-fast for invalid PEFT runs

---

## 4. Optimizer And Scheduler Policy

### Scheduler support

v1 must support:

- cosine
- linear
- constant
- WSD

### WSD role

WSD should be a first-class scheduler for Stage 1 PEFT.

Why:

- adapter training benefits from a stable LR plateau
- checkpoint branchability is useful for long rented-GPU runs
- it gives cleaner control over late-stage decay

### Stage 2 scheduler

Stage 2 may intentionally use cosine even if Stage 1 uses WSD.

Reason:

- Stage 2 activates backbone parameters
- freshly unfrozen parameters often need smoother decay
- WSD’s sharp cooldown may be too aggressive for partial unfreeze

This must be documented in config and code.

### Optimizer support

Baseline:

- AdamW
- fused AdamW when supported

Optional later:

- C-AdamW or other optimizer experiments

Do not make optimizer experiments part of the first v1 migration.

### Optimizer grouping

Optimizer logic belongs in:

- `train/optim.py`

Scheduler logic belongs in:

- `train/schedulers.py`

Trainer assembly belongs in:

- `train/trainer.py`

No single trainer factory should own all three indefinitely.

---

## 5. Inference And Serving Maturity Order

### Phase 1: export and local prediction

Build first:

- `infer/exporter.py`
- `infer/predictor.py`

The exported artifact must be independent from training-stage internals.

### Phase 2: ensemble and TTA

Add after predictor works:

- `infer/ensemble.py`
- `infer/tta.py`

### Phase 3: serving

Add only after export/predictor are stable:

- `serve/app.py`
- `serve/worker.py`
- `serve/schemas.py`

### Serving design rules

- FastAPI route handles HTTP only
- worker owns model lifecycle
- batching lives in worker, not route
- predictor API remains independent from serving framework

### C-RADIOv4 inference rule

RADIO-specific load/runtime logic must stay behind:

- `models/backbones/cradiov4.py`
- `models/backbones/radio_common.py`

Do not leak TorchHub/HF backend logic into:

- `infer/predictor.py`
- `serve/app.py`

---

## 6. Tracking Decision Rule

### Do not block v1 on tracking

The first v1 milestone should not require MLflow or W&B.

It should provide a thin tracking interface.

### Choose MLflow if:

- you want self-hosted artifact lineage
- you want more infra control
- you want fewer external SaaS assumptions

### Choose W&B if:

- live dashboards and comparison UI are most important
- you want faster visual run comparison

### Architecture rule

Tracking backend choice must not leak into every stage file.

Use:

- `train/tracking.py`

or:

- `train/telemetry.py` plus a backend adapter

---

## 7. DINOv3-Later Decision Rule

DINOv3 should be migrated later only if one of these is true:

1. best single C-RADIOv4 path plateaus below target
2. C-RADIOv4 post-training improvements stop helping
3. error analysis shows DINOv3 is likely to fix a complementary failure mode
4. you are ready for ensemble work

Do not migrate DINOv3 just because it exists.

Do migrate it if:

- it has a clear role in improving final performance

This keeps v1 focused.

---

## 8. SigLIP2 Policy

SigLIP2 should be:

- deferred
- optional
- not part of first migration

Reason:

- you do not want it as a priority
- C-RADIOv4 already incorporates SigLIP2 teacher signal
- migrating SigLIP2 first would dilute the C-RADIOv4-first plan

If SigLIP2 returns later, it should enter through:

- the same backbone protocol
- a separate Hydra experiment group
- no changes to core pipeline code

---

## 9. Operational Rules

These rules stop v1 from becoming v0 again.

1. no file over ~250 lines without justification
2. no stage logic in CLI files
3. no artifact layout logic inside stage implementation files
4. no direct `isinstance` routing in pipeline code
5. no training-stage internals in predictor code
6. no shared checkpoint namespace between stages
7. no silent fallback from later-stage artifacts to earlier-stage artifacts
8. no experiment definitions as giant Python factories
9. no unvalidated runtime config entering training
10. no optional tools hardcoded everywhere before architecture is stable

---

## 10. Test Strategy By Risk Level

### Unit tests

Required:

- config schema validation
- Hydra experiment resolution
- artifact path generation
- checkpoint validation
- PEFT target resolution
- Natix reward objective

### Integration tests

Required:

- LP -> Stage 1 handoff
- Stage 1 PEFT artifact save/load
- Stage 2 artifact safety
- evaluate fallback failure behavior
- export -> predictor load

### Smoke tests

Required:

- one tiny C-RADIOv4 smoke path
- one config load + model build path
- one predictor path with dummy image

### Why this matters

These tests target the exact bugs your old repo already experienced:

- wrong gradient path
- wrong optimizer grouping
- wrong artifact fallback
- wrong stage resume
- wrong inference/training coupling

---

## 11. Architecture Acceptance Criteria

The v1 architecture is acceptable only when:

1. C-RADIOv4 can run smoke + LP + Stage 1 from one Hydra experiment
2. each stage writes only to its own artifact directory
3. Stage 1 cannot resume from LP checkpoints
4. evaluate cannot silently load the wrong model
5. predictor can run without importing Trainer
6. PEFT preflight catches invalid adapter states before training
7. all critical transition tests pass
8. C-RADIOv4 model code is isolated from pipeline code
9. config is composed declaratively, not through giant Python factories
10. old package can remain as fallback while v1 proves itself

---

## 12. Final Complete v1 Definition

The complete `roadwork_classifier_v1` plan is:

- C-RADIOv4-first
- HF Trainer + PEFT first
- optional Fabric later
- Hydra + Pydantic config
- uv + src layout
- Ruff + pytest + type checking
- explicit stages
- explicit artifacts
- explicit guards
- explicit telemetry
- exported inference artifacts
- predictor independent from training
- DINOv3 only if justified by results
- SigLIP2 deferred

That is the complete 2026 direction.

## Old → New Migration Map

### Config

- old [base.py](/home/sina/projects/driver/roadwork_classifier/config/base.py)
  - split into `config/schemas/*`

- old [experiments.py](/home/sina/projects/driver/roadwork_classifier/config/experiments.py)
  - replaced by Hydra YAML under `conf/`

### Train

- old [run.py](/home/sina/projects/driver/roadwork_classifier/train/run.py)
  - split into:
    - `cli/train.py`
    - `train/pipeline.py`
    - `train/stages/*`
    - `train/artifacts.py`
    - `train/checkpointing.py`
    - `train/guards.py`
    - `train/telemetry.py`

- old [trainer_factory.py](/home/sina/projects/driver/roadwork_classifier/train/trainer_factory.py)
  - split into:
    - `train/trainer.py`
    - `train/optim.py`
    - `train/schedulers.py`
    - `train/callbacks.py`

### Models

- old [cradiov4.py](/home/sina/projects/driver/roadwork_classifier/model/cradiov4.py)
  - move to `models/backbones/cradiov4.py`

- old [dinov3.py](/home/sina/projects/driver/roadwork_classifier/model/dinov3.py)
  - migrate later to `models/backbones/dinov3.py`

- old [siglip2.py](/home/sina/projects/driver/roadwork_classifier/model/siglip2.py)
  - optional migration only

- old [adapters.py](/home/sina/projects/driver/roadwork_classifier/model/adapters.py)
  - split into:
    - `models/adapters/peft_apply.py`
    - `models/adapters/peft_io.py`

- old [registry.py](/home/sina/projects/driver/roadwork_classifier/model/registry.py)
  - migrate to protocol-based registry

### Inference

- old [predict.py](/home/sina/projects/driver/roadwork_classifier/infer/predict.py)
  - split into:
    - `infer/exporter.py`
    - `infer/predictor.py`
    - optional `serve/app.py`

---

## What To Exclude Immediately

Do not copy into v1:

- `.venv`
- `.ruff_cache`
- egg-info
- environment/build artifacts
- stale package-local caches
- old CLI wiring blindly

Only migrate source logic intentionally.

---

## Final Addendum — Complete 2026 Accuracy And Reliability Layer

This section integrates the remaining items from:

- [improvement.md](/home/sina/projects/driver/docs/improvement.md)
- [improvment12.md](/home/sina/projects/driver/docs/improvment12.md)

The earlier sections define the clean v1 architecture.

This section defines the ML strategy that the architecture must support.

The goal is not to add every research idea blindly.

The goal is to make v1 capable of:

- reliable C-RADIOv4 training
- reproducible ablation
- safe long GPU runs
- calibrated deployment decisions
- systematic movement toward the highest possible MCC/Natix reward

### Non-Negotiable Accuracy Principle

The v1 codebase must separate:

- training correctness
- model recipe selection
- deployment threshold selection
- inference acceleration

Do not mix these concerns.

The old repo repeatedly suffered because these concerns were mixed in the same files.

v1 must make invalid training impossible before it tries to be clever.

---

## A. C-RADIOv4 Feature Policy

### Primary model

The first v1 model path is:

- C-RADIOv4-H
- image-only classifier
- no text-side LoRA
- no separate SigLIP2 model in the first migration
- DINOv3 only after C-RADIOv4 is fully tested

### C-RADIO adaptor policy

C-RADIOv4 has adaptor outputs and internal text-capable components.

For roadwork classification, v1 must treat those carefully.

Required behavior:

- use image features only
- keep LoRA only on the C-RADIO vision transformer
- exclude any `.text_model.` module from adapter injection
- fail if any trainable LoRA parameter lands under text modules
- keep RADIO/TorchHub/HF backend details behind `models/backbones/cradiov4.py`

### Feature mode to support

v1 must support these feature modes explicitly:

- `siglip_summary`
- `dinov3_summary_or_pooled`
- `dual_blend`

The first production candidate should preserve the validated old-repo behavior:

- `dual_blend`

But v1 must make `siglip_summary` an easy ablation because C-RADIOv4 image-level classification signal may be strongest there.

Do not hardcode this decision inside the model class.

Put it in config:

```yaml
model:
  name: cradiov4_h
  feature_mode: dual_blend
  input_resolution: 512
```

### Why not migrate SigLIP2 separately first

Do not start v1 with a separate SigLIP2 backbone.

Reason:

- C-RADIOv4 already incorporates SigLIP2 teacher signal
- separate SigLIP2 migration adds complexity before the C-RADIO path is exhausted
- the old repo already proved text-side LoRA is not useful for image-only classification

SigLIP2 can return later only as:

- a separate Hydra experiment group
- a separate backbone implementation
- no changes to the core pipeline

---

## B. PEFT Strategy For C-RADIOv4

> Canonical note: this section is superseded by `W. PEFT Method Ladder` for final PEFT method ordering and promotion rules.

### Day-1 PEFT baseline

The first v1 baseline should be conservative and official-library-first:

```yaml
peft:
  method: lora
  r: 64
  alpha: 64
  dropout: 0.05
  target_modules:
    - attn.qkv
    - attn.proj
    - mlp.fc1
    - mlp.fc2
  exclude_modules:
    - text_model
  init_lora_weights: pissa_niter_16
```

Reason:

- this keeps the validated target set
- this keeps official PEFT behavior
- this avoids custom adapter research code before v1 correctness is proven

### First serious ablation

After the baseline is valid, run:

```yaml
peft:
  method: dora
  r: 64
  alpha: 64
  dropout: 0.05
  target_modules:
    - attn.qkv
    - attn.proj
    - mlp.fc1
    - mlp.fc2
  exclude_modules:
    - text_model
  init_lora_weights: pissa_niter_16
```

Reason:

- DoRA is a stronger PEFT candidate for large vision backbones
- it is still part of the PEFT ecosystem
- it keeps the same training pipeline

### What not to make default yet

Do not make these required on day one:

- custom LoRAM implementation
- RefLoRA
- GraLoRA
- GoRA
- AuroRA
- RandLoRA
- DeLoRA

They are allowed as future research branches only if:

- official PEFT support exists in the installed version
- the baseline and DoRA runs are already valid
- the added method does not bypass the v1 PEFT guardrails

### PEFT preflight gates

Before training, v1 must fail hard if:

- LoRA trainable tensor count is zero
- optimizer LoRA parameter count is zero
- any trainable LoRA tensor is under `.text_model.`
- no valid C-RADIO vision stem hook is registered when gradient checkpointing is active
- `torch_compile=True` is requested for C-RADIO PEFT without an explicit override

These checks belong in:

- `train/guards.py`
- `models/adapters/peft_apply.py`

They do not belong in the CLI.

---

## C. LoRA Initialization Policy

> Canonical note: this section is superseded by `W. PEFT Method Ladder`. Final policy: PiSSA for compatibility baseline, LoRAM as required branch, EVA only for final ceiling run or controlled ablation.

### Default

Use official PEFT initialization first:

- `pissa_niter_16`

Reason:

- it is practical
- it avoids a long EVA preprocessing step during early v1 runs
- it is not custom code
- it already fits the current C-RADIO workflow

### Final ceiling run

Use EVA only after the recipe is selected:

```yaml
peft:
  init_lora_weights: eva
```

EVA should not be used for every exploratory run because it adds setup time and makes quick comparisons slower.

### Research-only init branch

If PEFT exposes newer initialization methods in the installed version, v1 may add config-only branches for them.

Rule:

- no custom LoRA initialization becomes the production default until it is supported by the library or isolated behind tests

This respects the user's requirement:

- use modern methods
- do not turn the repo into fragile custom research code

---

## D. Scheduler And Optimizer Policy

> Canonical note: this section remains mostly valid, but `Y. WSD-S And Branchable Cooldown Doctrine` adds the final branchable-cooldown policy.

### Stage scheduler policy

Use:

- LP: constant LR
- Stage 1 PEFT: WSD
- Stage 2 partial unfreeze: cosine unless a WSD partial-unfreeze ablation proves better

Reason:

- LP is short head warmup
- Stage 1 adapter training benefits from a stable phase
- Stage 2 activates backbone parameters and needs smooth decay

### WSD spec

```yaml
train:
  scheduler: wsd
  warmup_ratio: 0.05
  stable_ratio: 0.80
  cooldown_ratio: 0.15
  cooldown_shape: cosine
  min_lr_ratio: 0.01
  adam_beta2: 0.999
```

### Short grid optimizer policy

For short 5-10 epoch LR grids:

```yaml
optimizer:
  adam_beta2: 0.95
```

Reason:

- short runs need second-moment estimates to adapt faster

### Full WSD optimizer policy

For full WSD runs:

```yaml
optimizer:
  adam_beta2: 0.999
```

Do not accidentally inherit `0.95` from grid configs into full WSD runs.

### Optional advanced WSD cooldown policy

If v1 implements cooldown-specific optimizer mutation, add:

```yaml
train:
  cooldown_beta2: 0.98
```

But do not add this until the scheduler module can test it cleanly.

Reason:

- changing AdamW betas mid-run is more complex than choosing one beta for the whole run
- it must be explicit, tested, and logged

### LLRD policy

For partial unfreeze:

```yaml
partial:
  use_llrd: true
  llrd_decay: 0.92
  unfreeze_last_n_blocks: 4
```

Do not use an aggressive decay like `0.85` by default.

Reason:

- large ViTs need meaningful but small LR in lower unfrozen layers
- too-aggressive LLRD makes most unfrozen parameters effectively inert

---

## E. Stage Ladder Hyperparameters

The first complete C-RADIOv4 v1 run should use this ladder.

### Stage 0: smoke

Purpose:

- prove build
- prove forward pass
- prove PEFT injection
- prove optimizer groups
- prove first backward

Policy:

```yaml
smoke:
  max_steps: 20
  require_lora_gradients: true
  require_optimizer_lora_group: true
  require_no_text_lora: true
```

Smoke is not a quality run.

It is a correctness gate.

### Stage LP: linear probe warmup

Purpose:

- train classifier head and branch gate
- stabilize logits before PEFT

Policy:

```yaml
lp:
  enabled: true
  epochs: 3
  lr: 1.0e-3
  weight_decay: 0.01
  scheduler: constant
  output_dir: runs/${run.name}/lp
```

LP must have its own output directory.

Stage 1 must never resume from LP checkpoints.

### Stage 1: PEFT

Purpose:

- train LoRA/DoRA adapters and head

Policy:

```yaml
stage1:
  epochs: 60
  lr_lora: 1.5e-4
  lr_head_multiplier: 3.0
  scheduler: wsd
  gradient_checkpointing: true
  checkpointing_use_reentrant: false
  torch_compile: false
```

### Stage 2: partial unfreeze

Purpose:

- improve ceiling after adapter convergence

Policy:

```yaml
stage2:
  enabled: true
  epochs: 15
  lr: 2.0e-5
  scheduler: cosine
  unfreeze_last_n_blocks: 4
  use_llrd: true
  llrd_decay: 0.92
```

The name `lpft_wsd` means:

- Stage 1 uses WSD
- Stage 2 uses cosine by default

Document this in the config.

---

## F. Loss, Class Imbalance, And Label Policy

### Default loss

Keep ASL as the default:

```yaml
loss:
  name: asl
  gamma_neg: 4
  gamma_pos: 0
  clip: 0.05
```

Reason:

- roadwork classification is imbalanced
- false positives and false negatives are not equally painful
- ASL is already aligned with the old repo

### Label smoothing

Use label smoothing only as an ablation:

```yaml
loss:
  label_smoothing: 0.05
```

Do not make it mandatory for all runs.

Reason:

- it can help calibration and overconfidence
- it can also hurt precision on hard boundary cases

### Threshold policy

Never deploy threshold `0.5` just because it is default.

Threshold is an artifact:

```text
runs/<run>/calibration/threshold.json
```

Optimize it on `val_calib`, not `val_model`.

Primary objective:

- Natix reward if deployment cost is known

Secondary objective:

- MCC

---

## G. Augmentation Policy

> Canonical note: the final CutMix policy is `AK. CutMix Final Policy`. If this section sounds softer, `AK` wins.

### Training augmentations

Use stage-specific augmentation.

LP:

- resize/crop only
- no heavy augmentation

Stage 1:

- safe color jitter
- mild blur/noise
- horizontal flip if label-preserving
- random resized crop within safe bounds

Stage 2:

- reduce augmentation strength
- avoid heavy CutMix/MixUp late in training

### CutMix policy

CutMix is optional, not default.

If used:

- Stage 1 only
- first half of training only
- disabled for LP
- disabled for Stage 2

Reason:

- CutMix can improve robustness
- but it can damage binary scene-label semantics if roadwork evidence is localized

### Normalization policy

C-RADIO preprocessing must follow the official model preprocessor.

Do not apply generic ImageNet normalization unless the official C-RADIO preprocessor requires it.

This belongs in:

- `data/transforms.py`
- `models/backbones/radio_common.py`

---

## H. EMA Policy

> Canonical note: this section is superseded by `Z. EMA Is Mandatory For Full Runs`. EMA is mandatory for full candidate runs and optional only for smoke/debug.

v1 should support EMA, but it does not need to be mandatory in the first scaffold.

When enabled:

```yaml
ema:
  enabled: true
  decay: 0.9998
  update_every_steps: 1
  evaluate_ema: true
  soup_from_ema: true
```

Rules:

- raw model is used for gradient updates
- EMA model is used for eval
- EMA checkpoints are used for soup candidates

Implementation files:

- `train/ema.py`
- `train/callbacks.py`

Do not mix EMA logic into `pipeline.py`.

---

## I. Model Soup Policy

### Default soup

Use greedy soup, not uniform soup, for final candidates.

Algorithm:

1. rank candidates by validation objective
2. start from best candidate
3. average in next candidate
4. evaluate candidate soup
5. keep only if objective improves
6. repeat

### Objective

Primary:

- Natix reward if deployment objective is known

Fallback:

- MCC

Do not optimize soup by accuracy alone.

### Candidate count

Default:

```yaml
soup:
  top_k: 8
  candidate_source: ema_checkpoints
```

### Artifact rule

Artifact discovery belongs in:

- `train/artifacts.py`

Soup algorithm belongs in:

- `train/stages/soup.py`

The soup stage receives explicit checkpoint paths.

It must not scan random folders on its own.

---

## J. Calibration Policy

Calibration is a required stage before final test evaluation.

### Split usage

Use:

- `val_model` for model selection
- `val_calib` for threshold and calibration
- `test` only once for final reporting

### Primary method

Start with temperature scaling:

```yaml
calibration:
  method: temperature
  optimize_on: val_calib
  metric: nll
```

### Threshold selection

After temperature scaling:

```yaml
threshold:
  objective: natix_reward
  fallback_objective: mcc
```

Save:

- temperature
- threshold
- objective value
- confusion matrix at threshold
- calibration metrics

Files:

- `train/stages/calibrate.py`
- `metrics/calibration.py`
- `infer/predictor.py`

Predictor must load and apply calibration.

---

## K. TTA Policy

> Canonical note: this section is superseded by `AE. Selective TTA Policy`. Final policy is selective TTA only, identity first, confidence skip, and logit averaging.

TTA is for final inference and final evaluation only.

Do not use TTA inside training eval loops by default.

Default final TTA:

```yaml
tta:
  enabled: true
  views:
    - identity
    - horizontal_flip
    - resize_crop_384
    - resize_crop_512
  aggregate: mean_logits
  uncertainty_skip:
    enabled: true
    confidence_threshold: 0.95
```

Rules:

- average logits, not probabilities
- apply sigmoid after aggregation
- skip extra views when identity prediction is very confident

Files:

- `infer/tta.py`
- `infer/predictor.py`

---

## L. Ensemble Policy

Do not start v1 with a multi-backbone ensemble.

First exhaust:

- C-RADIOv4 baseline
- C-RADIOv4 DoRA
- C-RADIOv4 Stage 2
- C-RADIOv4 soup
- C-RADIOv4 calibration
- C-RADIOv4 TTA

Add DINOv3 later only if:

- C-RADIOv4 plateaus below target
- error mining shows complementary failure modes
- compute budget allows clean ensemble validation

When ensemble is added:

- fit weights on `val_calib`
- do not hand-tune ensemble weights
- average logits, not probabilities

Files:

- `infer/ensemble.py`
- `train/stages/ensemble_calibrate.py`

---

## M. Hard Example Mining Workflow

Hard mining is required after Stage 1.

### Trigger

Run after:

- Stage 1 best checkpoint
- Stage 1 soup

### Output

Create:

```text
runs/<run>/analysis/hard_examples.csv
runs/<run>/analysis/hard_false_positives/
runs/<run>/analysis/hard_false_negatives/
```

### What to inspect

False positives:

- construction signs but no active work
- parked construction vehicles
- cones on shoulder only
- road markings that look like barriers
- urban clutter

False negatives:

- small distant crews
- night roadwork
- partial lane closure
- occluded equipment
- weak signage

### Use

Hard examples drive:

- data cleaning
- targeted augmentation
- active learning
- threshold policy

They do not automatically change the model recipe.

Files:

- `analysis/error_mining.py`
- `analysis/report.py`

---

## N. Runtime And Acceleration Policy

### PyTorch

Target current PyTorch 2.7+ behavior in v1.

### `torch.compile`

Default:

```yaml
runtime:
  torch_compile: false
```

Reason:

- old repo saw C-RADIO + PEFT + Inductor failures
- correctness matters more than theoretical speed

Allow `torch_compile` only behind an explicit experiment:

```yaml
runtime:
  torch_compile: true
  compile_mode: reduce-overhead
  require_compile_success: true
```

No silent Dynamo suppression.

### Flash/Flex attention

Do not hardcode FlashAttention behavior into v1 core logic.

Use backend defaults unless a benchmark proves a faster path is safe.

Acceleration belongs in:

- `runtime/precision.py`
- `runtime/attention.py`

not in model classes or stage code.

---

## O. Transformers And PEFT Compatibility Policy

v1 should support modern Transformers/PEFT, but it must not assume that C-RADIO TorchHub behaves like a normal Transformers model.

Rules:

- isolate HF Trainer compatibility in `train/trainer.py`
- isolate PEFT checkpoint IO in `models/adapters/peft_io.py`
- validate PEFT checkpoint format explicitly
- support `adapter_model.safetensors`
- support `adapter_config.json`
- never assume `pytorch_model.bin` is the only valid format

Add a compatibility test:

```text
tests/integration/test_peft_checkpoint_roundtrip.py
```

---

## P. Artifact And Resume Policy

Each stage has its own directory:

```text
runs/<run>/
  smoke/
  lp/
  stage1/
  stage1_soup/
  stage2/
  stage2_soup/
  calibration/
  export/
  analysis/
```

Rules:

- Stage 1 never scans LP checkpoints
- Stage 2 never scans Stage 1 checkpoints unless passed explicitly as initialization
- evaluate never silently falls back from Stage 2 artifact to Stage 1 artifact if Stage 2 sentinel exists
- corrupted checkpoints are skipped or fail loudly
- stage sentinels are authoritative

Checkpoint validation requires:

- `trainer_state.json` for resume checkpoints
- optimizer state for true resume
- PEFT weights and config for PEFT checkpoints
- file-size sanity checks for safetensors/bin files

Files:

- `train/artifacts.py`
- `train/checkpointing.py`
- `train/sentinels.py`

---

## Q. Concrete v1 Config Files To Add

Add:

```text
conf/
  config.yaml
  model/
    cradiov4_h.yaml
  data/
    roadwork.yaml
  peft/
    lora_r64_all_linear.yaml
    dora_r64_all_linear.yaml
    lora_r32_attn.yaml
  train/
    smoke.yaml
    lpft_wsd.yaml
    partial_cosine.yaml
  loss/
    asl.yaml
  soup/
    greedy_top8.yaml
  calibration/
    temperature_natix.yaml
  inference/
    tta_light.yaml
    no_tta.yaml
  runtime/
    gpu_safe.yaml
    compile_experimental.yaml
```

The first production candidate command should resolve to one composed config, not a Python experiment factory.

Example:

```bash
uv run roadwork-train experiment=cradiov4h_lpft_wsd
```

---

## R. Concrete v1 Source Files To Add

Add these beyond the base architecture tree:

```text
src/roadwork_classifier_v1/
  runtime/
    precision.py
    attention.py
    seed.py
  metrics/
    binary.py
    natix.py
    calibration.py
  analysis/
    error_mining.py
    report.py
  train/
    ema.py
    sentinels.py
  infer/
    tta.py
    ensemble.py
```

These files exist because the old repo mixed these concerns into oversized modules.

---

## S. First C-RADIOv4 Experiment Sequence

Do not run eight random things first.

Run a staged decision sequence.

### Run 1: correctness and baseline

```text
cradiov4h_lora_r64_all_linear_lpft_wsd
```

Purpose:

- prove v1 path
- establish baseline
- compare to old repo

Required pass conditions:

- no text LoRA
- LoRA optimizer group nonzero
- LoRA gradient audit passes
- Stage directories isolated
- calibration artifact exists
- final report includes MCC, Natix reward, AUROC, threshold, confusion matrix

### Run 2: DoRA comparison

```text
cradiov4h_dora_r64_all_linear_lpft_wsd
```

Purpose:

- test whether DoRA improves C-RADIOv4 on this dataset

Pick DoRA only if:

- MCC improves
- Natix reward improves
- calibration does not worsen badly

### Run 3: smaller adapter efficiency

```text
cradiov4h_lora_r32_attn_lpft_wsd
```

Purpose:

- test if cheaper adapter is close enough

Keep it only if:

- score is within tolerance
- training is significantly faster or more stable

### Run 4: feature-mode ablation

```text
cradiov4h_lora_r64_siglip_summary_lpft_wsd
```

Purpose:

- test whether image-level summary feature beats dual blend

### Run 5: Stage 2 ablation

```text
cradiov4h_best_recipe_stage2_last4_cosine
```

Purpose:

- test whether partial unfreeze improves ceiling

### Run 6: final ceiling

```text
cradiov4h_best_recipe_eva_stage2_soup_calibrated_tta
```

Purpose:

- final best candidate after recipe selection

This is the only run that should pay for EVA init and full final evaluation.

---

## T. Accuracy Target Reality

The repo can be engineered for a 99% target.

The plan cannot guarantee 99%.

99% depends on:

- label quality
- train/test domain overlap
- hard negatives
- dataset size
- decision threshold
- production distribution

The v1 plan is designed to answer this professionally:

1. make training valid
2. make artifacts trustworthy
3. measure the right objective
4. inspect hard failures
5. improve data where model-only changes plateau
6. only then add ensemble complexity

If C-RADIOv4 stalls below target, the next improvement is probably not another code trick.

It is likely:

- hard-negative data collection
- label cleanup
- temporal/video context if available
- production-specific calibration

---

## U. Final Migration Acceptance Checklist

v1 is not ready until all of this is true:

1. `uv sync` installs the project from lockfile
2. `ruff check` passes
3. `pytest` passes unit tests
4. Hydra resolves the C-RADIOv4 experiment
5. Pydantic rejects invalid configs
6. smoke run performs one backward pass and verifies LoRA gradients
7. LP writes only to `runs/<run>/lp`
8. Stage 1 writes only to `runs/<run>/stage1`
9. Stage 1 cannot resume from LP checkpoints
10. Stage 2 cannot silently fall back to Stage 1 artifacts
11. PEFT checkpoint roundtrip works with safetensors
12. predictor loads exported artifact without importing Trainer
13. calibration artifact is required for deployment predictor
14. C-RADIOv4 preprocessing is centralized
15. text-side LoRA is impossible unless explicitly allowed by config and tests
16. no core Python file exceeds ~250 lines without a written reason
17. all model choices are Hydra config choices, not Python factory edits
18. final report writes metrics, threshold, confusion matrix, and run manifest

This is the complete target for a professional v1 rewrite.

---

## Addendum v2 — Aggressive 2026 Accuracy-System Upgrade

This section integrates the remaining requirements from:

- [improveent14.md](/home/sina/projects/driver/docs/improveent14.md)

The previous addendum made v1 a strong architecture and training plan.

This addendum makes it a stronger **decision-system plan**:

- model
- confidence
- data cleaning
- domain buckets
- evidence pathways
- resolution strategy
- method promotion rules

The key change is this:

v1 should not be only a cleaner binary classifier.

v1 should become a C-RADIOv4-based roadwork decision system.

---

## V. Hard Defaults That Replace Soft Options

Some items were previously written as optional support.

For the max-accuracy path, the plan should be stricter.

### Full-run defaults

For full C-RADIOv4 runs, these are defaults:

1. EMA enabled
2. Stage 1 WSD
3. Stage 2 cosine unless WSD partial-unfreeze ablation wins
4. greedy soup from EMA checkpoints
5. temperature scaling required
6. threshold optimized on `val_calib`
7. hard-example mining after Stage 1
8. no text-side LoRA
9. no naive always-on TTA
10. no method promotion without validation and calibration evidence

### Debug-only exceptions

These can be disabled only for smoke/debug:

- EMA
- soup
- calibration
- hard mining

If a run disables them, it is not a final candidate.

---

## W. PEFT Method Ladder

The plan must not describe PEFT as one generic bucket.

Use a ladder.

### Tier 0: compatibility baseline

Purpose:

- prove v1 path
- compare with old repo
- preserve official PEFT behavior

Methods:

- official LoRA
- official DoRA

Config names:

```text
peft/lora_r64_all_linear_pissa.yaml
peft/dora_r64_all_linear_pissa.yaml
```

### Tier 1: required serious branch

Purpose:

- test magnitude-aware initialization without changing the entire training system

Methods:

- LoRAM-init LoRA if implemented safely
- library-supported magnitude-aware initialization if PEFT exposes it

Config name:

```text
peft/lora_r64_all_linear_loram.yaml
```

Rule:

- LoRAM is a required experiment branch
- LoRAM is not the only production default until it beats the official baseline under the promotion rules

This keeps the plan aggressive without turning day-one v1 into fragile custom research code.

### Tier 2: high-upside PEFT branch

Purpose:

- test whether nonlinear adapter variants break the low-rank ceiling

Methods:

- AuroRA if available in the installed PEFT stack or implemented as isolated experimental adapter code

Config name:

```text
peft/aurora_r32_or_r64_all_linear.yaml
```

Rule:

- AuroRA is a max-accuracy experiment
- it cannot replace DoRA/LoRA until it passes promotion rules

### Tier 3: future structured PEFT

Allowed later:

- RefLoRA
- OLoRA
- GraLoRA
- GoRA
- RandLoRA
- DeLoRA
- collaborative/granular low-rank variants

Rules:

- add only one new PEFT family per experiment cycle
- keep the same data split and same evaluation protocol
- require a clean checkpoint roundtrip test before renting GPU time

### FlyLoRA future note

FlyLoRA belongs only in the future multi-backbone phase.

Use case:

- C-RADIOv4 plus DINOv3 ensemble/adapter merging

Do not add FlyLoRA to the first C-RADIOv4-only migration.

If added later:

- isolate it in `models/adapters/flylora.py`
- make it config-selected
- test it against standard LoRA/DoRA using the same promotion rules

---

## X. Method Promotion Rules

The plan must avoid becoming a paper museum.

Every new method starts as an experiment.

It becomes the new default only if all promotion gates pass.

### Required gates

A method can replace the current default only if:

1. it improves `val_model` MCC
2. it improves or preserves Natix reward
3. it does not worsen ECE beyond the accepted calibration gate
4. it survives final `test` evaluation
5. it does not introduce checkpoint/load fragility
6. it does not require unacceptable extra GPU time
7. it does not increase false positives in a deployment-cost-dangerous way

### Tie-breakers

If two methods are close:

1. prefer better Natix reward
2. prefer better calibrated confidence
3. prefer lower inference latency
4. prefer simpler official-library implementation
5. prefer lower GPU cost

### Required promotion artifact

Every promoted method must write:

```text
runs/<run>/promotion_report.json
```

The report must include:

- old default run id
- candidate run id
- metric deltas
- calibration deltas
- threshold deltas
- confusion matrices
- GPU hours
- final decision

---

## Y. WSD-S And Branchable Cooldown Doctrine

WSD is not just a scheduler name.

It changes how v1 should collect candidates and spend GPU time.

### Standard WSD

Default Stage 1:

```yaml
train:
  scheduler: wsd
  warmup_ratio: 0.05
  stable_ratio: 0.80
  cooldown_ratio: 0.15
  cooldown_shape: cosine
  min_lr_ratio: 0.01
```

### WSD-S branch mode

WSD-S is a planned advanced mode:

```yaml
train:
  scheduler: wsd_s
  stable_checkpoint_interval_epochs: 5
  branch_cooldowns:
    - name: cooldown_short
      cooldown_ratio: 0.10
    - name: cooldown_default
      cooldown_ratio: 0.15
    - name: cooldown_long
      cooldown_ratio: 0.25
```

Purpose:

- train once through the stable phase
- save stable-phase checkpoints
- fork multiple cooldown endings
- collect soup candidates without rerunning the whole training budget

### Candidate harvesting

Candidate checkpoints for soup should come from:

- late stable phase
- cooldown phase
- EMA weights

Do not assume the best checkpoint appears before cooldown.

Cooldown is an optimization phase, not cleanup.

### Implementation ownership

Files:

- `train/schedulers.py`
- `train/checkpointing.py`
- `train/stages/stage1_peft.py`

Rules:

- scheduler owns LR factors
- checkpointing owns stable-phase candidate discovery
- soup receives candidate paths explicitly

---

## Z. EMA Is Mandatory For Full Runs

EMA is no longer just supported.

For full candidate runs, EMA is mandatory.

### Required config

```yaml
ema:
  enabled: true
  decay: 0.9998
  update_every_steps: 1
  evaluate_ema: true
  checkpoint_ema: true
  soup_from_ema: true
```

### Stage behavior

LP:

- EMA optional
- normally disabled

Stage 1:

- EMA required for full runs
- validation uses EMA weights
- soup candidates use EMA weights

Stage 2:

- EMA required for full runs
- final exported model should come from EMA/soup path unless raw model wins by promotion rules

### Debug exception

Smoke/debug may set:

```yaml
ema:
  enabled: false
```

But such runs are not final candidates.

---

## AA. Required C-RADIOv4 Feature Ablation Pair

The plan must not choose C-RADIO feature mode by taste.

It must require a pairwise ablation.

### Required pair

Run both:

```text
cradiov4h_dual_blend_lora_or_dora_lpft_wsd
cradiov4h_siglip_summary_lora_or_dora_lpft_wsd
```

### Selection metric

Pick by:

1. Natix reward
2. MCC
3. ECE
4. false-positive cost
5. inference latency

### Why this matters

`dual_blend` preserves validated old-repo behavior.

`siglip_summary` may be stronger for scene-level binary classification.

C-RADIOv4 is a multi-capability encoder.

The plan must use evidence, not preference.

---

## AB. Encoder Consumers And Evidence Lane

C-RADIOv4 should not be treated only as a feature vector provider.

v1 should define multiple consumers of the same encoder.

### Consumer 1: primary scene classifier

Purpose:

- roadwork / non-roadwork prediction

Input:

- summary features
- optional dual summary blend

Output:

- logit
- calibrated probability
- threshold decision

### Consumer 2: feature export for mining

Purpose:

- retrieval
- clustering
- duplicate detection
- hard-example organization

Output:

```text
runs/<run>/features/train.safetensors
runs/<run>/features/val_model.safetensors
runs/<run>/features/val_calib.safetensors
```

### Consumer 3: dense-feature evidence lane

Purpose:

- future borderline-case analysis
- local cue discovery
- ROI-style rescue logic

This is not the first production model.

It is an architectural lane that must be reserved.

Files:

- `models/backbones/cradiov4.py`
- `models/backbones/radio_common.py`
- `analysis/evidence_mining.py`
- `infer/evidence.py`

### Rule

The first v1 classifier can ignore dense features for prediction.

But the architecture must not make dense features impossible to use later.

---

## AC. Resolution And Cue-Preservation Doctrine

Resolution is a strategic axis for roadwork.

It is not just an image-size hyperparameter.

Roadwork cues are often:

- small
- peripheral
- sparse
- partially occluded
- off-center
- visible only through signs, cones, barriers, or equipment fragments

### Training resolution ladder

Required configs:

```text
model/cradiov4_h_512.yaml
model/cradiov4_h_768.yaml
model/cradiov4_h_vitdet_highres.yaml
```

Initial default:

```yaml
model:
  input_resolution: 512
```

High-resolution branch:

```yaml
model:
  input_resolution: 768
  high_resolution_mode: true
```

ViTDet-style branch if supported:

```yaml
model:
  high_resolution_mode: vitdet
```

### Crop policy

Do not use preprocessing that over-centers road texture and discards shoulders/signage.

Required behavior:

- preserve aspect ratio where possible
- avoid aggressive center crop as the only path
- support letterbox or resize-shorter-side modes
- log the final crop/resize policy in the run manifest

### When to use high resolution

Use high-resolution runs when:

- false negatives contain small distant work zones
- hard examples are edge-of-frame
- signs/cones are being lost after resize
- standard 512 run plateaus below target

Do not use high resolution blindly if:

- GPU memory forces unstable batch size
- throughput prevents sufficient ablations
- no evidence shows small-cue failure

---

## AD. Confidence Policy

Confidence is part of accuracy.

It is not a deployment afterthought.

### Required outputs

Every final predictor returns:

- raw logit
- calibrated probability
- thresholded decision
- uncertainty bucket
- optional review flag

### Calibration order

For single model:

1. produce logits
2. temperature scale logits
3. choose threshold on `val_calib`
4. evaluate thresholded decision

For ensemble:

1. collect model logits
2. fuse logits
3. temperature scale fused logits
4. choose threshold on `val_calib`
5. evaluate thresholded decision

Never average post-sigmoid probabilities as the primary ensemble method.

### ECE gate

Temperature scaling must optimize:

```yaml
calibration:
  temperature_bounds: [0.5, 5.0]
  optimizer: lbfgs
  max_steps: 20
  acceptance_ece: 0.05
```

If ECE remains above `0.05`, run:

- Platt scaling
- adaptive temperature scaling
- instance-wise calibration branch

### Instance-wise calibration branch

Add later if global temperature scaling fails:

```text
calibration/instance_temperature.py
```

Rule:

- instance-wise calibration is not day-one default
- it becomes eligible only if ECE remains high after global calibration

---

## AE. Selective TTA Policy

TTA can help.

Naive TTA can hurt.

v1 must treat TTA as selective uncertainty rescue, not a blanket default.

### Required TTA views

Default final TTA candidate:

```yaml
tta:
  enabled: true
  mode: selective
  aggregate: mean_logits
  confidence_skip: 0.95
  views:
    - name: identity_518
      resolution: 518
      transform: identity
    - name: hflip_518
      resolution: 518
      transform: horizontal_flip
    - name: identity_384
      resolution: 384
      transform: identity
    - name: identity_256
      resolution: 256
      transform: identity
```

### Evaluation order

1. run `identity_518`
2. if calibrated confidence is above `0.95`, stop
3. otherwise run remaining views
4. average logits
5. apply calibration
6. apply threshold

### Rules

- original image view is always included
- aggregate logits, not probabilities
- no heavy geometric transforms
- no TTA in normal training eval
- compare TTA vs no-TTA before promotion

### Promotion gate

TTA is enabled in final deployment only if:

- MCC improves or Natix reward improves
- ECE does not worsen
- latency remains acceptable

---

## AF. Exact Hard-Mining Review Loop

Hard mining must be operational, not vague.

### Trigger

Run after:

- Stage 1 best
- Stage 1 soup
- final candidate before test

### Selection rule

Collect:

```text
abs(logit) < 0.5
```

Also collect:

- high-confidence false positives
- high-confidence false negatives

### Review size

Default:

```yaml
hard_mining:
  uncertain_top_k: 300
  false_positive_top_k: 100
  false_negative_top_k: 100
```

### Review decisions

Each sample receives one action:

- `label_ok_hard`: keep label, optionally oversample
- `label_error_fix`: correct label
- `ambiguous_exclude`: remove from training, keep in audit
- `needs_context`: requires adjacent frames or metadata
- `domain_bucket_new`: add/update failure bucket

### Outputs

```text
runs/<run>/analysis/hard_examples.csv
runs/<run>/analysis/relabel_queue.csv
runs/<run>/analysis/failure_buckets.json
runs/<run>/analysis/fiftyone_export/
```

### Optional FiftyOne workflow

If FiftyOne is installed:

- export top uncertain and high-confidence mistakes
- tag by failure bucket
- save reviewed labels/actions back to CSV

FiftyOne is optional tooling.

The CSV workflow is mandatory.

---

## AG. Active Label Cleaning Workflow

Hard mining finds difficult samples.

Label cleaning decides whether the dataset is wrong.

Both are required.

### Review budget

Default per major run:

```yaml
label_cleaning:
  review_budget: 500
```

Composition:

- 300 uncertain examples
- 100 high-confidence false positives
- 100 high-confidence false negatives

### Label-noise criteria

Mark likely label error when:

- model is highly confident
- similar nearest-neighbor examples disagree with the label
- visual evidence contradicts label definition
- adjacent frames contradict isolated label
- multiple reviewers disagree with original label

### Hard-sample criteria

Mark valid hard sample when:

- label is correct but evidence is small
- weather/night/glare makes it difficult
- work zone is partial or peripheral
- signage/equipment is visible but weak

### Protection rule

Do not delete minority-style true positives just because they are hard.

Ambiguous positives should be reviewed with stricter care than easy negatives.

### Dataset versioning

Every label-cleaning round creates:

```text
data/versions/<dataset_version>/changes.csv
data/versions/<dataset_version>/manifest.json
```

The run manifest must record the dataset version.

---

## AH. ROADWork Domain Ontology

v1 must stop treating all mistakes as the same.

Use named roadwork buckets.

### Positive evidence buckets

- workers visible
- heavy machinery visible
- lane closure
- cones/barrels with active work context
- arrow board / temporary traffic control
- road repair surface evidence
- construction vehicle interacting with lane
- edge-of-frame work zone
- night/adverse-weather work zone

### Negative / false-positive-risk buckets

- signage only with no active work
- cones/barrels stored on roadside
- parked construction vehicle with no active work
- ordinary road markings
- non-roadwork urban clutter
- shoulder objects unrelated to roadwork
- temporary-looking signs for non-construction events

### Ambiguous buckets

- transient setup
- workers arriving or leaving
- partial setup with no clear activity
- blocked/occluded machinery
- sequence-inconsistent frame
- far-distance weak cue

### Required reporting

Final report must include metrics by bucket when bucket labels exist:

```text
runs/<run>/reports/bucket_metrics.json
```

If bucket labels do not exist yet:

- hard mining must create the first bucket registry

---

## AI. Sequence-Aware And Temporal Policy

If dashcam sequences or neighboring frames are available, v1 must use them for data governance first.

Do not immediately build a video model.

### Temporal propagation rule

Allowed:

- propagate labels to nearby frames only when same sequence id is known
- use `±2` adjacent frames as candidate propagation window
- require GPS/time continuity if metadata exists
- require low scene change if visual hashes/features exist

Blocked:

- scene cut
- high vehicle speed with large visual change
- intersection transition
- label boundary uncertain
- original label marked ambiguous

### Outputs

```text
data/temporal/propagation_candidates.csv
data/temporal/propagation_accepted.csv
data/temporal/propagation_rejected.csv
```

### Purpose

Temporal logic is for:

- label cleaning
- data expansion
- ambiguity resolution

It is not required for the first model architecture.

---

## AJ. High-Resolution Evidence And Future ROI Rescue

The first production classifier remains full-frame.

But v1 must reserve a future evidence branch.

### Why

Some roadwork errors come from small local cues:

- tiny cones
- far arrow boards
- shoulder workers
- edge-of-frame lane closure
- partial machinery

Full-frame summary features may miss these.

C-RADIOv4 dense features can support future evidence mining.

### Future branch

Planned files:

```text
analysis/evidence_mining.py
infer/evidence.py
models/heads/evidence_head.py
```

### Possible future behavior

For uncertain predictions:

1. run primary classifier
2. if uncertainty bucket is high
3. extract dense/spatial features
4. score local evidence regions
5. attach evidence summary to prediction

This is not day-one training.

It is a reserved path so the architecture does not hit a wall.

---

## AK. CutMix Final Policy

Replace the earlier softer CutMix policy with this stricter rule.

### Default

```yaml
augmentation:
  lp:
    cutmix_alpha: 0.0
  stage1:
    cutmix_alpha: 0.0
  stage2:
    cutmix_alpha: 0.0
```

### Stage 2-only ablation

Only after a valid baseline:

```yaml
augmentation:
  stage2:
    cutmix_alpha: 0.3
```

### Rule

CutMix is never active in:

- LP
- Stage 1 baseline
- calibration
- final evaluation

Reason:

- binary scene labels can be damaged by mixed images
- roadwork cues can be small and localized
- early PEFT training benefits from clean labels

---

## AL. Stage-Specific LLRD Optimizer Rules

LLRD must be explicit.

### Stage 1 PEFT

Backbone base weights:

- frozen
- no optimizer group

Head:

- full head LR
- no LLRD decay

Adapters:

- LoRA/DoRA params get block-aware decay if block index is known

Formula:

```text
adapter_lr(block_i) = base_lora_lr * (0.92 ** (num_blocks - 1 - block_i))
```

Top blocks receive highest adapter LR.

Earlier blocks receive lower but nonzero adapter LR.

If block index cannot be resolved:

- use base LoRA LR
- log unresolved names
- do not silently drop params

### Stage 2 partial unfreeze

Frozen blocks:

- no optimizer group

Unfrozen last N blocks:

- partial LR
- optional LLRD inside the unfrozen set only

Head:

- head LR

Adapters:

- keep trained adapters active
- use lower LR or freeze adapters depending on the selected Stage 2 config

Default:

```yaml
stage2:
  adapter_lr_multiplier: 0.25
  backbone_lr: 2.0e-5
  head_lr_multiplier: 3.0
  llrd_decay: 0.92
```

### Guard

Every optimizer group report must include:

- group name
- parameter count
- tensor count
- LR
- weight decay
- example parameter names

---

## AM. Calibration-Aware Ensemble Policy

This is future-facing, but must be designed now.

### Default single-model path

Use:

- one C-RADIOv4 model
- soup
- temperature scaling
- threshold

### Future ensemble path

When DINOv3 or another backbone is added:

1. collect logits from each model
2. fit ensemble weights on `val_calib`
3. fuse logits
4. temperature scale fused logits
5. choose threshold
6. evaluate on test once

### Rule

Do not:

- average probabilities
- hand-tune weights
- calibrate each model separately and then average probabilities as primary path

Do:

- fuse logits
- calibrate after fusion
- report ECE before and after fusion

---

## AN. Required New Config Files From Addendum v2

Add these to the v1 config plan:

```text
conf/peft/
  lora_r64_all_linear_loram.yaml
  aurora_r32_all_linear.yaml
  aurora_r64_all_linear.yaml

conf/scheduler/
  wsd_s_branching.yaml

conf/ema/
  full_run_required.yaml
  debug_disabled.yaml

conf/model/
  cradiov4_h_dual_blend_512.yaml
  cradiov4_h_siglip_summary_512.yaml
  cradiov4_h_dual_blend_768.yaml
  cradiov4_h_vitdet_highres.yaml

conf/tta/
  selective_518_384_256.yaml

conf/calibration/
  temperature_ece005.yaml
  instance_temperature_experimental.yaml

conf/data/
  temporal_propagation.yaml
  roadwork_bucket_registry.yaml
  label_cleaning_round.yaml

conf/augmentation/
  no_cutmix.yaml
  stage2_cutmix_ablation.yaml
```

---

## AO. Required New Source Files From Addendum v2

Add these to the v1 source plan:

```text
src/roadwork_classifier_v1/
  analysis/
    evidence_mining.py
    label_cleaning.py
    bucket_metrics.py
  data/
    temporal.py
    dataset_versions.py
    bucket_registry.py
  infer/
    evidence.py
    uncertainty.py
  models/
    heads/
      evidence_head.py
  train/
    promotion.py
    wsd_branching.py
```

These files are not all day-one implementation.

They are architectural slots to prevent v1 from becoming another oversized monolith.

---

## AP. Updated First Experiment Matrix

The first matrix should now be:

### Correctness run

```text
cradiov4h_dual_blend_lora_r64_pissa_smoke_lp_stage1
```

Purpose:

- prove v1 correctness

### Required feature ablation

```text
cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd
cradiov4h_siglip_summary_dora_r64_pissa_lpft_wsd
```

Purpose:

- choose feature mode using Natix reward and MCC

### Required PEFT/init branch

```text
cradiov4h_best_feature_lora_r64_loram_lpft_wsd
```

Purpose:

- test magnitude-aware init

### High-upside branch

```text
cradiov4h_best_feature_aurora_lpft_wsd
```

Purpose:

- test nonlinear adapter if implementation is reliable

### Stage 2 branch

```text
cradiov4h_best_recipe_stage2_last4_cosine
cradiov4h_best_recipe_stage2_last4_cutmix_ablation
```

Purpose:

- test partial unfreeze and Stage 2-only CutMix

### Final candidate

```text
cradiov4h_best_recipe_ema_soup_calibrated_selective_tta
```

Purpose:

- final deployable candidate

---

## AQ. Updated Final Definition

After this addendum, the complete target is:

- C-RADIOv4-first
- summary and dense encoder consumers
- primary full-frame classifier
- reserved evidence lane
- official PEFT baseline
- required DoRA comparison
- required LoRAM-init branch
- AuroRA high-upside branch
- WSD with branchable cooldown strategy
- EMA mandatory for full runs
- greedy soup from EMA checkpoints
- temperature scaling with ECE gate
- threshold optimized on deployment objective
- selective TTA only
- label-cleaning workflow
- ROADWork failure ontology
- sequence-aware data policy
- resolution and cue-preservation doctrine
- method promotion rules
- no text-side LoRA
- no silent artifact fallback
- no giant Python experiment factory
- no training/inference entanglement

This is the strongest v1 plan currently represented by the local research docs.

---

## Addendum v3 — Production Completeness And Cleanup Layer

This section closes the remaining engineering gaps that are not model-recipe problems.

These are the pieces that make the plan usable as a professional implementation spec instead of an append-only research document.

---

## AR. Canonical Sections To Preserve During Cleanup

When this document is later refactored into a shorter spec, preserve these sections as canonical:

1. `Canonical v1 Decisions`
2. `Target Repository Layout`
3. `File Responsibility Rules`
4. `Training Architecture For v1`
5. `Artifact And Checkpoint Design`
6. `Inference Design For v1`
7. `Addendum v2`
8. `Addendum v3`

Older duplicated sections can be kept as rationale or moved to:

```text
docs/archive/upgrade_v1_research_notes.md
```

Do not delete useful detail.

But do not make future agents read five competing PEFT/TTA/CutMix policies.

---

## AS. Official C-RADIOv4 Loading And Revision Policy

v1 should prefer the official Hugging Face loading path for reproducible runs.

TorchHub remains a fallback.

### Primary loader

Default config:

```yaml
model:
  provider: huggingface
  name_or_path: nvidia/C-RADIOv4-H
  revision: <pinned_commit_or_release>
  trust_remote_code: true
  processor: CLIPImageProcessor
```

### Fallback loader

Fallback config:

```yaml
model:
  provider: torchhub
  repo: NVlabs/RADIO
  revision: <pinned_commit>
```

### Required manifest fields

Every run must record:

```json
{
  "model_provider": "huggingface",
  "model_name_or_path": "nvidia/C-RADIOv4-H",
  "model_revision": "...",
  "trust_remote_code": true,
  "processor_class": "CLIPImageProcessor",
  "radio_backend": "...",
  "feature_mode": "dual_blend"
}
```

### Security rule

`trust_remote_code=True` is allowed only when:

- revision is pinned
- model card URL is recorded
- license is recorded
- the code revision is included in the run manifest

No serious training run should load floating `main`.

---

## AT. License And Model Card Policy

v1 must treat model-card and license metadata as production artifacts.

### Required project files

Add:

```text
MODEL_CARD.md
LICENSES.md
docs/model_sources.md
```

### Exported artifact metadata

Every exported model must include:

```text
export/
  model.safetensors
  preprocessor.json
  calibration.json
  threshold.json
  label_schema.json
  run_manifest.json
  metrics.json
  dataset_manifest.json
  model_card_snapshot.json
  licenses.json
```

### Required model-card content

`MODEL_CARD.md` must include:

- intended use
- out-of-scope use
- dataset version
- split policy
- known failure buckets
- calibration method
- threshold objective
- model source and license
- C-RADIOv4 revision
- evaluation metrics
- limitations
- monitoring expectations

---

## AU. Data Versioning And Manifest Policy

Data quality is now a first-class part of v1.

### Day-one requirement

Implement manifest/hash versioning even if DVC is not adopted immediately.

Required file:

```text
data/versions/<version>/manifest.json
```

Each image record should include:

```json
{
  "sample_id": "...",
  "path": "...",
  "sha256": "...",
  "label": 0,
  "split": "train",
  "source_id": "...",
  "sequence_id": "...",
  "timestamp": "...",
  "gps_cluster": "...",
  "width": 4032,
  "height": 3024
}
```

Fields can be `null` when unavailable, but the schema must be explicit.

### When to add DVC

Add DVC when:

- dataset changes frequently
- multiple machines share datasets
- model/data lineage becomes hard to audit manually
- label-cleaning rounds become common

Until then:

- manifest+hash is mandatory
- DVC is optional

---

## AV. Data Validation Gates

Training must fail before GPU rental if the dataset is invalid.

### Required preflight checks

Before any training stage:

1. image path exists
2. image is readable
3. image mode can be converted to RGB
4. label is valid
5. split value is valid
6. no duplicate `sample_id`
7. no duplicate file hash across splits unless explicitly allowed
8. no near-duplicate leakage across train/val/test when hash/embedding checks are enabled
9. no sequence leakage across train/val/test when `sequence_id` exists
10. no GPS/time leakage across splits when metadata exists
11. class balance report is written
12. resolution distribution report is written

### Outputs

```text
runs/<run>/preflight/data_validation.json
runs/<run>/preflight/split_report.json
runs/<run>/preflight/leakage_report.json
```

### Implementation files

```text
src/roadwork_classifier_v1/data/validation.py
src/roadwork_classifier_v1/data/leakage.py
src/roadwork_classifier_v1/data/manifests.py
```

### Optional tool integration

Great Expectations or another validation tool can be added later.

Do not block v1 on it.

The core validation logic should be Python-native and testable.

---

## AW. Split Policy And Leakage Prevention

Random image split is unsafe for dashcam/video data.

### Split priority

Use the strongest available grouping:

1. sequence id
2. GPS cluster
3. time/session id
4. source/upload id
5. perceptual hash cluster
6. embedding nearest-neighbor cluster
7. random split only if none of the above exists

### Required rule

No group should appear in more than one of:

- train
- val_model
- val_calib
- test

### Leakage checks

v1 should support:

- exact SHA256 duplicate check
- perceptual hash near-duplicate check
- embedding nearest-neighbor split leakage check

The embedding check can use exported C-RADIO features after the first feature-extraction pass.

---

## AX. CI And Local Quality Gates

v1 needs CI before it needs more model variants.

### Required local commands

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
uv run roadwork-config-check experiment=cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd
```

### Required CI jobs

```text
.github/workflows/ci.yaml
  lint
  typecheck
  unit-tests
  config-resolution
  no-gpu-smoke
```

### Optional GPU CI

GPU smoke can be:

- manual
- scheduled
- run only before serious GPU rental

GPU CI should verify:

- model build
- one forward pass
- one backward pass
- LoRA grad audit
- artifact save/load

---

## AY. Tracking And Experiment Registry Policy

Tracking should not pollute stage logic.

But v1 should not be blind.

### Interface first

Create:

```text
train/tracking.py
```

with a backend-neutral API:

```python
tracker.log_params(...)
tracker.log_metrics(...)
tracker.log_artifact(...)
tracker.end_run(...)
```

### Default backend

Use local filesystem tracking by default.

Optional preferred backend:

- local MLflow

Reason:

- good artifact lineage
- local-first
- model evaluation and registry concepts map well to this project

W&B remains optional if live dashboard comparison becomes more valuable.

### Required run registry

Even without MLflow, write:

```text
runs/registry.csv
```

Fields:

- run id
- experiment name
- git commit
- dataset version
- model revision
- feature mode
- PEFT method
- best MCC
- best Natix reward
- ECE
- threshold
- status

---

## AZ. Production Monitoring Policy

Deployment does not end at export.

The predictor must make monitoring possible.

### Required logged fields per prediction

```json
{
  "sample_id": "...",
  "timestamp": "...",
  "raw_logit": 0.0,
  "calibrated_probability": 0.0,
  "threshold": 0.0,
  "decision": 0,
  "uncertainty_bucket": "low|medium|high",
  "model_version": "...",
  "dataset_version": "...",
  "preprocessor_version": "..."
}
```

### Monitoring metrics

Track:

- score distribution drift
- class decision rate
- uncertainty bucket rate
- threshold margin distribution
- abstain/review rate
- FP/FN review outcomes when labels arrive
- calibration drift when delayed labels exist

### Review loop

High-uncertainty predictions should feed:

```text
analysis/review_queue.csv
```

This connects deployment back to active label cleaning.

---

## BA. Final Export Contract

The exported model is not just weights.

It is a complete decision artifact.

### Required export tree

```text
export/<model_version>/
  weights/
    model.safetensors
    adapter_model.safetensors
    adapter_config.json
  preprocessing/
    preprocessor.json
    image_size.json
    normalization.json
  decision/
    calibration.json
    threshold.json
    label_schema.json
  metadata/
    run_manifest.json
    dataset_manifest.json
    metrics.json
    bucket_metrics.json
    model_card_snapshot.json
    licenses.json
```

### Predictor load rule

`infer/predictor.py` must load from the export tree only.

It must not require:

- HF Trainer
- training config internals
- optimizer state
- checkpoint discovery

### Export validation

Add:

```text
tests/integration/test_export_predictor_roundtrip.py
```

The test must:

1. load exported artifact
2. run one image
3. apply preprocessing
4. apply calibration
5. apply threshold
6. return decision schema

---

## BB. Plan Cleanup Rule For Future Agents

This document is intentionally complete.

But future implementation agents should not treat every repeated paragraph as a separate task.

Execution order:

1. read `Canonical v1 Decisions`
2. read `Target Repository Layout`
3. read `Addendum v2`
4. read `Addendum v3`
5. use older sections only for rationale

If there is conflict:

- canonical table wins
- stricter guardrail wins
- latest addendum wins
- implementation must stay testable and config-driven

---

## BC. 2026 Package And Experiment Update Policy

This section integrates the useful parts of:

- [upgrade_v1_2026_update.md](/home/sina/projects/driver/docs/upgrade_v1_2026_update.md)

It does not blindly copy unverified package pins.

It converts the update into a professional policy:

- prefer latest validated stack
- avoid old/stagnant choices when a better maintained alternative exists
- smoke-test C-RADIO before renting serious GPU
- keep experiments tiered so the repo does not become chaotic

---

## BD. Config Stack Replacement — Hydra Out, jsonargparse In

Hydra was a good historical choice.

For this v1 project, it is no longer the canonical choice.

Reason:

- Hydra stable release cadence is old
- OmegaConf-centered behavior adds another config dialect
- v1 needs clean type-driven config, YAML experiment files, and explicit validation
- the project should not start new architecture on a stagnant config stack if an active alternative works

### Canonical config stack

Use:

```text
jsonargparse + Pydantic v2
```

Roles:

- `jsonargparse`: CLI, config-file loading, overrides, subcommands
- `Pydantic v2`: runtime validation, schema constraints, cross-field checks
- YAML files: experiment composition

### Why jsonargparse

Use `jsonargparse` because:

- it is actively maintained
- it powers LightningCLI
- it supports YAML config files
- it supports typed CLIs
- it avoids Hydra-specific global magic
- it fits the “explicit stage pipeline” architecture

### Where tyro fits

Use `tyro` only for small developer tools:

- config inspection
- dataset validation helper
- one-off export utility

Do not use tyro as the primary experiment system if the project needs YAML experiment definitions.

### Where draccus fits

`draccus` is acceptable as a future alternative if `jsonargparse` feels too heavy.

Do not start with it unless a spike proves it handles all required nested experiment composition cleanly.

### New config layout

Replace prior Hydra wording with:

```text
conf/
  experiments/
    cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml
    cradiov4h_siglip_summary_dora_r64_pissa_lpft_wsd.yaml
  model/
  peft/
  train/
  data/
  runtime/
```

### Required implementation files

```text
src/roadwork_classifier_v1/config/
  schemas/
  loader.py
  overrides.py
  validation.py
```

### CLI example

```bash
uv run roadwork-train fit \
  --config conf/experiments/cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml \
  --train.stage1.epochs=60
```

### Supersession

All earlier “Hydra is the right answer” sections are now rationale only.

Canonical v1 uses `jsonargparse + Pydantic v2`.

---

## BE. Runtime Version Policy — Latest, But Validated

The goal is not “old stable.”

The goal is “latest stack that passes C-RADIO smoke and PEFT roundtrip.”

### Target stack

Target:

```toml
requires-python = ">=3.12"

dependencies = [
  "torch>=2.11.0",
  "torchvision",              # matched to torch from official PyTorch index
  "transformers>=5.5.0,<6.0",
  "peft>=0.18.1",
  "accelerate",
  "safetensors>=0.7.0",
  "jsonargparse",
  "pydantic>=2.12",
  "ruff",
  "pyright",
  "pytest",
]
```

### Important PEFT note

Do not hard-require `peft>=0.19.0` until the resolver proves that stable release exists in the selected package index.

Policy:

- use latest stable PEFT available from PyPI/index
- if GraLoRA/DeLoRA requires a newer release, put that in a separate experiment environment
- never block the baseline C-RADIO run on a package release that is not resolvable

### PyTorch 2.11 rule

PyTorch 2.11 is the target.

But before a serious rented-GPU run:

1. install with the correct CUDA wheel index
2. run C-RADIO HF load smoke
3. run PEFT injection smoke
4. run one forward/backward
5. run PEFT checkpoint save/load

If any of those fail, freeze on the newest version that passes.

### Transformers v5 rule

Transformers v5 is canonical for v1.

But before training:

- verify C-RADIO HF loading
- verify processor/preprocessing contract
- verify PEFT wrapper behavior
- verify safetensors checkpoint roundtrip
- record exact version in `run_manifest.json`

---

## BF. Updated PEFT Experiment Ladder

The PEFT ladder now includes verified modern branches from the 2026 update.

### Tier 0: baseline correctness

```yaml
peft:
  method: lora
  r: 64
  alpha: 64
  dropout: 0.05
  target_modules: ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
  exclude_modules: ["text_model"]
  init_lora_weights: pissa_niter_16
```

### Tier 1: first serious branch

```yaml
peft:
  method: lora
  use_dora: true
  r: 32
  alpha: 64
```

Reason:

- DoRA can get strong quality at lower rank because magnitude is learned separately
- compare against LoRA r64, do not assume

### Tier 2: modern PEFT branches

Add these as official experiment configs if supported by the installed PEFT version:

```text
peft/gralora_r32_all_linear.yaml
peft/delora_r64_all_linear.yaml
```

Purpose:

- GraLoRA: higher effective adaptation capacity without blindly increasing rank
- DeLoRA: stability branch if DoRA/LoRA shows divergence or poor Stage 2 behavior

### Tier 3: later PEFT branches

Add only after Tier 0-2 are compared:

- C3A
- WaveFT
- LoRA+
- RandLoRA
- AuroRA if a reliable implementation exists

### Skip for now

Skip:

- token-selective methods for single-task image classification
- context-compression adapters
- tensor-parallel communication adapters
- any method requiring vendored fragile code before baseline is stable

---

## BG. Updated Optimizer Experiment Ladder

Do not replace AdamW before the baseline.

Add modern optimizers as controlled experiments.

### Baseline

```yaml
optimizer:
  name: adamw
  fused: true
  beta1: 0.9
  beta2: 0.999
```

### Tier 1 optimizer experiment

Schedule-Free AdamW:

```yaml
optimizer:
  name: schedule_free_adamw
  warmup_steps: 500
  lr: 1.0e-4
train:
  scheduler: none
```

Purpose:

- test whether removing scheduler choice improves stability and reduces tuning burden

Promotion rule:

- must beat WSD baseline on Natix reward or MCC
- must not worsen calibration
- must not complicate checkpoint resume

### Tier 2 optimizer experiment

Muon/Riemannian-style LoRA optimizer:

```yaml
optimizer:
  name: muon_lora_hybrid
```

Rules:

- apply only to 2D adapter matrices
- keep AdamW for head, bias, norm, scalar, and non-matrix params
- must log parameter grouping explicitly

This is not day-one.

---

## BH. Updated Soup And Adapter Merging Ladder

Baseline remains greedy soup.

Add PEFT merging experiments only after baseline soup works.

### Baseline

```yaml
soup:
  method: greedy
  candidate_source: ema_checkpoints
  top_k: 8
```

### Tier 1 merging experiment

TIES:

```yaml
soup:
  method: ties
  density: 0.5
```

Purpose:

- resolve sign conflicts between adapters/checkpoints

### Tier 2 merging experiment

DARE + TIES:

```yaml
soup:
  method: dare_ties
  density: 0.7
```

Rule:

- do not tune density endlessly
- compare against greedy soup using the same candidate set

---

## BI. Updated Calibration Ladder

Baseline remains temperature scaling because it is simple and reliable.

Add focal temperature scaling as a controlled branch.

### Baseline

```yaml
calibration:
  method: temperature
  optimizer: lbfgs
  temperature_bounds: [0.5, 5.0]
  acceptance_ece: 0.05
```

### Tier 1 calibration experiment

```yaml
calibration:
  method: focal_temperature
  optimize:
    - temperature
    - focal_gamma
```

Purpose:

- test whether calibration aligned with focal/ASL-style training improves ECE/NLL

Promotion rule:

- must reduce ECE or NLL
- must not reduce Natix reward after thresholding

### Later calibration experiments

Only if needed:

- Venn-Abers
- Platt
- instance-wise temperature
- adaptive calibration branch

---

## BJ. Deployment Acceleration Roadmap

Training acceleration and inference acceleration are separate.

### Training

Default:

- `torch_compile: false` for C-RADIO PEFT

Reason:

- correctness first
- old repo hit Inductor/C-RADIO/PEFT failures

### Server inference

First acceleration experiment:

```yaml
inference:
  torch_compile: true
  compile_mode: reduce-overhead
```

Rules:

- compile fixed input shapes first
- benchmark cold start separately from steady state
- compare no-compile vs compile latency

### PyTorch-native export

Add:

```text
infer/export_torch.py
```

Use `torch.export` when:

- PyTorch-native deployment is acceptable
- model graph exports cleanly
- C-RADIO remote/custom code path does not block export

### Edge/NVIDIA deployment

Use ONNX + TensorRT only if:

- edge deployment is required
- TensorRT supports the exported graph
- calibration/threshold/preprocessing remain identical

Files:

```text
infer/export_onnx.py
infer/export_tensorrt.py
```

Do not build TensorRT first.

Build a correct predictor/export contract first.

---

## BK. Albumentations And License Policy

Keep:

```text
albumentations==2.0.8 or validated compatible range
```

Do not switch to AlbumentationsX or any replacement without license review.

Reason:

- augmentation libraries can have license implications
- NATIX/commercial use must avoid accidental AGPL/commercial-license violations

All dependency licenses must be captured in:

```text
metadata/licenses.json
```

for exported artifacts.

---

## BL. Updated v1 Execution Order With 2026 Changes

### Phase 0: environment proof

1. create v1 package
2. create `pyproject.toml`
3. lock with `uv`
4. install PyTorch 2.11 target stack
5. run no-GPU tooling tests
6. run C-RADIO HF load smoke
7. run PEFT checkpoint roundtrip

### Phase 1: config and architecture

1. implement `jsonargparse + Pydantic v2`
2. implement config schemas
3. implement artifact paths
4. implement dataset manifest validation
5. implement split leakage checks

### Phase 2: model and PEFT correctness

1. implement C-RADIO HF loader
2. implement TorchHub fallback
3. implement PEFT injection
4. implement no-text-LoRA guard
5. implement LoRA grad audit

### Phase 3: baseline training

1. smoke
2. LP
3. Stage 1 WSD
4. EMA
5. greedy soup
6. calibration

### Phase 4: controlled 2026 experiments

1. DoRA
2. GraLoRA
3. DeLoRA
4. Schedule-Free AdamW
5. TIES soup
6. focal temperature scaling
7. selective TTA

### Phase 5: deployment/export

1. safetensors export
2. predictor roundtrip
3. torch.export experiment
4. ONNX/TensorRT only if deployment requires it

---

## BM. What To Replace From Earlier Plan

Replace these earlier ideas:

| Earlier plan text | Replace with |
|---|---|
| Hydra as canonical config | `jsonargparse + Pydantic v2` |
| PyTorch 2.7 baseline | Target PyTorch 2.11 after smoke validation |
| Transformers generic modern range | Transformers v5.5 target after C-RADIO/PEFT roundtrip |
| PEFT ladder without GraLoRA/DeLoRA | Add GraLoRA and DeLoRA as controlled branches |
| Soup only greedy/uniform | Add TIES and DARE/TIES after greedy baseline |
| Calibration only temperature/Platt | Add focal temperature scaling branch |
| Inference export only safetensors/predictor | Add torch.export and ONNX/TensorRT roadmap |
| Optional data tooling | Mandatory manifest/hash validation; DVC optional when churn grows |

Do not replace:

- C-RADIOv4-first
- HF Trainer + PEFT Phase 1
- no text-side LoRA
- stage isolation
- EMA mandatory full runs
- WSD Stage 1
- cosine Stage 2
- selective TTA
- ROADWork ontology
- export contract
