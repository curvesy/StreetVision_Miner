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
- the official usage stack still emphasizes TorchHub and adaptor-aware behavior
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
