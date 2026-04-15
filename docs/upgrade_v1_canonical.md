# `roadwork_classifier_v1` Canonical Build Spec

Date: 2026-04-15

Status: canonical implementation plan

Purpose: build a clean, modern, C-RADIOv4-first `roadwork_classifier_v1` package without losing the validated work and research from the old `roadwork_classifier` project.

This document is the file future agents should follow.

The larger [upgrade_v1.md](upgrade_v1.md) remains the full research archive.

This file removes duplication and keeps the final decisions only.

---

## 1. Source Coverage

This canonical spec consolidates the useful parts of:

- [upgrade1.md](upgrade1.md)
- [upgrade2.md](upgrade2.md)
- [upgrade3.md](upgrade3.md)
- [upgrade4.md](upgrade4.md)
- [upgrade5.md](upgrade5.md)
- [upgrade6.md](upgrade6.md)
- [upgrade_v1.md](upgrade_v1.md)
- [upgrade_v1_2026_update.md](upgrade_v1_2026_update.md)
- [improvement.md](improvement.md)
- [improvment12.md](improvment12.md)
- [improveent14.md](improveent14.md)
- [improvment_1.md](improvment_1.md)
- [improvment_3.md](improvment_3.md)
- [improvment_3.1.md](improvment_3.1.md)
- [plan_update_001.md](../plan_update_001.md)

Additional indexed old notes that are treated as evidence, not authority:

- `improvement10.md`
- `improvement11.md`
- `improvement115.md`
- `improvement12.md`
- `improvement13.md`
- `improvement14.md`
- `improvement15.md`
- `improvement4.md`
- `improvment9.md`
- `roadwork_classifier/improvement5.md`
- `roadwork_classifier/improvement6.md`
- `roadwork_classifier/improvement8.md`
- `roadwork_classifier/improvment7.md`

If those notes conflict with this canonical file, this file wins.

It also reflects what the old repo already proved:

- C-RADIOv4 can be loaded and trained.
- LoRA correctness required exact vision-only targeting.
- Text-side LoRA was wrong for the image-only classifier.
- Stage 1 must fail if LoRA optimizer groups are empty.
- The C-RADIO vision-stem input-grad hook is necessary for PEFT + checkpointing safety.
- `torch.compile` is not safe as a default for C-RADIO PEFT training.
- LP checkpoints must not share Stage 1 resume namespace.
- Evaluation must not silently fall back from Stage 2 artifacts to Stage 1 artifacts.

---

## 2. Current Repo Boundary

This document is a build spec for a new `roadwork_classifier_v1` package.

It is not a claim that the current `roadwork_classifier/` package already has this architecture.

Current live repo facts:

- the old package is still named `roadwork_classifier`
- the old package uses a flat layout, not `src/`
- the old package uses dataclass config plus argparse, not `jsonargparse + Pydantic v2`
- the old package has several long files, including the train runner and config registry
- the old package already contains valuable validated logic that must be migrated, not discarded
- the old package still contains defaults that are safe only because apex experiments override them

Migration rule:

- do not blindly edit old `roadwork_classifier/` into v1 shape
- build `roadwork_classifier_v1/` in parallel
- copy only validated behavior from old code
- preserve old package until v1 smoke, training, checkpoint roundtrip, export, and inference all pass

Live old-repo quick fixes before any serious old-package GPU run:

| File | Current risk | Correct action |
|---|---|---|
| `roadwork_classifier/config/base.py` | `torch_compile` base default can enable unsafe C-RADIO PEFT compile. | Default to `False`; opt in only for proven inference or non-PEFT paths. |
| `roadwork_classifier/config/base.py` | `llrd_decay=0.85` is too aggressive for the current C-RADIO/DINO apex policy. | Default to `0.92`; experiments may override lower values deliberately. |
| `roadwork_classifier/config/base.py` | `asl_gamma_pos=1.0` disagrees with the hard-negative ASL policy. | Default to `0.0` if ASL remains in config. |
| `roadwork_classifier/config/experiments.py` | `cradiov4h_apex` uses cosine while this spec makes WSD the v1 Stage 1 default. | Keep old cosine only as a named baseline; use `*_lpft_wsd` for v1-aligned runs. |
| `roadwork_classifier/config/experiments.py` | C-RADIO apex uses Stage 1 CutMix while this spec keeps early PEFT clean-label. | Move CutMix to a late-stage or Stage 2 ablation unless validation proves Stage 1 benefit. |
| `docs/upgrade_v1_canonical.md` | Invalid old plan names `dual_blend` / `siglip_summary` can create bad configs. | Use public feature modes `dual`, `siglip2`, and `blended`; adaptor keys are internal. |

---

## 3. Final Decisions

These are the final decisions. If any old doc disagrees, this section wins.

| Area | Decision |
|---|---|
| Project strategy | Build `roadwork_classifier_v1` in parallel. Do not keep expanding old `roadwork_classifier`. |
| First backbone | C-RADIOv4-H first. C-RADIOv4-SO400M only if H is too slow or too expensive. |
| Later backbones | DINOv3 later only if C-RADIOv4 plateaus or error mining proves complementary value. |
| SigLIP2 | Standalone SigLIP2 deferred; C-RADIOv4 already includes SigLIP2 teacher signal. |
| Model loading | Hugging Face C-RADIOv4 pinned revision first. TorchHub fallback only. |
| Config system | `jsonargparse + Pydantic v2`. Hydra is not canonical. |
| Training engine | HF Trainer + PEFT for Phase 1. Fabric only if later justified. |
| Package manager | `uv` with committed lockfile. |
| Layout | `src/` layout. |
| Python | Python 3.12+. |
| PyTorch | Target 2.11 after C-RADIO smoke validation. Use newest version that passes smoke. |
| Transformers | Target v5.5 after HF C-RADIO load and PEFT roundtrip validation. |
| PEFT | Use latest stable resolvable package. Do not hard-require unreleased versions. |
| PEFT baseline | LoRA r64 all-linear C-RADIO vision targets with `pissa_niter_16` or native orthogonal/LoRAM-style init if installed PEFT supports it cleanly. |
| PEFT branches | GraLoRA, DeLoRA, AuroRA, LoRAM/orthogonal-init, DoRA short ablation only, RSLoRA controlled ablation only. |
| PEFT target policy | Vision transformer only. Explicitly exclude text modules. |
| Feature mode | Required ablation: `dual` vs `siglip2`; `blended` is fallback/baseline. |
| LP | Separate LP stage and artifact directory. |
| Stage 1 | PEFT + WSD + EMA. |
| Stage 2 | Partial unfreeze + cosine by default. |
| EMA | Mandatory for full candidate runs. Optional only for smoke/debug. |
| Soup | Uniform for same-run EMA checkpoints, greedy for heterogeneous candidates, TIES/DARE later. |
| Calibration | Temperature baseline + ECE gate first; enhanced/domain-aware/CalAttn only with fallback. Threshold on `val_calib`. |
| TTA | Selective only. Identity first. Per-view validation. StableTTA-style aggregation if implemented. Logit averaging. Confidence skip. |
| CutMix | Disabled for LP and early Stage 1. Late Stage 1 or Stage 2-only ablation after clean-label baseline. |
| Data | Manifest/hash versioning mandatory. DVC optional later. |
| Splits | Sequence/GPS/time/source-aware. Avoid random image split if correlated frames exist. |
| Domain workflow | ROADWork ontology, hard mining, label cleaning, temporal propagation candidates. |
| Inference | Exported artifact must be independent from Trainer and optimizer state. |
| Monitoring | Prediction logs, uncertainty buckets, drift, review queue. |
| CI | Ruff, pyright, pytest, config validation, no-GPU smoke. GPU smoke manual/scheduled. |

---

## 4. What Not To Do

Do not:

- rewrite the old package in place
- build one 900-line `run.py` again
- use random image splits if sequence/source metadata exists
- let Stage 1 resume from LP checkpoints
- train if LoRA optimizer group count is zero
- train if any trainable LoRA lands under `.text_model.`
- use `torch.compile` for C-RADIO PEFT training by default
- average probabilities for ensemble fusion
- deploy threshold `0.5` by habit
- use TTA on every image without validation
- move to AlbumentationsX without license review
- make Hydra canonical in v1
- hardcode tracking vendor logic into every stage
- add every PEFT paper as a default
- make DoRA the main full-run recipe before a short ablation proves value
- use RSLoRA without adjusting `alpha` and logging actual scale
- use invalid C-RADIO public names such as `dual_blend` or `siglip_summary`
- confuse internal C-RADIO adaptor keys with public config feature modes
- treat 99% as guaranteed by architecture alone

---

## 5. Target Repository Layout

Create:

```text
roadwork_classifier_v1/
  pyproject.toml
  uv.lock
  README.md
  MODEL_CARD.md
  LICENSES.md
  conf/
    experiments/
    model/
    peft/
    train/
    data/
    runtime/
    calibration/
    tta/
    augmentation/
  src/
    roadwork_classifier_v1/
      __init__.py
      cli/
        app.py
        train.py
        eval.py
        export.py
        validate_data.py
      config/
        loader.py
        overrides.py
        validation.py
        schemas/
          __init__.py
          data.py
          model.py
          peft.py
          train.py
          runtime.py
          calibration.py
          export.py
      data/
        dataset.py
        manifests.py
        validation.py
        leakage.py
        splits.py
        transforms.py
        metadata.py
        temporal.py
        bucket_registry.py
        dataset_versions.py
      models/
        protocol.py
        registry.py
        heads.py
        losses.py
        ema.py
        soup.py
        backbones/
          radio_common.py
          cradiov4.py
          dinov3.py
        adapters/
          peft_apply.py
          peft_io.py
          peft_targets.py
          flylora.py
      train/
        context.py
        pipeline.py
        trainer.py
        optim.py
        schedulers.py
        wsd_branching.py
        callbacks.py
        guards.py
        artifacts.py
        checkpointing.py
        sentinels.py
        telemetry.py
        tracking.py
        promotion.py
        metrics.py
        evaluator.py
        calibration/
          temperature.py
          focal_temperature.py
          platt.py
          venn_abers.py
        stages/
          smoke.py
          lp.py
          peft.py
          partial.py
          soup.py
          calibrate.py
          evaluate.py
      analysis/
        error_mining.py
        evidence_mining.py
        label_cleaning.py
        bucket_metrics.py
        report.py
      infer/
        exporter.py
        predictor.py
        tta.py
        ensemble.py
        uncertainty.py
        evidence.py
        export_torch.py
        export_onnx.py
        export_tensorrt.py
      runtime/
        precision.py
        attention.py
        seed.py
      serve/
        app.py
        worker.py
        schemas.py
  tests/
    unit/
    integration/
    smoke/
```

File-size rule:

- target under 250 lines per source file
- if a file exceeds 250 lines, document why
- split by responsibility, not by arbitrary categories

---

## 6. Package And Dependency Policy

Use `uv`.

Use a lockfile.

Use validated latest stack, not blind latest.

Target dependency policy:

```toml
[project]
requires-python = ">=3.12"

dependencies = [
  "torch>=2.11.0",
  "torchvision",
  "transformers>=5.5.0,<6.0",
  "peft>=0.18.1",
  "accelerate",
  "datasets",
  "safetensors>=0.7.0",
  "jsonargparse",
  "pydantic>=2.12",
  "Pillow",
  "albumentations>=2.0.8",
  "scikit-learn",
  "numpy",
  "scipy",
]

[project.optional-dependencies]
dev = [
  "ruff",
  "pyright",
  "pytest",
]
tracking = [
  "mlflow",
]
serve = [
  "fastapi",
  "uvicorn[standard]",
]
experiments = [
  "schedulefree",
]
```

Important:

- match `torchvision` to the installed PyTorch/CUDA wheel from official PyTorch guidance
- do not guess a torchvision version
- use latest stable PEFT that passes local adapter injection, checkpoint save/load, and resume smoke
- do not require a claimed new PEFT version until `uv lock` resolves it and C-RADIO PEFT roundtrip passes
- GraLoRA/DeLoRA/AuroRA configs are allowed only if installed PEFT exposes them cleanly or the implementation is isolated as experimental
- prefer native PEFT flags over vendored research code when the native implementation exists
- check for native orthogonal init support before implementing LoRAM-style custom init
- treat LoRA-FA, RandLoRA, QAT-LoRA, BD-LoRA, PVeRA, PSOFT, Cartridges, and similar new PEFT features as experiment-lane candidates, not first-run defaults
- do not switch to AlbumentationsX without license approval
- use Albumentations 2.x-compatible API only
- no deprecated `always_apply`; use `p=1.0`
- use `RandomResizedCrop(size=(height, width))`
- use `ImageCompression(quality_range=(low, high))`
- use `GaussNoise(std_range=..., mean_range=...)`

Validation before GPU rental:

1. `uv sync`
2. import all packages
3. load C-RADIOv4-H from HF pinned revision
4. apply PEFT adapter
5. run one forward
6. run one backward
7. save PEFT checkpoint
8. reload PEFT checkpoint

---

## 7. Config System

Canonical:

```text
jsonargparse + Pydantic v2 + YAML configs
```

Roles:

- `jsonargparse`: CLI, config loading, overrides
- Pydantic v2: schema validation and cross-field validation
- YAML: experiment composition

Hydra is not canonical.

Why:

- Hydra is battle-tested but release cadence is old
- v1 should start on an active type-driven stack
- JSON/YAML config plus Pydantic validation is easier for agents to reason about
- `jsonargparse` is aligned with LightningCLI style without forcing Lightning Trainer

Example command:

```bash
uv run roadwork-train fit \
  --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml \
  --train.stage1.epochs=60
```

Required schema behavior:

- reject unknown config fields
- reject invalid stage combinations
- reject `torch_compile=true` for C-RADIO PEFT unless explicit experimental override
- reject Stage 1 if PEFT method requires unavailable installed package support
- reject full candidate run if EMA disabled
- reject deployment export if calibration missing

---

## 8. C-RADIOv4 Model Policy

Primary:

- C-RADIOv4-H
- Hugging Face load path
- pinned revision
- `trust_remote_code=True` only with pinned revision
- TorchHub fallback only

Run manifest must record:

```json
{
  "model_provider": "huggingface",
  "model_name_or_path": "nvidia/C-RADIOv4-H",
  "model_revision": "...",
  "trust_remote_code": true,
  "processor_class": "...",
  "feature_mode": "dual",
  "input_resolution": 512
}
```

Public feature modes:

- `dual`: concatenate SigLIP2-g adaptor summary and DINOv3 adaptor summary
- `siglip2`: use SigLIP2-g adaptor summary only
- `blended`: use default RADIO blended summary fallback

Internal C-RADIO adaptor keys:

- `siglip2-g`
- `dino_v3`

Do not expose internal adaptor keys directly as user-facing config names.

Phase 0 C-RADIO adaptor smoke:

1. load HF `nvidia/C-RADIOv4-H` with pinned revision
2. verify TorchHub fallback separately
3. print available adaptor keys
4. verify `siglip2-g` and `dino_v3` outputs if the backend exposes them
5. verify `dual`, `siglip2`, and `blended` output feature dimensions
6. verify nearest supported resolution is used
7. verify preprocessing comes from the processor/backbone, not global ImageNet defaults
8. save adaptor smoke results to `runs/<run>/preflight/cradio_backend.json`

Required first ablation:

```text
cradiov4h_dual_lora_r64_pissa_lpft_wsd
cradiov4h_siglip2_lora_r64_pissa_lpft_wsd
```

Selection:

1. Natix reward
2. MCC
3. ECE
4. false-positive cost
5. latency

Dense feature lane:

- not part of first classifier
- reserved for evidence mining and future ROI rescue
- must not be blocked by architecture

---

## 9. Data Manifest, Splits, And Leakage

Every dataset version gets:

```text
data/versions/<version>/manifest.json
```

Each record:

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

Split priority:

1. sequence id
2. GPS cluster
3. time/session id
4. source/upload id
5. perceptual hash cluster
6. embedding neighbor cluster
7. random only if no grouping exists

Preflight must check:

- path exists
- image readable
- RGB conversion possible
- label valid
- split valid
- no duplicate `sample_id`
- no duplicate hash across splits unless explicitly allowed
- no sequence leakage
- no GPS/time leakage when metadata exists
- no near-duplicate leakage when hash/embedding checks enabled
- class balance report written
- resolution distribution report written

Outputs:

```text
runs/<run>/preflight/data_validation.json
runs/<run>/preflight/split_report.json
runs/<run>/preflight/leakage_report.json
```

DVC:

- optional later
- use when dataset churn grows
- manifest/hash is mandatory day one

---

## 10. ROADWork Domain Strategy

This is not generic image classification.

Work-zone scenes are long-tail and ambiguous.

Use a roadwork ontology.

Positive evidence buckets:

- workers visible
- heavy machinery visible
- lane closure
- cones/barrels with active work context
- arrow board or temporary traffic control
- road repair surface evidence
- construction vehicle interacting with lane
- edge-of-frame work zone
- night/adverse-weather work zone

False-positive-risk buckets:

- signage only with no active work
- cones/barrels stored on roadside
- parked construction vehicle with no active work
- ordinary road markings
- non-roadwork urban clutter
- shoulder objects unrelated to roadwork
- temporary-looking signs for non-construction events

Ambiguous buckets:

- transient setup
- workers arriving or leaving
- partial setup with no clear activity
- blocked/occluded machinery
- sequence-inconsistent frame
- far-distance weak cue

After Stage 1:

- run hard mining
- create/revise buckets
- review uncertain and high-confidence mistakes
- update label-cleaning queue

External ROADWork validation:

- run zero-shot or direct inference on ROADWork-style external work-zone data after the first strong NATIX checkpoint
- do not train on ROADWork before measuring transfer
- bucket errors with the same ontology used for NATIX
- use the result as a domain-gap signal, not as the primary model-selection metric
- if ROADWork transfer fails while NATIX validation is high, treat the NATIX split as potentially too narrow or leaky

Bucket metrics:

```text
runs/<run>/reports/bucket_metrics.json
```

---

## 11. Temporal And Sequence Policy

If sequences exist, use them for data governance first.

Do not immediately build a video model.

Temporal propagation candidates:

- same sequence id
- ±2 adjacent frames
- GPS/time continuity if available
- low scene change if hashes/features exist

Block propagation when:

- scene cut
- high vehicle speed with large visual change
- intersection transition
- label boundary uncertain
- original label ambiguous

Outputs:

```text
data/temporal/propagation_candidates.csv
data/temporal/propagation_accepted.csv
data/temporal/propagation_rejected.csv
```

---

## 12. Preprocessing And Resolution

C-RADIO preprocessing must follow the official processor/preprocessor contract.

Do not apply generic ImageNet normalization unless official C-RADIO processing requires it.

Albumentations policy:

- augmentation code must use current 2.x argument names
- every transform must set `p`
- model-specific preprocessing happens after augmentation
- C-RADIO normalization is not globally ImageNet normalization
- transform config must be saved in the run manifest

Resolution ladder:

```text
model/cradiov4_h_dual_512.yaml
model/cradiov4_h_siglip2_512.yaml
model/cradiov4_h_blended_512.yaml
model/cradiov4_h_dual_768.yaml
model/cradiov4_h_vitdet_highres.yaml
```

Default:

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

Use high resolution when:

- false negatives contain tiny/distant work zones
- hard examples are edge-of-frame
- signs/cones vanish after resize
- 512 plateaus below target

Do not use high resolution blindly if it prevents enough ablations.

Crop policy:

- preserve aspect ratio where possible
- avoid aggressive center crop as only path
- support letterbox or resize-shorter-side
- log crop policy in run manifest
- log original width/height and post-transform width/height
- keep an aspect-preserving branch for dashcam frames
- compare aspect-preserving resize against square crop on hard false negatives before promoting high resolution

---

## 13. PEFT Policy

Always:

- C-RADIO vision transformer only
- exact target resolution
- exclude text modules
- fail if text-side LoRA exists
- fail if LoRA trainable count is zero
- fail if optimizer LoRA group count is zero
- run LoRA gradient audit after first backward

Baseline:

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

Initialization policy:

- first baseline uses `pissa_niter_16` because it is available and proven in the old repo workflow
- native PEFT `orthogonal` init is a required branch if installed PEFT supports it
- LoRAM-style orthogonal/magnitude initialization is treated as a separate branch, not as a vague add-on to PiSSA
- do not vendor fragile custom LoRAM code into the production path before baseline roundtrip passes
- EVA is reserved for final/ceiling experiments because it can add expensive activation/SVD setup
- random noise-and-zero LoRA init is acceptable only as a control branch

Head-saving rule:

- classifier head must remain trainable after PEFT wrapping
- classifier head must be saved with adapter checkpoints
- verify `modules_to_save` tensors after adapter injection
- avoid unsafe `bias="all"` plus shared tensor serialization patterns

Target discovery rule:

- discover actual linear module names from `model.named_modules()`
- prefer exact resolved vision module names over broad suffix matching
- C-RADIO fused QKV target is expected around `attn.qkv`
- expected vision targets are `attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2`
- text modules are banned
- unresolved target patterns fail before training

First branch after baseline:

```yaml
peft:
  method: lora
  r: 32
  alpha: 64
  init_lora_weights: orthogonal
```

Required experiment ladder:

- LoRA r64 all-linear + `pissa_niter_16`
- LoRA r64 all-linear + native `orthogonal` or LoRAM-style init
- GraLoRA r32 all-linear
- DeLoRA r64 all-linear
- AuroRA if the installed PEFT stack exposes it cleanly
- DoRA r32 short ablation only
- RSLoRA controlled ablation with adjusted `alpha`

Method rationale:

- GraLoRA: use when high-rank LoRA plateaus; it addresses gradient entanglement/outlier-channel dominance with block-wise low-rank decomposition.
- DeLoRA: use when LR sensitivity is high; track `delora_lambda` as a primary ablation axis because it controls the Frobenius-norm boundary.
- AuroRA: nonlinear adapter branch; required experiment if supported cleanly, but not a production default until checkpoint/export is stable.
- DoRA: may help low-rank/few-shot regimes but can add major training overhead; never make it the main full-run recipe without a 10-epoch win on this dataset.
- RSLoRA: only with explicit scale accounting; `alpha / sqrt(r)` can overshoot on small data if copied blindly.
- CoLoRA: future C-RADIO research lane because it models inter-layer correlation; do not block v1 baseline on it.
- NoRA: watch-list only until vision classification evidence exists.

Later:

- C3A
- WaveFT
- LoRA+
- RandLoRA
- FlyLoRA only for future multi-backbone phase
- LoRA-GA only if supported by installed PEFT or isolated cleanly
- EVA rank redistribution only for controlled final/ceiling experiments
- LoRA-FA only for memory/rank expansion experiments
- QAT-LoRA only for deployment quantization experiments

Rank-collapse monitoring:

- log SVD energy of `lora_B @ lora_A` for early, middle, and late transformer blocks
- run this every 10 epochs during long PEFT runs
- flag collapse if one singular value holds more than 90% of update energy
- if collapse appears, test LoRA-B-only weight decay and lower LR before increasing rank

Skip:

- token-selective adapters for this image-only binary task
- tensor-parallel communication adapters for single GPU
- vendored fragile adapter code before baseline is stable

Promotion rule:

A PEFT method becomes default only if:

- improves `val_model` MCC
- improves or preserves Natix reward
- does not worsen ECE beyond gate
- survives test evaluation
- does not introduce checkpoint/load fragility
- does not add unacceptable GPU cost

---

## 14. Training Stage Pipeline

Stages:

1. data preflight
2. smoke
3. LP
4. Stage 1 PEFT
5. Stage 1 soup
6. Stage 1 hard mining
7. Stage 2 partial unfreeze
8. Stage 2 soup
9. calibration
10. evaluation
11. export

Stage directories:

```text
runs/<run>/
  preflight/
  smoke/
  lp/
  stage1/
  stage1_soup/
  analysis/
  stage2/
  stage2_soup/
  calibration/
  evaluate/
  export/
```

No stage scans another stage’s checkpoints unless paths are passed explicitly.

Sentinel exists but artifact missing means fail.

No silent fallback.

---

## 15. Smoke Stage

Purpose:

- prove model load
- prove processor
- prove PEFT injection
- prove optimizer groups
- prove backward graph
- prove checkpoint roundtrip

Required checks:

- C-RADIO loads
- input batch passes forward
- loss computes
- backward succeeds
- LoRA gradients exist
- head gradients exist
- no text LoRA
- PEFT checkpoint saves and reloads

Smoke is not a quality run.

It is a rental-GPU safety gate.

---

## 16. LP Stage

LP trains:

- classification head
- branch gate if present

LP does not train:

- C-RADIO backbone
- PEFT adapters

Config:

```yaml
lp:
  enabled: true
  epochs: 3
  lr: 1.0e-3
  scheduler: constant
  output_dir: runs/${run.name}/lp
```

LP sanity gate:

- require `eval_mcc` present
- require loss not exploded
- fail if clearly diverged

LP checkpoints never share Stage 1 namespace.

---

## 17. Stage 1 PEFT

Default:

```yaml
stage1:
  epochs: 60
  scheduler: wsd
  lr_lora: 1.5e-4
  lr_head_multiplier: 3.0
  gradient_checkpointing: true
  checkpointing_use_reentrant: false
  torch_compile: false
```

WSD:

```yaml
train:
  warmup_ratio: 0.05
  stable_ratio: 0.80
  cooldown_ratio: 0.15
  cooldown_shape: cosine
  min_lr_ratio: 0.01
```

Cooldown is a first-class ablation axis.

```yaml
wsd_cooldown_ablation:
  shapes_to_test: [cosine, linear, sqrt, exponential]
  beta2_stable: 0.95
  beta2_cooldown: 0.999
  save_branch_start: true
```

Rules:

- do not treat WSD as only one fixed curve
- save the stable-phase endpoint so cooldown branches can be compared without rerunning the full stable phase
- do not inherit short-grid `adam_beta2=0.95` into full WSD cooldown unless explicitly testing it
- full WSD candidates should use high cooldown `beta2` unless local ablation proves otherwise
- compare cooldown branches by Natix reward, MCC, ECE, and false-positive cost

WSD-S planned mode:

- save stable-phase checkpoints
- branch alternate cooldowns
- use branch outputs as soup candidates

EMA:

```yaml
ema:
  enabled: true
  decay: 0.9998
  evaluate_ema: true
  checkpoint_ema: true
  soup_from_ema: true
```

Full candidate runs require EMA.

Precision policy:

```yaml
precision:
  bf16: true
  fp16: false
  grad_scaler: false
```

Use BF16 by default on supported GPUs.

Fallback:

```yaml
precision:
  bf16: false
  fp16: true
  grad_scaler: true
```

Use FP16 + GradScaler only if:

- GPU lacks good BF16 support
- BF16 run shows NaN/Inf losses
- DoRA or another adapter branch is numerically unstable

Every run logs:

- precision mode
- autocast dtype
- GradScaler enabled/disabled
- NaN/Inf count if detected

---

## 18. Stage 2 Partial Unfreeze

Default:

```yaml
stage2:
  enabled: true
  epochs: 15
  scheduler: cosine
  unfreeze_last_n_blocks: 4
  backbone_lr: 2.0e-5
  adapter_lr_multiplier: 0.25
  head_lr_multiplier: 3.0
  llrd_decay: 0.92
```

Stage 2 uses cosine by default because newly unfrozen backbone parameters need smooth decay.

WSD Stage 2 is only an ablation.

LLRD:

```text
adapter_lr(block_i) = base_lora_lr * (0.92 ** (num_blocks - 1 - block_i))
```

If block index cannot be resolved:

- keep parameter in optimizer
- use base LR
- log unresolved name
- do not silently drop

---

## 19. Optimizers

Baseline:

```yaml
optimizer:
  name: adamw
  fused: true
  beta1: 0.9
  beta2: 0.999
```

Short LR grids:

```yaml
optimizer:
  beta2: 0.95
```

Do not inherit grid beta2 into full WSD runs.

Experiment 1:

```yaml
optimizer:
  name: schedule_free_adamw
  warmup_steps: 500
train:
  scheduler: none
```

Experiment 2:

```yaml
optimizer:
  name: muon_lora_hybrid
```

Muon hybrid rules:

- only 2D adapter matrices
- AdamW for head/bias/norm/scalars
- explicit optimizer group report required

Experiment 3:

```yaml
optimizer:
  name: c_adamw
```

C-AdamW is a speed/stability ablation only.

It cannot replace AdamW unless it improves or preserves:

- Natix reward
- MCC
- ECE
- checkpoint/resume behavior
- wall-clock time

---

## 20. Soup And Adapter Merging

Baseline:

```yaml
soup:
  method: uniform
  top_k: 8
  candidate_source: ema_checkpoints
  objective: natix_reward
  fallback_objective: mcc
```

Same-run rule:

- use uniform soup when all candidates come from one run and one recipe
- this preserves trajectory averaging and avoids overfitting the soup selector to a small validation set
- evaluate uniform soup against the single best EMA checkpoint before promoting it

Greedy rule:

- use greedy soup when candidates come from different recipes, cooldown branches, seeds, PEFT methods, or feature modes
- greedy selection objective is Natix reward first, MCC second
- log every candidate accepted and rejected

Greedy algorithm:

1. sort candidates by objective
2. start with best
3. average in next candidate
4. evaluate
5. keep only if objective improves

Experiments:

```yaml
soup:
  method: ties
  density: 0.5
```

```yaml
soup:
  method: dare_ties
  density: 0.7
```

TIES/DARE must compare against greedy soup using the same candidates.

Optional MonoSoup branch:

```yaml
soup:
  method: monosoup
  candidate_source: trajectory_checkpoints
```

Use MonoSoup only after greedy soup baseline works.

MonoSoup implementation note:

- run offline after training
- never overwrite the original checkpoint
- compare original best, uniform soup, greedy soup, and MonoSoup on the same `val_model`, `val_calib`, and test protocol
- keep MonoSoup as post-training tooling until it wins repeatedly

It must preserve:

- calibration behavior
- threshold behavior
- export/predictor roundtrip

---

## 21. Loss And Augmentation

Default loss:

```yaml
loss:
  name: focal
  alpha: 0.25
  gamma: 2.0
```

Loss ladder:

- focal is the first C-RADIO baseline because it matches the old repo's strongest validated path
- ASL is a hard-negative branch, not a universal default
- PolyLoss is a branch for SigLIP-like sigmoid-pretraining geometry and CutMix-compatible experiments
- weighted CE is a diagnostic branch only

ASL branch:

```yaml
loss:
  name: asl
  gamma_neg: 4
  gamma_pos: 0
  clip: 0.05
```

Label smoothing:

- optional ablation
- not default

CutMix:

```yaml
augmentation:
  lp:
    cutmix_alpha: 0.0
  stage1_early:
    cutmix_alpha: 0.0
  stage1_late_ablation:
    cutmix_alpha: 0.2
  stage2_ablation:
    cutmix_alpha: 0.3
```

Reason:

- binary scene labels can be damaged by mixed images
- roadwork cues are small/localized
- early adapter training needs clean labels
- label mixing can amplify early LoRA initialization instability
- use clean labels for LP and early Stage 1
- enable CutMix only after a clean-label baseline and only if validation reward improves

---

## 22. Calibration And Thresholding

Split usage:

- `val_model`: model selection and soup
- `val_calib`: calibration and threshold
- `test`: final report only

Baseline:

```yaml
calibration:
  method: temperature
  optimizer: lbfgs
  temperature_bounds: [0.5, 5.0]
  acceptance_ece: 0.05
```

Threshold:

```yaml
threshold:
  objective: natix_reward
  fallback_objective: mcc
```

Focal temperature experiment:

```yaml
calibration:
  method: focal_temperature
```

If ECE remains high:

- Platt
- Venn-Abers
- domain-aware calibration
- enhanced calibration ensemble
- CalAttn / instance-wise temperature

CalAttn experiment:

```yaml
calibration:
  method: cal_attn
  source_feature: cls_or_summary_norm
  hidden_dim: 64
  temperature_activation: softplus
  train_on: val_calib
  loss: ce_plus_brier
```

Rules:

- temperature scaling remains the minimum baseline and fallback
- enhanced/domain-aware calibrators must write ECE before and after calibration
- if enhanced calibration worsens ECE or Natix reward, fall back to temperature
- CalAttn is promoted only if it improves ECE without reducing MCC or Natix reward
- threshold selection always uses calibrated logits/probabilities from `val_calib`

Predictor must load:

- temperature
- threshold
- label schema

---

## 23. Selective TTA

TTA is selective uncertainty rescue.

It is not blanket inference.

Default candidate:

```yaml
tta:
  enabled: true
  mode: selective
  aggregate: stable_mean_logits
  confidence_skip: 0.95
  views:
    - name: identity_512
      resolution: 512
      transform: identity
    - name: hflip_512
      resolution: 512
      transform: horizontal_flip
    - name: identity_448
      resolution: 448
      transform: identity
    - name: identity_384
      resolution: 384
      transform: identity
```

Rules:

- identity first
- skip other views if confident
- average logits, not probabilities
- apply calibration after aggregation
- compare TTA vs no-TTA before deployment
- validate every non-identity view independently on `val_model`
- drop any view that hurts Natix reward, MCC, or ECE
- do not use naive multi-view averaging as an assumed win
- do not use C-RADIO resolutions that the backbone does not support cleanly
- StableTTA-style conflict-aware aggregation is preferred over simple averaging if implemented
- if latency matters, TTA is allowed only for uncertainty band samples

---

## 24. Hard Mining And Label Cleaning

Hard mining trigger:

- after Stage 1 best
- after Stage 1 soup
- before final test

Selection:

```text
abs(logit) < 0.5
```

Also collect:

- high-confidence false positives
- high-confidence false negatives

Review budget:

```yaml
hard_mining:
  uncertain_top_k: 300
  false_positive_top_k: 100
  false_negative_top_k: 100
```

Actions:

- `label_ok_hard`
- `label_error_fix`
- `ambiguous_exclude`
- `needs_context`
- `domain_bucket_new`

Outputs:

```text
runs/<run>/analysis/hard_examples.csv
runs/<run>/analysis/relabel_queue.csv
runs/<run>/analysis/failure_buckets.json
runs/<run>/analysis/fiftyone_export/
```

Review loop:

1. generate hard examples from the frozen checkpoint
2. review uncertain examples first
3. review high-confidence FP/FN second
4. assign every reviewed sample to one ontology bucket
5. write label changes to `changes.csv`
6. create a new dataset manifest version
7. rerun preflight leakage checks
8. rerun the smallest correctness smoke before any full GPU job

FiftyOne:

- optional visual UI
- CSV workflow mandatory

Dataset versioning after label cleaning:

```text
data/versions/<dataset_version>/changes.csv
data/versions/<dataset_version>/manifest.json
```

---

## 25. Inference And Export

Export is a complete decision artifact, not just weights.

Required tree:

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

Predictor must not import:

- HF Trainer
- optimizer
- checkpoint discovery
- training stage internals

Predictor returns:

- raw logit
- calibrated probability
- thresholded decision
- uncertainty bucket
- review flag

Deployment acceleration:

- server: `torch.compile` inference experiment
- PyTorch native: `torch.export`
- edge/NVIDIA: ONNX + TensorRT only if needed

---

## 26. Tracking, CI, And Monitoring

Tracking:

- local filesystem default
- local MLflow optional preferred backend
- W&B optional if dashboard/live SSH UX matters

Run registry:

```text
runs/registry.csv
```

Fields:

- run id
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

CI:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
uv run roadwork-config-check --config conf/experiments/cradiov4h_dual_lora_r64_pissa_lpft_wsd.yaml
```

Monitoring:

- score distribution drift
- class decision rate
- uncertainty bucket rate
- threshold margin distribution
- abstain/review rate
- FP/FN outcomes when labels arrive
- calibration drift when delayed labels exist

---

## 27. First Experiment Matrix

Run in this order.

### 1. Correctness

```text
cradiov4h_dual_lora_r64_pissa_smoke_lp_stage1
```

Pass conditions:

- C-RADIO HF load
- no text LoRA
- LoRA gradients exist
- optimizer groups nonzero
- checkpoint roundtrip passes
- LP isolated
- Stage 1 isolated

### 2. Feature mode ablation

```text
cradiov4h_dual_lora_r64_pissa_lpft_wsd
cradiov4h_siglip2_lora_r64_pissa_lpft_wsd
cradiov4h_blended_lora_r64_pissa_lpft_wsd
```

Pick by:

- Natix reward
- MCC
- ECE
- FP cost
- latency

### 3. PEFT branch

```text
cradiov4h_best_feature_lora_r64_orthogonal_lpft_wsd
cradiov4h_best_feature_loram_r64_lpft_wsd
cradiov4h_best_feature_gralora_r32_lpft_wsd
cradiov4h_best_feature_delora_r64_lpft_wsd
cradiov4h_best_feature_aurora_r32_lpft_wsd
cradiov4h_best_feature_dora_r32_10ep_ablation
cradiov4h_best_feature_rslora_r64_scaled_alpha_ablation
```

Only run branches supported by installed PEFT or isolated implementation.

DoRA rule:

- run only as a short ablation first
- promote to full run only if it beats LoRA by enough to justify wall-clock cost

RSLoRA rule:

- log effective scale
- adjust `alpha` to avoid overshoot
- never copy normal LoRA alpha blindly

### 4. Optimizer/soup/calibration branches

```text
cradiov4h_best_recipe_schedulefree
cradiov4h_best_recipe_ties_soup
cradiov4h_best_recipe_focal_temperature
cradiov4h_best_recipe_calattn
cradiov4h_best_recipe_stabletta
```

Offline post-training branches:

```text
cradiov4h_best_recipe_monosoup
cradiov4h_best_recipe_spectral_surgery
```

### 5. Stage 2

```text
cradiov4h_best_recipe_stage2_last4_cosine
cradiov4h_best_recipe_stage2_cutmix_ablation
```

### 6. Final candidate

```text
cradiov4h_best_recipe_ema_soup_calibrated_selective_tta
```

Do not run DINOv3 until C-RADIOv4 plateaus or error analysis proves need.

---

## 28. Implementation Phases

### Phase 0: environment proof

1. create v1 package
2. write `pyproject.toml`
3. create `uv.lock`
4. add Ruff/pyright/pytest
5. install target stack
6. run import smoke

### Phase 1: config and data

1. implement `jsonargparse + Pydantic`
2. implement schemas
3. implement manifest loader
4. implement data validation
5. implement split/leakage checks

### Phase 2: model and PEFT

1. implement C-RADIO HF loader
2. implement TorchHub fallback
3. implement backbone protocol
4. implement head
5. implement PEFT injection
6. implement no-text-LoRA guard
7. implement grad audit

### Phase 3: stages

1. smoke
2. LP
3. Stage 1 PEFT
4. EMA
5. WSD
6. checkpointing
7. greedy soup
8. calibration

### Phase 4: full training

1. Stage 2
2. Stage 2 soup
3. hard mining
4. label cleaning outputs
5. final evaluation

### Phase 5: experiments

1. native orthogonal / LoRAM-style init branch
2. GraLoRA
3. DeLoRA
4. AuroRA if cleanly supported
5. DoRA short ablation only
6. RSLoRA controlled-scale ablation
7. Schedule-Free AdamW
8. TIES/DARE
9. focal temperature
10. CalAttn
11. StableTTA/selective TTA
12. MonoSoup and Spectral Surgery offline post-training tools

### Phase 6: export and deployment

1. safetensors export
2. predictor roundtrip
3. model card
4. monitoring schema
5. torch.export experiment
6. ONNX/TensorRT only if required

---

## 29. Acceptance Checklist

v1 is ready when:

1. `uv sync` works from lockfile
2. `ruff check` passes
3. `pyright` passes or known issues are documented
4. `pytest` passes
5. config validates with `jsonargparse + Pydantic`
6. data validation catches bad images/labels/splits
7. C-RADIO HF load works with pinned revision
8. TorchHub fallback works or is explicitly disabled
9. PEFT injection is exact vision-only
10. no text-side LoRA is possible by accident
11. smoke backward proves LoRA gradients
12. LP writes only to `lp/`
13. Stage 1 writes only to `stage1/`
14. Stage 1 cannot resume from LP checkpoint
15. Stage 2 cannot silently fall back to Stage 1 artifact
16. EMA works for full runs
17. WSD works for Stage 1
18. uniform soup works for same-run EMA candidates
19. greedy soup works for heterogeneous candidates
20. calibration artifact is created
21. threshold artifact is created
22. ECE gate is enforced before deployment
23. rank-collapse diagnostics run for PEFT candidates
24. TTA views are individually validated before inclusion
25. export tree is complete
26. predictor loads export without Trainer
27. hard-mining CSV is produced
28. label-cleaning queue is produced
29. ROADWork-style external validation is run or explicitly deferred
30. final report includes MCC, Natix reward, ECE, AUROC, threshold, confusion matrix
31. model card and license metadata exist
32. CI runs local quality gates
33. production monitoring schema exists

---

## 30. What Stays In The Archive

Keep [upgrade_v1.md](upgrade_v1.md) as research archive.

Do not implement from the archive directly.

Use it only when you need rationale.

Implement from this file.

If this canonical file conflicts with the archive, this file wins.
