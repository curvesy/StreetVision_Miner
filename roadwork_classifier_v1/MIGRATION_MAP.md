# Migration Map From `roadwork_classifier/` To `roadwork_classifier_v1/`

Purpose: preserve every useful capability from the old package without copying
the old long-file architecture into v1.

Rule: migrate behavior, tests, and invariants. Do not blindly copy giant files.

## Status Legend

- `PORT NOW`: required for the first C-RADIOv4 v1 training path.
- `PORT SOON`: needed after smoke/Stage 1 works.
- `REFERENCE`: keep old code as reference, but do not make it active in v1 yet.
- `DEFER`: do not port until the C-RADIO path is stable.
- `DROP`: do not carry forward unless a future audit revives it.

## Top-Level Old Package

| Old path | v1 destination | Status | Notes |
|---|---|---|---|
| `roadwork_classifier/config/base.py` | `src/roadwork_classifier_v1/config/schema.py` | PORT NOW | Split into Pydantic schemas by domain. Keep defaults only after canonical review. |
| `roadwork_classifier/config/experiments.py` | `conf/experiments/*.yaml` | PORT NOW | Replace giant Python registry with YAML configs. Start with C-RADIO only. |
| `roadwork_classifier/config/backbones.py` | `conf/model/*.yaml` + `models/backbones` | PORT SOON | Keep only C-RADIO active first. DINO/SigLIP reference later. |
| `roadwork_classifier/config/utils.py` | `src/roadwork_classifier_v1/config/load.py` | PORT NOW | Convert to jsonargparse/Pydantic loader. |
| `roadwork_classifier/train/run.py` | `train/stages/*.py` + `cli/main.py` | PORT NOW | Split into smoke, LP, Stage 1, Stage 2, evaluate, export. Do not copy as one file. |
| `roadwork_classifier/train/trainer_factory.py` | `train/trainer_factory.py`, `train/optimizers.py`, `train/schedules.py`, `train/callbacks.py` | PORT NOW | Preserve WSD, PEFT groups, LoRA audit, EMA callback wiring. |
| `roadwork_classifier/train/metrics.py` | `eval/metrics.py` | PORT NOW | Preserve MCC, Natix reward, threshold sweep. |
| `roadwork_classifier/train/evaluator.py` | `eval/evaluator.py` | PORT SOON | Add strict artifact safety. |
| `roadwork_classifier/train/calibration/*` | `train/calibration/*` | PORT SOON | Preserve temperature/domain/enhanced calibrators with ECE fallback gate. |
| `roadwork_classifier/model/cradiov4.py` | `models/cradio/model.py`, `models/cradio/backbone.py`, `models/cradio/features.py` | PORT NOW | Split loader, feature extraction, classifier head, freeze utilities. |
| `roadwork_classifier/model/adapters.py` | `models/peft/targeting.py`, `models/peft/apply.py`, `models/peft/checkpoint.py` | PORT NOW | Preserve exact vision-only target resolution, text exclusion, input-grad hook. |
| `roadwork_classifier/model/losses.py` | `train/losses.py` | PORT NOW | Preserve focal first. ASL/PolyLoss as branches. |
| `roadwork_classifier/model/ema.py` | `train/callbacks/ema.py` | PORT NOW | Preserve EMA but remove torch.compile assumptions from training default. |
| `roadwork_classifier/model/soup.py` | `train/soup/*.py` | PORT SOON | Split PEFT soup, full-model soup, MonoSoup placeholder. |
| `roadwork_classifier/model/registry.py` | `models/registry.py` | PORT SOON | C-RADIO first. DINO/SigLIP deferred. |
| `roadwork_classifier/model/dinov3.py` | `models/archive/dinov3_reference.py` or old package only | DEFER | Do not make active until C-RADIO plateaus. |
| `roadwork_classifier/model/siglip2.py` | `models/archive/siglip2_reference.py` or old package only | DEFER | Standalone SigLIP2 deferred because C-RADIO contains SigLIP2 teacher signal. |
| `roadwork_classifier/data/*` | `data/*` | PORT NOW | Preserve datasets, splits, transforms, metadata, quality checks. |
| `roadwork_classifier/infer/*` | `infer/*` + `export/*` | PORT SOON | Predictor must load export artifact without Trainer. |
| `roadwork_classifier/reports/*` | `analysis/*`, `reports/*` | PORT SOON | Preserve error mining, galleries, export reporting. |
| `roadwork_classifier/tools/prepare_dataset.py` | `cli/prepare.py` or `data/prepare.py` | PORT SOON | Keep manifest/hash/version workflow. |
| `roadwork_classifier/tools/verify_2026_stack.py` | `runtime/verify_stack.py` | PORT NOW | Expand to C-RADIO smoke and PEFT roundtrip. |
| `roadwork_classifier/tools/find_errors.py` | `analysis/hard_mining.py` | PORT SOON | Connect to canonical hard-mining CSV outputs. |

## Old Files Not To Copy Directly

| Old file | Reason |
|---|---|
| `train/run.py` | Too large. Must be split by stage and action. |
| `config/base.py` | Too large. Must become typed schema modules. |
| `config/experiments.py` | Too large. Must become YAML configs plus schema validation. |
| `model/cradiov4.py` | Valuable, but split loader/features/head/freeze utilities. |
| `model/adapters.py` | Valuable, but split targeting/apply/checkpoint/EVA. |
| `train/trainer_factory.py` | Valuable, but split trainer/scheduler/optimizer/callbacks. |

## Required First v1 Path

Implement only this path first:

```text
config load
  -> data load
  -> C-RADIO build
  -> PEFT vision-only adapter
  -> smoke forward/backward
  -> LoRA grad audit
  -> save adapter
  -> reload adapter
```

Only after that passes:

```text
LP
  -> Stage 1 PEFT WSD
  -> EMA
  -> soup
  -> calibration
  -> hard mining
  -> export
```

## Preserve But Defer DINO/SigLIP

DINOv3 and standalone SigLIP2 are not deleted.

They remain:

- in the old `roadwork_classifier/` package
- in old docs and experiment history
- as future v1 optional backbones if C-RADIO plateaus or error mining proves complementarity

They are not active in v1 Phase 1.

