# What To Inspire From Roadwork Classifier V1 For BitMind SN34

This document is a self-contained handoff for another agent working on a BitMind SN34 discriminator project. It explains what engineering patterns are worth copying from the `roadwork_classifier_v1` project and how to adapt them to a DINOv3-based SN34 miner.

Do not copy the roadwork model code directly. Roadwork is for StreetVision SN72 roadwork detection. BitMind SN34 is a different problem: AI-generated media discrimination, GASBench packaging, calibration, benchmark score, and miner deployment. The useful part is the production ML system design.

The target style is a 2026 production ML project:

- Every run is config-driven.
- Every dataset has a manifest and hash.
- Every model artifact can be traced back to the exact config, data manifest, code version, and metrics.
- Every expensive GPU run has preflight checks.
- Every export is validated before push.
- Benchmark score, calibration, latency, and package constraints matter as much as training accuracy.

## Core Lesson

The roadwork project is useful because it is not only "train a model." It is an end-to-end training and deployment pipeline:

```text
config-check
data prepare
data validation
runtime preflight
gpu smoke
linear probe
PEFT stage
optional stage2
model soup
calibration
final test
export
export validation
registry update
hard-negative analysis
```

For BitMind SN34, the equivalent should be:

```text
config-check
package smoke
data manifest build
dedup / leakage validation
gasbench debug
frozen DINOv3 probe
DINOv3 LoRA
calibration
package export
gasbench full benchmark
push/no-push decision
miner perf monitoring
weekly hard-negative refresh
```

The big idea: do not start with the most complex model. Start with a working package, then a frozen DINOv3 baseline, then LoRA, then ensemble.

## 1. Typed Config Schemas, Not Loose YAML

Roadwork uses YAML configs, but they are loaded into typed Pydantic schemas. This is important because a loose YAML file can silently contain invalid fields, typos, old names, or dead flags.

For SN34, create typed config schemas for:

- data source config
- model config
- training config
- calibration config
- benchmark config
- package/export config
- runtime/safety config

Example structure:

```text
configs/
  data/
    image_tier0_gasstation.yaml
    image_tier1_core.yaml
    image_tier2_broad.yaml
  model/
    dinov3_large_448.yaml
    dinov3_large_lora.yaml
    dinov3_two_expert.yaml
  train/
    image_v1_frozen_probe.yaml
    image_v2_dinov3_lora.yaml
    image_v3_rslora_alpha8.yaml
  benchmark/
    gasbench_debug.yaml
    gasbench_full.yaml
  package/
    image_package_448.yaml
```

Typed schemas should reject invalid choices early. For example:

- `scheduler` must be one of `cosine`, `wsd`, `linear`.
- `model_family` must be one of `dinov3`, `clip`, `metaclip`, `ensemble`.
- `media_type` must be one of `image`, `video`, `audio`.
- `peft.method` must be one of `none`, `lora`, `rslora`, `dora`.
- `split` must be one of `train`, `val`, `test`, `calibration`.

Why this matters:

- It catches bad configs before GPU rental.
- It makes experiments reproducible.
- It prevents dead config flags.
- It lets another agent understand the system from schemas alone.

Roadwork mistake to avoid:

- A config flag existed for `torch_compile`, but the trainer hardcoded it off. The lesson is: every config option must be tested and wired into code.

## 2. `config-check` Before GPU Training

Roadwork has a `config-check` CLI command that loads the full experiment config and prints key resolved settings. BitMind should have the same.

For SN34, `config-check` should validate:

- all referenced presets exist
- all inherited configs resolve
- DINOv3 model name is valid
- input resolution is allowed by package/runtime budget
- PEFT target modules are non-empty
- LoRA rank/alpha scaling is sane
- calibration split exists
- GASBench config exists
- package output path is valid
- benchmark objective is explicit

Example command:

```bash
sn34disc config-check --config configs/train/image_v2_dinov3_lora.yaml
```

Example output:

```text
[config-check] OK
[config-check] model.family=dinov3, backbone=dinov3-large, resolution=448
[config-check] peft.method=lora, r=64, alpha=64, scale=1.0
[config-check] train.scheduler=cosine, epochs=8, batch_size=32
[config-check] data.manifest=/data/sn34/manifests/image_tier1.parquet
[config-check] calibration.method=temperature, metric=brier/ece
[config-check] package.max_size_mb=...
```

Add warnings for risky settings:

- `rsLoRA` with `r=64, alpha=64` means scale is `8.0`, probably too hot.
- `epochs > 20` for small PEFT image datasets should warn.
- `full_finetune=true` should warn unless explicitly approved.
- `tta.enabled=true` should warn if package latency budget is strict.

## 3. GPU Smoke Before Serious Runs

Roadwork has a `gpu-smoke` flow: build model, load weights, run a tiny training pass, validate PEFT application, and make sure checkpoints/export paths work.

For SN34, this is essential because DINOv3 weights can be large, package dependencies can fail, and GASBench constraints can surprise you.

SN34 `gpu-smoke` should do:

- load DINOv3 backbone
- build classifier head
- apply LoRA if configured
- confirm non-zero trainable params
- confirm PEFT target modules are vision modules only
- run 8 to 64 samples through training
- run 8 to 64 samples through validation
- save a tiny checkpoint
- reload the checkpoint
- export a tiny package
- run package inference on one sample

Example command:

```bash
sn34disc gpu-smoke --config configs/train/image_v2_dinov3_lora.yaml --max-samples 64
```

Smoke pass criteria:

- no OOM
- no missing imports
- model outputs `[B, 2]` logits
- loss is finite
- gradient norm is finite
- checkpoint reload works
- package load works

Do this before any 6-hour or 12-hour GPU run.

## 4. Sentinels For Every Stage

Roadwork writes sentinel files such as:

- `smoke_complete.json`
- `lp_complete.json`
- `stage1_complete.json`
- `pipeline_complete.json`

This is a strong pattern. SN34 should use it.

Sentinels are small JSON files that say a stage finished successfully and record the essential result. They let the pipeline resume and let humans inspect progress without digging through logs.

Recommended SN34 sentinel files:

```text
run_dir/
  config.resolved.json
  stack_report.json
  versions.json
  data_validation.json
  package_smoke_complete.json
  frozen_probe_complete.json
  lora_stage_complete.json
  calibration_complete.json
  package_export_complete.json
  gasbench_debug_complete.json
  gasbench_full_complete.json
  push_decision.json
  pipeline_complete.json
```

Each sentinel should include:

- stage name
- status
- timestamp
- config path/hash
- data manifest path/hash
- metrics
- artifact path
- benchmark path if applicable
- failure reason if failed

Example:

```json
{
  "stage": "lora_stage",
  "status": "complete",
  "artifact": "artifacts/checkpoints/image_v2_lora/best",
  "metrics": {
    "val_brier": 0.082,
    "val_ece": 0.031,
    "val_auroc": 0.981,
    "val_accuracy": 0.934
  },
  "manifest_sha256": "...",
  "config_sha256": "..."
}
```

Why sentinels matter:

- restart after crash
- know what stage is hanging
- avoid rerunning completed work
- make run directories self-explaining

## 5. Run Registry And Artifact Registry

Roadwork writes a registry CSV at the end of runs. SN34 should do this more aggressively.

Create:

```text
artifacts/registry/runs.csv
artifacts/registry/models.csv
artifacts/registry/benchmarks.csv
artifacts/registry/packages.csv
```

`runs.csv` should include:

- run id
- run name
- config path
- config hash
- git commit
- manifest path
- manifest hash
- model family
- backbone
- PEFT method
- resolution
- train start/end time
- status
- best validation metric
- final calibration metric

`models.csv` should include:

- model id
- run id
- checkpoint path
- checkpoint hash
- backbone
- trainable params
- package path
- package hash
- calibration path
- threshold/temperature

`benchmarks.csv` should include:

- benchmark id
- run id
- model package
- gasbench config
- gasbench score
- per-slice scores
- latency
- memory
- package size
- timestamp

Why this matters:

- You can compare experiments without reading logs.
- You can know which model package was pushed.
- You can roll back to a prior known-good package.
- You can prove which data created which model.

## 6. Exact Manifest Hash In Every Export

Roadwork records manifest metadata and hashes. SN34 must do the same.

Every exported SN34 package should contain an export manifest like:

```json
{
  "model_id": "image_v2_dinov3_lora_20260426_001",
  "run_name": "image_v2_dinov3_lora",
  "git_commit": "...",
  "config_sha256": "...",
  "data_manifest_path": "/data/sn34/manifests/image_tier1.parquet",
  "data_manifest_sha256": "...",
  "backbone": "dinov3-large",
  "input_resolution": 448,
  "peft_method": "lora",
  "peft_r": 64,
  "peft_alpha": 64,
  "calibration_method": "temperature",
  "metrics": {
    "gasbench_score": 0.0,
    "brier": 0.0,
    "ece": 0.0,
    "auroc": 0.0
  },
  "package_format": "bitmind_sn34_image_package"
}
```

This should be inside:

```text
packages/image_detector_v2/export_manifest.json
```

Do not export a model without this.

Why this matters:

- If a model performs well, you know exactly how it was made.
- If a model fails after push, you can reproduce and debug it.
- If data changes, you can tell which packages are stale.

## 7. Calibration And Final Test As Separate Stages

Roadwork separates training from calibration and final test. SN34 should absolutely do this because calibration is central for discriminator scoring.

Do not tune thresholds on test.

Recommended split use:

- `train`: train model
- `val_model`: choose checkpoints / early stopping
- `calibration`: fit temperature, Platt, isotonic, or threshold
- `test`: final internal holdout
- `gasbench`: external benchmark

SN34 metrics should include:

- accuracy
- balanced accuracy
- AUROC
- AUPRC
- F1
- Brier score
- ECE
- NLL
- benchmark score
- latency

Calibration methods to implement:

- temperature scaling
- Platt scaling
- isotonic regression if enough calibration samples exist
- per-domain calibration if domain labels exist

Domain-aware calibration can be useful for SN34 because fake images from one generator may have different confidence behavior than fake images from another generator.

Possible calibration domains:

- dataset source
- generator model
- resolution bucket
- compression bucket
- image vs video frame
- gasstation week

Export should store the calibration state:

```text
package/
  model.py
  model.safetensors
  model_config.yaml
  calibration.json
  export_manifest.json
```

## 8. TTA And Ensembles

TTA means test-time augmentation. It runs several transformed versions of the same input and averages logits or probabilities.

For SN34, TTA can improve robustness but can also hurt runtime. Treat it as an optional benchmark-time tool, not a default miner setting unless latency allows.

Useful TTA views for image forensics:

- identity
- center crop
- mild resize
- horizontal flip only if label-invariant for the task
- JPEG recompression simulation
- slight blur/noise only if benchmark distortions include it

Avoid heavy TTA first. Heavy TTA can make packages too slow.

Better approach:

- implement selective TTA
- run TTA only when model confidence is near decision boundary
- skip TTA for high-confidence samples

Example policy:

```text
if max_probability >= 0.97:
    use single forward
else:
    use 4-view TTA
```

Ensembles:

- multi-seed ensemble: same model/config, different seeds
- architecture ensemble: DINOv3 + CLIP/MetaCLIP route
- resolution ensemble: 288 fast route + 448/518 forensic route
- distortion expert: model trained harder on JPEG/resize/crop

Recommended SN34 progression:

1. Single DINOv3 frozen probe.
2. Single DINOv3 LoRA.
3. Multi-seed DINOv3 LoRA logit average.
4. Two-expert DINOv3: normal expert + distortion/high-res expert.
5. HEDGE-style route: DINOv3 + CLIP/MetaCLIP if package budget allows.

Every ensemble must report:

- score gain
- latency cost
- memory cost
- package size cost

Do not add an ensemble if it improves validation but fails GASBench runtime or package constraints.

## 9. Hard-Negative Mining After First Benchmark

Roadwork has hard-mining analysis. SN34 needs this immediately after the first real GASBench run.

Hard negatives are real images that the model thinks are fake.
Hard positives are fake images that the model thinks are real.

For SN34, write:

```bash
sn34disc hard-mine --predictions artifacts/benchmarks/gasbench_full/predictions.parquet --out artifacts/reports/hard_cases/
```

Output files:

```text
hard_false_positives.csv
hard_false_negatives.csv
by_generator_model.csv
by_dataset_source.csv
by_resolution_bucket.csv
by_compression_bucket.csv
by_confidence_bucket.csv
image_contact_sheet.html
```

Each hard-case row should include:

- sample id
- image path or reference
- true label
- predicted label
- probability
- confidence
- dataset source
- generator model if known
- resolution
- compression metadata if known
- benchmark slice

Use hard mining to decide the next data pull:

- If false positives are mostly compressed real web images, add more real compressed images.
- If false negatives are mostly one generator, add more from that generator.
- If screenshots fail, add screenshot distortions.
- If low-resolution crops fail, add a low-res curriculum.

Do not blindly add random data. Add data that fixes measured failure buckets.

## 10. Export Validation Before Any Push

Roadwork has export validation. SN34 needs stricter export validation because miner packages can fail from small packaging mistakes.

Before push, validate:

- package directory exists
- `model.py` exists
- `model_config.yaml` exists
- weights exist
- `load_model(...)` works
- output shape is `[B, 2]`
- output dtype is float
- no forbidden imports
- no missing calibration file
- package hash is written
- export manifest exists
- gasbench debug passes
- gasbench full or small passes

Example command:

```bash
sn34disc validate-package --package packages/image_detector_v2
gasbench run --image-model packages/image_detector_v2 --debug
```

Push/no-push rule:

```text
Push only if:
- package validation passes
- gasbench debug passes
- gasbench small/full score beats current production
- latency is acceptable
- package size is acceptable
- calibration is not worse than current production
- run registry and export manifest are written
```

## 11. Model Training Ladder For DINOv3

Use this order. Do not skip to a giant model first.

### V0: Package Smoke

Goal:

- prove BitMind package mechanics
- prove GASBench runs
- no serious model quality expected

Model:

- tiny CNN
- safetensors
- simple `model.py`

### V1: Frozen DINOv3 Probe

Goal:

- test representation quality
- create a strong cheap baseline
- avoid overfitting the backbone

Model:

- DINOv3-Large frozen
- linear or small MLP head
- train only head

Metrics:

- Brier
- ECE
- AUROC
- GASBench debug/small

### V2: DINOv3 LoRA

Goal:

- adapt DINOv3 to SN34 artifacts
- keep trainable params small
- preserve generalization

Start conservative:

- short epochs
- cosine schedule
- moderate LR
- LoRA on attention/MLP linear layers
- no full fine-tune
- save best checkpoint by calibration-aware metric

### V2.1: Correct rsLoRA

Only after V2 is stable.

Important:

- normal LoRA scale is `alpha / r`
- rsLoRA scale is `alpha / sqrt(r)`
- if `r=64`, `alpha=64`, rsLoRA scale is `8.0`
- use `alpha=8` or `16` for fair comparison

### V3: Multi-Seed Ensemble

Train same V2 recipe with 3 seeds:

- seed 7
- seed 13
- seed 42

Average logits or package an ensemble if runtime allows.

### V4: Two-Expert Model

Use:

- normal DINOv3 expert
- distortion/high-resolution DINOv3 expert

Fuse logits with calibrated weights.

### V5: Heterogeneous Route

Only if runtime allows:

- DINOv3 route
- CLIP/MetaCLIP route
- optional high-res route

This is the later stage, not Day 1.

## 12. Scheduler And Overfitting Lessons

Roadwork showed an important failure mode: a frozen probe can beat LoRA if LoRA training is too aggressive.

For SN34:

- keep PEFT runs short
- prefer cosine as the default stage1 scheduler
- use WSD only if the stable plateau is justified
- avoid long high-LR plateaus on small datasets
- monitor validation loss, Brier, and ECE, not only accuracy

Good first LoRA scheduler:

```text
epochs: 6-10
scheduler: cosine
warmup_ratio: 0.03-0.05
lr: conservative
weight_decay: moderate
save_strategy: epoch
load_best_model_at_end: true
metric_for_best_model: validation benchmark-aligned metric
```

If using WSD:

```text
warmup_ratio: 0.05
stable_ratio: 0.25
cooldown_ratio: 0.70
```

Avoid:

```text
warmup_ratio: 0.05
stable_ratio: 0.80
cooldown_ratio: 0.15
```

That shape keeps pushing too long for small PEFT finetunes.

## 13. Data Manifest And Dedup

SN34 needs a strong manifest. Use Parquet as primary, CSV for inspection, JSONL for logs.

Manifest columns:

```text
sample_id
local_path
dataset_name
dataset_repo
hf_revision
source_format
media_type_original
label_binary
split
sha256
phash
width
height
file_size_bytes
generator_model
generator_hotkey
prompt_hash
created_at
gasstation_iso_week
license_note
```

Dedup layers:

- exact `sha256`
- perceptual `phash`
- source dataset duplicate id
- generator/prompt duplicate if available
- video frame sequence id if frames are extracted
- temporal/week bucket if GASBench-like data is time-dependent

Split leakage checks:

- no exact duplicate across train/val/test/calibration
- no same video sequence across splits
- no same generator prompt cluster across train/test if prompt is known
- no same benchmark week across train/test if week matters

This is how to avoid fake 99% numbers from contaminated splits.

## 14. Runtime And Stack Preflight

Roadwork writes:

- stack report
- versions file
- runtime preflight
- CUDA snapshot
- disk check
- VRAM check

SN34 should do the same.

Before training:

- check CUDA available
- check GPU name
- check VRAM
- check PyTorch version
- check transformers version
- check PEFT version
- check safetensors version
- check DINOv3 weight availability
- check free disk
- check output directory writable

Write:

```text
run_dir/stack_report.json
run_dir/versions.json
run_dir/runtime_preflight.json
```

This saves time when a rental GPU has wrong CUDA wheels or missing packages.

## 15. Monitoring After Push

BitMind miner work does not end after model export.

After push, monitor:

- `gascli d perf`
- on-chain score
- hotkey performance
- benchmark drift
- package load failures
- latency warnings
- weekly score trend

Create:

```text
src/sn34disc/monitoring/
  gascli_perf.py
  metagraph_snapshot.py
  weekly_report.py
```

Weekly report should include:

- current package id/hash
- current on-chain score
- GASBench score
- score delta from last week
- data changes
- recommended next experiment

## 16. Practical Day 1 To Day 7 Plan

### Day 1

- make project tree
- create typed config schemas
- create `config-check`
- create V0 tiny package
- pass `gasbench --debug`
- write first registry files

### Day 2

- build image manifest
- compute sha256 and phash
- create train/val/calibration/test split
- run leakage validation
- write data card

### Day 3

- implement DINOv3 frozen probe
- run GPU smoke
- train first frozen probe
- calibrate
- package
- run GASBench small

### Day 4

- implement DINOv3 LoRA
- run GPU smoke
- train short cosine LoRA
- compare to frozen probe
- calibrate and package

### Day 5

- run hard-negative mining
- inspect failure buckets
- add targeted data or distortions
- rerun LoRA if justified

### Day 6

- run multi-seed if single model is stable
- benchmark ensemble if package budget allows
- record latency and package size

### Day 7

- push only if package beats current production
- monitor perf
- write weekly report

## 17. What To Tell The Other Agent

Use this exact instruction:

```text
Build the BitMind SN34 discriminator like a production ML system, inspired by roadwork_classifier_v1. Do not start with random training scripts. First create typed configs, config-check, package smoke, manifest/dedup/leakage validation, runtime preflight, sentinels, registries, calibration, export validation, and GASBench gates. Then train frozen DINOv3 probe, then short/cool DINOv3 LoRA, then calibrated package, then hard-negative mining, then multi-seed or two-expert ensemble. Track manifest hash and config hash in every export. Never push a package unless validation, gasbench, calibration, latency, and registry checks pass.
```

## 18. Final Priority List

Highest priority:

- package smoke
- config-check
- manifest and dedup
- frozen DINOv3 probe
- calibration metrics
- GASBench benchmark registry
- export validation

Second priority:

- DINOv3 LoRA
- hard-negative mining
- multi-seed ensemble
- distortion curriculum

Later:

- rsLoRA
- DoRA
- two-expert model
- HEDGE-style heterogeneous route
- weekly auto-refresh

Do not optimize for impressive training logs. Optimize for reproducible benchmark wins, calibrated outputs, valid packages, and stable miner performance.
