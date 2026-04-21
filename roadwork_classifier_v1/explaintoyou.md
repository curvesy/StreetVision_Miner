# Explain To You

This document is a handoff for another agent or engineer joining the project midstream. It explains:

- what this project is
- how the training pipeline is structured
- what has already been validated
- what was broken and what was fixed
- what the current GPU state is
- what to do next

It is written to reduce repeated confusion about paths, stages, and the difference between smoke, proof, and baseline.

## Project Summary

This repo trains and exports a roadwork classifier built on top of C-RADIOv4-H with PEFT/LoRA.

Primary Python package:

- `src/roadwork_classifier_v1`

Key repo areas:

- `conf/`
- `src/roadwork_classifier_v1/`
- `tests/`
- `docs/`

The project uses:

- C-RADIOv4-H backbone
- PEFT/LoRA adapters on the vision backbone
- staged training:
  - smoke
  - LP
  - stage1
  - optional stage2
  - soup
  - calibration
  - test evaluation
  - export

The main current target experiment is:

- `conf/experiments/a6000_natix_baseline.yaml`

## Core Pipeline

The pipeline order is defined in `src/roadwork_classifier_v1/train/pipeline.py`.

The order is:

1. initialize run
2. load datasets
3. optional smoke stage
4. optional LP stage
5. stage1 training
6. optional stage2 training
7. post-training soup
8. calibration
9. test evaluation
10. export
11. write `pipeline_complete.json`

This means a full `train --config conf/experiments/a6000_natix_baseline.yaml` run is not "just training". It includes post-training ranking, calibration, export, and final completion markers.

## Stage Definitions

### Smoke

Smoke is a quick LoRA sanity-training stage.

It does:

- build model
- apply LoRA
- train briefly
- evaluate on `val_model`
- save a PEFT roundtrip artifact

Purpose:

- confirm model/gpu/dataset/training/eval path works

Smoke is implemented in `run_smoke_stage(...)` in `train/pipeline.py`.

### LP

LP means linear probe.

It is implemented in:

- `src/roadwork_classifier_v1/train/stages/lp.py`

What LP does:

- freeze the backbone
- train only the classifier head
- evaluate the head-only model
- save the trained head state to:
  - `lp/head_state.pt`

Purpose:

- warm up the head before the real PEFT stage

### Stage1

Stage1 is the main LoRA/PEFT training stage.

What it does:

- loads LP head state if available
- applies LoRA to backbone
- trains with EMA
- writes stage1 artifacts
- picks raw vs EMA winner
- promotes `stage1_best`

Stage1 is the first real quality-bearing training stage.

### Stage2

Stage2 is optional and currently disabled in the baseline/proof flow.

It partially unfreezes the backbone and runs a smaller LR phase.

### Soup

Soup is post-training artifact averaging / candidate selection.

It lives in:

- `src/roadwork_classifier_v1/train/stages/soup.py`

It can:

- collect raw / EMA / snapshot candidates
- rank them on `val_model`
- average the best ones
- compare soup artifact against single-best artifact

### Calibration / Test / Export

This part lives in:

- `src/roadwork_classifier_v1/train/stages/evaluate.py`

It does:

- calibration on `val_calib`
- threshold selection
- test evaluation
- export tree writing
- model card writing
- final `pipeline_complete.json`

## Configs That Matter

### Baseline

Main clean reference config:

- `conf/experiments/a6000_natix_baseline.yaml`

Important properties:

- `run.name = a6000_natix_baseline`
- uses cleaned manifest from:
  - `$NATIX_ROOT/manifest.jsonl`
- soup enabled:
  - `method: greedy`
  - `top_k: 8`
- calibration enabled with:
  - `method: enhanced`

Baseline is the first real full clean benchmark run.

### Proof

Diagnostic smaller run:

- `conf/experiments/a6000_natix_proof.yaml`

It was used to verify that the cleaned pipeline trains sanely without paying full baseline cost.

## What Already Happened Before This Handoff

### Old GPU Work

On an older GPU session, the following was already established:

1. cleaned NATIX data path was prepared
2. leakage / duplicate checks were part of the cleaned path
3. smoke worked
4. proof trained successfully enough to prove the cleaned pipeline was real

Important conclusion:

- the project is not at square one
- the cleaned pipeline trains
- earlier extremely high numbers from older runs were likely inflated by leakage / duplicates / easier contamination

### Proof Result Interpretation

The proof run showed the model could train to a credible range on cleaned data.

That was enough to justify moving on to baseline on a fresh GPU instead of repeatedly re-running smoke/proof.

## Important Bugs That Were Found

### 1. Best Epoch Was Not Being Preserved

Original problem:

- trainer evaluated by epoch
- but had no checkpoint saving for training stages
- and no best-model restoration

Effect:

- the model could be good at an earlier epoch
- then drift or degrade later
- pipeline would keep worse late-stage weights

### 2. Soup Comparison JSON Call Was Broken

There was a typo in the post-soup code path:

- `_write_json(...)` was called instead of `write_json(...)`

That would eventually crash if the soup path completed far enough.

### 3. Proof Config Was Too Hot

The proof config used:

- lower gradient accumulation than intended

That increased update frequency and made proof training less stable than necessary.

### 4. Post-Training Evaluation Was Slow And Under-Logged

The real bottleneck was not just training.

It was the post-training path:

- soup ranking many artifacts
- repeated artifact reloads
- repeated TTA work
- almost no progress logs

This made soup and later stages look like hangs even when the process was still doing valid work.

## Fixes Already Applied In The Repo

These fixes are already part of the repo state used in current work.

### Trainer / Stage Policy

File:

- `src/roadwork_classifier_v1/train/trainer_factory.py`

Changes:

- stage-aware checkpointing for `stage1` and `stage2`
- `save_strategy="epoch"` for training stages
- `save_total_limit=2`
- `load_best_model_at_end=True`
- `metric_for_best_model="eval_mcc"`
- `max_grad_norm` wired from config
- step counting uses ceil-like accounting

### Pipeline Typo Fix

File:

- `src/roadwork_classifier_v1/train/pipeline.py`

Change:

- `_write_json(...)` fixed to `write_json(...)`

### Proof Config Stabilization

File:

- `conf/experiments/a6000_natix_proof.yaml`

Change:

- `grad_accum` restored from `4` to `8`

### Runtime Test Expectations Updated

File:

- `tests/test_runtime_stage_helpers.py`

Change:

- tests now expect stage1 checkpointing / best-model recovery behavior

### TTA / Evaluation Slow Path Improvements

Files:

- `src/roadwork_classifier_v1/infer/tta.py`
- `src/roadwork_classifier_v1/eval/evaluator.py`
- `src/roadwork_classifier_v1/train/stages/soup.py`

Changes:

- batched per-sample TTA view inference
- inference mode for TTA
- explicit inference-device placement for artifact evaluation
- TTA progress logs
- soup candidate ranking logs

Intent:

- keep TTA and soup
- reduce waste
- increase visibility into where time is being spent

## Tests That Passed After Fixes

Focused tests passed after the above fixes:

- `tests/test_runtime_stage_helpers.py`
- `tests/test_data_pipeline_2026.py`

## Repo / Path Reality On The New GPU

There was repeated path confusion during setup. The correct GPU-side paths are:

Repo root:

- `/home/ubuntu/Drive_new/roadwork_classifier_v1`

Storage root:

- `/home/ubuntu/roadwork_storage`

Environment:

- `ROADWORK_BASE=/home/ubuntu/roadwork_storage`
- `HF_HOME=$ROADWORK_BASE/cache/hf`
- `HF_DATASETS_CACHE=$HF_HOME/datasets`
- `TRANSFORMERS_CACHE=$HF_HOME/transformers`
- `TORCH_HOME=$ROADWORK_BASE/cache/torch`
- `NATIX_ROOT=$ROADWORK_BASE/data/natix`
- `ROADWORK_RUNS=$ROADWORK_BASE/runs/roadwork_v1`
- `ROADWORK_REPO=/home/ubuntu/Drive_new/roadwork_classifier_v1`

Important:

- the git repo is nested under `Drive_new/roadwork_classifier_v1`
- do not assume repo root is `/home/ubuntu/Drive_new`
- do not append another extra `roadwork_classifier_v1`

## GitHub Repo

Remote repo URL:

- `https://github.com/Si-36/Drive_new.git`

## New GPU Setup Status

On the new GPU, the following has already happened:

1. machine bootstrapped
2. `uv` installed
3. repo cloned from GitHub
4. correct nested repo root eventually identified
5. env vars defined
6. project install via `uv sync` succeeded after repo-root correction
7. baseline command was started from inside the correct repo root

## Hugging Face / Model Download Reality

On a fresh machine, the first C-RADIO/RADIO load can trigger:

- torch hub trust prompt for `NVlabs/RADIO`
- GitHub zip download into torch cache
- Hugging Face model weight download
- first-time weight loading

This is expected behavior on a fresh cache and is not evidence of malicious project code.

If `huggingface-cli` is deprecated or unavailable globally, use the venv binary:

- `.venv/bin/hf auth login`

## Current Objective

The current goal is:

- complete `a6000_natix_baseline.yaml` end-to-end on the new GPU

This means reaching:

- `pipeline_complete.json`
- `test_metrics.json`
- validated export
- at least one prediction sanity check from the export

## What Baseline Produces

A successful baseline run should leave:

- `smoke_complete.json`
- `lp_complete.json`
- `stage1_complete.json`
- `stage1_best/...`
- soup outputs
- `calibration/...`
- `test_metrics.json`
- `export/...`
- `pipeline_complete.json`

## How To Inspect Current Run State

Useful commands on the GPU:

Check the log:

```bash
tail -n 120 /home/ubuntu/roadwork_storage/runs/roadwork_v1/baseline.log
```

Check emitted files:

```bash
find /home/ubuntu/roadwork_storage/runs/roadwork_v1/a6000_natix_baseline -maxdepth 2 -type f | sort
```

Check completion:

```bash
ls -lah /home/ubuntu/roadwork_storage/runs/roadwork_v1/a6000_natix_baseline/pipeline_complete.json
```

Check metrics:

```bash
cat /home/ubuntu/roadwork_storage/runs/roadwork_v1/a6000_natix_baseline/test_metrics.json
```

## Baseline Runbook

From the correct repo root:

```bash
cd /home/ubuntu/Drive_new/roadwork_classifier_v1
source "$HOME/.local/bin/env"
```

Verify torch:

```bash
PYTHONPATH=src .venv/bin/python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

If CUDA wheels are wrong:

```bash
uv pip install --reinstall --no-deps --index-url https://download.pytorch.org/whl/cu126 torch==2.11.0 torchvision==0.26.0
```

HF auth:

```bash
.venv/bin/hf auth login
.venv/bin/hf auth whoami
```

Repo checks:

```bash
PYTHONPATH=src .venv/bin/pytest tests/test_data_pipeline_2026.py -q
PYTHONPATH=src .venv/bin/pytest tests/test_runtime_stage_helpers.py -q
PYTHONPATH=src .venv/bin/roadwork-v1 config-check --config conf/experiments/a6000_natix_baseline.yaml
```

Prepare data:

```bash
rm -rf "$NATIX_ROOT"
mkdir -p "$NATIX_ROOT"
PYTHONPATH=src .venv/bin/roadwork-v1 prepare-data --source natix --output "$NATIX_ROOT" --threads 16 2>&1 | tee "$ROADWORK_RUNS/prepare_full.log"
```

Validate data:

```bash
PYTHONPATH=src .venv/bin/roadwork-v1 validate-data --config conf/experiments/a6000_natix_baseline.yaml 2>&1 | tee "$ROADWORK_RUNS/validate_baseline.log"
```

Run baseline inside tmux:

```bash
tmux new -s baseline
cd "$ROADWORK_REPO"
rm -rf "$ROADWORK_RUNS/a6000_natix_baseline"
PYTHONPATH=src .venv/bin/roadwork-v1 train --config conf/experiments/a6000_natix_baseline.yaml 2>&1 | tee "$ROADWORK_RUNS/baseline.log"
```

## Monitoring Baseline

Outside tmux:

```bash
tail -f "$ROADWORK_RUNS/baseline.log"
```

```bash
find "$ROADWORK_RUNS/a6000_natix_baseline" -maxdepth 2 -type f | sort | tail -n 50
```

```bash
nvidia-smi
```

## After Baseline Completes

Inspect metrics:

```bash
cat "$ROADWORK_RUNS/a6000_natix_baseline/test_metrics.json"
```

Validate export:

```bash
PYTHONPATH=src .venv/bin/roadwork-v1 validate-export --export-dir "$ROADWORK_RUNS/a6000_natix_baseline/export"
```

Prediction sanity check:

```bash
FIRST_IMG=$(find "$NATIX_ROOT/images" -type f | head -1)
PYTHONPATH=src .venv/bin/roadwork-v1 predict-export --export-dir "$ROADWORK_RUNS/a6000_natix_baseline/export" --image "$FIRST_IMG"
```

Archive the run if needed:

```bash
tar -czf "$HOME/a6000_natix_baseline_$(date +%Y%m%d_%H%M%S).tar.gz" -C "$ROADWORK_RUNS" a6000_natix_baseline baseline.log
```

## What Comes After Baseline

Once baseline completes and export validates, baseline becomes the clean reference run.

The next phase is controlled tuning against baseline.

Recommended order:

1. learning-rate sweep
2. DoRA comparison
3. rank ablation
4. only later consider stage2 or broader architecture changes

Do not change many dimensions at once.

## Important Conclusions For Another Agent

1. The project is already past initial bring-up.
2. Old smoke and proof work already established that cleaned training is real.
3. The current target is baseline completion, not re-proving the whole stack from scratch.
4. The repo already contains fixes for:
   - best-checkpoint preservation
   - soup JSON typo
   - proof stabilization
   - TTA / soup visibility and some efficiency problems
5. The correct GPU-side repo root is:
   - `/home/ubuntu/Drive_new/roadwork_classifier_v1`
6. The immediate success condition is:
   - complete baseline
   - validate export
   - run one prediction sanity check

