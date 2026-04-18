# A6000 Runbook For `roadwork_classifier_v1`

Date: 2026-04-17

Purpose: this is the exact runbook for using a rented Linux GPU box, preferably
an RTX A6000 48 GB, to validate and train `roadwork_classifier_v1`.

This document is the operational bridge between:

- the old `roadwork_classifier/` workflow
- the v1 pipeline and lockfile
- the current remaining proof gaps in [`remaining-1.md`](./remaining-1.md)

This runbook is intentionally strict. The goal is to catch failures early and
avoid wasting rented GPU time.

## 0. Important Difference From The Old Project

The old project had an explicit data-prep CLI:

```bash
python -m roadwork_classifier.tools.prepare_dataset natix
```

That script did three concrete things:

1. downloaded NATIX from Hugging Face
2. wrote files into a visible local directory like `clean_dataset/`
3. reorganized them into an `imagefolder` layout such as:

```text
clean_dataset/
  train/
    positive_cases/
    negative_cases/
  test/
    positive_cases/
    negative_cases/
```

That is why the old workflow felt simple:

- login
- download
- train

The filesystem layout itself carried most of the dataset contract.

`roadwork_classifier_v1` is stricter:

- dataset location is explicit
- manifest path is explicit
- column names are explicit
- split policy is explicit
- validation happens before training

That is a better long-term design, and v1 now has its own explicit
`prepare-data` command.

### Practical conclusion

For the rental run, there are two valid paths:

1. use the new v1-native NATIX prep flow
2. reuse the old proven NATIX download/prep flow if you already trust it

The runbook below prefers path 1.

## 1. Scope

This runbook covers:

- machine bootstrap
- locked environment install
- Hugging Face auth
- dataset placement
- config preparation
- structural validation
- GPU smoke
- short proof run
- first 8 experiment sequence
- final finetune path
- hard stop conditions

This runbook does not assume WSL as the primary runtime. Use the rented Linux
machine as the real training environment.

## 2. Current Truth

As of this runbook:

- `roadwork_classifier_v1` has `uv.lock`
- the locked env has already been validated locally through `config-check` and
  `preflight`
- the architecture is good enough for a real GPU campaign
- the remaining major gap is runtime proof on real GPU and real NATIX data

That means the next task is not more architecture churn. It is execution.

## 3. What Must Be Proven On The Rented Box

The rented A6000 box must prove three things:

1. GPU smoke works
- C-RADIO downloads and loads
- one real forward/backward works
- LoRA parameters receive gradients
- PEFT save/load roundtrip works

2. Short proof pipeline works
- LP runs
- Stage 1 runs
- EMA updates
- artifacts and sentinels are written
- export validates
- export-side predictor works

3. Recipe search works
- LR, rank, and feature-mode ablations can run cleanly
- the pipeline can produce a real finetune candidate

Do not skip these gates.

## 4. Assumptions

This runbook assumes:

- you are renting an Ubuntu machine
- NVIDIA driver is already working
- the box has enough free disk, ideally 300 GB+
- you have Hugging Face access/token if required for model or dataset access
- you already know the old NATIX download route and can reuse it if needed

Important: v1 now ships a NATIX data-prep command. Use that first unless you
already have a validated prepared dataset you want to reuse.

## 5. Machine Checklist

Run these first before cloning or installing anything:

```bash
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uname -a
python3 --version
git --version
df -h
```

Expected:

- GPU shows as `RTX A6000`
- VRAM is roughly `48 GB`
- driver is healthy
- enough free disk remains after base image startup

If `nvidia-smi` fails, stop immediately and fix the machine first.

## 6. Minimal System Packages

Install the basic tools if they are missing:

```bash
sudo apt update
sudo apt install -y git curl unzip tmux htop jq build-essential
```

Install `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.zshrc
uv --version
```

## 7. Session Discipline

Use `tmux` before long work:

```bash
tmux new -s roadwork
```

Recommended:

- one pane for commands
- one pane for `watch -n 2 nvidia-smi`
- optional third pane for `htop`

Do not rely on a single SSH session with no multiplexer.

## 8. Repo Checkout

Clone the repo:

```bash
cd ~
git clone <YOUR_REPO_URL> driver
cd ~/driver/roadwork_classifier_v1
```

If the repo is already on the machine, update it first using your normal git
flow.

Sanity check:

```bash
ls
find conf -maxdepth 2 -type f | sort
```

Expected key files:

- `pyproject.toml`
- `uv.lock`
- `src/`
- `conf/`

## 9. Locked Environment Install

Use the lockfile. Do not improvise with ad hoc `pip install` for the project
environment.

```bash
cd ~/driver/roadwork_classifier_v1
UV_CACHE_DIR=.uv-cache uv sync --frozen --group dev
```

That should create `.venv`.

Check the env:

```bash
.venv/bin/python --version
.venv/bin/python -c "import torch; print(torch.__version__)"
.venv/bin/python -c "import torchvision, transformers, peft; print(torchvision.__version__, transformers.__version__, peft.__version__)"
```

If the machine does not already have a compatible Python, install one with uv
first. The project requires Python 3.12 or newer, and 3.12 is the safest
target for rental Ubuntu images:

```bash
uv python install 3.12
UV_CACHE_DIR=.uv-cache uv sync --python 3.12 --frozen --group dev
```

If the lock sync fails, fix that first. Do not continue to model work on a
half-installed environment.

## 10. Hugging Face Auth

If model or dataset access requires Hugging Face auth, log in now.

Interactive:

```bash
hf auth login
```

Or with a token already available:

```bash
export HF_TOKEN=YOUR_TOKEN
```

Verify auth:

```bash
.venv/bin/python -c "from huggingface_hub import whoami; print(whoami())"
```

If auth is missing and the model repo is gated or rate-limited, smoke will fail
later for avoidable reasons.

## 11. Cache And Output Directories

Keep caches and run outputs explicit.

```bash
mkdir -p ~/cache/hf
mkdir -p ~/runs/roadwork_v1
mkdir -p ~/data

export HF_HOME=~/cache/hf
export HUGGINGFACE_HUB_CACHE=~/cache/hf/hub
export TRANSFORMERS_CACHE=~/cache/hf/transformers
export HF_XET_HIGH_PERFORMANCE=1
```

Recommended shell variables for the session:

```bash
export ROADWORK_REPO=~/driver/roadwork_classifier_v1
export ROADWORK_RUNS=~/runs/roadwork_v1
export NATIX_ROOT=~/data/natix
```

## 12. NATIX Data Strategy

There are two safe options.

### Option A: Use the new v1-native prep flow

Run:

```bash
cd "$ROADWORK_REPO"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main prepare-data \
  --source natix \
  --output "$NATIX_ROOT"
```

Optional dry run on a small slice:

```bash
cd "$ROADWORK_REPO"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main prepare-data \
  --source natix \
  --output "$NATIX_ROOT" \
  --max-samples 100
```

This writes:

- `images/`
- `manifest.jsonl`
- `dataset_info.json`

This is the preferred path now.

After it completes, verify the landing zone:

```bash
du -sh "$NATIX_ROOT"
find "$NATIX_ROOT/images" -type f | wc -l
head -n 3 "$NATIX_ROOT/manifest.jsonl"
cat "$NATIX_ROOT/dataset_info.json"
```

### Option B: Reuse the old proven download flow

If the old project or your older scripts already know how to download NATIX
correctly, use them again. This is preferred if that route is already known to
work.

The important part is not which script downloads the data. The important part
is that v1 receives:

- a valid manifest
- correct image paths
- correct labels
- optional metadata like `source` and `sequence_id`

What the old prep script actually did:

- downloaded dataset rows from `natix-network-org/roadwork`
- extracted each image
- saved one JPEG plus one JSON sidecar per sample
- separated positives and negatives
- split them into train/test imagefolder directories

That old layout was valid because old training could read local imagefolder
datasets directly.

v1 is different:

- it wants a manifest-driven contract for the main run path
- it uses validation on top of that contract

So if you reuse the old downloader, you still need one of these:

1. a manifest that points into the prepared dataset
2. a conversion step from old `clean_dataset/` layout into a v1 manifest

If you do not have that yet, this is a real pre-rental task, not a doc detail.

### Option C: Copy already prepared NATIX data onto the box

If you already have a validated manifest and image directory, transfer them and
skip re-downloading.

Recommended target layout:

```text
~/data/natix/
  manifest.jsonl
  images/
```

Expected manifest fields for v1:

- `image_path`
- `label`

Strongly preferred:

- `sample_id`
- `source`
- `sequence_id`
- `timestamp`

The current data preset is [`natix_default.yaml`](../roadwork_classifier_v1/conf/data/natix_default.yaml).
It expects:

- `image_column: image_path`
- `label_column: label`
- `source_column: source`
- `sequence_column: sequence_id`

### What “organized explicitly” should mean in v1

The clean target is:

```text
~/data/natix/
  manifest.jsonl
  images/
  split_manifest.json
  dataset_info.json
```

Meaning:

- `images/` contains the actual image files
- `manifest.jsonl` lists every sample and its label/metadata
- `split_manifest.json` records the split result used for a run
- `dataset_info.json` records dataset hash/version/source info

That is the v1 equivalent of old `clean_dataset/`, but clearer and more stable.

## 13. Verify The Data Landing Zone

After download or copy, inspect the data:

```bash
du -sh "$NATIX_ROOT"
find "$NATIX_ROOT" -type f | wc -l
head -n 3 "$NATIX_ROOT/manifest.jsonl"
```

Check quickly:

- image paths in the manifest point to real files
- labels are present
- metadata fields exist if you intend to use sequence-aware splitting

Do not start training with a guessed manifest contract.

## 14. Use The Committed A6000 Experiment Configs

You do not need to copy YAML by hand on rental day anymore.

These two committed experiment files are now the intended starting point:

- [`a6000_natix_baseline.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_natix_baseline.yaml)
- [`a6000_natix_proof.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_natix_proof.yaml)

They already encode the machine-oriented defaults:

- `run.output_root: $HOME/runs/roadwork_v1`
- `data.manifest_path: $HOME/data/natix/manifest.jsonl`
- `run.name: a6000_natix_baseline` or `a6000_natix_proof`

The loader expands `$HOME`, so these paths work directly on the rented Linux
box without hardcoding `/home/ubuntu` into the repo.

### What the baseline config is for

[`a6000_natix_baseline.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_natix_baseline.yaml)
is the serious candidate recipe:

- C-RADIOv4-H dual mode
- LoRA r64 PiSSA baseline
- LP + Stage 1 WSD
- enhanced calibration selection
- greedy soup using EMA candidates

Use this config for:

- `config-check`
- `validate-data`
- `smoke`
- serious Stage 1 candidate runs

### What the proof config is for

[`a6000_natix_proof.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_natix_proof.yaml)
inherits from the baseline and shortens the expensive parts:

- LP: 1 epoch
- Stage 1: 4 epochs
- Stage 2: disabled
- smaller EMA snapshot set
- uniform soup instead of greedy

Use this config for:

- first end-to-end proof run
- export validation
- predictor cold-start proof

### Why the config layer exists

This matters because the old project and the new one are different.

Old project:

- the dataset path was often implied by the directory layout
- training code could assume `clean_dataset/`
- one command often felt like “download then train”

New project:

- the run needs an explicit config file
- that config must tell v1 where the real manifest is
- the run also needs a unique output directory and name

So this config layer is not random overhead. It is the place where you bind:

- this rented machine
- this dataset path
- this run name
- this output directory

into one reproducible run definition.

The committed A6000 configs are now that contract for the rented box.

## 15. First Structural Checks

Run these before any real GPU job:

```bash
cd "$ROADWORK_REPO"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main config-check \
  --config conf/experiments/a6000_natix_baseline.yaml

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main preflight \
  --run-dir /tmp/roadwork_v1_preflight

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main validate-data \
  --config conf/experiments/a6000_natix_baseline.yaml
```

What must happen:

- `config-check` passes
- `preflight` writes `stack_report.json`
- `validate-data` prints split sizes, manifest hash, and leakage results

If `validate-data` fails, stop and fix the manifest or config.

## 16. Fast Path: One-Command GPU Smoke

If you want the shortest serious path after config is ready, use the dedicated
GPU smoke helper:

```bash
cd "$ROADWORK_REPO"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main gpu-smoke \
  --config conf/experiments/a6000_natix_baseline.yaml \
  --prepare-source natix \
  --prepare-output "$NATIX_ROOT" \
  --max-samples 128
```

What this helper does:

1. optionally prepares a small NATIX slice
2. initializes the run directory
3. validates the manifest
4. loads and splits the dataset
5. runs the actual smoke stage
6. writes `gpu_smoke_summary.json`

Use this when:

- you want one command to prove the stack
- you do not want to run the prep/validate/smoke steps separately

Do not use this as a replacement for the full proof run. It is only the first
runtime gate.

## 17. Manual GPU Smoke Run

This is the first paid GPU gate.

Run:

```bash
cd "$ROADWORK_REPO"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main smoke \
  --config conf/experiments/a6000_natix_baseline.yaml
```

Smoke is not a quality run. It is a correctness run.

Smoke must prove:

- C-RADIO downloads and loads
- the GPU can run the model
- one batch loads
- one forward pass works
- one backward pass works
- LoRA gradients are non-zero
- PEFT proof artifact is written
- checkpoint save/load roundtrip does not fail

Inspect the smoke run directory for:

- stage sentinel output
- stack report
- `peft_proof.json`
- any saved checkpoint or adapter artifact

Hard failures:

- CUDA OOM during smoke
- target-module mismatch
- no LoRA optimizer coverage
- no backward gradients
- PEFT checkpoint failure

If smoke fails, stop. Do not start LP or Stage 1.

## 18. Proof Run

After smoke passes, run one short end-to-end proof.

Command:

```bash
cd "$ROADWORK_REPO"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main train \
  --config conf/experiments/a6000_natix_proof.yaml
```

What the proof run must show:

- LP completes
- Stage 1 completes
- EMA updates happen
- raw and EMA candidates are written
- evaluation completes
- export tree is written

After the proof run, validate the export:

```bash
cd "$ROADWORK_REPO"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main validate-export \
  --export-dir "$HOME/runs/roadwork_v1/a6000_natix_proof/export"
```

The committed A6000 configs default to `$HOME/runs/roadwork_v1`, so the proof
export path should normally be:

```bash
$HOME/runs/roadwork_v1/a6000_natix_proof/export
```

If the proof run or export validation fails, fix that before any recipe search.

## 19. Export-Side Predictor Proof

Structural export validation is not enough. You also need to prove the
export-side predictor can load the artifact and score real images.

Use the export artifact from the proof run and run one or a few real images
through the predictor path.

The CLI is now:

```bash
cd "$ROADWORK_REPO"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main predict-export \
  --export-dir "$HOME/runs/roadwork_v1/a6000_natix_proof/export" \
  --image "$HOME/data/natix/images/example.jpg"
```

For multiple images:

```bash
cd "$ROADWORK_REPO"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main predict-export \
  --export-dir "$HOME/runs/roadwork_v1/a6000_natix_proof/export" \
  --image /path/to/img1.jpg /path/to/img2.jpg
```

Acceptance criteria are simple:

- predictor loads from the export directory alone
- predictor reads the manifest/model card/weights cleanly
- predictor returns sane scores on real NATIX images

If export validation passes but predictor loading fails, do not continue to the
full finetune campaign.

## 20. First Experiment Ladder

Do not jump into a long finetune before recipe selection. Run a short,
disciplined first batch of experiments.

These committed configs are the practical ladder for rental-1 and rental-2:

- [`a6000_natix_baseline.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_natix_baseline.yaml)
- [`a6000_lr_5e5_r64.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_lr_5e5_r64.yaml)
- [`a6000_lr_1e4_r64.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_lr_1e4_r64.yaml)
- [`a6000_lr_2e4_r64.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_lr_2e4_r64.yaml)
- [`a6000_natix_baseline_r32.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_natix_baseline_r32.yaml)
- [`a6000_dora_r32.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_dora_r32.yaml)
- [`a6000_siglip2.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_siglip2.yaml)

Professional recommendation:

- rental-1: stop at the `r64` baseline, LR sweep, `r32` rank ablation, and one
  `DoRA r32` check
- rental-2 or later: run `siglip2` feature-mode comparison

That keeps the first paid session focused on proving the dual-mode baseline
instead of branching too early.

### Experiment 1: baseline anchor

Use:

- config: [`a6000_natix_baseline.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_natix_baseline.yaml)
- feature mode: `dual`
- method: LoRA + PiSSA
- rank: `r64`
- baseline Stage 1 LR: `1e-4`

Purpose:

- establish the canonical v1 anchor recipe without gambling on a new rank first

### Experiment 2: LR low

- config: [`a6000_lr_5e5_r64.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_lr_5e5_r64.yaml)
- same recipe, lower LR `5e-5`

### Experiment 3: LR mid

- config: [`a6000_lr_1e4_r64.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_lr_1e4_r64.yaml)
- same recipe, medium LR `1e-4`

### Experiment 4: LR high

- config: [`a6000_lr_2e4_r64.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_lr_2e4_r64.yaml)
- same recipe, higher LR `2e-4`

Purpose of experiments 2 to 4:

- pick the best Stage 1 LR before doing deeper ablations

### Experiment 5: DoRA `r32` candidate

- config: [`a6000_dora_r32.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_dora_r32.yaml)
- after the LR sweep, treat this as a serious second candidate against the
  `r64` LoRA baseline

Purpose:

- test whether `DoRA r32` can match or beat the canonical `LoRA r64` path while
  using a smaller adaptation rank

### Experiment 6: rank ablation `r32` (optional)

- config: [`a6000_natix_baseline_r32.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_natix_baseline_r32.yaml)
- keep this for later or for a second rental window if you specifically want
  plain `LoRA r32` data, but it is not the first rank comparison to prioritize

Purpose:

- measure plain `LoRA r32` only if you want to separate rank effects from DoRA

### Experiment 7: feature-mode ablation

- config: [`a6000_siglip2.yaml`](../roadwork_classifier_v1/conf/experiments/a6000_siglip2.yaml)
- compare only after the dual-mode path is already proven

Purpose:

- verify whether `siglip2` deserves a place in later experiments

## 21. How Long The First 8 Runs Should Be

The first 8 runs are not final-quality runs.

They should be:

- short enough to be cheap
- long enough to separate clearly bad recipes from clearly good ones

Recommended:

- short LP
- short Stage 1
- no Stage 2 initially
- optional export depending on cost, but keep evaluation comparable

The goal is recipe selection, not publication-quality metrics.

## 22. Naming Policy For Experiment Runs

Use explicit names. Do not let proof and final runs collide.

Suggested names:

- `a6000_natix_proof`
- `a6000_natix_baseline`
- `a6000_lr_5e5_r64`
- `a6000_lr_1e4_r64`
- `a6000_lr_2e4_r64`
- `a6000_natix_baseline_r32`
- `a6000_dora_r32`
- `a6000_siglip2`
- `a6000_final_stage1`
- `a6000_final_stage2_on`

Keep each run isolated in its own output directory.

## 23. After The First 8 Experiments

Then move to the finalization phase.

Sequence:

1. choose the best Stage 1 recipe
2. run a full Stage 1 on the two main candidates:
   - `a6000_natix_baseline.yaml`
   - `a6000_dora_r32.yaml`
3. pick the winner by `val_model` metrics
4. compare Stage 2 off vs Stage 2 on
5. compare best single vs uniform soup vs greedy soup
6. compare raw vs calibrated
7. export the final candidate
8. validate export again
9. rerun predictor proof on the final artifact
10. run final test evaluation
11. run external ROADWork-style validation if needed

This is the real “candidate promotion” phase.

## 24. Monitoring During Runs

While runs are executing, monitor:

- GPU memory
- GPU utilization
- CPU and dataloader health
- step time
- loss behavior
- checkpoint creation

Useful commands:

```bash
watch -n 2 nvidia-smi
htop
```

For logs and artifacts:

```bash
tail -f <RUN_LOG_FILE>
find <RUN_DIR> -maxdepth 2 -type f | sort
```

Replace placeholders with the actual run path.

## 25. Hard Stop Conditions

Stop the rental workflow immediately if any of these happens:

- `config-check` fails
- `validate-data` fails
- smoke fails
- LoRA proof shows zero or invalid trainable optimizer coverage
- backward pass fails
- NaNs appear early and persist
- checkpoints are invalid
- export validation fails
- predictor cannot load the export artifact

Do not try to “power through” these failures with longer runs.

## 26. Recommended Command Order

This is the strict short version.

```bash
cd ~/driver/roadwork_classifier_v1

UV_CACHE_DIR=.uv-cache uv sync --frozen --group dev

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main prepare-data \
  --source natix \
  --output ~/data/natix

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main config-check \
  --config conf/experiments/a6000_natix_baseline.yaml

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main preflight \
  --run-dir /tmp/roadwork_v1_preflight

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main validate-data \
  --config conf/experiments/a6000_natix_baseline.yaml

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main smoke \
  --config conf/experiments/a6000_natix_baseline.yaml

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main train \
  --config conf/experiments/a6000_natix_proof.yaml

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main validate-export \
  --export-dir "$HOME/runs/roadwork_v1/a6000_natix_proof/export"

PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main predict-export \
  --export-dir "$HOME/runs/roadwork_v1/a6000_natix_proof/export" \
  --image "$HOME/data/natix/images/example.jpg"
```

Then start the experiment ladder.

## 27. Data Prep Status

The old project had explicit data prep through
`roadwork_classifier.tools.prepare_dataset`.

v1 now has the corresponding command:

```bash
python -m roadwork_classifier_v1.cli.main prepare-data \
  --source natix \
  --output ~/data/natix
```

It produces a manifest-driven prepared dataset instead of only an imagefolder
tree. That is the correct v1-native replacement for old `clean_dataset/` prep.

## 28. Comparison With The Old Project

Old workflow was effectively:

- clone
- install
- Hugging Face login
- download data
- finetune

New v1 workflow is stricter:

- clone
- locked install
- Hugging Face login
- data placement
- config-check
- preflight
- validate-data
- smoke
- proof run
- recipe ladder
- full finetune
- soup/calibration/export
- predictor proof

That is better because failure happens earlier and cheaper.

## 29. Final Recommendation

Use the first A6000 session in this order:

1. machine setup
2. locked env install
3. auth and cache setup
4. NATIX placement
5. config creation
6. structural validation
7. smoke
8. proof run

Only if all of that passes:

9. first 8 experiments
10. full finetune on the winning recipe
11. Stage 2 comparison
12. soup and calibration
13. final export and predictor proof

This is the correct way to spend the rental time without turning the session
into dependency debugging or silent pipeline failure.
