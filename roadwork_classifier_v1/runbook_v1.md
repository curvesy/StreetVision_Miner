# Roadwork Classifier v1 — Rental GPU Runbook

End-to-end, 16 steps. Every command is single-line safe. Use `.venv/bin/...` directly (not `uv run`) so uv auto-sync cannot revert your torch install.

**Target box:** RunPod Ubuntu 24.04 + RTX A6000 (48 GB), driver supports CUDA 12.8. Storage is variable-driven so you can point cache, data, and runs at the largest disk on the machine. Before teardown, `scp` the export tarball to your laptop.

**Hard rule:** if any step fails, STOP and fix before moving on. Paid GPU idle time is expensive.

---

## Step 1 — Machine bring-up (2 min)

```
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 --version
df -h $HOME
free -h
```

Want: `RTX A6000, 49140 MiB`, driver ≥ 535, Python ≥ 3.10 (we install 3.12 ourselves), plenty of disk.

## Step 2 — Base tools + uv (3 min)

```
sudo apt update
sudo apt install -y git curl unzip tmux htop jq build-essential
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv --version
```

## Step 3 — tmux session (always train inside tmux) (1 min)

```
tmux new -s rw
```

Inside tmux: `Ctrl-b %` to split vertically. In the right pane: `watch -n 5 nvidia-smi`. `Ctrl-b o` to go back. Detach: `Ctrl-b d`. Reattach: `tmux a -t rw`.

## Step 4 — Clone repo (1 min)

```
cd ~
git clone https://github.com/Si-36/Drive_new.git
cd ~/Drive_new/roadwork_classifier_v1
ls
```

Must list `pyproject.toml, src, conf, tests, uv.lock, runbook_v1.md`.

## Step 5 — Storage + env file with UV_NO_SYNC=1 (2 min)

```
rm -f ~/.rwenv
{ echo 'source $HOME/.local/bin/env'; echo 'export UV_NO_SYNC=1'; echo 'export ROADWORK_BASE=$HOME/roadwork_storage'; echo 'export HF_HOME=$ROADWORK_BASE/cache/hf'; echo 'export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub'; echo 'export TRANSFORMERS_CACHE=$HF_HOME/transformers'; echo 'export TORCH_HOME=$ROADWORK_BASE/cache/torch'; echo 'export HF_XET_HIGH_PERFORMANCE=1'; echo 'export ROADWORK_REPO=$HOME/Drive_new/roadwork_classifier_v1'; echo 'export NATIX_ROOT=$ROADWORK_BASE/data/natix'; echo 'export ROADWORK_RUNS=$ROADWORK_BASE/runs/roadwork_v1'; echo 'export PYTHONUNBUFFERED=1'; } > ~/.rwenv
echo 'source ~/.rwenv' >> ~/.bashrc
source ~/.rwenv
mkdir -p "$HF_HOME" "$TORCH_HOME" "$NATIX_ROOT" "$ROADWORK_RUNS"
cat ~/.rwenv
echo "REPO=$ROADWORK_REPO"
df -h "$HOME"
du -sh "$ROADWORK_BASE" 2>/dev/null || true
```

`UV_NO_SYNC=1` is the critical line — it prevents `uv run` from silently re-resolving and reverting your CUDA-specific torch wheel.

If the rental exposes a larger mount than `$HOME`, point `ROADWORK_BASE` there before continuing.

## Step 6 — Python 3.12 + deps from lockfile (5 min)

```
cd "$ROADWORK_REPO"
uv python install 3.12
uv sync --python 3.12 --frozen --group dev
```

On completion you see ~105 packages installed, including `torch==2.11.0` (but the wrong CUDA wheel — we fix that in Step 7).

## Step 7 — Replace torch with a CUDA 12.6 wheel (3 min)

The default install picks `cu130` which is too new for the rental driver (supports CUDA 12.8). Force cu126.

```
cd "$ROADWORK_REPO" && uv pip install --reinstall --no-deps --index-url https://download.pytorch.org/whl/cu126 torch==2.11.0 torchvision==0.26.0
```

If that fails saying the version doesn't exist, fallback:

```
cd "$ROADWORK_REPO" && uv pip install --reinstall --no-deps --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 torchvision==0.22.1
```

## Step 8 — Verify CUDA + run tests (3 min)

Use `.venv/bin/python` (NOT `uv run`) from here on. Verify:

```
.venv/bin/python -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok, 'bf16', torch.cuda.is_bf16_supported(), 'device', torch.cuda.get_device_name(0) if ok else 'CPU')"
.venv/bin/python -c "import torch; x=torch.randn(2,3,device='cuda'); print('tensor ok', x.sum().item())"
```

Expect: `torch 2.11.0+cu126 cuda True bf16 True device NVIDIA RTX A6000` and a float number.

Run the test suite once:

```
cd "$ROADWORK_REPO" && .venv/bin/pytest tests -q
```

All 53 must pass. If not, stop and paste the failure.

## Step 9 — Hugging Face auth (2 min)

Before running this, go to https://huggingface.co/natix-network-org/roadwork AND https://huggingface.co/nvidia/C-RADIOv4-H in a browser and click "Agree and access" on both. Otherwise authentication below will succeed but probes in Step 10 will fail with 403.

```
.venv/bin/hf auth login
```

Paste a HF **READ** token (https://huggingface.co/settings/tokens). Answer `N` to "Add token as git credential?".

```
.venv/bin/hf auth whoami
```

## Step 10 — Access probes: dataset + model (3 min)

```
cd "$ROADWORK_REPO"
.venv/bin/python -c "from datasets import load_dataset; ds = load_dataset('natix-network-org/roadwork', split='train[:2]'); print('DATASET OK', ds, list(ds.features.keys()))"
.venv/bin/python -c "from transformers import AutoModel; m = AutoModel.from_pretrained('nvidia/C-RADIOv4-H', trust_remote_code=True); n = sum(p.numel() for p in m.parameters())/1e6; print('MODEL OK', type(m).__name__, f'{n:.0f} M params')"
```

Both must succeed. If 401/403 → fix gating in browser and re-run. If network errors → retry once, then check `hf auth whoami`.

## Step 11 — Tiny NATIX prep (128 samples) (3–5 min)

```
cd "$ROADWORK_REPO"
.venv/bin/roadwork-v1 prepare-data --source natix --output "$NATIX_ROOT" --max-samples 128 --threads 8
du -sh "$NATIX_ROOT"
find "$NATIX_ROOT/images" -type f | wc -l
head -n 2 "$NATIX_ROOT/manifest.jsonl" | jq .
```

Expect ~128 images. Each row in `manifest.jsonl` has exactly these fields:
`sample_id`, `image_path`, `label`, `source`, `sequence_id`, `timestamp`, `sha256`
(plus `travel_alteration` / `scene_description` when non-empty).

`split` and `domain_type` are **not** in `manifest.jsonl`. `split` is added later
by `split-data` into `split_manifest.json`. `domain_type` does not exist in the
pipeline.

Validation gate: `validate-data` must return `passed: true` on **all three**
leakage layers (exact / sequence / temporal) before training.

## Step 12 — config-check + preflight + validate-data (2 min)

```
cd "$ROADWORK_REPO"
.venv/bin/roadwork-v1 config-check --config conf/experiments/a6000_natix_baseline.yaml
.venv/bin/roadwork-v1 preflight --run-dir "$ROADWORK_RUNS/preflight"
.venv/bin/roadwork-v1 validate-data --config conf/experiments/a6000_natix_baseline.yaml
```

Stop here if `validate-data` fails — do not train on a broken manifest.

## Step 13 — GPU smoke (the first real training gate) (10–15 min)

```
cd "$ROADWORK_REPO"
.venv/bin/roadwork-v1 gpu-smoke --config conf/experiments/a6000_natix_baseline.yaml --max-samples 128 2>&1 | tee "$ROADWORK_RUNS/smoke.log"
```

Watch VRAM in the right tmux pane — expect 20–35 GB. If it hits 47 GB or OOMs, edit `conf/experiments/a6000_natix_baseline.yaml` and halve `per_device_train_batch_size` (or edit the underlying `conf/train/stage1/*` if that's where it lives), then retry.

Check the log for:
- `bf16=True` (not fp16)
- trainable params 1–3% of total
- loss decreasing (even noisily)
- no `NaN`, no `CUDA out of memory`

## Step 14 — Full NATIX prep (10–30 min depending on size)

Only after smoke is green.

```
rm -rf "$NATIX_ROOT"
cd "$ROADWORK_REPO"
.venv/bin/roadwork-v1 prepare-data --source natix --output "$NATIX_ROOT" --threads 16 2>&1 | tee "$ROADWORK_RUNS/prepare.log"
.venv/bin/roadwork-v1 validate-data --config conf/experiments/a6000_natix_baseline.yaml
du -sh "$NATIX_ROOT"
```

## Step 15 — Proof run + export + predict (45–75 min)

End-to-end small run: LP → Stage1 (4 ep) → soup → calibration → export.

```
cd "$ROADWORK_REPO"
.venv/bin/roadwork-v1 train --config conf/experiments/a6000_natix_proof.yaml 2>&1 | tee "$ROADWORK_RUNS/proof.log"
.venv/bin/roadwork-v1 validate-export --export-dir "$ROADWORK_RUNS/a6000_natix_proof/export"
FIRST_IMG=$(find "$NATIX_ROOT/images" -type f | head -1); .venv/bin/roadwork-v1 predict-export --export-dir "$ROADWORK_RUNS/a6000_natix_proof/export" --image "$FIRST_IMG"
```

Proof passes = your whole pipeline is proven end-to-end.

## Step 16 — LR sweep → co-primary full runs → download → teardown (8–12 h)

### 16a. LR sweep on proof config (3 × ~1 h)

```
cd "$ROADWORK_REPO"
.venv/bin/roadwork-v1 train --config conf/experiments/a6000_lr_5e5_r64.yaml 2>&1 | tee "$ROADWORK_RUNS/lr_5e5.log"
.venv/bin/roadwork-v1 train --config conf/experiments/a6000_lr_1e4_r64.yaml 2>&1 | tee "$ROADWORK_RUNS/lr_1e4.log"
.venv/bin/roadwork-v1 train --config conf/experiments/a6000_lr_2e4_r64.yaml 2>&1 | tee "$ROADWORK_RUNS/lr_2e4.log"
for lr in 5e5 1e4 2e4; do echo "=== lr=$lr ==="; jq '.mcc,.accuracy,.f1' "$ROADWORK_RUNS/a6000_lr_${lr}_r64/test_metrics.json" 2>/dev/null; done
```

Pick the winning LR.

### 16b. Full co-primary runs (3–5 h each)

```
cd "$ROADWORK_REPO"
.venv/bin/roadwork-v1 train --config conf/experiments/a6000_natix_baseline.yaml 2>&1 | tee "$ROADWORK_RUNS/baseline.log"
.venv/bin/roadwork-v1 train --config conf/experiments/a6000_dora_r32.yaml 2>&1 | tee "$ROADWORK_RUNS/dora.log"
for name in a6000_natix_baseline a6000_dora_r32; do echo "=== $name ==="; jq '.mcc,.accuracy,.f1,.natix_reward' "$ROADWORK_RUNS/$name/test_metrics.json" 2>/dev/null; done
```

### 16c. Package the winner

```
WINNER=a6000_natix_baseline
cd "$ROADWORK_RUNS/$WINNER" && tar -czf "$HOME/${WINNER}-export.tar.gz" export/ test_metrics.json calibration/ 2>/dev/null || tar -czf "$HOME/${WINNER}-export.tar.gz" export/ test_metrics.json
ls -lh "$HOME/${WINNER}-export.tar.gz"
```

### 16d. Download to your laptop (run on your LAPTOP, not the rental)

Grab the SSH host/port from the RunPod UI:

```
scp -P <RUNPOD_PORT> ubuntu@<RUNPOD_HOST>:/home/ubuntu/a6000_natix_baseline-export.tar.gz ~/Downloads/
scp -P <RUNPOD_PORT> ubuntu@<RUNPOD_HOST>:/home/ubuntu/roadwork_storage/runs/roadwork_v1/*.log ~/Downloads/rental1_logs/
tar -tzf ~/Downloads/a6000_natix_baseline-export.tar.gz | head
```

### 16e. Teardown

Only after the tarball is verified on your laptop:
1. On the rental: `exit` from tmux, `exit` from SSH.
2. RunPod UI → Stop / Terminate the pod.
3. Confirm billing stopped.

---

## Hard stop conditions

Stop and investigate if any of these hit:

- `nvidia-smi` doesn't show A6000 or reports 0 MB free
- `uv sync --frozen` errors on lockfile mismatch → use `uv sync` (no `--frozen`) once, then re-lock on laptop later
- `cuda False` after Step 8 → fix the torch wheel in Step 7, do NOT skip
- `.venv/bin/pytest tests -q` fails → env does not match laptop, do not train
- `hf auth whoami` shows no org or wrong user
- Access probe returns 401/403
- `gpu-smoke` NaN, OOM, or loss not decreasing
- `validate-data` or `validate-export` fails

## Commands cheatsheet

- `tmux a -t rw` — reattach
- `Ctrl-b d` — detach
- `Ctrl-b %` — split vertical, `Ctrl-b o` — switch pane
- `watch -n 5 nvidia-smi` — GPU monitor
- `tail -f $HOME/runs/<name>.log | grep -E 'loss|mcc|epoch|eval'` — watch training
- `df -h $HOME` — check disk
- `.venv/bin/roadwork-v1 --help` — CLI help
- `.venv/bin/python -c "..."` — run python in venv (never `uv run`)

## Cost / time budget

| Phase | Time | Notes |
|---|---|---|
| Steps 1–10 | ~30 min | Setup, auth, probes |
| Steps 11–12 | ~10 min | Tiny prep + validation |
| Step 13 | ~15 min | GPU smoke |
| Step 14 | 10–30 min | Full prep |
| Step 15 | 45–75 min | Proof |
| Step 16a | 3 h | LR sweep |
| Step 16b | 6–10 h | Full baseline + DoRA |
| Step 16c–e | ~30 min | Download + teardown |

Total ≈ 11–16 paid hours, roughly $10–15 at A6000 community rates.
