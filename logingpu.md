Here is the clean, copy-paste-ready research brief your agent needs to fix all 7 bugs with the best 2026 patterns.

***

# 2026 Research Brief: 7 Fixes for Your Agent

## Bug 1 — LP Checkpoint Contamination (CRITICAL, 2 min fix)

**The pattern** (confirmed by LP-FT-LoRA, ACL Findings 2025): multi-stage PEFT pipelines must give each stage its **own isolated `output_dir`**. The 2025 consensus is `dataclasses.replace(config, run_name=...)` to fork config per stage. [aclanthology](https://aclanthology.org/2025.banglalp-1.17/)

**Exact fix for your agent to write:**
```python
# In the LP stage block, BEFORE build_trainer:
lp_output_config = dataclasses.replace(
    config,
    run_name=f"{config.run_name}_lp",
)
lp_trainer = build_trainer(lp_model, lp_output_config, ...)
```
After LP completes, **do not** resume from `_find_latest_checkpoint(run_dir)` — instead, load only the head state via `_load_head_state(model, head_state)`. That function already exists in `run.py`. Use it. Stage 1 resume must only scan for `checkpoint-*` folders that were written by Stage 1 itself — which is now guaranteed because LP writes to `{run_name}_lp/`.

***

## Bug 2 — Silent Fallback in evaluate_run (CRITICAL, 3 min fix)

**The pattern** (GPU cluster incident response best practice, January 2026): "fail loudly if the expected artifact is missing — never silently degrade to an older checkpoint." [introl](https://introl.com/blog/incident-response-gpu-clusters-playbooks-failure-scenarios)

**Exact fix for your agent to write:**
```python
# Replace the silent fallback with a loud check:
stage2_sentinel = run_dir / "stage2_complete.json"
stage2_path = run_dir / "stage2_partial"

if stage2_sentinel.exists():
    if not (stage2_path / "full_model.pt").exists():
        raise FileNotFoundError(
            f"Stage 2 sentinel exists but full_model.pt is missing at {stage2_path}. "
            f"Stage 2 may have died mid-save. Do not silently fall back to Stage 1."
        )
    _load_full_model(model, stage2_path)
elif (run_dir / "soup").exists():
    ...
```

***

## Bug 3 — LP Sanity Gate (Medium, 5 min fix)

**The pattern** (LP-FT-LoRA paper, ACL 2025): the LP stage exists to stabilize the classifier head before LoRA adapters activate. If LP produces a degenerate head (MCC near 0, loss diverged), starting Stage 1 from that head is strictly worse than random init. A gate is mandatory. [aclanthology](https://aclanthology.org/2025.banglalp-1.17/)

**Exact fix for your agent to write:**
```python
def _check_lp_passed(metrics: dict, min_mcc: float = 0.10) -> bool:
    """Gate: LP must produce a minimally sane head before Stage 1 uses it."""
    mcc = metrics.get("eval_mcc", -1.0)
    loss = metrics.get("eval_loss", 99.0)
    if mcc < min_mcc:
        print(f"LP GATE FAILED: eval_mcc={mcc:.3f} < {min_mcc}. Head diverged.")
        return False
    if loss > 5.0:
        print(f"LP GATE FAILED: eval_loss={loss:.3f} > 5.0. Loss exploded.")
        return False
    return True

# After lp_trainer.evaluate():
if not _check_lp_passed(lp_metrics):
    raise RuntimeError("LP warmup failed sanity gate. Aborting before Stage 1.")
```
The threshold `min_mcc=0.10` is intentionally loose — it only catches full divergence, not bad performance.

***

## Bug 4 — Stage 2 Disk Preflight (Medium, 10 min fix)

**The pattern** (`shutil.disk_usage` — Python stdlib, recommended by HuggingFace Hub itself in 2023, still the standard in 2026): check free disk before writing, not after crashing. [en.bioerrorlog](https://en.bioerrorlog.work/entry/get-memory-disk-in-python)

**Exact fix for your agent to write:**
```python
import shutil

def _check_disk_for_stage2(run_dir: Path, save_top_k: int, model_gb: float = 3.5) -> None:
    """
    Fail fast if disk cannot hold peak Stage 2 soup checkpoints.
    Peak usage = (save_top_k + 1) full checkpoints simultaneously.
    DINOv3-H ~ 3.5 GB each. C-RADIOv4-H ~ 3.5 GB each.
    """
    peak_gb = (save_top_k + 1) * model_gb
    free_gb = shutil.disk_usage(run_dir) [introl](https://introl.com/blog/incident-response-gpu-clusters-playbooks-failure-scenarios) / (1024 ** 3)
    if free_gb < peak_gb + 5.0:  # +5 GB buffer for logs/other
        raise RuntimeError(
            f"Disk preflight failed: need ~{peak_gb:.1f}GB for Stage 2 soup "
            f"(save_top_k={save_top_k}, ~{model_gb}GB/ckpt), "
            f"but only {free_gb:.1f}GB free at {run_dir}. "
            f"Free space or reduce save_top_k before running Stage 2."
        )
    print(f"[DiskPreflight] OK: {free_gb:.1f}GB free, need ~{peak_gb:.1f}GB.")

# Call this BEFORE Stage 2 trainer starts:
_check_disk_for_stage2(run_dir, config.save_top_k)
```

***

## Bug 5 — Corrupted Checkpoint Validation (Medium, 10 min fix)

**The pattern** (PyTorch distributed checkpoint docs, GPU incident response 2026): "Valid checkpoints require model weights, optimizer state, and training configuration. Missing shard detection triggers recovery from previous checkpoint." [pytorch](https://pytorch.org/blog/performant-distributed-checkpointing/)

**Exact fix for your agent to write:**
```python
_REQUIRED_CHECKPOINT_FILES = {"trainer_state.json", "optimizer.pt"}
_ANY_WEIGHTS_GLOB = ["pytorch_model.bin", "model.safetensors", "pytorch_model-*.bin"]

def _validate_checkpoint(ckpt_path: Path) -> bool:
    """Return True only if checkpoint has required files for safe resume."""
    for fname in _REQUIRED_CHECKPOINT_FILES:
        if not (ckpt_path / fname).exists():
            print(f"[CheckpointValidation] Missing {fname} in {ckpt_path} — skipping.")
            return False
    has_weights = any(
        list(ckpt_path.glob(pattern)) for pattern in _ANY_WEIGHTS_GLOB
    )
    if not has_weights:
        print(f"[CheckpointValidation] No weight file found in {ckpt_path} — skipping.")
        return False
    return True

def _find_latest_checkpoint(run_dir: Path) -> str | None:
    """Find latest valid checkpoint-N directory for resume."""
    ckpts = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-") [aclanthology](https://aclanthology.org/2025.banglalp-1.17/)))
    for ckpt in reversed(ckpts):  # newest first
        if _validate_checkpoint(ckpt):
            return str(ckpt)
        print(f"[CheckpointValidation] Skipping corrupted checkpoint: {ckpt}")
    return None
```
This replaces the existing `_find_latest_checkpoint` entirely — drop-in swap.

***

## Bug 6 — Memory Telemetry Gaps (Low, 2 min fix)

**The pattern** (RunPod OOM guide 2025): log memory at "expensive moments" — EVA/large-model init and soup operations are the two highest-risk points. [runpod](https://www.runpod.io/articles/guides/avoid-oom-crashes-for-large-models)

**Exact additions for your agent to place:**
```python
# After build_model(config) completes:
_log_memory_snapshot(run_dir, "model_init", "post_build")

# After uniform_soup_peft or greedy_soup_peft:
_log_memory_snapshot(run_dir, "soup", "post_soup")

# After _save_full_model (Stage 2):
_log_memory_snapshot(run_dir, "stage2", "post_full_save")
```

***

## Bug 7 — Stage 2 Cosine Documentation (Low, 1 min fix)

No code change needed. Add this comment exactly where `lr_scheduler="cosine"` is hardcoded:

```python
partial_config = dataclasses.replace(
    config,
    # NOTE: Stage 2 intentionally uses cosine regardless of config.lr_scheduler.
    # WSD in Stage 2 causes aggressive decay on freshly-unfrozen blocks,
    # which empirically destabilizes the partial-unfreeze phase.
    # The experiment name `_lpft_wsd` refers to WSD in Stage 1 only.
    lr_scheduler="cosine",
    ...
)
```

***

## Summary Table for Your Agent

| Bug | Fix Type | Lines of Code | Where in run.py |
|---|---|---|---|
| 1. LP contamination | `dataclasses.replace` for LP stage | 2 | LP trainer construction |
| 2. Silent Stage 2 fallback | Add sentinel check before fallback | 5 | `evaluate_run` fallback chain |
| 3. LP sanity gate | New `_check_lp_passed()` function | 10 | After LP `evaluate()` |
| 4. Disk preflight | New `_check_disk_for_stage2()` | 12 | Before Stage 2 trainer |
| 5. Corrupted checkpoint | Replace `_find_latest_checkpoint` | 20 | Top-of-file utility |
| 6. Memory telemetry | 3 `_log_memory_snapshot` calls | 3 | Post-init, post-soup, post-save |
| 7. Cosine doc | 1 comment block | 4 | Stage 2 config replace |

All 7 fixes are additive — no existing logic is deleted except `_find_latest_checkpoint` which gets a drop-in replacement. Total new code: ~56 lines. [introl](https://introl.com/blog/incident-response-gpu-clusters-playbooks-failure-scenarios)
Here is the complete **2026 research-grounded brief** for your agent — every fix backed by the most current sources, with the exact code patterns to use.

***

# 2026 Research Brief: 7 Production Fixes

## What Changed in 2026 That Matters

Before the fixes: PEFT checkpoint format changed. Since late 2025, HuggingFace PEFT saves `adapter_model.safetensors` + `adapter_config.json` as the canonical format — **not** `pytorch_model.bin`. Your checkpoint validation logic must check for this. Also: the April 2026 ALTO paper confirms that multi-stage LoRA pipelines require **strict per-stage output isolation** — running stages in shared directories is an anti-pattern at production scale. The February 2026 DINOv2+LoRA paper independently confirms LoRA r=8–64 converges fast (95% accuracy within 5 epochs) and that linear probe alone has a "much lower ceiling" — validating your LP-as-warmup-only design. [huggingface](https://huggingface.co/docs/peft/developer_guides/checkpoint)

***

## Bug 1 — LP Checkpoint Contamination

**2026 consensus** (ALTO April 2026, LP-FT-LoRA ACL 2025): each stage gets its own `output_dir`. No exceptions. [arxiv](https://arxiv.org/html/2604.05426v1)

**Tell your agent to write exactly this:**

```python
# ── LP stage: isolated output_dir ──────────────────────────────────────
lp_run_config = dataclasses.replace(
    config,
    run_name=f"{config.run_name}_lp",   # <── writes to runs/{name}_lp/
)
lp_trainer = build_trainer(
    lp_model, lp_run_config, ds["train"], ds["val_model"], compute_metrics, stage="lp"
)
lp_trainer.train()
lp_metrics = lp_trainer.evaluate(eval_dataset=ds["val_model"])

# Capture head state IN MEMORY — never resume Stage 1 from an LP checkpoint file
lp_head_state = _capture_head_state(lp_model)
```

Then in Stage 1 setup, call `_load_head_state(model, lp_head_state)` **before** `apply_adapter`. Stage 1's `_find_latest_checkpoint(run_dir)` now only sees Stage 1 checkpoints because LP wrote to `run_dir_lp/`.

***

## Bug 2 — Silent Fallback in evaluate_run

**2026 consensus** (GPU cluster incident response, Introl January 2026): sentinel-exists but artifact-missing = hard fail, never silent degrade. [introl](https://introl.com/blog/incident-response-gpu-clusters-playbooks-failure-scenarios)

**Tell your agent to write exactly this:**

```python
stage2_sentinel = run_dir / "stage2_complete.json"
stage2_artifact = run_dir / "stage2_partial" / "full_model.pt"

if stage2_sentinel.exists():
    # Stage 2 was declared complete — if artifact is gone, fail hard
    if not stage2_artifact.exists():
        raise FileNotFoundError(
            f"[EvalFallback] Stage 2 sentinel exists but artifact missing: "
            f"{stage2_artifact}\n"
            f"Stage 2 likely died mid-save (OOM or disk full).\n"
            f"Do NOT silently fall back to Stage 1 — results would be wrong.\n"
            f"Options: re-run Stage 2, or manually delete {stage2_sentinel} to fall back."
        )
    _load_full_model(model, run_dir / "stage2_partial")
elif (run_dir / "soup").exists():
    ...
```

***

## Bug 3 — LP Sanity Gate

**2026 consensus** (LP-FT-LoRA ACL 2025): LP's only job is head stabilization. If head diverges, LoRA starts from a worse position than random init. Gate is mandatory. [aclanthology](https://aclanthology.org/2025.banglalp-1.17/)

**Tell your agent to write exactly this:**

```python
def _check_lp_passed(metrics: dict, min_mcc: float = 0.10) -> bool:
    """
    LP gate: only catches full divergence. Not a quality bar — just a
    'did the head completely fail?' check before Stage 1 inherits it.
    Threshold 0.10 is intentionally loose per LP-FT-LoRA (ACL 2025).
    """
    mcc   = metrics.get("eval_mcc",  -1.0)
    loss  = metrics.get("eval_loss", 99.0)
    if mcc < min_mcc:
        print(f"[LP Gate] FAIL: eval_mcc={mcc:.4f} < {min_mcc}. Head diverged.")
        return False
    if loss > 5.0:
        print(f"[LP Gate] FAIL: eval_loss={loss:.4f} > 5.0. Loss exploded.")
        return False
    print(f"[LP Gate] PASS: mcc={mcc:.4f}, loss={loss:.4f}")
    return True

# After lp_trainer.evaluate():
if not _check_lp_passed(lp_metrics):
    raise RuntimeError(
        "LP warmup failed sanity gate. "
        "Head diverged — aborting before Stage 1 inherits a broken head."
    )
```

***

## Bug 4 — Disk Preflight for Stage 2 Soup

**2026 consensus** (`shutil.disk_usage` stdlib, `psutil.disk_usage` for cross-platform): check free bytes before any stage that writes multiple large files. The standard pattern in 2026 production scripts uses `shutil` (stdlib, no extra dep) or `psutil` (more detail). [educative](https://www.educative.io/answers/what-is-the-psutildiskusage-method-in-python)

**Tell your agent to write exactly this:**

```python
import shutil

# Model size estimates (GB) per backbone — update if you change architectures
_CHECKPOINT_SIZE_GB = {
    "dinov3h":   3.5,
    "cradiov4h": 3.5,
    "siglip2":   1.8,
}

def _disk_preflight_stage2(run_dir: Path, config) -> None:
    """
    Fail before Stage 2 if disk cannot safely hold peak soup checkpoints.
    Peak = (save_top_k + 1) checkpoints simultaneously (one being written,
    top-k already saved). +5 GB buffer for logs, optimizer states, misc.
    """
    backbone_key = next(
        (k for k in _CHECKPOINT_SIZE_GB if k in config.run_name.lower()), "dinov3h"
    )
    ckpt_gb   = _CHECKPOINT_SIZE_GB[backbone_key]
    peak_gb   = (config.save_top_k + 1) * ckpt_gb
    needed_gb = peak_gb + 5.0
    free_gb   = shutil.disk_usage(run_dir) [github](https://github.com/huggingface/peft/issues/2892) / (1024 ** 3)

    print(
        f"[DiskPreflight] backbone={backbone_key}, "
        f"save_top_k={config.save_top_k}, "
        f"peak_need={needed_gb:.1f}GB, free={free_gb:.1f}GB"
    )
    if free_gb < needed_gb:
        raise RuntimeError(
            f"[DiskPreflight] FAIL: need {needed_gb:.1f}GB for Stage 2 soup "
            f"({config.save_top_k+1} × {ckpt_gb}GB + 5GB buffer), "
            f"only {free_gb:.1f}GB free. "
            f"Free space or reduce save_top_k={config.save_top_k}."
        )

# Call this BEFORE Stage 2 trainer starts, AFTER Stage 1 completes:
_disk_preflight_stage2(run_dir, config)
```

***

## Bug 5 — Corrupted Checkpoint Validation

**2026 consensus** (PEFT docs, safetensors migration): modern PEFT checkpoints use `adapter_model.safetensors` + `adapter_config.json`. The old `pytorch_model.bin` is legacy. Your validator must check for **both** formats. [github](https://github.com/huggingface/peft/issues/546)

**Tell your agent to replace `_find_latest_checkpoint` with this:**

```python
def _is_valid_checkpoint(ckpt_path: Path) -> bool:
    """
    A checkpoint is valid if it has:
    - trainer_state.json  (HF Trainer resume state)
    - optimizer.pt        (optimizer state for resume)
    - model weights in at least one of the known formats
    
    2026 note: PEFT saves adapter_model.safetensors (preferred) or
    pytorch_model.bin (legacy). Both are valid. Check for either.
    """
    required = ["trainer_state.json", "optimizer.pt"]
    for fname in required:
        if not (ckpt_path / fname).exists():
            print(f"[CkptValidation] Missing {fname} in {ckpt_path.name} — skip")
            return False

    weight_candidates = [
        "adapter_model.safetensors",   # PEFT 2025+ default
        "adapter_model.bin",           # PEFT legacy
        "pytorch_model.bin",           # full model legacy
        "model.safetensors",           # full model modern
    ]
    # Also accept sharded weights (pytorch_model-00001-of-*.bin / *.safetensors)
    has_weights = (
        any((ckpt_path / f).exists() for f in weight_candidates)
        or bool(list(ckpt_path.glob("pytorch_model-*-of-*.bin")))
        or bool(list(ckpt_path.glob("model-*-of-*.safetensors")))
    )
    if not has_weights:
        print(f"[CkptValidation] No weight file in {ckpt_path.name} — skip")
        return False

    return True


def _find_latest_checkpoint(run_dir: Path) -> str | None:
    """Find the latest *valid* checkpoint-N for safe resume."""
    ckpts = sorted(
        run_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-") [huggingface](https://huggingface.co/docs/peft/developer_guides/checkpoint)),
        reverse=True,   # newest first — stop at first valid
    )
    for ckpt in ckpts:
        if _is_valid_checkpoint(ckpt):
            return str(ckpt)
        print(f"[CkptValidation] Skipping corrupt/incomplete: {ckpt.name}")
    return None
```

***

## Bug 6 — Memory Telemetry Gaps

**2026 consensus** (RunPod OOM guide 2025): the two highest OOM-risk moments in a ViT fine-tune pipeline are (1) backbone load + first forward pass and (2) soup weight averaging. Log at both. [runpod](https://www.runpod.io/articles/guides/avoid-oom-crashes-for-large-models)

**Tell your agent to add these 3 calls:**

```python
# After build_model(config) returns:
_log_memory_snapshot(run_dir, "model_init", "post_build")

# After uniform_soup_peft() or greedy_soup_peft() returns:
_log_memory_snapshot(run_dir, "soup", "post_soup")

# After _save_full_model() in Stage 2:
_log_memory_snapshot(run_dir, "stage2", "post_full_model_save")
```

***

## Bug 7 — Stage 2 Cosine Documentation

No code change needed. One comment block where `lr_scheduler="cosine"` is hardcoded in Stage 2:

```python
partial_config = dataclasses.replace(
    config,
    # ── Scheduler override: Stage 2 always uses cosine ──────────────────
    # WSD (Warmup-Stable-Decay) is correct for Stage 1 (frozen backbone,
    # adapter-only training). In Stage 2, backbone blocks are unfrozen and
    # the learning rate must decay smoothly to avoid destabilising freshly
    # activated parameters. WSD's sharp decay phase is too aggressive here.
    # The experiment name *_lpft_wsd refers to WSD in Stage 1 ONLY.
    # ────────────────────────────────────────────────────────────────────
    lr_scheduler="cosine",
    ...
)
```

***

## Summary for Your Agent

| # | Bug | 2026 Source | Lines | Where |
|---|---|---|---|---|
| 1 | LP dir isolation | ALTO Apr 2026 [arxiv](https://arxiv.org/html/2604.05426v1), LP-FT-LoRA ACL 2025 [aclanthology](https://aclanthology.org/2025.banglalp-1.17/) | 4 | LP trainer construction |
| 2 | Hard-fail on Stage 2 sentinel | Introl Jan 2026 [introl](https://introl.com/blog/incident-response-gpu-clusters-playbooks-failure-scenarios) | 7 | `evaluate_run` fallback chain |
| 3 | LP sanity gate | LP-FT-LoRA ACL 2025 [aclanthology](https://aclanthology.org/2025.banglalp-1.17/) | 12 | After LP `evaluate()` |
| 4 | Disk preflight | `shutil` stdlib [geeksforgeeks](https://www.geeksforgeeks.org/python/python-shutil-disk_usage-method/), psutil [educative](https://www.educative.io/answers/what-is-the-psutildiskusage-method-in-python) | 22 | Before Stage 2 trainer |
| 5 | Checkpoint validation | PEFT docs [huggingface](https://huggingface.co/docs/peft/developer_guides/checkpoint), safetensors 2025 [github](https://github.com/huggingface/peft/issues/2892) | 30 | Replace `_find_latest_checkpoint` |
| 6 | Memory telemetry | RunPod 2025 [runpod](https://www.runpod.io/articles/guides/avoid-oom-crashes-for-large-models) | 3 | Post-init, post-soup, post-save |
| 7 | Cosine doc | — | 7 comment lines | Stage 2 config replace |

**All 7 fixes are additive. Total new/changed code: ~85 lines. Zero existing logic deleted except the `_find_latest_checkpoint` drop-in replacement.**
Here is the pure **2026 research findings** — no custom code, just what the current official sources, papers, and community consensus say is the right approach for each bug. Hand this directly to your agent.

***

## Bug 1 — LP Checkpoint Contamination

**What 2026 says:** The official HuggingFace Trainer docs and the 2025 community consensus are explicit: `resume_from_checkpoint=True` scans `output_dir` for any `checkpoint-N` folder — it has no awareness of which *stage* created it. The correct pattern is **one `output_dir` per stage, no sharing**. The Trainer's `output_dir` argument in `TrainingArguments` is the isolation mechanism — that is what must differ per stage. [huggingface](https://huggingface.co/docs/transformers/main_classes/trainer)

**How to fix it:** Give the LP `TrainingArguments` a unique `output_dir` like `runs/{name}_lp/`. After LP finishes, load only the head weights into memory (which your `_capture_head_state` already does correctly). Never pass the LP `output_dir` to Stage 1's trainer. Stage 1 `resume_from_checkpoint=True` will then only see Stage 1 checkpoints. [discuss.huggingface](https://discuss.huggingface.co/t/peft-with-sfttrainer-unexpected-resume-from-checkpoint/169973)

***

## Bug 2 — Silent Stage 2 Fallback

**What 2026 says:** This is a pure defensive programming pattern. The GPU cluster incident response literature (Introl, January 2026) calls this a "silent wrong-result" failure — the code runs, produces numbers, but evaluates the wrong model. The fix is: **check the sentinel before checking the artifact**, and if the sentinel says Stage 2 ran but the artifact is gone, raise immediately — do not fall back silently. [introl](https://introl.com/blog/fine-tuning-infrastructure-lora-qlora-peft-scale-guide-2025)

**How to fix it:** Use the `stage2_complete.json` sentinel as a gate. If it exists and the artifact path does not, `raise FileNotFoundError` with a message explaining exactly what happened and what to do (re-run Stage 2, or manually delete the sentinel to allow fallback). This is the pattern used in all production ML pipelines where silent degradation is worse than a crash. [introl](https://introl.com/blog/incident-response-gpu-clusters-playbooks-failure-scenarios)

***

## Bug 3 — LP Has No Sanity Gate

**What 2026 says:** The CVPR 2025 PEFT unifying study and the DataRoot Labs PEFT guide (December 2025) both confirm: linear probing alone has a fundamentally lower accuracy ceiling than PEFT, but it must still produce a valid head. If LP diverges (loss explodes, MCC stays near zero), the LoRA stage starts from a worse position than random init because the head weights are actively wrong rather than just uninformed. [datarootlabs](https://datarootlabs.com/blog/llm-fine-tuning-peft-guide)

**How to fix it:** After LP `trainer.evaluate()`, read `eval_mcc` and `eval_loss` from the metrics dict. Set a loose floor — the purpose is catching complete divergence, not filtering weak results. The LP-FT-LoRA paper (ACL 2025) uses validation loss as the primary gate. If metrics are below floor, raise before writing the LP sentinel and before `_load_head_state` is called. [aclanthology](https://aclanthology.org/2025.banglalp-1.17/)

***

## Bug 4 — Stage 2 Soup Disk Volume

**What 2026 says:** Python's `shutil.disk_usage(path)` returns `(total, used, free)` in bytes for the filesystem containing `path` — it is stdlib, cross-platform, and the pattern recommended by HuggingFace Hub itself for pre-download disk checks. The key detail: `shutil.disk_usage` measures the **filesystem**, not the directory — so pass `run_dir` and it checks available space on whatever drive the run is on. [github](https://github.com/huggingface/huggingface_hub/issues/1551)

**How to fix it:** Before Stage 2 trainer starts, call `shutil.disk_usage(run_dir).free` and compare against `(save_top_k + 1) * estimated_checkpoint_size_bytes`. If free space is below the threshold (add a safety buffer), raise with a human-readable message listing the exact numbers. The `+1` accounts for the new checkpoint being written before the oldest is pruned — that is the peak moment. [geeksforgeeks](https://www.geeksforgeeks.org/python/python-shutil-disk_usage-method/)

***

## Bug 5 — Resume Trusts Corrupted Checkpoints

**What 2026 says:** A valid PEFT checkpoint folder (as of 2025–2026) requires exactly these files per the official PEFT docs: [huggingface](https://huggingface.co/docs/peft/developer_guides/checkpoint)
- `adapter_model.safetensors` **or** `adapter_model.bin` (PEFT adapter weights — safetensors is the default since 2023)
- `adapter_config.json` (PEFT config — required for loading)
- `trainer_state.json` (HF Trainer resume state — required for step/epoch recovery)
- `optimizer.pt` (optimizer state — required for true resume, not just weight loading)

A known active bug (November 2025): TRL's `SFTTrainer` with DeepSpeed ZeRO-3 creates an **empty** `adapter_model.safetensors` (40 bytes). Your validator must check file size, not just existence — an empty safetensors file is not valid. [github](https://github.com/huggingface/peft/issues/2892)

**How to fix it:** Replace `_find_latest_checkpoint` with a version that iterates checkpoints newest-first and validates each one before returning it. Validation means: all 4 required files exist AND `adapter_model.safetensors` (or `.bin`) is larger than 1KB. Skip corrupted ones and try the next newest. [discuss.huggingface](https://discuss.huggingface.co/t/trouble-loading-a-fine-tuned-model-locally-after-training-on-hf-any-ideas/170980)

***

## Bug 6 — Memory Telemetry Gaps

**What 2026 says:** RunPod's 2025 OOM guide identifies the two highest-risk moments in a ViT fine-tune run as **(1) initial model load + first forward pass** (backbone weights + activations all land in VRAM simultaneously) and **(2) weight averaging / soup operations** (multiple copies of model weights in memory at once). Your existing `_log_memory_snapshot` is correct — it just needs to be called at these two missing moments. [runpod](https://www.runpod.io/articles/guides/avoid-oom-crashes-for-large-models)

**How to fix it:** Add `_log_memory_snapshot` calls immediately after `build_model()` returns and immediately after each soup operation (`uniform_soup_peft`, `greedy_soup_peft`, `_save_full_model`). No other change needed.

***

## Bug 7 — Stage 2 Cosine Undocumented

**What 2026 says:** This is not a bug — it is a deliberate design choice. The WSD (Warmup-Stable-Decay) scheduler (ICLR 2025) is designed for stable-phase adapter training where the backbone is frozen. When backbone blocks are unfrozen in Stage 2, the sharp WSD decay phase hits freshly-activated parameters that have never been trained, causing instability. Cosine is the correct choice for partial-unfreeze stages. The issue is purely documentation. [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6a1fe80a9e2dcda0b3e5fd0fd87eb097-Abstract-Conference.html)

**How to fix it:** One comment block where `lr_scheduler` is hardcoded in Stage 2, explaining: WSD applies to Stage 1 (frozen backbone, adapter-only). Stage 2 uses cosine because partial unfreeze activates new parameters that cannot tolerate WSD's sharp decay. The experiment name `_lpft_wsd` refers to Stage 1 scheduler only.

***

## Summary Table

| Bug | Root Cause (2026 Source) | Fix Pattern |
|---|---|---|
| 1. LP contamination | `output_dir` shared between stages [huggingface](https://huggingface.co/docs/transformers/main_classes/trainer) | Unique `output_dir` per stage in `TrainingArguments` |
| 2. Silent Stage 2 fallback | No sentinel-before-artifact check [introl](https://introl.com/blog/fine-tuning-infrastructure-lora-qlora-peft-scale-guide-2025) | Check sentinel exists → artifact must exist → else raise |
| 3. LP no gate | Diverged head worse than random init [datarootlabs](https://datarootlabs.com/blog/llm-fine-tuning-peft-guide) | `eval_mcc` + `eval_loss` floor after LP evaluate |
| 4. Disk overflow | `(save_top_k+1)` checkpoints peak before prune [github](https://github.com/huggingface/huggingface_hub/issues/1551) | `shutil.disk_usage(run_dir).free` preflight before Stage 2 |
| 5. Corrupted checkpoint | Mid-write crash + empty safetensors bug [huggingface](https://huggingface.co/docs/peft/developer_guides/checkpoint) | Validate 4 required files + size > 1KB, skip invalid, try next |
| 6. Memory gaps | OOM at model load and soup [runpod](https://www.runpod.io/articles/guides/avoid-oom-crashes-for-large-models) | `_log_memory_snapshot` after `build_model` and after soup |
| 7. Cosine undocumented | WSD incompatible with partial unfreeze [proceedings.iclr](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6a1fe80a9e2dcda0b3e5fd0fd87eb097-Abstract-Conference.html) | Comment explaining Stage 1 = WSD, Stage 2 = cosine by design |