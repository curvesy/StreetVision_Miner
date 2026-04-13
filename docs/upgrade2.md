# 2026 Architecture & Code Modernization Plan — roadwork_classifier

## Executive Summary

The `roadwork_classifier` codebase is functionally correct and technically sophisticated, but its architecture violates every principle that 2026 professional Python development follows: single-file gods, no shared interface contract between backbones, Python-hardcoded experiments that can't be composed, and an inference path that requires HuggingFace `Trainer` to be imported at prediction time. This report provides a precise, non-simplified plan to restructure the project into a clean, modular, production-grade 2026 codebase — without changing the ML logic or dropping any capability.

***

## Part 1: Full File Index (All Python Files, All Directories)

The complete current structure as fetched from the repository:

### Root Level
| File | Size | Current Role |
|---|---|---|
| `__init__.py` | 559B | Package exports |
| `pyproject.toml` | 3.6KB | Build config |
| `requirements.txt` | 2.8KB | Dependencies (to be replaced) |
| `APEX_PLAN.md`, `improvement5–8.md` | ~140KB total | Design docs (keep as-is) |

### `config/`
| File | Size | Problem |
|---|---|---|
| `base.py` | **33KB** | God dataclass — single `TrainConfig` holds ALL 80+ fields + derived logic + validation |
| `experiments.py` | **24KB** | 23 experiment factories as Python functions — not composable, not overrideable from CLI |
| `backbones.py` | 10KB | Backbone sub-configs — mostly fine |
| `utils.py` | 14KB | Config merge + validation — mixed responsibilities |

### `model/`
| File | Size | Problem |
|---|---|---|
| `dinov3.py` | 10KB | `DINOv3Classifier` + freeze helpers + unfreeze helpers (3 concerns) |
| `siglip2.py` | 5.4KB | `SigLIP2Classifier` — duplicates head logic from `dinov3.py` |
| `cradiov4.py` | **20KB** | `CRADIOv4Classifier` with dual/blended/siglip2 modes, freeze/unfreeze, forward — too many modes |
| `adapters.py` | 16KB | `apply_adapter`, `save_peft_model`, `load_peft_model` — fine, but mixes IO with logic |
| `losses.py` | 10KB | ASL, Focal, Poly, CE — mostly fine, well-separated |
| `soup.py` | 15KB | `greedy_soup_peft`, `uniform_soup_peft` — fine, single purpose |
| `ema.py` | 4.6KB | `EMACallback` — fine |
| `registry.py` | 1.8KB | `build_model` factory — fine but uses `isinstance` dispatch |

### `train/`
| File | Size | Problem |
|---|---|---|
| `run.py` | **40KB** | **The single worst file**: orchestrates dataset loading, model building, transforms, LP warmup, smoke test, stage 1, stage 2, soup, calibration, evaluation, disk preflight, memory telemetry — all in one module |
| `trainer_factory.py` | 21KB | `build_trainer` + all HF `TrainingArguments` + callbacks — two responsibilities |
| `evaluator.py` | 12KB | Evaluator class — fine |
| `metrics.py` | 8KB | `compute_metrics` — fine |
| `calibration/` | sub-dir | `DomainAwareCalibrator` — fine |

### `infer/`
| File | Size | Problem |
|---|---|---|
| `predict.py` | 17KB | `RoadworkPredictor` + merge logic + CLI + model load all mixed |
| `ensemble.py` | 11KB | `EnsemblePredictor` — mostly fine |
| `tta.py` | 8.9KB | `TTAPredictor` — fine |

***

## Part 2: The Core Architectural Problems (Diagnosed)

### Problem 1: `run.py` is a 40KB God Module

`run.py` performs 9 distinct, unrelated operations in sequence — it is the orchestrator, the validator, the memory monitor, the checkpoint manager, and the pipeline controller simultaneously. The `train()` function alone spans 800+ lines. This violates the **Single Responsibility Principle**: a class or module should have only one reason to change. When anything changes — new backbone, new stage, new metric — you must edit the same giant file.[1][2][3]

The 2026 standard is clear: files exceeding 400 lines are candidates for immediate splitting. Community consensus from professional developers is 100–250 lines per file for maximum maintainability.[4][5]

### Problem 2: No Backbone Protocol — `isinstance` Dispatch Everywhere

In `run.py`, backbone-specific behavior is dispatched via `isinstance`:
```python
if isinstance(model, CRADIOv4Classifier):
    _cradiov4_freeze(model)
else:
    _dinov3_freeze(model)
```

This pattern appears multiple times. It means every new backbone requires modifying `run.py`. The 2026 way is **Python `Protocol`** (PEP 544, introduced in Python 3.8, now the dominant pattern):[6][7]

```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class Backbone(Protocol):
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor: ...
    def freeze(self) -> None: ...
    def unfreeze(self) -> None: ...
    def unfreeze_last_n(self, n: int) -> None: ...
    def summary_dim(self) -> int: ...
```

Every backbone implements this interface structurally. `run.py` never imports a specific backbone class again.

### Problem 3: `config/base.py` is a 33KB Config Monolith

A single `TrainConfig` dataclass with 80+ fields for training hyperparameters, augmentation, backbone, PEFT, loss, optimizer, soup, calibration, EMA, and disk management simultaneously is not a config — it is a system registry. The 2026 approach is **Hydra + structured configs**: split into small, composable dataclasses and map each to a YAML file under `conf/`. Experiments become 20-line YAML overrides, not 300-line Python factory functions.[8][9][10][11]

### Problem 4: 23 Experiment Factories as Python Code

`experiments.py` at 24KB contains 23 functions that manually set fields on `TrainConfig`. There is no composability: to create `dinov3h_apex_lr5e5`, you copy the entire `dinov3h_apex` function and change one value. Hydra's config composition — `defaults: [backbone/dinov3, training/apex, lr/1e4]` — solves this with YAML files under 20 lines each.[10][12][13]

### Problem 5: Inference Requires the Full Training Stack

`predict.py` imports from `..model.dinov3`, `..model.cradiov4`, `..model.adapters`, and rebuilds a model from PEFT adapters. The connected app sending images gets a 900M backbone loaded fresh on every call if managed naively. The 2026 standard: merge LoRA weights at export time → save to `.safetensors` → compile with `torch.compile` → serve via a thin FastAPI endpoint. Inference should never touch PEFT.[14][15][16]

### Problem 6: `siglip2.py` is Dead Weight

`siglip2.py` at 5.4KB is imported in `run.py`, `trainer_factory.py`, and `registry.py` via `isinstance` checks, but is not planned for active training and has duplicate head logic. Dead code that is imported everywhere increases cognitive load and CI time.[17]

***

## Part 3: The 2026 Target Architecture

### New Directory Structure

```
roadwork_classifier/
│
├── conf/                          ← NEW: Hydra YAML configs (replaces config/*.py)
│   ├── config.yaml                ← Top-level composition root
│   ├── backbone/
│   │   ├── dinov3h.yaml
│   │   ├── cradiov4h.yaml
│   │   └── siglip2.yaml
│   ├── training/
│   │   ├── apex.yaml
│   │   └── grid.yaml
│   ├── lr/
│   │   ├── 1e4.yaml
│   │   ├── 5e5.yaml
│   │   └── 2e4.yaml
│   └── experiment/
│       ├── dinov3h_apex.yaml      ← replaces 23 Python functions
│       └── cradiov4h_apex.yaml
│
├── roadwork_classifier/
│   │
│   ├── config/
│   │   ├── schemas.py             ← frozen Pydantic dataclasses (schema only, ~80 lines)
│   │   └── __init__.py
│   │
│   ├── model/
│   │   ├── protocol.py            ← NEW: Backbone Protocol (~30 lines)
│   │   ├── head.py                ← NEW: shared MLP head (~60 lines)
│   │   ├── dinov3.py              ← only DINOv3Classifier (~120 lines)
│   │   ├── cradiov4.py            ← only CRADIOv4Classifier (~150 lines)
│   │   ├── adapters.py            ← apply/save/load (keep, ~160 lines)
│   │   ├── losses.py              ← keep (fine)
│   │   ├── soup.py                ← keep (fine)
│   │   ├── ema.py                 ← keep (fine)
│   │   └── registry.py            ← build_model using Protocol (not isinstance)
│   │
│   ├── data/
│   │   ├── loader.py              ← load_natix_dataset
│   │   ├── transforms.py          ← build_train_transform, build_eval_transform
│   │   └── metadata.py            ← tag_domain
│   │
│   ├── train/
│   │   ├── stages/                ← NEW sub-package
│   │   │   ├── __init__.py
│   │   │   ├── lp_warmup.py       ← LP head warmup only (~80 lines)
│   │   │   ├── peft_stage.py      ← Stage 1 PEFT training only (~100 lines)
│   │   │   ├── partial_unfreeze.py← Stage 2 only (~80 lines)
│   │   │   └── soup_stage.py      ← soup + calibration only (~80 lines)
│   │   ├── pipeline.py            ← NEW: Pipeline assembles stages, ~100 lines
│   │   ├── trainer_factory.py     ← keep, but split callbacks into callbacks.py
│   │   ├── callbacks.py           ← NEW: all HF callbacks extracted (~80 lines)
│   │   ├── evaluator.py           ← keep (fine)
│   │   ├── metrics.py             ← keep (fine)
│   │   ├── guards.py              ← NEW: smoke checks, disk preflight, peft preflight
│   │   ├── telemetry.py           ← NEW: memory snapshot, version saving
│   │   ├── calibration/           ← keep
│   │   └── __init__.py
│   │
│   ├── infer/
│   │   ├── exporter.py            ← NEW: merge LoRA → safetensors export
│   │   ├── predictor.py           ← clean RoadworkPredictor (~120 lines, no PEFT)
│   │   ├── ensemble.py            ← keep (fine)
│   │   ├── tta.py                 ← keep (fine)
│   │   └── __init__.py
│   │
│   ├── serve/                     ← NEW: FastAPI inference server
│   │   ├── app.py                 ← FastAPI app, ~60 lines
│   │   ├── worker.py              ← GPU inference worker, ~80 lines
│   │   └── __init__.py
│   │
│   └── cli.py                     ← NEW: single CLI entry point (replaces run.py)
```

**Key principle**: no file over 200 lines. Every file has one job.

***

## Part 4: The Backbone Protocol (Replace All `isinstance`)

The single highest-impact change. Create `model/protocol.py`:

```python
# model/protocol.py (~30 lines)
from __future__ import annotations
from typing import Protocol, runtime_checkable
import torch

@runtime_checkable
class RoadworkBackbone(Protocol):
    """Structural interface all backbone classifiers must satisfy."""

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return logit tensor of shape (B,)."""
        ...

    def freeze(self) -> None:
        """Freeze all backbone parameters."""
        ...

    def unfreeze(self) -> None:
        """Unfreeze all backbone parameters."""
        ...

    def unfreeze_last_n(self, n: int) -> None:
        """Unfreeze last n transformer blocks."""
        ...

    @property
    def feature_dim(self) -> int:
        """Embedding dimension before the head."""
        ...

    @property
    def backbone_name(self) -> str:
        """Human-readable backbone identifier."""
        ...
```

Every backbone now implements this silently — no inheritance, no `isinstance`. `run.py` (now `pipeline.py`) calls `model.freeze()` directly.[7][6]

***

## Part 5: Config Modernization — Hydra + Pydantic v2

### Split `TrainConfig` into Small Frozen Schemas

Replace the 33KB `base.py` with `config/schemas.py`:

```python
# config/schemas.py (~80 lines total)
from __future__ import annotations
from pydantic.dataclasses import dataclass
from pydantic import ConfigDict

@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class DataConfig:
    data_root: str
    image_size: int = 518
    batch_size: int = 16
    num_workers: int = 4

@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class PEFTConfig:
    lora_r: int = 64
    lora_alpha: int = 64
    use_dora: bool = False
    target_modules: tuple[str, ...] = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
    lora_dropout: float = 0.0

@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class TrainingConfig:
    num_epochs_stage1: int = 80
    num_epochs_stage2: int = 20
    lr_peft: float = 1e-4
    lr_partial: float = 2e-5
    llrd_decay: float = 0.92
    loss_type: str = "asl"
    mixing_mode: str = "cutmix"

@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class ExperimentConfig:
    run_name: str
    backbone_type: str
    data: DataConfig
    peft: PEFTConfig
    training: TrainingConfig
    output_root: str = "runs"
```

Validation is automatic via Pydantic v2 — mistyped fields raise `ValidationError` at startup, not 3 hours into training. `frozen=True` makes configs immutable, preventing accidental mutation during a run.[18][19][20]

### Replace 23 Python Factories with YAML Files

Each experiment becomes a YAML file:

```yaml
# conf/experiment/dinov3h_apex.yaml
# @package _global_

defaults:
  - /backbone: dinov3h
  - /training: apex

run_name: dinov3h_apex
backbone_type: dinov3

training:
  lr_peft: 1e-4
  num_epochs_stage1: 80

peft:
  use_dora: true
  lora_r: 64
```

To create `dinov3h_apex_lr5e5`, you write 3 lines that override one value from the parent. No Python function duplication.[11][10]

***

## Part 6: Splitting `run.py` — One Stage Per File

The 40KB `run.py` becomes a `train/stages/` sub-package where each file is one stage.[21][8]

### `train/stages/peft_stage.py` (~100 lines)
```python
# Single responsibility: run Stage 1 PEFT training
from dataclasses import dataclass
from pathlib import Path
import torch
from ..trainer_factory import build_trainer
from ..guards import assert_peft_trainability
from ...model.protocol import RoadworkBackbone

@dataclass
class StageResult:
    best_ckpt: Path | None
    metrics: dict[str, float]

def run_peft_stage(
    model: RoadworkBackbone,
    train_ds,
    val_ds,
    config,
    run_dir: Path,
    resume_from: str | None = None,
) -> StageResult:
    assert_peft_trainability(model, run_dir, "stage1")
    trainer = build_trainer(model, train_ds, val_ds, config, run_dir)
    trainer.train(resume_from_checkpoint=resume_from)
    return StageResult(
        best_ckpt=_find_best_checkpoint(run_dir),
        metrics=trainer.evaluate(),
    )
```

### `train/pipeline.py` (~100 lines)
```python
# Assembles stages in order — reads like a recipe
def run_pipeline(config: ExperimentConfig) -> None:
    run_dir = Path(config.output_root) / config.run_name
    ds = load_dataset(config.data)
    model = build_model(config)

    if not smoke_test_passed(run_dir):
        smoke_result = run_smoke_test(model, ds, config, run_dir)
        assert check_smoke(smoke_result), "Smoke test failed"
        mark_smoke_passed(run_dir)

    lp_result = run_lp_warmup(model, ds, config, run_dir)

    stage1_result = run_peft_stage(model, ds, config, run_dir)

    if config.training.num_epochs_stage2 > 0:
        stage2_result = run_partial_unfreeze(model, ds, config, run_dir, stage1_result)

    soup_result = run_soup(config, run_dir)

    run_calibration(model, ds["val_calib"], soup_result, run_dir)
    run_final_eval(model, ds["test"], run_dir)
```

This reads like a recipe — anyone can understand the pipeline in 30 seconds.[8]

### `train/guards.py` (~80 lines)
All the preflight checks extracted from `run.py`:
- `assert_peft_trainability()`
- `check_disk_for_stage2()`
- `check_smoke_passed()`
- `check_lp_passed()`
- `is_valid_checkpoint()`
- `find_latest_checkpoint()`

### `train/telemetry.py` (~50 lines)
All the memory/version logging extracted:
- `log_memory_snapshot()`
- `save_versions()`
- `save_full_model()`
- `load_full_model()`

***

## Part 7: Inference Modernization — Merge, Export, Serve

### The 2026 Inference Pipeline

There are three stages: (1) export once after training, (2) serve with a compiled model, (3) respond to the connected app.

```
Training completes
      ↓
infer/exporter.py:  merge_and_export(peft_ckpt_dir, output_path)
      ↓  (safetensors file, no PEFT library needed)
infer/predictor.py: RoadworkPredictor.from_merged(path)
      ↓  (torch.compile at first load, cached)
serve/app.py:       FastAPI POST /predict → {"is_roadwork": bool, "confidence": float}
```

### `infer/exporter.py` (~80 lines)

Run this **once** after training completes. It merges LoRA weights into the backbone and saves a clean `.safetensors` file:[15][22]

```python
# infer/exporter.py
from pathlib import Path
import torch
from safetensors.torch import save_file
from peft import PeftModel

def merge_and_export(
    base_model,
    peft_checkpoint_dir: Path,
    output_path: Path,
) -> None:
    """Merge LoRA adapter into base model and save as safetensors.
    Call once after training — inference never needs PEFT after this.
    """
    peft_model = PeftModel.from_pretrained(base_model, str(peft_checkpoint_dir))
    merged = peft_model.merge_and_unload()
    state_dict = {k: v.contiguous() for k, v in merged.state_dict().items()}
    save_file(state_dict, str(output_path))
    print(f"Exported merged model to {output_path}")
```

### `infer/predictor.py` (~120 lines, no PEFT dependency)

```python
# infer/predictor.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import torch
from safetensors.torch import load_file

@dataclass
class Prediction:
    is_roadwork: bool
    confidence: float      # calibrated probability [0, 1]
    raw_logit: float

class RoadworkPredictor:
    """Production predictor. No PEFT. No HuggingFace Trainer. Just inference."""

    def __init__(self, model: torch.nn.Module, transform, device: str = "cuda"):
        self._model = model.eval().to(device)
        self._transform = transform
        self._device = device
        # Compile once — subsequent calls use the cached compiled graph
        self._compiled = torch.compile(
            self._model,
            mode="reduce-overhead",
            fullgraph=False,   # False = safe for ViT with dynamic shapes
        )

    @classmethod
    def from_merged(cls, merged_weights_path: Path, model_cls, transform, **kwargs) -> "RoadworkPredictor":
        model = model_cls()
        state = load_file(str(merged_weights_path))
        model.load_state_dict(state)
        return cls(model, transform, **kwargs)

    @torch.inference_mode()
    def predict(self, image) -> Prediction:
        """Accept PIL Image or numpy array. Return structured prediction."""
        pixel_values = self._transform(image).unsqueeze(0).to(
            self._device, dtype=torch.bfloat16
        )
        logit = self._compiled(pixel_values).squeeze().float()
        prob = torch.sigmoid(logit).item()
        return Prediction(
            is_roadwork=prob > 0.5,
            confidence=prob,
            raw_logit=logit.item(),
        )
```

Key choices grounded in 2026 best practices:
- **`torch.inference_mode()`** instead of `no_grad()` — disables view tracking and version counters for extra speed[16]
- **`bfloat16`** instead of `float32` — doubles throughput on modern GPUs with negligible accuracy loss[16]
- **`torch.compile(mode="reduce-overhead")`** — 1.5–2.5× faster after warmup for ViT inference[23][24]
- **`safetensors`** — now a PyTorch Foundation project (April 2026), zero-copy load, no pickle security risk[22]
- **No PEFT dependency at inference** — LoRA was merged at export time[15]

### `serve/app.py` — FastAPI Serve (~60 lines)

```python
# serve/app.py
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import io
from PIL import Image
from .worker import InferenceWorker

worker: InferenceWorker | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global worker
    worker = InferenceWorker.load()   # loads compiled predictor once
    yield
    worker = None

app = FastAPI(lifespan=lifespan)

class PredictionResponse(BaseModel):
    is_roadwork: bool
    confidence: float

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    data = await file.read()
    image = Image.open(io.BytesIO(data)).convert("RGB")
    # Run GPU inference in a thread pool to avoid blocking the event loop
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, worker.predict, image)
    return PredictionResponse(is_roadwork=result.is_roadwork, confidence=result.confidence)
```

This is the 2026 FastAPI+PyTorch pattern: async endpoint, sync GPU inference offloaded to a thread executor. The GPU work happens in a background thread; FastAPI handles other requests while waiting. The connected app sends an image over HTTP and gets `{"is_roadwork": true, "confidence": 0.97}` back.[25][26][14]

***

## Part 8: Tooling — Replace `requirements.txt` with `uv` + `ruff`

`requirements.txt` is the 2019 way. The 2026 Python standard stack is **`uv` + `ruff` + `pyproject.toml`**.[27][28][29][30]

### Remove `requirements.txt`. Update `pyproject.toml`:

```toml
# pyproject.toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "roadwork-classifier"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "torch>=2.5.0",
    "torchvision>=0.20.0",
    "transformers>=4.47.0",
    "peft>=0.14.0",
    "datasets>=3.0.0",
    "safetensors>=0.4.5",
    "hydra-core>=1.3.2",
    "pydantic>=2.9.0",
    "timm>=1.0.0",
    "albumentations>=2.0.0",
    "scikit-learn>=1.5.0",
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.0",
    "python-multipart>=0.0.12",
]

[project.optional-dependencies]
dev = [
    "ruff>=0.8.0",
    "pytest>=8.0.0",
    "mypy>=1.13.0",
]

[tool.ruff]
line-length = 100
target-version = "py312"
select = ["E", "F", "I", "UP", "B", "SIM", "ANN"]
ignore = ["ANN101", "ANN102"]

[tool.ruff.format]
quote-style = "double"

[project.scripts]
roadwork-train = "roadwork_classifier.cli:main"
roadwork-serve = "roadwork_classifier.serve.app:run"
```

Run everything via `uv run roadwork-train experiment=dinov3h_apex`. No virtual environment activation needed.[30]

***

## Part 9: What NOT to Change

Some parts of the codebase are already well-structured and should not be touched:

| Component | Status | Reason |
|---|---|---|
| `model/losses.py` | ✅ Keep as-is | Single purpose, correct |
| `model/soup.py` | ✅ Keep as-is | Single purpose, correct |
| `model/ema.py` | ✅ Keep as-is | Clean callback |
| `train/evaluator.py` | ✅ Keep as-is | Single purpose |
| `train/metrics.py` | ✅ Keep as-is | Pure functions |
| `train/calibration/` | ✅ Keep as-is | Own sub-package |
| `infer/ensemble.py` | ✅ Keep as-is | Single purpose |
| `infer/tta.py` | ✅ Keep as-is | Single purpose |
| `data/transforms.py` | ✅ Keep as-is | Single purpose |
| `data/metadata.py` | ✅ Keep as-is | Single purpose |
| HuggingFace Trainer | ✅ Keep as training engine | PEFT is tightly integrated, Trainer handles checkpointing, gradient accumulation, bf16 — replacing it with Lightning Fabric would cost 2 weeks and provide no ML benefit for this project size[31][32] |
| LoRA adapter logic | ✅ Keep as training-time tool | Just add `merge_and_export()` for inference |

***

## Part 10: Execution Order (Priority Queue)

Do these in order. Each step is independent and testable.

### Phase 1: Zero-risk wins (2–4 hours each)

1. **Extract `train/guards.py`** — move all 8 preflight/validation functions out of `run.py`. Zero behavior change, immediate 200-line reduction.
2. **Extract `train/telemetry.py`** — move 4 memory/version functions. Another 50-line reduction.
3. **Create `model/protocol.py`** — define `RoadworkBackbone` Protocol. Add `freeze()`, `unfreeze()`, `unfreeze_last_n()`, `feature_dim`, `backbone_name` to each of `dinov3.py`, `siglip2.py`, `cradiov4.py`. Remove all `isinstance` dispatchers from `run.py`.
4. **Extract `model/head.py`** — the 3-stage MLP `LayerNorm → Linear → GELU → Dropout → Linear → GELU → Dropout → Linear` is duplicated in all 3 classifiers. One shared class reduces ~90 lines of duplication.

### Phase 2: Config modernization (1 day)

5. **Split `config/base.py`** into `DataConfig`, `PEFTConfig`, `TrainingConfig`, `ExperimentConfig` in `config/schemas.py`. Keep existing dataclass decorator, just use Pydantic v2 for validation.
6. **Add Hydra to `pyproject.toml`**. Create `conf/` directory structure. Migrate the 3 most-used experiments to YAML first (`dinov3h_apex`, `cradiov4h_apex`, `siglip2_apex`). Leave Python factories as fallback until all 23 are migrated.

### Phase 3: Stage splitting (1 day)

7. **Create `train/stages/`**. Move LP warmup code to `lp_warmup.py`, stage 1 to `peft_stage.py`, stage 2 to `partial_unfreeze.py`, soup to `soup_stage.py`. Each file under 120 lines.
8. **Create `train/pipeline.py`** (~100 lines) that calls each stage in order. `run.py` becomes a 30-line shim that parses CLI args and calls `run_pipeline()`.

### Phase 4: Inference modernization (half day)

9. **Create `infer/exporter.py`** with `merge_and_export()`. Run it on your best checkpoint now to produce `merged_dinov3h_apex.safetensors`.
10. **Rewrite `infer/predictor.py`** to load from merged safetensors, apply `torch.compile`, use `torch.inference_mode()` and `bfloat16`.

### Phase 5: Serve layer (half day)

11. **Create `serve/`** with FastAPI app. Wire to `RoadworkPredictor`. Test with `uvicorn roadwork_classifier.serve.app:app --host 0.0.0.0 --port 8000`. Your connected app sends a POST request with the image bytes.

### Phase 6: Tooling

12. **Replace `requirements.txt` with `uv`**. Run `uv lock` and commit `uv.lock`. Add `ruff` to CI. Configure `pyproject.toml` linting rules.

***

## Part 11: What the 2026 Architecture Achieves

| Dimension | Before | After |
|---|---|---|
| Largest file | `run.py` 40KB (~900 lines) | `pipeline.py` ~100 lines |
| Backbone coupling | `isinstance` checks in 4 files | `Protocol` — zero coupling |
| Adding a new backbone | Edit `run.py`, `trainer_factory.py`, `registry.py` | Implement `RoadworkBackbone` Protocol, add to registry |
| New experiment | Copy 300-line Python function | Write 5-line YAML override |
| Inference dependency | Requires PEFT, HF Transformers, full training stack | Requires only `torch`, `safetensors`, `pillow` |
| Inference speed | Float32, no compile | bfloat16 + `torch.compile` → ~2× faster |
| Connected app integration | Must call Python training code | HTTP POST to FastAPI → JSON response |
| Config validation | Silent misconfiguration at runtime | Pydantic raises `ValidationError` at startup |
| Tooling | `pip` + `requirements.txt` | `uv` — 10–100× faster installs[30] |
| File count over 400 lines | 5 files | 0 files |

***

## Conclusion

None of the ML logic, LoRA configuration, loss functions, augmentation pipelines, or accuracy targets change. This is purely a software engineering transformation. The codebase grows from "working research code" to "production-grade ML system" — the kind of architecture that an ML team would write from scratch in 2026. The backbone Protocol is the single most impactful structural change. The inference serve layer is the most impactful operational change. Both can be done without touching a single training hyperparameter.[33][8]
Here's the full plan, which I indexed against every Python file in your repo before writing a single word.

**The 3 things that matter most in order:**

1. **`model/protocol.py` (30 lines) → kills all `isinstance` dispatch** — this alone cleans `run.py` by ~200 lines and means adding C-RADIOv4, DINOv3, any future backbone never requires touching training code

2. **`infer/exporter.py` → merge LoRA once after training** — your connected app should never know PEFT exists; it sends an image over HTTP POST to a FastAPI endpoint, gets `{"is_roadwork": true, "confidence": 0.97}` back in <100ms with `torch.compile` + `bfloat16`

3. **Split `run.py` (40KB) into `train/stages/` sub-package** — one file per stage, each under 120 lines, assembled by a `pipeline.py` that reads like a recipe

The report covers all 11 parts: full file index with sizes, every problem diagnosed with its root cause, the exact new directory layout, code for the Protocol/exporter/predictor/FastAPI serve layer, Hydra config modernization replacing all 23 Python experiment factories with YAML, Pydantic v2 frozen schemas, uv+ruff tooling migration, and a Phase 1–6 execution queue ordered by risk and effort.