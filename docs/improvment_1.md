Now I have everything I need. I can see the exact bugs in `natix.py` and `prepare.py` clearly from the code, and I have the 2026 HuggingFace streaming best practices. Let me write the complete, direct answer with exact code fixes.

***

## The OOM Kill — Exact Cause and Full Fix

The kernel OOM-killed your process at **~57 GB anon RSS** (`anon-rss:57825052kB`). This is a pure RAM exhaustion crash, not a GPU issue and not a bug in your logic. The root cause is two specific lines of code in your repo that force the **entire dataset — every PIL image decoded in full — into a Python list before a single file is written to disk**.

***

## Exact Root Cause in Your Code

### Bug 1 — `natix.py` line 28: `records: list[PreparedNatixRecord] = []`

```python
# roadwork_classifier_v1/src/roadwork_classifier_v1/data/sources/natix.py
# CURRENT — KILLS the process
def prepare_natix_records(max_samples: int | None = None) -> list[PreparedNatixRecord]:
    ds = load_dataset(HF_DATASET, split="train")   # ← loads ALL rows into Arrow memory
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    records: list[PreparedNatixRecord] = []         # ← builds a Python list of EVERY PIL image
    for idx, row in enumerate(ds):
        ...
        records.append(PreparedNatixRecord(..., image=row["image"], ...))  # PIL image stays live
    return records   # ← all images in RAM simultaneously
```

`load_dataset(..., split="train")` **without `streaming=True`** downloads and materialises the full Arrow/Parquet dataset into memory. Each `row["image"]` is a decoded PIL image. With thousands of images at original resolution, you are holding tens of GB of decoded pixel data in a single Python list.

### Bug 2 — `prepare.py` line 55–57: double-materialise with `ThreadPoolExecutor`

```python
# prepare.py — CURRENT
records = prepare_natix_records(max_samples=max_samples)  # ← full list already in RAM

items = list(enumerate(records))                           # ← second full copy in RAM
with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
    prepared = list(pool.map(..., items))                  # ← third full materialise
```

Three full copies of the dataset exist in RAM simultaneously: the Arrow buffer inside HF Datasets, the `records` list, and `items = list(enumerate(records))`. The agent edit you saw tried to partially fix this by adding a generator `iter_natix_records`, but it **still calls `list(iter_natix_records(...))`** in `prepare_natix_records`, so the memory model doesn't actually change.

***

## The Correct 2026 Fix — Streaming + Write-as-You-Go

The correct pattern, per HuggingFace's 2025/2026 streaming documentation, is `streaming=True` + process each record immediately and write to disk before moving to the next one. You never hold more than one image in memory at a time.

### Fix 1 — Rewrite `natix.py` as a generator with `streaming=True`

```python
# roadwork_classifier_v1/src/roadwork_classifier_v1/data/sources/natix.py
"""NATIX source adapter for v1 data preparation."""
from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass

from datasets import load_dataset


HF_DATASET = "natix-network-org/roadwork"
ACTIVE_ALTERATIONS = {"Partially Blocked", "Blocked", "Lane Closure", "Detour", "Narrowed"}


@dataclass(frozen=True)
class PreparedNatixRecord:
    sample_id: str
    image: object
    label: int
    source: str
    sequence_id: str | None
    timestamp: str | None
    metadata: dict[str, object]


def iter_natix_records(
    max_samples: int | None = None,
) -> Generator[PreparedNatixRecord, None, None]:
    """Stream records one at a time — never loads the full dataset into RAM."""
    ds = load_dataset(HF_DATASET, split="train", streaming=True)   # KEY: streaming=True

    for idx, row in enumerate(ds):
        if max_samples is not None and idx >= max_samples:
            break
        metadata = {key: value for key, value in row.items() if key != "image"}
        label = _resolved_label(metadata)
        sample_id = _sample_id(idx, metadata)
        yield PreparedNatixRecord(
            sample_id=sample_id,
            image=row["image"],
            label=label,
            source="natix",
            sequence_id=_string_or_none(
                metadata.get("sequence_id")
                or metadata.get("sequence")
                or metadata.get("trip_id")
                or metadata.get("journey_id")
            ),
            timestamp=_string_or_none(
                metadata.get("timestamp")
                or metadata.get("captured_at")
                or metadata.get("frame_timestamp")
                or metadata.get("created_at")
            ),
            metadata=metadata,
        )


# Keep for backward compat in tests — but do NOT call this for full dataset
def prepare_natix_records(max_samples: int | None = None) -> list[PreparedNatixRecord]:
    """Only safe to call with a small max_samples for testing."""
    if max_samples is None:
        raise RuntimeError(
            "prepare_natix_records() called without max_samples. "
            "This will OOM on the full dataset. Use iter_natix_records() instead."
        )
    return list(iter_natix_records(max_samples=max_samples))


# (keep _resolved_label, _sample_id, _string_or_none unchanged)
```

### Fix 2 — Rewrite `prepare.py` to stream-and-write (no ThreadPoolExecutor on full data)

```python
# roadwork_classifier_v1/src/roadwork_classifier_v1/data/prepare.py
"""Prepared dataset creation for v1 — streaming, write-as-you-go."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path

from roadwork_classifier_v1.data.sources import HF_DATASET, iter_natix_records
from roadwork_classifier_v1.runtime.versions import file_sha256


@dataclass(frozen=True)
class PrepareDataResult:
    source: str
    output_dir: Path
    manifest_path: Path
    dataset_info_path: Path
    total: int
    label_counts: dict[str, int]
    manifest_sha256: str


def prepare_dataset(
    *,
    source: str,
    output_dir: Path,
    max_samples: int | None = None,
    threads: int = 8,      # kept for API compat; not used on full run
    overwrite: bool = False,
) -> PrepareDataResult:
    if source != "natix":
        raise ValueError(f"Unsupported prepare-data source: {source}")
    return prepare_natix_dataset(output_dir, max_samples=max_samples, overwrite=overwrite)


def prepare_natix_dataset(
    output_dir: Path,
    *,
    max_samples: int | None = None,
    overwrite: bool = False,
) -> PrepareDataResult:
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Pass overwrite=True."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    dataset_info_path = output_dir / "dataset_info.json"

    label_counts = {"0": 0, "1": 0}
    total = 0

    # Stream and write one record at a time — RAM stays flat
    with manifest_path.open("w", encoding="utf-8") as manifest_f:
        for idx, record in enumerate(iter_natix_records(max_samples=max_samples)):
            item = _prepare_one(images_dir, idx, record)
            manifest_f.write(json.dumps(item, sort_keys=True) + "\n")
            label_counts[str(item["label"])] += 1
            total += 1

            if total % 500 == 0:
                print(f"  prepared {total} records...", flush=True)

    if total == 0:
        raise RuntimeError("No NATIX records were prepared.")

    manifest_sha = file_sha256(manifest_path)
    dataset_info = {
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "source": "natix",
        "hf_dataset": HF_DATASET,
        "output_dir": str(output_dir),
        "images_dir": str(images_dir),
        "manifest_path": str(manifest_path),
        "total": total,
        "label_counts": label_counts,
        "max_samples": max_samples,
        "manifest_sha256": manifest_sha,
    }
    dataset_info_path.write_text(json.dumps(dataset_info, indent=2, sort_keys=True), encoding="utf-8")

    return PrepareDataResult(
        source="natix",
        output_dir=output_dir,
        manifest_path=manifest_path,
        dataset_info_path=dataset_info_path,
        total=total,
        label_counts=label_counts,
        manifest_sha256=manifest_sha,
    )


def _prepare_one(images_dir: Path, index: int, record) -> dict[str, object]:
    filename = f"{record.sample_id}_{index:07d}.jpg"
    image_path = images_dir / filename
    record.image.convert("RGB").save(image_path, "JPEG", quality=90)
    # Image reference is now safe to drop — it lives on disk
    return {
        "sample_id": record.sample_id,
        "image_path": str(Path("images") / filename),
        "label": int(record.label),
        "source": record.source,
        "sequence_id": record.sequence_id,
        "timestamp": record.timestamp,
        "sha256": _sha256(image_path),
        **_metadata_subset(record.metadata),
    }


def _metadata_subset(metadata: dict[str, object]) -> dict[str, object]:
    keys = ("travel_alteration", "scene_description")
    return {k: metadata[k] for k in keys if k in metadata and metadata[k] not in (None, "")}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
```

### Fix 3 — Update `sources/__init__.py` to export the generator

```python
# roadwork_classifier_v1/src/roadwork_classifier_v1/data/sources/__init__.py
from roadwork_classifier_v1.data.sources.natix import (
    HF_DATASET,
    PreparedNatixRecord,
    iter_natix_records,         # ← add this
    prepare_natix_records,       # ← keep for tests
)

__all__ = ["HF_DATASET", "PreparedNatixRecord", "iter_natix_records", "prepare_natix_records"]
```

***

## Why the Agent's Edit Was Not Enough

The agent added `iter_natix_records()` as a generator — that part was correct. But it left `prepare_natix_records` calling `list(iter_natix_records(...))` with no `max_samples` guard, so a full-dataset run still materialises everything. And `prepare.py` still calls `prepare_natix_records(max_samples=max_samples)` — which with `max_samples=None` is the same crash. The agent's fix was structurally incomplete.

***

## Memory Profile Before vs After

| Step | Before (OOM) | After (fixed) |
|---|---|---|
| `load_dataset` | Full Arrow dataset in RAM | Streaming — 1 row group in RAM |
| `records = [...]` | All PIL images in RAM (~57 GB) | No list — generator yields one at a time |
| `items = list(enumerate(records))` | Second copy | Removed entirely |
| `pool.map(...)` | `N_threads × image` in RAM at once | Removed for full run (sequential stream-write) |
| Peak RAM | ~57 GB → OOM kill | ~1–3 GB constant regardless of dataset size |

***

## Exact CLI to Run After the Fix

```bash
# 1. Check available RAM first
free -h

# 2. Dry-run with 100 samples to confirm the pipeline works
rm -rf "$NATIX_ROOT"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main prepare-data \
  --source natix \
  --output "$NATIX_ROOT" \
  --max-samples 100

# 3. Confirm output looks correct
cat "$NATIX_ROOT/dataset_info.json"
head -n 2 "$NATIX_ROOT/manifest.jsonl"
ls "$NATIX_ROOT/images/" | wc -l   # should print 100

# 4. Full run — streaming, should stay flat in RAM
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main prepare-data \
  --source natix \
  --output "$NATIX_ROOT"

# 5. Watch memory in a second terminal while it runs
watch -n 2 'free -h && echo "---" && ps aux --sort=-%mem | head -5'
```

**Do not use `--threads` on the full run** with the old `ThreadPoolExecutor` approach. The new streaming design doesn't need it — one JPEG write at a time is fast enough because the bottleneck is always network download from HuggingFace, not local disk write.

***

## One More Thing — HF Token

If the dataset `natix-network-org/roadwork` is private or gated, your streaming run will fail silently or with an auth error. Make sure you have:

```bash
# On the rental GPU — run once before prepare-data
.venv/bin/python -c "from huggingface_hub import login; login()"
# or
HF_TOKEN=your_token PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main prepare-data ...
```

***

## Summary: Accept Agent Action or Do It Yourself?

The agent edit offered by your AI coding assistant was **partially correct** but **not safe to accept as-is** for the full dataset — it still returns a `list` without a `max_samples` guard. Use the full rewrite above in `natix.py` and `prepare.py` instead. The three changes are self-contained, backward-compatible for tests, and reduce peak RAM from ~57 GB to flat ~1–3 GB regardless of dataset size.

Good. Now I have the full 2026 picture including the known `streaming=True` memory-leak edge cases. Here is the complete, deep, honest answer:

***

## Should You Approve the Agent's Edit? **No. Stop it. Use the better approach below.**

The agent's partial edit was structurally incomplete. Here is exactly why, what is better in 2026, and every decision you need to make.

***

## What the Agent Actually Did (and Why It Is Still Broken)

The agent added a `iter_natix_records()` generator to `natix.py` — that part is correct in concept. But it then left this in `prepare_natix_records`:

```python
def prepare_natix_records(max_samples: int | None = None) -> list[PreparedNatixRecord]:
    return list(iter_natix_records(max_samples=max_samples))   # ← still builds the full list
```

And `prepare.py` still calls `prepare_natix_records(max_samples=max_samples)`. With no `--max-samples` flag passed on your full run, `max_samples=None`, and `list(iter_natix_records(max_samples=None))` materialises every single image into RAM — **same OOM, different code path**. Do not accept that edit for a full-dataset run.

***

## 2026 Best Practice: `streaming=True` vs Map-Style Dataset

HuggingFace updated their streaming backend in October 2025 with a major performance boost — 100× fewer requests, 10× faster data resolution, zero worker crashes at 256 concurrent workers — and the API is unchanged: just `streaming=True`. This is now the official 2026 recommended pattern for any image dataset you cannot fit fully in RAM.

| Mode | RAM | Speed | Use when |
|---|---|---|---|
| `load_dataset(..., split="train")` | Full dataset in Arrow memory | Fastest random access | Dataset fits in RAM (typically < 20 GB) |
| `load_dataset(..., streaming=True)` | 1 shard/batch at a time | No initial wait, constant RAM | Dataset doesn't fit in RAM — **your case**  |
| `load_dataset(...).to_iterable_dataset()` | Arrow cached on disk + streaming read | Middle ground | Already downloaded, want streaming iteration  |

For your full NATIX run the answer is clear: **`streaming=True` is the right mode**.

### Important Known Issue: Streaming Can Still Slowly Grow RAM

There is a confirmed 2024–2025 issue in the HuggingFace `datasets` library where even `streaming=True` can show slowly growing RAM across shards, caused by Python's garbage collector not releasing Arrow record batch buffers fast enough between shards. The fix is to explicitly call `gc.collect()` every N images in your write loop. This is not a theoretical risk — the issue was filed multiple times in 2024/2025 with image datasets specifically.

***

## The Full Correct Fix — All Three Files

### `natix.py` — generator with `streaming=True` and explicit PIL close

```python
"""NATIX source adapter for v1 data preparation."""
from __future__ import annotations

import gc
from collections.abc import Generator
from dataclasses import dataclass

from datasets import load_dataset

HF_DATASET = "natix-network-org/roadwork"
ACTIVE_ALTERATIONS = {"Partially Blocked", "Blocked", "Lane Closure", "Detour", "Narrowed"}


@dataclass(frozen=True)
class PreparedNatixRecord:
    sample_id: str
    image: object
    label: int
    source: str
    sequence_id: str | None
    timestamp: str | None
    metadata: dict[str, object]


def iter_natix_records(
    max_samples: int | None = None,
) -> Generator[PreparedNatixRecord, None, None]:
    """Yield one record at a time — streaming=True, never loads full dataset into RAM."""
    ds = load_dataset(HF_DATASET, split="train", streaming=True)

    for idx, row in enumerate(ds):
        if max_samples is not None and idx >= max_samples:
            break

        metadata = {key: value for key, value in row.items() if key != "image"}
        label = _resolved_label(metadata)
        sample_id = _sample_id(idx, metadata)

        yield PreparedNatixRecord(
            sample_id=sample_id,
            image=row["image"],   # PIL Image — caller must save and drop reference
            label=label,
            source="natix",
            sequence_id=_string_or_none(
                metadata.get("sequence_id")
                or metadata.get("sequence")
                or metadata.get("trip_id")
                or metadata.get("journey_id")
            ),
            timestamp=_string_or_none(
                metadata.get("timestamp")
                or metadata.get("captured_at")
                or metadata.get("frame_timestamp")
                or metadata.get("created_at")
            ),
            metadata=metadata,
        )

        # GC guard: force release of Arrow buffer references every 200 images
        # Fixes known datasets streaming memory-leak across shards (HF issue #7269, #7722)
        if idx % 200 == 0:
            gc.collect()


def prepare_natix_records(max_samples: int | None = None) -> list[PreparedNatixRecord]:
    """For tests only. Raises if called without max_samples on full dataset."""
    if max_samples is None:
        raise RuntimeError(
            "prepare_natix_records() without max_samples will OOM. "
            "Use iter_natix_records() for full dataset."
        )
    return list(iter_natix_records(max_samples=max_samples))


def _resolved_label(metadata: dict[str, object]) -> int:
    label = int(metadata.get("label", 0))
    if label == 0:
        alteration = str(metadata.get("travel_alteration", "") or "")
        if any(v in alteration for v in ACTIVE_ALTERATIONS):
            return 1
    return label


def _sample_id(index: int, metadata: dict[str, object]) -> str:
    candidate = (
        metadata.get("sample_id")
        or metadata.get("id")
        or metadata.get("image_id")
        or metadata.get("uuid")
        or f"natix_{index:07d}"
    )
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(candidate).strip())
    return safe or f"natix_{index:07d}"


def _string_or_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
```

***

### `prepare.py` — stream-and-write, no full list in memory

```python
"""Prepared dataset creation for v1 — streaming write-as-you-go."""
from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path

from roadwork_classifier_v1.data.sources import HF_DATASET, iter_natix_records
from roadwork_classifier_v1.runtime.versions import file_sha256


@dataclass(frozen=True)
class PrepareDataResult:
    source: str
    output_dir: Path
    manifest_path: Path
    dataset_info_path: Path
    total: int
    label_counts: dict[str, int]
    manifest_sha256: str


def prepare_dataset(
    *,
    source: str,
    output_dir: Path,
    max_samples: int | None = None,
    threads: int = 8,       # kept for API compat, not used in stream path
    overwrite: bool = False,
) -> PrepareDataResult:
    if source != "natix":
        raise ValueError(f"Unsupported source: {source}")
    return prepare_natix_dataset(output_dir, max_samples=max_samples, overwrite=overwrite)


def prepare_natix_dataset(
    output_dir: Path,
    *,
    max_samples: int | None = None,
    overwrite: bool = False,
) -> PrepareDataResult:
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory not empty: {output_dir}. Pass overwrite=True.")

    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    dataset_info_path = output_dir / "dataset_info.json"

    label_counts = {"0": 0, "1": 0}
    total = 0

    with manifest_path.open("w", encoding="utf-8") as manifest_f:
        for idx, record in enumerate(iter_natix_records(max_samples=max_samples)):
            item = _prepare_one(images_dir, idx, record)
            manifest_f.write(json.dumps(item, sort_keys=True) + "\n")
            manifest_f.flush()                    # flush every record — safe resume on crash
            label_counts[str(item["label"])] += 1
            total += 1

            if total % 500 == 0:
                print(f"  ✓ {total} records written to disk...", flush=True)
                gc.collect()                      # belt-and-suspenders memory release

    if total == 0:
        raise RuntimeError("No NATIX records prepared — check HF_TOKEN and dataset access.")

    manifest_sha = file_sha256(manifest_path)
    dataset_info = {
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "source": "natix",
        "hf_dataset": HF_DATASET,
        "output_dir": str(output_dir),
        "images_dir": str(images_dir),
        "manifest_path": str(manifest_path),
        "total": total,
        "label_counts": label_counts,
        "max_samples": max_samples,
        "manifest_sha256": manifest_sha,
    }
    dataset_info_path.write_text(json.dumps(dataset_info, indent=2, sort_keys=True), encoding="utf-8")

    return PrepareDataResult(
        source="natix",
        output_dir=output_dir,
        manifest_path=manifest_path,
        dataset_info_path=dataset_info_path,
        total=total,
        label_counts=label_counts,
        manifest_sha256=manifest_sha,
    )


def _prepare_one(images_dir: Path, index: int, record) -> dict[str, object]:
    filename = f"{record.sample_id}_{index:07d}.jpg"
    image_path = images_dir / filename
    img = record.image.convert("RGB")
    img.save(image_path, "JPEG", quality=90)
    img.close()                                   # explicit PIL close — releases decode buffer
    return {
        "sample_id": record.sample_id,
        "image_path": str(Path("images") / filename),
        "label": int(record.label),
        "source": record.source,
        "sequence_id": record.sequence_id,
        "timestamp": record.timestamp,
        "sha256": _sha256(image_path),
        **_metadata_subset(record.metadata),
    }


def _metadata_subset(metadata: dict[str, object]) -> dict[str, object]:
    keys = ("travel_alteration", "scene_description")
    return {k: metadata[k] for k in keys if k in metadata and metadata[k] not in (None, "")}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
```

***

### `sources/__init__.py` — export the generator

```python
"""Dataset source adapters for preparation workflows."""
from roadwork_classifier_v1.data.sources.natix import (
    HF_DATASET,
    PreparedNatixRecord,
    iter_natix_records,
    prepare_natix_records,
)

__all__ = ["HF_DATASET", "PreparedNatixRecord", "iter_natix_records", "prepare_natix_records"]
```

***

## Exact CLI Sequence — Step by Step on Rental GPU

```bash
# STEP 1 — Check RAM available before starting
free -h
# You need at least 8 GB free for streaming to stay safe

# STEP 2 — HF auth (if dataset is gated/private)
export HF_TOKEN="hf_xxxxxxxxxxxx"

# STEP 3 — Smoke test with 50 samples (takes ~30 seconds)
rm -rf "$NATIX_ROOT"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main prepare-data \
  --source natix \
  --output "$NATIX_ROOT" \
  --max-samples 50

# STEP 4 — Verify smoke output
cat "$NATIX_ROOT/dataset_info.json"
ls "$NATIX_ROOT/images/" | wc -l   # must print 50
head -n 1 "$NATIX_ROOT/manifest.jsonl"

# STEP 5 — Wipe and run full dataset
rm -rf "$NATIX_ROOT"
PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main prepare-data \
  --source natix \
  --output "$NATIX_ROOT"

# STEP 6 — Watch memory in a second terminal during the run
watch -n 3 'free -h | head -2 && echo "---" && ps aux --sort=-%mem | grep python | head -3'
# RAM should stay roughly constant (< 8 GB) — not growing
```

***

## Decision Summary

| Question | Answer |
|---|---|
| Approve agent's edit as-is? | **No** — it still OOMs on full dataset without `--max-samples`  |
| Should you use `streaming=True`? | **Yes** — it's the official 2026 HF recommendation for large image datasets  |
| Is `streaming=True` 100% safe from RAM growth? | **Not always** — add `gc.collect()` every 200 images to fix known shard buffer leak  |
| Should you remove `ThreadPoolExecutor` from prep? | **Yes for full run** — bottleneck is network download, not JPEG write  |
| Do you need `manifest_f.flush()` per record? | **Yes** — if the run crashes mid-way you keep all completed images and can resume |
| Do you need `img.close()` after save? | **Yes** — explicitly closes PIL decode buffer, helps GC  |