"""NATIX source adapter for v1 data preparation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
import gc
import logging
from typing import Iterable

from datasets import load_dataset


_log = logging.getLogger(__name__)

HF_DATASET = "natix-network-org/roadwork"
ACTIVE_ALTERATIONS = {"Partially Blocked", "Blocked", "Lane Closure", "Detour", "Narrowed"}

# Counter incremented each time a NATIX row arrives with a label outside {0, 1}.
# `prepare_dataset` reads it at the end to log upstream dirtiness.
LABEL_OUT_OF_RANGE_COUNT = 0


def reset_label_out_of_range_counter() -> None:
    global LABEL_OUT_OF_RANGE_COUNT
    LABEL_OUT_OF_RANGE_COUNT = 0


@dataclass(frozen=True)
class PreparedNatixRecord:
    sample_id: str
    image: object
    label: int
    source: str
    sequence_id: str | None
    timestamp: str | None
    metadata: dict[str, object]


def iter_natix_records(max_samples: int | None = None) -> Iterable[PreparedNatixRecord]:
    ds = load_dataset(HF_DATASET, split="train", streaming=True)
    rows = islice(ds, max_samples) if max_samples is not None else ds
    for idx, row in enumerate(rows):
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
        if idx and idx % 200 == 0:
            gc.collect()


def prepare_natix_records(max_samples: int | None = None) -> list[PreparedNatixRecord]:
    if max_samples is None:
        raise RuntimeError("prepare_natix_records() without max_samples will OOM. Use iter_natix_records() instead.")
    return list(iter_natix_records(max_samples=max_samples))


def _resolved_label(metadata: dict[str, object]) -> int:
    global LABEL_OUT_OF_RANGE_COUNT
    raw = metadata.get("label", 0)
    label = int(raw) if raw is not None else 0
    if label not in (0, 1):
        LABEL_OUT_OF_RANGE_COUNT += 1
        _log.warning("NATIX row has out-of-range label=%r; clamping to {0,1}.", raw)
    if label == 0:
        alteration = str(metadata.get("travel_alteration", "") or "")
        if any(value in alteration for value in ACTIVE_ALTERATIONS):
            return 1
    return 1 if label >= 1 else 0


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
