"""NATIX source adapter for v1 data preparation."""

from __future__ import annotations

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


def prepare_natix_records(max_samples: int | None = None) -> list[PreparedNatixRecord]:
    ds = load_dataset(HF_DATASET, split="train")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    records: list[PreparedNatixRecord] = []
    for idx, row in enumerate(ds):
        metadata = {key: value for key, value in row.items() if key != "image"}
        label = _resolved_label(metadata)
        sample_id = _sample_id(idx, metadata)
        records.append(
            PreparedNatixRecord(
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
        )
    return records


def _resolved_label(metadata: dict[str, object]) -> int:
    label = int(metadata.get("label", 0))
    if label == 0:
        alteration = str(metadata.get("travel_alteration", "") or "")
        if any(value in alteration for value in ACTIVE_ALTERATIONS):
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
