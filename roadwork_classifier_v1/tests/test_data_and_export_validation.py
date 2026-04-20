from __future__ import annotations

import json

import torch
from datasets import Dataset, DatasetDict
from types import SimpleNamespace

from roadwork_classifier_v1.data.dataset_versions import dataset_version_report
from roadwork_classifier_v1.data.leakage import split_leakage_report
from roadwork_classifier_v1.data.splits import create_stratified_splits
from roadwork_classifier_v1.data.validation import validate_manifest_file
from roadwork_classifier_v1.export.manifest import ExportManifest, write_export_manifest
from roadwork_classifier_v1.export.validate import validate_export_tree
from roadwork_classifier_v1.infer.tta import aggregate_selective_tta
from roadwork_classifier_v1.train.calibration.pipeline import fit_temperature_and_threshold


def test_validate_manifest_file(tmp_path) -> None:
    image = tmp_path / "image.jpg"
    image.write_bytes(b"x")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "image_path": str(image),
                "label": 1,
                "sha256": "abc",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = validate_manifest_file(manifest)
    assert report["passed"] is True
    assert dataset_version_report(manifest)["manifest_sha256"] is not None


def test_split_leakage_report_detects_overlap() -> None:
    datasets = DatasetDict(
        {
            "train": Dataset.from_dict({"sample_id": ["a"], "label": [1]}),
            "val_model": Dataset.from_dict({"sample_id": ["a"], "label": [0]}),
        }
    )
    report = split_leakage_report(datasets, keys=("sample_id",))
    assert report["passed"] is False
    assert report["collisions"]


def test_validate_export_tree(tmp_path) -> None:
    export_dir = tmp_path / "export"
    (export_dir / "weights").mkdir(parents=True)
    (export_dir / "decision").mkdir()
    (export_dir / "preprocessing").mkdir()
    (export_dir / "metadata").mkdir()
    torch.save({"w": torch.tensor([1.0])}, export_dir / "weights" / "model_state.pt")
    (export_dir / "decision" / "threshold.json").write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
    (export_dir / "decision" / "calibration.json").write_text("{}", encoding="utf-8")
    (export_dir / "decision" / "label_schema.json").write_text('{"0":"negative","1":"roadwork"}', encoding="utf-8")
    (export_dir / "preprocessing" / "image_size.json").write_text('{"height":512,"width":512}', encoding="utf-8")
    (export_dir / "preprocessing" / "normalization.json").write_text('{"mean":[0,0,0],"std":[1,1,1]}', encoding="utf-8")
    (export_dir / "metadata" / "metrics.json").write_text('{"mcc":0.5}', encoding="utf-8")
    write_export_manifest(
        export_dir / "metadata" / "export_manifest.json",
        ExportManifest(
            model_version="v1",
            run_name="r",
            backbone="cradiov4",
            feature_mode="dual",
            input_resolution=512,
            peft_method="lora",
            threshold=0.5,
            calibration_method="temperature",
            metrics={"mcc": 0.5},
        ),
    )
    report = validate_export_tree(export_dir)
    assert report["passed"] is True


def test_group_aware_split_policy_keeps_sequences_isolated() -> None:
    # 40 sequences (20 per class) × 3 frames each = 120 rows.
    # Enough groups per class to support a 4-way stratified group split.
    from datetime import date, timedelta

    n_sequences = 40
    per_seq = 3
    base = date(2024, 1, 1)
    image_paths: list[str] = []
    labels: list[int] = []
    sources: list[str] = []
    sequence_ids: list[str] = []
    timestamps: list[str] = []
    counter = 0
    for s in range(n_sequences):
        label = s % 2
        day = (base + timedelta(days=s)).isoformat()
        for f in range(per_seq):
            image_paths.append(f"img_seq{s}_f{f}.jpg")
            labels.append(label)
            sources.append("natix")
            sequence_ids.append(f"s{s}")
            timestamps.append(f"{day}T10:00:{counter % 60:02d}")
            counter += 1

    dataset = Dataset.from_dict(
        {
            "image_path": image_paths,
            "label": labels,
            "source": sources,
            "sequence_id": sequence_ids,
            "timestamp": timestamps,
        }
    )
    config = SimpleNamespace(
        label_column="label",
        source_column="source",
        sequence_column="sequence_id",
        val_model_split=0.15,
        val_calib_split=0.10,
        test_split=0.10,
        split_policy="source_sequence_time_aware",
    )
    splits = create_stratified_splits(dataset, config, seed=7)

    assignments: dict[str, str] = {}
    for split_name, split_ds in splits.items():
        for sequence in split_ds["sequence_id"]:
            previous = assignments.setdefault(sequence, split_name)
            assert previous == split_name


def test_fit_temperature_and_threshold_supports_focal_and_enhanced(tmp_path) -> None:
    logits = torch.tensor([[2.2, 0.1], [0.1, 2.4], [1.5, 1.0], [0.6, 1.2]], dtype=torch.float32).numpy()
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long).numpy()

    focal = fit_temperature_and_threshold(logits, labels, tmp_path / "focal", method="focal_temperature")
    enhanced = fit_temperature_and_threshold(logits, labels, tmp_path / "enhanced", method="enhanced")

    assert focal["method"] == "focal_temperature"
    assert 0.0 <= focal["ece_after"] <= 1.0
    assert enhanced["method"] == "enhanced"
    assert enhanced["selected_method"] in {"temperature", "focal_temperature", "platt"}


def test_fit_temperature_and_threshold_supports_platt(tmp_path) -> None:
    logits = torch.tensor([[2.0, 0.2], [0.1, 2.4], [1.2, 0.9], [0.3, 1.3]], dtype=torch.float32).numpy()
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long).numpy()

    state = fit_temperature_and_threshold(logits, labels, tmp_path / "platt", method="platt")

    assert state["method"] == "platt"
    assert "coef" in state and "intercept" in state
    assert 0.0 <= state["ece_after"] <= 1.0


def test_selective_tta_stable_mean_skips_conflicting_view() -> None:
    class DummyModel:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, *, pixel_values):
            self.calls += 1
            logits = torch.tensor([[0.0, 4.0]]) if self.calls == 1 else torch.tensor([[4.0, 0.0]])
            return SimpleNamespace(logits=logits)

    config = SimpleNamespace(
        tta=SimpleNamespace(
            enabled=True,
            aggregate="stable_mean_logits",
            confidence_skip=1.01,
            min_view_mcc_delta=0.002,
            views=[
                SimpleNamespace(name="base", resolution=8, transform="identity"),
                SimpleNamespace(name="flip", resolution=8, transform="horizontal_flip"),
            ],
        )
    )
    image = torch.zeros(8, 8, 3, dtype=torch.uint8).numpy()
    logits = aggregate_selective_tta(DummyModel(), image, config)
    assert torch.allclose(logits, torch.tensor([[0.0, 4.0]]))


def test_selective_tta_respects_allowed_view_names() -> None:
    class DummyModel:
        def __call__(self, *, pixel_values):
            return SimpleNamespace(logits=torch.tensor([[0.0, 4.0]]))

    config = SimpleNamespace(
        tta=SimpleNamespace(
            enabled=True,
            aggregate="stable_mean_logits",
            confidence_skip=1.01,
            min_view_mcc_delta=0.002,
            views=[
                SimpleNamespace(name="base", resolution=8, transform="identity"),
                SimpleNamespace(name="flip", resolution=8, transform="horizontal_flip"),
            ],
        )
    )
    image = torch.zeros(8, 8, 3, dtype=torch.uint8).numpy()
    logits = aggregate_selective_tta(DummyModel(), image, config, allowed_view_names={"base"})
    assert torch.allclose(logits, torch.tensor([[0.0, 4.0]]))
