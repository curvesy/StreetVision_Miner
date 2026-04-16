from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from roadwork_classifier_v1.analysis.buckets import empty_bucket_counts
from roadwork_classifier_v1.analysis.hard_mining import mine_hard_examples
from roadwork_classifier_v1.data.samples import image_to_numpy
from roadwork_classifier_v1.runtime.registry import append_registry_row
from roadwork_classifier_v1.runtime.versions import write_run_versions
from roadwork_classifier_v1.train.calibration.pipeline import fit_temperature_and_threshold
from roadwork_classifier_v1.train.soup.peft import uniform_pt_soup


def test_image_to_numpy_rgb() -> None:
    image = Image.new("RGB", (4, 4), color="red")
    arr = image_to_numpy(image)
    assert arr.shape == (4, 4, 3)


def test_calibration_pipeline_writes_artifacts(tmp_path) -> None:
    logits = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.2]])
    labels = np.array([0, 1, 1])
    state = fit_temperature_and_threshold(logits, labels, tmp_path)
    assert (tmp_path / "calibration.json").exists()
    assert (tmp_path / "threshold.json").exists()
    assert "temperature" in state


def test_uniform_pt_soup(tmp_path) -> None:
    a = tmp_path / "a.pt"
    b = tmp_path / "b.pt"
    out = tmp_path / "out.pt"
    torch.save({"w": torch.tensor([1.0])}, a)
    torch.save({"w": torch.tensor([3.0])}, b)
    uniform_pt_soup([a, b], out)
    assert torch.load(out, weights_only=True)["w"].item() == 2.0


def test_hard_mining_writes_csv(tmp_path) -> None:
    path = mine_hard_examples(
        ["a", "b", "c"],
        np.array([0.51, 0.99, 0.01]),
        np.array([1, 0, 1]),
        tmp_path / "hard.csv",
    )
    assert path.exists()
    assert path.read_text()


def test_registry_and_versions(tmp_path) -> None:
    append_registry_row(tmp_path / "registry.csv", {"run_name": "r", "status": "ok"})
    assert "run_name" in (tmp_path / "registry.csv").read_text()
    write_run_versions(tmp_path / "versions.json")
    assert (tmp_path / "versions.json").exists()


def test_bucket_counts() -> None:
    assert "workers_visible" in empty_bucket_counts()

