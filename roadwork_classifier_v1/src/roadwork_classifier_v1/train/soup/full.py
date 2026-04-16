"""Full-model soup helpers."""

from pathlib import Path

from roadwork_classifier_v1.train.soup.peft import uniform_pt_soup, uniform_state_dict_soup


def uniform_full_model_soup(artifact_dirs: list[Path], output_dir: Path) -> Path:
    checkpoints = [path / "full_model.pt" for path in artifact_dirs]
    missing = [str(path) for path in checkpoints if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing full-model checkpoints for soup: {missing}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return uniform_pt_soup(checkpoints, output_dir / "full_model.pt")


__all__ = ["uniform_full_model_soup", "uniform_pt_soup", "uniform_state_dict_soup"]
