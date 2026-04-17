"""Full-model soup helpers."""

from pathlib import Path

from roadwork_classifier_v1.train.soup.peft import load_torch_state, uniform_pt_soup, uniform_state_dict_soup


def uniform_full_model_soup(artifact_dirs: list[Path], output_dir: Path) -> Path:
    checkpoints = [path / "full_model.pt" for path in artifact_dirs]
    missing = [str(path) for path in checkpoints if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing full-model checkpoints for soup: {missing}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return uniform_pt_soup(checkpoints, output_dir / "full_model.pt")


def load_full_model_artifact_state(path: Path):
    checkpoint = path / "full_model.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing full-model checkpoint for soup: {checkpoint}")
    return load_torch_state(checkpoint)


def save_full_model_artifact_state(state, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    import torch

    torch.save(state, output_dir / "full_model.pt")
    return output_dir


def average_full_model_states(states):
    return uniform_state_dict_soup(states)


__all__ = ["uniform_full_model_soup", "uniform_pt_soup", "uniform_state_dict_soup"]
