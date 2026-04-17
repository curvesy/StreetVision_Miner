"""Soup stage with explicit candidate paths.

The canonical rule is strict: soup receives explicit candidate artifact paths and
does not scan arbitrary folders. Promotion remains on `val_model` using Natix
reward first, MCC second.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from roadwork_classifier_v1.config.schema import ExperimentConfig
from roadwork_classifier_v1.eval.evaluator import evaluate_artifact_on_split
from roadwork_classifier_v1.train.promotion import score_payload
from roadwork_classifier_v1.train.soup.full import (
    average_full_model_states,
    load_full_model_artifact_state,
    save_full_model_artifact_state,
)
from roadwork_classifier_v1.train.soup.peft import (
    average_peft_artifact_states,
    load_peft_artifact_state,
    save_peft_artifact_state,
)


def explicit_stage_candidates(run_dir: Path, stage: str) -> list[Path]:
    candidates = []
    for kind in ("raw", "ema"):
        candidate = run_dir / stage / f"candidate_{kind}"
        if candidate.exists():
            candidates.append(candidate)
    snapshots_dir = run_dir / stage / "snapshots"
    if snapshots_dir.exists():
        candidates.extend(sorted(snapshots_dir.glob("ema_step_*")))
    return candidates


def run_soup_stage(
    config: ExperimentConfig,
    datasets,
    candidate_artifacts: list[Path],
    output_dir: Path,
    *,
    stage_label: str,
) -> tuple[Path, dict[str, float], dict[str, object]]:
    if len(candidate_artifacts) < 2:
        raise ValueError(f"Need at least two candidate artifacts for soup, got {len(candidate_artifacts)}")

    ranked = _rank_candidates(config, datasets, candidate_artifacts)
    top_ranked = ranked[: config.soup.top_k]
    top_candidates = [path for path, _ in top_ranked]

    if _is_peft_artifacts(top_candidates):
        if config.soup.method == "greedy":
            artifact, metrics, log = _greedy_peft_soup(config, datasets, top_candidates, output_dir)
        else:
            artifact, metrics, log = _uniform_peft_soup(config, datasets, top_candidates, output_dir)
    else:
        if config.soup.method == "greedy":
            artifact, metrics, log = _greedy_full_model_soup(config, datasets, top_candidates, output_dir)
        else:
            artifact, metrics, log = _uniform_full_model_soup(config, datasets, top_candidates, output_dir)

    payload = {
        "stage": stage_label,
        "method": config.soup.method,
        "objective": config.soup.objective,
        "fallback_objective": config.soup.fallback_objective,
        "candidates_ranked": [
            {"path": str(path), "metrics": metrics}
            for path, metrics in ranked
        ],
        **log,
    }
    (output_dir / "soup_report.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return artifact, metrics, payload


def _rank_candidates(config: ExperimentConfig, datasets, candidate_artifacts: list[Path]) -> list[tuple[Path, dict[str, float]]]:
    scored = [
        (artifact, evaluate_artifact_on_split(config, datasets, artifact, "val_model"))
        for artifact in candidate_artifacts
    ]
    scored.sort(key=lambda item: score_payload(item[1]), reverse=True)
    return scored


def _uniform_peft_soup(config: ExperimentConfig, datasets, candidates: list[Path], output_dir: Path):
    states = [load_peft_artifact_state(path) for path in candidates]
    state = average_peft_artifact_states(states)
    artifact = save_peft_artifact_state(state, candidates[0], output_dir)
    metrics = evaluate_artifact_on_split(config, datasets, artifact, "val_model")
    return artifact, metrics, {"included": [str(path) for path in candidates], "rejected": []}


def _uniform_full_model_soup(config: ExperimentConfig, datasets, candidates: list[Path], output_dir: Path):
    states = [load_full_model_artifact_state(path) for path in candidates]
    state = average_full_model_states(states)
    artifact = save_full_model_artifact_state(state, output_dir)
    metrics = evaluate_artifact_on_split(config, datasets, artifact, "val_model")
    return artifact, metrics, {"included": [str(path) for path in candidates], "rejected": []}


def _greedy_peft_soup(config: ExperimentConfig, datasets, candidates: list[Path], output_dir: Path):
    return _greedy_soup_common(
        config,
        datasets,
        candidates,
        output_dir,
        load_state=load_peft_artifact_state,
        save_state=lambda state, template, out: save_peft_artifact_state(state, template, out),
        average_states=average_peft_artifact_states,
    )


def _greedy_full_model_soup(config: ExperimentConfig, datasets, candidates: list[Path], output_dir: Path):
    return _greedy_soup_common(
        config,
        datasets,
        candidates,
        output_dir,
        load_state=load_full_model_artifact_state,
        save_state=lambda state, template, out: save_full_model_artifact_state(state, out),
        average_states=average_full_model_states,
    )


def _greedy_soup_common(
    config: ExperimentConfig,
    datasets,
    candidates: list[Path],
    output_dir: Path,
    *,
    load_state: Callable,
    save_state: Callable,
    average_states: Callable,
):
    ranked = _rank_candidates(config, datasets, candidates)
    included: list[Path] = []
    rejected: list[str] = []
    best_metrics: dict[str, float] | None = None
    running_states = []
    artifact = output_dir

    for candidate, metrics in ranked:
        if not included:
            included.append(candidate)
            best_metrics = metrics
            running_states = [load_state(candidate)]
            continue

        trial_states = running_states + [load_state(candidate)]
        averaged_state = average_states(trial_states)
        trial_dir = output_dir / "_trial"
        if trial_dir.exists():
            import shutil

            shutil.rmtree(trial_dir)
        save_state(averaged_state, included[0], trial_dir)
        trial_metrics = evaluate_artifact_on_split(config, datasets, trial_dir, "val_model")
        if score_payload(trial_metrics) >= score_payload(best_metrics):
            included.append(candidate)
            best_metrics = trial_metrics
            running_states = trial_states
        else:
            rejected.append(str(candidate))

    final_state = average_states(running_states) if len(running_states) > 1 else running_states[0]
    if output_dir.exists():
        import shutil

        shutil.rmtree(output_dir)
    save_state(final_state, included[0], output_dir)
    final_metrics = evaluate_artifact_on_split(config, datasets, output_dir, "val_model")
    return output_dir, final_metrics, {"included": [str(path) for path in included], "rejected": rejected}


def _is_peft_artifacts(candidates: list[Path]) -> bool:
    return all((candidate / "backbone_adapter").exists() for candidate in candidates)
