"""Verify the 2026 roadwork backbone stack before expensive training.

This tool is intentionally read-only for repo-tracked files. It records the
runtime facts that decide the C-RADIOv4 path: HF adaptors, TorchHub fallback,
output schemas, dimensions, supported resolution, block count, LoRA targets,
SigLIP2 targets, dataset image sizes, and library versions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "shape"):
        return list(value.shape)
    return repr(value)


def _summary_shape(value: Any) -> list[int] | str:
    if hasattr(value, "summary"):
        return list(value.summary.shape)
    if isinstance(value, tuple) and value:
        return list(value[0].shape) if hasattr(value[0], "shape") else repr(type(value[0]))
    if isinstance(value, dict) and "summary" in value:
        return list(value["summary"].shape)
    if hasattr(value, "shape"):
        return list(value.shape)
    return repr(type(value))


def _inspect_output(output: Any) -> dict[str, Any]:
    info: dict[str, Any] = {"type": repr(type(output))}
    if isinstance(output, dict):
        info["keys"] = list(output.keys())
        info["summaries"] = {k: _summary_shape(v) for k, v in output.items()}
    elif isinstance(output, tuple):
        info["tuple_len"] = len(output)
        info["items"] = [_summary_shape(v) for v in output]
    else:
        info["summary"] = _summary_shape(output)
    return info


def _inspect_blocks(model: Any) -> int | None:
    candidates = [
        model,
        getattr(model, "model", None),
        getattr(getattr(model, "base_model", None), "model", None),
    ]
    for obj in candidates:
        if obj is not None and hasattr(obj, "blocks"):
            return len(obj.blocks)
        if obj is not None and hasattr(obj, "model") and hasattr(obj.model, "blocks"):
            return len(obj.model.blocks)
    return None


def verify_versions() -> dict[str, str]:
    import datasets
    import peft
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
    }


def verify_cradio_hf(image_size: int) -> dict[str, Any]:
    from transformers import AutoConfig, AutoModel

    result: dict[str, Any] = {"ok": False}
    try:
        model = None
        used_adaptors = None
        last_error = None
        for adaptor_names in (["siglip2-g", "dino_v3"], ["siglip2-g", "dino_v3_7b"]):
            try:
                cfg = AutoConfig.from_pretrained("nvidia/C-RADIOv4-H", trust_remote_code=True)
                cfg.adaptor_names = adaptor_names
                model = AutoModel.from_pretrained("nvidia/C-RADIOv4-H", trust_remote_code=True, config=cfg)
                used_adaptors = adaptor_names
                break
            except Exception as exc:
                last_error = exc
        if model is None:
            raise last_error or RuntimeError("HF adaptor load failed")
        model.eval()
        x = torch.zeros(1, 3, image_size, image_size)
        with torch.no_grad():
            out = model(x)
        result.update(
            {
                "ok": True,
                "type": repr(type(model)),
                "adaptor_names": used_adaptors,
                "output": _inspect_output(out),
                "block_count": _inspect_blocks(model),
                "has_get_nearest_supported_resolution": hasattr(model, "get_nearest_supported_resolution"),
            }
        )
        if hasattr(model, "get_nearest_supported_resolution"):
            try:
                result["nearest_512"] = model.get_nearest_supported_resolution(height=512, width=512)
            except Exception as exc:
                result["nearest_512_error"] = repr(exc)
    except Exception as exc:
        result["error"] = repr(exc)
    return result


def verify_cradio_torchhub(image_size: int) -> dict[str, Any]:
    result: dict[str, Any] = {"ok": False}
    try:
        model = None
        used_adaptors = None
        last_error = None
        for adaptor_names in (["siglip2-g", "dino_v3"], ["siglip2-g", "dino_v3_7b"]):
            try:
                model = torch.hub.load(
                    "NVlabs/RADIO",
                    "radio_model",
                    version="c-radio_v4-h",
                    adaptor_names=adaptor_names,
                    skip_validation=True,
                )
                used_adaptors = adaptor_names
                break
            except Exception as exc:
                last_error = exc
        if model is None:
            raise last_error or RuntimeError("TorchHub adaptor load failed")
        model.eval()
        x = torch.zeros(1, 3, image_size, image_size)
        with torch.no_grad():
            out = model(x)
        result.update(
            {
                "ok": True,
                "type": repr(type(model)),
                "adaptor_names": used_adaptors,
                "output": _inspect_output(out),
                "block_count": _inspect_blocks(model),
                "has_get_nearest_supported_resolution": hasattr(model, "get_nearest_supported_resolution"),
            }
        )
    except Exception as exc:
        result["error"] = repr(exc)
    return result


def verify_siglip2_targets() -> dict[str, Any]:
    from transformers import SiglipVisionModel

    from roadwork_classifier.config.backbones import SIGLIP2_SO400M
    from roadwork_classifier.model.adapters import resolve_target_modules

    result: dict[str, Any] = {"ok": False}
    try:
        model = SiglipVisionModel.from_pretrained(SIGLIP2_SO400M.model_name)
        result["resolved_auto"] = resolve_target_modules(model, "auto")
        result["ok"] = True
    except Exception as exc:
        result["error"] = repr(exc)
    return result


def verify_dataset_shapes(data_dir: str, max_images: int) -> dict[str, Any]:
    from PIL import Image

    root = Path(data_dir)
    result: dict[str, Any] = {"exists": root.exists(), "sizes": {}, "sampled": 0}
    if not root.exists():
        return result

    counts: dict[str, int] = {}
    for path in root.rglob("*"):
        if result["sampled"] >= max_images:
            break
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        try:
            with Image.open(path) as img:
                key = f"{img.width}x{img.height}"
            counts[key] = counts.get(key, 0) + 1
            result["sampled"] += 1
        except Exception:
            continue
    result["sizes"] = dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify C-RADIOv4/SigLIP2/DINOv3 2026 stack")
    parser.add_argument("--output", default="runs/verification_2026/verification.json")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--data-dir", default="clean_dataset")
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--skip-model-load", action="store_true")
    args = parser.parse_args()

    report: dict[str, Any] = {
        "versions": verify_versions(),
        "dataset_shapes": verify_dataset_shapes(args.data_dir, args.max_images),
    }

    if not args.skip_model_load:
        report["cradio_hf"] = verify_cradio_hf(args.image_size)
        report["cradio_torchhub"] = verify_cradio_torchhub(args.image_size)
        report["siglip2_targets"] = verify_siglip2_targets()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_json_safe(report), indent=2))
    print(json.dumps(_json_safe(report), indent=2))
    print(f"Saved verification report to {out_path}")


if __name__ == "__main__":
    main()
