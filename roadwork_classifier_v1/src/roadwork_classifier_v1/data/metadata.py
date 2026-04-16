"""Domain metadata tagging."""

from __future__ import annotations

from typing import Any

SYNTHETIC_KEYWORDS = (
    "sdxl",
    "stable_diffusion",
    "stable-diffusion",
    "generated",
    "synthetic",
    "dalle",
    "midjourney",
    "ai_generated",
    "render",
    "simulation",
    "diffusion",
)

REAL_KEYWORDS = (
    "dashcam",
    "dashboard",
    "real_photo",
    "camera_captured",
    "video_frame",
    "frame_",
    "traffic_cam",
    "street_view",
    "actual_",
)


def infer_domain_from_text(text: str) -> str:
    lowered = text.lower()
    if any(keyword in lowered for keyword in SYNTHETIC_KEYWORDS):
        return "synthetic"
    if any(keyword in lowered for keyword in REAL_KEYWORDS):
        return "real"
    return "unknown"


def tag_domain(sample: dict[str, Any]) -> dict[str, str]:
    source = str(sample.get("source", "")).lower()
    if source in {"natix", "zod", "roadwork"}:
        return {"domain_type": "real"}
    parts = [str(sample.get(key, "")) for key in ("filename", "image_id", "path", "image_path", "description")]
    return {"domain_type": infer_domain_from_text(" ".join(parts))}

