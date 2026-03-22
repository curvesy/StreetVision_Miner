"""
ZOD Frames extractor — roadwork binary classifier dataset builder.

Downloads ZOD Frames (full, images + annotations only) via the zod CLI,
then extracts labelled jpegs into clean_dataset_zod/.

Output:
    clean_dataset_zod/positive_cases/   ← roadwork frames
    clean_dataset_zod/negative_cases/   ← normal driving (capped)

After extraction:
    python mover.py clean_dataset_zod
    python vit-ft.py train   (with USE_ZOD=True)
"""

import json
import logging
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from tqdm import tqdm
from zod import ZodFrames
from zod.constants import AnnotationProject, Camera

# ── Configuration ────────────────────────────────────────────────────────────

ZOD_ROOT   = Path("./zod_raw")
OUTPUT_DIR = Path("./clean_dataset_zod")

ZOD_DOWNLOAD_URL = (
    "https://www.dropbox.com/scl/fo/q81qqpiqygaeys7mppgoe/"
    "AFuqa-QrSkGzHmnkhhpvbBE?rlkey=ocr9n0gq3u083zj8sn1yo1ak6&e=1&dl=0"
)

MAX_NEGATIVES = 3000   # cap on normal-road frames (NATIX has ~1455 negatives already)
NUM_THREADS   = 8

# ── Annotation class sets ─────────────────────────────────────────────────────

ROADWORK_OBJECT_CLASSES = frozenset({
    "DynamicBarrier", "TrafficBeacon", "Attention",
    "Bollard", "Reflector", "HeavyEquip",
})

ROADWORK_SIGN_CLASSES = frozenset({
    "RoadWorkBegin", "RoadWorkEnd",
})

# ── Setup ─────────────────────────────────────────────────────────────────────

for d in [OUTPUT_DIR / s for s in ("positive_cases", "negative_cases", "unsure_cases")]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

_neg_lock  = threading.Lock()
_neg_count = [0]


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class Stats:
    positive: int = 0
    negative: int = 0
    unsure:   int = 0
    skipped:  int = 0
    errors:   int = 0


# ── Download ──────────────────────────────────────────────────────────────────

def download_zod() -> None:
    if (ZOD_ROOT / "single_frames").exists():
        log.info("ZOD already present at %s — skipping download.", ZOD_ROOT)
        return

    ZOD_ROOT.mkdir(parents=True, exist_ok=True)
    log.info("Downloading ZOD Frames (full, no lidar)...")

    result = subprocess.run([
        "zod", "download", "-y",
        f"--url={ZOD_DOWNLOAD_URL}",
        f"--output-dir={ZOD_ROOT}",
        "--subset=frames",
        "--version=full",
        "--no-lidar",
        "--no-oxts",
        "--no-vehicle-data",
    ])

    if result.returncode != 0:
        log.error("Download failed. Check the URL and that 'pip install zod[cli]' is done.")
        sys.exit(1)


# ── Frame classification ───────────────────────────────────────────────────────

def classify_frame(frame) -> bool | None:
    """True = roadwork, False = clean road, None = annotation unavailable."""
    try:
        objects = frame.get_annotation(AnnotationProject.OBJECT_DETECTION)
        if objects:
            for obj in objects:
                name = getattr(obj, "name", "") or getattr(obj, "class_name", "") or ""
                sub  = getattr(obj, "subclass", "") or ""
                if name in ROADWORK_OBJECT_CLASSES or sub in ROADWORK_OBJECT_CLASSES:
                    return True
    except Exception:
        pass

    try:
        signs = frame.get_annotation(AnnotationProject.TRAFFIC_SIGNS)
        if signs:
            for sign in signs:
                name = getattr(sign, "name", "") or getattr(sign, "traffic_sign_class", "") or ""
                if name in ROADWORK_SIGN_CLASSES:
                    return True
    except Exception:
        pass

    try:
        objects = frame.get_annotation(AnnotationProject.OBJECT_DETECTION)
        return False if objects is not None else None
    except Exception:
        return None


def process_frame(args: tuple) -> tuple[bool, str]:
    idx, frame = args
    try:
        result = classify_frame(frame)

        if result is True:
            out_dir, label = OUTPUT_DIR / "positive_cases", 1
            label_str = "positive"
        elif result is False:
            if _neg_count[0] >= MAX_NEGATIVES:
                return True, "skipped"
            with _neg_lock:
                if _neg_count[0] >= MAX_NEGATIVES:
                    return True, "skipped"
                _neg_count[0] += 1
            out_dir, label = OUTPUT_DIR / "negative_cases", 0
            label_str = "negative"
        else:
            out_dir, label = OUTPUT_DIR / "unsure_cases", -1
            label_str = "unsure"

        stem = f"zod_{idx:07d}"
        camera_frame = frame.info.get_key_camera_frame(camera=Camera.FRONT)
        img = Image.open(camera_frame.filepath).convert("RGB")
        img.save(out_dir / f"{stem}.jpeg", "JPEG", quality=90)

        meta = {
            "frame_id": frame.info.id,
            "label":    label,
            "source":   "ZOD-Frames-full",
        }
        (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))

        return True, label_str

    except Exception as exc:
        log.error("Frame %d failed: %s", idx, exc)
        return False, "error"


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    download_zod()

    log.info("Loading ZOD Frames index...")
    zod = ZodFrames(str(ZOD_ROOT), version="full")
    frame_ids = list(zod.get_split("train")) + list(zod.get_split("val"))
    log.info("%d frames found. Extracting (neg cap = %d)...", len(frame_ids), MAX_NEGATIVES)

    stats  = Stats()
    items  = ((i, zod[fid]) for i, fid in enumerate(frame_ids))

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as pool:
        futures = {pool.submit(process_frame, item): item for item in items}
        with tqdm(total=len(frame_ids), unit="frame") as bar:
            for fut in as_completed(futures):
                ok, label = fut.result()
                if ok:
                    match label:
                        case "positive": stats.positive += 1
                        case "negative": stats.negative += 1
                        case "skipped":  stats.skipped  += 1
                        case _:          stats.unsure   += 1
                else:
                    stats.errors += 1
                bar.update(1)

    log.info("positive=%d  negative=%d  skipped=%d  unsure=%d  errors=%d",
             stats.positive, stats.negative, stats.skipped, stats.unsure, stats.errors)
    log.info("Output: %s", OUTPUT_DIR.resolve())
    log.info("Next: python mover.py clean_dataset_zod")


if __name__ == "__main__":
    main()
