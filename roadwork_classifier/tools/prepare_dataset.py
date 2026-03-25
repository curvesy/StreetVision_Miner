"""Download and prepare datasets for roadwork classification training.

Supports two data sources:
  - natix: NATIX HuggingFace dataset (primary training data)
  - zod:   Zenseact Open Dataset frames (supplementary negatives)

Each source saves to its own directory (clean_dataset/, clean_dataset_zod/).
The training config points to these via local_data_dir and zod_data_dir.

Usage:
    # NATIX: download + split into train/test (the main one)
    python -m roadwork_classifier.tools.prepare_dataset natix

    # NATIX: limit samples for quick test
    python -m roadwork_classifier.tools.prepare_dataset natix --max-samples 100

    # NATIX: just re-split (already downloaded)
    python -m roadwork_classifier.tools.prepare_dataset natix --split-only

    # ZOD: download + extract + split
    python -m roadwork_classifier.tools.prepare_dataset zod

    # ZOD: custom negative cap
    python -m roadwork_classifier.tools.prepare_dataset zod --max-negatives 2000
"""

import argparse
import json
import logging
import random
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image
from tqdm import tqdm

log = logging.getLogger(__name__)

# ─── Shared constants ────────────────────────────────────────────────────────

CLASSES = ["positive_cases", "negative_cases"]

# travel_alteration values that indicate active roadwork — images with these
# tags but label=0 are confirmed mislabeled (55 cases found in dataset audit)
ACTIVE_ALTERATIONS = {"Partially Blocked", "Blocked", "Lane Closure", "Detour", "Narrowed"}


# ═══════════════════════════════════════════════════════════════════════════════
# NATIX (HuggingFace)
# ═══════════════════════════════════════════════════════════════════════════════

HF_DATASET = "natix-network-org/roadwork"


def _natix_extract(output_dir: Path, max_samples: int | None, threads: int):
    """Download NATIX from HuggingFace → positive/negative/unsure dirs."""
    from datasets import load_dataset

    pos_dir = output_dir / "positive_cases"
    neg_dir = output_dir / "negative_cases"
    unsure_dir = output_dir / "unsure_cases"
    for d in [pos_dir, neg_dir, unsure_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"Downloading NATIX dataset from '{HF_DATASET}'...")
    ds = load_dataset(HF_DATASET, split="train")

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
        print(f"Limited to {len(ds)} samples.")

    total = len(ds)
    print(f"Loaded {total} rows. Processing with {threads} threads...")

    def process_row(args):
        idx, row = args
        try:
            image = row["image"]
            metadata = {k: v for k, v in row.items() if k != "image"}
            label = metadata.get("label")
            scene_desc = metadata.get("scene_description")
            has_desc = bool(scene_desc and str(scene_desc).strip())

            # Trust the label column, but fix known mislabels:
            # 55 images have label=0 but active travel_alteration tags
            # (e.g. "Partially Blocked") — these are roadwork, relabel as positive.
            if label == 0:
                ta = str(metadata.get("travel_alteration", "") or "")
                if any(val in ta for val in ACTIVE_ALTERATIONS):
                    label = 1  # Relabel: mislabeled negative → positive

            if label == 1:
                target = pos_dir
            elif label == 0:
                target = neg_dir
            else:
                target = unsure_dir

            name = f"image_{idx}"
            image.convert("RGB").save(target / f"{name}.jpeg", "JPEG", quality=90)
            with open(target / f"{name}.json", "w") as f:
                json.dump(metadata, f, indent=2)
            return True
        except Exception as e:
            print(f"Error row {idx}: {e}")
            return False

    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = list(tqdm(
            pool.map(process_row, enumerate(ds)),
            total=total, unit="img",
        ))

    print(f"\nExtracted: {sum(results)}/{total}")
    for d in [pos_dir, neg_dir, unsure_dir]:
        print(f"  {d.name}: {len(list(d.glob('*.jpeg')))}")


# ═══════════════════════════════════════════════════════════════════════════════
# ZOD (Zenseact Open Dataset)
# ═══════════════════════════════════════════════════════════════════════════════

ZOD_ROOT = Path("./zod_raw")
ZOD_DOWNLOAD_URL = (
    "https://www.dropbox.com/scl/fo/q81qqpiqygaeys7mppgoe/"
    "AFuqa-QrSkGzHmnkhhpvbBE?rlkey=ocr9n0gq3u083zj8sn1yo1ak6&e=1&dl=0"
)

ROADWORK_OBJECT_CLASSES = frozenset({
    "DynamicBarrier", "TrafficBeacon", "Attention",
    "Bollard", "Reflector", "HeavyEquip",
})
ROADWORK_SIGN_CLASSES = frozenset({
    "RoadWorkBegin", "RoadWorkEnd",
})


def _zod_download():
    """Download ZOD Frames via the zod CLI if not already present."""
    if (ZOD_ROOT / "single_frames").exists():
        print(f"ZOD already present at {ZOD_ROOT} — skipping download.")
        return

    ZOD_ROOT.mkdir(parents=True, exist_ok=True)
    print("Downloading ZOD Frames (full, no lidar)...")
    result = subprocess.run([
        "zod", "download", "-y",
        f"--url={ZOD_DOWNLOAD_URL}",
        f"--output-dir={ZOD_ROOT}",
        "--subset=frames",
        "--version=full",
        "--no-lidar", "--no-oxts", "--no-vehicle-data",
    ])
    if result.returncode != 0:
        print("ZOD download failed. Check that 'pip install zod[cli]' is done.")
        sys.exit(1)


def _classify_zod_frame(frame):
    """True = roadwork, False = clean road, None = can't tell."""
    from zod.constants import AnnotationProject

    try:
        objects = frame.get_annotation(AnnotationProject.OBJECT_DETECTION)
        if objects:
            for obj in objects:
                name = getattr(obj, "name", "") or getattr(obj, "class_name", "") or ""
                sub = getattr(obj, "subclass", "") or ""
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


def _zod_extract(output_dir: Path, max_negatives: int, threads: int):
    """Extract ZOD Frames → positive/negative dirs."""
    from zod import ZodFrames
    from zod.constants import Camera

    _zod_download()

    for d in [output_dir / s for s in ("positive_cases", "negative_cases", "unsure_cases")]:
        d.mkdir(parents=True, exist_ok=True)

    print("Loading ZOD Frames index...")
    zod = ZodFrames(str(ZOD_ROOT), version="full")
    frame_ids = list(zod.get_split("train")) + list(zod.get_split("val"))
    print(f"{len(frame_ids)} frames found. Extracting (neg cap = {max_negatives})...")

    neg_lock = threading.Lock()
    neg_count = [0]
    stats = {"positive": 0, "negative": 0, "unsure": 0, "skipped": 0, "errors": 0}

    def process_frame(args):
        idx, frame = args
        try:
            result = _classify_zod_frame(frame)

            if result is True:
                out_dir, label = output_dir / "positive_cases", 1
                label_str = "positive"
            elif result is False:
                with neg_lock:
                    if neg_count[0] >= max_negatives:
                        return True, "skipped"
                    neg_count[0] += 1
                out_dir, label = output_dir / "negative_cases", 0
                label_str = "negative"
            else:
                out_dir, label = output_dir / "unsure_cases", -1
                label_str = "unsure"

            stem = f"zod_{idx:07d}"
            camera_frame = frame.info.get_key_camera_frame(camera=Camera.FRONT)
            img = Image.open(camera_frame.filepath).convert("RGB")
            img.save(out_dir / f"{stem}.jpeg", "JPEG", quality=90)
            (out_dir / f"{stem}.json").write_text(json.dumps({
                "frame_id": frame.info.id,
                "label": label,
                "source": "ZOD-Frames-full",
            }, indent=2))
            return True, label_str
        except Exception as e:
            log.error("Frame %d failed: %s", idx, e)
            return False, "error"

    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(process_frame, (i, zod[fid])): i for i, fid in enumerate(frame_ids)}
        with tqdm(total=len(frame_ids), unit="frame") as bar:
            for fut in as_completed(futures):
                ok, label = fut.result()
                if ok:
                    stats[label] = stats.get(label, 0) + 1
                else:
                    stats["errors"] += 1
                bar.update(1)

    print(f"\nZOD extraction: {stats}")


# ═══════════════════════════════════════════════════════════════════════════════
# Shared: train/test split
# ═══════════════════════════════════════════════════════════════════════════════

def _split_into_train_test(output_dir: Path, train_ratio: float, seed: int):
    """Split positive/negative dirs into train/test imagefolder structure."""
    random.seed(seed)

    for split in ["train", "test"]:
        for cls in CLASSES:
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in CLASSES:
        src = output_dir / cls
        if not src.exists():
            print(f"  Skipping {cls} (not found)")
            continue

        # Collect jpeg+json pairs
        samples = []
        for jpeg in src.glob("*.jpeg"):
            json_file = jpeg.with_suffix(".json")
            if json_file.exists():
                samples.append((jpeg, json_file))

        random.shuffle(samples)
        split_idx = int(len(samples) * train_ratio)

        for split_name, items in [("train", samples[:split_idx]), ("test", samples[split_idx:])]:
            dest = output_dir / split_name / cls
            for jpeg, json_file in items:
                shutil.move(str(jpeg), str(dest / jpeg.name))
                shutil.move(str(json_file), str(dest / json_file.name))
            print(f"  {cls}/{split_name}: {len(items)}")

    # Clean up empty source dirs
    for cls in CLASSES:
        src = output_dir / cls
        if src.exists() and not any(src.iterdir()):
            src.rmdir()

    unsure = output_dir / "unsure_cases"
    if unsure.exists():
        count = len(list(unsure.glob("*.jpeg")))
        if count:
            print(f"  unsure_cases: {count} (not moved — review manually)")

    print(f"\nDataset ready: {output_dir}/ (train/ + test/)")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Prepare datasets for roadwork classifier training",
    )
    sub = parser.add_subparsers(dest="source", required=True)

    # --- natix ---
    natix = sub.add_parser("natix", help="NATIX HuggingFace dataset → clean_dataset/")
    natix.add_argument("--output", default="clean_dataset")
    natix.add_argument("--max-samples", type=int, default=None)
    natix.add_argument("--split-only", action="store_true", help="Skip download, just re-split")
    natix.add_argument("--train-ratio", type=float, default=0.8)
    natix.add_argument("--seed", type=int, default=42)
    natix.add_argument("--threads", type=int, default=8)

    # --- zod ---
    zod = sub.add_parser("zod", help="Zenseact Open Dataset → clean_dataset_zod/")
    zod.add_argument("--output", default="clean_dataset_zod")
    zod.add_argument("--max-negatives", type=int, default=2000)
    zod.add_argument("--split-only", action="store_true")
    zod.add_argument("--train-ratio", type=float, default=0.8)
    zod.add_argument("--seed", type=int, default=42)
    zod.add_argument("--threads", type=int, default=8)

    args = parser.parse_args()
    output_dir = Path(args.output)

    if args.source == "natix":
        if not args.split_only:
            _natix_extract(output_dir, args.max_samples, args.threads)
        print("\nSplitting into train/test...")
        _split_into_train_test(output_dir, args.train_ratio, args.seed)

    elif args.source == "zod":
        if not args.split_only:
            _zod_extract(output_dir, args.max_negatives, args.threads)
        print("\nSplitting into train/test...")
        _split_into_train_test(output_dir, args.train_ratio, args.seed)


if __name__ == "__main__":
    main()
