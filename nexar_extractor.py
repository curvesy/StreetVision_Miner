import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_DIR         = Path("./clean_dataset_nexar")
OUTPUT_DIR       = BASE_DIR / "negative_cases"
FRAMES_PER_VIDEO = 20       # 750 videos × 20 = ~15,000 negatives
MAX_VIDEOS       = None     # None = all 750 normal videos

for _d in [BASE_DIR / "positive_cases", BASE_DIR / "negative_cases", BASE_DIR / "unsure_cases"]:
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def extract_frames(video, n):
    if hasattr(video, "get_batch"):
        total = len(video)
        idx = np.linspace(0, total - 1, n, dtype=int).tolist()
        frames = video.get_batch(idx)
        return frames.asnumpy() if hasattr(frames, "asnumpy") else np.array(frames)
    if isinstance(video, np.ndarray):
        idx = np.linspace(0, video.shape[0] - 1, n, dtype=int)
        return video[idx]
    if isinstance(video, dict) and "path" in video:
        import cv2
        cap = cv2.VideoCapture(video["path"])
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = np.linspace(0, total - 1, n, dtype=int)
        frames = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if ret:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return np.array(frames)
    return None


def main():
    print("Loading Nexar dataset...")
    ds = load_dataset(
        "nexar-ai/nexar_collision_prediction",
        split="train",
        trust_remote_code=True,
    )

    normal = ds.filter(lambda x: x["label"] == 0)
    if MAX_VIDEOS:
        normal = normal.select(range(min(MAX_VIDEOS, len(normal))))

    total = len(normal)
    print(f"Found {total} normal driving videos → extracting {FRAMES_PER_VIDEO} frames each (~{total * FRAMES_PER_VIDEO} negatives)")

    saved, errors = 0, 0

    for vid_idx, item in enumerate(tqdm(normal, unit="video")):
        try:
            frames = extract_frames(item["video"], FRAMES_PER_VIDEO)
            if frames is None:
                print(f"Video {vid_idx}: unsupported type {type(item['video'])}")
                errors += 1
                continue

            for fi, frame in enumerate(frames):
                img = Image.fromarray(frame.astype(np.uint8)).convert("RGB")
                stem = f"nexar_{vid_idx:04d}_{fi:02d}"
                img.save(OUTPUT_DIR / f"{stem}.jpeg", "JPEG", quality=90)
                with open(OUTPUT_DIR / f"{stem}.json", "w") as f:
                    json.dump({
                        "label": 0,
                        "scene": item.get("scene", ""),
                        "weather": item.get("weather", ""),
                        "light_conditions": item.get("light_conditions", ""),
                        "source": "nexar-collision-prediction",
                    }, f)
                saved += 1

        except Exception as e:
            print(f"Error on video {vid_idx}: {e}")
            errors += 1

    print(f"\nDone  — saved: {saved}  errors: {errors}")
    print(f"Output: {BASE_DIR.resolve()}")


if __name__ == "__main__":
    main()
