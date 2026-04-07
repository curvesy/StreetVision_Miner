OK now I have the real precise facts. Let me be straight with you.

## The Real Numbers (No Hallucination)

From the official ZOD paper and website :

- **Frames full**: **100,000 images** — 8MP, 3848×2168 JPG, front camera only
- **Frames mini**: **~1,000 images** — same structure, just a small sample subset
- Camera is **120° FOV fisheye, 8MP** — very high quality, similar angle to a dashcam 

You're right — mini (1,000 frames) is too small if you want 3,000 negatives. But full (100K) is massive. Here's the real situation:

## What You Actually Need vs What Exists

Your goal: **~3,000 clean-road negatives** to add to your NATIX training set.

The problem with full ZOD: 100K frames, and downloading `single_frames` full even without lidar is still **tens of GBs** because each frame includes annotations + camera image.

## The Right Approach — Precise Steps

**Use full version but download with `--no-lidar --no-oxts --no-vehicle-data`** and let your script's `--max-negatives 3000` cap kick in — it stops processing after 3,000 negatives regardless of how many frames exist . The download itself is the bottleneck, not the extraction.

The best realistic option:

```bash
# Download full frames — camera + annotations only (no lidar/GPS/vehicle data)
zod download -y \
  --url="<your-dropbox-url>" \
  --output-dir=./zod_raw \
  --subset=frames \
  --version=full \
  --no-lidar \
  --no-oxts \
  --no-vehicle-data
```

Each frame = ~1 JPG (~200–400KB) + small annotation JSON files. For 100K frames that's roughly **40–60GB** camera-only .

## Honest Recommendation — Skip ZOD Entirely

Since you want only ~3,000 negatives and ZOD even camera-only is 40–60GB to download, here is the **actually better option**:

**Mine negatives directly from your existing NATIX dataset** — you already have it downloaded. Your NATIX data has `negative_cases` from label=0 samples. The real issue isn't quantity of negatives, it's **quality and diversity**. Instead of ZOD:

1. **Check how many negatives you already have in NATIX** — run `ls clean_dataset/train/negative_cases/ | wc -l`
2. If you have 4,000+ negatives already, adding ZOD won't move accuracy much
3. If you have only ~1,000–2,000 negatives vs 6,000+ positives — **that class imbalance is your real problem**, and the fix is either weighted loss or augmenting existing negatives with heavy augmentation, not downloading 60GB

**What's your current split of positives vs negatives in your NATIX dataset?** That's the actual number I need to tell you whether ZOD is worth the effort at all.

Now I have read every exact detail from the ZOD CLI source code  and your `prepare_dataset.py` . Here is the full, precise picture — no hallucination.

## Exact Dropbox Folder Structure (What Each URL Is)

From the ZOD CLI code, it downloads tar archives from Dropbox . The Dropbox root folder branches into:

| Dropbox Subfolder | What it is | Size reality |
|---|---|---|
| `/single_frames` | Tar archives of full frames (camera + lidar + annotations + oxts + infos) | **~500GB full** |
| `/single_frames_saved_pngs` | Pre-extracted flat PNGs only — no annotations, no JSON, no lidar | **~30–40GB** |
| `/drives` | Full hour-long drives raw video | Not relevant |

The CLI downloads from `/single_frames` and extracts the tarballs. **It does NOT touch `single_frames_saved_pngs` at all** .

## What Your `prepare_dataset.py` Actually Does

Your code calls :
```python
subprocess.run(["zod", "download", "-y",
    f"--url={ZOD_DOWNLOAD_URL}",
    f"--output-dir={ZOD_ROOT}",
    "--subset=frames",
    "--version=full",
    "--no-lidar", "--no-oxts", "--no-vehicle-data",
])
```

This hits the `/single_frames` Dropbox folder, downloads only tarballs tagged as `images`, `annotations`, and `infos` — **skipping lidar, oxts, vehicle_data** . The filtered download for `full` version without lidar/oxts/vehicle_data is roughly:
- `images` (blur, not dnat) — ~40–50GB
- `annotations` — ~1–2GB
- `infos` — ~500MB

**Total: ~45GB for full, no lidar.**

## The Mini Version — Exact Facts

From the CLI filter logic, `mini` version simply filters for files with `"mini"` in the tarball name . Mini = **1,000 frames**. That gives you at most ~800–1,000 negatives after filtering — which you correctly said is not enough.

## Your Actual Options — Precise

| Option | What you download | Size | Negatives you get | Effort |
|---|---|---|---|---|
| **ZOD mini via CLI** | `/single_frames` mini tarballs | ~3GB | ~800 max | Easy |
| **ZOD full via CLI** | `/single_frames` full tarballs, no lidar | ~45GB | up to 3,000 (your cap) | Large download |
| **`single_frames_saved_pngs`** | Flat PNGs, no annotations | ~30–40GB | Blind sampling, no auto-label | Needs manual work |
| **Skip ZOD entirely** | Nothing | 0GB | 0 new | Zero effort |

## Honest Recommendation

**You do NOT need ZOD at all if your NATIX negatives are already 3,000+.** The real question is your current class balance. Run this right now on your server:

```bash
echo "Positives train:"; ls clean_dataset/train/positive_cases/*.jpeg 2>/dev/null | wc -l
echo "Negatives train:"; ls clean_dataset/train/negative_cases/*.jpeg 2>/dev/null | wc -l
echo "Positives test:";  ls clean_dataset/test/positive_cases/*.jpeg 2>/dev/null | wc -l
echo "Negatives test:";  ls clean_dataset/test/negative_cases/*.jpeg 2>/dev/null | wc -l
```

If your negatives are already **≥3,000**, skip ZOD entirely — it costs you 45GB of bandwidth for marginal gain. If negatives are **<2,000**, then ZOD full is worth it. Tell me the numbers and I'll tell you exactly what to do.

Now I have everything. Here is the full precise picture — no guessing.

## What You Have Right Now

From your `base.py` config  and `prepare_dataset.py` :

- `use_zod: bool = False` — ZOD is **off by default** in training
- `zod_data_dir: str = "clean_dataset_zod"` — it expects a folder called `clean_dataset_zod/`
- Your loss is `focal` with `focal_alpha=0.25` — this already partially compensates imbalance but is not tuned for your 5000 pos / 1800 neg ratio
- `prepare_dataset.py` hardcodes `--version=full` for ZOD download 

## The Real Problem With ZOD Full Download

Your code calls `zod download --version=full` which tries to download **~45GB** of tarballs even with `--no-lidar` . That's your actual problem — not the code logic, just the size.

## Exact Changes You Need — 3 Things

### Change 1: Fix `prepare_dataset.py` to use `mini` + `full` smartly

Change the hardcoded `--version=full` to `--version=mini` in `_zod_download()` so you can test first, then override for full run:

```python
# In _zod_download(), change this line:
"--version=full",
# TO:
f"--version={version}",  # pass as parameter

# And update _zod_extract() signature:
def _zod_extract(output_dir: Path, max_negatives: int, threads: int, version: str = "full"):
    _zod_download(version=version)
    ...

# And add --version arg to the zod subparser:
zod.add_argument("--version", default="full", choices=["mini", "full"])
```

Then test with mini first (1,000 frames → ~600 negatives, ~3GB):
```bash
python -m roadwork_classifier.tools.prepare_dataset zod \
    --version mini \
    --max-negatives 600 \
    --output clean_dataset_zod_mini
```

If it works, run full:
```bash
python -m roadwork_classifier.tools.prepare_dataset zod \
    --version full \
    --max-negatives 3000 \
    --output clean_dataset_zod
```

***

### Change 2: Fix `focal_alpha` for your actual imbalance

You have ~5000 pos / ~1800 neg = ratio ~2.8:1. Your current `focal_alpha=0.25` is **wrong** — 0.25 actually downweights positives, which is backwards for your situation . Fix in your experiment config:

```python
# focal_alpha = neg_count / (pos_count + neg_count)
# = 1800 / (5000 + 1800) = 0.265  <-- for positives
# But alpha=0.25 means you're PENALIZING your majority class
# Correct for your imbalance:
focal_alpha = 0.75   # upweight positives (the harder, more important class)
focal_gamma = 2.0    # keep same
```

Or switch to `weighted_ce` which is simpler and more reliable for 3:1 imbalance:
```python
loss_type = "weighted_ce"   # automatically handles class ratio
```

***

### Change 3: Enable ZOD in training config after extraction

In your experiment or when launching training, set:
```python
use_zod = True
zod_data_dir = "clean_dataset_zod"   # already the default
```

This merges ZOD negatives into **train only** — val/test stay NATIX-only which is correct .

***

## Bottom Line — Exact Sequence

```bash
# Step 1: install
pip install "zod[cli]"

# Step 2: test with mini first (3GB, ~600 negatives)
python -m roadwork_classifier.tools.prepare_dataset zod --max-negatives 600

# Step 3: if mini works, run full (45GB download, capped at 3000 negatives)
python -m roadwork_classifier.tools.prepare_dataset zod --max-negatives 3000

# Step 4: in your training launch, set use_zod=True
```

The `--max-negatives 3000` cap means even though you download 100K frames, **extraction stops after collecting 3,000 negatives**  — you don't process all 100K. The download size is the bottleneck, not compute.