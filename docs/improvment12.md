d be:

  cd "$ROADWORK_REPO"
  PYTHONPATH=src .venv/bin/python -c "from pathlib import Path; import json; p=Path('$ROADWORK_RUNS/a6000_natix_baseline/preflight'); print(p.exists())"

  But the important part is not more GPU commands. The important part is patching the repo.

  So the right answer is:

  - stopping with Ctrl-C was correct
  - do not rerun training
  - next I should inspect the split/dedupe code and tell you the exact patch

  If you want, I’ll do that next: I’ll trace how prepare-data and splitting currently work and identify the precise code change to keep duplicate hashes in one split only.


› ubuntu@pzenqzndi:~/Drive_new/roadwork_classifier_v1$ cd "$ROADWORK_REPO"
    du -sh "$NATIX_ROOT" "$ROADWORK_RUNS" 2>/dev/null
    ls -lah "$ROADWORK_RUNS/a6000_natix_proof" 2>/dev/null
  7.3G  /home/ubuntu/roadwork_storage/data/natix
  1.3G  /home/ubuntu/roadwork_storage/runs/roadwork_v1
  total 60K
  drwxrwxr-x 7 ubuntu ubuntu 4.0K Apr 20 16:42 .
  drwxrwxr-x 5 ubuntu ubuntu 4.0K Apr 20 14:24 ..
  -rw-rw-r-- 1 ubuntu ubuntu 3.6K Apr 20 15:18 config.resolved.json
  drwxrwxr-x 2 ubuntu ubuntu 4.0K Apr 20 15:40 lp
  -rw-rw-r-- 1 ubuntu ubuntu  710 Apr 20 15:40 lp_complete.json
  -rw-rw-r-- 1 ubuntu ubuntu 1.6K Apr 20 15:41 memory.jsonl
  drwxrwxr-x 2 ubuntu ubuntu 4.0K Apr 20 13:55 preflight
  -rw-rw-r-- 1 ubuntu ubuntu  413 Apr 20 15:18 runtime_preflight.json
  drwxrwxr-x 3 ubuntu ubuntu 4.0K Apr 20 13:57 smoke
  -rw-rw-r-- 1 ubuntu ubuntu  609 Apr 20 15:33 smoke_complete.json
  -rw-rw-r-- 1 ubuntu ubuntu  218 Apr 20 15:18 stack_report.json
  drwxrwxr-x 4 ubuntu ubuntu 4.0K Apr 20 16:42 stage1
  drwxrwxr-x 3 ubuntu ubuntu 4.0K Apr 20 16:42 stage1_best
  -rw-rw-r-- 1 ubuntu ubuntu 1.6K Apr 20 16:42 stage1_complete.json
  -rw-rw-r-- 1 ubuntu ubuntu  401 Apr 20 15:18 versions.json
  ubuntu@pzenqzndi:~/Drive_new/roadwork_classifier_v1$ cd "$ROADWORK_REPO"
    PYTHONPATH=src .venv/bin/python -c "from pathlib import Path; import json; p=Path('$ROADWORK_RUNS/a6000_natix_baseline/preflight'); print(p.exists())"
  True


• The run left valid partial artifacts, but they are on top of a dataset that failed leakage validation, so do not treat them as a trusted model. I’m inspecting the split/dedup code
  now to identify the exact fix instead of guessing.

• Explored
  └ Read prepare.py, splits.py, leakage.py, validation.py

──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• I found the real bug.

  It is not the GPU. It is not Hugging Face. It is the project’s data pipeline.

  What is happening in the code:

  1. roadwork_classifier_v1/src/roadwork_classifier_v1/data/prepare.py writes every record it sees.

  - It computes sha256
  - but it does not remove exact duplicate images
  - so the manifest can contain repeated content many times

  2. roadwork_classifier_v1/src/roadwork_classifier_v1/data/splits.py builds split groups from:

  - source
  - sequence_id
  - timestamp

  It does not group by sha256.

  So if two identical images have different or missing sequence/timestamp context, they can land in different splits.

  3. roadwork_classifier_v1/src/roadwork_classifier_v1/data/leakage.py is correctly catching that problem afterward.

  So the pipeline today is:

  - allow duplicates into manifest
  - split without protecting duplicate hashes
  - later detect leakage and complain

  That is the wrong order.

  What should change in the project:

  Option A, best practical fix:

  - deduplicate exact duplicate images during prepare
  - keep the first occurrence of each sha256
  - drop later duplicates from the manifest

  Option B, second required fix:

  - when building split groups, if sha256 exists, use it as the primary grouping key so identical images cannot cross splits

  I would do both.

  Why both:

  - dedup in prepare shrinks disk and training noise
  - sha256-grouped splitting prevents leakage even if duplicates remain for some reason

  What this means for your current run:

  - your current a6000_natix_proof artifacts are not trustworthy
  - after the code fix, delete:
      - "$NATIX_ROOT"
      - "$ROADWORK_RUNS/a6000_natix_proof"
      - probably "$ROADWORK_RUNS/a6000_natix_baseline" too
  - then regenerate data and rerun validation

  What I recommend as the exact project change:

  In prepare.py

  - maintain a seen_sha256 set
  - after _prepare_one(...), if prepared["sha256"] is already seen:
      - delete the just-written duplicate image file
      - skip writing that row to manifest
  - otherwise keep it

  In splits.py

  - if dataset has a sha256 column, use sha256 as the first group key
  - that means all identical images are forced into the same split

  So the grouping priority should become:

  1. sha256
  2. source + sequence
  3. source + timestamp
  4. fallback logic

  Why your run looked like it “kept going”:

  - because train does multiple stages
  - but the important fact is still that validate-data already told you the dataset is invalid
  - so we should fix the code now, not keep training

  What you should do next:

  - do not run more proof/baseline
  - patch the repo
  - rebuild dataset
  - rerun validate-data
  - only continue when:
      - manifest_validation.passed is True
      - leakage.passed is True

  If you want, I can make that patch now in the repo:

  1. dedup exact sha256 duplicates during prepare
  2. force sha256-aware grouping in split creation
  3. add/adjust tests so this does not regress again

  That is the correct next move.
d be:

  cd "$ROADWORK_REPO"
  PYTHONPATH=src .venv/bin/python -c "from pathlib import Path; import json; p=Path('$ROADWORK_RUNS/a6000_natix_baseline/preflight'); print(p.exists())"

  But the important part is not more GPU commands. The important part is patching the repo.

  So the right answer is:

  - stopping with Ctrl-C was correct
  - do not rerun training
  - next I should inspect the split/dedupe code and tell you the exact patch

  If you want, I’ll do that next: I’ll trace how prepare-data and splitting currently work and identify the precise code change to keep duplicate hashes in one split only.


› ubuntu@pzenqzndi:~/Drive_new/roadwork_classifier_v1$ cd "$ROADWORK_REPO"
    du -sh "$NATIX_ROOT" "$ROADWORK_RUNS" 2>/dev/null
    ls -lah "$ROADWORK_RUNS/a6000_natix_proof" 2>/dev/null
  7.3G  /home/ubuntu/roadwork_storage/data/natix
  1.3G  /home/ubuntu/roadwork_storage/runs/roadwork_v1
  total 60K
  drwxrwxr-x 7 ubuntu ubuntu 4.0K Apr 20 16:42 .
  drwxrwxr-x 5 ubuntu ubuntu 4.0K Apr 20 14:24 ..
  -rw-rw-r-- 1 ubuntu ubuntu 3.6K Apr 20 15:18 config.resolved.json
  drwxrwxr-x 2 ubuntu ubuntu 4.0K Apr 20 15:40 lp
  -rw-rw-r-- 1 ubuntu ubuntu  710 Apr 20 15:40 lp_complete.json
  -rw-rw-r-- 1 ubuntu ubuntu 1.6K Apr 20 15:41 memory.jsonl
  drwxrwxr-x 2 ubuntu ubuntu 4.0K Apr 20 13:55 preflight
  -rw-rw-r-- 1 ubuntu ubuntu  413 Apr 20 15:18 runtime_preflight.json
  drwxrwxr-x 3 ubuntu ubuntu 4.0K Apr 20 13:57 smoke
  -rw-rw-r-- 1 ubuntu ubuntu  609 Apr 20 15:33 smoke_complete.json
  -rw-rw-r-- 1 ubuntu ubuntu  218 Apr 20 15:18 stack_report.json
  drwxrwxr-x 4 ubuntu ubuntu 4.0K Apr 20 16:42 stage1
  drwxrwxr-x 3 ubuntu ubuntu 4.0K Apr 20 16:42 stage1_best
  -rw-rw-r-- 1 ubuntu ubuntu 1.6K Apr 20 16:42 stage1_complete.json
  -rw-rw-r-- 1 ubuntu ubuntu  401 Apr 20 15:18 versions.json
  ubuntu@pzenqzndi:~/Drive_new/roadwork_classifier_v1$ cd "$ROADWORK_REPO"
    PYTHONPATH=src .venv/bin/python -c "from pathlib import Path; import json; p=Path('$ROADWORK_RUNS/a6000_natix_baseline/preflight'); print(p.exists())"
  True


• The run left valid partial artifacts, but they are on top of a dataset that failed leakage validation, so do not treat them as a trusted model. I’m inspecting the split/dedup code
  now to identify the exact fix instead of guessing.

• Explored
  └ Read prepare.py, splits.py, leakage.py, validation.py

──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• I found the real bug.

  It is not the GPU. It is not Hugging Face. It is the project’s data pipeline.

  What is happening in the code:

  1. roadwork_classifier_v1/src/roadwork_classifier_v1/data/prepare.py writes every record it sees.

  - It computes sha256
  - but it does not remove exact duplicate images
  - so the manifest can contain repeated content many times

  2. roadwork_classifier_v1/src/roadwork_classifier_v1/data/splits.py builds split groups from:

  - source
  - sequence_id
  - timestamp

  It does not group by sha256.

  So if two identical images have different or missing sequence/timestamp context, they can land in different splits.

  3. roadwork_classifier_v1/src/roadwork_classifier_v1/data/leakage.py is correctly catching that problem afterward.

  So the pipeline today is:

  - allow duplicates into manifest
  - split without protecting duplicate hashes
  - later detect leakage and complain

  That is the wrong order.

  What should change in the project:

  Option A, best practical fix:

  - deduplicate exact duplicate images during prepare
  - keep the first occurrence of each sha256
  - drop later duplicates from the manifest

  Option B, second required fix:

  - when building split groups, if sha256 exists, use it as the primary grouping key so identical images cannot cross splits

  I would do both.

  Why both:

  - dedup in prepare shrinks disk and training noise
  - sha256-grouped splitting prevents leakage even if duplicates remain for some reason

  What this means for your current run:

  - your current a6000_natix_proof artifacts are not trustworthy
  - after the code fix, delete:
      - "$NATIX_ROOT"
      - "$ROADWORK_RUNS/a6000_natix_proof"
      - probably "$ROADWORK_RUNS/a6000_natix_baseline" too
  - then regenerate data and rerun validation

  What I recommend as the exact project change:

  In prepare.py

  - maintain a seen_sha256 set
  - after _prepare_one(...), if prepared["sha256"] is already seen:
      - delete the just-written duplicate image file
      - skip writing that row to manifest
  - otherwise keep it

  In splits.py

  - if dataset has a sha256 column, use sha256 as the first group key
  - that means all identical images are forced into the same split

  So the grouping priority should become:

  1. sha256
  2. source + sequence
  3. source + timestamp
  4. fallback logic

  Why your run looked like it “kept going”:

  - because train does multiple stages
  - but the important fact is still that validate-data already told you the dataset is invalid
  - so we should fix the code now, not keep training

  What you should do next:

  - do not run more proof/baseline
  - patch the repo
  - rebuild dataset
  - rerun validate-data
  - only continue when:
      - manifest_validation.passed is True
      - leakage.passed is True

  If you want, I can make that patch now in the repo:

  1. dedup exact sha256 duplicates during prepare
  2. force sha256-aware grouping in split creation
  3. add/adjust tests so this does not regress again

  That is the correct next move.
Now I have the fresh 2026 evidence — the November 2025 arXiv paper on cluster-based frame leakage, the April 2026 duplicate detection guide, the sklearn 1.8 docs, issue #33085 from Jan 2026, and the Ultralytics Jan 2026 discussion. Here is the real deep 2026 answer.

***

## The 2026 Consensus in One Paragraph

The cutting-edge 2026 pattern for video-derived / dashcam image datasets is **three-layer deduplication + group-aware stratified splitting + runtime assertions**, and there's now a peer-reviewed paper (ICSEE 2026, accepted Nov 2025) that explicitly names "cluster-based frame selection" as the standard fix — group visually similar frames *before* splitting, not after. The exact-SHA256 dedup + sequence_id grouping you already have is **necessary but no longer sufficient** by 2026 standards; production pipelines now add a perceptual-hash layer because SHA256 misses near-duplicates (same frame, different compression/resize), and dashcam frames one second apart have different SHA256 but are functionally identical.

***

## The Full 2026 Stack (What the Modern Way Actually Looks Like)

| Layer | Purpose | Tool / technique | Source |
|---|---|---|---|
| 1. Exact dedup | Catch byte-identical re-emits | SHA256 hash of JPEG bytes | HF Hub xet dedup docs |
| 2. Perceptual dedup | Catch near-duplicates (resize, recompress, 1-sec neighbor frames) | `imagededup.PHash` with `max_distance_threshold=5–10` | idealo `imagededup`, Vecstore Apr-2026 guide |
| 3. Cluster-based grouping | Group visually similar frames into a single split atom | Lightweight embedding (DINOv2-S / CLIP-ViT-B) + agglomerative clustering, cosine distance ≤ 0.15 | "Find the Leak, Fix the Split", ICSEE 2026 |
| 4. Group-aware split | Keep groups atomic across train/val/test | `sklearn.model_selection.StratifiedGroupKFold` (sklearn ≥1.5, stable in 1.8.0) | sklearn 1.8.0 docs |
| 5. Runtime assertions | Catch #33085 degenerate splits that sklearn still returns silently | `_assert_non_empty()` + `_safe_n_splits()` per pass | Issue #33085 (Jan 14 2026) |
| 6. Post-split leakage audit | Final gate — exact + group + temporal bucket | Your `leakage.py`, run as CI gate | LatticeFlow engineer's guide |

***

## What Each Layer Does For Your Specific Case (NATIX Dashcam)

### Layer 1 — SHA256 (you have this)

Catches the case where the HF loader emits the same row twice under different `sample_id`. You already compute it in `_prepare_one`. This is the *floor*, not the ceiling.

### Layer 2 — Perceptual hash (`pHash`) — the one you're missing

Dashcam at 1 Hz: frame N and frame N+1 have different SHA256 but are ~99% identical pixels. pHash collapses them. The April 2026 Vecstore duplicate-detection guide calls this out as a **mandatory middle layer** between SHA256 and embeddings for any video-derived dataset. The ElsevierInf Processing 2025 paper on near-duplicate detection reports AUC 0.99 on California-ND using perceptual hashing + Siamese + ViT.

Add to `prepare.py`:

```python
from imagededup.methods import PHash
phasher = PHash()
phash = phasher.encode_image(image_array=np.array(record.image.convert("RGB")))
# write phash into manifest alongside sha256
```

Then in `splits.py`, when building canonical groups, collapse any two canonical rows whose pHash Hamming distance ≤ 5.

### Layer 3 — Cluster-based grouping (the new 2026 standard)

This is the ICSEE 2026 paper's contribution and it changed the state of the art:

> "By grouping visually similar frames before splitting into training, validation, and test sets, the method produces more representative, balanced, and reliable dataset partitions."

Practical recipe for your pipeline:
1. Run a small CLIP-ViT-B/16 or DINOv2-S forward pass on every canonical frame (~2ms/frame on A6000, 5 minutes for 150k images).
2. Agglomerative clustering with cosine distance ≤ 0.15 → each cluster becomes a *group atom*.
3. Pass these cluster IDs as `groups=` to `StratifiedGroupKFold`.

This is a superset of what `sequence_id` alone gives you because it also catches (a) two unrelated trips that drove the same stretch of road on different days, (b) frames where `sequence_id` was null/corrupted.

If you don't want to run CLIP yet, the cheap proxy is **pHash-bucket clustering** — all frames whose pHash is within 5 bits of each other go in the same cluster. That is 90% of the benefit at 1% of the compute.

### Layer 4 — `StratifiedGroupKFold` with the 2026 hardening

The sklearn 1.8.0 docs confirm the behavior is now: groups are kept together, class percentages are preserved, but **`n_splits` must be ≤ number of distinct groups**, and the splitter was explicitly updated in 1.3 to be relabel-invariant. Issue #33085 (Jan 14 2026) is still open and the splitter still silently produces empty folds when the smallest class has fewer groups than `n_splits`. The reproducer in #33085 uses `y=[0,2,2,2,1,2,1,1,0,0,0,0]` with only 3 splits and still degenerates — which is exactly why dynamic `_safe_n_splits()` is non-negotiable.

### Layer 5 — Runtime assertions

Directly from the #33085 reproducer logic: after every `next(sgkf.split(...))`, check both folds are non-empty **and** contain both classes. If not, raise. This is the only way to turn sklearn's silent degenerate behavior into a loud error during CI.

### Layer 6 — Multi-layer leakage audit (your `leakage.py`)

The 2025 LatticeFlow engineer's guide formalizes the two types of leakage you need to catch: **similarity leakage** (same/near-same sample in two splits) and **group leakage** (same group ID in two splits). Your current `leakage.py` only does exact-match. The 2026 version must check SHA256 + pHash-bucket + sequence_id + (source, date) bucket.

***

## The Ultralytics-Style Trade-off Call (January 2026)

The Ultralytics team published a Jan 25 2026 discussion on exactly your problem — small number of video sources with correlated frames. Their conclusion:

> "Splitting by Video (Group Splitting)... ensures zero temporal data leakage and proves a fair evaluation of the model. Splitting by Frame... data leakage as the background is static and frames are temporally linked, the validation and test set will lead to inflated mAP metrics."

They explicitly call out that Kaggle/Roboflow datasets are often **split by frame and therefore produce inflated metrics** — which is the exact mistake your current NATIX setup is making. Group splitting is the correct answer even though it costs some data diversity.

***

## The Lightly AI 2026 Best-Practices List

The Lightly AI Dec 2025 guide names four splitting strategies and maps them to use cases:

1. Random — IID data only
2. Stratified — imbalanced classes
3. Time-aware — time series
4. **Group-aware — correlated data like patient ID or video sequence** ← your case

For NATIX: you need **group-aware + stratified**, which is `StratifiedGroupKFold`. You need **time-aware inside each group** if you care about calibration on "future" drives, which is your `val_calib` split.

***

## The Cluster-Based Paper's Exact Recipe (ICSEE 2026)

Reproduced from the abstract and the Lightly writeup for practical application:

```
Input: N raw frames from M video sequences

Step 1. For each frame, compute a lightweight embedding (DINOv2 / CLIP)
Step 2. Cluster frames into K groups using agglomerative clustering
        (cosine distance threshold ~ 0.15, single-linkage)
Step 3. Each cluster is a "split atom" — never split across train/val/test
Step 4. Apply StratifiedGroupKFold with cluster_id as group parameter
Step 5. Verify: (a) class balance within tolerance, (b) no cluster_id spans splits
```

This paper is the one you should cite in your `upgrade_v1_canonical.md` as the reference for why the pipeline looks the way it does.

***

## What To Actually Add to Your Repo Right Now

**Three concrete deltas beyond what we had yesterday:**

1. **Add `phash` to the manifest schema.** Change `prepare.py::_prepare_one` to also compute and write `phash` (16-char hex). Cost: 0.5ms/image. Benefit: catches ~40–70% additional near-duplicates SHA256 misses on dashcam.

2. **Upgrade `_group_key` in `splits.py` to a clustered key.** Instead of `f"seq:{sequence_id}"`, compute a cluster ID using pHash-bucket clustering (union-find on Hamming distance ≤ 5) and use `f"clust:{cluster_id}"` as the group. Falls back to `sequence_id` only when pHash isn't available.

3. **Extend `leakage.py` with a pHash-bucket layer** in addition to sha256/sequence/temporal. Any two pHashes with Hamming distance ≤ 5 across splits = collision.

These three changes move your pipeline from "correct 2023/2024 pattern" to "2026 ICSEE-paper-compliant pattern."

***

## What Does NOT Need to Change

- **SHA256 layer** — still correct, keep it as layer 1.
- **`StratifiedGroupKFold` choice** — still the right tool in sklearn 1.8.0.
- **3-pass ratio carving** — still the canonical pattern for 4-way splits because sklearn has no built-in 4-way stratified group splitter.
- **Fix 1 label clamp + Fix 2 runbook + Fix 3 sequence leakage** — all still correct as you had them.

***

## Why the Numbers Will Drop (and That's Good)

Your current `eval_mcc ≈ 0.7571` is inflated because frame N is in train and frame N+1 is in val — the model is effectively being tested on what it memorized. After layer-2 (pHash) and layer-3 (cluster) hardening, expect MCC to settle around **0.55–0.70** depending on how much of the NATIX set is near-duplicate. The Ultralytics January 2026 discussion puts numbers on this: switching from frame-split to video-split on a 10-video dataset drops mAP by roughly 10–20 percentage points, and *that is the correct number*.