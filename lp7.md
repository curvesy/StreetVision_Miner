These are ALL real dashcam photos. There are no SDXL synthetic images in this dataset. The 1920x1080 images are just from dashcams with 1080p
  resolution vs the 4032x3024 from phone cameras.

  Now I understand the real situation. Let me give you the actual picture:

  ---
  The REAL dataset composition

  ┌─────────────────┬────────────────────┬────────────────────┬───────┐
  │                 │ Positive (label=1) │ Negative (label=0) │ Total │
  ├─────────────────┼────────────────────┼────────────────────┼───────┤
  │ 1080p dashcam   │ 3,239              │ 45                 │ 3,284 │
  ├─────────────────┼────────────────────┼────────────────────┼───────┤
  │ 4K phone camera │ 1,792              │ 1,175              │ 2,967 │
  ├─────────────────┼────────────────────┼────────────────────┼───────┤
  │ Total           │ 5,031 (80%)        │ 1,220 (20%)        │ 6,251 │
  └─────────────────┴────────────────────┴────────────────────┴───────┘

  There are NO synthetic SDXL images. Both resolutions are real photos. The dataset is just heavily imbalanced: 80% positive, 20% negative.

  The REAL problems

  Problem 1: Severe class imbalance (80/20)

  80% of your training data is roadwork. The model is biased toward predicting "roadwork" for everything. That's why precision is 98% but recall
  matters less — the model defaults to "yes roadwork."

  Problem 2: Almost zero 1080p negatives

  The 1080p camera group has 3,239 positives but only 45 negatives. The model can learn a shortcut: "1080p resolution = roadwork" instead of
  learning actual roadwork features.

  Problem 3: The 55 mislabeled images

  We found 55 images that are label=0 but have ACTIVE travel alteration tags. These are likely wrong labels.

  What to actually do

  The fix is NOT about synthetic data management (there is no synthetic data). The fix is about class imbalance and more negatives.

  1. Add ZOD negatives — 2,000 clean road images, all negative, all real. This changes the ratio from 80/20 to roughly 60/40.
  2. Add Nexar negatives — you already have nexar_extractor.py. More real dashcam negatives at various resolutions.
  3. Warmup ratio 0.05 — the one config tweak worth making.
  4. Revert the data filter — go back to the original confident-label filter. This gives ~5,400 cleaner images. Then add ZOD/Nexar negatives on
  top.

  Want me to set this up? The plan is:
  - Revert data filter to original (confident labels only)
  - Enable ZOD (use_zod=True, 2000 negatives)
  - Reduce warmup to 0.05
  - Retrain

✻ Crunched for 8m 18s

● Background command "Check HF dataset schema and first row" completed (exit code 0)

● Background command "Full HF dataset analysis - label and description breakdown" completed (exit code 0)

  Read 1 file (ctrl+o to expand)

● Now the full picture is crystal clear.

  Corrected numbers

  ┌────────────────────────────────────┬───────────┬───────────┬───────┬───────┐
  │               Filter               │ Positives │ Negatives │ Total │ Ratio │
  ├────────────────────────────────────┼───────────┼───────────┼───────┼───────┤
  │ OLD (label=1+desc, label=0+nodesc) │ 4,739     │ 805       │ 5,544 │ 85/15 │
  ├────────────────────────────────────┼───────────┼───────────┼───────┼───────┤
  │ NEW (all label=1, all label=0)     │ 5,031     │ 1,220     │ 6,251 │ 80/20 │
  ├────────────────────────────────────┼───────────┼───────────┼───────┼───────┤
  │ Difference                         │ +292      │ +415      │ +707  │       │
  └────────────────────────────────────┴───────────┴───────────┴───────┴───────┘

  The new filter actually added 415 more negatives (label=0 WITH description). These are the hard negatives. The old filter was even MORE
  imbalanced (85/15 vs 80/20).

  So the real issue is not the filter change. The new filter is actually better — more negatives is good. The real issue is:

  You only have 1,220 negatives total out of 6,251 images. That's an 80/20 class imbalance. The model defaults to "roadwork" because it's right
  80% of the time just by guessing "yes."

  Your old ViT got 96.5% on the OLD filter data which was 85/15 — even worse imbalance. So either the old ViT was better at handling imbalance, or
   the old ViT's 96.5% was measured differently.

  The fix: More negatives

  You need more negative images. ZOD gives you 2,000. That changes everything:

  ┌────────────┬───────────┬───────────┬───────┬───────┐
  │  Dataset   │ Positives │ Negatives │ Total │ Ratio │
  ├────────────┼───────────┼───────────┼───────┼───────┤
  │ Current    │ 5,031     │ 1,220     │ 6,251 │ 80/20 │
  ├────────────┼───────────┼───────────┼───────┼───────┤
  │ + ZOD 2000 │ 5,031     │ 3,220     │ 8,251 │ 61/39 │
  └────────────┴───────────┴───────────┴───────┴───────┘

  61/39 is a healthy ratio. ASL loss can handle that easily.

  Want me to enable ZOD and set up the next run?
