Roadwork Classifier — Complete Plan to 99%                                                                                                       
                                                        
 Context

 Problem: DINOv3-H+ (840M params) with LoRA is stuck at 90%. The old ViT-Base (86M) full FT on clean_dataset/ gets 96.5%.

 3 Root Causes (confirmed by code analysis + multiple agent reviews):
 1. Augmentation too aggressive — 9 heavy augs always-on (MotionBlur, Shadow, Compression, ToGray, CoarseDropout + strong BrightnessContrast 0.3
 + crop_scale 0.4) vs old ViT's 3 mild augs. Destroys signal on 6K images.
 2. ASL gamma hardcoded — gamma_neg=4.0 in losses.py ignores config. With 80/20 imbalance, over-suppresses the scarce negative class gradient.
 3. LoRA r=8 too restrictive — Only 0.31% params trainable in Stage 1. Stage 2 full FT helps but starts from a weak adapter checkpoint.

 NATIX scoring: reward = (0.5 * MCC + 0.5 * accuracy) ^ 3 at hard threshold 0.50. No metadata at inference — only images.

 Dataset: 6,251 real images (ALL real, no synthetic). Two camera domains:
 - Dashcam 1920x1080: 3,284 images (99% positive, only 45 negatives)
 - Phone 4032x3024: 2,967 images (60/40 split)
 - 55 mislabeled: label=0 but active travel_alteration tags

 Target: 90% now → 97% Phase 1 → 98% Phase 2 → 99% Phase 3

 ---
 Previously Completed (Steps 1-10)

 - local_data_dir in base.py + datasets.py
 - adapter_method="none" bug fix in run.py
 - Stage 2 full FT after LoRA merge
 - unfreeze_last_n_blocks n=-1 fix in dinov3.py
 - Soup uses val_calib (not val_model)
 - Stage 2 condition != 0 (not > 0)
 - valid_range: (-1, 48) for unfreeze_last_n
 - Cleanlab integration in find_errors.py
 - evaluate_run() loads Stage 2 > soup > Stage 1
 - NATIX metrics added to Trainer live logs (metrics.py)

 ---
 DO NOW — 8 Steps Before Training

 Step 1: Add 4 config fields to base.py

 File: roadwork_classifier/config/base.py

 Add in DATA AUGMENTATION section:
 use_heavy_aug: bool = field(
     default=False,
     metadata={"doc": "Gate dashcam-specific heavy augs (MotionBlur, Shadow, Compression, ToGray). Off by default for small datasets."}
 )
 crop_scale_min: float = field(
     default=0.7,
     metadata={"doc": "Minimum scale for RandomResizedCrop. 0.7=mild, 0.4=aggressive.", "valid_range": (0.1, 1.0)}
 )

 Add in LOSS FUNCTION section:
 asl_gamma_neg: float = field(
     default=4.0,
     metadata={"doc": "ASL negative gamma. 4.0 for extreme imbalance (95/5+), 2.0 for moderate (70/30).", "valid_range": (0.0, 10.0)}
 )
 asl_gamma_pos: float = field(
     default=1.0,
     metadata={"doc": "ASL positive gamma. Usually 0.0 or 1.0.", "valid_range": (0.0, 5.0)}
 )

 Step 2: Rewrite transforms.py — gate heavy augs, use config values

 File: roadwork_classifier/data/transforms.py

 Replace build_train_transform to:
 - Read crop_scale_min from config (was hardcoded 0.4)
 - Reduce BrightnessContrast from 0.3 to 0.2
 - Reduce HueSaturationValue (sat/val 20→15, p 0.3→0.2)
 - Gate MotionBlur, ImageCompression, RandomShadow, ToGray behind use_heavy_aug flag
 - Keep GaussianBlur gated by existing use_blur
 - Keep CoarseDropout gated by existing use_coarse_dropout

 def build_train_transform(image_mean, image_std, size, config):
     crop_scale_min = getattr(config, 'crop_scale_min', 0.7)
     use_heavy_aug = getattr(config, 'use_heavy_aug', False)

     transforms = [
         A.RandomResizedCrop(size=(size, size), scale=(crop_scale_min, 1.0), interpolation=1),
         A.HorizontalFlip(p=0.5),
         A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
         A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=15, val_shift_limit=15, p=0.2),
     ]

     if getattr(config, 'use_blur', True):
         transforms.append(A.GaussianBlur(blur_limit=3, p=0.15))

     if use_heavy_aug:
         transforms += [
             A.MotionBlur(blur_limit=(3, 7), p=0.2),
             A.ImageCompression(quality_range=(65, 95), p=0.3),
             A.RandomShadow(shadow_roi=(0, 0.4, 1, 1), num_shadows_limit=(1, 2), p=0.2),
             A.ToGray(p=0.05),
         ]

     if getattr(config, 'use_coarse_dropout', False):
         transforms.append(A.CoarseDropout(..., p=0.1))

     transforms += [A.Normalize(mean=image_mean, std=image_std), ToTensorV2()]
     return A.Compose(transforms)

 Step 3: Fix ASL gamma in losses.py — read from config

 File: roadwork_classifier/model/losses.py

 Change the asl block (~line 167-171):
 # BEFORE (hardcoded):
 return AsymmetricLossSingleLabel(gamma_pos=1.0, gamma_neg=4.0, eps=0.1)

 # AFTER (reads config):
 return AsymmetricLossSingleLabel(
     gamma_pos=getattr(config, 'asl_gamma_pos', 1.0),
     gamma_neg=getattr(config, 'asl_gamma_neg', 4.0),
     eps=0.1,
 )

 Also fix weighted_ce to not use hardcoded 0.83/0.17:
 # AFTER:
 pos_ratio = 0.61 if getattr(config, 'use_zod', False) else 0.80
 neg_ratio = 1.0 - pos_ratio
 weights = torch.tensor([1.0 / pos_ratio, 1.0 / neg_ratio])
 weights = weights / weights.sum()

 Step 4: Filter 55 mislabeled images in prepare_dataset.py

 File: roadwork_classifier/tools/prepare_dataset.py

 After loading each row, skip images where label=0 but travel_alteration contains active values like "Partially Blocked", "Blocked", "Lane
 Closure", etc. These 55 images are confirmed mislabeled — they show actual roadwork but are labeled negative.

 # Active travel_alteration values that indicate roadwork
 ACTIVE_ALTERATIONS = {"Partially Blocked", "Blocked", "Lane Closure", "Detour", "Narrowed"}

 # In the processing loop:
 if label == 0:
     ta = row.get("travel_alteration", "")
     if any(val in ta for val in ACTIVE_ALTERATIONS):
         # Relabel as positive (mislabeled negative)
         label = 1

 Step 5: Add NATIX-fixed threshold metrics to evaluator.py

 File: roadwork_classifier/train/evaluator.py

 After the existing threshold sweep, always compute and print metrics at threshold=0.50:
 natix_preds = (probs[:, 1] > 0.50).astype(int)
 metrics["natix_accuracy"] = accuracy_score(labels, natix_preds)
 metrics["natix_mcc"] = matthews_corrcoef(labels, natix_preds)
 metrics["natix_f1"] = f1_score(labels, natix_preds)
 natix_reward = (0.5 * metrics["natix_mcc"] + 0.5 * metrics["natix_accuracy"]) ** 3
 metrics["natix_reward_approx"] = natix_reward

 Step 6: Fix find_errors.py to scan train split

 File: roadwork_classifier/tools/find_errors.py

 Add --split argument defaulting to train instead of hardcoded val_model:
 parser.add_argument("--split", default="train", help="Split to analyze (train, val_model, test)")

 Step 7: Create dinov3h_simple_ft experiment

 File: roadwork_classifier/config/experiments.py

 Simple full fine-tune — proves DINOv3-H baseline before adding complexity:
 EXPERIMENTS["dinov3h_simple_ft"] = replace(
     DINOV3_H16,
     run_name="dinov3h_simple_ft",
     local_data_dir="clean_dataset",
     adapter_method="none",          # Full FT from epoch 1
     pooling="cls_mean",
     head_dropout=0.1,
     drop_path_rate=0.0,
     loss_type="ce",                 # Simple CE like old ViT
     label_smoothing=0.05,
     epochs_peft=30,
     lr_peft=2e-5,
     batch_size=16,
     grad_accum=2,                   # effective batch = 32
     warmup_ratio=0.05,
     weight_decay=0.05,
     lr_scheduler="cosine",
     grad_clip=1.0,
     epochs_partial=0,               # No Stage 2 — already full FT
     unfreeze_last_n=0,
     use_llrd=False,
     use_ema=True,
     ema_decay=0.999,
     use_calibration=True,
     calibration_method="domain_aware",
     soup_strategy="none",
     tta_eval="light",
     tta_infer="auto",
     use_heavy_aug=False,            # Mild augs only
     crop_scale_min=0.7,
     use_coarse_dropout=False,
     use_blur=True,
     mixing_mode="none",
     use_zod=True,
     zod_data_dir="zod_negatives",
     torch_compile=False,
     gradient_checkpointing=False,
     bf16=True,
 )

 Step 8: Update dinov3h_final experiment

 File: roadwork_classifier/config/experiments.py

 Full pipeline with all root causes fixed:
 EXPERIMENTS["dinov3h_final"] = replace(
     DINOV3_H16,
     run_name="dinov3h_final",
     local_data_dir="clean_dataset",
     adapter_method="dora",          # DoRA > LoRA at same param count
     lora_r=16,                      # was 8. DoRA r=16 ~ LoRA r=32
     lora_alpha=32,                  # keep alpha = 2*r
     lora_dropout=0.05,
     target_modules="auto",
     use_rslora=True,
     pooling="cls_mean",
     head_dropout=0.15,
     drop_path_rate=0.1,
     loss_type="asl",
     label_smoothing=0.03,
     asl_gamma_neg=2.0,              # was hardcoded 4.0 — too aggressive for 61/39
     asl_gamma_pos=0.0,              # standard for binary
     epochs_peft=60,
     lr_peft=1e-4,
     batch_size=32,
     grad_accum=1,
     warmup_ratio=0.05,              # was 0.10
     weight_decay=0.05,
     lr_scheduler="cosine",
     grad_clip=1.0,
     epochs_partial=20,
     unfreeze_last_n=-1,
     lr_partial=3e-5,                # was 2e-5
     use_llrd=True,
     llrd_decay=0.90,                # was 0.85 — gentler decay
     use_ema=True,
     ema_decay=0.9999,
     use_calibration=True,
     calibration_method="domain_aware",
     soup_strategy="greedy",         # was none
     save_top_k=5,
     tta_eval="light",
     tta_infer="auto",
     use_heavy_aug=False,            # Enable after 97%+ confirmed
     crop_scale_min=0.7,             # was hardcoded 0.4
     use_coarse_dropout=False,
     use_blur=True,
     mixing_mode="none",
     use_zod=True,
     zod_data_dir="zod_negatives",
     torch_compile=False,
     gradient_checkpointing=False,
     bf16=True,
 )

 ---
 DO LATER — After Phase 1+2 Results

 ┌────────────────────────────────┬─────────────────────────────────┬────────────────────────────────────────────────────────────────────────┐
 │              Item              │              When               │                                  Why                                   │
 ├────────────────────────────────┼─────────────────────────────────┼────────────────────────────────────────────────────────────────────────┤
 │ 518px native resolution        │ Phase 3 after 98%+ confirmed    │ DINOv3-H native is 518px. Current 224px loses detail. +1-2% expected   │
 │                                │                                 │ but 4x slower                                                          │
 ├────────────────────────────────┼─────────────────────────────────┼────────────────────────────────────────────────────────────────────────┤
 │ Enable use_heavy_aug=True      │ After 97%+ without it           │ Heavy augs help generalization but only after model learns clean       │
 │                                │                                 │ signal first                                                           │
 ├────────────────────────────────┼─────────────────────────────────┼────────────────────────────────────────────────────────────────────────┤
 │ WeightedRandomSampler          │ If class imbalance still hurts  │ Ensures every batch sees balanced classes. Complements loss            │
 │                                │ after ZOD                       │ reweighting                                                            │
 ├────────────────────────────────┼─────────────────────────────────┼────────────────────────────────────────────────────────────────────────┤
 │ Stratified val/test by camera  │ Before Phase 3                  │ Currently random split may over-represent phone images in val. Need    │
 │ type                           │                                 │ dashcam-specific metrics                                               │
 ├────────────────────────────────┼─────────────────────────────────┼────────────────────────────────────────────────────────────────────────┤
 │ CoarseDropout                  │ After 98%+                      │ Occlusion robustness, but can hurt if enabled too early                │
 └────────────────────────────────┴─────────────────────────────────┴────────────────────────────────────────────────────────────────────────┘

 ---
 REJECTED — With Reasons

 ┌─────────────────────┬─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
 │     Suggestion      │                                                      Why Skip                                                       │
 ├─────────────────────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ Metadata fusion     │ NATIX validator sends ONLY images at inference — no metadata available. Using travel_alteration as input = giving   │
 │ head                │ model the answer key during train that vanishes at test                                                             │
 ├─────────────────────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ CaRA adapter        │ Not in PEFT library. Standalone repo, would require vendoring custom code                                           │
 ├─────────────────────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ r=4 instead of r=8  │ MIDOG 2025 winner used r=8. No evidence r=4 better for binary                                                       │
 ├─────────────────────┼─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ drop_path_rate      │ Marginal. 0.1 is pretrained default. Ablate later if needed                                                         │
 │ 0.1→0.2             │                                                                                                                     │
 └─────────────────────┴─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

 ---
 Files Modified Summary

 ┌──────────────────────────────────────────────┬───────────────────────────────────────────────────────────────────────────────────────┐
 │                     File                     │                                        Changes                                        │
 ├──────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
 │ roadwork_classifier/config/base.py           │ Add use_heavy_aug, crop_scale_min, asl_gamma_neg, asl_gamma_pos fields                │
 ├──────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
 │ roadwork_classifier/data/transforms.py       │ Gate heavy augs behind use_heavy_aug, read crop_scale_min, reduce brightness/contrast │
 ├──────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
 │ roadwork_classifier/model/losses.py          │ ASL reads gamma from config, fix weighted_ce ratios                                   │
 ├──────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
 │ roadwork_classifier/tools/prepare_dataset.py │ Relabel 55 mislabeled images (label=0 + active travel_alteration)                     │
 ├──────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
 │ roadwork_classifier/train/evaluator.py       │ Add NATIX-fixed threshold (0.50) metrics                                              │
 ├──────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
 │ roadwork_classifier/tools/find_errors.py     │ Add --split arg, default to train                                                     │
 ├──────────────────────────────────────────────┼───────────────────────────────────────────────────────────────────────────────────────┤
 │ roadwork_classifier/config/experiments.py    │ New dinov3h_simple_ft + updated dinov3h_final                                         │
 └──────────────────────────────────────────────┴───────────────────────────────────────────────────────────────────────────────────────┘

 ---
 Expected Gains Per Fix

 ┌──────────────────────────────────────┬────────────────────┬────────────────┐
 │                 Fix                  │        File        │ Estimated Gain │
 ├──────────────────────────────────────┼────────────────────┼────────────────┤
 │ crop_scale 0.4→0.7 + gate heavy augs │ transforms.py      │ +3-4%          │
 ├──────────────────────────────────────┼────────────────────┼────────────────┤
 │ adapter_method="dora", r=8→16        │ experiments.py     │ +2-3%          │
 ├──────────────────────────────────────┼────────────────────┼────────────────┤
 │ asl_gamma_neg 4→2 reads config       │ losses.py          │ +1-2%          │
 ├──────────────────────────────────────┼────────────────────┼────────────────┤
 │ ZOD negatives (80/20→61/39 balance)  │ experiments.py     │ +1-2%          │
 ├──────────────────────────────────────┼────────────────────┼────────────────┤
 │ Fix 55 mislabeled images             │ prepare_dataset.py │ +0.5-1%        │
 ├──────────────────────────────────────┼────────────────────┼────────────────┤
 │ llrd_decay 0.85→0.90                 │ experiments.py     │ +1%            │
 ├──────────────────────────────────────┼────────────────────┼────────────────┤
 │ warmup_ratio 0.10→0.05               │ experiments.py     │ +0.5%          │
 ├──────────────────────────────────────┼────────────────────┼────────────────┤
 │ soup_strategy greedy (Phase 2)       │ experiments.py     │ +0.5%          │
 ├──────────────────────────────────────┼────────────────────┼────────────────┤
 │ 518px native (Phase 3)               │ experiments.py     │ +1-2%          │
 └──────────────────────────────────────┴────────────────────┴────────────────┘

 ---
 Execution Order

 Phase 1 — Simple Full FT (target: 97%+, ~2.5hrs on A6000)

 # 1. Prepare clean data with mislabel fix
 python3 -m roadwork_classifier.tools.prepare_dataset --output clean_dataset

 # 2. Smoke test
 python3 -m roadwork_classifier.train.run smoke --experiment dinov3_minimal

 # 3. Run simple full FT
 python3 -m roadwork_classifier.train.run train --experiment dinov3h_simple_ft

 Phase 2 — Full Pipeline (target: 98%+, ~8hrs)

 python3 -m roadwork_classifier.train.run train --experiment dinov3h_final

 Phase 3 — 518px Native (target: 99%, ~12hrs)

 # Create dinov3h_final_518 variant with size=518
 python3 -m roadwork_classifier.train.run train --experiment dinov3h_final_518

 Verification

 1. Syntax check: python3 -c "from roadwork_classifier.config.experiments import EXPERIMENTS; print(list(EXPERIMENTS.keys()))" — no import errors
 2. Config fields: Verify use_heavy_aug, crop_scale_min, asl_gamma_neg, asl_gamma_pos exist in TrainConfig
 3. Transforms: Confirm heavy augs are OFF when use_heavy_aug=False (print augmentation list at train start)
 4. ASL gamma: Confirm gamma_neg=2.0 appears in training logs (not hardcoded 4.0)
 5. NATIX metrics: Confirm natix_accuracy, natix_mcc, natix_reward_approx printed at eval
 6. Phase 1 target: Simple FT should reach 97%+ — if not, augmentation or data issue remains
 7. Phase 2 target: DoRA + Stage 2 full FT should reach 98%+
 8. Final target: 99% with 518px + calibration + TTA
