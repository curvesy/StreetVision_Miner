  ---
  Complete GPU Rental Guide — Every Step, Nothing Missing

  What's already done in the code (committed + 1 pending fix):
  - 13 experiments configured in experiments.py (apex, grids, fallbacks)
  - Greedy soup bug fixed (val_calib → val_model in run.py — needs commit)
  - pyproject.toml + requirements.txt inside roadwork_classifier/
  - All 4 CLI entry points working: roadwork-train, roadwork-predict, roadwork-ensemble, roadwork-prepare
  - NATIX metrics at MCC-swept threshold (natix_mcc_opt, natix_accuracy_opt)
  - Ensemble classifier, uniform/greedy soup for full models, enhanced calibration

  What you need to do: commit the fix, push, then run on GPU.

  ---
  Step 0: Commit & Push (on your local machine NOW)

  cd ~/projects/driver
  git add roadwork_classifier/train/run.py
  git commit -m "fix: greedy soup uses val_model instead of val_calib"
  git push

  ---
  Step 1: SSH into GPU + Clone

  ssh user@your-gpu-ip
  nvidia-smi                    # note CUDA version (12.4 or 12.6)

  git clone https://github.com/Si-36/drive_new.git
  cd drive_new

  ---
  Step 2: Create venv + Install Everything

  python3 -m venv roadwork_classifier/.venv
  source roadwork_classifier/.venv/bin/activate

  # Install PyTorch — MATCH your CUDA version from nvidia-smi
  # CUDA 12.6:
  pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
  # CUDA 12.4:
  # pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu124

  # Install package (editable mode) — this installs all deps from pyproject.toml
  pip install -e roadwork_classifier/

  # Install exact pinned versions for reproducibility
  pip install -r roadwork_classifier/requirements.txt

  ---
  Step 3: Verify Everything Works

  # Test CUDA
  python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}, VRAM:
  {torch.cuda.get_device_properties(0).total_mem/1e9:.0f}GB')"

  # Test imports
  python -c "from roadwork_classifier.train.run import main; print('Import OK')"

  # Test experiment loads correctly
  python -c "
  from roadwork_classifier.config.experiments import get_experiment
  cfg = get_experiment('dinov3h_apex')
  print(f'Experiment: {cfg.run_name}')
  print(f'  Image: {cfg.image_size}px, LoRA r={cfg.lora_r}, targets={cfg.target_modules}')
  print(f'  Batch: {cfg.batch_size}x{cfg.grad_accum}={cfg.batch_size*cfg.grad_accum}')
  print(f'  Epochs: {cfg.epochs_peft} PEFT + {cfg.epochs_partial} partial')
  print(f'  Loss: {cfg.loss_type}, alpha={cfg.focal_alpha}')
  print(f'  Soup: {cfg.soup_strategy} k={cfg.save_top_k}')
  "

  # Test CLIs
  roadwork-train --help
  roadwork-prepare --help

  ---
  Step 4: HuggingFace Auth + Download Dataset

  huggingface-cli login
  # Paste your HF token when prompted

  # Download NATIX dataset → clean_dataset/ directory
  # This: downloads from HF, fixes 55 mislabels, splits train/test
  python -m roadwork_classifier.tools.prepare_dataset natix

  # Verify
  ls clean_dataset/train/positive_cases/ | wc -l
  ls clean_dataset/train/negative_cases/ | wc -l
  # Should see ~8000 train + ~2000 test images total

  ---
  Step 5: Smoke Test (5 min)

  python -m roadwork_classifier.train.run smoke --experiment dinov3_minimal
  # Expected: "Smoke test passed!"

  ---
  Step 6: LR Grid Search (~3 GPU hours)

  # 3 experiments, 10 epochs each, PiSSA init (fast)
  python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_5e5
  python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_1e4
  python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_2e4

  # Compare results — pick best MCC:
  for d in runs/dinov3h_apex_lr_*; do
    echo "=== $(basename $d) ==="
    python -c "
  import json
  try:
    m = json.load(open('$d/val_metrics_stage1.json'))
    print(f'  MCC={m.get(\"eval_mcc\",0):.4f}  AUROC={m.get(\"eval_auroc\",0):.4f}  Acc={m.get(\"eval_accuracy\",0):.4f}')
  except: print('  (not finished)')
  "
  done

  DECISION: If the winning LR is NOT 1e-4, edit experiments.py:
  nano roadwork_classifier/config/experiments.py
  # Find dinov3h_apex → change lr_peft= to the winning value

  ---
  Step 7: Full DINOv3 Apex (~10-14 GPU hours)

  # Choose based on your GPU VRAM:
  #   48GB+ (A100/A6000):  dinov3h_apex      (518px) ← use this
  #   24GB  (4090/3090):   dinov3h_apex_384   (384px) ← fallback

  python -m roadwork_classifier.train.run train --experiment dinov3h_apex

  What runs automatically:
  1. EVA init (~10-15 min data-driven SVD)
  2. Stage 1: 80 epochs LoRA r64 all-linear @ 518px, EMA, CutMix, focal loss
  3. Stage 2: 15 epochs partial FT (last 6 blocks), LLRD decay=0.92
  4. Uniform soup of top-8 Stage 2 checkpoints
  5. Enhanced calibration (Venn-ABERS + Beta + Platt)
  6. Test eval on 10% held-out set

  What to watch first 5 epochs:
  - Loss decreasing? Good.
  - MCC > 0.50 by epoch 3? Good.
  - natix_accuracy_opt > natix_accuracy? Threshold sweep working.
  - grad_norm consistently > 3.0? LR too high → use 5e-5.

  If CUDA OOM:
  python -m roadwork_classifier.train.run train --experiment dinov3h_apex_384

  If interrupted: Just re-run the same command — sentinel files auto-resume.

  ---
  Step 8: C-RADIOv4 Apex (Optional, ~13-17 GPU hours)

  Only if DINOv3 didn't hit 97%+ alone, OR you want the ensemble for 98-99%.

  # LR grid first
  python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_5e5
  python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_1e4
  python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_2e4

  # Compare, update LR if needed, then:
  python -m roadwork_classifier.train.run train --experiment cradiov4h_apex

  ---
  Step 9: Ensemble (CPU only, free)

  python -m roadwork_classifier.infer.ensemble \
    --run-dirs runs/dinov3h_apex runs/cradiov4h_apex \
    --images clean_dataset/test/positive_cases/*.jpg clean_dataset/test/negative_cases/*.jpg \
    --output runs/ensemble_results.json

  ---
  Step 10: Save Results

  # FROM YOUR LOCAL MACHINE — copy everything back:
  scp -r user@gpu-ip:~/drive_new/runs/ ./runs_gpu/

  # Or push just the small metrics (not model weights):
  git add runs/*/val_metrics_*.json runs/*/test_metrics.json runs/*/config_resolved.json
  git commit -m "Training results"
  git push

  ---
  Time Budget

  ┌──────────────────────┬───────────┬──────────────────────────────┐
  │        Phase         │ GPU Hours │          Can Skip?           │
  ├──────────────────────┼───────────┼──────────────────────────────┤
  │ Setup + smoke        │ 0.2h      │ No                           │
  ├──────────────────────┼───────────┼──────────────────────────────┤
  │ DINOv3 LR grid (r64) │ ~3h       │ No                           │
  ├──────────────────────┼───────────┼──────────────────────────────┤
  │ DINOv3 full apex     │ ~10-14h   │ No                           │
  ├──────────────────────┼───────────┼──────────────────────────────┤
  │ C-RADIOv4 LR grid    │ ~3h       │ Yes if short on time         │
  ├──────────────────────┼───────────┼──────────────────────────────┤
  │ C-RADIOv4 full apex  │ ~10-14h   │ Yes if DINOv3 hits 97%+      │
  ├──────────────────────┼───────────┼──────────────────────────────┤
  │ Ensemble             │ 0h (CPU)  │ Only if you ran both         │
  ├──────────────────────┼───────────┼──────────────────────────────┤
  │ Total                │ ~26-34h   │ Minimum ~13h for DINOv3 only │
  └──────────────────────┴───────────┴──────────────────────────────┘
