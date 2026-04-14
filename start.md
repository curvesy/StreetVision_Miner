or r64 (3 experiments, ~3h total) is essential — the Jan 2026 LoRA survey (arXiv:2601.22708) confirms LR is the #1 hyperparameter
   for LoRA. Getting it wrong wastes 18 hours on the full run.
  - The r16 grid (3 more experiments) is optional — the March 2026 paper already shows r64 >> r16 by +6pp on datasets > 5K samples. Your dataset
  is ~10K. Running r16 is just for confirmation. Skip it to save 3 hours.

  Is the dinov3h_apex_448 fix necessary?

  No. You only need it if you have a ~32GB GPU that can't do 518px but can do more than 384px. Since you're renting, you'll likely get an A100
  (80GB) or A6000 (48GB), so you'll use dinov3h_apex at 518px directly. If you get a 24GB GPU, use dinov3h_apex_384.

  Everything else in the code: verified good

  The experiments, losses, metrics, trainer, soup, calibration, EMA, ensemble — all check out. No bugs.

  ---
  Complete Corrected Guide — Copy-Paste Ready

  # ===== Phase 1: System Setup =====

  ssh user@your-gpu-ip
  nvidia-smi   # verify GPU

  git clone https://github.com/Si-36/drive_new.git
  cd drive_new

  python3 -m venv roadwork_classifier/.venv
  source roadwork_classifier/.venv/bin/activate

  # Install PyTorch (check your CUDA version with nvidia-smi)
  pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126

  # Install package + pinned deps
  pip install -e roadwork_classifier/
  pip install -r roadwork_classifier/requirements.txt

  # Verify
  python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
  python -c "from roadwork_classifier.train.run import main; print('Import OK')"


  # ===== Phase 2: Auth & Data =====

  huggingface-cli login
  # Paste your HF token

  python -c "from datasets import load_dataset; ds = load_dataset('natix-network-org/roadwork', split='train[:10]'); print(f'Dataset OK: {len(ds)}
   samples')"


  # ===== Phase 3: Smoke Test (5 min) =====

  python -m roadwork_classifier.train.run smoke --experiment dinov3_minimal

  # If it prints "Smoke test passed!" — you're good.


  # ===== Phase 4: LR Grid Search (3 GPU hours) =====
  # Only r64 — skip r16, not worth it for your dataset size.

  python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_5e5
  python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_1e4
  python -m roadwork_classifier.train.run train --experiment dinov3h_apex_lr_2e4

  # Compare results:
  for d in runs/dinov3h_apex_lr_*; do
    echo "=== $(basename $d) ==="
    cat "$d/val_metrics_stage1.json" 2>/dev/null | python -c "
  import sys,json
  m=json.load(sys.stdin)
  print(f'  MCC={m.get(\"eval_mcc\",\"?\"):.4f}  AUROC={m.get(\"eval_auroc\",\"?\"):.4f}  Acc={m.get(\"eval_accuracy\",\"?\"):.4f}')
  " 2>/dev/null || echo "  (not finished)"
  done

  # Pick the LR with the best MCC. If it's NOT 1e-4, edit experiments.py:
  #   nano roadwork_classifier/config/experiments.py
  #   Find dinov3h_apex → change lr_peft= to the winning value


  # ===== Phase 5: Full DINOv3 Apex (~10-14h) =====

  python -m roadwork_classifier.train.run train --experiment dinov3h_apex

  # If CUDA OOM → use 384px fallback:
  # python -m roadwork_classifier.train.run train --experiment dinov3h_apex_384

  # This runs: 80ep LoRA → 15ep full FT → uniform soup → calibration → test eval
  # All results auto-saved to runs/dinov3h_apex/


  # ===== Phase 6: C-RADIOv4 LR Grid + Apex (~13-17h) =====

  python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_5e5
  python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_1e4
  python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_2e4

  # Compare, update LR if needed, then:
  python -m roadwork_classifier.train.run train --experiment cradiov4h_apex


  # ===== Phase 7: Ensemble =====

  python -m roadwork_classifier.infer.ensemble \
    --run-dirs runs/dinov3h_apex runs/cradiov4h_apex \
    --images path/to/test/images/*.jpg \
    --output ensemble_results.json


  # ===== Phase 8: Save & Push =====

  git add runs/
  git commit -m "Training results: dinov3h_apex + cradiov4h_apex + ensemble"
  git push

  Time Budget

  ┌───────────────────────────┬───────────┬──────────────────────────────┐
  │           Phase           │ GPU Hours │          Can Skip?           │
  ├───────────────────────────┼───────────┼──────────────────────────────┤
  │ Smoke test                │ 0.1h      │ No                           │
  ├───────────────────────────┼───────────┼──────────────────────────────┤
  │ DINOv3 LR grid (r64 only) │ ~3h       │ No                           │
  ├───────────────────────────┼───────────┼──────────────────────────────┤
  │ DINOv3 full apex          │ ~10-14h   │ No                           │
  ├───────────────────────────┼───────────┼──────────────────────────────┤
  │ C-RADIOv4 LR grid         │ ~3h       │ Yes if short on time         │
  ├───────────────────────────┼───────────┼──────────────────────────────┤
  │ C-RADIOv4 full apex       │ ~10-14h   │ Yes if DINOv3 hits 97%+      │
  ├───────────────────────────┼───────────┼──────────────────────────────┤
  │ Ensemble                  │ 0h (CPU)  │ Only if you ran both         │
  ├───────────────────────────┼───────────┼──────────────────────────────┤
  │ Total                     │ ~26-34h   │ Minimum ~13h for DINOv3 only │
  └───────────────────────────┴───────────┴──────────────────────────────┘

  Quick Decision Tree

  - Got 48GB+ GPU (A100/A6000)? → Use dinov3h_apex (518px)
  - Got 24GB GPU (4090/3090)? → Use dinov3h_apex_384 (384px)
  - Short on time? → Skip Phase 6 entirely, just run DINOv3 apex
  - DINOv3 hits 97%+? → You might not even need the ensemble
