Missing After Smoke Works
  These are needed for full training:

  5. LP stage
     Need: head-only warmup, separate runs/<run>/lp/, LP metric gate, save head state.
  6. Stage 1 PEFT
     Need: WSD training, auto-resume only from Stage 1 checkpoints, EMA, memory telemetry, trainability assertions.
  7. Stage 1 soup
     Need: uniform same-run PEFT soup first, greedy only for heterogeneous candidates.
  8. Stage 2 partial unfreeze
     Need: unfreeze last N blocks, cosine schedule, LLRD groups, strict artifact handling.
  9. Calibration pipeline
     Current v1 only has temperature calibrator.
     Need: fit on val_calib, ECE gate, threshold selection, fallback behavior, save artifacts.
  10. Evaluation action
     Need: artifact-safe evaluator that refuses silent fallback from Stage 2 to Stage 1.

