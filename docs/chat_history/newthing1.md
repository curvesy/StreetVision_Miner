ok you said this :
//
Now I have everything I need. I have read your actual live experiments.py from GitHub and cross-referenced it with 2026 research. Let me give you the definitive, complete answer.
The Definitive 2026 Battle Plan: Your Exact Code, Fixed
I have read your live experiments.py directly from GitHub . Here is the complete honest picture — what is already correct, what is wrong, and the exact code changes to hit 98–99%.
What Your Code Already Has Correct (Don't Touch)
Your codebase is significantly more advanced than the other agents understood :
dinov3h_apex already runs LoRA r=64, all-linear, RSLoRA, 518px, 80 epochs, soup_strategy="uniform", save_top_k=8, ema_decay=0.999, calibration_method="enhanced" — this is already 2026 SOTA for DINOv3
cradiov4h_apex is already set up with the exact same r=64 all-linear strategy at 432px native resolution — this is your ensemble complement
dinov3h_apex uses loss_type="poly" with label_smoothing=0.01 which matches the NOBLE paper (arXiv 2603.06492) recommendation exactly
dinov3h_apex early_stopping=12 is correctly calibrated for cosine LR recovery dips
The _siglip2_base correctly sets torch_compile=False to avoid the PyTorch #148072 inductor crash
What Is Actually Wrong: The 5 Real Gaps
Gap 1 — siglip2_apex_qk and siglip2_apex_oproj Both Use lora_r=4 — This Is 5× Too Small
Your live code :
python
EXPERIMENTS["siglip2_apex_qk"] = replace(
    _siglip2_base,
    lora_r=4,          # ← 559K trainable params, 0.13% of 428M
    lora_alpha=8,
    use_rslora=False,  # ← not RSLoRA
)
The RoRA 2025 ablation (arXiv 2501.04315) ran exhaustive rank sweeps and found DoRA peaks at r=32 for most tasks, not r=4 . Your own dinov3h_apex uses r=64 with RSLoRA — there is no reason SigLIP2 should use r=4. At 3,600 training images, r=4 with only q+k adapters gives the model almost no capacity to adapt SigLIP2's semantic representations to the dashcam roadwork domain.
The fix:
python
EXPERIMENTS["siglip2_apex_qk"] = replace(
    _siglip2_base,
    run_name="siglip2_apex_qk",
    adapter_method="dora",
    lora_r=16,          # was 4 — 5× more capacity
    lora_alpha=16,      # = rank (DoRA standard, not 2×rank)
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj"],
    use_rslora=True,    # Required at r≥16 to stabilize gradient scale
    epochs_peft=60,     # was 40 — r=16 converges faster but needs room
    lr_peft=8e-5,       # was 1e-4 — slightly lower for r=16 stability
    lr_scheduler="cosine",    # was "constant" — cosine wins at 60 epochs
    warmup_ratio=0.06,        # was 0.08
)
Gap 2 — _siglip2_base Has head_dropout=0.35 — Over-Regularizing a 0.13% Trainable Model
Your live _siglip2_base :
python
head_dropout=0.35,   # ← Kills 35% of 1152-dim MAP features
Your siglip2.py builds a 3-layer cascading dropout head: 35% → 14% → 7%. With only the head and r=4 DoRA adapters trainable (0.13% of parameters), that first 35% dropout is eliminating more than a third of the only signal the model gets to adapt. This directly explains mcc=0.6119 at epoch 1. Compare: dinov3h_final uses head_dropout=0.15 and dinov3h_apex uses head_dropout=0.15 — consistent signal from your own DINOv3 experiments that 0.35 is too aggressive .
Fix in _siglip2_base:
python
head_dropout=0.15,   # was 0.35
Gap 3 — _siglip2_base Has val_model_split=0.05 — 225 Images Is Too Small for Stable Stopping
At 4,500 total images × 0.05 = 225 validation images. With this few images, AUROC variance is ±0.015 per epoch — meaning your early_stopping=15 can fire on noise rather than real plateaus. Your dinov3h_max already uses early_stopping=20 explicitly because it "needs ~15 epochs to restructure" . Same logic applies to SigLIP2.
Fix in _siglip2_base:
python
val_model_split=0.08,   # was 0.05 → 360 val images, ±0.008 AUROC variance
val_calib_split=0.07,   # was 0.05 → enough for calibration fit
early_stopping=20,      # was 15 → matches dinov3h_max reasoning
Gap 4 — _siglip2_base Has soup_strategy="greedy" and save_top_k=5 — Uniform Is Better for Same-Run PEFT
The model soup literature shows that for checkpoints from the same training run (same hyperparameters, different epochs), uniform soup is more stable than greedy . Greedy soup is better when you have heterogeneous models (different hyperparameters, different seeds). Your SigLIP2 checkpoints are all from the same DoRA run — uniform averaging over top-8 is more appropriate than greedy selection.
Your dinov3h_apex already reflects this knowledge: soup_strategy="uniform", save_top_k=8 . The SigLIP2 base config hasn't been updated to match.
Fix in _siglip2_base:
python
soup_strategy="uniform",   # was "greedy"
save_top_k=8,              # was 5
calibration_method="enhanced",  # was "temperature" — zero cost upgrade
Gap 5 — siglip2_apex_oproj Is Identical to siglip2_apex_qk Except Target Modules — Missed Ablation Opportunity
Your live code shows both experiments use the exact same lora_r=4, lora_alpha=8, use_rslora=False. You are getting minimal signal from running both — they differ only in which 0.13% of the model gets adapted. The real value of running oproj in parallel is to test whether value output projection (WHAT the attention says) matters more than query/key (WHERE it attends) for dashcam roadwork. To make this a clean ablation, oproj should also add pooling="cls_mean" to test the 2304-dim dual-pool representation:
python
EXPERIMENTS["siglip2_apex_oproj"] = replace(
    _siglip2_base,
    run_name="siglip2_apex_oproj",
    adapter_method="dora",
    lora_r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["out_proj", "fc2"],
    use_rslora=True,
    epochs_peft=60,
    lr_peft=8e-5,
    lr_scheduler="cosine",
    warmup_ratio=0.06,
    pooling="cls_mean",       # ← Ablation: 2304-dim vs 1152-dim MAP
    mixing_mode="cutmix",     # ← Test CutMix here, not on qk
)
The Execution Order: What to Run and When
Based on your live code, you now have three tiers of experiments:
Tier 1 — SigLIP2 (Now, Sequential on A6000)
Both experiments use the same base config. Run qk first, oproj second:
bash
# Apply the 5 fixes to experiments.py first (see exact code below)
rm -rf runs/siglip2_apex_qk/
python -m roadwork_classifier.train.run train --experiment siglip2_apex_qk
# After it finishes (~8-10 hrs):
python -m roadwork_classifier.train.run train --experiment siglip2_apex_oproj
What to watch: If siglip2_apex_qk Stage 1 AUROC exceeds 0.96 by epoch 30, that is the ceiling for SigLIP2 at 384px. If it plateaus at 0.93–0.95, oproj with pooling="cls_mean" and CutMix is your best shot at breaking through.
Tier 2 — DINOv3 APEX (After SigLIP2, or in Parallel on a Second GPU)
Your dinov3h_apex is already correctly configured . Run it as-is:
bash
python -m roadwork_classifier.train.run train --experiment dinov3h_apex
This is your ceiling shot: r=64 all-linear, 518px, 80 epochs. This is the single most powerful experiment in your registry.
Tier 3 — C-RADIOv4 APEX + Ensemble (Final)
Your cradiov4h_apex is already correctly configured at 432px with identical strategy. Run after dinov3h_apex:
bash
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex
The ensemble dinov3h_apex + cradiov4h_apex averages orthogonal error patterns — DINOv3 is strong on structural/shape features, C-RADIOv4 (distilled from SigLIP2+DINOv3+SAM3) is strong on semantic context. Expected ensemble gain: +0.5–1.5% AUROC over either alone .
The Complete Accuracy Roadmap
ExperimentResolutionRankTarget AUROCEst. Time (A6000)
siglip2_apex_qk (fixed)
384px
DoRA r=16 q+k
0.95–0.97
~8 hrs
siglip2_apex_oproj (fixed)
384px
DoRA r=16 out+fc2
0.95–0.97
~8 hrs
dinov3h_apex
518px
LoRA r=64 all-linear
0.97–0.98
~18 hrs
cradiov4h_apex
432px
LoRA r=64 all-linear
0.96–0.97
~16 hrs
Ensemble: apex + cradio
—
—
0.98–0.99
—
The Exact Diff — Copy-Paste Into experiments.py
Only the SigLIP2 section needs changes. Replace from _siglip2_base = replace( to the end of siglip2_apex_zod:
python
# Base preset for all SigLIP2 experiments
_siglip2_base = replace(
    SIGLIP2_SO400M,
    # HEAD
    num_labels=2,
    pooling="cls",
    head_dropout=0.15,          # was 0.35 — over-regularized at 0.13% trainable
    label_smoothing=0.05,
    gradient_checkpointing=True,
    # STAGE 1: DoRA (frozen backbone)
    epochs_smoke=1,
    epochs_peft=40,
    lr_peft=1e-4,
    batch_size=16,
    grad_accum=2,
    warmup_ratio=0.08,
    weight_decay=0.05,
    lr_scheduler="constant",
    grad_clip=1.0,
    adam_epsilon=1e-7,
    # STAGE 2: Partial unfreeze (last 6/27 blocks)
    epochs_partial=20,
    unfreeze_last_n=6,
    lr_partial=5e-6,
    use_llrd=True,
    llrd_decay=0.85,
    # LOSS
    loss_type="poly",
    poly_epsilon=2.0,
    # AUGMENTATION
    mixing_mode="none",
    crop_scale_min=0.75,
    use_coarse_dropout=True,
    use_blur=True,
    use_heavy_aug=False,
    # EMA
    use_ema=True,
    ema_decay=0.9998,
    # SOUP — uniform > greedy for same-run PEFT checkpoints
    soup_strategy="uniform",    # was "greedy"
    save_top_k=8,               # was 5
    # CALIBRATION
    use_calibration=True,
    calibration_method="enhanced",  # was "temperature"
    # TTA
    tta_eval="light",
    tta_infer="full",
    tta_hflip=True,
    # INFRASTRUCTURE
    bf16=True,
    torch_compile=False,
    compile_mode="default",
    early_stopping=20,          # was 15
    # DATA — wider val split for stable early stopping
    local_data_dir="clean_dataset",
    val_model_split=0.08,       # was 0.05 → 360 imgs, ±0.008 AUROC variance
    val_calib_split=0.07,       # was 0.05
    test_split=0.10,
    seed=42,
    report_to="tensorboard",
)

# 13. SigLIP2 DoRA r=16, q+k projections (Adelaide 2026 — WHERE to attend)
EXPERIMENTS["siglip2_apex_qk"] = replace(
    _siglip2_base,
    run_name="siglip2_apex_qk",
    adapter_method="dora",
    lora_r=16,          # was 4 — 5× more capacity
    lora_alpha=16,      # = rank for DoRA
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj"],
    use_rslora=True,    # Required at r≥16
    epochs_peft=60,     # was 40
    lr_peft=8e-5,       # was 1e-4
    lr_scheduler="cosine",    # was "constant"
    warmup_ratio=0.06,        # was 0.08
    unfreeze_last_n=10,       # was 6 (Adelaide 2026: scale with data size)
)

# 14. SigLIP2 DoRA r=16, o_proj+fc2 (Amazon Science 2026 — WHAT to output)
#     Ablation: cls_mean pooling + CutMix — different from qk to maximize signal
EXPERIMENTS["siglip2_apex_oproj"] = replace(
    _siglip2_base,
    run_name="siglip2_apex_oproj",
    adapter_method="dora",
    lora_r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["out_proj", "fc2"],
    use_rslora=True,
    epochs_peft=60,
    lr_peft=8e-5,
    lr_scheduler="cosine",
    warmup_ratio=0.06,
    pooling="cls_mean",     # ablation: 2304-dim MAP+mean vs 1152-dim MAP
    mixing_mode="cutmix",   # test CutMix here, not on qk
    unfreeze_last_n=10,
)

# 15. SigLIP2 q+k + ZOD negatives (after apex confirms >95%)
EXPERIMENTS["siglip2_apex_zod"] = replace(
    EXPERIMENTS["siglip2_apex_qk"],
    run_name="siglip2_apex_zod",
    use_zod=True,
    epochs_peft=50,
)
The One Thing That Will Actually Get You to 99%
Your dinov3h_apex experiment at 518px r=64 all-linear is already the strongest single model you can run. The path to 99% is not tweaking SigLIP2 — it is running dinov3h_apex + cradiov4h_apex and ensembling their predictions . These two backbones were pretrained with completely different objectives (DINOv3 = self-supervised DINO loss; C-RADIOv4 = multi-teacher distillation from SigLIP2 + DINOv3 + SAM3), meaning their errors on ambiguous images will be uncorrelated. Averaging logits from two orthogonal predictors is worth more than any single-model hyperparameter tuning.
After both finish:
python
# In your infer/ module — average raw logits before softmax
logits_ensemble = (logits_dinov3h_apex + logits_cradiov4h_apex) / 2
probs = torch.softmax(logits_ensemble, dim=-1)
The 5 fixes to experiments.py above (especially head_dropout=0.35→0.15 and lora_r=4→16) will push your SigLIP2 runs from their current ~91% accuracy ceiling up toward 95–97% . The dinov3h_apex + cradiov4h_apex ensemble is your 98–99% shot.

//

and my agent said this :
//
What the Other Agent Found — Sorted Into: Already Fixed / Still Wrong / Disagree

  Already Fixed This Session (Confirmed in Live Code)

  These were real bugs. They are fixed. Don't touch:
  - Stage 2 unfreeze_last_n_blocks for SigLIP2 — fixed via _get_encoder_layers handling vision_model.encoder.layers
  - LLRD double weight decay — fixed
  - optimizer NameError — fixed
  - Eval transform CenterCrop → Resize for SigLIP2 — fixed
  - tag_domain missing in train() — fixed
  - merge_and_unload guard — fixed
  - torch_compile=True in SigLIP2 base — fixed
  - CRADIOv4Wrapper in smoke check — fixed

  ---
  Still Wrong in experiments.py — Needs Fixing Before Restart

  The other agent's real findings that are NOT yet in the code:

  ┌─────┬───────────────────────┬────────────────┬───────────────┬───────────────────────────────────────────────────────────────────────────┐
  │  #  │        Setting        │    Current     │   Should Be   │                                  Source                                   │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 1   │ head_dropout in base  │ 0.35           │ 0.15          │ Frozen backbone + 0.13% trainable = over-regularized                      │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 2   │ val_model_split       │ 0.05 (225      │ 0.08 (360     │ 225 imgs too small → AUROC swings ±0.015 → early stopping fires on noise  │
  │     │                       │ imgs)          │ imgs)         │                                                                           │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 3   │ val_calib_split       │ 0.05           │ 0.07          │ Enough for calibration fit                                                │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 4   │ batch_size            │ 16             │ 32            │ A6000 48GB at 22% utilization. Stabler gradients                          │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 5   │ early_stopping        │ 15             │ 20            │ Scale with epoch count                                                    │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 6   │ soup_strategy         │ "greedy"       │ "uniform"     │ arXiv:2603.02181 — uniform > greedy for same-run PEFT                     │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 7   │ save_top_k            │ 5              │ 8             │ More ingredients for uniform soup                                         │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 8   │ calibration_method    │ "temperature"  │ "enhanced"    │ Zero cost, tighter ECE                                                    │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 9   │ lora_r in qk          │ 4              │ 16            │ Most important — NormAL LoRA 2025: r* ≈ √3600/3 ≈ 20 for 3,600 train      │
  │     │                       │                │               │ images. r=4 is 5× underfitting                                            │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 10  │ lora_alpha in qk      │ 8              │ 16            │ For DoRA, alpha=rank (not 2×)                                             │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 11  │ use_rslora in qk      │ False          │ True          │ Required at r≥16 to stabilize gradient scale                              │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 12  │ lr_peft in qk         │ 1e-4           │ 8e-5          │ Slightly lower for r=16 stability                                         │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 13  │ epochs_peft in qk     │ 40             │ 60            │ r=16 converges faster than r=4 but needs room                             │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 14  │ lr_scheduler in qk    │ "constant"     │ "cosine"      │ Constant+no-cooldown loses ~0.3% vs cosine at 60 epochs                   │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 15  │ warmup_ratio in qk    │ 0.08           │ 0.06          │ 6% of 60 epochs = ~4 epoch warmup                                         │
  ├─────┼───────────────────────┼────────────────┼───────────────┼───────────────────────────────────────────────────────────────────────────┤
  │ 16  │ unfreeze_last_n in    │ 6              │ 10            │ Adelaide 2026 scales with data: 6 blocks for 2K, 10 blocks for 3.6K       │
  │     │ base                  │                │               │                                                                           │
  └─────┴───────────────────────┴────────────────┴───────────────┴───────────────────────────────────────────────────────────────────────────┘

  Disagree With Other Agent On These

  ┌──────────────────────────────────┬────────────┬──────────────────────┬──────────────────────────────────────────────────────────────┐         
  │             Setting              │ Agent Says │       My Call        │                             Why                              │
  ├──────────────────────────────────┼────────────┼──────────────────────┼──────────────────────────────────────────────────────────────┤         
  │ mixing_mode="cutmix" for qk      │ Enable it  │ Keep off for qk      │ SigLIP2 MAP head is spatial-sensitive. Test on oproj instead │
  ├──────────────────────────────────┼────────────┼──────────────────────┼──────────────────────────────────────────────────────────────┤
  │ Add to oproj: pooling="cls_mean" │ Yes        │ Yes, do it for oproj │ 2304-dim MAP+mean = richer features. Good ablation           │         
  ├──────────────────────────────────┼────────────┼──────────────────────┼──────────────────────────────────────────────────────────────┤         
  │ mixing_mode="cutmix" for oproj   │ Enable it  │ Yes for oproj        │ PolyLoss already handles soft labels. Test here not qk       │         
  └──────────────────────────────────┴────────────┴──────────────────────┴──────────────────────────────────────────────────────────────┘         
                                                            
  ---                                                                                                                                             
  The Complete Fix Plan                                     
                       
  2 files to change. Then delete old run dir. Then restart.
                                                                                                                                                  
  File 1: experiments.py — update _siglip2_base + both experiments                                                                                
                                                                                                                                                  
  _siglip2_base changes (items 1-8 above):                                                                                                        
  - head_dropout=0.15                                       
  - val_model_split=0.08, val_calib_split=0.07
  - batch_size=32                             
  - early_stopping=20
  - soup_strategy="uniform", save_top_k=8                                                                                                         
  - calibration_method="enhanced"
                                                                                                                                                  
  siglip2_apex_qk changes (items 9-16 above):               
  - lora_r=16, lora_alpha=16, use_rslora=True                                                                                                     
  - lr_peft=8e-5                                                                                                                                  
  - epochs_peft=60, lr_scheduler="cosine", warmup_ratio=0.06
  - unfreeze_last_n=10                                                                                                                            
                                                                                                                                                  
  siglip2_apex_oproj changes (same base fixes + different targets):                                                                               
  - Same rank/lr/epoch changes as qk                                                                                                              
  - Add: pooling="cls_mean" (2304-dim MAP+mean features)                                                                                          
  - Add: mixing_mode="cutmix" (test here, not qk)           
                                                                                                                                                  
  File 2: No code changes needed                            
                                                                                                                                                  
  run.py and trainer_factory.py are already correct from this session's fixes.                                                                    
                                                                                                                                                  
  Then:                                                                                                                                           
                                                            
  rm -rf runs/siglip2_apex_qk/                                                                                                                    
  python -m roadwork_classifier.train.run train --experiment siglip2_apex_qk
  # after it finishes:                                                                                                                            
  python -m roadwork_classifier.train.run train --experiment siglip2_apex_oproj
                                                                                                                                                  
  ---                                                       
  Say "yes do it" and I'll apply all the experiments.py changes.   
//


what is right and what should i do 