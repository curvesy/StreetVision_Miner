i used dinvo v3 and do deep research on 2026 and also after you said all index last 3 masage my agent said this plan is that cover all :
Context

 After 3 days of augmentation work, dinov3h_max plateaus at 88% NATIX accuracy. AUROC=0.92 — the model CAN discriminate but outputs wrong
 confidence levels. This is a calibration/confidence problem, NOT data or augmentation.

 Root causes (confirmed by lp55-lp59 + full codebase audit + cross-verification):
 1. Loss function backwards — weighted_ce with 80/20 split → punishes FP 4x > FN → threshold 0.91
 2. Head has no nonlinear capacity — single linear layer 2048→2
 3. LR too low — 2e-5 with LLRD 0.90
 4. Full-FT save/load bug — save_peft_model() on non-PEFT model → crash on resume
 5. ema_decay base.py default 0.9999 — too slow for small datasets (should be 0.9995)
 6. Greedy soup double-dips on val_model — data leakage (should use val_calib)
 7. attach_metadata was missing for natix — domain tagging returned unknown for all samples

 Already fixed in current code (items 1-4, 7): experiments.py, dinov3.py, run.py, adapters.py, datasets.py

 ---
 Remaining Changes — 2 Files (items 5-6)

 File 1: roadwork_classifier/config/base.py — Fix ema_decay default

 # Line 556: Change default from 0.9999 to 0.9995
 ema_decay: float = field(default=0.9995, ...)   # was 0.9999

 At 0.9999, EMA needs ~10,000 steps to converge. With ~250 steps/epoch and 30-40 epochs (7,500-10,000 steps), the EMA model barely converges.
 0.9995 has half-life of ~1,386 steps (converges at ~epoch 14). All dinov3h_* experiments already override to 0.9995, but any new experiment
 using defaults gets the broken value.

 File 2: roadwork_classifier/train/run.py — Fix greedy soup data leakage

 Soup's val_fn uses ds["val_model"] (line ~440) — same split used for checkpoint selection during training. This is double-dipping. Fix: use
 val_calib instead.

 # Line ~440 in greedy soup val_fn:
 # FROM:
 logits, labels, _ = evaluator.collect_logits(ds["val_model"])

 # TO:
 logits, labels, _ = evaluator.collect_logits(ds["val_calib"])

 ---
 Already Done in Current Code (DO NOT REDO)

 These were implemented in the previous session and are committed:

 ┌───────────────────────────────────────────────┬────────────────┬──────────────┐
 │                    Change                     │      File      │    Status    │
 ├───────────────────────────────────────────────┼────────────────┼──────────────┤
 │ weighted_ce → ASL, LR 5e-5, early_stopping 20 │ experiments.py │ ✅ Committed │
 ├───────────────────────────────────────────────┼────────────────┼──────────────┤
 │ 2-layer MLP head + attention pooling          │ dinov3.py      │ ✅ Committed │
 ├───────────────────────────────────────────────┼────────────────┼──────────────┤
 │ Full-FT save/load fix (3 locations)           │ run.py         │ ✅ Committed │
 ├───────────────────────────────────────────────┼────────────────┼──────────────┤
 │ attn_pool in PEFT save/load                   │ adapters.py    │ ✅ Committed │
 ├───────────────────────────────────────────────┼────────────────┼──────────────┤
 │ attach_metadata(ds, source="natix")           │ datasets.py    │ ✅ Committed │
 └───────────────────────────────────────────────┴────────────────┴──────────────┘

 ---
 What We're NOT Changing (verified claims from other agents)

 ┌──────────────────────────────────┬─────────────────────┬──────────────────────────────────────────────────────────────────────────────────┐
 │              Claim               │       Verdict       │                                       Why                                        │
 ├──────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
 │ natix_reward **3 is wrong        │ FALSE               │ This IS the actual NATIX validator formula. The cubic is intentional.            │
 ├──────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
 │ EMA on_evaluate called before    │ FALSE               │ Docstring in ema.py says "AFTER the eval loop finishes". Checkpoints save EMA    │
 │ eval                             │                     │ weights correctly.                                                               │
 ├──────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
 │ ASL loss not normalized for grad │ FALSE               │ make_compute_loss_func properly sums then divides by num_items_in_batch.         │
 │  accum                           │                     │                                                                                  │
 ├──────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
 │ tag_domain not called in train   │ FALSE               │ Called via attach_metadata() inside load_natix_dataset().                        │
 │ path                             │                     │                                                                                  │
 ├──────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
 │ Metadata fusion needed at        │ FALSE               │ NATIX validator sends only image (base64 JPEG) in ImageSynapse. No metadata at   │
 │ inference                        │                     │ inference.                                                                       │
 ├──────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
 │ adam_beta2=0.999 should be 0.98  │ TRUE but low        │ Hardcoded in trainer_factory.py. Standard default, not blocking.                 │
 │                                  │ priority            │                                                                                  │
 ├──────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
 │ crop_scale_min=0.65 vs validator │ UNVERIFIABLE        │ No validator code in repo. Keep 0.65 for now, revisit after baseline             │
 │  0.2                             │                     │ established.                                                                     │
 ├──────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
 │ 3-layer head (2048→512→256→2)    │ OVER-ENGINEERING    │ Our 2-layer (2048→256→2) with GELU+LN is sufficient. Adding layers increases     │
 │                                  │                     │ risk of overfitting on small data.                                               │
 ├──────────────────────────────────┼─────────────────────┼──────────────────────────────────────────────────────────────────────────────────┤
 │ load_best_model_at_end           │ FALSE               │ on_train_end copies EMA → model AFTER training. Best checkpoint was saved with   │
 │ overwrites EMA                   │                     │ EMA weights during on_evaluate.                                                  │
 └──────────────────────────────────┴─────────────────────┴──────────────────────────────────────────────────────────────────────────────────┘

 ---
 Known Issues for Future Runs (not blocking dinov3h_max)

 1. Greedy soup double-dips on val_model → Fix in File 2 above
 2. ema_decay default 0.9999 → Fix in File 1 above
 3. dinov3h_max_dora soup skipped: ran_stage2=True → soup block skipped
 4. drop_path_rate never wired: Config field not passed to AutoModel.from_pretrained()
 5. Collator only handles pixel_values+labels: Will need update if metadata fusion added later

 ---
 GPU Setup — Complete Step-by-Step

 # ============================================================
 # STEP 1: Clone the repo
 # ============================================================
 git clone [https://github.com/Si-36/drive_new.git](https://github.com/Si-36/drive_new.git)
 cd drive_new

 # ============================================================
 # STEP 2: Create Python environment
 # ============================================================
 python3 -m venv .venv
 source .venv/bin/activate

 # ============================================================
 # STEP 3: Install PyTorch with CUDA first
 # ============================================================
 pip install torch==2.10.0 torchvision==0.25.0 --index-url [https://download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126)

 # ============================================================
 # STEP 4: Install all requirements
 # ============================================================
 pip install -r roadwork_classifier/requirements.txt

 # ============================================================
 # STEP 5: Download + clean the dataset (fixes 55 mislabels)
 # ============================================================
 python3 -m roadwork_classifier.tools.prepare_dataset natix
 # Creates clean_dataset/ — takes ~2-5 min

 # ============================================================
 # STEP 6: Verify GPU
 # ============================================================
 python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"

 # ============================================================
 # STEP 7: Delete old runs (head shape changed!)
 # ============================================================
 rm -rf runs/dinov3h_max/

 # ============================================================
 # STEP 8: Run dinov3h_max training
 # ============================================================
 python3 -m roadwork_classifier.train.run train --experiment dinov3h_max

 What to Watch During Training

 ┌───────┬─────────────────────┬────────┬────────┐
 │ Epoch │       Signal        │  Good  │  Bad   │
 ├───────┼─────────────────────┼────────┼────────┤
 │ 2     │ eval_loss           │ < 0.5  │ > 1.0  │
 ├───────┼─────────────────────┼────────┼────────┤
 │ 5-6   │ eval_best_threshold │ < 0.80 │ > 0.87 │
 ├───────┼─────────────────────┼────────┼────────┤
 │ 10    │ natix_accuracy      │ > 90%  │ < 88%  │
 ├───────┼─────────────────────┼────────┼────────┤
 │ 15    │ natix_reward        │ > 0.50 │ < 0.44 │
 ├───────┼─────────────────────┼────────┼────────┤
 │ 40    │ natix_accuracy      │ > 93%  │ < 90%  │
 └───────┴─────────────────────┴────────┴────────┘

 Key signal: if eval_best_threshold drops from 0.91 → below 0.80 by epoch 6, the ASL fix is working.

 After dinov3h_max: Next Experiments

 # After dinov3h_max finishes successfully:
 python3 -m roadwork_classifier.train.run train --experiment dinov3h_final

 # After dinov3h_final:
 python3 -m roadwork_classifier.train.run train --experiment dinov3h_max_dora

 ┌─────────┬──────────────────────────────────────────────┬─────────────────────────┐
 │  Step   │                  Experiment                  │ Expected natix_accuracy │
 ├─────────┼──────────────────────────────────────────────┼─────────────────────────┤
 │ 1 (now) │ dinov3h_max                                  │ 93-96%                  │
 ├─────────┼──────────────────────────────────────────────┼─────────────────────────┤
 │ 2       │ dinov3h_final (DoRA 60+20 epochs)            │ 96-98%                  │
 ├─────────┼──────────────────────────────────────────────┼─────────────────────────┤
 │ 3       │ dinov3h_max_dora (DoRA + CutMix + heavy aug) │ 96-98%                  │
 ├─────────┼──────────────────────────────────────────────┼─────────────────────────┤
 │ 4       │ dinov3h_max_518 (518px)                      │ 98-99%+                 │
 └─────────┴──────────────────────────────────────────────┴─────────────────────────┘

 Verification

 1. eval_best_threshold < 0.75 → loss fix worked
 2. natix_accuracy > 93% → improvement confirmed
 3. Test resume: kill and restart to verify save/load fix
 4. Compare with old ViT baseline (96.45%)
 [https://github.com/Si-36/Drive_new/tree/main/roadwork_classifier](https://github.com/Si-36/Drive_new/tree/main/roadwork_classifier) index last two massages from this chat and tell me eval is this good ??