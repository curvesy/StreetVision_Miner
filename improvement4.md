# All 8 of these can run sequentially while you sleep (4-5 GPU hours total):
cradiov4h_apex_lr_2e5
cradiov4h_apex_lr_5e5
cradiov4h_apex_lr_1e4
cradiov4h_apex_lr_2e4
cradiov4h_apex_poly_lr_1e4    # PolyLoss — may beat Focal for RADIO
cradiov4h_apex_dora_lr_1e4    # DoRA — may beat LoRA for domain shift
cradiov4h_apex_r32_lr_1e4     # rank=32 — middle ground between r=16 and r=64
cradiov4h_apex_rslora_a8_lr_1e4  # RSLoRA — stabilizes high-rank scaling
Searched NVlabs RADIO README C-RADIOv4-H adaptors dual siglip2-g dino_v3_7b official

──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

• C-RADIO Only Plan

  If you want to focus only on cradiov4h, the clean plan is:

  - 4 recipe-selection runs
  - 4 LR-selection runs
  - 1 full production run
  - optional extras only after that

  So the real C-RADIO plan is:

  - 8 selection runs
  - 1 full run
  - optional extras if needed

  Not 32 runs. Not random rank sweeps everywhere.

  ———

  What We Already Know

  These are already decided from the repo and the latest logs:

  - backbone: C-RADIOv4-H
  - backend: torchhub
  - feature mode: dual
  - adaptors: siglip2-g + dino_v3_7b
  - image size: 512
  - compile: off
  - hook target: patch_generator
  - LoRA target resolution: vision-only exact paths
  - text-side LoRA: excluded
  - current PEFT path: valid

  So do not spend more runs re-proving those.

  ———

  Why We Still Need More C-RADIO Runs

  Because there are still 3 open questions:

  1. Which adapter recipe is best?

  - broad target set vs smaller target set
  - LoRA vs DoRA
  - rank 16 vs 32

  2. Which LR is best?

  - even a good recipe can underperform with the wrong LR

  3. Does the full long run actually outperform the short proof run?

  - usually yes, but that has to be earned with the best selected recipe

  That is why we do staged C-RADIO experiments.

  ———

  # Phase 1: C-RADIO Recipe Selection

  These are the first 4 runs.

  ## 1. cradiov4h_proof

  What it is

  - your current main C-RADIO recipe
  - broad target set:
      - attn.qkv
      - attn.proj
      - mlp.fc1
      - mlp.fc2
  - LoRA
  - rank 16

  Why run it

  - this is the baseline recipe
  - everything else is compared against it

  What it tells you

  - how strong the current default C-RADIO setup is
  - whether the better GPU is stable end-to-end

  What to record

  - eval_mcc
  - eval_balanced_accuracy
  - eval_natix_reward_opt
  - runtime stability
  - memory stability

  ———

  ## 2. cradiov4h_qkvproj_proof

  What it is

  - same as above, but smaller target set:
      - attn.qkv
      - attn.proj

  Why run it

  - official PEFT docs emphasize that target_modules control where LoRA is injected, and broad suffix targeting can overshoot if you are not care
    ful. In your repo that was a real issue already. Source: PEFT LoRA docs (https://huggingface.co/docs/peft/en/package_reference/lora)
  - smaller target sets often give most of the gain with lower cost and lower fragility

  What it tells you

  - whether mlp.fc1/fc2 are actually helping
  - if performance is nearly the same, this smaller recipe is usually better operationally

  How to decide

  - if this is within a very small margin of cradiov4h_proof, prefer it
  - if it clearly loses, keep the broader target set

  ———

  ## 3. cradiov4h_lora_qkvproj_r32_proof

  What it is

  - smaller target set
  - plain LoRA
  - rank 32

  Why run it

  - current base C-RADIO recipe is r=16
  - this tests whether more capacity helps without jumping to something too large

  What rank means

  - LoRA rank controls adapter capacity
  - higher rank = more expressive adapter
  - but also more parameters, more memory, and more overfitting risk

  Why 32 and not 64 first

  - your C-RADIO baseline is already r=16
  - r=32 is the logical next comparison
  - r=64 is not the first thing I would spend C-RADIO budget on here

  What it tells you

  - whether the current r=16 is too small
  - whether a medium-rank LoRA is the better sweet spot

  ———

  ## 4. cradiov4h_dora_qkvproj_r32_proof

  What it is

  - same as above, but DoRA instead of LoRA

  Why run it

  - PEFT officially supports use_dora=True
  - DoRA can improve low-rank adaptation quality, especially when you want a stronger adapter without full fine-tuning overhead. Source: PEFT LoRA
    developer guide (https://huggingface.co/docs/peft/main/en/developer_guides/lora)

  What it tells you

  - whether DoRA is actually better on your roadwork task
  - whether the extra complexity is worth it

  How to decide

  - if DoRA wins clearly on MCC/reward, keep it
  - if it is only marginally better or less stable, keep plain LoRA

  ———

  # Phase 2: Pick The Best Recipe

  After those 4 runs, you choose one recipe.

  Use this ranking:

  1. eval_mcc
  2. eval_natix_reward_opt
  3. eval_balanced_accuracy
  4. runtime stability
  5. memory/runtime cost

  Likely outcomes

  - if qkv+proj is close to broad target set, pick qkv+proj
  - if DoRA clearly wins, pick DoRA
  - if r=32 helps meaningfully, keep r=32
  - otherwise stay with current r=16

  That is the whole point of the first 4 runs.

  ———

  # Phase 3: C-RADIO LR Grid

  Once the recipe is chosen, run the 4 LR experiments.

  ## 5. cradiov4h_apex_lr_5e5

  Low LR test.

  ## 6. cradiov4h_apex_lr_2e5

  Still conservative, but less likely to undertrain than 5e-5.

  ## 7. cradiov4h_apex_lr_1e4

  Mid/high LR test.

  ## 8. cradiov4h_apex_lr_2e4

  Highest LR in the current planned grid.

  Why these 4
  Because LR is usually the fastest way to ruin or unlock a PEFT run.
  The recipe may be correct, but the wrong LR can make it look bad.

  What they do
  They answer:

  - what PEFT LR gives the best early validation signal for your chosen C-RADIO recipe?

  How to choose
  Same rule:

  1. eval_mcc
  2. eval_natix_reward_opt
  3. eval_balanced_accuracy

  Do not choose by plain accuracy.

  ———

  # Phase 4: Full C-RADIO Run

  ## 9. cradiov4h_apex

  What it is

  - the long real run
  - current production-grade C-RADIO config
  - includes:
      - stage 1 PEFT
      - stage 2 partial unfreeze
      - EMA
      - soup
      - calibration support

  Why run it
  This is the only C-RADIO run that really matters after selection is done.

  Everything before it is there to avoid wasting this run.

  ———

  # Optional C-RADIO Runs

  Only do these if the full run is good but you still want to push higher.

  ## 10. cradiov4h_apex_poly_lr_1e4

  Tests Poly loss vs focal.

  ## 11. cradiov4h_apex_dora_lr_1e4

  Tests DoRA on the full C-RADIO setup.

  ## 12. cradiov4h_apex_r32_lr_1e4

  Tests larger rank on the full C-RADIO setup.

  ## 13. cradiov4h_apex_rslora_a8_lr_1e4

  Tests rsLoRA scaling.

  These are not first-priority runs.
  They are “push the ceiling” runs after the base path is already strong.

  ———

  # So How Many C-RADIO Runs Do You Actually Need?

  ## Minimum serious C-RADIO plan

  - 4 recipe runs
  - 4 LR runs
  - 1 full run

  That is 9 runs.

  ## If you want extras too

  - plus 4 optional ablations

  That is 13 runs.

  ———

  # What About 8, 16, 32, 64?

  You asked about 32, 64, 8.

  These are different kinds of numbers:

  ## 8 runs

  This refers to the main C-RADIO selection stage:

  - 4 recipe runs
  - 4 LR runs

  ## r=16, r=32, r=64

  This is LoRA rank, not run count.

  ### r=16

  - current base C-RADIO rank
  - lower capacity
  - lower memory
  - often safer on smaller datasets

  ### r=32

  - medium-capacity adapter
  - worth testing
  - this is the best next rank to compare

  ### r=64

  - much larger adapter
  - more cost and more risk
  - not the first C-RADIO rank I would test here

  So:

  - 8 = number of selection runs
  - 16/32/64 = LoRA rank choices

  ———

  # What Is Best For You Right Now?

  For your repo as it stands now, my best recommendation is:

  ## Best practical C-RADIO plan

  1. cradiov4h_proof
  2. cradiov4h_qkvproj_proof
  3. cradiov4h_lora_qkvproj_r32_proof
  4. cradiov4h_dora_qkvproj_r32_proof

  Pick best recipe.

  Then:
  5. cradiov4h_apex_lr_5e5
  6. cradiov4h_apex_lr_2e5
  7. cradiov4h_apex_lr_1e4
  8. cradiov4h_apex_lr_2e4

  Pick best LR.

  Then:
  9. cradiov4h_apex

  That is the best C-RADIO-only path.

  ———

  # What Each Phase Gives You

  ## Recipe phase gives you:

  - which target set
  - which adapter type
  - which rank family

  ## LR phase gives you:

  - how aggressively to train that recipe

  ## Full run gives you:

  - the real production checkpoint

  ———

  # My Current Recommendation On The Likely Best Recipe

  Based on the repo and what we learned so far, the most likely best candidates are:

  1. current broad LoRA r16 baseline
  2. qkv+proj plain LoRA r32
  3. qkv+proj DoRA r32

  That is exactly why those three recipe comparisons exist.

  I would not jump straight to r=64 on C-RADIO before these are tested.

  ———

  # Sources

  - PEFT LoRA config reference: https://huggingface.co/docs/peft/en/package_reference/lora
  - PEFT LoRA developer guide / DoRA: https://huggingface.co/docs/peft/main/en/developer_guides/lora
  - PyTorch checkpoint docs (use_reentrant=False recommended): https://docs.pytorch.org/docs/stable/checkpoint
  - RADIO README: https://github.com/NVlabs/RADIO/blob/main/README.md

  If you want, next I can turn just the C-RADIO plan into a strict table:

  - experiment name
  - what changes
  - why it exists
  - what metric decides winner
  - keep/drop rule for each one
