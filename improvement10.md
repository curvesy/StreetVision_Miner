  Repo state now
  For C-RADIO, the codebase now has:

  - valid PEFT path
  - exact vision-only target resolution
  - text exclusion
  - LP stage
  - WSD option
  - memory telemetry
  - strict optimizer guards

  This is a strong 2026-grade repo state for the next real runs.

  Next best run:

  python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lpft_wsd

  If you want, next I can give you the exact final C-RADIO run order from here:

  1. recipe runs
  2. LP+WSD full run
  3. LR grid
  4. full baseline vs LP+WSD decision


› ok can you explain me i should run 8 thing again ?? or nah its good for now just one i dot get couse before you tell m esomething like
  improvement4.md and now after all update we do just send me this i dont get ?? explain all in detail are you missing something


• You are not missing something. The plan changed because the repo changed.

  Before:

  - the C-RADIO path was not trustworthy
  - we still had correctness bugs
  - so it made sense to say “do proof/selection first”

  Now:

  - the C-RADIO PEFT path is working
  - exact vision-only targets are working
  - LoRA grads are working
  - LP stage exists
  - WSD exists
  - telemetry exists

  So now you have two valid ways to proceed.

  ———

  # Option 1: Fastest path

  Run one strong full experiment first:

  - cradiov4h_apex_lpft_wsd

  Why:

  - it is now your most modern, strongest C-RADIO training policy in the repo
  - LP-FT + WSD is the best structural upgrade we just added
  - this gives you the highest-signal answer fastest

  Use this if:

  - you want to move quickly
  - you have a strong rental GPU
  - you want to see whether the upgraded policy already beats the old base

  This is the best “go now” option.

  ———

  # Option 2: Full experiment-mode path

  Run the 8 selection runs first, then the full run.

  That means:

  ## Recipe selection

  1. cradiov4h_proof
  2. cradiov4h_qkvproj_proof
  3. cradiov4h_lora_qkvproj_r32_proof
  4. cradiov4h_dora_qkvproj_r32_proof

  ## LR selection

  5. cradiov4h_apex_lr_5e5
  6. cradiov4h_apex_lr_2e5
  7. cradiov4h_apex_lr_1e4
  8. cradiov4h_apex_lr_2e4

  Then full:
  9. cradiov4h_apex
  or now also compare with:
  10. cradiov4h_apex_lpft_wsd

  Use this if:

  - you want the cleanest, most defensible selection process
  - you want to compare recipe and LR before the long run
  - you want maximum rigor before spending more GPU time

  ———

  # Why I changed the recommendation

  Because we added real repo upgrades.

  Earlier:

  - “run 8 first” was mainly to avoid spending money on a broken stack

  Now:

  - the stack is not broken anymore
  - so a strong full run is a reasonable move

  That is why the advice evolved.

  ———

  # What I recommend now

  My actual recommendation is:

  ## Best balanced plan

  Do not rerun all 8 immediately unless you want full experiment discipline.

  Do this instead:

  1. run cradiov4h_apex_lpft_wsd
  2. run cradiov4h_apex
  3. compare them

  Why:

  - both are now valid
  - one is the stable old strong baseline
  - one is the upgraded 2026-style variant
  - this gives you the cleanest “is LP+WSD actually better here?” answer

  If cradiov4h_apex_lpft_wsd clearly wins:

  - keep it
  - then maybe skip some of the earlier 8

  If it does not clearly win:

  - then go back to the 8-run selection surface

  So the practical sequence is:

  ### Recommended next two runs

  1. cradiov4h_apex
  2. cradiov4h_apex_lpft_wsd

  That is the best immediate comparison now.

  ———

  # When should you still run the 8?

  Run the full 8 if:

  - the two full runs are too close
  - the new LP+WSD run is unstable
  - you still do not know whether broad vs qkv+proj, LoRA vs DoRA, or r16 vs r32 matters enough
  - you want maximum confidence before committing to one final production run

  Then the 8 are still the right next layer.

  ———

  # Short answer

  So:

  - Do you have to run the 8 again right now?
    No.
  - Is the repo good enough now to run one strong full experiment?
    Yes.
  - What is the best immediate next move?
    Run:
      - cradiov4h_apex
      - cradiov4h_apex_lpft_wsd
  - When do the 8 still matter?
    If those two full runs do not clearly answer the recipe question.

  ———

  # My exact recommendation

  If you want the most sensible path from here:

  1. rent the better GPU
  2. run cradiov4h_apex
  3. run cradiov4h_apex_lpft_wsd
  4. compare MCC / balanced accuracy / Natix reward
  5. only if the winner is unclear, run the 8 selection experiments

  That is the cleanest answer now.

  If you want, I can now give you the exact “from here forward” command order for only C-RADIO, with no extra theory.


› so the apex_lpft_wsd
   have best off all other 8 how do you know i dont get ?? recipie selection and lr selection we find best in the research for us ??


• No. I am not saying cradiov4h_apex_lpft_wsd is proven best of all 8.

  I am saying:

  - it is the best new full-run candidate in the repo
  - but it is not yet experimentally proven to beat the 8 selection runs

  That distinction matters.

  ———

  # What the 8 runs do

  The 8 runs answer two different questions.

  ## 1. Recipe selection

  These tell you what kind of adapter setup is best.

  - broad targets vs qkv+proj
  - LoRA vs DoRA
  - r=16 vs r=32

  Those are architecture / PEFT recipe questions.

  ## 2. LR selection

  These tell you how hard to train the chosen recipe.

  - 5e-5
  - 2e-5
  - 1e-4
  - 2e-4

  Those are optimization questions.

  So the 8 runs are there because research can suggest good directions, but it cannot tell you the exact best recipe for your specific roadwork
  dataset.

  ———

  # What research can tell us

  Research gives us priors, not the final answer.

  It can tell us things like:

  - LP-FT is usually better than direct fine-tuning on small transfer tasks
  - WSD is a strong schedule
  - smaller target sets can be more stable
  - DoRA can be good
  - rank 32 is a sensible comparison point

  That is why we added:

  - LP stage
  - WSD
  - the recipe comparison configs

  But research cannot guarantee:

  - your best target set
  - your best LR
  - whether DoRA actually wins here
  - whether r=16 or r=32 is better for your exact roadwork images

  That is why the experiments still exist.

  ———

  # So what is cradiov4h_apex_lpft_wsd?

  It is one strong hypothesis.

  It says:

  - keep the current C-RADIO backbone path
  - add LP-FT
  - add WSD
  - keep the rest of the strong baseline mostly intact

  Why this is valuable:

  - it tests the biggest structural upgrade we just added
  - without first running many smaller experiments

  So it is a high-upside candidate, not a mathematically proven winner.

  ———

  # Then why would we run it early?

  Because it is efficient.

  Instead of doing 8 shorter runs first, you can do:

  1. cradiov4h_apex
  2. cradiov4h_apex_lpft_wsd

  and see whether the upgraded training policy already wins clearly.

  If it does:

  - great, you saved time
  - then you may not need all 8 immediately

  If it does not:

  - then you go to the 8 and do the careful recipe/LR search

  So running apex_lpft_wsd early is a fast strong probe, not a claim that research already proved it is the winner.

  ———

  # What the 8 still give you that apex_lpft_wsd does not

  cradiov4h_apex_lpft_wsd only answers:

  - “does LP+WSD improve the current full baseline?”

  It does not answer:

  - should target modules be broad or qkv+proj?
  - should you use LoRA or DoRA?
  - should rank be 16 or 32?
  - is the best LR really the current one?

  That is what the 8 are for.

  So:

  - apex_lpft_wsd is one strong full-run comparison
  - the 8 are still the clean selection surface

  ———

  # Best way to think about it

  ## Research says:

  “These are the most promising directions.”

  ## The 8 runs say:

  “Which of those promising directions actually win on your data?”

  That is the real relationship.

  ———

  # My honest recommendation

  If you want the most rigorous path:

  - yes, still do the 8

  If you want the fastest strong path:

  - first compare cradiov4h_apex vs cradiov4h_apex_lpft_wsd
  - then only do the 8 if the answer is still unclear

  So the choices are:

  ## Rigorous path

  - run the 8
  - then full winner

  ## Fast path

  - run cradiov4h_apex
  - run cradiov4h_apex_lpft_wsd
  - if clear winner, continue
  - if unclear, run the 8

  ———

  # Direct answer

  No, research did not already prove cradiov4h_apex_lpft_wsd is best for you.

  It only made it a very good candidate.

  If you want certainty, you still need recipe selection and LR selection runs.

  If you want, I can now give you:

  1. the rigorous C-RADIO plan
  2. the fast C-RADIO plan
     and tell you exactly which one I’d choose for your budget.
  # What is the recipe in cradiov4h_apex_lpft_wsd?

  It keeps the current main C-RADIO recipe:

  - backbone: C-RADIOv4-H
  - backend: torchhub
  - feature mode: dual
  - adaptors: siglip2-g + dino_v3_7b
  - target modules:
      - attn.qkv
      - attn.proj
      - mlp.fc1
      - mlp.fc2
  - adapter type: LoRA
  - rank: 16
  - alpha: 32
  - image size: 512
  - stage 1 LR: still the one from cradiov4h_apex
  - stage 2 partial unfreeze: same base policy

  What it changes is:

  - adds LP stage
  - changes scheduler to WSD

  So it is:

  - same recipe
  - better training policy

  That is all.

  ———

  # What is “recipe”?

  Recipe means the model adaptation design.

  For C-RADIO, recipe means:

  - LoRA or DoRA
  - rank 16 or 32
  - broad targets or qkv+proj
  - maybe other adapter-specific choices

  So examples of recipe changes are:

  - cradiov4h_proof
      - broad targets, LoRA, r=16
  - cradiov4h_qkvproj_proof
      - smaller target set
  - cradiov4h_lora_qkvproj_r32_proof
      - smaller target set + rank 32
  - cradiov4h_dora_qkvproj_r32_proof
      - DoRA + smaller target set + rank 32

  Those are recipe experiments.

  ———

  # What is LR selection?

  LR selection means:

  - same recipe
  - different learning rate

  That is what these are:

  - cradiov4h_apex_lr_5e5
  - cradiov4h_apex_lr_2e5
  - cradiov4h_apex_lr_1e4
  - cradiov4h_apex_lr_2e4

  They do not change the recipe.
  They only change how aggressively you train it.

  ———

  # So should you run all recipe and LR runs?

  If you want the most reliable answer: yes.

  Because right now there are still 3 open questions:

  1. is the best recipe broad or qkv+proj?
  2. is the best adapter LoRA or DoRA?
  3. what is the best LR for the chosen recipe?

  cradiov4h_apex_lpft_wsd does not answer those.
  It only says:

  - “what if we keep the current main recipe, but train it with LP+WSD?”

  So if you want the cleanest best-model search:

  - yes, you should still run recipe selection and LR selection

  ———

  # Best answer for you

  I would say:

  ## If you want maximum rigor

  Run all recipe and LR selection runs.

  That means:

  ### Recipe runs

  - cradiov4h_proof
  - cradiov4h_qkvproj_proof
  - cradiov4h_lora_qkvproj_r32_proof
  - cradiov4h_dora_qkvproj_r32_proof

  ### LR runs

  - cradiov4h_apex_lr_5e5
  - cradiov4h_apex_lr_2e5
  - cradiov4h_apex_lr_1e4
  - cradiov4h_apex_lr_2e4

  Then compare against:

  - cradiov4h_apex
  - cradiov4h_apex_lpft_wsd

  That is the strongest experiment plan.

  ## If you want fewer runs

  Then first run:

  - cradiov4h_apex
  - cradiov4h_apex_lpft_wsd

  If one clearly wins, you can postpone some of the recipe/LR search.

  But that is the faster path, not the most rigorous one.

  ———

  # Short direct answer

  - cradiov4h_apex_lpft_wsd is not recipe selection
  - it is not LR selection
  - it is one upgraded full-run policy

  So yes, if you want the best answer with confidence, you should still run:

  - recipe selection
  - LR selection

  If you want, I can now give you the exact C-RADIO-only final run list in the right order, from first to last, with what each decides.
