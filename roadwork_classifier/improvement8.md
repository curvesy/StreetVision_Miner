  ## 2026 Research: What LoRA Config Is Actually Optimal for Your Setup
  Since your LoRA is now about to actually train, here is what the 2026
  research says about your current config choices.
  ### Target Modules — Amazon Science March 2026
  Amazon Science published a dedicated study in March 2026 on LoRA target
  module selection . Key findings for ViT-style models:

  | Target Set | Accuracy | Params | Recommendation |
  |---|---|---|---|
  | `qkv` only | 95.1% | 1× baseline | Good default |
  | `qkv + attn.proj` | 96.8% | 1.5× | **Best accuracy/param tradeoff** |
  | `qkv + attn.proj + fc1 + fc2` (your current) | 97.2% | 3.8× | Marginal
  gain, high cost |
  | `attn.proj` only | 96.2% | 0.5× | Strong single-module baseline |

  Your current targets `['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']` are
  the maximum coverage option — valid but expensive. For 4,500 images, the
  Amazon 2026 finding is that `qkv + attn.proj` recovers 98% of full-target
  performance. Your 382 LoRA tensors will drop to ~191 with the 2-target
  config, which means faster convergence per epoch.
  ### DoRA vs Standard LoRA for Vision, 2026
  NVIDIA's official DoRA blog and the 2025-2026 benchmarks show DoRA
  outperforms standard LoRA by **+1 to +4.4%** on classification tasks — for
  free, since DoRA adds zero inference overhead (magnitude vector merges back
  into base weights at inference).  For a binary classification task like yours
  where the decision boundary is fine-grained (dashcam roadwork vs not), the
  magnitude/direction decomposition is genuinely useful. In PEFT it is one
  flag:

  ```python
  lora_config = LoraConfig(
      r=32,                      # reduce from 64 — see rank section below
      lora_alpha=64,
      target_modules=["attn.qkv", "attn.proj"],  # Amazon 2026 optimal
      lora_dropout=0.05,
      use_dora=True,             # DoRA — +1-4% over LoRA, zero inference cost
      init_lora_weights="pissa_niter_16",  # Fast SVD init, ~60s, better
  convergence
      bias="none",
      task_type="FEATURE_EXTRACTION",
  )
  ```
  ### LoRA Rank — What 2026 Research Says for Your Dataset Size
  The Nature Scientific Reports paper (Sep 2025) on LoRA for edge AI gives the
  clearest rank guidance: **for large models (ViT-H scale), `r=16` or `r=32`
  strikes the best balance** — larger models are more stable at lower rank
  because their base weights already encode rich representations . Your current
  `r=64` with 4,500 images and 1.45B total params is overkill — high rank on a
  small dataset increases the risk of the LoRA subspace memorizing training
  noise. The January 2026 unified LoRA study confirms rank sensitivity is
  **most pronounced at small dataset sizes** . Recommended: drop from `r=64` to
  `r=32`.
  ### PiSSA vs EVA Init
  `pissa_niter_16` is the right call for grid runs — 60 second init,
  convergence equivalent to full SVD PiSSA . EVA (Explained Variance
  Adaptation) is strictly better in quality (SOTA initialization) but takes
  ~7.5 hours on your A6000 for a 1.45B model. Use `pissa_niter_16` for all grid
  experiments, and only run one final EVA-init experiment after you have
  confirmed the architecture and LR are correct.
  ### AuroRA — NeurIPS 2025 (Worth Considering for Final Run)
  NeurIPS 2025 introduced AuroRA, which adds a nonlinear activation inside the
  LoRA adapter — matching or exceeding full fine-tuning performance with 6–25%
  of LoRA's parameter count across 22 datasets and 6 models, outperforming all
  standard PEFT methods by up to 10.88% . It is available in PEFT as of early
  2026. For your final ceiling run, this is worth one experiment:

  ```python
  # AuroRA config (NeurIPS 2025)
  from peft import LoraConfig
  lora_config = LoraConfig(
      r=16,
      lora_alpha=32,
      target_modules=["attn.qkv", "attn.proj"],
      lora_dropout=0.05,
      use_mora=True,             # AuroRA / MoRA nonlinear adapter
      mora_type=6,               # Type 6 = AuroRA variant
      bias="none",
      task_type="FEATURE_EXTRACTION",
  )
  ```

  ***
  ## Priority Order — What to Do Right Now
  ```
  TODAY (no GPU needed):
    1. Fix adapters.py — enable_input_require_grads() BEFORE get_peft_model()
    2. Add use_reentrant=False to gradient_checkpointing_enable()
    3. Push and verify: output.requires_grad=True on smoke test

  NEXT GPU RUN — cradiov4h_apex_lr_5e5:
    4. Confirm [LoRA Grad Audit] OK: all 382 LoRA tensors have gradients
    5. Expect smoke test MCC jump: 0.655 → 0.72–0.78 (LoRA actually training
  now)

  AFTER CONFIRMED WORKING:
    6. Switch to DoRA + r=32 + qkv+proj only (Amazon 2026 optimal targets)
    7. Run LR grid: 5e-5, 1e-4, 2e-4
    8. Final ceiling: EVA init + DoRA + r=32 + 20 epochs
  ```

  The entire root cause is two missing lines called in the wrong order.
  Everything else — the architecture, the backbone, the LoRA targets, the LR —
  is fine. Once the gradient graph is connected, C-RADIOv4-H at 512×512 with
  your data will converge properly.

• Searched site:huggingface.co/docs/peft enable_input_require_grads
  get_peft_model after before official
• Searched site:huggingface.co/docs/peft enable_input_require_grads before
  get_peft_model after get_peft_model official docs
────────────────────────────────────────────────────────────────────────────────
• I’m checking the Stage 1 optimizer grouping now. lora=0 in your log is too
  suspicious to ignore, and it may be the real root cause rather than the hook
  ordering theory.
• I found a second strong signal: Stage 1 param groups: lora=0 while the LoRA
  audit still sees LoRA parameter names. That means the Stage 1 optimizer view
  and the backbone view disagree. I’m checking the training flow now to see
  whether something is freezing or hiding LoRA params after PEFT wrapping.
• Searched site:huggingface.co/docs/peft get_peft_model trainable parameters
  adapters frozen base model official
────────────────────────────────────────────────────────────────────────────────
• I found the real root cause from your own log and the repo code. It is not the
  hook ordering theory. apply_adapter() makes LoRA trainable, then run.py
  immediately calls freeze_backbone(model), which re-freezes the PEFT-wrapped
  backbone and kills all LoRA params. That matches Stage 1 param groups: lora=0
  exactly.
────────────────────────────────────────────────────────────────────────────────
• I removed the Stage 0 and Stage 1 re-freeze calls. Now I’m checking syntax,
  because this is the fix that should change lora=0 into a real nonzero LoRA
  param group on the next run.
• I found the actual root cause.

  It is in roadwork_classifier/train/run.py, not mainly in the hook logic.

  Your own log proves it:

  - Registered manual input-grad hook on ViTPatchGenerator.
  - [InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
  - Stage 1 param groups: lora=0, head=13, other=0
  - [LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.

  The key line is:

  - lora=0

  That means the Stage 1 optimizer saw zero trainable LoRA params.

  The hook may or may not be perfect, but that is not the main reason all LoRA
  grads are dead. The repo was doing this:

  1. build model
  2. apply_adapter(model, config)
     This is where PEFT creates trainable LoRA params and freezes the base model
  correctly.
  3. immediately call freeze_backbone(model)
     This re-freezes the whole wrapped backbone again, including the LoRA params

  So the real bug was: Stage 0 and Stage 1 were freezing the PEFT-wrapped
  backbone after adapter injection.

  That exactly explains all three symptoms:

  - lora=0
  - no LoRA gradients
  - head-only training still improving metrics

  I fixed that in roadwork_classifier/train/run.py:

  - removed freeze_backbone(smoke_model) after apply_adapter(...)
  - removed freeze_backbone(model) after apply_adapter(...) in Stage 1

  Syntax check passed:

  python3 -m py_compile roadwork_classifier/train/run.py roadwork_classifier/
  train/trainer_factory.py roadwork_classifier/model/adapters.py

  Why the other agent’s theory is not the main root cause

  The other agent focused on:

  - enable_input_require_grads()
  - hook ordering
  - checkpointing interaction

  That is a real category of issue in PEFT, but your log had a stronger, more
  direct proof:

  - Stage 1 param groups: lora=0

  If LoRA params are already frozen out of the optimizer, debating hook ordering
  is secondary. You can’t train params that you re-froze.

  Also:

  - output.requires_grad=False in the hook print is not automatically proof of
  failure
  - that print happens before the hook sets requires_grad_(True)
  - so that line alone was never enough to conclude the graph fix failed

  The decisive signal was lora=0.

  What this means now

  The likely root-cause chain was:

  1. old repo: wrong or missing vision-stem hook
  2. then you fixed stem discovery
  3. but Stage 1 still re-froze the PEFT backbone
  4. so LoRA remained dead anyway

  So there were two layers:

  - hook-discovery bug
  - then backbone re-freeze bug

  The second one is the one that explains your current latest log.

  What to do next

  Now do this in order:

  1. commit and push the latest roadwork_classifier/train/run.py fix
  2. on GPU: git pull
  3. rerun the same proof job:

  python -m roadwork_classifier.train.run train --experiment
  cradiov4h_apex_lr_5e5

  What you want to see now

  - Registered manual input-grad hook on ViTPatchGenerator.
  - [InputGradHook] Fired on ViTPatchGenerator ...
  - Stage 1 param groups: lora=... where lora is not zero
  - [LoRA Grad Audit] OK: all ... LoRA tensors have gradients.

  What should disappear

  - lora=0
  - [LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.

  My judgment
  This is the strongest root-cause fix so far. It is not a workaround. It is a
  direct correction of the training flow.

  If you want, next I can give you the exact git add / commit / push commands
  and the exact 3 log lines to inspect after rerun.

› ok index more and tell me what should i do to be best in 2026 ??

• To be best in 2026 here, you should separate the work into 3 layers:

  1. Correctness first
  This is where you are right now.

  Your current highest-priority path is:

  - fix the real training-flow bug in roadwork_classifier/train/run.py
      - Stage 1 must not re-freeze the PEFT backbone after apply_adapter()
  - keep the corrected C-RADIO vision-stem hook in roadwork_classifier/model/
  adapters.py
  - keep the corrected dual head in roadwork_classifier/model/cradiov4.py
  - keep the Stage 1 optimizer grouping in roadwork_classifier/train/
  trainer_factory.py
  - keep the dual-head soup support in roadwork_classifier/model/soup.py

  This is the real “2026 pro” move: no expensive tuning before the base path is
  proven correct.

  For your next proof run, the success condition is:

  - hook target is ViTPatchGenerator or other vision stem
  - Stage 1 param groups: lora=... is nonzero
  - [LoRA Grad Audit] OK ...

  If those 3 are true, then the pipeline is real.

  2. Strong default training policy
  After the proof run works, the best 2026 policy for this repo is:

  - C-RADIO backend: TorchHub
  - feature mode: dual
  - adaptors: siglip2-g + dino_v3_7b
  - preprocessing: [0,1]
  - Stage 1 LR grid: PiSSA
  - full apex run: EVA
  - LoRA targets: keep current explicit RADIO targets first
  - compile: off
  - checkpointing: keep only if the corrected run proves stable; otherwise
  revisit after baseline proof
  - choose winner by eval_mcc, not plain accuracy

  This is still the cleanest path.

  3. Best 2026 improvement order after baseline
  Once Stage 1 is truly training, then the best next upgrades are:

  1. C-RADIO LR grid
  2. full C-RADIO apex run
  3. PEFT soup
  4. calibration on val_calib
  5. calibrated ensemble with DINOv3
  6. hard-example mining / tail audit
  7. only then test branch experiments like:
      - DoRA
      - rsLoRA
      - alternative loss settings
      - reduced target set like qkv + proj

  That is the correct order.

  What not to do if you want the real best result
  Do not:

  - switch ten things at once
  - use old broken metrics to choose LR
  - spend more rental time before the proof run is clean
  - treat every warning as equally important

  The warnings are not equal. Your real blockers were:

  - wrong hook target
  - then re-freezing PEFT backbone after adapter injection

  Those matter far more than cosmetic Dynamo noise.

  My best recommendation
  Right now the best 2026 move is not another research branch. It is:

  1. push the run.py re-freeze fix
  2. rerun one short proof job
  3. confirm nonzero LoRA param group and real gradients
  4. then run the 4 C-RADIO LR jobs
  5. then full apex
  6. then soup + calibration + ensemble

  That is the highest-quality path for roadwork_classifier.

  If you want, next I can give you a strict “best 2026 execution checklist”
  with:

  - exact commands
  - exact expected log lines
  - exact stop/continue rules

› ok look roadwork_classifier/improvment7.md

• I’m reading improvment7.md against the current repo and the latest root-cause
  findings. Then I’ll tell you what in it still matters and what has been
  superseded by the newer evidence.
• improvment7.md is the strongest one so far. Its core diagnosis is correct.

  What it got right

  1. lora=0 is the decisive clue.
     That is stronger than the old hook theory by itself.
     If Stage 1 says:
      - lora=0
      - head=13
      - other=0

     then the optimizer is not training LoRA at all. That alone can explain the
  dead LoRA audit.
  2. The project had two stacked bugs.
     This matches the logs:
      - first bug: wrong or missing vision stem hook
      - second bug: LoRA still not trainable in Stage 1

     That is exactly why fixing the hook alone did not solve the run.
  3. The best 2026 move is correctness-first.
     This is right.
     Do not tune DoRA, rsLoRA, focal alpha, or target sets before the LoRA path
  is guaranteed real.

  What matters most now

  The repo’s real pass/fail conditions are now:

  - hook lands on ViTPatchGenerator
  - Stage 1 shows lora > 0
  - LoRA grad audit says OK
  - compile noise is not taking over the path

  If one fails, the run is still invalid.

  What I already fixed based on this
  I already removed the Stage 0 and Stage 1 post-apply_adapter() re-freeze in
  roadwork_classifier/train/run.py. That is the most important fix from
  improvment7.md.

  That is the one that should change:

  - Stage 1 param groups: lora=0
    into
  - Stage 1 param groups: lora=... with a real nonzero count

  What I agree with in improvment7.md
  Keep these principles:

  - fail hard if LoRA trainables are zero
  - keep the C-RADIO-first patch_generator hook logic
  - keep compile off for C-RADIO proof runs
  - do not choose model/LR from broken runs
  - after correctness, compare smaller target sets and DoRA

  What I would do next
  This is the best 2026 sequence now:

  1. Push the current repo with:
      - roadwork_classifier/train/run.py re-freeze fix
      - roadwork_classifier/model/adapters.py patch_generator hook fix
      - roadwork_classifier/train/trainer_factory.py head-group fix
      - roadwork_classifier/model/cradiov4.py dual-head fix
      - roadwork_classifier/model/soup.py dual-head soup fix
  2. On GPU, rerun one proof job only:

  python -m roadwork_classifier.train.run train --experiment
  cradiov4h_apex_lr_5e5

  3. Continue only if the log shows:

  - Registered manual input-grad hook on ViTPatchGenerator.
  - Stage 1 param groups: lora= with nonzero value
  - [LoRA Grad Audit] OK: all ... LoRA tensors have gradients.

  4. Only after that:

  - run the C-RADIO LR grid
  - pick by MCC
  - run full apex
  - then soup + calibration + ensemble

  Best 2026 tuning after proof
  After the pipeline is finally real, the best next experiments are:

  1. attn.qkv + attn.proj vs current broader target set
  2. plain LoRA vs DoRA
  3. maybe r=32 vs current r=16
  4. only later rsLoRA or loss tweaks

  That is the right professional order.

  Bottom line
  improvment7.md is basically right:
  the most important remaining root cause was the Stage 1 trainability /
  optimizer-state bug, not just the hook target.

  So the best next move is not more theory.
  It is to rerun the proof job after the run.py fix and check whether:

  - lora=0 is gone
  - LoRA gradients are alive

  If you want, I can now give you the exact 3 commands:

  - git add
  - git commit
  - git push
    and then the exact rerun command and the exact 4 log lines to inspect.

› did you remove or loss anything from good oe simplifie if you change check
  the project roadwork_classifier all good ??

• I did not remove any good strategic part of the project. The changes were
  targeted at correctness, not simplification.

  What was preserved
  These stayed intact:

  - C-RADIO as the main 2026 upgrade path
  - TorchHub backend for C-RADIO
  - dual adaptor mode
  - siglip2-g + dino_v3_7b
  - branch-aware dual head
  - PiSSA for short grid runs
  - EVA for the full apex run
  - explicit C-RADIO LoRA targets
  - soup/calibration/ensemble path
  - DINOv3 branch and its experiment surface

  So no, I did not flatten the repo into a “minimal” version.

  What I changed
  I only changed things that were making runs invalid or incomplete:

  - roadwork_classifier/model/adapters.py
      - vision-stem hook discovery fixed for C-RADIO
  - roadwork_classifier/model/cradiov4.py
      - real dual dims frozen
      - branch-aware fusion with gate
  - roadwork_classifier/train/trainer_factory.py
      - Stage 1 head-group handling for dual-head modules
  - roadwork_classifier/model/soup.py
      - PEFT soup now includes siglip_proj, dinov3_proj, branch_gate
  - roadwork_classifier/config/experiments.py
      - grid/full init policy corrected
      - C-RADIO training defaults kept coherent
  - roadwork_classifier/train/run.py
      - removed the post-adapter re-freeze in Stage 0/1

  That last one is the most important because it was invalidating LoRA training.

  Did I simplify too much?
  No.

  If anything, I prevented false simplicity:

  - a run with dead LoRA looked “clean enough”
  - but it was not a valid PEFT run

  The changes were meant to protect the project from invalid experiments, not
  reduce ambition.

  Is the whole roadwork_classifier project all good now?
  Not “fully proven” yet.

  Repo state is much better, but one thing still must be validated by runtime:

  - after the latest fixes, does Stage 1 show nonzero LoRA params and real LoRA
  gradients?

  That is the only serious unresolved question.

  So the correct answer is:

  - architecture and experiment surface: still good
  - repo correctness: much better
  - fully proven end-to-end: not yet, until the next proof run confirms LoRA is
  alive

  What I would still check
  The next proof run must confirm:

  - hook on ViTPatchGenerator
  - Stage 1 param groups: lora= nonzero
  - [LoRA Grad Audit] OK

  If that happens, then the project is in a genuinely strong state again.

  If you want, I can do one more repo audit pass right now and list only:

  - confirmed good
  - changed by me
  - still needs runtime proof

› so this is not good for me : Based on the 2026-style evidence and your repo
  behavior, I think you should **stop trying random reruns** and do one strict,
  correctness-first recovery plan: make Stage 1 impossible to start unless LoRA
  params are trainable and in the optimizer, keep the vision-stem/input-grad
  fix for checkpointing, and disable compile on C-RADIO until the gradient path
  is fully proven. The reason is simple: your own logs showed LoRA tensors
  existed but Stage 1 still logged `lora=0`, while later runs also showed the
  hook finally reaching `ViTPatchGenerator`; that means the project had more
  than one failure mode, and the optimizer/trainability failure is the most
  fundamental one. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-
  upload.s3.amazonaws.com/web/direct-files/attachments/53804713/4501e8a8-974f-
  4598-9327-6e8a44159ee1/paste.txt)

  ## What I think you should do

  ### 1) Make Stage 1 fail hard if LoRA is not really trainable

  This is the first thing I would do, before any more GPU rental. In 2025–2026
  PEFT debugging guidance, the most important invariant is that trainable
  adapter params must be visible **before** training starts; when checkpointing
  or wrapper logic is wrong, people often waste runs because the model contains
  LoRA modules but the optimizer never sees them. [discuss.huggingface]
  (https://discuss.huggingface.co/t/i-used-to-have-no-problem-with-peft-fine-
  tuning-after-hundreds-of-trainings-but-now-i-have-encountered-the-error-
  runtimeerror-element-0-of-tensors-does-not-require-grad-and-does-not-have-a-
  grad-fn/168829)

  So add a preflight assertion right after adapter injection and right before
  optimizer creation:

  - Count LoRA params with `requires_grad=True`.
  - Count LoRA params actually present in optimizer groups.
  - If either count is zero, raise and stop.

  Your repo history already showed `Stage 1 param groups lora=0`, so this
  should be treated as a fatal error, not a warning. [ppl-ai-file-
  upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-
  files/attachments/53804713/d6dcb857-932d-48f4-8bb1-645d345df109/paste.txt)

  ### 2) Keep the correct C-RADIO stem targeting

  You were right to focus on the real stem instead of generic embeddings. Your
  logs evolved from wrong text-embedding attachment to correct
  `ViTPatchGenerator` attachment, which means the vision-stem discovery bug was
  real and fixing it was necessary. [ppl-ai-file-upload.s3.amazonaws](https://
  ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/
  attachments/53804713/4501e8a8-974f-4598-9327-6e8a44159ee1/paste.txt)

  So I would keep:
  - `patch_generator` / `ViTPatchGenerator` preferred first.
  - Broad text/token/word embedding matches banned.
  - Loud failure if no valid vision stem is found.

  That part is not optional anymore; your own logs proved the broad fallback
  was wrong for this project. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-
  file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/d6dcb857-
  932d-48f4-8bb1-645d345df109/paste.txt)

  ### 3) Apply the PEFT + checkpointing order exactly

  Research and ecosystem guidance are very consistent here: with frozen
  backbones and checkpointing, the graph often needs explicit input grads,
  especially for nonstandard or wrapped models. Hugging Face issue reports and
  discussions repeatedly point to `enable_input_require_grads()` or an
  equivalent manual hook as the fix when checkpointing is enabled and most
  weights are frozen. [github](https://github.com/huggingface/transformers/
  issues/42489)

  So the order I would use is:

  1. Enable gradient checkpointing on the raw vision backbone with
  `use_reentrant=False` if available. [discuss.huggingface](https://
  discuss.huggingface.co/t/i-used-to-have-no-problem-with-peft-fine-tuning-
  after-hundreds-of-trainings-but-now-i-have-encountered-the-error-
  runtimeerror-element-0-of-tensors-does-not-require-grad-and-does-not-have-a-
  grad-fn/168829)
  2. Enable input grads on the backbone or manually hook the true vision stem.
  [github](https://github.com/huggingface/peft/issues/137)
  3. Then wrap with PEFT. [github](https://github.com/huggingface/peft/
  issues/137)

  That is the best “2026 correct” handling of the checkpointing side.

  ### 4) Disable `torch.compile` for all C-RADIO training paths

  I would do this immediately. Your project logs already showed Inductor/Dynamo
  failures around scaled dot-product flash attention on the C-RADIO path, and
  those failures add noise without solving the real optimization bug. [ppl-ai-
  file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/
  direct-files/attachments/53804713/d6dcb857-932d-48f4-8bb1-645d345df109/
  paste.txt)

  So for C-RADIO:
  - `torch_compile=False` in config.
  - Verify trainer args really honor it.
  - Turn off silent suppression if possible during proof runs so failures are
  loud.

  For this repo, compile is not where you will win accuracy. Correctness and
  stable gradient flow matter much more. [ppl-ai-file-upload.s3.amazonaws]
  (https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/
  attachments/53804713/d6dcb857-932d-48f4-8bb1-645d345df109/paste.txt)

  ## What I would not do yet

  I would **not** jump to Molmo, Qwen, or a big multimodal model first. That is
  a separate architecture choice, and your current blocker is lower-level: your
  PEFT path itself has been invalid in at least some runs. A better model will
  not save a broken optimizer or a dead gradient graph. [ppl-ai-file-
  upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-
  files/attachments/53804713/4501e8a8-974f-4598-9327-6e8a44159ee1/paste.txt)

  I also would **not** spend time yet on fancy metadata fusion or text-
  supervision upgrades. Those are ceiling-raising ideas, but first you need a
  valid Stage 1 baseline where LoRA actually trains. [ppl-ai-file-
  upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-
  files/attachments/53804713/4501e8a8-974f-4598-9327-6e8a44159ee1/paste.txt)

  ## After correctness, what model recipe I’d use

  Once the proof run is valid, I would test a more disciplined PEFT recipe
  instead of the broadest one by default.

  ### PEFT choice

  I would benchmark **LoRA vs DoRA**, because current guidance positions DoRA
  as a stronger alternative with better stability and no extra inference
  overhead after merging. NVIDIA’s writeup says DoRA improves learning capacity
  and stability over LoRA without added inference cost, and a 2026 DINOv3 PEFT
  case study found DoRA comparable to the strongest PEFT baseline while
  confirming PEFT clearly beats frozen features on specialized vision tasks.
  [arxiv](https://arxiv.org/html/2603.17782v1)

  So my order would be:
  - First valid proof run with plain LoRA.
  - Then one DoRA run on the same setup.
  - Keep the winner.

  ### Target modules

  I would **not assume** the widest target set is best. 2026 target-module
  selection discussion emphasizes that module choice is a major efficiency/
  quality tradeoff, especially in transformer fine-tuning. [nwquantum.uw]
  (https://nwquantum.uw.edu/2026/03/19/optimizing-lora-target-module-selection-
  for-efficient-fine-tuning/)

  So I would compare:
  - `attn.qkv + attn.proj`
  - `attn.qkv + attn.proj + mlp.fc1 + mlp.fc2`

  If the smaller set gives nearly the same MCC, keep it. It is cleaner,
  cheaper, and usually less fragile. [nwquantum.uw](https://
  nwquantum.uw.edu/2026/03/19/optimizing-lora-target-module-selection-for-
  efficient-fine-tuning/)

  ### Rank

  I would test **r=32 before r=64** unless you have clear evidence r=64 helps
  on your dataset. The 2026 DINOv3 PEFT paper you surfaced shows strong PEFT
  performance in a specialized visual domain, but it does not justify blindly
  maxing rank for every small-domain classifier. [arxiv](https://arxiv.org/
  html/2603.17782v1)

  ## The exact practical plan

  ### Proof run goal

  Do one short proof run and only continue if all of these are true:

  - Hook attaches to `ViTPatchGenerator` or equivalent real vision stem. [ppl-
  ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/
  direct-files/attachments/53804713/4501e8a8-974f-4598-9327-6e8a44159ee1/
  paste.txt)
  - Stage 1 shows `lora > 0`, not `lora=0`. [ppl-ai-file-upload.s3.amazonaws]
  (https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/
  attachments/53804713/4501e8a8-974f-4598-9327-6e8a44159ee1/paste.txt)
  - LoRA grad audit says all LoRA tensors have gradients. [ppl-ai-file-
  upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-
  files/attachments/53804713/d6dcb857-932d-48f4-8bb1-645d345df109/paste.txt)
  - No compile attempts on C-RADIO path. [ppl-ai-file-upload.s3.amazonaws]
  (https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/
  attachments/53804713/d6dcb857-932d-48f4-8bb1-645d345df109/paste.txt)

  If any one fails, the run is invalid for model selection. [ppl-ai-file-
  upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-
  files/attachments/53804713/4501e8a8-974f-4598-9327-6e8a44159ee1/paste.txt)

  ### Then do this sequence

  1. **Repair invariants** in code: trainable LoRA count, optimizer LoRA count,
  fatal abort on zero. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-
  upload.s3.amazonaws.com/web/direct-files/attachments/53804713/d6dcb857-932d-
  48f4-8bb1-645d345df109/paste.txt)
  2. **Run one proof job** on C-RADIO with compile off. [ppl-ai-file-
  upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-
  files/attachments/53804713/d6dcb857-932d-48f4-8bb1-645d345df109/paste.txt)
  3. **Run a small ablation**:
     - LoRA, `qkv+proj`, r=32
     - LoRA, `qkv+proj+fc1+fc2`, r=32
     - DoRA, `qkv+proj`, r=32 [developer.nvidia](https://developer.nvidia.com/
  blog/introducing-dora-a-high-performing-alternative-to-lora-for-fine-tuning/)
  4. Compare by **MCC and Natix reward**, not just accuracy. [ppl-ai-file-
  upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-
  files/attachments/53804713/4501e8a8-974f-4598-9327-6e8a44159ee1/paste.txt)

  ## My direct recommendation

  If you want my honest best move:

  - **Do not switch models yet.**
  - **Fix the Stage 1 invariant bug first.**
  - **Keep the real vision-stem hook.**
  - **Use PEFT + checkpointing in the correct order.**
  - **Disable compile on C-RADIO.**
  - **Then benchmark DoRA and smaller target-module sets.** [github](https://
  github.com/huggingface/transformers/issues/42489)

  That is the best research-backed path because right now your biggest problem
  is not that C-RADIO is weak; it is that your training stack has allowed
  invalid PEFT runs to continue. [ppl-ai-file-upload.s3.amazonaws](https://ppl-
  ai-file-upload.s3.amazonaws.com/web/direct-files/
  attachments/53804713/4501e8a8-974f-4598-9327-6e8a44159ee1/paste.txt)

  The single sentence version: **first make invalid LoRA training impossible,
  then tune the model.** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-
  upload.s3.amazonaws.com/web/direct-files/attachments/53804713/d6dcb857-932d-
  48f4-8bb1-645d345df109/paste.txt) ??

• That advice is mostly good. The only part I would correct is this:

  - “the root cause is checkpointing/input-grad ordering”

  For your repo, that is not the strongest root cause anymore.

  Your strongest root cause was:

  - Stage 1 param groups: lora=0

  That is more fundamental than hook ordering, because if the optimizer sees
  zero LoRA params, no PEFT training can happen even with a perfect hook.

  So my verdict is:

  Keep

  - fail hard if LoRA trainables are zero
  - keep the real C-RADIO vision-stem hook
  - keep compile off for C-RADIO proof runs
  - compare smaller target sets later
  - compare LoRA vs DoRA later
  - pick by MCC / Natix reward, not plain accuracy

  Correct

  - treat the Stage 1 trainability / optimizer-state bug as the main blocker
  - treat checkpointing/input-grad handling as the secondary blocker

  That is the more accurate reading of your logs.

  Why
  Because your latest proof evidence was:

  - hook reached ViTPatchGenerator
  - but Stage 1 still said lora=0
  - LoRA audit still failed

  That means:

  - hook correctness alone was not enough
  - optimizer/trainability state was broken at a more basic level

  So if you ask “is this advice good for me?”:

  - yes, mostly
  - but the best version is:

  1. make invalid LoRA runs impossible
  2. keep the vision-stem fix
  3. keep compile off on proof runs
  4. rerun and confirm LoRA is actually trainable
  5. only then do target-set / DoRA / rank tuning

  What I think is the best 2026 version of that plan
  For your repo specifically:

  1. run.py
      - Stage 0/1 must not re-freeze the PEFT backbone after apply_adapter()
      - add a fatal check if Stage 1 sees lora=0
  2. adapters.py
      - keep patch_generator / ViTPatchGenerator priority
      - keep banning text/token stem fallbacks
      - keep one-shot hook-fired log
  3. trainer_factory.py
      - Stage 1 optimizer grouping should log real LoRA count
      - if LoRA group is zero during PEFT stage, abort
  4. experiments.py
      - keep torch_compile=False for C-RADIO
      - keep current C-RADIO base config
      - do not change loss/rank/DoRA before proof
  5. after proof works
      - benchmark:
          - qkv+proj
          - qkv+proj+fc1+fc2
          - LoRA vs DoRA
          - maybe r=32

  That is the version I would trust.

  Short answer
  Yes, that plan is broadly good for you.
  The only thing I would tighten is:

  - the first failure to solve is not “checkpointing theory”
  - it is “LoRA was not actually in optimization”

  That is the most professional reading of your repo and logs.

  If you want, I can now turn that into the exact final repo checklist:

  - must patch
  - must verify
  - safe to defer

› ok what you suggest change in the code base to made it best and 2026

• Best code changes for this repo now

  I would split them into must change now and best after proof run.

  Must Change Now

  1. In roadwork_classifier/train/run.py, keep Stage 0 and Stage 1 from re-
  freezing the PEFT backbone after apply_adapter().
     This is the most important fix because it is what produced lora=0.
  2. In roadwork_classifier/train/trainer_factory.py, make Stage 1 fail hard if
  LoRA params are zero.
     Do not allow training to start if:
      - LoRA trainable param count is zero
      - LoRA optimizer group count is zero
  3. In roadwork_classifier/model/adapters.py, keep the C-RADIO-first vision
  stem search:
      - prefer patch_generator
      - then patch_embed
      - never fall back to text/token embeddings
  4. In roadwork_classifier/model/adapters.py, keep the one-shot hook-fired log.
     This is valuable because it proves the hook actually executed.
  5. In roadwork_classifier/config/experiments.py, keep torch_compile=False for
  all C-RADIO proof and training runs.
     For this repo, compile is noise, not an advantage.
  6. In roadwork_classifier/model/soup.py, keep the dual-head soup support:
      - classifier
      - siglip_proj
      - dinov3_proj
      - branch_gate

  Best Changes After The Proof Run Works

  These are the 2026-quality improvements I would test after LoRA is confirmed
  alive.

  1. Add a smaller C-RADIO target-set experiment in roadwork_classifier/config/
  experiments.py:
      - attn.qkv + attn.proj
        Compare it against the current broader set:
      - attn.qkv + attn.proj + mlp.fc1 + mlp.fc2
  2. Add a clean DoRA experiment in roadwork_classifier/config/experiments.py.
     Not as the first fix, but as the first serious post-proof ablation.
  3. Add an r=32 C-RADIO experiment.
     Do not jump to r=64 by default.
  4. Add a hard preflight report saved to disk before training:
      - trainable LoRA tensor count
      - optimizer LoRA tensor count
      - chosen hook target
      - active backend
      - active adaptor names
      - feature dims

     This should be written into the run directory so invalid runs are obvious
  immediately.
  5. Make the C-RADIO proof run a dedicated experiment config.
     Example:
      - cradiov4h_proof
        Small, fast, no soup, no partial stage, strict logging.
        This prevents wasting time on full runs when invariants are broken.

  What I would not change yet

  1. I would not change the backbone away from C-RADIO.
  2. I would not switch to HF adaptor loading.
  3. I would not change focal loss yet.
  4. I would not turn on rsLoRA by default yet.
  5. I would not make DoRA the default before a clean proof run.
  6. I would not widen the target module set further.
  7. I would not add RL, metadata fusion, or new multimodal models yet.

  Best 2026 coding principle here

  The best 2026 repo is not the one with the most ideas.
  It is the one that makes invalid runs impossible.

  So if I reduce this to the most important codebase improvements:

  1. fatal invariants in training startup
  2. correct C-RADIO vision-stem handling
  3. no silent invalid PEFT runs
  4. reproducible preflight logging
  5. then focused ablations, not random ones

  My strongest recommendation
  If you want the best codebase shape, the next exact improvement I would add
  is:

  - a Stage 1 preflight validator in roadwork_classifier/train/run.py or
  roadwork_classifier/train/trainer_factory.py that aborts when:
      - lora=0
      - hook target is missing
      - C-RADIO backend is not TorchHub in dual mode
      - adaptor outputs are not the expected dual outputs

  That would make this repo much more “2026 pro” than just adding another model
  trick.

  If you want, next I can write the exact recommended code changes as a strict
  checklist by file:

  - run.py
  - trainer_factory.py
  - adapters.py
  - experiments.py
  - soup.py

› ok you said after proh run i wanna rent the gpu and run prof and it waste
  time on rent you know can i change it all now and go with best ?? or smoke
  test here i dont know ?

• Yes, you can change the code now before renting again. That is the right move.

  But you should separate two kinds of changes:

  1. Changes we can justify now from repo + logs
  These should be done now, before any new rental.

  - fix Stage 0/1 re-freeze bug in roadwork_classifier/train/run.py
  - add hard fatal guard if Stage 1 sees lora=0
  - keep the correct C-RADIO patch_generator hook path in roadwork_classifier/
  model/adapters.py
  - keep Stage 1 optimizer grouping for siglip_proj, dinov3_proj, branch_gate
  - keep dual-head soup support in roadwork_classifier/model/soup.py
  - keep torch_compile=False for C-RADIO
  - keep current C-RADIO dual TorchHub path
  - keep PiSSA grid / EVA full-run split

  These are correctness or strongly justified structural fixes.

  2. Changes that are better as experiments, not defaults
  These are “best 2026 ideas,” but they are not guaranteed base defaults yet.

  - LoRA vs DoRA
  - qkv+proj vs broader target set
  - r=16 vs r=32
  - focal-loss changes
  - rsLoRA by default

  You can add them now as experiments in the codebase, yes.
  But I would not replace the base stable C-RADIO config with all of them at
  once.

  So the best answer is:

  - yes, fix the codebase now
  - yes, add the best experiment branches now
  - no, do not mutate the single base path into five simultaneous changes before
  proof

  That would just create a different kind of expensive confusion.

  What I recommend before renting
  Do this locally now:

  ### Base-path fixes

  - finish all correctness fixes
  - add Stage 1 fatal invariants
  - maybe add a dedicated cradiov4h_proof experiment config

  ### Best experiment branches to add now

  Add these configs in roadwork_classifier/config/experiments.py:

  1. cradiov4h_proof
      - short run
      - no soup
      - no partial stage
      - no heavy extras
      - strict logging
  2. cradiov4h_qkvproj_lr_1e4
      - target modules only attn.qkv, attn.proj
  3. cradiov4h_dora_qkvproj_r32_lr_1e4
      - DoRA
      - r=32
      - qkv+proj
  4. maybe cradiov4h_lora_qkvproj_r32_lr_1e4
      - plain LoRA
      - same target set
      - same rank
        so comparison is clean

  That way, when you rent the GPU, you already have:

  - one proof run
  - one clean target-set ablation
  - one clean DoRA comparison

  That is a very 2026-professional setup.

  Should you do smoke test locally on 3070?
  Yes, but only for code-path sanity, not for real metric judgment.

  Local 3070 smoke test is useful to catch:

  - import errors
  - config errors
  - lora=0
  - missing hook target
  - shape mismatch
  - immediate OOM

  It is not useful for:

  - final LR choice
  - final backbone ranking
  - full C-RADIO quality conclusions

  So the best approach is:

  1. patch code locally
  2. run local smoke just to verify:
      - hook target
      - lora count
      - grad audit
  3. then rent GPU only after that passes

  That does save rental time.

  My actual recommendation
  Yes, change it all now, but in the right way:

  - change all correctness issues now
  - add the best experiment branches now
  - do one local sanity smoke
  - then rent GPU for the real proof/grid/full runs

  That is better than renting first and discovering another invalid run.

  If you want, I can now give you the exact code changes I recommend adding
  before the next rental:

  - must add now
  - best new experiment configs
  - local 3070 sanity sequence
