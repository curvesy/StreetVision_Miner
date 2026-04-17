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

’ve confirmed the current official uv guidance: uv.lock should live next to
  pyproject.toml, be committed, and be used with locked/frozen workflows. I’m
  comparing the old project’s dependency surface to the v1 pyproject now, then
  I’ll generate the lockfile in roadwork_classifier_v1/ and verify it is usable.

• I checked the old dependency surfaces too. There are a few runtime-critical
  packages present in the old project but still missing from v1’s pyproject,
  especially the C-RADIO remote-code support stack (timm, einops,
  open_clip_torch). I’m verifying those against the upgrade docs now before I
  lock, because locking the wrong dependency set just creates churn later.

• Searched

• Searched site:docs.astral.sh uv lock optional dependencies extras groups
  lockfile docs

────────────────────────────────────────────────────────────────────────────────

• I’m making one professional dependency pass before locking: moving dev tools
  to a real dependency-groups.dev block and filling the obvious C-RADIO runtime
  gaps from the old project plus upgrade docs. Then I’ll run uv lock in
  roadwork_classifier_v1/ and verify the lockfile is actually usable with uv
  sync --frozen.

────────────────────────────────────────────────────────────────────────────────

• The first uv lock attempt failed for a good reason, not a dependency conflict:
  uv tried to write into the default cache under /home/sina/.cache/uv, and that
  location is read-only in this sandbox. I’m rerunning with a project-local
  UV_CACHE_DIR so the lock is generated inside the workspace instead of the home
  cache.

• The second attempt hit the real remaining blocker: the sandbox has no DNS/
  network access, so uv cannot resolve packages from PyPI to build the lockfile.
  I can request an unsandboxed run just for uv lock with a project-local cache
  and then immediately verify it with a frozen sync.

• The real lock generation succeeded with network access. I’m doing two follow-
  ups now so this is actually professional and not just “a file appeared”:

  1. inspect the generated uv.lock
  2. verify it with a frozen sync path against the project-local cache and the
  new dependency groups/extras

• The lockfile is generated and I’ve inspected it. I’m doing one more
  professional check now: a frozen sync using the lockfile and a project-local
  uv cache. That verifies the lock is not just present, but actually consumable
  by uv in the project workflow.

• The frozen sync is actually exercising the lockfile now and pulling the locked
  graph into .venv. I’m polling it to completion before I call this done,
  because a half-finished sync is not a real verification.

• The lockfile is now not just generated, but validated through a real frozen
  sync into .venv. I’m doing one quick smoke check with the locked environment
  itself so we know the lock isn’t only syntactically valid, it can actually run
  the v1 CLI path.

• The locked environment can run the v1 CLI path. I’m checking its actual
  resolved stack now so I can update the remaining-work doc accurately and tell
  you whether the “actual stack behind target” gap is still true.

• uv.lock is generated, frozen-sync verified, and the locked .venv resolves to
  the intended modern stack. I’m updating the remaining-work doc now so it stops
  treating lockfile/stack alignment as untouched, and then I’ll give you the
  exact status.

────────────────────────────────────────────────────────────────────────────────

• Done the professional way.

  What I did

  - Verified the old project dependency surfaces before locking:
      - roadwork_classifier/requirements.txt
      - roadwork_classifier/pyproject.toml
  - Verified the current official uv workflow first, then locked v1 properly.
  - Updated roadwork_classifier_v1/pyproject.toml to avoid missing obvious C-
  RADIO/runtime deps before locking:
      - added timm
      - added einops
      - added open_clip_torch
      - added optional extras for calibration and data-quality
      - moved dev tools into [dependency-groups].dev

  Lockfile

  - Created roadwork_classifier_v1/uv.lock

  Validation

  - Ran real lock generation with uv
  - Ran real frozen sync into .venv
  - Ran v1 CLI from the locked .venv
  - Ran preflight from the locked .venv

  Locked stack now resolves to:

  - torch 2.11.0
  - torchvision 0.26.0
  - transformers 5.5.4
  - peft 0.19.1
  - datasets 4.8.4
  - albumentations 2.0.8
  - safetensors 0.7.0

  So this part is now real:

  - lockfile exists
  - frozen install works
  - locked env can run the v1 CLI
  - locked env is aligned with the intended modern stack

  I also updated docs/remaining-1.md so it no longer says uv.lock is missing or
  that stack alignment is untouched.

  Important truth
  What still remains is runtime proof, not lockfile setup:

  - real GPU smoke on the locked stack
  - real dataset execution
  - real export -> predictor proof

  Next best step
  Now that the env is locked, the next highest-value thing is:

  1. first real GPU smoke on the locked .venv
  2. then real dataset execution proof
  3. then export/predict proof

  If you want, I can prepare the exact GPU smoke checklist and commands next so
  rental time is not wasted.

To continue this session, run codex resume 019d97d4-c556-7e81-bdda-45c1f3851d45

⚠ MCP client for `mastra` failed to start: MCP startup failed: No such file or
  directory (os error 2)

⚠ MCP startup incomplete (failed: mastra)


› ok explain in detail what is remain or what should we do in detail


• Current State

  roadwork_classifier_v1 is now past the scaffold stage. It has:

  - modular package layout
  - split CLI
  - split config schemas
  - EMA-integrated candidate lifecycle
  - explicit soup stage
  - dataset/export validation minimums
  - uv.lock
  - frozen uv install verified
  - locked modern stack verified through CLI config-check and preflight

  The biggest remaining work is no longer “basic architecture.” It is mostly:

  - runtime proof
  - richer training/promotion depth
  - calibration/TTA/reporting expansion

  What Remains Now

  1. Real runtime proof
  This is the most important remaining gap.

  What still must be done:

  - run real C-RADIO GPU smoke on the locked .venv
  - confirm forward/backward on actual GPU
  - confirm LoRA gradients are alive
  - confirm PEFT save/load roundtrip on real weights
  - run one real dataset manifest through the full pipeline
  - run one real export -> predictor roundtrip on actual produced artifacts

  Why this matters:

  - tests and config checks prove structure
  - they do not prove C-RADIO + PEFT + Trainer + real data works end to end

  2. Promotion lifecycle is still basic
  You now have:

  - raw vs EMA promotion
  - soup comparison
  - stage sentinels
  - artifact metadata

  What is still missing:

  - richer candidate manifests
  - explicit deployable artifact manifests
  - lineage across LP -> Stage 1 -> Stage 2 -> soup -> export
  - one promotion summary that compares:
      - best raw
      - best EMA
      - best soup
      - final exported artifact

  Why this matters:

  - right now promotion works
  - but the run history is still thinner than the canonical plan

  3. Soup is baseline-complete, not final-complete
  You now have:

  - uniform soup
  - greedy soup
  - explicit candidate-path handling
  - comparison report

  Still missing:

  - heterogeneous multi-run candidate support
  - top-k EMA checkpoint collection during training
  - formal promotion table across all candidate classes
  - TIES/DARE branch
  - MonoSoup remains deferred

  Why this matters:

  - the current soup stage is good enough for first serious proof runs
  - but it is not the full final soup toolbox from the docs

  4. Calibration ladder is still incomplete
  You now have:

  - temperature scaling
  - domain-aware temperature
  - ECE gate
  - export-time calibration artifacts

  Still missing:

  - focal temperature
  - Platt scaling
  - Venn-Abers
  - fuller fallback ladder
  - enhanced-calibration parity with old repo
  - calibration drift reporting

  Why this matters:

  - current calibration is usable
  - not yet the richer 2026 ladder described in the upgrade docs

  5. TTA is still helper-level
  You now have:

  - selective TTA helpers
  - identity-first enforcement in config

  Still missing:

  - per-view validation pipeline
  - view-promotion logic
  - runtime TTA hit/skip logging
  - TTA ablation reports
  - StableTTA-style aggregation if it still makes sense after real proof runs

  Why this matters:

  - TTA exists structurally
  - not yet as a validated policy subsystem

  6. Monitoring / reporting / review loop is still partial
  You now have:

  - hard mining helper
  - ROADWork external validation helper
  - bucket support
  - some validation/reporting minimums

  Still missing:

  - prediction log writer
  - drift reports
  - uncertainty bucket outputs
  - review queue export
  - richer FP/FN report packaging
  - gallery generation
  - delayed-label loop
  - temporal propagation candidate workflow
  - label-cleaning workflow integration

  Why this matters:

  - old project had more operational review tooling than v1 currently has

  7. Data platform is improved, but still not complete
  You now have:

  - manifest validation
  - split leakage checks
  - dataset version/hash reporting
  - validate-data CLI

  Still missing:

  - temporal utilities
  - bucket registry module
  - stronger lineage beyond manifest hash basics
  - more advanced data validation/reporting
  - optional DVC path if you want that later

  Why this matters:

  - the minimum serious data checks are in
  - the full data platform from the canonical spec is not yet in

  8. Deployment path is still basic
  You now have:

  - export tree
  - export manifest
  - export validation helper
  - validate-export CLI
  - export-side predictor

  Still missing:

  - stronger manifest coverage
  - load-time stack verification in predictor
  - deployment validation script beyond structural checks
  - richer license / model-card metadata
  - calibrated inference audit logs
  - future torch.export / TensorRT path

  Why this matters:

  - deployment artifacts are now inspectable and structurally validated
  - but not yet hardened for full production-style use

  9. Tracking layer is still minimal
  You now have:

  - registry CSV
  - telemetry module
  - optional tracking deps in pyproject

  Still missing:

  - tracking abstraction module
  - structured run summaries
  - branch comparison summaries
  - promotion history views
  - optional MLflow wiring if you still want it

  Why this matters:

  - current tracking is enough for local disciplined work
  - not yet a fuller experiment-management layer

  10. PEFT experiment ladder is still only partially real
  You now have:

  - core LoRA path
  - schema surface for soup
  - PEFT proof checks
  - config stubs for multiple methods

  Still missing:

  - real executable support checks for:
      - GraLoRA
      - DeLoRA
      - AuroRA
      - RSLoRA
      - orthogonal/LoRAM branch
      - WSD-S branch
      - schedule-free branch
  - TIES/DARE later

  Why this matters:

  - the main production path is good
  - the broader experimental ladder is still mostly planned, not proven

  11. ROADWork workflow is still partial
  You now have:

  - external validation helper
  - bucket support

  Still missing:

  - transfer evaluation harness
  - domain-gap diagnosis outputs
  - bucket-linked review loops
  - ontology-driven review workflow
  - temporal propagation candidate generation

  Why this matters:

  - ROADWork support exists as a seed
  - not yet as the full workflow described in the docs

  What I would do next, in order

  1. Run real GPU smoke on the locked .venv
  2. Run one real dataset execution
  3. Run one export -> predictor proof
  4. After that, expand calibration ladder
  5. Then TTA policy
  6. Then reporting/review outputs
  7. Then PEFT branch ladder and ROADWork workflow

  Short truth

  The project is now in a good state for the next serious phase.
  What remains is mostly no longer “build the skeleton.” It is:

  - prove the locked stack on real GPU/data
  - deepen the model-selection/calibration/reporting layers
  - expand the optional experimental branches carefully after proof

  If you want, I can give you the exact first GPU smoke procedure, command by
  command, using the locked .venv.

Priority-ordered todo                     
                                                                                                                                                  
  1. Write a one-command GPU smoke script against locked .venv that: loads nvidia/C-RADIOv4-H at 512, applies LoRA r64 PiSSA on the canonical     
  targets, runs one forward/backward, asserts trainable_lora_parameter_names non-empty, saves + reloads the adapter. Rental-time ~15 min.
  2. Run one real manifest through smoke + lp (2-3 epochs) + stage1 (3-5 epochs) on a small slice, verify the runs/<run>/ tree, sentinels, raw/EMA
   candidates, promoted/, registry.csv.                                                                                                           
  3. Do an export → predictor roundtrip from that small run; verify ExportManifest is readable and predictor can classify a single image without  
  importing transformers.Trainer.                                                                                                                 
  4. Fix the Stage 2 LLRD gap (_build_stage_optimizer) and the evaluator stage-strictness (load_model_from_artifact).                             
  5. Add top-k EMA checkpoint callback so Stage 1 soup has real candidates.
  6. Expand calibration ladder: add focal_temperature.py, platt.py, venn_abers.py, make pipeline.fit_temperature_and_threshold walk the ladder    
  with the ECE gate.                                                                                                                              
  7. Run full C-RADIO + LoRA r64 PiSSA + LP→Stage1+EMA+soup+cal on the real full manifest — this is your real baseline replacement for the MCC
  0.822 old model.                                                                                                                                
  8. After baseline lands, branch-compare PEFT ladder (GraLoRA → DeLoRA → AuroRA → DoRA) one epoch each as ablation.
  9. Build out reporting/review loop (prediction logs, uncertainty buckets, FP/FN gallery, review queue CSV).                                     
  10. TTA policy + drift reports last. 