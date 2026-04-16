
  2. Environment-proof work
  Partly now, partly not.
  uv.lock and version-policy code can be prepared now, but a real “2026 stack proven” claim needs dependency resolution and runtime validation.

  3. Runtime proof work
  Cannot be finished without real runs.
  This includes:

  - real GPU smoke
  - real LoRA backward proof on C-RADIO from v1
  - real dataset execution on your actual manifest
  - real export->predict roundtrip on trained artifacts

  So the short answer is:

  - Yes, we can do almost all of the remaining architectural/code gaps first.
  - No, we cannot honestly say “complete” until the proof runs happen.

  Below is the full remaining list, excluding old backbones.

  A. Proof/runtime gaps
  These are not code gaps anymore.

  1. Real GPU smoke proof
     What is missing:

  - load C-RADIO in v1 on a real GPU
  - forward/backward
  - confirm LoRA grads are alive
  - confirm checkpoint save/load roundtrip

  Why it matters:

  - this is the first real correctness proof
  - tests are not enough here

  2. Real dataset execution proof
     What is missing:

  - run v1 against your actual manifest/data
  - prove transforms, sample conversion, collator, splits, and labels all work together

  Why it matters:

  - most ML systems fail at real data boundaries, not unit tests

  3. Real export -> predictor proof
     What is missing:

  - train one artifact
  - export it
  - load it back only through export-side predictor
  - run actual inference

  Why it matters:

  - deployment path is only truly proven after this

  B. Environment/stack gaps
  These are partly code, partly ops.

  4. uv.lock is missing
     What is missing:

  - actual locked dependency graph

  Why it matters:

  - without lock, “2026 stack” is only intent, not reproducible engineering

  5. Actual stack is behind target
     Current local preflight showed:

  - torch 2.10.0
  - transformers 5.3.0
  - peft 0.18.1

  But v1 target is newer.

  What is missing:

  - align installed stack with target
  - prove v1 works on that stack

  Why it matters:

  - package metadata is not the same as a proven environment

  C. Training-system gaps
  These are the highest-value code gaps.

  6. EMA is not integrated into the real run flow
     Current:

  - EMA utility exists

  Missing:

  - EMA wired into Stage 1 and Stage 2 candidate runs
  - EMA artifact save/load
  - compare raw vs EMA checkpoints
  - reject full candidate runs when EMA is disabled if policy requires it
  - promotion logic based on EMA-backed evaluation

  Why it matters:

  - the canonical plan treats EMA as required for serious runs

  7. Greedy soup is missing
     Current:

  - uniform soup exists

  Missing:

  - greedy candidate selection
  - Natix-reward-first objective
  - comparison against single best and uniform soup
  - support for heterogeneous candidate sets

  Why it matters:

  - this is a real planned recipe-selection component, not optional polish

  8. Artifact/sentinel/promotion system is still too implicit
     Current:

  - behavior exists inside pipeline.py

  Missing:

  - dedicated artifacts.py
  - dedicated sentinels.py
  - dedicated checkpointing.py
  - dedicated promotion.py
  - richer metadata for each stage artifact
  - explicit “candidate / promoted / deployable” lifecycle

  Why it matters:

  - right now the code works, but the run system is still thinner than the canonical design

  9. Evaluator layer is not split out
     Current:

  - evaluation is embedded in pipeline flow

  Missing:

  - dedicated evaluator.py
  - reusable artifact evaluation entrypoint
  - comparison utilities for candidate runs

  Why it matters:

  - evaluation should be its own service, not mixed into orchestration

  D. Calibration gaps
  Current calibration is usable but not complete.

  10. Calibration ladder is incomplete
     Current:

  - temperature scaling
  - domain-aware temperature
  - ECE gate baseline

  Missing:

  - focal temperature
  - Platt scaling
  - Venn-Abers
  - CalAttn / instance-wise branch
  - enhanced calibration parity from old repo
  - fallback ladder between methods
  - calibration drift reporting

  Why it matters:

  - the plan explicitly wants calibration as a structured subsystem, not a single method

  E. TTA gaps
  11. TTA is helper-level, not production policy
  Current:

  - selective TTA helpers
  - identity-first rule

  Missing:

  - per-view validation pipeline
  - StableTTA-style aggregation policy
  - promotion logic for view sets
  - runtime TTA hit/skip logging
  - TTA ablation outputs by resolution and view

  Why it matters:

  - right now TTA is a utility, not an evaluated decision policy

  F. Monitoring/reporting/review gaps
  12. Monitoring is incomplete
  Current:

  - hard mining helper
  - ROADWork validation helper
  - buckets support

  Missing:

  - prediction log writer
  - drift reports
  - uncertainty bucket outputs
  - review queue export
  - delayed-label loop
  - temporal propagation candidate loop
  - label cleaning workflow integration

  Why it matters:

  - the canonical plan is not just training; it includes production review loops

  13. Reporting stack is incomplete
     Current:

  - hard mining
  - external validation
  - export tree

  Missing:

  - richer CSV/HTML reporting
  - FP/FN package export
  - gallery generation
  - report packaging for review

  Why it matters:

  - old repo had more reporting than v1 currently does

  G. CLI/config/data structure gaps
  These are architecture-cleanup gaps, not correctness blockers.

  14. CLI is still too centralized
     Current:

  - one cli/main.py

  Missing:

  - cli/train.py
  - cli/eval.py
  - cli/export.py
  - cli/validate_data.py
  - thin cli/app.py

  Why it matters:

  - current CLI is okay, but not the final clean surface

  15. Config architecture is still too centralized
     Current:

  - one main schema file
  - one loader

  Missing:

  - schema split by domain
  - validation module split
  - override module split
  - more explicit runtime/export schema separation

  Why it matters:

  - okay for now, but not final maintainable shape

  16. Data system is still basic relative to plan
     Current:

  - load/split/transforms/samples/metadata basics

  Missing:

  - leakage checks
  - temporal utilities
  - bucket registry
  - dataset version tracking
  - richer validation CLI
  - stronger lineage/hash outputs
  - optional DVC path later

  Why it matters:

  - enough to run, not enough to be the full data platform described in the plan

  17. Tracking/experiment management is still minimal
     Current:

  - registry CSV
  - optional mlflow dependency entry

  Missing:

  - tracking abstraction
  - structured run summaries
  - candidate comparison summaries
  - promotion history
  - optional MLflow integration

  Why it matters:

  - current experiment management is lightweight, not fully operational

  H. PEFT ladder gaps
  18. PEFT branch ladder is mostly planned, not fully executable
  Current:

  - core LoRA path
  - config stubs for GraLoRA / DeLoRA / AuroRA / DoRA

  Missing:

  - verified support checks against installed PEFT
  - orthogonal/LoRAM branch
  - RSLoRA controlled branch
  - WSD-S branch-cooldown branch
  - schedule-free optimizer branch
  - TIES/DARE soup branch
  - proper experimental gating for unsupported features

  Why it matters:

  - the plan includes a richer experiment ladder than the code currently supports

  I. Deployment gaps
  19. Deployment path is still basic
  Current:

  - export tree
  - model card
  - export-side predictor

  Missing:

  - stronger artifact manifest coverage
  - load-time stack verification
  - deployment validation script
  - richer model-card/license metadata
  - calibrated inference audit logs
  - future torch.export / TensorRT roadmap hooks

  Why it matters:

  - deployment exists, but not as a hardened subsystem yet

  J. ROADWork workflow gaps
  20. ROADWork workflow is only seeded
  Current:

  - external validation helper
  - buckets support

  Missing:

  - transfer evaluation harness
  - domain-gap diagnosis outputs
  - bucket-tied review loops
  - temporal propagation candidate generation
  - ontology-driven review workflow

  Why it matters:

  - the canonical plan treats ROADWork as a domain workflow, not just one helper

  ———

  ## What I think we should do before GPU rent

  Yes, we should do a large code pass first.

  Best order:

  1. EMA integration
  2. Artifact/sentinel/checkpoint/promotion split
  3. Evaluator split
  4. Greedy soup
  5. CLI split
  6. Config split
  7. Calibration ladder expansion
  8. TTA policy expansion
  9. Monitoring/reporting/review outputs
  10. Data lineage/leakage/version modules
  11. Tracking abstraction
  12. Deployment hardening
  13. PEFT experiment-ladder support checks
  14. ROADWork workflow modules
  15. uv.lock and stack-alignment prep

  Then:
  16. real GPU smoke
  17. real dataset execution proof
  18. real export/predict proof

  That is the correct order if you want to reduce wasted rental time.

  ## Important caution

  If you ask “can we finish all code first and only then test?”:

  - Mostly yes
  - but not perfectly

  Reason:
  some design decisions should still be validated by the first smoke before overbuilding around them.

  The biggest one is EMA integration and artifact promotion. That is safe to build now.
  The more speculative ones are:

  - advanced calibration ladder
  - StableTTA behavior
  - PEFT branch ladder details

  Those can still be coded now, but they are more likely to need adjustment after the first real proof run.

  ## Best practical answer

  If the goal is “minimize GPU waste,” then yes:

  - do the core systems work first
  - leave only runtime proof for the rental machine

  If the goal is “absolutely finish every possible thing before testing,” that is not ideal.
  You risk overengineering around unproven runtime behavior.

  So the professional answer is:

  - do all high-confidence system work now
  - then do the first real smoke
  - then finish the speculative branches on top of proven behavior

  If you want, I can turn this into a strict build queue next:

  - Must implement before first GPU run
  - Implement after first GPU smoke passes
  - Nice-to-have later


› ok do - Must implement before first GPU run
    - Implement after first GPU smoke passes
    - Nice-to-have later but it is nice for me to do all code thne rent gpu and test and dont forget anything you know


• Must Before GPU

  These are the things worth implementing before the first rented-GPU run because they reduce the chance of wasting the run on avoidable pipeline
  mistakes.

  1. EMA as a real run path

  - Wire EMA into Stage 1 and Stage 2 training.
  - Save EMA artifacts separately from raw weights.
  - Evaluate EMA vs raw and record which one wins.
  - Make full candidate runs fail or warn hard if EMA is disabled.
  - Files to add/split:
      - train/telemetry.py
      - train/promotion.py
      - train/artifacts.py

  2. Artifact, sentinel, checkpoint, promotion split

  - Move stage artifact logic out of train/pipeline.py.
  - Create explicit stage lifecycle:
      - LP artifact
      - Stage 1 candidate
      - Stage 1 promoted
      - Stage 2 candidate
      - deployable export
  - Store richer metadata:
      - config hash
      - stack report path
      - train/eval metrics
      - calibration state
      - whether artifact is raw / EMA / soup
  - Add modules:
      - train/sentinels.py
      - train/checkpointing.py
      - train/artifacts.py
      - train/promotion.py

  3. Dedicated evaluator

  - Pull evaluation logic out of pipeline into eval/evaluator.py or train/evaluator.py.
  - Support:
      - evaluate one artifact
      - compare multiple artifacts
      - use val_model, val_calib, test
      - output one normalized summary JSON
  - This is needed before greedy soup and promotion logic become clean.

  4. Greedy soup

  - Implement greedy soup for heterogeneous candidates.
  - Use objective:
      - Natix reward first
      - MCC second
  - Compare:
      - single best
      - uniform soup
      - greedy soup
  - Keep TIES/DARE deferred until base soup is proven.

  5. PEFT proof artifacts

  - Add hard proof JSONs for:
      - trainable LoRA count
      - optimizer coverage of trainable LoRA
      - target modules resolved
      - text-module exclusion check
      - gradient checkpointing and compile flags
  - Run these checks in:
      - smoke
      - Stage 1
      - after resume
  - This is one of the best anti-waste additions.

  6. CLI split

  - Split current cli/main.py into:
      - cli/app.py
      - cli/train.py
      - cli/eval.py
      - cli/export.py
      - cli/validate_data.py
  - Keep main.py as a thin router only.
  - This is mostly structure, but it keeps the system from regressing into one giant file.

  7. Config split

  - Break config/schema.py into domain modules:
      - config/schemas/model.py
      - config/schemas/peft.py
      - config/schemas/train.py
      - config/schemas/data.py
      - config/schemas/calibration.py
      - config/schemas/runtime.py
  - Keep one loader entrypoint.
  - Do this now, before the config grows more.

  8. Data lineage / validation minimum

  - Add:
      - leakage checks
      - dataset version/hash writer
      - richer validation CLI
      - explicit split manifest checks
  - This matters before real data runs.

  9. Deployment hardening minimum

  - Add:
      - export validation script
      - load-time stack verification in predictor
      - richer export manifest coverage
  - This catches bad exports before GPU reruns later.

  10. uv.lock and stack prep

  - Create the lockfile.
  - Keep target versions explicit.
  - You still need runtime proof later, but lockfile creation should happen before first serious run.

  ———

  Implement After First GPU Smoke Passes

  These are important, but they depend more on proven runtime behavior and should come after the first real smoke confirms the base path.

  1. Calibration ladder expansion

  - Add:
      - focal temperature
      - Platt scaling
      - Venn-Abers
      - enhanced calibration fallback ladder
  - Leave CalAttn as experimental after proof.

  2. TTA as real decision policy

  - Per-view validation pipeline
  - exact keep/drop logic for views
  - runtime skip/hit logging
  - ablation summaries by view and resolution
  - StableTTA-style conflict-aware aggregation if still justified after smoke

  3. Monitoring / review queue

  - prediction log writer
  - uncertainty-bucket outputs
  - review queue export
  - drift reports
  - delayed-label loop stubs

  4. Reporting parity

  - curated FP/FN exports
  - gallery generation
  - richer CSV/JSON report bundles
  - review packaging

  5. Tracking abstraction

  - tracking.py
  - structured run summaries
  - candidate comparison summaries
  - optional MLflow integration without hard vendor coupling

  6. ROADWork workflow expansion

  - transfer evaluation harness
  - domain-gap diagnosis outputs
  - bucket-linked review loops
  - temporal propagation candidate generation

  7. PEFT ladder execution support

  - support checks for:
      - GraLoRA
      - DeLoRA
      - AuroRA
      - DoRA
      - RSLoRA branch
      - orthogonal/LoRAM branch
  - These should be gated by installed PEFT support and real smoke success.

  ———

  Nice To Have Later

  These are good engineering improvements, but they should not delay first proof runs.

  1. TIES / DARE

  - Only after greedy soup baseline is working.

  2. WSD-S branch cooldown mode

  - Good experiment branch, not first-run critical.

  3. Schedule-free optimizer branch

  - Useful ablation, not correctness-critical.

  4. CalAttn

  - Interesting advanced calibration branch, but not a first-proof dependency.

  5. StableTTA advanced aggregation

  - Nice if basic selective TTA already proves value.

  6. TensorRT / torch.export roadmap

  - Deployment optimization, not training correctness.

  7. Full external tracking integration

  - MLflow or similar can wait until the artifact lifecycle is stable.

  8. FlyLoRA future branch

  - Explicitly future work.

  ———

  Best Practical Order

  If you want the smartest “do code first, then rent GPU” order, I would do:

  1. EMA integration
  2. artifact/sentinel/checkpoint/promotion split
  3. evaluator split
  4. greedy soup
  5. PEFT proof artifacts
  6. CLI split
  7. config split
  8. data lineage/validation minimum
  9. deployment hardening minimum
  10. uv.lock + stack prep
  11. first GPU smoke
  12. calibration ladder
  13. TTA policy
  14. monitoring/reporting/review
  15. ROADWork expansion
  16. PEFT branch ladder
  17. advanced deployment/experimental branches

  Important constraint

  You can do almost all code first, yes.
  But these still cannot be completed honestly before hardware/runtime proof:

  - real GPU smoke
  - real dataset execution proof
  - real trained export -> predictor proof
  - true stack validation on the final environment

  So the right mindset is:

  - finish all high-confidence engineering work now
  - leave only proof and runtime validation for the rented GPU

  If you want, next I can turn this into a file-by-file implementation queue for roadwork_classifier_v1/ so we execute it in the right order
  without missing anything.
