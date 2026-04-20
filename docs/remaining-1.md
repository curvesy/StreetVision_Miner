# `roadwork_classifier_v1` Remaining Work

Date: 2026-04-16

Purpose: this file is the live remainder list for `roadwork_classifier_v1`.
It supersedes scattered chat notes. It is derived from:

- the current `roadwork_classifier_v1/` code
- the old `roadwork_classifier/` package
- [`upgrade_v1_canonical.md`](upgrade_v1_canonical.md)
- [`MIGRATION_MAP.md`](../roadwork_classifier_v1/MIGRATION_MAP.md)

This file excludes old deferred backbones unless explicitly noted.

## 1. What Is Already Implemented

These are no longer “remaining” items:

- modular `roadwork_classifier_v1/` package with `src/` layout
- C-RADIOv4-first model path
- config load and schema validation
- dataset load, split, transforms, sample conversion, collators
- NATIX `prepare-data` CLI with prepared `images/`, `manifest.jsonl`, and `dataset_info.json`
- vision-only PEFT targeting with text exclusion
- PEFT checkpoint validation and save/load
- smoke, LP, Stage 1, Stage 2 pipeline code
- Stage 2 LLRD optimizer grouping
- EMA integrated into Stage 1 and Stage 2 candidate runs
- raw vs EMA artifact save and promotion
- stage artifact helpers
- stage sentinel helpers
- checkpoint/proof helpers
- first split-out evaluator layer
- stricter artifact loading for expected PEFT vs full-model stages
- explicit soup stage with uniform and greedy baseline over explicit candidate artifacts
- bounded late-stage EMA snapshot collection for richer soup candidates
- export tree and export-side predictor
- `predict-export` CLI exists
- temperature and domain-aware calibration baseline
- uniform PEFT soup and uniform full-model soup
- runtime registry, memory snapshots, stack report, versions
- hard mining and ROADWork external validation helper
- CI workflow
- tests passing locally

## 2. Remaining Work By Category

### A. Runtime Proof Gaps

These are not code gaps. They require real execution.

1. Real GPU smoke proof
- load C-RADIO from v1 on GPU
- run forward and backward
- confirm LoRA gradients are alive
- confirm PEFT checkpoint save/load roundtrip

2. Real dataset execution proof
- run v1 against the real manifest/data
- prove transforms, sample conversion, collator, splits, labels, and metrics all work together

3. Real export -> predictor proof
- train one artifact
- export it
- load it only through export-side predictor
- run actual inference on images

### B. Environment / Stack Gaps

4. `uv.lock` is implemented
Current:
- `uv.lock` exists in `roadwork_classifier_v1/`
- lock was generated from the v1 `pyproject.toml`
- frozen sync was verified into `.venv`

5. Locked project stack is now aligned, but runtime proof still remains
Locked `.venv` preflight shows:
- `torch 2.11.0`
- `torchvision 0.26.0`
- `transformers 5.5.4`
- `peft 0.19.1`
- `datasets 4.8.4`

What remains:
- real runtime proof on that locked stack
- decide whether any package constraints should be tightened further after first GPU smoke

### C. Training-System Gaps

6. Soup is only partially complete
Current:
- uniform PEFT adapter soup exists
- uniform full-model soup exists
- explicit greedy soup stage exists
- soup candidate comparison report exists
- bounded late-stage EMA snapshot candidates are collected during Stage 1/Stage 2

Missing:
- richer heterogeneous candidate support across runs/recipes/seeds
- formal best-vs-uniform-vs-greedy promotion table across all candidate classes
- TIES/DARE branch after greedy baseline

7. Promotion lifecycle is still basic
Current:
- raw vs EMA promotion exists
- stage sentinels exist
- artifact metadata exists

Missing:
- richer candidate metadata
- explicit deployable artifact contract
- artifact lineage summary across stages
- best-vs-soup-vs-export promotion table

8. `pipeline.py` is still too central
Current:
- major logic moved into helpers
- run bootstrap moved to `train/context.py`
- run summaries moved to `train/telemetry.py`
- calibration/export moved to `train/stages/evaluate.py`

Missing:
- more of the orchestration should move into dedicated services so `pipeline.py` becomes a thin composition layer

### D. Calibration Gaps

9. Calibration ladder is incomplete
Current:
- temperature scaling
- focal temperature scaling
- domain-aware temperature
- ECE gate baseline

Missing:
- Platt scaling
- Venn-Abers
- CalAttn / instance-wise branch
- fuller enhanced calibration parity from old repo
- richer fallback ladder between methods
- calibration drift reporting

### E. TTA Gaps

10. TTA is still helper-level
Current:
- selective TTA helper functions
- export/evaluator path can now execute selective TTA
- identity-first validation rule

Missing:
- per-view validation pipeline
- StableTTA-style aggregation if justified
- explicit view-promotion policy
- runtime TTA hit/skip logging
- TTA ablation outputs by resolution/view set

### F. Monitoring / Reporting / Review Gaps

11. Monitoring is incomplete
Current:
- hard mining helper
- ROADWork validation helper
- bucket constants

Missing:
- prediction log writer
- uncertainty bucket outputs
- drift reports
- review queue export
- delayed-label loop
- temporal propagation candidate workflow
- label cleaning workflow integration

12. Reporting stack is incomplete
Current:
- hard mining
- external validation
- export tree

Missing:
- richer CSV/HTML reporting
- FP/FN package export
- gallery generation
- report packaging for review

### G. CLI / Config / Data Structure Gaps

13. CLI split is incomplete
Current:
- `cli/app.py` exists
- `cli/train.py` exists
- `cli/eval.py` exists
- `cli/export.py` exists
- `cli/validate_data.py` exists
- `cli/main.py` is now a compatibility shim

Missing:
- more validation/reporting commands can still be added later

14. Config split is incomplete
Current:
- `config/schemas/` exists with domain modules
- compatibility re-export remains in `config/schema.py`
- one loader entrypoint remains in `config/load.py`

Missing:
- validation module separation
- override helpers

15. Data platform is still basic relative to the canonical spec
Current:
- manifest loading
- NATIX prepare-data CLI exists
- splits
- transforms
- sample conversion
- metadata tagging
- manifest validation helpers exist
- split leakage checks exist
- dataset version/hash reporting exists
- `validate-data` CLI exists

Missing:
- temporal utilities
- bucket registry module
- richer data validation CLI
- explicit lineage/hash reporting beyond the current basics

### H. Tracking / Experiment Management Gaps

16. Tracking layer is still minimal
Current:
- registry CSV
- optional `mlflow` dependency entry

Missing:
- tracking abstraction module
- structured experiment summaries
- branch comparison summaries
- promotion history
- optional MLflow wiring without vendor lock-in

### I. PEFT Experiment Ladder Gaps

17. PEFT branch ladder is still only partially real
Current:
- core LoRA path exists
- config stubs exist for GraLoRA / DeLoRA / AuroRA / DoRA

Missing:
- verified implementation path for those branches
- support checks against installed PEFT
- orthogonal/LoRAM branch
- RSLoRA controlled branch
- WSD-S branch-cooldown path
- schedule-free optimizer branch
- TIES/DARE soup branch
- FlyLoRA remains future work

### J. ROADWork Workflow Gaps

18. ROADWork workflow is still partial
Current:
- external validation helper exists
- bucket support exists

Missing:
- transfer evaluation harness
- domain-gap diagnosis outputs
- bucket-tied review loops
- temporal propagation candidate generation
- fuller ontology-driven review workflow

### K. Deployment Gaps

19. Deployment path is still basic
Current:
- export tree
- model card
- export-side predictor
- export validation helper exists
- `validate-export` CLI exists
- export manifest now records export format

Missing:
- stronger artifact manifest coverage
- load-time stack verification in deployment path
- deployment validation script
- richer model-card/license metadata
- calibrated inference audit logs
- future `torch.export` / TensorRT path remains deferred

## 3. What Is Intentionally Deferred

These are not missing by mistake:

- active DINOv3 v1 training path
- active standalone SigLIP2 v1 training path
- FlyLoRA
- full TensorRT export acceleration path
- full external tracking stack as a required dependency

## 4. Recommended Order

### Must implement before first serious GPU rent

1. richer promotion/deployable artifact contract
2. further pipeline decomposition
3. optional BF16→FP16 guarded fallback if needed by first smoke
4. stage-aware reporting/review outputs

### Must prove on GPU / real data

1. real GPU smoke
2. real dataset execution
3. real export->predict roundtrip

### Good after first smoke passes

1. calibration ladder expansion
2. TTA policy expansion
3. monitoring/reporting/review outputs
4. ROADWork workflow expansion
5. PEFT branch ladder support

## 5. Short Truth

`roadwork_classifier_v1` is no longer a scaffold. It now has:

- runnable orchestration
- EMA-integrated candidate lifecycle
- stage proofs and sentinels
- export/inference base
- CI
- passing tests

But it is still not complete relative to:

- the canonical upgrade plan
- the old reporting/review workflow
- the runtime proof bar needed for “ready to rent GPU and trust results”

The biggest remaining gaps are now:

- real runtime proof
- calibration / TTA / monitoring expansion
- reporting/review depth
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
      - Platt scaling
      - Venn-Abers
      - richer enhanced calibration fallback ladder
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
• No, that is not me being overly conservative. It is me separating correctness work from opportunistic modernization.

  For your current situation, not doing those changes now does not hurt you in the important sense.

  What would hurt you now:

  - rerunning on contaminated data
  - merging a broad refactor with multiple moving parts
  - changing data pipeline, model loader,That is not me being conservative for the sake of it. It is me separating:
  - correctness blockers
  - performance/modernization ideas
  - architecture churn

  Right now your proven blocker was:

  - duplicate leakage
  - split contamination
  - invalid validation metrics

  None of these are fixed by:

  - torchvision v2
  - polars
  - torch.compile
  - cleanlab
  - timm loader rewrite
  - datasets 3.x

  So if you ask “does not doing those now hurt me?”, the honest answer is:

  - it does not hurt you on the main correctness path
  - it may delay some future speed/maintainability improvements
  - but it avoids introducing fresh bugs while you are still stabilizing the data pipeline

  That is not timidity. That is staged engineering.

  On the branch-count logging in _build_group_keys

  Yes, that is worth doing.

  That is small, useful, and directly related to the current split integrity question.

  Because right now the only subtle thing I still want visibility into is:

  - how many rows use sequence_id
  - how many fall back to timestamp
  - how many fall back to source+sample
  - how much of the data is actually protected by strong grouping

  That is exactly the kind of instrumentation you should add now.

  So:

  - approve branch-count logging in _build_group_keys
  - that is good operational visibility
  - that is not scope creep

  What happens if you do the other modernizations now

  Item by item:

  1. albumentations → torchvision v2

  - Could be fine.
  - Could also subtly change augmentation behavior and training distribution.
  - It does not solve leakage.
  - Doing it now mixes data-pipeline validation with augmentation migration.

  2. HF loader → timm rewrite

  - Could break model-loading assumptions, feature outputs, adapter behavior, or preprocessing.
  - Zero benefit for your current blocker.

  3. pandas → polars

  - Good in principle.
  - But your blocker path is not pandas-heavy right now.
  - Mostly noise for this patch.

  4. cleanlab

  - Useful later for data quality.
  - Not needed to fix exact duplicate leakage already proven by sha256.

  5. torch.compile

  - Can help throughput.
  - Can also introduce compile/debug friction.
  - Does not solve the contaminated-split issue.

  6. datasets 3.x

  - Might improve streaming performance.
  - Also changes a dependency you already have working on the rental.
  - Not the right thing to mix into a leakage repair.

  So no, skipping them now does not “hurt” you in the meaningful way.
  What hurts you is mixing multiple categories of change before you have a clean baseline.

  Professional way to think about it

  Phase 1:

  - make the data valid
  - make validation trustworthy
  - get one clean proof run
  - get one clean baseline run

  Phase 2:

  - modernize and optimize
  - benchmark one change at a time

  That is how you know whether an improvement actually helped.

  If you change:

  - splitter
  - dedup
  - leakage audit
  - loader
  - transforms
  - datasets version
  - compile mode

  all at once, then when something changes you won’t know why.

  So my actual answer

  - Logging branch counts in _build_group_keys: yes, do it
  - The “not worth changing now” list: not because I’m timid, but because those are second-phase improvements, not current blockers
  - If you want to be aggressive, do it in the right order:
      1. finish leakage fix
      2. get clean proof/baseline
      3. then pick one modernization at a time

  If you want the strongest answer:

  Skipping those now does not hurt your correctness.
  Doing them now can hurt your debugging velocity.

  That is the real tradeoff.

  If you want, I can suggest the exact branch-count logging payload to add in _build_group_keys so it is useful and not noisy.
