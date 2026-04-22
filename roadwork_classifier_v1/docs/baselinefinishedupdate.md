# Baseline Finished Update

This note captures the current understanding of the baseline run, why it takes too much time, what is already correct in the repo, and what to do after baseline completes.

It is based on code inspection and run behavior seen so far. It is not a claim that all of the listed upgrades have already been implemented. This is a status and planning document.

## Current Read

The baseline pipeline is correct in broad structure, but it is slower than it should be on an A6000 48 GB.

The slowdown comes from two different buckets:

1. training throughput is conservative
2. post-training evaluation is expensive

Both are real.

## 1. Is The Speed Normal?

Honest answer: no, the A6000 is underutilized.

The main training-side reasons are:

- `gradient_checkpointing: true`
- `torch_compile: false`
- `batch_size: 4`
- `grad_accum: 8`

For this stack, those settings are fit-first, not speed-first.

### Why those settings cost time

#### Gradient checkpointing

- saves VRAM
- recomputes activations on backward
- slows training noticeably

This is usually a speed vs memory tradeoff, not an accuracy feature.

#### No compile

- leaves some performance unused
- may cost a meaningful amount of throughput
- should be tested carefully with PEFT, not flipped blindly in the middle of a critical run

#### Small batch size

- lowers throughput
- increases the relative cost of Python / launcher overhead
- pairs badly with expensive backbones if VRAM headroom exists

#### High grad accumulation

- preserves effective batch
- but adds many microsteps per optimizer step
- can be slower than a larger per-device batch on the same GPU if VRAM allows it

### Eval cost

Eval is also expensive:

- in-training eval is not using the TTA path, but still costs a lot at batch size 4
- post-training eval can be much more expensive because of soup, artifact reloading, and TTA-related work

## 2. What The Pipeline Actually Does

The full training pipeline order in this repo is:

1. smoke
2. LP
3. stage1
4. optional stage2
5. soup
6. calibration
7. test evaluation
8. export
9. pipeline completion

This means a "baseline run" is not just one long training stage. It also includes expensive post-training logic.

## 3. Save / Resume Behavior

### Stage1

Stage1 resume is wired.

The relevant pattern in the pipeline is:

```python
checkpoint = latest_valid_checkpoint(stage_dir(out, "stage1"))
trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
```

Meaning:

- if the same run directory already contains a valid stage1 checkpoint
- and you rerun the same config / run name
- stage1 should resume from the latest valid checkpoint

Checkpoint retention is bounded by:

- `save_strategy="epoch"`
- `save_total_limit=2`

### Smoke / LP

Smoke and LP do not currently resume. They run fresh.

This is usually acceptable because:

- they are short
- they are mainly sanity/warmup stages

### Stage2

Stage2 resume symmetry still needs review/fix before long stage2 campaigns are treated as robust against interruption.

## 4. Storage / Checkpoint Survival

If the GPU pod dies and runs are on ephemeral storage, checkpoints die with it.

This is a real operational risk.

The right assumption is:

- if `$ROADWORK_RUNS` is not on persistent or network-backed storage
- do not assume checkpoints survive termination

Recommended storage targets, in order:

1. RunPod network volume or equivalent persistent mounted volume
2. private Hugging Face Hub uploads for exports / stage artifacts
3. S3 / R2 / B2 for off-pod persistence
4. local `scp` / `rsync` only as fallback

Do not commit model weights to git.

What is acceptable to commit or upload as lightweight metadata:

- `artifact.json`
- `soup_report.json`
- calibration summaries
- metrics JSON files
- export manifest
- `MODEL_CARD.md`

## 5. Why Post-Training Takes So Much Time

This is the second major source of wall-clock cost.

The expensive path is:

- soup candidate ranking
- repeated artifact reloads
- TTA-related evaluation work
- calibration
- test evaluation
- export

### What makes soup expensive

Soup may:

- rank multiple candidate artifacts
- evaluate each on validation
- build averaged artifacts
- evaluate the averaged artifact again

That means repeated model reloads and inference passes.

### What makes TTA expensive

TTA is not free:

- multiple views
- extra forward passes
- possible view-selection logic

The repo now has improvements to reduce wasted work and improve logging, but TTA still adds real cost.

### What makes it feel like a hang

Historically, the problem was not only slowness. It was also poor visibility.

That is why extra logging around:

- soup candidate ranking
- TTA progress
- artifact evaluation

was important.

## 6. What Is Already 2026-Correct In The Repo

These parts are already strong and should not be casually removed:

- group-aware split logic plus multi-layer leakage audit
- sha256-based dedup and split checks
- PEFT with vision-only targeting and text-module rejection guard
- WSD scheduler support
- stable-mean-logits TTA with per-view gate
- domain-aware calibration path with ECE gate
- selective soup support
- EMA with snapshot support
- stage-aware trainer policy with best-model recovery

These are meaningful strengths of the repo.

## 7. What Still Looks Outdated Or Incomplete

These are the highest-value upgrades still worth considering.

### Big wins

- W&B integration for live curves and system monitoring
- private Hugging Face Hub auto-push for export / artifacts
- careful `torch_compile` enablement behind config flag
- disabling gradient checkpointing when VRAM headroom is confirmed
- stage2 resume symmetry

### Medium wins

- further batching or caching in TTA / artifact evaluation
- optimizer-memory reduction if batch increases are needed later
- Dockerfile / pinned runtime for faster new GPU bring-up
- CI for tests

### Nice-to-have

- DVC or similar data versioning layer
- more advanced training orchestration only if scale grows beyond this current setup

## 8. What Happens After Baseline Finishes

After a successful baseline, the next ladder is:

1. read baseline outputs
2. inspect `test_metrics.json`
3. inspect `pipeline_complete.json`
4. inspect `soup_report.json`
5. inspect calibration outputs
6. validate export
7. run one prediction sanity check

Only after that should the tuning ladder begin.

## 9. Tuning Ladder After Baseline

Recommended order:

1. learning-rate ladder
2. rank ladder
3. multi-seed reruns of the best point
4. stage2 once stage1 is stable
5. failure-bucket analysis

Candidate configs already mentioned in the repo/workflow:

- `a6000_lr_5e5_r64.yaml`
- `a6000_lr_1e4_r64.yaml`
- `a6000_lr_2e4_r64.yaml`
- `a6000_natix_baseline_r32.yaml`
- `a6000_dora_r32.yaml`

The principle is:

- establish a clean baseline first
- compare all later runs against it
- do not tune multiple dimensions at once if you want interpretable results

## 10. Future Data Growth

When more Natix data or zero-shot negatives arrive, the order should be:

1. place new raw data where prepare-data expects it
2. rerun prepare-data
3. rerun validate-data
4. retrain from clean configs
5. keep validation and test untouched

Zero-shot negatives should never contaminate validation or test.

## 11. Practical One-Month Rental Advice

Before launching a serious campaign, the ideal setup would be:

1. persistent storage for runs and data
2. W&B for monitoring
3. private HF repo for exports / important artifacts
4. small metadata snapshots pushed off-pod
5. compile tested on smoke before using broadly
6. gradient checkpointing disabled if VRAM confirms headroom
7. stage2 resume fixed
8. reproducible runtime packaging

## 12. Bottom Line

The baseline taking too much time is real.

The detailed reason is:

- training settings are conservative for fit/stability
- post-training evaluation is heavy

So the real root cause is not one knob. It is the combination of:

- gradient checkpointing
- small train batch
- no compile
- repeated artifact reloads
- soup candidate evaluation
- TTA-related inference work
- calibration and export passes

The repo is much more correct than before, but it is not yet tuned for maximum A6000 throughput.

That is the right interpretation to carry forward after baseline.

