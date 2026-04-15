# `upgrade_v1_canonical.md` — Full Audit: Bugs, Mismatches & What To Do
**Date of audit:** April 15, 2026  
**Files read:** `docs/upgrade_v1_canonical.md`, `roadwork_classifier/config/base.py`, `roadwork_classifier/config/experiments.py`, `roadwork_classifier/model/losses.py`, `roadwork_classifier/train/run.py`, `roadwork_classifier/pyproject.toml`

***
## Executive Summary
The `upgrade_v1_canonical.md` doc (dated 2026-04-15) is a clean, well-written spec — but it describes a **package that does not exist yet** (`roadwork_classifier_v1`), while the actual repo contains the **old package** (`roadwork_classifier`) that is still actively being expanded. That one fact is the root of every conflict below. The doc says "stop expanding the old package," but 25+ new configs, a rewritten head, C-RADIOv4 support, and a full Trainer pipeline have all been added to the old package after that decision was supposedly final.

Beyond the strategy gap, there are **25 specific conflicts** between what the doc says and what the code actually does. They fall into five categories: version/tooling mismatches, config system mismatches, training default mismatches, missing pipeline stages, and naming inconsistencies. Each is listed below with the exact fix.

***
## Category 1 — Strategy: The Biggest Problem
### BUG 1 — The v1 package does not exist
**What the doc says (§2, §4):**  
> "Build `roadwork_classifier_v1` in parallel. Do not keep expanding old `roadwork_classifier`."

**What the repo actually contains:**  
The entire codebase is still `roadwork_classifier/` — the old package. The `v1` package with `src/` layout, `uv.lock`, `jsonargparse + Pydantic`, YAML configs, and all the stage isolation described in the doc has **never been created**. Meanwhile, the old package has been expanded significantly: C-RADIOv4 support added, 25+ experiments registered, `run.py` extended to ~800 lines, losses rewritten, new `calibration.py`, `ema.py`, `soup.py` added.

**Impact:** Every single section of the doc (§4 layout, §5 deps, §6 config, §13 stages, §25 CI) describes a package that does not exist. Agents reading this doc to implement work will create files in the wrong place or try to call tools that don't exist.

**What to do:**  
Either (a) formally decide the old package IS v1 and rewrite the doc to reflect reality, or (b) actually create the `roadwork_classifier_v1/` directory with the `src/` layout before the doc can be trusted. Right now the doc and the code are in parallel universes.

***
## Category 2 — Version & Tooling Mismatches
### BUG 2 — PyTorch version: doc says 2.11, pinned as 2.10.0, and 2.11 shipped March 23 2026
**What the doc says (§2, §5):**  
> `"torch>=2.11.0"` — Target 2.11 after C-RADIO smoke validation.

**What `pyproject.toml` has (pinned extras):**  
```toml
"torch==2.10.0"
```

**Reality (April 2026):** PyTorch 2.11.0 GA shipped on March 23, 2026. PyTorch 2.12 is already in planning. So the doc's target version is now the current stable release — but the lockfile still pins 2.10.0. The doc's phrase "target 2.11 after C-RADIO smoke validation" was correct at the time of writing but is now stale because 2.11 has been out for 3 weeks.[1][2][3]

**What to do:**  
Run the C-RADIO smoke validation the doc specifies (§5, 8 steps), confirm it passes on 2.11.0, then update both `pyproject.toml` min-version to `>=2.11.0` and the pinned extra to `torch==2.11.0`. The smoke validation is already documented — just run it.
### BUG 3 — Transformers version: doc says v5.5, it already exists
**What the doc says (§2):**  
> `"transformers>=5.5.0,<6.0"` — Target v5.5 after HF C-RADIO load and PEFT roundtrip validation.

**What `pyproject.toml` has (pinned):**  
```toml
"transformers==5.3.0"
```

**Reality:** Transformers v5.5.0 shipped April 1, 2026, and v5.5.4 is the current latest as of April 13. The doc target version already exists. The old package still pins 5.3.0.[4][5]

**What to do:**  
Upgrade to `transformers==5.5.4` (latest stable). Run the PEFT roundtrip smoke test the doc specifies. The `compute_loss_func` API changed between v4 and v5 — the old `run.py` already handles this (`make_compute_loss_func()` in `losses.py` uses the v5 `num_items_in_batch` spec), so the upgrade path is clean.
### BUG 4 — PEFT version: doc says 0.18.1, but 0.19.0 just shipped with GraLoRA
**What the doc says (§2, §12):**  
> `"peft>=0.18.1"` — "GraLoRA r32 all-linear" listed as a required experiment.

**What `pyproject.toml` has (pinned):**  
```toml
"peft==0.18.1"
```

**Reality:** PEFT 0.19.0 released April 14, 2026 — **yesterday**. This release adds GraLoRA natively to PEFT (previously you needed a custom implementation), along with BD-LoRA, PVeRA, PSOFT, and Cartridges. The doc says GraLoRA is a "required experiment if supported by installed PEFT" — PEFT now supports it natively.[6][7]

**What to do:**  
Upgrade to `peft==0.19.0`. The GraLoRA experiment in §26 Phase 5 is now unblocked. Update the pinned extra and test the adapter injection with the new version before starting the next GPU run.
### BUG 5 — Package manager: doc says `uv`, repo uses `pip` + `setuptools`
**What the doc says (§2, §5, §27 Phase 0):**  
> "`uv` with committed lockfile" — `uv sync`, `uv run roadwork-train`

**What the repo actually has:**  
`pyproject.toml` uses `setuptools` as build backend with `pip install -e .` instructions in comments. No `uv.lock` file exists anywhere in the repo. No `uv` configuration. All `run.py` CLI calls are `python -m roadwork_classifier.train.run train`.

**What to do:**  
If sticking with the old package: either add `uv.lock` alongside the existing `requirements.txt` and keep both, or drop the `uv` requirement from the doc. If creating v1: `uv init` + `uv add` each dependency + `uv lock` + commit `uv.lock`.
### BUG 6 — Python version: doc says 3.12+, pyproject.toml supports 3.10+
**What the doc says (§2, §5):**  
> `"requires-python = ">=3.12""`

**What `pyproject.toml` has:**  
```toml
requires-python = ">=3.10"
classifiers = ["Programming Language :: Python :: 3.10", "3.11", "3.12", "3.13"]
```

**Impact:** This is a minor mismatch but means CI could pass on Python 3.10 while the doc insists 3.12+. Python 3.10 lacks `match/case` syntax and some `typing` features used elsewhere.

**What to do:**  
If enforcing 3.12: change `requires-python = ">=3.12"` and remove 3.10/3.11 classifiers. If supporting 3.10+: update the doc.

***
## Category 3 — Config System Mismatch
### BUG 7 — Config engine: doc says `jsonargparse + Pydantic v2`, code uses a frozen dataclass + argparse
**What the doc says (§6):**  
```
jsonargparse + Pydantic v2 + YAML configs
```
Example command:
```bash
uv run roadwork-train fit \
  --config conf/experiments/cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml \
  --train.stage1.epochs=60
```

**What `base.py` and `run.py` actually use:**  
A `@dataclass(frozen=False)` class with a `__post_init__` validator. CLI parsing uses `argparse` in `run.py` (`parser.add_argument("--experiment", ...)`, `parser.add_argument("--run_dir", ...)`). No `jsonargparse`. No Pydantic. No YAML files at all in `conf/`.

**Impact:** Any agent following the doc's §6 config spec will fail immediately — the config system described in the doc does not exist. The YAML experiment files referenced (like `cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml`) do not exist anywhere in the repo.

**What to do:**  
This is a Phase 1 build task per §27. Either (a) add `jsonargparse` + Pydantic schemas on top of the existing dataclass system as a thin adapter layer, or (b) formally note in the doc that the current config system is the dataclass system until v1 is built.
### BUG 8 — Package layout: doc requires `src/` layout, repo uses flat layout
**What the doc says (§4):**  
```
roadwork_classifier_v1/
  src/
    roadwork_classifier_v1/
      cli/
      config/
        schemas/
      data/
      models/
        backbones/
        adapters/
      train/
        stages/
        calibration/
      analysis/
      infer/
      runtime/
      serve/
```

**What the repo has:**  
```
roadwork_classifier/
  config/
  data/
  model/
  train/
  infer/
  tools/
```
Flat layout, no `src/`, no `cli/`, no `analysis/`, no `serve/`, no `schemas/`, no stage-split files. The `train/` folder contains one 800-line `run.py` instead of the `stages/smoke.py`, `stages/lp.py`, `stages/peft.py` etc. that the doc specifies.

**Impact:** The doc's 250-line-per-file rule is violated by `run.py` (~800 lines), `base.py` (~400 lines), `experiments.py` (~500 lines). The "split by responsibility" directive has not been followed.

**What to do:**  
This is a Phase 2–3 refactor task. For the existing package: at minimum split `run.py` into stage files matching §4's `train/stages/` structure. For v1: create from scratch.

***
## Category 4 — Training Default Mismatches (These Affect Running Experiments)
These bugs exist **right now** in code that is being actively trained. They will produce different results than the doc specifies.
### BUG 9 — Default loss: doc says `asl`, code defaults to `focal`
**What the doc says (§20):**  
```yaml
loss:
  name: asl
  gamma_neg: 4
  gamma_pos: 0
  clip: 0.05
```
> "Label smoothing: not default."

**What `base.py` has:**  
```python
loss_type: ... = field(default="focal", ...)
```
And `dinov3h_apex` config explicitly sets `loss_type="focal", focal_alpha=0.25, focal_gamma=2.0`.

**Reality check:** This is not necessarily a bug in the *code* — it's a doc that hasn't caught up. The `losses.py` comments say PolyLoss is "2026 standard for ViT binary" and the `siglip2_apex` experiment uses `poly`. The doc's ASL default was decided before these experiments. But the doc still says ASL is canonical default.

**What to do:**  
Update §20 of the doc to reflect the current hierarchy: PolyLoss for SigLIP2/CutMix runs, Focal for DINOv3/C-RADIO runs, ASL demoted to "optional branch." Or — if ASL is truly the canonical default — change `base.py` default to `"asl"` and update all experiments that use focal to be explicit.
### BUG 10 — Stage 1 scheduler: doc says WSD, all apex experiments use cosine
**What the doc says (§16):**  
```yaml
stage1:
  scheduler: wsd
```
> "Stage 1 PEFT + WSD + EMA" is the canonical default.

**What `base.py` has:**  
```python
lr_scheduler: ... = field(default="cosine", ...)
```
`dinov3h_apex`: `lr_scheduler="cosine"`.  
`cradiov4h_apex`: `lr_scheduler="cosine"`.  
Only `cradiov4h_apex_lpft_wsd` uses WSD — it's a non-default variant experiment.

**Impact:** WSD allows checkpoint branching and soup from cooldown variants (§16 "WSD-S planned mode"). Using cosine means you cannot do WSD-S branching on existing runs.

**What to do:**  
Switch `dinov3h_apex` and `cradiov4h_apex` `lr_scheduler` to `"wsd"` with the ratios from §16: `wsd_warmup_ratio=0.05`, `wsd_stable_ratio=0.80`, `wsd_decay_ratio=0.15`. The WSD scheduler is already implemented in the codebase (`lr_scheduler="wsd"` is a valid choice in `base.py`). This is a one-line change per experiment.
### BUG 11 — EMA decay: doc says 0.9998, code uses 0.999 and base default is 0.9995
**What the doc says (§16):**  
```yaml
ema:
  decay: 0.9998
```

**What the code has:**  
- `base.py` default: `ema_decay=0.9995`  
- `dinov3h_apex`: `ema_decay=0.999`  
- `cradiov4h_apex`: `ema_decay=0.999`

The experiment comment says "decay=0.999 scaled to effective batch 32 (NeurIPS 2023 formula)" — but the doc says 0.9998 without a batch-size caveat.

**What to do:**  
Pick one: Either keep 0.999 (the experiment-level override with a batch-size justification) and update the doc, or use 0.9998 as the doc says and remove the batch-size override logic. The 0.999 vs 0.9998 difference corresponds to a ~5x different effective averaging window — this is a real hyperparameter, not cosmetic.
### BUG 12 — Soup strategy: doc says greedy, apex experiments use uniform, base default is greedy
**What the doc says (§19):**  
```yaml
soup:
  method: greedy
  top_k: 8
  candidate_source: ema_checkpoints
  objective: natix_reward
  fallback_objective: mcc
```

**What the code has:**  
- `base.py` default: `soup_strategy="greedy"` ✓ (matches doc)
- `dinov3h_apex`: `soup_strategy="uniform"` ✗  
- `cradiov4h_apex`: `soup_strategy="uniform"` ✗

The comment in experiments.py says: "Uniform soup (arxiv 2603.02181: uniform > greedy on same-run ckpts)." This is a legitimate research finding, but it contradicts the doc's canonical decision.

**What to do:**  
Update §19 to acknowledge that uniform soup is preferred when all checkpoints come from the same run (which is always true here), and greedy soup is for multi-run or cross-architecture merging. Change the doc or change the experiments — currently they disagree.
### BUG 13 — CutMix policy: doc says disabled in Stage 1, apex enables it in Stage 1
**What the doc says (§20):**  
```yaml
augmentation:
  lp:
    cutmix_alpha: 0.0
  stage1:
    cutmix_alpha: 0.0   # DISABLED
  stage2:
    cutmix_alpha: 0.0   # DISABLED (Stage 2-only ablation only)
```
> "Early adapter training needs clean labels."

**What `dinov3h_apex` and `cradiov4h_apex` have:**  
```python
mixing_mode="cutmix"   # ENABLED in Stage 1
```
The comment justifies it with "MediAug 2025: +2%."

**Impact:** This is a direct contradiction of the doc's canonical decision. Binary scene labels can be damaged by CutMix-mixed images (a frame that is 50% roadwork + 50% non-roadwork gets label 0.5, but a human would say it's either roadwork or not). The doc's reasoning is sound.

**What to do:**  
Either (a) test with `mixing_mode="none"` in Stage 1 and move CutMix to Stage 2 only as the doc says, or (b) update the doc to say CutMix in Stage 1 is accepted after ablation validation. Do not leave it contradicted in both places.
### BUG 14 — Calibration default: doc says temperature scaling, base.py defaults to `domain_aware`
**What the doc says (§21):**  
```yaml
calibration:
  method: temperature
  optimizer: lbfgs
  temperature_bounds: [0.5, 5.0]
  acceptance_ece: 0.05
```
> "Temperature scaling baseline with ECE gate. Threshold on `val_calib`."

**What `base.py` defaults to:**  
```python
calibration_method: ... = field(default="domain_aware", ...)
```
`dinov3h_apex` and `cradiov4h_apex` both use `calibration_method="enhanced"` (Venn-ABERS + Beta + Platt + ATS-CP ensemble).

**Impact:** The doc says start simple (temperature), then escalate. The code starts with the most complex option. If the enhanced calibrator fails on a new dataset split, there is no simple fallback wired in.

**What to do:**  
For v1: implement temperature scaling first as §21 specifies, validate ECE gate, then add enhanced methods. For the existing package: add an ECE acceptance gate to `DomainAwareCalibrator` so it can fall back to temperature if ECE > 0.05.
### BUG 15 — `torch_compile` default: doc says reject for C-RADIO PEFT, base.py defaults to True
**What the doc says (§2, §6):**  
> "Reject `torch_compile=true` for C-RADIO PEFT training unless explicit experimental override."

**What `base.py` has:**  
```python
torch_compile: bool = field(default=True, ...)
```
All apex experiments do set `torch_compile=False` explicitly — so the experiments are correct. But the **default is wrong**. Any new experiment that doesn't explicitly override it will silently enable `torch.compile`, which is known to crash with LoRA (inductor's min-cut partitioner fails on `scaled_dot_product_flash_attention` with LoRA adapters).

**What to do:**  
Change `base.py` default to `torch_compile=False`. The doc is right. The default should be the safe value; opt-in for inference-only experiments.
### BUG 16 — `llrd_decay` base default is 0.85, doc says 0.92, apex experiments correctly use 0.92
**What the doc says (§17):**  
```yaml
stage2:
  llrd_decay: 0.92
```

**What `base.py` has:**  
```python
llrd_decay: float = field(default=0.85, ...)
```
`dinov3h_apex` and `cradiov4h_apex` correctly override to `llrd_decay=0.92`.

**Impact:** A new experiment inheriting the base default will use 0.85 (too aggressive — deep blocks get ~3x less LR than intended, equivalent to the original broken setting that was fixed).

**What to do:**  
Change `base.py` default from `0.85` to `0.92` to match the doc and the proven experiments.
### BUG 17 — `asl_gamma_pos` base default is 1.0, doc says 0
**What the doc says (§20):**  
```yaml
loss:
  name: asl
  gamma_pos: 0
```

**What `base.py` has:**  
```python
asl_gamma_pos: float = field(default=1.0, ...)
```
The doc explicitly sets `gamma_pos=0` (no focusing on positives, only hard negative mining). The code defaults to 1.0 (light focusing on both classes). If someone runs an ASL experiment without explicitly setting `asl_gamma_pos`, they get different behavior than the doc specifies.

**What to do:**  
Change `base.py` default `asl_gamma_pos` to `0.0` per the doc.

***
## Category 5 — Missing Pipeline Stages (These Things Don't Exist Yet)
### BUG 18 — Data preflight stage: completely absent
**What the doc says (§8, §13):**  
Stage 1 of the pipeline is "data preflight." Outputs:
```
runs/<run>/preflight/data_validation.json
runs/<run>/preflight/split_report.json
runs/<run>/preflight/leakage_report.json
```
Checks: path exists, image readable, no duplicate SHA256 across splits, no sequence leakage, no GPS/time leakage, class balance report, resolution distribution.

**What `run.py` has:**  
`load_natix()` is called directly with no preflight. There is no `--action preflight` command. No `preflight/` directory is created. No manifest loading, no hash checking, no leakage detection.

**Impact:** If a corrupted image, duplicate hash, or sequence leak exists in the dataset, it will either crash mid-training (after hours of runtime) or silently inflate eval metrics.

**What to do:**  
Add `python -m roadwork_classifier.train.run preflight --experiment <name>` as a CLI action. It should: load the manifest JSON (§8 format), check all paths, verify SHA256 uniqueness across splits, write the three output JSONs to `runs/<run>/preflight/`. Gate the `train` action to require a `preflight_passed.json` sentinel (or `--skip-preflight` override).
### BUG 19 — Stage directory isolation: LP writes to sibling dir, not subdirectory
**What the doc says (§13, §15):**  
```
runs/<run>/
  lp/          ← LP artifacts here
  stage1/      ← Stage 1 artifacts here
```

**What `run.py` does:**  
LP creates `runs/<name>_lp/` (a **sibling** directory using string concatenation: `f"{config.run_name}_lp"`).  
Stage 2 creates `runs/<name>_partial/`.

**Impact:** The LP directory is not nested under the run directory. If you have multiple runs, their LP artifacts are scattered at the top level as `<name>_lp`, `<name>_partial`, etc. The sentinel system (which writes sentinels relative to `run_dir`) is inconsistent with this.

**What to do:**  
Change LP output to `run_dir / "lp"` and Stage 2 to `run_dir / "stage2"`. Update the LP config's `output_dir` accordingly.
### BUG 20 — Hard mining stage: completely absent
**What the doc says (§23):**  
After Stage 1: run hard mining.
```
runs/<run>/analysis/hard_examples.csv
runs/<run>/analysis/relabel_queue.csv
runs/<run>/analysis/failure_buckets.json
runs/<run>/analysis/fiftyone_export/
```
Selection: `abs(logit) < 0.5`, plus top-k high-confidence FP/FN.

**What `run.py` has:**  
No `--action mine` command. No `analysis/` directory created. No hard_examples.csv. No relabel queue. The `analysis/` package directory exists in the repo layout but `error_mining.py`, `bucket_metrics.py` etc. do not exist.

**Impact:** Without hard mining, label errors and difficult edge-case classes accumulate silently. The roadwork ontology buckets (§9) can never be created or refined.

**What to do:**  
Add `python -m roadwork_classifier.train.run mine --run runs/<name>` action. It should: load the Stage 1 best checkpoint, run inference on all train+val images, filter `abs(logit) < 0.5` for uncertain, sort FP/FN by confidence, write the CSV outputs to `runs/<run>/analysis/`.
### BUG 21 — Export stage: completely absent
**What the doc says (§24):**  
Required export tree:
```
export/<model_version>/
  weights/model.safetensors + adapter_model.safetensors + adapter_config.json
  preprocessing/preprocessor.json + image_size.json + normalization.json
  decision/calibration.json + threshold.json + label_schema.json
  metadata/run_manifest.json + dataset_manifest.json + metrics.json + ...
```
Predictor must not import HF Trainer, optimizer, or training stage internals.

**What the repo has:**  
`infer/predict.py` and `infer/ensemble.py` exist, but there is no `--action export` command in `run.py`. No `export/` tree is created. The predictor (`predict.py`) imports from the training pipeline (`DINOv3Classifier`, `apply_adapter`, etc.), which violates the doc's isolation requirement.

**Impact:** You cannot deploy the model without re-running training imports. There is no self-contained export artifact.

**What to do:**  
Add `python -m roadwork_classifier.train.run export --run runs/<name>` action. It writes the full export tree. The predictor at inference time should only need the export tree — no training imports.
### BUG 22 — Run registry: not written
**What the doc says (§25):**  
```
runs/registry.csv
```
Fields: run id, git commit, dataset version, model revision, feature mode, PEFT method, best MCC, best Natix reward, ECE, threshold, status.

**What `run.py` has:**  
`_save_versions()` writes `versions.json` (library versions only). No git commit recorded. No `registry.csv`. No central run index.

**What to do:**  
After each training stage completes, append a row to `runs/registry.csv`. Record `subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()` for the git commit. This takes 10 lines of Python.
### BUG 23 — CI: referenced tools don't exist
**What the doc says (§25):**  
```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
uv run roadwork-config-check --config conf/experiments/cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml
```

**What exists:**  
- `ruff` is in `dev` extras ✓  
- `mypy` is in `dev` extras (not `pyright` as the doc says) ✗  
- `pytest` is in `dev` extras ✓  
- `roadwork-config-check` CLI does not exist ✗  
- `conf/experiments/cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml` does not exist ✗  
- No `.github/workflows/` CI configuration ✗  
- No `Makefile` with CI targets ✗  
- `uv run` doesn't work because there's no `uv.lock` ✗

**What to do:**  
Replace `mypy` with `pyright` in dev extras. Add `roadwork-config-check` as a CLI entrypoint in `pyproject.toml` that validates a YAML config against Pydantic schemas (once those exist). Create `.github/workflows/ci.yml` with the ruff + pyright + pytest jobs.

***
## Category 6 — Naming Inconsistencies (These Cause Bugs if You Follow the Doc)
### BUG 24 — C-RADIO feature mode names: doc uses different names than the code
**What the doc says (§7):**  
Feature modes are:
- `dual_blend`
- `siglip_summary`
- `dinov3_summary_or_pooled`

**What `base.py` and `cradiov4.py` define:**  
```python
CRADIO_FEATURE_MODES = {"blended", "siglip2", "dual"}
```
The mapping is: `dual_blend` → `blended`, `siglip_summary` → `siglip2`, `dinov3_summary_or_pooled` → does not exist at all.

**Impact:** Any agent following the doc's §7 feature mode names will get a `ValueError` from `base.py`'s `__post_init__` validation.

**What to do:**  
Either rename the code constants to match the doc (`blended` → `dual_blend`, `siglip2` → `siglip_summary`), or update §7 of the doc to use the code's names (`blended`, `siglip2`, `dual`). The doc's experiment name `cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd` uses the doc's naming convention — this experiment name would also fail to parse.
### BUG 25 — Source file references use local absolute paths
**What the doc says (§1 "Source Coverage"):**  
All source documents are referenced as:
```
/home/sina/projects/driver/docs/upgrade1.md
/home/sina/projects/driver/docs/upgrade_v1.md
```

**Reality:** These are local absolute paths on one specific developer's machine. Any other developer or agent reading the doc cannot access these files. They should be relative GitHub paths like:
```
docs/upgrade1.md
docs/upgrade_v1.md
```

**What to do:**  
Replace all `/home/sina/projects/driver/docs/` prefixes with the relative path `docs/`. One find-replace.

***
## Consolidated Fix Priority Table
| # | Bug | Severity | Fix Time | Affects Live Training? |
|---|-----|----------|----------|----------------------|
| 2 | torch 2.10.0 pinned, 2.11 available | Medium | 30 min | No (backward compat) |
| 3 | transformers 5.3.0, 5.5.4 available | Medium | 30 min | No |
| 4 | peft 0.18.1, 0.19.0 available (+ GraLoRA) | High | 30 min | Yes — unblocks GraLoRA |
| 9 | Default loss focal vs ASL doc mismatch | Medium | 5 min | No (experiments override) |
| 10 | Stage 1 cosine vs WSD canonical default | **High** | 5 min | **Yes — WSD branching blocked** |
| 11 | EMA decay 0.999 vs 0.9998 | Medium | 5 min | Yes |
| 12 | Soup uniform vs greedy doc mismatch | Low | 5 min | No |
| 13 | CutMix in Stage 1 contradicts doc | **High** | 5 min | **Yes — label quality risk** |
| 15 | `torch_compile=True` default, should be False | **Critical** | 1 min | **Yes — crashes LoRA training** |
| 16 | `llrd_decay=0.85` base default, should be 0.92 | **High** | 1 min | **Yes — deep blocks get wrong LR** |
| 17 | `asl_gamma_pos=1.0` default, should be 0 | Medium | 1 min | No (ASL not default loss) |
| 18 | Data preflight stage missing | High | 3–5 hrs | No (pre-training safety) |
| 19 | LP dir is sibling not subdirectory | Medium | 1 hr | No |
| 20 | Hard mining stage missing | Medium | 4–6 hrs | No (post-Stage 1) |
| 21 | Export stage missing | High | 4–6 hrs | No (deployment blocker) |
| 22 | Run registry not written | Low | 30 min | No |
| 24 | Feature mode names wrong in doc | **Critical** | 5 min | **Yes — ValueError if followed** |
| 25 | Absolute local paths in §1 | Low | 5 min | No |
| 1 | v1 package doesn't exist | **Critical** | Weeks | Entire doc is aspirational |
| 5 | No uv, no lockfile | Medium | 2–4 hrs | No |
| 6 | Python 3.10+ vs 3.12+ | Low | 5 min | No |
| 7 | jsonargparse + Pydantic not built | High | 1–2 days | No (Phase 1 task) |
| 8 | Flat layout vs src/ layout | Medium | Days | No (Phase 2 refactor) |
| 23 | CI doesn't exist | Medium | 2–4 hrs | No |

***
## What To Do Right Now (This Week, Before Next GPU Run)
These five fixes take under 10 minutes total and affect every training run you do:

1. **`base.py` line 1** — Change `torch_compile: bool = field(default=True, ...)` to `default=False`. This prevents silent crashes.

2. **`base.py`** — Change `llrd_decay: float = field(default=0.85, ...)` to `default=0.92`. This ensures any new experiment gets the correct LLRD without needing to override.

3. **`base.py`** — Change `asl_gamma_pos: float = field(default=1.0, ...)` to `default=0.0` per the doc.

4. **`experiments.py` `dinov3h_apex` and `cradiov4h_apex`** — Change `lr_scheduler="cosine"` to `lr_scheduler="wsd"` with the §16 ratios. This enables WSD-S checkpoint branching for free.

5. **`docs/upgrade_v1_canonical.md` §7** — Change feature mode names from `dual_blend`/`siglip_summary` to `blended`/`siglip2` to match the code, or the next agent that reads the doc will immediately fail.

Then this week:
- Upgrade to `peft==0.19.0` and run the smoke test — GraLoRA is now natively available.
- Confirm PyTorch 2.11.0 passes C-RADIO smoke (the validation steps are already in §5), then update the pin.
- Add the run registry (`runs/registry.csv`) writer — 10 lines of Python at the end of each training stage.# `upgrade_v1_canonical.md` — Full Audit: Bugs, Mismatches & What To Do
**Date of audit:** April 15, 2026  
**Files read:** `docs/upgrade_v1_canonical.md`, `roadwork_classifier/config/base.py`, `roadwork_classifier/config/experiments.py`, `roadwork_classifier/model/losses.py`, `roadwork_classifier/train/run.py`, `roadwork_classifier/pyproject.toml`

***
## Executive Summary
The `upgrade_v1_canonical.md` doc (dated 2026-04-15) is a clean, well-written spec — but it describes a **package that does not exist yet** (`roadwork_classifier_v1`), while the actual repo contains the **old package** (`roadwork_classifier`) that is still actively being expanded. That one fact is the root of every conflict below. The doc says "stop expanding the old package," but 25+ new configs, a rewritten head, C-RADIOv4 support, and a full Trainer pipeline have all been added to the old package after that decision was supposedly final.

Beyond the strategy gap, there are **25 specific conflicts** between what the doc says and what the code actually does. They fall into five categories: version/tooling mismatches, config system mismatches, training default mismatches, missing pipeline stages, and naming inconsistencies. Each is listed below with the exact fix.

***
## Category 1 — Strategy: The Biggest Problem
### BUG 1 — The v1 package does not exist
**What the doc says (§2, §4):**  
> "Build `roadwork_classifier_v1` in parallel. Do not keep expanding old `roadwork_classifier`."

**What the repo actually contains:**  
The entire codebase is still `roadwork_classifier/` — the old package. The `v1` package with `src/` layout, `uv.lock`, `jsonargparse + Pydantic`, YAML configs, and all the stage isolation described in the doc has **never been created**. Meanwhile, the old package has been expanded significantly: C-RADIOv4 support added, 25+ experiments registered, `run.py` extended to ~800 lines, losses rewritten, new `calibration.py`, `ema.py`, `soup.py` added.

**Impact:** Every single section of the doc (§4 layout, §5 deps, §6 config, §13 stages, §25 CI) describes a package that does not exist. Agents reading this doc to implement work will create files in the wrong place or try to call tools that don't exist.

**What to do:**  
Either (a) formally decide the old package IS v1 and rewrite the doc to reflect reality, or (b) actually create the `roadwork_classifier_v1/` directory with the `src/` layout before the doc can be trusted. Right now the doc and the code are in parallel universes.

***
## Category 2 — Version & Tooling Mismatches
### BUG 2 — PyTorch version: doc says 2.11, pinned as 2.10.0, and 2.11 shipped March 23 2026
**What the doc says (§2, §5):**  
> `"torch>=2.11.0"` — Target 2.11 after C-RADIO smoke validation.

**What `pyproject.toml` has (pinned extras):**  
```toml
"torch==2.10.0"
```

**Reality (April 2026):** PyTorch 2.11.0 GA shipped on March 23, 2026. PyTorch 2.12 is already in planning. So the doc's target version is now the current stable release — but the lockfile still pins 2.10.0. The doc's phrase "target 2.11 after C-RADIO smoke validation" was correct at the time of writing but is now stale because 2.11 has been out for 3 weeks.[1][2][3]

**What to do:**  
Run the C-RADIO smoke validation the doc specifies (§5, 8 steps), confirm it passes on 2.11.0, then update both `pyproject.toml` min-version to `>=2.11.0` and the pinned extra to `torch==2.11.0`. The smoke validation is already documented — just run it.
### BUG 3 — Transformers version: doc says v5.5, it already exists
**What the doc says (§2):**  
> `"transformers>=5.5.0,<6.0"` — Target v5.5 after HF C-RADIO load and PEFT roundtrip validation.

**What `pyproject.toml` has (pinned):**  
```toml
"transformers==5.3.0"
```

**Reality:** Transformers v5.5.0 shipped April 1, 2026, and v5.5.4 is the current latest as of April 13. The doc target version already exists. The old package still pins 5.3.0.[4][5]

**What to do:**  
Upgrade to `transformers==5.5.4` (latest stable). Run the PEFT roundtrip smoke test the doc specifies. The `compute_loss_func` API changed between v4 and v5 — the old `run.py` already handles this (`make_compute_loss_func()` in `losses.py` uses the v5 `num_items_in_batch` spec), so the upgrade path is clean.
### BUG 4 — PEFT version: doc says 0.18.1, but 0.19.0 just shipped with GraLoRA
**What the doc says (§2, §12):**  
> `"peft>=0.18.1"` — "GraLoRA r32 all-linear" listed as a required experiment.

**What `pyproject.toml` has (pinned):**  
```toml
"peft==0.18.1"
```

**Reality:** PEFT 0.19.0 released April 14, 2026 — **yesterday**. This release adds GraLoRA natively to PEFT (previously you needed a custom implementation), along with BD-LoRA, PVeRA, PSOFT, and Cartridges. The doc says GraLoRA is a "required experiment if supported by installed PEFT" — PEFT now supports it natively.[6][7]

**What to do:**  
Upgrade to `peft==0.19.0`. The GraLoRA experiment in §26 Phase 5 is now unblocked. Update the pinned extra and test the adapter injection with the new version before starting the next GPU run.
### BUG 5 — Package manager: doc says `uv`, repo uses `pip` + `setuptools`
**What the doc says (§2, §5, §27 Phase 0):**  
> "`uv` with committed lockfile" — `uv sync`, `uv run roadwork-train`

**What the repo actually has:**  
`pyproject.toml` uses `setuptools` as build backend with `pip install -e .` instructions in comments. No `uv.lock` file exists anywhere in the repo. No `uv` configuration. All `run.py` CLI calls are `python -m roadwork_classifier.train.run train`.

**What to do:**  
If sticking with the old package: either add `uv.lock` alongside the existing `requirements.txt` and keep both, or drop the `uv` requirement from the doc. If creating v1: `uv init` + `uv add` each dependency + `uv lock` + commit `uv.lock`.
### BUG 6 — Python version: doc says 3.12+, pyproject.toml supports 3.10+
**What the doc says (§2, §5):**  
> `"requires-python = ">=3.12""`

**What `pyproject.toml` has:**  
```toml
requires-python = ">=3.10"
classifiers = ["Programming Language :: Python :: 3.10", "3.11", "3.12", "3.13"]
```

**Impact:** This is a minor mismatch but means CI could pass on Python 3.10 while the doc insists 3.12+. Python 3.10 lacks `match/case` syntax and some `typing` features used elsewhere.

**What to do:**  
If enforcing 3.12: change `requires-python = ">=3.12"` and remove 3.10/3.11 classifiers. If supporting 3.10+: update the doc.

***
## Category 3 — Config System Mismatch
### BUG 7 — Config engine: doc says `jsonargparse + Pydantic v2`, code uses a frozen dataclass + argparse
**What the doc says (§6):**  
```
jsonargparse + Pydantic v2 + YAML configs
```
Example command:
```bash
uv run roadwork-train fit \
  --config conf/experiments/cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml \
  --train.stage1.epochs=60
```

**What `base.py` and `run.py` actually use:**  
A `@dataclass(frozen=False)` class with a `__post_init__` validator. CLI parsing uses `argparse` in `run.py` (`parser.add_argument("--experiment", ...)`, `parser.add_argument("--run_dir", ...)`). No `jsonargparse`. No Pydantic. No YAML files at all in `conf/`.

**Impact:** Any agent following the doc's §6 config spec will fail immediately — the config system described in the doc does not exist. The YAML experiment files referenced (like `cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml`) do not exist anywhere in the repo.

**What to do:**  
This is a Phase 1 build task per §27. Either (a) add `jsonargparse` + Pydantic schemas on top of the existing dataclass system as a thin adapter layer, or (b) formally note in the doc that the current config system is the dataclass system until v1 is built.
### BUG 8 — Package layout: doc requires `src/` layout, repo uses flat layout
**What the doc says (§4):**  
```
roadwork_classifier_v1/
  src/
    roadwork_classifier_v1/
      cli/
      config/
        schemas/
      data/
      models/
        backbones/
        adapters/
      train/
        stages/
        calibration/
      analysis/
      infer/
      runtime/
      serve/
```

**What the repo has:**  
```
roadwork_classifier/
  config/
  data/
  model/
  train/
  infer/
  tools/
```
Flat layout, no `src/`, no `cli/`, no `analysis/`, no `serve/`, no `schemas/`, no stage-split files. The `train/` folder contains one 800-line `run.py` instead of the `stages/smoke.py`, `stages/lp.py`, `stages/peft.py` etc. that the doc specifies.

**Impact:** The doc's 250-line-per-file rule is violated by `run.py` (~800 lines), `base.py` (~400 lines), `experiments.py` (~500 lines). The "split by responsibility" directive has not been followed.

**What to do:**  
This is a Phase 2–3 refactor task. For the existing package: at minimum split `run.py` into stage files matching §4's `train/stages/` structure. For v1: create from scratch.

***
## Category 4 — Training Default Mismatches (These Affect Running Experiments)
These bugs exist **right now** in code that is being actively trained. They will produce different results than the doc specifies.
### BUG 9 — Default loss: doc says `asl`, code defaults to `focal`
**What the doc says (§20):**  
```yaml
loss:
  name: asl
  gamma_neg: 4
  gamma_pos: 0
  clip: 0.05
```
> "Label smoothing: not default."

**What `base.py` has:**  
```python
loss_type: ... = field(default="focal", ...)
```
And `dinov3h_apex` config explicitly sets `loss_type="focal", focal_alpha=0.25, focal_gamma=2.0`.

**Reality check:** This is not necessarily a bug in the *code* — it's a doc that hasn't caught up. The `losses.py` comments say PolyLoss is "2026 standard for ViT binary" and the `siglip2_apex` experiment uses `poly`. The doc's ASL default was decided before these experiments. But the doc still says ASL is canonical default.

**What to do:**  
Update §20 of the doc to reflect the current hierarchy: PolyLoss for SigLIP2/CutMix runs, Focal for DINOv3/C-RADIO runs, ASL demoted to "optional branch." Or — if ASL is truly the canonical default — change `base.py` default to `"asl"` and update all experiments that use focal to be explicit.
### BUG 10 — Stage 1 scheduler: doc says WSD, all apex experiments use cosine
**What the doc says (§16):**  
```yaml
stage1:
  scheduler: wsd
```
> "Stage 1 PEFT + WSD + EMA" is the canonical default.

**What `base.py` has:**  
```python
lr_scheduler: ... = field(default="cosine", ...)
```
`dinov3h_apex`: `lr_scheduler="cosine"`.  
`cradiov4h_apex`: `lr_scheduler="cosine"`.  
Only `cradiov4h_apex_lpft_wsd` uses WSD — it's a non-default variant experiment.

**Impact:** WSD allows checkpoint branching and soup from cooldown variants (§16 "WSD-S planned mode"). Using cosine means you cannot do WSD-S branching on existing runs.

**What to do:**  
Switch `dinov3h_apex` and `cradiov4h_apex` `lr_scheduler` to `"wsd"` with the ratios from §16: `wsd_warmup_ratio=0.05`, `wsd_stable_ratio=0.80`, `wsd_decay_ratio=0.15`. The WSD scheduler is already implemented in the codebase (`lr_scheduler="wsd"` is a valid choice in `base.py`). This is a one-line change per experiment.
### BUG 11 — EMA decay: doc says 0.9998, code uses 0.999 and base default is 0.9995
**What the doc says (§16):**  
```yaml
ema:
  decay: 0.9998
```

**What the code has:**  
- `base.py` default: `ema_decay=0.9995`  
- `dinov3h_apex`: `ema_decay=0.999`  
- `cradiov4h_apex`: `ema_decay=0.999`

The experiment comment says "decay=0.999 scaled to effective batch 32 (NeurIPS 2023 formula)" — but the doc says 0.9998 without a batch-size caveat.

**What to do:**  
Pick one: Either keep 0.999 (the experiment-level override with a batch-size justification) and update the doc, or use 0.9998 as the doc says and remove the batch-size override logic. The 0.999 vs 0.9998 difference corresponds to a ~5x different effective averaging window — this is a real hyperparameter, not cosmetic.
### BUG 12 — Soup strategy: doc says greedy, apex experiments use uniform, base default is greedy
**What the doc says (§19):**  
```yaml
soup:
  method: greedy
  top_k: 8
  candidate_source: ema_checkpoints
  objective: natix_reward
  fallback_objective: mcc
```

**What the code has:**  
- `base.py` default: `soup_strategy="greedy"` ✓ (matches doc)
- `dinov3h_apex`: `soup_strategy="uniform"` ✗  
- `cradiov4h_apex`: `soup_strategy="uniform"` ✗

The comment in experiments.py says: "Uniform soup (arxiv 2603.02181: uniform > greedy on same-run ckpts)." This is a legitimate research finding, but it contradicts the doc's canonical decision.

**What to do:**  
Update §19 to acknowledge that uniform soup is preferred when all checkpoints come from the same run (which is always true here), and greedy soup is for multi-run or cross-architecture merging. Change the doc or change the experiments — currently they disagree.
### BUG 13 — CutMix policy: doc says disabled in Stage 1, apex enables it in Stage 1
**What the doc says (§20):**  
```yaml
augmentation:
  lp:
    cutmix_alpha: 0.0
  stage1:
    cutmix_alpha: 0.0   # DISABLED
  stage2:
    cutmix_alpha: 0.0   # DISABLED (Stage 2-only ablation only)
```
> "Early adapter training needs clean labels."

**What `dinov3h_apex` and `cradiov4h_apex` have:**  
```python
mixing_mode="cutmix"   # ENABLED in Stage 1
```
The comment justifies it with "MediAug 2025: +2%."

**Impact:** This is a direct contradiction of the doc's canonical decision. Binary scene labels can be damaged by CutMix-mixed images (a frame that is 50% roadwork + 50% non-roadwork gets label 0.5, but a human would say it's either roadwork or not). The doc's reasoning is sound.

**What to do:**  
Either (a) test with `mixing_mode="none"` in Stage 1 and move CutMix to Stage 2 only as the doc says, or (b) update the doc to say CutMix in Stage 1 is accepted after ablation validation. Do not leave it contradicted in both places.
### BUG 14 — Calibration default: doc says temperature scaling, base.py defaults to `domain_aware`
**What the doc says (§21):**  
```yaml
calibration:
  method: temperature
  optimizer: lbfgs
  temperature_bounds: [0.5, 5.0]
  acceptance_ece: 0.05
```
> "Temperature scaling baseline with ECE gate. Threshold on `val_calib`."

**What `base.py` defaults to:**  
```python
calibration_method: ... = field(default="domain_aware", ...)
```
`dinov3h_apex` and `cradiov4h_apex` both use `calibration_method="enhanced"` (Venn-ABERS + Beta + Platt + ATS-CP ensemble).

**Impact:** The doc says start simple (temperature), then escalate. The code starts with the most complex option. If the enhanced calibrator fails on a new dataset split, there is no simple fallback wired in.

**What to do:**  
For v1: implement temperature scaling first as §21 specifies, validate ECE gate, then add enhanced methods. For the existing package: add an ECE acceptance gate to `DomainAwareCalibrator` so it can fall back to temperature if ECE > 0.05.
### BUG 15 — `torch_compile` default: doc says reject for C-RADIO PEFT, base.py defaults to True
**What the doc says (§2, §6):**  
> "Reject `torch_compile=true` for C-RADIO PEFT training unless explicit experimental override."

**What `base.py` has:**  
```python
torch_compile: bool = field(default=True, ...)
```
All apex experiments do set `torch_compile=False` explicitly — so the experiments are correct. But the **default is wrong**. Any new experiment that doesn't explicitly override it will silently enable `torch.compile`, which is known to crash with LoRA (inductor's min-cut partitioner fails on `scaled_dot_product_flash_attention` with LoRA adapters).

**What to do:**  
Change `base.py` default to `torch_compile=False`. The doc is right. The default should be the safe value; opt-in for inference-only experiments.
### BUG 16 — `llrd_decay` base default is 0.85, doc says 0.92, apex experiments correctly use 0.92
**What the doc says (§17):**  
```yaml
stage2:
  llrd_decay: 0.92
```

**What `base.py` has:**  
```python
llrd_decay: float = field(default=0.85, ...)
```
`dinov3h_apex` and `cradiov4h_apex` correctly override to `llrd_decay=0.92`.

**Impact:** A new experiment inheriting the base default will use 0.85 (too aggressive — deep blocks get ~3x less LR than intended, equivalent to the original broken setting that was fixed).

**What to do:**  
Change `base.py` default from `0.85` to `0.92` to match the doc and the proven experiments.
### BUG 17 — `asl_gamma_pos` base default is 1.0, doc says 0
**What the doc says (§20):**  
```yaml
loss:
  name: asl
  gamma_pos: 0
```

**What `base.py` has:**  
```python
asl_gamma_pos: float = field(default=1.0, ...)
```
The doc explicitly sets `gamma_pos=0` (no focusing on positives, only hard negative mining). The code defaults to 1.0 (light focusing on both classes). If someone runs an ASL experiment without explicitly setting `asl_gamma_pos`, they get different behavior than the doc specifies.

**What to do:**  
Change `base.py` default `asl_gamma_pos` to `0.0` per the doc.

***
## Category 5 — Missing Pipeline Stages (These Things Don't Exist Yet)
### BUG 18 — Data preflight stage: completely absent
**What the doc says (§8, §13):**  
Stage 1 of the pipeline is "data preflight." Outputs:
```
runs/<run>/preflight/data_validation.json
runs/<run>/preflight/split_report.json
runs/<run>/preflight/leakage_report.json
```
Checks: path exists, image readable, no duplicate SHA256 across splits, no sequence leakage, no GPS/time leakage, class balance report, resolution distribution.

**What `run.py` has:**  
`load_natix()` is called directly with no preflight. There is no `--action preflight` command. No `preflight/` directory is created. No manifest loading, no hash checking, no leakage detection.

**Impact:** If a corrupted image, duplicate hash, or sequence leak exists in the dataset, it will either crash mid-training (after hours of runtime) or silently inflate eval metrics.

**What to do:**  
Add `python -m roadwork_classifier.train.run preflight --experiment <name>` as a CLI action. It should: load the manifest JSON (§8 format), check all paths, verify SHA256 uniqueness across splits, write the three output JSONs to `runs/<run>/preflight/`. Gate the `train` action to require a `preflight_passed.json` sentinel (or `--skip-preflight` override).
### BUG 19 — Stage directory isolation: LP writes to sibling dir, not subdirectory
**What the doc says (§13, §15):**  
```
runs/<run>/
  lp/          ← LP artifacts here
  stage1/      ← Stage 1 artifacts here
```

**What `run.py` does:**  
LP creates `runs/<name>_lp/` (a **sibling** directory using string concatenation: `f"{config.run_name}_lp"`).  
Stage 2 creates `runs/<name>_partial/`.

**Impact:** The LP directory is not nested under the run directory. If you have multiple runs, their LP artifacts are scattered at the top level as `<name>_lp`, `<name>_partial`, etc. The sentinel system (which writes sentinels relative to `run_dir`) is inconsistent with this.

**What to do:**  
Change LP output to `run_dir / "lp"` and Stage 2 to `run_dir / "stage2"`. Update the LP config's `output_dir` accordingly.
### BUG 20 — Hard mining stage: completely absent
**What the doc says (§23):**  
After Stage 1: run hard mining.
```
runs/<run>/analysis/hard_examples.csv
runs/<run>/analysis/relabel_queue.csv
runs/<run>/analysis/failure_buckets.json
runs/<run>/analysis/fiftyone_export/
```
Selection: `abs(logit) < 0.5`, plus top-k high-confidence FP/FN.

**What `run.py` has:**  
No `--action mine` command. No `analysis/` directory created. No hard_examples.csv. No relabel queue. The `analysis/` package directory exists in the repo layout but `error_mining.py`, `bucket_metrics.py` etc. do not exist.

**Impact:** Without hard mining, label errors and difficult edge-case classes accumulate silently. The roadwork ontology buckets (§9) can never be created or refined.

**What to do:**  
Add `python -m roadwork_classifier.train.run mine --run runs/<name>` action. It should: load the Stage 1 best checkpoint, run inference on all train+val images, filter `abs(logit) < 0.5` for uncertain, sort FP/FN by confidence, write the CSV outputs to `runs/<run>/analysis/`.
### BUG 21 — Export stage: completely absent
**What the doc says (§24):**  
Required export tree:
```
export/<model_version>/
  weights/model.safetensors + adapter_model.safetensors + adapter_config.json
  preprocessing/preprocessor.json + image_size.json + normalization.json
  decision/calibration.json + threshold.json + label_schema.json
  metadata/run_manifest.json + dataset_manifest.json + metrics.json + ...
```
Predictor must not import HF Trainer, optimizer, or training stage internals.

**What the repo has:**  
`infer/predict.py` and `infer/ensemble.py` exist, but there is no `--action export` command in `run.py`. No `export/` tree is created. The predictor (`predict.py`) imports from the training pipeline (`DINOv3Classifier`, `apply_adapter`, etc.), which violates the doc's isolation requirement.

**Impact:** You cannot deploy the model without re-running training imports. There is no self-contained export artifact.

**What to do:**  
Add `python -m roadwork_classifier.train.run export --run runs/<name>` action. It writes the full export tree. The predictor at inference time should only need the export tree — no training imports.
### BUG 22 — Run registry: not written
**What the doc says (§25):**  
```
runs/registry.csv
```
Fields: run id, git commit, dataset version, model revision, feature mode, PEFT method, best MCC, best Natix reward, ECE, threshold, status.

**What `run.py` has:**  
`_save_versions()` writes `versions.json` (library versions only). No git commit recorded. No `registry.csv`. No central run index.

**What to do:**  
After each training stage completes, append a row to `runs/registry.csv`. Record `subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()` for the git commit. This takes 10 lines of Python.
### BUG 23 — CI: referenced tools don't exist
**What the doc says (§25):**  
```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
uv run roadwork-config-check --config conf/experiments/cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml
```

**What exists:**  
- `ruff` is in `dev` extras ✓  
- `mypy` is in `dev` extras (not `pyright` as the doc says) ✗  
- `pytest` is in `dev` extras ✓  
- `roadwork-config-check` CLI does not exist ✗  
- `conf/experiments/cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd.yaml` does not exist ✗  
- No `.github/workflows/` CI configuration ✗  
- No `Makefile` with CI targets ✗  
- `uv run` doesn't work because there's no `uv.lock` ✗

**What to do:**  
Replace `mypy` with `pyright` in dev extras. Add `roadwork-config-check` as a CLI entrypoint in `pyproject.toml` that validates a YAML config against Pydantic schemas (once those exist). Create `.github/workflows/ci.yml` with the ruff + pyright + pytest jobs.

***
## Category 6 — Naming Inconsistencies (These Cause Bugs if You Follow the Doc)
### BUG 24 — C-RADIO feature mode names: doc uses different names than the code
**What the doc says (§7):**  
Feature modes are:
- `dual_blend`
- `siglip_summary`
- `dinov3_summary_or_pooled`

**What `base.py` and `cradiov4.py` define:**  
```python
CRADIO_FEATURE_MODES = {"blended", "siglip2", "dual"}
```
The mapping is: `dual_blend` → `blended`, `siglip_summary` → `siglip2`, `dinov3_summary_or_pooled` → does not exist at all.

**Impact:** Any agent following the doc's §7 feature mode names will get a `ValueError` from `base.py`'s `__post_init__` validation.

**What to do:**  
Either rename the code constants to match the doc (`blended` → `dual_blend`, `siglip2` → `siglip_summary`), or update §7 of the doc to use the code's names (`blended`, `siglip2`, `dual`). The doc's experiment name `cradiov4h_dual_blend_dora_r64_pissa_lpft_wsd` uses the doc's naming convention — this experiment name would also fail to parse.
### BUG 25 — Source file references use local absolute paths
**What the doc says (§1 "Source Coverage"):**  
All source documents are referenced as:
```
/home/sina/projects/driver/docs/upgrade1.md
/home/sina/projects/driver/docs/upgrade_v1.md
```

**Reality:** These are local absolute paths on one specific developer's machine. Any other developer or agent reading the doc cannot access these files. They should be relative GitHub paths like:
```
docs/upgrade1.md
docs/upgrade_v1.md
```

**What to do:**  
Replace all `/home/sina/projects/driver/docs/` prefixes with the relative path `docs/`. One find-replace.

***
## Consolidated Fix Priority Table
| # | Bug | Severity | Fix Time | Affects Live Training? |
|---|-----|----------|----------|----------------------|
| 2 | torch 2.10.0 pinned, 2.11 available | Medium | 30 min | No (backward compat) |
| 3 | transformers 5.3.0, 5.5.4 available | Medium | 30 min | No |
| 4 | peft 0.18.1, 0.19.0 available (+ GraLoRA) | High | 30 min | Yes — unblocks GraLoRA |
| 9 | Default loss focal vs ASL doc mismatch | Medium | 5 min | No (experiments override) |
| 10 | Stage 1 cosine vs WSD canonical default | **High** | 5 min | **Yes — WSD branching blocked** |
| 11 | EMA decay 0.999 vs 0.9998 | Medium | 5 min | Yes |
| 12 | Soup uniform vs greedy doc mismatch | Low | 5 min | No |
| 13 | CutMix in Stage 1 contradicts doc | **High** | 5 min | **Yes — label quality risk** |
| 15 | `torch_compile=True` default, should be False | **Critical** | 1 min | **Yes — crashes LoRA training** |
| 16 | `llrd_decay=0.85` base default, should be 0.92 | **High** | 1 min | **Yes — deep blocks get wrong LR** |
| 17 | `asl_gamma_pos=1.0` default, should be 0 | Medium | 1 min | No (ASL not default loss) |
| 18 | Data preflight stage missing | High | 3–5 hrs | No (pre-training safety) |
| 19 | LP dir is sibling not subdirectory | Medium | 1 hr | No |
| 20 | Hard mining stage missing | Medium | 4–6 hrs | No (post-Stage 1) |
| 21 | Export stage missing | High | 4–6 hrs | No (deployment blocker) |
| 22 | Run registry not written | Low | 30 min | No |
| 24 | Feature mode names wrong in doc | **Critical** | 5 min | **Yes — ValueError if followed** |
| 25 | Absolute local paths in §1 | Low | 5 min | No |
| 1 | v1 package doesn't exist | **Critical** | Weeks | Entire doc is aspirational |
| 5 | No uv, no lockfile | Medium | 2–4 hrs | No |
| 6 | Python 3.10+ vs 3.12+ | Low | 5 min | No |
| 7 | jsonargparse + Pydantic not built | High | 1–2 days | No (Phase 1 task) |
| 8 | Flat layout vs src/ layout | Medium | Days | No (Phase 2 refactor) |
| 23 | CI doesn't exist | Medium | 2–4 hrs | No |

***
## What To Do Right Now (This Week, Before Next GPU Run)
These five fixes take under 10 minutes total and affect every training run you do:

1. **`base.py` line 1** — Change `torch_compile: bool = field(default=True, ...)` to `default=False`. This prevents silent crashes.

2. **`base.py`** — Change `llrd_decay: float = field(default=0.85, ...)` to `default=0.92`. This ensures any new experiment gets the correct LLRD without needing to override.

3. **`base.py`** — Change `asl_gamma_pos: float = field(default=1.0, ...)` to `default=0.0` per the doc.

4. **`experiments.py` `dinov3h_apex` and `cradiov4h_apex`** — Change `lr_scheduler="cosine"` to `lr_scheduler="wsd"` with the §16 ratios. This enables WSD-S checkpoint branching for free.

5. **`docs/upgrade_v1_canonical.md` §7** — Change feature mode names from `dual_blend`/`siglip_summary` to `blended`/`siglip2` to match the code, or the next agent that reads the doc will immediately fail.

Then this week:
- Upgrade to `peft==0.19.0` and run the smoke test — GraLoRA is now natively available.
- Confirm PyTorch 2.11.0 passes C-RADIO smoke (the validation steps are already in §5), then update the pin.
- Add the run registry (`runs/registry.csv`) writer — 10 lines of Python at the end of each training stage.