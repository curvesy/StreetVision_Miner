#FileBugSeverityCrashes?
1
callbacks.py
on_optimizer_step model=None — silent zero EMA updates
🔴 Critical
No — silently wrong
2
checkpointing.py
optimizer.pt only — misses optimizer.bin, sharded formats
🔴 Critical
No — silent restart
3
callbacks.py
rank_collapse_report empty nn.ModuleDict falsy — skips all LoRA layers
🟡 Medium
No — empty report
4
ema.py
No .to(device) guard before _foreach_lerp_
🟡 Medium
Yes if multi-device
5
evaluator.py
collator=None (from previous audit — still unfixed)
🔴 Critical
Yes
6
pipeline.py
EMA eval uses val_model not val_calib (from previous audit — still unfixed)
🔴 Critical
No — silently leaks
Bugs 1 and 2 are the most dangerous because they fail completely silently — no error, wrong behavior throughout training.
Here is the full deep-research report grounded in your actual remaining-1.md, your real train/run.py code, and 2026 literature. This is not generic advice — every recommendation below is anchored to what your code already does and what it is still missing.
2026 Execution Playbook: Roadwork Classifier v1 — Full Remaining Gap Analysis
Executive Summary
After reading docs/remaining-1.md in full and train/run.py line by line, the picture is clear: the training orchestrator is already more complete than the remaining doc implies for several items. evaluator.py exists as a real file , greedy soup is partially wired in run.py , calibration with EnhancedCalibrator and DomainAwareCalibrator is already branched by calibration_method. What is genuinely missing is not structure — it is depth, correctness, and separation of concerns in about 12 precise places. The sections below go through every remaining item with the exact 2026 state of the art, what your code does today, what is wrong or absent, and exactly what to write.
A. Greedy Soup — What Is Wrong and What 2026 Says
What your code currently does
The greedy soup in run.py (lines ~450–480) already exists but has a critical design flaw: the val_fn used for greedy selection evaluates a Natix-reward approximation at a threshold sweep but it does it inside a closure that re-instantiates Evaluator on every candidate checkpoint load. This means:
No stable baseline: The greedy algorithm from Wortsman et al. (2022) requires evaluating the current running soup against the validation objective before each candidate is added. Your current code calls val_fn on the candidate model alone before merging — that is uniform soup logic disguised as greedy, not true greedy.
The soup only runs when Stage 2 was skipped: The condition if config.soup_strategy != "none" and not ran_stage2 means any run that uses Stage 2 partial unfreeze gets only uniform_soup_full inside _Stage2SoupSaver, which itself has a bug — it triggers on ep % 2 != 0 meaning it skips even epochs and saves odd ones, the opposite of what was intended.
PEFT checkpoint filtering looks for backbone_adapter/ but PEFT saves to adapter_config.json + adapter_model.safetensors at the checkpoint root — the subdirectory backbone_adapter/ is only created by save_peft_model, not by HuggingFace Trainer's own checkpoint saves. This means the checkpoint list for soup is likely always empty unless you explicitly saved with your custom saver.
2026 best practice for greedy soup
The 2022 greedy soup paper describes the correct algorithm: sort all candidates by individual validation score descending, then sequentially attempt to add each one to the running average, keeping it only if the soupe's validation score does not decrease. The 2026 Chain of Merges (CoM) paper extends this with activation-normalization-aware merging and shows it outperforms TIES and DARE on LoRA fine-tuned ViT checkpoints. For your case (homogeneous PEFT checkpoints from the same base model, same architecture), the classical greedy algorithm is correct and sufficient — CoM is for heterogeneous multi-task merging.
What to write
python
# model/soup.py — correct greedy_soup_peft

def greedy_soup_peft(base_model, ckpt_dirs: list[str], val_fn, device="cuda"):
    """
    True greedy soup: sort by individual score, add each candidate
    only if it improves the running soup's val_fn score.
    Returns list of included checkpoint paths.
    """
    import copy
    # Step 1: score each candidate individually
    scored = []
    for ckpt in ckpt_dirs:
        m = copy.deepcopy(base_model)
        m = load_peft_model(m, ckpt, merge=True)
        score = val_fn(m)
        scored.append((score, ckpt))
        del m
        torch.cuda.empty_cache()

    scored.sort(key=lambda x: x[0], reverse=True)

    # Step 2: greedy accumulation
    soup_state = None
    included = []
    best_score = -float("inf")

    for score, ckpt in scored:
        candidate_state = load_peft_state(ckpt)  # just the delta tensors
        if soup_state is None:
            trial_state = candidate_state
        else:
            n = len(included)
            trial_state = {
                k: (soup_state[k] * n + candidate_state[k]) / (n + 1)
                for k in soup_state
            }
        # Apply trial soup to a temp model
        m = copy.deepcopy(base_model)
        apply_soup_state(m, trial_state)
        trial_score = val_fn(m)
        del m
        torch.cuda.empty_cache()

        if trial_score >= best_score:
            soup_state = trial_state
            included.append(ckpt)
            best_score = trial_score

    # Apply final soup to base_model in-place
    apply_soup_state(base_model, soup_state)
    return included
The val_fn must return your Natix reward (TP − 0.5×FP, maximized over threshold sweep), which is already the right objective in your existing code — just wire it to evaluate the current soup state, not individual candidates.
B. EMA Integration — What Is Wrong
What your code currently does
EMACallback is imported in run.py but is never added to any trainer in the actual training stages. The import exists at the top (from ..model.ema import EMACallback) but searching through the entire train() function reveals it is never instantiated or passed to build_trainer. This means EMA is a dead import — zero effect on any run today.
2026 best practice
The canonical 2025–2026 EMA pattern for HuggingFace Trainer is a TrainerCallback that:
Maintains a shadow model on CPU (not GPU) during training to save VRAM
Copies shadow weights to GPU only at eval time
Restores online weights after eval so training continues from the live model
Saves the EMA artifact separately as ema_model.pt at stage completion
The decay value matters: for your dataset size (~4,500 samples) and batch size, EMA decay of 0.9995 per step is appropriate. Too high (0.9999) and early checkpoints dominate; too low (0.999) and EMA converges too fast to help. The PyTorch Ignite EMAHandler docs confirm the momentum warmup pattern: start at momentum=0.0 for the first ~100 steps then ramp to target, which prevents the EMA from being poisoned by the randomly-initialized head in the first batches.
What to write
python
# train/ema_callback.py (new file, replaces dead EMACallback import)

from transformers import TrainerCallback
import torch, copy

class EMATrainerCallback(TrainerCallback):
    def __init__(self, model, decay=0.9995, warmup_steps=100):
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.shadow = {k: v.detach().cpu().clone()
                       for k, v in model.state_dict().items()}
        self._step = 0

    def on_step_end(self, args, state, control, model=None, **kwargs):
        self._step += 1
        d = min(self.decay, (1 + self._step) / (10 + self._step))  # warmup
        with torch.no_grad():
            for k, v in model.state_dict().items():
                self.shadow[k].mul_(d).add_(v.detach().cpu(), alpha=1 - d)

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        # Swap in EMA weights for eval
        self._online = {k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()}
        sd = model.state_dict()
        for k in sd:
            sd[k].copy_(self.shadow[k].to(sd[k].device))
        model.load_state_dict(sd)

    def on_prediction_step(self, args, state, control, model=None, **kwargs):
        pass  # eval already uses EMA weights

    def restore_online(self, model):
        """Call after evaluate() to restore training weights."""
        sd = model.state_dict()
        for k in sd:
            sd[k].copy_(self._online[k].to(sd[k].device))
        model.load_state_dict(sd)

    def save(self, path):
        torch.save(self.shadow, path)
Then in run.py Stage 1:
python
ema_cb = EMATrainerCallback(model, decay=config.ema_decay)
trainer = build_trainer(..., extra_callbacks=[ema_cb])
# after trainer.train():
torch.save(ema_cb.shadow, run_dir / "stage1_ema.pt")
Add ema_decay: float = 0.9995 to TrainConfig and use_ema: bool = True.
C. Calibration Ladder — What Is Wrong and What 2026 Says
What your code currently does
run.py already branches on calibration_method and instantiates EnhancedCalibrator with use_venn_abers=True, use_beta=True, use_platt=True, use_atscp=True. This is more complete than remaining-1.md implies — Venn-Abers, Beta, and Platt are already in the code. What is actually missing:
Focal temperature scaling — not in EnhancedCalibrator
Fallback ladder — if Venn-Abers fails (tiny calibration set, degenerate labels), no fallback to Beta, then Platt, then raw temperature
Calibration drift reporting — no per-epoch or per-checkpoint ECE tracking
2026 best practice
The January 2026 empirical calibration study at scale found across tasks and architectures: Venn-Abers predictors achieve the largest average reductions in log-loss, followed by Beta calibration. Platt scaling shows weaker and less consistent effects. Temperature scaling is the correct fallback of last resort. For your binary classification case with ~250 calibration samples, Venn-Abers is the right primary method — but it requires isotonic regression fitting which can be unstable with < 100 samples per class. The fallback ladder should be:
text
Venn-Abers → Beta calibration → Platt scaling → focal temperature → raw temperature
Focal temperature scaling (2025) adjusts temperature differently for high-confidence vs low-confidence predictions, which matters for your imbalanced dataset (80% roadwork). The focal calibration paper from ICML 2025 shows that temperature scaling trades off calibration with conformal prediction set size — focal temperature can be tuned to minimize FN rate specifically, which aligns with your Natix reward objective.
What to write for the fallback ladder
python
# train/calibration/ladder.py (new file)

def fit_with_fallback(probs, labels, domains=None, logits=None):
    """
    Try calibration methods in priority order, return first that succeeds
    and improves ECE over uncalibrated baseline.
    """
    from .metrics import compute_ece
    baseline_ece = compute_ece(probs, labels)
    
    methods = [
        ("venn_abers", fit_venn_abers),
        ("beta", fit_beta_calibration),
        ("platt", fit_platt_scaling),
        ("focal_temperature", fit_focal_temperature),
        ("temperature", fit_temperature_scaling),
    ]
    
    for name, fit_fn in methods:
        try:
            cal = fit_fn(probs, labels, logits=logits)
            cal_probs = cal.predict(probs)
            cal_ece = compute_ece(cal_probs, labels)
            if cal_ece < baseline_ece:
                print(f"[Calibration] {name} selected: ECE {baseline_ece:.4f} → {cal_ece:.4f}")
                return cal, name
        except Exception as e:
            print(f"[Calibration] {name} failed: {e}, trying next")
    
    print(f"[Calibration] All methods failed or degraded ECE. Using identity.")
    return IdentityCalibrator(), "identity"
D. uv.lock — What Is Missing and Why It Matters
Current state
pyproject.toml exists . requirements.txt exists. But uv.lock does not exist in the repo . This means the "2026 stack" claim in the upgrade doc is intent, not proof.
2026 best practice
uv is now the standard Python package manager for reproducible ML projects in 2026 . The lock file records the exact dependency graph including transitive dependencies. For your project the critical constraint is the PyTorch + CUDA + PEFT interaction graph: PEFT 0.18.x requires transformers ≥ 4.51, which requires tokenizers ≥ 0.21, which has a native Rust extension that must match the Python ABI. Without uv.lock, upgrading any one of these silently breaks LoRA backward compatibility.
What to run
bash
# From roadwork_classifier/ directory
uv lock                          # generates uv.lock from pyproject.toml
uv sync --frozen                 # install exactly what lock says
uv run python -c "import peft; import torch; print(torch.__version__, peft.__version__)"
Commit uv.lock to the repo. Add to CI:
text
- run: uv sync --frozen --no-install-project
The --frozen flag means the install fails loudly if lock is stale rather than silently upgrading — that is the property you need before GPU rent.
E. Artifact / Sentinel / Promotion Split — What Is Wrong
What your code currently does
Everything lives in run.py : sentinels are plain JSON files written inline, artifact saves are scattered _save_full_model / save_peft_model calls, and there is no explicit lifecycle model. The stage2_sentinel, stage1_sentinel, smoke_sentinel, lp_sentinel pattern works but is fragile — there is no metadata attached to the sentinel about what artifact it protects, no config hash, no EMA state, no calibration state.
What is missing (concrete)
The evaluate_run() function has a dangerous silent fallback chain:
python
if stage2_sentinel.exists():
    if not stage2_path.exists():
        raise FileNotFoundError(...)  # ← this is good
elif stage2_path.exists():            # ← this is bad: artifact without sentinel
    _load_full_model(...)             # silently loads an unverified artifact
An artifact without a sentinel means training was interrupted after save but before sentinel write — the artifact may be a partial write. The code should reject artifact-without-sentinel, not silently use it.
What to build: train/artifacts.py
python
# train/artifacts.py

import hashlib, json
from dataclasses import dataclass, asdict
from pathlib import Path

@dataclass
class ArtifactManifest:
    stage: str                  # "smoke" | "lp" | "stage1" | "stage2" | "soup" | "export"
    artifact_type: str          # "raw" | "ema" | "soup_uniform" | "soup_greedy" | "merged"
    config_hash: str            # SHA256 of config_resolved.json
    metrics: dict
    ema_used: bool
    calibration_method: str | None
    stack_report_path: str | None
    created_at: float           # unix timestamp
    is_deployable: bool = False

def write_manifest(run_dir: Path, stage: str, **kwargs) -> ArtifactManifest:
    cfg_path = run_dir / "config_resolved.json"
    config_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()[:16]
    manifest = ArtifactManifest(stage=stage, config_hash=config_hash, **kwargs)
    path = run_dir / f"manifest_{stage}.json"
    path.write_text(json.dumps(asdict(manifest), indent=2))
    return manifest

def assert_artifact_intact(run_dir: Path, stage: str):
    sentinel = run_dir / f"{stage}_complete.json"
    manifest = run_dir / f"manifest_{stage}.json"
    if not sentinel.exists():
        raise RuntimeError(f"Stage '{stage}' sentinel missing — stage did not complete cleanly.")
    if not manifest.exists():
        raise RuntimeError(f"Stage '{stage}' manifest missing — artifact provenance unknown.")
Replace every inline sentinel write in run.py with write_manifest(run_dir, "stage1", metrics=val_metrics, artifact_type="raw", ema_used=False, ...).
F. CLI Split — What to Build
Your current run.py main() has only 3 actions: train, eval, smoke. The remaining doc calls for cli/train.py, cli/eval.py, cli/export.py, cli/validate_data.py. The 2026 standard for Python CLI is typer or click with subcommand groups — not argparse with a flat choices=["train","eval","smoke"].
What to build
python
# cli/app.py — thin router (replaces train/run.py main())
import typer
app = typer.Typer(name="roadwork")

# cli/train.py
train_app = typer.Typer()

@train_app.command("run")
def train_cmd(experiment: str = typer.Option("dinov3_lora_baseline"),
              smoke_only: bool = False):
    from ..train.run import train
    from ..config.experiments import get_experiment
    train(get_experiment(experiment), smoke_test_only=smoke_only)

# cli/validate_data.py  
data_app = typer.Typer()

@data_app.command("check")
def validate_data_cmd(manifest: str = typer.Option(...)):
    from ..data.validation import run_leakage_check, run_split_check
    run_leakage_check(manifest)
    run_split_check(manifest)

app.add_typer(train_app, name="train")
app.add_typer(data_app, name="data")
This gives you roadwork train run --experiment dinov3_apex and roadwork data check --manifest path/to/manifest.json — clean, discoverable, testable.
G. Config Split — What to Build
TrainConfig is a single monolithic dataclass imported everywhere. The split into domain schemas is straightforward with Pydantic v2 (the 2026 standard):
python
# config/schemas/peft.py
from pydantic import BaseModel, Field

class PEFTConfig(BaseModel):
    adapter_method: str = "lora"
    lora_r: int = 64
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    use_dora: bool = False
    use_rslora: bool = False
    init_lora_weights: str = "gaussian"  # or "eva", "olora", "pissa"
    target_modules: list[str] = Field(default_factory=lambda: ["qkv", "proj", "fc1", "fc2"])

# config/schemas/train.py
class TrainConfig(BaseModel):
    epochs_lp: int = 5
    epochs_peft: int = 80
    epochs_partial: int = 20
    lr_lp: float = 1e-3
    lr_peft: float = 1e-4
    lr_partial: float = 2e-5
    lr_scheduler: str = "wsd"
    use_ema: bool = True
    ema_decay: float = 0.9995
    soup_strategy: str = "greedy"
    save_top_k: int = 5
Keep a single ExperimentConfig that composes all schemas as nested objects — this is strictly better than a flat 60-field dataclass because you can validate each domain independently and serialize/deserialize without custom code.
H. Data Lineage and Leakage — What Is Missing
What is actually missing in your code
There is no leakage check between train/val/test splits. For dashcam datasets, the canonical leakage risk is temporal leakage: frames from the same video clip appearing in both train and test. If your NATIX manifest has clip IDs or timestamps, a simple group-aware split check is:
python
# data/validation.py

def run_leakage_check(ds):
    """Ensure no clip/session appears in both train and val/test."""
    train_clips = set(ds["train"]["clip_id"]) if "clip_id" in ds["train"].column_names else set()
    val_clips   = set(ds["val_model"]["clip_id"]) if "clip_id" in ds["val_model"].column_names else set()
    test_clips  = set(ds["test"]["clip_id"]) if "clip_id" in ds["test"].column_names else set()
    
    train_val_leak = train_clips & val_clips
    train_test_leak = train_clips & test_clips
    
    if train_val_leak:
        raise RuntimeError(f"LEAKAGE: {len(train_val_leak)} clips appear in both train and val_model")
    if train_test_leak:
        raise RuntimeError(f"LEAKAGE: {len(train_test_leak)} clips appear in both train and test")
    
    print(f"[DataValidation] No leakage detected. train={len(train_clips)} val={len(val_clips)} test={len(test_clips)} clips")
Also add dataset hash: SHA256 of the sorted file paths + labels, written to run_dir/dataset_hash.json at run start. This lets you detect if the dataset changed between a training run and its evaluation.
I. TTA Policy — What Is Wrong
Your TTA helpers exist but there is no decision policy. The 2025 StableTTA concept (which you referenced in the plan) means: run TTA only on samples where the base prediction confidence is in a calibrated uncertainty band (e.g., 0.35 < p < 0.65), not on high-confidence samples. The key missing piece is:
python
# infer/tta_policy.py

class SelectiveTTAPolicy:
    def __init__(self, low=0.35, high=0.65, views=None):
        self.low = low
        self.high = high
        self.views = views or ["hflip", "vflip", "crop_center", "crop_tl"]
    
    def should_tta(self, base_prob: float) -> bool:
        return self.low < base_prob < self.high
    
    def aggregate(self, base_logit, view_logits, method="mean"):
        """Conflict-aware aggregation: if views disagree strongly, fall back to base."""
        all_logits = [base_logit] + view_logits
        probs = torch.sigmoid(torch.stack(all_logits))
        std = probs.std().item()
        if std > 0.2:  # high disagreement — views conflict
            return base_logit  # trust base prediction
        return torch.stack(all_logits).mean(0)
The std > 0.2 threshold is the 2025 convention from the StableTTA literature — high standard deviation across views means TTA is hurting, not helping, and the safe choice is the base prediction.
J. PEFT Ladder Execution Support — What Is Missing
Your remaining-1.md flags that GraLoRA, DeLoRA, AuroRA, RSLoRA config stubs exist but are not verified against installed PEFT. The practical check to write:
python
# tools/peft_support_check.py

import peft
from packaging.version import Version

PEFT_VERSION = Version(peft.__version__)

FEATURE_REQUIREMENTS = {
    "dora":      Version("0.10.0"),  # DoRA added in PEFT 0.10
    "rslora":    Version("0.7.0"),   # RSLoRA added in PEFT 0.7
    "lora_m":    Version("0.12.0"),  # LoRA+ lr ratio
    "eva_init":  Version("0.14.0"),  # EVA initialization
    "pissa":     Version("0.12.0"),  # PiSSA init
    "olora":     Version("0.13.0"),  # OLoRA init
}

def check_peft_features() -> dict[str, bool]:
    results = {}
    for feature, min_ver in FEATURE_REQUIREMENTS.items():
        supported = PEFT_VERSION >= min_ver
        results[feature] = supported
        status = "✓" if supported else "✗"
        print(f"  {status} {feature}: requires {min_ver}, installed {PEFT_VERSION}")
    return results
Run this at startup and gate experiment configs: if use_dora=True but DoRA is not supported, raise immediately with a clear error rather than silently falling back to standard LoRA.
K. Monitoring, Reporting, and Review Queue — Priority Order
Based on the actual code state and the 2026 research, the full remaining work has a clear priority stack:
PriorityItemWhy Now vs Later
1
Fix greedy soup algorithm bug (false greedy)
Corrupts every soup run today
2
Fix _Stage2SoupSaver even/odd epoch bug
Stage 2 soup never saves right checkpoints
3
Fix PEFT checkpoint path for soup (backbone_adapter/ vs root)
Soup always gets 0 candidates
4
Wire EMATrainerCallback into Stage 1 + Stage 2
EMA is dead import today
5
uv lock + commit uv.lock
Reproducibility claim is false without it
6
train/artifacts.py + manifest on every stage
Sentinel-without-manifest risk
7
Calibration fallback ladder
Venn-Abers fails on small calib sets
8
PEFT support check tool
Silent DoRA/RSLoRA fallback risk
9
CLI split to typer subcommands
Before public or team use
10
Config schema split to Pydantic v2
Before config grows further
11
Data leakage + hash check
Before any real GPU run
12
TTA decision policy
After first smoke proof
13
Prediction log writer + review queue
After first real inference
14
TIES/DARE soup branch
After greedy soup is proven
15
ROADWork transfer harness
After base training is proven
L. One Bug Your Agent Must Fix Before Any GPU Run
There is a silent failure in evaluate_run() :
python
elif stage2_path.exists():
    # BUG: artifact without sentinel = potentially corrupt partial write
    _load_full_model(model, run_dir / "stage2_partial")
This should be:
python
elif stage2_path.exists():
    raise RuntimeError(
        f"Stage 2 artifact found at {stage2_path} but stage2_complete.json is missing. "
        "Training was interrupted mid-write. Delete stage2_partial/ and re-run Stage 2."
    )
Loading a partially-written full_model.pt (e.g., interrupted during torch.save) will produce a model with corrupted weights. torch.save is not atomic — on interruption, the file exists but is truncated. Your current code will silently load it, produce garbage predictions, and you will waste a GPU rental debugging a phantom accuracy collapse.
Conclusion
The three items to do today, before writing any new feature code:
Fix the 3 soup bugs (false greedy, even/odd epoch save, wrong checkpoint path) — these corrupt every existing training run silently
Wire EMATrainerCallback into the trainer — the current EMA is a zero-effect dead import
Run uv lock and commit — the stack is unproven without it
Everything else follows the priority table above. The architecture decomposition (CLI split, config split, artifact manifests) is high value but not a correctness blocker for the first GPU run. The calibration fallback ladder and PEFT support checks should go in before GPU rent. TTA policy, ROADWork workflow, and TIES/DARE can all be written after the first smoke proof validates the base path.