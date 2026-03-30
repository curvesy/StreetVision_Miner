Gap 1 — registry.py / Model Factory Integration Is Not Specified
The plan says "register in registry.py" but your codebase uses a MODEL_REGISTRY dict dispatched from trainer_factory.py. The plan does not specify WHERE exactly in trainer_factory.py to add the backbone_type == "siglip2" branch. You need to add:

python
# In trainer_factory.py, in the model building block:
elif config.backbone_type == "siglip2":
    from ..model.siglip2 import build_siglip2
    processor, model = build_siglip2(config)
Gap 2 — Stage 2 Weight Decay Split (Section 26 Warning)
The plan mentions in Section 26 that weight decay should be reduced for unfrozen backbone layers in Stage 2, but does NOT give the actual param group split code. Here is the fix:

python
# In trainer_factory.py, Stage 2 param groups:
param_groups = [
    # DoRA adapter weights — regularize normally
    {"params": dora_params, "lr": lr_partial, "weight_decay": 0.05},
    # Unfrozen backbone layers — low weight decay (SigLIP2 paper warning)
    {"params": unfrozen_backbone_params, "lr": lr_partial, "weight_decay": 0.01},
    # Head — no weight decay (already has dropout)
    {"params": head_params, "lr": lr_partial * 2, "weight_decay": 0.0},
]
Gap 3 — lp64.md's Hard-Coded eps=0.1 Bug In losses.py Is Not In The Plan's Bug List
The plan's Section 15 (Bug Fixes) mentions Fix A, B, C. But the ASL eps=0.1 bug (which affects your DINOv3 runs even after switching to SigLIP2) is buried in Section 40. It should be Bug Fix A, priority #1.

Gap 4 — torch_compile First-Run Warning
The plan says torch_compile=True, compile_mode="default" but does NOT warn you that the first epoch with torch_compile=True takes 3–5x longer due to graph tracing. For your first SigLIP2 run, set torch_compile=False for epoch 1, watch the logs are clean, then enable it.

Gap 5 — epochs_smoke=1 Is In The Config But Not In The Launch Sequence
The plan has epochs_smoke=1 in the experiment config. Your codebase runs a 1-batch smoke test before the main run. If the smoke test fails due to a missing PEFT module name (e.g., "q_proj" not found in SigLIP2), the error happens immediately and cheaply. The plan should explicitly say "smoke test will run automatically first — watch for KeyError: q_proj."

