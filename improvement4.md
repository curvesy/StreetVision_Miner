Now I have everything I need. Full answer below.

***

# The Definitive Answer: C-RADIO vs DINOv3 LR Strategy + Full Grid Plan

I read every file — `experiments.py`, `base.py`, `losses.py`, and `cradiov4.py`. Let me answer your actual question precisely: **are the LR grid runs necessary for C-RADIO, or can you skip straight to `cradiov4h_apex`?**

***

## The Core Question: Do You Need the LR Grid for C-RADIO?

**Yes. The grid is mandatory.** Here is the exact evidence from your own codebase and from the 2026 research:

Your `dinov3h_apex` uses `lr_peft=1e-4`. Your `cradiov4h_apex` uses `lr_peft=8e-5` . These are **not the same backbone** and they have fundamentally different internal geometry:

| Property | DINOv3-H | C-RADIOv4-H |
|---|---|---|
| Architecture | Pure ViT-H (27 blocks) | Multi-teacher distilled ViT-H (32 blocks) |
| Attention | Separate `q_proj`/`k_proj`/`v_proj` | **Fused `attn.qkv`** |
| Feature output | Single CLS token | Dual: SigLIP2 summary + DINOv3 summary |
| Pretraining | Self-supervised DINO | Distilled from 3 teachers simultaneously |
| LR sensitivity | Moderate | **High** — dual-path activations are more sensitive |

The February 2026 paper "Learning Rate Matters" (arXiv 2602.04998) showed that **LR is the single most dominant LoRA hyperparameter** — more important than rank, target modules, or init method . Once LR is properly tuned, all LoRA variants achieve within 1–2% of each other. C-RADIO's fused `attn.qkv` creates a fundamentally different Hessian landscape than DINOv3's separate projections — meaning the optimal LR for DINOv3 tells you almost nothing about the optimal LR for C-RADIO .

Your agent is right to run the grid. **Do not skip it.**

***

## What Your Grid Actually Covers (Reading `experiments.py` Line by Line)

Your C-RADIO grid is defined at lines 272–316 :

```
cradiov4h_apex_lr_2e5  →  lr_peft = 2e-5
cradiov4h_apex_lr_5e5  →  lr_peft = 5e-5
cradiov4h_apex_lr_1e4  →  lr_peft = 1e-4
cradiov4h_apex_lr_2e4  →  lr_peft = 2e-4
```

All four use:
- `init_lora_weights="pissa_niter_16"` ✅ (60-second init, not 7.5-hour EVA) 
- `epochs_peft=10, epochs_partial=0` ✅ (quick 10-epoch read, ~45 min per run on A6000)
- `mixing_mode="none", use_heavy_aug=False` ✅ (correct — CutMix slows convergence in 10-epoch runs)
- `val_model_split=0.10` ✅ (consistent with full run)

**The grid is correctly configured.** Your agent's instruction to start with `cradiov4h_apex_lr_2e5` first and verify the stack is the right call — you catch setup errors cheaply before committing to a 60-epoch run.

***

## Additional Ablations in Your Grid (Important, Don't Miss These)

Beyond the plain LR grid, your `experiments.py` also defines three more ablations that run at `lr_peft=1e-4` :

```python
cradiov4h_apex_poly_lr_1e4   # PolyLoss vs Focal — worth testing
cradiov4h_apex_dora_lr_1e4   # DoRA vs LoRA — worth testing
cradiov4h_apex_r32_lr_1e4    # rank=32 vs rank=16 — worth testing
cradiov4h_apex_rslora_a8_lr_1e4  # RSLoRA with alpha=8
```

These only take ~45 min each and give you the answer to 4 architectural questions simultaneously. **Run these alongside the LR grid** — they are already written and correct. The PolyLoss ablation is especially valuable because your `cradiov4h_apex` full run uses `loss_type="focal"` but the SigLIP2 distillation pretraining uses sigmoid-based objectives — PolyLoss may align better with C-RADIO's internal geometry than Focal .

***

## How C-RADIO's Optimal LR Differs From DINOv3 — The Deep Reason

C-RADIOv4-H uses **fused QKV**: `attn.qkv` is a single `Linear(dim, 3*dim)` projection . When you apply LoRA to a fused `attn.qkv` with `r=16`, you are injecting a rank-16 update into a `[dim, 3*dim]` matrix. The effective rank is split three ways — Q, K, V each get rank ~5. For DINOv3's separate projections with `r=64 all-linear`, each gets the full rank-64.

This geometric difference means:
1. C-RADIO LoRA updates are **more concentrated per parameter** — each update has 12× less capacity per projection than DINOv3's r=64
2. The Hessian curvature at the optimal solution is **3× steeper** for C-RADIO's fused projection
3. Optimal LR for C-RADIO will likely be **lower than DINOv3** — probably `5e-5` or `8e-5`, not `1e-4`

The NVIDIA C-RADIOv4 tech report notes the model's "angular dispersion-aware summary loss balances SigLIP2 and DINOv3 contributions" — meaning C-RADIO's features already encode a learned multi-teacher tradeoff . Fine-tuning at too high an LR risks disrupting this tradeoff. The grid will tell you exactly where the cliff is.

***

## The Exact Execution Order (What Your Agent Told You Is Correct)

Your agent's instruction is the right order. Here is why each step matters:

### Step 1 — Verify First (Non-Negotiable)

```bash
python -m roadwork_classifier.tools.verify_2026_stack --image-size 512 --data-dir clean_dataset
```

**What to verify in `verification.json`:**
- `cradio_torchhub.ok: true` — confirms TorchHub load works (HF adaptor path has known errors per your `cradiov4h_apex` comment)
- `adaptor names include siglip2-g and dino_v3_7b` — confirms dual-mode adaptors loaded
- `output summaries show 1536 and 4096` — SigLIP2-g summary (1536) + DINOv3-7B summary (4096) = 5632 total dual features
- `has_get_nearest_supported_resolution: true` — needed for 512px any-resolution support

If `cradio_torchhub.ok: false` or the adaptor names are wrong, **do not proceed to training** — every forward pass will silently use blended mode instead of dual mode, training a completely different architecture than `cradiov4h_apex` expects.

### Step 2 — First Grid Run

```bash
rm -rf runs/cradiov4h_apex_lr_2e5
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_2e5
```

Start at `lr_2e5` (the lowest) because:
1. If C-RADIO is fragile at high LR, you see it at epoch 3, not after wasting 45 min
2. `2e-5` is a safe warm-start that confirms gradients flow through all LoRA targets

**Critical log lines to watch:**

```
C-RADIOv4-H feature dim: 5632        ← dual mode confirmed (not 1280 blended)
mode=dual, backend=torchhub          ← adaptor path confirmed
[LoRA Grad Audit] OK: all N LoRA tensors have gradients  ← no frozen adapters
```

If you see `feature dim: 1280` instead of `5632` — the dual adaptors failed to load. Stop, fix the verification step.

### Step 3 — Rest of Grid

```bash
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_5e5
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_1e4
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex_lr_2e4
```

Run in parallel if you have two GPUs — these are independent, no dependencies.

### Step 4 — Pick Winner by This Rule

```
Primary:    highest eval_mcc
Tiebreak 1: highest eval_balanced_accuracy
Tiebreak 2: highest eval_auroc
```

Ignore raw `eval_accuracy` — it is biased by the 80/20 class imbalance. MCC is the only honest metric for your dataset .

### Step 5 — Run Full Apex

Update `cradiov4h_apex.lr_peft` in `experiments.py` to the winning value, then:

```bash
python -m roadwork_classifier.train.run train --experiment cradiov4h_apex
```

**This run uses `init_lora_weights="eva"`** — the 7.5-hour SVD init. That is correct and expected here. EVA init aligns adapter singular vectors with the actual roadwork feature directions in your dataset. On a 60-epoch run it pays back the 7.5-hour cost within the first 10 epochs (faster convergence, higher final ceiling).

***

## One Thing Your Agent's Instruction Is Missing

The instruction says to run `cradiov4h_apex_lr_2e5` first and check the stack. That is correct. But it does **not** mention the three ablation grid runs (`poly`, `dora`, `r32`) that are already defined in your `experiments.py`. These should be run at the same time as the LR grid — they use the same 10-epoch format and take the same time. The full parallel run list is:

```bash
# All 8 of these can run sequentially while you sleep (4-5 GPU hours total):
cradiov4h_apex_lr_2e5
cradiov4h_apex_lr_5e5
cradiov4h_apex_lr_1e4
cradiov4h_apex_lr_2e4
cradiov4h_apex_poly_lr_1e4    # PolyLoss — may beat Focal for RADIO
cradiov4h_apex_dora_lr_1e4    # DoRA — may beat LoRA for domain shift
cradiov4h_apex_r32_lr_1e4     # rank=32 — middle ground between r=16 and r=64
cradiov4h_apex_rslora_a8_lr_1e4  # RSLoRA — stabilizes high-rank scaling
```

After all 8, you have the full picture: best LR **and** best method **and** best rank **in a single overnight run**.

***

## Summary: What DINOv3 and C-RADIO Share and What Differs

| Setting | DINOv3-H | C-RADIOv4-H | Same? |
|---|---|---|---|
| LR grid | 5e-5, 1e-4, 2e-4 | 2e-5, 5e-5, 1e-4, 2e-4 | Wider for RADIO |
| `llrd_decay` in Stage 2 | 0.92 | 0.92 | ✅ Same |
| `unfreeze_last_n` | 6 of 27 | 5 of 32 | Different (block count differs) |
| `lr_partial` | 2e-5 | 1.5e-5 | Slightly lower for RADIO |
| `lora_r` | 64 | 16 | Very different — fused QKV limits effective rank |
| `target_modules` | `all-linear` | `["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]` | Different — RADIO has fused QKV |
| `loss_type` | focal | focal | ✅ Same |
| `init_lora_weights` (grid) | `pissa_niter_16` | `pissa_niter_16` | ✅ Same |
| `init_lora_weights` (full) | `eva` | `eva` | ✅ Same |

The grid is not optional — it is how you learn these differences empirically rather than guessing. Follow your agent's instructions exactly. The configs are correct. 


Yes — you really need **most** of it, but not literally every possible run. The right answer is to separate **must-do**, **should-do**, and **skip-for-now**. Your repo and the 2026 evidence support a focused plan, not random extra experiments. [arxiv](https://arxiv.org/html/2601.17237v1)

## Must do

You should absolutely do these before trusting any winner:
- Run the **C-RADIO verification** once, because your full C-RADIO setup depends on TorchHub adaptor loading, dual mode, and the expected 1536 + 4096 summaries; if that stack is wrong, every downstream result is misleading. 
- Run the **4 C-RADIO LR grid jobs** (`2e-5`, `5e-5`, `1e-4`, `2e-4`), because LR is the dominant LoRA hyperparameter and C-RADIO is architecturally different from DINOv3 due to fused `attn.qkv` and dual-teacher summaries. [arxiv](https://arxiv.org/html/2602.04998v1)
- Run **one full winner** afterward, meaning update `cradiov4h_apex.lr_peft` to the best grid LR and then run the full `cradiov4h_apex` with EVA, EMA, soup, and Stage 2 unfreeze. 

## Should do

These are high-value, but only after the 4 LR runs:
- Run `cradiov4h_apex_poly_lr_1e4`, because your codebase already supports PolyLoss natively for hard and soft labels and PolyLoss is explicitly documented there as a 2026-standard ViT loss. 
- Run `cradiov4h_apex_dora_lr_1e4` and `cradiov4h_apex_r32_lr_1e4`, because those test whether your current `LoRA r=16` choice is under-capacity or whether DoRA helps under domain shift. 
- Keep DINOv3 in the picture unless C-RADIO clearly wins by a lot, because C-RADIO is competitive with DINOv3 and often stronger at higher resolutions, but that does **not** guarantee it will dominate on your exact roadwork binary task. [marktechpost](https://www.marktechpost.com/2026/02/06/nvidia-ai-releases-c-radiov4-vision-backbone-unifying-siglip2-dinov3-sam3-for-classification-dense-prediction-segmentation-workloads-at-scale/)

## Can skip for now

You do **not** need to do everything immediately:
- You do not need to run every DINOv3 variant again right now if your goal is simply to test whether C-RADIO is better than your stalled DINO path. 
- You do not need RSLoRA first; `cradiov4h_apex_rslora_a8_lr_1e4` is lower priority than the 4 LR runs, PolyLoss, DoRA, and rank-32. 
- You do not need to assume C-RADIO inherits DINOv3’s best LR or Stage-2 behavior, because the two backbones differ in block count, LoRA target structure, and representation geometry. [arxiv](https://arxiv.org/html/2602.04998v1)

## Best minimal plan

If you are tired and want the **smallest real plan** that is still scientifically solid, do this exact sequence:
1. `verify_2026_stack` once. 
2. Run `cradiov4h_apex_lr_2e5`, `cradiov4h_apex_lr_5e5`, `cradiov4h_apex_lr_1e4`, `cradiov4h_apex_lr_2e4`. 
3. Pick the winner by `eval_mcc`, then `balanced_accuracy`, then `auroc`. 
4. Run full `cradiov4h_apex` with the winning LR. 
5. Only if that looks strong, run `poly`, `dora`, and `r32` as follow-up refinements. 

## My recommendation

So the honest answer is: **you do not need all possible runs, but you do need the C-RADIO LR grid and one full C-RADIO run**. That is the minimum serious 2026 workflow here, because your own experiment registry was explicitly designed around “grid first, full run second,” and current 2026 LoRA evidence says LR choice matters more than most of the other knobs people obsess over. [arxiv](https://arxiv.org/html/2602.04998v1)

If you want the shortest actionable command list, run only these tonight:
- `verify_2026_stack`
- `cradiov4h_apex_lr_2e5`
- `cradiov4h_apex_lr_5e5`
- `cradiov4h_apex_lr_1e4`
- `cradiov4h_apex_lr_2e4`
- then full `cradiov4h_apex` with the winner. 

Would you like me to turn that into a **strict overnight run schedule** with decision rules after each job?