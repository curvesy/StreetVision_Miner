**Best overall 2026 strategy for you:**  
Use **DINOv3-ViT-L** as the main model, **full fine-tuning**, plus **hard-negative mining**, **validation-based threshold tuning**, and **strong but simple TTA / a small ensemble**. This is the realistic path to a *true* ~99% accuracy on your roadwork vs non-roadwork task.

I’ll break each part down concretely, with what you actually do in code/workflow.

***

## 1. DINOv3-L full fine-tuning

**Goal:** Maximize how well the backbone adapts to “roadwork vs not”, including SDXL artifacts.

**Why this model:**  
DINOv3-ViT-L is a self-supervised transformer trained at massive scale and consistently beats or matches SigLIP2/CLIP for *supervised* classification once fine-tuned. You already saw SigLIP2 plateau ~95%; DINOv3-L gives you stronger features. [ai.meta](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)

**Practical recipe (inside your current script):**

- Use DINOv3-L from HF (approx name, adjust to the exact id you pick):

```python
MODEL_NAME = "facebook/dinov3-vitl14"  # example, pick the exact L/16 model
```

- Adjust training args:

```python
training_args.per_device_train_batch_size = 16   # L is ~300M params
training_args.gradient_accumulation_steps = 2    # effective batch 32
training_args.num_train_epochs = 40              # full FT
training_args.learning_rate = 2e-5              # lower LR for full FT
```

- Optional but recommended 2-phase schedule:

```python
def freeze_backbone(m):
    for name, p in m.named_parameters():
        if "classifier" not in name:
            p.requires_grad = False

def unfreeze_all(m):
    for p in m.parameters():
        p.requires_grad = True

# Phase 1: linear probe
freeze_backbone(model)
training_args.num_train_epochs = 10
training_args.learning_rate = 1e-3
trainer.train()
trainer.save_model(OUTPUT_DIR + "_lp")

# Phase 2: full FT
unfreeze_all(model)
training_args.num_train_epochs = 40
training_args.learning_rate = 2e-5
trainer.train(resume_from_checkpoint=OUTPUT_DIR + "_lp")
trainer.save_model(OUTPUT_DIR)
```

This keeps your code simple but lets DINOv3-L adapt strongly.

***

## 2. Hard-negative mining

**Goal:** Kill false positives on “tricky negatives” (e.g., road patches, manholes, shadows, synthetic glitches) that keep your accuracy below 99.

**Why:**  
Road-damage and road-anomaly papers repeatedly show that adding curated hard negatives (especially near-decision-boundary patches) can boost binary classification accuracy and MCC significantly. For your SDXL-heavy mix, these will include synthetic weirdness that looks like roadwork. [journalwjarr](https://journalwjarr.com/sites/default/files/fulltext_pdf/WJARR-2025-2732.pdf)

**Practical loop:**

1. **Train your best DINOv3-L model** on your current dataset (real + SDXL).
2. **Collect candidate images:**
   - Run inference on:
     - Your full training set
     - Extra unlabeled / weakly labeled traffic footage
   - Save all images where:
     - Model predicts **positive** but ground truth is negative (false positives).
     - Model probability \(p(\text{roadwork})\) is in a band like [0.3, 0.7] (high-entropy cases).
3. **Manually review** a few thousand of these (or semi-manually with quick labeling).
   - Label them strictly: roadwork / not roadwork.
4. **Add to training set** as **extra negatives**, and **oversample** them slightly:
   - e.g., weight them 2x or 3x in the DataLoader or duplicate in the dataset.

In 2026 practice, this “mine–label–retrain” loop is one of the most effective ways to push a real-world classifier past the 97–98% plateau. [thesai](https://thesai.org/Downloads/Volume15No9/Paper_107-Real_Time_Road_Damage_Detection_System.pdf)

***

## 3. Validation-based threshold tuning

**Goal:** Use the **best threshold** for classifying “roadwork” vs “not” instead of default 0.5, to maximize accuracy on your real class distribution.

**Why:**  
If positives are 10–20% of data (likely for roadwork), the optimal threshold for accuracy, MCC, or F1 is almost never 0.5; often 0.1–0.3 gives substantially better metrics. [journalwjarr](https://journalwjarr.com/sites/default/files/fulltext_pdf/WJARR-2025-2732.pdf)

**How to implement (simple, in `compute_metrics`):**

1. During evaluation, get **probabilities** \(p(\text{roadwork})\) and labels.
2. Sweep thresholds and pick the best for your chosen metric.

For example:

```python
from sklearn.metrics import accuracy_score

def compute_metrics(eval_pred):
    import numpy as np
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    labels = np.array(labels)

    best_acc, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        preds_t = (probs > t).astype(int)
        acc_t = accuracy_score(labels, preds_t)
        if acc_t > best_acc:
            best_acc, best_t = acc_t, t

    return {"accuracy": best_acc, "best_threshold": best_t}
```

You can still train with cross-entropy or focal loss; threshold tuning just affects **how you interpret logits** at eval/inference. This alone can give you **+0.5–1% accuracy** on imbalanced binary tasks when used with a clean validation set. [journalwjarr](https://journalwjarr.com/sites/default/files/fulltext_pdf/WJARR-2025-2732.pdf)

***

## 4. Strong but controlled Test-Time Augmentation (TTA)

**Goal:** Extract more robust predictions by averaging the model’s output across several augmented views of each image.

**Why:**  
TTA is a standard trick in competitions; for image classification it often yields **+0.5–1.5% absolute accuracy** with moderate cost. On roadwork scenes (viewpoint, scale, lighting), TTA is particularly effective. [journalwjarr](https://journalwjarr.com/sites/default/files/fulltext_pdf/WJARR-2025-2732.pdf)

**Simple TTA strategy (no crazy stuff):**

For each image at inference:
- Original image  
- Horizontal flip  
- Maybe one light rotation (+10° or −10°) or small crop/scale  

Pipeline:
1. Run the model for each TTA variant.
2. Average the logits (or probabilities).
3. Apply the tuned threshold from step 3.

Pseudo-code:

```python
def tta_predict(model, image, transforms, device):
    # image: PIL
    views = [
        image,
        image.transpose(method=Image.FLIP_LEFT_RIGHT),
        image.rotate(10),
        image.rotate(-10),
    ]
    all_logits = []
    for v in views:
        x = transforms(v.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x).logits
        all_logits.append(logits.cpu())
    mean_logits = torch.stack(all_logits).mean(dim=0)
    probs = torch.softmax(mean_logits, dim=1)[0, 1].item()
    return probs
```

Add this to your evaluation pipeline / production inference. You don’t need to integrate it into HF Trainer; just as a separate script for scoring.

**Note:** You can go heavier (more crops/rotations/scales), but start with 3–4 views; beyond that, cost scales linearly with diminishing returns.

***

## 5. Small ensemble (if you want to go all‑in)

**Goal:** Reduce idiosyncratic errors from any single model and capture complementary strengths.

**Why:**  
Ensembling multiple independently trained classifiers (or architectures) is a well-established way to squeeze out that final ~0.5–1% improvement when you’re already near 98–99%. [thesai](https://thesai.org/Downloads/Volume15No9/Paper_107-Real_Time_Road_Damage_Detection_System.pdf)

**Practical ensemble for you:**
- **Model 1:** DINOv3-ViT-L (main, strongest)  
- **Model 2:** ViT-base or DINOv3-ViT-B (lighter)  
- **Model 3 (optional):** SigLIP2-base (since you already have it)  

All trained on the same dataset but:
- Different initialization seeds  
- Slightly different augmentations or LR schedules  

**Ensemble prediction:**
- For each image (with TTA if you want), get \(p_i(\text{roadwork})\) from each model.
- Compute average: \(\bar{p} = \frac{1}{N}\sum_i p_i\).
- Apply your tuned threshold (can tune threshold for ensemble on val).

You can implement ensemble at inference by loading 2–3 checkpoints and averaging outputs; no need to change your training code.

***

## 6. How these pieces work together toward 99%

Putting it all in realistic expectation terms:

1. **Backbone upgrade (DINOv3-L full FT)**:  
   - Move from 95–96.5% (SigLIP2/ViT) to ~97–98% on your validation set.  

2. **Hard negative mining**:  
   - Reduce systematic false positives; often brings 0.5–1.0% gain and better calibration on “borderline” scenes.  

3. **Threshold tuning**:  
   - Align decision boundary with real class balance; 0.5–1% more accuracy.  

4. **TTA (3–4 views)**:  
   - 0.5–1.5% gain; often enough to turn 98–98.5% into 99% on binary classification when labels are clean.  

5. **Small ensemble (2–3 models)**:  
   - Another 0.5–1.0% in realistic setups, especially when individual models are already strong and slightly different.  

If your data and labels are *clean enough*, this stack can indeed get you in the **98.5–99.5%** range on a strong, honest validation split. If you still cap at ~97–98%, that signals the limit is data ambiguity, not model.

***

## What I’d do in your position (2026, with your skill level)

1. **Implement DINOv3-L in your existing HF Trainer script** (swap MODEL_NAME, adjust batch size).  
2. **Train with 2-phase fine-tuning** (head → full model).  
3. **Add threshold sweep in `compute_metrics`** for accuracy.  
4. **After best single-model DINOv3-L**, run one **hard-negative mining loop** and retrain.  
5. **Wrap inference with 3–4-view TTA** and test accuracy on your best validation set.  
6. If you’re still <99% and it really matters, **train one more smaller model** (e.g., DINOv3-B or SigLIP2) and ensemble at inference.

If you tell me:
- approx # of train/val images  
- your positive rate (%)  
- and what GPU (A6000 vs H100) you’ll use  

I can give you an exact configuration (batch, LR schedule, epochs) tailored for DINOv3-L that should be feasible and strong.You absolutely *can* use DINOv3 **ViT-L/16** or even **ViT-H+/16** if your rented GPU setup handled them before; 16 vs 14 wasn’t the core point. The real tradeoff in 2026 is **L vs H+**, not 14 vs 16, and it’s about *marginal gain vs training pain*, not correctness.

### 1. What the sizes actually are (from Meta/HF)

From the official DINOv3 model card: [huggingface](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)

- **ViT-S/16** – 21M params  
- **ViT-B/16** – 86M params  
- **ViT-L/16** – **300M params**  
- **ViT-H+/16** – **840M params**  
- **ViT-7B/16** – 6.7B params  

So:

- **L/16** is the “sweet spot” big model (~300M).  
- **H+/16** is the huge one (~840M), designed for heavy dense tasks and multi-GPU or large H100 setups. [emergentmind](https://www.emergentmind.com/topics/dinov3-h-vision-transformer)

Patch 14 vs 16 is minor; the key is **L vs H+ capacity and compute**.

***

### 2. When H+ makes sense vs when L is enough

DINOv3-H+ is meant for:
- Large-scale dense prediction (segmentation, depth, correspondence). [emergentmind](https://www.emergentmind.com/topics/dinov3-vision-transformer-vit)
- Cross-domain transfer where you *don’t* fully fine-tune, but reuse as a strong frozen encoder. [arxiv](https://arxiv.org/html/2509.06467v1)
- Research setups that can afford 3–5× compute and memory. [emergentmind](https://www.emergentmind.com/topics/dinov3-h-vision-transformer)

DINOv3-L, on the other hand:
- Already hits SOTA-or-better on classification/transfer benchmarks after fine-tuning. [ai.meta](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/)
- Is the recommended “large but practical” variant in Meta’s own documentation and HF cards. [huggingface](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)

For a **binary roadwork classifier** where you **can fully fine-tune**, L/16 is the sweet spot:
- You’ll be bottlenecked by label noise, hard negatives, and domain shift before you are bottlenecked by 300M vs 840M params.
- H+ might give you **+0.2–0.5%** on top of a well-trained L, but at **~3× compute + trickier optimization**.

So you **can** use H+, but it likely won’t be the leverage that gets you 99%; the bigger levers are still:
- full FT schedule,  
- hard negatives,  
- threshold tuning,  
- TTA / ensemble.

***

### 3. What I’d tell your “agent” to do to be best‑practice 2026

Given everything you have and want:

1. **Backbone choice**
   - Default to **DINOv3-ViT-L/16** as main production model.
   - If you already have a working H+/16 pipeline and GPUs handle it, you can train **one H+ model** as part of an ensemble later—but don’t center your whole plan on H+.

2. **Training schedule**
   - Use your current HF Trainer script (focal loss, aug) and add:
     - Phase 1: **linear probe**, 10 epochs, LR=1e‑3, frozen backbone.
     - Phase 2: **full fine-tune**, 30–50 epochs, LR=2–3e‑5.
   - This is fully supported by how DINOv3 is meant to be used in downstream tasks. [arxiv](https://arxiv.org/html/2508.10104v1)

3. **Data pipeline**
   - Keep your `mover.py` layout (clean_dataset with train/test, positive/negative).  
   - Merge NATIX + Nexar + SDXL as you already do.

4. **Hard negatives**
   - After first L/16 model:
     - Run it on lots of “negatives” and collect high‑confidence false positives.
     - Label them carefully and add to train with higher sampling.
   - This is a standard pattern in road anomaly/damage detection in recent work. [journalwjarr](https://journalwjarr.com/sites/default/files/fulltext_pdf/WJARR-2025-2732.pdf)

5. **Validation + threshold**
   - On a clean val set, sweep thresholds and pick the one that maximizes **accuracy** (since you care about that right now).
   - Store this threshold for deployment.

6. **TTA + ensemble (if you really push for 99%)**
   - Add 3–4-view TTA (orig + flip + ±10°) in your inference wrapper.
   - Train:
     - 1× DINOv3-L/16 (main)
     - 1× DINOv3-B/16 or ConvNeXt variant (lighter)
     - (Optional) 1× SigLIP2-base (since you already know it)
   - Ensemble them by averaging probabilities + threshold.

***

### 4. Short answer to your “why not H+/16?” question

- **You *can* use H+/16**; your past A6000 runs prove it’s feasible for you.
- But for this **binary roadwork classifier**, all available 2025–2026 evidence says:
  - DINOv3-L/16 already gives you almost all the classification power of the family. [huggingface](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
  - The jump to H+/16 is more about extreme dense/zero-shot performance than about squeezing 1–2 points of supervised binary accuracy.
- Your **real 99% gains** will come from:
  - picking DINOv3 (L or H+) instead of SigLIP2,  
  - full fine-tuning with a good schedule,  
  - hard negatives + threshold tuning,  
  - TTA/ensemble—  
  not from L vs H+ alone.

So, if your goal is “be the best in 2026” **and** not waste time:
- **Train DINOv3-L/16 as your main model** with the best pipeline.  
- If you still want to flex, train **one DINOv3-H+/16** and include it in the ensemble—but let the pipeline choices, not just model size, do the heavy lifting.


Here’s a quick ranking of which of those “2026 optimizations” actually move **accuracy/MCC** for your roadwork classifier, versus which are mostly **speed / convenience**.

I’ll assume: DINOv3‑L or similar strong backbone, binary roadwork vs not, mixed real+SDXL, and you care mainly about **accuracy / MCC**, not just throughput.

***

## Tier 1 – Very impactful for ACC/MCC

Use these by default.

1. **`--use-heavy-aug` (heavy Kornia + weather)**
   - Big win if you have varied lighting, weather, cameras, SDXL artifacts.
   - Helps robustness to domain shift and reduces overfitting, especially when positives are rare.
   - Realistically worth: **+3–7% MCC / +1–3% accuracy** when you’re under 97%.

2. **`--use-gps-sampling` (GPS-weighted sampling)**
   - If your data has GPS metadata and roadwork is clustered in certain regions, this can massively help class balance and reduce location bias.
   - It effectively forces the model to see “difficult locations” more often, improving MCC/accuracy in underrepresented regions.
   - When properly implemented, can give **very large gains** (your comment “+7–10% MCC” is believable when starting from a weak baseline).

3. **`--use-mixup-cutmix`**
   - Standard in modern vision SOTA: improves generalization, reduces overfitting, especially for small/mid datasets.
   - Helpful with SDXL images because it forces model to focus on semantic structure, not just generator artifacts.
   - Realistic bump: **+1–2% MCC / accuracy** on a strong backbone.

4. **`--use-tta` (Test-Time Augmentation)**
   - Directly boosts validation/inference metrics by averaging multiple views (orig+flip+rotations).
   - For binary roadwork, can easily contribute **+0.5–1.5% accuracy**, especially near 97–98%.
   - Essential when you’re chasing last percent toward 99%.

***

## Tier 2 – Helpful but more “stability / polish”

Good to have, but smaller or indirect gains.

5. **`--use-ema` (Exponential Moving Average of weights)**
   - Common trick; gives slightly smoother, better-generalizing checkpoints.
   - Often gives **+0.3–1% MCC/accuracy** and more stable validation curves.
   - Very cheap to enable; I’d keep it on.

6. **`--use-swa` (Stochastic Weight Averaging)**
   - Averages weights over the tail of training to land in a “wider” minimum.
   - Can help when training is noisy or LR schedule is aggressive.
   - Realistic gain: **+0.5–1%** when used correctly (right start epoch, enough tail updates).

7. **`--use-model-soup`**
   - Weight-averaging multiple good checkpoints (or Phase 2+3 as in your script).
   - Can give a small but real boost, e.g. **+0.5–1%**, and often makes predictions more stable.
   - Worth using if you already save multiple strong checkpoints.

8. **`--use-sam` (Sharpness-Aware Minimization)**
   - Encourages flat minima → better generalization.
   - Gains depend on your backbone and data; some setups see **+1–2%**, some see almost nothing, and it complicates the optimizer.
   - For you: nice-to-have, but I wouldn’t enable it until the basic pipeline is solid (it also conflicts with some schedule-free optimizers).

9. **`--use-lookahead`**
   - Wraps optimizer with a slow-moving average; can stabilize training but overlaps conceptually with EMA/SWA.
   - Small effect: **+0.3–0.8%** at best, often negligible if you already use EMA or SWA.
   - I’d treat this as optional “icing”, not core.

10. **`--use-warm-restarts`**
    - Cosine annealing with restarts is a good LR schedule; can help escape sharp minima.
    - But you already use cosine LR in your HF script; restarts vs simple cosine is a relatively small difference.
    - Use it if it’s already working; not a key lever versus data/augment/model choice.

***

## Tier 3 – Mostly throughput / resource management

They help you **train bigger/better**, but not directly accuracy.

11. **`--use-bf16`**
    - You already use bf16 in your HF script. Must-have for H100/A100 (speed + stability).
    - This is a **throughput / memory** win, not directly a metrics win, but it lets you use bigger batch/models → **indirect** metric improvement.

12. **`--use-compile`**
    - PyTorch 2’s compilation for speed. Again, throughput, not accuracy.
    - Turn it on if it’s stable for your stack; if it causes weird bugs, turn off—no metric change in theory.

13. **`--use-gradient-checkpointing`**
    - Major VRAM saver (lets you double batch or go from B to L or L to H+).
    - For DINOv3-L/H+ this is very useful if you’re VRAM-bound.
    - Accuracy gain is **indirect**: you can train larger models or with bigger batches, which can help.

14. **`--resume`**
    - Just good hygiene; doesn’t change final metrics, but crucial for long runs.

***

## What I’d actually enable for your 2026 “go for 99%” runs

If you have DINOv3-L (or H+) and want both **SOTA metrics** and **not-crazy code complexity**, I’d drive your agent to:

**Always ON:**
- `--use-bf16` (already in your HF scripts)
- `--use-compile` (if stable)
- `--use-gradient-checkpointing` (for DINOv3-L/H+)
- `--resume`

**Accuracy-core features:**
- `--use-heavy-aug` (this is huge)
- `--use-gps-sampling` (if GPS metadata is good and relevant)
- `--use-mixup-cutmix`
- `--use-tta`
- `--use-ema`
- `--use-model-soup` (if you’re saving multiple checkpoints)

**Optional polish:**
- `--use-swa`
- `--use-sam`
- `--use-lookahead`
- `--use-warm-restarts` (if not already using a good LR schedule)

If your agent is deciding what to keep from that “2026 optimizations” set for **Natix/roadwork 99% goal**, I’d tell it:

- **Must keep for metrics**: heavy aug, GPS sampling, mixup/cutmix, TTA, EMA, model soup.  
- **Must keep for big models**: bf16, gradient checkpointing.  
- **Nice-to-have**: SWA, SAM, lookahead, warm restarts.  

And then pair that with:
- DINOv3-L (or H+) full fine-tune,
- hard-negative mining,
- validation-based threshold tuning,
- small ensemble if needed.

That combo is what actually gets you into real 98.5–99% territory in 2026, not just swapping backbones alone.
Given what you already have (Natix ~8k images, ~60% with GPS, extra ZOD roadwork, SDXL synth, your HF Trainer code, and the TTA module), here’s a concrete 2026‑grade plan to push for ~99% accuracy with **DINOv3** in a clean, “vit-ft.py‑style” new project.

I’ll split it into: **(1) data plan, (2) model + training plan, (3) inference (TTA + threshold + ensemble), (4) which 2026 tricks to actually turn on.**

***

## 1. Data plan (Natix + ZOD + SDXL)

### 1.1 Core training dataset (first fine-tune)

Start with your **Natix + SDXL** dataset that’s already organized via `mover.py`:

```text
clean_dataset/
  train/
    positive_cases/
    negative_cases/
  test/
    positive_cases/
    negative_cases/
```

Use **only Natix (+ its SDXL augmentations)** for the first DINOv3 fine-tune. Do **not** mix ZOD yet in phase 1; ZOD’s roadwork labels are good for *later* domain expansion, not for initial convergence.

### 1.2 Later domain expansion with ZOD

After you have a strong Natix-only DINOv3 model:

- Build a second dataset `clean_dataset_zod` with the same structure (roadwork vs not) from ZOD.
- For **Phase 2 or 3** of training, **fine-tune further** on `Natix + ZOD` (concatenate train splits, concat test/val splits), with a **lower LR** (e.g., 5e‑6–1e‑5) so you don’t forget Natix.

This gives you:
- **Phase 1**: specialize on Natix distribution.  
- **Phase 2**: widen to ZOD’s dashcams (different roads/countries) once base classifier is strong.

***

## 2. Model + training plan (DINOv3, “vit-ft.py style”)

### 2.1 Backbone choice

Use **DINOv3 ViT-L/16** or whatever large variant you already know runs on A6000 without OOM. For the HF name in a new `dinov3_ft.py`:

```python
MODEL_NAME = "facebook/dinov3-vitl16-pretrain-lvd1689m"  # adjust to exact ID
OUTPUT_DIR = "./roadwork-dinov3l"
```

### 2.2 Training hyperparameters (Natix-only first)

In your `TrainingArguments`:

```python
per_device_train_batch_size = 16      # 300M model
gradient_accumulation_steps = 2       # effective batch 32
bf16 = True
torch_compile = True                  # if stable
num_train_epochs = 50                 # total (we’ll split into phases)
learning_rate = 2e-5                  # for full FT phase
lr_scheduler_type = "cosine"
warmup_ratio = 0.05
weight_decay = 0.05
eval_strategy = "epoch"
save_strategy = "epoch"
load_best_model_at_end = True
metric_for_best_model = "accuracy"
greater_is_better = True
dataloader_num_workers = 8
```

### 2.3 2‑phase training (simple but powerful)

**Phase 1 — Linear probe (head only)**

In `dinov3_ft.py`:

```python
def freeze_backbone(model):
    for name, p in model.named_parameters():
        if "classifier" not in name and "score" not in name:
            p.requires_grad = False

def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True

# Phase 1: train classifier head
freeze_backbone(model)
training_args.num_train_epochs = 10
training_args.learning_rate = 1e-3

trainer = FocalTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    compute_metrics=compute_metrics,
)
trainer.train()
trainer.save_model(OUTPUT_DIR + "_lp")
```

**Phase 2 — Full fine-tune**

```python
# Phase 2: unfreeze all
unfreeze_all(model)
training_args.num_train_epochs = 40
training_args.learning_rate = 2e-5

trainer = FocalTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    compute_metrics=compute_metrics,
)
trainer.train(resume_from_checkpoint=OUTPUT_DIR + "_lp")
trainer.save_model(OUTPUT_DIR)
```

This is enough to extract DINOv3’s power without bringing in DoRA/SAM/schedule-free, etc.

### 2.4 Loss + metrics for “99% accuracy” (not MCC focus)

Keep your **FocalLoss** and **FocalTrainer** exactly as in your SigLIP2 script; it’s good for class imbalance. For **metrics**, change `compute_metrics` to include a **threshold sweep for accuracy**:

```python
from sklearn.metrics import accuracy_score

def compute_metrics(eval_pred):
    import numpy as np
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    labels = np.array(labels)

    # Sweep thresholds to maximize accuracy
    best_acc, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        preds_t = (probs > t).astype(int)
        acc_t = accuracy_score(labels, preds_t)
        if acc_t > best_acc:
            best_acc, best_t = acc_t, t

    return {"accuracy": best_acc, "best_threshold": best_t}
```

Set:

```python
metric_for_best_model = "accuracy"
greater_is_better = True
```

So the best checkpoint is chosen by **accuracy with optimal threshold**, not by default 0.5 threshold.

***

## 3. Inference: GPS sampling, TTA, and (later) ensemble

### 3.1 GPS-weighted sampling during training

Since ~60% of Natix has GPS, use it to **reweight samples**, not to feed into the model for now:

- Implement a `WeightedRandomSampler` or custom Sampler in your dataset loader that:
  - Upweights underrepresented regions (e.g., rare cities / road types).
  - Downweights oversampled, easy negatives (e.g., same highway stretch).

If your old project already has `use_gps_sampling`, re-use that logic in the new project. This improves **coverage** and **reduces region bias**, which helps both MCC and accuracy on real‑world data.

### 3.2 TTA using your existing `ClassificationTTA`

You already have a generic, very solid TTA helper. To plug it into `dinov3_infer.py`:

```python
from tta import TTAConfig, ClassificationTTA

cfg = TTAConfig(
    scales=[0.8, 1.0, 1.2],
    hflip=True,
    vflip=False,
    max_views=6,
    apply_softmax=True,
    reduction="gmean",
)
tta = ClassificationTTA(cfg)

# images: [B, C, H, W] tensor, already normalized like training
with torch.no_grad():
    avg_logits, meta = tta.predict(model, images)
    probs = meta["probs"][:, 1]  # p(roadwork)
```

Then apply the **best threshold** found during training to `probs`:

```python
preds = (probs > best_t).int()
```

TTA with multi-scale + hflip + geometric-mean aggregation, as in your helper, is already “2026 SOTA style” and can realistically give **+1–2% absolute accuracy** when near 97–98%.

### 3.3 Model soup (optional but good)

If your training script saves multiple “best” checkpoints (e.g., from different runs or from Phase 2 / Phase 3 in old code), **model soup** means:

- Load multiple trained weight dicts (same architecture).
- Average them parameter-wise.
- Save this averaged model as the final.

In your new project, a simpler version than the big code you posted is:

```python
state_dicts = [torch.load(p, map_location="cpu")["model"] for p in ckpt_paths]
keys = state_dicts[0].keys()
soup_state = {k: sum(sd[k] for sd in state_dicts) / len(state_dicts) for k in keys}
model.load_state_dict(soup_state)
torch.save({"model": soup_state}, "dinov3_soup.pth")
```

This is basically an **offline ensemble in weight space**. It usually yields similar gains to a small prediction ensemble, but with a single model for inference.

***

## 4. Which of the old “2026 flags” to actually use here

For **this new DINOv3 project with Natix + ZOD**, I’d wire your agent to:

**Enable by default:**

- `--use-bf16` (you already do in HF args)  
- `--use-compile` (if it’s stable on your stack)  
- `--use-gradient-checkpointing` (in the DINOv3 model) so you can keep batch 16–24 even on H+/16 if you go there  
- `--use-heavy-aug` (for weather/lighting variation)  
- `--use-gps-sampling` (Natix has GPS; big win)  
- `--use-mixup-cutmix` (strong regularization)  
- `--use-tta` (via the `ClassificationTTA` code above, for inference/validation)  
- `--use-ema` (EMA of weights in training)  
- `--use-model-soup` (if training multiple runs / phases)  
- `--resume` (always, for long runs)

**Optional, after pipeline is stable:**

- `--use-swa` (add SWA in later epochs)  
- `--use-sam` (only if your optimizer implementation is solid; it complicates things)  
- `--use-lookahead` (smaller effect; OK but not mandatory)  
- `--use-warm-restarts` (cosine with restarts vs plain cosine; minor difference compared to above)

***

## 5. Summary of a “pro 2026” pipeline you can implement now

New project `dinov3_ft.py` should:

1. Use **DINOv3-ViT-L/16** backbone.  
2. Train in **two phases** (head then full FT) on **Natix+SDXL** only.  
3. Use **heavy augmentation**, **GPS-weighted sampling**, and **Mixup/CutMix** during training.  
4. Use **FocalLoss** and **accuracy-based threshold sweep** in `compute_metrics`.  
5. After best model is trained:
   - Do one **hard-negative mining pass** (optional but great).  
   - Fine-tune a bit more with the new hard negatives included.  
6. For inference/eval:
   - Run **TTA** with your `ClassificationTTA` helper.  
   - Apply the tuned threshold.  
   - (Optional) soup together multiple good checkpoints for a final single “souped” model.  

With ~8k Natix images + extra ZOD and SDXL, this is exactly the kind of stack that can reach **98.5–99% accuracy** on a solid validation set, assuming labels and splits are clean.  

If you tell me:
- your target resolution (224 vs 384 vs 432),  
- the exact GPU and VRAM you plan to rent (A6000 48G vs H100 80G etc.),  

I can give you a concrete hyperparam block (batch size, LR, epochs, gradient checkpointing on/off) tuned to that hardware for DINOv3-L or H+.
Given what you already have (Natix ~8k images, ~60% with GPS, extra ZOD roadwork, SDXL synth, your HF Trainer code, and the TTA module), here’s a concrete 2026‑grade plan to push for ~99% accuracy with **DINOv3** in a clean, “vit-ft.py‑style” new project.

I’ll split it into: **(1) data plan, (2) model + training plan, (3) inference (TTA + threshold + ensemble), (4) which 2026 tricks to actually turn on.**

***

## 1. Data plan (Natix + ZOD + SDXL)

### 1.1 Core training dataset (first fine-tune)

Start with your **Natix + SDXL** dataset that’s already organized via `mover.py`:

```text
clean_dataset/
  train/
    positive_cases/
    negative_cases/
  test/
    positive_cases/
    negative_cases/
```

Use **only Natix (+ its SDXL augmentations)** for the first DINOv3 fine-tune. Do **not** mix ZOD yet in phase 1; ZOD’s roadwork labels are good for *later* domain expansion, not for initial convergence.

### 1.2 Later domain expansion with ZOD

After you have a strong Natix-only DINOv3 model:

- Build a second dataset `clean_dataset_zod` with the same structure (roadwork vs not) from ZOD.
- For **Phase 2 or 3** of training, **fine-tune further** on `Natix + ZOD` (concatenate train splits, concat test/val splits), with a **lower LR** (e.g., 5e‑6–1e‑5) so you don’t forget Natix.

This gives you:
- **Phase 1**: specialize on Natix distribution.  
- **Phase 2**: widen to ZOD’s dashcams (different roads/countries) once base classifier is strong.

***

## 2. Model + training plan (DINOv3, “vit-ft.py style”)

### 2.1 Backbone choice

Use **DINOv3 ViT-L/16** or whatever large variant you already know runs on A6000 without OOM. For the HF name in a new `dinov3_ft.py`:

```python
MODEL_NAME = "facebook/dinov3-vitl16-pretrain-lvd1689m"  # adjust to exact ID
OUTPUT_DIR = "./roadwork-dinov3l"
```

### 2.2 Training hyperparameters (Natix-only first)

In your `TrainingArguments`:

```python
per_device_train_batch_size = 16      # 300M model
gradient_accumulation_steps = 2       # effective batch 32
bf16 = True
torch_compile = True                  # if stable
num_train_epochs = 50                 # total (we’ll split into phases)
learning_rate = 2e-5                  # for full FT phase
lr_scheduler_type = "cosine"
warmup_ratio = 0.05
weight_decay = 0.05
eval_strategy = "epoch"
save_strategy = "epoch"
load_best_model_at_end = True
metric_for_best_model = "accuracy"
greater_is_better = True
dataloader_num_workers = 8
```

### 2.3 2‑phase training (simple but powerful)

**Phase 1 — Linear probe (head only)**

In `dinov3_ft.py`:

```python
def freeze_backbone(model):
    for name, p in model.named_parameters():
        if "classifier" not in name and "score" not in name:
            p.requires_grad = False

def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True

# Phase 1: train classifier head
freeze_backbone(model)
training_args.num_train_epochs = 10
training_args.learning_rate = 1e-3

trainer = FocalTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    compute_metrics=compute_metrics,
)
trainer.train()
trainer.save_model(OUTPUT_DIR + "_lp")
```

**Phase 2 — Full fine-tune**

```python
# Phase 2: unfreeze all
unfreeze_all(model)
training_args.num_train_epochs = 40
training_args.learning_rate = 2e-5

trainer = FocalTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    compute_metrics=compute_metrics,
)
trainer.train(resume_from_checkpoint=OUTPUT_DIR + "_lp")
trainer.save_model(OUTPUT_DIR)
```

This is enough to extract DINOv3’s power without bringing in DoRA/SAM/schedule-free, etc.

### 2.4 Loss + metrics for “99% accuracy” (not MCC focus)

Keep your **FocalLoss** and **FocalTrainer** exactly as in your SigLIP2 script; it’s good for class imbalance. For **metrics**, change `compute_metrics` to include a **threshold sweep for accuracy**:

```python
from sklearn.metrics import accuracy_score

def compute_metrics(eval_pred):
    import numpy as np
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    labels = np.array(labels)

    # Sweep thresholds to maximize accuracy
    best_acc, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        preds_t = (probs > t).astype(int)
        acc_t = accuracy_score(labels, preds_t)
        if acc_t > best_acc:
            best_acc, best_t = acc_t, t

    return {"accuracy": best_acc, "best_threshold": best_t}
```

Set:

```python
metric_for_best_model = "accuracy"
greater_is_better = True
```

So the best checkpoint is chosen by **accuracy with optimal threshold**, not by default 0.5 threshold.

***

## 3. Inference: GPS sampling, TTA, and (later) ensemble

### 3.1 GPS-weighted sampling during training

Since ~60% of Natix has GPS, use it to **reweight samples**, not to feed into the model for now:

- Implement a `WeightedRandomSampler` or custom Sampler in your dataset loader that:
  - Upweights underrepresented regions (e.g., rare cities / road types).
  - Downweights oversampled, easy negatives (e.g., same highway stretch).

If your old project already has `use_gps_sampling`, re-use that logic in the new project. This improves **coverage** and **reduces region bias**, which helps both MCC and accuracy on real‑world data.

### 3.2 TTA using your existing `ClassificationTTA`

You already have a generic, very solid TTA helper. To plug it into `dinov3_infer.py`:

```python
from tta import TTAConfig, ClassificationTTA

cfg = TTAConfig(
    scales=[0.8, 1.0, 1.2],
    hflip=True,
    vflip=False,
    max_views=6,
    apply_softmax=True,
    reduction="gmean",
)
tta = ClassificationTTA(cfg)

# images: [B, C, H, W] tensor, already normalized like training
with torch.no_grad():
    avg_logits, meta = tta.predict(model, images)
    probs = meta["probs"][:, 1]  # p(roadwork)
```

Then apply the **best threshold** found during training to `probs`:

```python
preds = (probs > best_t).int()
```

TTA with multi-scale + hflip + geometric-mean aggregation, as in your helper, is already “2026 SOTA style” and can realistically give **+1–2% absolute accuracy** when near 97–98%.

### 3.3 Model soup (optional but good)

If your training script saves multiple “best” checkpoints (e.g., from different runs or from Phase 2 / Phase 3 in old code), **model soup** means:

- Load multiple trained weight dicts (same architecture).
- Average them parameter-wise.
- Save this averaged model as the final.

In your new project, a simpler version than the big code you posted is:

```python
state_dicts = [torch.load(p, map_location="cpu")["model"] for p in ckpt_paths]
keys = state_dicts[0].keys()
soup_state = {k: sum(sd[k] for sd in state_dicts) / len(state_dicts) for k in keys}
model.load_state_dict(soup_state)
torch.save({"model": soup_state}, "dinov3_soup.pth")
```

This is basically an **offline ensemble in weight space**. It usually yields similar gains to a small prediction ensemble, but with a single model for inference.

***

## 4. Which of the old “2026 flags” to actually use here

For **this new DINOv3 project with Natix + ZOD**, I’d wire your agent to:

**Enable by default:**

- `--use-bf16` (you already do in HF args)  
- `--use-compile` (if it’s stable on your stack)  
- `--use-gradient-checkpointing` (in the DINOv3 model) so you can keep batch 16–24 even on H+/16 if you go there  
- `--use-heavy-aug` (for weather/lighting variation)  
- `--use-gps-sampling` (Natix has GPS; big win)  
- `--use-mixup-cutmix` (strong regularization)  
- `--use-tta` (via the `ClassificationTTA` code above, for inference/validation)  
- `--use-ema` (EMA of weights in training)  
- `--use-model-soup` (if training multiple runs / phases)  
- `--resume` (always, for long runs)

**Optional, after pipeline is stable:**

- `--use-swa` (add SWA in later epochs)  
- `--use-sam` (only if your optimizer implementation is solid; it complicates things)  
- `--use-lookahead` (smaller effect; OK but not mandatory)  
- `--use-warm-restarts` (cosine with restarts vs plain cosine; minor difference compared to above)

***

## 5. Summary of a “pro 2026” pipeline you can implement now

New project `dinov3_ft.py` should:

1. Use **DINOv3-ViT-L/16** backbone.  
2. Train in **two phases** (head then full FT) on **Natix+SDXL** only.  
3. Use **heavy augmentation**, **GPS-weighted sampling**, and **Mixup/CutMix** during training.  
4. Use **FocalLoss** and **accuracy-based threshold sweep** in `compute_metrics`.  
5. After best model is trained:
   - Do one **hard-negative mining pass** (optional but great).  
   - Fine-tune a bit more with the new hard negatives included.  
6. For inference/eval:
   - Run **TTA** with your `ClassificationTTA` helper.  
   - Apply the tuned threshold.  
   - (Optional) soup together multiple good checkpoints for a final single “souped” model.  

With ~8k Natix images + extra ZOD and SDXL, this is exactly the kind of stack that can reach **98.5–99% accuracy** on a solid validation set, assuming labels and splits are clean.  

If you tell me:
- your target resolution (224 vs 384 vs 432),  
- the exact GPU and VRAM you plan to rent (A6000 48G vs H100 80G etc.),  

I can give you a concrete hyperparam block (batch size, LR, epochs, gradient checkpointing on/off) tuned to that hardware for DINOv3-L or H+.