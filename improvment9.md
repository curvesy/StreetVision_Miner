OK. You asked me to be straight, so here it is — fully honest, no fluff, verified against the actual repo commit history.

***

## Straight Truth on Every Option

### FVAE-LoRA — **DO NOT USE**

You were right to question it. The GitHub repo [idiap/FVAE-LoRA](https://github.com/idiap/FVAE-LoRA) has **exactly 2 commits total**: a README added October 2025, and one "Initial commit" on **February 10, 2026** that dumped everything at once with no CI, no releases, no issues, no community. It is a paper dump. It has its own hardcoded `peft/` folder, its own Lightning-based `image_main.py`, its own `path_constants.py` — meaning integrating it into your existing PEFT-based training pipeline would require rewriting your entire training loop around their codebase. That is not "one flag change." That is months of engineering risk for an unproven codebase. **Skip it.**

***

### What Is Actually Reliable in 2026

Here is every method ranked by: (1) does it work in production, (2) is it in stable HuggingFace PEFT, (3) does it have real ViT classification numbers.

***

## The 4 Things You Should Actually Do

### 1. **AuroRA** — NeurIPS 2025, Strongest Proven PEFT Upgrade

This is the real best option. AuroRA (NeurIPS 2025) adds a **single nonlinear activation** between LoRA's A and B matrices, breaking the low-rank bottleneck at near-zero parameter cost. Results across **22 datasets and 6 pretrained models**: [neurips](https://neurips.cc/virtual/2025/poster/120116)

- Matches or surpasses full fine-tuning with only **6.18–25% of LoRA's parameters**
- Outperforms state-of-the-art PEFT methods by **up to +10.88%** on CV tasks
- Robust across all rank configs — works at your r=64 [neurips](https://neurips.cc/virtual/2025/poster/120116)

The implementation is a **3-line change**: insert a GELU between A and B output. No new repo, no dependency, no rewrite. You implement it directly in your `adapters.py`:

```python
# Standard LoRA: output = x + (lora_B @ lora_A)(x) * scale
# AuroRA: output = x + lora_B(gelu(lora_A(x))) * scale
```

That is literally it. No new library. No risk.

***

### 2. **DoRA** — Stable in HuggingFace PEFT, Proven ViT Gains

DoRA is natively supported in HuggingFace PEFT via `use_dora=True`. It decomposes pretrained weights into magnitude + direction and trains them separately, matching full fine-tuning learning dynamics more closely. It consistently outperforms standard LoRA on ViT-based vision tasks. One flag: [proceedings.mlr](https://proceedings.mlr.press/v235/liu24bn.html)

```python
LoraConfig(..., use_dora=True)
```

**Why it's better than alternatives:** ARD-LoRA's gains are measured on vision-language tasks, not pure vision classification. DoRA's gains are measured on the exact same type of task you have. It is stable, maintained, and released in PEFT 0.10+. [github](https://github.com/huggingface/peft/releases)

***

### 3. **AdaLoRA** — Already in HuggingFace PEFT, Better Than Fixed Rank

AdaLoRA (natively in HuggingFace PEFT) dynamically allocates rank budget across layers via singular value decomposition — layers that matter get more rank, unimportant layers get pruned. For your DINOv3-H with 32 blocks, not all attention layers contribute equally to roadwork classification. AdaLoRA finds this automatically. [huggingface](https://huggingface.co/docs/transformers/peft)

It is **already in your PEFT version**. Switch from `LoraConfig` to `AdaLoraConfig`:

```python
from peft import AdaLoraConfig
config = AdaLoraConfig(
    init_r=64, target_r=48,
    tinit=200, tfinal=1000,
    deltaT=10,
    target_modules=["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
)
```

This starts at r=64 and prunes toward r=48, spending rank where your roadwork features live.

***

### 4. **CoLoRA** — NeurIPS 2025, Surpasses Full Fine-Tuning on VTAB-1k

CoLoRA (NeurIPS 2025, [VISION-SJTU/CoLoRA](https://github.com/VISION-SJTU/CoLoRA)) uses correlated low-rank adaptation on ConvNets and ViTs. The key result: **surpasses full fine-tuning on VTAB-1k image classification with only 5% of trainable parameters**. Unlike FVAE-LoRA, this repo actually has proper code structure and targets image classification directly. It is worth checking the GitHub before using — but the benchmark numbers are on the exact type of task you have. [neurips](https://neurips.cc/virtual/2025/poster/119997)

***

## What NOT to Touch

| Method | Why to Skip |
|---|---|
| FVAE-LoRA | 2 commits, paper dump, requires full pipeline rewrite, no community |
| ARD-LoRA | Numbers are from VQA/multimodal tasks, not pure ViT classification; no stable release [computer](https://www.computer.org/csdl/journal/ai/2026/03/11151211/29JWR6ome1W) |
| IGU-LoRA | Only NLP benchmarks (BoolQ, GSM8K, GLUE); no vision results [arxiv](https://arxiv.org/html/2603.13792v1) |
| rsLoRA | Already in your config; it is correct. No further gains expected from switching |
| PiSSA | Initializes from SVD of pretrained weights — breaks your Stage 0 LP-FT warmup; incompatible with your multi-stage approach |

***

## Your Actual Best Plan Right Now

**In priority order, no wasted work:**

1. **Run `use_dora=True`** on your next `dinov3h_apex_lr1e4` run — one flag, stable PEFT, proven ViT gains [proceedings.mlr](https://proceedings.mlr.press/v235/liu24bn.html)
2. **Implement AuroRA** in your `adapters.py` — 3-line change, NeurIPS 2025, +10.88% CV ceiling [neurips](https://neurips.cc/virtual/2025/poster/120116)
3. **Switch to AdaLoRA** for C-RADIOv4 runs — already in your PEFT install, no new dependency, smarter rank allocation [huggingface](https://huggingface.co/docs/transformers/peft)
4. **Greedy soup** on all existing LR-grid checkpoints you already have — zero new training, free MCC gain [arxiv](https://arxiv.org/html/2603.09938v2)
5. **LP-FT Stage 0** (5 epochs head-only, all adapters frozen) before your next full run — addresses feature distortion [ai.stanford](https://ai.stanford.edu/~tengyuma/slides/lpft.pdf)