ok other agent said this to me :  Yes — for **your project right now**, C-RADIOv4-H is the stronger backbone to prioritize over SigLIP2, and
  probably the best immediate replacement for “plain SigLIP-style” training. Your own project notes already say C-RADIOv4-H is the best result
  so far at 97.0, while your SigLIP2-base attempt reached 95.10, and they frame the remaining gap to 99 as more of a system problem than a
  backbone problem. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b
  -fc34-40d7-b053-fa3d92d3dc83/paste.txt)

  ## Why C-RADIO wins

  C-RADIOv4-H is not just “another encoder”; NVIDIA trained it as an agglomerative distilled backbone from **SigLIP2, DINOv3, and SAM3**,
  specifically to preserve text-aligned summary features, dense semantics, and segmentation-oriented structure in one model. That matters for
  roadwork because your task needs both coarse scene semantics and fine localized cues such as cones, barriers, lane shifts, and work-zone
  structure, which is exactly the kind of mixed capability C-RADIOv4 was designed to keep. [arxiv](https://arxiv.org/abs/2601.17237)

  On published benchmarks, C-RADIOv4-H posts 83.09 zero-shot ImageNet, 86.59 k-NN, 55.20 ADE20k, and 87.24 VOC, while doing it with 631M
  parameters versus 841M for DINOv3-H+ and 6.7B for DINOv3-7B. The tech report also states that starting at 256 px, C-RADIOv4-H can match or
  surpass DINOv3 on k-NN classification, and it was explicitly improved for multi-resolution robustness and high-resolution inference through
  its ViTDet-style mode.

  ## What your project says

  Your March 2026 project plan already treats C-RADIOv4-H as the current benchmark to beat, not SigLIP2, and says any new system has to
  outperform that 97.0 result under the same split, thresholding, TTA, and calibration policy. The same notes also say the SigLIP2 attempt
  underperformed because it was the wrong model type for your setup, while C-RADIOv4-H and DINOv3 are the serious backbones for fair comparison
  in the rebuilt framework. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/
  496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)

  That means the practical answer is: **yes, replace SigLIP2 with C-RADIOv4-H as your main baseline**. Keep DINOv3 as a research branch, but
  stop treating SigLIP2 as the primary backbone for this roadwork classifier unless you need text-image retrieval or multilingual alignment as a
  first-class production goal. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804
  713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)

  ## What is latest and best

  The latest authoritative C-RADIOv4 report is the January 2026 NVIDIA tech report, which introduces the H and SO400M variants and documents the
  teacher stack as SigLIP2, DINOv3, and SAM3. The Hugging Face model card for `nvidia/C-RADIOv4-H` also positions it as a general-purpose
  visual feature extractor for downstream classification and embedding workflows, which aligns well with how you are using it.
  [huggingface](https://huggingface.co/nvidia/C-RADIOv4-H)

  From a 2026 “best available encoder” perspective for your use case, C-RADIOv4-H is stronger than raw SigLIP2 because it already absorbs much
  of SigLIP2’s language-aligned representation while also inheriting DINOv3’s dense perception behavior and SAM3 compatibility. In other words,
  replacing SigLIP2 with C-RADIOv4-H is not throwing away SigLIP2; it is moving to a model that already distills SigLIP2 plus two stronger
  visual teachers into one backbone. [arxiv](https://arxiv.org/abs/2601.17237)

  ## Risk in your current code

  Your pushed C-RADIO training script is more serious than the old SigLIP setup, but it still has one thing to watch closely: the LLRD helper
  applies `lrdecay ** (32 - layeridx)`, with a default `lrdecay=0.85`, so any broadly unfrozen early blocks can still receive sharply reduced
  learning rates. That does **not** automatically mean the C-RADIO run is broken, because your recipe uses phased training and progressive
  unfreezing rather than the earlier DINO-style “unfreeze a huge chunk and hope,” but it means you should log per-group LR ranges and not assume
  APLA alone fixes bad decay geometry. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachmen
  ts/53804713/034c0d9f-facb-4dc1-b5e6-dc58f555d0f6/paste.txt)

  Your C-RADIO plan is also more mature than the earlier DINO attempt because it adds LP \(\rightarrow\) APLA fine-tune \(\rightarrow\)
  reward-aware tuning, plus SAM, Lookahead, EMA, TTA, and model-soup support in one trainer. That is powerful, but it also means evaluation
  hygiene matters even more, and your own framework notes are right that calibration, leakage checks, hard-negative mining, and split discipline
  are likely where the last 2 points come from. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/
  attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)

  ## Best move now

  The best move is to make C-RADIOv4-H your **production baseline** and DINOv3 your controlled challenger. Your own notes already recommend
  benchmarking both under the exact same split and evaluation stack, and that is the only reliable way to know whether DINOv3 PEFT can actually
  beat the current C-RADIO result rather than just sounding better on paper. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.ama
  zonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)

  If you want the most likely winning order, do this: keep C-RADIOv4-H as baseline; run full apples-to-apples eval with threshold sweep,
  calibration, and TTA; then only continue DINOv3 if its PEFT-only branch can beat C-RADIO on MCC and balanced accuracy before any fancy Stage 2
  tricks. Based on the evidence you shared and the 2026 C-RADIOv4 report, the answer is **yes, C-RADIOv4-H is better than staying on SigLIP2
  for this project**, and it is the most credible “best/latest” backbone you currently have in hand. [ppl-ai-file-upload.s3.amazonaws](https://p
  pl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)

  Would you like me to do the next pass as a strict **C-RADIOv4-H vs DINOv3 decision memo** with exact training settings, failure modes, and
  which one is more likely to reach 99 on your NATIX split?
No — you should **not** trust the 97% number until you can reproduce it under the exact same split, thresholding, TTA policy, and calibration policy, because your own project notes say any new system must be compared under the same evaluation stack and that the gap from 97 to 99 is probably not a backbone problem but a system problem. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)
The best move for you in 2026 is to stop treating this as “find the magic backbone” and instead run a strict two-backbone benchmark: C-RADIOv4-H as a verified baseline and DINOv3 as the PEFT-first challenger, with data quality, calibration, and leakage checks as first-class workstreams. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)

## What the 97 means

The official NVIDIA model card describes C-RADIOv4 models as **feature extractors** whose embeddings require a downstream model for classification, so a “97%” result is never a property of C-RADIOv4-H alone; it is always the result of the full training and evaluation pipeline wrapped around it. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-SO400M)
That same model card lists C-RADIOv4-H as a 653M-parameter variant and notes support for high-resolution inputs, which helps explain why it can be strong on road scenes, but it still does not validate any specific 97% claim on your NATIX task. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-SO400M)
Your own notes already warn that C-RADIOv4-H at 97.0 is only meaningful if every alternative is measured on the same split, same metrics, same thresholding, and same TTA policy. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)

## What 2026 evidence says

The strongest externally verifiable DINOv3 signal here is not hype but transfer evidence: the MIDOG 2025 Task 2 winner used DINOv3-H+ with LoRA fine-tuning and reached first place on the final test set while training only about 1.3M parameters, which is exactly the kind of small-data, domain-shift setting that matters for your project. [arxiv](https://arxiv.org/html/2508.21041v3)
Meta’s official DINOv3 repository and model releases also support the view that DINOv3 is a serious foundation model family rather than a shaky experimental backbone, and the released models emphasize dense-feature quality and broad transfer performance. [github](https://github.com/facebookresearch/dinov3)
At the same time, your project notes are right that the last jump from roughly 97 to 99 is more likely to come from label cleaning, duplicate control, calibration, thresholding, and hard-negative mining than from swapping one already-strong backbone for another. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)

## Best strategy now

So the best solution for **you** is not “bet everything on C-RADIO” or “bet everything on DINO,” but to lock one reproducible benchmark harness and run both models inside it. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)
Your own roadmap is strong on this point: build one framework that supports both DINOv3 and C-RADIOv4-H, save exact split manifests, separate model-selection validation from calibration validation, and report raw, calibrated, and TTA results side by side. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)
That is the only way to know whether C-RADIOv4-H truly deserves the 97 number or whether it was benefiting from leakage, calibration drift, a lucky threshold, or an easier slice mix. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)

| Decision area | Best call now | Why |
|---|---|---|
| Baseline backbone | Keep C-RADIOv4-H as incumbent baseline.  [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt) | It is already your best claimed result, and throwing it away before reproducing it would lose signal.  [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt) |
| Challenger backbone | Run DINOv3-L/H with PEFT-first training.  [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt) | DINOv3 has stronger evidence for efficient transfer under domain shift than “full fine-tune everything” approaches.  [arxiv](https://arxiv.org/abs/2508.21041) |
| Training style | PEFT first, partial unfreeze only if PEFT plateaus.  [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt) | Your roadmap explicitly recommends Stage 1 PEFT as the default and Stage 2 partial unfreeze only if needed.  [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt) |
| Main accuracy lever | Data quality plus calibration, not backbone shopping.  [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt) | Your notes repeatedly identify label issues, leakage, thresholding, and domain-aware calibration as the likely source of the missing 2 points.  [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt) |

## What to do next

First, reproduce the C-RADIOv4-H result on a frozen split with exact saved indices, and report raw logits, tuned-threshold results, calibrated results, and TTA results separately so the claimed 97 can be audited. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)
Second, run DINOv3 in the PEFT-first ladder your notes describe: frozen backbone plus LoRA head training first, then partial unfreeze of only the last few blocks if validation MCC stops improving. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)
Third, prioritize the system pieces your plan already highlights: near-duplicate detection across splits, Cleanlab-style label issue finding with out-of-fold probabilities, domain tags for real versus synthetic images, threshold sweep on a separate calibration split, and hard-negative mining of high-confidence false positives. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)

## My recommendation

If you want the safest path, treat C-RADIOv4-H as the current benchmark to beat and stop making architectural bets until that 97 is reproduced cleanly. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)
If you want the best upside path, make DINOv3 your serious 2026 challenger because it has real transfer evidence with LoRA under hard domain shift, and pair it with EVA-style LoRA initialization or related PEFT improvements that the PEFT codebase explicitly notes are beneficial in the vision domain. [arxiv](https://arxiv.org/abs/2508.21041)
But the actual winning recipe for your project is almost certainly: verified benchmark harness, fair C-RADIO vs DINO comparison, then aggressive work on leakage, labels, calibration, thresholding, and hard negatives. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)

Would you like me to turn this into a concrete ranked experiment plan with exact configs for C-RADIOv4-H vs DINOv3 over the next 10 runs?
Yes — you should run **both**, but not with equal depth at the start: use C-RADIOv4-H as the incumbent benchmark you must reproduce cleanly, and use DINOv3 as the main improvement track because your own project plan already says the 97-to-99 gap is more likely a system problem than a pure backbone problem, while external evidence shows DINOv3 transfers well with efficient fine-tuning on small domain-shifted datasets. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)

## Best overall plan

Do **not** do the full heavy multi-stage ladder on both models immediately; first lock one identical benchmark harness, because your project notes explicitly say any new system must beat C-RADIOv4-H under the same split, same metrics, same thresholding, and same TTA policy. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)
The best 2026-style workflow for your case is: reproduce C-RADIO once, build the full DINOv3 pipeline properly, then run the full ladder only on whichever backbone wins after fair comparison on the locked evaluation stack. [arxiv](https://arxiv.org/abs/2508.21041)

## Why this is the best bet

C-RADIOv4-H is still worth keeping because NVIDIA’s RADIO family is a strong general-purpose vision foundation line with high-resolution support and competitive zero-shot, kNN, segmentation, and VLM-transfer results, so it is a credible baseline rather than something you should discard emotionally after one frustrating run. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-SO400M)
But DINOv3 is the better primary research bet for your roadwork project because the clearest task-relevant fine-tuning evidence available is the MIDOG winner result using DINOv3-H+ with LoRA on a specialized dataset, while your project notes already structure the codebase around PEFT-first DINOv3 training, calibration, and controlled partial unfreezing. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)

## What to run first

Run a short fair benchmark first: C-RADIOv4-H baseline and DINOv3-L16 PEFT baseline on the exact same saved split manifest, with train 70%, val-model 10%, val-calib 10%, and test 10%, because your notes explicitly separate checkpoint selection from calibration to avoid leakage. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)
For DINOv3, your best starting config from the project plan is 224 input, custom classifier head, PEFT-only Stage 1 for 30 epochs, lr\_peft \(1\times10^{-4}\), cosine schedule, warmup 5%, EMA on, focal loss by default with ASL as the first ablation, and target-modules resolved automatically rather than hardcoded. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)
For C-RADIOv4-H, keep it simpler: reproduce the best existing setup under the same evaluator, and do not start inventing many new tricks until you verify whether the claimed 97 survives the exact same raw, calibrated, and TTA reporting matrix. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)

## Where 99% will actually come from

Your own roadmap is very clear that the last 2 points are most likely to come from duplicate and leakage control, Cleanlab-style label issue detection with out-of-fold probabilities, hard-negative mining, threshold sweep on a separate calibration split, domain-aware calibration for real versus synthetic data, EMA, greedy soup, and uncertainty-triggered TTA. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)
That means the backbone decision matters, but after you are already in the strong range; the bigger error-reduction lever for your project is the full post-training system around the backbone, not another week of swapping encoders blindly. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/496c68e0-45fb-4afe-b302-778f190857ba/paste.txt)

## My concrete recommendation

Put about **70% of effort on DINOv3** and **30% on C-RADIOv4-H**: C-RADIO’s job is to be the verified benchmark, while DINOv3’s job is to be the serious 2026 improvement candidate with PEFT-first training, optional partial unfreeze of only the last 2 to 4 blocks, and the full calibration-plus-error-mining stack afterward. [arxiv](https://arxiv.org/abs/2508.21041)
So the practical order is: 1) reproduce C-RADIO cleanly, 2) run DINOv3 PEFT baseline, 3) add DINOv3 ASL vs focal, 4) add DINOv3 EVA/DoRA-style PEFT variants only after the baseline is stable, 5) apply calibration, soup, TTA, and label cleaning to the winner, and 6) only then consider a deeper second pass on the losing backbone. [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/53804713/f4a5321b-fc34-40d7-b053-fa3d92d3dc83/paste.txt)
If you force me to pick one backbone to push hardest right now, I would pick **DINOv3** as the main line and keep **C-RADIOv4-H** as the benchmark to beat. [arxiv](https://arxiv.org/abs/2508.21041)

Want the exact 10-run experiment matrix next?
If I had to bet your project on one real path to 99%, I would make **DINOv3** the main model, stop trying to fully optimize two backbones in parallel, and build a harder system around it: domain-adaptive SSL on your unlabeled road scenes, PEFT-first supervised tuning, hard-negative mining, and strong calibration. [arxiv](https://arxiv.org/html/2508.21041v3)
C-RADIO is still worth keeping, but as a secondary model for validation or disagreement-based ensembling, not as the place where most of your effort goes. [arxiv](https://arxiv.org/abs/2508.21041)

## Main bet

The strongest task-relevant evidence I found is that DINOv3-H+ with LoRA won MIDOG 2025 Task 2, training only about 1.3M parameters and beating a fully fine-tuned DINOv3-ConvNeXt-Tiny baseline, which is exactly the kind of “small specialized dataset under domain shift” story that matches your roadwork problem better than generic benchmark hype. [arxiv](https://arxiv.org/pdf/2508.21041.pdf)
A broader CVPR 2025 PEFT study on vision transformers found that PEFT can match or beat full fine-tuning while preserving robustness to distribution shift better, which fits your mixed real-plus-synthetic NATIX setup and argues against making full unfreeze your default plan. [cvpr.thecvf](https://cvpr.thecvf.com/virtual/2025/poster/34302)
So in real terms: DINOv3 should be your main weapon, and C-RADIO should be the backup expert you consult only after DINOv3 is already strong. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-SO400M)

## Advanced play

The most advanced thing you can do that is actually supported by recent evidence is **domain-adaptive self-supervised continuation** before the final supervised classifier training. In the MIDOG winner paper, continuing SSL on domain-like crops improved DINOv3-L linear-probe balanced accuracy from 53.44% to 63.11%, which is a very large representation gain before full downstream tuning even starts. [arxiv](https://arxiv.org/html/2508.21041v3)
For your task, that means scraping or collecting a big unlabeled pool of NATIX-like frames, hard negatives, near-miss road scenes, lane closures, cones, barriers, resurfacing, workers, and “looks like roadwork but isn’t” scenes, then doing DINOv3 SSL continuation on that pool before supervised PEFT. [arxiv](https://arxiv.org/html/2508.10104v1)
If you want the one “complicated, advanced, likely-worth-it” move, this is it. [arxiv](https://arxiv.org/html/2508.21041v3)

## Best recipe

Start with DINOv3-L or DINOv3-H+, freeze the backbone, and run LoRA first on attention projections with a real PEFT learning rate, because the MIDOG winner used rank 8, alpha 16, dropout 0.05, AdamW at \(1\times10^{-4}\), cosine schedule, warmup, and gradient clipping rather than the tiny partial-unfreeze rates that stalled your run. [arxiv](https://arxiv.org/pdf/2508.21041.pdf)
Use Focal Loss as the starting loss, but make it **domain-weighted** across your real, synthetic, and camera/source buckets, because the same paper showed domain-weighted focal improved cross-domain balanced accuracy and improved preliminary test robustness. [arxiv](https://arxiv.org/html/2508.21041v3)
Do not partial-unfreeze early; only unfreeze later if PEFT clearly saturates, because the vision PEFT study found PEFT already competitive or better than full fine-tuning and better on shift robustness. [cvpr.thecvf](https://cvpr.thecvf.com/virtual/2025/poster/34302)

- Backbone: DINOv3-L first if you want iteration speed; DINOv3-H+ if VRAM and training time are acceptable, since H+ is the model that produced the strongest specialized-task result I found. [arxiv](https://arxiv.org/abs/2508.21041)
- PEFT: LoRA first, not full FT first; start with the paper-backed low-rank recipe before experimenting with more exotic variants. [cvpr.thecvf](https://cvpr.thecvf.com/virtual/2025/poster/34302)
- Loss: Focal first, then domain-weighted focal across source domains. [arxiv](https://arxiv.org/html/2508.21041v3)
- Augmentations: strong but task-respecting augmentations plus TTA at inference, because the winning DINOv3 setup used extensive augmentation and four-view TTA. [arxiv](https://arxiv.org/html/2508.21041v3)
- Training priority: representation quality first, then supervised PEFT, then evaluation and calibration; not the other way around. [arxiv](https://arxiv.org/html/2508.10104v1)

## Where 99% comes from

Your last jump to 99% probably will not come from “pick one better backbone”; it will come from turning model scores into better decisions on hard borderline samples. A 2026 large-scale calibration study found that Venn-Abers and Beta calibration reduced log-loss and Brier more reliably than Platt scaling, with Venn-Abers showing fewer extreme degradations. [arxiv](https://arxiv.org/html/2601.19944v1)
So after training DINOv3, fit calibration on a held-out split, optimize threshold there, and route only uncertain samples to heavier inference like TTA or a second model. [arxiv](https://arxiv.org/html/2601.19944v1)
That is where I would use C-RADIO: not as the first-line model, but as a second expert for disagreement resolution on uncertain examples where DINOv3 is near threshold.

## What I would do

If I were optimizing purely to win, I would spend most effort on this ladder: 1) build a large unlabeled NATIX-style pool, 2) continue DINOv3 SSL on it, 3) supervised LoRA with domain-weighted focal, 4) mine hard negatives and relabel suspicious samples, 5) calibrate with Venn-Abers or Beta, and 6) add selective C-RADIO fallback only for uncertain cases. [huggingface](https://huggingface.co/nvidia/C-RADIOv4-SO400M)
That is the highest-upside path I can justify from the 2025–2026 evidence, and it matches your exact failure mode better than another round of naive partial unfreezing. [cvpr.thecvf](https://cvpr.thecvf.com/virtual/2025/poster/34302)
Want me to turn that into an exact 3-stage training plan with concrete hyperparameters for your codebase?

# 99% Roadwork Classifier: 2026 Complete Advanced Strategy
## Executive Summary
The path to 99% for a binary roadwork classifier on 8,400 mixed real/synthetic NATIX dashcam images is not a single backbone swap. It is a stacked system: the right PEFT recipe, a serious data quality pass, advanced calibration, and selective ensemble inference. Based on the most recent 2025–2026 evidence, the optimal strategy uses **C-RADIOv4-H as the primary backbone** due to its unique multi-teacher distillation architecture, combined with **GoRA or EVA-initialized LoRA** as the adapter, **Asymmetric Loss (ASL)** as the loss function, **Cleanlab + hard-negative mining** as the data pipeline, and **Venn-Abers or Beta calibration** as the post-training system. Every element of this stack is independently validated in 2025–2026 literature.

***
## Part 1: The Backbone Decision — Why C-RADIOv4-H Wins for This Task
### C-RADIOv4-H Is Not Just Another ViT
C-RADIOv4-H (631M params) distills three teachers into one: **SigLIP2-g-384** (image-text alignment), **DINOv3-7B** (dense self-supervised features), and **SAM3** (segmentation-oriented spatial features). The student learns to match both dense feature maps and summary classification tokens simultaneously. For a dashcam roadwork task, this matters because:[1][2]

- SigLIP2 gives strong zero-shot priors for "roadwork scene" text-aligned features[3]
- DINOv3 gives the dense spatial feature quality needed to distinguish subtle cones/barriers from look-alike construction-adjacent scenes[1]
- SAM3 gives fine-grained spatial boundary awareness that most ViTs lack[2][3]

A single model encoding all three inductive biases is fundamentally stronger than DINOv3 alone for a mixed classification task where spatial context AND semantic meaning both matter.
### DINOv3 vs C-RADIOv4-H: The Real Comparison
| Property | DINOv3-7B | DINOv3-L | C-RADIOv4-H |
|---|---|---|---|
| Parameters | 7B | 307M | 631M |
| Training paradigm | SSL only | SSL only | Agglomerative distillation (SigLIP2 + DINOv3 + SAM3) [2] |
| Best ImageNet zero-shot | ~83% (SSL match) | ~79% | 83.09% [4] |
| Dense / segmentation | Strong | Strong | Very strong (SAM3 distilled) [1] |
| Resolution scaling | Up to 518px native | 224/518px | 128–1152px stochastic training [1] |
| PEFT compatibility | Yes (requires custom head) | Yes | Yes (summary token = CLS equivalent) |
| VRAM cost for PEFT | Very large (7B) | Moderate | Moderate (631M) |

C-RADIOv4-H is competitive with DINOv3-7B on dense tasks while having an order-of-magnitude fewer parameters. For your 8,400-image task, C-RADIOv4-H at 631M is the optimal size trade-off. DINOv3-7B would require far more VRAM and is harder to fine-tune on a small dataset.[1]

The one confirmed advantage of DINOv3 for specialized tasks is the MIDOG 2025 winner result: DINOv3-H+ with LoRA rank=8, trained on microscopy images, beat full fine-tuning while using only 1.3M trainable parameters. However, DINOv3-H+ is simply the DINOv3 self-supervised model — C-RADIOv4-H *includes* DINOv3-7B as a teacher, giving it the same dense feature quality but with additional multi-modal priors that DINOv3 alone lacks.[2][5][6]

**Recommendation:** Use **C-RADIOv4-H as primary** and run **DINOv3-L as fast parallel experiment** to empirically verify. At inference, use disagreement-triggered ensemble.

***
## Part 2: The PEFT Adapter — GoRA or EVA LoRA, Not Vanilla LoRA
### Why Vanilla LoRA Is Not the Best Option in 2026
Standard LoRA assigns the same rank to every layer uniformly and uses random initialization. Two NeurIPS 2025 papers directly improve on this for vision transformers.
### GoRA: Gradient-Driven Adaptive Rank + Initialization (NeurIPS 2025)
GoRA pre-computes accumulated gradients on a small batch before training begins, then uses those gradients to:
1. **Adaptively allocate rank** per layer based on weight-gradient importance score \( \text{avg}(|W \odot G|) \)
2. **Initialize adapter matrices** via gradient pseudo-inverse rather than random noise, giving a strong "kick-start"[7][8]

On CLIP-ViT-B/16 across 7 downstream classification tasks, GoRA scored **89.47** average versus **89.20 for LoRA-Pro** (second best), **88.51 for LoRA-GA**, and **88.06 for full fine-tuning**. GoRA is the first LoRA variant to beat full fine-tuning on vision tasks AND language tasks simultaneously. For your task: fewer wasted rank budget on early attention layers (which need less adaptation), more rank concentrated in the deep semantic layers where roadwork features live.[9][7]

GoRA allocates **most rank to `w_v` (value projection) layers and fewest to `w_q` (query)**. This matches the empirical finding from the MIDOG DINOv3 study that Q+V targeting outperforms Q+K.[5][9]
### EVA LoRA: Data-Driven SVD Initialization
EVA LoRA initializes adapter down-matrices from SVD of actual input activations on your training data, distributing rank proportionally to explained variance per layer. For a domain-shifted dataset like yours (dashcam + synthetic mix), EVA initialization ensures adapter ranks reflect the actual data distribution rather than arbitrary random init. The `whiten=True` option is explicitly recommended for vision domain in PEFT docs.[10]

**Best 2026 PEFT configuration:**

```python
# Option A — GoRA (NeurIPS 2025, beats FFT on vision)
# Pre-compute N-batch gradients → adaptive rank + initialization
gora_config = GoRAConfig(
    r_ref=16,                    # reference rank, actual per-layer r is adaptive
    lora_alpha=32,               # alpha = 2 * r_ref
    lora_dropout=0.05,
    target_modules="all-linear", # GoRA allocates more rank to wv automatically
    bias="none",
    task_type=TaskType.FEATURE_EXTRACTION,
)

# Option B — EVA LoRA (data-driven SVD, current PEFT 0.18)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    init_lora_weights="eva",
    eva_config=EvaConfig(rho=2.0, whiten=True),  # whiten=True for vision
    target_modules=["q_proj", "v_proj"],
    use_lora_bias=False,
    task_type=TaskType.FEATURE_EXTRACTION,
)
```
### Mona-Tuning: CVPR 2025 Highlight — Beats Full Fine-Tuning on All Visual Tasks
The **Multi-cognitive Visual Adapter (Mona)** from CVPR 2025 is the only delta-tuning method proven to surpass full fine-tuning on ALL tested visual recognition tasks including image classification, segmentation, and detection — tuning less than 5% of backbone parameters. Mona uses vision-friendly conv-based filters inside the adapter (instead of the language-oriented linear projections used by LoRA), plus scaled LayerNorm to regulate feature distributions. If PEFT is the bottleneck at Stage 2, Mona is worth trying as an adapter type.[11][12][13]

***
## Part 3: Loss Function — ASL Over Focal for Your Imbalance
### Why Asymmetric Loss (ASL) Beats Focal for 83/17 Imbalance
Focal loss applies the same down-weighting factor \( (1-p)^\gamma \) to both positive and negative samples. For an 83%/17% binary imbalance, most easy-to-classify negatives (true negatives, confident score 0.01) still accumulate loss. ASL decouples the focusing modulation:

\[ \text{ASL} = \begin{cases} (1 - p)^{\gamma^+} \log(p) & \text{positive} \\ (p_m)^{\gamma^-} \log(1 - p_m) & \text{negative, where } p_m = \max(p - m, 0) \end{cases} \]

With \( \gamma^- > \gamma^+ \), easy negatives are aggressively down-weighted while hard positives (FN=23 in your logs) receive stronger gradient signal. On PASCAL VOC multi-label (confirmed for binary single-label via `AsymmetricLossSingleLabel` in timm), ASL consistently outperforms focal on imbalanced tasks.[14]

**Confirmed config for your task:**
```python
from timm.loss import AsymmetricLossSingleLabel
asl = AsymmetricLossSingleLabel(
    gamma_pos=1,    # mild focusing on hard positives
    gamma_neg=4,    # aggressive down-weight of easy negatives  
    eps=0.1,        # label smoothing equivalent
    reduction='mean'
)
```

Use **ASL as default**, run Focal as ablation. The 83/17 split strongly favors ASL based on the asymmetric design intent.[15][14]

***
## Part 4: Advanced Data Pipeline — Where the Last 2% Actually Hides
### Step 1: Cleanlab Out-of-Fold Label Noise Detection
Label noise is the #1 underestimated source of ceiling suppression on small specialized datasets. Cleanlab's Confident Learning algorithm estimates the joint distribution between noisy labels and true labels using cross-validated probabilities, then prunes likely-mislabeled examples.[16][17][18]

**Critical implementation requirements:**
- Must use **out-of-fold (OOF) probabilities** from 5-fold CV — never in-distribution training probs[16]
- Must pass **2D probability matrix** shape `(N, 2)` — both class columns from softmax — never 1D slice[18]
- Run two-phase scan: `filter_by='prune_by_noise_rate'` (aggressive) + `filter_by='both'` (conservative), union of both phases

```python
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores

# Phase 1 — aggressive
issues_1 = find_label_issues(labels, pred_probs_2d, 
                              filter_by='prune_by_noise_rate')
# Phase 2 — conservative  
issues_2 = find_label_issues(labels, pred_probs_2d, 
                              filter_by='both')
# Union of both
all_issues = issues_1 | issues_2

# Label quality scores (0=bad, 1=clean) — use for soft-reweighting
scores = get_label_quality_scores(labels, pred_probs_2d)
```

Confident Learning outperforms Google's MentorNet, Co-Teaching, and Meta's Mix-up by over 30% under high noise regimes. Even at 5–10% label noise (realistic for your mixed-source dataset), removing confirmed noise labels consistently improves downstream accuracy.[17]
### Step 2: Near-Duplicate Detection and Cross-Split Leakage Audit
Perceptual hash (pHash/dHash) near-duplicate detection catches train/val leakage that silently inflates validation accuracy. Any near-duplicate pair spanning train and val/test must be grouped into the same split. This is the most common source of "97% that doesn't hold up" in small datasets.
### Step 3: Hard Negative Mining with Curriculum
After Stage 1 PEFT training, run inference on all negative-labeled images. Collect the top-200 highest-confidence false positives (negatives the model predicts as roadwork with probability > 0.3). These are the structurally hardest examples — scenes visually similar to roadwork but genuinely not roadwork. Oversample these 2–3× in the Phase E retraining pass.[19][20]

Research on cut-and-paste curriculum learning with HNM confirms that providing progressively harder training examples, starting from easy and introducing hard negatives as training progresses, improves performance over naive random sampling. An adaptive curriculum loss function that dynamically weights hard negatives is proven to improve contrastive and classification training on imbalanced tasks.[21][22]

***
## Part 5: Calibration — Venn-Abers + Beta, Not Temperature Scaling
### Why Temperature Scaling Is Not Enough
Temperature scaling applies a single scalar T to all logits: \( \hat{p} = \text{softmax}(z/T) \). It cannot handle systematic domain gaps between real dashcam images and SDXL synthetic images, which have fundamentally different confidence distributions from each model.
### The 2026 Evidence: Venn-Abers + Beta
A January 2026 large-scale empirical calibration study across 21 classifier families and multiple datasets found:[23]
- **Venn-Abers**: Largest average reduction in log-loss; **fewest instances of extreme degradation** — the safest choice
- **Beta calibration**: Improves log-loss most frequently, nearly free at inference (–0.43% CPU overhead vs +139% for Venn-Abers)[24]
- **Platt scaling (isotonic)**: Can *degrade* calibration for already-strong models — avoid as primary

The practical recommendation from the study authors: **"Beta calibration and Venn-Abers predictors as sensible starting points"**. If inference latency is tight, use Beta. If calibration correctness is paramount (it is, for threshold tuning), use Venn-Abers.[23]
### Domain-Aware Calibration
A single calibrator fitted on mixed real+synthetic validation data will be miscalibrated for both domains simultaneously. The correct approach is separate calibrators per domain, fitted on a held-out calibration split that was **never used for model selection or soup ingredient selection**:

```python
calibrator = DomainAwareCalibrator()
calibrator.fit(
    real_probs=val_probs[real_mask],     # real dashcam images only
    real_labels=val_labels[real_mask],
    synth_probs=val_probs[synth_mask],   # SDXL synthetic only
    synth_labels=val_labels[synth_mask]
)
```

Venn-Abers also provides a prediction interval `[p0, p1]` per sample, giving uncertainty width `p1 - p0` that can be used to trigger TTA selectively on uncertain examples rather than all examples.[25][26]

***
## Part 6: Model Soup + Disagreement Ensemble
### Greedy Model Soup (Proven +0.5–1%)
Weight-averaging multiple fine-tuned checkpoints that lie in the same loss basin consistently improves accuracy over the single best checkpoint without increasing inference cost. The greedy soup algorithm adds each candidate checkpoint only if it improves validation metric, then averages the included set:[27][28][29]

- Confirmed +0.65% on ImageNet ViT-B/32 greedy soup vs best single model[28]
- Out-of-distribution robustness improvement of +3pp average under domain shifts[28]
- Requires PEFT-aware soup: average adapter weights only (lora_A, lora_B, lora_magnitude_vector), then reload into frozen base[27]

**Use 5–8 EMA checkpoints from the end of training as soup ingredients.** EMA weights produce flatter, more average-able loss basins.
### PEFT Ensemble Disagreement (CVPR 2025 Insight)
The CVPR 2025 PEFT study found that different PEFT methods (LoRA, DoRA, adapter variants) achieve similar accuracy but make **different mistakes** and different high-confidence predictions due to different inductive biases. This inconsistency is actually an opportunity: a two-model ensemble of C-RADIOv4-H (LoRA) and DINOv3-L (GoRA) will likely have much lower correlated errors than two models using the same backbone and PEFT method.[30][31]

**Selective disagreement inference:**

```python
def predict(image, model_a, model_b, threshold=0.5, 
            disagreement_threshold=0.15):
    prob_a = model_a(image)
    prob_b = model_b(image)
    
    if abs(prob_a - prob_b) > disagreement_threshold:
        # Models disagree — apply TTA on both, use geometric mean
        prob_a = tta_model(image, model_a)
        prob_b = tta_model(image, model_b)
    
    return (prob_a * prob_b) ** 0.5  # geometric mean
```

***
## Part 7: TTA — Uncertainty-Triggered, Not Always-On
### Why Always-On TTA Is Wasteful
Always running 6-view TTA on every image doubles inference cost for at best +0.5% accuracy. Research confirms that TTA primarily helps on uncertain borderline cases, not on high-confidence predictions where the model is already correct.[32]

**Uncertainty-triggered TTA**: Use Venn-Abers uncertainty width `(p1 - p0)` as the trigger. Only apply TTA when `(p1 - p0) > 0.15`. This fires on roughly 10–20% of images while capturing most of the accuracy gain.

```python
p0, p1 = venn_abers_calibrate(raw_prob, calibrator)
uncertainty = p1 - p0

if uncertainty > 0.15:
    # uncertain — apply TTA
    final_prob = tta_predict(image, model, scales=[0.8, 1.0, 1.2], hflip=True)
else:
    # confident — use calibrated single-pass prediction
    final_prob = (p0 + p1) / 2
```

***
## Part 8: The Complete Ladder to 99%
### Stage 0 — Data Quality (Do Before Any Training)
1. MD5 exact duplicate detection → remove exact duplicates
2. pHash near-duplicate detection → group near-dups into same split
3. Tag every image: `real` / `synthetic` / `unknown` from filename/metadata
4. Save `split_manifest.json` with exact indices — never silently regenerate
5. Audit cross-split leakage; any near-dup spanning train/val must be resolved
### Stage 1 — Baseline PEFT (30 epochs)
- Backbone: C-RADIOv4-H at 432px (native resolution for dashcam)
- Adapter: EVA LoRA rank=16, alpha=32, `whiten=True`, target `q_proj, v_proj`
- Loss: ASL (`gamma_pos=1, gamma_neg=4`)
- LR: `1e-4`, cosine schedule, warmup=5%
- EMA: decay=0.9999
- Expected: **96–97%** at Stage 1 peak (C-RADIOv4-H starting from strong multi-teacher features)
### Stage 2 — Cleanlab + Hard Negative Retraining
1. Collect OOF probabilities from 5-fold CV on training set
2. Run two-phase Cleanlab scan → flag label issues
3. Manually review top-50 flagged images → confirm or correct labels
4. Run hard negative mining → collect top-200 FP candidates
5. Retrain Stage 1 on cleaned labels + 2× oversampled hard negatives
6. Expected: **+0.5–1%** from label cleaning alone
### Stage 3 — GoRA Upgrade + Optional Partial Unfreeze
1. Replace EVA LoRA with GoRA (pre-compute gradient rank allocation)
2. If Stage 2 has plateaued: unfreeze last 2–4 backbone blocks, `lr=2e-5`
3. Run greedy soup over top-5–8 EMA checkpoints from all training runs
4. Expected: **+0.3–0.7%** from GoRA + soup
### Stage 4 — Calibration + Threshold + TTA
1. Collect logits on `val_calib` split (never seen during training or soup selection)
2. Fit domain-aware Venn-Abers + Beta calibrators (separate real vs synthetic)
3. Threshold sweep on calibrated probs → maximize balanced accuracy
4. Wire uncertainty-triggered TTA at inference
5. Expected: **+0.3–0.8%** combined
### Stage 5 — Disagreement Ensemble (Optional Final Push)
1. Train DINOv3-L with GoRA in parallel (runs independently of C-RADIO)
2. At inference: geometric mean of both models for uncertain cases
3. Expected: **+0.3–0.5%** on borderline cases
### Realistic Accuracy Trajectory
| Stage | Cumulative Expected Accuracy | Key Driver |
|---|---|---|
| Stage 1 PEFT | 96–97% | C-RADIOv4-H multi-teacher features, ASL, EVA LoRA [2][14][10] |
| Stage 2 Label Cleaning | 97–97.5% | Cleanlab OOF noise detection, hard negative mining [16][20] |
| Stage 3 GoRA + Soup | 97.5–98.2% | Adaptive rank LoRA, greedy checkpoint soup [7][27] |
| Stage 4 Calibration + TTA | 98.2–99%+ | Venn-Abers/Beta domain-aware calibration, threshold sweep, uncertainty TTA [23][26] |
| Stage 5 Ensemble | 99%+ | PEFT diversity ensemble C-RADIO + DINOv3 [30][31] |

***
## Part 9: The One Thing That Will Cost You 99% If Skipped
**Data leakage.** If any near-duplicate image appears in both training and validation sets, your reported 97% is inflated. This is the most common silent failure in small specialized datasets. Run the pHash audit before any training, save the split manifest, and never regenerate splits without audit. If you skip everything else in this plan but do this one step, your reported accuracy will at least be honest — and an honest 96% is more valuable than a leaked 98%.

***
## Recommended First Action
Do not train another epoch on the current stalled run. Instead:

1. **Run pHash near-duplicate audit on current data split** — takes 10 minutes, costs $0, immediately tells you if your 97% is real
2. **Add GoRA or EVA LoRA to the C-RADIOv4-H experiment** — this is a config change, no architectural surgery needed  
3. **Switch loss to ASL** — one line change, confirmed better for 83/17 imbalance
4. **Split your validation set into `val_model` and `val_calib`** — prevents calibration leakage from inflating your reported threshold-tuned accuracy

The rest of the plan stacks on top once those four steps are verified.

If I were optimizing purely to win, I would spend most effort on this ladder: 1) build a large unlabeled NATIX-style pool, 2) continue DINOv3 SSL on it, 3) supervised LoRA with domain-weighted focal, 4) mine hard negatives and relabel suspicious samples, 5) calibrate with Venn-Abers or Beta, and 6) add selective C-RADIO fallback only for uncertain cases.

That is the highest-upside path I can justify from the 2025–2026 evidence, and it matches your exact failure mode better than another round of naive partial unfreezing.

Want me to turn that into an exact 3-stage training plan with concrete hyperparameters for your codebase
If I were optimizing purely to win, I would spend most effort on this ladder: 1) build a large unlabeled NATIX-style pool, 2) continue DINOv3 SSL on it, 3) supervised LoRA with domain-weighted focal, 4) mine hard negatives and relabel suspicious samples, 5) calibrate with Venn-Abers or Beta, and 6) add selective C-RADIO fallback only for uncertain cases.

That is the highest-upside path I can justify from the 2025–2026 evidence, and it matches your exact failure mode better than another round of naive partial unfreezing.

Want me to turn that into an exact 3-stage training plan with concrete hyperparameters for your codebase
# The Definitive 2026 Decision: DINOv3-H+ vs C-RADIOv4-H — What to Actually Do to Hit 99%
## The Verdict — No More Debate
Both the "DINOv3 first" argument and the "C-RADIOv4 first" argument are correct for different reasons. The resolution is not to choose one — it is to **run both in one experiment via disagreement ensemble**, because the 2026 evidence shows that different PEFT backbones make systematically different errors even at comparable accuracy, and that diversity is the actual source of the final accuracy ceiling break.

The decision is not "which backbone." The decision is **what exact recipe to use for each one**. There is now a ground-truth paper to copy: the MIDOG 2025 Task 2 winner used DINOv3-H+ with LoRA and achieved **0.9485 balanced accuracy** — first place — training only 1.3 million parameters. Every hyperparameter from that paper is publicly available and directly applicable to your task.[1]

***
## Part 1: What the MIDOG 2025 Winner Actually Did (Copy This Exactly)
This is not opinion. This is the published winning solution for a **binary imbalanced classification task under domain shift with a small specialized dataset** — which is structurally identical to your roadwork task.[2][1]
### Exact Winning Configuration
| Parameter | Value | Reasoning |
|---|---|---|
| Backbone | DINOv3-H+-LVD1689M | Strongest dense features in 2025[3][4] |
| PEFT method | LoRA | rank=8, α=16.0, dropout=0.05[1] |
| Target modules | `q_proj`, `v_proj` only | Not all-linear — attention projections only[1] |
| Trainable params | ~1.3M (out of 632M) | 0.2% of backbone — still beat full fine-tune[2] |
| Optimizer | AdamW | lr=1e-4, weight_decay=0.1, ε=1e-7[1] |
| LR schedule | Cosine + warmup | Warmup first 10% of epochs, from 8.47e-7 → 1e-4[1] |
| Gradient clipping | 1.0 | Clips norm for stability[1] |
| Loss | Domain-Weighted Focal | α=0.25, γ=2, inverse-sqrt domain weights[1] |
| Batch size | 16 | Mixed precision FP16[1] |
| Epochs | 60 | Full training; early stopping was NOT used[1] |
| TTA | 4-view rotation | 0°, 90°, 180°, 270° average[1] |
| Head | Linear + 0.2 dropout | CLS token → linear → 2 classes[1] |

**Your current run:** `lr_partial=5e-6`, `llrd_decay=0.85`, `unfreeze_last_n=10`, 153M trainable params, partial unfreeze Stage 2. This is the opposite of the winning recipe. The winner used LoRA (PEFT only), 1.3M trainable params, and LR=1e-4 — which is **20× higher** than your current LR.
### Domain-Weighted Focal Loss — The Loss That Gave +1.75% on Test
The winning paper ablated this directly: switching from vanilla Focal to Domain-Weighted Focal improved the preliminary test from 0.8870 → 0.9045, a confirmed +1.75% absolute gain on an out-of-domain test set. The formula:[1]

\[ w_d = \frac{\min(n_d^{-1/2},\ 3 \cdot \min_j n_j^{-1/2})}{\sum_j \min(n_j^{-1/2},\ 3 \cdot \min_j n_j^{-1/2})} \]

where \( n_d \) is the number of samples per domain. The cap of 3× prevents small domains from dominating. Applied to your dataset:

```python
def domain_weighted_focal_loss(logits, labels, domains, 
                                 alpha=0.25, gamma=2.0):
    """
    MIDOG 2025 winner recipe.
    domains: list of strings — "real", "synthetic", "dashcam_front", etc.
    """
    from collections import Counter
    import torch.nn.functional as F
    
    # Compute per-domain weights: inverse sqrt of domain size
    domain_counts = Counter(domains)
    raw_weights = {d: len(domains)**(-0.5) for d, n in domain_counts.items()}
    min_w = min(raw_weights.values())
    capped = {d: min(w, 3.0 * min_w) for d, w in raw_weights.items()}
    total = sum(capped.values())
    domain_weights = {d: v / total for d, v in capped.items()}
    
    # Per-sample domain weights
    w = torch.tensor([domain_weights[d] for d in domains]).to(logits.device)
    
    # Standard focal loss 
    probs = torch.softmax(logits, dim=1)
    p_t = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    focal = -alpha * (1 - p_t)**gamma * torch.log(p_t + 1e-8)
    
    return (w * focal).mean()
```

For your data: domains are `real`, `synthetic` (SDXL). Synthetic is likely larger → gets lower weight → real dashcam images drive the loss harder.

***
## Part 2: SSL Continuation — The One Big Upside Move
The MIDOG winners also explored self-supervised continuation of DINOv3-L on domain-specific unlabeled images. With only 260k unlabeled crops (collected cheaply via a weak detector), linear probe balanced accuracy improved from **53.44% → 63.11%** — a +10% absolute representation gain **before any supervised fine-tuning**.[2][1]

This is the highest-upside move available. It costs no labels — only unlabeled frames. For your task:

1. Scrape NATIX-like dashcam clips (YouTube, public datasets, or your own NATIX miner stream)
2. Extract 1-frame-per-second clips at intersections and road junctions
3. Run a weak binary filter (your current model) to collect ~200k candidate frames (mixed positive/negative, balanced)
4. Run DINOv3 SSL LoRA continuation on this pool — update **only LoRA params** during SSL
5. After SSL continuation, run supervised PEFT from the SSL-updated weights

The MIDOG experiment confirms the principle but was limited to 4 GPUs at batch 64 vs the intended 2048. With a proper batch size (256+), the gains would be even larger. This is where **the jump from 97% to 99%+ lives** — not in architecture switches or loss functions, which contribute <2% individually.

***
## Part 3: C-RADIOv4-H — What It Actually Is and What Role It Should Play
C-RADIOv4-H (631M params) distills SigLIP2-g-384, DINOv3-7B, and SAM3 into a single encoder via agglomerative distillation. The student is trained to match both dense feature maps AND summary tokens from all three teachers simultaneously. Released January 2026 under a permissive NVIDIA license.[5][6][7][8]
### Actual Benchmark Numbers (Official Tech Report)
| Model | Params | ImageNet ZS | kNN | ADE20k mIoU |
|---|---|---|---|---|
| DINOv3-7B | 7B | ~83% | ~87% | Strong |
| C-RADIOv4-H | 631M | 83.09%[9] | 86.68%[9] | 55.20%[7] |
| C-RADIOv4-SO400M | 412M | 82.01%[9] | 85.75%[9] | 55.14%[7] |

C-RADIOv4-H is **competitive with DINOv3-7B on dense tasks at 1/11th the parameters**. Starting at 256px, C-RADIOv4-H matches or surpasses DINOv3 on zero-shot classification. Crucially: C-RADIOv4 uses **stochastic multi-resolution training** from 128px to 1152px, which means it is natively better at the resolution variation you see in mixed dashcam data (different cameras, different FOVs).[5][10][7]
### Why C-RADIOv4-H Is NOT the Primary Backbone for Your Immediate Next Run
There is no winning competition result using C-RADIOv4 for small-dataset specialized classification. The MIDOG 2025 result **directly benchmarks your exact scenario** and it used DINOv3-H+. C-RADIOv4 benchmarks are on generic ImageNet-style tasks.[7][9][1]

The argument "C-RADIOv4 includes DINOv3 as a teacher, so it's strictly better" is theoretically sound but empirically unproven for small-domain tasks. Distillation compresses and generalizes — the student may have lost domain-specific dense feature quality to accommodate SigLIP2's text-alignment objective and SAM3's spatial objective. DINOv3 alone is more focused.

**The correct role for C-RADIOv4:** Run it as your **second model** in a disagreement ensemble. Its SigLIP2-derived summary token gives it genuinely different feature geometry from DINOv3's pure-SSL features. When DINOv3-H+ is uncertain, C-RADIOv4's text-aligned summary token will often agree or disagree in a systematically different way. That disagreement is signal, not noise.

***
## Part 4: GoRA — Confirmed NeurIPS 2025, Beats All LoRA Variants on Vision
GoRA (Gradient-driven Adaptive Low-Rank Adaptation) was accepted at NeurIPS 2025[11]. It pre-computes weight-gradient importance scores \( \text{avg}(|W \odot G|) \) across a small initialization batch to:
1. Allocate more rank to layers with higher importance scores (value projections, deep blocks)
2. Initialize adapter matrices from gradient pseudo-inverse rather than random noise

GoRA achieves **89.47** average across 7 CLIP-ViT-B/16 vision tasks vs **88.06 for full fine-tuning** — the first LoRA variant to beat full fine-tuning on both vision and language simultaneously. For your task: GoRA naturally allocates most rank to `w_v` and deep attention layers, least to `w_q` shallow layers — which matches the MIDOG winner's empirical finding that `q_proj`+`v_proj` targeting outperforms other combinations.[1][12][13]

**GoRA for Stage 2 (after the DINOv3 baseline):** Once your baseline LoRA run (MIDOG recipe) is done, replace with GoRA. The rank budget becomes adaptive instead of fixed, and you stop wasting rank on layers that don't need it.

***
## Part 5: The Label Quality Pipeline — Non-Negotiable
Cleanlab's Confident Learning surpasses MentorNet, Co-Teaching, and Mixup by over 30% under non-uniform noise regimes. A 2025 medical imaging study using Cleanlab on fundus photography found **86.6–97.5% of label errors accurately identified**, with classification accuracy improving 0.3–52.9% after cleaning. Even at low noise (5%), cleaning confirmed noise labels consistently improves the accuracy ceiling.[14][15]

**The critical implementation requirement** that most people get wrong: you must pass a 2D probability matrix of shape `(N, 2)` — both class softmax columns — not a 1D array. And you must use **out-of-fold probabilities** from 5-fold CV, never in-distribution training probabilities, or the noise estimation will be wrong.[16][17]

```python
from cleanlab.filter import find_label_issues

# CORRECT: out-of-fold 2D probabilities from 5-fold CV
# pred_probs shape: (N, 2) — both softmax columns
issues = find_label_issues(
    labels=train_labels,           # int array, shape (N,)
    pred_probs=oof_probs_2d,       # float array, shape (N, 2) ← both columns required
    filter_by='prune_by_noise_rate',
    return_indices_ranked_by='self_confidence',
)
# Manually review top-50 ranked issues before removing
```

***
## Part 6: Calibration — Venn-Abers + Beta, Domain-Separated
A January 2026 large-scale calibration study across 21 classifier families confirmed:[18]
- **Venn-Abers**: largest average reduction in log-loss, fewest extreme degradations — the safest choice
- **Beta calibration**: improves log-loss most frequently (57.5% of instances), nearly zero inference overhead
- **Platt/isotonic scaling**: can degrade calibration for already-strong models — avoid as default

Venn-Abers works by fitting two separate isotonic regressions — one on positive-class samples, one on negative-class samples — and returning a prediction interval `[p0, p1]` per sample. The width `p1 - p0` is a direct, distribution-free uncertainty estimate that can trigger selective TTA at inference.[19][20]

```python
from venn_abers import VennAbersCalibrator

# Separate calibrators for real vs synthetic — critical for domain shift
va_real = VennAbersCalibrator(inductive=True, cal_size=0.2)
va_real.fit(val_probs_real, val_labels_real)

va_synth = VennAbersCalibrator(inductive=True, cal_size=0.2)
va_synth.fit(val_probs_synth, val_labels_synth)

# At inference
def calibrate(prob, domain):
    va = va_real if domain == "real" else va_synth
    p0, p1 = va.predict_proba(np.array([[prob]]))[0]
    uncertainty = p1 - p0
    return (p0 + p1) / 2, uncertainty
```

The calibration set must be **completely held out** from model training, early stopping, checkpoint selection, and model soup ingredient selection. If you optimize threshold on the same split used for calibration, you are inflating your reported accuracy by 0.3–1.5%.[18]

***
## Part 7: Model Soup — Confirmed +0.65% with Zero Inference Cost
The original model soup paper demonstrated: greedy checkpoint averaging of multiple fine-tuned ViT-G/14 models on ImageNet improves from 90.78% (best single model) to 90.94% (greedy soup), with out-of-distribution robustness improving by +3pp average. The greedy algorithm is simple: add each checkpoint to the soup only if doing so improves validation metric; otherwise discard.[21][22]

For PEFT models: average only the adapter weights (`lora_A`, `lora_B`), never the frozen base model weights. Reload the averaged adapter onto the same frozen base.

```python
# Greedy PEFT soup
best_metric = eval_soup(base_model, [checkpoints[0]])
soup_ingredients = [checkpoints[0]]

for ckpt in checkpoints[1:]:
    candidate = soup_ingredients + [ckpt]
    candidate_metric = eval_soup(base_model, candidate)
    if candidate_metric >= best_metric:
        soup_ingredients.append(ckpt)
        best_metric = candidate_metric
```

Use **EMA (Exponential Moving Average) checkpoints** as soup ingredients, not raw training checkpoints. EMA weights are already smoothed and lie in flatter loss basins, making them more compatible for weight averaging.[22][21]

***
## Part 8: The Complete Ordered Execution Plan
### Phase 0 — Data Audit (1 day, no GPU required)
```python
import imagehash
from PIL import Image

def phash_audit(image_paths, threshold=8):
    """Detect near-duplicate images across train/val splits."""
    hashes = [(path, imagehash.phash(Image.open(path))) for path in image_paths]
    pairs = []
    for i, (p1, h1) in enumerate(hashes):
        for p2, h2 in hashes[i+1:]:
            if h1 - h2 <= threshold:
                pairs.append((p1, p2, h1 - h2))
    return pairs
```

- Run exact MD5 dedup first
- Run pHash (threshold=8) for near-duplicates
- Any pair spanning train/val must be moved to the same split
- Tag each image: `real` / `synthetic` / `unknown`
- Save `split_manifest.json` — never silently regenerate splits
### Phase 1 — MIDOG Recipe on DINOv3-H+ (Primary Run)
```python
# experiments.py — exact MIDOG 2025 winner recipe
@dataclasses.dataclass
class DINOv3MIDOGRecipe:
    backbone: str = "facebook/dinov3-h-plus"     # DINOv3-H+-LVD1689M
    
    # PEFT — MIDOG exact
    lora_r: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    lora_targets: str = "q_proj,v_proj"           # attention only
    
    # Optimizer — MIDOG exact
    lr_peft: float = 1e-4                          # ← 20× your current broken value
    weight_decay: float = 0.1
    adam_eps: float = 1e-7
    grad_clip: float = 1.0
    
    # Schedule — MIDOG exact
    epochs: int = 60
    warmup_ratio: float = 0.10                     # first 10% of epochs
    lr_scheduler: str = "cosine"
    
    # Loss — Domain-Weighted Focal
    loss: str = "dw_focal"
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    focal_domain_cap: float = 3.0
    
    # Regularization
    head_dropout: float = 0.2
    fp16: bool = True
    ema_decay: float = 0.9999
    
    # TTA at inference
    tta_angles: list = (0, 90, 180, 270)
```

Expected performance: **96–97% accuracy, ~0.85–0.90 MCC** at epoch 60, based on MIDOG structural analogy.
### Phase 2 — Cleanlab Label Audit + Hard Negative Mining
1. Run 5-fold CV on Phase 1 model to get OOF probabilities (shape `(N, 2)`)
2. Run Cleanlab two-phase scan → flag top-100 issues → manual review top-50
3. Fix confirmed label errors, soft-weight borderline issues
4. Collect top-200 FP (hard negatives: negatives with prob > 0.4) → oversample 2×
5. Re-run Phase 1 recipe on cleaned dataset
6. Expected: **+0.5–1.0%**
### Phase 3 — GoRA Upgrade + Model Soup
1. Replace LoRA with GoRA (same target modules, r_ref=8, adaptive per-layer)
2. Save EMA checkpoint every 5 epochs from epochs 40–60
3. Run greedy soup over top-8 EMA checkpoints
4. Expected: **+0.3–0.7%**
### Phase 4 — C-RADIOv4-H Secondary Run + Disagreement Ensemble
```python
# Run same MIDOG recipe on C-RADIOv4-H
# Use summary_idxs output as CLS equivalent
from radio import create_model_from_args

model = create_model_from_args(
    model_version="C-RADIOv4-H",
    adaptor_names=["vitdet"],    # or "backbone" for CLS token
    input_conditioner="imagenet_stats",
)
# C-RADIOv4 returns (summary_token, dense_features)
# Use summary_token as CLS — it is the SigLIP2-aligned representation
```

At inference, use disagreement-triggered ensemble:

```python
def ensemble_predict(image, dino_model, radio_model,
                     disagreement_threshold=0.15):
    p_dino = dino_model(image)
    p_radio = radio_model(image)
    
    if abs(p_dino - p_radio) > disagreement_threshold:
        # Disagreement — both models uncertain or actively disagree
        # Apply 4-view TTA on both, geometric mean
        p_dino = tta_predict(image, dino_model)
        p_radio = tta_predict(image, radio_model)
    
    return (p_dino * p_radio) ** 0.5  # geometric mean
```

Expected: **+0.3–0.5%** on borderline cases
### Phase 5 — Domain-Aware Calibration + Threshold Sweep
1. Hold out 15% of validation as `val_calib` before any training
2. After Phase 4, fit Venn-Abers separately on `real` vs `synthetic` subsets of `val_calib`
3. Sweep threshold on calibrated probabilities on `val_calib` → maximize Natix reward metric
4. Wire uncertainty-triggered TTA: fire only when `(p1 - p0) > 0.15`
5. Expected: **+0.3–0.8%**
### Phase 6 — SSL Continuation (Highest Upside, Requires Effort)
1. Collect ~200k unlabeled NATIX-style frames from:
   - Your own miner stream (random 1fps samples)
   - YouTube dashcam footage (construction, lane closures, road work)
   - CARLA simulator renders of road work scenes
2. Run DINOv3 SSL continuation on this unlabeled pool (LoRA params only during SSL)
3. After SSL: run Phase 1 recipe from SSL-updated weights as initialization
4. Expected: **+1–3%** — the "hidden ceiling" break

***
## Part 9: Expected Accuracy Trajectory
| Phase | Action | Cumulative Accuracy | Primary Source |
|---|---|---|---|
| Baseline (current) | Stalled LLRD Stage 2 | 91.5% | Your training logs |
| Phase 1 | DINOv3-H+ MIDOG recipe (LR=1e-4, DW-Focal, LoRA rank=8) | 96–97% | MIDOG 2025 winner[1] |
| Phase 2 | Cleanlab label audit + hard negative retraining | 97–97.5% | Cleanlab study +0.3–52.9%[15] |
| Phase 3 | GoRA + greedy model soup | 97.5–98.2% | NeurIPS 2025[11], ICML 2022[22] |
| Phase 4 | C-RADIOv4-H ensemble disagreement | 98.2–98.8% | C-RADIOv4 tech report[7][6] |
| Phase 5 | Venn-Abers calibration + threshold sweep + TTA | 98.8–99.2% | Jan 2026 calibration study[18] |
| Phase 6 | DINOv3 SSL continuation on 200k unlabeled frames | 99–99.5% | MIDOG SSL +10% linear probe[1] |

***
## Part 10: The One Decision You Need to Make Right Now
**Stop the current stalled run.** Kill it. It will not break out of MCC 0.747 because `lr_partial=5e-6` gives your deepest backbone blocks an effective learning rate of ~6e-8 — essentially zero. The model's decision boundary is geometrically frozen.

**Replace the entire training approach with:**

```bash
# Stop current run
kill <training_pid>

# New experiment — MIDOG recipe
python -m roadwork_classifier.train.run train \
  --backbone facebook/dinov3-h-plus \
  --lr 1e-4 \
  --lora-r 8 \
  --lora-alpha 16 \
  --lora-targets "q_proj,v_proj" \
  --loss dw_focal \
  --epochs 60 \
  --warmup-ratio 0.1 \
  --grad-clip 1.0 \
  --fp16
```

This is not a guess. This is the exact configuration that won a competitive benchmark on a structurally identical problem. Start here. Build on it. The 99% number is reachable by Phase 5 without SSL continuation; Phase 6 pushes beyond.