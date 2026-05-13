# BitMind SN34 Discriminator Plan V2 Complete

## V3 Upgrade Note
This file was upgraded after reviewing `docs/whatismiss.md`.
The first version was strategically correct but not implementation-grade enough.
This version keeps the original direction and adds concrete build artifacts, exact scripts, exact configs, exact commands, precise data handling, model gates, and operational automation.
The plan now treats the miner as a 2026 production ML system, not only a training idea.
The most important additions are:
1. LoRA-first DINOv3 adaptation for the first competitive model.
2. A frozen-backbone and linear-probe baseline before expensive tuning.
3. Brier-aware training and calibration because SN34 score heavily rewards calibration.
4. A structured 4-level distortion curriculum instead of generic augmentation.
5. HEDGE-style multi-route ensemble as the V2/V3 target.
6. A model registry, data registry, and benchmark registry.
7. On-chain and `gascli d perf` monitoring after push.
8. A real Day 1 to Day 30 execution schedule with file-level tasks.
9. A concrete data acquisition plan covering GASBench public config sources.
10. A strict push/no-push decision system.

## V3 Research Update
The 2026 image-forensics research direction supports DINOv3 as the main image backbone.
The April 2026 paper "DINOv3 Beats Specialized Detectors" reports DINOv3 with LoRA adaptation as a strong baseline for image forensics and says LoRA outperformed full fine-tuning across tested backbone scales in that setup.
That paper is localization-focused, not exactly SN34 binary classification, so use it as strong guidance rather than proof that LoRA always wins on SN34.
The November 2025 paper "Rethinking Cross-Generator Image Forgery Detection through DINOv3" supports the value of frozen DINOv3 representations and small linear probes for cross-generator generalization.
The NTIRE 2026 challenge report supports multi-DINOv3, high-resolution, distortion-robust ensembles for robust AI-generated image detection.
The HEDGE 2026 paper supports structured heterogeneity: staged DINOv3 route, high-resolution route, and MetaCLIP2 route with logit fusion.
For this project, the practical conclusion is:
Start with frozen DINOv3 + linear probe.
Then move to DINOv3 + LoRA.
Then add a second DINOv3 robustness/high-resolution expert.
Then optionally add a heterogeneous CLIP/MetaCLIP branch if runtime allows.
Do not start with full fine-tuning unless LoRA and partial tuning fail.
Do not start with a giant 7B model unless you can afford the training and benchmark runtime.
Use DINOv3-Large as the realistic first serious model.
Use DINOv3-Huge or 7B only as later rented-GPU experiments.

## V3 Specific System Architecture
The project should be built as a model factory with six subsystems.
Subsystem 1 is data acquisition.
Subsystem 2 is manifest and deduplication.
Subsystem 3 is training.
Subsystem 4 is calibration and evaluation.
Subsystem 5 is packaging and submission.
Subsystem 6 is monitoring and weekly refresh.
Every subsystem should write artifacts to disk.
Every artifact should be versioned.
Every model should be reproducible from configs and manifests.
Every benchmark result should point back to the model package and data manifest.
No manual one-off notebook should be required for a normal retrain cycle.

## V3 Exact Project Tree
Create the project tree below.
Use this tree before training the first serious model.

```text
sn34_discriminator/
├── README.md
├── pyproject.toml
├── .env.example
├── configs/
│   ├── data/
│   │   ├── image_tier0_gasstation.yaml
│   │   ├── image_tier1_core.yaml
│   │   ├── image_tier2_broad.yaml
│   │   ├── video_tier1_core.yaml
│   │   └── audio_tier1_core.yaml
│   ├── train/
│   │   ├── image_v0_tiny.yaml
│   │   ├── image_v1_frozen_probe.yaml
│   │   ├── image_v15_dinov3_lora.yaml
│   │   ├── image_v2_two_expert.yaml
│   │   └── image_v3_hedge_route.yaml
│   ├── model/
│   │   ├── package_image_288.yaml
│   │   ├── package_image_448.yaml
│   │   └── package_video_16f.yaml
│   └── benchmark/
│       ├── gasbench_debug.yaml
│       ├── gasbench_small.yaml
│       ├── gasbench_full.yaml
│       └── gasbench_gasstation_only.yaml
├── src/
│   ├── sn34disc/
│   │   ├── __init__.py
│   │   ├── data/
│   │   │   ├── build_manifest.py
│   │   │   ├── download_hf.py
│   │   │   ├── dedupe_images.py
│   │   │   ├── sample_balanced.py
│   │   │   └── transforms.py
│   │   ├── models/
│   │   │   ├── dinov3_binary.py
│   │   │   ├── dinov3_lora.py
│   │   │   ├── two_expert_image.py
│   │   │   ├── hedge_image.py
│   │   │   └── calibrator.py
│   │   ├── training/
│   │   │   ├── train_image.py
│   │   │   ├── losses.py
│   │   │   ├── metrics.py
│   │   │   ├── validate.py
│   │   │   └── hard_negative_mining.py
│   │   ├── packaging/
│   │   │   ├── export_safetensors.py
│   │   │   ├── render_model_py.py
│   │   │   ├── render_model_config.py
│   │   │   └── zip_package.py
│   │   ├── benchmark/
│   │   │   ├── run_gasbench.py
│   │   │   ├── parse_results.py
│   │   │   └── compare_runs.py
│   │   └── monitoring/
│   │       ├── gascli_perf.py
│   │       ├── metagraph_snapshot.py
│   │       └── weekly_report.py
├── scripts/
│   ├── 00_setup_env.sh
│   ├── 01_make_dirs.sh
│   ├── 02_build_image_manifest.sh
│   ├── 03_train_image_v1.sh
│   ├── 04_calibrate_image.sh
│   ├── 05_package_image.sh
│   ├── 06_gasbench_image.sh
│   ├── 07_push_image.sh
│   └── 08_weekly_refresh.sh
├── packages/
│   ├── image_detector_v0/
│   ├── image_detector_v1/
│   └── image_detector_v2/
├── artifacts/
│   ├── manifests/
│   ├── checkpoints/
│   ├── calibration/
│   ├── packages/
│   ├── benchmarks/
│   ├── reports/
│   └── registry/
└── docs/
    ├── model_cards/
    ├── data_cards/
    └── runbooks/
```

## V3 Environment Variables
Create `.env.example`.
It should define `SN34_ROOT=/home/sina/projects/BitMind_discriminator`.
It should define `BITMIND_REPO=/home/sina/projects/BitMind_discriminator/bitmind-subnet`.
It should define `GASBENCH_REPO=/home/sina/projects/BitMind_discriminator/gasbench`.
It should define `PROJECT_ROOT=/home/sina/projects/BitMind_discriminator/sn34_discriminator`.
It should define `DATA_ROOT=/data/sn34`.
It should define `HF_HOME=/data/sn34/hf_cache`.
It should define `HF_DATASETS_CACHE=/data/sn34/hf_cache/datasets`.
It should define `HUGGINGFACE_HUB_CACHE=/data/sn34/hf_cache/hub`.
It should define `GASBENCH_CACHE=/data/sn34/gasbench_cache`.
It should define `WALLET_NAME=`.
It should define `WALLET_HOTKEY=`.
It should define `NETUID=34`.
It should define `CHAIN_ENDPOINT=finney`.
Do not commit real wallet secrets.
Do not commit Hugging Face tokens.
Load secrets from local environment only.

## V3 Day 1 Deliverables
Day 1 deliverable 1 is a working BitMind CLI.
Day 1 deliverable 2 is a working GASBench CLI.
Day 1 deliverable 3 is a valid V0 Safetensors image package.
Day 1 deliverable 4 is a successful `gasbench --debug` run.
Day 1 deliverable 5 is a written environment report.
No training should start until V0 package mechanics work.

## V3 Day 1 Commands
Run `cd /home/sina/projects/BitMind_discriminator/bitmind-subnet`.
Run `./install.sh --no-system-deps`.
Run `source .venv/bin/activate`.
Run `gascli --help`.
Run `gascli d push --help`.
Run `gascli d perf --help`.
Run `cd /home/sina/projects/BitMind_discriminator/gasbench`.
Run `pip install -e .`.
Run `gasbench --help`.
Run `gasbench run --help`.
Run `cd /home/sina/projects/BitMind_discriminator`.
Run `mkdir -p sn34_discriminator`.
Run the future script `scripts/01_make_dirs.sh`.
Create V0 package under `sn34_discriminator/packages/image_detector_v0`.
Run `gasbench run --image-model sn34_discriminator/packages/image_detector_v0 --debug --cache-dir /data/sn34/gasbench_cache --results-dir sn34_discriminator/artifacts/benchmarks`.

## V3 V0 Package Specification
V0 exists only to validate packaging.
V0 should be a tiny CNN.
V0 should not be pushed.
V0 should be fast.
V0 should use `model_config.yaml`.
V0 should use `model.py`.
V0 should use `model.safetensors`.
V0 should output `[B, 2]` logits.
V0 should normalize `uint8` input internally.
V0 should define `load_model(weights_path, num_classes=2)`.
V0 should have no blocked imports.
V0 should use only `torch`, `torch.nn`, and `safetensors.torch`.
V0 should pass `gasbench --debug`.

## V3 Day 2 Deliverables
Day 2 deliverable 1 is an image dataset manifest.
Day 2 deliverable 2 is a small curated train split.
Day 2 deliverable 3 is a small curated validation split.
Day 2 deliverable 4 is a frozen DINOv3 feature baseline or linear probe plan.
Day 2 deliverable 5 is local metric code matching SN34 formula.
Do not train LoRA until the manifest and metrics are correct.

## V3 Data Manifest Schema
Every row in the image manifest must include `sample_id`.
Every row must include `local_path` or resolvable remote reference.
Every row must include `dataset_name`.
Every row must include `dataset_repo`.
Every row must include `source_format`.
Every row must include `media_type_original`.
Every row must include `label_binary`.
Every row must include `split`.
Every row must include `sha256` if file is local.
Every row should include `phash` for images.
Every row should include `width`.
Every row should include `height`.
Every row should include `file_size_bytes`.
Every row should include `hf_revision` if known.
Every row should include `gasstation_iso_week` if available.
Every row should include `generator_hotkey` if available.
Every row should include `generator_model` if available.
Every row should include `created_at` if available.
Every row should include `license_note` if available.

## V3 Data Manifest Example
Use Parquet as the primary manifest format.
Use CSV only for inspection.
Use JSONL only for streaming logs.

```text
sample_id: image::gasstation-generated-images::000000123
local_path: /data/sn34/raw/image/gasstation/gs-images-v3/...
dataset_name: gasstation-generated-images
dataset_repo: gasstation/gs-images-v3
source_format: parquet
media_type_original: synthetic
label_binary: 1
split: train
sha256: ...
phash: ...
width: 1024
height: 1024
hf_revision: ...
gasstation_iso_week: 2026-W17
generator_hotkey: ...
generator_model: ...
```

## V3 Day 2 Data Pull Order
First pull `gasstation/gs-images-v3`.
Second pull `nlphuji/flickr30k`.
Third pull `bitmind/Dalle-3-1M`.
Fourth pull `bitmind/JourneyDB`.
Fifth pull `bitmind/face-swap`.
Sixth pull `bitmind/bm-eidon-image`.
Seventh pull `drawthingsai/megalith-10m`.
Eighth pull `bitmind/GenImage_MidJourney`.
Ninth pull `bitmind/klingai-images`.
Tenth pull `bitmind/ideogram-27k`.
Stop after enough data for first training run.
Do not wait for all 104 image datasets to download before training.
Build the pipeline with a small but diverse set first.

## V3 Initial Image Dataset Caps
For V1, cap `gasstation/gs-images-v3` at 50000 samples.
For V1, cap real data at 50000 samples.
For V1, cap non-GAS synthetic data at 50000 samples.
For V1, cap semisynthetic data at 10000 to 25000 samples if available.
For V1, validation should have at least 5000 samples.
For V1, validation should include at least 1000 GAS-Station samples.
For V1, validation should include at least 1000 real samples.
For V1, validation should include at least 1000 non-GAS synthetic samples.
For V1, validation should include semisynthetic if available.
Increase caps only after V1 trains correctly.

## V3 Day 3 Deliverables
Day 3 deliverable 1 is a frozen DINOv3 baseline.
Day 3 deliverable 2 is local validation metrics.
Day 3 deliverable 3 is one checkpoint.
Day 3 deliverable 4 is a model card draft.
Day 3 deliverable 5 is a failure report.
This model may be weak.
The purpose is to prove DINOv3 features and metrics.

## V3 Frozen DINOv3 Baseline
Freeze the DINOv3 backbone.
Train only a binary linear or MLP head.
Use pooled features from CLS and/or patch-average tokens.
Use binary cross entropy or cross entropy.
Use balanced sampler.
Use moderate augmentation only.
Train for 1 to 3 epochs.
Save checkpoint.
Evaluate on validation splits.
Compute MCC.
Compute Brier.
Compute SN34 approximation.
Compute per-dataset accuracy.
Use this as V1.0 baseline.

## V3 Day 4 Deliverables
Day 4 deliverable 1 is DINOv3 + LoRA training.
Day 4 deliverable 2 is Brier-aware loss.
Day 4 deliverable 3 is robust validation.
Day 4 deliverable 4 is hard-negative mining output.
Day 4 deliverable 5 is V1.5 candidate checkpoint.

## V3 LoRA Strategy
Use LoRA for the first competitive DINOv3 adaptation.
Use frozen base weights.
Train LoRA adapters and the classification head.
Start with LoRA rank 16 or 32.
Start with LoRA alpha 32 or 64.
Apply LoRA to attention projection layers first.
Do not LoRA every layer until runtime and memory are understood.
Save adapter weights in a way that can be merged for packaging.
For final package simplicity, prefer merged weights if feasible.
If using PEFT in training, confirm submitted `model.py` can load without forbidden or unavailable behavior.
Avoid relying on training-only PEFT code in the submitted package unless allowed and tested.

## V3 Brier-Aware Loss
Use cross entropy as the base loss.
Add focal loss if easy examples dominate.
Add Brier loss on softmax probability for synthetic class.
Use total loss `loss = ce + lambda_brier * brier + lambda_focal * focal_optional`.
Start with `lambda_brier = 0.25`.
Increase to `0.5` if calibration is poor.
Do not over-optimize Brier at the expense of MCC.
Use validation SN34 score for checkpoint selection.
Use temperature scaling after training regardless of Brier-aware loss.

## V3 Local SN34 Metric
Convert logits to probabilities with softmax.
Use probability of class 1 as synthetic probability.
Compute binary predictions using argmax.
Compute MCC on labels and predictions.
Compute Brier as mean squared error between synthetic probability and binary label.
Normalize MCC as `((MCC + 1) / 2) ** 1.2`.
Normalize Brier as `max(0, (0.25 - Brier) / 0.25) ** 1.8`.
Compute `sn34 = sqrt(mcc_norm * brier_norm)`.
Report this at every validation epoch.
Select checkpoints by this metric, not only accuracy.

## V3 Day 5 Deliverables
Day 5 deliverable 1 is the 4-level distortion curriculum.
Day 5 deliverable 2 is V1.6 robustness-trained checkpoint.
Day 5 deliverable 3 is a calibration temperature.
Day 5 deliverable 4 is a calibrated package directory.
Day 5 deliverable 5 is a local benchmark debug result.

## V3 4-Level Distortion Curriculum
Level 0 is clean image.
Level 1 is one light distortion.
Level 2 is one to three moderate distortions.
Level 3 is three to six mixed distortions.
Level 4 is fixed heavy realistic distortions.
Light distortions include JPEG quality 75 to 95.
Light distortions include mild resize.
Light distortions include tiny Gaussian noise.
Moderate distortions include JPEG quality 45 to 85.
Moderate distortions include blur sigma 0.5 to 1.5.
Moderate distortions include random resized crop.
Moderate distortions include downscale-upscale.
Heavy distortions include JPEG quality 25 to 60.
Heavy distortions include blur sigma 1.0 to 3.0.
Heavy distortions include stronger downscale-upscale.
Heavy distortions include color and brightness shifts.
Heavy distortions include crop plus recompression.
Do not use unrealistic corruptions that destroy useful signal.
Expert A trains on Levels 0 through 3.
Expert B trains on Levels 1 through 4.
High-resolution expert trains more on Levels 2 through 4.

## V3 Day 6 Deliverables
Day 6 deliverable 1 is `gasbench --debug` pass.
Day 6 deliverable 2 is `gasbench --small` pass.
Day 6 deliverable 3 is `gasbench --gasstation-only` result.
Day 6 deliverable 4 is `gasbench --full` result if time allows.
Day 6 deliverable 5 is a per-dataset failure table.
Day 6 deliverable 6 is a push decision.

## V3 Gasbench Result Parser
Parse `results.json`.
Parse `records.parquet`.
Extract overall score.
Extract accuracy.
Extract MCC.
Extract Brier.
Extract SN34.
Extract average inference time.
Extract p95 inference time.
Extract per-dataset accuracy.
Extract per-source accuracy.
Extract skipped samples.
Extract errors.
Export `failure_cases.parquet`.
Export `per_dataset_failures.csv`.
Export `score_summary.md`.

## V3 Day 7 Deliverables
Day 7 deliverable 1 is final package ZIP.
Day 7 deliverable 2 is a final preflight benchmark.
Day 7 deliverable 3 is a recorded package hash.
Day 7 deliverable 4 is a push script.
Day 7 deliverable 5 is a monitoring script.
Day 7 deliverable 6 is a go/no-go decision.
Push only on go.

## V3 Preflight Script Behavior
Script name should be `scripts/preflight_image.sh`.
It should verify package directory exists.
It should verify `model_config.yaml` exists.
It should verify `model.py` exists.
It should verify `.safetensors` exists.
It should run `gasbench --debug`.
It should run `gasbench --small`.
It should check `results.json`.
It should fail if benchmark failed.
It should fail if small accuracy is below threshold.
It should fail if Brier is unacceptable.
It should zip the package.
It should compute SHA256 of ZIP.
It should write an artifact registry row.
It should print the exact push command.
It should not push automatically unless `--push` is explicitly passed.

## V3 On-Chain And Network Monitoring
Use `gascli d perf` as the primary performance source.
Record active benchmark run IDs.
Record status values.
Record modality.
Record vertical.
Record SN34 score.
Record MCC.
Record Brier.
Record start time.
Record time since start.
Use Bittensor metagraph snapshots for UID and registration state.
Use Taostats manually or via API only if available and allowed.
Do not overcomplicate on-chain analytics before first push.
After first push, monitor daily.
After every new round, monitor score changes.

## V3 Push Automation Rules
Never push from a training script.
Never push an unregistered artifact.
Never push a model without benchmark records.
Never push if package hash is missing.
Never push if local result is worse than deployed result.
Never push if only accuracy improved but SN34 worsened.
Never push if Brier regressed materially.
Push manually after preflight.
Automate everything before push.
Keep the final push human-approved.

## V3 V2 Two-Expert Build Plan
Expert A is V1.5 LoRA DINOv3-Large at 288.
Expert B is DINOv3-Large at 448 if GPU allows.
Expert B can also be 384 if 448 is too slow.
Expert B trains on harder distortions.
Expert B overweights semisynthetic and GAS-Station.
Both experts output binary logits.
Fusion is weighted logit average.
Initial weights are A `0.55`, B `0.45`.
Tune weights on validation.
Apply temperature scaling after fusion.
Package as one model.
Benchmark runtime before pushing.

## V3 V3 HEDGE-Style Build Plan
Route A is staged DINOv3 detector.
Route A starts from V1.5.
Route A gets data expansion.
Route A gets augmentation escalation.
Route B is high-resolution DINOv3.
Route B focuses on fine-grained artifacts.
Route C is heterogeneous CLIP or MetaCLIP branch.
Route C is added only if package/runtime allows.
Fusion is logit-space weighted average.
Optional gate suppresses outlier branch logits.
Optional gate corrects majority-dominated fusion errors.
This is not a Day 1 system.
This is the month 2 target.

## V3 Data Registry
Create `artifacts/registry/data_registry.parquet`.
Each row should represent a dataset ingestion event.
Record dataset repo.
Record dataset name.
Record modality.
Record media type.
Record source format.
Record HF revision.
Record local path.
Record sample count.
Record downloaded bytes.
Record ingestion time.
Record manifest path.
Record notes.
Never rely on memory for what data was used.

## V3 Model Registry
Create `artifacts/registry/model_registry.jsonl`.
Each row should represent one trained model.
Record model ID.
Record parent model ID.
Record architecture.
Record backbone.
Record resolution.
Record training config path.
Record data manifest path.
Record checkpoint path.
Record calibration path.
Record package path.
Record package hash.
Record local validation metrics.
Record GASBench metrics.
Record push status.
Record network run ID if available.

## V3 Benchmark Registry
Create `artifacts/registry/benchmark_registry.jsonl`.
Each row should represent one benchmark run.
Record run ID.
Record model ID.
Record package path.
Record gasbench mode.
Record command.
Record result directory.
Record started time.
Record finished time.
Record status.
Record accuracy.
Record MCC.
Record Brier.
Record SN34.
Record average inference time.
Record p95 inference time.

## V3 Exact Go/No-Go Thresholds
For V0, go means debug completes.
For V1 internal, go means validation SN34 beats random baseline clearly.
For V1 package, go means debug completes and small completes.
For first push, go means small accuracy is above entrance threshold and Brier is materially better than random.
For competitive push, go means full SN34 improves over previous package.
For weekly push, go means new full or targeted score improves without major Brier regression.
No-go if package fails static requirements.
No-go if inference times are extreme.
No-go if semisynthetic false negatives explode.
No-go if real false positives explode.

## V3 Concrete Week 1 Schedule
Day 1 morning: install and validate CLIs.
Day 1 afternoon: build V0 package.
Day 1 evening: run GASBench debug on V0.
Day 2 morning: build data directories and env file.
Day 2 afternoon: create image manifest builder.
Day 2 evening: ingest small Tier 0 and Tier 1 image data.
Day 3 morning: implement local metrics.
Day 3 afternoon: train frozen DINOv3 probe.
Day 3 evening: validate and write failure report.
Day 4 morning: implement LoRA model.
Day 4 afternoon: train V1.5.
Day 4 evening: run validation and hard negative mining.
Day 5 morning: implement 4-level augmentations.
Day 5 afternoon: train robustness LoRA.
Day 5 evening: temperature-scale and package.
Day 6 morning: run GASBench debug.
Day 6 afternoon: run GASBench small.
Day 6 evening: parse results.
Day 7 morning: run GAS-only or full.
Day 7 afternoon: package final candidate.
Day 7 evening: decide push or hold.

## V3 Concrete Week 2 Schedule
Day 8: fix worst per-dataset failure.
Day 9: expand data with more real domains.
Day 10: expand data with more synthetic generators.
Day 11: retrain LoRA with hard negatives.
Day 12: calibrate and benchmark.
Day 13: package V1.6.
Day 14: push if gates pass.
If V1.6 does not beat V1.5 locally, do not push.

## V3 Concrete Week 3 Schedule
Day 15: start Expert B high-resolution route.
Day 16: train Expert B on hard distortion.
Day 17: validate Expert B separately.
Day 18: implement two-expert package.
Day 19: tune fusion weights.
Day 20: calibrate fused model.
Day 21: GASBench full and decision.

## V3 Concrete Week 4 Schedule
Day 22: monitor network result.
Day 23: pull fresh GAS-Station data.
Day 24: run hard-negative mining from latest local benchmark.
Day 25: retrain best route.
Day 26: benchmark.
Day 27: push if improved.
Day 28: begin video baseline only if image workflow is stable.
Day 29: document all model cards.
Day 30: review economics and next target.

## V3 Specific Data Cards To Write
Write a data card for `gasstation/gs-images-v3`.
Write a data card for core real datasets.
Write a data card for core synthetic datasets.
Write a data card for semisynthetic datasets.
Each data card should list dataset path.
Each data card should list media type.
Each data card should list sample count used.
Each data card should list filtering rules.
Each data card should list known risks.
Each data card should list split policy.
Each data card should list license concerns if known.

## V3 Specific Model Cards To Write
Write a model card for V0.
Write a model card for V1 frozen probe.
Write a model card for V1.5 LoRA.
Write a model card for V2 two-expert.
Each model card should list architecture.
Each model card should list training data manifest.
Each model card should list training config.
Each model card should list validation metrics.
Each model card should list GASBench metrics.
Each model card should list calibration method.
Each model card should list package hash.
Each model card should list push status.

## V3 Risk Register
Risk: LoRA research may not transfer perfectly from localization to SN34 binary classification.
Mitigation: compare frozen probe, LoRA, and partial fine-tune on same validation.
Risk: DINOv3 implementation may not package cleanly in GASBench sandbox.
Mitigation: test packaging before long training.
Risk: two-expert model may be too slow.
Mitigation: benchmark V2 debug before full.
Risk: high resolution may exceed memory.
Mitigation: use 384 before 448 or 512.
Risk: Brier improves while MCC drops.
Mitigation: select by SN34, not Brier alone.
Risk: public benchmark overfit.
Mitigation: keep internal holdouts and GAS recent split.
Risk: private holdout mismatch.
Mitigation: maximize generator and domain diversity.
Risk: stale docs cause wrong netuid.
Mitigation: verify current netuid before registration.

## V3 References To Keep In Mind
BitMind GAS architecture blog: `https://bitmind.ai/blog/gas-subnet-34-generative-adversarial-engine`.
BitMind GAS introduction blog: `https://bitmind.ai/blog/introducing-bitmind-gas`.
GAS-Station Hugging Face org: `https://huggingface.co/gasstation`.
GASBench Safetensors spec: `gasbench/docs/Safetensors.md`.
BitMind discriminator guide: `bitmind-subnet/docs/Discriminative-Mining.md`.
DINOv3 LoRA image forensics paper: arXiv `2604.16083`.
Cross-generator DINOv3 paper: arXiv `2511.22471`.
HEDGE paper: arXiv `2604.03555`.
NTIRE 2026 robust AI-generated image detection report: arXiv `2604.11487`.
Use these as design input.
Do not treat non-SN34 challenge scores as guaranteed SN34 scores.

## 000. Purpose
This document is the operating plan for building a serious SN34 BitMind/GAS discriminative miner.
It consolidates local notes, the cloned `bitmind-subnet` repo, the cloned `gasbench` repo, and BitMind GAS architecture material.
The plan is written for a 2026-style system: reproducible, benchmark-driven, data-refresh aware, and competition-focused.
The first target is a competitive image discriminator.
The second target is video.
The third target is audio.
The first submitted model should not be a toy baseline.
The first submitted model should pass the entrance exam locally before upload.
The miner should optimize for SN34 score, not only raw accuracy.
The miner should be treated as an ML product pipeline, not a one-time model upload.

## 001. Current Source Of Truth
Use `/home/sina/projects/BitMind_discriminator/bitmind-subnet` for SN34 CLI and submission behavior.
Use `/home/sina/projects/BitMind_discriminator/gasbench` for local benchmark behavior.
Use `/home/sina/projects/BitMind_discriminator/docs` for prior research notes and strategy.
Use `gasbench/src/gasbench/dataset/configs/*.yaml` for public dataset inventory.
Use `gasbench/docs/Safetensors.md` for model packaging requirements.
Use `bitmind-subnet/docs/Discriminative-Mining.md` for push and evaluation pipeline.
Use `bitmind-subnet/docs/Incentive.md` for reward logic.
Use the official BitMind blog for GAS architecture assumptions.
When local notes conflict with current repo code, trust current repo code.
When README conflicts with a more specific current spec, trust the more specific spec and verify in code.
When old ONNX docs conflict with Safetensors docs, trust Safetensors docs.

## 002. Critical Correction From Earlier Notes
The current GASBench standard model output is binary.
Class `0` means real.
Class `1` means synthetic.
Semisynthetic samples are tracked in metadata.
Semisynthetic samples are mapped to synthetic for scoring.
The current standard config uses `num_classes: 2`.
The current expected output shape is `[batch_size, 2]`.
The model returns logits, not probabilities.
GASBench applies softmax internally.
Older notes saying mandatory `[real, synthetic, semisynthetic]` output are stale for the current Safetensors path.
Three-class outputs are still tolerated by inference utility code.
However, three-class output is not the current standard path.
For our project, use binary output.
Train on semisynthetic data.
Label semisynthetic as synthetic.
Track semisynthetic accuracy separately in our own evaluation.

## 003. Competition Reality
SN34 GAS is no longer a live endpoint discriminator race.
Discriminator miners submit model artifacts.
Validators or BitMind evaluation workers run submitted models in cloud infrastructure.
You do not need to host a GPU server for discriminator inference.
You do need to train strong models offline.
Submitted models are benchmarked in rounds.
Each modality is evaluated separately.
Image, video, and audio are separate competition surfaces.
The benchmark includes public data.
The benchmark includes GAS-Station data.
The benchmark includes private holdouts.
Private holdouts are the reason overfitting public datasets is dangerous.
The scoring target is `sn34_score`.
The reward mechanism is harsh.
Winner-take-all behavior means average models are not economically interesting.
The system rewards continuous improvement.
The benchmark evolves.
Your model must evolve with it.

## 004. Strategic Decision
Start with image.
Do not begin by trying to submit image, video, and audio together.
Image has the cleanest path for one serious builder.
Image has the strongest current 2026 architecture evidence.
Image iteration is faster than video and audio.
Image gives the fastest feedback loop through GASBench.
Video should begin after image is benchmark-stable.
Audio should begin after image and video unless you have a separate audio edge.
The project should be image-first but not image-only.
The codebase should be designed so video and audio can be added later.

## 005. Target Architecture Summary
The recommended image architecture is a two-DINOv3 expert ensemble.
Expert A should specialize in broad real-vs-synthetic discrimination.
Expert B should specialize in high-resolution artifacts and robustness.
Both experts should produce binary logits.
Fusion should happen in logit space.
The final output should be `[B, 2]` logits.
A temperature parameter should calibrate final logits.
Calibration is mandatory because Brier score matters.
The submitted package should look like one model to GASBench.
The internal model can contain multiple experts if it fits sandbox and runtime constraints.
The first serious version can be one DINOv3 expert.
The second serious version should add the second DINOv3 expert.
The third version may add a heterogeneous branch.

## 006. Why Two DINOv3 Experts
DINOv3 is strong for dense visual representation.
Fake-image detection often depends on local texture and high-frequency inconsistencies.
Two experts reduce correlated errors.
A low-resolution broad expert catches global distribution cues.
A high-resolution robust expert catches local artifacts.
Different augmentation policies create different failure patterns.
Different input resolutions create different failure patterns.
Logit fusion uses the full confidence range.
Temperature scaling improves calibration.
This is more competitive than a single shallow classifier.
This is more task-aligned than a general VLM-only approach.

## 007. What Not To Do
Do not submit ONNX.
Do not output only a single sigmoid score unless you deliberately handle shape expectations.
Do not train only on GAS-Station.
Do not train only on public benchmark data.
Do not ignore semisynthetic data.
Do not chase clean validation accuracy while Brier score gets worse.
Do not push every checkpoint.
Do not push before `gasbench --small` passes.
Do not start with Qwen, Molmo, or another general VLM as the submitted detector.
Do not use network calls in `model.py`.
Do not use blocked imports in `model.py`.
Do not rely on external files not included in the ZIP package.
Do not assume old testnet netuid values are current.
Do not assume older docs about three classes are current.
Do not assume one public benchmark run predicts private holdout performance.

## 008. Repository Layout
Workspace root is `/home/sina/projects/BitMind_discriminator`.
Local notes are in `/home/sina/projects/BitMind_discriminator/docs`.
BitMind subnet repo is `/home/sina/projects/BitMind_discriminator/bitmind-subnet`.
GASBench repo is `/home/sina/projects/BitMind_discriminator/gasbench`.
New project code should be placed in a dedicated directory such as `/home/sina/projects/BitMind_discriminator/sn34_discriminator`.
Model packages should be placed under `artifacts/packages`.
Training checkpoints should be placed under `artifacts/checkpoints`.
Benchmark outputs should be placed under `artifacts/benchmarks`.
Dataset caches should be placed on large storage, not inside the repo.
The default GASBench cache path may be `/tmp` or `/.cache/gasbench`.
Override cache location explicitly.

## 009. Proposed Project Structure
Create `sn34_discriminator/`.
Create `sn34_discriminator/configs/`.
Create `sn34_discriminator/configs/data/`.
Create `sn34_discriminator/configs/train/`.
Create `sn34_discriminator/configs/model/`.
Create `sn34_discriminator/src/`.
Create `sn34_discriminator/src/data/`.
Create `sn34_discriminator/src/models/`.
Create `sn34_discriminator/src/training/`.
Create `sn34_discriminator/src/evaluation/`.
Create `sn34_discriminator/src/calibration/`.
Create `sn34_discriminator/src/packaging/`.
Create `sn34_discriminator/scripts/`.
Create `sn34_discriminator/artifacts/`.
Create `sn34_discriminator/artifacts/checkpoints/`.
Create `sn34_discriminator/artifacts/packages/`.
Create `sn34_discriminator/artifacts/benchmarks/`.
Create `sn34_discriminator/artifacts/reports/`.
Create `sn34_discriminator/notebooks/` only for exploration.
Keep production training outside notebooks.

## 010. Environment Plan
Use Python 3.10 or newer.
Use the BitMind repo install script for GAS CLI.
Use GASBench editable install for local benchmark.
Use a separate training environment if DINOv3 dependencies require it.
Do not let training dependencies pollute the submission package.
The submission package only needs allowed imports.
The training environment can use more tools.
The model package environment is constrained by GASBench sandbox rules.
Use CUDA-capable GPUs for training.
Use bf16 where supported.
Use gradient checkpointing if full fine-tuning DINOv3-Large.
Use distributed training only after single-GPU pipeline is correct.

## 011. Setup Commands
Run `cd /home/sina/projects/BitMind_discriminator/bitmind-subnet`.
Run `./install.sh --no-system-deps` for discriminator-only setup.
Run `source .venv/bin/activate`.
Run `gascli --help`.
Run `gascli d --help`.
Run `gascli d push --help`.
Run `gascli d perf --help`.
Run `cd /home/sina/projects/BitMind_discriminator/gasbench`.
Run `pip install -e .`.
Run `gasbench --help`.
Run `gasbench run --help`.
If `pip` is unavailable, use the active BitMind virtual environment.
If dependency installation needs network, approve it explicitly.

## 012. Model Package Contract
Package directory must contain `model_config.yaml`.
Package directory must contain `model.py`.
Package directory must contain at least one `.safetensors` weights file.
`model.py` must define `load_model(weights_path, num_classes)`.
`load_model` must return a `torch.nn.Module`.
The returned model must run in eval mode.
The model must accept image input as `uint8`.
The model must normalize inside `forward`.
The model must output raw logits.
The model must output shape `[B, 2]`.
The ZIP must include all required local code.
The ZIP must not require network downloads.
The ZIP must not use blocked imports.
The ZIP must be benchmarked locally before upload.

## 013. Submission Config Example
Use `name: "sn34-dinov3-image-v1"`.
Use `version: "1.0.0"`.
Use `modality: "image"`.
Use `dtype: "bfloat16"` if supported.
Use `preprocessing.resize: [288, 288]` for first DINOv3-Large model.
Use `model.num_classes: 2`.
Use `model.weights_file: "model.safetensors"`.
Use fixed resize values that your model expects.
Do not assume GASBench applies ImageNet normalization.
Do normalization inside `forward`.

## 014. Image Input Contract
Input shape is `[B, 3, H, W]`.
Input dtype is `uint8`.
Input range is `[0, 255]`.
Input color format is RGB.
Convert to floating point inside model.
Divide by `255.0` inside model.
Apply mean and standard deviation inside model.
Use the same normalization used during training.
Return logits.
Do not return softmax probabilities.

## 015. Video Input Contract
Input shape is `[B, T, 3, H, W]`.
Input dtype is `uint8`.
Input range is `[0, 255]`.
Input color format is RGB.
`num_frames` is controlled by `model_config.yaml`.
Maximum video frame count is constrained by GASBench.
The video model must aggregate temporal information internally.
Frame-only averaging is an acceptable first baseline.
A temporal transformer or TSM-style module is better for v2.
Video should not begin until image is stable.

## 016. Audio Input Contract
Input shape is `[B, 96000]` for 6 seconds at 16 kHz.
Input dtype is `float32`.
Input range is `[-1, 1]`.
Input is mono.
Audio model should output `[B, 2]` logits.
Audio should use spectrogram or wav encoder internally.
Audio is phase three.

## 017. Label Contract
Use `0` for real.
Use `1` for synthetic.
Use `1` for semisynthetic.
Keep a separate metadata field for original media type.
During training, track semisynthetic examples separately.
During scoring, binary labels are used.
During error analysis, split errors by original media type.
Do not train a final three-class head for the current main package.
If training a three-class auxiliary model, distill it into binary final logits.

## 018. Scoring Contract
SN34 score uses MCC and Brier.
MCC measures discrimination.
Brier measures calibration.
MCC alone is insufficient.
Accuracy alone is insufficient.
Brier has high practical importance.
Overconfident wrong predictions are expensive.
Temperature scaling is mandatory.
Validation must report MCC.
Validation must report Brier.
Validation must report SN34 score.
Validation must report per-dataset accuracy.
Validation must report real false-positive rate.
Validation must report synthetic false-negative rate.
Validation must report semisynthetic false-negative rate.

## 019. Entrance Exam Gate
Run `gasbench run --image-model ./model_dir --debug`.
Fix package bugs found by debug mode.
Run `gasbench run --image-model ./model_dir --small`.
Treat `--small` as the local entrance exam approximation.
Do not push if `--small` fails.
Do not push if accuracy is barely above threshold but Brier is poor.
Do not push if inference is too slow.
Do not push if model load time is unstable.
After `--small`, run `--full`.
After `--full`, run `--gasstation-only`.
Keep all result JSON files.
Compare result JSON files across model versions.

## 020. Data Inventory Summary
GASBench image config currently contains 104 datasets.
GASBench video config currently contains 125 datasets.
GASBench audio config currently contains 106 datasets.
Image benchmark size is 55000.
Video benchmark size is 26000.
Audio benchmark size is 37000.
Image public config has 59 real datasets.
Image public config has 43 synthetic datasets.
Image public config has 2 semisynthetic datasets.
Video public config has 61 real datasets.
Video public config has 51 synthetic datasets.
Video public config has 13 semisynthetic datasets.
Audio public config has 54 real datasets.
Audio public config has 52 synthetic datasets.
The source of truth is the YAML configs, not this summary.

## 021. Where To Get Data
Most listed datasets are Hugging Face datasets.
Use the `path` field in GASBench YAML as the Hugging Face dataset repo ID.
Example: `gasstation/gs-images-v3`.
Example: `bitmind/Dalle-3-1M`.
Example: `drawthingsai/megalith-10m`.
Example: `gasstation/gs-videos-v3`.
GASBench can download and cache benchmark data.
For training, use Hugging Face `datasets`, `huggingface_hub`, or GASBench download utilities.
Use `HF_TOKEN` for gated datasets if required.
Store datasets on large disk.
Never store large datasets in git.
Record exact dataset revisions when possible.
Record exact GAS-Station ISO week when possible.

## 022. Data Storage Plan
Use a large mounted disk for raw data.
Recommended root: `/data/sn34`.
Recommended raw image path: `/data/sn34/raw/image`.
Recommended raw video path: `/data/sn34/raw/video`.
Recommended raw audio path: `/data/sn34/raw/audio`.
Recommended processed image path: `/data/sn34/processed/image`.
Recommended processed video path: `/data/sn34/processed/video`.
Recommended metadata path: `/data/sn34/metadata`.
Recommended GASBench cache path: `/data/sn34/gasbench_cache`.
Recommended HF cache path: `/data/sn34/hf_cache`.
Set `HF_HOME=/data/sn34/hf_cache`.
Set `HF_DATASETS_CACHE=/data/sn34/hf_cache/datasets`.
Set `HUGGINGFACE_HUB_CACHE=/data/sn34/hf_cache/hub`.
Set `GASBENCH_CACHE=/data/sn34/gasbench_cache` if wiring your own scripts.

## 023. Image Data Priority Tier 0
Use `gasstation/gs-images-v3`.
This is the most important freshness source.
Use it every weekly refresh cycle.
Track generator metadata when available.
Track sample date or ISO week when available.
Treat recent GAS-Station data as high value.
Do not overfit only GAS-Station.
Mix GAS-Station with broad real and synthetic data.
Use GAS-Station for hard-negative fine-tuning.
Use GAS-Station for final validation slices.

## 024. Image Data Priority Tier 1 Real
Use `nlphuji/flickr30k`.
Use `drawthingsai/megalith-10m`.
Use `bitmind/bm-eidon-image`.
Use `bitmind/celeb-a-hq`.
Use `bitmind/ffhq-256`.
Use `bitmind/MS-COCO-unique-256`.
Use `bitmind/open-image-v7-256`.
Use `detection-datasets/fashionpedia`.
Use `bitmind/AFHQ`.
Use `bitmind/lfw`.
Use real document and OCR datasets for texture variety.
Use real animal and plant datasets for non-face variety.
Use real medical and food datasets for domain variety.
Use real scene datasets for generalization.

## 025. Image Data Priority Tier 1 Synthetic
Use `gasstation/gs-images-v3`.
Use `bitmind/Dalle-3-1M`.
Use `bitmind/JourneyDB`.
Use `bitmind/GenImage_MidJourney`.
Use `bitmind/klingai-images`.
Use `bitmind/ideogram-27k`.
Use `bitmind/SyntheticFacesHQ`.
Use `bitmind/Deepfake-leonardo-stablecog`.
Use `bitmind/bm-aura-imagegen`.
Use `bitmind/bm-imagine`.
Use `jackyhate/text-to-image-2M`.
Use `Andrew613/PICA-100K`.
Use `bitmind/Nano-banana-150k`.
Use `Rapidata/bananamark-dataset`.
Use `ComplexDataLab/OpenFake` fake split.
Use `34data` synthetic sets after core data works.

## 026. Image Data Priority Tier 1 Semisynthetic
Use `bitmind/face-swap`.
Use `34data/receipts-i2i`.
Use semisynthetic examples as synthetic label.
Track semisynthetic as a separate validation bucket.
Oversample semisynthetic if model misses it.
Add inpainting-style data when available.
Add face-swap data when available.
Add document-editing data when available.
Add image-to-image manipulated data when available.

## 027. Image Data Priority Tier 2 Broad Real
Use `bitmind/caltech-256`.
Use `bitmind/caltech-101`.
Use `bitmind/dtd`.
Use `bitmind/idoc-mugshots-images`.
Use `allenai/CoSyn-400K`.
Use `CausalLM/Retrievatar`.
Use `YongchengYAO/MedVision`.
Use `ethz/food101`.
Use `MMMU/MMMU`.
Use `FreedomIntelligence/PubMedVision`.
Use `MMMGBench/MMMG`.
Use `huggan/wikiart`.
Use `OpenDriveLab/OpenScene`.
Use `HuggingFaceM4/FairFace`.
Use `EduardoPacheco/FoodSeg103`.

## 028. Image Data Priority Tier 2 34data
Use `34data/47-plant-species`.
Use `34data/animal-10`.
Use `34data/birds-525-species`.
Use `34data/cub-200-2011`.
Use `dpdl-benchmark/oxford_flowers102`.
Use `34data/animal-90`.
Use `34data/fruits-vegetables`.
Use `34data/sea-animals-image`.
Use `34data/60k-car`.
Use `34data/large-receipt-image-dataset-SRD`.
Use `34data/FaceDisguiseDatabase-image`.
Use `34data/SoloFace`.
Use `34data/Mandrillus-Face`.
Use `34data/FDDB_Dataset`.
Use `34data/nepali-food-images`.
Use these for breadth after core model is working.

## 029. Image Data Priority Tier 2 34data Synthetic
Use `34data/nano-receipts`.
Use `34data/digi2real`.
Use `34data/fake-animals-images`.
Use `34data/Synthetic-Images-Fire-Scenario`.
Use `34data/synthetic-dataset`.
Use `34data/Midjourneyv5-5K`.
Use `34data/fake_sdxl_12k-part-1`.
Use `34data/fake_sdxl_12k-part-2`.
Use `34data/fake_sdxl_12k-part-3`.
Use `34data/fake_sdxl_12k-part-4`.
Use `34data/Synthetic-Dog-Images`.
Use `34data/stable-imagenet1k-flat`.
Use these for generator diversity.

## 030. Video Data Priority Tier 0
Use `gasstation/gs-videos-v3`.
Use it only after image is stable.
Track recent video slices.
Track generator metadata when available.
Use video for phase two training.
Do not attempt high-end video before image package passes.

## 031. Video Data Priority Tier 1 Real
Use `bitmind/bm-eidon-video`.
Use `facebook/PE-Video`.
Use `shangxd/imagenet-vidvrd`.
Use `Pai3dot14/Moments_in_Time_Raw_50k`.
Use `bitmind/UCF101Fullvideo`.
Use `Hemgg/Physics-101-Video-dataset`.
Use `SushantGautam/SoccerNet-10s-5Class`.
Use `builddotai/Egocentric-100K`.
Use `TencentARC/VPData`.
Use `34data` real video sets for breadth.

## 032. Video Data Priority Tier 1 Synthetic
Use `gasstation/gs-videos-v3`.
Use `Rapidata/text-2-video-human-preferences-veo3`.
Use `Rapidata/text-2-video-human-preferences-veo2`.
Use `bitmind/aura-video`.
Use `bitmind/aislop-videos`.
Use `hi-paris/FakeParts` T2V.
Use `faridlab/deepaction_v1` synthetic splits.
Use `saiyan-world/Goku-MovieGenBench`.
Use `bitmind/klingai-videos`.
Use `bitmind/VidProM`.
Use `kevinzzz8866/ByteDance_Synthetic_Videos`.
Use `WenhaoWang/VideoUFO`.
Use `chungimungi/VideoDPO-10k`.
Use `Rapidata/text-2-video-human-preferences-wan2.1`.

## 033. Video Data Priority Tier 1 Semisynthetic
Use `bitmind/semisynthetic-video`.
Use `hi-paris/FakeParts` faceswap.
Use `hi-paris/FakeParts` inpainting.
Use `hi-paris/FakeParts` outpainting.
Use `hi-paris/FakeParts` stylechange.
Use `Hemgg/deep-fake-detection-dfd-entire-original-datasett` fake split.
Use `kontur-ai/rtfs-10k` inswapper.
Use `kontur-ai/rtfs-10k` uniface.
Use `34data/fmfcc-v-fake`.
Use `34data/polyglotfake-fake`.
Use `34data/blendface`.
Use `34data/dagan`.
Use `34data/wav2lip`.

## 034. Audio Data Priority Tier 0
Audio is phase three.
Do not block image launch for audio.
Use GASBench audio config when ready.
Audio has 106 public config entries.
Audio target input is 6 seconds at 16 kHz.
Audio output is binary logits.
Audio needs a different modeling stack.
Use ASVspoof-style anti-spoofing architecture as baseline.
Use wav2vec2 or spectrogram CNN as first serious baseline.

## 035. Audio Data Priority Tier 1 Real
Use `fixie-ai/common_voice_17_0`.
Use `facebook/voxpopuli`.
Use `edinburghcstr/ami`.
Use `facebook/omnilingual-asr-corpus`.
Use `speechcolab/gigaspeech`.
Use `MLCommons/peoples_speech`.
Use `parler-tts/mls_eng_10k`.
Use `ylacombe/english_dialects`.
Use `myleslinder/crema-d`.
Use `openslr/librispeech_asr`.
Use `34data` real audio sets for breadth.

## 036. Audio Data Priority Tier 1 Synthetic
Use `DeepFake-Audio-Rangers/Arabic_Audio_Deepfake`.
Use `CSALT/deepfake_detection_dataset_urdu` spoofed splits.
Use `yhaha/EmoVoice-DB`.
Use `tutu0604/UltraVoice`.
Use `unfake/fake_voices`.
Use `skypro1111/elevenlabs_dataset`.
Use `velocity-engg/eleven_labs_dataset`.
Use `Sh1man/elevenlabs`.
Use `NeoBoy/elevenlabsSpeechTest`.
Use `ash56/ShiftySpeech`.
Use `shb777/gemini-flash-2.0-speech`.
Use `laion/reference_ai_voices_with_timbre_annotations`.
Use `34data/asvspoof2021-df-eval`.
Use `34data/asvspoof2021-la-eval`.
Use `34data/asvspoof2021-pa-eval`.
Use `34data` v14 fake TTS sets.

## 037. Human Vertical
The BitMind CLI exposes `--vertical general`.
The BitMind CLI exposes `--vertical human`.
The human vertical supports image and video.
The human vertical does not support audio.
Do not use `--vertical human` with audio.
Start with `general`.
Evaluate whether `human` is economically useful after first successful general image model.
For human vertical, emphasize faces, people, body, and video person manipulation data.
Use `image_human_datasets.yaml` when training a human-focused image model.
Use `video_human_datasets.yaml` when training a human-focused video model.

## 038. Training Data Mix V1
Use 40 percent real.
Use 40 percent synthetic.
Use 20 percent semisynthetic labeled synthetic.
Cap per-dataset samples to avoid dominance.
Never let one large dataset dominate a batch.
Stratify batches by media type.
Stratify synthetic batches by generator family when possible.
Stratify real batches by domain.
Keep a separate validation split.
Never train on your final validation split.
Refresh training data weekly.

## 039. Training Data Mix V2
Use 35 percent real.
Use 45 percent synthetic.
Use 20 percent semisynthetic.
Increase synthetic weight if false negatives are high.
Increase real weight if false positives are high.
Increase semisynthetic weight if manipulation misses are high.
Increase recent GAS-Station weight if GAS-only score is low.
Use curriculum learning for distortions.
Start with mild augmentations.
End with mixed heavy augmentations.

## 040. Validation Splits
Create `val_static`.
Create `val_gas_recent`.
Create `val_semisynthetic`.
Create `val_distorted`.
Create `val_faces`.
Create `val_documents`.
Create `val_nature`.
Create `val_low_quality`.
Create `val_high_res`.
Use no overlap between train and validation.
Deduplicate images by perceptual hash.
Deduplicate near-duplicates when possible.
Record dataset source for every validation sample.

## 041. Augmentation Plan
Use JPEG compression.
Use WebP compression if training code supports it.
Use random resize crop.
Use center crop sometimes.
Use downscale-upscale.
Use Gaussian blur.
Use motion blur lightly.
Use Gaussian noise.
Use color jitter.
Use hue and saturation shifts lightly.
Use random grayscale lightly.
Use sharpen lightly.
Use gamma changes.
Use mild perspective changes.
Use crop probability similar to GASBench.
Avoid augmentations that destroy forensic signal too aggressively early.
Use hard augmentation only in later epochs.

## 042. Distortion Curriculum
Level 0 means clean.
Level 1 means one mild distortion.
Level 2 means two mild distortions.
Level 3 means mixed moderate distortions.
Level 4 means heavy but realistic distortions.
Sample all levels during final training.
Train Expert A with balanced distortion.
Train Expert B with heavier distortion.
Expert B should be robust to degraded media.
Expert B should not become blind to clean high-quality fakes.

## 043. Model V0
Build V0 only to prove packaging.
Use a tiny CNN.
Use `num_classes: 2`.
Run `gasbench --debug`.
Do not push V0.
Delete V0 package after package mechanics are understood.
Keep V0 code as a package template.

## 044. Model V1
Build V1 as one DINOv3-Large or practical equivalent.
Use binary head.
Train at 224, 256, or 288 resolution.
Use robust augmentation.
Use BCE-style or cross-entropy objective.
Report MCC, Brier, SN34 score.
Run GASBench debug.
Run GASBench small.
Run GASBench full.
Push only if strong.

## 045. Model V2
Build V2 as two DINOv3 experts.
Expert A uses normal resolution.
Expert B uses higher resolution if compute allows.
Expert A uses broad data.
Expert B uses hard data.
Expert A uses moderate augmentations.
Expert B uses harder augmentations.
Fuse logits.
Calibrate fused logits.
Benchmark V2 against V1.
Push only if V2 beats V1 on local metrics and calibration.

## 046. Model V3
Add a heterogeneous branch only after V2 is stable.
Candidate branch is CLIP ViT-L/14.
Candidate branch is MetaCLIP-like if available.
Candidate branch is C-RADIO only if package constraints are manageable.
Do not add a branch that increases runtime too much.
Do not add a branch that worsens Brier.
Use learned or fixed logit weights.
Keep model package understandable.

## 047. DINOv3 Expert A
Purpose is broad discrimination.
Resolution should be affordable.
Data mix should be broad.
Augmentation should be moderate.
Training should emphasize generalization.
Loss should handle hard negatives.
Validation should watch false positives.
Expert A should be stable.
Expert A should avoid overconfidence.

## 048. DINOv3 Expert B
Purpose is robustness.
Resolution can be higher.
Data mix should emphasize semisynthetic and GAS-Station.
Augmentation should be stronger.
Training should emphasize manipulated media.
Validation should watch semisynthetic misses.
Expert B should catch local artifacts.
Expert B should not overfit to compression artifacts.

## 049. Fusion
Collect logits from Expert A.
Collect logits from Expert B.
Use weighted average in logit space.
Start with weights `0.5` and `0.5`.
Tune weights on validation.
Do not tune weights on GASBench final test results only.
Avoid probability averaging.
Apply temperature scaling after fusion.
Keep temperature as a small parameter.
Store temperature in safetensors or model config.

## 050. Calibration
Use held-out validation data.
Freeze model weights.
Optimize temperature for NLL.
Evaluate Brier before scaling.
Evaluate Brier after scaling.
Check MCC remains unchanged.
Check SN34 improves.
Avoid per-dataset temperature unless package behavior is justified.
Use one global temperature for V1.
Consider modality-specific temperature for video later.

## 051. Training Metrics
Track train loss.
Track validation loss.
Track accuracy.
Track balanced accuracy.
Track MCC.
Track Brier.
Track SN34 score approximation.
Track ROC-AUC for analysis.
Track PR-AUC for analysis.
Track real false positives.
Track synthetic false negatives.
Track semisynthetic false negatives.
Track per-dataset score.
Track calibration curve.
Track expected calibration error.

## 052. Experiment Tracking
Use local JSON logs at minimum.
Use W&B only in training, not in submitted model.
Record git commit for training code.
Record dataset config versions.
Record dataset revisions when possible.
Record model hyperparameters.
Record augmentation policy.
Record checkpoint hash.
Record validation metrics.
Record GASBench result path.
Record package hash.

## 053. Benchmark Commands
Run debug first.
Command: `gasbench run --image-model ./image_detector_v1 --debug --cache-dir /data/sn34/gasbench_cache`.
Run small second.
Command: `gasbench run --image-model ./image_detector_v1 --small --cache-dir /data/sn34/gasbench_cache`.
Run full third.
Command: `gasbench run --image-model ./image_detector_v1 --full --cache-dir /data/sn34/gasbench_cache`.
Run GAS-only fourth.
Command: `gasbench run --image-model ./image_detector_v1 --gasstation-only --cache-dir /data/sn34/gasbench_cache`.
Use `--results-dir artifacts/benchmarks`.
Use `--run-name` when available.
Keep parquet records.
Inspect per-dataset results.

## 054. Benchmark Acceptance Gates
Gate 1: model loads locally.
Gate 2: debug completes.
Gate 3: small completes.
Gate 4: small accuracy is above entrance threshold.
Gate 5: small Brier is not near random.
Gate 6: full completes.
Gate 7: full SN34 score beats previous model.
Gate 8: GAS-only score is acceptable.
Gate 9: inference time is acceptable.
Gate 10: package has no blocked imports.
Only after all gates should model be pushed.

## 055. Packaging Commands
Enter model directory.
Run `zip -r ../image_detector_v1.zip model_config.yaml model.py model.safetensors`.
Do not include training data.
Do not include optimizer states.
Do not include huge unused checkpoints.
Do not include notebooks.
Do not include cache files.
Do include any config JSON required by model code.
Do include local architecture code inside `model.py` when possible.
Do test the package directory before zipping.
Do keep a package hash.

## 056. Push Commands
Activate BitMind virtual environment.
Run `cd /home/sina/projects/BitMind_discriminator/bitmind-subnet`.
Run `source .venv/bin/activate`.
Push image with `gascli d push --image-model /path/to/image_detector_v1.zip --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY --netuid 34`.
Use mainnet netuid `34`.
Local config says testnet UID is `379`.
Verify current testnet details before using testnet.
Do not use stale netuid `168` without verification.
Do not push unbenchmarked packages.

## 057. Performance Commands
Run `gascli d perf --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY`.
Run `gascli d perf --modality image --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY`.
Use `--vertical general` if needed.
Use `--vertical human` only for image/video human vertical.
Record every run ID.
Record status transitions.
Record SN34 score.
Record MCC.
Record Brier.
Compare against local results.

## 058. Weekly Loop
Pull newest GAS-Station data.
Update local dataset manifest.
Train or fine-tune from best checkpoint.
Run internal validation.
Calibrate.
Run GASBench small.
Run GASBench full or targeted.
Compare against current deployed model.
Push only if better.
Archive old model.
Archive new model.
Archive benchmark JSON.
Write weekly report.

## 059. Daily Development Loop
Start with one experiment goal.
Run a small training slice.
Validate quickly.
Fix data issues first.
Fix model issues second.
Fix calibration third.
Run GASBench only after internal validation improves.
Do not waste benchmark time on broken models.
Keep a changelog.
Keep the best checkpoint immutable.

## 060. Error Analysis
Load `records.parquet` from GASBench results.
Group by dataset.
Group by media type.
Group by generator metadata if available.
Find worst real datasets.
Find worst synthetic datasets.
Find worst semisynthetic datasets.
Find overconfident false positives.
Find overconfident false negatives.
Add hard negatives to next training batch.
Do not blindly increase model size before error analysis.

## 061. Data Leakage Controls
Do not train on private holdouts.
Do not use benchmark result rows as training labels unless they are public data.
Deduplicate train vs validation.
Deduplicate public benchmark-like data where possible.
Do not memorize file paths.
Do not include lookup tables.
Do not include hashes of benchmark samples.
Do not cheat.
SN34 blocks suspicious submissions.
The goal is real generalization.

## 062. Security And Sandbox
`model.py` cannot use network imports.
`model.py` cannot use system calls.
`model.py` cannot use dynamic code execution.
`model.py` cannot use serialization libraries like pickle.
`model.py` cannot use arbitrary import mechanisms.
Use only allowed imports.
Keep `model.py` simple.
Keep `load_model` deterministic.
Keep model construction explicit.
Avoid anything that looks like evasion.

## 063. Runtime Constraints
Entrance exam has a wall-clock timeout.
Full benchmark has a wall-clock timeout per modality.
Huge ensembles may fail runtime constraints.
DINOv3-7B may be too heavy.
DINOv3-Large is the realistic starting point.
Use bf16 for memory.
Use fixed input size.
Avoid excessive test-time augmentation in submitted model.
TTA may improve score but may hurt runtime.
Only add TTA after measuring.

## 064. Hardware Plan
Minimum serious image training should use one strong NVIDIA GPU.
Consumer 24 GB GPU may train small or partially frozen models.
48 GB GPU is better for DINOv3-Large.
A100 or H100 is better for full fine-tuning and high resolution.
Use rented GPU if local hardware is insufficient.
Use gradient accumulation when batch size is small.
Use bf16 when stable.
Use checkpointing when memory-bound.
Use mixed precision carefully.

## 065. First 7 Days
Day 1: install BitMind and GASBench.
Day 1: create project directory.
Day 1: create V0 package.
Day 1: run GASBench debug.
Day 2: build image data manifest.
Day 2: download small slices of Tier 0 and Tier 1 image data.
Day 2: train tiny baseline.
Day 3: build DINOv3 Expert A training loop.
Day 3: train on small curated mix.
Day 4: expand data.
Day 4: add augmentations.
Day 5: run internal validation.
Day 5: calibrate.
Day 6: run GASBench small.
Day 7: fix failures and prepare V1.

## 066. First 14 Days
Day 8: run GASBench full.
Day 8: inspect per-dataset failures.
Day 9: retrain Expert A with hard negatives.
Day 10: package V1.
Day 10: run debug and small again.
Day 11: push only if strong.
Day 12: start Expert B design.
Day 13: train Expert B on high-res or hard augmentations.
Day 14: validate Expert B separately.

## 067. First 30 Days
Week 1 goal is package correctness and V1 baseline.
Week 2 goal is strong one-DINO image model.
Week 3 goal is two-DINO ensemble.
Week 4 goal is stable push and weekly refresh process.
Video research begins only after image is submitted or clearly benchmark-stable.
Audio research begins only after video has a baseline.
Every week should produce one benchmark report.
Every model version should have a package hash.

## 068. Video Phase Architecture
Use DINOv3 or strong image encoder per frame.
Sample 16 frames first.
Use 224 or 256 resolution first.
Extract frame features.
Aggregate with mean pooling for baseline.
Add temporal transformer for V2.
Add motion/consistency branch later.
Output binary logits.
Train on real, synthetic, and semisynthetic video.
Use `gasstation/gs-videos-v3` for freshness.
Use semisynthetic video as synthetic label.

## 069. Video Phase Data
Use GAS-Station videos first.
Use `bitmind/bm-eidon-video` as real.
Use `facebook/PE-Video` as real.
Use `bitmind/UCF101Fullvideo` as real.
Use `bitmind/klingai-videos` as synthetic.
Use `bitmind/VidProM` as synthetic.
Use `bitmind/aislop-videos` as synthetic.
Use `hi-paris/FakeParts` for synthetic and semisynthetic.
Use `faridlab/deepaction_v1` for broad real and synthetic.
Use `bitmind/semisynthetic-video`.

## 070. Audio Phase Architecture
Start with spectrogram CNN baseline.
Then use wav2vec2-like feature encoder.
Then use anti-spoofing architecture if results justify it.
Input is 6 seconds.
Output binary logits.
Track language and source diversity.
Do not mix sampling rates incorrectly.
Calibrate final logits.
Run GASBench audio small before pushing.

## 071. Deployment Philosophy
Discriminator mining is model submission.
There is no always-on discriminator axon to maintain.
Your operating burden is training, packaging, benchmarking, and pushing.
Your competitive edge is data refresh speed.
Your competitive edge is calibration.
Your competitive edge is robust architecture.
Your competitive edge is failure analysis.
The project should be built like a model factory.

## 072. Economic Philosophy
Winner-take-all means weak models are mostly noise.
Do not spend mainnet fees or effort on weak submissions.
Use testnet if practical and current.
Use local benchmark before network push.
Push fewer but stronger models.
If a new model does not beat the old one, do not push it.
If a model improves MCC but worsens Brier badly, do not push it.
If a model improves Brier but loses many hard fakes, do not push it.

## 073. Missing Items To Build
Need a data manifest builder.
Need a dataset sampler.
Need a deduplication tool.
Need training loop.
Need validation loop.
Need SN34 score calculator.
Need calibration script.
Need packaging script.
Need GASBench runner script.
Need benchmark parser.
Need weekly report generator.
Need model registry.
Need artifact hash tracker.

## 074. Data Manifest Requirements
Every sample needs `path`.
Every sample needs `label_binary`.
Every sample needs `media_type_original`.
Every sample needs `dataset_name`.
Every sample needs `dataset_path`.
Every sample needs `split`.
Every sample needs `source_format`.
Every sample should have `generator_model` if available.
Every sample should have `generator_hotkey` if available.
Every sample should have `iso_week` if available.
Every sample should have perceptual hash if image.
Every sample should have duration if video or audio.

## 075. Deduplication Requirements
Use perceptual hash for images.
Use clip/frame hash for videos.
Use audio fingerprint or waveform hash for audio.
Remove exact duplicates.
Flag near duplicates.
Prevent train-validation leakage.
Prevent validation-public benchmark leakage where possible.
Track duplicate groups.
Do not delete raw files blindly.
Store dedup decisions in metadata.

## 076. Training Implementation Requirements
Use deterministic seeds.
Use reproducible configs.
Use class-balanced sampling.
Use dataset-balanced sampling.
Use mixed precision.
Use gradient clipping.
Use cosine learning rate schedule.
Use warmup.
Use early stopping only if validation is stable.
Save best checkpoint by SN34 score.
Save best checkpoint by Brier as secondary.
Save last checkpoint.

## 077. Suggested Hyperparameters V1
Resolution: 288.
Batch size: as large as GPU allows.
Optimizer: AdamW.
Learning rate head: `1e-4`.
Learning rate backbone: `1e-5` or lower.
Weight decay: `0.02`.
Warmup: 1 epoch or 5 percent steps.
Epochs: start with 3 to 5 on large data.
Loss: cross entropy or focal loss.
Focal gamma: 2.0 if using focal.
Label smoothing: 0.02 to 0.05.

## 078. Suggested Hyperparameters V2
Expert A resolution: 288.
Expert B resolution: 448 if feasible.
Expert A augmentation: moderate.
Expert B augmentation: hard.
Fusion weights: start `0.5/0.5`.
Temperature initial value: `1.0`.
Calibration optimizer: LBFGS or Adam.
Calibration objective: NLL.
Final metric: SN34 approximation.
Final gate: GASBench full.

## 079. Model Package Implementation Notes
Avoid dependency on external DINO code that is not importable in sandbox.
If using `transformers`, include config if needed.
If using `timm`, ensure architecture can be constructed offline.
If using custom modules, define them in `model.py`.
Load weights with `safetensors.torch.load_file`.
Use `strict=True` unless you deliberately handle missing keys.
Set `model.eval()`.
Disable gradients in inference.
Avoid Python features blocked by static analyzer.

## 080. Benchmark Result Review
Open `results.json`.
Open `summary.txt`.
Open `records.parquet`.
Review overall score.
Review binary MCC.
Review binary Brier.
Review per-source accuracy.
Review per-dataset results.
Review runtime.
Review skipped samples.
Review errors.
Review gasstation generator stats if present.
Create a failure CSV.

## 081. Push Checklist
Package exists.
Package hash recorded.
Package unzips cleanly.
Package contains config.
Package contains model code.
Package contains safetensors.
Package passes debug.
Package passes small.
Package completes full.
Package has acceptable runtime.
Wallet exists.
Hotkey exists.
Hotkey is registered.
Correct netuid is selected.
Push command is dry-reviewed.

## 082. Mainnet Checklist
Confirm wallet name.
Confirm hotkey name.
Confirm hotkey registration on netuid 34.
Confirm current chain endpoint.
Confirm model package path.
Confirm local benchmark result path.
Confirm package hash.
Confirm no stale model is selected.
Confirm no audio model is accidentally included with human vertical.
Run push.
Record upload result.
Record model metadata.
Run performance command later.

## 083. Testnet Checklist
Confirm current BitMind testnet netuid.
Local code says testnet UID is 379.
Do not assume old 168 value.
Confirm via current docs or Discord.
Get testnet TAO if needed.
Register hotkey on testnet.
Push test package.
Check performance.
Use testnet to validate workflow.
Do not treat testnet score as mainnet guarantee.

## 084. Weekly Report Template
Report date.
Current deployed model.
New candidate model.
Datasets added.
GAS-Station week added.
Training changes.
Augmentation changes.
Calibration temperature.
Internal validation metrics.
GASBench small metrics.
GASBench full metrics.
GASBench gasstation-only metrics.
Decision: push or hold.
Reason for decision.
Next action.

## 085. Architecture Risks
Two DINOv3 experts may be too heavy.
High resolution may exceed runtime budget.
Package may fail sandbox if imports are not allowed.
Transformers model loading may require external config.
Large safetensors files may upload slowly.
Ensemble may improve MCC but worsen Brier.
Overtraining on GAS-Station may hurt holdouts.
Overtraining on faces may hurt broad domains.
Overtraining on synthetic artifacts may hurt new generators.
Calibration can overfit if validation is too small.

## 086. Mitigations
Start with one expert.
Benchmark runtime early.
Use smaller DINOv3 variant if needed.
Keep model code simple.
Bundle required configs.
Use bf16.
Use no TTA initially.
Use balanced validation.
Use holdout-like internal split.
Use weekly but conservative pushes.
Track every model version.

## 087. What Success Looks Like
Model passes `--debug`.
Model passes `--small`.
Model completes `--full`.
Model has strong MCC.
Model has strong Brier.
Model does not collapse on semisynthetic.
Model does not false-positive real photos heavily.
Model does not fail on GAS-Station.
Model uploads successfully.
Model enters benchmark queue.
Model gets successful performance rows.
Weekly refresh improves or maintains score.

## 088. What Failure Looks Like
Model cannot load in GASBench.
Model uses blocked import.
Model expects float input but receives uint8.
Model returns probabilities instead of logits and calibration suffers.
Model outputs wrong shape.
Model fails entrance exam.
Model times out.
Model has high accuracy but poor Brier.
Model performs well only on one dataset.
Model fails semisynthetic.
Model overfits old GAS-Station.
Model score drops after push.

## 089. Immediate Next Build Tasks
Create `sn34_discriminator` directory.
Create V0 package template.
Run V0 through GASBench debug.
Create image manifest script.
Create image training config.
Create DINOv3 Expert A module.
Create validation metric script.
Create calibration script.
Create packaging script.
Create benchmark runner script.
Train V1.
Benchmark V1.
Then decide push.

## 090. Final Recommendation
Build image-first.
Use binary Safetensors package.
Use two DINOv3 experts as the competitive target.
Train semisynthetic as synthetic.
Evaluate semisynthetic separately.
Optimize SN34 score.
Calibrate every final model.
Run GASBench before every push.
Push only strong models.
Refresh with GAS-Station weekly.
Add video only after image is stable.
Add audio last.

## 091. Minimal Command Timeline
`cd /home/sina/projects/BitMind_discriminator/bitmind-subnet`
`./install.sh --no-system-deps`
`source .venv/bin/activate`
`gascli --help`
`cd /home/sina/projects/BitMind_discriminator/gasbench`
`pip install -e .`
`gasbench --help`
`mkdir -p /home/sina/projects/BitMind_discriminator/sn34_discriminator`
`gasbench run --image-model ./image_detector_v0 --debug`
`gasbench run --image-model ./image_detector_v1 --small`
`gasbench run --image-model ./image_detector_v1 --full`
`zip -r ../image_detector_v1.zip model_config.yaml model.py model.safetensors`
`gascli d push --image-model /path/to/image_detector_v1.zip --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY --netuid 34`
`gascli d perf --wallet-name YOUR_WALLET --wallet-hotkey YOUR_HOTKEY`

## 092. Data Command Ideas
Use GASBench itself for benchmark caching.
Use Hugging Face dataset IDs from YAML for training pulls.
Use `datasets.load_dataset` for parquet datasets.
Use `huggingface_hub.snapshot_download` for archive datasets.
Use sample caps for early experiments.
Use full data only after the training loop is stable.
Use file manifests instead of repeatedly scanning directories.
Use checksum manifests for reproducibility.

## 093. Image Training Order
Train on small curated set first.
Add GAS-Station early.
Add broad real data.
Add broad synthetic data.
Add semisynthetic data.
Add 34data breadth later.
Add hard augmentations later.
Add high resolution later.
Add second expert after first expert is stable.
Add heterogeneous branch only after second expert works.

## 094. Video Training Order
Build frame image baseline.
Train frame classifier on extracted frames.
Aggregate frame logits by mean.
Benchmark quickly.
Add temporal head.
Add semisynthetic video.
Add GAS-Station videos.
Optimize runtime.
Package as video model.
Benchmark video small.
Push only if strong.

## 095. Audio Training Order
Build spectrogram baseline.
Train on balanced real and synthetic audio.
Validate on ASVspoof-style data.
Calibrate.
Benchmark audio small.
Only then consider push.
Do not let audio distract from image.

## 096. Open Questions
Confirm current testnet netuid before use.
Confirm current server-side max model size.
Confirm current allowed import analyzer behavior with chosen DINOv3 implementation.
Confirm whether multiple submissions per modality per hotkey are active server-side.
Confirm practical runtime of two-DINOv3 ensemble in cloud benchmark.
Confirm whether human vertical is worth a separate model.
Confirm whether GAS-Station latest download flag should be used in weekly loop.

## 097. Decision Rules
If package fails debug, fix package.
If package passes debug but fails small, improve model.
If small passes but full fails, inspect dataset failures.
If full is strong but Brier is poor, calibrate.
If MCC is poor, improve data and architecture.
If semisynthetic is poor, oversample semisynthetic.
If real false positives are high, add real data and adjust threshold through calibration.
If synthetic false negatives are high, add recent synthetic and hard negatives.
If runtime is high, reduce resolution or experts.

## 098. Long-Term Architecture
Build a model registry.
Build an experiment registry.
Build a data registry.
Build an artifact registry.
Build an automated weekly data refresh job.
Build an automated benchmark job.
Build an automated report job.
Build a manual approval gate before push.
Never fully automate mainnet push without review.

## 099. End State
The end state is not one model.
The end state is a repeatable SN34 discriminator factory.
It ingests fresh GAS data.
It trains robust detectors.
It calibrates outputs.
It benchmarks locally.
It packages safely.
It pushes selectively.
It monitors performance.
It learns from failures.
It expands from image to video to audio.
It competes continuously.
