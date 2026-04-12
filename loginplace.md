+ test/)
(.venv) ubuntu@uaszolfff:~/drive_new$ python3 -m roadwork_classifier.train.run train --experiment cradiov4h_proof
<frozen runpy>:128: RuntimeWarning: 'roadwork_classifier.train.run' found in sys.modules after import of package 'roadwork_classifier.train', but prior to execution of 'roadwork_classifier.train.run'; this may result in unpredictable behaviour
=== Run: cradiov4h_proof ===
Output directory: runs/cradiov4h_proof
Loading dataset...
Loading local dataset from clean_dataset
Resolving data files: 100%|█████████████████████████████████████████████████████████████████████████████| 10000/10000 [00:00<00:00, 272651.30it/s]
Resolving data files: 100%|███████████████████████████████████████████████████████████████████████████████| 2502/2502 [00:00<00:00, 245482.90it/s]
Downloading data: 100%|████████████████████████████████████████████████████████████████████████████████| 5000/5000 [00:00<00:00, 272874.80files/s]
Downloading data: 100%|█████████████████████████████████████████████████████████████████████████████████| 1251/1251 [00:00<00:00, 98403.55files/s]
Generating train split: 5000 examples [00:00, 15838.45 examples/s]
Generating test split: 1251 examples [00:00, 16089.74 examples/s]
Attaching natix metadata: 100%|█████████████████████████████████████████████████████████████████████| 5000/5000 [00:00<00:00, 17246.05 examples/s]
Attaching natix metadata: 100%|██████████████████████████████████████████████████████████████████████| 1251/1251 [00:00<00:00, 9961.51 examples/s]
Created splits (from train + existing test):
  Train:       4249 (68.0%)
  Val Model:    500 (8.0%)
  Val Calib:    251 (4.0%)
  Test:        1251 (20.0%)
Map: 100%|███████████████████████████████████████████████████████████████████████████████████████████| 4249/4249 [00:00<00:00, 8414.45 examples/s]
Map: 100%|█████████████████████████████████████████████████████████████████████████████████████████████| 500/500 [00:00<00:00, 4148.35 examples/s]
Map: 100%|█████████████████████████████████████████████████████████████████████████████████████████████| 251/251 [00:00<00:00, 2031.34 examples/s]
Map: 100%|███████████████████████████████████████████████████████████████████████████████████████████| 1251/1251 [00:00<00:00, 8639.43 examples/s]
Dataset splits: {'train': 4249, 'val_model': 500, 'val_calib': 251, 'test': 1251}
Building model...
preprocessor_config.json: 100%|██████████████████████████████████████████████████████████████████████████████████| 331/331 [00:00<00:00, 1.71MB/s]
/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/hub.py:247: UserWarning: You are about to download and run code from an untrusted repository. In a future release, this won't be allowed. To add the repository to your trusted list, change the command to load(..., trust_repo=False) and a command prompt will appear asking for an explicit confirmation of trust, or load(..., trust_repo=True), which will assume that the prompt is to be answered with 'yes'. You can also use load(..., trust_repo='check') which will only prompt for confirmation if the repo is not already trusted. This will eventually be the default behaviour
  _check_repo_is_trusted(
Downloading: "https://github.com/NVlabs/RADIO/zipball/main" to /home/ubuntu/.cache/torch/hub/main.zip
Downloading: "https://huggingface.co/nvidia/C-RADIOv4-H/resolve/main/c-radio_v4-h_half.pth.tar?download=true" to /home/ubuntu/.cache/torch/hub/checkpoints/c-radio_v4-h_half.pth.tar
100%|████████████████████████████████████████████████████████████████████████████████████████████████████████| 1.57G/1.57G [00:22<00:00, 73.6MB/s]
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
config.json: 100%|███████████████████████████████████████████████████████████████████████████████████████████████| 537/537 [00:00<00:00, 3.16MB/s]
model.safetensors.index.json: 101kB [00:00, 147MB/s]
Fetching 2 files: 100%|█████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:41<00:00, 20.85s/it]
Download complete: 100%|██████████████████████████████████████████████████████████████████████████████████████| 7.49G/7.49G [00:41<00:00, 179MB/s]
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 3367.60it/s]
preprocessor_config.json: 100%|██████████████████████████████████████████████████████████████████████████████████| 394/394 [00:00<00:00, 2.62MB/s]
The image processor of type `SiglipImageProcessor` is now loaded as a fast processor by default, even if the model checkpoint was saved with a slow processor. This is a breaking change and may produce slightly different outputs. To continue using the slow processor, instantiate this class with `use_fast=False`. 
tokenizer_config.json: 47.2kB [00:00, 132MB/s]
tokenizer.json: 100%|████████████████████████████████████████████████████████████████████████████████████████| 34.4M/34.4M [00:00<00:00, 84.0MB/s]
special_tokens_map.json: 100%|███████████████████████████████████████████████████████████████████████████████████| 636/636 [00:00<00:00, 1.64MB/s]
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Train augmentations: {'num_transforms': 10, 'transforms': [{'name': 'RandomResizedCrop', 'p': 1.0, 'size': (512, 512), 'scale': (0.75, 1.0)}, {'name': 'HorizontalFlip', 'p': 0.5}, {'name': 'VerticalFlip', 'p': 0.3}, {'name': 'Rotate', 'p': 0.4}, {'name': 'ImageCompression', 'p': 0.3}, {'name': 'RandomBrightnessContrast', 'p': 0.5, 'brightness_limit': (-0.2, 0.2), 'contrast_limit': (-0.2, 0.2)}, {'name': 'HueSaturationValue', 'p': 0.3}, {'name': 'GaussianBlur', 'p': 0.15}, {'name': 'Normalize', 'p': 1.0}, {'name': 'ToTensorV2', 'p': 1.0}]}

=== Stage 0: Smoke Test ===
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on VisionTransformer.patch_generator (ViTPatchGenerator).
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
  0%|                                                                                                                     | 0/133 [00:00<?, ?it/s]W0412 20:00:43.336000 11396 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/utils.py:1679] [13/0] Not enough SMs to use max_autotune_gemm mode
[InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
[LoRA Grad Audit] WARNING: 108 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc1.lora_A.default.weight', 'base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc1.lora_B.default.weight', 'base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc2.lora_A.default.weight']
{'loss': '0.3253', 'grad_norm': '1.656', 'learning_rate': '3.714e-05', 'epoch': '0.3763'}                                                         
{'loss': '0.2074', 'grad_norm': '0.7765', 'learning_rate': '8.333e-06', 'epoch': '0.7526'}                                                        
 99%|██████████████████████████████████████████████████████████████████████████████████████████████████████████▏| 132/133 [10:56<00:03,  3.91s/it]/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
{'eval_loss': '0.02589', 'eval_accuracy': '0.93', 'eval_balanced_accuracy': '0.8562', 'eval_mcc': '0.7674', 'eval_precision': '0.9379', 'eval_recall': '0.9776', 'eval_f1': '0.9574', 'eval_auroc': '0.9491', 'eval_best_threshold': '0.33', 'eval_natix_accuracy': '0.904', 'eval_natix_mcc': '0.7223', 'eval_natix_reward_approx': '0.5376', 'eval_natix_accuracy_opt': '0.93', 'eval_natix_mcc_opt': '0.7674', 'eval_natix_reward_opt': '0.6114', 'eval_tp': 393, 'eval_tn': 72, 'eval_fp': 26, 'eval_fn': 9, 'eval_runtime': '31.6', 'eval_samples_per_second': '15.82', 'eval_steps_per_second': '1.994', 'epoch': '1'}
{'train_runtime': '790.8', 'train_samples_per_second': '5.373', 'train_steps_per_second': '0.168', 'train_loss': '0.2531', 'epoch': '1'}          
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████| 133/133 [13:14<00:00,  5.98s/it]
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████| 63/63 [00:28<00:00,  2.21it/s]
Smoke test passed!

=== Stage 1: PEFT Training ===
already passed — skipping.

=== Stage 1: PEFT Training ===
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 3605.88it/s]
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on VisionTransformer.patch_generator (ViTPatchGenerator).
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
Stage 1 param groups: lora=382, head=13, other=0, head_lr=1.50e-04
Starting training from scratch...
  0%|                                                                                                                     | 0/266 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
W0412 20:27:53.889000 27803 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/utils.py:1679] [17/0] Not enough SMs to use max_autotune_gemm mode
[LoRA Grad Audit] WARNING: 108 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc1.lora_A.default.weight', 'base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc1.lora_B.default.weight', 'base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc2.lora_A.default.weight']
=== Stage 1: PEFT Training ===
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 3605.88it/s]
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on VisionTransformer.patch_generator (ViTPatchGenerator).
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
Stage 1 param groups: lora=382, head=13, other=0, head_lr=1.50e-04
Starting training from scratch...
  0%|                                                                                                                     | 0/266 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
W0412 20:27:53.889000 27803 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/utils.py:1679] [17/0] Not enough SMs to use max_autotune_gemm mode
[LoRA Grad Audit] WARNING: 108 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc1.lora_A.default.weight', 'base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc1.lora_B.default.weight', 'base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc2.lora_A.default.weight']
{'loss': '0.3189', 'grad_norm': '0.9072', 'learning_rate': '4.754e-05', 'epoch': '0.3763'}                                                        
{'loss': '0.2081', 'grad_norm': '0.6924', 'learning_rate': '3.705e-05', 'epoch': '0.7526'}  