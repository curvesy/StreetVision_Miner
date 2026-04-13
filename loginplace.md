ult behaviour
  _check_repo_is_trusted(
Downloading: "https://github.com/NVlabs/RADIO/zipball/main" to /home/ubuntu/.cache/torch/hub/main.zip
Downloading: "https://huggingface.co/nvidia/C-RADIOv4-H/resolve/main/c-radio_v4-h_half.pth.tar?download=true" to /home/ubuntu/.cache/torch/hub/checkpoints/c-radio_v4-h_half.pth.tar
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████| 1.57G/1.57G [00:13<00:00, 121MB/s]
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
config.json: 100%|███████████████████████████████████████████████████████████████████████████████████████████████| 537/537 [00:00<00:00, 4.12MB/s]
model.safetensors.index.json: 101kB [00:00, 175MB/s]
Fetching 2 files: 100%|█████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:33<00:00, 16.59s/it]
Download complete: 100%|██████████████████████████████████████████████████████████████████████████████████████| 7.49G/7.49G [00:33<00:00, 225MB/s]
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 4331.78it/s]
preprocessor_config.json: 100%|██████████████████████████████████████████████████████████████████████████████████| 394/394 [00:00<00:00, 2.38MB/s]
The image processor of type `SiglipImageProcessor` is now loaded as a fast processor by default, even if the model checkpoint was saved with a slow processor. This is a breaking change and may produce slightly different outputs. To continue using the slow processor, instantiate this class with `use_fast=False`. 
tokenizer_config.json: 47.2kB [00:00, 60.5MB/s]
tokenizer.json: 100%|████████████████████████████████████████████████████████████████████████████████████████| 34.4M/34.4M [00:00<00:00, 42.5MB/s]
special_tokens_map.json: 100%|███████████████████████████████████████████████████████████████████████████████████| 636/636 [00:00<00:00, 3.39MB/s]
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Train augmentations: {'num_transforms': 10, 'transforms': [{'name': 'RandomResizedCrop', 'p': 1.0, 'size': (512, 512), 'scale': (0.75, 1.0)}, {'name': 'HorizontalFlip', 'p': 0.5}, {'name': 'VerticalFlip', 'p': 0.3}, {'name': 'Rotate', 'p': 0.4}, {'name': 'ImageCompression', 'p': 0.3}, {'name': 'RandomBrightnessContrast', 'p': 0.5, 'brightness_limit': (-0.2, 0.2), 'contrast_limit': (-0.2, 0.2)}, {'name': 'HueSaturationValue', 'p': 0.3}, {'name': 'GaussianBlur', 'p': 0.15}, {'name': 'Normalize', 'p': 1.0}, {'name': 'ToTensorV2', 'p': 1.0}]}

=== Stage 0: Smoke Test ===
Resolved target modules: ['model.blocks.0.attn.qkv', 'model.blocks.0.attn.proj', 'model.blocks.0.mlp.fc1', 'model.blocks.0.mlp.fc2', 'model.blocks.1.attn.qkv', 'model.blocks.1.attn.proj', 'model.blocks.1.mlp.fc1', 'model.blocks.1.mlp.fc2', 'model.blocks.2.attn.qkv', 'model.blocks.2.attn.proj', 'model.blocks.2.mlp.fc1', 'model.blocks.2.mlp.fc2', 'model.blocks.3.attn.qkv', 'model.blocks.3.attn.proj', 'model.blocks.3.mlp.fc1', 'model.blocks.3.mlp.fc2', 'model.blocks.4.attn.qkv', 'model.blocks.4.attn.proj', 'model.blocks.4.mlp.fc1', 'model.blocks.4.mlp.fc2', 'model.blocks.5.attn.qkv', 'model.blocks.5.attn.proj', 'model.blocks.5.mlp.fc1', 'model.blocks.5.mlp.fc2', 'model.blocks.6.attn.qkv', 'model.blocks.6.attn.proj', 'model.blocks.6.mlp.fc1', 'model.blocks.6.mlp.fc2', 'model.blocks.7.attn.qkv', 'model.blocks.7.attn.proj', 'model.blocks.7.mlp.fc1', 'model.blocks.7.mlp.fc2', 'model.blocks.8.attn.qkv', 'model.blocks.8.attn.proj', 'model.blocks.8.mlp.fc1', 'model.blocks.8.mlp.fc2', 'model.blocks.9.attn.qkv', 'model.blocks.9.attn.proj', 'model.blocks.9.mlp.fc1', 'model.blocks.9.mlp.fc2', 'model.blocks.10.attn.qkv', 'model.blocks.10.attn.proj', 'model.blocks.10.mlp.fc1', 'model.blocks.10.mlp.fc2', 'model.blocks.11.attn.qkv', 'model.blocks.11.attn.proj', 'model.blocks.11.mlp.fc1', 'model.blocks.11.mlp.fc2', 'model.blocks.12.attn.qkv', 'model.blocks.12.attn.proj', 'model.blocks.12.mlp.fc1', 'model.blocks.12.mlp.fc2', 'model.blocks.13.attn.qkv', 'model.blocks.13.attn.proj', 'model.blocks.13.mlp.fc1', 'model.blocks.13.mlp.fc2', 'model.blocks.14.attn.qkv', 'model.blocks.14.attn.proj', 'model.blocks.14.mlp.fc1', 'model.blocks.14.mlp.fc2', 'model.blocks.15.attn.qkv', 'model.blocks.15.attn.proj', 'model.blocks.15.mlp.fc1', 'model.blocks.15.mlp.fc2', 'model.blocks.16.attn.qkv', 'model.blocks.16.attn.proj', 'model.blocks.16.mlp.fc1', 'model.blocks.16.mlp.fc2', 'model.blocks.17.attn.qkv', 'model.blocks.17.attn.proj', 'model.blocks.17.mlp.fc1', 'model.blocks.17.mlp.fc2', 'model.blocks.18.attn.qkv', 'model.blocks.18.attn.proj', 'model.blocks.18.mlp.fc1', 'model.blocks.18.mlp.fc2', 'model.blocks.19.attn.qkv', 'model.blocks.19.attn.proj', 'model.blocks.19.mlp.fc1', 'model.blocks.19.mlp.fc2', 'model.blocks.20.attn.qkv', 'model.blocks.20.attn.proj', 'model.blocks.20.mlp.fc1', 'model.blocks.20.mlp.fc2', 'model.blocks.21.attn.qkv', 'model.blocks.21.attn.proj', 'model.blocks.21.mlp.fc1', 'model.blocks.21.mlp.fc2', 'model.blocks.22.attn.qkv', 'model.blocks.22.attn.proj', 'model.blocks.22.mlp.fc1', 'model.blocks.22.mlp.fc2', 'model.blocks.23.attn.qkv', 'model.blocks.23.attn.proj', 'model.blocks.23.mlp.fc1', 'model.blocks.23.mlp.fc2', 'model.blocks.24.attn.qkv', 'model.blocks.24.attn.proj', 'model.blocks.24.mlp.fc1', 'model.blocks.24.mlp.fc2', 'model.blocks.25.attn.qkv', 'model.blocks.25.attn.proj', 'model.blocks.25.mlp.fc1', 'model.blocks.25.mlp.fc2', 'model.blocks.26.attn.qkv', 'model.blocks.26.attn.proj', 'model.blocks.26.mlp.fc1', 'model.blocks.26.mlp.fc2', 'model.blocks.27.attn.qkv', 'model.blocks.27.attn.proj', 'model.blocks.27.mlp.fc1', 'model.blocks.27.mlp.fc2', 'model.blocks.28.attn.qkv', 'model.blocks.28.attn.proj', 'model.blocks.28.mlp.fc1', 'model.blocks.28.mlp.fc2', 'model.blocks.29.attn.qkv', 'model.blocks.29.attn.proj', 'model.blocks.29.mlp.fc1', 'model.blocks.29.mlp.fc2', 'model.blocks.30.attn.qkv', 'model.blocks.30.attn.proj', 'model.blocks.30.mlp.fc1', 'model.blocks.30.mlp.fc2', 'model.blocks.31.attn.qkv', 'model.blocks.31.attn.proj', 'model.blocks.31.mlp.fc1', 'model.blocks.31.mlp.fc2']
Registered manual input-grad hook on VisionTransformer.patch_generator (ViTPatchGenerator).
trainable params: 10,485,760 || all params: 1,448,532,112 || trainable%: 0.7239
  0%|                                                                                                                     | 0/133 [00:00<?, ?it/s]W0412 23:22:22.899000 2752 .venv/lib/python3.12/site-packages/torch/_inductor/utils.py:1679] [13/0] Not enough SMs to use max_autotune_gemm mode
[InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
/home/ubuntu/drive_new/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
/home/ubuntu/drive_new/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  ctor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
/home/ubuntu/drive_new/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
[LoRA Grad Audit] OK: all 256 LoRA tensors have gradients.
ctor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
/home/ubuntu/drive_new/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
[LoRA Grad Audit] OK: all 256 LoRA tensors have gradients.
/home/ubuntu/drive_new/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(
{'eval_loss': '0.02669', 'eval_accuracy': '0.928', 'eval_balanced_accuracy': '0.8703', 'eval_mcc': '0.7653', 'eval_precision': '0.9463', 'eval_recall': '0.9652', 'eval_f1': '0.9557', 'eval_auroc': '0.9459', 'eval_best_threshold': '0.45', 'eval_natix_accuracy': '0.918', 'eval_natix_mcc': '0.7429', 'eval_natix_reward_approx': '0.5727', 'eval_natix_accuracy_opt': '0.928', 'eval_natix_mcc_opt': '0.7653', 'eval_natix_reward_opt': '0.6069', 'eval_tp': 388, 'eval_tn': 76, 'eval_fp': 22, 'eval_fn': 14, 'eval_runtime': '30.41', 'eval_samples_per_second': '16.44', 'eval_steps_per_second': '2.072', 'epoch': '1'}
{'train_runtime': '731.4', 'train_samples_per_second': '5.809', 'train_steps_per_second': '0.182', 'train_loss': '0.2767', 'epoch': '1'}          
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████| 133/133 [12:13<00:00,  5.51s/it]
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████| 63/63 [00:27<00:00,  2.30it/s]
Smoke test passed!

=== Stage 1: PEFT Training ===
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
s.28.attn.proj', 'model.blocks.28.mlp.fc1', 'model.blocks.28.mlp.fc2', 'model.blocks.29.attn.qkv', 'model.blocks.29.attn.proj', 'model.blocks.29.mlp.fc1', 'model.blocks.29.mlp.fc2', 'model.blocks.30.attn.qkv', 'model.blocks.30.attn.proj', 'model.blocks.30.mlp.fc1', 'model.blocks.30.mlp.fc2', 'model.blocks.31.attn.qkv', 'model.blocks.31.attn.proj', 'model.blocks.31.mlp.fc1', 'model.blocks.31.mlp.fc2']
Registered manual input-grad hook on VisionTransformer.patch_generator (ViTPatchGenerator).
trainable params: 10,485,760 || all params: 1,448,532,112 || trainable%: 0.7239
Stage 1 param groups: lora=256, head=13, other=0, head_lr=1.50e-04
Starting training from scratch...
  0%|                                                                                                                     | 0/266 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False

s.28.attn.proj', 'model.blocks.28.mlp.fc1', 'model.blocks.28.mlp.fc2', 'model.blocks.29.attn.qkv', 'model.blocks.29.attn.proj', 'model.blocks.29.mlp.fc1', 'model.blocks.29.mlp.fc2', 'model.blocks.30.attn.qkv', 'model.blocks.30.attn.proj', 'model.blocks.30.mlp.fc1', 'model.blocks.30.mlp.fc2', 'model.blocks.31.attn.qkv', 'model.blocks.31.attn.proj', 'model.blocks.31.mlp.fc1', 'model.blocks.31.mlp.fc2']
Registered manual input-grad hook on VisionTransformer.patch_generator (ViTPatchGenerator).
trainable params: 10,485,760 || all params: 1,448,532,112 || trainable%: 0.7239
Stage 1 param groups: lora=256, head=13, other=0, head_lr=1.50e-04
Starting training from scratch...
  0%|                                                                                                                     | 0/266 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False

 on ViTPatchGenerator; output.requires_grad=False
[LoRA Grad Audit] OK: all 256 LoRA tensors have gradients.
 on ViTPatchGenerator; output.requires_grad=False
[LoRA Grad Audit] OK: all 256 LoRA tensors have gradients.
  0%|                                                                                                                     | 0/266 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
[LoRA Grad Audit] OK: all 256 LoRA tensors have gradients.
{'loss': '0.3152', 'grad_norm': '0.7838', 'learning_rate': '4.754e-05', 'epoch': '0.3763'}                                                        
{'loss': '0.2125', 'grad_norm': '0.523', 'learning_rate': '3.705e-05', 'epoch': '0.7526'}                                                         
{'eval_loss': '0.02441', 'eval_accuracy': '0.934', 'eval_balanced_accuracy': '0.8818', 'eval_mcc': '0.7856', 'eval_precision': '0.9511', 'eval_recall': '0.9677', 'eval_f1': '0.9593', 'eval_auroc': '0.956', 'eval_best_threshold': '0.43', 'eval_natix_accuracy': '0.92', 'eval_natix_mcc': '0.757', 'eval_natix_reward_approx': '0.5895', 'eval_natix_accuracy_opt': '0.934', 'eval_natix_mcc_opt': '0.7856', 'eval_natix_reward_opt': '0.6356', 'eval_tp': 389, 'eval_tn': 78, 'eval_fp': 20, 'eval_fn': 13, 'eval_runtime': '30.64', 'eval_samples_per_second': '16.32', 'eval_steps_per_second': '2.056', 'epoch': '1'}
 50%|████████████████████████████████████████████████████▌                                                    | 133/266 [14:34<1:04:38, 29.16s/itKilled                                             
