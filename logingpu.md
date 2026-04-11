to-detected)
C-RADIOv4 nearest supported resolution: 512x512
Train augmentations: {'num_transforms': 10, 'transforms': [{'name': 'RandomResizedCrop', 'p': 1.0, 'size': (512, 512), 'scale': (0.75, 1.0)}, {'name': 'HorizontalFlip', 'p': 0.5}, {'name': 'VerticalFlip', 'p': 0.3}, {'name': 'Rotate', 'p': 0.4}, {'name': 'ImageCompression', 'p': 0.3}, {'name': 'RandomBrightnessContrast', 'p': 0.5, 'brightness_limit': (-0.2, 0.2), 'contrast_limit': (-0.2, 0.2)}, {'name': 'HueSaturationValue', 'p': 0.3}, {'name': 'GaussianBlur', 'p': 0.15}, {'name': 'Normalize', 'p': 1.0}, {'name': 'ToTensorV2', 'p': 1.0}]}

=== Stage 0: Smoke Test ===
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on ViTPatchGenerator.
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
  0%|                                                                                                                     | 0/133 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False


0.5, 'brightness_limit': (-0.2, 0.2), 'contrast_limit': (-0.2, 0.2)}, {'name': 'HueSaturationValue', 'p': 0.3}, {'name': 'GaussianBlur', 'p': 0.15}, {'name': 'Normalize', 'p': 1.0}, {'name': 'ToTensorV2', 'p': 1.0}]}

=== Stage 0: Smoke Test ===
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on ViTPatchGenerator.
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
  0%|                                                                                                                     | 0/133 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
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

ssifier/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
Online softmax is disabled on the fly since Inductor decides to
split the reduction. Cut an issue to PyTorch if this is an
important use case and you want to speed it up with online
softmax.

  warnings.warn(e/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/lowering.py:7627: UserWarning: 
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
orchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on ViTPatchGenerator.
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
Stage 1 param groups: lora=0, head=13, other=0, head_lr=1.50e-04
Starting training from scratch...
  0%|                                                                                                                    | 0/1330 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False

[LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.model.blocks.0.attn.qkv.lora_A.default.weight', 'base_model.model.model.blocks.0.attn.qkv.lora_B.default.weight', 'base_model.model.model.blocks.0.attn.proj.lora_A.default.weight']
=== Stage 1: PEFT Training ===
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 3825.83it/s]
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on ViTPatchGenerator.
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
Stage 1 param groups: lora=0, head=13, other=0, head_lr=1.50e-04
Starting training from scratch...
  0%|                                                                                                                    | 0/1330 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
[LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.model.blocks.0.attn.qkv.lora_A.default.weight', 'base_model.model.model.blocks.0.attn.qkv.lora_B.default.weight', 'base_model.model.model.blocks.0.attn.proj.lora_A.default.weight']

=== Stage 1: PEFT Training ===
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 3825.83it/s]
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on ViTPatchGenerator.
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
Stage 1 param groups: lora=0, head=13, other=0, head_lr=1.50e-04
Starting training from scratch...
  0%|                                                                                                                    | 0/1330 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
[LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.model.blocks.0.attn.qkv.lora_A.default.weight', 'base_model.model.model.blocks.0.attn.qkv.lora_B.default.weight', 'base_model.model.model.blocks.0.attn.proj.lora_A.default.weight']
{'loss': '0.3932', 'grad_norm': '0.1863', 'learning_rate': '0.0001114', 'epoch': '0.3763'}   Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 3825.83it/s]
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on ViTPatchGenerator.
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
Stage 1 param groups: lora=0, head=13, other=0, head_lr=1.50e-04
Starting training from scratch...
  0%|                                                                                                                    | 0/1330 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
[LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.model.blocks.0.attn.qkv.lora_A.default.weight', 'base_model.model.model.blocks.0.attn.qkv.lora_B.default.weight', 'base_model.model.model.blocks.0.attn.proj.lora_A.default.weight']
{'loss': '0.3932', 'grad_norm': '0.1863', 'learning_rate': '0.0001114', 'epoch': '0.3763'}                                                        
{'loss': '0.2684', 'grad_norm': '0.1128', 'learning_rate': '0.0001497', 'epoch': '0.7526'}                                                        
{'eval_loss': '0.02947', 'eval_accuracy': '0.894', 'eval_balanced_accuracy': '0.8955', 'eval_mcc': '0.7141', 'eval_precision': '0.9729', 'eval_recall': '0.893', 'eval_f1': '0.9313', 'eval_auroc': '0.9367', 'eval_best_threshold': '0.48', 'eval_natix_accuracy': '0.87', 'eval_natix_mcc': '0.6686', 'eval_natix_reward_approx': '0.4553', 'eval_natix_accuracy_opt': '0.894', 'eval_natix_mcc_opt': '0.7141', 'eval_natix_reward_opt': '0.5198', 'eval_tp': 359, 'eval_tn': 88, 'eval_fp': 10, 'eval_fn': 43, 'eval_runtime': '18.88', 'eval_samples_per_second': '26.48', 'eval_steps_per_second': '3.336', 'epoch': '1'}
 10%|██████████▍                                                                                             | 133/1330 [08:49<8:28:56, 25.51s/it]
                                                         