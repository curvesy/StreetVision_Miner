lassifier.train.run'; this may result in unpredictable behaviour
=== Run: cradiov4h_proof ===
Output directory: runs/cradiov4h_proof
Loading dataset...
Loading local dataset from clean_dataset
Resolving data files: 100%|█████████████████████████████████████████████████████████████████████████████| 10000/10000 [00:00<00:00, 445955.85it/s]
Resolving data files: 100%|███████████████████████████████████████████████████████████████████████████████| 2502/2502 [00:00<00:00, 390683.47it/s]
Attaching natix metadata: 10000 examples [00:00, 26375.49 examples/s]                                                                             
Attaching natix metadata: 2502 examples [00:00, 15463.00 examples/s]                                                                              
Created splits (from train + existing test):
  Train:       4249 (68.0%)
  Val Model:    500 (8.0%)
  Val Calib:    251 (4.0%)
  Test:        1251 (20.0%)
Dataset splits: {'train': 4249, 'val_model': 500, 'val_calib': 251, 'test': 1251}
Building model...
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 2066.07it/s]
The image processor of type `SiglipImageProcessor` is now loaded as a fast processor by default, even if the model checkpoint was saved with a slow processor. This is a breaking change and may produce slightly different outputs. To continue using the slow processor, instantiate this class with `use_fast=False`. 
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Train augmentations: {'num_transforms': 10, 'transforms': [{'name': 'RandomResizedCrop', 'p': 1.0, 'size': (512, 512), 'scale': (0.75, 1.0)}, {'name': 'HorizontalFlip', 'p': 0.5}, {'name': 'VerticalFlip', 'p': 0.3}, {'name': 'Rotate', 'p': 0.4}, {'name': 'ImageCompression', 'p': 0.3}, {'name': 'RandomBrightnessContrast', 'p': 0.5, 'brightness_limit': (-0.2, 0.2), 'contrast_limit': (-0.2, 0.2)}, {'name': 'HueSaturationValue', 'p': 0.3}, {'name': 'GaussianBlur', 'p': 0.15}, {'name': 'Normalize', 'p': 1.0}, {'name': 'ToTensorV2', 'p': 1.0}]}
Smoke test already passed — skipping.

=== Stage 1: PEFT Training ===
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 3498.17it/s]
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
=== Stage 1: PEFT Training ===
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 3498.17it/s]
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Registered manual input-grad hook on VisionTransformer.patch_generator (ViTPatchGenerator).
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
Stage 1 param groups: lora=382, head=13, other=0, head_lr=1.50e-04
Starting training from scratch...
  0%|                                                                                                                     | 0/266 [00:00<?, ?it/s][InputGradHook] Fired on ViTPatchGenerator; output.requires_grad=False
W0412 21:12:53.071000 28551 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/utils.py:1679] [17/0] Not enough SMs to use max_autotune_gemm mode
[LoRA Grad Audit] WARNING: 108 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc1.lora_A.default.weight', 'base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc1.lora_B.default.weight', 'base_model.model.adaptors.siglip2-g.text_model.encoder.layers.0.mlp.fc2.lora_A.default.weight']
{'loss': '0.3066', 'grad_norm': '1.537', 'learning_rate': '4.754e-05', 'epoch': '0.3763'}                                                         
{'loss': '0.2071', 'grad_norm': '1.21', 'learning_rate': '3.705e-05', 'epoch': '0.7526'}                                                          
{'eval_loss': '0.0241', 'eval_accuracy': '0.932', 'eval_balanced_accuracy': '0.8998', 'eval_mcc': '0.7878', 'eval_precision': '0.9623', 'eval_recall': '0.9527', 'eval_f1': '0.9575', 'eval_auroc': '0.9595', 'eval_best_threshold': '0.47', 'eval_natix_accuracy': '0.928', 'eval_natix_mcc': '0.7773', 'eval_natix_reward_approx': '0.6198', 'eval_natix_accuracy_opt': '0.932', 'eval_natix_mcc_opt': '0.7878', 'eval_natix_reward_opt': '0.6358', 'eval_tp': 383, 'eval_tn': 83, 'eval_fp': 15, 'eval_fn': 19, 'eval_runtime': '31.8', 'eval_samples_per_second': '15.73', 'eval_steps_per_second': '1.981', 'epoch': '1'}
 50%|████████████████████████████████████████████████████▌                                                    | 133/266 [14:28<1:05:13, 29.43s/itKilled                                               