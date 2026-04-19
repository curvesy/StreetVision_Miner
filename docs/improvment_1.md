ssifier_v1/runbook_v1.md
ubuntu@xiurlxkdw:~/Drive_new$   export ROADWORK_REPO=~/Drive_new/roadwork_classifier_v1
  export ROADWORK_RUNS=~/runs/roadwork_v1
  export NATIX_ROOT=~/data/natix
  cd "$ROADWORK_REPO"
  pwd
/home/ubuntu/Drive_new/roadwork_classifier_v1
ubuntu@xiurlxkdw:~/Drive_new/roadwork_classifier_v1$ PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main config-check \
    --config conf/experiments/a6000_natix_baseline.yaml

  PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main validate-data \
    --config conf/experiments/a6000_natix_baseline.yaml

  PYTHONPATH=src .venv/bin/python -m roadwork_classifier_v1.cli.main gpu-smoke \ 
    --config conf/experiments/a6000_natix_baseline.yaml \
    --max-samples 128
[config-check] OK: conf/experiments/a6000_natix_baseline.yaml
[config-check] model.feature_mode=dual
[config-check] peft.method=lora, r=64, targets=4
[config-check] train.stage1.scheduler=wsd, epochs=60
[config-check] data.dataset=natix, tta.views=4
{'run_dir': '/home/ubuntu/runs/roadwork_v1/a6000_natix_baseline', 'splits': {'train': 96, 'val_model': 12, 'val_calib': 6, 'test': 14}, 'dataset_version': {'dataset_version': 'manifest', 'manifest_path': '/home/ubuntu/data/natix/manifest.jsonl', 'manifest_sha256': '81883ab0133d089aab7b553cd167ea094768ed5fa4a9fb1b81c69a433dca648f'}, 'manifest_validation': {'total': 128, 'missing_paths': [], 'duplicate_sha256': [], 'passed': True}, 'leakage': {'passed': True, 'collisions': []}}
config.json: 7.39kB [00:00, 29.0MB/s]
hf_model.py: 7.93kB [00:00, 27.0MB/s]
adaptor_base.py: 1.69kB [00:00, 10.2MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- adaptor_base.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
adaptor_attn.py: 1.80kB [00:00, 7.68MB/s]
adaptor_mlp.py: 4.03kB [00:00, 18.4MB/s]
enable_spectral_reparam.py: 11.0kB [00:00, 48.5MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- enable_spectral_reparam.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- adaptor_mlp.py
- enable_spectral_reparam.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- adaptor_attn.py
- adaptor_mlp.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
forward_intermediates.py: 5.60kB [00:00, 14.7MB/s]
feature_normalizer.py: 4.40kB [00:00, 10.7MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- feature_normalizer.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- forward_intermediates.py
- feature_normalizer.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
enable_damp.py: 1.29kB [00:00, 8.49MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- enable_damp.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
enable_cpe_support.py: 6.56kB [00:00, 29.0MB/s]
dual_hybrid_vit.py: 7.18kB [00:00, 20.2MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- dual_hybrid_vit.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
extra_models.py: 5.76kB [00:00, 32.0MB/s]
input_conditioner.py: 1.49kB [00:00, 4.45MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- input_conditioner.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- extra_models.py
- input_conditioner.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
vit_patch_generator.py: 11.5kB [00:00, 35.5MB/s]
cls_token.py: 1.79kB [00:00, 12.0MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- cls_token.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- vit_patch_generator.py
- cls_token.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- enable_cpe_support.py
- dual_hybrid_vit.py
- extra_models.py
- vit_patch_generator.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
radio_model.py: 14.0kB [00:00, 64.8MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- radio_model.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
vitdet.py: 6.32kB [00:00, 18.4MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- vitdet.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
open_clip_adaptor.py: 1.62kB [00:00, 5.78MB/s]
adaptor_generic.py: 3.75kB [00:00, 18.0MB/s]
adaptor_module_factory.py: 3.28kB [00:00, 18.1MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- adaptor_module_factory.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- adaptor_generic.py
- adaptor_module_factory.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
adaptor_registry.py: 1.37kB [00:00, 9.65MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- adaptor_registry.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
utils.py: 1.11kB [00:00, 8.02MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- utils.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- open_clip_adaptor.py
- adaptor_generic.py
- adaptor_registry.py
- utils.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
eradio_model.py: 58.3kB [00:00, 157MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- eradio_model.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
common.py: 7.16kB [00:00, 22.3MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- common.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
siglip2_adaptor.py: 3.31kB [00:00, 22.4MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- siglip2_adaptor.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
dinov2_arch.py: 35.5kB [00:00, 47.0MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- dinov2_arch.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
extra_timm_models.py: 9.89kB [00:00, 43.2MB/s]
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- extra_timm_models.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
A new version of the following files was downloaded from https://huggingface.co/nvidia/C-RADIOv4-H:
- hf_model.py
- adaptor_base.py
- adaptor_attn.py
- forward_intermediates.py
- enable_damp.py
- enable_cpe_support.py
- radio_model.py
- vitdet.py
- open_clip_adaptor.py
- eradio_model.py
- common.py
- siglip2_adaptor.py
- dinov2_arch.py
- extra_timm_models.py
. Make sure to double-check they do not contain any added malicious code. To avoid downloading new versions of the code file, you can pin a revision.
model.safetensors: 100%|████████████████████| 2.61G/2.61G [00:06<00:00, 419MB/s]
The repository NVlabs_RADIO does not belong to the list of trusted repositories and as such cannot be downloaded. Do you trust this repository and wish to add it to the trusted list of repositories (y/N)?y
Downloading: "https://github.com/NVlabs/RADIO/zipball/main" to /home/ubuntu/cache/torch/hub/main.zip
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:29: UserWarning: Overwriting vit_tiny_patch14_224 in registry with radio.extra_timm_models.vit_tiny_patch14_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:38: UserWarning: Overwriting vit_small_patch14_224 in registry with radio.extra_timm_models.vit_small_patch14_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:47: UserWarning: Overwriting vit_base_patch14_224 in registry with radio.extra_timm_models.vit_base_patch14_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:57: UserWarning: Overwriting vit_base_patch16_v2_224 in registry with radio.extra_timm_models.vit_base_patch16_v2_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:71: UserWarning: Overwriting vit_large_patch16_v2_224 in registry with radio.extra_timm_models.vit_large_patch16_v2_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:86: UserWarning: Overwriting vit_so400m_patch16_224 in registry with radio.extra_timm_models.vit_so400m_patch16_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:100: UserWarning: Overwriting vit_so400m_v2_patch16_224 in registry with radio.extra_timm_models.vit_so400m_v2_patch16_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:120: UserWarning: Overwriting vit_huge_patch16_224 in registry with radio.extra_timm_models.vit_huge_patch16_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:133: UserWarning: Overwriting vit_huge_patch16_224_mlpnorm in registry with radio.extra_timm_models.vit_huge_patch16_224_mlpnorm. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:146: UserWarning: Overwriting vit_giant_patch16_224 in registry with radio.extra_timm_models.vit_giant_patch16_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:157: UserWarning: Overwriting vit_bigG_patch14_224 in registry with radio.extra_timm_models.vit_bigG_patch14_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_timm_models.py:217: UserWarning: Overwriting vit_large_dyt_patch16_224 in registry with radio.extra_timm_models.vit_large_dyt_patch16_224. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_models.py:79: UserWarning: Overwriting paligemma_896_student in registry with radio.extra_models.paligemma_896_student. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_models.py:203: UserWarning: Overwriting dino_v2_l_student in registry with radio.extra_models.dino_v2_l_student. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/extra_models.py:207: UserWarning: Overwriting dino_v2_g_student in registry with radio.extra_models.dino_v2_g_student. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/dual_hybrid_vit.py:189: UserWarning: Overwriting hybrid_base in registry with radio.dual_hybrid_vit.hybrid_base. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/dual_hybrid_vit.py:198: UserWarning: Overwriting hybrid_large in registry with radio.dual_hybrid_vit.hybrid_large. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/dual_hybrid_vit.py:207: UserWarning: Overwriting hybrid_huge in registry with radio.dual_hybrid_vit.hybrid_huge. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/eradio_model.py:1298: UserWarning: Overwriting eradio_large_fullres_ws16 in registry with radio.eradio_model.eradio_large_fullres_ws16. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/eradio_model.py:1323: UserWarning: Overwriting eradio_xxxtiny in registry with radio.eradio_model.eradio_xxxtiny. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/eradio_model.py:1347: UserWarning: Overwriting eradio_xxxtiny_8x_ws12 in registry with radio.eradio_model.eradio_xxxtiny_8x_ws12. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/eradio_model.py:1372: UserWarning: Overwriting eradio_xxxtiny_8x_ws16 in registry with radio.eradio_model.eradio_xxxtiny_8x_ws16. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/radio/eradio_model.py:1396: UserWarning: Overwriting eradio in registry with radio.eradio_model.eradio. This is because the name being registered conflicts with an existing name. Please check if this is not expected.
  @register_model
Downloading: "https://huggingface.co/nvidia/C-RADIOv4-H/resolve/main/c-radio_v4-h_half.pth.tar?download=true" to /home/ubuntu/cache/torch/hub/checkpoints/c-radio_v4-h_half.pth.tar
100%|███████████████████████████████████████| 1.57G/1.57G [00:05<00:00, 289MB/s]
/home/ubuntu/cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
config.json: 100%|█████████████████████████████| 537/537 [00:00<00:00, 4.73MB/s]
model.safetensors.index.json: 101kB [00:00, 36.9MB/s]
Fetching 2 files: 100%|███████████████████████████| 2/2 [00:19<00:00,  9.95s/it]
Download complete: 100%|████████████████████| 7.49G/7.49G [00:19<00:00, 376MB/s]
Loading weights: 100%|████████████████████| 1096/1096 [00:00<00:00, 4475.48it/s]
preprocessor_config.json: 100%|████████████████| 394/394 [00:00<00:00, 2.90MB/s]
tokenizer_config.json: 47.2kB [00:00, 96.8MB/s]
tokenizer.json: 100%|██████████████████████| 34.4M/34.4M [00:00<00:00, 42.5MB/s]
special_tokens_map.json: 100%|█████████████████| 636/636 [00:00<00:00, 7.09MB/s]
preprocessor_config.json: 100%|████████████████| 331/331 [00:00<00:00, 3.13MB/s]
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/home/ubuntu/Drive_new/roadwork_classifier_v1/src/roadwork_classifier_v1/cli/main.py", line 9, in <module>
    main()
  File "/home/ubuntu/Drive_new/roadwork_classifier_v1/src/roadwork_classifier_v1/cli/app.py", line 102, in main
    handle_gpu_smoke(
  File "/home/ubuntu/Drive_new/roadwork_classifier_v1/src/roadwork_classifier_v1/cli/gpu_smoke.py", line 46, in handle_gpu_smoke
    smoke_metrics = run_smoke_stage(config, datasets)
                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/Drive_new/roadwork_classifier_v1/src/roadwork_classifier_v1/train/pipeline.py", line 72, in run_smoke_stage
    trainer = build_trainer(
              ^^^^^^^^^^^^^^
  File "/home/ubuntu/Drive_new/roadwork_classifier_v1/src/roadwork_classifier_v1/train/trainer_factory.py", line 51, in build_trainer
    return Trainer(
           ^^^^^^^^
  File "/home/ubuntu/Drive_new/roadwork_classifier_v1/.venv/lib/python3.12/site-packages/transformers/trainer.py", line 599, in __init__
    self.model.config.use_cache = self.args.use_cache
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/Drive_new/roadwork_classifier_v1/.venv/lib/python3.12/site-packages/pydantic/main.py", line 1048, in __setattr__
    elif (setattr_handler := self._setattr_handler(name, value)) is not None:
                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/ubuntu/Drive_new/roadwork_classifier_v1/.venv/lib/python3.12/site-packages/pydantic/main.py", line 1095, in _setattr_handler
    raise ValueError(f'"{cls.__name__}" object has no field "{name}"')
ValueError: "ModelConfig" object has no field "use_cache"
