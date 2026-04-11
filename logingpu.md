Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 4142.99it/s]
The image processor of type `SiglipImageProcessor` is now loaded as a fast processor by default, even if the model checkpoint was saved with a slow processor. This is a breaking change and may produce slightly different outputs. To continue using the slow processor, instantiate this class with `use_fast=False`. 
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Train augmentations: {'num_transforms': 10, 'transforms': [{'name': 'RandomResizedCrop', 'p': 1.0, 'size': (512, 512), 'scale': (0.75, 1.0)}, {'name': 'HorizontalFlip', 'p': 0.5}, {'name': 'VerticalFlip', 'p': 0.3}, {'name': 'Rotate', 'p': 0.4}, {'name': 'ImageCompression', 'p': 0.3}, {'name': 'RandomBrightnessContrast', 'p': 0.5, 'brightness_limit': (-0.2, 0.2), 'contrast_limit': (-0.2, 0.2)}, {'name': 'HueSaturationValue', 'p': 0.3}, {'name': 'GaussianBlur', 'p': 0.15}, {'name': 'Normalize', 'p': 1.0}, {'name': 'ToTensorV2', 'p': 1.0}]}

=== Stage 0: Smoke Test ===
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Warning: no input embedding stem found; gradient checkpointing may fail.
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
  0%|                                                                                                                     | 0/133 [00:00<?, ?it/s][LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.model.blocks.0.attn.qkv.lora_A.default.weight', 'base_model.model.model.blocks.0.attn.qkv.lora_B.default.weight', 'base_model.model.model.blocks.0.attn.proj.lora_A.default.weight']
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main
/home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main/hubconf.py:80: UserWarning: Unexpected keys in state dict: ['patch_generator._vis_cond.norm_mean', 'patch_generator._vis_cond.norm_std']
  warnings.warn(f'Unexpected keys in state dict: {key_warn.unexpected_keys}')
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████| 1096/1096 [00:00<00:00, 4142.99it/s]
The image processor of type `SiglipImageProcessor` is now loaded as a fast processor by default, even if the model checkpoint was saved with a slow processor. This is a breaking change and may produce slightly different outputs. To continue using the slow processor, instantiate this class with `use_fast=False`. 
C-RADIOv4-H feature dim: 5632 (mode=dual, backend=torchhub, auto-detected)
C-RADIOv4 nearest supported resolution: 512x512
Train augmentations: {'num_transforms': 10, 'transforms': [{'name': 'RandomResizedCrop', 'p': 1.0, 'size': (512, 512), 'scale': (0.75, 1.0)}, {'name': 'HorizontalFlip', 'p': 0.5}, {'name': 'VerticalFlip', 'p': 0.3}, {'name': 'Rotate', 'p': 0.4}, {'name': 'ImageCompression', 'p': 0.3}, {'name': 'RandomBrightnessContrast', 'p': 0.5, 'brightness_limit': (-0.2, 0.2), 'contrast_limit': (-0.2, 0.2)}, {'name': 'HueSaturationValue', 'p': 0.3}, {'name': 'GaussianBlur', 'p': 0.15}, {'name': 'Normalize', 'p': 1.0}, {'name': 'ToTensorV2', 'p': 1.0}]}

=== Stage 0: Smoke Test ===
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Warning: no input embedding stem found; gradient checkpointing may fail.
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
  0%|                                                                                                                     | 0/133 [00:00<?, ?it/s][LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.model.blocks.0.attn.qkv.lora_A.default.weight', 'base_model.model.model.blocks.0.attn.qkv.lora_B.default.weight', 'base_model.model.model.blocks.0.attn.proj.lora_A.default.weight']
Resolved target modules: ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
Warning: no input embedding stem found; gradient checkpointing may fail.
trainable params: 15,899,904 || all params: 1,453,946,256 || trainable%: 1.0936
  0%|                                                                                                                     | 0/133 [00:00<?, ?it/s][LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.model.blocks.0.attn.qkv.lora_A.default.weight', 'base_model.model.model.blocks.0.attn.qkv.lora_B.default.weight', 'base_model.model.model.blocks.0.attn.proj.lora_A.default.weight']
{'loss': '0.3776', 'grad_norm': '0.1693', 'learning_rate': '3.714e-05', 'epoch': '0.3763'}                                                        
{'loss': '0.2857', 'grad_norm': '0.1319', 'learning_rate': '8.333e-06', 'epoch': '0.7526'}                                                        
{'eval_loss': '0.0341', 'eval_accuracy': '0.882', 'eval_balanced_accuracy': '0.8109', 'eval_mcc': '0.6242', 'eval_precision': '0.9256', 'eval_recall': '0.9279', 'eval_f1': '0.9267', 'eval_auroc': '0.9115', 'eval_best_threshold': '0.44', 'eval_natix_accuracy': '0.854', 'eval_natix_mcc': '0.6117', 'eval_natix_reward_approx': '0.3936', 'eval_natix_accuracy_opt': '0.882', 'eval_natix_mcc_opt': '0.6242', 'eval_natix_reward_opt': '0.4271', 'eval_tp': 373, 'eval_tn': 68, 'eval_fp': 30, 'eval_fn': 29, 'eval_runtime': '17.83', 'eval_samples_per_second': '28.04', 'eval_steps_per_second': '3.533', 'epoch': '1'}
{'train_runtime': '158', 'train_samples_per_second': '26.9', 'train_steps_per_second': '0.842', 'train_loss': '0.3161', 'epoch': '1'}             
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████| 133/133 [02:38<00:00,  1.19s/it]
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████| 63/63 [00:14<00:00,  4.34it/s]
Smoke test passed!

=== Stage 1: PEFT Training ===
Using cache found in /home/ubuntu/.cache/torch/hub/NVlabs_RADIO_main


/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 1467, in _compile_inner
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     dynamo_output = compile_frame(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                     ^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 1341, in compile_frame
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     bytecode, tracer_output = transform_code_object(code, transform)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/bytecode_transformation.py", line 1600, in transform_code_object
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     tracer_output = transformations(instructions, code_options)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 1313, in transform
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     tracer_output = trace_frame(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                     ^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 328, in _fn
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     return fn(*args, **kwargs)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 838, in trace_frame
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     run_tracer()
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 819, in run_tracer
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     tracer.run()
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1654, in run
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     while self.step():
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]           ^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1334, in step
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     self.dispatch_table[inst.opcode](self, inst)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 4692, in RETURN_VALUE
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     self._return(inst)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 4674, in _return
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     all_stack_locals_metadata = self.output.compile_subgraph(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/output_graph.py", line 1700, in compile_subgraph
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     self.compile_and_call_fx_graph(tx, pass2.graph_output_vars(), root)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/output_graph.py", line 2225, in compile_and_call_fx_graph
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     compiled_fn = self.call_user_compiler(gm, self.example_inputs())
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/output_graph.py", line 2377, in call_user_compiler
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     return self._call_user_compiler(gm, example_inputs)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/output_graph.py", line 2437, in _call_user_compiler
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     raise BackendCompilerFailed(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/output_graph.py", line 2412, in _call_user_compiler
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     compiled_fn = compiler_fn(gm, example_inputs)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/repro/after_dynamo.py", line 156, in __call__
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     compiled_gm = compiler_fn(gm, example_inputs)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/__init__.py", line 2440, in __call__
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     return compile_fx(model_, inputs_, config_patches=self.config)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/compile_fx.py", line 2537, in compile_fx
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     return _maybe_wrap_and_compile_fx_main(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/compile_fx.py", line 2614, in _maybe_wrap_and_compile_fx_main
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     return _compile_fx_main(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/compile_fx.py", line 2809, in _compile_fx_main
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     return aot_autograd(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/backends/common.py", line 123, in __call__
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     cg = aot_module_simplified(gm, example_inputs, **self.kwargs)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/aot_autograd.py", line 1115, in aot_module_simplified
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     compiled_fn, _ = aot_stage2_compile(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                      ^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/graph_compile.py", line 355, in aot_stage2_compile
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     return aot_stage2_autograd(aot_state, aot_graph_capture)
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/graph_compile.py", line 1994, in aot_stage2_autograd
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     ) = _aot_stage2a_partition(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]         ^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/graph_compile.py", line 1611, in _aot_stage2a_partition
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     fw_module, bw_module = aot_config.partition_fn(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                            ^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/compile_fx.py", line 2193, in partition_fn
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     return min_cut_rematerialization_partition(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/partitioners.py", line 3039, in min_cut_rematerialization_partition
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     fw_module, bw_module = functionalize_rng_ops(
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                            ^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/partitioners.py", line 1529, in functionalize_rng_ops
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     bw_node = bw_graph_rng_ops[node.name]
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]               ~~~~~~~~~~~~~~~~^^^^^^^^^^^
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] KeyError: '_scaled_dot_product_flash_attention'
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] 
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo"
W0411 11:27:35.670000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/graph_compile.py", line 1994, in aot_stage2_autograd
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     ) = _aot_stage2a_partition(
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]         ^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/_aot_autograd/graph_compile.py", line 1611, in _aot_stage2a_partition
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     fw_module, bw_module = aot_config.partition_fn(
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                            ^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_inductor/compile_fx.py", line 2193, in partition_fn
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     return min_cut_rematerialization_partition(
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/partitioners.py", line 3039, in min_cut_rematerialization_partition
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     fw_module, bw_module = functionalize_rng_ops(
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]                            ^^^^^^^^^^^^^^^^^^^^^^
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]   File "/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/partitioners.py", line 1529, in functionalize_rng_ops
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]     bw_node = bw_graph_rng_ops[node.name]
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035]               ~~~~~~~~~~~~~~~~^^^^^^^^^^^
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] KeyError: '_scaled_dot_product_flash_attention'
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] 
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo"
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] 


3.12/site-packages/torch/_dynamo/convert_frame.py:2035] 
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo"
W0411 11:27:57.070000 30840 roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py:2035] 
/home/ubuntu/drive_new/roadwork_classifier/.venv/lib/python3.12/site-packages/torch/_functorch/_activation_checkpointing/remat_using_tags_for_fwd_loss_bwd_graph_pass.py:60: UserWarning: remat_using_tags_for_fwd_loss_bwd_graph: Graph has recomputable ops but no backward region. This may indicate a forward-only graph (e.g., from nested compilation) or missing backward annotations. Returning graph unchanged.
  warnings.warn(
[LoRA Grad Audit] WARNING: 382 LoRA tensors have no gradient.
[LoRA Grad Audit] First missing: ['base_model.model.model.blocks.0.attn.qkv.lora_A.default.weight', 'base_model.model.model.blocks.0.attn.qkv.lora_B.default.weight', 'base_model.model.model.blocks.0.attn.proj.lora_A.default.weight']
{'loss': '0.3888', 'grad_norm': '0.2191', 'learning_rate': '0.0001114', 'epoch': '0.3763'} 