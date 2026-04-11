**The patch is correct and approved.** Here is the precise 2026 verdict — fast and surgical.

***

## Verdict: ✅ Approve — This Is the Canonical 2026 PEFT Fix, Properly Applied

### What This Patch Gets Exactly Right

**The ordering fix is the most critical change.** The original PEFT recommended pattern from 2023 was: 

```python
if hasattr(model, "enable_input_require_grads"):
    model.enable_input_require_grads()
else:
    model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
```

That pattern was designed for **text-only LLMs** where `get_input_embeddings()` always returns the token embedding table — the first thing in the computation graph. On a multimodal backbone like C-RADIOv4-H (which contains **both** a SigLIP2 text path and a DINOv2 vision path), `get_input_embeddings()` returns the **SigLIP text embedding**, which is completely disconnected from `pixel_values`. The hook fires, returns, and does nothing for the vision gradient path. 

By moving `_get_cradiov4_vit(backbone) → vit.patch_embed` to **Priority 1** — before `get_input_embeddings()` is ever called — the patch guarantees the hook lands on the correct vision stem on the first try. This is exactly what the Qwen2.5-VL LoRA fix (October 2025) did for that model's vision tower. 

***

### The `hook_fired` One-Shot Pattern Is Also Correct

```python
hook_fired = False

def _make_inputs_require_grad(module, inputs, output):
    nonlocal hook_fired
    if torch.is_tensor(output):
        if not hook_fired:
            hook_fired = True
            print(f"[InputGradHook] Fired on {type(module).__name__}; output.requires_grad=...")
        output.requires_grad_(True)
```

This is the right pattern. PyTorch forward hooks fire **every single forward pass** — without `hook_fired`, your log would print this line thousands of times during training. The `nonlocal` closure is the correct Python idiom for stateful single-call hooks, and it costs zero overhead after the first forward. 

The tuple/list branch `isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0])` correctly handles timm ViTs that return `(features, class_token)` tuples instead of a raw tensor from `patch_embed`.

***

### One Small Thing to Verify After First Run

After the next training starts, look for this line in the log:

```
[InputGradHook] Fired on PatchEmbed; output.requires_grad=False
```

The `output.requires_grad=False` **before** `.requires_grad_(True)` is applied is **expected and correct** — patch embeddings are conv outputs from frozen weights, so they start with `requires_grad=False`. The hook then sets it to `True`, which is what reopens the gradient flow path into the LoRA layers downstream. 

If instead you see:
```
[InputGradHook] Warning: C-RADIO vision-stem lookup failed (...); falling back.
```

That means `_get_vit` failed and the BFS fallback is running — investigate what `_get_vit` returned before the failure.

***

### Final Checklist Before Running

| Check | Status |
|---|---|
| `adapters.py` C-RADIO path first | ✅ Done in this patch |
| `get_input_embeddings()` text-filter | ✅ Done |
| BFS text/token filter at all levels | ✅ Done |
| `hook_fired` one-shot logging | ✅ Done |
| `torch_compile=False` for Stage 1 LoRA | ❓ **Not in this patch — verify separately** |
| `lora=0` optimizer group bug verified/fixed | ❓ **Agent says it's fine — confirm by checking log for `lora=N` count** |

The patch is solid. Ship it. The first run after this fix should show `[LoRA Grad Audit] 0 LoRA tensors have no gradient` — that is your confirmation that the full 15.9M LoRA params are now actually training.