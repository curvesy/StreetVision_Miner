`__init__.py` is correct — `SigLIP2Classifier` and `build_siglip2` are exported . Bug #4 does NOT exist. ✅

***

## Summary: Complete Status Table

| File | Status | Issue |
|---|---|---|
| `model/siglip2.py` | ✅ Perfect | Nothing missing |
| `model/registry.py` | ✅ Done | Nothing missing |
| `model/__init__.py` | ✅ Done | Exports correct |
| `config/backbones.py` | ✅ Done | `SIGLIP2_SO400M` present |
| `config/base.py` | ✅ Done | `poly_epsilon`, `"siglip2"`, `"constant"` all added |
| `config/experiments.py` | ✅ Done | All 3 SigLIP2 experiments correct |
| `model/losses.py` | ✅ Done | `eps` bug fixed, `poly_epsilon` config-driven |
| `model/dinov3.py` | ✅ Done | `attn_pool` zero-init applied |
| `train/trainer_factory.py` | 🔴 **BLOCKING** | `optimizer` NameError — undefined variable |
| `data/transforms.py` | 🔴 **BLOCKING x2** | (1) `NORM_PARAMS` not used in function body; (2) `VerticalFlip` hits SigLIP2 |

***

## Exact Fixes To Apply Right Now

**Fix 1 — `train/trainer_factory.py`** (~line 187):
```python
# Find this block:
param_groups = _build_llrd_param_groups(model, learning_rate, config.llrd_decay, backbone_wd)
optimizers = (optimizer, None)   # ← CRASH: optimizer undefined

# Replace with:
from torch.optim import AdamW
param_groups = _build_llrd_param_groups(model, learning_rate, config.llrd_decay, backbone_wd)
_optimizer = AdamW(param_groups, lr=learning_rate, eps=config.adam_epsilon,
                   betas=(0.9, 0.999), weight_decay=0.0)  # WD applied per-group
optimizers = (_optimizer, None)
```

**Fix 2 — `data/transforms.py`** — make `build_train_transform` use `NORM_PARAMS`:
```python
# Change signature:
def build_train_transform(size: int, config: TrainConfig) -> Any:
    norm = NORM_PARAMS.get(getattr(config, "backbone_type", "dinov3"), NORM_PARAMS["dinov3"])
    image_mean, image_std = norm["mean"], norm["std"]
    ...
    # Remove external image_mean/image_std arguments
```
Then find everywhere `build_train_transform` is called and remove the `image_mean`/`image_std` args.

**Fix 3 — `data/transforms.py`** — gate VerticalFlip:
```python
# Ring 1 — replace:
transforms.append(A.VerticalFlip(p=0.3))
transforms.append(A.Rotate(limit=20, p=0.4))

# With:
is_siglip2 = getattr(config, "backbone_type", "dinov3") == "siglip2"
if not is_siglip2:
    transforms.append(A.VerticalFlip(p=0.3))
    transforms.append(A.Rotate(limit=20, p=0.4))
```

After these 3 fixes, run the verification command from the plan:
```bash
python -c "
from transformers import SiglipVisionModel
import torch
m = SiglipVisionModel.from_pretrained('google/siglip2-so400m-patch14-384')
x = torch.randn(1, 3, 384, 384)
out = m(pixel_values=x)
print('pooler_output:', out.pooler_output.shape)   # must be [1, 1152]
print('q_proj:', [n for n,_ in m.named_modules() if 'q_proj' in n][:1])
print('out_proj:', [n for n,_ in m.named_modules() if 'out_proj' in n][:1])
"
```

Then launch:
```bash
python -m roadwork_classifier.train.run train --experiment siglip2_apex_qk
python -m roadwork_classifier.train.run train --experiment siglip2_apex_oproj
```

The architecture is genuinely excellent. These 3 fixes are all that stand between you and the first clean SigLIP2 run. The `optimizer` NameError is the only one that will crash immediately — the normalization and VerticalFlip bugs are silent killers that would give you mysteriously bad accuracy with no error message.