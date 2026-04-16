# roadwork_classifier_v1

Clean rebuild of the roadwork classifier stack described in
[`docs/upgrade_v1_canonical.md`](../docs/upgrade_v1_canonical.md).

This package is built in parallel with the existing `roadwork_classifier/`
package. The old package remains the working reference until v1 passes:

1. no-GPU config validation
2. C-RADIOv4 backend/adaptor smoke
3. PEFT save/load roundtrip
4. one forward/backward LoRA gradient audit
5. export/predictor roundtrip

## Current Scope

Phase 1 is C-RADIOv4-H first.

Active first-class path:

- C-RADIOv4-H
- feature modes: `dual`, `siglip2`, `blended`
- vision-only LoRA/PEFT
- smoke -> LP -> Stage 1 PEFT -> Stage 2 optional
- WSD scheduler for Stage 1
- EMA, soup, calibration, hard mining, export

Deferred:

- DINOv3 active training path
- standalone SigLIP2 active training path
- speculative adapter methods as production defaults

Deferred does not mean deleted. See `MIGRATION_MAP.md`.

