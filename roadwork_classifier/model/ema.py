"""
Exponential Moving Average (EMA) callback for HF Trainer.

EMA maintains a shadow copy of model weights that updates slowly:
    shadow = decay * shadow + (1 - decay) * param

This provides smoother weights and often improves final accuracy.

CRITICAL for torch.compile: All callback methods that modify or swap
parameters MUST be decorated with @torch._dynamo.disable to prevent
graph breaks and compilation issues.
"""

from __future__ import annotations

import torch
from transformers import TrainerCallback


class EMACallback(TrainerCallback):
    """EMA as a Trainer callback with torch.compile compatibility.
    
    Maintains shadow weights that update with adaptive warmup:
        decay_eff = min(decay, step / (10 + step))
    
    All methods that touch parameters are decorated with @torch._dynamo.disable
    to prevent torch.compile from tracing into EMA logic.
    
    Args:
        decay: EMA decay rate (0.9999 default)
        
    Example:
        >>> from transformers import Trainer
        >>> from roadwork_classifier.model import EMACallback
        >>> 
        >>> trainer = Trainer(
        ...     model=model,
        ...     callbacks=[EMACallback(decay=0.9999)],
        ... )
    """
    
    def __init__(self, decay: float = 0.9999):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self._live_backup: dict[str, torch.Tensor] = {}
        self._step = 0

    @torch._dynamo.disable
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        """Initialize shadow weights from model parameters."""
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch._dynamo.disable
    def on_step_end(self, args, state, control, model=None, **kwargs):
        """Update shadow weights after each step."""
        self._step += 1

        # Adaptive warmup: gradually increase decay
        decay_eff = min(self.decay, (1 + self._step) / (10 + self._step))

        for name, param in model.named_parameters():
            if param.requires_grad:
                if name not in self.shadow:
                    # Lazy-init for params added after on_train_begin (e.g., LoRA)
                    self.shadow[name] = param.data.clone()
                else:
                    # EMA update: shadow = decay * shadow + (1 - decay) * param
                    self.shadow[name] = (
                        decay_eff * self.shadow[name] +
                        (1 - decay_eff) * param.data
                    )

    @torch._dynamo.disable
    def on_save(self, args, state, control, model=None, **kwargs):
        """Swap EMA weights in just before checkpoint is saved.

        HF Trainer 5.x callback order: on_evaluate → [eval loop] → on_save → on_log.
        We swap EMA weights in at on_save so:
          - Eval metrics reflect TRAINING weights (honest signal for early stopping)
          - Saved checkpoint uses SMOOTHER EMA weights (better for inference/soup)
          - on_log restores training weights for next epoch
        Previous bug: on_evaluate fired BEFORE eval loop, corrupting eval metrics.
        """
        self._live_backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self._live_backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    @torch._dynamo.disable
    def on_log(self, args, state, control, model=None, **kwargs):
        """Restore training weights after checkpoint is written."""
        if self._live_backup:
            for name, param in model.named_parameters():
                if name in self._live_backup:
                    param.data.copy_(self._live_backup[name])
            self._live_backup = {}

    @torch._dynamo.disable
    def on_train_end(self, args, state, control, model=None, **kwargs):
        """Copy EMA weights into model permanently for final save."""
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])
    
    def state_dict(self) -> dict:
        """Get state dict for checkpointing."""
        return {
            "shadow": self.shadow,
            "decay": self.decay,
            "step": self._step,
        }
    
    def load_state_dict(self, state_dict: dict):
        """Load state from checkpoint."""
        self.shadow = state_dict["shadow"]
        self.decay = state_dict["decay"]
        self._step = state_dict.get("step", 0)
