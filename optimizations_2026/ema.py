"""Exponential Moving Average (EMA) for model parameters.

Better than saving raw checkpoints - smooths training dynamics.
"""

import torch


class EMA:
    """Exponential Moving Average of model parameters."""

    def __init__(self, model, decay=0.9999):
        """Initialize EMA.

        Args:
            model: PyTorch model
            decay: EMA decay rate (higher = smoother, 0.9999 is typical)
        """
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self._step = 0

        # Initialize shadow parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        """Update EMA parameters with adaptive decay.

        Call this after every optimizer.step().

        Adaptive decay: min(target_decay, (1+step)/(10+step)) ramps from ~0.1
        to target over ~100 steps, preventing early EMA from being dominated
        by random init weights.

        B12 FIX: Removed `assert name in self.shadow`. When DoRA/LoRA adapters are
        applied after EMA init, new parameter names (lora_A, lora_B,
        lora_magnitude_vector) are added to the model. The old assert crashed
        immediately on the first EMA update after Phase 2 DoRA application.
        New params are lazy-initialized into shadow on first encounter.

        Args:
            model: Current model
        """
        self._step += 1
        decay = min(self.decay, (1 + self._step) / (10 + self._step))
        for name, param in model.named_parameters():
            if param.requires_grad:
                if name not in self.shadow:
                    # Lazy-init: new param added after EMA was constructed (e.g. DoRA)
                    self.shadow[name] = param.data.clone()
                else:
                    self.shadow[name] = (
                        decay * self.shadow[name] +
                        (1 - decay) * param.data
                    )

    def apply_shadow(self, model):
        """Apply EMA parameters to model (for evaluation).

        Args:
            model: Model to apply EMA to
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self, model):
        """Restore original parameters (after evaluation).

        Args:
            model: Model to restore
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}

    def state_dict(self):
        """Get EMA state dict for saving."""
        return {'shadow': self.shadow, 'decay': self.decay, 'step': self._step}

    def load_state_dict(self, state_dict):
        """Load EMA state dict."""
        self.shadow = state_dict['shadow']
        self.decay = state_dict['decay']
        self._step = state_dict.get('step', 0)
