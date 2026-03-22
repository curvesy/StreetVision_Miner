"""
Lookahead Optimizer - Meta-optimizer wrapper for stable training.

Paper: Zhang et al., "Lookahead Optimizer: k steps forward, 1 step back" (NeurIPS 2019)

Lookahead improves learning stability by maintaining two sets of weights:
- Fast weights (θ_f): Updated every step by the base optimizer
- Slow weights (θ_s): Updated every k steps by interpolating toward fast weights

Intuition: The fast optimizer explores rapidly while the slow weights provide
a stable, averaged trajectory that reduces variance and improves generalization.

Typical gains: +0.5-1% MCC with negligible compute overhead (~k times more steps,
but each step is just as fast since only fast weights are updated).

2026 Usage Patterns:
- Wrap AdamW with Lookahead (k=5, alpha=0.5) for stable fine-tuning
- Combine with SAM: Lookahead(SAM(...)) for maximum sharpness + stability
- Use slow weights for validation (typically better generalization)
- Works great with Phase 2 full fine-tuning after LP warmup

Design Notes:
- Follows same API pattern as EMA (update, backup/load cache, state_dict)
- Compatible with torch.compile, BF16, SWA, gradient checkpointing
- Preserves base optimizer state for checkpoint resume
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any, Callable

import torch
from torch.optim import Optimizer


@dataclass
class LookaheadConfig:
    """Configuration for Lookahead behavior.

    Attributes:
        k: Number of fast steps before updating slow weights (default: 5)
        alpha: Interpolation factor for slow weight update (default: 0.5)
               slow = slow + alpha * (fast - slow)
               Higher alpha = faster adaptation to fast weights
    """
    k: int = 5
    alpha: float = 0.5

    def __post_init__(self):
        assert self.k >= 1, f"k must be >= 1, got {self.k}"
        assert 0.0 < self.alpha <= 1.0, f"alpha must be in (0, 1], got {self.alpha}"


class Lookahead(Optimizer):
    """Lookahead optimizer wrapper.

    Wraps any base optimizer and maintains slow weights for stability.

    Typical usage:
        # Create base optimizer
        base_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.05)

        # Wrap with Lookahead
        lookahead = Lookahead(base_optimizer, k=5, alpha=0.5)

        # Training loop (unchanged)
        for batch in loader:
            lookahead.zero_grad()
            loss = model(batch)
            loss.backward()
            lookahead.step()  # Updates fast weights every step, slow weights every k steps

        # Validation with slow weights (better generalization)
        lookahead.backup_and_load_cache()  # Use slow weights
        validate(model)
        lookahead.clear_and_load_backup()  # Restore fast weights for training
    """

    def __init__(self, base_optimizer: Optimizer, k: int = 5, alpha: float = 0.5):
        """Initialize Lookahead.

        Args:
            base_optimizer: Inner optimizer (AdamW, SGD, SAM, etc.)
            k: Number of steps between slow weight updates (default: 5)
            alpha: Slow weight interpolation factor (default: 0.5)
        """
        self.base_optimizer = base_optimizer
        self.k = k
        self.alpha = alpha
        self.param_groups = self.base_optimizer.param_groups
        self.state = self.base_optimizer.state

        # Counter for steps since last slow update
        self._step_counter = 0

        # Cache for slow weights (used during validation)
        self._slow_weights_cache: Optional[Dict[torch.Tensor, torch.Tensor]] = None

        # Store slow weights in a SEPARATE dict keyed by param id.
        # CRITICAL: do NOT put slow_param into self.state (= base_optimizer.state).
        # Adam's lazy init checks `len(state) == 0` to decide whether to initialize
        # exp_avg/exp_avg_sq. If we put slow_param there first, Adam sees a non-empty
        # state, skips init, then crashes with KeyError: 'exp_avg'.
        self._slow_weights: Dict[int, torch.Tensor] = {}
        self._init_slow_weights()

    def _init_slow_weights(self):
        """Initialize slow weights to match current fast weights."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    self._slow_weights[id(p)] = p.data.clone()

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        """Perform one Lookahead step.

        1. Update fast weights using base optimizer
        2. Every k steps: update slow weights toward fast weights
        3. Reset fast weights to slow weights (optional, paper does this for next k steps)

        Args:
            closure: Optional closure for loss computation (used by some optimizers like SAM)

        Returns:
            Loss value if closure provided, None otherwise
        """
        # Step 1: Update fast weights with base optimizer
        loss = self.base_optimizer.step(closure)

        # Step 2: Increment counter
        self._step_counter += 1

        # Step 3: Every k steps, update slow weights
        if self._step_counter >= self.k:
            self._update_slow_weights()
            self._step_counter = 0

        return loss

    @torch.no_grad()
    def _update_slow_weights(self):
        """Update slow weights by interpolating toward fast weights."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad and id(p) in self._slow_weights:
                    slow = self._slow_weights[id(p)]
                    # slow = slow + alpha * (fast - slow)
                    slow.add_(self.alpha * (p.data - slow))
                    # Reset fast weights to slow weights for next k steps
                    p.data.copy_(slow)

    def zero_grad(self, set_to_none: bool = False):
        """Clear gradients of base optimizer."""
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def backup_and_load_cache(self):
        """Backup current (fast) weights and load slow weights for evaluation.

        Use this before validation to get better generalization performance.
        After validation, call clear_and_load_backup() to restore training state.
        """
        # Backup fast weights
        self._slow_weights_cache = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    self._slow_weights_cache[id(p)] = p.data.clone()
                    # Load slow weights
                    if id(p) in self._slow_weights:
                        p.data.copy_(self._slow_weights[id(p)])

    @torch.no_grad()
    def clear_and_load_backup(self):
        """Restore fast weights after evaluation.

        Call this after backup_and_load_cache() and validation to resume training.
        """
        if self._slow_weights_cache is None:
            return

        # Restore fast weights
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad and id(p) in self._slow_weights_cache:
                    p.data.copy_(self._slow_weights_cache[id(p)])

        self._slow_weights_cache = None

    # -------------------------------------------------------------------------
    # State management for checkpointing
    # -------------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        """Get state dict for saving."""
        return {
            'base_optimizer': self.base_optimizer.state_dict(),
            'k': self.k,
            'alpha': self.alpha,
            'step_counter': self._step_counter,
            'slow_weights': self._slow_weights,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Load state from checkpoint.

        Restores base optimizer state and Lookahead-specific state.
        """
        self.base_optimizer.load_state_dict(state_dict['base_optimizer'])
        self._step_counter = state_dict.get('step_counter', 0)
        if 'slow_weights' in state_dict:
            self._slow_weights = state_dict['slow_weights']
        else:
            self._init_slow_weights()

    def __repr__(self):
        return f"Lookahead({self.base_optimizer.__class__.__name__}, k={self.k}, alpha={self.alpha})"

    # -------------------------------------------------------------------------
    # Additional utilities
    # -------------------------------------------------------------------------
    @property
    def param_groups(self):
        """Access base optimizer param_groups."""
        return self.base_optimizer.param_groups

    @param_groups.setter
    def param_groups(self, value):
        """Set base optimizer param_groups."""
        self.base_optimizer.param_groups = value

    def add_param_group(self, param_group: Dict[str, Any]):
        """Add parameter group to base optimizer."""
        self.base_optimizer.add_param_group(param_group)

    def __getattr__(self, name: str):
        """Delegate attribute access to base optimizer for compatibility."""
        # Avoid infinite recursion for special attributes
        if name.startswith('_'):
            raise AttributeError(f"'{self.__class__.__name__}' has no attribute '{name}'")

        # Delegate to base optimizer
        return getattr(self.base_optimizer, name)


# -------------------------------------------------------------------------
# Convenience factory functions
# -------------------------------------------------------------------------
def create_lookahead_adamw(
    model_parameters,
    lr: float = 1e-5,
    weight_decay: float = 0.05,
    betas: tuple = (0.9, 0.999),
    k: int = 5,
    alpha: float = 0.5,
    **adamw_kwargs
) -> Lookahead:
    """Convenience factory: Create AdamW wrapped with Lookahead.

    This is the most common configuration for Phase 2 fine-tuning.

    Args:
        model_parameters: Model parameters
        lr: Learning rate (default: 1e-5 for fine-tuning)
        weight_decay: Weight decay (default: 0.05)
        betas: Adam betas (default: (0.9, 0.999))
        k: Lookahead steps (default: 5)
        alpha: Lookahead alpha (default: 0.5)
        **adamw_kwargs: Additional AdamW arguments

    Returns:
        Lookahead optimizer wrapping AdamW
    """
    base = torch.optim.AdamW(
        model_parameters,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        **adamw_kwargs
    )
    return Lookahead(base, k=k, alpha=alpha)


def create_ranger(
    model_parameters,
    lr: float = 1e-5,
    weight_decay: float = 0.05,
    betas: tuple = (0.95, 0.999),  # RAdam uses beta1=0.95
    k: int = 5,
    alpha: float = 0.5,
    **radam_kwargs
) -> Lookahead:
    """Create Ranger optimizer (RAdam + Lookahead).

    Ranger is a popular combination that often outperforms Adam + Lookahead.
    Uses RAdam (Rectified Adam) as base optimizer for better warmup handling.

    Note: Requires 'torch_optimizer' package for RAdam:
        pip install torch-optimizer

    Args:
        model_parameters: Model parameters
        lr: Learning rate
        weight_decay: Weight decay
        betas: Betas (RAdam typically uses beta1=0.95)
        k: Lookahead steps
        alpha: Lookahead alpha
        **radam_kwargs: Additional RAdam arguments

    Returns:
        Lookahead optimizer wrapping RAdam (Ranger)
    """
    try:
        import torch_optimizer as to
        base = to.RAdam(
            model_parameters,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            **radam_kwargs
        )
    except ImportError:
        # Fallback to AdamW if torch_optimizer not available
        import warnings
        warnings.warn("torch_optimizer not available, using AdamW instead of RAdam for Ranger")
        base = torch.optim.AdamW(
            model_parameters,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            **radam_kwargs
        )

    return Lookahead(base, k=k, alpha=alpha)
