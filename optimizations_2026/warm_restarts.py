"""Cosine Annealing with Warm Restarts scheduler helper for 2026 stack.

Wraps torch.optim.lr_scheduler.CosineAnnealingWarmRestarts with a small
helper that handles the recommended "epoch + i/iters" stepping pattern.

Background (2022–2026 best practices):
- PyTorch's CosineAnnealingWarmRestarts works best when stepped *per batch*,
  using a fractional epoch index: step(epoch + i / iters).
  See e.g. W&B tutorial and PyTorch issue #20028.[web:99][web:100][web:101]
- T_0 controls the first restart interval, T_mult grows cycle length after
  each restart, and eta_min is the minimum LR.
- Typical values in recent work: T_0 in [5, 20], T_mult in {1, 2},
  eta_min around 1e-6 for AdamW-style optimizers.[web:102][web:107][web:108]

This helper keeps things simple and explicit:
- WarmRestartScheduler wraps CosineAnnealingWarmRestarts.
- You provide iters_per_epoch once (len(train_loader)).
- In training loop, call scheduler.step(epoch, batch_idx) per batch.

Design goals for Natix_miner:
- Live under training/optimizations_2026 alongside BF16, SAM, EMA, SWA.
- Be trainer-agnostic (no assumptions about phases or models).
- Compatible with torch.compile, BF16, SWA, Lookahead, SAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts


@dataclass
class WarmRestartsConfig:
    """Configuration for cosine annealing with warm restarts.

    Attributes:
        T_0: Number of epochs until the first restart.
        T_mult: Factor by which T_i grows after a restart (default: 2).
        eta_min: Minimum learning rate.
        last_epoch: Index of last epoch (for resuming training).
        by_batch: If True, use epoch + i/iters stepping (recommended).
    """

    T_0: int = 10
    T_mult: int = 2
    eta_min: float = 1e-6
    last_epoch: int = -1
    by_batch: bool = True

    def __post_init__(self):
        assert self.T_0 > 0, f"T_0 must be > 0, got {self.T_0}"
        assert self.T_mult >= 1, f"T_mult must be >= 1, got {self.T_mult}"
        assert self.eta_min >= 0.0, f"eta_min must be >= 0, got {self.eta_min}"


class WarmRestartScheduler:
    """CosineAnnealingWarmRestarts wrapper with batch-aware stepping.

    Typical usage:

        iters = len(train_loader)
        cfg = WarmRestartsConfig(T_0=10, T_mult=2, eta_min=1e-6, by_batch=True)
        wr = WarmRestartScheduler(optimizer, cfg, iters_per_epoch=iters)

        for epoch in range(num_epochs):
            for i, batch in enumerate(train_loader):
                # ... forward, backward, optimizer.step() ...
                optimizer.step()
                wr.step(epoch, i)

    Notes:
        - If by_batch=False, you can simply call wr.step(epoch) once per epoch.
        - This helper does not own the optimizer; it just wraps a scheduler.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        cfg: Optional[WarmRestartsConfig] = None,
        iters_per_epoch: Optional[int] = None,
    ) -> None:
        self.cfg = cfg or WarmRestartsConfig()
        self.optimizer = optimizer
        self.iters_per_epoch = iters_per_epoch

        if self.cfg.by_batch and self.iters_per_epoch is None:
            raise ValueError("iters_per_epoch must be provided when by_batch=True")

        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=self.cfg.T_0,
            T_mult=self.cfg.T_mult,
            eta_min=self.cfg.eta_min,
            last_epoch=self.cfg.last_epoch,
        )

    def step(self, epoch: int, batch_idx: Optional[int] = None) -> None:
        """Advance the scheduler.

        Args:
            epoch: Current epoch index (0-based).
            batch_idx: Current batch index within epoch (0-based).
        """
        if self.cfg.by_batch and batch_idx is not None and self.iters_per_epoch:
            # Recommended pattern: smooth cosine within each epoch
            # see e.g. W&B tutorial and PyTorch docs for CosineAnnealingWarmRestarts.
            t = epoch + batch_idx / float(self.iters_per_epoch)
            self.scheduler.step(t)
        else:
            # Fallback: epoch-based stepping (less smooth, but still valid)
            self.scheduler.step()

    def get_last_lr(self):
        """Get most recent learning rate(s)."""
        return self.scheduler.get_last_lr()

    def state_dict(self):
        """Return scheduler state_dict for checkpointing."""
        return {
            "cfg": {
                "T_0": self.cfg.T_0,
                "T_mult": self.cfg.T_mult,
                "eta_min": self.cfg.eta_min,
                "last_epoch": self.scheduler.last_epoch,
                "by_batch": self.cfg.by_batch,
            },
            "scheduler": self.scheduler.state_dict(),
            "iters_per_epoch": self.iters_per_epoch,
        }

    def load_state_dict(self, state):
        """Load scheduler state from checkpoint."""
        cfg_dict = state.get("cfg", {})
        self.cfg.T_0 = cfg_dict.get("T_0", self.cfg.T_0)
        self.cfg.T_mult = cfg_dict.get("T_mult", self.cfg.T_mult)
        self.cfg.eta_min = cfg_dict.get("eta_min", self.cfg.eta_min)
        self.cfg.by_batch = cfg_dict.get("by_batch", self.cfg.by_batch)

        self.iters_per_epoch = state.get("iters_per_epoch", self.iters_per_epoch)
        self.scheduler.load_state_dict(state["scheduler"])
