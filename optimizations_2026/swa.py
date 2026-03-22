"""
Stochastic Weight Averaging (SWA) utilities for 2026 training stack.

Paper: Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization" (SWA)
PyTorch docs: torch.optim.swa_utils.AveragedModel, SWALR

Design goals for Natix_miner:
- Mirror EMA-style API (update/apply/restore/state_dict)
- Work cleanly with existing optimizations_2026 modules (BF16, compile, SAM, tracking)
- Typically used only in late Phase 2 fine-tuning (after backbone has mostly converged)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.nn import Module
from torch.optim import Optimizer


@dataclass
class SWAConfig:
    """Configuration for SWA behavior.

    Attributes:
        start_epoch: Epoch (0-based) after which SWA starts collecting weights.
        anneal_epochs: Number of epochs for SWALR annealing schedule.
        swa_lr: Optional SWA learning rate. If None, current optimizer LR is used.
        by_step: If True, interpret `start_epoch` as global step instead of epoch.
    """
    start_epoch: int = 10
    anneal_epochs: int = 5
    swa_lr: Optional[float] = None
    by_step: bool = False


class SWAHelper:
    """
    SWA helper that wraps PyTorch's AveragedModel + SWALR in an EMA-like interface.

    Typical usage (epoch-based):

        swa = SWAHelper(model, cfg=SWAConfig(start_epoch=10, anneal_epochs=5))

        for epoch in range(num_epochs):
            train(...)
            swa.update_on_epoch_end(model, optimizer, epoch)

            swa.apply_swa(model)
            validate(...)
            swa.restore(model)

        # Final SWA weights for saving:
        swa.apply_swa(model)
        torch.save(model.state_dict(), "model_swa_best.pth")

    Notes:
        - This is intentionally *model-agnostic* and does not know about phases.
        - You decide when to call update_on_epoch_end or update_on_step.
    """

    def __init__(self, model: Module, cfg: Optional[SWAConfig] = None):
        self.cfg = cfg or SWAConfig()
        # LAZY INIT: Store model reference, create AveragedModel later to avoid OOM at startup
        self._model_ref = model
        self.swa_model: Optional[AveragedModel] = None  # Created in _maybe_start()
        self.swa_scheduler: Optional[SWALR] = None

        # Tracking state
        self._started: bool = False
        self._applied: bool = False
        self._backup_state: Dict[str, torch.Tensor] = {}

    # -------------------------------------------------------------------------
    # Update hooks
    # -------------------------------------------------------------------------
    def _maybe_start(self, optimizer: Optimizer):
        """Initialize SWALR and AveragedModel when we first start collecting weights.

        LAZY INIT: AveragedModel deepcopy happens HERE (at start_epoch), not in __init__.
        This defers ~7GB memory allocation until SWA actually starts (epoch ~17 for 50 epochs).
        """
        if self._started:
            return

        # Create AveragedModel NOW (deferred from __init__ to avoid startup OOM)
        if self.swa_model is None:
            self.swa_model = AveragedModel(self._model_ref)

        # If swa_lr is None, use current optimizer LR
        if self.cfg.swa_lr is None and len(optimizer.param_groups) > 0:
            swa_lr = optimizer.param_groups[0].get("lr", 1e-5)
        else:
            swa_lr = self.cfg.swa_lr or 1e-5

        self.swa_scheduler = SWALR(
            optimizer,
            swa_lr=swa_lr,
            anneal_epochs=self.cfg.anneal_epochs,
        )
        self._started = True

    def is_active(self, epoch: int) -> bool:
        """Return True if SWA has started collecting weights at this epoch/step."""
        return epoch >= self.cfg.start_epoch

    def update_on_epoch_end(self, model: Module, optimizer: Optimizer, epoch: int):
        """
        Call this at the *end* of each epoch.

        SWA will start collecting weights once epoch >= cfg.start_epoch.
        """
        if self.cfg.by_step:
            # In step-based mode, this method is not used for thresholding
            return

        if epoch < self.cfg.start_epoch:
            return

        # First time we cross threshold: initialize scheduler
        self._maybe_start(optimizer)

        # Update averaged model parameters (safety check for lazy init)
        if self.swa_model is not None:
            self.swa_model.update_parameters(model)

        # Advance SWALR schedule if available
        if self.swa_scheduler is not None:
            self.swa_scheduler.step()

    def update_on_step(self, model: Module, optimizer: Optimizer, global_step: int):
        """
        Optional: call this per training step instead of per epoch
        when cfg.by_step = True.

        SWA will start collecting weights once global_step >= cfg.start_epoch.
        """
        if not self.cfg.by_step:
            return

        if global_step < self.cfg.start_epoch:
            return

        self._maybe_start(optimizer)

        # Update averaged model parameters (safety check for lazy init)
        if self.swa_model is not None:
            self.swa_model.update_parameters(model)

        if self.swa_scheduler is not None:
            self.swa_scheduler.step()

    # -------------------------------------------------------------------------
    # Apply / restore
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def apply_swa(self, model: Module):
        """
        Copy SWA weights into the given model for evaluation or final saving.

        This behaves similarly to EMA.apply_shadow():
        - Backs up current model parameters
        - Loads SWA-averaged parameters into the model
        """
        # Safety check: SWA might not have started yet (lazy init)
        if self.swa_model is None:
            from loguru import logger
            logger.warning("SWA not started yet, cannot apply weights. Skipping.")
            return

        if self._applied:
            # Already applied; avoid stacking backups
            return

        # Backup current params
        self._backup_state = {
            name: p.data.clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

        # Load averaged params
        swa_state = self.swa_model.state_dict()
        model_state = model.state_dict()
        # Only load matching keys to be robust to DDP wrappers or slight mismatches
        for k, v in swa_state.items():
            if k in model_state and model_state[k].shape == v.shape:
                model_state[k].copy_(v)

        self._applied = True

    @torch.no_grad()
    def restore(self, model: Module):
        """
        Restore original (non-SWA) parameters after evaluation.

        Mirrors EMA.restore().
        """
        if not self._applied:
            return

        for name, p in model.named_parameters():
            if p.requires_grad and name in self._backup_state:
                p.data.copy_(self._backup_state[name])

        self._backup_state = {}
        self._applied = False

    # -------------------------------------------------------------------------
    # Serialization
    # -------------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        """State dict for saving alongside model checkpoints."""
        return {
            "cfg": {
                "start_epoch": self.cfg.start_epoch,
                "anneal_epochs": self.cfg.anneal_epochs,
                "swa_lr": self.cfg.swa_lr,
                "by_step": self.cfg.by_step,
            },
            # swa_model may be None if SWA start_epoch was never reached
            "swa_model": self.swa_model.state_dict() if self.swa_model is not None else None,
            "started": self._started,
        }

    def load_state_dict(self, state: Dict[str, Any]):
        """Load SWA state (for resuming training)."""
        cfg_dict = state.get("cfg", {})
        self.cfg = SWAConfig(
            start_epoch=cfg_dict.get("start_epoch", 10),
            anneal_epochs=cfg_dict.get("anneal_epochs", 5),
            swa_lr=cfg_dict.get("swa_lr", None),
            by_step=cfg_dict.get("by_step", False),
        )
        swa_model_state = state.get("swa_model")
        if swa_model_state is not None:
            if self.swa_model is None:
                self.swa_model = AveragedModel(self._model_ref)
            self.swa_model.load_state_dict(swa_model_state)
        self._started = state.get("started", False)
