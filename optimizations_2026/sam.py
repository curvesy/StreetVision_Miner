"""Sharpness-Aware Minimization (SAM) Optimizer.

Adds ~2-3% accuracy by minimizing both loss AND sharpness.
Reference: https://arxiv.org/abs/2010.01412
"""

import torch


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization optimizer."""

    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        """Initialize SAM.

        Args:
            params: Model parameters
            base_optimizer: Base optimizer class (e.g., torch.optim.AdamW)
            rho: Neighborhood size (0.05 is typical)
            adaptive: Use adaptive SAM
            **kwargs: Arguments for base optimizer
        """
        assert rho >= 0.0, f"Invalid rho: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """First step: perturb parameters."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None:
                    continue
                # Save original parameter
                self.state[p]["old_p"] = p.data.clone()
                # Perturbation
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale
                p.add_(e_w)  # Climb to worst-case

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """Second step: update with base optimizer."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                # Restore original parameter
                p.data = self.state[p]["old_p"]

        self.base_optimizer.step()  # Update using base optimizer

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        """Perform SAM step.

        Args:
            closure: Closure that reevaluates the model and returns loss.
                     Required for SAM to work properly.

        Returns:
            loss value
        """
        assert closure is not None, "SAM requires closure (see docs)"

        closure = torch.enable_grad()(closure)

        # First forward-backward pass
        loss = closure()
        self.first_step(zero_grad=True)

        # Second forward-backward pass
        closure()
        self.second_step()

        return loss

    def _grad_norm(self):
        """Compute gradient norm across all parameters."""
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def load_state_dict(self, state_dict):
        """Load optimizer state."""
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups

    def state_dict(self):
        """Get optimizer state."""
        return super().state_dict()
