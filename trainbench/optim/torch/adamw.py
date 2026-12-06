"""Decoupled weight-decay Adam (AdamW) optimizer in pure PyTorch."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import torch


# ━━━━━━━━ AdamW Optimizer ━━━━━━━━


# Paper: Loshchilov & Hutter (ICLR 2019) — https://arxiv.org/abs/1711.05101
class AdamW(torch.optim.Optimizer):
  """Minimal AdamW with decoupled weight decay and allocation-lean bias correction."""

  def __init__(
    self,
    params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
    lr: float = 1e-3,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 0.0,
  ) -> None:
    """Initializes AdamW hyperparameters and validates bounds."""
    if lr < 0.0:
      raise ValueError(f"Invalid learning rate: {lr}")
    if eps < 0.0:
      raise ValueError(f"Invalid epsilon value: {eps}")
    if not (0.0 <= betas[0] < 1.0):
      raise ValueError(f"Invalid beta1: {betas[0]}")
    if not (0.0 <= betas[1] < 1.0):
      raise ValueError(f"Invalid beta2: {betas[1]}")
    if weight_decay < 0.0:
      raise ValueError(f"Invalid weight_decay: {weight_decay}")

    defaults: dict[str, Any] = {
      "lr": lr,
      "betas": betas,
      "eps": eps,
      "weight_decay": weight_decay,
    }
    super().__init__(params, defaults)

  @torch.no_grad()
  def step(self, closure: Callable[[], float] | None = None) -> float | None:
    """Performs a single AdamW optimization step."""
    loss: float | None = None
    if closure is not None:
      with torch.enable_grad():
        loss = closure()

    for group in self.param_groups:
      lr: float = group["lr"]
      b1, b2 = group["betas"]
      eps: float = group["eps"]
      wd: float = group["weight_decay"]

      for p in group["params"]:
        if p.grad is None:
          continue

        g = p.grad
        state = self.state[p]
        if len(state) == 0:
          state["step"] = 0
          state["m"] = torch.zeros_like(p)
          state["v"] = torch.zeros_like(p)

        state["step"] += 1
        t: int = state["step"]
        m: torch.Tensor = state["m"]
        v: torch.Tensor = state["v"]

        m.mul_(b1).add_(g, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(g, g, value=1.0 - b2)

        bias_correction1 = 1.0 - b1**t
        bias_correction2 = 1.0 - b2**t
        step_size = lr / bias_correction1
        denom = (v.sqrt() / math.sqrt(bias_correction2)).add_(eps)

        if wd != 0.0:
          p.mul_(1.0 - lr * wd)
        p.addcdiv_(m, denom, value=-step_size)

    return loss
