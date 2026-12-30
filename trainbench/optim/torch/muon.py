"""Muon (MomentUm Orthogonalized by Newton-Schulz) optimizer in pure PyTorch."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch


# ━━━━━━━━ Newton-Schulz Orthogonalization ━━━━━━━━

# github permlink: https://github.com/KellerJordan/Muon/blob/f90a42b28e00b8d9d2d05865fe90d9f39abcbcbd/muon.py#L16
DEFAULT_A = 3.4445
DEFAULT_B = -4.7750
DEFAULT_C = 2.0315
DEFAULT_NS_STEPS = 5


def newtonschulz5(
  G: torch.Tensor,
  steps: int = DEFAULT_NS_STEPS,
  eps: float = 1e-7,
) -> torch.Tensor:
  """Approximates the polar factor (U @ V^T) of a 2D matrix via 5-step Newton-Schulz."""
  if G.ndim != 2:
    raise ValueError(f"newtonschulz5 expects a 2D tensor, got shape {tuple(G.shape)}")

  a, b, c = DEFAULT_A, DEFAULT_B, DEFAULT_C
  X = G.bfloat16() if G.is_cuda else G.float()
  transposed = G.size(0) > G.size(1)
  if transposed:
    X = X.T

  X = X / (X.norm() + eps)  # normalization
  for _ in range(steps):
    A = X @ X.T
    B = b * A + c * (A @ A)
    X = a * X + B @ X

  if transposed:
    X = X.T
  return X.to(G.dtype)


# ━━━━━━━━ Muon Optimizer ━━━━━━━━


# Paper: Jordan et al. (2024) https://kellerjordan.github.io/posts/muon/ | Liu et al. (2025) https://arxiv.org/abs/2502.16982
class Muon(torch.optim.Optimizer):
  """Muon optimizer for 2D hidden weight matrices with aspect-ratio scaling."""

  def __init__(
    self,
    params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
    lr: float = 0.02,
    momentum: float = 0.95,
    nesterov: bool = True,
    weight_decay: float = 0.0,
    ns_steps: int = DEFAULT_NS_STEPS,
  ) -> None:
    """Initializes Muon hyperparameters and validates bounds."""
    if lr < 0.0:
      raise ValueError(f"Invalid learning rate: {lr}")
    if not (0.0 <= momentum < 1.0):
      raise ValueError(f"Invalid momentum: {momentum}")
    if weight_decay < 0.0:
      raise ValueError(f"Invalid weight_decay: {weight_decay}")
    if ns_steps < 1:
      raise ValueError(f"Invalid ns_steps: {ns_steps}")

    defaults: dict[str, Any] = {
      "lr": lr,
      "momentum": momentum,
      "nesterov": nesterov,
      "weight_decay": weight_decay,
      "ns_steps": ns_steps,
    }
    super().__init__(params, defaults)

  @torch.no_grad()
  def step(self, closure: Callable[[], float] | None = None) -> float | None:
    """Performs a single Muon optimization step on 2D parameters."""
    loss: float | None = None
    if closure is not None:
      with torch.enable_grad():
        loss = closure()

    for group in self.param_groups:
      lr: float = group["lr"]
      mu: float = group["momentum"]
      nesterov: bool = group["nesterov"]
      wd: float = group["weight_decay"]
      ns_steps: int = group["ns_steps"]

      for p in group["params"]:
        if p.grad is None:
          continue
        if p.ndim != 2:
          raise ValueError(f"Muon only supports 2D params, got shape {tuple(p.shape)}")

        g = p.grad
        state = self.state[p]
        if len(state) == 0:
          state["buf"] = torch.zeros_like(p)

        # EMA Momentum
        buf: torch.Tensor = state["buf"]
        buf.lerp_(g, 1.0 - mu)  # buf = mu * buf + (1 - mu) * g (EMA of grads) [blend old buf toward g]
        # Nesterov lookahead
        m = g.lerp(buf, mu) if nesterov else buf
        o = newtonschulz5(m, steps=ns_steps)

        # Moonlight 0.2*sqrt(max(m, n)) RMS matching: https://arxiv.org/pdf/2605.10468 (Appendix B)
        scale = 0.2 * max(p.size(0), p.size(1)) ** 0.5
        if wd != 0.0:
          p.mul_(1.0 - lr * wd)
        p.add_(o, alpha=-lr * scale)

    return loss
