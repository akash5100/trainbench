"""Subspace-constrained Muon optimizer for Stage 2 spectral ablations."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Literal

import torch

from trainbench.optim.torch.muon import DEFAULT_NS_STEPS, newtonschulz5


# ━━━━━━━━ Subspace Basis Construction ━━━━━━━━

SubspaceMode = Literal["top", "bottom", "random_svd", "random_haar"]
VALID_MODES: tuple[SubspaceMode, ...] = ("top", "bottom", "random_svd", "random_haar")


# ━━━━━━━━  precompute frozen W0 short-side basis Q ━━━━━━━━
@torch.no_grad()
def build_subspace_basis(
  w0: torch.Tensor,
  mode: SubspaceMode,
  fraction: float = 0.5,
  generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, Literal["right", "left"]]:
  """Builds a frozen orthonormal basis Q on the short dimension of W0.

  Convention (matches Stage 1 short-side split):
    - rows >= cols (tall/square): right/input side Q of shape (cols, k)
    - rows < cols  (wide):        left/output side Q of shape (rows, k)
  """
  if w0.ndim != 2:
    raise ValueError(f"Expected 2D weight matrix, got shape {tuple(w0.shape)}")
  if mode not in VALID_MODES:
    raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
  if not (0.0 < fraction < 1.0):
    raise ValueError(f"fraction must be in (0, 1), got {fraction}")

  rows, cols = w0.shape
  short_dim = min(rows, cols)
  k = int(round(short_dim * fraction))
  if not (1 <= k < short_dim):
    raise ValueError(f"Computed rank k={k} out of bounds for short_dim={short_dim}")

  side: Literal["right", "left"] = "right" if rows >= cols else "left"

  if mode == "random_haar":
    g = torch.randn(short_dim, k, generator=generator, dtype=torch.float32)
    q, r_mat = torch.linalg.qr(g, mode="reduced")
    signs = torch.sign(torch.diag(r_mat))
    signs[signs == 0] = 1.0
    q = (q * signs).contiguous()
    return q.to(device=w0.device, dtype=torch.float32), side

  u, _, vh = torch.linalg.svd(w0.detach().float(), full_matrices=False)
  if mode == "top":
    idx = torch.arange(0, k, device=w0.device)
  elif mode == "bottom":
    idx = torch.arange(short_dim - k, short_dim, device=w0.device)
  else:  # random_svd
    idx = torch.randperm(short_dim, generator=generator)[:k].sort().values.to(w0.device)

  if side == "right":
    q = vh[idx, :].T.contiguous()
  else:
    q = u[:, idx].contiguous()
  return q.to(device=w0.device, dtype=torch.float32), side


# ━━━━━━━━ SubspaceMuon Optimizer ━━━━━━━━


class SubspaceMuon(torch.optim.Optimizer):
  """Muon restricted to a frozen one-sided short-dimension subspace of W0.

  Projects momentum into the k-dimensional allowed basis Q *before* Newton-Schulz (NS5(m @ Q) @ Q.T
  for tall/square; Q @ NS5(Q.T @ m) for wide) so Newton-Schulz optimizes purely inside the allowed
  subspace with zero bf16 leakage into the frozen complement and preserves Muon's native
  per-direction spectral scaling.
  """

  def __init__(
    self,
    params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
    lr: float = 0.02,
    momentum: float = 0.95,
    nesterov: bool = True,
    weight_decay: float = 0.0,
    ns_steps: int = DEFAULT_NS_STEPS,
    # ━━━━━━━━ subspace args (mode/fraction/seed), strict WD=0 guard, and W0 SVD basis Q ━━━━━━━━
    mode: SubspaceMode = "top",
    fraction: float = 0.5,
    seed: int = 42,
    ns_fn: Callable[[torch.Tensor, int], torch.Tensor] = newtonschulz5,
  ) -> None:
    """Initializes SubspaceMuon and precomputes frozen W0 subspace bases."""
    if lr < 0.0:
      raise ValueError(f"Invalid learning rate: {lr}")
    if not (0.0 <= momentum < 1.0):
      raise ValueError(f"Invalid momentum: {momentum}")
    if weight_decay != 0.0:
      raise ValueError(f"SubspaceMuon requires weight_decay=0.0 to avoid shrinking frozen directions, got {weight_decay}")
    if ns_steps < 1:
      raise ValueError(f"Invalid ns_steps: {ns_steps}")
    if mode not in VALID_MODES:
      raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
    if not (0.0 < fraction < 1.0):
      raise ValueError(f"fraction must be in (0, 1), got {fraction}")

    defaults: dict[str, Any] = {
      "lr": lr,
      "momentum": momentum,
      "nesterov": nesterov,
      "weight_decay": weight_decay,
      "ns_steps": ns_steps,
      "mode": mode,
      "fraction": fraction,
    }
    super().__init__(params, defaults)
    self._ns_fn = ns_fn

    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
      for group in self.param_groups:
        if group["weight_decay"] != 0.0:
          raise ValueError(f"SubspaceMuon requires weight_decay=0.0, got {group['weight_decay']}")
        for p in group["params"]:
          if p.ndim != 2:
            raise ValueError(f"SubspaceMuon only supports 2D params, got shape {tuple(p.shape)}")
          q, _ = build_subspace_basis(
            p,
            mode=group["mode"],
            fraction=group["fraction"],
            generator=gen,
          )
          self.state[p]["Q"] = q

  # ━━━━━━━━ project momentum into Q before NS5, then lift back ━━━━━━━━
  @torch.no_grad()
  def compute_orthogonal_update(
    self,
    m: torch.Tensor,
    q: torch.Tensor,
    side: Literal["right", "left"],
    ns_steps: int,
  ) -> torch.Tensor:
    """Computes the exact subspace-native Newton-Schulz orthogonal update."""
    m_f = m.float()
    if side == "right":
      o_sub = self._ns_fn(m_f @ q, ns_steps)
      return (o_sub.float() @ q.T).to(m.dtype)
    o_sub = self._ns_fn(q.T @ m_f, ns_steps)
    return (q @ o_sub.float()).to(m.dtype)

  @torch.no_grad()
  def step(self, closure: Callable[[], float] | None = None) -> float | None:
    """Performs a single subspace-constrained Muon step on 2D parameters."""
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

      # ━━━━━━━━ require WD=0 and run subspace-projected NS5 instead of full newtonschulz5 ━━━━━━━━
      if wd != 0.0:
        raise ValueError(f"SubspaceMuon requires weight_decay=0.0, got {wd}")

      for p in group["params"]:
        if p.grad is None:
          continue

        g = p.grad
        state = self.state[p]
        if "buf" not in state:
          state["buf"] = torch.zeros_like(p)

        # EMA Momentum
        buf: torch.Tensor = state["buf"]
        buf.lerp_(g, 1.0 - mu)
        # Nesterov lookahead
        m = g.lerp(buf, mu) if nesterov else buf

        q: torch.Tensor = state["Q"]
        if q.device != p.device:
          q = q.to(p.device)
          state["Q"] = q
        side: Literal["right", "left"] = "right" if p.size(0) >= p.size(1) else "left"

        o = self.compute_orthogonal_update(m, q, side, ns_steps)

        # Moonlight 0.2*sqrt(max(m, n)) RMS matching: https://arxiv.org/pdf/2605.10468 (Appendix B)
        scale = 0.2 * max(p.size(0), p.size(1)) ** 0.5
        p.add_(o, alpha=-lr * scale)

    return loss
