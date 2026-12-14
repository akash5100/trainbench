"""Verification suite for SubspaceMuon before Stage 2 GPU runs."""

from __future__ import annotations

import torch

from experiments.adam_to_muon.subspace_muon import SubspaceMuon
from trainbench.optim.torch.muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, DEFAULT_NS_STEPS


# ━━━━━━━━ Constants ━━━━━━━━

PYTHIA_160M_SHAPES = [
  ("qkv", (2304, 768)),
  ("attn_dense", (768, 768)),
  ("mlp_up", (3072, 768)),
  ("mlp_down", (768, 3072)),
]


# ━━━━━━━━ Reference NS5 Helpers ━━━━━━━━


def _ns5_bf16(G: torch.Tensor, steps: int = DEFAULT_NS_STEPS, eps: float = 1e-7) -> torch.Tensor:
  """Forces the exact CUDA bf16 Newton-Schulz path even on CPU."""
  X = G.bfloat16()
  transposed = G.size(0) > G.size(1)
  if transposed:
    X = X.T
  X = X / (X.norm() + eps)
  for _ in range(steps):
    A = X @ X.T
    B = DEFAULT_B * A + DEFAULT_C * (A @ A)
    X = DEFAULT_A * X + B @ X
  if transposed:
    X = X.T
  return X.to(G.dtype)


def _ns5_fp64(G: torch.Tensor, steps: int = DEFAULT_NS_STEPS, eps: float = 1e-12) -> torch.Tensor:
  """Exact fp64 Newton-Schulz for algebraic equivalence checks."""
  X = G.double()
  transposed = G.size(0) > G.size(1)
  if transposed:
    X = X.T
  X = X / (X.norm() + eps)
  for _ in range(steps):
    A = X @ X.T
    B = DEFAULT_B * A + DEFAULT_C * (A @ A)
    X = DEFAULT_A * X + B @ X
  if transposed:
    X = X.T
  return X


# ━━━━━━━━ Tests ━━━━━━━━


def test_bf16_zero_leak_flat_spectrum_and_multistep_energy() -> None:
  """Verifies zero bf16 leakage, flat spectrum, and 10-step Measure A energy."""
  torch.manual_seed(0)
  for name, (r, c) in PYTHIA_160M_SHAPES:
    w0 = torch.randn(r, c)
    u0, _, vh0 = torch.linalg.svd(w0, full_matrices=False)
    k = min(r, c) // 2

    for mode in ("top", "bottom"):
      p = torch.nn.Parameter(w0.clone())
      opt = SubspaceMuon([p], lr=1e-4, mode=mode, ns_fn=_ns5_bf16)
      q = opt.state[p]["Q"]
      side: str = "right" if r >= c else "left"

      assert not q.requires_grad
      assert torch.allclose(q.T @ q, torch.eye(k), atol=1e-5)

      if side == "right":
        q_frozen = vh0[k:, :].T if mode == "top" else vh0[:k, :].T
      else:
        q_frozen = u0[:, k:] if mode == "top" else u0[:, :k]

      m = torch.randn_like(w0)
      o = opt.compute_orthogonal_update(m, q, side, DEFAULT_NS_STEPS)
      leak_o = ((o @ q_frozen).norm() / o.norm()).item() if side == "right" else ((q_frozen.T @ o).norm() / o.norm()).item()
      svals = torch.linalg.svdvals(o)
      assert leak_o < 1e-5, f"{name} {mode}: bf16 step leak={leak_o:.2e}"
      assert 0.5 < svals[:k].min().item() and svals[:k].max().item() < 1.35
      assert svals[k:].max().item() < 1e-5

      for _ in range(10):
        p.grad = torch.randn_like(p)
        opt.step()
      dw = p.detach() - w0
      if side == "right":
        e_frozen = ((dw @ q_frozen).norm() ** 2 / dw.norm() ** 2).item()
        e_allowed = ((dw @ q).norm() ** 2 / dw.norm() ** 2).item()
      else:
        e_frozen = ((q_frozen.T @ dw).norm() ** 2 / dw.norm() ** 2).item()
        e_allowed = ((q.T @ dw).norm() ** 2 / dw.norm() ** 2).item()

      assert e_frozen < 1e-5, f"{name} {mode}: frozen energy={e_frozen:.2e}"
      assert abs(e_allowed - 1.0) < 1e-4, f"{name} {mode}: allowed energy={e_allowed:.6f}"
      print(f"[PASS] {name:10s} {mode:6s} | leak_o={leak_o:.2e} | E_frozen={e_frozen:.2e} | sv_active=[{svals[:k].min():.3f}, {svals[:k].max():.3f}]")


def test_fp64_algebraic_equivalence() -> None:
  """Verifies NS5(M @ Q) @ Q.T == NS5(M @ Q @ Q.T) in fp64."""
  torch.manual_seed(1)
  for r, c in [(256, 64), (64, 256)]:
    w = torch.randn(r, c, dtype=torch.float64)
    m = torch.randn(r, c, dtype=torch.float64)
    u, _, vh = torch.linalg.svd(w, full_matrices=False)
    k = min(r, c) // 2
    if r >= c:
      q = vh[:k, :].T
      o_compact = _ns5_fp64(m @ q) @ q.T
      o_full_proj = _ns5_fp64(m @ (q @ q.T))
    else:
      q = u[:, :k]
      o_compact = q @ _ns5_fp64(q.T @ m)
      o_full_proj = _ns5_fp64((q @ q.T) @ m)

    rel_diff = (o_compact - o_full_proj).norm().item() / o_compact.norm().item()
    assert rel_diff < 1e-12, f"fp64 algebraic mismatch: {rel_diff:.2e}"
  print("[PASS] fp64 algebraic equivalence (< 1e-12)")


def test_top_vs_bottom_norm_parity() -> None:
  """Verifies Top and Bottom modes produce matched update norms."""
  torch.manual_seed(2)
  for name, shape in PYTHIA_160M_SHAPES:
    w0 = torch.randn(*shape)
    g = torch.randn(*shape)
    p_top = torch.nn.Parameter(w0.clone())
    p_bot = torch.nn.Parameter(w0.clone())
    opt_top = SubspaceMuon([p_top], lr=1e-4, mode="top", ns_fn=_ns5_bf16)
    opt_bot = SubspaceMuon([p_bot], lr=1e-4, mode="bottom", ns_fn=_ns5_bf16)
    p_top.grad = g.clone()
    p_bot.grad = g.clone()
    opt_top.step()
    opt_bot.step()
    ratio = (p_top.detach() - w0).norm().item() / (p_bot.detach() - w0).norm().item()
    assert 0.95 < ratio < 1.05, f"{name}: Top/Bot step norm ratio={ratio:.4f}"
  print("[PASS] Top vs. Bottom step norm parity")


def test_guardrails_state_dict_and_zero_grad() -> None:
  """Verifies weight_decay/ndim guardrails, zero-grad stability, and state_dict."""
  try:
    SubspaceMuon([torch.nn.Parameter(torch.randn(16, 16))], weight_decay=0.01)
    raise AssertionError("Expected ValueError for weight_decay != 0")
  except ValueError:
    pass

  try:
    SubspaceMuon([torch.nn.Parameter(torch.randn(16))])
    raise AssertionError("Expected ValueError for 1D parameter")
  except ValueError:
    pass

  p = torch.nn.Parameter(torch.randn(64, 32))
  opt = SubspaceMuon([p], lr=1e-4, mode="top", ns_fn=_ns5_bf16)
  p.grad = torch.zeros_like(p)
  opt.step()
  assert torch.isfinite(p).all()

  p.grad = torch.randn_like(p)
  opt.step()
  sd = opt.state_dict()
  p2 = torch.nn.Parameter(p.detach().clone())
  opt2 = SubspaceMuon([p2], lr=1e-4, mode="top", ns_fn=_ns5_bf16)
  opt2.load_state_dict(sd)
  assert torch.allclose(opt2.state[p2]["Q"], opt.state[p]["Q"])
  assert torch.allclose(opt2.state[p2]["buf"], opt.state[p]["buf"])
  print("[PASS] Guardrails, zero-grad, and state_dict roundtrip")


if __name__ == "__main__":
  test_bf16_zero_leak_flat_spectrum_and_multistep_energy()
  test_fp64_algebraic_equivalence()
  test_top_vs_bottom_norm_parity()
  test_guardrails_state_dict_and_zero_grad()
  print("\nALL SUBSPACE MUON CHECKS PASSED.")
