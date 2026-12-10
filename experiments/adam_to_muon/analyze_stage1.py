"""Stage 1 checkpoint weight-diff, Measure A (SVD spectrum + srank), and Measure B (surgical eval)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from trainbench.utils.bucket import resolve_local_dir
from trainbench.utils.torch import get_autocast_dtype, get_device

from .dataloader import DataLoader
from .evals import evaluate_loss
from .model import MODEL_ID, build_pythia, classify_param


# ━━━━━━━━ Defaults ━━━━━━━━

DEFAULT_CKPT_ROOT = "hf://buckets/akzsh/trainbench/adam_to_muon/checkpoints"
DEFAULT_DATA_DIR = "hf://buckets/akzsh/trainbench/adam_to_muon/data/stackmathqa"
DEFAULT_PLOT_DIR = "experiments/adam_to_muon/assets"
DEFAULT_RUNS = (
  "adamw-stackmathqa-20m-3e-6",
  "adamw-stackmathqa-20m-1e-5",
  "muon-stackmathqa-20m-1e-5",
  "muon-stackmathqa-20m-3e-5",
)
MODULE_FAMILIES = ("query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h")
SURGICAL_ARMS = ("Step 0", "Full", "Embed/1D Only", "Hidden Full", "Hidden Top-50%", "Hidden Bot-50%")


# ━━━━━━━━ SVD Basis & Measure A ━━━━━━━━


def build_svd_basis(w0_state: dict[str, torch.Tensor]) -> dict[str, tuple[str, torch.Tensor]]:  # allow: shared SVD basis
  """Precomputes short-side singular bases (U or Vh) for each 2D hidden W_0."""
  basis: dict[str, tuple[str, torch.Tensor]] = {}
  for name, w0 in w0_state.items():
    if classify_param(name, w0) != "2d_hidden":
      continue
    u, _, vh = torch.linalg.svd(w0.float(), full_matrices=False)
    num_rows, num_cols = w0.shape
    basis[name] = ("right", vh) if num_rows >= num_cols else ("left", u)
  return basis


def analyze_checkpoint(
  ckpt_path: Path,
  w0_state: dict[str, torch.Tensor],
  svd_basis: dict[str, tuple[str, torch.Tensor]],
  bins: int = 100,
) -> tuple[dict[str, float], dict[str, tuple[float, float]], np.ndarray]:
  """Computes per-group norms, Measure A cumulative spectral energy, and per-family srank."""
  payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  ft_state: dict[str, torch.Tensor] = payload["model"]

  sq_diff: dict[str, float] = {"2d_hidden": 0.0, "embeddings": 0.0, "1d_norms_bias": 0.0}
  sq_base: dict[str, float] = {"2d_hidden": 0.0, "embeddings": 0.0, "1d_norms_bias": 0.0}
  fam_diff: dict[str, float] = {f: 0.0 for f in MODULE_FAMILIES}
  fam_top50: dict[str, float] = {f: 0.0 for f in MODULE_FAMILIES}
  fam_sranks: dict[str, list[float]] = {f: [] for f in MODULE_FAMILIES}
  spec_bins = np.zeros(bins, dtype=np.float64)
  top50_sq = 0.0
  top10_sq = 0.0
  stable_ranks: list[float] = []

  for name, w0 in w0_state.items():
    w0_f = w0.float()
    dw = ft_state[name].float() - w0_f
    dw_sq = float(dw.pow(2).sum().item())
    w0_sq = float(w0_f.pow(2).sum().item())
    group = classify_param(name, w0_f)
    sq_diff[group] += dw_sq
    sq_base[group] += w0_sq

    if group == "2d_hidden":
      side, ortho = svd_basis[name]
      if side == "right":
        coords = dw @ ortho.T
        per_sv = coords.pow(2).sum(dim=0).numpy()
      else:
        coords = ortho.T @ dw
        per_sv = coords.pow(2).sum(dim=1).numpy()

      short_dim = len(per_sv)
      half_rank = short_dim // 2
      tenth_rank = max(1, short_dim // 10)
      t50_sq = float(per_sv[:half_rank].sum())
      top50_sq += t50_sq
      top10_sq += float(per_sv[:tenth_rank].sum())

      bin_idx = (np.arange(short_dim) * bins) // short_dim
      spec_bins += np.bincount(bin_idx, weights=per_sv, minlength=bins)

      spec_norm = float(torch.linalg.matrix_norm(dw, ord=2).item())
      srank = dw_sq / (spec_norm * spec_norm) if spec_norm > 1e-12 else 0.0
      if spec_norm > 1e-12:
        stable_ranks.append(srank)

      fam = next((f for f in MODULE_FAMILIES if f".{f}." in name), "")
      if fam in fam_diff:
        fam_diff[fam] += dw_sq
        fam_top50[fam] += t50_sq
        if spec_norm > 1e-12:
          fam_sranks[fam].append(srank)

  hidden_sq = max(sq_diff["2d_hidden"], 1e-12)
  top50_pct = 100.0 * top50_sq / hidden_sq
  cum_curve = 100.0 * np.cumsum(spec_bins) / hidden_sq

  summary = {
    "2d_delta": sq_diff["2d_hidden"] ** 0.5,
    "2d_rel": (sq_diff["2d_hidden"] / sq_base["2d_hidden"]) ** 0.5,
    "emb_rel": (sq_diff["embeddings"] / sq_base["embeddings"]) ** 0.5,
    "1d_rel": (sq_diff["1d_norms_bias"] / sq_base["1d_norms_bias"]) ** 0.5,
    "top50_pct": top50_pct,
    "top10_pct": 100.0 * top10_sq / hidden_sq,
    "mean_srank": sum(stable_ranks) / max(len(stable_ranks), 1),
  }
  family_stats = {
    f: (
      100.0 * fam_top50[f] / max(fam_diff[f], 1e-12),
      sum(fam_sranks[f]) / max(len(fam_sranks[f]), 1),
    )
    for f in MODULE_FAMILIES
  }
  return summary, family_stats, cum_curve


# ━━━━━━━━ Measure B: Surgical Eval ━━━━━━━━


def run_surgical_eval(
  ckpt_path: Path,
  w0_state: dict[str, torch.Tensor],
  svd_basis: dict[str, tuple[str, torch.Tensor]],
  data_dir: Path,
  val_steps: int,
  batch_size: int,
  seq_len: int,
) -> dict[str, tuple[float, float]]:
  """Evaluates (ft_loss, pt_loss) isolating Embed/1D Only vs pure Hidden Full/Top-50%/Bot-50%."""
  device = get_device(verbose=False)
  use_amp = device.type == "cuda"
  amp_dtype = get_autocast_dtype(device) if use_amp else torch.float32

  payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  ft_state: dict[str, torch.Tensor] = payload["model"]

  meta = json.loads((data_dir / "meta.json").read_text())
  target_slug = str(meta["target_dataset"]).split("/")[1]
  ft_loader = DataLoader(data_dir / f"{target_slug}_val.bin", batch_size=batch_size, seq_len=seq_len, shuffle=False)
  pt_loader = DataLoader(data_dir / "pile-uncopyrighted_val.bin", batch_size=batch_size, seq_len=seq_len, shuffle=False)

  model = build_pythia(model_id=MODEL_ID, pretrained=False)
  torch.nn.Module.to(model, device=device)
  results: dict[str, tuple[float, float]] = {}

  for arm in SURGICAL_ARMS:
    patched: dict[str, torch.Tensor] = {}
    for name, w0 in w0_state.items():
      is_hidden = classify_param(name, w0) == "2d_hidden"
      if arm == "Step 0":
        patched[name] = w0
      elif arm == "Full":
        patched[name] = ft_state[name]
      elif arm == "Embed/1D Only":
        patched[name] = w0 if is_hidden else ft_state[name]
      elif not is_hidden:
        patched[name] = w0
      elif arm == "Hidden Full":
        patched[name] = ft_state[name]
      else:
        w0_f = w0.float()
        dw = ft_state[name].float() - w0_f
        side, ortho = svd_basis[name]
        half_rank = min(w0_f.shape) // 2
        if side == "right":
          v_top = ortho[:half_rank, :]
          dw_top = (dw @ v_top.T) @ v_top
        else:
          u_top = ortho[:, :half_rank]
          dw_top = u_top @ (u_top.T @ dw)
        delta = dw_top if arm == "Hidden Top-50%" else (dw - dw_top)
        patched[name] = (w0_f + delta).to(dtype=ft_state[name].dtype)

    model.load_state_dict(patched, strict=False)
    ft_loss = evaluate_loss(model, ft_loader, val_steps, device, amp_dtype, use_amp)
    pt_loss = evaluate_loss(model, pt_loader, val_steps, device, amp_dtype, use_amp)
    results[arm] = (ft_loss, pt_loss)

  return results


# ━━━━━━━━ Plotting ━━━━━━━━


def save_analysis_plot(
  curves: list[tuple[str, np.ndarray]],
  family_rows: list[tuple[str, dict[str, tuple[float, float]]]],
  surgical: list[tuple[str, dict[str, tuple[float, float]]]],
  plot_dir: Path,
) -> Path:
  """Saves 3-panel LaTeX figure: Measure A spectrum, per-family srank, and Measure B surgical eval."""
  import matplotlib.pyplot as plt

  plt.rcParams.update(
    {
      "font.family": "serif",
      "font.serif": ["Times New Roman", "DejaVu Serif"],
      "mathtext.fontset": "cm",
      "axes.spines.top": False,
      "axes.spines.right": False,
      "axes.linewidth": 0.9,
      "xtick.direction": "in",
      "ytick.direction": "in",
      "xtick.labelsize": 9.0,
      "ytick.labelsize": 9.0,
      "axes.labelsize": 10.0,
      "axes.titlesize": 10.5,
      "legend.frameon": True,
      "legend.edgecolor": "#cccccc",
      "legend.facecolor": "white",
      "legend.framealpha": 0.95,
    }
  )
  plot_dir.mkdir(parents=True, exist_ok=True)
  blue, red, orange, gray = "#1f77b4", "#d62728", "#ff7f0e", "#4d4d4d"

  fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.0), dpi=220)
  fig.patch.set_facecolor("white")

  # Panel (a): Cumulative Spectral Energy Curve
  xs = np.linspace(1.0, 100.0, len(curves[0][1]))
  ax1.plot([0.0, 100.0], [0.0, 100.0], "--", color=gray, lw=1.0, label="Uniform (isotropic)")
  style_map = {
    "adamw-stackmathqa-20m-3e-6": ("AdamW (3e-6)", blue, "-", 2.0),
    "muon-stackmathqa-20m-1e-5": ("Muon (1e-5)", red, "-", 2.0),
    "muon-stackmathqa-20m-3e-5": ("Muon (3e-5)", orange, "--", 1.8),
  }
  for run, curve in curves:
    if run in style_map:
      lbl, col, ls, lw = style_map[run]
      ax1.plot(np.concatenate(([0.0], xs)), np.concatenate(([0.0], curve)), ls=ls, color=col, lw=lw, label=lbl)
  ax1.set_xlim(0, 100)
  ax1.set_ylim(0, 100)
  ax1.set_title(r"(a) Measure A: Spectral Energy in $W_0$ Basis")
  ax1.set_xlabel(r"Top Fraction of $W_0$ Singular Vectors (%)")
  ax1.set_ylabel(r"Cumulative % of $\|\Delta W_{2\mathrm{D}}\|_F^2$")
  ax1.grid(True, ls=":", alpha=0.4)
  ax1.legend(fontsize=8.2, loc="lower right")

  # Panel (b): Stable Rank by Module Family
  fam_labels = ["QKV", "Attn Out", "MLP Up", "MLP Down"]
  fam_map = dict(family_rows)
  x = np.arange(len(MODULE_FAMILIES))
  w = 0.25
  for idx, (run, lbl, col) in enumerate(
    [
      ("adamw-stackmathqa-20m-3e-6", "AdamW (3e-6)", blue),
      ("muon-stackmathqa-20m-1e-5", "Muon (1e-5)", red),
      ("muon-stackmathqa-20m-3e-5", "Muon (3e-5)", orange),
    ]
  ):
    vals = [fam_map[run][f][1] for f in MODULE_FAMILIES]
    ax2.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col, alpha=0.9)
  ax2.set_xticks(x)
  ax2.set_xticklabels(fam_labels)
  ax2.set_title(r"(b) Update Stable Rank ($\|\Delta W\|_F^2 / \|\Delta W\|_2^2$)")
  ax2.set_xlabel("2D Transformer Module Family")
  ax2.set_ylabel("Mean Stable Rank")
  ax2.grid(True, axis="y", ls=":", alpha=0.4)
  ax2.legend(fontsize=8.2, loc="upper left")

  # Panel (c): Measure B Surgical Eval (Delta pt_loss above Step 0)
  plot_arms = ("Full", "Embed/1D Only", "Hidden Full", "Hidden Top-50%", "Hidden Bot-50%")
  x3 = np.arange(len(plot_arms))
  w3 = 0.34
  run_1e5 = dict(surgical)["muon-stackmathqa-20m-1e-5"]
  run_3e5 = dict(surgical)["muon-stackmathqa-20m-3e-5"]
  s0_ft_1, s0_pt_1 = run_1e5["Step 0"]
  s0_ft_3, s0_pt_3 = run_3e5["Step 0"]
  pt_1e5 = [run_1e5[a][1] - s0_pt_1 for a in plot_arms]
  pt_3e5 = [run_3e5[a][1] - s0_pt_3 for a in plot_arms]
  ax3.bar(x3 - w3 / 2, pt_1e5, w3, label=r"Muon (1e-5)", color=red, alpha=0.9)
  ax3.bar(x3 + w3 / 2, pt_3e5, w3, label=r"Muon (3e-5)", color=orange, alpha=0.9)
  for xi, (v1, v3) in enumerate(zip(pt_1e5, pt_3e5, strict=True)):
    ft1 = run_1e5[plot_arms[xi]][0] - s0_ft_1
    ft3 = run_3e5[plot_arms[xi]][0] - s0_ft_3
    ax3.text(xi - w3 / 2, max(v1, 0.0) + 0.004, f"{v1:+.3f}\n({ft1:+.2f})", ha="center", va="bottom", fontsize=6.6, color=red)
    ax3.text(xi + w3 / 2, max(v3, 0.0) + 0.004, f"{v3:+.3f}\n({ft3:+.2f})", ha="center", va="bottom", fontsize=6.6, color="#b45309")
  ax3.axhline(0.0, color=gray, ls="--", lw=0.9)
  ax3.set_xticks(x3)
  ax3.set_xticklabels(["Full", "Emb/1D\nOnly", "Hidden\nFull", "Hidden\nTop-50%", "Hidden\nBot-50%"], fontsize=8.0)
  ax3.set_ylim(min(0.0, min(pt_1e5 + pt_3e5) * 1.15), max(pt_3e5) * 1.32)
  ax3.set_title(r"(c) Measure B: Surgical $\Delta\mathcal{L}_{\mathrm{PT}}$ ($\Delta\mathcal{L}_{\mathrm{FT}}$)")
  ax3.set_xlabel("Subspace Updated vs. $W_0$")
  ax3.set_ylabel(r"Forgetting $\Delta\mathcal{L}_{\mathrm{PT}} \downarrow$")
  ax3.grid(True, axis="y", ls=":", alpha=0.4)
  ax3.legend(fontsize=8.0, loc="upper right")

  plt.tight_layout(w_pad=1.8)
  out_path = plot_dir / "stage1_weight_and_svd.png"
  plt.savefig(out_path, bbox_inches="tight")
  plt.close(fig)
  return out_path


# ━━━━━━━━ CLI ━━━━━━━━


def main() -> None:
  """Runs Stage 1 Measure A + Measure B analysis across saved checkpoints."""
  parser = argparse.ArgumentParser(description="Analyze Stage 1 checkpoints vs W_0.")
  parser.add_argument("--ckpt-root", type=str, default=DEFAULT_CKPT_ROOT)
  parser.add_argument("--ckpt-name", type=str, default="ckpt_000305.pt")
  parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
  parser.add_argument("--plot-dir", type=str, default=DEFAULT_PLOT_DIR)
  parser.add_argument("--json-out", type=str, default="")
  parser.add_argument("--val-steps", type=int, default=20)
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument("--seq-len", type=int, default=1024)
  parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
  args = parser.parse_args()

  data_dir = resolve_local_dir(args.data_dir)
  base_model = build_pythia(model_id=MODEL_ID, pretrained=True)
  w0_state = {k: v.detach().cpu() for k, v in base_model.named_parameters() if v.requires_grad}
  svd_basis = build_svd_basis(w0_state)

  header = f"{'run':28s} | {'||dW2d||':>8s} | {'rel_2d':>7s} | {'rel_emb':>7s} | {'rel_1d':>7s} | {'top50%':>7s} | {'top10%':>7s} | {'srank':>6s}"
  print(header)
  print("-" * len(header))
  curves: list[tuple[str, np.ndarray]] = []
  family_rows: list[tuple[str, dict[str, tuple[float, float]]]] = []
  ckpt_paths: dict[str, Path] = {}
  for run in args.runs:
    run_dir = resolve_local_dir(f"{args.ckpt_root.rstrip('/')}/{run}")
    path = run_dir / args.ckpt_name
    ckpt_paths[run] = path
    summary, fam_stats, cum_curve = analyze_checkpoint(path, w0_state, svd_basis)
    curves.append((run, cum_curve))
    family_rows.append((run, fam_stats))
    print(
      f"{run:28s} | {summary['2d_delta']:8.3f} | {summary['2d_rel']:7.4f} | {summary['emb_rel']:7.4f} | "
      f"{summary['1d_rel']:7.4f} | {summary['top50_pct']:6.2f}% | {summary['top10_pct']:6.2f}% | {summary['mean_srank']:6.2f}"
    )

  print("\nPer-module-family Top-50% energy (mean srank):")
  for run, fam_stats in family_rows:
    parts = " | ".join(f"{f}={fam_stats[f][0]:5.2f}% ({fam_stats[f][1]:6.1f})" for f in MODULE_FAMILIES)
    print(f"  {run:28s} | {parts}")

  surgical_runs = list(args.runs)
  surgical_results: list[tuple[str, dict[str, tuple[float, float]]]] = []
  print("\nMeasure B (Zero-Retraining Surgical Eval):")
  for run in surgical_runs:
    res = run_surgical_eval(ckpt_paths[run], w0_state, svd_basis, data_dir, args.val_steps, args.batch_size, args.seq_len)
    surgical_results.append((run, res))
    for arm, (ft_l, pt_l) in res.items():
      print(f"  {run:28s} | {arm:14s} | ft_loss {ft_l:.4f} | pt_loss {pt_l:.4f}")

  if args.json_out:
    out_json = Path(args.json_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
      "curves": {r: c.tolist() for r, c in curves},
      "families": {r: fam for r, fam in family_rows},
      "surgical": {r: res for r, res in surgical_results},
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved JSON: {out_json}")

  if args.plot_dir:
    out_path = save_analysis_plot(curves, family_rows, surgical_results, Path(args.plot_dir))
    print(f"\nSaved plot: {out_path}")


if __name__ == "__main__":
  main()
