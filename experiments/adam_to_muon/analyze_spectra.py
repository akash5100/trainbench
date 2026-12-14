"""Dump ΔW singular-value spectra and per-layer stats for Stage 1 checkpoints."""

from __future__ import annotations

import json

import torch

from trainbench.utils.bucket import resolve_local_dir

from .model import MODEL_ID, build_pythia, classify_param


# ━━━━━━━━ Constants ━━━━━━━━

CKPT_ROOT = "hf://buckets/akzsh/trainbench/adam_to_muon/checkpoints"
RUNS = (
  "adamw-gsm8k-20m-3e-5",
  "adamw-split-gsm8k-20m-3e-5",
  "muon-gsm8k-20m-5e-5",
)
FAMILIES = ("query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h")


# ━━━━━━━━ Extraction ━━━━━━━━


def main() -> None:
  """Computes ΔW singular value spectra and per-layer top50%/srank for each run."""
  base_model = build_pythia(model_id=MODEL_ID, pretrained=True)
  w0_state = {k: v.detach().cpu() for k, v in base_model.named_parameters() if v.requires_grad}

  basis: dict[str, tuple[str, torch.Tensor]] = {}
  for name, w0 in w0_state.items():
    if classify_param(name, w0) != "2d_hidden":
      continue
    u, _, vh = torch.linalg.svd(w0.float(), full_matrices=False)
    basis[name] = ("right", vh) if w0.shape[0] >= w0.shape[1] else ("left", u)

  out: dict[str, object] = {}
  for run in RUNS:
    ckpt_path = resolve_local_dir(f"{CKPT_ROOT}/{run}") / "ckpt_000305.pt"
    ft_state: dict[str, torch.Tensor] = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]

    fam_norm_sum: dict[str, torch.Tensor] = {f: torch.zeros(768) for f in FAMILIES}
    fam_raw_sum: dict[str, torch.Tensor] = {f: torch.zeros(768) for f in FAMILIES}
    fam_cnt: dict[str, int] = {f: 0 for f in FAMILIES}
    layer_top50: dict[str, list[float]] = {f: [0.0] * 12 for f in FAMILIES}
    layer_srank: dict[str, list[float]] = {f: [0.0] * 12 for f in FAMILIES}

    for name, w0 in w0_state.items():
      if classify_param(name, w0) != "2d_hidden":
        continue
      fam = next(f for f in FAMILIES if f".{f}." in name)
      layer_idx = int(name.split(".layers.")[1].split(".")[0])
      dw = ft_state[name].float() - w0.float()

      sv = torch.linalg.svdvals(dw)
      fam_raw_sum[fam] += sv
      fam_norm_sum[fam] += sv / sv[0].clamp(min=1e-12)
      fam_cnt[fam] += 1

      dw_sq = float(dw.pow(2).sum().item())
      layer_srank[fam][layer_idx] = round(dw_sq / float(sv[0].pow(2).clamp(min=1e-12).item()), 2)

      side, ortho = basis[name]
      coords = (dw @ ortho.T) if side == "right" else (ortho.T @ dw)
      per_sv = coords.pow(2).sum(dim=0 if side == "right" else 1)
      t50 = float(per_sv[: len(per_sv) // 2].sum().item())
      layer_top50[fam][layer_idx] = round(100.0 * t50 / max(dw_sq, 1e-12), 2)

    out[run] = {
      "norm_sv": {f: [round(float(x), 5) for x in (fam_norm_sum[f] / fam_cnt[f]).tolist()] for f in FAMILIES},
      "raw_sv": {f: [round(float(x), 6) for x in (fam_raw_sum[f] / fam_cnt[f]).tolist()] for f in FAMILIES},
      "layer_top50": layer_top50,
      "layer_srank": layer_srank,
    }

  print("SPECTRA_JSON_START")
  for run, payload in out.items():
    print(f"SPECTRA_RUN:{run}:{json.dumps(payload)}")
  print("SPECTRA_JSON_END")


if __name__ == "__main__":
  main()
