"""Generic Modal GPU launcher for trainbench experiments (zero Modal imports inside trainbench/ or experiments/)."""

from __future__ import annotations

import os
import shlex
import subprocess

import modal


# ━━━━━━━━ Modal App & Image ━━━━━━━━

app = modal.App("trainbench")
volume = modal.Volume.from_name("trainbench-vol", create_if_missing=True)

image = (
  modal.Image.debian_slim(python_version="3.12")
  .uv_pip_install(
    "torch>=2.5.0",
    "transformers>=4.46.0",
    "datasets>=3.0.0",
    "zstandard>=0.23.0",
    "einops>=0.8.0",
    "safetensors>=0.4.5",
    "wandb>=0.18.0",
    "huggingface_hub>=0.26.0",
  )
  .env({"HF_HOME": "/vol/hf_cache", "PYTHONPATH": "/root/trainbench"})
  .add_local_dir(
    ".",
    remote_path="/root/trainbench",
    ignore=[".git", ".cache", "data", "checkpoints", "__pycache__", "*.pyc", ".mypy_cache", ".ruff_cache"],
  )
)


# ━━━━━━━━ Remote Runner ━━━━━━━━


@app.function(
  image=image,
  gpu="A100",
  volumes={"/vol": volume},
  secrets=[modal.Secret.from_dotenv()],
  timeout=3600,
)
def run_remote(module: str, args: str = "") -> None:  # allow: Modal @app.function entrypoint
  """Executes `python -m <module> <args>` on a Modal GPU and commits volume cache."""
  os.chdir("/root/trainbench")
  cmd = ["python", "-u", "-m", module, *shlex.split(args)]
  print(f"Running on Modal: {' '.join(cmd)}", flush=True)
  try:
    subprocess.run(cmd, check=True)
  finally:
    volume.commit()


@app.local_entrypoint()
def main(
  module: str = "experiments.adam_to_muon.train",
  args: str = "",
  gpu: str = "A100",
) -> None:
  """Launches a trainbench module on Modal with configurable --gpu (e.g. T4, L4, A10G, A100, H100)."""
  run_remote.with_options(gpu=gpu).remote(module=module, args=args)
