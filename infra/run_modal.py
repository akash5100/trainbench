"""Generic Modal GPU launcher for trainbench experiments (zero Modal imports inside trainbench/ or experiments/)."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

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
  .env({"HF_HOME": "/vol/hf_cache", "PYTHONPATH": "/root/trainbench", "TOKENIZERS_PARALLELISM": "false"})
  .add_local_dir(
    "trainbench",
    remote_path="/root/trainbench/trainbench",
    ignore=["__pycache__", "*.pyc"],
  )
  .add_local_dir(
    "experiments",
    remote_path="/root/trainbench/experiments",
    ignore=["__pycache__", "*.pyc", "*.ipynb", "records"],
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
  """Executes `python -u -m <module> <args>` and tees stdout/stderr to /vol/records/<run_name>.txt."""
  os.chdir("/root/trainbench")
  tokens = shlex.split(args)
  run_name = next(
    (
      tokens[i + 1] if tok == "--experiment-name" else tok.split("=", 1)[1]
      for i, tok in enumerate(tokens)
      if (tok == "--experiment-name" and i + 1 < len(tokens)) or tok.startswith("--experiment-name=")
    ),
    f"{module.rsplit('.', 1)[-1]}_{int(time.time())}",
  )
  log_dir = Path("/vol/records")
  log_dir.mkdir(parents=True, exist_ok=True)
  log_path = log_dir / f"{run_name}.txt"

  cmd = ["python", "-u", "-m", module, *tokens]
  print(f"Running on Modal: {' '.join(cmd)}", flush=True)
  try:
    with log_path.open("w", encoding="utf-8") as log_file:
      proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
      assert proc.stdout is not None
      for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_file.write(line)
      ret = proc.wait()
      if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)
  finally:
    volume.commit()


@app.local_entrypoint()
def main(
  module: str = "experiments.adam_to_muon.train",
  args: str = "",
  gpu: str = "A100",
  spawn: bool = False,
) -> None:
  """Launches one or more (`;;`-separated) runs on Modal, optionally via async .spawn()."""
  fn = run_remote.with_options(gpu=gpu)
  arg_list = [a.strip() for a in args.split(";;") if a.strip()] or [""]
  if spawn:
    for item in arg_list:
      call = fn.spawn(module=module, args=item)
      print(f"Spawned {call.object_id}: {item}")
  else:
    for item in arg_list:
      fn.remote(module=module, args=item)
