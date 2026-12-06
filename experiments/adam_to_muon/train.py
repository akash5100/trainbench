"""Stage 1 CPT training loop for EleutherAI/pythia-160m (AdamW baseline)."""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from trainbench.optim.torch import AdamW
from trainbench.utils import (
  create_bucket_uploader,
  finish_wandb,
  init_wandb,
  is_bucket_uri,
  log_async,
  resolve_local_dir,
  shutdown_logger,
  sync_to_bucket,
  upload_file_async,
)
from trainbench.utils.torch import (
  clip_gradients,
  configure_mixed_precision,
  get_autocast_dtype,
  get_device,
  get_rank,
  is_main_process,
  print_rank0,
  seed_everything,
)

from .dataloader import DataLoader
from .dataset import DEFAULT_TRAIN_TOKENS, DEFAULT_VAL_TOKENS, ensure_datasets
from .model import MODEL_ID, build_pythia


# ━━━━━━━━ CLI Configuration ━━━━━━━━


def parse_args() -> argparse.Namespace:
  """Parses CLI hyperparameters for AdamW CPT."""
  parser = argparse.ArgumentParser(description="AdamW CPT on Pythia-160M")

  # Data pipeline (defaults aligned with EleutherAI/pythia-160m.yml)
  # https://github.com/EleutherAI/pythia/blob/main/models/160M/pythia-160m.yml
  parser.add_argument("--data-dir", type=str, default="data/adam_to_muon", help="Local path or hf://buckets/... URI")
  parser.add_argument("--global-batch-size", type=int, default=65_536, help="Global batch size in tokens")  # 2**16 = 32 * 2048 (arXiv:2611.03633)
  parser.add_argument("--batch-size", type=int, default=4, help="Micro batch size")  # T4: grad_accum=8; A100 (B=16): grad_accum=2
  parser.add_argument("--seq-len", type=int, default=2048, help="Sequence length")  # Pythia-160M context length (arXiv:2304.01373)
  parser.add_argument("--train-tokens", type=int, default=DEFAULT_TRAIN_TOKENS)
  parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)

  # Model & optimizer
  parser.add_argument("--model-id", type=str, default=MODEL_ID)
  parser.add_argument("--lr", type=float, default=6e-4, help="Peak LR for AdamW")
  parser.add_argument("--eta-min", type=float, default=0.1, help="Min LR ratio to peak LR (0.1 -> 6e-5)")
  parser.add_argument("--weight-decay", type=float, default=0.0)  # 0.0 so decoupled WD does not shrink frozen W_0 subspace
  parser.add_argument("--clip-grad", type=float, default=1.0)
  parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")

  # Schedule
  parser.add_argument("--epochs", type=int, default=1, help="Number of epochs over train shard")
  parser.add_argument("--warmup-steps", type=int, default=20, help="Linear warmup steps")  # matches arXiv:2611.03633
  parser.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "wsd"])
  parser.add_argument("--decay-fraction", type=float, default=0.1)

  # Checkpointing & logging
  parser.add_argument("--save-dir", type=str, default="checkpoints/adam_to_muon", help="Local path or hf://buckets/... URI")
  parser.add_argument("--save-interval", type=int, default=200)
  parser.add_argument("--resume", type=str, default="", help="Checkpoint path, filename, or 'latest'")
  parser.add_argument("--reset", action="store_true", help="Reset step and optimizer state when resuming")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--wandb", action="store_true")
  parser.add_argument("--experiment-name", type=str, default="")

  return parser.parse_args()


# ━━━━━━━━ Schedule & Checkpoint Helpers ━━━━━━━━


def get_lr_scale(step: int, max_steps: int, warmup_steps: int, eta_min: float, schedule: str, decay_fraction: float) -> float:
  """Computes multiplicative LR scale in [eta_min, 1.0] for cosine or WSD (Warmup Stable Decay) schedules."""
  # Linearly ramp LR scale from 0 to 1 over warmup_steps.
  if warmup_steps > 0 and step < warmup_steps:
    return (step + 1) / warmup_steps

  # Cosine annealing from 1.0 down to eta_min over remaining steps.
  if schedule == "cosine":
    denom = max(1, max_steps - warmup_steps)
    ratio = min(1.0, max(0.0, (step - warmup_steps) / denom))
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return eta_min + coeff * (1.0 - eta_min)

  # WSD: hold steady at 1.0 until decay_start, then linearly decay to eta_min.
  decay_start = int(max_steps * (1.0 - decay_fraction))
  if step < decay_start:
    return 1.0
  denom = max(1, max_steps - decay_start)
  ratio = min(1.0, max(0.0, (step - decay_start) / denom))
  return 1.0 - ratio * (1.0 - eta_min)


def save_checkpoint(
  save_dir: Path,
  save_uri: str,
  step: int,
  model: torch.nn.Module,
  optimizer: torch.optim.Optimizer,
  args: argparse.Namespace,
  uploader: ThreadPoolExecutor | None,
) -> None:
  """Saves model/optimizer state atomically and queues async bucket upload if configured."""
  # Write atomically to a temp file then rename so crashes never leave partial checkpoints on disk.
  save_dir.mkdir(parents=True, exist_ok=True)
  tmp_path = save_dir / f"ckpt_{step:06d}.pt.tmp"
  final_path = save_dir / f"ckpt_{step:06d}.pt"
  torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "args": vars(args)}, tmp_path)
  tmp_path.replace(final_path)
  print_rank0(f"  saved checkpoint: {final_path}")
  # Queue non-blocking upload to the configured remote bucket URI.
  upload_file_async(uploader, final_path, save_uri)


def maybe_resume(
  resume_arg: str,
  save_dir: Path | None,
  model: torch.nn.Module,
  optimizer: torch.optim.Optimizer,
  reset: bool,
) -> int:
  """Restores model (and optimizer/step unless reset=True) from a checkpoint if found."""
  if not resume_arg:
    return 0

  # Resolve checkpoint path from 'latest', an explicit path, or save_dir/<name>.
  ckpt_path: Path | None = None
  if resume_arg == "latest" and save_dir is not None and save_dir.exists():
    ckpts = sorted(save_dir.glob("ckpt_*.pt"))
    ckpt_path = ckpts[-1] if ckpts else None
  else:
    candidate = Path(resume_arg)
    if candidate.exists():
      ckpt_path = candidate
    elif save_dir is not None and (save_dir / resume_arg).exists():
      ckpt_path = save_dir / resume_arg

  if ckpt_path is None:
    print_rank0(f"Resume checkpoint not found ({resume_arg}); starting from step 0.")
    return 0

  # Load weights into model, and optionally reset step/optimizer state for a fresh stage.
  ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  model.load_state_dict(ckpt["model"])
  if reset:
    print_rank0(f"Resumed weights from {ckpt_path} (reset step=0)")
    return 0

  optimizer.load_state_dict(ckpt["optimizer"])
  start_step = int(ckpt["step"])
  print_rank0(f"Resumed from {ckpt_path} at step {start_step}")
  return start_step


# ━━━━━━━━ Training Loop ━━━━━━━━


def train_one_epoch(
  model: torch.nn.Module,
  train_loader: DataLoader,
  optimizer: torch.optim.Optimizer,
  scaler: torch.amp.GradScaler,
  device: torch.device,
  amp_dtype: torch.dtype,
  use_amp: bool,
  start_step: int,
  max_steps: int,
  warmup_steps: int,
  grad_accum_steps: int,
  args: argparse.Namespace,
  save_dir: Path | None,
  save_uri: str,
  uploader: ThreadPoolExecutor | None,
) -> None:
  """Runs one CPT epoch with gradient accumulation, cosine/WSD LR schedule, and checkpointing."""
  model.train()
  ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if use_amp else nullcontext()

  # Update learning rate for this step and clear previous gradients.
  for step in range(start_step, max_steps):
    t0 = time.perf_counter()
    scale = get_lr_scale(step, max_steps, warmup_steps, args.eta_min, args.schedule, args.decay_fraction)
    lr = args.lr * scale
    for group in optimizer.param_groups:
      group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)

    # Accumulate scaled cross-entropy gradients across micro-batches.
    loss_accum = 0.0
    for _ in range(grad_accum_steps):
      x, y = train_loader.next_batch()
      x, y = x.to(device), y.to(device)
      with ctx:
        logits = model(input_ids=x).logits
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten()) / grad_accum_steps
      scaler.scale(loss).backward()
      loss_accum += float(loss.item())

    # Unscale gradients, clip norm, and step optimizer/scaler.
    scaler.unscale_(optimizer)
    grad_norm = clip_gradients(model, args.clip_grad)
    scaler.step(optimizer)
    scaler.update()

    # Log throughput and loss metrics periodically to stdout and WandB.
    dt = time.perf_counter() - t0
    tok_per_sec = args.global_batch_size / max(dt, 1e-6)
    if step % 10 == 0 or step == max_steps - 1:
      print_rank0(f"step {step:4d} | loss {loss_accum:.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f} | {tok_per_sec:,.0f} tok/s")
      if args.wandb and is_main_process():
        log_async({"train/loss": loss_accum, "train/lr": lr, "train/grad_norm": grad_norm, "train/tok_s": tok_per_sec}, step=step)

    # Save periodic checkpoints during training and a final checkpoint at the end.
    if save_dir is not None and is_main_process() and args.save_interval > 0 and (step + 1) % args.save_interval == 0:
      save_checkpoint(save_dir, save_uri, step + 1, model, optimizer, args, uploader)

  if save_dir is not None and is_main_process():
    save_checkpoint(save_dir, save_uri, max_steps, model, optimizer, args, uploader)


# ━━━━━━━━ Main Entrypoint ━━━━━━━━


def main() -> None:
  """Initializes runtime, data, model, and runs Stage 1 AdamW CPT."""
  # Parse CLI args, fix random seeds, and configure device/AMP precision.
  args = parse_args()
  seed_everything(args.seed)

  device = get_device(verbose=is_main_process())
  use_amp = not args.no_amp and device.type == "cuda"
  amp_dtype = get_autocast_dtype(device) if use_amp else torch.float32
  scaler = configure_mixed_precision(use_amp, device=device)

  # Derive gradient accumulation steps from global token batch size.
  tokens_per_micro = args.batch_size * args.seq_len
  if args.global_batch_size % tokens_per_micro != 0:
    raise ValueError(f"global_batch_size ({args.global_batch_size}) must be divisible by B*T ({tokens_per_micro})")
  grad_accum_steps = args.global_batch_size // tokens_per_micro

  # Prepare local uint16 shards and sync newly built datasets to bucket if configured.
  local_data_dir = resolve_local_dir(args.data_dir)
  had_meta = (local_data_dir / "meta.json").exists()
  paths = ensure_datasets(local_data_dir, train_tokens=args.train_tokens, val_tokens=args.val_tokens, model_id=args.model_id)
  if is_bucket_uri(args.data_dir) and not had_meta and is_main_process():
    sync_to_bucket(local_data_dir, args.data_dir)

  # Build train dataloader and compute total/warmup step counts.
  train_loader = DataLoader(paths["target_train"], batch_size=args.batch_size, seq_len=args.seq_len, shuffle=True, seed=args.seed)
  # 50M: 24,414 * 2048 // 65,536 = 762 steps/epoch
  epoch_steps = (train_loader.num_blocks * args.seq_len) // args.global_batch_size
  max_steps = max(1, epoch_steps) * args.epochs

  # Initialize WandB run on rank 0.
  exp_name = args.experiment_name or f"adamw-lr{args.lr}"
  rank = get_rank()
  init_wandb(project="adam_to_muon", name=exp_name, config=vars(args), enabled=args.wandb, rank=rank)

  # Instantiate pretrained Pythia-160M model and AdamW optimizer.
  model = build_pythia(model_id=args.model_id, pretrained=True)
  torch.nn.Module.to(model, device=device)
  optimizer = AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay)

  # Configure checkpoint directory, async bucket uploader, and optional resume.
  save_uri = f"{args.save_dir.rstrip('/')}/{exp_name}" if args.save_dir else ""
  save_dir = resolve_local_dir(save_uri) if save_uri else None
  uploader = create_bucket_uploader(save_uri) if save_uri and is_main_process() else None
  start_step = maybe_resume(args.resume, save_dir, model, optimizer, args.reset)

  print_rank0(f"device={device} dtype={amp_dtype} steps={max_steps} start_step={start_step} grad_accum={grad_accum_steps}")

  # Run the Stage 1 AdamW continual pretraining epoch.
  train_one_epoch(
    model=model,
    train_loader=train_loader,
    optimizer=optimizer,
    scaler=scaler,
    device=device,
    amp_dtype=amp_dtype,
    use_amp=use_amp,
    start_step=start_step,
    max_steps=max_steps,
    warmup_steps=args.warmup_steps,
    grad_accum_steps=grad_accum_steps,
    args=args,
    save_dir=save_dir,
    save_uri=save_uri,
    uploader=uploader,
  )

  # Flush pending bucket uploads and shut down telemetry loggers cleanly.
  if uploader is not None:
    uploader.shutdown(wait=True)
  finish_wandb(enabled=args.wandb, rank=rank)
  shutdown_logger(wait=True)


if __name__ == "__main__":
  main()
