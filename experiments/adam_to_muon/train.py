"""Stage 1 CPT training loop for EleutherAI/pythia-160m (AdamW baseline)."""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F

from trainbench.optim.torch import AdamW, Muon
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
from .dataset import DATASET_PRESETS, DEFAULT_DATASET, DEFAULT_TRAIN_TOKENS, DEFAULT_VAL_TOKENS, ensure_datasets, get_tokenizer
from .evals import evaluate_loss, run_benchmarks
from .model import MODEL_ID, build_pythia, split_muon_params
from .subspace_muon import SubspaceMode, SubspaceMuon


# ━━━━━━━━ CLI Configuration ━━━━━━━━


def parse_args() -> argparse.Namespace:
  """Parses CLI hyperparameters for AdamW CPT."""
  parser = argparse.ArgumentParser(description="AdamW CPT on Pythia-160M")

  # Data pipeline (defaults aligned with EleutherAI/pythia-160m.yml)
  # https://github.com/EleutherAI/pythia/blob/main/models/160M/pythia-160m.yml
  parser.add_argument("--data-dir", type=str, default="data/adam_to_muon", help="Local path or hf://buckets/... URI")
  parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET, choices=list(DATASET_PRESETS))
  # 65,536 tok/step (305 steps @ 20M tok, seq_len=1024): https://arxiv.org/pdf/2611.03633 (Sec. C.2)
  parser.add_argument("--global-batch-size", type=int, default=65_536, help="Global batch size in tokens")
  parser.add_argument("--batch-size", type=int, default=16, help="Micro batch size")  # A100 (T=1024, B=16): grad_accum=4
  parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length")
  parser.add_argument("--train-tokens", type=int, default=DEFAULT_TRAIN_TOKENS)
  parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)

  # Model & optimizer
  parser.add_argument("--model-id", type=str, default=MODEL_ID)
  parser.add_argument("--opt", type=str, default="adamw", choices=["adamw", "muon"])
  # Aux AdamW defaults to 0.25 * muon_lr when --opt muon: https://arxiv.org/pdf/2611.03633 (Sec. C.2)
  parser.add_argument("--lr", type=float, default=None, help="Peak LR for AdamW / aux 1D+embed (defaults to 1e-5 or 0.25*muon_lr)")
  parser.add_argument("--muon-lr", type=float, default=None, help="Peak LR for Muon 2D params (defaults to --lr or 1e-5)")
  parser.add_argument("--aux-lr", type=float, default=None, help="Optional separate LR for embed/head/1D params when --opt adamw")
  parser.add_argument(
    "--subspace-mode",
    type=str,
    default="none",
    choices=["none", "top", "bottom", "random_svd", "random_haar"],
    help="Optional frozen W0 subspace constraint for Muon 2D params (Stage 2)",
  )
  parser.add_argument(
    "--subspace-fraction",
    type=float,
    default=0.5,
    help="Active singular-direction fraction in (0, 1) for SubspaceMuon (Stage 2)",
  )
  parser.add_argument("--subspace-seed", type=int, default=42, help="Seed for random_svd / random_haar subspace basis")
  parser.add_argument("--eta-min", type=float, default=0.1, help="Min LR ratio to peak LR (0.1 -> 1e-6)")
  parser.add_argument("--weight-decay", type=float, default=0.0)  # 0.0 so decoupled WD does not shrink frozen W_0 subspace
  parser.add_argument("--clip-grad", type=float, default=1.0)
  parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")
  parser.add_argument("--compile", action="store_true", help="Enable torch.compile on the model")

  # Schedule
  parser.add_argument("--epochs", type=int, default=1, help="Number of epochs over train shard")
  # 20 warmup steps (~6.5% of 305 steps): https://arxiv.org/pdf/2611.03633 (Sec. C.2)
  parser.add_argument("--warmup-steps", type=int, default=20, help="Linear warmup steps")
  parser.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "wsd"])
  parser.add_argument("--decay-fraction", type=float, default=0.1)

  # Eval, checkpointing & logging
  parser.add_argument("--val-interval", type=int, default=50, help="Evaluate val loss every N steps")
  parser.add_argument("--val-steps", type=int, default=20, help="Validation batches per eval")
  parser.add_argument("--skip-step-0", action="store_true", help="Skip Step-0 val loss & benchmark evals (useful for sweeps)")
  parser.add_argument("--bench-max-examples", type=int, default=0, help="Cap benchmark examples per task (0 = full split)")
  parser.add_argument("--save-dir", type=str, default="checkpoints/adam_to_muon", help="Local path or hf://buckets/... URI")
  parser.add_argument("--save-interval", type=int, default=0)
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


def build_optimizers(
  model: torch.nn.Module,
  opt_name: str,
  lr: float,
  muon_lr: float,
  weight_decay: float,
  aux_lr: float | None = None,
  subspace_mode: str = "none",
  subspace_fraction: float = 0.5,
  subspace_seed: int = 42,
) -> list[tuple[torch.optim.Optimizer, float]]:
  """Builds optimizer(s) paired with their peak learning rates."""
  if opt_name == "adamw":
    if aux_lr is not None:
      hidden_params, aux_params = split_muon_params(model)
      return [
        (AdamW(hidden_params, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay), lr),
        (AdamW(aux_params, lr=aux_lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay), aux_lr),
      ]
    return [(AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay), lr)]

  muon_params, adamw_params = split_muon_params(model)
  hidden_opt: torch.optim.Optimizer
  if subspace_mode != "none":
    hidden_opt = SubspaceMuon(
      muon_params,
      lr=muon_lr,
      weight_decay=weight_decay,
      mode=cast(SubspaceMode, subspace_mode),
      fraction=subspace_fraction,
      seed=subspace_seed,
    )
  else:
    hidden_opt = Muon(muon_params, lr=muon_lr, weight_decay=weight_decay)
  return [
    (hidden_opt, muon_lr),
    (AdamW(adamw_params, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay), lr),
  ]


def save_checkpoint(
  save_dir: Path,
  save_uri: str,
  step: int,
  model: torch.nn.Module,
  optimizers: list[tuple[torch.optim.Optimizer, float]],
  args: argparse.Namespace,
  uploader: ThreadPoolExecutor | None,
) -> None:
  """Saves model/optimizer state atomically and queues async bucket upload if configured."""
  # Write atomically to a temp file then rename so crashes never leave partial checkpoints on disk.
  save_dir.mkdir(parents=True, exist_ok=True)
  tmp_path = save_dir / f"ckpt_{step:06d}.pt.tmp"
  final_path = save_dir / f"ckpt_{step:06d}.pt"
  raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
  payload: dict[str, object] = {"step": step, "model": raw_model.state_dict(), "args": vars(args)}
  if args.save_interval > 0:
    payload["optimizers"] = [opt.state_dict() for opt, _ in optimizers]
  torch.save(payload, tmp_path)
  tmp_path.replace(final_path)
  print_rank0(f"  saved checkpoint: {final_path}")
  # Queue non-blocking upload to the configured remote bucket URI.
  upload_file_async(uploader, final_path, save_uri)


def maybe_resume(
  resume_arg: str,
  save_dir: Path | None,
  model: torch.nn.Module,
  optimizers: list[tuple[torch.optim.Optimizer, float]],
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

  for (opt, _), state in zip(optimizers, ckpt["optimizers"], strict=True):
    opt.load_state_dict(state)
  start_step = int(ckpt["step"])
  print_rank0(f"Resumed from {ckpt_path} at step {start_step}")
  return start_step


# ━━━━━━━━ Training Loop ━━━━━━━━


def train_one_epoch(
  model: torch.nn.Module,
  train_loader: DataLoader,
  ft_val_loader: DataLoader,
  pt_val_loader: DataLoader,
  optimizers: list[tuple[torch.optim.Optimizer, float]],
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

  def eval_and_log(cur_step: int) -> None:
    ft_loss = evaluate_loss(model, ft_val_loader, args.val_steps, device, amp_dtype, use_amp)
    pt_loss = evaluate_loss(model, pt_val_loader, args.val_steps, device, amp_dtype, use_amp)
    ft_ppl, pt_ppl = math.exp(min(ft_loss, 20.0)), math.exp(min(pt_loss, 20.0))
    print_rank0(f"step {cur_step:4d} | ft_loss {ft_loss:.4f} (ppl {ft_ppl:.2f}) | pt_loss {pt_loss:.4f} (ppl {pt_ppl:.2f})")
    if args.wandb and is_main_process():
      log_async({"val/ft_loss": ft_loss, "val/pt_loss": pt_loss, "val/ft_ppl": ft_ppl, "val/pt_ppl": pt_ppl}, step=cur_step)

  # Update learning rate for this step and clear previous gradients.
  for step in range(start_step, max_steps):
    if (step == 0 and not args.skip_step_0) or (step > 0 and step % args.val_interval == 0):
      eval_and_log(step)

    t0 = time.perf_counter()
    scale = get_lr_scale(step, max_steps, warmup_steps, args.eta_min, args.schedule, args.decay_fraction)
    for opt, peak_lr in optimizers:
      lr = peak_lr * scale
      for group in opt.param_groups:
        group["lr"] = lr
      opt.zero_grad(set_to_none=True)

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
    for opt, _ in optimizers:
      scaler.unscale_(opt)
    grad_norm = clip_gradients(model, args.clip_grad)
    for opt, _ in optimizers:
      scaler.step(opt)
    scaler.update()

    # Log throughput and loss metrics periodically to stdout and WandB.
    dt = time.perf_counter() - t0
    tok_per_sec = args.global_batch_size / max(dt, 1e-6)
    if step % 10 == 0 or step == max_steps - 1:
      train_ppl = math.exp(min(loss_accum, 20.0))
      dt_ms = dt * 1000.0
      lr_display = optimizers[0][1] * scale
      print_rank0(
        f"step {step:4d} | loss {loss_accum:.4f} | ppl {train_ppl:.2f} | lr {lr_display:.2e} "
        f"| gnorm {grad_norm:.2f} | dt {dt_ms:.0f}ms | {tok_per_sec:,.0f} tok/s"
      )
      if args.wandb and is_main_process():
        log_async(
          {
            "train/loss": loss_accum,
            "train/ppl": train_ppl,
            "train/lr": lr_display,
            "train/grad_norm": grad_norm,
            "train/dt_ms": dt_ms,
            "train/tok_s": tok_per_sec,
          },
          step=step,
        )

    # Save periodic checkpoints during training and a final checkpoint at the end.
    if save_dir is not None and is_main_process() and args.save_interval > 0 and (step + 1) % args.save_interval == 0:
      save_checkpoint(save_dir, save_uri, step + 1, model, optimizers, args, uploader)

  if save_dir is not None and is_main_process():
    save_checkpoint(save_dir, save_uri, max_steps, model, optimizers, args, uploader)

  eval_and_log(max_steps)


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
  paths = ensure_datasets(
    local_data_dir,
    train_tokens=args.train_tokens,
    val_tokens=args.val_tokens,
    model_id=args.model_id,
    dataset=args.dataset,
  )
  if is_bucket_uri(args.data_dir) and not had_meta and is_main_process():
    sync_to_bucket(local_data_dir, args.data_dir)

  # Build train/val dataloaders and compute total/warmup step counts.
  train_loader = DataLoader(paths["target_train"], batch_size=args.batch_size, seq_len=args.seq_len, shuffle=True, seed=args.seed)
  ft_val_loader = DataLoader(paths["target_val"], batch_size=args.batch_size, seq_len=args.seq_len, shuffle=False)
  pt_val_loader = DataLoader(paths["retain_val"], batch_size=args.batch_size, seq_len=args.seq_len, shuffle=False)
  # 50M: 24,414 * 2048 // 65,536 = 762 steps/epoch
  epoch_steps = (train_loader.num_blocks * args.seq_len) // args.global_batch_size
  max_steps = max(1, epoch_steps) * args.epochs

  # Resolve AdamW/aux_lr and Muon LRs (aux_lr = 0.25 * muon_lr when --lr omitted: https://arxiv.org/pdf/2611.03633 Sec. C.2).
  if args.opt == "adamw":
    aux_lr = 1e-5 if args.lr is None else args.lr
    effective_muon_lr = aux_lr
  else:
    effective_muon_lr = (1e-5 if args.lr is None else args.lr) if args.muon_lr is None else args.muon_lr
    aux_lr = 0.25 * effective_muon_lr if args.lr is None else args.lr
  default_prefix = f"{args.opt}_{args.subspace_mode}" if args.opt == "muon" and args.subspace_mode != "none" else args.opt
  exp_name = args.experiment_name or f"{default_prefix}-lr{effective_muon_lr if args.opt == 'muon' else aux_lr}"
  rank = get_rank()
  init_wandb(project="adam_to_muon", name=exp_name, config=vars(args), enabled=args.wandb, rank=rank)

  # Instantiate pretrained Pythia-160M model and optimizer(s).
  model = build_pythia(model_id=args.model_id, pretrained=True)
  torch.nn.Module.to(model, device=device)
  if args.compile:
    model = torch.compile(model)  # type: ignore[assignment]
  optimizers = build_optimizers(
    model,
    args.opt,
    aux_lr,
    effective_muon_lr,
    args.weight_decay,
    aux_lr=args.aux_lr if args.opt == "adamw" else None,
    subspace_mode=args.subspace_mode,
    subspace_fraction=args.subspace_fraction,
    subspace_seed=args.subspace_seed,
  )

  # Configure checkpoint directory, async bucket uploader, and optional resume.
  save_base = args.save_dir.rstrip("/")
  save_uri = save_base if save_base.endswith(f"/{exp_name}") else f"{save_base}/{exp_name}" if save_base else ""
  save_dir = resolve_local_dir(save_uri) if save_uri else None
  uploader = create_bucket_uploader(save_uri) if save_uri and is_main_process() else None
  start_step = maybe_resume(args.resume, save_dir, model, optimizers, args.reset)

  print_rank0(f"args={vars(args)}")
  print_rank0(f"device={device} dtype={amp_dtype} opt={args.opt} steps={max_steps} start_step={start_step} grad_accum={grad_accum_steps}")

  tokenizer, _ = get_tokenizer(args.model_id)
  eval_model = model._orig_mod if hasattr(model, "_orig_mod") else model
  if start_step == 0 and not args.skip_step_0:
    step0_bench = run_benchmarks(eval_model, tokenizer, device, torch.float32, False, max_examples=args.bench_max_examples)
    print_rank0("step    0 | " + " | ".join(f"{k.removeprefix('eval/')} {v:.4f}" for k, v in step0_bench.items()))
    if args.wandb and is_main_process():
      log_async(step0_bench, step=0)

  # Run the Stage 1 AdamW continual pretraining epoch.
  train_one_epoch(
    model=model,
    train_loader=train_loader,
    ft_val_loader=ft_val_loader,
    pt_val_loader=pt_val_loader,
    optimizers=optimizers,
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

  final_bench = run_benchmarks(eval_model, tokenizer, device, torch.float32, False, max_examples=args.bench_max_examples)
  print_rank0(f"step {max_steps:4d} | " + " | ".join(f"{k.removeprefix('eval/')} {v:.4f}" for k, v in final_bench.items()))
  if args.wandb and is_main_process():
    log_async(final_bench, step=max_steps)

  # Flush pending bucket uploads and shut down telemetry loggers cleanly.
  if uploader is not None:
    uploader.shutdown(wait=True)
  finish_wandb(enabled=args.wandb, rank=rank)
  shutdown_logger(wait=True)


if __name__ == "__main__":
  main()
