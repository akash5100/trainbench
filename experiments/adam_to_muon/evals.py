"""Transparent native evaluation for dual-domain val loss and Pythia-160M benchmarks."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset

from trainbench.utils.torch import configure_mixed_precision, get_autocast_dtype, get_device, is_main_process, print_rank0

from .dataloader import DataLoader
from .dataset import get_tokenizer
from .model import MODEL_ID, build_pythia


# ━━━━━━━━ Dual-Domain Val Loss ━━━━━━━━


@torch.no_grad()
def evaluate_loss(
  model: torch.nn.Module,
  loader: DataLoader,
  val_steps: int,
  device: torch.device,
  amp_dtype: torch.dtype,
  use_amp: bool,
) -> float:
  """Evaluates average cross-entropy loss over deterministic validation batches."""
  model.eval()
  loader.reset()
  steps = min(val_steps, loader.num_batches)
  ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if use_amp else nullcontext()

  total_loss = 0.0
  for _ in range(steps):
    x, y = loader.next_batch()
    x, y = x.to(device), y.to(device)
    with ctx:
      logits = model(input_ids=x).logits
      loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    total_loss += float(loss.item())

  model.train()
  return total_loss / max(1, steps)


# ━━━━━━━━ Multiple-Choice & LAMBADA Scoring ━━━━━━━━


def _score_mc_example(
  model: torch.nn.Module,
  ctx_ids: list[int],
  choice_ids_list: list[list[int]],
  label: int,
  device: torch.device,
  amp_dtype: torch.dtype,
  use_amp: bool,
  max_ctx: int = 2048,
) -> tuple[bool, bool]:
  """Scores multiple-choice completions and returns (acc_hit, acc_norm_hit)."""
  num_choices = len(choice_ids_list)
  seqs: list[list[int]] = []
  masks: list[list[int]] = []
  for choice_ids in choice_ids_list:
    keep_ctx = max(0, max_ctx - len(choice_ids))
    c_ids = ctx_ids[-keep_ctx:] if keep_ctx > 0 else []
    seqs.append(c_ids + choice_ids)
    masks.append([0] * len(c_ids) + [1] * len(choice_ids))

  max_len = max(len(s) for s in seqs)
  tokens = torch.zeros((num_choices, max_len), dtype=torch.long, device=device)
  mask = torch.zeros((num_choices, max_len), dtype=torch.float32, device=device)
  for i, (s, m) in enumerate(zip(seqs, masks, strict=True)):
    tokens[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    mask[i, : len(m)] = torch.tensor(m, dtype=torch.float32, device=device)

  amp_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if use_amp else nullcontext()
  with amp_ctx:
    logits = model(input_ids=tokens).logits

  shift_logits = logits[:, :-1, :].float()
  shift_targets = tokens[:, 1:]
  shift_mask = mask[:, 1:]

  per_tok_loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_targets.reshape(-1), reduction="none")
  per_tok_loss = per_tok_loss.view(num_choices, -1)

  sum_loss = (per_tok_loss * shift_mask).sum(dim=-1)
  mean_loss = sum_loss / shift_mask.sum(dim=-1).clamp(min=1.0)
  return int(sum_loss.argmin().item()) == label, int(mean_loss.argmin().item()) == label


def _run_mc_task(
  model: torch.nn.Module,
  tokenizer: Any,
  examples: list[tuple[str, list[str], int]],
  device: torch.device,
  amp_dtype: torch.dtype,
  use_amp: bool,
) -> tuple[float, float]:
  """Evaluates a list of (context, choices, label) examples for acc and acc_norm."""
  correct = 0
  correct_norm = 0
  for ctx_text, choices, label in examples:
    ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
    choice_ids_list = [tokenizer.encode(" " + c, add_special_tokens=False) for c in choices]
    hit, hit_norm = _score_mc_example(model, ctx_ids, choice_ids_list, label, device, amp_dtype, use_amp)
    correct += int(hit)
    correct_norm += int(hit_norm)
  n = max(1, len(examples))
  return correct / n, correct_norm / n


# ━━━━━━━━ Benchmark Suite ━━━━━━━━


@torch.no_grad()
def run_benchmarks(
  model: torch.nn.Module,
  tokenizer: Any,
  device: torch.device,
  amp_dtype: torch.dtype,
  use_amp: bool,
  max_examples: int = 0,
) -> dict[str, float]:
  """Runs LAMBADA, SciQ, PIQA, and ARC-Easy zero-shot benchmarks (acc and acc_norm)."""

  def load_split(name: str, config: str | None, split: str) -> Any:
    ds = load_dataset(name, config, split=split)
    return ds.select(range(min(max_examples, len(ds)))) if max_examples > 0 else ds

  def eval_lambada() -> float:
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if use_amp else nullcontext()
    ds = load_split("EleutherAI/lambada_openai", "en", "test")
    correct = 0
    for row in ds:
      ctx_text, target_word = row["text"].rsplit(" ", 1)
      ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
      target_ids = tokenizer.encode(" " + target_word, add_special_tokens=False)
      tokens = torch.tensor([(ctx_ids + target_ids)[-2048:]], dtype=torch.long, device=device)
      with amp_ctx:
        logits = model(input_ids=tokens).logits
      pred_ids = logits[0, -len(target_ids) - 1 : -1, :].argmax(dim=-1).tolist()
      correct += int(pred_ids == target_ids)
    return correct / max(1, len(ds))

  def eval_sciq() -> tuple[float, float]:
    examples = [
      (
        f"{r['support']}\nQuestion: {r['question']}\nAnswer:" if r["support"] else f"Question: {r['question']}\nAnswer:",
        [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]],
        0,
      )
      for r in load_split("allenai/sciq", None, "test")
    ]
    return _run_mc_task(model, tokenizer, examples, device, amp_dtype, use_amp)

  def eval_piqa() -> tuple[float, float]:
    examples = [(f"Question: {r['goal']}\nAnswer:", [r["sol1"], r["sol2"]], int(r["label"])) for r in load_split("baber/piqa", None, "validation")]
    return _run_mc_task(model, tokenizer, examples, device, amp_dtype, use_amp)

  def eval_arc_easy() -> tuple[float, float]:
    examples = [
      (f"Question: {r['question']}\nAnswer:", r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))
      for r in load_split("allenai/ai2_arc", "ARC-Easy", "test")
    ]
    return _run_mc_task(model, tokenizer, examples, device, amp_dtype, use_amp)

  model.eval()
  results: dict[str, float] = {"eval/lambada_acc": eval_lambada()}
  results["eval/sciq_acc"], results["eval/sciq_acc_norm"] = eval_sciq()
  results["eval/piqa_acc"], results["eval/piqa_acc_norm"] = eval_piqa()
  results["eval/arc_easy_acc"], results["eval/arc_easy_acc_norm"] = eval_arc_easy()
  model.train()
  return results


# ━━━━━━━━ Standalone CLI ━━━━━━━━


def main() -> None:
  """Evaluates Step-0 Pythia-160M or a saved checkpoint on the 4 capability benchmarks."""
  parser = argparse.ArgumentParser(description="Evaluate Pythia-160M on LAMBADA, SciQ, PIQA, and ARC-Easy")
  parser.add_argument("--model-id", type=str, default=MODEL_ID)
  parser.add_argument("--ckpt", type=str, default="", help="Optional checkpoint .pt path")
  parser.add_argument("--max-examples", type=int, default=0, help="Limit examples per task (0 = full split)")
  parser.add_argument("--no-amp", action="store_true")
  args = parser.parse_args()

  device = get_device(verbose=is_main_process())
  use_amp = not args.no_amp and device.type == "cuda"
  amp_dtype = get_autocast_dtype(device) if use_amp else torch.float32
  configure_mixed_precision(use_amp, device=device)

  tokenizer, _ = get_tokenizer(args.model_id)
  model = build_pythia(model_id=args.model_id, pretrained=True)
  if args.ckpt:
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
  torch.nn.Module.to(model, device=device)

  metrics = run_benchmarks(model, tokenizer, device, amp_dtype, use_amp, max_examples=args.max_examples)
  for k, v in metrics.items():
    print_rank0(f"  {k}: {v:.4f}")


if __name__ == "__main__":
  main()
