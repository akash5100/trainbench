"""Streaming dataset preparation for fixed uint16 token shards."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


# ━━━━━━━━ Constants ━━━━━━━━

MODEL_ID = "EleutherAI/pythia-160m"
# Dataset presets for Stage 1/2 CPT: https://arxiv.org/pdf/2611.03633 (Sec. C.2 & D.3 Fig. 15)
DATASET_PRESETS: dict[str, tuple[str, str | None]] = {
  "finemath": ("HuggingFaceTB/finemath", "finemath-4plus"),
  "stackmathqa": ("math-ai/StackMathQA", "stackmathqa1600k"),
  "gsm8k": ("openai/gsm8k", "main"),
}
DEFAULT_DATASET = "gsm8k"
TARGET_DATASET_ID, TARGET_SUBSET = DATASET_PRESETS[DEFAULT_DATASET]
RETAIN_DATASET_ID = "monology/pile-uncopyrighted"

DEFAULT_TRAIN_TOKENS = 20_000_000  # 20M
DEFAULT_VAL_TOKENS = 1_000_000  # 1M
TOKENIZE_BATCH_SIZE = 256


# ━━━━━━━━ Token Stream Writer ━━━━━━━━


def _iter_token_batches(
  doc_stream: Iterator[dict[str, Any]],
  tokenizer: Any,
  eos_id: int,
  target_tokens: int,
) -> tuple[np.ndarray, int]:
  """Streams documents, tokenizes in batches, and stops once target_tokens is reached."""
  chunks: list[np.ndarray] = []
  total_tokens = 0
  total_docs = 0
  text_batch: list[str] = []

  def flush_batch() -> None:
    nonlocal total_tokens, total_docs
    if not text_batch:
      return
    encoded = tokenizer(text_batch, add_special_tokens=False)["input_ids"]
    flat: list[int] = []
    for ids in encoded:
      if not ids:
        continue
      flat.extend(ids)
      flat.append(eos_id)
      total_docs += 1
      if total_tokens + len(flat) >= target_tokens:
        break
    if flat:
      arr = np.asarray(flat, dtype=np.uint16)
      chunks.append(arr)
      total_tokens += len(arr)
    text_batch.clear()

  for row in doc_stream:
    if "Q" in row and "A" in row:
      text = f"Question:\n{row['Q']}\n\nAnswer:\n{row['A']}"
    elif "question" in row and "answer" in row:
      text = f"Question:\n{row['question']}\n\nAnswer:\n{row['answer']}"
    else:
      text = str(row["text"])
    if not text:
      continue
    text_batch.append(text)
    if len(text_batch) >= TOKENIZE_BATCH_SIZE:
      flush_batch()
      if total_tokens >= target_tokens:
        break

  if total_tokens < target_tokens:
    flush_batch()

  if total_tokens < target_tokens:
    raise RuntimeError(f"Stream exhausted at {total_tokens:,} tokens before reaching target {target_tokens:,}")

  tokens = np.concatenate(chunks)[:target_tokens]
  return tokens, total_docs


def _write_shard(path: Path, tokens: np.ndarray) -> None:
  """Writes a uint16 token array atomically via a temporary file."""
  tmp_path = path.with_suffix(".bin.tmp")
  tokens.tofile(tmp_path)
  tmp_path.replace(path)


def get_tokenizer(model_id: str = MODEL_ID) -> tuple[Any, int]:
  """Loads the tokenizer and returns (tokenizer, eos_token_id)."""
  tokenizer = AutoTokenizer.from_pretrained(model_id)
  if tokenizer.vocab_size >= 65_536:
    raise ValueError(f"Tokenizer vocab_size {tokenizer.vocab_size} exceeds uint16 range")
  return tokenizer, int(tokenizer.eos_token_id)


def _dataset_slug(dataset_id: str) -> str:
  """Extracts a filesystem-safe dataset name from a Hugging Face repo ID."""
  return dataset_id.rsplit("/", 1)[-1]


# ━━━━━━━━ Public Entrypoint ━━━━━━━━


def ensure_datasets(
  data_dir: str | Path,
  train_tokens: int = DEFAULT_TRAIN_TOKENS,
  val_tokens: int = DEFAULT_VAL_TOKENS,
  model_id: str = MODEL_ID,
  dataset: str | None = None,
  target_dataset_id: str = TARGET_DATASET_ID,
  target_subset: str | None = TARGET_SUBSET,
  retain_dataset_id: str = RETAIN_DATASET_ID,
) -> dict[str, Path]:
  """Prepares fixed target val/train and retain val uint16 shards if missing."""
  if dataset is not None:
    target_dataset_id, target_subset = DATASET_PRESETS[dataset]
  out_dir = Path(data_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  target_name = _dataset_slug(target_dataset_id)
  retain_name = _dataset_slug(retain_dataset_id)
  target_spec = f"{target_dataset_id}/{target_subset}" if target_subset else target_dataset_id

  paths = {
    "target_val": out_dir / f"{target_name}_val.bin",
    "target_train": out_dir / f"{target_name}_train.bin",
    "retain_val": out_dir / f"{retain_name}_val.bin",
    "meta": out_dir / "meta.json",
  }

  if all(p.exists() for p in paths.values()):
    meta = json.loads(paths["meta"].read_text())
    if (
      meta["train_tokens"] == train_tokens
      and (meta["val_tokens"] == val_tokens or target_dataset_id == "openai/gsm8k")
      and meta["model_id"] == model_id
      and meta["target_dataset"] == target_spec
      and meta["retain_dataset"] == retain_dataset_id
    ):
      return paths

  tokenizer, eos_id = get_tokenizer(model_id)

  if target_dataset_id == "openai/gsm8k":
    # GSM8K: official test split -> val; deterministically shuffled train epochs -> train_tokens.
    test_ds = load_dataset(target_dataset_id, name=target_subset, split="test")
    test_texts = [f"Question:\n{row['question']}\n\nAnswer:\n{row['answer']}" for row in test_ds]
    val_flat = [tok for ids in tokenizer(test_texts, add_special_tokens=False)["input_ids"] for tok in (*ids, eos_id)]
    target_val_toks = np.asarray(val_flat, dtype=np.uint16)
    target_val_docs = len(test_texts)
    _write_shard(paths["target_val"], target_val_toks)

    train_ds = load_dataset(target_dataset_id, name=target_subset, split="train")
    train_texts = [f"Question:\n{row['question']}\n\nAnswer:\n{row['answer']}" for row in train_ds]
    train_encoded = [np.asarray([*ids, eos_id], dtype=np.uint16) for ids in tokenizer(train_texts, add_special_tokens=False)["input_ids"]]
    chunks: list[np.ndarray] = []
    total_toks = 0
    epoch = 0
    while total_toks < train_tokens:
      order = np.random.default_rng(42 + epoch).permutation(len(train_encoded))
      for idx in order:
        chunks.append(train_encoded[int(idx)])
        total_toks += len(train_encoded[int(idx)])
        if total_toks >= train_tokens:
          break
      epoch += 1
    target_train_toks = np.concatenate(chunks)[:train_tokens]
    target_train_docs = len(train_texts) * epoch
    _write_shard(paths["target_train"], target_train_toks)
  else:
    # Stream target dataset once: take val first, then strictly disjoint train docs immediately after.
    target_stream = iter(load_dataset(target_dataset_id, name=target_subset, split="train", streaming=True))
    target_val_toks, target_val_docs = _iter_token_batches(target_stream, tokenizer, eos_id, val_tokens)
    _write_shard(paths["target_val"], target_val_toks)

    target_train_toks, target_train_docs = _iter_token_batches(target_stream, tokenizer, eos_id, train_tokens)
    _write_shard(paths["target_train"], target_train_toks)
    del target_stream

  # Stream retention dataset for held-out pretraining retention loss.
  retain_stream = iter(load_dataset(retain_dataset_id, split="train", streaming=True))
  retain_val_toks, retain_val_docs = _iter_token_batches(retain_stream, tokenizer, eos_id, val_tokens)
  _write_shard(paths["retain_val"], retain_val_toks)

  meta = {
    "model_id": model_id,
    "eos_token_id": eos_id,
    "dtype": "uint16",
    "target_dataset": target_spec,
    "retain_dataset": retain_dataset_id,
    "train_tokens": int(len(target_train_toks)),
    "val_tokens": int(len(target_val_toks)),
    "docs": {
      "target_val": target_val_docs,
      "target_train": target_train_docs,
      "retain_val": retain_val_docs,
    },
  }
  paths["meta"].write_text(json.dumps(meta, indent=2) + "\n")
  return paths


# ━━━━━━━━ CLI ━━━━━━━━


def main() -> None:
  """CLI entrypoint for standalone one-time shard preparation."""
  parser = argparse.ArgumentParser(description="Prepare fixed uint16 token shards for adam_to_muon.")
  parser.add_argument("--data-dir", type=str, default="data/adam_to_muon")
  parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET, choices=list(DATASET_PRESETS))
  parser.add_argument("--train-tokens", type=int, default=DEFAULT_TRAIN_TOKENS)
  parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)
  parser.add_argument("--model-id", type=str, default=MODEL_ID)
  args = parser.parse_args()

  paths = ensure_datasets(
    data_dir=args.data_dir,
    train_tokens=args.train_tokens,
    val_tokens=args.val_tokens,
    model_id=args.model_id,
    dataset=args.dataset,
  )
  print(f"Shards ready in {args.data_dir}:")
  for name, path in paths.items():
    print(f"  {name}: {path} ({path.stat().st_size / (1024 * 1024):.2f} MB)")


# Repro: `python -m experiments.adam_to_muon.dataset --data-dir data/adam_to_muon/stackmathqa`
# (or pass `hf://buckets/...` to `train.py --data-dir` to auto-generate and sync shards).
if __name__ == "__main__":
  main()
