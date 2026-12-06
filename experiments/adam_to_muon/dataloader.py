"""Deterministic memmap dataloader over pre-tokenized uint16 shards.

Uses flat eos-delimited contiguous (seq_len + 1) blocks (zero padding, zero document cropping),
matching Pythia-160M's GPT-NeoX `"data-impl": "mmap"` setup and nanochat's recommended fallback for
limited-data + long-document regimes:
- https://github.com/EleutherAI/pythia/blob/main/models/160M/pythia-160m.yml
- https://github.com/karpathy/nanochat/blob/master/nanochat/dataloader.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


# ━━━━━━━━ Memmap DataLoader ━━━━━━━━


class DataLoader:
  """Deterministic block dataloader over a flat uint16 token .bin shard."""

  def __init__(
    self,
    bin_path: str | Path,
    batch_size: int,
    seq_len: int,
    shuffle: bool = False,
    seed: int = 42,
  ) -> None:
    """Memory-maps bin_path and precomputes non-overlapping block start offsets."""
    if batch_size < 1 or seq_len < 1:
      raise ValueError(f"batch_size and seq_len must be >= 1, got B={batch_size}, T={seq_len}")

    self.bin_path = Path(bin_path)
    self.batch_size = batch_size
    self.seq_len = seq_len
    self.shuffle = shuffle
    self.seed = seed

    self.tokens = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
    # Each block needs seq_len + 1 tokens to form (x, y) shifted by 1.
    self.num_blocks = (len(self.tokens) - 1) // seq_len
    self.num_batches = self.num_blocks // batch_size
    if self.num_batches < 1:
      raise ValueError(f"Shard {self.bin_path} has {len(self.tokens)} tokens, insufficient for B={batch_size}, T={seq_len}")

    self._epoch = 0
    self._cursor = 0
    self._block_order = self._build_order(epoch=0)

  def _build_order(self, epoch: int) -> np.ndarray:
    """Builds a deterministic block order for the given epoch."""
    order = np.arange(self.num_blocks, dtype=np.int64)
    if self.shuffle:
      rng = np.random.default_rng(self.seed + epoch)
      rng.shuffle(order)
    return order

  def reset(self) -> None:
    """Resets cursor to batch 0 of epoch 0 for repeatable validation passes."""
    self._epoch = 0
    self._cursor = 0
    self._block_order = self._build_order(epoch=0)

  def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the next (x, y) batch of shape (B, T) as int64 tensors."""
    if self._cursor + self.batch_size > self.num_blocks:
      self._epoch += 1
      self._cursor = 0
      self._block_order = self._build_order(epoch=self._epoch)

    block_ids = self._block_order[self._cursor : self._cursor + self.batch_size]
    self._cursor += self.batch_size

    buf = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
    for i, block_id in enumerate(block_ids):
      start = int(block_id) * self.seq_len
      buf[i] = self.tokens[start : start + self.seq_len + 1]

    x = torch.from_numpy(buf[:, :-1].copy())
    y = torch.from_numpy(buf[:, 1:].copy())
    return x, y
