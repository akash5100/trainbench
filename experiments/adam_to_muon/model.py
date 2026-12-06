"""Pythia-160M model loader and Muon parameter-group splitter."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, GPTNeoXConfig, GPTNeoXForCausalLM


# ━━━━━━━━ Model Builder ━━━━━━━━

# Model: EleutherAI/pythia-160m (Biderman et al., 2023)
# https://arxiv.org/abs/2304.01373
# https://github.com/EleutherAI/pythia/blob/main/models/160M/pythia-160m.yml
MODEL_ID = "EleutherAI/pythia-160m"


def build_pythia(
  model_id: str = MODEL_ID,
  pretrained: bool = True,
  config: GPTNeoXConfig | None = None,
  dtype: torch.dtype | None = torch.float32,
) -> GPTNeoXForCausalLM:
  """Builds a GPTNeoXForCausalLM from pretrained weights, a custom config, or random init."""
  if config is not None:
    model: GPTNeoXForCausalLM = GPTNeoXForCausalLM(config)
  elif pretrained:
    model = GPTNeoXForCausalLM.from_pretrained(model_id)
  else:
    model = GPTNeoXForCausalLM(AutoConfig.from_pretrained(model_id))

  model.config.use_cache = False
  if dtype is not None:
    nn.Module.to(model, dtype=dtype)
  return model
