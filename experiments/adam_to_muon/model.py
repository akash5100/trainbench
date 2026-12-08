"""Pythia-160M model loader and Muon parameter-group splitter."""

from __future__ import annotations

from typing import Any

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


# ━━━━━━━━ Parameter Splitter ━━━━━━━━

# Muon updates 2D hidden matrices only; embeddings, lm_head/embed_out, and 1D params use AdamW (https://arxiv.org/pdf/2611.03633 Appendix A.1.2).
EMBED_PARAM_SUBSTRINGS = ("embed_in", "embed_out", "lm_head")


def classify_param(name: str, tensor: torch.Tensor) -> str:
  """Buckets a parameter into 2d_hidden, embeddings, or 1d_norms_bias."""
  if any(sub in name for sub in EMBED_PARAM_SUBSTRINGS):
    return "embeddings"
  if tensor.ndim == 2:
    return "2d_hidden"
  return "1d_norms_bias"


def split_muon_params(model: nn.Module) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
  """Splits trainable model parameters into (muon_2d_hidden_params, adamw_aux_params)."""
  muon_params: list[torch.nn.Parameter] = []
  adamw_params: list[torch.nn.Parameter] = []
  for name, param in model.named_parameters():
    if not param.requires_grad:
      continue
    if classify_param(name, param) == "2d_hidden":
      muon_params.append(param)
    else:
      adamw_params.append(param)

  raw_model: Any = model._orig_mod if hasattr(model, "_orig_mod") else model
  expected = 4 * raw_model.config.num_hidden_layers
  assert len(muon_params) == expected, f"Expected {expected} 2D hidden matrices, got {len(muon_params)}"
  return muon_params, adamw_params
