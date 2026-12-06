"""PyTorch optimizer primitives."""

from typing import TYPE_CHECKING

from trainbench.lazy import create_lazy_importer


if TYPE_CHECKING:
  from .adamw import AdamW
  from .muon import Muon, newtonschulz5

_LAZY_IMPORTS = {
  "AdamW": "adamw",
  "Muon": "muon",
  "newtonschulz5": "muon",
}

__all__ = [
  "AdamW",
  "Muon",
  "newtonschulz5",
]

__getattr__ = create_lazy_importer(_LAZY_IMPORTS, __name__)
