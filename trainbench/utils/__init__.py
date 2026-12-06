"""General utilities for training, runtime, telemetry, and hardware management."""

from typing import TYPE_CHECKING

from trainbench.lazy import create_lazy_importer


if TYPE_CHECKING:
  from .bucket import (
    create_bucket_uploader,
    is_bucket_uri,
    parse_bucket_uri,
    resolve_local_dir,
    sync_to_bucket,
    upload_file_async,
  )
  from .logger import finish_wandb, init_wandb, log_async, shutdown_logger

_LAZY_IMPORTS = {
  "create_bucket_uploader": "bucket",
  "is_bucket_uri": "bucket",
  "parse_bucket_uri": "bucket",
  "resolve_local_dir": "bucket",
  "sync_to_bucket": "bucket",
  "upload_file_async": "bucket",
  "finish_wandb": "logger",
  "init_wandb": "logger",
  "log_async": "logger",
  "shutdown_logger": "logger",
}

__all__ = [
  "create_bucket_uploader",
  "is_bucket_uri",
  "parse_bucket_uri",
  "resolve_local_dir",
  "sync_to_bucket",
  "upload_file_async",
  "finish_wandb",
  "init_wandb",
  "log_async",
  "shutdown_logger",
]

__getattr__ = create_lazy_importer(_LAZY_IMPORTS, __name__)
