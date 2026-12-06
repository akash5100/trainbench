"""Unified local and Hugging Face Bucket (hf://buckets/...) path utilities."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


# ━━━━━━━━ URI Parsing ━━━━━━━━

BUCKET_PREFIX = "hf://buckets/"


def is_bucket_uri(path: str) -> bool:
  """Returns True when path targets a Hugging Face bucket URI."""
  return path.startswith(BUCKET_PREFIX)


def parse_bucket_uri(uri: str) -> tuple[str, str]:
  """Splits 'hf://buckets/<ns>/<bucket>/<subpath>' into (bucket_id, subpath)."""
  if not is_bucket_uri(uri):
    raise ValueError(f"Expected '{BUCKET_PREFIX}...' URI, got: {uri}")
  parts = uri.removeprefix(BUCKET_PREFIX).strip("/").split("/", 2)
  if len(parts) < 2 or not parts[0] or not parts[1]:
    raise ValueError(f"Invalid bucket URI (expected '<ns>/<bucket>'): {uri}")
  bucket_id = f"{parts[0]}/{parts[1]}"
  subpath = parts[2] if len(parts) == 3 else ""
  return bucket_id, subpath


# ━━━━━━━━ Sync & Async Upload ━━━━━━━━


def resolve_local_dir(path: str, cache_root: str | Path = ".cache/buckets") -> Path:
  """Resolves a local path or syncs down a bucket URI into a local cache directory."""
  if not is_bucket_uri(path):
    return Path(path)

  bucket_id, subpath = parse_bucket_uri(path)
  local_dir = Path(cache_root) / bucket_id / subpath if subpath else Path(cache_root) / bucket_id
  local_dir.mkdir(parents=True, exist_ok=True)

  from huggingface_hub import HfApi

  try:
    HfApi().sync_bucket(source=path, dest=str(local_dir))
  except Exception as exc:
    print(f"Bucket sync skipped for {path}: {exc}")
  return local_dir


def sync_to_bucket(local_dir: Path, remote_uri: str) -> None:
  """Syncs a local directory up to an HF bucket if an HF token is available."""
  if not is_bucket_uri(remote_uri):
    return

  from huggingface_hub import HfApi, get_token

  if get_token() is None:
    print("HF token not found; skipping bucket sync.")
    return

  HfApi().sync_bucket(source=str(local_dir), dest=remote_uri)


def create_bucket_uploader(remote_uri: str) -> ThreadPoolExecutor | None:
  """Creates a background single-thread uploader if remote_uri is a bucket and HF token exists."""
  if not is_bucket_uri(remote_uri):
    return None

  from huggingface_hub import get_token

  if get_token() is None:
    print("HF token not found; skipping bucket upload.")
    return None

  return ThreadPoolExecutor(max_workers=1)


def upload_file_async(executor: ThreadPoolExecutor | None, local_path: Path, remote_uri: str) -> None:
  """Queues a single file upload to an HF bucket on the background executor."""
  if executor is None or not is_bucket_uri(remote_uri):
    return

  from huggingface_hub import HfApi

  bucket_id, subpath = parse_bucket_uri(remote_uri)
  remote_path = f"{subpath}/{local_path.name}" if subpath else local_path.name
  executor.submit(HfApi().batch_bucket_files, bucket_id, add=[(local_path, remote_path)])
