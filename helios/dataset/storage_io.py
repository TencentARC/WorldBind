from __future__ import annotations

import io
import json
import os
import posixpath
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch

_thread_state = threading.local()


def is_s3_uri(path: str | os.PathLike[str]) -> bool:
    return str(path).startswith("s3://")


def normalize_storage_path(path: str | os.PathLike[str]) -> str:
    value = str(path)
    if value.startswith("s3:/") and not value.startswith("s3://"):
        return "s3://" + value[len("s3:/"):].lstrip("/")
    return value


def storage_basename(path: str | os.PathLike[str]) -> str:
    s = str(path).rstrip("/")
    if is_s3_uri(s):
        return posixpath.basename(urlparse(s).path)
    return Path(s).name


def storage_stem(path: str | os.PathLike[str]) -> str:
    return Path(storage_basename(path)).stem


def storage_join(root: str | os.PathLike[str], *parts: str) -> str:
    root_s = normalize_storage_path(root).rstrip("/")
    clean = [str(p).strip("/") for p in parts if str(p)]
    if is_s3_uri(root_s):
        return "/".join([root_s, *clean]) if clean else root_s
    return str(Path(root_s).joinpath(*clean))


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Not an s3 uri: {uri}")
    bucket_key = uri[len("s3://") :]
    bucket, sep, key = bucket_key.partition("/")
    if not bucket or not sep or not key:
        raise ValueError(f"Expected s3://bucket/key, got: {uri}")
    return bucket, key


def _aws_region() -> str:
    return os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-west-2"


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _boto3_client():
    client = getattr(_thread_state, "s3_client", None)
    if client is None:
        import boto3
        from botocore.config import Config

        config = Config(
            retries={
                "max_attempts": _env_int("UCPE_S3_MAX_ATTEMPTS", 20),
                "mode": os.environ.get("UCPE_S3_RETRY_MODE", "adaptive"),
            },
            connect_timeout=_env_int("UCPE_S3_CONNECT_TIMEOUT", 20),
            read_timeout=_env_int("UCPE_S3_READ_TIMEOUT", 300),
            max_pool_connections=_env_int("UCPE_S3_MAX_POOL_CONNECTIONS", 64),
        )
        endpoint_url = os.environ.get("S3_ENDPOINT_URL") or None
        client = boto3.client("s3", region_name=_aws_region(), endpoint_url=endpoint_url, config=config)
        _thread_state.s3_client = client
    return client


def _s3_context(uri: str) -> str:
    try:
        worker = torch.utils.data.get_worker_info()
    except Exception:
        worker = None
    worker_desc = "main" if worker is None else f"{worker.id}/{worker.num_workers}"
    return (
        f"uri={uri} pid={os.getpid()} rank={os.environ.get('RANK', '?')} "
        f"local_rank={os.environ.get('LOCAL_RANK', '?')} world_size={os.environ.get('WORLD_SIZE', '?')} "
        f"worker={worker_desc} region={_aws_region()} "
        f"max_attempts={os.environ.get('UCPE_S3_MAX_ATTEMPTS', '20')} "
        f"retry_mode={os.environ.get('UCPE_S3_RETRY_MODE', 'adaptive')}"
    )


def _read_s3_bytes(uri: str) -> bytes:
    bucket, key = _parse_s3_uri(uri)
    max_attempts = _env_int("UCPE_S3_OBJECT_READ_ATTEMPTS", 8)
    base_sleep = float(os.environ.get("UCPE_S3_OBJECT_READ_RETRY_BASE_SLEEP", "0.25"))
    max_sleep = float(os.environ.get("UCPE_S3_OBJECT_READ_RETRY_MAX_SLEEP", "8.0"))
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            body = _boto3_client().get_object(Bucket=bucket, Key=key)["Body"]
            try:
                return body.read()
            finally:
                close = getattr(body, "close", None)
                if close is not None:
                    close()
        except ModuleNotFoundError as exc:
            raise RuntimeError(f"boto3/botocore is required for S3-native reads; {_s3_context(uri)}") from exc
        except Exception as exc:
            last_error = exc
            _thread_state.s3_client = None
            if attempt >= max_attempts:
                break
            sleep_s = min(max_sleep, base_sleep * (2 ** (attempt - 1))) * (0.5 + random.random())
            print(
                "[storage_io][warn] retry S3 object read "
                f"attempt={attempt}/{max_attempts} sleep={sleep_s:.2f}s {_s3_context(uri)} "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(sleep_s)
    assert last_error is not None
    raise RuntimeError(
        f"S3 read failed after {max_attempts} object attempts; {_s3_context(uri)}; "
        f"error={type(last_error).__name__}: {last_error}"
    ) from last_error


def read_bytes(path: str | os.PathLike[str]) -> bytes:
    s = normalize_storage_path(path)
    if is_s3_uri(s):
        return _read_s3_bytes(s)
    return Path(s).read_bytes()


def read_text(path: str | os.PathLike[str], encoding: str = "utf-8") -> str:
    return read_bytes(path).decode(encoding)


def write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    s = normalize_storage_path(path)
    if is_s3_uri(s):
        bucket, key = _parse_s3_uri(s)
        _boto3_client().put_object(Bucket=bucket, Key=key, Body=data)
        return
    p = Path(s)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def write_text(path: str | os.PathLike[str], text: str, encoding: str = "utf-8") -> None:
    write_bytes(path, text.encode(encoding))


def read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(read_text(path))


def path_exists(path: str | os.PathLike[str]) -> bool:
    s = normalize_storage_path(path)
    if is_s3_uri(s):
        bucket, key = _parse_s3_uri(s)
        try:
            _boto3_client().head_object(Bucket=bucket, Key=key)
            return True
        except ModuleNotFoundError as exc:
            raise RuntimeError(f"boto3/botocore is required for S3-native exists check: {s}") from exc
        except Exception:
            return False
    return Path(s).exists()


def load_torch_pt(path: str | os.PathLike[str], *, map_location: str = "cpu", weights_only: bool = False):
    s = normalize_storage_path(path)
    if is_s3_uri(s):
        return torch.load(io.BytesIO(read_bytes(s)), map_location=map_location, weights_only=weights_only)
    return torch.load(s, map_location=map_location, weights_only=weights_only)


def list_pt_files(root: str | os.PathLike[str]) -> list[str]:
    return list_storage_files(root, suffix=".pt")


def list_storage_files(root: str | os.PathLike[str], *, suffix: str = "") -> list[str]:
    s = normalize_storage_path(root)
    if is_s3_uri(s):
        bucket, prefix = _parse_s3_uri(s.rstrip("/") + "/")
        try:
            client = _boto3_client()
            keys: list[str] = []
            paginator = client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                for obj in page.get("Contents", []):
                    key = obj.get("Key", "")
                    if not suffix or key.endswith(suffix):
                        keys.append(f"s3://{bucket}/{key}")
            return sorted(keys)
        except ModuleNotFoundError as exc:
            raise RuntimeError(f"boto3/botocore is required for S3-native listing: {s}") from exc
        except Exception as exc:
            _thread_state.s3_client = None
            raise RuntimeError(f"S3 list failed for {s}; error={type(exc).__name__}: {exc}") from exc
    pattern = f"*{suffix}" if suffix else "*"
    return [str(p) for p in sorted(Path(s).glob(pattern))]


def load_feature_manifest_jsonl(
    path: str | os.PathLike[str],
    *,
    feature_root: str | os.PathLike[str] | None = None,
    rebase_absolute_to_feature_root: bool = False,
) -> list[str]:
    text = read_text(path)
    root = normalize_storage_path(feature_root) if feature_root is not None else None
    files: list[str] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid feature manifest jsonl line {line_no} in {path}: {exc}") from exc
        raw = obj.get("feature_uri") or obj.get("feature_path") or obj.get("path") or obj.get("feature_name")
        if not raw:
            raise ValueError(f"Feature manifest line {line_no} in {path} lacks feature path/name")
        raw = str(raw)
        if raw.endswith(".pt") and root is not None and rebase_absolute_to_feature_root:
            uri = storage_join(root, storage_basename(raw))
        elif raw.endswith(".pt") and (raw.startswith("/") or raw.startswith("s3://")):
            uri = normalize_storage_path(raw)
        elif root is not None:
            uri = storage_join(root, storage_basename(raw))
        else:
            uri = normalize_storage_path(raw)
        key = storage_basename(uri)
        if key not in seen:
            files.append(uri)
            seen.add(key)
    return files
