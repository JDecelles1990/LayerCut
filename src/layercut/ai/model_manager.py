"""RVM ONNX model resolution and off-thread atomic downloader."""

from __future__ import annotations

import os
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from layercut.paths import assets_dir, models_dir

RVM_MODEL_FILENAME = "rvm_mobilenetv3_fp32.onnx"
RVM_RELEASE_URL = (
    "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
    "rvm_mobilenetv3_fp32.onnx"
)
_MIN_MODEL_BYTES = 1_000_000
_CHUNK_BYTES = 65536


class AiError(RuntimeError):
    """Base error for local AI matting operations."""


class AiRuntimeUnavailableError(AiError):
    """Raised when onnxruntime-directml is not installed in the Python environment."""


class MatteCancelledError(AiError):
    """Raised when model download or matte inference is cancelled."""


def resolve_rvm_model_path(*, ensure_dir: bool = False) -> Path:
    """Resolve the local path for rvm_mobilenetv3_fp32.onnx across env, bundle, and user data."""
    env_override = os.environ.get("LAYERCUT_RVM_MODEL_PATH", "").strip()
    if env_override:
        candidate = Path(env_override)
        if not candidate.is_file():
            raise FileNotFoundError(
                f"LAYERCUT_RVM_MODEL_PATH points to missing model file: {candidate}"
            )
        return candidate

    bundled = assets_dir() / "models" / RVM_MODEL_FILENAME
    if bundled.is_file():
        return bundled

    return models_dir(ensure_exists=ensure_dir) / RVM_MODEL_FILENAME


def is_rvm_model_present() -> bool:
    """Return True if a valid RVM ONNX model file is already present locally."""
    env_override = os.environ.get("LAYERCUT_RVM_MODEL_PATH", "").strip()
    if env_override:
        candidate = Path(env_override)
        return candidate.is_file() and candidate.stat().st_size > 0

    try:
        path = resolve_rvm_model_path(ensure_dir=False)
    except FileNotFoundError:
        return False
    return path.is_file() and path.stat().st_size > _MIN_MODEL_BYTES


def ensure_rvm_model(
    *,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    url: str = RVM_RELEASE_URL,
    opener: Callable[[str], Any] | None = None,
) -> Path:
    """Ensure rvm_mobilenetv3_fp32.onnx exists locally, downloading atomically if missing."""
    if cancel_event is not None and cancel_event.is_set():
        raise MatteCancelledError("Model download cancelled")

    if is_rvm_model_present():
        return resolve_rvm_model_path(ensure_dir=False)

    target = resolve_rvm_model_path(ensure_dir=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(target.suffix + ".part")
    part_path.unlink(missing_ok=True)

    stream = None
    downloaded = 0
    try:
        if opener is not None:
            stream = opener(url)
        else:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "LayerCut/0.1 (Windows; RobustVideoMatting)"},
            )
            stream = urllib.request.urlopen(req, timeout=30)

        total_bytes = 0
        headers = getattr(stream, "headers", None)
        if headers is not None:
            raw_len = headers.get("Content-Length")
            if raw_len is not None:
                try:
                    total_bytes = max(0, int(raw_len))
                except ValueError:
                    total_bytes = 0

        with open(part_path, "wb") as out_f:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise MatteCancelledError("Model download cancelled")
                chunk = stream.read(_CHUNK_BYTES)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if on_progress is not None:
                    on_progress(downloaded, total_bytes)

        if cancel_event is not None and cancel_event.is_set():
            raise MatteCancelledError("Model download cancelled")
        if downloaded <= 0:
            raise AiError(f"Downloaded empty RVM model payload from {url}")

        part_path.replace(target)
        return target
    except MatteCancelledError:
        part_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        part_path.unlink(missing_ok=True)
        if isinstance(exc, AiError):
            raise
        raise AiError(f"Failed to download RVM model: {exc}") from exc
    finally:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
