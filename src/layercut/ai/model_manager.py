"""ONNX model resolution and off-thread atomic downloader for RVM and MediaPipe Hand."""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from layercut.paths import assets_dir, logs_dir, models_dir

_AI_CUTOUT_LOG_LOCK = threading.Lock()


def append_ai_cutout_log(message: str) -> Path | None:
    """Append a timestamped diagnostic entry to %LOCALAPPDATA%\\LayerCut\\logs\\ai_cutout.log."""
    try:
        log_path = logs_dir(ensure_exists=True) / "ai_cutout.log"
        stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        text = str(message).rstrip()
        entry = f"[{stamp}] {text}\n"
        with _AI_CUTOUT_LOG_LOCK:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(entry)
        return log_path
    except OSError:
        return None

RVM_MODEL_FILENAME = "rvm_mobilenetv3_fp32.onnx"
RVM_RELEASE_URL = (
    "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
    "rvm_mobilenetv3_fp32.onnx"
)

PALM_DETECTION_MODEL_FILENAME = "palm_detection_mediapipe_2023feb.onnx"
PALM_DETECTION_RELEASE_URL = (
    "https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/"
    "palm_detection_mediapipe_2023feb.onnx"
)
PALM_DETECTION_FALLBACK_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/palm_detection_mediapipe/"
    "palm_detection_mediapipe_2023feb.onnx"
)
PALM_DETECTION_SHA256 = (
    "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"
)

HANDPOSE_MODEL_FILENAME = "handpose_estimation_mediapipe_2023feb.onnx"
HANDPOSE_RELEASE_URL = (
    "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/"
    "handpose_estimation_mediapipe_2023feb.onnx"
)
HANDPOSE_FALLBACK_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/handpose_estimation_mediapipe/"
    "handpose_estimation_mediapipe_2023feb.onnx"
)
HANDPOSE_SHA256 = (
    "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"
)

_MIN_MODEL_BYTES = 1_000_000
_CHUNK_BYTES = 65536


class AiError(RuntimeError):
    """Base error for local AI matting operations."""


class AiRuntimeUnavailableError(AiError):
    """Raised when onnxruntime-directml or cv2 is not installed in the Python environment."""


class MatteCancelledError(AiError):
    """Raised when model download or matte inference is cancelled."""


def _resolve_model_path(
    filename: str,
    env_var: str,
    *,
    ensure_dir: bool = False,
) -> Path:
    env_override = os.environ.get(env_var, "").strip()
    if env_override:
        candidate = Path(env_override)
        if not candidate.is_file():
            raise FileNotFoundError(
                f"{env_var} points to missing model file: {candidate}"
            )
        return candidate

    bundled = assets_dir() / "models" / filename
    if bundled.is_file():
        return bundled

    return models_dir(ensure_exists=ensure_dir) / filename


def _is_model_present(filename: str, env_var: str, min_bytes: int = _MIN_MODEL_BYTES) -> bool:
    env_override = os.environ.get(env_var, "").strip()
    if env_override:
        candidate = Path(env_override)
        return candidate.is_file() and candidate.stat().st_size > 0

    try:
        path = _resolve_model_path(filename, env_var, ensure_dir=False)
    except FileNotFoundError:
        return False
    return path.is_file() and path.stat().st_size > min_bytes


def resolve_rvm_model_path(*, ensure_dir: bool = False) -> Path:
    """Resolve the local path for rvm_mobilenetv3_fp32.onnx across env, bundle, and user data."""
    return _resolve_model_path(
        RVM_MODEL_FILENAME,
        "LAYERCUT_RVM_MODEL_PATH",
        ensure_dir=ensure_dir,
    )


def is_rvm_model_present() -> bool:
    """Return True if a valid RVM ONNX model file is already present locally."""
    return _is_model_present(RVM_MODEL_FILENAME, "LAYERCUT_RVM_MODEL_PATH")


def resolve_palm_model_path(*, ensure_dir: bool = False) -> Path:
    """Resolve the local path for palm_detection_mediapipe_2023feb.onnx."""
    return _resolve_model_path(
        PALM_DETECTION_MODEL_FILENAME,
        "LAYERCUT_PALM_MODEL_PATH",
        ensure_dir=ensure_dir,
    )


def resolve_handpose_model_path(*, ensure_dir: bool = False) -> Path:
    """Resolve the local path for handpose_estimation_mediapipe_2023feb.onnx."""
    return _resolve_model_path(
        HANDPOSE_MODEL_FILENAME,
        "LAYERCUT_HANDPOSE_MODEL_PATH",
        ensure_dir=ensure_dir,
    )


def is_palm_model_present() -> bool:
    """Return True if a valid Palm Detection ONNX model file is already present locally."""
    return _is_model_present(PALM_DETECTION_MODEL_FILENAME, "LAYERCUT_PALM_MODEL_PATH")


def is_handpose_model_present() -> bool:
    """Return True if a valid Hand Landmark ONNX model file is already present locally."""
    return _is_model_present(HANDPOSE_MODEL_FILENAME, "LAYERCUT_HANDPOSE_MODEL_PATH")


def is_hand_models_present() -> bool:
    """Return True if both Palm Detection and Hand Landmark ONNX models are present locally."""
    return is_palm_model_present() and is_handpose_model_present()


def _download_model_atomic(
    *,
    filename: str,
    env_var: str,
    primary_url: str,
    fallback_url: str | None = None,
    expected_sha256: str | None = None,
    official_urls: tuple[str, ...] = (),
    url: str,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    opener: Callable[[str], Any] | None = None,
    verify_sha256: bool | None = None,
    label: str = "AI model",
) -> Path:
    """Download an ONNX model atomically with optional official SHA-256 verification."""
    if cancel_event is not None and cancel_event.is_set():
        raise MatteCancelledError("Model download cancelled")

    if _is_model_present(filename, env_var):
        return _resolve_model_path(filename, env_var, ensure_dir=False)

    target = _resolve_model_path(filename, env_var, ensure_dir=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(target.suffix + ".part")
    part_path.unlink(missing_ok=True)

    urls_to_try = [url]
    if opener is None and fallback_url and url == primary_url and fallback_url != url:
        urls_to_try.append(fallback_url)

    stream = None
    used_url = url
    downloaded = 0
    hasher = hashlib.sha256()

    try:
        open_exc: Exception | None = None
        for candidate_url in urls_to_try:
            if cancel_event is not None and cancel_event.is_set():
                raise MatteCancelledError("Model download cancelled")
            try:
                if opener is not None:
                    stream = opener(candidate_url)
                else:
                    req = urllib.request.Request(
                        candidate_url,
                        headers={"User-Agent": f"LayerCut/0.1 (Windows; {label})"},
                    )
                    stream = urllib.request.urlopen(req, timeout=30)
                used_url = candidate_url
                open_exc = None
                break
            except MatteCancelledError:
                raise
            except Exception as exc:
                open_exc = exc
                stream = None

        if stream is None:
            raise AiError(f"Failed to download {label}: {open_exc}") from open_exc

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
                hasher.update(chunk)
                downloaded += len(chunk)
                if on_progress is not None:
                    on_progress(downloaded, total_bytes)

        stream.close()
        stream = None

        if cancel_event is not None and cancel_event.is_set():
            raise MatteCancelledError("Model download cancelled")
        if downloaded <= 0:
            raise AiError(f"Downloaded empty {label} payload from {used_url}")

        should_verify = (
            (opener is None and used_url in official_urls)
            if verify_sha256 is None
            else bool(verify_sha256)
        )
        if should_verify and expected_sha256:
            actual_digest = hasher.hexdigest().lower()
            expected_digest = expected_sha256.lower()
            if actual_digest != expected_digest:
                part_path.unlink(missing_ok=True)
                raise AiError(
                    f"SHA-256 mismatch for {target.name}: expected {expected_digest}, got {actual_digest}"
                )

        part_path.replace(target)
        return target
    except MatteCancelledError:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
            stream = None
        part_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
            stream = None
        part_path.unlink(missing_ok=True)
        if isinstance(exc, AiError):
            raise
        raise AiError(f"Failed to download {label}: {exc}") from exc
    finally:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def ensure_rvm_model(
    *,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    url: str = RVM_RELEASE_URL,
    opener: Callable[[str], Any] | None = None,
) -> Path:
    """Ensure rvm_mobilenetv3_fp32.onnx exists locally, downloading atomically if missing."""
    return _download_model_atomic(
        filename=RVM_MODEL_FILENAME,
        env_var="LAYERCUT_RVM_MODEL_PATH",
        primary_url=RVM_RELEASE_URL,
        url=url,
        on_progress=on_progress,
        cancel_event=cancel_event,
        opener=opener,
        verify_sha256=False,
        label="RVM model",
    )


def ensure_palm_model(
    *,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    url: str = PALM_DETECTION_RELEASE_URL,
    opener: Callable[[str], Any] | None = None,
    verify_sha256: bool | None = None,
) -> Path:
    """Ensure palm_detection_mediapipe_2023feb.onnx exists locally, downloading atomically if missing."""
    return _download_model_atomic(
        filename=PALM_DETECTION_MODEL_FILENAME,
        env_var="LAYERCUT_PALM_MODEL_PATH",
        primary_url=PALM_DETECTION_RELEASE_URL,
        fallback_url=PALM_DETECTION_FALLBACK_URL,
        expected_sha256=PALM_DETECTION_SHA256,
        official_urls=(PALM_DETECTION_RELEASE_URL, PALM_DETECTION_FALLBACK_URL),
        url=url,
        on_progress=on_progress,
        cancel_event=cancel_event,
        opener=opener,
        verify_sha256=verify_sha256,
        label="Palm Detection model",
    )


def ensure_handpose_model(
    *,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    url: str = HANDPOSE_RELEASE_URL,
    opener: Callable[[str], Any] | None = None,
    verify_sha256: bool | None = None,
) -> Path:
    """Ensure handpose_estimation_mediapipe_2023feb.onnx exists locally, downloading atomically if missing."""
    return _download_model_atomic(
        filename=HANDPOSE_MODEL_FILENAME,
        env_var="LAYERCUT_HANDPOSE_MODEL_PATH",
        primary_url=HANDPOSE_RELEASE_URL,
        fallback_url=HANDPOSE_FALLBACK_URL,
        expected_sha256=HANDPOSE_SHA256,
        official_urls=(HANDPOSE_RELEASE_URL, HANDPOSE_FALLBACK_URL),
        url=url,
        on_progress=on_progress,
        cancel_event=cancel_event,
        opener=opener,
        verify_sha256=verify_sha256,
        label="Hand Landmark model",
    )


def ensure_hand_models(
    *,
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    palm_url: str = PALM_DETECTION_RELEASE_URL,
    handpose_url: str = HANDPOSE_RELEASE_URL,
    opener: Callable[[str], Any] | None = None,
    verify_sha256: bool | None = None,
) -> tuple[Path, Path]:
    """Ensure both Palm Detection and Hand Landmark ONNX models exist locally."""
    palm_known = 3_905_734
    handpose_known = 4_099_621
    combined_fallback = palm_known + handpose_known

    def _palm_prog(done: int, tot: int) -> None:
        if on_progress is not None:
            eff_tot = (tot + handpose_known) if tot > 0 else combined_fallback
            on_progress(done, eff_tot)

    palm_path = ensure_palm_model(
        on_progress=_palm_prog if on_progress is not None else None,
        cancel_event=cancel_event,
        url=palm_url,
        opener=opener,
        verify_sha256=verify_sha256,
    )
    palm_size = palm_path.stat().st_size if palm_path.is_file() else palm_known

    def _handpose_prog(done: int, tot: int) -> None:
        if on_progress is not None:
            eff_tot = (palm_size + tot) if tot > 0 else (palm_size + handpose_known)
            on_progress(palm_size + done, eff_tot)

    handpose_path = ensure_handpose_model(
        on_progress=_handpose_prog if on_progress is not None else None,
        cancel_event=cancel_event,
        url=handpose_url,
        opener=opener,
        verify_sha256=verify_sha256,
    )
    return palm_path, handpose_path
