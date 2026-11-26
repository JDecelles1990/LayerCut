"""Local AI Auto-Cutout package with lazy onnxruntime-directml loading."""

from __future__ import annotations

from layercut.ai.matte_engine import (
    MatteEngine,
    MatteProgress,
    RvmOnnxMatteEngine,
    matte_cache_path,
    probe_ai_provider_label,
    select_downsample_ratio,
    write_grayscale_mp4,
    write_grayscale_png,
)
from layercut.ai.model_manager import (
    RVM_MODEL_FILENAME,
    RVM_RELEASE_URL,
    AiError,
    AiRuntimeUnavailableError,
    MatteCancelledError,
    ensure_rvm_model,
    is_rvm_model_present,
    resolve_rvm_model_path,
)

__all__ = [
    "AiError",
    "AiRuntimeUnavailableError",
    "MatteCancelledError",
    "MatteEngine",
    "MatteProgress",
    "RVM_MODEL_FILENAME",
    "RVM_RELEASE_URL",
    "RvmOnnxMatteEngine",
    "ensure_rvm_model",
    "is_rvm_model_present",
    "matte_cache_path",
    "probe_ai_provider_label",
    "resolve_rvm_model_path",
    "select_downsample_ratio",
    "write_grayscale_mp4",
    "write_grayscale_png",
]
