"""Local AI Auto-Cutout and Smart Object Tracking package with lazy runtime loading."""

from __future__ import annotations

from layercut.ai.matte_engine import (
    MatteEngine,
    MatteProgress,
    RvmOnnxMatteEngine,
    append_ai_cutout_log,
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
from layercut.ai.tracker_engine import (
    ObjectTrackerEngine,
    OpenCvTrackerEngine,
    TrackingCancelledError,
    TrackProgress,
    TrackSelection,
    probe_tracker_available,
)
from layercut.core.tracking import TrackSample

__all__ = [
    "AiError",
    "AiRuntimeUnavailableError",
    "MatteCancelledError",
    "MatteEngine",
    "MatteProgress",
    "ObjectTrackerEngine",
    "OpenCvTrackerEngine",
    "RVM_MODEL_FILENAME",
    "RVM_RELEASE_URL",
    "RvmOnnxMatteEngine",
    "TrackProgress",
    "TrackSample",
    "TrackSelection",
    "TrackingCancelledError",
    "append_ai_cutout_log",
    "ensure_rvm_model",
    "is_rvm_model_present",
    "matte_cache_path",
    "probe_ai_provider_label",
    "probe_tracker_available",
    "resolve_rvm_model_path",
    "select_downsample_ratio",
    "write_grayscale_mp4",
    "write_grayscale_png",
]
