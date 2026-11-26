"""Real-time proxy decoding, CPU reference compositor, and GLSL preview helpers."""

from layercut.preview.compositor import (
    BLEND_MODE_GLSL_IDS,
    LayerFrame,
    LayerPlacement,
    blend_rgb_numpy,
    composite_layers_cpu,
    compute_layer_placement,
    compute_preview_render_size,
)
from layercut.preview.proxy_decoder import (
    MAX_PREVIEW_HEIGHT,
    ProxyDecoder,
    compute_proxy_dimensions,
)
from layercut.preview.viewport_math import (
    CornerHandle,
    ViewportRect,
    canvas_to_widget,
    compute_canvas_viewport,
    compute_clip_canvas_rect,
    compute_clip_widget_rect,
    compute_corner_scale,
    hit_test_corner_handle,
    hit_test_layers,
    snap_offset_to_center,
    widget_to_canvas,
)
from layercut.preview.waveform import (
    DEFAULT_PEAKS_PER_SECOND,
    WaveformCache,
    WaveformPeaks,
    extract_waveform_peaks,
)

__all__ = [
    "BLEND_MODE_GLSL_IDS",
    "CornerHandle",
    "DEFAULT_PEAKS_PER_SECOND",
    "LayerFrame",
    "LayerPlacement",
    "MAX_PREVIEW_HEIGHT",
    "ProxyDecoder",
    "ViewportRect",
    "WaveformCache",
    "WaveformPeaks",
    "blend_rgb_numpy",
    "canvas_to_widget",
    "composite_layers_cpu",
    "compute_canvas_viewport",
    "compute_clip_canvas_rect",
    "compute_clip_widget_rect",
    "compute_corner_scale",
    "compute_layer_placement",
    "compute_preview_render_size",
    "compute_proxy_dimensions",
    "extract_waveform_peaks",
    "hit_test_corner_handle",
    "hit_test_layers",
    "snap_offset_to_center",
    "widget_to_canvas",
]
