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
from layercut.preview.waveform import (
    DEFAULT_PEAKS_PER_SECOND,
    WaveformCache,
    WaveformPeaks,
    extract_waveform_peaks,
)

__all__ = [
    "BLEND_MODE_GLSL_IDS",
    "DEFAULT_PEAKS_PER_SECOND",
    "LayerFrame",
    "LayerPlacement",
    "MAX_PREVIEW_HEIGHT",
    "ProxyDecoder",
    "WaveformCache",
    "WaveformPeaks",
    "blend_rgb_numpy",
    "composite_layers_cpu",
    "compute_layer_placement",
    "compute_preview_render_size",
    "compute_proxy_dimensions",
    "extract_waveform_peaks",
]
