"""Pure-Python + NumPy multi-layer compositor sharing Milestone 0 blend and transform math."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from layercut.core.models import BlendMode, Transform

BLEND_MODE_GLSL_IDS: dict[BlendMode, int] = {
    BlendMode.NORMAL: 0,
    BlendMode.MULTIPLY: 1,
    BlendMode.SCREEN: 2,
    BlendMode.OVERLAY: 3,
    BlendMode.ADD: 4,
    BlendMode.DARKEN: 5,
    BlendMode.LIGHTEN: 6,
    BlendMode.DIFFERENCE: 7,
}


@dataclass(frozen=True)
class LayerFrame:
    """A decoded straight-alpha RGBA layer ready for GPU or CPU compositing."""

    rgba: np.ndarray
    blend_mode: BlendMode = BlendMode.NORMAL
    opacity: float = 1.0
    transform: Transform = field(default_factory=Transform)
    fit_to_canvas: bool = True


@dataclass(frozen=True)
class LayerPlacement:
    """Normalized top-down [0, 1] placement rectangle on the project canvas."""

    u0: float
    v0: float
    u_size: float
    v_size: float


def compute_preview_render_size(
    canvas_size: tuple[int, int],
    max_long_edge: int = 960,
) -> tuple[int, int]:
    """Return even preview FBO/CPU dimensions matching canvas_size aspect ratio."""
    cw = max(2, int(canvas_size[0]))
    ch = max(2, int(canvas_size[1]))
    limit = max(2, int(max_long_edge))
    scale = limit / float(max(cw, ch))
    rw = max(2, int(round(cw * scale)) & ~1)
    rh = max(2, int(round(ch * scale)) & ~1)
    return rw, rh


def compute_layer_placement(
    src_w: int,
    src_h: int,
    canvas_w: int,
    canvas_h: int,
    transform: Transform,
    *,
    fit_to_canvas: bool = True,
) -> LayerPlacement:
    """Compute layer placement matching ffmpeg_builder.py (aspect-fit or native 1:1 pixels)."""
    safe_src_w = max(1, int(src_w))
    safe_src_h = max(1, int(src_h))
    safe_canvas_w = max(1, int(canvas_w))
    safe_canvas_h = max(1, int(canvas_h))

    if fit_to_canvas:
        target_w = safe_canvas_w * transform.scale
        target_h = safe_canvas_h * transform.scale
        fit = min(target_w / safe_src_w, target_h / safe_src_h)
        draw_w = safe_src_w * fit
        draw_h = safe_src_h * fit
    else:
        draw_w = safe_src_w * transform.scale
        draw_h = safe_src_h * transform.scale

    x0 = (safe_canvas_w - draw_w) / 2.0 + transform.offset_x
    y0 = (safe_canvas_h - draw_h) / 2.0 + transform.offset_y

    return LayerPlacement(
        u0=x0 / safe_canvas_w,
        v0=y0 / safe_canvas_h,
        u_size=draw_w / safe_canvas_w,
        v_size=draw_h / safe_canvas_h,
    )


def blend_rgb_numpy(base_rgb: np.ndarray, top_rgb: np.ndarray, mode: BlendMode) -> np.ndarray:
    """Evaluate BlendMode on normalized [0.0, 1.0] float32 RGB arrays matching gbrp FFmpeg blend."""
    if mode is BlendMode.NORMAL:
        return top_rgb
    if mode is BlendMode.MULTIPLY:
        return base_rgb * top_rgb
    if mode is BlendMode.SCREEN:
        return 1.0 - (1.0 - base_rgb) * (1.0 - top_rgb)
    if mode is BlendMode.OVERLAY:
        return np.where(
            base_rgb < 0.5,
            2.0 * base_rgb * top_rgb,
            1.0 - 2.0 * (1.0 - base_rgb) * (1.0 - top_rgb),
        )
    if mode is BlendMode.ADD:
        return np.minimum(base_rgb + top_rgb, 1.0)
    if mode is BlendMode.DARKEN:
        return np.minimum(base_rgb, top_rgb)
    if mode is BlendMode.LIGHTEN:
        return np.maximum(base_rgb, top_rgb)
    if mode is BlendMode.DIFFERENCE:
        return np.abs(base_rgb - top_rgb)
    raise ValueError(f"Unsupported blend mode: {mode}")


def _resize_rgba_bilinear(rgba: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Resize an HxWx4 uint8 array using texel-center bilinear sampling matching GL_LINEAR."""
    src_h, src_w = rgba.shape[:2]
    if src_w == dst_w and src_h == dst_h:
        return rgba.astype(np.float32) / 255.0

    src_f = rgba.astype(np.float32) / 255.0
    xs = ((np.arange(dst_w, dtype=np.float32) + 0.5) * (src_w / float(dst_w))) - 0.5
    ys = ((np.arange(dst_h, dtype=np.float32) + 0.5) * (src_h / float(dst_h))) - 0.5

    xs = np.clip(xs, 0.0, max(0, src_w - 1))
    ys = np.clip(ys, 0.0, max(0, src_h - 1))

    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, src_w - 1)
    y1 = np.minimum(y0 + 1, src_h - 1)

    wx = (xs - x0)[None, :, None]
    wy = (ys - y0)[:, None, None]

    top = src_f[y0][:, x0] * (1.0 - wx) + src_f[y0][:, x1] * wx
    bot = src_f[y1][:, x0] * (1.0 - wx) + src_f[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def composite_layers_cpu(
    layers: Sequence[LayerFrame],
    canvas_size: tuple[int, int],
    render_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Composite straight-alpha layers bottom-to-top over opaque black matching GLSL/FFmpeg."""
    canvas_w, canvas_h = canvas_size
    out_w, out_h = render_size if render_size is not None else canvas_size
    out_w = max(1, int(out_w))
    out_h = max(1, int(out_h))

    base_rgb = np.zeros((out_h, out_w, 3), dtype=np.float32)

    for layer in layers:
        if layer.opacity <= 0.0 or layer.rgba.size == 0:
            continue

        src_h, src_w = layer.rgba.shape[:2]
        placement = compute_layer_placement(
            src_w,
            src_h,
            canvas_w,
            canvas_h,
            layer.transform,
            fit_to_canvas=layer.fit_to_canvas,
        )

        x0 = int(round(placement.u0 * out_w))
        y0 = int(round(placement.v0 * out_h))
        dw = max(1, int(round(placement.u_size * out_w)))
        dh = max(1, int(round(placement.v_size * out_h)))

        dst_x0 = max(0, x0)
        dst_y0 = max(0, y0)
        dst_x1 = min(out_w, x0 + dw)
        dst_y1 = min(out_h, y0 + dh)
        if dst_x0 >= dst_x1 or dst_y0 >= dst_y1:
            continue

        resized = _resize_rgba_bilinear(layer.rgba, dw, dh)
        src_x0 = dst_x0 - x0
        src_y0 = dst_y0 - y0
        src_x1 = src_x0 + (dst_x1 - dst_x0)
        src_y1 = src_y0 + (dst_y1 - dst_y0)

        top_patch = resized[src_y0:src_y1, src_x0:src_x1]
        top_rgb = top_patch[..., :3]
        alpha = np.clip(top_patch[..., 3:4] * float(layer.opacity), 0.0, 1.0)

        base_region = base_rgb[dst_y0:dst_y1, dst_x0:dst_x1]
        blended = np.clip(blend_rgb_numpy(base_region, top_rgb, layer.blend_mode), 0.0, 1.0)
        base_region[:] = (1.0 - alpha) * base_region + alpha * blended

    out_rgba = np.empty((out_h, out_w, 4), dtype=np.uint8)
    out_rgba[..., :3] = np.rint(np.clip(base_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_rgba[..., 3] = 255
    return out_rgba
