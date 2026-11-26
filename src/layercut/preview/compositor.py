"""Pure-Python + NumPy multi-layer compositor sharing Milestone 0 blend and transform math."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from layercut.core.models import BlendMode, CutoutEffect, Transform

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
    matte: np.ndarray | None = None
    cutout: CutoutEffect | None = None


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


def parse_hex_rgb_norm(color_str: str, fallback: tuple[float, float, float] = (0.0, 245.0 / 255.0, 1.0)) -> tuple[float, float, float]:
    """Parse a #RRGGBB or #RGB hex string into normalized [0.0, 1.0] RGB floats."""
    raw = str(color_str).strip()
    if raw.startswith("#"):
        raw = raw[1:]
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) == 6:
        try:
            r = int(raw[0:2], 16) / 255.0
            g = int(raw[2:4], 16) / 255.0
            b = int(raw[4:6], 16) / 255.0
            return (r, g, b)
        except ValueError:
            pass
    return fallback


def _resize_gray_bilinear(gray: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Resize an HxW uint8/float array using texel-center bilinear sampling matching GL_LINEAR."""
    arr = gray[..., 0] if gray.ndim == 3 else gray
    src_h, src_w = arr.shape[:2]
    src_f = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.asarray(arr, dtype=np.float32)
    if src_w == dst_w and src_h == dst_h:
        return src_f

    xs = ((np.arange(dst_w, dtype=np.float32) + 0.5) * (src_w / float(dst_w))) - 0.5
    ys = ((np.arange(dst_h, dtype=np.float32) + 0.5) * (src_h / float(dst_h))) - 0.5

    xs = np.clip(xs, 0.0, max(0, src_w - 1))
    ys = np.clip(ys, 0.0, max(0, src_h - 1))

    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, src_w - 1)
    y1 = np.minimum(y0 + 1, src_h - 1)

    wx = (xs - x0)[None, :]
    wy = (ys - y0)[:, None]

    top = src_f[y0][:, x0] * (1.0 - wx) + src_f[y0][:, x1] * wx
    bot = src_f[y1][:, x0] * (1.0 - wx) + src_f[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _dilate_octagon_2d(mask: np.ndarray, steps: int) -> np.ndarray:
    """Run octagonal 3x3 morphological dilation matching FFmpeg coordinates=255/90."""
    cur = np.asarray(mask, dtype=np.float32)
    if cur.size == 0 or steps <= 0:
        return cur
    h, w = cur.shape
    for step_i in range(steps):
        p = np.pad(cur, ((1, 1), (1, 1)), mode="edge")
        c = p[1 : 1 + h, 1 : 1 + w]
        up = p[0:h, 1 : 1 + w]
        dn = p[2 : 2 + h, 1 : 1 + w]
        lt = p[1 : 1 + h, 0:w]
        rt = p[1 : 1 + h, 2 : 2 + w]
        cur = np.maximum(np.maximum(c, up), np.maximum(dn, np.maximum(lt, rt)))
        if (step_i % 3) != 1:
            ul = p[0:h, 0:w]
            ur = p[0:h, 2 : 2 + w]
            dl = p[2 : 2 + h, 0:w]
            dr = p[2 : 2 + h, 2 : 2 + w]
            cur = np.maximum(cur, np.maximum(np.maximum(ul, ur), np.maximum(dl, dr)))
    return cur


def _gaussian_blur_separable_2d(mask: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur with edge-clamp padding matching GL_CLAMP_TO_EDGE."""
    arr = np.asarray(mask, dtype=np.float32)
    if arr.size == 0 or sigma <= 0.05:
        return arr
    radius = min(48, max(1, int(math.ceil(3.0 * float(sigma)))))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (offsets * offsets) / (float(sigma) * float(sigma)))
    weights /= float(weights.sum())

    h, w = arr.shape
    pad_x = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
    horiz = np.zeros((h, w), dtype=np.float32)
    for k, wt in enumerate(weights):
        horiz += pad_x[:, k : k + w] * float(wt)

    pad_y = np.pad(horiz, ((radius, radius), (0, 0)), mode="edge")
    vert = np.zeros((h, w), dtype=np.float32)
    for k, wt in enumerate(weights):
        vert += pad_y[k : k + h, :] * float(wt)
    return vert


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

        cutout = layer.cutout
        cutout_active = (
            cutout is not None
            and cutout.enabled
            and layer.matte is not None
            and layer.matte.size > 0
            and (cutout.remove_background or cutout.outline_enabled)
        )

        if cutout_active and cutout is not None and cutout.outline_enabled and layer.matte is not None:
            px_scale = out_w / float(max(1, canvas_w))
            rim_steps = max(1, int(round(cutout.outline_thickness * px_scale)))
            glow_sigma = (cutout.outline_glow * px_scale) * 0.5
            glow_rad = min(48, max(1, int(math.ceil(3.0 * glow_sigma)))) if glow_sigma > 0.05 else 0
            margin = rim_steps + 2 + glow_rad + 2

            roi_x0 = max(0, x0 - margin)
            roi_y0 = max(0, y0 - margin)
            roi_x1 = min(out_w, x0 + dw + margin)
            roi_y1 = min(out_h, y0 + dh + margin)
            if roi_x0 >= roi_x1 or roi_y0 >= roi_y1:
                continue

            roi_w = roi_x1 - roi_x0
            roi_h = roi_y1 - roi_y0
            placed_rgb = np.zeros((roi_h, roi_w, 3), dtype=np.float32)
            placed_src_a = np.zeros((roi_h, roi_w), dtype=np.float32)
            subj_a = np.zeros((roi_h, roi_w), dtype=np.float32)

            ix0 = max(roi_x0, x0)
            iy0 = max(roi_y0, y0)
            ix1 = min(roi_x1, x0 + dw)
            iy1 = min(roi_y1, y0 + dh)
            if ix0 < ix1 and iy0 < iy1:
                resized_rgba = _resize_rgba_bilinear(layer.rgba, dw, dh)
                resized_matte = _resize_gray_bilinear(layer.matte, dw, dh)
                sx0 = ix0 - x0
                sy0 = iy0 - y0
                sx1 = sx0 + (ix1 - ix0)
                sy1 = sy0 + (iy1 - iy0)
                rx0 = ix0 - roi_x0
                ry0 = iy0 - roi_y0
                rx1 = rx0 + (ix1 - ix0)
                ry1 = ry0 + (iy1 - iy0)

                lo = float(cutout.matte_threshold) - 0.1
                patch_rgba = resized_rgba[sy0:sy1, sx0:sx1]
                patch_matte = resized_matte[sy0:sy1, sx0:sx1]
                placed_rgb[ry0:ry1, rx0:rx1] = patch_rgba[..., :3]
                placed_src_a[ry0:ry1, rx0:rx1] = patch_rgba[..., 3]
                subj_a[ry0:ry1, rx0:rx1] = (
                    np.clip((patch_matte - lo) * 5.0, 0.0, 1.0) * patch_rgba[..., 3]
                )

            dilated = _dilate_octagon_2d(subj_a, rim_steps)
            rim_mask = _gaussian_blur_separable_2d(dilated, 0.85)
            if glow_sigma > 0.05:
                glow_mask = _gaussian_blur_separable_2d(rim_mask, glow_sigma)
                outline_raw = np.clip(rim_mask + glow_mask * 0.85 * (1.0 - rim_mask), 0.0, 1.0)
            else:
                outline_raw = rim_mask

            outline_a = outline_raw * float(cutout.outline_opacity)
            outline_rgb = np.array(parse_hex_rgb_norm(cutout.outline_color), dtype=np.float32)

            bg_a = np.zeros_like(placed_src_a) if cutout.remove_background else placed_src_a
            a1 = outline_a + bg_a * (1.0 - outline_a)
            c1_premul = (
                outline_rgb[None, None, :] * outline_a[..., None]
                + placed_rgb * (bg_a * (1.0 - outline_a))[..., None]
            )
            layer_a = subj_a + a1 * (1.0 - subj_a)
            layer_premul = placed_rgb * subj_a[..., None] + c1_premul * (1.0 - subj_a)[..., None]
            layer_rgb = layer_premul / np.maximum(layer_a[..., None], 1e-6)

            eff_alpha = np.clip(layer_a[..., None] * float(layer.opacity), 0.0, 1.0)
            base_region = base_rgb[roi_y0:roi_y1, roi_x0:roi_x1]
            blended = np.clip(blend_rgb_numpy(base_region, layer_rgb, layer.blend_mode), 0.0, 1.0)
            base_region[:] = (1.0 - eff_alpha) * base_region + eff_alpha * blended
            continue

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
        raw_alpha = top_patch[..., 3:4]
        if cutout_active and cutout is not None and cutout.remove_background and layer.matte is not None:
            resized_matte = _resize_gray_bilinear(layer.matte, dw, dh)
            matte_patch = resized_matte[src_y0:src_y1, src_x0:src_x1]
            lo = float(cutout.matte_threshold) - 0.1
            subj_a = np.clip((matte_patch - lo) * 5.0, 0.0, 1.0)[..., None]
            raw_alpha = raw_alpha * subj_a

        alpha = np.clip(raw_alpha * float(layer.opacity), 0.0, 1.0)

        base_region = base_rgb[dst_y0:dst_y1, dst_x0:dst_x1]
        blended = np.clip(blend_rgb_numpy(base_region, top_rgb, layer.blend_mode), 0.0, 1.0)
        base_region[:] = (1.0 - alpha) * base_region + alpha * blended

    out_rgba = np.empty((out_h, out_w, 4), dtype=np.uint8)
    out_rgba[..., :3] = np.rint(np.clip(base_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_rgba[..., 3] = 255
    return out_rgba
