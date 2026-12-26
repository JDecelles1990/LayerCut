"""Pure-Python + NumPy multi-layer compositor sharing Milestone 0 blend and transform math."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from layercut.core.models import BlendMode, ColorGrade, CutoutEffect, Transform, VideoFx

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
    color_grade: ColorGrade = field(default_factory=ColorGrade)
    video_fx: VideoFx = field(default_factory=VideoFx)
    clip_time_sec: float = 0.0
    tint_rgba: tuple[float, float, float, float] | None = None
    source_clip_id: str | None = None


def compute_glitch_bucket(clip_time_sec: float) -> int:
    """Deterministic ~15 Hz quantized glitch bucket index matching GLSL and FFmpeg."""
    return int(math.floor(max(0.0, float(clip_time_sec)) * 15.0 + 0.001)) % 64


def apply_clip_effects_cpu(
    rgba: np.ndarray,
    color_grade: ColorGrade | None = None,
    video_fx: VideoFx | None = None,
    clip_time_sec: float = 0.0,
) -> np.ndarray:
    """Apply ColorGrade and VideoFx in deterministic order matching GLSL 330 and FFmpeg."""
    cg_id = color_grade is None or color_grade.is_identity
    fx_id = video_fx is None or video_fx.is_identity
    if cg_id and fx_id:
        return rgba

    arr = np.asarray(rgba)
    if arr.size == 0:
        return arr

    h, w = arr.shape[:2]
    cur = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.array(arr, dtype=np.float32, copy=True)

    # 1. Color Grading (straight-alpha RGB, alpha preserved untouched)
    if not cg_id and color_grade is not None:
        gain = 2.0 ** float(color_grade.exposure)
        contrast = float(color_grade.contrast)
        saturation = float(color_grade.saturation)
        vignette = float(color_grade.vignette)
        bright_off = 0.25 * float(color_grade.brightness)
        temp = float(color_grade.temperature)
        tint = float(color_grade.tint)
        hi_amt = 0.22 * float(color_grade.highlights)
        sh_amt = 0.22 * float(color_grade.shadows)
        sharp_amt = 1.5 * float(color_grade.sharpness)

        rgb = cur[..., :3]
        if sharp_amt > 1e-6:
            padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
            acc = np.zeros_like(rgb)
            for dy in range(3):
                for dx in range(3):
                    acc += padded[dy : dy + h, dx : dx + w, :]
            blur = acc / 9.0
            rgb = np.clip(rgb + sharp_amt * (rgb - blur), 0.0, 1.0)

        if abs(bright_off) > 1e-6:
            rgb = np.clip(rgb + bright_off, 0.0, 1.0)

        if abs(gain - 1.0) > 1e-6:
            rgb = np.clip(rgb * gain, 0.0, 1.0)

        if abs(temp) > 1e-6 or abs(tint) > 1e-6:
            wb_gains = np.array(
                [
                    1.0 + 0.18 * temp + 0.08 * tint,
                    1.0 - 0.14 * tint,
                    1.0 - 0.18 * temp + 0.08 * tint,
                ],
                dtype=np.float32,
            )
            rgb = np.clip(rgb * wb_gains[None, None, :], 0.0, 1.0)

        if abs(hi_amt) > 1e-6 or abs(sh_amt) > 1e-6:
            luma_t = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
            tonal_delta = sh_amt * (1.0 - luma_t) ** 2 + hi_amt * (luma_t ** 2)
            rgb = np.clip(rgb + tonal_delta[..., None], 0.0, 1.0)

        if abs(contrast - 1.0) > 1e-6:
            rgb = np.clip((rgb - 0.5) * contrast + 0.5, 0.0, 1.0)

        if abs(saturation - 1.0) > 1e-6:
            luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
            rgb = np.clip(luma[..., None] * (1.0 - saturation) + rgb * saturation, 0.0, 1.0)

        if vignette > 1e-6:
            u = (np.arange(w, dtype=np.float32) + 0.5) / float(max(1, w))
            v = (np.arange(h, dtype=np.float32) + 0.5) / float(max(1, h))
            rad = np.hypot((u[None, :] - 0.5) * 2.0, (v[:, None] - 0.5) * 2.0)
            t_v = np.clip((rad - 0.35) / 0.90, 0.0, 1.0)
            sm = t_v * t_v * (3.0 - 2.0 * t_v)
            rgb = np.clip(rgb * (1.0 - vignette * sm)[..., None], 0.0, 1.0)

        cur[..., :3] = np.rint(rgb * 255.0) / 255.0

    # 2. RGB Split
    if not fx_id and video_fx is not None and video_fx.rgb_split > 1e-6:
        dx = min(255, max(0, int(round(float(video_fx.rgb_split) * 0.025 * w))))
        if dx > 0:
            xs = np.arange(w, dtype=np.int32)
            out = cur.copy()
            out[..., 0] = cur[:, np.clip(xs - dx, 0, max(0, w - 1)), 0]
            out[..., 2] = cur[:, np.clip(xs + dx, 0, max(0, w - 1)), 2]
            cur = out

    # 3. Zoom Blur (7-tap radial average centered on clip)
    if not fx_id and video_fx is not None and video_fx.zoom_blur > 1e-6:
        ntaps = 7
        max_shrink = 0.22 * float(video_fx.zoom_blur)
        acc = np.zeros_like(cur)
        for i in range(ntaps):
            s_i = max_shrink * (i / float(ntaps - 1))
            if s_i <= 1e-6:
                acc += cur
            else:
                sx = ((np.arange(w, dtype=np.float32) + 0.5 - w * 0.5) * (1.0 - s_i) + w * 0.5) - 0.5
                sy = ((np.arange(h, dtype=np.float32) + 0.5 - h * 0.5) * (1.0 - s_i) + h * 0.5) - 0.5
                sx = np.clip(sx, 0.0, max(0, w - 1))
                sy = np.clip(sy, 0.0, max(0, h - 1))
                x0 = np.floor(sx).astype(np.int32)
                y0 = np.floor(sy).astype(np.int32)
                x1 = np.minimum(x0 + 1, max(0, w - 1))
                y1 = np.minimum(y0 + 1, max(0, h - 1))
                wx_b = (sx - x0)[None, :, None]
                wy_b = (sy - y0)[:, None, None]
                top_row = cur[y0][:, x0] * (1.0 - wx_b) + cur[y0][:, x1] * wx_b
                bot_row = cur[y1][:, x0] * (1.0 - wx_b) + cur[y1][:, x1] * wx_b
                acc += top_row * (1.0 - wy_b) + bot_row * wy_b
        cur = np.rint(np.clip(acc / float(ntaps), 0.0, 1.0) * 255.0) / 255.0

    # 4. Glitch (15 Hz quantized horizontal band shift + RGB split + scanlines)
    if not fx_id and video_fx is not None and video_fx.glitch > 1e-6:
        b_val = float(compute_glitch_bucket(clip_time_sec))
        g_amt = float(video_fx.glitch)
        band_idx = np.minimum(15, (np.arange(h, dtype=np.int32) * 16) // max(1, h)).astype(np.float32)
        h1 = np.sin(b_val * 1.73 + band_idx * 2.17)
        h2 = np.sin(b_val * 2.91 - band_idx * 1.37 + 1.1)
        act = (np.abs(h2) > 0.45).astype(np.float32)
        bdx = np.rint(g_amt * 0.045 * w * h1 * act).astype(np.int32)
        cdx = int(round(g_amt * 0.015 * w * (0.5 + 0.5 * abs(math.sin(b_val * 2.31)))))

        sh_r = np.clip(bdx - cdx, -127, 127)[:, None]
        sh_g = np.clip(bdx, -127, 127)[:, None]
        sh_b = np.clip(bdx + cdx, -127, 127)[:, None]

        xs_grid = np.arange(w, dtype=np.int32)[None, :]
        ys_grid = np.arange(h, dtype=np.int32)[:, None]
        rx = np.clip(xs_grid + sh_r, 0, max(0, w - 1))
        gx = np.clip(xs_grid + sh_g, 0, max(0, w - 1))
        bx = np.clip(xs_grid + sh_b, 0, max(0, w - 1))

        out = np.empty_like(cur)
        out[..., 0] = cur[ys_grid, rx, 0]
        out[..., 1] = cur[ys_grid, gx, 1]
        out[..., 2] = cur[ys_grid, bx, 2]
        out[..., 3] = cur[ys_grid, gx, 3]

        vy = (np.arange(h, dtype=np.float32) + 0.5) / float(max(1, h))
        scan = 1.0 - (0.15 * g_amt) * (0.5 + 0.5 * np.sin(vy * 90.0 * 2.0 * math.pi))
        out[..., :3] = np.clip(out[..., :3] * scan[:, None, None], 0.0, 1.0)
        cur = out

    return np.rint(np.clip(cur, 0.0, 1.0) * 255.0).astype(np.uint8)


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


def _apply_tint_rgba(
    rgba: np.ndarray,
    tint_rgba: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Multiply normalized RGBA tint factors onto source RGBA if non-identity."""
    if tint_rgba is None:
        return rgba
    tr, tg, tb, ta = (float(tint_rgba[0]), float(tint_rgba[1]), float(tint_rgba[2]), float(tint_rgba[3]))
    if (
        abs(tr - 1.0) < 1e-6
        and abs(tg - 1.0) < 1e-6
        and abs(tb - 1.0) < 1e-6
        and abs(ta - 1.0) < 1e-6
    ):
        return rgba
    arr = np.asarray(rgba)
    f = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.array(arr, dtype=np.float32, copy=True)
    tint = np.array([tr, tg, tb, ta], dtype=np.float32)
    return np.clip(f * tint[None, None, :], 0.0, 1.0)


def _sample_rgba_bilinear_grid(
    rgba: np.ndarray,
    clip_u: np.ndarray,
    clip_v: np.ndarray,
    in_bounds: np.ndarray,
) -> np.ndarray:
    """Sample HxWx4 RGBA with GL_LINEAR + GL_CLAMP_TO_EDGE semantics inside in_bounds."""
    arr = np.asarray(rgba)
    src_h, src_w = arr.shape[:2]
    src_f = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.asarray(arr, dtype=np.float32)
    xs = np.clip(clip_u * float(src_w) - 0.5, 0.0, max(0, src_w - 1))
    ys = np.clip(clip_v * float(src_h) - 0.5, 0.0, max(0, src_h - 1))
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, src_w - 1)
    y1 = np.minimum(y0 + 1, src_h - 1)
    wx = (xs - x0)[..., None]
    wy = (ys - y0)[..., None]
    top = src_f[y0, x0] * (1.0 - wx) + src_f[y0, x1] * wx
    bot = src_f[y1, x0] * (1.0 - wx) + src_f[y1, x1] * wx
    sampled = top * (1.0 - wy) + bot * wy
    sampled[~in_bounds] = 0.0
    return sampled


def _sample_gray_bilinear_grid(
    gray: np.ndarray,
    clip_u: np.ndarray,
    clip_v: np.ndarray,
    in_bounds: np.ndarray,
) -> np.ndarray:
    """Sample HxW grayscale matte with GL_LINEAR + GL_CLAMP_TO_EDGE inside in_bounds."""
    arr = gray[..., 0] if gray.ndim == 3 else gray
    src_h, src_w = arr.shape[:2]
    src_f = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.asarray(arr, dtype=np.float32)
    xs = np.clip(clip_u * float(src_w) - 0.5, 0.0, max(0, src_w - 1))
    ys = np.clip(clip_v * float(src_h) - 0.5, 0.0, max(0, src_h - 1))
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, src_w - 1)
    y1 = np.minimum(y0 + 1, src_h - 1)
    wx = xs - x0
    wy = ys - y0
    top = src_f[y0, x0] * (1.0 - wx) + src_f[y0, x1] * wx
    bot = src_f[y1, x0] * (1.0 - wx) + src_f[y1, x1] * wx
    sampled = top * (1.0 - wy) + bot * wy
    sampled[~in_bounds] = 0.0
    return sampled


def _composite_rotated_layer_cpu(
    base_rgb: np.ndarray,
    src_rgba: np.ndarray,
    layer: LayerFrame,
    placement: LayerPlacement,
    canvas_w: int,
    out_w: int,
    out_h: int,
) -> None:
    """Composite a single rotated layer onto base_rgb in-place matching GLSL 330."""
    cx = (placement.u0 + 0.5 * placement.u_size) * out_w
    cy = (placement.v0 + 0.5 * placement.v_size) * out_h
    dw_f = max(1e-6, placement.u_size * out_w)
    dh_f = max(1e-6, placement.v_size * out_h)

    theta = math.radians(float(layer.transform.rotation_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    hx = 0.5 * dw_f
    hy = 0.5 * dh_f
    aabb_hx = abs(hx * cos_t) + abs(hy * sin_t)
    aabb_hy = abs(hx * sin_t) + abs(hy * cos_t)

    cutout = layer.cutout
    cutout_active = (
        cutout is not None
        and cutout.enabled
        and layer.matte is not None
        and layer.matte.size > 0
        and (cutout.remove_background or cutout.outline_enabled)
    )
    outline_active = bool(cutout_active and cutout is not None and cutout.outline_enabled)

    margin = 1
    rim_steps = 0
    glow_sigma = 0.0
    if outline_active and cutout is not None:
        px_scale = out_w / float(max(1, canvas_w))
        rim_steps = max(1, int(round(cutout.outline_thickness * px_scale)))
        glow_sigma = (cutout.outline_glow * px_scale) * 0.5
        glow_rad = min(48, max(1, int(math.ceil(3.0 * glow_sigma)))) if glow_sigma > 0.05 else 0
        margin = rim_steps + 2 + glow_rad + 2

    roi_x0 = max(0, int(math.floor(cx - aabb_hx)) - margin)
    roi_y0 = max(0, int(math.floor(cy - aabb_hy)) - margin)
    roi_x1 = min(out_w, int(math.ceil(cx + aabb_hx)) + margin)
    roi_y1 = min(out_h, int(math.ceil(cy + aabb_hy)) + margin)
    if roi_x0 >= roi_x1 or roi_y0 >= roi_y1:
        return

    xs = (np.arange(roi_x0, roi_x1, dtype=np.float32) + 0.5) - np.float32(cx)
    ys = (np.arange(roi_y0, roi_y1, dtype=np.float32) + 0.5) - np.float32(cy)
    dx_g = xs[None, :]
    dy_g = ys[:, None]

    lx = dx_g * np.float32(cos_t) + dy_g * np.float32(sin_t)
    ly = -dx_g * np.float32(sin_t) + dy_g * np.float32(cos_t)
    clip_u = np.float32(0.5) + lx / np.float32(dw_f)
    clip_v = np.float32(0.5) + ly / np.float32(dh_f)
    in_bounds = (clip_u >= 0.0) & (clip_u <= 1.0) & (clip_v >= 0.0) & (clip_v <= 1.0)

    sampled_rgba = _sample_rgba_bilinear_grid(src_rgba, clip_u, clip_v, in_bounds)

    if outline_active and cutout is not None and layer.matte is not None:
        sampled_matte = _sample_gray_bilinear_grid(layer.matte, clip_u, clip_v, in_bounds)
        lo = float(cutout.matte_threshold) - 0.1
        placed_rgb = sampled_rgba[..., :3]
        placed_src_a = sampled_rgba[..., 3]
        subj_a = np.where(
            in_bounds,
            np.clip((sampled_matte - lo) * 5.0, 0.0, 1.0) * placed_src_a,
            0.0,
        ).astype(np.float32)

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
        return

    top_rgb = sampled_rgba[..., :3]
    raw_alpha = sampled_rgba[..., 3:4]
    if cutout_active and cutout is not None and cutout.remove_background and layer.matte is not None:
        sampled_matte = _sample_gray_bilinear_grid(layer.matte, clip_u, clip_v, in_bounds)
        lo = float(cutout.matte_threshold) - 0.1
        subj_a = np.clip((sampled_matte - lo) * 5.0, 0.0, 1.0)[..., None]
        raw_alpha = raw_alpha * subj_a

    alpha = np.clip(raw_alpha * float(layer.opacity), 0.0, 1.0)
    base_region = base_rgb[roi_y0:roi_y1, roi_x0:roi_x1]
    blended = np.clip(blend_rgb_numpy(base_region, top_rgb, layer.blend_mode), 0.0, 1.0)
    base_region[:] = (1.0 - alpha) * base_region + alpha * blended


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

        src_rgba = apply_clip_effects_cpu(
            layer.rgba,
            layer.color_grade,
            layer.video_fx,
            layer.clip_time_sec,
        )
        src_rgba = _apply_tint_rgba(src_rgba, layer.tint_rgba)
        src_h, src_w = src_rgba.shape[:2]
        placement = compute_layer_placement(
            src_w,
            src_h,
            canvas_w,
            canvas_h,
            layer.transform,
            fit_to_canvas=layer.fit_to_canvas,
        )

        if abs(float(layer.transform.rotation_deg)) >= 1e-4:
            _composite_rotated_layer_cpu(
                base_rgb,
                src_rgba,
                layer,
                placement,
                canvas_w,
                out_w,
                out_h,
            )
            continue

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
                resized_rgba = _resize_rgba_bilinear(src_rgba, dw, dh)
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

        resized = _resize_rgba_bilinear(src_rgba, dw, dh)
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
