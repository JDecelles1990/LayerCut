"""Pure-Python preview viewport coordinate mapping, hit-testing, and center-snap math."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from layercut.core.models import (
    CanvasCallout,
    Clip,
    EvaluatedCallout,
    Project,
    Track,
    TrackKind,
    Transform,
    evaluate_callout_state,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    is_clip_active_at_time,
)
from layercut.preview.compositor import compute_layer_placement


class CornerHandle(StrEnum):
    """Corner scale handles on a selected preview layer bounding box."""

    TOP_LEFT = "top_left"
    TOP_RIGHT = "top_right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_RIGHT = "bottom_right"


ROTATION_HANDLE_STEM_PX = 28.0


def rotate_point_2d(
    px: float,
    py: float,
    cx: float,
    cy: float,
    angle_deg: float,
) -> tuple[float, float]:
    """Rotate (px, py) clockwise around (cx, cy) by angle_deg in screen/canvas coordinates."""
    ang = float(angle_deg)
    if abs(ang) <= 1e-9:
        return float(px), float(py)
    theta = math.radians(ang)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    dx = float(px) - float(cx)
    dy = float(py) - float(cy)
    return (
        float(cx) + dx * cos_t - dy * sin_t,
        float(cy) + dx * sin_t + dy * cos_t,
    )


def rect_contains_rotated(
    rect: ViewportRect,
    px: float,
    py: float,
    rotation_deg: float = 0.0,
) -> bool:
    """Return True when point (px, py) lies inside rect rotated around its center by rotation_deg."""
    ang = float(rotation_deg)
    if abs(ang) <= 1e-6:
        return rect.contains(px, py)
    lx, ly = rotate_point_2d(px, py, rect.center_x, rect.center_y, -ang)
    return rect.contains(lx, ly)


def compute_rotated_corners(
    rect: ViewportRect,
    rotation_deg: float = 0.0,
) -> dict[CornerHandle, tuple[float, float]]:
    """Return the 4 corner handle positions of rect rotated around its center."""
    corners = rect.corners()
    ang = float(rotation_deg)
    if abs(ang) <= 1e-9:
        return corners
    cx, cy = rect.center_x, rect.center_y
    return {
        handle: rotate_point_2d(hx, hy, cx, cy, ang)
        for handle, (hx, hy) in corners.items()
    }


def compute_rotated_quad(
    rect: ViewportRect,
    rotation_deg: float = 0.0,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return (top_left, top_right, bottom_right, bottom_left) corners in polygon order."""
    corners = compute_rotated_corners(rect, rotation_deg)
    return (
        corners[CornerHandle.TOP_LEFT],
        corners[CornerHandle.TOP_RIGHT],
        corners[CornerHandle.BOTTOM_RIGHT],
        corners[CornerHandle.BOTTOM_LEFT],
    )


def compute_rotation_handle_points(
    rect: ViewportRect,
    rotation_deg: float = 0.0,
    *,
    stem_px: float = ROTATION_HANDLE_STEM_PX,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return (top_center_edge, rotation_handle) rotated around rect's center."""
    cx, cy = rect.center_x, rect.center_y
    top_center = rotate_point_2d(rect.center_x, rect.y, cx, cy, rotation_deg)
    handle_pt = rotate_point_2d(rect.center_x, rect.y - float(stem_px), cx, cy, rotation_deg)
    return top_center, handle_pt


def compute_visible_rotation_handle_points(
    rect: ViewportRect,
    rotation_deg: float,
    widget_w: float,
    widget_h: float,
    *,
    stem_px: float = ROTATION_HANDLE_STEM_PX,
    margin_px: float = 14.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return (anchor_pt, handle_pt) guaranteed to remain clickable inside widget bounds."""
    safe_ww = max(1.0, float(widget_w))
    safe_wh = max(1.0, float(widget_h))
    safe_margin = min(float(margin_px), safe_ww * 0.4, safe_wh * 0.4)
    min_x, max_x = safe_margin, safe_ww - safe_margin
    min_y, max_y = safe_margin, safe_wh - safe_margin

    def _in_bounds(px: float, py: float) -> bool:
        return min_x <= px <= max_x and min_y <= py <= max_y

    cx, cy = rect.center_x, rect.center_y
    hh = max(1.0, rect.height * 0.5)
    theta = math.radians(float(rotation_deg))
    # Rotated outward top unit vector (clockwise rotation of (0, -1))
    ux = math.sin(theta)
    uy = -math.cos(theta)

    top_c = (cx + ux * hh, cy + uy * hh)
    h_top = (top_c[0] + ux * float(stem_px), top_c[1] + uy * float(stem_px))
    if _in_bounds(h_top[0], h_top[1]):
        return top_c, h_top

    bot_c = (cx - ux * hh, cy - uy * hh)
    h_bot = (bot_c[0] - ux * float(stem_px), bot_c[1] - uy * float(stem_px))
    if _in_bounds(h_bot[0], h_bot[1]):
        return bot_c, h_bot

    # Tier 3: place stem inward from visible top edge inside widget bounds
    pad = min(6.0, safe_margin * 0.5)
    ox = min(max(pad, cx), max(pad, safe_ww - pad))
    oy = min(max(pad, cy), max(pad, safe_wh - pad))
    t_candidates = [hh]
    if ux > 1e-9:
        t_candidates.append((max(pad, safe_ww - pad) - ox) / ux)
    elif ux < -1e-9:
        t_candidates.append((pad - ox) / ux)
    if uy > 1e-9:
        t_candidates.append((max(pad, safe_wh - pad) - oy) / uy)
    elif uy < -1e-9:
        t_candidates.append((pad - oy) / uy)
    valid_t = [t for t in t_candidates if t >= 0.0]
    t_edge = max(0.0, min(valid_t)) if valid_t else 0.0
    anchor = (ox + ux * t_edge, oy + uy * t_edge)

    in_step = min(float(stem_px), max(16.0, t_edge - 20.0))
    raw_hx = anchor[0] - ux * in_step
    raw_hy = anchor[1] - uy * in_step
    hx = min(max(min_x, raw_hx), max_x)
    hy = min(max(min_y, raw_hy), max_y)
    if math.hypot(hx - cx, hy - cy) < 18.0:
        cand_x = anchor[0] - ux * max(in_step, 20.0)
        cand_y = anchor[1] - uy * max(in_step, 20.0)
        hx = min(max(min_x, cand_x), max_x)
        hy = min(max(min_y, cand_y), max_y)
    return anchor, (hx, hy)


def compute_adaptive_corner_hit_radius(
    rect: ViewportRect,
    max_radius_px: float = 9.0,
) -> float:
    """Scale corner hit radius for small layers so their interior remains easy to grab/move."""
    return min(float(max_radius_px), max(4.0, min(rect.width, rect.height) * 0.22))


def hit_test_rotation_handle(
    wx: float,
    wy: float,
    widget_rect: ViewportRect,
    rotation_deg: float = 0.0,
    *,
    stem_px: float = ROTATION_HANDLE_STEM_PX,
    hit_radius_px: float = 16.0,
    widget_size: tuple[float, float] | None = None,
) -> bool:
    """Return True if widget point (wx, wy) hits the circular rotation handle."""
    if widget_size is not None:
        _, (hx, hy) = compute_visible_rotation_handle_points(
            widget_rect,
            rotation_deg,
            widget_size[0],
            widget_size[1],
            stem_px=stem_px,
        )
    else:
        _, (hx, hy) = compute_rotation_handle_points(widget_rect, rotation_deg, stem_px=stem_px)
    return math.hypot(float(wx) - hx, float(wy) - hy) <= max(1.0, float(hit_radius_px))


def unwrap_rotation_delta_deg(prev_angle_deg: float, current_angle_deg: float) -> float:
    """Return shortest signed angular step in (-180, 180] for smooth multi-turn rotation."""
    delta = (float(current_angle_deg) - float(prev_angle_deg)) % 360.0
    if delta > 180.0:
        delta -= 360.0
    return delta


def snap_rotation_deg(
    angle_deg: float,
    *,
    step_deg: float = 15.0,
    snap: bool = False,
) -> float:
    """Optionally snap angle_deg to step_deg increments, clamped to [-3600, 3600]."""
    val = float(angle_deg)
    if snap and step_deg > 0.0:
        val = round(val / float(step_deg)) * float(step_deg)
    return max(-3600.0, min(3600.0, val))


@dataclass(frozen=True)
class ViewportRect:
    """Axis-aligned rectangle in widget or canvas pixel coordinates."""

    x: float
    y: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def center_x(self) -> float:
        return self.x + self.width * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.height * 0.5

    def contains(self, px: float, py: float) -> bool:
        return (self.x <= px <= self.right) and (self.y <= py <= self.bottom)

    def corners(self) -> dict[CornerHandle, tuple[float, float]]:
        return {
            CornerHandle.TOP_LEFT: (self.x, self.y),
            CornerHandle.TOP_RIGHT: (self.right, self.y),
            CornerHandle.BOTTOM_LEFT: (self.x, self.bottom),
            CornerHandle.BOTTOM_RIGHT: (self.right, self.bottom),
        }


def compute_canvas_viewport(
    widget_w: float,
    widget_h: float,
    canvas_w: int,
    canvas_h: int,
) -> ViewportRect:
    """Compute the letterboxed/pillarboxed canvas rectangle inside a preview widget."""
    safe_ww = max(1.0, float(widget_w))
    safe_wh = max(1.0, float(widget_h))
    safe_cw = max(1, int(canvas_w))
    safe_ch = max(1, int(canvas_h))

    target_aspect = safe_cw / float(safe_ch)
    vp_aspect = safe_ww / safe_wh
    if vp_aspect > target_aspect:
        draw_h = safe_wh
        draw_w = max(1.0, draw_h * target_aspect)
    else:
        draw_w = safe_ww
        draw_h = max(1.0, draw_w / target_aspect)

    vx = (safe_ww - draw_w) * 0.5
    vy = (safe_wh - draw_h) * 0.5
    return ViewportRect(x=vx, y=vy, width=draw_w, height=draw_h)


def widget_to_canvas(
    wx: float,
    wy: float,
    widget_w: float,
    widget_h: float,
    canvas_w: int,
    canvas_h: int,
) -> tuple[float, float]:
    """Map widget pixel coordinates (wx, wy) into project canvas pixel coordinates."""
    vp = compute_canvas_viewport(widget_w, widget_h, canvas_w, canvas_h)
    safe_cw = max(1, int(canvas_w))
    safe_ch = max(1, int(canvas_h))
    cx = (float(wx) - vp.x) * (safe_cw / vp.width)
    cy = (float(wy) - vp.y) * (safe_ch / vp.height)
    return cx, cy


def canvas_to_widget(
    cx: float,
    cy: float,
    widget_w: float,
    widget_h: float,
    canvas_w: int,
    canvas_h: int,
) -> tuple[float, float]:
    """Map project canvas pixel coordinates (cx, cy) into widget pixel coordinates."""
    vp = compute_canvas_viewport(widget_w, widget_h, canvas_w, canvas_h)
    safe_cw = max(1, int(canvas_w))
    safe_ch = max(1, int(canvas_h))
    wx = vp.x + (float(cx) / float(safe_cw)) * vp.width
    wy = vp.y + (float(cy) / float(safe_ch)) * vp.height
    return wx, wy


def compute_clip_canvas_rect(
    src_w: int,
    src_h: int,
    canvas_w: int,
    canvas_h: int,
    transform: Transform,
) -> ViewportRect:
    """Compute a clip's rendered rectangle in project canvas pixels."""
    safe_cw = max(1, int(canvas_w))
    safe_ch = max(1, int(canvas_h))
    placement = compute_layer_placement(src_w, src_h, safe_cw, safe_ch, transform)
    return ViewportRect(
        x=placement.u0 * safe_cw,
        y=placement.v0 * safe_ch,
        width=placement.u_size * safe_cw,
        height=placement.v_size * safe_ch,
    )


def compute_clip_widget_rect(
    src_w: int,
    src_h: int,
    widget_w: float,
    widget_h: float,
    canvas_w: int,
    canvas_h: int,
    transform: Transform,
) -> ViewportRect:
    """Compute a clip's rendered rectangle in widget pixel coordinates."""
    canvas_rect = compute_clip_canvas_rect(src_w, src_h, canvas_w, canvas_h, transform)
    x0, y0 = canvas_to_widget(
        canvas_rect.x,
        canvas_rect.y,
        widget_w,
        widget_h,
        canvas_w,
        canvas_h,
    )
    x1, y1 = canvas_to_widget(
        canvas_rect.right,
        canvas_rect.bottom,
        widget_w,
        widget_h,
        canvas_w,
        canvas_h,
    )
    return ViewportRect(x=x0, y=y0, width=max(1.0, x1 - x0), height=max(1.0, y1 - y0))


def resolve_source_dimensions(
    source_path: str,
    media_dimensions: Mapping[str, tuple[int, int]] | None,
    fallback: tuple[int, int],
) -> tuple[int, int]:
    """Look up (width, height) for source_path via exact, resolved, or case-insensitive match."""
    if media_dimensions:
        dims = media_dimensions.get(source_path)
        if dims is None:
            try:
                resolved = str(Path(source_path).resolve())
            except OSError:
                resolved = source_path
            dims = media_dimensions.get(resolved)
            if dims is None:
                target_cf = resolved.casefold()
                raw_cf = source_path.casefold()
                for key, val in media_dimensions.items():
                    if key.casefold() in (target_cf, raw_cf):
                        dims = val
                        break
        if dims is not None and dims[0] > 0 and dims[1] > 0:
            return int(dims[0]), int(dims[1])
    return fallback


_resolve_source_dimensions = resolve_source_dimensions


def hit_test_layers(
    cx: float,
    cy: float,
    project: Project,
    playhead_sec: float,
    media_dimensions: Mapping[str, tuple[int, int]] | None = None,
    *,
    exclude_clip_id: str | None = None,
    below_track_id: str | None = None,
    alpha_sampler: Callable[[str, float, float], float | None] | None = None,
) -> tuple[Track, Clip, ViewportRect] | None:
    """Hit-test visible video tracks top-down (V4 -> V1) at canvas point (cx, cy)."""
    canvas_w, canvas_h = project.resolution.dimensions
    t = max(0.0, float(playhead_sec))

    video_tracks = [tr for tr in project.tracks if tr.kind is TrackKind.VIDEO and tr.visible]
    below_cap: int | None = None
    if below_track_id is not None:
        all_video = [tr for tr in project.tracks if tr.kind is TrackKind.VIDEO]
        for idx, tr in enumerate(all_video):
            if tr.id == below_track_id:
                below_cap = idx
                break
        video_tracks = [
            tr for tr in video_tracks
            if below_cap is None or all_video.index(tr) < below_cap
        ]

    for track in reversed(video_tracks):
        for clip in sorted(track.clips, key=lambda c: (c.timeline_start, c.id), reverse=True):
            if exclude_clip_id is not None and clip.id == exclude_clip_id:
                continue
            if not is_clip_active_at_time(clip, t, track.clips):
                continue
            if evaluate_clip_opacity(clip, t) <= 0.0:
                continue
            src_w, src_h = resolve_source_dimensions(
                clip.source_path,
                media_dimensions,
                (canvas_w, canvas_h),
            )
            tf = evaluate_clip_transform(clip, t)
            rect = compute_clip_canvas_rect(src_w, src_h, canvas_w, canvas_h, tf)
            if rect_contains_rotated(rect, cx, cy, tf.rotation_deg):
                if alpha_sampler is not None:
                    lx, ly = rotate_point_2d(
                        cx,
                        cy,
                        rect.center_x,
                        rect.center_y,
                        -float(tf.rotation_deg),
                    )
                    clip_u = (lx - rect.x) / max(1e-6, rect.width)
                    clip_v = (ly - rect.y) / max(1e-6, rect.height)
                    sampled_alpha = alpha_sampler(clip.id, clip_u, clip_v)
                    if sampled_alpha is not None and sampled_alpha < 0.05:
                        continue
                return track, clip, rect
    return None


def hit_test_corner_handle(
    wx: float,
    wy: float,
    clip_widget_rect: ViewportRect,
    *,
    rotation_deg: float = 0.0,
    hit_radius_px: float = 8.0,
) -> CornerHandle | None:
    """Return the CornerHandle within hit_radius_px of (wx, wy), or None."""
    radius = max(1.0, float(hit_radius_px))
    best_corner: CornerHandle | None = None
    best_dist = float("inf")
    for corner, (hx, hy) in compute_rotated_corners(clip_widget_rect, rotation_deg).items():
        if abs(float(wx) - hx) <= radius and abs(float(wy) - hy) <= radius:
            dist = math.hypot(float(wx) - hx, float(wy) - hy)
            if dist < best_dist:
                best_dist = dist
                best_corner = corner
    return best_corner


def snap_offset_to_center(
    offset_x: float,
    offset_y: float,
    *,
    threshold_px: float = 10.0,
    disable_snap: bool = False,
) -> tuple[float, float, bool, bool]:
    """Magnetically snap offset_x/offset_y to 0.0 within threshold_px unless disable_snap is True."""
    ox = float(offset_x)
    oy = float(offset_y)
    if disable_snap:
        return ox, oy, False, False

    thresh = max(0.0, float(threshold_px))
    snap_x = abs(ox) <= thresh
    snap_y = abs(oy) <= thresh
    return (0.0 if snap_x else ox), (0.0 if snap_y else oy), snap_x, snap_y


def compute_corner_scale(
    cx: float,
    cy: float,
    start_cx: float,
    start_cy: float,
    center_cx: float,
    center_cy: float,
    start_scale: float,
    *,
    min_scale: float = 0.05,
    max_scale: float = 10.0,
) -> float:
    """Compute proportional center-anchored scale from corner drag coordinates."""
    d0 = max(4.0, math.hypot(float(start_cx) - float(center_cx), float(start_cy) - float(center_cy)))
    d_now = math.hypot(float(cx) - float(center_cx), float(cy) - float(center_cy))
    scaled = float(start_scale) * (d_now / d0)
    return min(float(max_scale), max(float(min_scale), scaled))


def compute_callout_canvas_rect(
    img_w: int,
    img_h: int,
    canvas_w: int,
    canvas_h: int,
    transform: Transform,
) -> ViewportRect:
    """Compute a callout's rendered 1:1 pixel rectangle in project canvas coordinates."""
    safe_cw = max(1, int(canvas_w))
    safe_ch = max(1, int(canvas_h))
    placement = compute_layer_placement(
        img_w,
        img_h,
        safe_cw,
        safe_ch,
        transform,
        fit_to_canvas=False,
    )
    return ViewportRect(
        x=placement.u0 * safe_cw,
        y=placement.v0 * safe_ch,
        width=placement.u_size * safe_cw,
        height=placement.v_size * safe_ch,
    )


def compute_callout_widget_rect(
    img_w: int,
    img_h: int,
    widget_w: float,
    widget_h: float,
    canvas_w: int,
    canvas_h: int,
    transform: Transform,
) -> ViewportRect:
    """Compute a callout's rendered rectangle in widget pixel coordinates."""
    canvas_rect = compute_callout_canvas_rect(img_w, img_h, canvas_w, canvas_h, transform)
    x0, y0 = canvas_to_widget(
        canvas_rect.x,
        canvas_rect.y,
        widget_w,
        widget_h,
        canvas_w,
        canvas_h,
    )
    x1, y1 = canvas_to_widget(
        canvas_rect.right,
        canvas_rect.bottom,
        widget_w,
        widget_h,
        canvas_w,
        canvas_h,
    )
    return ViewportRect(x=x0, y=y0, width=max(1.0, x1 - x0), height=max(1.0, y1 - y0))


def hit_test_callouts(
    cx: float,
    cy: float,
    project: Project,
    playhead_sec: float,
    callout_sizes: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[CanvasCallout, EvaluatedCallout, ViewportRect] | None:
    """Hit-test active callouts top-down (reverse project.callouts order) at canvas point (cx, cy)."""
    canvas_w, canvas_h = project.resolution.dimensions
    t = max(0.0, float(playhead_sec))

    for callout in reversed(project.callouts):
        state = evaluate_callout_state(callout, project, t)
        if state is None or state.opacity <= 0.0:
            continue
        img_w, img_h = (
            callout_sizes.get(callout.id, (160, 48))
            if callout_sizes is not None
            else (160, 48)
        )
        rect = compute_callout_canvas_rect(img_w, img_h, canvas_w, canvas_h, state.transform)
        if rect_contains_rotated(rect, cx, cy, state.rotation_deg):
            return callout, state, rect
    return None


def canvas_delta_to_callout_local_offset(
    start_offset_x: float,
    start_offset_y: float,
    dx_canvas: float,
    dy_canvas: float,
    attached_clip_scale: float,
    attached_clip_rotation_deg: float = 0.0,
) -> tuple[float, float]:
    """Convert a canvas-space drag delta into callout local offset relative to attached clip."""
    safe_s = max(1e-4, float(attached_clip_scale))
    lx_delta, ly_delta = rotate_point_2d(
        float(dx_canvas),
        float(dy_canvas),
        0.0,
        0.0,
        -float(attached_clip_rotation_deg),
    )
    return (
        float(start_offset_x) + lx_delta / safe_s,
        float(start_offset_y) + ly_delta / safe_s,
    )
