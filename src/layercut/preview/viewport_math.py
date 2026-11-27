"""Pure-Python preview viewport coordinate mapping, hit-testing, and center-snap math."""

from __future__ import annotations

import math
from collections.abc import Mapping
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


def _resolve_source_dimensions(
    source_path: str,
    media_dimensions: Mapping[str, tuple[int, int]] | None,
    fallback: tuple[int, int],
) -> tuple[int, int]:
    if media_dimensions:
        dims = media_dimensions.get(source_path)
        if dims is None:
            try:
                dims = media_dimensions.get(str(Path(source_path).resolve()))
            except OSError:
                dims = None
        if dims is not None and dims[0] > 0 and dims[1] > 0:
            return int(dims[0]), int(dims[1])
    return fallback


def hit_test_layers(
    cx: float,
    cy: float,
    project: Project,
    playhead_sec: float,
    media_dimensions: Mapping[str, tuple[int, int]] | None = None,
    *,
    exclude_clip_id: str | None = None,
    below_track_id: str | None = None,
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
            src_w, src_h = _resolve_source_dimensions(
                clip.source_path,
                media_dimensions,
                (canvas_w, canvas_h),
            )
            tf = evaluate_clip_transform(clip, t)
            rect = compute_clip_canvas_rect(src_w, src_h, canvas_w, canvas_h, tf)
            if rect.contains(cx, cy):
                return track, clip, rect
    return None


def hit_test_corner_handle(
    wx: float,
    wy: float,
    clip_widget_rect: ViewportRect,
    *,
    hit_radius_px: float = 8.0,
) -> CornerHandle | None:
    """Return the CornerHandle within hit_radius_px of (wx, wy), or None."""
    radius = max(1.0, float(hit_radius_px))
    best_corner: CornerHandle | None = None
    best_dist = float("inf")
    for corner, (hx, hy) in clip_widget_rect.corners().items():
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
        if rect.contains(cx, cy):
            return callout, state, rect
    return None


def canvas_delta_to_callout_local_offset(
    start_offset_x: float,
    start_offset_y: float,
    dx_canvas: float,
    dy_canvas: float,
    attached_clip_scale: float,
) -> tuple[float, float]:
    """Convert a canvas-space drag delta into callout local offset relative to attached clip scale."""
    safe_s = max(1e-4, float(attached_clip_scale))
    return (
        float(start_offset_x) + float(dx_canvas) / safe_s,
        float(start_offset_y) + float(dy_canvas) / safe_s,
    )
