"""Transparent interactive overlay above PreviewPanel for direct layer move & corner scale."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from layercut.core.editing import (
    find_callout,
    find_clip_and_track,
    upsert_callout_keyframe,
    upsert_clip_keyframe,
)
from layercut.core.media_probe import MediaInfo
from layercut.core.models import (
    CanvasCallout,
    Clip,
    EvaluatedCallout,
    Project,
    Track,
    TrackKind,
    Transform,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
    evaluate_callout_state,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    is_clip_active_at_time,
    resolve_callout_attachment,
)
from layercut.preview.callout_renderer import measure_callout_size
from layercut.preview.viewport_math import (
    ROTATION_HANDLE_STEM_PX,
    CornerHandle,
    ViewportRect,
    canvas_delta_to_callout_local_offset,
    compute_adaptive_corner_hit_radius,
    compute_callout_widget_rect,
    compute_canvas_viewport,
    compute_clip_canvas_rect,
    compute_clip_widget_rect,
    compute_corner_scale,
    compute_rotated_corners,
    compute_rotated_quad,
    compute_visible_rotation_handle_points,
    hit_test_callouts,
    hit_test_corner_handle,
    hit_test_layers,
    hit_test_rotation_handle,
    rect_contains_rotated,
    resolve_source_dimensions,
    snap_offset_to_center,
    snap_rotation_deg,
    unwrap_rotation_delta_deg,
    widget_to_canvas,
)

_HANDLE_SIZE_PX = 8.0
_ROTATION_HANDLE_RADIUS_PX = 7.0
_ROTATION_HANDLE_HIT_RADIUS_PX = 16.0
_ROTATION_CENTER_DEADZONE_PX = 10.0


def _layer_completely_covers(
    upper_rect: ViewportRect,
    upper_rot: float,
    lower_rect: ViewportRect,
    lower_rot: float,
) -> bool:
    """Return True if rotated upper_rect covers all 4 corners of rotated lower_rect."""
    if (upper_rect.width * upper_rect.height) + 1e-3 < (lower_rect.width * lower_rect.height):
        return False
    return all(
        rect_contains_rotated(upper_rect, px, py, upper_rot)
        for px, py in compute_rotated_quad(lower_rect, lower_rot)
    )


class PreviewOverlayWidget(QWidget):
    """Transparent 2D vector overlay for selecting, dropping, moving, and scaling layers/callouts."""

    clipSelected = Signal(object)
    calloutSelected = Signal(object)
    calloutDropRequested = Signal(float, float)
    trackPickRequested = Signal(float, float, float, float)
    liveTransformChanged = Signal()
    transformDragCommitted = Signal(dict, dict, object, object, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("previewOverlay")
        self.setAutoFillBackground(False)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._project: Project | None = None
        self._media_catalog: Mapping[str, MediaInfo] = {}
        self._selected_clip_id: str | None = None
        self._selected_callout_id: str | None = None
        self._callout_drop_armed: bool = False
        self._track_pick_armed: bool = False
        self._track_pick_prompt: str = "Click or drag a box around the moving subject — Esc to cancel"
        self._track_pick_dragging: bool = False
        self._track_pick_start_wpt: tuple[float, float] = (0.0, 0.0)
        self._track_pick_curr_wpt: tuple[float, float] = (0.0, 0.0)
        self._playhead_sec: float = 0.0

        self._drag_mode: str | None = None
        self._drag_clip_id: str | None = None
        self._drag_callout_id: str | None = None
        self._drag_before_dict: dict[str, Any] | None = None
        self._drag_before_sel: str | None = None
        self._start_transform: Transform | None = None
        self._start_callout_local: tuple[float, float, float, float] | None = None
        self._start_callout_world: tuple[float, float] | None = None
        self._start_canvas_pt: tuple[float, float] = (0.0, 0.0)
        self._active_corner: CornerHandle | None = None
        self._rot_accum_deg: float = 0.0
        self._rot_prev_pointer_deg: float = 0.0
        self._rot_center_canvas: tuple[float, float] = (0.0, 0.0)
        self._rot_center_widget: tuple[float, float] = (0.0, 0.0)
        self._hovered_rot_handle: bool = False
        self._active_rot_angle_deg: float | None = None
        self._active_rot_snap: bool = False
        self._alpha_sampler: Callable[[str, float, float], float | None] | None = None
        self._snap_x_active: bool = False
        self._snap_y_active: bool = False

    def set_alpha_sampler(
        self,
        sampler: Callable[[str, float, float], float | None] | None,
    ) -> None:
        """Bind a per-clip UV alpha sampler so transparent regions click through."""
        self._alpha_sampler = sampler

    def set_project(
        self,
        project: Project | None,
        media_catalog: Mapping[str, MediaInfo] | None = None,
    ) -> None:
        self._project = project
        if media_catalog is not None:
            self._media_catalog = media_catalog
        self.update()

    def set_media_catalog(self, media_catalog: Mapping[str, MediaInfo]) -> None:
        self._media_catalog = media_catalog
        self.update()

    def set_selected_clip(self, clip_id: str | None) -> None:
        changed = self._selected_clip_id != clip_id
        self._selected_clip_id = clip_id
        if clip_id is not None and self._selected_callout_id is not None:
            self._selected_callout_id = None
            changed = True
        if changed:
            self.update()

    def set_selected_callout(self, callout_id: str | None) -> None:
        changed = self._selected_callout_id != callout_id
        self._selected_callout_id = callout_id
        if callout_id is not None and self._selected_clip_id is not None:
            self._selected_clip_id = None
            changed = True
        if changed:
            self.update()

    def set_callout_drop_armed(self, armed: bool) -> None:
        flag = bool(armed)
        if self._callout_drop_armed != flag:
            self._callout_drop_armed = flag
            self.setCursor(
                Qt.CursorShape.CrossCursor
                if (self._callout_drop_armed or self._track_pick_armed)
                else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def set_track_pick_armed(self, armed: bool, *, prompt: str | None = None) -> None:
        flag = bool(armed)
        if prompt is not None and prompt.strip():
            self._track_pick_prompt = prompt.strip()
        if self._track_pick_armed != flag or not flag:
            self._track_pick_armed = flag
            if not flag:
                self._track_pick_dragging = False
            self.setCursor(
                Qt.CursorShape.CrossCursor
                if (self._callout_drop_armed or self._track_pick_armed)
                else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def set_playhead(self, seconds: float) -> None:
        clamped = max(0.0, float(seconds))
        if abs(clamped - self._playhead_sec) > 1e-9:
            self._playhead_sec = clamped
            self.update()

    def _media_dimensions(self) -> dict[str, tuple[int, int]]:
        dims: dict[str, tuple[int, int]] = {}
        for key, info in self._media_catalog.items():
            if info.width > 0 and info.height > 0:
                dims[key] = (int(info.width), int(info.height))
        return dims

    def _lookup_clip_dimensions(self, source_path: str, fallback: tuple[int, int]) -> tuple[int, int]:
        return resolve_source_dimensions(source_path, self._media_dimensions(), fallback)

    def _active_selected_layer(self) -> tuple[Track, Clip, ViewportRect] | None:
        if self._project is None or self._selected_clip_id is None:
            return None
        found = find_clip_and_track(self._project, self._selected_clip_id)
        if found is None:
            return None
        track, clip = found
        if track.kind is not TrackKind.VIDEO or not track.visible:
            return None
        t = self._playhead_sec
        if not is_clip_active_at_time(clip, t, track.clips):
            return None

        canvas_w, canvas_h = self._project.resolution.dimensions
        src_w, src_h = self._lookup_clip_dimensions(clip.source_path, (canvas_w, canvas_h))
        tf = evaluate_clip_transform(clip, t)
        rect = compute_clip_widget_rect(
            src_w,
            src_h,
            max(1, self.width()),
            max(1, self.height()),
            canvas_w,
            canvas_h,
            tf,
        )
        return track, clip, rect

    def _active_selected_clip_widget_rect(self) -> tuple[Clip, ViewportRect] | None:
        active = self._active_selected_layer()
        if active is None:
            return None
        return active[1], active[2]

    def _callout_sizes(self) -> dict[str, tuple[int, int]]:
        if self._project is None:
            return {}
        return {c.id: measure_callout_size(c) for c in self._project.callouts}

    def _active_selected_callout(self) -> tuple[CanvasCallout, EvaluatedCallout, ViewportRect] | None:
        if self._project is None or self._selected_callout_id is None:
            return None
        callout = find_callout(self._project, self._selected_callout_id)
        if callout is None:
            return None
        state = evaluate_callout_state(callout, self._project, self._playhead_sec)
        if state is None:
            return None
        canvas_w, canvas_h = self._project.resolution.dimensions
        img_w, img_h = measure_callout_size(callout)
        wrect = compute_callout_widget_rect(
            img_w,
            img_h,
            max(1, self.width()),
            max(1, self.height()),
            canvas_w,
            canvas_h,
            state.transform,
        )
        return callout, state, wrect

    def _current_selection_id(self) -> str | None:
        return self._selected_callout_id if self._selected_callout_id is not None else self._selected_clip_id

    def _apply_live_transform(self, clip: Clip, new_tf: Transform) -> None:
        if clip.keyframes and self._project is not None:
            tol = 0.5 / float(max(1, self._project.fps))
            upsert_clip_keyframe(
                clip,
                self._playhead_sec,
                new_tf,
                opacity=evaluate_clip_opacity(clip, self._playhead_sec),
                tolerance_sec=tol,
            )
        else:
            clip.transform = new_tf

    def _apply_live_callout_transform(
        self,
        callout: CanvasCallout,
        *,
        offset_x: float,
        offset_y: float,
        scale: float,
        rotation_deg: float = 0.0,
    ) -> None:
        if callout.keyframes and self._project is not None:
            tol = 0.5 / float(max(1, self._project.fps))
            upsert_callout_keyframe(
                callout,
                self._playhead_sec,
                Transform(
                    scale=scale,
                    offset_x=offset_x,
                    offset_y=offset_y,
                    rotation_deg=rotation_deg,
                ),
                opacity=evaluate_callout_local_opacity(callout, self._playhead_sec),
                tolerance_sec=tol,
            )
        else:
            callout.offset_x = offset_x
            callout.offset_y = offset_y
            callout.scale = scale
            callout.rotation_deg = rotation_deg

    def _draw_selection_box(
        self,
        painter: QPainter,
        wrect: ViewportRect,
        rotation_deg: float,
        *,
        outline_color: str,
        halo_alpha: int,
        outline_width: float,
        handle_fill: str,
        handle_border: str,
        is_rot_hovered: bool = False,
        is_rot_active: bool = False,
    ) -> None:
        quad = compute_rotated_quad(wrect, rotation_deg)
        poly = QPolygonF([QPointF(px, py) for px, py in quad])
        ww = float(max(1, self.width()))
        wh = float(max(1, self.height()))
        anchor_pt, rot_handle = compute_visible_rotation_handle_points(
            wrect,
            rotation_deg,
            ww,
            wh,
            stem_px=ROTATION_HANDLE_STEM_PX,
        )
        tc_pt = QPointF(anchor_pt[0], anchor_pt[1])
        rh_pt = QPointF(rot_handle[0], rot_handle[1])

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(15, 23, 42, halo_alpha), 3.0))
        painter.drawPolygon(poly)
        painter.drawLine(tc_pt, rh_pt)

        painter.setPen(QPen(QColor(outline_color), outline_width))
        painter.drawPolygon(poly)
        painter.drawLine(tc_pt, rh_pt)

        half = _HANDLE_SIZE_PX * 0.5
        painter.setBrush(QColor(handle_fill))
        painter.setPen(QPen(QColor(handle_border), 1.5))
        for hx, hy in compute_rotated_corners(wrect, rotation_deg).values():
            painter.drawRect(QRectF(hx - half, hy - half, _HANDLE_SIZE_PX, _HANDLE_SIZE_PX))

        knob_r = _ROTATION_HANDLE_RADIUS_PX
        if is_rot_hovered or is_rot_active:
            painter.setBrush(QColor(251, 191, 36, 65) if outline_color == "#f59e0b" else QColor(96, 165, 250, 75))
            painter.setPen(QPen(QColor("#fef08a" if is_rot_active else outline_color), 1.6))
            painter.drawEllipse(rh_pt, knob_r + 3.5, knob_r + 3.5)

        painter.setBrush(QColor("#fde047" if is_rot_active else handle_fill))
        painter.setPen(QPen(QColor(handle_border), 1.8 if (is_rot_hovered or is_rot_active) else 1.5))
        painter.drawEllipse(rh_pt, knob_r, knob_r)

        arc_rect = QRectF(rh_pt.x() - 3.6, rh_pt.y() - 3.6, 7.2, 7.2)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(handle_border), 1.4))
        painter.drawArc(arc_rect, 45 * 16, 260 * 16)

        if is_rot_active and self._active_rot_angle_deg is not None:
            hud_text = (
                f"{self._active_rot_angle_deg:.0f}° (15° snap)"
                if self._active_rot_snap
                else f"{self._active_rot_angle_deg:.1f}°"
            )
            badge_w = max(54.0, len(hud_text) * 7.2 + 12.0)
            badge_h = 20.0
            bx = min(max(6.0, rh_pt.x() - badge_w * 0.5), max(6.0, ww - badge_w - 6.0))
            by = rh_pt.y() + knob_r + 8.0
            if by + badge_h > wh - 6.0:
                by = max(6.0, rh_pt.y() - knob_r - badge_h - 8.0)
            hud_rect = QRectF(bx, by, badge_w, badge_h)
            painter.setBrush(QColor(15, 23, 42, 230))
            painter.setPen(QPen(QColor(outline_color), 1.2))
            painter.drawRoundedRect(hud_rect, 5.0, 5.0)
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
            painter.setPen(QColor("#f8fafc"))
            painter.drawText(hud_rect, Qt.AlignmentFlag.AlignCenter, hud_text)

    def _cursor_for_corner(self, corner: CornerHandle) -> Qt.CursorShape:
        if corner in (CornerHandle.TOP_LEFT, CornerHandle.BOTTOM_RIGHT):
            return Qt.CursorShape.SizeFDiagCursor
        return Qt.CursorShape.SizeBDiagCursor

    def paintEvent(self, event: Any) -> None:
        del event
        if self._project is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        canvas_w, canvas_h = self._project.resolution.dimensions
        vp = compute_canvas_viewport(max(1, self.width()), max(1, self.height()), canvas_w, canvas_h)

        if self._track_pick_armed:
            banner_w = min(max(220.0, vp.width - 20.0), 470.0)
            banner_x = vp.x + (vp.width - banner_w) * 0.5
            banner_rect = QRectF(banner_x, vp.y + 10.0, banner_w, 26.0)
            painter.setBrush(QColor(15, 23, 42, 220))
            painter.setPen(QPen(QColor("#06b6d4"), 1.3))
            painter.drawRoundedRect(banner_rect, 6.0, 6.0)
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
            painter.setPen(QColor("#ecfeff"))
            painter.drawText(
                banner_rect,
                Qt.AlignmentFlag.AlignCenter,
                self._track_pick_prompt,
            )

            if self._track_pick_dragging:
                x0, y0 = self._track_pick_start_wpt
                x1, y1 = self._track_pick_curr_wpt
                rx0, rx1 = min(x0, x1), max(x0, x1)
                ry0, ry1 = min(y0, y1), max(y0, y1)
                box_rect = QRectF(rx0, ry0, max(2.0, rx1 - rx0), max(2.0, ry1 - ry0))
                painter.setBrush(QColor(6, 182, 212, 40))
                painter.setPen(QPen(QColor("#22d3ee"), 1.8, Qt.PenStyle.DashLine))
                painter.drawRect(box_rect)
                cx_w, cy_w = box_rect.center().x(), box_rect.center().y()
                painter.setPen(QPen(QColor("#fde047"), 1.5))
                painter.drawLine(QPointF(cx_w - 6.0, cy_w), QPointF(cx_w + 6.0, cy_w))
                painter.drawLine(QPointF(cx_w, cy_w - 6.0), QPointF(cx_w, cy_w + 6.0))
            return

        if self._snap_x_active or self._snap_y_active:
            guide_pen = QPen(QColor(245, 158, 11, 210), 1.0, Qt.PenStyle.DashLine)
            painter.setPen(guide_pen)
            if self._snap_x_active:
                painter.drawLine(QPointF(vp.center_x, vp.y), QPointF(vp.center_x, vp.bottom))
            if self._snap_y_active:
                painter.drawLine(QPointF(vp.x, vp.center_y), QPointF(vp.right, vp.center_y))

        active_callout = self._active_selected_callout()
        if active_callout is not None:
            _callout, state, wrect = active_callout
            self._draw_selection_box(
                painter,
                wrect,
                state.rotation_deg,
                outline_color="#f59e0b",
                halo_alpha=200,
                outline_width=1.6,
                handle_fill="#fef3c7",
                handle_border="#d97706",
                is_rot_hovered=self._hovered_rot_handle,
                is_rot_active=self._drag_mode == "callout_rotate",
            )
            return

        active = self._active_selected_clip_widget_rect()
        if active is None:
            return

        clip, wrect = active
        clip_rot = evaluate_clip_transform(clip, self._playhead_sec).rotation_deg
        self._draw_selection_box(
            painter,
            wrect,
            clip_rot,
            outline_color="#60a5fa",
            halo_alpha=190,
            outline_width=1.5,
            handle_fill="#f8fafc",
            handle_border="#2563eb",
            is_rot_hovered=self._hovered_rot_handle,
            is_rot_active=self._drag_mode == "rotate",
        )

    def mousePressEvent(self, event: Any) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._project is None:
            super().mousePressEvent(event)
            return

        wx = float(event.position().x())
        wy = float(event.position().y())
        ww = max(1, self.width())
        wh = max(1, self.height())
        canvas_w, canvas_h = self._project.resolution.dimensions
        cx, cy = widget_to_canvas(wx, wy, ww, wh, canvas_w, canvas_h)

        if self._track_pick_armed:
            self._track_pick_dragging = True
            self._track_pick_start_wpt = (wx, wy)
            self._track_pick_curr_wpt = (wx, wy)
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.update()
            return

        if self._callout_drop_armed:
            clamped_cx = min(float(canvas_w), max(0.0, cx))
            clamped_cy = min(float(canvas_h), max(0.0, cy))
            self.calloutDropRequested.emit(
                clamped_cx - canvas_w * 0.5,
                clamped_cy - canvas_h * 0.5,
            )
            return

        wsize = (float(ww), float(wh))
        active_callout = self._active_selected_callout()
        if active_callout is not None:
            sel_callout, sel_state, sel_crect = active_callout
            local_tf = evaluate_callout_local_transform(sel_callout, self._playhead_sec)
            if hit_test_rotation_handle(
                wx,
                wy,
                sel_crect,
                sel_state.rotation_deg,
                stem_px=ROTATION_HANDLE_STEM_PX,
                hit_radius_px=_ROTATION_HANDLE_HIT_RADIUS_PX,
                widget_size=wsize,
            ):
                center_cx = canvas_w * 0.5 + sel_state.offset_x
                center_cy = canvas_h * 0.5 + sel_state.offset_y
                self._drag_mode = "callout_rotate"
                self._drag_callout_id = sel_callout.id
                self._drag_before_dict = self._project.to_dict()
                self._drag_before_sel = self._current_selection_id()
                self._start_callout_local = (
                    local_tf.offset_x,
                    local_tf.offset_y,
                    local_tf.scale,
                    local_tf.rotation_deg,
                )
                self._start_callout_world = (sel_state.offset_x, sel_state.offset_y)
                self._rot_center_canvas = (center_cx, center_cy)
                self._rot_center_widget = (sel_crect.center_x, sel_crect.center_y)
                self._rot_accum_deg = 0.0
                self._rot_prev_pointer_deg = math.degrees(
                    math.atan2(wy - sel_crect.center_y, wx - sel_crect.center_x)
                )
                self._active_rot_angle_deg = local_tf.rotation_deg
                self._active_rot_snap = False
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.update()
                return
            corner_radius = compute_adaptive_corner_hit_radius(sel_crect)
            corner = hit_test_corner_handle(
                wx,
                wy,
                sel_crect,
                rotation_deg=sel_state.rotation_deg,
                hit_radius_px=corner_radius,
            )
            if corner is not None:
                self._drag_mode = "callout_scale"
                self._active_corner = corner
                self._drag_callout_id = sel_callout.id
                self._drag_before_dict = self._project.to_dict()
                self._drag_before_sel = self._current_selection_id()
                self._start_callout_local = (
                    local_tf.offset_x,
                    local_tf.offset_y,
                    local_tf.scale,
                    local_tf.rotation_deg,
                )
                self._start_callout_world = (sel_state.offset_x, sel_state.offset_y)
                self._start_canvas_pt = (cx, cy)
                self.setCursor(self._cursor_for_corner(corner))
                return

        active_layer = self._active_selected_layer()
        if active_layer is not None:
            _sel_track, sel_clip, sel_rect = active_layer
            sel_tf = evaluate_clip_transform(sel_clip, self._playhead_sec)
            if hit_test_rotation_handle(
                wx,
                wy,
                sel_rect,
                sel_tf.rotation_deg,
                stem_px=ROTATION_HANDLE_STEM_PX,
                hit_radius_px=_ROTATION_HANDLE_HIT_RADIUS_PX,
                widget_size=wsize,
            ):
                center_cx = canvas_w * 0.5 + sel_tf.offset_x
                center_cy = canvas_h * 0.5 + sel_tf.offset_y
                self._drag_mode = "rotate"
                self._drag_clip_id = sel_clip.id
                self._drag_before_dict = self._project.to_dict()
                self._drag_before_sel = self._current_selection_id()
                self._start_transform = sel_tf
                self._rot_center_canvas = (center_cx, center_cy)
                self._rot_center_widget = (sel_rect.center_x, sel_rect.center_y)
                self._rot_accum_deg = 0.0
                self._rot_prev_pointer_deg = math.degrees(
                    math.atan2(wy - sel_rect.center_y, wx - sel_rect.center_x)
                )
                self._active_rot_angle_deg = sel_tf.rotation_deg
                self._active_rot_snap = False
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.update()
                return
            corner_radius = compute_adaptive_corner_hit_radius(sel_rect)
            corner = hit_test_corner_handle(
                wx,
                wy,
                sel_rect,
                rotation_deg=sel_tf.rotation_deg,
                hit_radius_px=corner_radius,
            )
            if corner is not None:
                self._drag_mode = "scale"
                self._active_corner = corner
                self._drag_clip_id = sel_clip.id
                self._drag_before_dict = self._project.to_dict()
                self._drag_before_sel = self._current_selection_id()
                self._start_transform = sel_tf
                self._start_canvas_pt = (cx, cy)
                self.setCursor(self._cursor_for_corner(corner))
                return

        callout_sizes = self._callout_sizes()
        callout_hit = hit_test_callouts(cx, cy, self._project, self._playhead_sec, callout_sizes)
        if active_callout is not None:
            sel_callout, sel_state, sel_crect = active_callout
            hit_higher_callout = (
                callout_hit is not None
                and self._project.callouts.index(callout_hit[0])
                > self._project.callouts.index(sel_callout)
            )
            if (
                rect_contains_rotated(sel_crect, wx, wy, sel_state.rotation_deg)
                and not hit_higher_callout
            ):
                local_tf = evaluate_callout_local_transform(sel_callout, self._playhead_sec)
                self._drag_before_dict = self._project.to_dict()
                self._drag_before_sel = self._current_selection_id()
                self._drag_callout_id = sel_callout.id
                self._drag_mode = "callout_move"
                self._start_callout_local = (
                    local_tf.offset_x,
                    local_tf.offset_y,
                    local_tf.scale,
                    local_tf.rotation_deg,
                )
                self._start_callout_world = (sel_state.offset_x, sel_state.offset_y)
                self._start_canvas_pt = (cx, cy)
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                self.update()
                return

        if callout_hit is not None:
            callout, state, _rect = callout_hit
            local_tf = evaluate_callout_local_transform(callout, self._playhead_sec)
            prev_sel = self._current_selection_id()
            self._drag_before_dict = self._project.to_dict()
            self._drag_before_sel = prev_sel
            self._drag_callout_id = callout.id
            self._drag_mode = "callout_move"
            self._start_callout_local = (
                local_tf.offset_x,
                local_tf.offset_y,
                local_tf.scale,
                local_tf.rotation_deg,
            )
            self._start_callout_world = (state.offset_x, state.offset_y)
            self._start_canvas_pt = (cx, cy)
            if self._selected_callout_id != callout.id:
                self._selected_callout_id = callout.id
                self._selected_clip_id = None
                self.calloutSelected.emit(callout.id)
            self.setCursor(Qt.CursorShape.SizeAllCursor)
            self.update()
            return

        hit = hit_test_layers(
            cx,
            cy,
            self._project,
            self._playhead_sec,
            self._media_dimensions(),
            alpha_sampler=self._alpha_sampler,
        )
        if active_layer is not None:
            sel_track, sel_clip, sel_rect = active_layer
            sel_tf = evaluate_clip_transform(sel_clip, self._playhead_sec)
            sel_rot = sel_tf.rotation_deg
            video_tracks = [
                tr for tr in self._project.tracks if tr.kind is TrackKind.VIDEO and tr.visible
            ]
            hit_higher = (
                hit is not None
                and sel_track in video_tracks
                and hit[0] in video_tracks
                and video_tracks.index(hit[0]) > video_tracks.index(sel_track)
            )
            if hit_higher and hit is not None:
                src_w, src_h = self._lookup_clip_dimensions(sel_clip.source_path, (canvas_w, canvas_h))
                sel_canvas_rect = compute_clip_canvas_rect(src_w, src_h, canvas_w, canvas_h, sel_tf)
                hit_rot = evaluate_clip_transform(hit[1], self._playhead_sec).rotation_deg
                if _layer_completely_covers(hit[2], hit_rot, sel_canvas_rect, sel_rot):
                    hit_higher = False
            # Safeguard 1: allow dragging inside the selected active clip even at 0% opacity.
            if rect_contains_rotated(sel_rect, wx, wy, sel_rot) and not hit_higher:
                self._drag_before_dict = self._project.to_dict()
                self._drag_before_sel = self._current_selection_id()
                self._drag_clip_id = sel_clip.id
                self._drag_mode = "move"
                self._start_transform = evaluate_clip_transform(sel_clip, self._playhead_sec)
                self._start_canvas_pt = (cx, cy)
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                self.update()
                return

        if hit is not None:
            _track, clip, _rect = hit
            prev_sel = self._current_selection_id()
            self._drag_before_dict = self._project.to_dict()
            self._drag_before_sel = prev_sel
            self._drag_clip_id = clip.id
            self._drag_mode = "move"
            self._start_transform = evaluate_clip_transform(clip, self._playhead_sec)
            self._start_canvas_pt = (cx, cy)
            if prev_sel != clip.id:
                self._selected_clip_id = clip.id
                self._selected_callout_id = None
                self.clipSelected.emit(clip.id)
            self.setCursor(Qt.CursorShape.SizeAllCursor)
            self.update()
            return

        if self._selected_callout_id is not None:
            self._selected_callout_id = None
            self.calloutSelected.emit(None)
            self.update()
        elif self._selected_clip_id is not None:
            self._selected_clip_id = None
            self.clipSelected.emit(None)
            self.update()

    def mouseMoveEvent(self, event: Any) -> None:
        if self._project is None:
            return

        if self._track_pick_armed:
            self.setCursor(Qt.CursorShape.CrossCursor)
            if self._track_pick_dragging:
                self._track_pick_curr_wpt = (float(event.position().x()), float(event.position().y()))
                self.update()
            return

        if self._callout_drop_armed:
            self.setCursor(Qt.CursorShape.CrossCursor)
            return

        if self._drag_mode is not None and not (event.buttons() & Qt.MouseButton.LeftButton):
            self._finish_active_drag()
            return

        wx = float(event.position().x())
        wy = float(event.position().y())
        ww = max(1, self.width())
        wh = max(1, self.height())
        wsize = (float(ww), float(wh))
        canvas_w, canvas_h = self._project.resolution.dimensions
        cx, cy = widget_to_canvas(wx, wy, ww, wh, canvas_w, canvas_h)

        if (
            self._drag_mode == "callout_move"
            and self._drag_callout_id is not None
            and self._start_callout_local is not None
            and self._start_callout_world is not None
        ):
            callout = find_callout(self._project, self._drag_callout_id)
            if callout is None:
                return
            dx_canvas = cx - self._start_canvas_pt[0]
            dy_canvas = cy - self._start_canvas_pt[1]
            raw_wx = self._start_callout_world[0] + dx_canvas
            raw_wy = self._start_callout_world[1] + dy_canvas
            vp = compute_canvas_viewport(ww, wh, canvas_w, canvas_h)
            thresh_canvas = 5.0 * (canvas_w / max(1.0, vp.width))
            disable_snap = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            sx, sy, self._snap_x_active, self._snap_y_active = snap_offset_to_center(
                raw_wx,
                raw_wy,
                threshold_px=thresh_canvas,
                disable_snap=disable_snap,
            )
            resolved = resolve_callout_attachment(callout, self._project)
            if resolved is not None:
                clip_tf = evaluate_clip_transform(resolved[1], self._playhead_sec)
                eff_dx = sx - self._start_callout_world[0]
                eff_dy = sy - self._start_callout_world[1]
                new_ox, new_oy = canvas_delta_to_callout_local_offset(
                    self._start_callout_local[0],
                    self._start_callout_local[1],
                    eff_dx,
                    eff_dy,
                    clip_tf.scale,
                    clip_tf.rotation_deg,
                )
            else:
                new_ox = sx
                new_oy = sy
            self._apply_live_callout_transform(
                callout,
                offset_x=new_ox,
                offset_y=new_oy,
                scale=self._start_callout_local[2],
                rotation_deg=self._start_callout_local[3],
            )
            self.update()
            self.liveTransformChanged.emit()
            return

        if (
            self._drag_mode == "callout_scale"
            and self._drag_callout_id is not None
            and self._start_callout_local is not None
            and self._start_callout_world is not None
        ):
            callout = find_callout(self._project, self._drag_callout_id)
            if callout is None:
                return
            center_cx = canvas_w * 0.5 + self._start_callout_world[0]
            center_cy = canvas_h * 0.5 + self._start_callout_world[1]
            new_scale = compute_corner_scale(
                cx,
                cy,
                self._start_canvas_pt[0],
                self._start_canvas_pt[1],
                center_cx,
                center_cy,
                self._start_callout_local[2],
                min_scale=0.1,
                max_scale=5.0,
            )
            self._apply_live_callout_transform(
                callout,
                offset_x=self._start_callout_local[0],
                offset_y=self._start_callout_local[1],
                scale=new_scale,
                rotation_deg=self._start_callout_local[3],
            )
            self.update()
            self.liveTransformChanged.emit()
            return

        if (
            self._drag_mode == "callout_rotate"
            and self._drag_callout_id is not None
            and self._start_callout_local is not None
        ):
            callout = find_callout(self._project, self._drag_callout_id)
            if callout is None:
                return
            center_wx, center_wy = self._rot_center_widget
            if math.hypot(wx - center_wx, wy - center_wy) >= _ROTATION_CENTER_DEADZONE_PX:
                curr_deg = math.degrees(math.atan2(wy - center_wy, wx - center_wx))
                self._rot_accum_deg += unwrap_rotation_delta_deg(self._rot_prev_pointer_deg, curr_deg)
                self._rot_prev_pointer_deg = curr_deg
            snap = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            new_rot = snap_rotation_deg(
                self._start_callout_local[3] + self._rot_accum_deg,
                step_deg=15.0,
                snap=snap,
            )
            self._active_rot_angle_deg = new_rot
            self._active_rot_snap = snap
            self._apply_live_callout_transform(
                callout,
                offset_x=self._start_callout_local[0],
                offset_y=self._start_callout_local[1],
                scale=self._start_callout_local[2],
                rotation_deg=new_rot,
            )
            self.update()
            self.liveTransformChanged.emit()
            return

        if (
            self._drag_mode == "move"
            and self._drag_clip_id is not None
            and self._start_transform is not None
        ):
            found = find_clip_and_track(self._project, self._drag_clip_id)
            if found is None:
                return
            _track, clip = found
            raw_x = self._start_transform.offset_x + (cx - self._start_canvas_pt[0])
            raw_y = self._start_transform.offset_y + (cy - self._start_canvas_pt[1])
            vp = compute_canvas_viewport(ww, wh, canvas_w, canvas_h)
            thresh_canvas = 5.0 * (canvas_w / max(1.0, vp.width))
            disable_snap = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            sx, sy, self._snap_x_active, self._snap_y_active = snap_offset_to_center(
                raw_x,
                raw_y,
                threshold_px=thresh_canvas,
                disable_snap=disable_snap,
            )
            new_tf = Transform(
                scale=self._start_transform.scale,
                offset_x=sx,
                offset_y=sy,
                rotation_deg=self._start_transform.rotation_deg,
            )
            self._apply_live_transform(clip, new_tf)
            self.update()
            self.liveTransformChanged.emit()
            return

        if (
            self._drag_mode == "scale"
            and self._drag_clip_id is not None
            and self._start_transform is not None
        ):
            found = find_clip_and_track(self._project, self._drag_clip_id)
            if found is None:
                return
            _track, clip = found
            center_cx = canvas_w * 0.5 + self._start_transform.offset_x
            center_cy = canvas_h * 0.5 + self._start_transform.offset_y
            new_scale = compute_corner_scale(
                cx,
                cy,
                self._start_canvas_pt[0],
                self._start_canvas_pt[1],
                center_cx,
                center_cy,
                self._start_transform.scale,
            )
            new_tf = Transform(
                scale=new_scale,
                offset_x=self._start_transform.offset_x,
                offset_y=self._start_transform.offset_y,
                rotation_deg=self._start_transform.rotation_deg,
            )
            self._apply_live_transform(clip, new_tf)
            self.update()
            self.liveTransformChanged.emit()
            return

        if (
            self._drag_mode == "rotate"
            and self._drag_clip_id is not None
            and self._start_transform is not None
        ):
            found = find_clip_and_track(self._project, self._drag_clip_id)
            if found is None:
                return
            _track, clip = found
            center_wx, center_wy = self._rot_center_widget
            if math.hypot(wx - center_wx, wy - center_wy) >= _ROTATION_CENTER_DEADZONE_PX:
                curr_deg = math.degrees(math.atan2(wy - center_wy, wx - center_wx))
                self._rot_accum_deg += unwrap_rotation_delta_deg(self._rot_prev_pointer_deg, curr_deg)
                self._rot_prev_pointer_deg = curr_deg
            snap = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            new_rot = snap_rotation_deg(
                self._start_transform.rotation_deg + self._rot_accum_deg,
                step_deg=15.0,
                snap=snap,
            )
            self._active_rot_angle_deg = new_rot
            self._active_rot_snap = snap
            new_tf = Transform(
                scale=self._start_transform.scale,
                offset_x=self._start_transform.offset_x,
                offset_y=self._start_transform.offset_y,
                rotation_deg=new_rot,
            )
            self._apply_live_transform(clip, new_tf)
            self.update()
            self.liveTransformChanged.emit()
            return

        def _set_rot_hover(hovered: bool) -> None:
            if self._hovered_rot_handle != hovered:
                self._hovered_rot_handle = hovered
                self.update()

        active_callout = self._active_selected_callout()
        if active_callout is not None:
            _sel_callout, sel_state, sel_crect = active_callout
            if hit_test_rotation_handle(
                wx,
                wy,
                sel_crect,
                sel_state.rotation_deg,
                stem_px=ROTATION_HANDLE_STEM_PX,
                hit_radius_px=_ROTATION_HANDLE_HIT_RADIUS_PX,
                widget_size=wsize,
            ):
                _set_rot_hover(True)
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                return
            corner_radius = compute_adaptive_corner_hit_radius(sel_crect)
            corner = hit_test_corner_handle(
                wx,
                wy,
                sel_crect,
                rotation_deg=sel_state.rotation_deg,
                hit_radius_px=corner_radius,
            )
            if corner is not None:
                _set_rot_hover(False)
                self.setCursor(self._cursor_for_corner(corner))
                return
            if rect_contains_rotated(sel_crect, wx, wy, sel_state.rotation_deg):
                _set_rot_hover(False)
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                return

        if hit_test_callouts(cx, cy, self._project, self._playhead_sec, self._callout_sizes()) is not None:
            _set_rot_hover(False)
            self.setCursor(Qt.CursorShape.SizeAllCursor)
            return

        active = self._active_selected_clip_widget_rect()
        if active is not None:
            sel_clip, sel_wrect = active
            sel_rot = evaluate_clip_transform(sel_clip, self._playhead_sec).rotation_deg
            if hit_test_rotation_handle(
                wx,
                wy,
                sel_wrect,
                sel_rot,
                stem_px=ROTATION_HANDLE_STEM_PX,
                hit_radius_px=_ROTATION_HANDLE_HIT_RADIUS_PX,
                widget_size=wsize,
            ):
                _set_rot_hover(True)
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                return
            corner_radius = compute_adaptive_corner_hit_radius(sel_wrect)
            corner = hit_test_corner_handle(
                wx,
                wy,
                sel_wrect,
                rotation_deg=sel_rot,
                hit_radius_px=corner_radius,
            )
            if corner is not None:
                _set_rot_hover(False)
                self.setCursor(self._cursor_for_corner(corner))
                return
            if rect_contains_rotated(sel_wrect, wx, wy, sel_rot):
                _set_rot_hover(False)
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                return

        _set_rot_hover(False)
        if (
            hit_test_layers(
                cx,
                cy,
                self._project,
                self._playhead_sec,
                self._media_dimensions(),
                alpha_sampler=self._alpha_sampler,
            )
            is not None
        ):
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _finish_active_drag(self) -> None:
        self._snap_x_active = False
        self._snap_y_active = False
        self._active_rot_angle_deg = None
        self._active_rot_snap = False
        if (
            self._drag_mode
            in ("move", "scale", "rotate", "callout_move", "callout_scale", "callout_rotate")
            and self._drag_before_dict is not None
            and self._project is not None
        ):
            after_dict = self._project.to_dict()
            if after_dict != self._drag_before_dict:
                desc = {
                    "move": "Move clip in preview",
                    "scale": "Scale clip in preview",
                    "rotate": "Rotate clip in preview",
                    "callout_move": "Move callout pin",
                    "callout_scale": "Scale callout pin",
                    "callout_rotate": "Rotate callout pin",
                }[self._drag_mode]
                after_sel = (
                    self._drag_callout_id
                    if self._drag_mode in ("callout_move", "callout_scale", "callout_rotate")
                    else self._drag_clip_id
                )
                self.transformDragCommitted.emit(
                    self._drag_before_dict,
                    after_dict,
                    self._drag_before_sel,
                    after_sel,
                    desc,
                )
        self._drag_mode = None
        self._drag_clip_id = None
        self._drag_callout_id = None
        self._drag_before_dict = None
        self._drag_before_sel = None
        self._start_transform = None
        self._start_callout_local = None
        self._start_callout_world = None
        self._active_corner = None
        self.update()

    def mouseReleaseEvent(self, event: Any) -> None:
        if self._track_pick_armed and self._track_pick_dragging and self._project is not None:
            wx0, wy0 = self._track_pick_start_wpt
            wx1 = float(event.position().x())
            wy1 = float(event.position().y())
            self._track_pick_dragging = False
            ww = max(1, self.width())
            wh = max(1, self.height())
            canvas_w, canvas_h = self._project.resolution.dimensions
            cx0, cy0 = widget_to_canvas(wx0, wy0, ww, wh, canvas_w, canvas_h)
            cx1, cy1 = widget_to_canvas(wx1, wy1, ww, wh, canvas_w, canvas_h)
            self.update()
            if math.hypot(wx1 - wx0, wy1 - wy0) < 6.0:
                self.trackPickRequested.emit(cx1, cy1, 0.0, 0.0)
            else:
                self.trackPickRequested.emit(
                    0.5 * (cx0 + cx1),
                    0.5 * (cy0 + cy1),
                    abs(cx1 - cx0),
                    abs(cy1 - cy0),
                )
            return

        del event
        self._finish_active_drag()
