"""Transparent interactive overlay above PreviewPanel for direct layer move & corner scale."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from layercut.core.editing import find_clip_and_track, upsert_clip_keyframe
from layercut.core.media_probe import MediaInfo
from layercut.core.models import (
    Clip,
    Project,
    Track,
    TrackKind,
    Transform,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    is_clip_active_at_time,
)
from layercut.preview.viewport_math import (
    CornerHandle,
    ViewportRect,
    compute_canvas_viewport,
    compute_clip_widget_rect,
    compute_corner_scale,
    hit_test_corner_handle,
    hit_test_layers,
    snap_offset_to_center,
    widget_to_canvas,
)

_HANDLE_SIZE_PX = 8.0


class PreviewOverlayWidget(QWidget):
    """Transparent 2D vector overlay for selecting, moving, and corner-scaling video layers."""

    clipSelected = Signal(object)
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
        self._playhead_sec: float = 0.0

        self._drag_mode: str | None = None
        self._drag_clip_id: str | None = None
        self._drag_before_dict: dict[str, Any] | None = None
        self._drag_before_sel: str | None = None
        self._start_transform: Transform | None = None
        self._start_canvas_pt: tuple[float, float] = (0.0, 0.0)
        self._active_corner: CornerHandle | None = None
        self._snap_x_active: bool = False
        self._snap_y_active: bool = False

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
        if self._selected_clip_id != clip_id:
            self._selected_clip_id = clip_id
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
        dims = self._media_dimensions()
        found = dims.get(source_path)
        if found is not None:
            return found
        return fallback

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

        if self._snap_x_active or self._snap_y_active:
            guide_pen = QPen(QColor(245, 158, 11, 210), 1.0, Qt.PenStyle.DashLine)
            painter.setPen(guide_pen)
            if self._snap_x_active:
                painter.drawLine(QPointF(vp.center_x, vp.y), QPointF(vp.center_x, vp.bottom))
            if self._snap_y_active:
                painter.drawLine(QPointF(vp.x, vp.center_y), QPointF(vp.right, vp.center_y))

        active = self._active_selected_clip_widget_rect()
        if active is None:
            return

        _clip, wrect = active
        qrect = QRectF(wrect.x, wrect.y, wrect.width, wrect.height)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(15, 23, 42, 190), 3.0))
        painter.drawRect(qrect)
        painter.setPen(QPen(QColor("#60a5fa"), 1.5))
        painter.drawRect(qrect)

        half = _HANDLE_SIZE_PX * 0.5
        painter.setBrush(QColor("#f8fafc"))
        painter.setPen(QPen(QColor("#2563eb"), 1.5))
        for hx, hy in wrect.corners().values():
            painter.drawRect(QRectF(hx - half, hy - half, _HANDLE_SIZE_PX, _HANDLE_SIZE_PX))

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

        active_layer = self._active_selected_layer()
        if active_layer is not None:
            _sel_track, sel_clip, sel_rect = active_layer
            corner = hit_test_corner_handle(wx, wy, sel_rect, hit_radius_px=8.0)
            if corner is not None:
                self._drag_mode = "scale"
                self._active_corner = corner
                self._drag_clip_id = sel_clip.id
                self._drag_before_dict = self._project.to_dict()
                self._drag_before_sel = self._selected_clip_id
                self._start_transform = evaluate_clip_transform(sel_clip, self._playhead_sec)
                self._start_canvas_pt = (cx, cy)
                self.setCursor(self._cursor_for_corner(corner))
                return

        hit = hit_test_layers(cx, cy, self._project, self._playhead_sec, self._media_dimensions())
        if active_layer is not None:
            sel_track, sel_clip, sel_rect = active_layer
            video_tracks = [
                tr for tr in self._project.tracks if tr.kind is TrackKind.VIDEO and tr.visible
            ]
            hit_higher = (
                hit is not None
                and sel_track in video_tracks
                and hit[0] in video_tracks
                and video_tracks.index(hit[0]) > video_tracks.index(sel_track)
            )
            # Safeguard 1: allow dragging inside the selected active clip even at 0% opacity.
            if sel_rect.contains(wx, wy) and not hit_higher:
                self._drag_before_dict = self._project.to_dict()
                self._drag_before_sel = self._selected_clip_id
                self._drag_clip_id = sel_clip.id
                self._drag_mode = "move"
                self._start_transform = evaluate_clip_transform(sel_clip, self._playhead_sec)
                self._start_canvas_pt = (cx, cy)
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                self.update()
                return

        if hit is not None:
            _track, clip, _rect = hit
            prev_sel = self._selected_clip_id
            self._drag_before_dict = self._project.to_dict()
            self._drag_before_sel = prev_sel
            self._drag_clip_id = clip.id
            self._drag_mode = "move"
            self._start_transform = evaluate_clip_transform(clip, self._playhead_sec)
            self._start_canvas_pt = (cx, cy)
            if prev_sel != clip.id:
                self._selected_clip_id = clip.id
                self.clipSelected.emit(clip.id)
            self.setCursor(Qt.CursorShape.SizeAllCursor)
            self.update()
            return

        if self._selected_clip_id is not None:
            self._selected_clip_id = None
            self.clipSelected.emit(None)
            self.update()

    def mouseMoveEvent(self, event: Any) -> None:
        if self._project is None:
            return

        wx = float(event.position().x())
        wy = float(event.position().y())
        ww = max(1, self.width())
        wh = max(1, self.height())
        canvas_w, canvas_h = self._project.resolution.dimensions
        cx, cy = widget_to_canvas(wx, wy, ww, wh, canvas_w, canvas_h)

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
            thresh_canvas = 8.0 * (canvas_w / max(1.0, vp.width))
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
            )
            self._apply_live_transform(clip, new_tf)
            self.update()
            self.liveTransformChanged.emit()
            return

        active = self._active_selected_clip_widget_rect()
        if active is not None:
            corner = hit_test_corner_handle(wx, wy, active[1], hit_radius_px=8.0)
            if corner is not None:
                self.setCursor(self._cursor_for_corner(corner))
                return
            if active[1].contains(wx, wy):
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                return

        if hit_test_layers(cx, cy, self._project, self._playhead_sec, self._media_dimensions()) is not None:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: Any) -> None:
        del event
        self._snap_x_active = False
        self._snap_y_active = False
        if (
            self._drag_mode in ("move", "scale")
            and self._drag_before_dict is not None
            and self._project is not None
        ):
            after_dict = self._project.to_dict()
            if after_dict != self._drag_before_dict:
                desc = "Move clip in preview" if self._drag_mode == "move" else "Scale clip in preview"
                self.transformDragCommitted.emit(
                    self._drag_before_dict,
                    after_dict,
                    self._drag_before_sel,
                    self._drag_clip_id,
                    desc,
                )
        self._drag_mode = None
        self._drag_clip_id = None
        self._drag_before_dict = None
        self._drag_before_sel = None
        self._start_transform = None
        self._active_corner = None
        self.update()
