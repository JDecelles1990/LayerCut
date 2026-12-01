"""Custom multi-track timeline widget routing 100% of time/px math through TimelineScale."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSignalBlocker, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollBar,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from layercut.core.editing import (
    add_clip_to_track,
    add_marker,
    clamp_clip_move,
    clone_callout,
    copy_track_clips,
    delete_callout,
    delete_clip,
    delete_marker,
    duplicate_callout,
    duplicate_clip,
    duplicate_track_to_next_free,
    find_adjacent_marker,
    find_callout,
    find_clip_and_track,
    find_marker,
    is_media_compatible_with_track,
    move_callout,
    move_clip,
    move_marker,
    paste_clip_to_track,
    paste_track_clips,
    remove_callout_keyframe_at,
    remove_clip_keyframe_at,
    split_clip_at_playhead,
    trim_callout_left,
    trim_callout_right,
    trim_clip_left,
    trim_clip_right,
    update_marker,
    upsert_callout_keyframe,
    upsert_clip_keyframe,
)
from layercut.core.media_probe import IMAGE_EXTENSIONS, MediaInfo
from layercut.core.models import (
    BlendMode,
    CanvasCallout,
    Clip,
    Project,
    TimelineMarker,
    Track,
    TrackKind,
    TransformKeyframe,
    clip_source_span,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
    evaluate_callout_text_color,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    is_callout_active_at_time,
    is_clip_active_at_time,
)
from layercut.preview.waveform import WaveformCache, WaveformPeaks
from layercut.ui.media_bin import MIME_LAYERCUT_MEDIA
from layercut.ui.theme import format_timecode
from layercut.ui.timeline_scale import TimelineScale

RULER_HEIGHT_PX = 28
CALLOUT_LANE_HEIGHT_PX = 32
TRACK_HEIGHT_PX = 46
TRACK_GAP_PX = 2
EDGE_TRIM_HANDLE_PX = 6
MARKER_COLOR_PRESETS: tuple[tuple[str, str], ...] = (
    ("Amber", "#f59e0b"),
    ("Red", "#ef4444"),
    ("Blue", "#3b82f6"),
    ("Emerald", "#10b981"),
    ("Purple", "#a855f7"),
    ("Cyan", "#06b6d4"),
)


class _MarkerEditDialog(QDialog):
    """Compact modal dialog for editing or deleting a timeline ruler marker."""

    def __init__(self, marker: TimelineMarker, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edit Marker @ {marker.time_sec:.2f}s")
        self.delete_requested = False

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self._label_edit = QLineEdit(marker.label)
        self._label_edit.setPlaceholderText("Optional marker label")
        form.addRow("Label", self._label_edit)

        self._color_combo = QComboBox()
        for name, hex_color in MARKER_COLOR_PRESETS:
            self._color_combo.addItem(name, hex_color)
        idx = self._color_combo.findData(marker.color)
        if idx >= 0:
            self._color_combo.setCurrentIndex(idx)
        form.addRow("Color", self._color_combo)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        delete_btn = buttons.addButton("Delete", QDialogButtonBox.ButtonRole.DestructiveRole)
        delete_btn.clicked.connect(self._on_delete_clicked)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_delete_clicked(self) -> None:
        self.delete_requested = True
        self.accept()

    @property
    def label_text(self) -> str:
        return self._label_edit.text().strip()

    @property
    def color_hex(self) -> str:
        raw = self._color_combo.currentData()
        return str(raw) if isinstance(raw, str) and raw else "#f59e0b"


class _WaveformSignals(QObject):
    ready = Signal(str)


class _WaveformRunnable(QRunnable):
    """Background QRunnable extracting downsampled mono waveform peaks off the UI thread."""

    def __init__(
        self,
        cache: WaveformCache,
        source_path: str,
        resolved_key: str,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._cache = cache
        self._source_path = source_path
        self._resolved_key = resolved_key
        self._cancel_event = cancel_event
        self.signals = _WaveformSignals()

    def run(self) -> None:
        if self._cancel_event.is_set():
            return
        self._cache.get_or_extract(self._source_path, cancel_event=self._cancel_event)
        if not self._cancel_event.is_set():
            self.signals.ready.emit(self._resolved_key)


class _TimelineCanvas(QWidget):
    """Painted multi-track canvas delegating all pixel/time math to TimelineScale."""

    def __init__(self, scale: TimelineScale, owner: TimelineWidget) -> None:
        super().__init__(owner)
        self._scale = scale
        self._owner = owner
        self.setMouseTracking(True)
        self.setAcceptDrops(True)

        self._drag_mode: str | None = None
        self._drag_clip_id: str | None = None
        self._drag_callout_id: str | None = None
        self._drag_marker_id: str | None = None
        self._drag_before_dict: dict[str, Any] | None = None
        self._drag_grab_offset_sec: float = 0.0
        self._press_pos = QPointF(0.0, 0.0)
        self._did_exceed_click_slop: bool = False
        self._drop_preview_rect: QRectF | None = None
        self._drop_preview_valid: bool = False
        self._scroll_y_px: float = 0.0

    def set_scroll_y(self, y_px: float) -> None:
        self._scroll_y_px = max(0.0, float(y_px))
        self.update()

    def _visual_tracks(self) -> list[Track]:
        project = self._owner.project
        if project is None:
            return []
        videos = [t for t in project.tracks if t.kind is TrackKind.VIDEO]
        audios = [t for t in project.tracks if t.kind is TrackKind.AUDIO]
        return list(reversed(videos)) + audios

    def _callout_lane_y_bounds(self) -> tuple[float, float]:
        top = float(RULER_HEIGHT_PX) - self._scroll_y_px
        return top, top + CALLOUT_LANE_HEIGHT_PX

    def _track_y_bounds(self, visual_index: int) -> tuple[float, float]:
        tracks_start = float(RULER_HEIGHT_PX + CALLOUT_LANE_HEIGHT_PX + TRACK_GAP_PX)
        top = tracks_start + float(visual_index * (TRACK_HEIGHT_PX + TRACK_GAP_PX)) - self._scroll_y_px
        return top, top + TRACK_HEIGHT_PX

    def _track_at_y(self, y_px: float) -> Track | None:
        if y_px < RULER_HEIGHT_PX:
            return None
        tracks_start = float(RULER_HEIGHT_PX + CALLOUT_LANE_HEIGHT_PX + TRACK_GAP_PX)
        rel_y = y_px + self._scroll_y_px - tracks_start
        if rel_y < 0.0:
            return None
        idx = int(rel_y // (TRACK_HEIGHT_PX + TRACK_GAP_PX))
        tracks = self._visual_tracks()
        if 0 <= idx < len(tracks):
            return tracks[idx]
        return None

    def _callout_rect(self, callout: CanvasCallout, top: float) -> QRectF:
        x0 = self._scale.time_to_x(callout.timeline_start)
        x1 = self._scale.time_to_x(callout.timeline_end)
        return QRectF(x0, top + 4.0, max(6.0, x1 - x0), CALLOUT_LANE_HEIGHT_PX - 8.0)

    def _hit_test_callout(self, x_px: float, y_px: float) -> tuple[CanvasCallout, str] | None:
        if x_px < self._scale.header_width_px or y_px < RULER_HEIGHT_PX:
            return None
        project = self._owner.project
        if project is None:
            return None
        top, bottom = self._callout_lane_y_bounds()
        if not (top <= y_px <= bottom):
            return None
        for callout in reversed(project.callouts):
            rect = self._callout_rect(callout, top)
            if rect.contains(x_px, y_px):
                if x_px - rect.left() <= EDGE_TRIM_HANDLE_PX and rect.width() > 14.0:
                    return callout, "trim_callout_left"
                if rect.right() - x_px <= EDGE_TRIM_HANDLE_PX and rect.width() > 14.0:
                    return callout, "trim_callout_right"
                return callout, "move_callout"
        return None

    def _header_toggle_rects(self, top: float) -> tuple[QRectF, QRectF]:
        vis_rect = QRectF(self._scale.header_width_px - 56.0, top + 11.0, 22.0, 22.0)
        mute_rect = QRectF(self._scale.header_width_px - 28.0, top + 11.0, 22.0, 22.0)
        return vis_rect, mute_rect

    def _clip_rect(self, clip: Clip, top: float) -> QRectF:
        x0 = self._scale.time_to_x(clip.timeline_start)
        x1 = self._scale.time_to_x(clip.timeline_end)
        return QRectF(x0, top + 4.0, max(4.0, x1 - x0), TRACK_HEIGHT_PX - 8.0)

    def _hit_test_clip(self, x_px: float, y_px: float) -> tuple[Track, Clip, str] | None:
        if x_px < self._scale.header_width_px or y_px < RULER_HEIGHT_PX:
            return None
        for idx, track in enumerate(self._visual_tracks()):
            top, bottom = self._track_y_bounds(idx)
            if not (top <= y_px <= bottom):
                continue
            for clip in track.clips:
                rect = self._clip_rect(clip, top)
                if rect.contains(x_px, y_px):
                    if x_px - rect.left() <= EDGE_TRIM_HANDLE_PX and rect.width() > 14.0:
                        return track, clip, "trim_left"
                    if rect.right() - x_px <= EDGE_TRIM_HANDLE_PX and rect.width() > 14.0:
                        return track, clip, "trim_right"
                    return track, clip, "move"
        return None

    def _hit_test_track_header(self, x_px: float, y_px: float) -> tuple[int, Track] | None:
        if x_px < 0.0 or x_px >= self._scale.header_width_px or y_px < RULER_HEIGHT_PX:
            return None
        track = self._track_at_y(y_px)
        project = self._owner.project
        if track is None or project is None:
            return None
        try:
            return project.tracks.index(track), track
        except ValueError:
            return None

    def _snap_targets(
        self,
        *,
        exclude_clip_id: str | None = None,
        exclude_marker_id: str | None = None,
        exclude_callout_id: str | None = None,
        include_playhead: bool = True,
    ) -> list[float]:
        return self._scale.project_snap_targets(
            self._owner.project,
            playhead_sec=(self._owner.playhead_seconds if include_playhead else None),
            exclude_clip_id=exclude_clip_id,
            exclude_marker_id=exclude_marker_id,
            exclude_callout_id=exclude_callout_id,
        )

    def _hit_test_marker(self, x_px: float, y_px: float) -> TimelineMarker | None:
        if x_px < self._scale.header_width_px or y_px < 0.0 or y_px > RULER_HEIGHT_PX:
            return None
        project = self._owner.project
        if project is None:
            return None
        w = float(self.width())
        for marker in reversed(project.markers):
            if marker.kind == "beat":
                continue
            mx = self._scale.time_to_x(marker.time_sec)
            dx = x_px - mx
            if mx + 16.0 > w:
                if -16.0 <= dx <= 6.0:
                    return marker
            elif -6.0 <= dx <= 16.0:
                return marker
        for marker in reversed(project.markers):
            if marker.kind != "beat":
                continue
            mx = self._scale.time_to_x(marker.time_sec)
            if abs(x_px - mx) <= 6.0:
                return marker
        return None

    def _diamond_center(
        self,
        clip: Clip,
        rect: QRectF,
        kf: TransformKeyframe,
    ) -> tuple[float, float]:
        raw_x = self._scale.time_to_x(clip.timeline_start + kf.time_offset)
        if rect.width() >= 16.0:
            kx = max(rect.left() + 6.5, min(rect.right() - 6.5, raw_x))
        else:
            kx = max(rect.left() + 2.0, min(rect.right() - 2.0, raw_x))
        ky = rect.bottom() - 8.0
        return kx, ky

    def _hit_test_clip_diamond(
        self,
        x_px: float,
        y_px: float,
    ) -> tuple[Track, Clip, TransformKeyframe, float] | None:
        if x_px < self._scale.header_width_px or y_px < RULER_HEIGHT_PX:
            return None
        for idx, track in enumerate(self._visual_tracks()):
            if track.kind is not TrackKind.VIDEO:
                continue
            top, bottom = self._track_y_bounds(idx)
            if not (top <= y_px <= bottom):
                continue
            for clip in track.clips:
                if not clip.keyframes:
                    continue
                rect = self._clip_rect(clip, top)
                if not rect.adjusted(-4.0, 0.0, 4.0, 0.0).contains(x_px, y_px):
                    continue
                best: tuple[Track, Clip, TransformKeyframe, float] | None = None
                best_dist = float("inf")
                for kf in clip.keyframes:
                    kx, ky = self._diamond_center(clip, rect, kf)
                    dx = abs(x_px - kx)
                    dy = abs(y_px - ky)
                    if dx <= 8.5 and dy <= 9.0:
                        dist = dx + dy
                        if dist < best_dist:
                            best_dist = dist
                            best = (track, clip, kf, clip.timeline_start + kf.time_offset)
                if best is not None:
                    return best
        return None

    def _hit_test_clip_keyframe(self, clip: Clip, x_px: float) -> float | None:
        best_t: float | None = None
        best_dist = float("inf")
        for kf in clip.keyframes:
            t_kf = clip.timeline_start + kf.time_offset
            dist = abs(x_px - self._scale.time_to_x(t_kf))
            if dist <= 8.0 and dist < best_dist:
                best_dist = dist
                best_t = t_kf
        return best_t

    def _callout_diamond_center(
        self,
        callout: CanvasCallout,
        rect: QRectF,
        kf: TransformKeyframe,
    ) -> tuple[float, float]:
        raw_x = self._scale.time_to_x(callout.timeline_start + kf.time_offset)
        if rect.width() >= 14.0:
            kx = max(rect.left() + 5.5, min(rect.right() - 5.5, raw_x))
        else:
            kx = max(rect.left() + 2.0, min(rect.right() - 2.0, raw_x))
        ky = rect.bottom() - 5.5
        return kx, ky

    def _hit_test_callout_diamond(
        self,
        x_px: float,
        y_px: float,
    ) -> tuple[CanvasCallout, TransformKeyframe, float] | None:
        if x_px < self._scale.header_width_px or y_px < RULER_HEIGHT_PX:
            return None
        project = self._owner.project
        if project is None or not project.callouts:
            return None
        top, bottom = self._callout_lane_y_bounds()
        if not (top <= y_px <= bottom):
            return None
        for callout in reversed(project.callouts):
            if not callout.keyframes:
                continue
            rect = self._callout_rect(callout, top)
            if not rect.adjusted(-4.0, 0.0, 4.0, 0.0).contains(x_px, y_px):
                continue
            best: tuple[CanvasCallout, TransformKeyframe, float] | None = None
            best_dist = float("inf")
            for kf in callout.keyframes:
                kx, ky = self._callout_diamond_center(callout, rect, kf)
                dx = abs(x_px - kx)
                dy = abs(y_px - ky)
                if dx <= 7.5 and dy <= 7.5:
                    dist = dx + dy
                    if dist < best_dist:
                        best_dist = dist
                        best = (callout, kf, callout.timeline_start + kf.time_offset)
            if best is not None:
                return best
        return None

    def _hit_test_callout_keyframe(self, callout: CanvasCallout, x_px: float) -> float | None:
        best_t: float | None = None
        best_dist = float("inf")
        for kf in callout.keyframes:
            t_kf = callout.timeline_start + kf.time_offset
            dist = abs(x_px - self._scale.time_to_x(t_kf))
            if dist <= 7.5 and dist < best_dist:
                best_dist = dist
                best_t = t_kf
        return best_t

    def _media_flags(self, source_path: str) -> tuple[bool, float | None]:
        info = self._owner.lookup_media(source_path)
        if info is not None:
            return info.is_image, (None if info.is_image else info.duration)
        is_img = Path(source_path).suffix.lower() in IMAGE_EXTENSIONS
        return is_img, None

    def _minimum_clip_duration(self) -> float:
        project = self._owner.project
        fps = project.fps if project is not None else 30
        return 1.0 / float(max(1, fps))

    def paintEvent(self, event: Any) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        header_w = self._scale.header_width_px

        painter.fillRect(self.rect(), QColor("#12141a"))
        painter.fillRect(QRectF(0.0, 0.0, header_w, h), QColor("#181b22"))
        painter.fillRect(QRectF(header_w, 0.0, max(0.0, w - header_w), RULER_HEIGHT_PX), QColor("#161920"))

        # Ruler ticks & labels
        painter.setPen(QPen(QColor("#334155"), 1.0))
        painter.drawLine(int(header_w), RULER_HEIGHT_PX, int(w), RULER_HEIGHT_PX)
        small_font = QFont("Cascadia Mono", 8)
        painter.setFont(small_font)
        for t_sec, x_px, is_major in self._scale.ruler_ticks(w):
            tick_h = 12.0 if is_major else 6.0
            painter.setPen(QPen(QColor("#64748b" if is_major else "#334155"), 1.0))
            painter.drawLine(int(round(x_px)), int(RULER_HEIGHT_PX - tick_h), int(round(x_px)), RULER_HEIGHT_PX)
            if is_major:
                painter.setPen(QColor("#94a3b8"))
                painter.drawText(int(round(x_px)) + 4, 13, f"{t_sec:.1f}s")

        # Track lanes, Callouts lane, headers, and clips (clipped below the sticky ruler)
        painter.save()
        painter.setClipRect(QRectF(0.0, float(RULER_HEIGHT_PX), w, max(0.0, h - float(RULER_HEIGHT_PX))))
        tracks = self._visual_tracks()
        selected_id = self._owner.selected_clip_id
        selected_callout_id = self._owner.selected_callout_id
        project = self._owner.project
        pin_tol = 0.5 / float(max(1, project.fps if project is not None else 30))

        # Compact Callouts lane above V4
        ctop, cbot = self._callout_lane_y_bounds()
        if cbot >= float(RULER_HEIGHT_PX) and ctop <= h:
            painter.fillRect(QRectF(header_w, ctop, max(0.0, w - header_w), CALLOUT_LANE_HEIGHT_PX), QColor("#171923"))
            painter.setPen(QPen(QColor("#262b38"), 1.0))
            painter.drawLine(0, int(cbot), int(w), int(cbot))

            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
            painter.setPen(QColor("#fbbf24"))
            callout_count = len(project.callouts) if project is not None else 0
            header_lbl = f"Text & Callouts ({callout_count})" if callout_count else "Text & Callouts"
            elided_hdr = painter.fontMetrics().elidedText(
                header_lbl,
                Qt.TextElideMode.ElideRight,
                max(24, int(header_w - 16)),
            )
            painter.drawText(12, int(ctop + 20), elided_hdr)

            if project is not None and project.callouts:
                c_clip_top = max(float(RULER_HEIGHT_PX), ctop)
                c_clip_h = max(0.0, min(h, cbot) - c_clip_top)
                if c_clip_h > 0.0:
                    painter.save()
                    painter.setClipRect(QRectF(header_w, c_clip_top, max(0.0, w - header_w), c_clip_h))
                    for callout in project.callouts:
                        crect = self._callout_rect(callout, ctop)
                        if crect.right() < header_w or crect.left() > w:
                            continue
                        is_sel = callout.id == selected_callout_id
                        base_col = QColor(callout.color)
                        if not base_col.isValid():
                            base_col = QColor("#f59e0b")
                        fill = QColor(base_col.red(), base_col.green(), base_col.blue(), 175 if is_sel else 125)
                        border = QColor("#fef3c7") if is_sel else base_col.lighter(120)
                        painter.setBrush(fill)
                        painter.setPen(QPen(border, 2.0 if is_sel else 1.0))
                        painter.drawRoundedRect(crect, 4.0, 4.0)

                        if is_sel and crect.width() > 16.0:
                            painter.setPen(QPen(QColor("#fef3c7"), 1.5))
                            painter.drawLine(int(crect.left() + 3), int(crect.top() + 5), int(crect.left() + 3), int(crect.bottom() - 5))
                            painter.drawLine(int(crect.right() - 3), int(crect.top() + 5), int(crect.right() - 3), int(crect.bottom() - 5))

                        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
                        painter.setPen(QColor("#ffffff"))
                        prefix = "📎 " if callout.attached_clip_id else ("T " if callout.style.is_text else "📍 ")
                        compact_text = " ".join(callout.text.split())
                        ctext_rect = (
                            crect.adjusted(6.0, 1.0, -6.0, -7.0)
                            if callout.keyframes
                            else crect.adjusted(6.0, 0.0, -6.0, 0.0)
                        )
                        painter.drawText(
                            ctext_rect,
                            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                            f"{prefix}{compact_text}",
                        )

                        if callout.keyframes:
                            for kf in callout.keyframes:
                                kx, ky = self._callout_diamond_center(callout, crect, kf)
                                if kx < header_w - 6.0 or kx > w + 6.0:
                                    continue
                                on_pin = (
                                    abs((callout.timeline_start + kf.time_offset) - self._owner.playhead_seconds)
                                    <= pin_tol
                                )
                                radius = 5.0 if on_pin else 4.3
                                painter.setBrush(QColor("#fde047") if on_pin else QColor("#fbbf24"))
                                painter.setPen(QPen(QColor("#0f172a"), 1.5))
                                diamond = QPolygonF(
                                    [
                                        QPointF(kx, ky - radius),
                                        QPointF(kx + radius, ky),
                                        QPointF(kx, ky + radius),
                                        QPointF(kx - radius, ky),
                                    ]
                                )
                                painter.drawPolygon(diamond)
                    painter.restore()
        for idx, track in enumerate(tracks):
            top, bottom = self._track_y_bounds(idx)
            if bottom < float(RULER_HEIGHT_PX) or top > h:
                continue
            lane_bg = QColor("#151820") if idx % 2 == 0 else QColor("#13161d")
            painter.fillRect(QRectF(header_w, top, max(0.0, w - header_w), TRACK_HEIGHT_PX), lane_bg)
            painter.setPen(QPen(QColor("#222733"), 1.0))
            painter.drawLine(0, int(bottom), int(w), int(bottom))

            # Header label & toggles
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
            kind_color = QColor("#60a5fa") if track.kind is TrackKind.VIDEO else QColor("#34d399")
            painter.setPen(kind_color)
            painter.drawText(12, int(top + 28), track.name)

            vis_rect, mute_rect = self._header_toggle_rects(top)
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            if track.kind is TrackKind.VIDEO:
                painter.setBrush(QColor("#1d4ed8" if track.visible else "#272c37"))
                painter.setPen(QPen(QColor("#3b82f6" if track.visible else "#3a4150"), 1.0))
                painter.drawRoundedRect(vis_rect, 4.0, 4.0)
                painter.setPen(QColor("#f8fafc" if track.visible else "#64748b"))
                painter.drawText(vis_rect, Qt.AlignmentFlag.AlignCenter, "V")

            painter.setBrush(QColor("#b91c1c" if track.muted else "#272c37"))
            painter.setPen(QPen(QColor("#ef4444" if track.muted else "#3a4150"), 1.0))
            painter.drawRoundedRect(mute_rect, 4.0, 4.0)
            painter.setPen(QColor("#f8fafc" if track.muted else "#94a3b8"))
            painter.drawText(mute_rect, Qt.AlignmentFlag.AlignCenter, "M")

            # Clips on this track
            clip_top = max(float(RULER_HEIGHT_PX), top)
            clip_h = max(0.0, min(h, bottom) - clip_top)
            if clip_h <= 0.0:
                continue
            painter.save()
            painter.setClipRect(QRectF(header_w, clip_top, max(0.0, w - header_w), clip_h))
            for clip in track.clips:
                rect = self._clip_rect(clip, top)
                if rect.right() < header_w or rect.left() > w:
                    continue
                is_selected = clip.id == selected_id
                if track.kind is TrackKind.VIDEO:
                    fill = QColor("#24436b") if track.visible else QColor("#1f2530")
                    border = QColor("#60a5fa" if is_selected else "#3b6ba5")
                else:
                    fill = QColor("#1c4d40") if not track.muted else QColor("#1d2b28")
                    border = QColor("#34d399" if is_selected else "#2c7a64")

                if is_selected:
                    fill = fill.lighter(120)

                painter.setBrush(fill)
                painter.setPen(QPen(border, 2.0 if is_selected else 1.0))
                painter.drawRoundedRect(rect, 4.0, 4.0)

                # Subtle downsampled audio waveform strip (respecting trim/split source_in)
                wants_waveform = (track.kind is TrackKind.AUDIO) or (
                    track.kind is TrackKind.VIDEO
                    and clip.has_audio
                    and not self._media_flags(clip.source_path)[0]
                )
                if wants_waveform and rect.width() >= 6.0 and clip.duration > 0.0:
                    wf = self._owner.request_waveform(clip.source_path)
                    if wf is not None and wf.peaks.size > 0:
                        vis_x0 = max(rect.left() + 2.0, header_w)
                        vis_x1 = min(rect.right() - 2.0, w)
                        if vis_x1 > vis_x0:
                            inner_left = rect.left() + 2.0
                            inner_w = max(1.0, rect.width() - 4.0)
                            frac0 = max(0.0, min(1.0, (vis_x0 - inner_left) / inner_w))
                            frac1 = max(frac0, min(1.0, (vis_x1 - inner_left) / inner_w))
                            span = clip_source_span(clip, is_image=False)
                            if clip.reversed:
                                vis_in = clip.source_in + (1.0 - frac1) * span
                            else:
                                vis_in = clip.source_in + frac0 * span
                            vis_dur = max(1e-6, (frac1 - frac0) * clip.duration)
                            span_px = vis_x1 - vis_x0
                            cols = max(1, int(math.ceil(span_px / 2.0)))
                            env = wf.slice_for_clip(
                                vis_in,
                                vis_dur,
                                cols,
                                speed=clip.speed,
                                reversed=clip.reversed,
                            )
                            gain = min(1.5, max(0.0, clip.volume))
                            is_muted = clip.muted or track.muted
                            if is_muted:
                                wf_color = QColor(148, 163, 184, 55)
                            elif track.kind is TrackKind.AUDIO:
                                wf_color = QColor(110, 231, 183, 105)
                            else:
                                wf_color = QColor(147, 197, 253, 95)
                            painter.setPen(QPen(wf_color, 1.0))
                            step_x = span_px / float(cols)
                            if track.kind is TrackKind.AUDIO:
                                mid_y = rect.center().y()
                                max_half_h = max(2.0, (rect.height() - 6.0) * 0.45)
                                for i in range(cols):
                                    amp = min(1.0, float(env[i]) * gain)
                                    hh = max(1.0, amp * max_half_h)
                                    cx = vis_x0 + (i + 0.5) * step_x
                                    painter.drawLine(QPointF(cx, mid_y - hh), QPointF(cx, mid_y + hh))
                            else:
                                base_y = rect.bottom() - 2.0
                                max_h = max(2.0, rect.height() * 0.38)
                                for i in range(cols):
                                    amp = min(1.0, float(env[i]) * gain)
                                    bh = max(1.0, amp * max_h)
                                    cx = vis_x0 + (i + 0.5) * step_x
                                    painter.drawLine(QPointF(cx, base_y - bh), QPointF(cx, base_y))

                # Trim grip accents on selected clip
                if is_selected and rect.width() > 16.0:
                    painter.setPen(QPen(QColor("#e2e8f0"), 1.5))
                    painter.drawLine(int(rect.left() + 3), int(rect.top() + 8), int(rect.left() + 3), int(rect.bottom() - 8))
                    painter.drawLine(int(rect.right() - 3), int(rect.top() + 8), int(rect.right() - 3), int(rect.bottom() - 8))

                # Clip name label (shifted slightly upward when animation pin diamonds are present)
                label = Path(clip.source_path).name
                if track.kind is TrackKind.VIDEO and clip.blend_mode is not BlendMode.NORMAL:
                    label = f"{label} [{clip.blend_mode.value}]"
                if clip.reversed:
                    label = f"{label} [REV]"
                if abs(clip.speed - 1.0) > 1e-4:
                    label = f"{label} [{clip.speed:g}x]"
                if clip.muted or track.muted:
                    label = f"{label} (Muted)"
                painter.setFont(QFont("Segoe UI", 8))
                painter.setPen(QColor("#f1f5f9"))
                text_rect = (
                    rect.adjusted(7.0, 2.0, -7.0, -10.0)
                    if (track.kind is TrackKind.VIDEO and clip.keyframes)
                    else rect.adjusted(7.0, 0.0, -7.0, 0.0)
                )
                painter.drawText(
                    text_rect,
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    label,
                )

                # Prominent gold animation keyframe diamonds along lower strip of video clips
                if track.kind is TrackKind.VIDEO and clip.keyframes:
                    for kf in clip.keyframes:
                        kx, ky = self._diamond_center(clip, rect, kf)
                        if kx < header_w - 6.0 or kx > w + 6.0:
                            continue
                        on_pin = abs((clip.timeline_start + kf.time_offset) - self._owner.playhead_seconds) <= pin_tol
                        radius = 6.5 if on_pin else 5.8
                        painter.setBrush(QColor("#fde047") if on_pin else QColor("#fbbf24"))
                        painter.setPen(QPen(QColor("#0f172a"), 1.8))
                        diamond = QPolygonF(
                            [
                                QPointF(kx, ky - radius),
                                QPointF(kx + radius, ky),
                                QPointF(kx, ky + radius),
                                QPointF(kx - radius, ky),
                            ]
                        )
                        painter.drawPolygon(diamond)
                        if on_pin:
                            painter.setBrush(QColor("#fef9c3"))
                            painter.setPen(Qt.PenStyle.NoPen)
                            inner = QPolygonF(
                                [
                                    QPointF(kx, ky - 2.3),
                                    QPointF(kx + 2.3, ky),
                                    QPointF(kx, ky + 2.3),
                                    QPointF(kx - 2.3, ky),
                                ]
                            )
                            painter.drawPolygon(inner)
            painter.restore()
        painter.restore()

        if self._drop_preview_rect is not None:
            painter.save()
            painter.setClipRect(QRectF(header_w, RULER_HEIGHT_PX, max(0.0, w - header_w), h))
            color = QColor("#3b82f6") if self._drop_preview_valid else QColor("#ef4444")
            fill = QColor(color.red(), color.green(), color.blue(), 60)
            painter.setBrush(fill)
            painter.setPen(QPen(color, 1.5, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(self._drop_preview_rect, 4.0, 4.0)
            painter.restore()

        # Ruler marker vertical guide lines (drawn beneath playhead)
        if project is not None and project.markers:
            painter.save()
            painter.setClipRect(QRectF(header_w, float(RULER_HEIGHT_PX), max(0.0, w - header_w), max(0.0, h - float(RULER_HEIGHT_PX))))
            for marker in project.markers:
                mx = self._scale.time_to_x(marker.time_sec)
                if mx < header_w - 2.0 or mx > w + 2.0:
                    continue
                default_col = "#ec4899" if marker.kind == "beat" else "#f59e0b"
                m_color = QColor(marker.color)
                if not m_color.isValid():
                    m_color = QColor(default_col)
                alpha = 75 if marker.kind == "beat" else 110
                guide_color = QColor(m_color.red(), m_color.green(), m_color.blue(), alpha)
                painter.setPen(QPen(guide_color, 1.0, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(mx, float(RULER_HEIGHT_PX)), QPointF(mx, h))
            painter.restore()

        # Header separator + playhead vertical line
        painter.setPen(QPen(QColor("#2a303d"), 1.0))
        painter.drawLine(int(header_w), 0, int(header_w), int(h))

        playhead_x = self._scale.time_to_x(self._owner.playhead_seconds)
        if playhead_x >= header_w:
            painter.setPen(QPen(QColor("#ef4444"), 2.0))
            painter.drawLine(int(round(playhead_x)), 0, int(round(playhead_x)), int(h))
            painter.setBrush(QColor("#ef4444"))
            painter.setPen(Qt.PenStyle.NoPen)
            head = QPolygonF(
                [
                    QPointF(playhead_x - 6.0, 0.0),
                    QPointF(playhead_x + 6.0, 0.0),
                    QPointF(playhead_x, 12.0),
                ]
            )
            painter.drawPolygon(head)

        # Ruler marker beat ticks & manual pennant flags drawn AFTER playhead so markers stay clearly visible
        if project is not None and project.markers:
            painter.save()
            painter.setClipRect(QRectF(header_w, 0.0, max(0.0, w - header_w), float(RULER_HEIGHT_PX)))
            for marker in project.markers:
                if marker.kind != "beat":
                    continue
                mx = self._scale.time_to_x(marker.time_sec)
                if mx < header_w - 8.0 or mx > w + 8.0:
                    continue
                b_color = QColor(marker.color)
                if not b_color.isValid():
                    b_color = QColor("#ec4899")
                painter.setPen(QPen(b_color, 1.6))
                painter.drawLine(QPointF(mx, 10.0), QPointF(mx, float(RULER_HEIGHT_PX)))
                painter.setBrush(b_color)
                painter.setPen(QPen(QColor("#0f172a"), 1.0))
                beat_cap = QPolygonF(
                    [
                        QPointF(mx, 4.0),
                        QPointF(mx + 4.0, 8.0),
                        QPointF(mx, 12.0),
                        QPointF(mx - 4.0, 8.0),
                    ]
                )
                painter.drawPolygon(beat_cap)

            painter.setFont(QFont("Segoe UI", 7, QFont.Weight.DemiBold))
            for marker in project.markers:
                if marker.kind == "beat":
                    continue
                mx = self._scale.time_to_x(marker.time_sec)
                if mx < header_w - 16.0 or mx > w + 16.0:
                    continue
                m_color = QColor(marker.color)
                if not m_color.isValid():
                    m_color = QColor("#f59e0b")
                painter.setPen(QPen(m_color, 2.0))
                painter.drawLine(QPointF(mx, 2.0), QPointF(mx, float(RULER_HEIGHT_PX)))

                dir_sign = -1.0 if mx + 16.0 > w else 1.0
                painter.setBrush(m_color)
                painter.setPen(QPen(QColor("#0f172a"), 1.2))
                flag = QPolygonF(
                    [
                        QPointF(mx, 2.0),
                        QPointF(mx + 14.0 * dir_sign, 2.0),
                        QPointF(mx + 11.0 * dir_sign, 8.0),
                        QPointF(mx + 14.0 * dir_sign, 14.0),
                        QPointF(mx, 14.0),
                    ]
                )
                painter.drawPolygon(flag)
                if marker.label and dir_sign > 0.0:
                    painter.setPen(m_color.lighter(135))
                    painter.drawText(int(round(mx)) + 17, 25, marker.label[:18])
            painter.restore()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._owner.project is None:
            super().mousePressEvent(event)
            return

        x = float(event.position().x())
        y = float(event.position().y())

        # Header V/M toggles
        if x < self._scale.header_width_px:
            for idx, track in enumerate(self._visual_tracks()):
                top, bottom = self._track_y_bounds(idx)
                if not (top <= y <= bottom):
                    continue
                vis_rect, mute_rect = self._header_toggle_rects(top)
                if track.kind is TrackKind.VIDEO and vis_rect.contains(x, y):
                    self._owner.toggle_track_visible(track.id)
                    return
                if mute_rect.contains(x, y):
                    self._owner.toggle_track_muted(track.id)
                    return
            return

        # Ruler marker drag or playhead scrub
        if y <= RULER_HEIGHT_PX:
            marker = self._hit_test_marker(x, y)
            if marker is not None:
                self._drag_mode = "move_marker"
                self._drag_marker_id = marker.id
                self._drag_before_dict = self._owner.project.to_dict()
                return
            self._drag_mode = "scrub"
            scrub_t = self._scale.x_to_time(x)
            if self._owner.snap_enabled and not (event.modifiers() & Qt.KeyboardModifier.AltModifier):
                scrub_t = self._scale.snap_time(scrub_t, self._snap_targets(include_playhead=False))
            self._owner.set_playhead(scrub_t, emit_signal=True)
            return

        # Safeguard 3: Left-clicking an animation pin diamond jumps straight to that pin
        # without entering clip drag mode, so click jitter never shifts the clip.
        diamond_hit = self._hit_test_clip_diamond(x, y)
        if diamond_hit is not None:
            _track, clip, _kf, kf_time = diamond_hit
            self._owner.select_clip(clip.id)
            self._owner.set_playhead(kf_time, emit_signal=True)
            self._drag_mode = None
            self._drag_clip_id = None
            self._drag_callout_id = None
            self._drag_marker_id = None
            self._drag_before_dict = None
            self._did_exceed_click_slop = False
            return

        callout_diamond = self._hit_test_callout_diamond(x, y)
        if callout_diamond is not None:
            callout, _kf, kf_time = callout_diamond
            self._owner.select_callout(callout.id)
            self._owner.set_playhead(kf_time, emit_signal=True)
            self._drag_mode = None
            self._drag_clip_id = None
            self._drag_callout_id = None
            self._drag_marker_id = None
            self._drag_before_dict = None
            self._did_exceed_click_slop = False
            return

        callout_hit = self._hit_test_callout(x, y)
        if callout_hit is not None:
            callout, mode = callout_hit
            self._owner.select_callout(callout.id)
            self._press_pos = QPointF(x, y)
            self._did_exceed_click_slop = False
            self._drag_mode = mode
            self._drag_callout_id = callout.id
            self._drag_clip_id = None
            self._drag_before_dict = self._owner.project.to_dict()
            self._drag_grab_offset_sec = self._scale.x_to_time(x) - callout.timeline_start
            return

        hit = self._hit_test_clip(x, y)
        if hit is not None:
            _track, clip, mode = hit
            self._owner.select_clip(clip.id)
            self._press_pos = QPointF(x, y)
            self._did_exceed_click_slop = False
            self._drag_mode = mode
            self._drag_clip_id = clip.id
            self._drag_callout_id = None
            self._drag_before_dict = self._owner.project.to_dict()
            self._drag_grab_offset_sec = self._scale.x_to_time(x) - clip.timeline_start
            return

        # Empty track lane: scrub immediately, but only deselect on bare click (Safeguard 3).
        self._press_pos = QPointF(x, y)
        self._did_exceed_click_slop = False
        self._drag_mode = "scrub_empty"
        scrub_t = self._scale.x_to_time(x)
        if self._owner.snap_enabled and not (event.modifiers() & Qt.KeyboardModifier.AltModifier):
            scrub_t = self._scale.snap_time(scrub_t, self._snap_targets(include_playhead=False))
        self._owner.set_playhead(scrub_t, emit_signal=True)

    def mouseMoveEvent(self, event: Any) -> None:
        x = float(event.position().x())
        y = float(event.position().y())
        project = self._owner.project
        if project is None:
            return

        if self._drag_mode is not None and math.hypot(x - self._press_pos.x(), y - self._press_pos.y()) > 3.0:
            self._did_exceed_click_slop = True

        if self._drag_mode == "move_marker" and self._drag_marker_id is not None:
            desired = self._scale.x_to_time(x)
            if self._owner.snap_enabled and not (event.modifiers() & Qt.KeyboardModifier.AltModifier):
                desired = self._scale.snap_time(
                    desired,
                    self._snap_targets(exclude_marker_id=self._drag_marker_id),
                )
            if move_marker(project, self._drag_marker_id, desired):
                self._owner.sync_zoom_and_scroll()
            return

        if self._drag_mode in ("scrub", "scrub_empty"):
            scrub_t = self._scale.x_to_time(x)
            if self._owner.snap_enabled and not (event.modifiers() & Qt.KeyboardModifier.AltModifier):
                scrub_t = self._scale.snap_time(scrub_t, self._snap_targets(include_playhead=False))
            self._owner.set_playhead(scrub_t, emit_signal=True)
            return

        if self._drag_mode == "move_callout" and self._drag_callout_id is not None:
            if not self._did_exceed_click_slop:
                return
            callout = find_callout(project, self._drag_callout_id)
            if callout is None:
                return
            raw_start = max(0.0, self._scale.x_to_time(x) - self._drag_grab_offset_sec)
            if self._owner.snap_enabled:
                targets = self._snap_targets(exclude_callout_id=callout.id)
                snapped_start = self._scale.snap_time(raw_start, targets)
                if abs(snapped_start - raw_start) > 1e-6:
                    raw_start = snapped_start
                else:
                    snapped_end = self._scale.snap_time(raw_start + callout.duration, targets)
                    if abs(snapped_end - (raw_start + callout.duration)) > 1e-6:
                        raw_start = max(0.0, snapped_end - callout.duration)
            if move_callout(project, callout.id, raw_start):
                self._owner.notify_live_mutation()
            return

        if self._drag_mode == "trim_callout_left" and self._drag_callout_id is not None:
            callout = find_callout(project, self._drag_callout_id)
            if callout is None:
                return
            desired = self._scale.x_to_time(x)
            if self._owner.snap_enabled:
                desired = self._scale.snap_time(desired, self._snap_targets(exclude_callout_id=callout.id))
            if trim_callout_left(
                project,
                callout.id,
                desired,
                min_duration=self._minimum_clip_duration(),
            ):
                self._owner.notify_live_mutation()
            return

        if self._drag_mode == "trim_callout_right" and self._drag_callout_id is not None:
            callout = find_callout(project, self._drag_callout_id)
            if callout is None:
                return
            desired = self._scale.x_to_time(x)
            if self._owner.snap_enabled:
                desired = self._scale.snap_time(desired, self._snap_targets(exclude_callout_id=callout.id))
            if trim_callout_right(
                project,
                callout.id,
                desired,
                min_duration=self._minimum_clip_duration(),
            ):
                self._owner.notify_live_mutation()
            return

        if self._drag_mode == "move" and self._drag_clip_id is not None:
            if not self._did_exceed_click_slop:
                return
            found = find_clip_and_track(project, self._drag_clip_id)
            if found is None:
                return
            src_track, clip = found
            raw_start = max(0.0, self._scale.x_to_time(x) - self._drag_grab_offset_sec)
            if self._owner.snap_enabled:
                targets = self._snap_targets(exclude_clip_id=clip.id)
                snapped_start = self._scale.snap_time(raw_start, targets)
                if abs(snapped_start - raw_start) > 1e-6:
                    raw_start = snapped_start
                else:
                    snapped_end = self._scale.snap_time(raw_start + clip.duration, targets)
                    if abs(snapped_end - (raw_start + clip.duration)) > 1e-6:
                        raw_start = max(0.0, snapped_end - clip.duration)

            target_track = self._track_at_y(y)
            target_id = (
                target_track.id
                if target_track is not None and target_track.kind is src_track.kind
                else src_track.id
            )
            if move_clip(project, clip.id, target_id, raw_start):
                self._owner.notify_live_mutation()
            return

        if self._drag_mode == "trim_left" and self._drag_clip_id is not None:
            found = find_clip_and_track(project, self._drag_clip_id)
            if found is None:
                return
            _track, clip = found
            desired = self._scale.x_to_time(x)
            if self._owner.snap_enabled:
                desired = self._scale.snap_time(desired, self._snap_targets(exclude_clip_id=clip.id))
            is_image, max_dur = self._media_flags(clip.source_path)
            if trim_clip_left(
                project,
                clip.id,
                desired,
                max_source_duration=max_dur,
                is_image=is_image,
                min_duration=self._minimum_clip_duration(),
            ):
                self._owner.notify_live_mutation()
            return

        if self._drag_mode == "trim_right" and self._drag_clip_id is not None:
            found = find_clip_and_track(project, self._drag_clip_id)
            if found is None:
                return
            _track, clip = found
            desired = self._scale.x_to_time(x)
            if self._owner.snap_enabled:
                desired = self._scale.snap_time(desired, self._snap_targets(exclude_clip_id=clip.id))
            is_image, max_dur = self._media_flags(clip.source_path)
            if trim_clip_right(
                project,
                clip.id,
                desired,
                max_source_duration=max_dur,
                is_image=is_image,
                min_duration=self._minimum_clip_duration(),
            ):
                self._owner.notify_live_mutation()
            return

        # Hover cursor feedback
        if y <= RULER_HEIGHT_PX and self._hit_test_marker(x, y) is not None:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
            return
        if self._hit_test_clip_diamond(x, y) is not None or self._hit_test_callout_diamond(x, y) is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            return

        callout_hover = self._hit_test_callout(x, y)
        if callout_hover is not None and callout_hover[1] in ("trim_callout_left", "trim_callout_right"):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
            return

        hit = self._hit_test_clip(x, y)
        if hit is not None and hit[2] in ("trim_left", "trim_right"):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: Any) -> None:
        x = float(event.position().x())
        if (
            self._drag_mode == "move"
            and not self._did_exceed_click_slop
            and self._drag_clip_id is not None
            and self._owner.project is not None
        ):
            found = find_clip_and_track(self._owner.project, self._drag_clip_id)
            if found is not None:
                _track, clip = found
                kf_t = self._hit_test_clip_keyframe(clip, x)
                if kf_t is not None:
                    target_t = kf_t
                else:
                    target_t = self._scale.x_to_time(x)
                    if self._owner.snap_enabled and not (event.modifiers() & Qt.KeyboardModifier.AltModifier):
                        target_t = self._scale.snap_time(target_t, self._snap_targets(include_playhead=False))
                self._owner.set_playhead(target_t, emit_signal=True)
        elif (
            self._drag_mode == "move_callout"
            and not self._did_exceed_click_slop
            and self._drag_callout_id is not None
            and self._owner.project is not None
        ):
            callout = find_callout(self._owner.project, self._drag_callout_id)
            kf_t = self._hit_test_callout_keyframe(callout, x) if callout is not None else None
            if kf_t is not None:
                target_t = kf_t
            else:
                target_t = self._scale.x_to_time(x)
                if self._owner.snap_enabled and not (event.modifiers() & Qt.KeyboardModifier.AltModifier):
                    target_t = self._scale.snap_time(target_t, self._snap_targets(include_playhead=False))
            self._owner.set_playhead(target_t, emit_signal=True)
        elif self._drag_mode == "scrub_empty" and not self._did_exceed_click_slop:
            self._owner.select_clip(None)
            self._owner.select_callout(None)
        elif (
            self._drag_mode
            in (
                "move",
                "trim_left",
                "trim_right",
                "move_marker",
                "move_callout",
                "trim_callout_left",
                "trim_callout_right",
            )
            and self._drag_before_dict is not None
            and self._owner.project is not None
        ):
            after_dict = self._owner.project.to_dict()
            if after_dict != self._drag_before_dict:
                desc = {
                    "move": "Move clip",
                    "trim_left": "Trim clip start",
                    "trim_right": "Trim clip end",
                    "move_marker": "Move marker",
                    "move_callout": "Move callout",
                    "trim_callout_left": "Trim callout start",
                    "trim_callout_right": "Trim callout end",
                }[self._drag_mode]
                if self._drag_mode == "move_marker":
                    target_sel = self._owner.selected_callout_id or self._owner.selected_clip_id
                elif self._drag_mode in ("move_callout", "trim_callout_left", "trim_callout_right"):
                    target_sel = self._drag_callout_id
                else:
                    target_sel = self._drag_clip_id
                self._owner.commit_live_mutation(
                    self._drag_before_dict,
                    after_dict,
                    target_sel,
                    target_sel,
                    desc,
                )
        self._drag_mode = None
        self._drag_clip_id = None
        self._drag_callout_id = None
        self._drag_marker_id = None
        self._drag_before_dict = None
        self._did_exceed_click_slop = False

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            marker = self._hit_test_marker(float(event.position().x()), float(event.position().y()))
            if marker is not None:
                self._owner.edit_marker_dialog(marker.id)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event: Any) -> None:
        x = float(event.position().x())
        y = float(event.position().y())
        marker = self._hit_test_marker(x, y)
        if marker is not None:
            menu = QMenu(self)
            edit_act = menu.addAction("Edit Marker...")
            color_menu = menu.addMenu("Color")
            color_actions: dict[Any, str] = {}
            for name, hex_color in MARKER_COLOR_PRESETS:
                act = color_menu.addAction(name)
                color_actions[act] = hex_color
            delete_act = menu.addAction("Delete Marker")
            clear_beats_act = (
                menu.addAction("Clear All Beat Markers")
                if marker.kind == "beat"
                else None
            )
            chosen = menu.exec(event.globalPos())
            if chosen is edit_act:
                self._owner.edit_marker_dialog(marker.id)
            elif chosen is delete_act:
                self._owner.delete_marker_by_id(marker.id)
            elif clear_beats_act is not None and chosen is clear_beats_act:
                self._owner.clearBeatsRequested.emit()
            elif chosen in color_actions:
                self._owner.set_marker_color(marker.id, color_actions[chosen])
            return

        callout_diamond = self._hit_test_callout_diamond(x, y)
        if callout_diamond is not None:
            callout, _kf, kf_time = callout_diamond
            menu = QMenu(self)
            jump_act = menu.addAction("Jump to Pin")
            delete_pin_act = menu.addAction("Delete Pin")
            chosen = menu.exec(event.globalPos())
            if chosen is jump_act:
                self._owner.select_callout(callout.id)
                self._owner.set_playhead(kf_time, emit_signal=True)
            elif chosen is delete_pin_act:
                self._owner.delete_callout_keyframe_at_time(callout.id, kf_time)
            return

        callout_hit = self._hit_test_callout(x, y)
        if callout_hit is not None:
            callout, _mode = callout_hit
            self._owner.select_callout(callout.id)
            menu = QMenu(self)
            copy_act = menu.addAction("Copy Callout")
            dup_act = menu.addAction("Duplicate Callout")
            menu.addSeparator()
            delete_act = menu.addAction("Delete Callout")
            chosen = menu.exec(event.globalPos())
            if chosen is copy_act:
                self._owner.copy_callout_by_id(callout.id)
            elif chosen is dup_act:
                self._owner.duplicate_callout_by_id(callout.id)
            elif chosen is delete_act:
                self._owner.delete_callout_by_id(callout.id)
            return

        diamond_hit = self._hit_test_clip_diamond(x, y)
        if diamond_hit is not None:
            _track, clip, _kf, kf_time = diamond_hit
            menu = QMenu(self)
            jump_act = menu.addAction("Jump to Pin")
            delete_act = menu.addAction("Delete Pin")
            chosen = menu.exec(event.globalPos())
            if chosen is jump_act:
                self._owner.select_clip(clip.id)
                self._owner.set_playhead(kf_time, emit_signal=True)
            elif chosen is delete_act:
                self._owner.delete_clip_keyframe_at_time(clip.id, kf_time)
            return

        header_hit = self._hit_test_track_header(x, y)
        if header_hit is not None:
            track_idx, tr = header_hit
            menu = QMenu(self)
            copy_tr_act = menu.addAction(f"Copy Track {tr.name}")
            copy_tr_act.setEnabled(bool(tr.clips))
            paste_tr_act = menu.addAction(f"Paste Track to {tr.name}")
            paste_tr_act.setEnabled(self._owner.can_paste_track_to(tr.kind))
            dup_tr_act = menu.addAction(f"Duplicate Track {tr.name} to Next Free")
            dup_tr_act.setEnabled(bool(tr.clips))
            chosen = menu.exec(event.globalPos())
            if chosen is copy_tr_act:
                self._owner.copy_track_by_index(track_idx)
            elif chosen is paste_tr_act:
                self._owner.paste_track_by_index(track_idx)
            elif chosen is dup_tr_act:
                self._owner.duplicate_track_by_index(track_idx)
            return

        clip_hit = self._hit_test_clip(x, y)
        if clip_hit is not None:
            tr, clip, _mode = clip_hit
            self._owner.select_clip(clip.id)
            menu = QMenu(self)
            copy_act = menu.addAction("Copy Clip")
            dup_act = menu.addAction("Duplicate Clip")
            split_act = menu.addAction("Split Clip at Playhead")
            menu.addSeparator()
            delete_act = menu.addAction("Delete Clip")
            chosen = menu.exec(event.globalPos())
            if chosen is copy_act:
                self._owner.copy_clip_by_id(clip.id)
            elif chosen is dup_act:
                self._owner.duplicate_clip_by_id(clip.id)
            elif chosen is split_act:
                self._owner.split_selected_at_playhead()
            elif chosen is delete_act:
                self._owner.delete_selected_clip()
            return

        lane_track = self._track_at_y(y) if x >= self._scale.header_width_px else None
        if lane_track is not None and self._owner.project is not None:
            click_t = max(0.0, self._scale.x_to_time(x))
            can_paste_clip = self._owner.can_paste_clip_to(lane_track.kind)
            can_paste_track = self._owner.can_paste_track_to(lane_track.kind)
            if can_paste_clip or can_paste_track:
                try:
                    t_idx = self._owner.project.tracks.index(lane_track)
                except ValueError:
                    t_idx = -1
                if t_idx >= 0:
                    menu = QMenu(self)
                    paste_c_act = menu.addAction("Paste Clip Here") if can_paste_clip else None
                    paste_tr_act = menu.addAction("Paste Copied Track Here") if can_paste_track else None
                    chosen = menu.exec(event.globalPos())
                    if paste_c_act is not None and chosen is paste_c_act:
                        self._owner.paste_copied(target_track_index=t_idx, desired_start=click_t)
                    elif paste_tr_act is not None and chosen is paste_tr_act:
                        self._owner.paste_track_by_index(t_idx, desired_start=click_t)
                    return

        super().contextMenuEvent(event)

    def wheelEvent(self, event: Any) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = 1.15 if delta > 0 else (1.0 / 1.15)
            self._scale.zoom_by(factor, anchor_x_px=float(event.position().x()))
            self._owner.sync_zoom_and_scroll()
            event.accept()
            return
        if self._owner._vscroll.maximum() > 0:
            self._owner._vscroll.setValue(self._owner._vscroll.value() - int(round(delta / 3.0)))
            event.accept()
            return
        super().wheelEvent(event)

    def _extract_media_from_mime(self, mime: Any) -> MediaInfo | None:
        if mime.hasFormat(MIME_LAYERCUT_MEDIA):
            raw_path = bytes(mime.data(MIME_LAYERCUT_MEDIA)).decode("utf-8", errors="replace")
            return self._owner.lookup_media(raw_path)
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    info = self._owner.lookup_media(url.toLocalFile())
                    if info is not None:
                        return info
        return None

    def dragEnterEvent(self, event: Any) -> None:
        if self._extract_media_from_mime(event.mimeData()) is not None:
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: Any) -> None:
        media = self._extract_media_from_mime(event.mimeData())
        if media is None:
            self._drop_preview_rect = None
            self.update()
            return

        x = float(event.position().x())
        y = float(event.position().y())
        track = self._track_at_y(y)
        if track is None:
            self._drop_preview_rect = None
            self.update()
            event.ignore()
            return

        tracks = self._visual_tracks()
        idx = tracks.index(track)
        top, _bottom = self._track_y_bounds(idx)
        dur = 3.0 if media.is_image else max(0.2, media.duration)
        desired = self._scale.x_to_time(x)
        if self._owner.snap_enabled:
            desired = self._scale.snap_time(desired, self._snap_targets())
        valid = is_media_compatible_with_track(media, track)
        placed = clamp_clip_move(track, desired, dur) if valid else desired
        start = placed if placed is not None else desired

        x0 = self._scale.time_to_x(start)
        w = max(4.0, self._scale.seconds_to_px(dur))
        self._drop_preview_rect = QRectF(x0, top + 4.0, w, TRACK_HEIGHT_PX - 8.0)
        self._drop_preview_valid = valid and placed is not None
        self.update()

        if self._drop_preview_valid:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: Any) -> None:
        del event
        self._drop_preview_rect = None
        self.update()

    def dropEvent(self, event: Any) -> None:
        self._drop_preview_rect = None
        project = self._owner.project
        media = self._extract_media_from_mime(event.mimeData())
        if project is None or media is None:
            self.update()
            return

        x = float(event.position().x())
        y = float(event.position().y())
        track = self._track_at_y(y)
        if track is None or not is_media_compatible_with_track(media, track):
            self.update()
            return

        desired = self._scale.x_to_time(x)
        if self._owner.snap_enabled:
            desired = self._scale.snap_time(desired, self._snap_targets())

        before_dict = project.to_dict()
        before_sel = self._owner.selected_clip_id
        added = add_clip_to_track(project, track.id, media, desired)
        if added is not None:
            after_dict = project.to_dict()
            self._owner.select_clip(added.id)
            self._owner.commit_live_mutation(
                before_dict,
                after_dict,
                before_sel,
                added.id,
                f"Add {Path(added.source_path).name}",
            )
            event.acceptProposedAction()
        self.update()


class TimelineWidget(QFrame):
    """Bottom multi-track timeline (Callouts, V4-V1, A1-A2) with zoom, snap, and undo."""

    playheadChanged = Signal(float)
    selectionChanged = Signal(object)
    calloutSelectionChanged = Signal(object)
    projectMutated = Signal(dict, dict, object, object, str)
    liveRefreshRequested = Signal()
    beatSyncRequested = Signal()
    clearBeatsRequested = Signal()
    statusMessage = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panelCard")

        self._scale = TimelineScale(pixels_per_second=100.0)
        self._project: Project | None = None
        self._media_catalog: Mapping[str, MediaInfo] = {}
        self._playhead_sec: float = 0.0
        self._selected_clip_id: str | None = None
        self._selected_callout_id: str | None = None
        self._snap_enabled: bool = True
        self._beat_sync_busy: bool = False
        self._clipboard_kind: str | None = None
        self._clipboard_clip: Clip | None = None
        self._clipboard_clip_track_kind: TrackKind | None = None
        self._clipboard_callout: CanvasCallout | None = None
        self._clipboard_track_clips: list[Clip] = []
        self._clipboard_track_kind: TrackKind | None = None

        self._waveform_cache = WaveformCache(use_disk_cache=True)
        self._waveform_pool = QThreadPool(self)
        self._waveform_pool.setMaxThreadCount(2)
        self._waveform_cancel = threading.Event()
        self._pending_waveforms: set[str] = set()
        self._active_waveform_tasks: set[_WaveformRunnable] = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        toolbar = QHBoxLayout()
        title = QLabel("Timeline")
        title.setObjectName("panelTitle")
        toolbar.addWidget(title)

        self._split_btn = QPushButton("Split (S)")
        self._split_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._split_btn.clicked.connect(self.split_selected_at_playhead)
        toolbar.addWidget(self._split_btn)

        self._delete_btn = QPushButton("Delete")
        self._delete_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._delete_btn.clicked.connect(self.delete_selected)
        toolbar.addWidget(self._delete_btn)

        self._add_pin_btn = QPushButton("◆ Add Pin (K)")
        self._add_pin_btn.setObjectName("pinActionButton")
        self._add_pin_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._add_pin_btn.setToolTip(
            "Drop or update an animation pin (Position, Size & Opacity) at playhead (K)"
        )
        self._add_pin_btn.clicked.connect(self.add_animation_pin_at_playhead)
        toolbar.addWidget(self._add_pin_btn)

        self._snap_btn = QPushButton("Snap")
        self._snap_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._snap_btn.setCheckable(True)
        self._snap_btn.setChecked(True)
        self._snap_btn.toggled.connect(self._on_snap_toggled)
        toolbar.addWidget(self._snap_btn)

        self._marker_btn = QPushButton("Ruler Marker (M)")
        self._marker_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._marker_btn.setToolTip("Drop a ruler navigation marker at playhead (M)")
        self._marker_btn.clicked.connect(lambda: self.add_marker_at_playhead())
        toolbar.addWidget(self._marker_btn)

        self._beats_btn = QPushButton("🎵 Beats")
        self._beats_btn.setObjectName("beatActionButton")
        self._beats_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._beats_btn.setToolTip("Auto-detect music beats and drop snap-ready beat markers")
        self._beats_btn.clicked.connect(self.beatSyncRequested.emit)
        toolbar.addWidget(self._beats_btn)

        toolbar.addStretch(1)

        zoom_lbl = QLabel("Zoom")
        zoom_lbl.setStyleSheet("color: #94a3b8;")
        toolbar.addWidget(zoom_lbl)

        self._zoom_out_btn = QPushButton("-")
        self._zoom_out_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._zoom_out_btn.setFixedWidth(26)
        self._zoom_out_btn.clicked.connect(lambda: self.zoom_by(1.0 / 1.25))
        toolbar.addWidget(self._zoom_out_btn)

        self._zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self._zoom_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._zoom_slider.setRange(int(self._scale.min_pps), int(self._scale.max_pps))
        self._zoom_slider.setValue(int(round(self._scale.pixels_per_second)))
        self._zoom_slider.setFixedWidth(130)
        self._zoom_slider.valueChanged.connect(self._on_zoom_slider_changed)
        toolbar.addWidget(self._zoom_slider)

        self._zoom_in_btn = QPushButton("+")
        self._zoom_in_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._zoom_in_btn.setFixedWidth(26)
        self._zoom_in_btn.clicked.connect(lambda: self.zoom_by(1.25))
        toolbar.addWidget(self._zoom_in_btn)

        layout.addLayout(toolbar)

        self._canvas = _TimelineCanvas(self._scale, self)
        self._canvas.setMinimumHeight(180)
        self._vscroll = QScrollBar(Qt.Orientation.Vertical, self)
        self._vscroll.valueChanged.connect(self._on_vscroll_changed)

        canvas_row = QHBoxLayout()
        canvas_row.setContentsMargins(0, 0, 0, 0)
        canvas_row.setSpacing(2)
        canvas_row.addWidget(self._canvas, 1)
        canvas_row.addWidget(self._vscroll)
        layout.addLayout(canvas_row, 1)

        self._hscroll = QScrollBar(Qt.Orientation.Horizontal, self)
        self._hscroll.valueChanged.connect(self._on_scroll_changed)
        layout.addWidget(self._hscroll)
        self._refresh_pin_button_state()

    @property
    def scale(self) -> TimelineScale:
        return self._scale

    @property
    def project(self) -> Project | None:
        return self._project

    @property
    def playhead_seconds(self) -> float:
        return self._playhead_sec

    @property
    def selected_clip_id(self) -> str | None:
        return self._selected_clip_id

    @property
    def selected_callout_id(self) -> str | None:
        return self._selected_callout_id

    @property
    def snap_enabled(self) -> bool:
        return self._snap_enabled

    def set_project(
        self,
        project: Project,
        media_catalog: Mapping[str, MediaInfo] | None = None,
    ) -> None:
        self._project = project
        if media_catalog is not None:
            self._media_catalog = media_catalog
        if self._selected_clip_id is not None and find_clip_and_track(project, self._selected_clip_id) is None:
            self._selected_clip_id = None
            self.selectionChanged.emit(None)
        if self._selected_callout_id is not None and find_callout(project, self._selected_callout_id) is None:
            self._selected_callout_id = None
            self.calloutSelectionChanged.emit(None)
        self.sync_zoom_and_scroll()
        self._refresh_pin_button_state()

    def set_media_catalog(self, media_catalog: Mapping[str, MediaInfo]) -> None:
        self._media_catalog = media_catalog

    def set_playhead(self, seconds: float, *, emit_signal: bool = False) -> None:
        self._playhead_sec = max(0.0, float(seconds))
        self._canvas.update()
        self._refresh_pin_button_state()
        if emit_signal:
            self.playheadChanged.emit(self._playhead_sec)

    def select_clip(self, clip_id: str | None) -> None:
        if clip_id is not None and self._selected_callout_id is not None:
            self._selected_callout_id = None
            self.calloutSelectionChanged.emit(None)
        if self._selected_clip_id != clip_id:
            self._selected_clip_id = clip_id
            self.selectionChanged.emit(clip_id)
        self._canvas.update()
        self._refresh_pin_button_state()

    def select_callout(self, callout_id: str | None) -> None:
        if callout_id is not None and self._selected_clip_id is not None:
            self._selected_clip_id = None
            self.selectionChanged.emit(None)
        if self._selected_callout_id != callout_id:
            self._selected_callout_id = callout_id
            self.calloutSelectionChanged.emit(callout_id)
        self._canvas.update()
        self._refresh_pin_button_state()

    def _find_pin_target_clip(self) -> tuple[Track, Clip] | None:
        """Return the selected active video clip or the topmost visible active video clip."""
        if self._project is None:
            return None
        if self._selected_clip_id is not None:
            found = find_clip_and_track(self._project, self._selected_clip_id)
            if found is not None:
                sel_track, sel_clip = found
                if (
                    sel_track.kind is TrackKind.VIDEO
                    and sel_track.visible
                    and is_clip_active_at_time(sel_clip, self._playhead_sec, sel_track.clips)
                ):
                    return sel_track, sel_clip
        for track in reversed([t for t in self._project.tracks if t.kind is TrackKind.VIDEO]):
            if not track.visible:
                continue
            for clip in track.clips:
                if is_clip_active_at_time(clip, self._playhead_sec, track.clips):
                    return track, clip
        return None

    def set_beat_sync_busy(self, busy: bool) -> None:
        """Disable duplicate beat-detection triggers while background worker runs."""
        self._beat_sync_busy = bool(busy)
        self._refresh_pin_button_state()

    def _has_any_audio_clip(self) -> bool:
        if self._project is None:
            return False
        for track in self._project.tracks:
            if track.kind is TrackKind.AUDIO and track.clips:
                return True
            if track.kind is TrackKind.VIDEO:
                for clip in track.clips:
                    if clip.has_audio and not self._canvas._media_flags(clip.source_path)[0]:
                        return True
        return False

    def _find_pin_target_callout(self) -> CanvasCallout | None:
        if self._project is None or self._selected_callout_id is None:
            return None
        callout = find_callout(self._project, self._selected_callout_id)
        if callout is None:
            return None
        if is_callout_active_at_time(callout, self._playhead_sec):
            return callout
        return None

    def _refresh_pin_button_state(self) -> None:
        callout_target = self._find_pin_target_callout()
        target = None if callout_target is not None else self._find_pin_target_clip()
        self._add_pin_btn.setEnabled(callout_target is not None or target is not None)
        if callout_target is not None:
            self._add_pin_btn.setToolTip(
                "Drop or update an animation pin on selected Text/Callout "
                "(Position, Size, Rotation, Opacity & Text Color) at playhead (K)"
            )
        elif target is None:
            self._add_pin_btn.setToolTip(
                "Move playhead over a visible video clip or selected text overlay to add an animation pin (K)"
            )
        else:
            track, _clip = target
            self._add_pin_btn.setToolTip(
                f"Drop or update an animation pin on {track.name} "
                f"(Position, Size, Rotation & Opacity) at playhead (K)"
            )
        self._beats_btn.setEnabled(bool(not self._beat_sync_busy and self._has_any_audio_clip()))

    def add_animation_pin_at_playhead(self) -> bool:
        """Pin active selected callout or topmost visible active video clip at playhead."""
        if self._project is None:
            return False
        callout_target = self._find_pin_target_callout()
        if callout_target is not None:
            before = self._project.to_dict()
            before_sel = self._selected_callout_id
            tol = 0.5 / float(max(1, self._project.fps))
            local_tf = evaluate_callout_local_transform(callout_target, self._playhead_sec)
            local_op = evaluate_callout_local_opacity(callout_target, self._playhead_sec)
            eval_color = evaluate_callout_text_color(callout_target, self._playhead_sec)
            upsert_callout_keyframe(
                callout_target,
                self._playhead_sec,
                local_tf,
                opacity=local_op,
                text_color=eval_color,
                tolerance_sec=tol,
            )
            after = self._project.to_dict()
            self.select_callout(callout_target.id)
            if after != before:
                self.commit_live_mutation(
                    before,
                    after,
                    before_sel,
                    callout_target.id,
                    "Pin callout animation",
                )
            else:
                self.sync_zoom_and_scroll()
                self.liveRefreshRequested.emit()
            tc_str = format_timecode(self._playhead_sec, self._project.fps)
            self.statusMessage.emit(
                f"Pinned Text/Callout @ {tc_str} — Rot {local_tf.rotation_deg:.1f}°, "
                f"Scale {local_tf.scale * 100.0:.0f}%, Color {eval_color}"
            )
            return True

        target = self._find_pin_target_clip()
        if target is None:
            self.statusMessage.emit(
                "Move playhead over a visible video clip or selected text overlay to add an animation pin"
            )
            return False
        track, clip = target
        before = self._project.to_dict()
        before_sel = self._selected_clip_id
        tol = 0.5 / float(max(1, self._project.fps))
        eval_tf = evaluate_clip_transform(clip, self._playhead_sec)
        eval_op = evaluate_clip_opacity(clip, self._playhead_sec)
        upsert_clip_keyframe(
            clip,
            self._playhead_sec,
            eval_tf,
            opacity=eval_op,
            tolerance_sec=tol,
        )
        after = self._project.to_dict()
        self.select_clip(clip.id)
        if after != before:
            self.commit_live_mutation(
                before,
                after,
                before_sel,
                clip.id,
                f"Pin {track.name} animation",
            )
        else:
            self.sync_zoom_and_scroll()
            self.liveRefreshRequested.emit()
        tc_str = format_timecode(self._playhead_sec, self._project.fps)
        self.statusMessage.emit(
            f"Pinned {track.name} @ {tc_str} — Pos ({int(round(eval_tf.offset_x))}, "
            f"{int(round(eval_tf.offset_y))}), Scale {eval_tf.scale * 100.0:.0f}%, "
            f"Rot {eval_tf.rotation_deg:.1f}°, Opacity {eval_op * 100.0:.0f}%"
        )
        return True

    def delete_clip_keyframe_at_time(self, clip_id: str, timeline_time: float) -> bool:
        """Delete the animation pin near timeline_time on clip_id as an undoable action."""
        if self._project is None:
            return False
        found = find_clip_and_track(self._project, clip_id)
        if found is None:
            return False
        track, clip = found
        before = self._project.to_dict()
        before_sel = self._selected_clip_id
        tol = max(1e-3, 0.5 / float(max(1, self._project.fps)))
        if not remove_clip_keyframe_at(clip, timeline_time, tolerance_sec=tol):
            return False
        after = self._project.to_dict()
        self.select_clip(clip.id)
        self.commit_live_mutation(
            before,
            after,
            before_sel,
            clip.id,
            f"Delete {track.name} animation pin",
        )
        tc_str = format_timecode(timeline_time, self._project.fps)
        self.statusMessage.emit(f"Deleted pin on {track.name} @ {tc_str}")
        return True

    def delete_callout_keyframe_at_time(self, callout_id: str, timeline_time: float) -> bool:
        """Delete the motion pin near timeline_time on callout_id as an undoable action."""
        if self._project is None:
            return False
        callout = find_callout(self._project, callout_id)
        if callout is None:
            return False
        before = self._project.to_dict()
        before_sel = self._selected_callout_id or self._selected_clip_id
        tol = max(1e-3, 0.5 / float(max(1, self._project.fps)))
        if not remove_callout_keyframe_at(callout, timeline_time, tolerance_sec=tol):
            return False
        after = self._project.to_dict()
        self.select_callout(callout.id)
        self.commit_live_mutation(
            before,
            after,
            before_sel,
            callout.id,
            "Delete callout motion pin",
        )
        tc_str = format_timecode(timeline_time, self._project.fps)
        self.statusMessage.emit(f"Deleted callout pin @ {tc_str}")
        return True

    def lookup_media(self, source_path: str) -> MediaInfo | None:
        info = self._media_catalog.get(source_path)
        if info is not None:
            return info
        try:
            return self._media_catalog.get(str(Path(source_path).resolve()))
        except OSError:
            return None

    def toggle_track_visible(self, track_id: str) -> None:
        if self._project is None:
            return
        for track in self._project.tracks:
            if track.id == track_id and track.kind is TrackKind.VIDEO:
                before = self._project.to_dict()
                track.visible = not track.visible
                after = self._project.to_dict()
                self.commit_live_mutation(
                    before,
                    after,
                    self._selected_clip_id,
                    self._selected_clip_id,
                    f"Toggle {track.name} visibility",
                )
                return

    def toggle_track_muted(self, track_id: str) -> None:
        if self._project is None:
            return
        for track in self._project.tracks:
            if track.id == track_id:
                before = self._project.to_dict()
                track.muted = not track.muted
                after = self._project.to_dict()
                self.commit_live_mutation(
                    before,
                    after,
                    self._selected_clip_id,
                    self._selected_clip_id,
                    f"Toggle {track.name} mute",
                )
                return

    def split_selected_at_playhead(self) -> bool:
        """Split the selected clip at the current playhead as an undoable action."""
        if self._project is None or self._selected_clip_id is None:
            return False
        found = find_clip_and_track(self._project, self._selected_clip_id)
        if found is None:
            return False
        _track, clip = found
        info = self.lookup_media(clip.source_path)
        is_image = (
            info.is_image
            if info is not None
            else (Path(clip.source_path).suffix.lower() in IMAGE_EXTENSIONS)
        )
        before = self._project.to_dict()
        before_sel = self._selected_clip_id
        res = split_clip_at_playhead(
            self._project,
            clip.id,
            self._playhead_sec,
            is_image=is_image,
            min_duration=1.0 / float(max(1, self._project.fps)),
        )
        if res is None:
            return False
        _left, right = res
        after = self._project.to_dict()
        self.select_clip(right.id)
        self.commit_live_mutation(before, after, before_sel, right.id, "Split clip")
        return True

    def delete_selected_clip(self) -> bool:
        """Delete the currently selected clip as an undoable action."""
        if self._project is None or self._selected_clip_id is None:
            return False
        before = self._project.to_dict()
        before_sel = self._selected_clip_id
        if not delete_clip(self._project, before_sel):
            return False
        after = self._project.to_dict()
        self.select_clip(None)
        self.commit_live_mutation(before, after, before_sel, None, "Delete clip")
        return True

    def delete_callout_by_id(self, callout_id: str) -> bool:
        """Delete a CanvasCallout by id as an undoable action."""
        if self._project is None:
            return False
        before = self._project.to_dict()
        before_sel = self._selected_callout_id or self._selected_clip_id
        if not delete_callout(self._project, callout_id):
            return False
        after = self._project.to_dict()
        after_sel = None if self._selected_callout_id == callout_id else before_sel
        if self._selected_callout_id == callout_id:
            self.select_callout(None)
        self.commit_live_mutation(before, after, before_sel, after_sel, "Delete callout")
        return True

    def delete_selected(self) -> bool:
        """Delete whichever callout or clip is currently selected."""
        if self._selected_callout_id is not None:
            return self.delete_callout_by_id(self._selected_callout_id)
        return self.delete_selected_clip()

    def can_paste_clip_to(self, kind: TrackKind) -> bool:
        return (
            self._clipboard_kind == "clip"
            and self._clipboard_clip is not None
            and self._clipboard_clip_track_kind is kind
        )

    def can_paste_track_to(self, kind: TrackKind) -> bool:
        return (
            bool(self._clipboard_track_clips)
            and self._clipboard_track_kind is kind
        )

    def copy_clip_by_id(self, clip_id: str) -> bool:
        if self._project is None:
            return False
        found = find_clip_and_track(self._project, clip_id)
        if found is None:
            return False
        track, clip = found
        self._clipboard_kind = "clip"
        self._clipboard_clip = Clip.from_dict(clip.to_dict())
        self._clipboard_clip_track_kind = track.kind
        self._clipboard_callout = None
        self.statusMessage.emit(f"Copied clip {Path(clip.source_path).name}")
        return True

    def copy_callout_by_id(self, callout_id: str) -> bool:
        if self._project is None:
            return False
        callout = find_callout(self._project, callout_id)
        if callout is None:
            return False
        self._clipboard_kind = "callout"
        self._clipboard_callout = CanvasCallout.from_dict(callout.to_dict())
        self._clipboard_clip = None
        self._clipboard_clip_track_kind = None
        self.statusMessage.emit("Copied callout")
        return True

    def copy_track_by_index(self, track_index: int) -> bool:
        if self._project is None or not (0 <= track_index < len(self._project.tracks)):
            return False
        snaps = copy_track_clips(self._project, track_index)
        if not snaps:
            self.statusMessage.emit("Selected track has no clips to copy")
            return False
        tr = self._project.tracks[track_index]
        self._clipboard_kind = "track"
        self._clipboard_track_clips = snaps
        self._clipboard_track_kind = tr.kind
        self.statusMessage.emit(f"Copied {len(snaps)} clip(s) from track {tr.name}")
        return True

    def copy_selected(self) -> bool:
        """Copy the currently selected callout or clip into the timeline clipboard."""
        if self._selected_callout_id is not None:
            return self.copy_callout_by_id(self._selected_callout_id)
        if self._selected_clip_id is not None:
            return self.copy_clip_by_id(self._selected_clip_id)
        return False

    def duplicate_clip_by_id(self, clip_id: str) -> bool:
        if self._project is None:
            return False
        before = self._project.to_dict()
        before_sel = self._selected_clip_id
        created = duplicate_clip(self._project, clip_id)
        if created is None:
            return False
        after = self._project.to_dict()
        self.select_clip(created.id)
        self.commit_live_mutation(before, after, before_sel, created.id, "Duplicate clip")
        self.statusMessage.emit(f"Duplicated clip {Path(created.source_path).name}")
        return True

    def duplicate_callout_by_id(self, callout_id: str) -> bool:
        if self._project is None:
            return False
        before = self._project.to_dict()
        before_sel = self._selected_callout_id or self._selected_clip_id
        created = duplicate_callout(self._project, callout_id)
        if created is None:
            return False
        after = self._project.to_dict()
        self.select_callout(created.id)
        self.commit_live_mutation(before, after, before_sel, created.id, "Duplicate callout")
        self.statusMessage.emit("Duplicated callout")
        return True

    def duplicate_selected(self) -> bool:
        """Duplicate the currently selected callout or clip."""
        if self._selected_callout_id is not None:
            return self.duplicate_callout_by_id(self._selected_callout_id)
        if self._selected_clip_id is not None:
            return self.duplicate_clip_by_id(self._selected_clip_id)
        return False

    def paste_copied(
        self,
        *,
        target_track_index: int | None = None,
        desired_start: float | None = None,
    ) -> bool:
        """Paste the copied clip, callout, or track onto target track / playhead."""
        if self._project is None or self._clipboard_kind is None:
            return False

        if self._clipboard_kind == "callout" and self._clipboard_callout is not None:
            before = self._project.to_dict()
            before_sel = self._selected_callout_id or self._selected_clip_id
            start = max(0.0, self._playhead_sec if desired_start is None else float(desired_start))
            data = self._clipboard_callout.to_dict()
            # Keep copy unattached so pasted callouts don't unexpectedly hijack original clip motion
            data["attached_clip_id"] = None

            pasted_co = clone_callout(CanvasCallout.from_dict(data), timeline_start=start, attached_clip_id=None)
            self._project.callouts.append(pasted_co)
            self._project.callouts.sort(key=lambda c: (c.timeline_start, c.id))
            after = self._project.to_dict()
            self.select_callout(pasted_co.id)
            self.commit_live_mutation(before, after, before_sel, pasted_co.id, "Paste callout")
            self.statusMessage.emit("Pasted callout")
            return True

        if self._clipboard_kind == "clip" and self._clipboard_clip is not None:
            t_idx = target_track_index
            if t_idx is None and self._selected_clip_id is not None:
                found = find_clip_and_track(self._project, self._selected_clip_id)
                if found is not None and found[0].kind is self._clipboard_clip_track_kind:
                    t_idx = self._project.tracks.index(found[0])
            if t_idx is None:
                for idx, tr in enumerate(self._project.tracks):
                    if tr.kind is self._clipboard_clip_track_kind:
                        t_idx = idx
                        break
            if t_idx is None or not (0 <= t_idx < len(self._project.tracks)):
                return False
            tr = self._project.tracks[t_idx]
            if tr.kind is not self._clipboard_clip_track_kind:
                self.statusMessage.emit(f"Cannot paste clip onto {tr.name} ({tr.kind.value})")
                return False
            start = max(0.0, self._playhead_sec if desired_start is None else float(desired_start))
            before = self._project.to_dict()
            before_sel = self._selected_clip_id
            pasted = paste_clip_to_track(self._project, t_idx, self._clipboard_clip, start)
            if pasted is None:
                return False
            after = self._project.to_dict()
            self.select_clip(pasted.id)
            self.commit_live_mutation(before, after, before_sel, pasted.id, "Paste clip")
            self.statusMessage.emit(f"Pasted clip onto {tr.name}")
            return True

        if self._clipboard_kind == "track" and self._clipboard_track_clips:
            t_idx = target_track_index
            if t_idx is None:
                for idx, tr in enumerate(self._project.tracks):
                    if tr.kind is self._clipboard_track_kind and not tr.clips:
                        t_idx = idx
                        break
                if t_idx is None:
                    for idx, tr in enumerate(self._project.tracks):
                        if tr.kind is self._clipboard_track_kind:
                            t_idx = idx
                            break
            if t_idx is None:
                return False
            return self.paste_track_by_index(
                t_idx,
                desired_start=(self._playhead_sec if desired_start is None else desired_start),
            )
        return False

    def paste_track_by_index(
        self,
        target_track_index: int,
        *,
        desired_start: float | None = None,
    ) -> bool:
        if (
            self._project is None
            or not self._clipboard_track_clips
            or not (0 <= target_track_index < len(self._project.tracks))
        ):
            return False
        tr = self._project.tracks[target_track_index]
        if tr.kind is not self._clipboard_track_kind:
            self.statusMessage.emit(f"Cannot paste track onto incompatible {tr.name}")
            return False
        before = self._project.to_dict()
        before_sel = self._selected_clip_id
        pasted = paste_track_clips(
            self._project,
            target_track_index,
            self._clipboard_track_clips,
            start_offset=desired_start,
        )
        if not pasted:
            return False
        after = self._project.to_dict()
        self.select_clip(pasted[0].id)
        self.commit_live_mutation(before, after, before_sel, pasted[0].id, f"Paste track to {tr.name}")
        self.statusMessage.emit(f"Pasted {len(pasted)} clip(s) onto {tr.name}")
        return True

    def duplicate_track_by_index(self, source_track_index: int) -> bool:
        if self._project is None or not (0 <= source_track_index < len(self._project.tracks)):
            return False
        src_tr = self._project.tracks[source_track_index]
        if not src_tr.clips:
            return False
        before = self._project.to_dict()
        before_sel = self._selected_clip_id
        res = duplicate_track_to_next_free(self._project, source_track_index)
        if res is None:
            self.statusMessage.emit(f"No free {src_tr.kind.value} track available to duplicate {src_tr.name}")
            return False
        target_idx, pasted = res
        target_tr = self._project.tracks[target_idx]
        after = self._project.to_dict()
        if pasted:
            self.select_clip(pasted[0].id)
            self.commit_live_mutation(
                before,
                after,
                before_sel,
                pasted[0].id,
                f"Duplicate track {src_tr.name} to {target_tr.name}",
            )
        self.statusMessage.emit(f"Duplicated {src_tr.name} -> {target_tr.name}")
        return True

    def add_marker_at_playhead(
        self,
        label: str = "",
        color: str = "#f59e0b",
    ) -> TimelineMarker | None:
        """Drop a timeline marker pin at the current playhead as an undoable action."""
        if self._project is None:
            return None
        before = self._project.to_dict()
        marker = add_marker(self._project, self._playhead_sec, label=label, color=color)
        after = self._project.to_dict()
        self.commit_live_mutation(
            before,
            after,
            self._selected_clip_id,
            self._selected_clip_id,
            "Add marker",
        )
        return marker

    def jump_to_adjacent_marker(self, direction: int) -> bool:
        """Jump playhead to the previous (< 0) or next (> 0) marker pin."""
        if self._project is None:
            return False
        target = find_adjacent_marker(self._project.markers, self._playhead_sec, direction)
        if target is None:
            return False
        self.set_playhead(target.time_sec, emit_signal=True)
        return True

    def edit_marker_dialog(self, marker_id: str) -> bool:
        """Open a modal dialog to rename, recolor, or delete a marker pin."""
        if self._project is None:
            return False
        marker = find_marker(self._project, marker_id)
        if marker is None:
            return False
        dlg = _MarkerEditDialog(marker, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        before = self._project.to_dict()
        if dlg.delete_requested:
            if not delete_marker(self._project, marker_id):
                return False
            desc = "Delete marker"
        else:
            if not update_marker(self._project, marker_id, label=dlg.label_text, color=dlg.color_hex):
                return False
            desc = "Edit marker"
        after = self._project.to_dict()
        if after == before:
            return False
        self.commit_live_mutation(
            before,
            after,
            self._selected_clip_id,
            self._selected_clip_id,
            desc,
        )
        return True

    def set_marker_color(self, marker_id: str, color: str) -> bool:
        """Update a marker's color as an undoable action."""
        if self._project is None:
            return False
        before = self._project.to_dict()
        if not update_marker(self._project, marker_id, color=color):
            return False
        after = self._project.to_dict()
        if after == before:
            return False
        self.commit_live_mutation(
            before,
            after,
            self._selected_clip_id,
            self._selected_clip_id,
            "Recolor marker",
        )
        return True

    def delete_marker_by_id(self, marker_id: str) -> bool:
        """Delete a marker pin by id as an undoable action."""
        if self._project is None:
            return False
        before = self._project.to_dict()
        if not delete_marker(self._project, marker_id):
            return False
        after = self._project.to_dict()
        self.commit_live_mutation(
            before,
            after,
            self._selected_clip_id,
            self._selected_clip_id,
            "Delete marker",
        )
        return True

    def notify_live_mutation(self) -> None:
        self.sync_zoom_and_scroll()
        self.liveRefreshRequested.emit()

    def commit_live_mutation(
        self,
        before_dict: dict[str, Any],
        after_dict: dict[str, Any],
        before_selected_id: str | None,
        after_selected_id: str | None,
        description: str,
    ) -> None:
        self.sync_zoom_and_scroll()
        self.projectMutated.emit(
            before_dict,
            after_dict,
            before_selected_id,
            after_selected_id,
            description,
        )

    def zoom_by(self, factor: float) -> None:
        anchor = self._scale.time_to_x(self._playhead_sec)
        if anchor < self._scale.header_width_px or anchor > self._canvas.width():
            anchor = self._scale.header_width_px + max(
                0.0, (self._canvas.width() - self._scale.header_width_px) * 0.5
            )
        self._scale.zoom_by(factor, anchor_x_px=anchor)
        self.sync_zoom_and_scroll()

    def sync_zoom_and_scroll(self) -> None:
        with QSignalBlocker(self._zoom_slider):
            self._zoom_slider.setValue(int(round(self._scale.pixels_per_second)))

        duration = self._project.duration if self._project is not None else 0.0
        max_marker = (
            max((m.time_sec for m in self._project.markers), default=0.0)
            if self._project is not None
            else 0.0
        )
        vp_w = max(int(self._scale.header_width_px + 100), self._canvas.width())
        content_w = self._scale.content_width_px(max(duration, max_marker), viewport_width_px=vp_w)
        track_vp = max(1, int(math.floor(vp_w - self._scale.header_width_px)))
        max_scroll = max(0, content_w - track_vp)

        self._scale.set_scroll_x(min(self._scale.scroll_x_px, float(max_scroll)))
        with QSignalBlocker(self._hscroll):
            self._hscroll.setRange(0, max_scroll)
            self._hscroll.setPageStep(track_vp)
            self._hscroll.setValue(int(round(self._scale.scroll_x_px)))

        num_tracks = max(6, len(self._canvas._visual_tracks()))
        tracks_content_h = (
            CALLOUT_LANE_HEIGHT_PX
            + TRACK_GAP_PX
            + num_tracks * (TRACK_HEIGHT_PX + TRACK_GAP_PX)
            + 4
        )
        tracks_vp_h = max(1, self._canvas.height() - RULER_HEIGHT_PX)
        max_vscroll = max(0, tracks_content_h - tracks_vp_h)
        clamped_vy = min(self._canvas._scroll_y_px, float(max_vscroll))
        self._canvas.set_scroll_y(clamped_vy)
        with QSignalBlocker(self._vscroll):
            self._vscroll.setRange(0, max_vscroll)
            self._vscroll.setPageStep(tracks_vp_h)
            self._vscroll.setSingleStep(24)
            self._vscroll.setValue(int(round(clamped_vy)))
            self._vscroll.setVisible(max_vscroll > 0)

        self._refresh_pin_button_state()
        self._canvas.update()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.sync_zoom_and_scroll()

    def _on_zoom_slider_changed(self, value: int) -> None:
        self._scale.set_zoom(float(value))
        self.sync_zoom_and_scroll()

    def _on_scroll_changed(self, value: int) -> None:
        self._scale.set_scroll_x(float(value))
        self._canvas.update()

    def _on_vscroll_changed(self, value: int) -> None:
        self._canvas.set_scroll_y(float(value))

    def _on_snap_toggled(self, checked: bool) -> None:
        self._snap_enabled = checked

    def request_waveform(self, source_path: str) -> WaveformPeaks | None:
        """Return cached waveform peaks immediately or queue off-thread extraction."""
        cached = self._waveform_cache.get_if_cached(source_path)
        if cached is not None:
            return cached

        p = Path(source_path)
        if not p.is_file():
            return None
        try:
            resolved_key = str(p.resolve())
        except OSError:
            resolved_key = source_path

        if resolved_key not in self._pending_waveforms and not self._waveform_cancel.is_set():
            self._pending_waveforms.add(resolved_key)
            task = _WaveformRunnable(
                self._waveform_cache,
                source_path,
                resolved_key,
                self._waveform_cancel,
            )
            self._active_waveform_tasks.add(task)
            task.signals.ready.connect(
                lambda key, t=task: self._on_waveform_ready(key, t)
            )
            self._waveform_pool.start(task)
        return None

    def _on_waveform_ready(self, resolved_key: str, task: _WaveformRunnable) -> None:
        self._pending_waveforms.discard(resolved_key)
        self._active_waveform_tasks.discard(task)
        self._canvas.update()

    def shutdown(self) -> None:
        """Cancel pending background waveform extractions and wait for pool exit."""
        self._waveform_cancel.set()
        self._waveform_pool.clear()
        self._waveform_pool.waitForDone(3000)
