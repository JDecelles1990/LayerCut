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
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollBar,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from layercut.core.editing import (
    add_clip_to_track,
    clamp_clip_move,
    delete_clip,
    find_clip_and_track,
    is_media_compatible_with_track,
    move_clip,
    split_clip_at_playhead,
    trim_clip_left,
    trim_clip_right,
)
from layercut.core.media_probe import IMAGE_EXTENSIONS, MediaInfo
from layercut.core.models import BlendMode, Clip, Project, Track, TrackKind
from layercut.preview.waveform import WaveformCache, WaveformPeaks
from layercut.ui.media_bin import MIME_LAYERCUT_MEDIA
from layercut.ui.timeline_scale import TimelineScale

RULER_HEIGHT_PX = 28
TRACK_HEIGHT_PX = 46
TRACK_GAP_PX = 2
EDGE_TRIM_HANDLE_PX = 6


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
        self._drag_before_dict: dict[str, Any] | None = None
        self._drag_grab_offset_sec: float = 0.0
        self._drop_preview_rect: QRectF | None = None
        self._drop_preview_valid: bool = False

    def _visual_tracks(self) -> list[Track]:
        project = self._owner.project
        if project is None:
            return []
        videos = [t for t in project.tracks if t.kind is TrackKind.VIDEO]
        audios = [t for t in project.tracks if t.kind is TrackKind.AUDIO]
        return list(reversed(videos)) + audios

    def _track_y_bounds(self, visual_index: int) -> tuple[float, float]:
        top = float(RULER_HEIGHT_PX + visual_index * (TRACK_HEIGHT_PX + TRACK_GAP_PX))
        return top, top + TRACK_HEIGHT_PX

    def _track_at_y(self, y_px: float) -> Track | None:
        if y_px < RULER_HEIGHT_PX:
            return None
        idx = int((y_px - RULER_HEIGHT_PX) // (TRACK_HEIGHT_PX + TRACK_GAP_PX))
        tracks = self._visual_tracks()
        if 0 <= idx < len(tracks):
            return tracks[idx]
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

    def _snap_targets(self, *, exclude_clip_id: str | None = None) -> list[float]:
        targets = [0.0, self._owner.playhead_seconds]
        project = self._owner.project
        if project is None:
            return targets
        for track in project.tracks:
            for clip in track.clips:
                if exclude_clip_id is not None and clip.id == exclude_clip_id:
                    continue
                targets.append(clip.timeline_start)
                targets.append(clip.timeline_end)
        return targets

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

        # Track lanes, headers, and clips
        tracks = self._visual_tracks()
        selected_id = self._owner.selected_clip_id
        for idx, track in enumerate(tracks):
            top, bottom = self._track_y_bounds(idx)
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
            painter.save()
            painter.setClipRect(QRectF(header_w, top, max(0.0, w - header_w), TRACK_HEIGHT_PX))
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
                            vis_in = clip.source_in + frac0 * clip.duration
                            vis_dur = max(1e-6, (frac1 - frac0) * clip.duration)
                            span_px = vis_x1 - vis_x0
                            cols = max(1, int(math.ceil(span_px / 2.0)))
                            env = wf.slice_for_clip(vis_in, vis_dur, cols)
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

                label = Path(clip.source_path).name
                if track.kind is TrackKind.VIDEO and clip.blend_mode is not BlendMode.NORMAL:
                    label = f"{label} [{clip.blend_mode.value}]"
                if clip.muted or track.muted:
                    label = f"{label} (Muted)"
                painter.setFont(QFont("Segoe UI", 8))
                painter.setPen(QColor("#f1f5f9"))
                painter.drawText(
                    rect.adjusted(7.0, 0.0, -7.0, 0.0),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    label,
                )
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

        # Ruler scrub
        if y <= RULER_HEIGHT_PX:
            self._drag_mode = "scrub"
            self._owner.set_playhead(self._scale.x_to_time(x), emit_signal=True)
            return

        hit = self._hit_test_clip(x, y)
        if hit is not None:
            _track, clip, mode = hit
            self._owner.select_clip(clip.id)
            self._drag_mode = mode
            self._drag_clip_id = clip.id
            self._drag_before_dict = self._owner.project.to_dict()
            self._drag_grab_offset_sec = self._scale.x_to_time(x) - clip.timeline_start
            return

        # Empty track lane: clear selection & scrub playhead
        self._owner.select_clip(None)
        self._drag_mode = "scrub"
        self._owner.set_playhead(self._scale.x_to_time(x), emit_signal=True)

    def mouseMoveEvent(self, event: Any) -> None:
        x = float(event.position().x())
        y = float(event.position().y())
        project = self._owner.project
        if project is None:
            return

        if self._drag_mode == "scrub":
            self._owner.set_playhead(self._scale.x_to_time(x), emit_signal=True)
            return

        if self._drag_mode == "move" and self._drag_clip_id is not None:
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
            is_image, _max_dur = self._media_flags(clip.source_path)
            if trim_clip_left(
                project,
                clip.id,
                desired,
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
        hit = self._hit_test_clip(x, y)
        if hit is not None and hit[2] in ("trim_left", "trim_right"):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: Any) -> None:
        del event
        if (
            self._drag_mode in ("move", "trim_left", "trim_right")
            and self._drag_before_dict is not None
            and self._owner.project is not None
        ):
            after_dict = self._owner.project.to_dict()
            if after_dict != self._drag_before_dict:
                desc = {
                    "move": "Move clip",
                    "trim_left": "Trim clip start",
                    "trim_right": "Trim clip end",
                }[self._drag_mode]
                self._owner.commit_live_mutation(
                    self._drag_before_dict,
                    after_dict,
                    self._drag_clip_id,
                    self._drag_clip_id,
                    desc,
                )
        self._drag_mode = None
        self._drag_clip_id = None
        self._drag_before_dict = None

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
    """Bottom multi-track timeline (V4-V1, A1-A2) with zoom, snap, and undo integration."""

    playheadChanged = Signal(float)
    selectionChanged = Signal(object)
    projectMutated = Signal(dict, dict, object, object, str)
    liveRefreshRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panelCard")

        self._scale = TimelineScale(pixels_per_second=100.0)
        self._project: Project | None = None
        self._media_catalog: Mapping[str, MediaInfo] = {}
        self._playhead_sec: float = 0.0
        self._selected_clip_id: str | None = None
        self._snap_enabled: bool = True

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
        self._delete_btn.clicked.connect(self.delete_selected_clip)
        toolbar.addWidget(self._delete_btn)

        self._snap_btn = QPushButton("Snap")
        self._snap_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._snap_btn.setCheckable(True)
        self._snap_btn.setChecked(True)
        self._snap_btn.toggled.connect(self._on_snap_toggled)
        toolbar.addWidget(self._snap_btn)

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
        min_h = RULER_HEIGHT_PX + 6 * (TRACK_HEIGHT_PX + TRACK_GAP_PX) + 4
        self._canvas.setMinimumHeight(min_h)
        layout.addWidget(self._canvas, 1)

        self._hscroll = QScrollBar(Qt.Orientation.Horizontal, self)
        self._hscroll.valueChanged.connect(self._on_scroll_changed)
        layout.addWidget(self._hscroll)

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
        self.sync_zoom_and_scroll()

    def set_media_catalog(self, media_catalog: Mapping[str, MediaInfo]) -> None:
        self._media_catalog = media_catalog

    def set_playhead(self, seconds: float, *, emit_signal: bool = False) -> None:
        self._playhead_sec = max(0.0, float(seconds))
        self._canvas.update()
        if emit_signal:
            self.playheadChanged.emit(self._playhead_sec)

    def select_clip(self, clip_id: str | None) -> None:
        if self._selected_clip_id != clip_id:
            self._selected_clip_id = clip_id
            self.selectionChanged.emit(clip_id)
        self._canvas.update()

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
        vp_w = max(int(self._scale.header_width_px + 100), self._canvas.width())
        content_w = self._scale.content_width_px(duration, viewport_width_px=vp_w)
        track_vp = max(1, int(math.floor(vp_w - self._scale.header_width_px)))
        max_scroll = max(0, content_w - track_vp)

        self._scale.set_scroll_x(min(self._scale.scroll_x_px, float(max_scroll)))
        with QSignalBlocker(self._hscroll):
            self._hscroll.setRange(0, max_scroll)
            self._hscroll.setPageStep(track_vp)
            self._hscroll.setValue(int(round(self._scale.scroll_x_px)))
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
