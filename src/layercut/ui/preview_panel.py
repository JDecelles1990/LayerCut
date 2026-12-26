"""Live video preview monitor with GLSL/CPU QStackedWidget and transport controls."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from layercut.core.media_probe import MediaInfo
from layercut.core.models import (
    Project,
    ResolutionPreset,
    TrackKind,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    is_clip_active_at_time,
)
from layercut.preview.audio_player import PreviewAudioPlayer, audio_state_signature
from layercut.preview.callout_renderer import build_callout_layer_frames
from layercut.preview.compositor import LayerFrame, composite_layers_cpu, compute_preview_render_size
from layercut.preview.gl_preview import (
    CpuPreviewCanvas,
    GLPreviewWidget,
    PreviewDecodeWorker,
    probe_opengl_33_available,
)
from layercut.ui.preview_overlay import PreviewOverlayWidget
from layercut.ui.theme import format_timecode

PRESET_OPTIONS: tuple[tuple[str, ResolutionPreset, int], ...] = (
    ("16:9 • 720p 30fps", ResolutionPreset.HD_720P, 30),
    ("16:9 • 720p 60fps", ResolutionPreset.HD_720P, 60),
    ("16:9 • 1080p 30fps", ResolutionPreset.FHD_1080P, 30),
    ("16:9 • 1080p 60fps", ResolutionPreset.FHD_1080P, 60),
    ("9:16 • 720p 30fps", ResolutionPreset.HD_720P_9X16, 30),
    ("9:16 • 720p 60fps", ResolutionPreset.HD_720P_9X16, 60),
    ("9:16 • 1080p 30fps", ResolutionPreset.FHD_1080P_9X16, 30),
    ("9:16 • 1080p 60fps", ResolutionPreset.FHD_1080P_9X16, 60),
)


class _ViewportContainer(QWidget):
    """Stacks QStackedWidget beneath a full-rect transparent PreviewOverlayWidget."""

    def __init__(
        self,
        stack: QStackedWidget,
        overlay: PreviewOverlayWidget,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._stack = stack
        self._overlay = overlay
        self._stack.setParent(self)
        self._overlay.setParent(self)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._overlay.raise_()

    def _sync_geometry(self) -> None:
        rect = self.rect()
        self._stack.setGeometry(rect)
        self._overlay.setGeometry(rect)
        self._overlay.raise_()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._sync_geometry()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._sync_geometry()


class PreviewPanel(QFrame):
    """Top-center preview monitor combining GLSL/CPU canvas, overlay, and Transport Bar."""

    playheadChanged = Signal(float)
    presetChanged = Signal(object, int)
    clipSelected = Signal(object)
    calloutSelected = Signal(object)
    calloutDropRequested = Signal(float, float)
    calloutDropArmedChanged = Signal(bool)
    addTextRequested = Signal()
    trackPickRequested = Signal(float, float, float, float)
    trackPickArmedChanged = Signal(bool)
    liveTransformChanged = Signal()
    transformDragCommitted = Signal(dict, dict, object, object, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panelCard")

        self._project: Project | None = None
        self._media_catalog: Mapping[str, MediaInfo] = {}
        self._playhead_sec: float = 0.0
        self._playing: bool = False
        self._last_tick_mono: float = 0.0
        self._generation_id: int = 0
        self._in_tick_advance: bool = False
        self._playback_snapshot: Project | None = None
        self._last_presented_key: tuple[int, int] | None = None
        self._last_audio_sig: tuple[Any, ...] = ()
        self._track_pick_armed: bool = False
        self._cached_video_frame: tuple[float, tuple[int, int], list[LayerFrame]] | None = None
        self._use_cpu_fallback: bool = not probe_opengl_33_available()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("Program Monitor")
        title.setObjectName("panelTitle")
        header.addWidget(title)
        header.addStretch(1)

        self._backend_badge = QLabel("CPU" if self._use_cpu_fallback else "GLSL 3.3")
        self._backend_badge.setObjectName("badgeLabel")
        header.addWidget(self._backend_badge)

        self._preset_combo = QComboBox()
        self._preset_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for label, preset, fps in PRESET_OPTIONS:
            self._preset_combo.addItem(label, (preset.value, int(fps)))
        self._preset_combo.currentIndexChanged.connect(self._on_preset_combo_changed)
        header.addWidget(self._preset_combo)
        layout.addLayout(header)

        self._stack = QStackedWidget()
        self._gl_canvas = GLPreviewWidget(self)
        self._gl_canvas.glFailed.connect(self._on_gl_failed)
        self._cpu_canvas = CpuPreviewCanvas(self)
        self._stack.addWidget(self._gl_canvas)
        self._stack.addWidget(self._cpu_canvas)
        self._stack.setCurrentIndex(1 if self._use_cpu_fallback else 0)

        self._overlay = PreviewOverlayWidget(self)
        self._overlay.clipSelected.connect(self.clipSelected.emit)
        self._overlay.calloutSelected.connect(self.calloutSelected.emit)
        self._overlay.calloutDropRequested.connect(self.calloutDropRequested.emit)
        self._overlay.trackPickRequested.connect(self.trackPickRequested.emit)
        self._overlay.liveTransformChanged.connect(self.liveTransformChanged.emit)
        self._overlay.transformDragCommitted.connect(self.transformDragCommitted.emit)
        self._overlay.set_alpha_sampler(self.sample_clip_alpha)
        self._viewport_container = _ViewportContainer(self._stack, self._overlay, self)
        layout.addWidget(self._viewport_container, 1)

        transport = QHBoxLayout()
        transport.setSpacing(6)

        self._step_back_btn = QPushButton("◀ 1f")
        self._step_back_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._step_back_btn.setToolTip("Step backward 1 frame (Left)")
        self._step_back_btn.clicked.connect(lambda: self.step_frames(-1))
        transport.addWidget(self._step_back_btn)

        self._play_btn = QPushButton("▶ Play")
        self._play_btn.setObjectName("primaryButton")
        self._play_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._play_btn.setToolTip("Play / Pause (Space)")
        self._play_btn.clicked.connect(self.toggle_play)
        transport.addWidget(self._play_btn)

        self._step_fwd_btn = QPushButton("1f ▶")
        self._step_fwd_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._step_fwd_btn.setToolTip("Step forward 1 frame (Right)")
        self._step_fwd_btn.clicked.connect(lambda: self.step_frames(1))
        transport.addWidget(self._step_fwd_btn)

        self._callout_pin_btn = QPushButton("📍 Callout Pin (P)")
        self._callout_pin_btn.setObjectName("pinActionButton")
        self._callout_pin_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_pin_btn.setCheckable(True)
        self._callout_pin_btn.setToolTip("Arm callout pin placement, then click the video frame (P)")
        self._callout_pin_btn.toggled.connect(self._on_callout_pin_toggled)
        transport.addWidget(self._callout_pin_btn)

        self._add_text_btn = QPushButton("T Add Text (T)")
        self._add_text_btn.setObjectName("pinActionButton")
        self._add_text_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._add_text_btn.setToolTip("Add centered on-video text overlay at playhead (T)")
        self._add_text_btn.clicked.connect(self._on_add_text_clicked)
        transport.addWidget(self._add_text_btn)

        transport.addStretch(1)

        self._timecode_label = QLabel("00:00:00:00")
        self._timecode_label.setObjectName("timecodeLabel")
        transport.addWidget(self._timecode_label)

        layout.addLayout(transport)

        self._worker = PreviewDecodeWorker(self)
        self._worker.frameReady.connect(self._on_frame_ready)
        self._worker.prefetchAvailable.connect(self._on_prefetch_available)
        self._worker.start()

        self._audio_player = PreviewAudioPlayer(self)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(16)
        self._play_timer.timeout.connect(self._on_playback_tick)

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def playhead_seconds(self) -> float:
        return self._playhead_sec

    @property
    def is_using_cpu_fallback(self) -> bool:
        return self._use_cpu_fallback

    @property
    def overlay(self) -> PreviewOverlayWidget:
        return self._overlay

    @property
    def is_callout_drop_armed(self) -> bool:
        return self._callout_pin_btn.isChecked()

    @property
    def is_track_pick_armed(self) -> bool:
        return self._track_pick_armed

    def set_callout_drop_armed(self, armed: bool) -> None:
        flag = bool(armed)
        if flag and self._track_pick_armed:
            self.set_track_pick_armed(False)
        if self._callout_pin_btn.isChecked() != flag:
            blocker = QSignalBlocker(self._callout_pin_btn)
            self._callout_pin_btn.setChecked(flag)
            _ = blocker
            self._overlay.set_callout_drop_armed(flag)
            self.calloutDropArmedChanged.emit(flag)
        else:
            self._overlay.set_callout_drop_armed(flag)

    def toggle_callout_drop_armed(self) -> None:
        self.set_callout_drop_armed(not self.is_callout_drop_armed)

    def _on_callout_pin_toggled(self, checked: bool) -> None:
        if checked and self._track_pick_armed:
            self.set_track_pick_armed(False)
        self._overlay.set_callout_drop_armed(checked)
        self.calloutDropArmedChanged.emit(checked)

    def _on_add_text_clicked(self) -> None:
        if self.is_callout_drop_armed:
            self.set_callout_drop_armed(False)
        if self._track_pick_armed:
            self.set_track_pick_armed(False)
        self.addTextRequested.emit()

    def set_track_pick_armed(self, armed: bool, *, prompt: str | None = None) -> None:
        flag = bool(armed)
        if flag and self.is_callout_drop_armed:
            self.set_callout_drop_armed(False)
        changed = self._track_pick_armed != flag
        self._track_pick_armed = flag
        self._overlay.set_track_pick_armed(flag, prompt=prompt)
        if changed:
            self.trackPickArmedChanged.emit(flag)

    def set_selected_clip(self, clip_id: str | None) -> None:
        self._overlay.set_selected_clip(clip_id)

    def set_selected_callout(self, callout_id: str | None) -> None:
        self._overlay.set_selected_callout(callout_id)

    def set_project(
        self,
        project: Project,
        media_catalog: Mapping[str, MediaInfo] | None = None,
    ) -> None:
        """Bind project state and refresh preset selector + rendered preview frame."""
        self._project = project
        self._cached_video_frame = None
        if media_catalog is not None:
            self._media_catalog = media_catalog
        self._overlay.set_project(project, self._media_catalog)
        self._sync_preset_combo()
        self._update_timecode_label()
        self.notify_project_edited()
        self.request_refresh()

    def set_media_catalog(self, media_catalog: Mapping[str, MediaInfo]) -> None:
        self._cached_video_frame = None
        self._media_catalog = media_catalog
        self._overlay.set_media_catalog(media_catalog)
        self.request_refresh()

    def notify_project_edited(self) -> None:
        """Resync preview audio during playback only when audio-relevant project state changes."""
        if not self._playing or self._project is None:
            return
        new_sig = audio_state_signature(self._project)
        if new_sig != self._last_audio_sig:
            self._last_audio_sig = new_sig
            snapshot = Project.from_dict(self._project.to_dict())
            self._audio_player.resync(snapshot, self._playhead_sec)

    def set_playhead(self, seconds: float, *, emit_signal: bool = False) -> None:
        """Update playhead position, timecode readout, and schedule async decode."""
        clamped = max(0.0, float(seconds))
        if abs(clamped - self._playhead_sec) > 1e-6:
            self._cached_video_frame = None
        self._playhead_sec = clamped
        self._overlay.set_playhead(clamped)
        self._update_timecode_label()
        if self._playing and not self._in_tick_advance and self._project is not None:
            snapshot = Project.from_dict(self._project.to_dict())
            self._last_audio_sig = audio_state_signature(snapshot)
            self._audio_player.resync(snapshot, clamped)
        self.request_refresh()
        if emit_signal:
            self.playheadChanged.emit(clamped)

    def toggle_play(self) -> None:
        if self._playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self._project is None or self._playing:
            return
        total = self._project.duration
        if total <= 0.0:
            return
        if self._playhead_sec >= total:
            self.set_playhead(0.0, emit_signal=True)
        self._playing = True
        self._last_tick_mono = time.monotonic()
        self._generation_id += 1
        snapshot = Project.from_dict(self._project.to_dict())
        self._playback_snapshot = snapshot
        self._last_presented_key = None
        self._last_audio_sig = audio_state_signature(snapshot)
        self._audio_player.play(snapshot, self._playhead_sec)
        self._worker.start_playback(
            self._generation_id,
            snapshot,
            self._playhead_sec,
            self._media_catalog,
            use_cpu_composite=self._use_cpu_fallback,
        )
        self._play_btn.setText("⏸ Pause")
        self._play_timer.start()
        self._try_present_playback_frame()

    def pause(self) -> None:
        if not self._playing:
            return
        self._playing = False
        self._playback_snapshot = None
        self._last_presented_key = None
        self._play_timer.stop()
        self._audio_player.pause()
        self._worker.stop_playback()
        self._play_btn.setText("▶ Play")

    def step_frames(self, delta_frames: int) -> None:
        """Pause playback and step playhead by delta_frames at the project fps."""
        self.pause()
        fps = self._project.fps if self._project is not None else 30
        step = float(delta_frames) / float(max(1, fps))
        target = max(0.0, self._playhead_sec + step)
        if self._project is not None and self._project.duration > 0.0:
            target = min(target, self._project.duration)
        self.set_playhead(target, emit_signal=True)

    def request_refresh(self) -> None:
        """Enqueue a coalesced background decode or update live playback prefetch snapshot."""
        if self._project is None:
            return
        self._generation_id += 1
        snapshot = Project.from_dict(self._project.to_dict())
        if self._playing:
            self._playback_snapshot = snapshot
            self._last_presented_key = None
            self._worker.start_playback(
                self._generation_id,
                snapshot,
                self._playhead_sec,
                self._media_catalog,
                use_cpu_composite=self._use_cpu_fallback,
            )
            return
        callout_layers = build_callout_layer_frames(snapshot, self._playhead_sec)
        self._worker.request_render(
            self._generation_id,
            snapshot,
            self._playhead_sec,
            self._media_catalog,
            use_cpu_composite=self._use_cpu_fallback,
            extra_top_layers=callout_layers,
        )

    def sample_clip_alpha(self, clip_id: str, clip_u: float, clip_v: float) -> float | None:
        """Sample normalized opacity [0..1] for clip_id at local UV from cached preview frame."""
        cached = self._cached_video_frame
        if cached is None or self._project is None:
            return None
        ts_key, canvas_size, cached_layers = cached
        if (
            abs(ts_key - round(self._playhead_sec, 6)) > 1e-6
            or canvas_size != self._project.resolution.dimensions
        ):
            return None
        target: LayerFrame | None = None
        for layer in cached_layers:
            if layer.source_clip_id == clip_id:
                target = layer
                break
        if target is None:
            return None
        if not (0.0 <= clip_u <= 1.0 and 0.0 <= clip_v <= 1.0):
            return 0.0
        rgba = target.rgba
        if rgba.size == 0:
            return 0.0
        h, w = rgba.shape[:2]
        ix = min(w - 1, max(0, int(clip_u * w)))
        iy = min(h - 1, max(0, int(clip_v * h)))
        alpha = float(rgba[iy, ix, 3]) / 255.0 if (rgba.ndim == 3 and rgba.shape[2] >= 4) else 1.0
        cutout = target.cutout
        if (
            cutout is not None
            and cutout.enabled
            and cutout.remove_background
            and target.matte is not None
            and target.matte.size > 0
        ):
            matte = target.matte
            mh, mw = matte.shape[:2]
            mx = min(mw - 1, max(0, int(clip_u * mw)))
            my = min(mh - 1, max(0, int(clip_v * mh)))
            m_val = float(matte[my, mx, 0] if matte.ndim == 3 else matte[my, mx]) / 255.0
            lo = float(cutout.matte_threshold) - 0.1
            alpha *= min(1.0, max(0.0, (m_val - lo) * 5.0))
        return alpha

    def refresh_live_transforms(self) -> None:
        """Re-composite cached video layers + callouts synchronously during live drag."""
        if self._project is None:
            return
        if self._playing or self._cached_video_frame is None:
            self.request_refresh()
            return

        ts_key, cached_canvas, cached_video_layers = self._cached_video_frame
        canvas_size = self._project.resolution.dimensions
        t = self._playhead_sec
        if abs(ts_key - round(t, 6)) > 1e-6 or cached_canvas != canvas_size:
            self.request_refresh()
            return

        active_clips: list[Any] = []
        for track in self._project.tracks:
            if track.kind is not TrackKind.VIDEO or not track.visible:
                continue
            for clip in sorted(track.clips, key=lambda c: (c.timeline_start, c.id)):
                if is_clip_active_at_time(clip, t, track.clips):
                    active_clips.append(clip)

        cached_by_id = {
            layer.source_clip_id: layer
            for layer in cached_video_layers
            if layer.source_clip_id is not None
        }
        updated_layers: list[LayerFrame] = []
        for clip in active_clips:
            op = evaluate_clip_opacity(clip, t)
            if op <= 0.0:
                continue
            base_layer = cached_by_id.get(clip.id)
            if base_layer is None:
                self.request_refresh()
                return
            updated_layers.append(
                replace(
                    base_layer,
                    blend_mode=clip.blend_mode,
                    opacity=op,
                    transform=evaluate_clip_transform(clip, t),
                    color_grade=clip.color_grade,
                    video_fx=clip.video_fx,
                )
            )

        updated_layers.extend(build_callout_layer_frames(self._project, t))
        if self._use_cpu_fallback:
            self._cpu_canvas.set_frame_layers(updated_layers, canvas_size)
        else:
            self._gl_canvas.set_frame_layers(updated_layers, canvas_size)

    def register_proxy(self, source_path: str, proxy_path: str) -> None:
        """Hot-swap a finished upright editing proxy into the preview decoder."""
        self._cached_video_frame = None
        self._worker.register_proxy(source_path, proxy_path)

    def register_retimed_proxy(self, cache_key: Any, proxy_path: str) -> None:
        """Hot-swap a finished retimed/reversed preview cache and refresh frame."""
        self._cached_video_frame = None
        self._worker.register_retimed_proxy(cache_key, proxy_path)
        self.request_refresh()

    def set_use_proxies(self, enabled: bool) -> None:
        """Toggle fast editing proxy decoding and refresh preview."""
        self._cached_video_frame = None
        self._worker.set_use_proxies(enabled)
        self.request_refresh()

    def _on_prefetch_available(self, gen_id: int) -> None:
        if self._playing and gen_id == self._generation_id:
            self._try_present_playback_frame()

    def _try_present_playback_frame(self) -> None:
        if not self._playing or self._playback_snapshot is None:
            return
        snap = self._playback_snapshot
        fps = max(1, int(snap.fps))
        target_idx = max(0, int(round(self._playhead_sec * fps)))
        gen_id = self._generation_id
        if self._last_presented_key == (gen_id, target_idx):
            return

        pf = self._worker.pop_playback_frame(gen_id, target_idx)
        if pf is None or (gen_id, pf.frame_index) == self._last_presented_key:
            return

        self._last_presented_key = (gen_id, pf.frame_index)
        layers = list(pf.layers)
        cpu_rgba = pf.cpu_rgba
        if snap.callouts:
            callout_layers = build_callout_layer_frames(snap, pf.timestamp_sec)
            if callout_layers:
                layers.extend(callout_layers)
                cpu_rgba = None
        if self._use_cpu_fallback and cpu_rgba is None:
            render_size = compute_preview_render_size(pf.canvas_size)
            cpu_rgba = composite_layers_cpu(layers, pf.canvas_size, render_size=render_size)

        self._worker.frameReady.emit(gen_id, layers, pf.canvas_size, cpu_rgba)

    def _on_playback_tick(self) -> None:
        if not self._playing or self._project is None:
            return
        now = time.monotonic()
        dt = max(0.0, now - self._last_tick_mono)
        self._last_tick_mono = now
        audio_t = self._audio_player.current_time_seconds()
        next_t = max(self._playhead_sec, audio_t) if audio_t is not None else (self._playhead_sec + dt)
        total = self._project.duration
        if total <= 0.0:
            self.pause()
            return
        if next_t >= total:
            self.pause()
            self.set_playhead(total, emit_signal=True)
            return

        self._in_tick_advance = True
        try:
            self._playhead_sec = next_t
            self._overlay.set_playhead(next_t)
            self._update_timecode_label()
            self._worker.advance_playhead(next_t)
            self._try_present_playback_frame()
            self.playheadChanged.emit(next_t)
        finally:
            self._in_tick_advance = False

    def _on_frame_ready(
        self,
        gen_id: int,
        layers: object,
        canvas_size: tuple[int, int],
        cpu_rgba: object,
    ) -> None:
        if gen_id < self._generation_id:
            return
        if not self._playing and isinstance(layers, list):
            self._cached_video_frame = (
                round(self._playhead_sec, 6),
                canvas_size,
                [
                    layer
                    for layer in layers
                    if isinstance(layer, LayerFrame) and layer.source_clip_id is not None
                ],
            )
        if self._use_cpu_fallback:
            if cpu_rgba is not None:
                self._cpu_canvas.set_composited_rgba(cpu_rgba, canvas_size)
            else:
                self._cpu_canvas.set_frame_layers(layers, canvas_size)
        else:
            self._gl_canvas.set_frame_layers(layers, canvas_size)

    def _on_gl_failed(self, reason: str) -> None:
        del reason
        self._use_cpu_fallback = True
        self._backend_badge.setText("CPU")
        self._stack.setCurrentIndex(1)
        self._overlay.raise_()
        self.request_refresh()

    def _sync_preset_combo(self) -> None:
        if self._project is None:
            return
        blocker = QSignalBlocker(self._preset_combo)
        for idx, (_label, preset, fps) in enumerate(PRESET_OPTIONS):
            if preset is self._project.resolution and fps == self._project.fps:
                self._preset_combo.setCurrentIndex(idx)
                break
        _ = blocker

    def _on_preset_combo_changed(self, index: int) -> None:
        data = self._preset_combo.itemData(index)
        if isinstance(data, tuple) and len(data) == 2:
            raw_preset, raw_fps = data
            try:
                preset = ResolutionPreset(str(raw_preset))
            except ValueError:
                return
            self.presetChanged.emit(preset, int(raw_fps))

    def _update_timecode_label(self) -> None:
        fps = self._project.fps if self._project is not None else 30
        self._timecode_label.setText(format_timecode(self._playhead_sec, fps))

    def shutdown(self) -> None:
        """Stop playback timer, audio player, and background decode worker cleanly."""
        self.pause()
        self._audio_player.shutdown()
        self._worker.shutdown()
