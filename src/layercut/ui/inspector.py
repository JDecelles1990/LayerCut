"""Clip Inspector panel editing BlendMode, Opacity, Transform, Volume, and Mute."""

from __future__ import annotations

import inspect
import math
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from layercut.ai import (
    HandDetector,
    HandLandmarkTrackerEngine,
    MatteCancelledError,
    MatteEngine,
    MatteProgress,
    ObjectTrackerEngine,
    OnnxHandDetector,
    OpenCvTrackerEngine,
    RvmOnnxMatteEngine,
    TrackingCancelledError,
    TrackProgress,
    TrackSelection,
    append_ai_cutout_log,
    ensure_hand_models,
    ensure_rvm_model,
    matte_cache_path,
    probe_ai_provider_label,
    probe_hand_tracker_available,
    probe_tracker_available,
)
from layercut.core.editing import (
    TextPreset,
    apply_callout_text_preset,
    compute_fill_frame_scale,
    find_adjacent_callout_keyframe_time,
    find_adjacent_keyframe_time,
    find_callout_keyframe_at,
    find_clip_and_track,
    find_clip_keyframe_at,
    remove_callout_keyframe_at,
    remove_clip_keyframe_at,
    set_clip_reversed,
    set_clip_speed,
    upsert_callout_keyframe,
    upsert_clip_keyframe,
)
from layercut.core.media_probe import IMAGE_EXTENSIONS, MediaInfo
from layercut.core.models import (
    MAX_CLIP_SPEED,
    MAX_LETTER_SPACING,
    MAX_ROTATION_DEG,
    MAX_STROKE_WIDTH,
    MIN_CLIP_SPEED,
    MIN_LETTER_SPACING,
    MIN_ROTATION_DEG,
    BlendMode,
    CalloutStyle,
    CanvasCallout,
    Clip,
    ColorGrade,
    CutoutMode,
    HandAnchor,
    HandSide,
    Project,
    SmoothSlowMoMode,
    TextAlign,
    Track,
    TrackKind,
    TrackerMode,
    Transform,
    VideoFx,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
    evaluate_callout_text_color,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    format_hex_rgb,
    parse_hex_rgb,
    resolve_callout_attachment,
)
from layercut.preview.beat_detector import (
    BeatDetectCancelledError,
    BeatDetectProgress,
    detect_audio_beats,
)
from layercut.preview.callout_renderer import (
    font_choices,
    import_custom_font,
    is_font_available,
)
from layercut.preview.proxy_decoder import make_retimed_preview_key, needs_retimed_preview_cache
from layercut.preview.proxy_generator import (
    ProxyCancelledError,
    generate_retimed_preview_clip,
)
from layercut.ui.theme import format_timecode

CALLOUT_ACCENT_PRESETS: tuple[tuple[str, str], ...] = (
    ("Amber", "#f59e0b"),
    ("Red", "#ef4444"),
    ("Blue", "#3b82f6"),
    ("Emerald", "#10b981"),
    ("Purple", "#a855f7"),
    ("Cyan", "#06b6d4"),
)

CALLOUT_TEXT_COLOR_PRESETS: tuple[tuple[str, str], ...] = (
    ("White", "#ffffff"),
    ("Black", "#000000"),
    ("Yellow", "#facc15"),
    ("Cyan", "#22d3ee"),
    ("Pink", "#f472b6"),
    ("Lime", "#a3e635"),
)

NEON_OUTLINE_PRESETS: tuple[tuple[str, str], ...] = (
    ("Cyan", "#00f5ff"),
    ("Magenta", "#ff00aa"),
    ("Lime", "#a3e635"),
    ("Amber", "#f59e0b"),
    ("White", "#ffffff"),
)


class CutoutWorker(QThread):
    """Background worker ensuring RVM/Hand model weights and running AI matte inference."""

    progressChanged = Signal(str, object)
    matteReady = Signal(str, str, str, str, str)
    matteCancelled = Signal(str)
    matteFailed = Signal(str, str)

    def __init__(
        self,
        clip_id: str,
        source_path: str,
        output_matte_path: Path,
        media_info: MediaInfo | None,
        cancel_event: threading.Event,
        engine_factory: Callable[[], MatteEngine] | None = None,
        cutout_mode: CutoutMode = CutoutMode.BODY,
        hand_detector_factory: Callable[[], HandDetector] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._clip_id = clip_id
        self._source_path = source_path
        self._output_matte_path = Path(output_matte_path)
        self._media_info = media_info
        self._cancel_event = cancel_event
        self._engine_factory = engine_factory
        self._cutout_mode = CutoutMode(cutout_mode)
        self._hand_detector_factory = hand_detector_factory

    def run(self) -> None:
        try:
            provider_guess = probe_ai_provider_label()

            def _on_dl(downloaded: int, total: int) -> None:
                frac = (
                    min(1.0, downloaded / float(total))
                    if total > 0
                    else 0.0
                )
                self.progressChanged.emit(
                    self._clip_id,
                    MatteProgress(
                        stage="downloading",
                        frame_index=downloaded,
                        total_frames=total,
                        fraction=frac,
                        fps=0.0,
                        eta_seconds=None,
                        provider_label=provider_guess,
                    ),
                )

            hand_det: HandDetector | None = None
            if self._cutout_mode in (CutoutMode.BODY_PLUS_HANDS, CutoutMode.HANDS_ONLY):
                if self._hand_detector_factory is not None:
                    hand_det = self._hand_detector_factory()

            if self._engine_factory is not None:
                engine = self._engine_factory()
                gen_params = inspect.signature(engine.generate_matte).parameters
                kwargs: dict[str, Any] = {
                    "media_info": self._media_info,
                    "on_progress": lambda p: self.progressChanged.emit(self._clip_id, p),
                    "cancel_event": self._cancel_event,
                }
                if "cutout_mode" in gen_params:
                    kwargs["cutout_mode"] = self._cutout_mode
                if "hand_detector" in gen_params and hand_det is not None:
                    kwargs["hand_detector"] = hand_det
                out_path = engine.generate_matte(
                    self._source_path,
                    self._output_matte_path,
                    **kwargs,
                )
            else:
                if (
                    self._cutout_mode in (CutoutMode.BODY_PLUS_HANDS, CutoutMode.HANDS_ONLY)
                    and hand_det is None
                ):
                    palm_path, handpose_path = ensure_hand_models(
                        on_progress=_on_dl,
                        cancel_event=self._cancel_event,
                    )
                    hand_det = OnnxHandDetector(
                        palm_model_path=palm_path,
                        handpose_model_path=handpose_path,
                    )

                rvm_path: Path | None = None
                if self._cutout_mode in (CutoutMode.BODY, CutoutMode.BODY_PLUS_HANDS):
                    rvm_path = ensure_rvm_model(
                        on_progress=_on_dl,
                        cancel_event=self._cancel_event,
                    )

                engine = RvmOnnxMatteEngine(
                    model_path=rvm_path,
                    hand_detector=hand_det,
                )
                out_path = engine.generate_matte(
                    self._source_path,
                    self._output_matte_path,
                    media_info=self._media_info,
                    cutout_mode=self._cutout_mode,
                    hand_detector=hand_det,
                    on_progress=lambda p: self.progressChanged.emit(self._clip_id, p),
                    cancel_event=self._cancel_event,
                )
        except MatteCancelledError:
            self.matteCancelled.emit(self._clip_id)
            return
        except Exception as exc:
            tb = traceback.format_exc()
            append_ai_cutout_log(
                f"CutoutWorker failed (clip_id={self._clip_id}, source={self._source_path}, "
                f"mode={self._cutout_mode.value}):\n{tb}"
            )
            self.matteFailed.emit(self._clip_id, str(exc))
            return

        self.matteReady.emit(
            self._clip_id,
            self._source_path,
            str(out_path),
            engine.active_provider_label,
            self._cutout_mode.value,
        )


class TrackWorker(QThread):
    """Background worker running CSRT or 21-Keypoint Hand tracking off the Qt UI thread."""

    progressChanged = Signal(str, str, object)
    trackReady = Signal(str, str, list, float, bool)
    trackCancelled = Signal(str, str)
    trackFailed = Signal(str, str, str)

    def __init__(
        self,
        target_kind: str,
        target_id: str,
        ref_clip: Clip,
        selection: TrackSelection,
        canvas_size: tuple[int, int],
        media_info: MediaInfo | None,
        bidirectional: bool,
        track_scale: bool,
        cancel_event: threading.Event,
        engine_factory: Callable[[], ObjectTrackerEngine] | None = None,
        tracker_mode: TrackerMode = TrackerMode.OBJECT_CSRT,
        hand_side: HandSide = HandSide.AUTO,
        hand_anchor: HandAnchor = HandAnchor.INDEX_TIP,
        hand_detector_factory: Callable[[], HandDetector] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._target_kind = target_kind
        self._target_id = target_id
        self._ref_clip = Clip.from_dict(ref_clip.to_dict())
        self._selection = selection
        self._canvas_size = (int(canvas_size[0]), int(canvas_size[1]))
        self._media_info = media_info
        self._bidirectional = bool(bidirectional)
        self._track_scale = bool(track_scale)
        self._cancel_event = cancel_event
        self._engine_factory = engine_factory
        self._tracker_mode = TrackerMode(tracker_mode)
        self._hand_side = HandSide(hand_side)
        self._hand_anchor = HandAnchor(hand_anchor)
        self._hand_detector_factory = hand_detector_factory

    def run(self) -> None:
        try:
            if self._engine_factory is not None:
                engine = self._engine_factory()
            elif self._tracker_mode is TrackerMode.HAND_LANDMARK:
                if self._hand_detector_factory is not None:
                    detector = self._hand_detector_factory()
                else:
                    def _on_dl(downloaded: int, total: int) -> None:
                        frac = (
                            min(1.0, downloaded / float(total))
                            if total > 0
                            else 0.0
                        )
                        self.progressChanged.emit(
                            self._target_kind,
                            self._target_id,
                            TrackProgress(
                                stage="downloading",
                                completed_steps=downloaded,
                                total_steps=total,
                                fraction=frac,
                                fps=0.0,
                                direction="downloading",
                            ),
                        )

                    palm_path, handpose_path = ensure_hand_models(
                        on_progress=_on_dl,
                        cancel_event=self._cancel_event,
                    )
                    detector = OnnxHandDetector(
                        palm_model_path=palm_path,
                        handpose_model_path=handpose_path,
                    )
                engine = HandLandmarkTrackerEngine(
                    hand_detector=detector,
                    hand_side=self._hand_side,
                    hand_anchor=self._hand_anchor,
                )
            else:
                engine = OpenCvTrackerEngine()

            samples = engine.track_clip(
                self._ref_clip,
                self._selection,
                self._canvas_size,
                media_info=self._media_info,
                bidirectional=self._bidirectional,
                on_progress=lambda p: self.progressChanged.emit(
                    self._target_kind, self._target_id, p
                ),
                cancel_event=self._cancel_event,
            )
        except (TrackingCancelledError, MatteCancelledError):
            self.trackCancelled.emit(self._target_kind, self._target_id)
            return
        except Exception as exc:
            tb = traceback.format_exc()
            append_ai_cutout_log(
                f"TrackWorker failed (target={self._target_kind}:{self._target_id}, "
                f"mode={self._tracker_mode.value}):\n{tb}"
            )
            self.trackFailed.emit(self._target_kind, self._target_id, str(exc))
            return

        self.trackReady.emit(
            self._target_kind,
            self._target_id,
            list(samples),
            float(self._selection.anchor_time),
            self._track_scale,
        )


class BeatDetectWorker(QThread):
    """Background worker decoding audio via PyAV and running pure-NumPy beat detection."""

    progressChanged = Signal(str, object)
    beatsReady = Signal(str, list, float)
    beatsCancelled = Signal(str)
    beatsFailed = Signal(str, str)

    def __init__(
        self,
        clip_id: str,
        source_path: str,
        source_in: float,
        duration: float,
        timeline_start: float,
        bass_focus: bool,
        sensitivity: float,
        cancel_event: threading.Event,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._clip_id = clip_id
        self._source_path = source_path
        self._source_in = float(source_in)
        self._duration = float(duration)
        self._timeline_start = float(timeline_start)
        self._bass_focus = bool(bass_focus)
        self._sensitivity = float(sensitivity)
        self._cancel_event = cancel_event

    def run(self) -> None:
        try:
            res = detect_audio_beats(
                self._source_path,
                source_in=self._source_in,
                duration=self._duration,
                timeline_start=self._timeline_start,
                bass_focus=self._bass_focus,
                sensitivity=self._sensitivity,
                on_progress=lambda p: self.progressChanged.emit(self._clip_id, p),
                cancel_event=self._cancel_event,
            )
        except BeatDetectCancelledError:
            self.beatsCancelled.emit(self._clip_id)
            return
        except Exception as exc:
            self.beatsFailed.emit(self._clip_id, str(exc))
            return

        self.beatsReady.emit(
            self._clip_id,
            list(res.beat_times_sec),
            float(res.estimated_bpm),
        )


class RetimedPreviewWorker(QThread):
    """Background worker generating <=540p upright fastdecode preview MP4 for reversed/minterp clips."""

    proxyReady = Signal(object, str)
    proxyFailed = Signal(str, str)

    def __init__(
        self,
        clip_snapshot: Clip,
        *,
        fps: int,
        media_info: MediaInfo | None,
        cancel_event: threading.Event,
        generator_fn: Callable[..., Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._clip = Clip.from_dict(clip_snapshot.to_dict())
        self._fps = max(1, int(fps))
        self._media_info = media_info
        self._cancel_event = cancel_event
        self._generator_fn = generator_fn if generator_fn is not None else generate_retimed_preview_clip

    def run(self) -> None:
        if self._cancel_event.is_set():
            return
        try:
            res = self._generator_fn(
                self._clip.source_path,
                self._clip,
                media_info=self._media_info,
                fps=self._fps,
                cancel_event=self._cancel_event,
            )
        except ProxyCancelledError:
            return
        except Exception as exc:
            self.proxyFailed.emit(self._clip.id, str(exc))
            return

        if res is not None and not self._cancel_event.is_set():
            key, path = res
            self.proxyReady.emit(key, str(path))


class ClipInspectorWidget(QFrame):
    """Top-right Inspector editing selected Clip or CanvasCallout properties."""

    clipEdited = Signal(dict, str, str)
    cutoutGenerated = Signal(str, str, str, str, str)
    calloutEdited = Signal(dict, str, str)
    calloutDeleteRequested = Signal(str)
    trackPickToggled = Signal(bool)
    autoTrackHandRequested = Signal()
    trackCompleted = Signal(str, str, list, float, bool)
    clearTrackPinsRequested = Signal(str, str)
    beatsDetected = Signal(str, list, float)
    clearBeatsRequested = Signal()
    beatBusyChanged = Signal(bool)
    playheadJumpRequested = Signal(float)
    retimedProxyReady = Signal(object, str)
    statusMessage = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panelCard")
        self.setMinimumHeight(160)

        self._project: Project | None = None
        self._track: Track | None = None
        self._clip: Clip | None = None
        self._callout: CanvasCallout | None = None
        self._media_info: MediaInfo | None = None
        self._playhead_sec: float = 0.0
        self._matte_engine_factory: Callable[[], MatteEngine] | None = None
        self._hand_detector_factory: Callable[[], HandDetector] | None = None
        self._cutout_worker: CutoutWorker | None = None
        self._cutout_cancel_event = threading.Event()
        self._active_worker_clip_id: str | None = None
        self._ai_error_clip_id: str | None = None
        self._ai_error_text: str = ""
        self._tracker_engine_factory: Callable[[], ObjectTrackerEngine] | None = None
        self._track_worker: TrackWorker | None = None
        self._track_cancel_event = threading.Event()
        self._track_error_target_id: str | None = None
        self._track_error_text: str = ""
        self._beat_worker: BeatDetectWorker | None = None
        self._beat_cancel_event = threading.Event()
        self._beat_error_text: str = ""
        self._last_bpm: float | None = None
        self._retired_workers: list[QThread] = []
        self._retimed_worker: RetimedPreviewWorker | None = None
        self._retimed_cancel_event = threading.Event()
        self._retimed_preview_factory: Callable[..., Any] | None = None
        self._pending_retimed_clip_id: str | None = None
        self._retimed_debounce_timer = QTimer(self)
        self._retimed_debounce_timer.setSingleShot(True)
        self._retimed_debounce_timer.setInterval(150)
        self._retimed_debounce_timer.timeout.connect(self._start_pending_retimed_preview)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self._panel_title = QLabel("Clip Inspector")
        self._panel_title.setObjectName("panelTitle")
        header.addWidget(self._panel_title)
        header.addStretch(1)
        self._track_badge = QLabel("No Selection")
        self._track_badge.setObjectName("badgeLabel")
        header.addWidget(self._track_badge)
        layout.addLayout(header)

        self._scroll_area = QScrollArea(self)
        self._scroll_area.setObjectName("inspectorScroll")
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(self._scroll_area, 1)

        content = QWidget()
        content.setObjectName("inspectorScrollContent")
        outer_body = QVBoxLayout(content)
        outer_body.setContentsMargins(0, 0, 4, 0)
        outer_body.setSpacing(8)
        self._scroll_area.setWidget(content)

        self._clip_container = QWidget(content)
        body = QVBoxLayout(self._clip_container)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)
        outer_body.addWidget(self._clip_container)

        self._clip_name_label = QLabel("Select a clip on the timeline")
        self._clip_name_label.setStyleSheet("color: #94a3b8; font-weight: 600;")
        self._clip_name_label.setWordWrap(True)
        body.addWidget(self._clip_name_label)

        top_form = QFormLayout()
        top_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        top_form.setSpacing(8)

        self._blend_combo = QComboBox()
        self._blend_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for mode in BlendMode:
            self._blend_combo.addItem(mode.value.capitalize(), mode.value)
        self._blend_combo.currentIndexChanged.connect(self._on_blend_changed)
        top_form.addRow("Blend Mode", self._blend_combo)
        body.addLayout(top_form)

        # Prominent Animation Pins card placed near the top so it is always visible without scrolling
        self._pins_card = QFrame()
        self._pins_card.setObjectName("pinsCard")
        pins_layout = QVBoxLayout(self._pins_card)
        pins_layout.setContentsMargins(8, 8, 8, 8)
        pins_layout.setSpacing(6)

        pins_header = QHBoxLayout()
        self._pins_title_label = QLabel("Animation Pins: Position, Size, Rotation & Opacity")
        self._pins_title_label.setStyleSheet("color: #f8fafc; font-weight: 600; font-size: 11px;")
        pins_header.addWidget(self._pins_title_label)
        pins_header.addStretch(1)
        self._pin_count_label = QLabel("0 Pins")
        self._pin_count_label.setObjectName("pinBadgeLabel")
        pins_header.addWidget(self._pin_count_label)
        pins_layout.addLayout(pins_header)

        self._pin_status_label = QLabel("Select a video clip")
        self._pin_status_label.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        pins_layout.addWidget(self._pin_status_label)

        self._pin_add_btn = QPushButton("◆ Add/Update Pin (K)")
        self._pin_add_btn.setObjectName("pinActionButton")
        self._pin_add_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._pin_add_btn.clicked.connect(self._on_add_or_update_pin)
        pins_layout.addWidget(self._pin_add_btn)

        pins_row = QHBoxLayout()
        pins_row.setSpacing(4)
        self._pin_prev_btn = QPushButton("◀ Prev")
        self._pin_prev_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._pin_prev_btn.setToolTip("Jump to previous motion pin")
        self._pin_prev_btn.clicked.connect(self._on_prev_pin)
        pins_row.addWidget(self._pin_prev_btn)

        self._pin_next_btn = QPushButton("Next ▶")
        self._pin_next_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._pin_next_btn.setToolTip("Jump to next motion pin")
        self._pin_next_btn.clicked.connect(self._on_next_pin)
        pins_row.addWidget(self._pin_next_btn)

        self._pin_remove_btn = QPushButton("Remove Pin")
        self._pin_remove_btn.setObjectName("dangerSubtleButton")
        self._pin_remove_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._pin_remove_btn.setToolTip("Remove motion pin at current playhead")
        self._pin_remove_btn.clicked.connect(self._on_remove_pin)
        pins_row.addWidget(self._pin_remove_btn)
        pins_layout.addLayout(pins_row)
        body.addWidget(self._pins_card)

        transform_form = QFormLayout()
        transform_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        transform_form.setSpacing(8)

        # Opacity (0-100% <-> 0.0-1.0)
        opacity_row = QHBoxLayout()
        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._opacity_slider.setRange(0, 100)
        self._opacity_spin = QDoubleSpinBox()
        self._opacity_spin.setRange(0.0, 100.0)
        self._opacity_spin.setDecimals(1)
        self._opacity_spin.setSuffix("%")
        self._opacity_spin.setSingleStep(5.0)
        self._opacity_slider.valueChanged.connect(self._on_opacity_slider)
        self._opacity_spin.valueChanged.connect(self._on_opacity_spin)
        opacity_row.addWidget(self._opacity_slider, 1)
        opacity_row.addWidget(self._opacity_spin)
        transform_form.addRow("Opacity", opacity_row)

        # Scale % (1-1000% <-> Transform.scale)
        scale_row = QHBoxLayout()
        self._scale_slider = QSlider(Qt.Orientation.Horizontal)
        self._scale_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._scale_slider.setRange(10, 500)
        self._scale_spin = QDoubleSpinBox()
        self._scale_spin.setRange(1.0, 1000.0)
        self._scale_spin.setDecimals(2)
        self._scale_spin.setSuffix("%")
        self._scale_spin.setSingleStep(5.0)
        self._scale_slider.valueChanged.connect(self._on_scale_slider)
        self._scale_spin.valueChanged.connect(self._on_scale_spin)
        scale_row.addWidget(self._scale_slider, 1)
        scale_row.addWidget(self._scale_spin)
        transform_form.addRow("Scale", scale_row)

        # Offset X / Y in canvas pixels
        self._offset_x_spin = QDoubleSpinBox()
        self._offset_x_spin.setRange(-4096.0, 4096.0)
        self._offset_x_spin.setDecimals(1)
        self._offset_x_spin.setSuffix(" px")
        self._offset_x_spin.setSingleStep(5.0)
        self._offset_x_spin.valueChanged.connect(self._on_offset_x_changed)
        transform_form.addRow("Offset X", self._offset_x_spin)

        self._offset_y_spin = QDoubleSpinBox()
        self._offset_y_spin.setRange(-4096.0, 4096.0)
        self._offset_y_spin.setDecimals(1)
        self._offset_y_spin.setSuffix(" px")
        self._offset_y_spin.setSingleStep(5.0)
        self._offset_y_spin.valueChanged.connect(self._on_offset_y_changed)
        transform_form.addRow("Offset Y", self._offset_y_spin)

        rot_row = QHBoxLayout()
        self._rotation_slider = QSlider(Qt.Orientation.Horizontal)
        self._rotation_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._rotation_slider.setRange(-1800, 1800)
        self._rotation_spin = QDoubleSpinBox()
        self._rotation_spin.setRange(MIN_ROTATION_DEG, MAX_ROTATION_DEG)
        self._rotation_spin.setDecimals(1)
        self._rotation_spin.setSuffix("°")
        self._rotation_spin.setSingleStep(0.5)
        self._rotation_slider.valueChanged.connect(self._on_rotation_slider)
        self._rotation_spin.valueChanged.connect(self._on_rotation_spin)
        rot_row.addWidget(self._rotation_slider, 1)
        rot_row.addWidget(self._rotation_spin)
        transform_form.addRow("Rotation", rot_row)

        rot_quick_row = QHBoxLayout()
        rot_quick_row.setSpacing(4)
        self._rot_m90_btn = QPushButton("-90°")
        self._rot_m90_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._rot_m90_btn.clicked.connect(lambda _checked=False: self._nudge_rotation_deg(-90.0))
        self._rot_0_btn = QPushButton("0°")
        self._rot_0_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._rot_0_btn.clicked.connect(lambda _checked=False: self._apply_rotation_deg(0.0))
        self._rot_p90_btn = QPushButton("+90°")
        self._rot_p90_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._rot_p90_btn.clicked.connect(lambda _checked=False: self._nudge_rotation_deg(90.0))
        rot_quick_row.addWidget(self._rot_m90_btn)
        rot_quick_row.addWidget(self._rot_0_btn)
        rot_quick_row.addWidget(self._rot_p90_btn)
        transform_form.addRow("", rot_quick_row)
        body.addLayout(transform_form)

        fit_row = QHBoxLayout()
        fit_row.setSpacing(6)
        self._fill_frame_btn = QPushButton("Fill Frame")
        self._fill_frame_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._fill_frame_btn.setToolTip("Scale clip to cover active canvas without black bars")
        self._fill_frame_btn.clicked.connect(self._on_fill_frame)
        fit_row.addWidget(self._fill_frame_btn)

        self._reset_fit_btn = QPushButton("Reset Fit")
        self._reset_fit_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._reset_fit_btn.setToolTip("Reset scale to 100% and offsets to 0")
        self._reset_fit_btn.clicked.connect(self._on_reset_transform)
        fit_row.addWidget(self._reset_fit_btn)
        self._reset_transform_btn = self._reset_fit_btn
        body.addLayout(fit_row)

        # Speed & Reverse card inside QScrollArea
        self._speed_card = QFrame()
        self._speed_card.setObjectName("speedCard")
        speed_layout = QVBoxLayout(self._speed_card)
        speed_layout.setContentsMargins(8, 8, 8, 8)
        speed_layout.setSpacing(6)

        speed_header = QHBoxLayout()
        speed_title = QLabel("Speed & Reverse")
        speed_title.setStyleSheet("color: #f8fafc; font-weight: 600; font-size: 11px;")
        speed_header.addWidget(speed_title)
        self._speed_badge = QLabel("1.00x")
        self._speed_badge.setObjectName("speedBadgeLabel")
        speed_header.addWidget(self._speed_badge)
        speed_header.addStretch(1)
        self._reset_speed_btn = QPushButton("Reset")
        self._reset_speed_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._reset_speed_btn.clicked.connect(self._on_reset_speed)
        speed_header.addWidget(self._reset_speed_btn)
        speed_layout.addLayout(speed_header)

        speed_form = QFormLayout()
        speed_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        speed_form.setSpacing(6)

        speed_row = QHBoxLayout()
        self._speed_slider = QSlider(Qt.Orientation.Horizontal)
        self._speed_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._speed_slider.setRange(int(round(MIN_CLIP_SPEED * 100)), int(round(MAX_CLIP_SPEED * 100)))
        self._speed_spin = QDoubleSpinBox()
        self._speed_spin.setRange(MIN_CLIP_SPEED, MAX_CLIP_SPEED)
        self._speed_spin.setDecimals(2)
        self._speed_spin.setSuffix("x")
        self._speed_spin.setSingleStep(0.25)
        self._speed_slider.valueChanged.connect(self._on_speed_slider)
        self._speed_spin.valueChanged.connect(self._on_speed_spin)
        speed_row.addWidget(self._speed_slider, 1)
        speed_row.addWidget(self._speed_spin)
        speed_form.addRow("Speed", speed_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        self._speed_preset_btns: list[QPushButton] = []
        for mult in (0.5, 1.0, 2.0, 4.0):
            btn_lbl = f"{mult:g}x"
            pbtn = QPushButton(btn_lbl)
            pbtn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            pbtn.clicked.connect(lambda _chk=False, m=mult: self._apply_speed(m))
            preset_row.addWidget(pbtn)
            self._speed_preset_btns.append(pbtn)
        speed_form.addRow("Presets", preset_row)

        self._smooth_combo = QComboBox()
        self._smooth_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for label_txt, mode in (
            ("Off (Nearest)", SmoothSlowMoMode.OFF),
            ("Frame Blend", SmoothSlowMoMode.FRAME_BLEND),
            ("Optical Flow", SmoothSlowMoMode.OPTICAL_FLOW),
        ):
            self._smooth_combo.addItem(label_txt, mode.value)
        self._smooth_combo.currentIndexChanged.connect(self._on_smooth_combo_changed)
        speed_form.addRow("Smooth Slow-Mo", self._smooth_combo)

        rev_pitch_row = QHBoxLayout()
        self._reverse_check = QCheckBox("Reverse Clip")
        self._reverse_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._reverse_check.toggled.connect(self._on_reverse_toggled)
        self._preserve_pitch_check = QCheckBox("Preserve Pitch")
        self._preserve_pitch_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._preserve_pitch_check.setChecked(True)
        self._preserve_pitch_check.toggled.connect(self._on_preserve_pitch_toggled)
        rev_pitch_row.addWidget(self._reverse_check)
        rev_pitch_row.addWidget(self._preserve_pitch_check)
        rev_pitch_row.addStretch(1)
        speed_form.addRow("Options", rev_pitch_row)

        speed_layout.addLayout(speed_form)
        body.addWidget(self._speed_card)

        # Color Grading card inside QScrollArea
        self._color_card = QFrame()
        self._color_card.setObjectName("colorCard")
        color_layout = QVBoxLayout(self._color_card)
        color_layout.setContentsMargins(8, 8, 8, 8)
        color_layout.setSpacing(6)

        color_header = QHBoxLayout()
        color_title = QLabel("Color Grading")
        color_title.setStyleSheet("color: #f8fafc; font-weight: 600; font-size: 11px;")
        color_header.addWidget(color_title)
        color_header.addStretch(1)
        self._reset_color_btn = QPushButton("Reset Color")
        self._reset_color_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._reset_color_btn.clicked.connect(self._on_reset_color)
        color_header.addWidget(self._reset_color_btn)
        color_layout.addLayout(color_header)

        color_form = QFormLayout()
        color_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        color_form.setSpacing(6)

        exp_row = QHBoxLayout()
        self._exposure_slider = QSlider(Qt.Orientation.Horizontal)
        self._exposure_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._exposure_slider.setRange(-100, 100)
        self._exposure_spin = QDoubleSpinBox()
        self._exposure_spin.setRange(-100.0, 100.0)
        self._exposure_spin.setDecimals(0)
        self._exposure_spin.setSingleStep(5.0)
        self._exposure_slider.valueChanged.connect(self._on_exposure_slider)
        self._exposure_spin.valueChanged.connect(self._on_exposure_spin)
        exp_row.addWidget(self._exposure_slider, 1)
        exp_row.addWidget(self._exposure_spin)
        color_form.addRow("Exposure", exp_row)

        con_row = QHBoxLayout()
        self._contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self._contrast_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._contrast_slider.setRange(0, 200)
        self._contrast_spin = QDoubleSpinBox()
        self._contrast_spin.setRange(0.0, 200.0)
        self._contrast_spin.setDecimals(0)
        self._contrast_spin.setSuffix("%")
        self._contrast_spin.setSingleStep(5.0)
        self._contrast_slider.valueChanged.connect(self._on_contrast_slider)
        self._contrast_spin.valueChanged.connect(self._on_contrast_spin)
        con_row.addWidget(self._contrast_slider, 1)
        con_row.addWidget(self._contrast_spin)
        color_form.addRow("Contrast", con_row)

        sat_row = QHBoxLayout()
        self._saturation_slider = QSlider(Qt.Orientation.Horizontal)
        self._saturation_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._saturation_slider.setRange(0, 200)
        self._saturation_spin = QDoubleSpinBox()
        self._saturation_spin.setRange(0.0, 200.0)
        self._saturation_spin.setDecimals(0)
        self._saturation_spin.setSuffix("%")
        self._saturation_spin.setSingleStep(5.0)
        self._saturation_slider.valueChanged.connect(self._on_saturation_slider)
        self._saturation_spin.valueChanged.connect(self._on_saturation_spin)
        sat_row.addWidget(self._saturation_slider, 1)
        sat_row.addWidget(self._saturation_spin)
        color_form.addRow("Saturation", sat_row)

        self._brightness_slider, self._brightness_spin = self._add_color_slider_row(
            color_form, "Brightness", "brightness", -100, 100, "color_brightness", "Change clip brightness"
        )
        self._temperature_slider, self._temperature_spin = self._add_color_slider_row(
            color_form, "Temperature", "temperature", -100, 100, "color_temperature", "Change clip temperature"
        )
        self._tint_slider, self._tint_spin = self._add_color_slider_row(
            color_form, "Tint", "tint", -100, 100, "color_tint", "Change clip tint"
        )
        self._highlights_slider, self._highlights_spin = self._add_color_slider_row(
            color_form, "Highlights", "highlights", -100, 100, "color_highlights", "Change clip highlights"
        )
        self._shadows_slider, self._shadows_spin = self._add_color_slider_row(
            color_form, "Shadows", "shadows", -100, 100, "color_shadows", "Change clip shadows"
        )
        self._sharpness_slider, self._sharpness_spin = self._add_color_slider_row(
            color_form, "Sharpness", "sharpness", 0, 100, "color_sharpness", "Change clip sharpness", suffix="%"
        )

        vig_row = QHBoxLayout()
        self._vignette_slider = QSlider(Qt.Orientation.Horizontal)
        self._vignette_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._vignette_slider.setRange(0, 100)
        self._vignette_spin = QDoubleSpinBox()
        self._vignette_spin.setRange(0.0, 100.0)
        self._vignette_spin.setDecimals(0)
        self._vignette_spin.setSuffix("%")
        self._vignette_spin.setSingleStep(5.0)
        self._vignette_slider.valueChanged.connect(self._on_vignette_slider)
        self._vignette_spin.valueChanged.connect(self._on_vignette_spin)
        vig_row.addWidget(self._vignette_slider, 1)
        vig_row.addWidget(self._vignette_spin)
        color_form.addRow("Vignette", vig_row)

        color_layout.addLayout(color_form)
        body.addWidget(self._color_card)

        # CapCut FX card inside QScrollArea
        self._fx_card = QFrame()
        self._fx_card.setObjectName("fxCard")
        fx_layout = QVBoxLayout(self._fx_card)
        fx_layout.setContentsMargins(8, 8, 8, 8)
        fx_layout.setSpacing(6)

        fx_header = QHBoxLayout()
        fx_title = QLabel("CapCut FX")
        fx_title.setStyleSheet("color: #f8fafc; font-weight: 600; font-size: 11px;")
        fx_header.addWidget(fx_title)
        fx_header.addStretch(1)
        self._reset_fx_btn = QPushButton("Reset FX")
        self._reset_fx_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._reset_fx_btn.clicked.connect(self._on_reset_fx)
        fx_header.addWidget(self._reset_fx_btn)
        fx_layout.addLayout(fx_header)

        fx_form = QFormLayout()
        fx_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        fx_form.setSpacing(6)

        rgb_row = QHBoxLayout()
        self._rgb_split_slider = QSlider(Qt.Orientation.Horizontal)
        self._rgb_split_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._rgb_split_slider.setRange(0, 100)
        self._rgb_split_spin = QDoubleSpinBox()
        self._rgb_split_spin.setRange(0.0, 100.0)
        self._rgb_split_spin.setDecimals(0)
        self._rgb_split_spin.setSuffix("%")
        self._rgb_split_spin.setSingleStep(5.0)
        self._rgb_split_slider.valueChanged.connect(self._on_rgb_split_slider)
        self._rgb_split_spin.valueChanged.connect(self._on_rgb_split_spin)
        rgb_row.addWidget(self._rgb_split_slider, 1)
        rgb_row.addWidget(self._rgb_split_spin)
        fx_form.addRow("RGB Split", rgb_row)

        glitch_row = QHBoxLayout()
        self._glitch_slider = QSlider(Qt.Orientation.Horizontal)
        self._glitch_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._glitch_slider.setRange(0, 100)
        self._glitch_spin = QDoubleSpinBox()
        self._glitch_spin.setRange(0.0, 100.0)
        self._glitch_spin.setDecimals(0)
        self._glitch_spin.setSuffix("%")
        self._glitch_spin.setSingleStep(5.0)
        self._glitch_slider.valueChanged.connect(self._on_glitch_slider)
        self._glitch_spin.valueChanged.connect(self._on_glitch_spin)
        glitch_row.addWidget(self._glitch_slider, 1)
        glitch_row.addWidget(self._glitch_spin)
        fx_form.addRow("Glitch", glitch_row)

        zoom_row = QHBoxLayout()
        self._zoom_blur_slider = QSlider(Qt.Orientation.Horizontal)
        self._zoom_blur_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._zoom_blur_slider.setRange(0, 100)
        self._zoom_blur_spin = QDoubleSpinBox()
        self._zoom_blur_spin.setRange(0.0, 100.0)
        self._zoom_blur_spin.setDecimals(0)
        self._zoom_blur_spin.setSuffix("%")
        self._zoom_blur_spin.setSingleStep(5.0)
        self._zoom_blur_slider.valueChanged.connect(self._on_zoom_blur_slider)
        self._zoom_blur_spin.valueChanged.connect(self._on_zoom_blur_spin)
        zoom_row.addWidget(self._zoom_blur_slider, 1)
        zoom_row.addWidget(self._zoom_blur_spin)
        fx_form.addRow("Zoom Blur", zoom_row)

        fx_layout.addLayout(fx_form)
        body.addWidget(self._fx_card)

        # AI Effects: Auto-Cutout & Neon Body Outline card inside QScrollArea
        self._ai_card = QFrame()
        self._ai_card.setObjectName("aiCard")
        ai_layout = QVBoxLayout(self._ai_card)
        ai_layout.setContentsMargins(8, 8, 8, 8)
        ai_layout.setSpacing(6)

        ai_header = QHBoxLayout()
        ai_title = QLabel("AI Cutout & Neon Outline")
        ai_title.setStyleSheet("color: #f8fafc; font-weight: 600; font-size: 11px;")
        ai_header.addWidget(ai_title)
        ai_header.addStretch(1)
        self._ai_provider_badge = QLabel(probe_ai_provider_label())
        self._ai_provider_badge.setObjectName("aiProviderBadge")
        ai_header.addWidget(self._ai_provider_badge)
        ai_layout.addLayout(ai_header)

        ai_mode_form = QFormLayout()
        ai_mode_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        ai_mode_form.setSpacing(6)
        self._cutout_mode_combo = QComboBox()
        self._cutout_mode_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._cutout_mode_combo.addItem("Body (RVM)", CutoutMode.BODY.value)
        self._cutout_mode_combo.addItem("Body + Hands", CutoutMode.BODY_PLUS_HANDS.value)
        self._cutout_mode_combo.addItem("Hands Only", CutoutMode.HANDS_ONLY.value)
        self._cutout_mode_combo.currentIndexChanged.connect(self._on_cutout_mode_changed)
        ai_mode_form.addRow("Cutout Mode", self._cutout_mode_combo)
        ai_layout.addLayout(ai_mode_form)

        ai_action_row = QHBoxLayout()
        ai_action_row.setSpacing(6)
        self._ai_generate_btn = QPushButton("✨ Generate AI Cutout")
        self._ai_generate_btn.setObjectName("aiActionButton")
        self._ai_generate_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._ai_generate_btn.clicked.connect(self._on_generate_cutout_clicked)
        ai_action_row.addWidget(self._ai_generate_btn, 1)

        self._ai_enabled_check = QCheckBox("Enabled")
        self._ai_enabled_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._ai_enabled_check.toggled.connect(self._on_cutout_enabled_toggled)
        ai_action_row.addWidget(self._ai_enabled_check)
        ai_layout.addLayout(ai_action_row)

        self._ai_progress_box = QWidget(self._ai_card)
        ai_prog_layout = QVBoxLayout(self._ai_progress_box)
        ai_prog_layout.setContentsMargins(0, 0, 0, 0)
        ai_prog_layout.setSpacing(4)
        prog_top = QHBoxLayout()
        prog_top.setSpacing(6)
        self._ai_progress_bar = QProgressBar()
        self._ai_progress_bar.setRange(0, 100)
        self._ai_progress_bar.setValue(0)
        prog_top.addWidget(self._ai_progress_bar, 1)
        self._ai_cancel_btn = QPushButton("Cancel")
        self._ai_cancel_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._ai_cancel_btn.clicked.connect(self._on_cancel_cutout_clicked)
        prog_top.addWidget(self._ai_cancel_btn)
        ai_prog_layout.addLayout(prog_top)
        self._ai_progress_label = QLabel("")
        self._ai_progress_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        ai_prog_layout.addWidget(self._ai_progress_label)
        self._ai_progress_box.setVisible(False)
        ai_layout.addWidget(self._ai_progress_box)

        self._ai_error_label = QLabel("")
        self._ai_error_label.setWordWrap(True)
        self._ai_error_label.setStyleSheet(
            "color: #fca5a5; background-color: #450a0a; border: 1px solid #dc2626; "
            "border-radius: 4px; padding: 4px 6px; font-size: 11px;"
        )
        self._ai_error_label.setVisible(False)
        ai_layout.addWidget(self._ai_error_label)

        self._ai_hint_label = QLabel("Generate AI Cutout first to enable cutout & neon glow")
        self._ai_hint_label.setWordWrap(True)
        self._ai_hint_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self._ai_hint_label.setVisible(False)
        ai_layout.addWidget(self._ai_hint_label)

        ai_checks_row = QHBoxLayout()
        ai_checks_row.setSpacing(8)
        self._remove_bg_check = QCheckBox("Remove Background")
        self._remove_bg_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._remove_bg_check.toggled.connect(self._on_remove_bg_toggled)
        ai_checks_row.addWidget(self._remove_bg_check)

        self._outline_enabled_check = QCheckBox("Neon Outline")
        self._outline_enabled_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._outline_enabled_check.toggled.connect(self._on_outline_enabled_toggled)
        ai_checks_row.addWidget(self._outline_enabled_check)
        ai_layout.addLayout(ai_checks_row)

        ai_form = QFormLayout()
        ai_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        ai_form.setSpacing(6)

        neon_color_row = QHBoxLayout()
        neon_color_row.setSpacing(4)
        self._outline_color_btns: list[QPushButton] = []
        for cname, chex in NEON_OUTLINE_PRESETS:
            btn = QPushButton()
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setFixedSize(20, 20)
            btn.setToolTip(f"{cname} ({chex})")
            btn.setStyleSheet(
                f"background-color: {chex}; border: 1px solid #475569; border-radius: 4px; padding: 0;"
            )
            btn.clicked.connect(lambda _checked=False, hx=chex: self._apply_outline_color(hx))
            neon_color_row.addWidget(btn)
            self._outline_color_btns.append(btn)
        self._outline_color_pick_btn = QPushButton("Pick...")
        self._outline_color_pick_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._outline_color_pick_btn.clicked.connect(self._on_pick_outline_color)
        neon_color_row.addWidget(self._outline_color_pick_btn, 1)
        ai_form.addRow("Neon Color", neon_color_row)

        thick_row = QHBoxLayout()
        self._outline_thickness_slider = QSlider(Qt.Orientation.Horizontal)
        self._outline_thickness_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._outline_thickness_slider.setRange(1, 24)
        self._outline_thickness_spin = QSpinBox()
        self._outline_thickness_spin.setRange(1, 24)
        self._outline_thickness_spin.setSuffix(" px")
        self._outline_thickness_slider.valueChanged.connect(self._on_outline_thickness_slider)
        self._outline_thickness_spin.valueChanged.connect(self._on_outline_thickness_spin)
        thick_row.addWidget(self._outline_thickness_slider, 1)
        thick_row.addWidget(self._outline_thickness_spin)
        ai_form.addRow("Thickness", thick_row)

        glow_row = QHBoxLayout()
        self._outline_glow_slider = QSlider(Qt.Orientation.Horizontal)
        self._outline_glow_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._outline_glow_slider.setRange(0, 32)
        self._outline_glow_spin = QSpinBox()
        self._outline_glow_spin.setRange(0, 32)
        self._outline_glow_spin.setSuffix(" px")
        self._outline_glow_slider.valueChanged.connect(self._on_outline_glow_slider)
        self._outline_glow_spin.valueChanged.connect(self._on_outline_glow_spin)
        glow_row.addWidget(self._outline_glow_slider, 1)
        glow_row.addWidget(self._outline_glow_spin)
        ai_form.addRow("Glow", glow_row)

        out_op_row = QHBoxLayout()
        self._outline_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._outline_opacity_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._outline_opacity_slider.setRange(0, 100)
        self._outline_opacity_spin = QDoubleSpinBox()
        self._outline_opacity_spin.setRange(0.0, 100.0)
        self._outline_opacity_spin.setDecimals(0)
        self._outline_opacity_spin.setSuffix("%")
        self._outline_opacity_spin.setSingleStep(5.0)
        self._outline_opacity_slider.valueChanged.connect(self._on_outline_opacity_slider)
        self._outline_opacity_spin.valueChanged.connect(self._on_outline_opacity_spin)
        out_op_row.addWidget(self._outline_opacity_slider, 1)
        out_op_row.addWidget(self._outline_opacity_spin)
        ai_form.addRow("Outline Opacity", out_op_row)

        thresh_row = QHBoxLayout()
        self._matte_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self._matte_threshold_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._matte_threshold_slider.setRange(10, 90)
        self._matte_threshold_spin = QDoubleSpinBox()
        self._matte_threshold_spin.setRange(10.0, 90.0)
        self._matte_threshold_spin.setDecimals(0)
        self._matte_threshold_spin.setSuffix("%")
        self._matte_threshold_spin.setSingleStep(5.0)
        self._matte_threshold_slider.valueChanged.connect(self._on_matte_threshold_slider)
        self._matte_threshold_spin.valueChanged.connect(self._on_matte_threshold_spin)
        thresh_row.addWidget(self._matte_threshold_slider, 1)
        thresh_row.addWidget(self._matte_threshold_spin)
        ai_form.addRow("Edge Tightness", thresh_row)

        ai_layout.addLayout(ai_form)
        body.addWidget(self._ai_card)

        audio_form = QFormLayout()
        audio_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        audio_form.setSpacing(8)

        # Volume % (0-200% <-> 0.0-2.0)
        vol_row = QHBoxLayout()
        self._volume_slider = QSlider(Qt.Orientation.Horizontal)
        self._volume_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._volume_slider.setRange(0, 200)
        self._volume_spin = QDoubleSpinBox()
        self._volume_spin.setRange(0.0, 400.0)
        self._volume_spin.setDecimals(0)
        self._volume_spin.setSuffix("%")
        self._volume_spin.setSingleStep(5.0)
        self._volume_slider.valueChanged.connect(self._on_volume_slider)
        self._volume_spin.valueChanged.connect(self._on_volume_spin)
        vol_row.addWidget(self._volume_slider, 1)
        vol_row.addWidget(self._volume_spin)
        audio_form.addRow("Volume", vol_row)

        self._mute_check = QCheckBox("Mute Clip Audio")
        self._mute_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mute_check.toggled.connect(self._on_mute_toggled)
        audio_form.addRow("Audio", self._mute_check)
        body.addLayout(audio_form)

        # Audio Beat-Sync Markers card inside QScrollArea
        self._beat_card = QFrame()
        self._beat_card.setObjectName("beatCard")
        beat_layout = QVBoxLayout(self._beat_card)
        beat_layout.setContentsMargins(8, 8, 8, 8)
        beat_layout.setSpacing(6)

        beat_header = QHBoxLayout()
        beat_title = QLabel("Audio Beat-Sync Markers")
        beat_title.setStyleSheet("color: #f8fafc; font-weight: 600; font-size: 11px;")
        beat_header.addWidget(beat_title)
        beat_header.addStretch(1)
        self._beat_badge = QLabel("0 Beats")
        self._beat_badge.setObjectName("beatBadgeLabel")
        beat_header.addWidget(self._beat_badge)
        beat_layout.addLayout(beat_header)

        beat_form = QFormLayout()
        beat_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        beat_form.setSpacing(6)

        sens_row = QHBoxLayout()
        self._beat_sens_slider = QSlider(Qt.Orientation.Horizontal)
        self._beat_sens_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._beat_sens_slider.setRange(0, 100)
        self._beat_sens_slider.setValue(50)
        self._beat_sens_spin = QSpinBox()
        self._beat_sens_spin.setRange(0, 100)
        self._beat_sens_spin.setSuffix("%")
        self._beat_sens_spin.setValue(50)
        self._beat_sens_slider.valueChanged.connect(self._on_beat_sens_slider)
        self._beat_sens_spin.valueChanged.connect(self._on_beat_sens_spin)
        sens_row.addWidget(self._beat_sens_slider, 1)
        sens_row.addWidget(self._beat_sens_spin)
        beat_form.addRow("Sensitivity", sens_row)
        beat_layout.addLayout(beat_form)

        self._beat_bass_check = QCheckBox("Bass Focus (40–200 Hz)")
        self._beat_bass_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._beat_bass_check.setChecked(True)
        beat_layout.addWidget(self._beat_bass_check)

        beat_btn_row = QHBoxLayout()
        beat_btn_row.setSpacing(6)
        self._beat_detect_btn = QPushButton("🎵 Detect Beats")
        self._beat_detect_btn.setObjectName("beatActionButton")
        self._beat_detect_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._beat_detect_btn.clicked.connect(self._on_detect_beats_clicked)
        beat_btn_row.addWidget(self._beat_detect_btn, 1)

        self._beat_clear_btn = QPushButton("Clear Beats")
        self._beat_clear_btn.setObjectName("dangerSubtleButton")
        self._beat_clear_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._beat_clear_btn.clicked.connect(self._on_clear_beats_clicked)
        beat_btn_row.addWidget(self._beat_clear_btn)
        beat_layout.addLayout(beat_btn_row)

        self._beat_progress_box = QWidget(self._beat_card)
        bp_layout = QVBoxLayout(self._beat_progress_box)
        bp_layout.setContentsMargins(0, 0, 0, 0)
        bp_layout.setSpacing(4)
        bp_top = QHBoxLayout()
        bp_top.setSpacing(6)
        self._beat_progress_bar = QProgressBar()
        self._beat_progress_bar.setRange(0, 100)
        self._beat_progress_bar.setValue(0)
        bp_top.addWidget(self._beat_progress_bar, 1)
        self._beat_cancel_btn = QPushButton("Cancel")
        self._beat_cancel_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._beat_cancel_btn.clicked.connect(self._on_cancel_beat_detect_clicked)
        bp_top.addWidget(self._beat_cancel_btn)
        bp_layout.addLayout(bp_top)
        self._beat_progress_label = QLabel("")
        self._beat_progress_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        bp_layout.addWidget(self._beat_progress_label)
        self._beat_progress_box.setVisible(False)
        beat_layout.addWidget(self._beat_progress_box)

        self._beat_error_label = QLabel("")
        self._beat_error_label.setWordWrap(True)
        self._beat_error_label.setStyleSheet(
            "color: #fca5a5; background-color: #450a0a; border: 1px solid #dc2626; "
            "border-radius: 4px; padding: 4px 6px; font-size: 11px;"
        )
        self._beat_error_label.setVisible(False)
        beat_layout.addWidget(self._beat_error_label)

        body.addWidget(self._beat_card)

        # Callout / Text Inspector section (toggled inside the same QScrollArea)
        self._callout_container = QWidget(content)
        cbody = QVBoxLayout(self._callout_container)
        cbody.setContentsMargins(0, 0, 0, 0)
        cbody.setSpacing(8)
        self._callout_container.setVisible(False)
        outer_body.addWidget(self._callout_container)

        self._callout_pins_card = QFrame()
        self._callout_pins_card.setObjectName("pinsCard")
        cpins_layout = QVBoxLayout(self._callout_pins_card)
        cpins_layout.setContentsMargins(8, 8, 8, 8)
        cpins_layout.setSpacing(5)

        cpins_header = QHBoxLayout()
        self._callout_pins_title_label = QLabel(
            "Animation Pins: Position, Size, Rotation, Opacity & Color"
        )
        self._callout_pins_title_label.setStyleSheet(
            "color: #f8fafc; font-weight: 600; font-size: 11px;"
        )
        cpins_header.addWidget(self._callout_pins_title_label)
        cpins_header.addStretch(1)
        self._callout_pin_count_label = QLabel("0 Pins")
        self._callout_pin_count_label.setObjectName("pinBadgeLabel")
        cpins_header.addWidget(self._callout_pin_count_label)
        cpins_layout.addLayout(cpins_header)

        self._callout_pin_status_label = QLabel("No pins — click ◆ Add/Update Pin or press K")
        self._callout_pin_status_label.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        cpins_layout.addWidget(self._callout_pin_status_label)

        self._callout_pin_add_btn = QPushButton("◆ Add/Update Pin (K)")
        self._callout_pin_add_btn.setObjectName("pinActionButton")
        self._callout_pin_add_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_pin_add_btn.clicked.connect(self._on_add_or_update_callout_pin)
        cpins_layout.addWidget(self._callout_pin_add_btn)

        cpins_row = QHBoxLayout()
        cpins_row.setSpacing(4)
        self._callout_pin_prev_btn = QPushButton("◀ Prev")
        self._callout_pin_prev_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_pin_prev_btn.clicked.connect(self._on_prev_callout_pin)
        cpins_row.addWidget(self._callout_pin_prev_btn)

        self._callout_pin_next_btn = QPushButton("Next ▶")
        self._callout_pin_next_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_pin_next_btn.clicked.connect(self._on_next_callout_pin)
        cpins_row.addWidget(self._callout_pin_next_btn)

        self._callout_pin_remove_btn = QPushButton("Remove Pin")
        self._callout_pin_remove_btn.setObjectName("dangerSubtleButton")
        self._callout_pin_remove_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_pin_remove_btn.clicked.connect(self._on_remove_callout_pin)
        cpins_row.addWidget(self._callout_pin_remove_btn)
        cpins_layout.addLayout(cpins_row)
        cbody.addWidget(self._callout_pins_card)

        cform = QFormLayout()
        cform.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        cform.setSpacing(7)

        self._callout_text_edit = QPlainTextEdit()
        self._callout_text_edit.setPlaceholderText("Type on-video text (Enter = new line)...")
        self._callout_text_edit.setTabChangesFocus(True)
        self._callout_text_edit.setFixedHeight(64)
        self._callout_text_edit.textChanged.connect(self._on_callout_text_changed)
        cform.addRow("Text", self._callout_text_edit)

        preset_grid = QGridLayout()
        preset_grid.setSpacing(4)
        self._callout_preset_btns: dict[TextPreset, QPushButton] = {}
        preset_defs = (
            ("Viral Bold", TextPreset.VIRAL_BOLD, 0, 0),
            ("Neon Title", TextPreset.NEON_TITLE, 0, 1),
            ("Subtitle Bar", TextPreset.SUBTITLE_BAR, 0, 2),
            ("Minimalist", TextPreset.MINIMALIST, 1, 0),
            ("Pin Badge", TextPreset.PIN_BADGE, 1, 1),
        )
        for plabel, preset_enum, row, col in preset_defs:
            pbtn = QPushButton(plabel)
            pbtn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            pbtn.setStyleSheet("padding: 3px 6px; font-size: 11px;")
            pbtn.clicked.connect(
                lambda _checked=False, p=preset_enum, lbl=plabel: self._on_callout_preset_clicked(p, lbl)
            )
            preset_grid.addWidget(pbtn, row, col)
            self._callout_preset_btns[preset_enum] = pbtn
        cform.addRow("Presets", preset_grid)

        self._callout_style_combo = QComboBox()
        self._callout_style_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_style_combo.addItem("Text – Outline", CalloutStyle.TEXT_OUTLINE.value)
        self._callout_style_combo.addItem("Text – Clean", CalloutStyle.TEXT_CLEAN.value)
        self._callout_style_combo.addItem("Text – Subtitle Box", CalloutStyle.TEXT_BOX.value)
        self._callout_style_combo.addItem("Text – Neon Glow", CalloutStyle.TEXT_NEON.value)
        self._callout_style_combo.addItem("Pin Badge", CalloutStyle.PIN_BADGE.value)
        self._callout_style_combo.addItem("Story Pill", CalloutStyle.STORY_PILL.value)
        self._callout_style_combo.addItem("Pointer Tag", CalloutStyle.POINTER_TAG.value)
        self._callout_style_combo.currentIndexChanged.connect(self._on_callout_style_changed)
        cform.addRow("Style", self._callout_style_combo)

        font_row = QHBoxLayout()
        font_row.setSpacing(4)
        self._callout_font_combo = QComboBox()
        self._callout_font_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_font_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._callout_font_combo.setMinimumContentsLength(10)
        self._callout_font_combo.currentIndexChanged.connect(self._on_callout_font_family_changed)
        self._rebuild_font_combo()
        font_row.addWidget(self._callout_font_combo, 1)

        self._callout_import_font_btn = QPushButton("+ Font")
        self._callout_import_font_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_import_font_btn.setToolTip("Import custom .ttf or .otf font file")
        self._callout_import_font_btn.clicked.connect(self._on_import_font_clicked)
        font_row.addWidget(self._callout_import_font_btn)
        cform.addRow("Font", font_row)

        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(4)
        self._callout_bold_btn = QPushButton("B")
        self._callout_bold_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_bold_btn.setCheckable(True)
        self._callout_bold_btn.setFixedWidth(28)
        bold_f = QFont(self._callout_bold_btn.font())
        bold_f.setBold(True)
        self._callout_bold_btn.setFont(bold_f)
        self._callout_bold_btn.setToolTip("Bold")
        self._callout_bold_btn.toggled.connect(self._on_callout_bold_toggled)
        fmt_row.addWidget(self._callout_bold_btn)

        self._callout_italic_btn = QPushButton("I")
        self._callout_italic_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_italic_btn.setCheckable(True)
        self._callout_italic_btn.setFixedWidth(28)
        ital_f = QFont(self._callout_italic_btn.font())
        ital_f.setItalic(True)
        self._callout_italic_btn.setFont(ital_f)
        self._callout_italic_btn.setToolTip("Italic")
        self._callout_italic_btn.toggled.connect(self._on_callout_italic_toggled)
        fmt_row.addWidget(self._callout_italic_btn)

        fmt_row.addSpacing(6)
        self._callout_align_group = QButtonGroup(self)
        self._callout_align_group.setExclusive(True)
        self._callout_align_btns: dict[TextAlign, QPushButton] = {}
        for al, al_lbl in ((TextAlign.LEFT, "L"), (TextAlign.CENTER, "C"), (TextAlign.RIGHT, "R")):
            abtn = QPushButton(al_lbl)
            abtn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            abtn.setCheckable(True)
            abtn.setFixedWidth(28)
            abtn.setToolTip(f"Align {al.value.capitalize()}")
            abtn.setProperty("text_align_value", al.value)
            abtn.clicked.connect(
                lambda _checked=False, target_align=al: self._on_callout_align_clicked(target_align)
            )
            self._callout_align_group.addButton(abtn)
            fmt_row.addWidget(abtn)
            self._callout_align_btns[al] = abtn
        fmt_row.addStretch(1)
        cform.addRow("Format", fmt_row)

        self._callout_font_spin = QSpinBox()
        self._callout_font_spin.setRange(8, 200)
        self._callout_font_spin.setSuffix(" px")
        self._callout_font_spin.valueChanged.connect(self._on_callout_font_changed)
        cform.addRow("Font Size", self._callout_font_spin)

        text_color_row = QHBoxLayout()
        text_color_row.setSpacing(4)
        self._callout_text_color_btns: list[QPushButton] = []
        for tname, thex in CALLOUT_TEXT_COLOR_PRESETS:
            tbtn = QPushButton()
            tbtn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            tbtn.setFixedSize(20, 20)
            tbtn.setToolTip(f"Text {tname} ({thex})")
            tbtn.setStyleSheet(
                f"background-color: {thex}; border: 1px solid #475569; border-radius: 4px; padding: 0;"
            )
            tbtn.clicked.connect(lambda _checked=False, hx=thex: self._apply_callout_text_color(hx))
            text_color_row.addWidget(tbtn)
            self._callout_text_color_btns.append(tbtn)
        self._callout_text_color_pick_btn = QPushButton("Pick...")
        self._callout_text_color_pick_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_text_color_pick_btn.clicked.connect(self._on_pick_callout_text_color)
        self._callout_text_color_swatch = QLabel()
        self._callout_text_color_swatch.setFixedSize(20, 20)
        self._callout_text_color_swatch.setToolTip("Current text color at playhead")
        self._callout_text_color_swatch.setStyleSheet(
            "background-color: #ffffff; border: 1px solid #94a3b8; border-radius: 4px;"
        )
        text_color_row.addWidget(self._callout_text_color_swatch)
        text_color_row.addWidget(self._callout_text_color_pick_btn, 1)
        cform.addRow("Text Color", text_color_row)

        color_row = QHBoxLayout()
        color_row.setSpacing(4)
        self._callout_color_btns: list[QPushButton] = []
        for cname, chex in CALLOUT_ACCENT_PRESETS:
            btn = QPushButton()
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setFixedSize(20, 20)
            btn.setToolTip(f"{cname} ({chex})")
            btn.setStyleSheet(
                f"background-color: {chex}; border: 1px solid #475569; border-radius: 4px; padding: 0;"
            )
            btn.clicked.connect(lambda _checked=False, hx=chex: self._apply_callout_color(hx))
            color_row.addWidget(btn)
            self._callout_color_btns.append(btn)
        self._callout_color_pick_btn = QPushButton("Pick...")
        self._callout_color_pick_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_color_pick_btn.clicked.connect(self._on_pick_callout_color)
        color_row.addWidget(self._callout_color_pick_btn, 1)
        self._callout_color_label = QLabel("Accent / Glow")
        cform.addRow(self._callout_color_label, color_row)

        outline_row = QHBoxLayout()
        outline_row.setSpacing(6)
        self._callout_stroke_spin = QSpinBox()
        self._callout_stroke_spin.setRange(0, MAX_STROKE_WIDTH)
        self._callout_stroke_spin.setSuffix(" px")
        self._callout_stroke_spin.valueChanged.connect(self._on_callout_stroke_width_changed)
        outline_row.addWidget(self._callout_stroke_spin, 1)

        self._callout_stroke_color_btn = QPushButton("Color...")
        self._callout_stroke_color_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_stroke_color_btn.setToolTip("Choose outline stroke color")
        self._callout_stroke_color_btn.clicked.connect(self._on_pick_callout_stroke_color)
        outline_row.addWidget(self._callout_stroke_color_btn)
        cform.addRow("Outline", outline_row)

        self._callout_shadow_check = QCheckBox("Drop Shadow")
        self._callout_shadow_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_shadow_check.toggled.connect(self._on_callout_shadow_toggled)
        cform.addRow("Shadow", self._callout_shadow_check)

        bg_op_row = QHBoxLayout()
        self._callout_bg_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._callout_bg_opacity_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_bg_opacity_slider.setRange(0, 100)
        self._callout_bg_opacity_spin = QDoubleSpinBox()
        self._callout_bg_opacity_spin.setRange(0.0, 100.0)
        self._callout_bg_opacity_spin.setDecimals(1)
        self._callout_bg_opacity_spin.setSuffix("%")
        self._callout_bg_opacity_spin.setSingleStep(5.0)
        self._callout_bg_opacity_slider.valueChanged.connect(self._on_callout_bg_opacity_slider)
        self._callout_bg_opacity_spin.valueChanged.connect(self._on_callout_bg_opacity_spin)
        bg_op_row.addWidget(self._callout_bg_opacity_slider, 1)
        bg_op_row.addWidget(self._callout_bg_opacity_spin)
        cform.addRow("Box Opacity", bg_op_row)

        self._callout_letter_spacing_spin = QDoubleSpinBox()
        self._callout_letter_spacing_spin.setRange(MIN_LETTER_SPACING, MAX_LETTER_SPACING)
        self._callout_letter_spacing_spin.setDecimals(1)
        self._callout_letter_spacing_spin.setSingleStep(0.5)
        self._callout_letter_spacing_spin.setSuffix(" px")
        self._callout_letter_spacing_spin.valueChanged.connect(
            self._on_callout_letter_spacing_changed
        )
        cform.addRow("Letter Spacing", self._callout_letter_spacing_spin)

        self._callout_attach_combo = QComboBox()
        self._callout_attach_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_attach_combo.currentIndexChanged.connect(self._on_callout_attach_changed)
        cform.addRow("Attach Clip", self._callout_attach_combo)

        self._callout_blend_combo = QComboBox()
        self._callout_blend_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for mode in BlendMode:
            self._callout_blend_combo.addItem(mode.value.capitalize(), mode.value)
        self._callout_blend_combo.currentIndexChanged.connect(self._on_callout_blend_changed)
        cform.addRow("Blend Mode", self._callout_blend_combo)

        cop_row = QHBoxLayout()
        self._callout_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._callout_opacity_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_opacity_slider.setRange(0, 100)
        self._callout_opacity_spin = QDoubleSpinBox()
        self._callout_opacity_spin.setRange(0.0, 100.0)
        self._callout_opacity_spin.setDecimals(1)
        self._callout_opacity_spin.setSuffix("%")
        self._callout_opacity_spin.setSingleStep(5.0)
        self._callout_opacity_slider.valueChanged.connect(self._on_callout_opacity_slider)
        self._callout_opacity_spin.valueChanged.connect(self._on_callout_opacity_spin)
        cop_row.addWidget(self._callout_opacity_slider, 1)
        cop_row.addWidget(self._callout_opacity_spin)
        cform.addRow("Opacity", cop_row)

        cscale_row = QHBoxLayout()
        self._callout_scale_slider = QSlider(Qt.Orientation.Horizontal)
        self._callout_scale_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_scale_slider.setRange(10, 400)
        self._callout_scale_spin = QDoubleSpinBox()
        self._callout_scale_spin.setRange(10.0, 500.0)
        self._callout_scale_spin.setDecimals(1)
        self._callout_scale_spin.setSuffix("%")
        self._callout_scale_spin.setSingleStep(5.0)
        self._callout_scale_slider.valueChanged.connect(self._on_callout_scale_slider)
        self._callout_scale_spin.valueChanged.connect(self._on_callout_scale_spin)
        cscale_row.addWidget(self._callout_scale_slider, 1)
        cscale_row.addWidget(self._callout_scale_spin)
        cform.addRow("Scale", cscale_row)

        self._callout_offset_x_spin = QDoubleSpinBox()
        self._callout_offset_x_spin.setRange(-4096.0, 4096.0)
        self._callout_offset_x_spin.setDecimals(1)
        self._callout_offset_x_spin.setSuffix(" px")
        self._callout_offset_x_spin.setSingleStep(5.0)
        self._callout_offset_x_spin.valueChanged.connect(self._on_callout_offset_x_changed)
        cform.addRow("Offset X", self._callout_offset_x_spin)

        self._callout_offset_y_spin = QDoubleSpinBox()
        self._callout_offset_y_spin.setRange(-4096.0, 4096.0)
        self._callout_offset_y_spin.setDecimals(1)
        self._callout_offset_y_spin.setSuffix(" px")
        self._callout_offset_y_spin.setSingleStep(5.0)
        self._callout_offset_y_spin.valueChanged.connect(self._on_callout_offset_y_changed)
        cform.addRow("Offset Y", self._callout_offset_y_spin)

        crot_row = QHBoxLayout()
        self._callout_rotation_slider = QSlider(Qt.Orientation.Horizontal)
        self._callout_rotation_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_rotation_slider.setRange(-1800, 1800)
        self._callout_rotation_spin = QDoubleSpinBox()
        self._callout_rotation_spin.setRange(MIN_ROTATION_DEG, MAX_ROTATION_DEG)
        self._callout_rotation_spin.setDecimals(1)
        self._callout_rotation_spin.setSuffix("°")
        self._callout_rotation_spin.setSingleStep(0.5)
        self._callout_rotation_slider.valueChanged.connect(self._on_callout_rotation_slider)
        self._callout_rotation_spin.valueChanged.connect(self._on_callout_rotation_spin)
        crot_row.addWidget(self._callout_rotation_slider, 1)
        crot_row.addWidget(self._callout_rotation_spin)
        cform.addRow("Rotation", crot_row)

        crot_quick_row = QHBoxLayout()
        crot_quick_row.setSpacing(4)
        self._callout_rot_m90_btn = QPushButton("-90°")
        self._callout_rot_m90_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_rot_m90_btn.clicked.connect(
            lambda _checked=False: self._nudge_callout_rotation_deg(-90.0)
        )
        self._callout_rot_0_btn = QPushButton("0°")
        self._callout_rot_0_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_rot_0_btn.clicked.connect(
            lambda _checked=False: self._apply_callout_rotation_deg(0.0)
        )
        self._callout_rot_p90_btn = QPushButton("+90°")
        self._callout_rot_p90_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_rot_p90_btn.clicked.connect(
            lambda _checked=False: self._nudge_callout_rotation_deg(90.0)
        )
        crot_quick_row.addWidget(self._callout_rot_m90_btn)
        crot_quick_row.addWidget(self._callout_rot_0_btn)
        crot_quick_row.addWidget(self._callout_rot_p90_btn)
        cform.addRow("", crot_quick_row)
        cbody.addLayout(cform)

        self._callout_delete_btn = QPushButton("Delete Callout")
        self._callout_delete_btn.setObjectName("dangerSubtleButton")
        self._callout_delete_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._callout_delete_btn.clicked.connect(self._on_delete_callout_clicked)
        cbody.addWidget(self._callout_delete_btn)

        # Shared Smart Motion Tracking card inside QScrollArea (V2-V4 overlay clips & CanvasCallouts)
        self._track_card = QFrame(content)
        self._track_card.setObjectName("trackCard")
        track_layout = QVBoxLayout(self._track_card)
        track_layout.setContentsMargins(8, 8, 8, 8)
        track_layout.setSpacing(6)

        track_header = QHBoxLayout()
        track_title = QLabel("Smart Motion Tracking")
        track_title.setStyleSheet("color: #f8fafc; font-weight: 600; font-size: 11px;")
        track_header.addWidget(track_title)
        track_header.addStretch(1)
        self._track_badge = QLabel("Ready" if probe_tracker_available() else "No OpenCV")
        self._track_badge.setObjectName("badgeLabel")
        track_header.addWidget(self._track_badge)
        track_layout.addLayout(track_header)

        tracker_mode_form = QFormLayout()
        tracker_mode_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        tracker_mode_form.setSpacing(6)
        self._tracker_kind_combo = QComboBox()
        self._tracker_kind_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._tracker_kind_combo.addItem("Object / Face Box (CSRT)", TrackerMode.OBJECT_CSRT.value)
        self._tracker_kind_combo.addItem("Hand Landmark (AI)", TrackerMode.HAND_LANDMARK.value)
        self._tracker_kind_combo.currentIndexChanged.connect(self._on_tracker_kind_changed)
        tracker_mode_form.addRow("Tracker Mode", self._tracker_kind_combo)
        track_layout.addLayout(tracker_mode_form)

        self._hand_track_opts_widget = QWidget(self._track_card)
        hand_opts_row = QHBoxLayout(self._hand_track_opts_widget)
        hand_opts_row.setContentsMargins(0, 0, 0, 0)
        hand_opts_row.setSpacing(6)
        hand_side_lbl = QLabel("Hand")
        hand_side_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        hand_opts_row.addWidget(hand_side_lbl)
        self._hand_side_combo = QComboBox()
        self._hand_side_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._hand_side_combo.addItem("Auto", HandSide.AUTO.value)
        self._hand_side_combo.addItem("Left", HandSide.LEFT.value)
        self._hand_side_combo.addItem("Right", HandSide.RIGHT.value)
        hand_opts_row.addWidget(self._hand_side_combo)

        hand_anchor_lbl = QLabel("Anchor")
        hand_anchor_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        hand_opts_row.addWidget(hand_anchor_lbl)
        self._hand_anchor_combo = QComboBox()
        self._hand_anchor_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._hand_anchor_combo.addItem("Palm Center", HandAnchor.PALM_CENTER.value)
        self._hand_anchor_combo.addItem("Index Fingertip", HandAnchor.INDEX_TIP.value)
        self._hand_anchor_combo.addItem("Pinch Point", HandAnchor.PINCH_POINT.value)
        self._hand_anchor_combo.addItem("Wrist", HandAnchor.WRIST.value)
        self._hand_anchor_combo.setCurrentIndex(1)
        hand_opts_row.addWidget(self._hand_anchor_combo, 1)
        self._hand_track_opts_widget.setVisible(False)
        track_layout.addWidget(self._hand_track_opts_widget)

        track_btn_row = QHBoxLayout()
        track_btn_row.setSpacing(6)
        self._track_pick_btn = QPushButton("🎯 Track Object on Video")
        self._track_pick_btn.setObjectName("trackActionButton")
        self._track_pick_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._track_pick_btn.setCheckable(True)
        self._track_pick_btn.toggled.connect(self._on_track_pick_btn_toggled)
        self._track_pick_btn.clicked.connect(self._on_track_pick_btn_clicked)
        track_btn_row.addWidget(self._track_pick_btn, 1)

        self._hand_pick_btn = QPushButton("🎯")
        self._hand_pick_btn.setObjectName("trackActionButton")
        self._hand_pick_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._hand_pick_btn.setFixedWidth(34)
        self._hand_pick_btn.setCheckable(True)
        self._hand_pick_btn.setToolTip("Click a specific hand on the preview video to track")
        self._hand_pick_btn.toggled.connect(self._on_hand_pick_btn_toggled)
        self._hand_pick_btn.setVisible(False)
        track_btn_row.addWidget(self._hand_pick_btn)

        self._track_clear_btn = QPushButton("Clear Track Pins")
        self._track_clear_btn.setObjectName("dangerSubtleButton")
        self._track_clear_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._track_clear_btn.setToolTip("Clear tracked motion keyframes while preserving current position")
        self._track_clear_btn.clicked.connect(self._on_clear_track_pins_clicked)
        track_btn_row.addWidget(self._track_clear_btn)
        track_layout.addLayout(track_btn_row)

        track_opts_row = QHBoxLayout()
        track_opts_row.setSpacing(8)
        self._track_scale_check = QCheckBox("Track Scale")
        self._track_scale_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._track_scale_check.setChecked(False)
        track_opts_row.addWidget(self._track_scale_check)

        self._track_mode_combo = QComboBox()
        self._track_mode_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._track_mode_combo.addItem("Full Clip (Bidirectional)", "bidirectional")
        self._track_mode_combo.addItem("Forward Only", "forward")
        track_opts_row.addWidget(self._track_mode_combo, 1)
        track_layout.addLayout(track_opts_row)

        self._track_progress_box = QWidget(self._track_card)
        tp_layout = QVBoxLayout(self._track_progress_box)
        tp_layout.setContentsMargins(0, 0, 0, 0)
        tp_layout.setSpacing(4)
        tp_top = QHBoxLayout()
        tp_top.setSpacing(6)
        self._track_progress_bar = QProgressBar()
        self._track_progress_bar.setRange(0, 100)
        self._track_progress_bar.setValue(0)
        tp_top.addWidget(self._track_progress_bar, 1)
        self._track_cancel_btn = QPushButton("Cancel")
        self._track_cancel_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._track_cancel_btn.clicked.connect(self._on_cancel_track_clicked)
        tp_top.addWidget(self._track_cancel_btn)
        tp_layout.addLayout(tp_top)
        self._track_progress_label = QLabel("")
        self._track_progress_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        tp_layout.addWidget(self._track_progress_label)
        self._track_progress_box.setVisible(False)
        track_layout.addWidget(self._track_progress_box)

        self._track_error_label = QLabel("")
        self._track_error_label.setWordWrap(True)
        self._track_error_label.setStyleSheet(
            "color: #fca5a5; background-color: #450a0a; border: 1px solid #dc2626; "
            "border-radius: 4px; padding: 4px 6px; font-size: 11px;"
        )
        self._track_error_label.setVisible(False)
        track_layout.addWidget(self._track_error_label)

        self._track_card.setVisible(False)
        outer_body.addWidget(self._track_card)

        outer_body.addStretch(1)
        self.set_clip(None, None, None)

    def _keyframe_tolerance(self) -> float:
        fps = self._project.fps if self._project is not None else 30
        return 0.5 / float(max(1, fps))

    def _is_playhead_on_clip(self) -> bool:
        if self._clip is None or self._track is None or self._track.kind is not TrackKind.VIDEO:
            return False
        return (
            self._clip.timeline_start - 1e-6
            <= self._playhead_sec
            <= self._clip.timeline_end + 1e-6
        )

    def _refresh_motion_pins_ui(self) -> None:
        is_video = bool(
            self._project is not None
            and self._track is not None
            and self._clip is not None
            and self._track.kind is TrackKind.VIDEO
        )
        if not is_video or self._clip is None:
            self._pin_add_btn.setEnabled(False)
            self._pin_add_btn.setToolTip("Select a video clip inside playhead bounds to pin animation")
            self._pin_remove_btn.setEnabled(False)
            self._pin_prev_btn.setEnabled(False)
            self._pin_next_btn.setEnabled(False)
            self._pin_count_label.setText("0 Pins")
            self._pin_status_label.setText("Select a video clip")
            return

        in_bounds = self._is_playhead_on_clip()
        self._pin_add_btn.setEnabled(in_bounds)
        self._pin_add_btn.setToolTip(
            "Pin current Opacity, Scale, and Offset X/Y at playhead (K)"
            if in_bounds
            else "Move playhead inside clip bounds to add or update an animation pin"
        )
        tol = self._keyframe_tolerance()
        matched_kf = (
            find_clip_keyframe_at(self._clip, self._playhead_sec, tolerance_sec=tol)
            if in_bounds
            else None
        )
        at_pin = matched_kf is not None
        self._pin_remove_btn.setEnabled(at_pin)
        self._pin_prev_btn.setEnabled(
            find_adjacent_keyframe_time(self._clip, self._playhead_sec, -1) is not None
        )
        self._pin_next_btn.setEnabled(
            find_adjacent_keyframe_time(self._clip, self._playhead_sec, 1) is not None
        )
        count = len(self._clip.keyframes)
        if not in_bounds:
            self._pin_count_label.setText(f"{count} Pin{'s' if count != 1 else ''}")
            self._pin_status_label.setText("Move playhead over clip to pin")
        elif count == 0:
            self._pin_count_label.setText("0 Pins")
            self._pin_status_label.setText("No pins — click ◆ Add/Update Pin or press K")
        elif matched_kf is not None:
            pin_idx = self._clip.keyframes.index(matched_kf) + 1
            self._pin_count_label.setText(f"On Pin {pin_idx}/{count}")
            self._pin_status_label.setText(f"On pin ({pin_idx}/{count})")
        elif count == 1:
            self._pin_count_label.setText("1 Pin • Hold")
            self._pin_status_label.setText("Holding 1 pin — edit values here or drag preview to create Pin 2")
        else:
            self._pin_count_label.setText(f"{count} Pins • Interpolating")
            self._pin_status_label.setText(f"Interpolated between {count} pins")

        allow_animated_edit = in_bounds or (count == 0)
        for w in (
            self._opacity_slider,
            self._opacity_spin,
            self._scale_slider,
            self._scale_spin,
            self._offset_x_spin,
            self._offset_y_spin,
            self._rotation_slider,
            self._rotation_spin,
            self._rot_m90_btn,
            self._rot_0_btn,
            self._rot_p90_btn,
            self._reset_fit_btn,
        ):
            w.setEnabled(allow_animated_edit)
        can_fill = bool(
            allow_animated_edit
            and self._media_info is not None
            and self._media_info.width > 0
            and self._media_info.height > 0
        )
        self._fill_frame_btn.setEnabled(can_fill)

    def _is_playhead_on_callout(self) -> bool:
        if self._callout is None:
            return False
        return (
            self._callout.timeline_start - 1e-6
            <= self._playhead_sec
            <= self._callout.timeline_end + 1e-6
        )

    def _update_callout_text_color_swatch(self, color_hex: str) -> None:
        self._callout_text_color_swatch.setStyleSheet(
            f"background-color: {color_hex}; border: 1px solid #94a3b8; border-radius: 4px;"
        )

    def _refresh_callout_pins_ui(self) -> None:
        if self._project is None or self._callout is None:
            self._callout_pin_add_btn.setEnabled(False)
            self._callout_pin_remove_btn.setEnabled(False)
            self._callout_pin_prev_btn.setEnabled(False)
            self._callout_pin_next_btn.setEnabled(False)
            self._callout_pin_count_label.setText("0 Pins")
            self._callout_pin_status_label.setText("Select a text or callout overlay")
            return

        in_bounds = self._is_playhead_on_callout()
        self._callout_pin_add_btn.setEnabled(in_bounds)
        self._callout_pin_add_btn.setToolTip(
            "Pin Position, Scale, Rotation, Opacity & Text Color at playhead (K)"
            if in_bounds
            else "Move playhead inside callout bounds to add or update an animation pin"
        )
        tol = self._keyframe_tolerance()
        matched_kf = (
            find_callout_keyframe_at(self._callout, self._playhead_sec, tolerance_sec=tol)
            if in_bounds
            else None
        )
        self._callout_pin_remove_btn.setEnabled(matched_kf is not None)
        self._callout_pin_prev_btn.setEnabled(
            find_adjacent_callout_keyframe_time(self._callout, self._playhead_sec, -1) is not None
        )
        self._callout_pin_next_btn.setEnabled(
            find_adjacent_callout_keyframe_time(self._callout, self._playhead_sec, 1) is not None
        )
        count = len(self._callout.keyframes)
        if not in_bounds:
            self._callout_pin_count_label.setText(f"{count} Pin{'s' if count != 1 else ''}")
            self._callout_pin_status_label.setText("Move playhead over text/callout to pin")
        elif count == 0:
            self._callout_pin_count_label.setText("0 Pins")
            self._callout_pin_status_label.setText("No pins — click ◆ Add/Update Pin or press K")
        elif matched_kf is not None:
            pin_idx = self._callout.keyframes.index(matched_kf) + 1
            self._callout_pin_count_label.setText(f"On Pin {pin_idx}/{count}")
            self._callout_pin_status_label.setText(f"On pin ({pin_idx}/{count})")
        elif count == 1:
            self._callout_pin_count_label.setText("1 Pin • Hold")
            self._callout_pin_status_label.setText(
                "Holding 1 pin — edit color, rotation, or position to create Pin 2"
            )
        else:
            self._callout_pin_count_label.setText(f"{count} Pins • Interpolating")
            self._callout_pin_status_label.setText(f"Interpolated between {count} pins")

    def set_playhead(self, seconds: float) -> None:
        """Update current playhead timestamp and refresh evaluated animation widgets."""
        self._playhead_sec = max(0.0, float(seconds))
        if (
            self._project is not None
            and self._track is not None
            and self._clip is not None
            and self._track.kind is TrackKind.VIDEO
        ):
            if self._clip.keyframes:
                eval_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
                eval_op = evaluate_clip_opacity(self._clip, self._playhead_sec)
                blockers = [
                    QSignalBlocker(self._opacity_slider),
                    QSignalBlocker(self._opacity_spin),
                    QSignalBlocker(self._scale_slider),
                    QSignalBlocker(self._scale_spin),
                    QSignalBlocker(self._offset_x_spin),
                    QSignalBlocker(self._offset_y_spin),
                    QSignalBlocker(self._rotation_slider),
                    QSignalBlocker(self._rotation_spin),
                ]
                op_pct = eval_op * 100.0
                self._opacity_slider.setValue(int(round(op_pct)))
                self._opacity_spin.setValue(op_pct)
                scale_pct = eval_tf.scale * 100.0
                self._scale_slider.setValue(min(500, max(10, int(round(scale_pct)))))
                self._scale_spin.setValue(scale_pct)
                self._offset_x_spin.setValue(eval_tf.offset_x)
                self._offset_y_spin.setValue(eval_tf.offset_y)
                rot_slider_val = min(1800, max(-1800, int(round(eval_tf.rotation_deg * 10.0))))
                self._rotation_slider.setValue(rot_slider_val)
                self._rotation_spin.setValue(eval_tf.rotation_deg)
                _ = blockers
            self._refresh_motion_pins_ui()
            self._sync_track_controls()
            return

        if self._project is not None and self._callout is not None:
            if self._callout.keyframes:
                eval_tf = evaluate_callout_local_transform(self._callout, self._playhead_sec)
                eval_op = evaluate_callout_local_opacity(self._callout, self._playhead_sec)
                eval_color = evaluate_callout_text_color(self._callout, self._playhead_sec)
                blockers = [
                    QSignalBlocker(self._callout_opacity_slider),
                    QSignalBlocker(self._callout_opacity_spin),
                    QSignalBlocker(self._callout_scale_slider),
                    QSignalBlocker(self._callout_scale_spin),
                    QSignalBlocker(self._callout_offset_x_spin),
                    QSignalBlocker(self._callout_offset_y_spin),
                    QSignalBlocker(self._callout_rotation_slider),
                    QSignalBlocker(self._callout_rotation_spin),
                ]
                op_pct = eval_op * 100.0
                self._callout_opacity_slider.setValue(int(round(op_pct)))
                self._callout_opacity_spin.setValue(op_pct)
                sc_pct = eval_tf.scale * 100.0
                self._callout_scale_slider.setValue(min(400, max(10, int(round(sc_pct)))))
                self._callout_scale_spin.setValue(sc_pct)
                self._callout_offset_x_spin.setValue(eval_tf.offset_x)
                self._callout_offset_y_spin.setValue(eval_tf.offset_y)
                rot_slider_val = min(1800, max(-1800, int(round(eval_tf.rotation_deg * 10.0))))
                self._callout_rotation_slider.setValue(rot_slider_val)
                self._callout_rotation_spin.setValue(eval_tf.rotation_deg)
                self._update_callout_text_color_swatch(eval_color)
                _ = blockers
            self._refresh_callout_pins_ui()
            self._sync_callout_animated_enabled()
            self._sync_track_controls()

    def sync_live_transform_readout(self) -> None:
        """Fast lightweight transform widget update during live preview canvas drags."""
        if (
            self._project is not None
            and self._track is not None
            and self._clip is not None
            and self._clip_container.isVisible()
            and self._track.kind is TrackKind.VIDEO
        ):
            eval_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
            blockers = [
                QSignalBlocker(self._scale_slider),
                QSignalBlocker(self._scale_spin),
                QSignalBlocker(self._offset_x_spin),
                QSignalBlocker(self._offset_y_spin),
                QSignalBlocker(self._rotation_slider),
                QSignalBlocker(self._rotation_spin),
            ]
            scale_pct = eval_tf.scale * 100.0
            self._scale_slider.setValue(min(500, max(10, int(round(scale_pct)))))
            self._scale_spin.setValue(scale_pct)
            self._offset_x_spin.setValue(eval_tf.offset_x)
            self._offset_y_spin.setValue(eval_tf.offset_y)
            self._rotation_slider.setValue(
                min(1800, max(-1800, int(round(eval_tf.rotation_deg * 10.0))))
            )
            self._rotation_spin.setValue(eval_tf.rotation_deg)
            _ = blockers
            if self._clip.keyframes:
                self._refresh_motion_pins_ui()
            return

        if (
            self._project is not None
            and self._callout is not None
            and self._callout_container.isVisible()
        ):
            eval_tf = evaluate_callout_local_transform(self._callout, self._playhead_sec)
            blockers = [
                QSignalBlocker(self._callout_scale_slider),
                QSignalBlocker(self._callout_scale_spin),
                QSignalBlocker(self._callout_offset_x_spin),
                QSignalBlocker(self._callout_offset_y_spin),
                QSignalBlocker(self._callout_rotation_slider),
                QSignalBlocker(self._callout_rotation_spin),
            ]
            sc_pct = eval_tf.scale * 100.0
            self._callout_scale_slider.setValue(min(400, max(10, int(round(sc_pct)))))
            self._callout_scale_spin.setValue(sc_pct)
            self._callout_offset_x_spin.setValue(eval_tf.offset_x)
            self._callout_offset_y_spin.setValue(eval_tf.offset_y)
            self._callout_rotation_slider.setValue(
                min(1800, max(-1800, int(round(eval_tf.rotation_deg * 10.0))))
            )
            self._callout_rotation_spin.setValue(eval_tf.rotation_deg)
            _ = blockers
            if self._callout.keyframes:
                self._refresh_callout_pins_ui()

    def set_clip(
        self,
        project: Project | None,
        track: Track | None,
        clip: Clip | None,
        media_info: MediaInfo | None = None,
        *,
        playhead_sec: float | None = None,
    ) -> None:
        """Bind widgets to the selected clip without firing edit signals."""
        self._project = project
        self._track = track
        self._clip = clip
        self._callout = None
        self._media_info = media_info
        if playhead_sec is not None:
            self._playhead_sec = max(0.0, float(playhead_sec))

        self._panel_title.setText("Clip Inspector")
        self._callout_container.setVisible(False)
        self._clip_container.setVisible(True)

        has_clip = project is not None and track is not None and clip is not None
        is_video = has_clip and track is not None and track.kind is TrackKind.VIDEO
        can_fill = bool(
            is_video
            and media_info is not None
            and media_info.width > 0
            and media_info.height > 0
        )

        for w in (
            self._blend_combo,
            self._opacity_slider,
            self._opacity_spin,
            self._scale_slider,
            self._scale_spin,
            self._offset_x_spin,
            self._offset_y_spin,
            self._rotation_slider,
            self._rotation_spin,
            self._rot_m90_btn,
            self._rot_0_btn,
            self._rot_p90_btn,
            self._reset_fit_btn,
        ):
            w.setEnabled(bool(is_video))
        self._fill_frame_btn.setEnabled(can_fill)

        has_audio_controls = has_clip and (
            (track is not None and track.kind is TrackKind.AUDIO)
            or (clip is not None and clip.has_audio)
        )
        self._volume_slider.setEnabled(bool(has_audio_controls))
        self._volume_spin.setEnabled(bool(has_audio_controls))
        self._mute_check.setEnabled(bool(has_clip))
        self._sync_speed_controls(
            has_clip=bool(has_clip),
            is_video=bool(is_video),
            has_audio=bool(has_audio_controls),
        )
        self._sync_color_and_fx_controls(is_video=bool(is_video))
        self._sync_ai_controls(is_video=bool(is_video))
        self._sync_beat_controls(has_audio_clip=bool(has_audio_controls))

        if not has_clip or clip is None or track is None:
            self._track_badge.setText("No Selection")
            self._clip_name_label.setText("Select a clip on the timeline")
            self._refresh_motion_pins_ui()
            self._sync_track_controls()
            return

        self._track_badge.setText(track.name)
        self._clip_name_label.setText(
            f"{Path(clip.source_path).name}  ({clip.duration:.2f}s)"
        )

        blockers = [
            QSignalBlocker(self._blend_combo),
            QSignalBlocker(self._opacity_slider),
            QSignalBlocker(self._opacity_spin),
            QSignalBlocker(self._scale_slider),
            QSignalBlocker(self._scale_spin),
            QSignalBlocker(self._offset_x_spin),
            QSignalBlocker(self._offset_y_spin),
            QSignalBlocker(self._rotation_slider),
            QSignalBlocker(self._rotation_spin),
            QSignalBlocker(self._volume_slider),
            QSignalBlocker(self._volume_spin),
            QSignalBlocker(self._mute_check),
        ]

        blend_idx = self._blend_combo.findData(clip.blend_mode.value)
        if blend_idx >= 0:
            self._blend_combo.setCurrentIndex(blend_idx)

        eval_op = evaluate_clip_opacity(clip, self._playhead_sec)
        op_pct = eval_op * 100.0
        self._opacity_slider.setValue(int(round(op_pct)))
        self._opacity_spin.setValue(op_pct)

        eval_tf = evaluate_clip_transform(clip, self._playhead_sec)
        scale_pct = eval_tf.scale * 100.0
        self._scale_slider.setValue(min(500, max(10, int(round(scale_pct)))))
        self._scale_spin.setValue(scale_pct)

        self._offset_x_spin.setValue(eval_tf.offset_x)
        self._offset_y_spin.setValue(eval_tf.offset_y)
        self._rotation_slider.setValue(min(1800, max(-1800, int(round(eval_tf.rotation_deg * 10.0)))))
        self._rotation_spin.setValue(eval_tf.rotation_deg)

        vol_pct = clip.volume * 100.0
        self._volume_slider.setValue(min(200, max(0, int(round(vol_pct)))))
        self._volume_spin.setValue(vol_pct)
        self._mute_check.setChecked(clip.muted)
        _ = blockers
        self._refresh_motion_pins_ui()
        self._sync_speed_controls(
            has_clip=bool(has_clip),
            is_video=bool(is_video),
            has_audio=bool(has_audio_controls),
        )
        self._sync_color_and_fx_controls(is_video=bool(is_video))
        self._sync_ai_controls(is_video=bool(is_video))
        self._sync_beat_controls(has_audio_clip=bool(has_audio_controls))
        self._sync_track_controls()

    def set_matte_engine_factory(
        self,
        factory: Callable[[], MatteEngine] | None,
    ) -> None:
        """Inject a custom/mock MatteEngine factory (used in automated UI tests)."""
        self._matte_engine_factory = factory

    def set_hand_detector_factory(
        self,
        factory: Callable[[], HandDetector] | None,
    ) -> None:
        """Inject a custom/mock HandDetector factory (used in automated UI tests)."""
        self._hand_detector_factory = factory
        self._sync_track_controls()

    def set_tracker_engine_factory(
        self,
        factory: Callable[[], ObjectTrackerEngine] | None,
    ) -> None:
        """Inject a custom/mock ObjectTrackerEngine factory (used in automated UI tests)."""
        self._tracker_engine_factory = factory
        self._sync_track_controls()

    def set_track_pick_checked(self, checked: bool) -> None:
        """Sync Track Object / Pick Hand toggle buttons without re-emitting trackPickToggled."""
        flag = bool(checked)
        if self.current_tracker_mode is TrackerMode.HAND_LANDMARK:
            blocker = QSignalBlocker(self._hand_pick_btn)
            self._hand_pick_btn.setChecked(flag)
            _ = blocker
        else:
            blocker = QSignalBlocker(self._track_pick_btn)
            self._track_pick_btn.setChecked(flag)
            _ = blocker

    def show_track_error(self, target_id: str | None, message: str) -> None:
        """Display an inline tracking error banner for target_id."""
        self._track_error_target_id = target_id
        self._track_error_text = str(message)
        self._sync_track_controls()

    @property
    def current_tracker_mode(self) -> TrackerMode:
        raw = self._tracker_kind_combo.currentData()
        try:
            return TrackerMode(str(raw))
        except ValueError:
            return TrackerMode.OBJECT_CSRT

    @property
    def current_hand_side(self) -> HandSide:
        raw = self._hand_side_combo.currentData()
        try:
            return HandSide(str(raw))
        except ValueError:
            return HandSide.AUTO

    @property
    def current_hand_anchor(self) -> HandAnchor:
        raw = self._hand_anchor_combo.currentData()
        try:
            return HandAnchor(str(raw))
        except ValueError:
            return HandAnchor.INDEX_TIP

    @property
    def is_track_scale_enabled(self) -> bool:
        return self._track_scale_check.isChecked()

    @property
    def is_track_bidirectional(self) -> bool:
        raw_mode = self._track_mode_combo.currentData()
        return str(raw_mode) != "forward"

    def _is_bottommost_video_track(self) -> bool:
        if self._project is None or self._track is None or self._track.kind is not TrackKind.VIDEO:
            return False
        video_tracks = [t for t in self._project.tracks if t.kind is TrackKind.VIDEO]
        return bool(video_tracks and video_tracks[0].id == self._track.id)

    def _sync_track_controls(self) -> None:
        worker_running = self._track_worker is not None and self._track_worker.isRunning()
        tracker_mode = self.current_tracker_mode
        is_hand_mode = tracker_mode is TrackerMode.HAND_LANDMARK
        if is_hand_mode:
            tracker_ok = (
                probe_hand_tracker_available()
                or (self._hand_detector_factory is not None)
                or (self._tracker_engine_factory is not None)
            )
        else:
            tracker_ok = probe_tracker_available() or (self._tracker_engine_factory is not None)

        self._hand_track_opts_widget.setVisible(is_hand_mode)
        self._hand_pick_btn.setVisible(is_hand_mode)
        self._tracker_kind_combo.setEnabled(not worker_running)
        self._hand_side_combo.setEnabled(not worker_running)
        self._hand_anchor_combo.setEnabled(not worker_running)

        if self._track_pick_btn.isCheckable() != (not is_hand_mode):
            if self._track_pick_btn.isChecked():
                blocker = QSignalBlocker(self._track_pick_btn)
                self._track_pick_btn.setChecked(False)
                _ = blocker
            self._track_pick_btn.setCheckable(not is_hand_mode)

        current_target_id: str | None = None
        if self._callout is not None and self._project is not None:
            current_target_id = self._callout.id
            self._track_card.setVisible(True)
            k_count = len(self._callout.keyframes)
            self._track_badge.setText(
                "Tracking..."
                if worker_running
                else (
                    f"{k_count} Pins"
                    if k_count
                    else ("Ready" if tracker_ok else ("No AI" if is_hand_mode else "No OpenCV"))
                )
            )
            self._track_pick_btn.setEnabled(bool(tracker_ok and not worker_running))
            self._hand_pick_btn.setEnabled(bool(tracker_ok and not worker_running))
            if is_hand_mode:
                self._track_pick_btn.setText("✋ Track Hand on Video")
                self._track_pick_btn.setToolTip(
                    "Automatically track the chosen hand anchor on the underlying video clip"
                    if tracker_ok
                    else "Install onnxruntime-directml and opencv-contrib-python-headless"
                )
            else:
                self._track_pick_btn.setText("🎯 Track Object on Video")
                self._track_pick_btn.setToolTip(
                    "Click or drag a box around a moving subject on the preview video"
                    if tracker_ok
                    else "Install opencv-contrib-python-headless (uv sync --extra track)"
                )
            self._track_clear_btn.setEnabled(bool(k_count > 0 and not worker_running))
            self._track_scale_check.setEnabled(not worker_running)
            self._track_mode_combo.setEnabled(not worker_running)
            show_err = bool(
                self._track_error_text
                and (self._track_error_target_id is None or self._track_error_target_id == current_target_id)
            )
            self._track_error_label.setText(self._track_error_text if show_err else "")
            self._track_error_label.setVisible(show_err)
            return

        is_video = bool(
            self._project is not None
            and self._track is not None
            and self._clip is not None
            and self._track.kind is TrackKind.VIDEO
        )
        if not is_video or self._clip is None:
            self._track_card.setVisible(False)
            self._track_error_label.setVisible(False)
            return

        current_target_id = self._clip.id
        self._track_card.setVisible(True)
        k_count = len(self._clip.keyframes)
        is_base_v1 = self._is_bottommost_video_track()
        if worker_running:
            self._track_badge.setText("Tracking...")
        elif is_base_v1:
            self._track_badge.setText("V1 Base")
        elif k_count > 0:
            self._track_badge.setText(f"{k_count} Pins")
        else:
            self._track_badge.setText("Ready" if tracker_ok else ("No AI" if is_hand_mode else "No OpenCV"))

        # Safeguard #3: Disable Track on V1 with clear tooltip pointing to V2-V4 or Callouts.
        if is_base_v1:
            self._track_pick_btn.setEnabled(False)
            self._hand_pick_btn.setEnabled(False)
            self._track_pick_btn.setText(
                "✋ Track Hand on Video" if is_hand_mode else "🎯 Track Object on Video"
            )
            self._track_pick_btn.setToolTip(
                "Select an overlay clip (V2–V4) or Callout Pin to track onto a background video layer"
            )
        else:
            self._track_pick_btn.setEnabled(bool(tracker_ok and not worker_running))
            self._hand_pick_btn.setEnabled(bool(tracker_ok and not worker_running))
            if is_hand_mode:
                self._track_pick_btn.setText("✋ Track Hand on Video")
                self._track_pick_btn.setToolTip(
                    "Automatically track the chosen hand anchor on the underlying video clip"
                    if tracker_ok
                    else "Install onnxruntime-directml and opencv-contrib-python-headless"
                )
            else:
                self._track_pick_btn.setText("🎯 Track Object on Video")
                self._track_pick_btn.setToolTip(
                    "Click or drag a box around a moving subject on the preview video"
                    if tracker_ok
                    else "Install opencv-contrib-python-headless (uv sync --extra track)"
                )
        self._track_clear_btn.setEnabled(bool(k_count > 0 and not worker_running))
        self._track_scale_check.setEnabled(not worker_running)
        self._track_mode_combo.setEnabled(not worker_running)
        show_err = bool(
            self._track_error_text
            and (self._track_error_target_id is None or self._track_error_target_id == current_target_id)
        )
        self._track_error_label.setText(self._track_error_text if show_err else "")
        self._track_error_label.setVisible(show_err)

    def _on_tracker_kind_changed(self, _index: int) -> None:
        if self._hand_pick_btn.isChecked():
            blocker = QSignalBlocker(self._hand_pick_btn)
            self._hand_pick_btn.setChecked(False)
            _ = blocker
            self.trackPickToggled.emit(False)
        if self._track_pick_btn.isChecked():
            blocker = QSignalBlocker(self._track_pick_btn)
            self._track_pick_btn.setChecked(False)
            _ = blocker
            self.trackPickToggled.emit(False)
        self._track_error_text = ""
        self._track_error_target_id = None
        self._sync_track_controls()

    def _on_track_pick_btn_toggled(self, checked: bool) -> None:
        if self.current_tracker_mode is TrackerMode.OBJECT_CSRT:
            self.trackPickToggled.emit(bool(checked))

    def _on_track_pick_btn_clicked(self) -> None:
        if self.current_tracker_mode is TrackerMode.HAND_LANDMARK:
            self.autoTrackHandRequested.emit()

    def _on_hand_pick_btn_toggled(self, checked: bool) -> None:
        if self.current_tracker_mode is TrackerMode.HAND_LANDMARK:
            self.trackPickToggled.emit(bool(checked))

    def _on_clear_track_pins_clicked(self) -> None:
        if self._callout is not None:
            self.clearTrackPinsRequested.emit("callout", self._callout.id)
        elif self._clip is not None:
            self.clearTrackPinsRequested.emit("clip", self._clip.id)

    def start_object_tracking(
        self,
        *,
        target_kind: str,
        target_id: str,
        ref_clip: Clip,
        selection: TrackSelection,
        canvas_size: tuple[int, int],
        media_info: MediaInfo | None = None,
    ) -> bool:
        """Start off-thread CSRT or 21-Keypoint Hand tracking on ref_clip."""
        if self._track_worker is not None and self._track_worker.isRunning():
            return False

        self._track_error_target_id = None
        self._track_error_text = ""
        self._track_error_label.setVisible(False)
        self._track_cancel_event.clear()
        self._track_progress_bar.setValue(0)
        mode = self.current_tracker_mode
        self._track_progress_label.setText(
            "Initializing 21-keypoint hand tracker..."
            if mode is TrackerMode.HAND_LANDMARK
            else "Initializing motion tracker..."
        )
        self._track_progress_box.setVisible(True)
        self._track_cancel_btn.setEnabled(True)

        worker = TrackWorker(
            target_kind=target_kind,
            target_id=target_id,
            ref_clip=ref_clip,
            selection=selection,
            canvas_size=canvas_size,
            media_info=media_info,
            bidirectional=self.is_track_bidirectional,
            track_scale=self.is_track_scale_enabled,
            cancel_event=self._track_cancel_event,
            engine_factory=self._tracker_engine_factory,
            tracker_mode=mode,
            hand_side=self.current_hand_side,
            hand_anchor=self.current_hand_anchor,
            hand_detector_factory=self._hand_detector_factory,
            parent=self,
        )
        worker.progressChanged.connect(self._on_track_progress)
        worker.trackReady.connect(self._on_track_ready)
        worker.trackCancelled.connect(self._on_track_cancelled)
        worker.trackFailed.connect(self._on_track_failed)
        self._track_worker = worker
        self._sync_track_controls()
        worker.start()
        return True

    def _on_cancel_track_clicked(self) -> None:
        if self._track_worker is not None and self._track_worker.isRunning():
            self._track_cancel_event.set()
            self._track_cancel_btn.setEnabled(False)
            self._track_progress_label.setText("Cancelling motion tracking...")

    def _on_track_progress(
        self,
        _target_kind: str,
        _target_id: str,
        progress: object,
    ) -> None:
        if not isinstance(progress, TrackProgress):
            return
        pct = min(100, max(0, int(round(progress.fraction * 100.0))))
        self._track_progress_bar.setValue(pct)
        if progress.stage == "downloading":
            mb_done = progress.completed_steps / (1024.0 * 1024.0)
            mb_tot = progress.total_steps / (1024.0 * 1024.0) if progress.total_steps > 0 else 0.0
            msg = (
                f"Downloading Hand AI models: {mb_done:.1f} / {mb_tot:.1f} MB"
                if mb_tot > 0
                else f"Downloading Hand AI models: {mb_done:.1f} MB"
            )
            self._track_progress_label.setText(msg)
            return
        dir_lbl = "Reverse" if progress.direction == "backward" else "Forward"
        self._track_progress_label.setText(
            f"{dir_lbl}: {progress.completed_steps}/{progress.total_steps} ({progress.fps:.1f} fps)"
        )

    def _retire_worker(self, worker: QThread | None) -> None:
        """Retain a finishing QThread reference until its C++ finished signal arrives."""
        if worker is None:
            return
        if worker.isFinished():
            return
        self._retired_workers.append(worker)
        worker.finished.connect(
            lambda w=worker: (
                self._retired_workers.remove(w)
                if w in self._retired_workers
                else None
            )
        )

    def _finish_track_worker_ui(self) -> None:
        self._retire_worker(self._track_worker)
        self._track_worker = None
        self._track_progress_box.setVisible(False)
        self._track_cancel_btn.setEnabled(True)
        self._sync_track_controls()

    def _on_track_ready(
        self,
        target_kind: str,
        target_id: str,
        samples: list[Any],
        anchor_time: float,
        track_scale: bool,
    ) -> None:
        if not samples:
            self._track_error_target_id = target_id
            self._track_error_text = "No matching hand detected in reference video clip."
            self._finish_track_worker_ui()
            self.statusMessage.emit(self._track_error_text)
            return
        self._track_error_target_id = None
        self._track_error_text = ""
        self._finish_track_worker_ui()
        self.trackCompleted.emit(target_kind, target_id, samples, anchor_time, track_scale)

    def _on_track_cancelled(self, _target_kind: str, _target_id: str) -> None:
        self._finish_track_worker_ui()
        self.statusMessage.emit("Object tracking cancelled")

    def _on_track_failed(self, _target_kind: str, target_id: str, detail: str) -> None:
        self._track_error_target_id = target_id
        self._track_error_text = f"Tracking failed: {detail} (details in ai_cutout.log)"
        self._finish_track_worker_ui()
        self.statusMessage.emit(f"Object tracking failed: {detail}")

    def shutdown(self) -> None:
        """Cancel and join any running AI cutout or object-tracking worker threads cleanly."""
        if self._cutout_worker is not None and self._cutout_worker.isRunning():
            self._cutout_cancel_event.set()
            self._cutout_worker.wait(5000)
        self._cutout_worker = None
        self._active_worker_clip_id = None

        if self._track_worker is not None and self._track_worker.isRunning():
            self._track_cancel_event.set()
            self._track_worker.wait(5000)
        self._track_worker = None

        if self._beat_worker is not None and self._beat_worker.isRunning():
            self._beat_cancel_event.set()
            self._beat_worker.wait(5000)
        self._beat_worker = None

        self._retimed_debounce_timer.stop()
        if self._retimed_worker is not None and self._retimed_worker.isRunning():
            self._retimed_cancel_event.set()
            self._retimed_worker.wait(5000)
        self._retimed_worker = None

        for worker in list(self._retired_workers):
            if worker.isRunning():
                worker.wait(5000)
        self._retired_workers.clear()

    def set_retimed_preview_factory(self, factory: Callable[..., Any] | None) -> None:
        """Override retimed preview generator (for deterministic tests)."""
        self._retimed_preview_factory = factory

    def _is_selected_clip_image(self) -> bool:
        if self._clip is None:
            return False
        if self._media_info is not None:
            return bool(self._media_info.is_image)
        return Path(self._clip.source_path).suffix.lower() in IMAGE_EXTENSIONS

    def schedule_retimed_preview_for_clip(self, clip: Clip | None) -> None:
        """Debounced trigger for background <=540p reversed/minterpolated preview generation."""
        if clip is None:
            return
        is_img = self._is_selected_clip_image()
        if not needs_retimed_preview_cache(clip, is_image=is_img):
            return
        if self._retimed_worker is not None and self._retimed_worker.isRunning():
            self._retimed_cancel_event.set()
            old_w = self._retimed_worker
            self._retired_workers.append(old_w)
            old_w.finished.connect(
                lambda w=old_w: self._retired_workers.remove(w)
                if w in self._retired_workers
                else None
            )
            self._retimed_worker = None
        self._pending_retimed_clip_id = clip.id
        self._retimed_debounce_timer.start()

    def _start_pending_retimed_preview(self) -> None:
        clip_id = self._pending_retimed_clip_id
        self._pending_retimed_clip_id = None
        if clip_id is None or self._project is None:
            return
        found = find_clip_and_track(self._project, clip_id)
        if found is None:
            return
        track, clip = found
        if track.kind is not TrackKind.VIDEO:
            return
        info = self._media_info if (self._clip is clip) else None
        is_img = (
            bool(info.is_image)
            if info is not None
            else (Path(clip.source_path).suffix.lower() in IMAGE_EXTENSIONS)
        )
        if not needs_retimed_preview_cache(clip, is_image=is_img):
            return

        if self._retimed_worker is not None and self._retimed_worker.isRunning():
            self._retimed_cancel_event.set()
            old_w = self._retimed_worker
            self._retired_workers.append(old_w)
            old_w.finished.connect(
                lambda w=old_w: self._retired_workers.remove(w)
                if w in self._retired_workers
                else None
            )
            self._retimed_worker = None

        self._retimed_cancel_event = threading.Event()
        worker = RetimedPreviewWorker(
            clip,
            fps=self._project.fps,
            media_info=info,
            cancel_event=self._retimed_cancel_event,
            generator_fn=self._retimed_preview_factory,
            parent=self,
        )
        self._retimed_worker = worker
        worker.proxyReady.connect(self._on_retimed_proxy_ready)
        worker.proxyFailed.connect(self._on_retimed_proxy_failed)
        worker.start()

    def _on_retimed_proxy_ready(self, cache_key: object, proxy_path: str) -> None:
        self.retimedProxyReady.emit(cache_key, proxy_path)

    def _on_retimed_proxy_failed(self, _clip_id: str, detail: str) -> None:
        self.statusMessage.emit(f"Retimed preview warning: {detail}")

    def _add_color_slider_row(
        self,
        form: QFormLayout,
        label: str,
        field_name: str,
        min_pct: int,
        max_pct: int,
        merge_key: str,
        description: str,
        *,
        suffix: str = "",
    ) -> tuple[QSlider, QDoubleSpinBox]:
        row = QHBoxLayout()
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        slider.setRange(min_pct, max_pct)
        spin = QDoubleSpinBox()
        spin.setRange(float(min_pct), float(max_pct))
        spin.setDecimals(0)
        if suffix:
            spin.setSuffix(suffix)
        spin.setSingleStep(5.0)

        def _on_slider(val: int) -> None:
            blocker = QSignalBlocker(spin)
            spin.setValue(float(val))
            _ = blocker
            self._apply_color_field_pct(field_name, float(min_pct) / 100.0, float(max_pct) / 100.0, float(val), merge_key, description)

        def _on_spin(val: float) -> None:
            blocker = QSignalBlocker(slider)
            slider.setValue(min(max_pct, max(min_pct, int(round(val)))))
            _ = blocker
            self._apply_color_field_pct(field_name, float(min_pct) / 100.0, float(max_pct) / 100.0, float(val), merge_key, description)

        slider.valueChanged.connect(_on_slider)
        spin.valueChanged.connect(_on_spin)
        row.addWidget(slider, 1)
        row.addWidget(spin)
        form.addRow(label, row)
        return slider, spin

    def _apply_color_field_pct(
        self,
        field_name: str,
        lo: float,
        hi: float,
        pct: float,
        merge_key: str,
        description: str,
    ) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_val = min(hi, max(lo, float(pct) / 100.0))
        if abs(new_val - float(getattr(self._clip.color_grade, field_name))) < 1e-6:
            return
        setattr(self._clip.color_grade, field_name, new_val)
        self._reset_color_btn.setEnabled(not self._clip.color_grade.is_identity)
        self._emit_edit(before, merge_key, description)

    def _sync_speed_controls(
        self,
        *,
        has_clip: bool,
        is_video: bool,
        has_audio: bool,
    ) -> None:
        clip = self._clip if has_clip else None
        is_image = self._is_selected_clip_image()
        can_retime = bool(clip is not None and not is_image)

        for w in (
            self._speed_slider,
            self._speed_spin,
            self._reverse_check,
            *self._speed_preset_btns,
        ):
            w.setEnabled(can_retime)

        can_smooth = bool(can_retime and is_video and clip is not None and clip.speed < 1.0 - 1e-4)
        self._smooth_combo.setEnabled(can_smooth)
        self._preserve_pitch_check.setEnabled(bool(can_retime and has_audio))

        is_default_speed = bool(
            clip is None
            or (
                abs(clip.speed - 1.0) <= 1e-4
                and not clip.reversed
                and clip.smooth_slow_mo is SmoothSlowMoMode.OFF
                and clip.preserve_pitch
            )
        )
        self._reset_speed_btn.setEnabled(bool(can_retime and not is_default_speed))

        if is_image and clip is not None:
            self._speed_badge.setText("Image (Fixed)")
        elif clip is not None:
            prefix = "REV " if clip.reversed else ""
            self._speed_badge.setText(f"{prefix}{clip.speed:.2f}x")
        else:
            self._speed_badge.setText("1.00x")

        blockers = [
            QSignalBlocker(self._speed_slider),
            QSignalBlocker(self._speed_spin),
            QSignalBlocker(self._reverse_check),
            QSignalBlocker(self._preserve_pitch_check),
            QSignalBlocker(self._smooth_combo),
        ]
        spd = clip.speed if clip is not None else 1.0
        self._speed_slider.setValue(int(round(spd * 100.0)))
        self._speed_spin.setValue(spd)
        self._reverse_check.setChecked(bool(clip.reversed) if clip is not None else False)
        self._preserve_pitch_check.setChecked(
            bool(clip.preserve_pitch) if clip is not None else True
        )
        mode_val = (
            clip.smooth_slow_mo.value
            if clip is not None
            else SmoothSlowMoMode.OFF.value
        )
        sm_idx = self._smooth_combo.findData(mode_val)
        if sm_idx >= 0:
            self._smooth_combo.setCurrentIndex(sm_idx)
        _ = blockers

    def _sync_color_and_fx_controls(self, *, is_video: bool) -> None:
        clip = self._clip if is_video else None
        cg = clip.color_grade if clip is not None else ColorGrade()
        fx = clip.video_fx if clip is not None else VideoFx()

        for w in (
            self._exposure_slider,
            self._exposure_spin,
            self._contrast_slider,
            self._contrast_spin,
            self._saturation_slider,
            self._saturation_spin,
            self._brightness_slider,
            self._brightness_spin,
            self._temperature_slider,
            self._temperature_spin,
            self._tint_slider,
            self._tint_spin,
            self._highlights_slider,
            self._highlights_spin,
            self._shadows_slider,
            self._shadows_spin,
            self._sharpness_slider,
            self._sharpness_spin,
            self._vignette_slider,
            self._vignette_spin,
            self._rgb_split_slider,
            self._rgb_split_spin,
            self._glitch_slider,
            self._glitch_spin,
            self._zoom_blur_slider,
            self._zoom_blur_spin,
        ):
            w.setEnabled(bool(is_video))
        self._reset_color_btn.setEnabled(bool(is_video and not cg.is_identity))
        self._reset_fx_btn.setEnabled(bool(is_video and not fx.is_identity))

        blockers = [
            QSignalBlocker(self._exposure_slider),
            QSignalBlocker(self._exposure_spin),
            QSignalBlocker(self._contrast_slider),
            QSignalBlocker(self._contrast_spin),
            QSignalBlocker(self._saturation_slider),
            QSignalBlocker(self._saturation_spin),
            QSignalBlocker(self._brightness_slider),
            QSignalBlocker(self._brightness_spin),
            QSignalBlocker(self._temperature_slider),
            QSignalBlocker(self._temperature_spin),
            QSignalBlocker(self._tint_slider),
            QSignalBlocker(self._tint_spin),
            QSignalBlocker(self._highlights_slider),
            QSignalBlocker(self._highlights_spin),
            QSignalBlocker(self._shadows_slider),
            QSignalBlocker(self._shadows_spin),
            QSignalBlocker(self._sharpness_slider),
            QSignalBlocker(self._sharpness_spin),
            QSignalBlocker(self._vignette_slider),
            QSignalBlocker(self._vignette_spin),
            QSignalBlocker(self._rgb_split_slider),
            QSignalBlocker(self._rgb_split_spin),
            QSignalBlocker(self._glitch_slider),
            QSignalBlocker(self._glitch_spin),
            QSignalBlocker(self._zoom_blur_slider),
            QSignalBlocker(self._zoom_blur_spin),
        ]
        exp_val = cg.exposure * 100.0
        self._exposure_slider.setValue(int(round(exp_val)))
        self._exposure_spin.setValue(exp_val)

        con_val = cg.contrast * 100.0
        self._contrast_slider.setValue(int(round(con_val)))
        self._contrast_spin.setValue(con_val)

        sat_val = cg.saturation * 100.0
        self._saturation_slider.setValue(int(round(sat_val)))
        self._saturation_spin.setValue(sat_val)

        for slider, spin, raw in (
            (self._brightness_slider, self._brightness_spin, cg.brightness),
            (self._temperature_slider, self._temperature_spin, cg.temperature),
            (self._tint_slider, self._tint_spin, cg.tint),
            (self._highlights_slider, self._highlights_spin, cg.highlights),
            (self._shadows_slider, self._shadows_spin, cg.shadows),
            (self._sharpness_slider, self._sharpness_spin, cg.sharpness),
        ):
            pct = float(raw) * 100.0
            slider.setValue(int(round(pct)))
            spin.setValue(pct)

        vig_val = cg.vignette * 100.0
        self._vignette_slider.setValue(int(round(vig_val)))
        self._vignette_spin.setValue(vig_val)

        rgb_val = fx.rgb_split * 100.0
        self._rgb_split_slider.setValue(int(round(rgb_val)))
        self._rgb_split_spin.setValue(rgb_val)

        gl_val = fx.glitch * 100.0
        self._glitch_slider.setValue(int(round(gl_val)))
        self._glitch_spin.setValue(gl_val)

        zb_val = fx.zoom_blur * 100.0
        self._zoom_blur_slider.setValue(int(round(zb_val)))
        self._zoom_blur_spin.setValue(zb_val)
        _ = blockers

    def _sync_beat_controls(self, *, has_audio_clip: bool) -> None:
        running = self.is_beat_detect_running
        is_image = bool(
            self._clip is not None
            and (
                (self._media_info is not None and self._media_info.is_image)
                or Path(self._clip.source_path).suffix.lower() in IMAGE_EXTENSIONS
            )
        )
        can_detect = bool(has_audio_clip and self._clip is not None and not is_image and not running)
        self._beat_detect_btn.setEnabled(can_detect)
        self._beat_sens_slider.setEnabled(not running)
        self._beat_sens_spin.setEnabled(not running)
        self._beat_bass_check.setEnabled(not running)

        beat_count = (
            sum(1 for m in self._project.markers if m.kind == "beat")
            if self._project is not None
            else 0
        )
        self._beat_clear_btn.setEnabled(bool(beat_count > 0 and not running))
        if running:
            self._beat_badge.setText("Analyzing...")
        elif beat_count > 0 and self._last_bpm is not None and self._last_bpm > 0.0:
            self._beat_badge.setText(f"{self._last_bpm:.0f} BPM • {beat_count}")
        else:
            self._beat_badge.setText(f"{beat_count} Beat{'s' if beat_count != 1 else ''}")

        self._beat_error_label.setText(self._beat_error_text)
        self._beat_error_label.setVisible(bool(self._beat_error_text))

    def _on_beat_sens_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._beat_sens_spin)
        self._beat_sens_spin.setValue(int(value))
        _ = blocker

    def _on_beat_sens_spin(self, value: int) -> None:
        blocker = QSignalBlocker(self._beat_sens_slider)
        self._beat_sens_slider.setValue(int(value))
        _ = blocker

    def _on_detect_beats_clicked(self) -> None:
        if self._clip is None:
            return
        self.start_beat_detection(self._clip)

    def _on_clear_beats_clicked(self) -> None:
        self._beat_error_text = ""
        self._last_bpm = None
        self.clearBeatsRequested.emit()

    def start_beat_detection(self, clip: Clip) -> bool:
        """Start off-thread PyAV + NumPy beat detection for clip (Safeguard #4)."""
        if self.is_beat_detect_running:
            return False

        src_path = Path(clip.source_path)
        if not src_path.is_file():
            self._beat_error_text = f"Source file missing: {src_path.name}"
            self._sync_beat_controls(has_audio_clip=True)
            self.statusMessage.emit(f"Beat detection failed: missing {src_path}")
            return False

        self._beat_error_text = ""
        self._beat_cancel_event.clear()
        self._beat_progress_bar.setValue(0)
        self._beat_progress_label.setText(f"Analyzing {src_path.name}...")
        self._beat_progress_box.setVisible(True)
        self._beat_cancel_btn.setEnabled(True)

        worker = BeatDetectWorker(
            clip_id=clip.id,
            source_path=str(src_path),
            source_in=clip.source_in,
            duration=clip.duration,
            timeline_start=clip.timeline_start,
            bass_focus=self._beat_bass_check.isChecked(),
            sensitivity=float(self._beat_sens_slider.value()) / 100.0,
            cancel_event=self._beat_cancel_event,
            parent=self,
        )
        worker.progressChanged.connect(self._on_beat_progress)
        worker.beatsReady.connect(self._on_beats_ready)
        worker.beatsCancelled.connect(self._on_beats_cancelled)
        worker.beatsFailed.connect(self._on_beats_failed)
        self._beat_worker = worker
        self.beatBusyChanged.emit(True)
        has_audio = bool(
            self._clip is not None
            and (
                (self._track is not None and self._track.kind is TrackKind.AUDIO)
                or self._clip.has_audio
            )
        )
        self._sync_beat_controls(has_audio_clip=has_audio)
        worker.start()
        return True

    def _on_cancel_beat_detect_clicked(self) -> None:
        if self.is_beat_detect_running:
            self._beat_cancel_event.set()
            self._beat_cancel_btn.setEnabled(False)
            self._beat_progress_label.setText("Cancelling beat detection...")

    def _on_beat_progress(self, _clip_id: str, progress: object) -> None:
        if not isinstance(progress, BeatDetectProgress):
            return
        pct = min(100, max(0, int(round(progress.fraction * 100.0))))
        self._beat_progress_bar.setValue(pct)
        self._beat_progress_label.setText(f"Beat sync ({progress.stage})... {pct}%")

    def _finish_beat_worker_ui(self) -> None:
        self._retire_worker(self._beat_worker)
        self._beat_worker = None
        self._beat_progress_box.setVisible(False)
        self._beat_cancel_btn.setEnabled(True)
        self.beatBusyChanged.emit(False)
        has_audio = bool(
            self._clip is not None
            and (
                (self._track is not None and self._track.kind is TrackKind.AUDIO)
                or self._clip.has_audio
            )
        )
        self._sync_beat_controls(has_audio_clip=has_audio)

    def _on_beats_ready(self, clip_id: str, beat_times: list[Any], bpm: float) -> None:
        self._last_bpm = float(bpm) if beat_times else None
        if not beat_times:
            self._beat_error_text = "No rhythmic beats detected in this clip (silent or steady tone)."
        else:
            self._beat_error_text = ""
        self._finish_beat_worker_ui()
        self.beatsDetected.emit(clip_id, list(beat_times), float(bpm))

    def _on_beats_cancelled(self, _clip_id: str) -> None:
        self._finish_beat_worker_ui()
        self.statusMessage.emit("Beat detection cancelled")

    def _on_beats_failed(self, _clip_id: str, detail: str) -> None:
        self._beat_error_text = f"Beat detection failed: {detail}"
        self._finish_beat_worker_ui()
        self.statusMessage.emit(f"Beat detection failed: {detail}")

    @property
    def is_beat_detect_running(self) -> bool:
        return self._beat_worker is not None and self._beat_worker.isRunning()

    def _apply_speed(self, speed_mult: float, *, merge_key: str = "") -> None:
        before = self._snapshot()
        if before is None or self._project is None or self._clip is None or self._is_selected_clip_image():
            return
        new_spd = min(MAX_CLIP_SPEED, max(MIN_CLIP_SPEED, float(speed_mult)))
        if abs(new_spd - self._clip.speed) < 1e-4:
            return
        if not set_clip_speed(self._project, self._clip.id, new_spd, is_image=False):
            return
        is_video = self._track is not None and self._track.kind is TrackKind.VIDEO
        has_audio = bool(
            (self._track is not None and self._track.kind is TrackKind.AUDIO)
            or self._clip.has_audio
        )
        self._clip_name_label.setText(
            f"{Path(self._clip.source_path).name}  ({self._clip.duration:.2f}s)"
        )
        self._sync_speed_controls(has_clip=True, is_video=is_video, has_audio=has_audio)
        self._refresh_motion_pins_ui()
        self._emit_edit(before, merge_key, f"Change clip speed ({self._clip.speed:.2f}x)")
        if is_video:
            self.schedule_retimed_preview_for_clip(self._clip)

    def _on_speed_slider(self, value: int) -> None:
        spd = min(MAX_CLIP_SPEED, max(MIN_CLIP_SPEED, float(value) / 100.0))
        blocker = QSignalBlocker(self._speed_spin)
        self._speed_spin.setValue(spd)
        _ = blocker
        self._apply_speed(spd, merge_key="clip_speed")

    def _on_speed_spin(self, value: float) -> None:
        spd = min(MAX_CLIP_SPEED, max(MIN_CLIP_SPEED, float(value)))
        blocker = QSignalBlocker(self._speed_slider)
        self._speed_slider.setValue(int(round(spd * 100.0)))
        _ = blocker
        self._apply_speed(spd, merge_key="clip_speed")

    def _on_reverse_toggled(self, checked: bool) -> None:
        before = self._snapshot()
        if before is None or self._project is None or self._clip is None or self._is_selected_clip_image():
            return
        if self._clip.reversed == bool(checked):
            return
        set_clip_reversed(self._project, self._clip.id, bool(checked), is_image=False)
        is_video = self._track is not None and self._track.kind is TrackKind.VIDEO
        has_audio = bool(
            (self._track is not None and self._track.kind is TrackKind.AUDIO)
            or self._clip.has_audio
        )
        self._sync_speed_controls(has_clip=True, is_video=is_video, has_audio=has_audio)
        self._emit_edit(before, "", "Reverse clip" if checked else "Unreverse clip")
        if is_video:
            self.schedule_retimed_preview_for_clip(self._clip)

    def _on_preserve_pitch_toggled(self, checked: bool) -> None:
        before = self._snapshot()
        if before is None or self._clip is None or self._is_selected_clip_image():
            return
        if self._clip.preserve_pitch == bool(checked):
            return
        self._clip.preserve_pitch = bool(checked)
        is_video = self._track is not None and self._track.kind is TrackKind.VIDEO
        has_audio = bool(
            (self._track is not None and self._track.kind is TrackKind.AUDIO)
            or self._clip.has_audio
        )
        self._sync_speed_controls(has_clip=True, is_video=is_video, has_audio=has_audio)
        self._emit_edit(before, "", "Toggle preserve audio pitch")

    def _on_smooth_combo_changed(self, idx: int) -> None:
        before = self._snapshot()
        if before is None or self._clip is None or self._is_selected_clip_image():
            return
        raw = self._smooth_combo.itemData(idx)
        if raw is None:
            return
        mode = SmoothSlowMoMode(raw)
        if self._clip.smooth_slow_mo is mode:
            return
        self._clip.smooth_slow_mo = mode
        is_video = self._track is not None and self._track.kind is TrackKind.VIDEO
        has_audio = bool(
            (self._track is not None and self._track.kind is TrackKind.AUDIO)
            or self._clip.has_audio
        )
        self._sync_speed_controls(has_clip=True, is_video=is_video, has_audio=has_audio)
        self._emit_edit(before, "", f"Set smooth slow-mo ({mode.value})")
        if is_video:
            self.schedule_retimed_preview_for_clip(self._clip)

    def _on_reset_speed(self) -> None:
        before = self._snapshot()
        if before is None or self._project is None or self._clip is None or self._is_selected_clip_image():
            return
        clip = self._clip
        changed = False
        if clip.reversed:
            clip.reversed = False
            changed = True
        if clip.smooth_slow_mo is not SmoothSlowMoMode.OFF:
            clip.smooth_slow_mo = SmoothSlowMoMode.OFF
            changed = True
        if not clip.preserve_pitch:
            clip.preserve_pitch = True
            changed = True
        if abs(clip.speed - 1.0) > 1e-4:
            set_clip_speed(self._project, clip.id, 1.0, is_image=False)
            changed = True
        if not changed:
            return
        is_video = self._track is not None and self._track.kind is TrackKind.VIDEO
        has_audio = bool(
            (self._track is not None and self._track.kind is TrackKind.AUDIO)
            or clip.has_audio
        )
        self._clip_name_label.setText(
            f"{Path(clip.source_path).name}  ({clip.duration:.2f}s)"
        )
        self._sync_speed_controls(has_clip=True, is_video=is_video, has_audio=has_audio)
        self._refresh_motion_pins_ui()
        self._emit_edit(before, "", "Reset clip speed & reverse")

    def _apply_exposure_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_val = min(1.0, max(-1.0, float(pct) / 100.0))
        if abs(new_val - self._clip.color_grade.exposure) < 1e-6:
            return
        self._clip.color_grade.exposure = new_val
        self._reset_color_btn.setEnabled(not self._clip.color_grade.is_identity)
        self._emit_edit(before, "color_exposure", "Change clip exposure")

    def _on_exposure_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._exposure_spin)
        self._exposure_spin.setValue(float(value))
        _ = blocker
        self._apply_exposure_pct(float(value))

    def _on_exposure_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._exposure_slider)
        self._exposure_slider.setValue(min(100, max(-100, int(round(value)))))
        _ = blocker
        self._apply_exposure_pct(value)

    def _apply_contrast_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_val = min(2.0, max(0.0, float(pct) / 100.0))
        if abs(new_val - self._clip.color_grade.contrast) < 1e-6:
            return
        self._clip.color_grade.contrast = new_val
        self._reset_color_btn.setEnabled(not self._clip.color_grade.is_identity)
        self._emit_edit(before, "color_contrast", "Change clip contrast")

    def _on_contrast_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._contrast_spin)
        self._contrast_spin.setValue(float(value))
        _ = blocker
        self._apply_contrast_pct(float(value))

    def _on_contrast_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._contrast_slider)
        self._contrast_slider.setValue(min(200, max(0, int(round(value)))))
        _ = blocker
        self._apply_contrast_pct(value)

    def _apply_saturation_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_val = min(2.0, max(0.0, float(pct) / 100.0))
        if abs(new_val - self._clip.color_grade.saturation) < 1e-6:
            return
        self._clip.color_grade.saturation = new_val
        self._reset_color_btn.setEnabled(not self._clip.color_grade.is_identity)
        self._emit_edit(before, "color_saturation", "Change clip saturation")

    def _on_saturation_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._saturation_spin)
        self._saturation_spin.setValue(float(value))
        _ = blocker
        self._apply_saturation_pct(float(value))

    def _on_saturation_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._saturation_slider)
        self._saturation_slider.setValue(min(200, max(0, int(round(value)))))
        _ = blocker
        self._apply_saturation_pct(value)

    def _apply_vignette_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_val = min(1.0, max(0.0, float(pct) / 100.0))
        if abs(new_val - self._clip.color_grade.vignette) < 1e-6:
            return
        self._clip.color_grade.vignette = new_val
        self._reset_color_btn.setEnabled(not self._clip.color_grade.is_identity)
        self._emit_edit(before, "color_vignette", "Change clip vignette")

    def _on_vignette_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._vignette_spin)
        self._vignette_spin.setValue(float(value))
        _ = blocker
        self._apply_vignette_pct(float(value))

    def _on_vignette_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._vignette_slider)
        self._vignette_slider.setValue(min(100, max(0, int(round(value)))))
        _ = blocker
        self._apply_vignette_pct(value)

    def _on_reset_color(self) -> None:
        before = self._snapshot()
        if before is None or self._clip is None or self._clip.color_grade.is_identity:
            return
        self._clip.color_grade = ColorGrade()
        self._sync_color_and_fx_controls(is_video=True)
        self._emit_edit(before, "", "Reset clip color grade")

    def _apply_rgb_split_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_val = min(1.0, max(0.0, float(pct) / 100.0))
        if abs(new_val - self._clip.video_fx.rgb_split) < 1e-6:
            return
        self._clip.video_fx.rgb_split = new_val
        self._reset_fx_btn.setEnabled(not self._clip.video_fx.is_identity)
        self._emit_edit(before, "fx_rgb_split", "Change RGB split")

    def _on_rgb_split_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._rgb_split_spin)
        self._rgb_split_spin.setValue(float(value))
        _ = blocker
        self._apply_rgb_split_pct(float(value))

    def _on_rgb_split_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._rgb_split_slider)
        self._rgb_split_slider.setValue(min(100, max(0, int(round(value)))))
        _ = blocker
        self._apply_rgb_split_pct(value)

    def _apply_glitch_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_val = min(1.0, max(0.0, float(pct) / 100.0))
        if abs(new_val - self._clip.video_fx.glitch) < 1e-6:
            return
        self._clip.video_fx.glitch = new_val
        self._reset_fx_btn.setEnabled(not self._clip.video_fx.is_identity)
        self._emit_edit(before, "fx_glitch", "Change glitch FX")

    def _on_glitch_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._glitch_spin)
        self._glitch_spin.setValue(float(value))
        _ = blocker
        self._apply_glitch_pct(float(value))

    def _on_glitch_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._glitch_slider)
        self._glitch_slider.setValue(min(100, max(0, int(round(value)))))
        _ = blocker
        self._apply_glitch_pct(value)

    def _apply_zoom_blur_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_val = min(1.0, max(0.0, float(pct) / 100.0))
        if abs(new_val - self._clip.video_fx.zoom_blur) < 1e-6:
            return
        self._clip.video_fx.zoom_blur = new_val
        self._reset_fx_btn.setEnabled(not self._clip.video_fx.is_identity)
        self._emit_edit(before, "fx_zoom_blur", "Change zoom blur FX")

    def _on_zoom_blur_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._zoom_blur_spin)
        self._zoom_blur_spin.setValue(float(value))
        _ = blocker
        self._apply_zoom_blur_pct(float(value))

    def _on_zoom_blur_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._zoom_blur_slider)
        self._zoom_blur_slider.setValue(min(100, max(0, int(round(value)))))
        _ = blocker
        self._apply_zoom_blur_pct(value)

    def _on_reset_fx(self) -> None:
        before = self._snapshot()
        if before is None or self._clip is None or self._clip.video_fx.is_identity:
            return
        self._clip.video_fx = VideoFx()
        self._sync_color_and_fx_controls(is_video=True)
        self._emit_edit(before, "", "Reset CapCut FX")

    def _has_valid_matte(self, clip: Clip | None) -> bool:
        if clip is None:
            return False
        m_str = clip.cutout.matte_path.strip()
        return bool(m_str and Path(m_str).is_file())

    def _sync_ai_controls(self, *, is_video: bool) -> None:
        worker_running = self._cutout_worker is not None and self._cutout_worker.isRunning()
        clip = self._clip if is_video else None
        has_matte = self._has_valid_matte(clip)

        self._cutout_mode_combo.setEnabled(bool(is_video) and not worker_running)
        self._ai_generate_btn.setEnabled(bool(is_video) and not worker_running)
        self._ai_enabled_check.setEnabled(bool(is_video and has_matte))

        for w in (
            self._remove_bg_check,
            self._outline_enabled_check,
            self._outline_color_pick_btn,
            self._outline_thickness_slider,
            self._outline_thickness_spin,
            self._outline_glow_slider,
            self._outline_glow_spin,
            self._outline_opacity_slider,
            self._outline_opacity_spin,
            self._matte_threshold_slider,
            self._matte_threshold_spin,
            *self._outline_color_btns,
        ):
            w.setEnabled(bool(is_video and has_matte))

        show_error = bool(
            self._ai_error_text
            and (clip is None or self._ai_error_clip_id == clip.id)
        )
        self._ai_error_label.setText(self._ai_error_text if show_error else "")
        self._ai_error_label.setVisible(show_error)

        show_hint = bool(is_video and clip is not None and not has_matte and not worker_running)
        self._ai_hint_label.setVisible(show_hint)

        if clip is None:
            blocker = QSignalBlocker(self._cutout_mode_combo)
            self._cutout_mode_combo.setCurrentIndex(0)
            _ = blocker
            self._ai_provider_badge.setText(probe_ai_provider_label())
            self._ai_generate_btn.setText("✨ Generate AI Cutout")
            return

        if has_matte:
            self._ai_provider_badge.setText("Cached")
            self._ai_generate_btn.setText("✨ Re-run Cutout" if clip.cutout.enabled else "✨ Apply AI Cutout")
        else:
            self._ai_provider_badge.setText(probe_ai_provider_label())
            self._ai_generate_btn.setText("✨ Generate AI Cutout")

        cut = clip.cutout
        blockers = [
            QSignalBlocker(self._cutout_mode_combo),
            QSignalBlocker(self._ai_enabled_check),
            QSignalBlocker(self._remove_bg_check),
            QSignalBlocker(self._outline_enabled_check),
            QSignalBlocker(self._outline_thickness_slider),
            QSignalBlocker(self._outline_thickness_spin),
            QSignalBlocker(self._outline_glow_slider),
            QSignalBlocker(self._outline_glow_spin),
            QSignalBlocker(self._outline_opacity_slider),
            QSignalBlocker(self._outline_opacity_spin),
            QSignalBlocker(self._matte_threshold_slider),
            QSignalBlocker(self._matte_threshold_spin),
        ]
        mode_idx = self._cutout_mode_combo.findData(cut.mode.value)
        if mode_idx >= 0:
            self._cutout_mode_combo.setCurrentIndex(mode_idx)
        self._ai_enabled_check.setChecked(bool(cut.enabled and has_matte))
        self._remove_bg_check.setChecked(cut.remove_background)
        self._outline_enabled_check.setChecked(cut.outline_enabled)
        self._outline_thickness_slider.setValue(int(cut.outline_thickness))
        self._outline_thickness_spin.setValue(int(cut.outline_thickness))
        self._outline_glow_slider.setValue(int(cut.outline_glow))
        self._outline_glow_spin.setValue(int(cut.outline_glow))
        out_op_pct = cut.outline_opacity * 100.0
        self._outline_opacity_slider.setValue(int(round(out_op_pct)))
        self._outline_opacity_spin.setValue(out_op_pct)
        thresh_pct = cut.matte_threshold * 100.0
        self._matte_threshold_slider.setValue(int(round(thresh_pct)))
        self._matte_threshold_spin.setValue(thresh_pct)
        _ = blockers

    def _on_cutout_mode_changed(self, index: int) -> None:
        if self._project is None or self._clip is None or self._track is None:
            return
        if self._track.kind is not TrackKind.VIDEO:
            return
        if self._cutout_worker is not None and self._cutout_worker.isRunning():
            return
        raw_mode = self._cutout_mode_combo.itemData(index)
        if not isinstance(raw_mode, str):
            return
        try:
            new_mode = CutoutMode(raw_mode)
        except ValueError:
            return
        clip = self._clip
        if new_mode == clip.cutout.mode:
            return

        before = self._snapshot()
        if before is None:
            return

        src_path = Path(clip.source_path)
        is_image = (
            bool(self._media_info.is_image)
            if self._media_info is not None
            else (src_path.suffix.lower() in IMAGE_EXTENSIONS)
        )
        rotation = self._media_info.rotation if self._media_info is not None else 0
        target_cache: Path | None = None
        if src_path.is_file():
            target_cache = matte_cache_path(
                src_path,
                rotation=rotation,
                cutout_mode=new_mode,
                is_image=is_image,
            )

        self._ai_error_clip_id = None
        self._ai_error_text = ""
        clip.cutout.mode = new_mode
        if target_cache is not None and target_cache.is_file() and target_cache.stat().st_size > 0:
            clip.cutout.matte_path = str(target_cache)
            clip.cutout.enabled = True
            self._sync_ai_controls(is_video=True)
            self._emit_edit(before, "", "Switch AI cutout mode")
            self.statusMessage.emit(f"Switched AI cutout mode ({new_mode.value}): {src_path.name}")
        else:
            clip.cutout.matte_path = ""
            clip.cutout.enabled = False
            self._sync_ai_controls(is_video=True)
            self._emit_edit(before, "", "Select AI cutout mode")
            self.statusMessage.emit(f"Selected {self._cutout_mode_combo.currentText()} — click Generate AI Cutout")

    def _on_generate_cutout_clicked(self) -> None:
        if self._project is None or self._clip is None or self._track is None:
            return
        if self._track.kind is not TrackKind.VIDEO:
            return
        if self._cutout_worker is not None and self._cutout_worker.isRunning():
            return

        clip = self._clip
        src_path = Path(clip.source_path)
        if not src_path.is_file():
            self.statusMessage.emit(f"Source file missing: {src_path}")
            return

        mode = clip.cutout.mode
        is_image = (
            bool(self._media_info.is_image)
            if self._media_info is not None
            else (src_path.suffix.lower() in IMAGE_EXTENSIONS)
        )
        rotation = self._media_info.rotation if self._media_info is not None else 0
        target_cache = matte_cache_path(
            src_path,
            rotation=rotation,
            cutout_mode=mode,
            is_image=is_image,
        )

        # Instant disk-cache reuse when clip doesn't already have this cached matte active.
        if (
            target_cache.is_file()
            and target_cache.stat().st_size > 0
            and (not clip.cutout.enabled or clip.cutout.matte_path != str(target_cache))
        ):
            self._ai_error_clip_id = None
            self._ai_error_text = ""
            before = self._snapshot()
            if before is not None:
                clip.cutout.matte_path = str(target_cache)
                clip.cutout.enabled = True
                self._sync_ai_controls(is_video=True)
                self._emit_edit(before, "", "Apply cached AI cutout")
                self.statusMessage.emit(f"Applied cached AI cutout: {src_path.name}")
            return

        self._ai_error_clip_id = None
        self._ai_error_text = ""
        self._ai_error_label.setVisible(False)
        self._ai_hint_label.setVisible(False)
        self._cutout_cancel_event.clear()
        self._active_worker_clip_id = clip.id
        self._ai_progress_bar.setValue(0)
        self._ai_progress_label.setText("Preparing AI matte engine...")
        self._ai_progress_box.setVisible(True)
        self._ai_generate_btn.setEnabled(False)

        worker = CutoutWorker(
            clip_id=clip.id,
            source_path=str(src_path),
            output_matte_path=target_cache,
            media_info=self._media_info,
            cancel_event=self._cutout_cancel_event,
            engine_factory=self._matte_engine_factory,
            cutout_mode=mode,
            hand_detector_factory=self._hand_detector_factory,
            parent=self,
        )
        worker.progressChanged.connect(self._on_cutout_progress)
        worker.matteReady.connect(self._on_cutout_ready)
        worker.matteCancelled.connect(self._on_cutout_cancelled)
        worker.matteFailed.connect(self._on_cutout_failed)
        self._cutout_worker = worker
        self._sync_ai_controls(is_video=True)
        worker.start()

    def _on_cancel_cutout_clicked(self) -> None:
        if self._cutout_worker is not None and self._cutout_worker.isRunning():
            self._cutout_cancel_event.set()
            self._ai_cancel_btn.setEnabled(False)
            self._ai_progress_label.setText("Cancelling AI cutout...")

    def _on_cutout_progress(self, _clip_id: str, progress: object) -> None:
        if not isinstance(progress, MatteProgress):
            return
        pct = min(100, max(0, int(round(progress.fraction * 100.0))))
        self._ai_progress_bar.setValue(pct)
        self._ai_provider_badge.setText(progress.provider_label)
        if progress.stage == "downloading":
            mb_done = progress.frame_index / (1024.0 * 1024.0)
            mb_tot = progress.total_frames / (1024.0 * 1024.0) if progress.total_frames > 0 else 0.0
            msg = f"Downloading AI model: {mb_done:.1f} / {mb_tot:.1f} MB" if mb_tot > 0 else f"Downloading AI model: {mb_done:.1f} MB"
        else:
            eta_str = f" • ETA {progress.eta_seconds:.1f}s" if progress.eta_seconds is not None else ""
            msg = (
                f"Frame {progress.frame_index}/{progress.total_frames} "
                f"({progress.fps:.1f} fps{eta_str})"
            )
        self._ai_progress_label.setText(msg)

    def _finish_cutout_worker_ui(self) -> None:
        self._retire_worker(self._cutout_worker)
        self._cutout_worker = None
        self._active_worker_clip_id = None
        self._ai_progress_box.setVisible(False)
        self._ai_cancel_btn.setEnabled(True)
        is_video = bool(self._clip is not None and self._track is not None and self._track.kind is TrackKind.VIDEO)
        self._sync_ai_controls(is_video=is_video)

    def _on_cutout_ready(
        self,
        clip_id: str,
        source_path: str,
        matte_path: str,
        provider_label: str,
        cutout_mode_str: str,
    ) -> None:
        if self._ai_error_clip_id == clip_id:
            self._ai_error_clip_id = None
            self._ai_error_text = ""
        self._finish_cutout_worker_ui()
        self.cutoutGenerated.emit(clip_id, source_path, matte_path, provider_label, cutout_mode_str)

    def _on_cutout_cancelled(self, _clip_id: str) -> None:
        self._finish_cutout_worker_ui()
        self.statusMessage.emit("AI cutout cancelled")

    def _on_cutout_failed(self, clip_id: str, detail: str) -> None:
        self._ai_error_clip_id = clip_id
        self._ai_error_text = f"Cutout failed: {detail} (details in ai_cutout.log)"
        self._finish_cutout_worker_ui()
        self.statusMessage.emit(f"AI cutout failed: {detail}")

    def _on_cutout_enabled_toggled(self, checked: bool) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        if checked and not self._has_valid_matte(self._clip):
            return
        if checked == self._clip.cutout.enabled:
            return
        self._clip.cutout.enabled = bool(checked)
        self._sync_ai_controls(is_video=True)
        self._emit_edit(before, "cutout_enabled", "Toggle AI cutout")

    def _on_remove_bg_toggled(self, checked: bool) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        auto_enable = bool(
            checked and self._has_valid_matte(self._clip) and not self._clip.cutout.enabled
        )
        if checked == self._clip.cutout.remove_background and not auto_enable:
            return
        self._clip.cutout.remove_background = bool(checked)
        if auto_enable:
            self._clip.cutout.enabled = True
            blocker = QSignalBlocker(self._ai_enabled_check)
            self._ai_enabled_check.setChecked(True)
            _ = blocker
        self._emit_edit(before, "cutout_remove_bg", "Toggle remove background")

    def _on_outline_enabled_toggled(self, checked: bool) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        auto_enable = bool(
            checked and self._has_valid_matte(self._clip) and not self._clip.cutout.enabled
        )
        if checked == self._clip.cutout.outline_enabled and not auto_enable:
            return
        self._clip.cutout.outline_enabled = bool(checked)
        if auto_enable:
            self._clip.cutout.enabled = True
            blocker = QSignalBlocker(self._ai_enabled_check)
            self._ai_enabled_check.setChecked(True)
            _ = blocker
        self._emit_edit(before, "outline_enabled", "Toggle neon body outline")

    def _apply_outline_color(self, color_hex: str) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        norm = str(color_hex).strip()
        if not norm or norm.lower() == self._clip.cutout.outline_color.lower():
            return
        self._clip.cutout.outline_color = norm
        self._emit_edit(before, "outline_color", "Change neon outline color")

    def _on_pick_outline_color(self) -> None:
        if self._clip is None:
            return
        chosen = QColorDialog.getColor(
            QColor(self._clip.cutout.outline_color),
            self,
            "Choose Neon Outline Color",
        )
        if chosen.isValid():
            self._apply_outline_color(chosen.name())

    def _apply_outline_thickness(self, px: int) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        clamped = min(24, max(1, int(px)))
        if clamped == self._clip.cutout.outline_thickness:
            return
        self._clip.cutout.outline_thickness = clamped
        self._emit_edit(before, "outline_thickness", "Change neon outline thickness")

    def _on_outline_thickness_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._outline_thickness_spin)
        self._outline_thickness_spin.setValue(int(value))
        _ = blocker
        self._apply_outline_thickness(value)

    def _on_outline_thickness_spin(self, value: int) -> None:
        blocker = QSignalBlocker(self._outline_thickness_slider)
        self._outline_thickness_slider.setValue(int(value))
        _ = blocker
        self._apply_outline_thickness(value)

    def _apply_outline_glow(self, px: int) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        clamped = min(32, max(0, int(px)))
        if clamped == self._clip.cutout.outline_glow:
            return
        self._clip.cutout.outline_glow = clamped
        self._emit_edit(before, "outline_glow", "Change neon outline glow")

    def _on_outline_glow_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._outline_glow_spin)
        self._outline_glow_spin.setValue(int(value))
        _ = blocker
        self._apply_outline_glow(value)

    def _on_outline_glow_spin(self, value: int) -> None:
        blocker = QSignalBlocker(self._outline_glow_slider)
        self._outline_glow_slider.setValue(int(value))
        _ = blocker
        self._apply_outline_glow(value)

    def _apply_outline_opacity_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_op = min(1.0, max(0.0, float(pct) / 100.0))
        if abs(new_op - self._clip.cutout.outline_opacity) < 1e-6:
            return
        self._clip.cutout.outline_opacity = new_op
        self._emit_edit(before, "outline_opacity", "Change neon outline opacity")

    def _on_outline_opacity_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._outline_opacity_spin)
        self._outline_opacity_spin.setValue(float(value))
        _ = blocker
        self._apply_outline_opacity_pct(float(value))

    def _on_outline_opacity_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._outline_opacity_slider)
        self._outline_opacity_slider.setValue(int(round(value)))
        _ = blocker
        self._apply_outline_opacity_pct(value)

    def _apply_matte_threshold_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_th = min(0.9, max(0.1, float(pct) / 100.0))
        if abs(new_th - self._clip.cutout.matte_threshold) < 1e-6:
            return
        self._clip.cutout.matte_threshold = new_th
        self._emit_edit(before, "matte_threshold", "Change AI edge tightness")

    def _on_matte_threshold_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._matte_threshold_spin)
        self._matte_threshold_spin.setValue(float(value))
        _ = blocker
        self._apply_matte_threshold_pct(float(value))

    def _on_matte_threshold_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._matte_threshold_slider)
        self._matte_threshold_slider.setValue(int(round(value)))
        _ = blocker
        self._apply_matte_threshold_pct(value)

    def _snapshot(self) -> dict[str, Any] | None:
        if self._project is None or self._clip is None:
            return None
        return self._project.to_dict()

    def _emit_edit(self, before_dict: dict[str, Any], merge_key: str, desc: str) -> None:
        if self._clip is None:
            return
        if merge_key:
            if self._clip.keyframes:
                full_key = f"{merge_key}:{self._clip.id}:{round(self._playhead_sec, 3)}"
            else:
                full_key = f"{merge_key}:{self._clip.id}"
        else:
            full_key = ""
        self.clipEdited.emit(before_dict, full_key, desc)

    def _on_blend_changed(self, index: int) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        raw_mode = self._blend_combo.itemData(index)
        if not isinstance(raw_mode, str):
            return
        try:
            mode = BlendMode(raw_mode)
        except ValueError:
            return
        if mode != self._clip.blend_mode:
            self._clip.blend_mode = mode
            self._emit_edit(before, "blend", f"Change blend mode to {mode.value}")

    def _apply_opacity_pct(self, pct: float) -> None:
        if self._project is None or self._clip is None:
            return
        if self._clip.keyframes and not self._is_playhead_on_clip():
            return
        cur_op = evaluate_clip_opacity(self._clip, self._playhead_sec)
        new_val = min(1.0, max(0.0, pct / 100.0))
        if abs(new_val - cur_op) < 1e-6:
            return
        before = self._snapshot()
        if before is None:
            return
        if self._clip.keyframes:
            cur_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
            upsert_clip_keyframe(
                self._clip,
                self._playhead_sec,
                cur_tf,
                opacity=new_val,
                tolerance_sec=self._keyframe_tolerance(),
            )
            self._refresh_motion_pins_ui()
        else:
            self._clip.opacity = new_val
        self._emit_edit(before, "opacity", "Change clip opacity")

    def _on_opacity_slider(self, value: int) -> None:
        with QSignalBlocker(self._opacity_spin):
            self._opacity_spin.setValue(float(value))
        self._apply_opacity_pct(float(value))

    def _on_opacity_spin(self, value: float) -> None:
        with QSignalBlocker(self._opacity_slider):
            self._opacity_slider.setValue(int(round(value)))
        self._apply_opacity_pct(value)

    def _apply_evaluated_transform(self, new_tf: Transform, merge_key: str, desc: str) -> None:
        if self._project is None or self._clip is None:
            return
        if self._clip.keyframes and not self._is_playhead_on_clip():
            return
        before = self._snapshot()
        if before is None:
            return
        if self._clip.keyframes:
            upsert_clip_keyframe(
                self._clip,
                self._playhead_sec,
                new_tf,
                opacity=evaluate_clip_opacity(self._clip, self._playhead_sec),
                tolerance_sec=self._keyframe_tolerance(),
            )
            self._refresh_motion_pins_ui()
        else:
            self._clip.transform = new_tf
        self._emit_edit(before, merge_key, desc)

    def _apply_scale_pct(self, pct: float) -> None:
        if self._project is None or self._clip is None:
            return
        cur_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
        new_scale = max(0.01, pct / 100.0)
        if abs(new_scale - cur_tf.scale) < 1e-6:
            return
        self._apply_evaluated_transform(
            Transform(
                scale=new_scale,
                offset_x=cur_tf.offset_x,
                offset_y=cur_tf.offset_y,
                rotation_deg=cur_tf.rotation_deg,
            ),
            "scale",
            "Change clip scale",
        )

    def _on_scale_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._scale_spin)
        self._scale_spin.setValue(float(value))
        _ = blocker
        self._apply_scale_pct(float(value))

    def _on_scale_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._scale_slider)
        self._scale_slider.setValue(min(500, max(10, int(round(value)))))
        _ = blocker
        self._apply_scale_pct(value)

    def _on_offset_x_changed(self, value: float) -> None:
        if self._project is None or self._clip is None:
            return
        cur_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
        if abs(value - cur_tf.offset_x) < 1e-6:
            return
        self._apply_evaluated_transform(
            Transform(
                scale=cur_tf.scale,
                offset_x=float(value),
                offset_y=cur_tf.offset_y,
                rotation_deg=cur_tf.rotation_deg,
            ),
            "offset_x",
            "Change clip X offset",
        )

    def _on_offset_y_changed(self, value: float) -> None:
        if self._project is None or self._clip is None:
            return
        cur_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
        if abs(value - cur_tf.offset_y) < 1e-6:
            return
        self._apply_evaluated_transform(
            Transform(
                scale=cur_tf.scale,
                offset_x=cur_tf.offset_x,
                offset_y=float(value),
                rotation_deg=cur_tf.rotation_deg,
            ),
            "offset_y",
            "Change clip Y offset",
        )

    def _apply_rotation_deg(self, deg: float) -> None:
        if self._project is None or self._clip is None:
            return
        clamped = min(MAX_ROTATION_DEG, max(MIN_ROTATION_DEG, float(deg)))
        cur_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
        if abs(clamped - cur_tf.rotation_deg) < 1e-6:
            return
        blocker_s = QSignalBlocker(self._rotation_slider)
        blocker_d = QSignalBlocker(self._rotation_spin)
        self._rotation_slider.setValue(min(1800, max(-1800, int(round(clamped * 10.0)))))
        self._rotation_spin.setValue(clamped)
        _ = blocker_s
        _ = blocker_d
        self._apply_evaluated_transform(
            Transform(
                scale=cur_tf.scale,
                offset_x=cur_tf.offset_x,
                offset_y=cur_tf.offset_y,
                rotation_deg=clamped,
            ),
            "rotation",
            "Rotate clip",
        )

    def _nudge_rotation_deg(self, delta_deg: float) -> None:
        if self._project is None or self._clip is None:
            return
        cur_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
        self._apply_rotation_deg(cur_tf.rotation_deg + float(delta_deg))

    def _on_rotation_slider(self, value: int) -> None:
        deg = float(value) / 10.0
        blocker = QSignalBlocker(self._rotation_spin)
        self._rotation_spin.setValue(deg)
        _ = blocker
        self._apply_rotation_deg(deg)

    def _on_rotation_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._rotation_slider)
        self._rotation_slider.setValue(min(1800, max(-1800, int(round(value * 10.0)))))
        _ = blocker
        self._apply_rotation_deg(value)

    def _apply_volume_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_vol = max(0.0, pct / 100.0)
        if abs(new_vol - self._clip.volume) < 1e-6:
            return
        self._clip.volume = new_vol
        self._emit_edit(before, "volume", "Change clip volume")

    def _on_volume_slider(self, value: int) -> None:
        with QSignalBlocker(self._volume_spin):
            self._volume_spin.setValue(float(value))
        self._apply_volume_pct(float(value))

    def _on_volume_spin(self, value: float) -> None:
        with QSignalBlocker(self._volume_slider):
            self._volume_slider.setValue(min(200, max(0, int(round(value)))))
        self._apply_volume_pct(value)

    def _on_mute_toggled(self, checked: bool) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        if checked == self._clip.muted:
            return
        self._clip.muted = checked
        self._emit_edit(before, "mute", "Toggle clip mute")

    def _on_fill_frame(self) -> None:
        before = self._snapshot()
        if (
            before is None
            or self._project is None
            or self._clip is None
            or self._media_info is None
            or self._media_info.width <= 0
            or self._media_info.height <= 0
        ):
            return
        canvas_w, canvas_h = self._project.resolution.dimensions
        fill_scale = compute_fill_frame_scale(
            self._media_info.width,
            self._media_info.height,
            canvas_w,
            canvas_h,
        )
        t = evaluate_clip_transform(self._clip, self._playhead_sec)
        if (
            abs(t.scale - fill_scale) < 1e-6
            and abs(t.offset_x) < 1e-6
            and abs(t.offset_y) < 1e-6
        ):
            return
        new_tf = Transform(scale=fill_scale, offset_x=0.0, offset_y=0.0, rotation_deg=t.rotation_deg)
        if self._clip.keyframes:
            if not self._is_playhead_on_clip():
                return
            upsert_clip_keyframe(
                self._clip,
                self._playhead_sec,
                new_tf,
                opacity=evaluate_clip_opacity(self._clip, self._playhead_sec),
                tolerance_sec=self._keyframe_tolerance(),
            )
        else:
            self._clip.transform = new_tf
        self.set_clip(self._project, self._track, self._clip, self._media_info)
        self._emit_edit(before, "", "Fill clip to frame")

    def _on_reset_transform(self) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        t = evaluate_clip_transform(self._clip, self._playhead_sec)
        if t.scale == 1.0 and t.offset_x == 0.0 and t.offset_y == 0.0 and abs(t.rotation_deg) < 1e-6:
            return
        new_tf = Transform(scale=1.0, offset_x=0.0, offset_y=0.0, rotation_deg=0.0)
        if self._clip.keyframes:
            if not self._is_playhead_on_clip():
                return
            upsert_clip_keyframe(
                self._clip,
                self._playhead_sec,
                new_tf,
                opacity=evaluate_clip_opacity(self._clip, self._playhead_sec),
                tolerance_sec=self._keyframe_tolerance(),
            )
        else:
            self._clip.transform = new_tf
        self.set_clip(self._project, self._track, self._clip, self._media_info)
        self._emit_edit(before, "", "Reset clip fit")

    def _on_add_or_update_pin(self) -> None:
        if not self._is_playhead_on_clip():
            return
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        eval_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
        eval_op = evaluate_clip_opacity(self._clip, self._playhead_sec)
        upsert_clip_keyframe(
            self._clip,
            self._playhead_sec,
            eval_tf,
            opacity=eval_op,
            tolerance_sec=self._keyframe_tolerance(),
        )
        self._refresh_motion_pins_ui()
        self._emit_edit(before, "", "Pin clip animation")
        fps = self._project.fps if self._project is not None else 30
        track_name = self._track.name if self._track is not None else "Clip"
        tc_str = format_timecode(self._playhead_sec, fps)
        self.statusMessage.emit(
            f"Pinned {track_name} @ {tc_str} — Pos ({int(round(eval_tf.offset_x))}, "
            f"{int(round(eval_tf.offset_y))}), Scale {eval_tf.scale * 100.0:.0f}%, "
            f"Opacity {eval_op * 100.0:.0f}%"
        )

    def _on_remove_pin(self) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        if remove_clip_keyframe_at(
            self._clip,
            self._playhead_sec,
            tolerance_sec=self._keyframe_tolerance(),
        ):
            fps = self._project.fps if self._project is not None else 30
            track_name = self._track.name if self._track is not None else "Clip"
            tc_str = format_timecode(self._playhead_sec, fps)
            self.set_clip(self._project, self._track, self._clip, self._media_info)
            self._emit_edit(before, "", "Remove motion pin")
            self.statusMessage.emit(f"Removed pin on {track_name} @ {tc_str}")

    def _on_prev_pin(self) -> None:
        if self._clip is None:
            return
        target = find_adjacent_keyframe_time(self._clip, self._playhead_sec, -1)
        if target is not None:
            self.playheadJumpRequested.emit(target)

    def _on_next_pin(self) -> None:
        if self._clip is None:
            return
        target = find_adjacent_keyframe_time(self._clip, self._playhead_sec, 1)
        if target is not None:
            self.playheadJumpRequested.emit(target)

    def _rebuild_font_combo(self, current_family: str | None = None) -> None:
        """Populate the font family combo grouped by category, storing raw family strings in itemData."""
        blocker = QSignalBlocker(self._callout_font_combo)
        self._callout_font_combo.clear()
        last_cat: str | None = None
        for choice in font_choices():
            if last_cat is not None and choice.category != last_cat:
                self._callout_font_combo.insertSeparator(self._callout_font_combo.count())
            self._callout_font_combo.addItem(f"{choice.family}  [{choice.category}]", choice.family)
            last_cat = choice.category

        target = str(current_family).strip() if current_family else ""
        if target:
            idx = self._callout_font_combo.findData(target)
            if idx < 0:
                if not is_font_available(target):
                    self._callout_font_combo.insertItem(0, f"{target} (missing)", target)
                else:
                    self._callout_font_combo.insertItem(0, target, target)
                idx = 0
            self._callout_font_combo.setCurrentIndex(idx)
        _ = blocker

    def _update_stroke_color_swatch(self, color_hex: str) -> None:
        c = QColor(str(color_hex))
        if not c.isValid():
            c = QColor("#000000")
        fg = "#0f172a" if c.lightnessF() > 0.55 else "#f8fafc"
        self._callout_stroke_color_btn.setStyleSheet(
            f"background-color: {c.name()}; color: {fg}; border: 1px solid #475569; "
            "border-radius: 4px; padding: 4px 8px;"
        )

    def _sync_callout_style_controls(self) -> None:
        if self._callout is None:
            return
        style = self._callout.style
        self._callout_bg_opacity_slider.setEnabled(style is CalloutStyle.TEXT_BOX)
        self._callout_bg_opacity_spin.setEnabled(style is CalloutStyle.TEXT_BOX)
        if style is CalloutStyle.TEXT_BOX:
            self._callout_color_label.setText("Box Fill")
        elif style is CalloutStyle.TEXT_NEON:
            self._callout_color_label.setText("Glow Color")
        else:
            self._callout_color_label.setText("Accent")

    def focus_callout_text(self) -> None:
        """Focus and select all text in the Callout Inspector label field."""
        if self._callout is not None:
            self._callout_text_edit.setFocus()
            self._callout_text_edit.selectAll()

    def set_callout(
        self,
        project: Project | None,
        callout: CanvasCallout | None,
        *,
        playhead_sec: float | None = None,
    ) -> None:
        """Bind widgets to the selected CanvasCallout without firing edit signals."""
        self._project = project
        self._track = None
        self._clip = None
        self._media_info = None
        self._callout = callout
        if playhead_sec is not None:
            self._playhead_sec = max(0.0, float(playhead_sec))

        if project is None or callout is None:
            self.set_clip(project, None, None, playhead_sec=self._playhead_sec)
            return

        self._panel_title.setText(
            "Text Inspector" if callout.style.is_text else "Callout Inspector"
        )
        self._clip_container.setVisible(False)
        self._callout_container.setVisible(True)

        resolved = resolve_callout_attachment(callout, project)
        if callout.style.is_text:
            badge_txt = f"Text • {resolved[0].name}" if resolved is not None else "Text Overlay"
        else:
            badge_txt = f"Pin • {resolved[0].name}" if resolved is not None else "Callout Pin"
        self._track_badge.setText(badge_txt)

        blockers = [
            QSignalBlocker(self._callout_text_edit),
            QSignalBlocker(self._callout_style_combo),
            QSignalBlocker(self._callout_font_combo),
            QSignalBlocker(self._callout_bold_btn),
            QSignalBlocker(self._callout_italic_btn),
            QSignalBlocker(self._callout_font_spin),
            QSignalBlocker(self._callout_stroke_spin),
            QSignalBlocker(self._callout_shadow_check),
            QSignalBlocker(self._callout_bg_opacity_slider),
            QSignalBlocker(self._callout_bg_opacity_spin),
            QSignalBlocker(self._callout_letter_spacing_spin),
            QSignalBlocker(self._callout_attach_combo),
            QSignalBlocker(self._callout_blend_combo),
            QSignalBlocker(self._callout_opacity_slider),
            QSignalBlocker(self._callout_opacity_spin),
            QSignalBlocker(self._callout_scale_slider),
            QSignalBlocker(self._callout_scale_spin),
            QSignalBlocker(self._callout_offset_x_spin),
            QSignalBlocker(self._callout_offset_y_spin),
            QSignalBlocker(self._callout_rotation_slider),
            QSignalBlocker(self._callout_rotation_spin),
            *[QSignalBlocker(b) for b in self._callout_align_btns.values()],
        ]

        if self._callout_text_edit.toPlainText() != callout.text:
            self._callout_text_edit.setPlainText(callout.text)
        style_idx = self._callout_style_combo.findData(callout.style.value)
        if style_idx >= 0:
            self._callout_style_combo.setCurrentIndex(style_idx)

        self._rebuild_font_combo(callout.font_family)
        self._callout_bold_btn.setChecked(bool(callout.bold))
        self._callout_italic_btn.setChecked(bool(callout.italic))
        for al_key, al_btn in self._callout_align_btns.items():
            al_btn.setChecked(al_key is callout.align)

        self._callout_font_spin.setValue(int(callout.font_size))
        self._callout_stroke_spin.setValue(int(callout.stroke_width))
        self._update_stroke_color_swatch(callout.stroke_color)
        self._callout_shadow_check.setChecked(bool(callout.shadow_enabled))

        box_op_pct = float(callout.bg_opacity) * 100.0
        self._callout_bg_opacity_slider.setValue(int(round(box_op_pct)))
        self._callout_bg_opacity_spin.setValue(box_op_pct)
        self._callout_letter_spacing_spin.setValue(float(callout.letter_spacing))

        self._callout_attach_combo.clear()
        self._callout_attach_combo.addItem("Fixed on Screen", "")
        for track in project.tracks:
            if track.kind is not TrackKind.VIDEO:
                continue
            for clip in sorted(track.clips, key=lambda c: (c.timeline_start, c.id)):
                self._callout_attach_combo.addItem(
                    f"{track.name}: {Path(clip.source_path).name}",
                    clip.id,
                )
        attach_idx = self._callout_attach_combo.findData(callout.attached_clip_id or "")
        self._callout_attach_combo.setCurrentIndex(attach_idx if attach_idx >= 0 else 0)

        blend_idx = self._callout_blend_combo.findData(callout.blend_mode.value)
        if blend_idx >= 0:
            self._callout_blend_combo.setCurrentIndex(blend_idx)

        local_op = evaluate_callout_local_opacity(callout, self._playhead_sec)
        local_tf = evaluate_callout_local_transform(callout, self._playhead_sec)
        eval_color = evaluate_callout_text_color(callout, self._playhead_sec)

        op_pct = local_op * 100.0
        self._callout_opacity_slider.setValue(int(round(op_pct)))
        self._callout_opacity_spin.setValue(op_pct)

        sc_pct = local_tf.scale * 100.0
        self._callout_scale_slider.setValue(min(400, max(10, int(round(sc_pct)))))
        self._callout_scale_spin.setValue(sc_pct)

        self._callout_offset_x_spin.setValue(local_tf.offset_x)
        self._callout_offset_y_spin.setValue(local_tf.offset_y)
        self._callout_rotation_slider.setValue(
            min(1800, max(-1800, int(round(local_tf.rotation_deg * 10.0))))
        )
        self._callout_rotation_spin.setValue(local_tf.rotation_deg)
        self._update_callout_text_color_swatch(eval_color)
        _ = blockers
        self._refresh_callout_pins_ui()
        self._sync_callout_style_controls()
        self._sync_callout_animated_enabled()
        self._sync_track_controls()

    def _sync_callout_animated_enabled(self) -> None:
        if self._callout is None:
            return
        allow_edit = self._is_playhead_on_callout() or not self._callout.keyframes
        for w in (
            self._callout_opacity_slider,
            self._callout_opacity_spin,
            self._callout_scale_slider,
            self._callout_scale_spin,
            self._callout_offset_x_spin,
            self._callout_offset_y_spin,
            self._callout_rotation_slider,
            self._callout_rotation_spin,
            self._callout_rot_m90_btn,
            self._callout_rot_0_btn,
            self._callout_rot_p90_btn,
            self._callout_text_color_pick_btn,
            *self._callout_text_color_btns,
        ):
            w.setEnabled(allow_edit)

    def _emit_callout_edit(self, before_dict: dict[str, Any], merge_key: str, desc: str) -> None:
        if self._callout is None:
            return
        if merge_key:
            if self._callout.keyframes:
                full_key = f"{merge_key}:{self._callout.id}:{round(self._playhead_sec, 3)}"
            else:
                full_key = f"{merge_key}:{self._callout.id}"
        else:
            full_key = ""
        self.calloutEdited.emit(before_dict, full_key, desc)

    def _on_callout_text_changed(self) -> None:
        if self._project is None or self._callout is None:
            return
        text = self._callout_text_edit.toPlainText()
        if text == self._callout.text:
            return
        before = self._project.to_dict()
        self._callout.text = text
        self._emit_callout_edit(before, "callout_text", "Edit callout text")

    def _on_callout_preset_clicked(self, preset: TextPreset, label: str) -> None:
        if self._project is None or self._callout is None:
            return
        before = self._project.to_dict()
        apply_callout_text_preset(self._callout, preset)
        self.set_callout(self._project, self._callout, playhead_sec=self._playhead_sec)
        self._emit_callout_edit(before, "", f"Apply {label} text preset")

    def _on_callout_style_changed(self, index: int) -> None:
        if self._project is None or self._callout is None:
            return
        raw_style = self._callout_style_combo.itemData(index)
        if not isinstance(raw_style, str):
            return
        try:
            style = CalloutStyle(raw_style)
        except ValueError:
            return
        if style == self._callout.style:
            return
        before = self._project.to_dict()
        self._callout.style = style
        self._sync_callout_style_controls()
        self._emit_callout_edit(before, "callout_style", f"Change callout style to {style.value}")

    def _on_callout_font_family_changed(self, index: int) -> None:
        if self._project is None or self._callout is None:
            return
        raw_family = self._callout_font_combo.itemData(index)
        if not isinstance(raw_family, str) or not raw_family.strip():
            return
        family = raw_family.strip()
        if family == self._callout.font_family:
            return
        before = self._project.to_dict()
        self._callout.font_family = family
        self._emit_callout_edit(before, "callout_font_family", f"Change font to {family}")

    def apply_imported_font_path(self, src_path: str | Path) -> str:
        """Import a custom .ttf/.otf font into fonts_dir and apply it to the selected callout."""
        family = import_custom_font(src_path)
        if self._project is not None and self._callout is not None:
            before = self._project.to_dict()
            self._callout.font_family = family
            self._rebuild_font_combo(family)
            self._emit_callout_edit(before, "", f"Import font {family}")
        else:
            self._rebuild_font_combo(family)
        return family

    def _on_import_font_clicked(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Import Custom Font",
            "",
            "Font Files (*.ttf *.otf)",
        )
        if not chosen:
            return
        try:
            family = self.apply_imported_font_path(chosen)
            self.statusMessage.emit(f"Imported font: {family}")
        except ValueError as exc:
            QMessageBox.warning(self, "Font Import Failed", str(exc))

    def _on_callout_bold_toggled(self, checked: bool) -> None:
        if self._project is None or self._callout is None or bool(checked) == self._callout.bold:
            return
        before = self._project.to_dict()
        self._callout.bold = bool(checked)
        self._emit_callout_edit(before, "callout_bold", "Toggle bold")

    def _on_callout_italic_toggled(self, checked: bool) -> None:
        if self._project is None or self._callout is None or bool(checked) == self._callout.italic:
            return
        before = self._project.to_dict()
        self._callout.italic = bool(checked)
        self._emit_callout_edit(before, "callout_italic", "Toggle italic")

    def _on_callout_align_clicked(self, align: TextAlign) -> None:
        if self._project is None or self._callout is None or align is self._callout.align:
            return
        before = self._project.to_dict()
        self._callout.align = align
        self._emit_callout_edit(before, "callout_align", f"Align text {align.value}")

    def _apply_callout_text_color(self, color_hex: str) -> None:
        if self._project is None or self._callout is None:
            return
        try:
            norm = format_hex_rgb(*parse_hex_rgb(str(color_hex)))
        except ValueError:
            return
        if self._callout.keyframes and not self._is_playhead_on_callout():
            return
        cur_color = evaluate_callout_text_color(self._callout, self._playhead_sec)
        if norm.lower() == cur_color.lower():
            return
        before = self._project.to_dict()
        if self._callout.keyframes:
            upsert_callout_keyframe(
                self._callout,
                self._playhead_sec,
                text_color=norm,
                tolerance_sec=self._keyframe_tolerance(),
            )
            self._refresh_callout_pins_ui()
            self._sync_track_controls()
        else:
            self._callout.text_color = norm
        self._update_callout_text_color_swatch(norm)
        self._emit_callout_edit(before, "callout_text_color", "Change text color")

    def _on_pick_callout_text_color(self) -> None:
        if self._callout is None:
            return
        cur_color = evaluate_callout_text_color(self._callout, self._playhead_sec)
        chosen = QColorDialog.getColor(
            QColor(cur_color), self, "Choose Text Color"
        )
        if chosen.isValid():
            self._apply_callout_text_color(chosen.name())

    def _on_callout_stroke_width_changed(self, value: int) -> None:
        if (
            self._project is None
            or self._callout is None
            or int(value) == self._callout.stroke_width
        ):
            return
        before = self._project.to_dict()
        self._callout.stroke_width = min(MAX_STROKE_WIDTH, max(0, int(value)))
        self._emit_callout_edit(before, "callout_stroke_width", "Change outline width")

    def _apply_callout_stroke_color(self, color_hex: str) -> None:
        if self._project is None or self._callout is None:
            return
        norm = str(color_hex).strip()
        if not norm or norm.lower() == self._callout.stroke_color.lower():
            return
        before = self._project.to_dict()
        self._callout.stroke_color = norm
        self._update_stroke_color_swatch(norm)
        self._emit_callout_edit(before, "callout_stroke_color", "Change outline color")

    def _on_pick_callout_stroke_color(self) -> None:
        if self._callout is None:
            return
        chosen = QColorDialog.getColor(
            QColor(self._callout.stroke_color), self, "Choose Outline Color"
        )
        if chosen.isValid():
            self._apply_callout_stroke_color(chosen.name())

    def _on_callout_shadow_toggled(self, checked: bool) -> None:
        if (
            self._project is None
            or self._callout is None
            or bool(checked) == self._callout.shadow_enabled
        ):
            return
        before = self._project.to_dict()
        self._callout.shadow_enabled = bool(checked)
        self._emit_callout_edit(before, "callout_shadow", "Toggle drop shadow")

    def _apply_callout_bg_opacity_pct(self, pct: float) -> None:
        if self._project is None or self._callout is None:
            return
        new_op = min(1.0, max(0.0, float(pct) / 100.0))
        if abs(new_op - self._callout.bg_opacity) < 1e-6:
            return
        before = self._project.to_dict()
        self._callout.bg_opacity = new_op
        self._emit_callout_edit(before, "callout_bg_opacity", "Change box opacity")

    def _on_callout_bg_opacity_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._callout_bg_opacity_spin)
        self._callout_bg_opacity_spin.setValue(float(value))
        _ = blocker
        self._apply_callout_bg_opacity_pct(float(value))

    def _on_callout_bg_opacity_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._callout_bg_opacity_slider)
        self._callout_bg_opacity_slider.setValue(int(round(value)))
        _ = blocker
        self._apply_callout_bg_opacity_pct(value)

    def _on_callout_letter_spacing_changed(self, value: float) -> None:
        if self._project is None or self._callout is None:
            return
        clamped = min(MAX_LETTER_SPACING, max(MIN_LETTER_SPACING, float(value)))
        if abs(clamped - self._callout.letter_spacing) < 1e-6:
            return
        before = self._project.to_dict()
        self._callout.letter_spacing = clamped
        self._emit_callout_edit(before, "callout_letter_spacing", "Change letter spacing")

    def _apply_callout_color(self, color_hex: str) -> None:
        if self._project is None or self._callout is None:
            return
        norm = str(color_hex).strip()
        if not norm or norm.lower() == self._callout.color.lower():
            return
        before = self._project.to_dict()
        self._callout.color = norm
        self._emit_callout_edit(before, "callout_color", "Change callout color")

    def _on_pick_callout_color(self) -> None:
        if self._callout is None:
            return
        chosen = QColorDialog.getColor(QColor(self._callout.color), self, "Choose Callout Color")
        if chosen.isValid():
            self._apply_callout_color(chosen.name())

    def _on_callout_font_changed(self, value: int) -> None:
        if self._project is None or self._callout is None or int(value) == self._callout.font_size:
            return
        before = self._project.to_dict()
        self._callout.font_size = int(value)
        self._emit_callout_edit(before, "callout_font", "Change callout font size")

    def _on_callout_attach_changed(self, index: int) -> None:
        if self._project is None or self._callout is None:
            return
        raw_id = self._callout_attach_combo.itemData(index)
        new_id = str(raw_id) if isinstance(raw_id, str) and raw_id else None
        if new_id == self._callout.attached_clip_id:
            return

        before = self._project.to_dict()
        old_resolved = resolve_callout_attachment(self._callout, self._project)
        if old_resolved is not None:
            old_tf = evaluate_clip_transform(old_resolved[1], self._playhead_sec)
            lx = self._callout.offset_x * old_tf.scale
            ly = self._callout.offset_y * old_tf.scale
            th = math.radians(old_tf.rotation_deg)
            c, s_th = math.cos(th), math.sin(th)
            world_x = old_tf.offset_x + (lx * c - ly * s_th)
            world_y = old_tf.offset_y + (lx * s_th + ly * c)
            world_scale = self._callout.scale * old_tf.scale
            world_rot = self._callout.rotation_deg + old_tf.rotation_deg
        else:
            world_x = self._callout.offset_x
            world_y = self._callout.offset_y
            world_scale = self._callout.scale
            world_rot = self._callout.rotation_deg

        self._callout.attached_clip_id = new_id
        new_resolved = resolve_callout_attachment(self._callout, self._project)
        if new_resolved is not None:
            new_tf = evaluate_clip_transform(new_resolved[1], self._playhead_sec)
            s = max(1e-4, new_tf.scale)
            dx = world_x - new_tf.offset_x
            dy = world_y - new_tf.offset_y
            th_n = math.radians(-new_tf.rotation_deg)
            cn, sn = math.cos(th_n), math.sin(th_n)
            self._callout.offset_x = (dx * cn - dy * sn) / s
            self._callout.offset_y = (dx * sn + dy * cn) / s
            self._callout.scale = min(5.0, max(0.1, world_scale / s))
            self._callout.rotation_deg = min(
                MAX_ROTATION_DEG, max(MIN_ROTATION_DEG, world_rot - new_tf.rotation_deg)
            )
        else:
            self._callout.offset_x = world_x
            self._callout.offset_y = world_y
            self._callout.scale = min(5.0, max(0.1, world_scale))
            self._callout.rotation_deg = min(
                MAX_ROTATION_DEG, max(MIN_ROTATION_DEG, world_rot)
            )

        self.set_callout(self._project, self._callout, playhead_sec=self._playhead_sec)
        self._emit_callout_edit(before, "", "Change callout clip attachment")

    def _on_callout_blend_changed(self, index: int) -> None:
        if self._project is None or self._callout is None:
            return
        raw_mode = self._callout_blend_combo.itemData(index)
        if not isinstance(raw_mode, str):
            return
        try:
            mode = BlendMode(raw_mode)
        except ValueError:
            return
        if mode == self._callout.blend_mode:
            return
        before = self._project.to_dict()
        self._callout.blend_mode = mode
        self._emit_callout_edit(before, "callout_blend", f"Change callout blend mode to {mode.value}")

    def _apply_callout_opacity_pct(self, pct: float) -> None:
        if self._project is None or self._callout is None:
            return
        if self._callout.keyframes and not self._is_playhead_on_callout():
            return
        cur_op = evaluate_callout_local_opacity(self._callout, self._playhead_sec)
        new_op = min(1.0, max(0.0, pct / 100.0))
        if abs(new_op - cur_op) < 1e-6:
            return
        before = self._project.to_dict()
        if self._callout.keyframes:
            cur_tf = evaluate_callout_local_transform(self._callout, self._playhead_sec)
            upsert_callout_keyframe(
                self._callout,
                self._playhead_sec,
                cur_tf,
                opacity=new_op,
                tolerance_sec=self._keyframe_tolerance(),
            )
            self._refresh_callout_pins_ui()
        else:
            self._callout.opacity = new_op
        self._emit_callout_edit(before, "callout_opacity", "Change callout opacity")

    def _on_callout_opacity_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._callout_opacity_spin)
        self._callout_opacity_spin.setValue(float(value))
        _ = blocker
        self._apply_callout_opacity_pct(float(value))

    def _on_callout_opacity_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._callout_opacity_slider)
        self._callout_opacity_slider.setValue(int(round(value)))
        _ = blocker
        self._apply_callout_opacity_pct(value)

    def _apply_callout_transform(
        self,
        new_tf: Transform,
        merge_key: str,
        desc: str,
    ) -> None:
        if self._project is None or self._callout is None:
            return
        if self._callout.keyframes and not self._is_playhead_on_callout():
            return
        before = self._project.to_dict()
        if self._callout.keyframes:
            upsert_callout_keyframe(
                self._callout,
                self._playhead_sec,
                new_tf,
                opacity=evaluate_callout_local_opacity(self._callout, self._playhead_sec),
                tolerance_sec=self._keyframe_tolerance(),
            )
            self._refresh_callout_pins_ui()
            self._sync_track_controls()
        else:
            self._callout.offset_x = new_tf.offset_x
            self._callout.offset_y = new_tf.offset_y
            self._callout.scale = new_tf.scale
            self._callout.rotation_deg = new_tf.rotation_deg
        self._emit_callout_edit(before, merge_key, desc)

    def _apply_callout_scale_pct(self, pct: float) -> None:
        if self._project is None or self._callout is None:
            return
        cur_tf = evaluate_callout_local_transform(self._callout, self._playhead_sec)
        new_scale = max(0.1, pct / 100.0)
        if abs(new_scale - cur_tf.scale) < 1e-6:
            return
        self._apply_callout_transform(
            Transform(
                scale=new_scale,
                offset_x=cur_tf.offset_x,
                offset_y=cur_tf.offset_y,
                rotation_deg=cur_tf.rotation_deg,
            ),
            "callout_scale",
            "Change callout scale",
        )

    def _on_callout_scale_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self._callout_scale_spin)
        self._callout_scale_spin.setValue(float(value))
        _ = blocker
        self._apply_callout_scale_pct(float(value))

    def _on_callout_scale_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._callout_scale_slider)
        self._callout_scale_slider.setValue(min(400, max(10, int(round(value)))))
        _ = blocker
        self._apply_callout_scale_pct(value)

    def _on_callout_offset_x_changed(self, value: float) -> None:
        if self._project is None or self._callout is None:
            return
        cur_tf = evaluate_callout_local_transform(self._callout, self._playhead_sec)
        if abs(value - cur_tf.offset_x) < 1e-6:
            return
        self._apply_callout_transform(
            Transform(
                scale=cur_tf.scale,
                offset_x=float(value),
                offset_y=cur_tf.offset_y,
                rotation_deg=cur_tf.rotation_deg,
            ),
            "callout_offset_x",
            "Change callout X offset",
        )

    def _on_callout_offset_y_changed(self, value: float) -> None:
        if self._project is None or self._callout is None:
            return
        cur_tf = evaluate_callout_local_transform(self._callout, self._playhead_sec)
        if abs(value - cur_tf.offset_y) < 1e-6:
            return
        self._apply_callout_transform(
            Transform(
                scale=cur_tf.scale,
                offset_x=cur_tf.offset_x,
                offset_y=float(value),
                rotation_deg=cur_tf.rotation_deg,
            ),
            "callout_offset_y",
            "Change callout Y offset",
        )

    def _apply_callout_rotation_deg(self, deg: float) -> None:
        if self._project is None or self._callout is None:
            return
        clamped = min(MAX_ROTATION_DEG, max(MIN_ROTATION_DEG, float(deg)))
        cur_tf = evaluate_callout_local_transform(self._callout, self._playhead_sec)
        if abs(clamped - cur_tf.rotation_deg) < 1e-6:
            return
        blocker_s = QSignalBlocker(self._callout_rotation_slider)
        blocker_d = QSignalBlocker(self._callout_rotation_spin)
        self._callout_rotation_slider.setValue(min(1800, max(-1800, int(round(clamped * 10.0)))))
        self._callout_rotation_spin.setValue(clamped)
        _ = blocker_s
        _ = blocker_d
        self._apply_callout_transform(
            Transform(
                scale=cur_tf.scale,
                offset_x=cur_tf.offset_x,
                offset_y=cur_tf.offset_y,
                rotation_deg=clamped,
            ),
            "callout_rotation",
            "Rotate callout pin",
        )

    def _nudge_callout_rotation_deg(self, delta_deg: float) -> None:
        if self._project is None or self._callout is None:
            return
        cur_tf = evaluate_callout_local_transform(self._callout, self._playhead_sec)
        self._apply_callout_rotation_deg(cur_tf.rotation_deg + float(delta_deg))

    def _on_callout_rotation_slider(self, value: int) -> None:
        deg = float(value) / 10.0
        blocker = QSignalBlocker(self._callout_rotation_spin)
        self._callout_rotation_spin.setValue(deg)
        _ = blocker
        self._apply_callout_rotation_deg(deg)

    def _on_callout_rotation_spin(self, value: float) -> None:
        blocker = QSignalBlocker(self._callout_rotation_slider)
        self._callout_rotation_slider.setValue(min(1800, max(-1800, int(round(value * 10.0)))))
        _ = blocker
        self._apply_callout_rotation_deg(value)

    def _on_add_or_update_callout_pin(self) -> None:
        if self._project is None or self._callout is None or not self._is_playhead_on_callout():
            return
        before = self._project.to_dict()
        eval_tf = evaluate_callout_local_transform(self._callout, self._playhead_sec)
        eval_op = evaluate_callout_local_opacity(self._callout, self._playhead_sec)
        eval_color = evaluate_callout_text_color(self._callout, self._playhead_sec)
        upsert_callout_keyframe(
            self._callout,
            self._playhead_sec,
            eval_tf,
            opacity=eval_op,
            text_color=eval_color,
            tolerance_sec=self._keyframe_tolerance(),
        )
        self._refresh_callout_pins_ui()
        self._sync_track_controls()
        self._emit_callout_edit(before, "", "Pin callout animation")
        tc_str = format_timecode(self._playhead_sec, self._project.fps)
        self.statusMessage.emit(
            f"Pinned Text/Callout @ {tc_str} — Rot {eval_tf.rotation_deg:.1f}°, "
            f"Scale {eval_tf.scale * 100.0:.0f}%, Color {eval_color}"
        )

    def _on_remove_callout_pin(self) -> None:
        before = self._snapshot()
        if before is None or self._project is None or self._callout is None:
            return
        if remove_callout_keyframe_at(
            self._callout,
            self._playhead_sec,
            tolerance_sec=self._keyframe_tolerance(),
        ):
            tc_str = format_timecode(self._playhead_sec, self._project.fps)
            self.set_callout(self._project, self._callout, playhead_sec=self._playhead_sec)
            self._emit_callout_edit(before, "", "Remove callout pin")
            self.statusMessage.emit(f"Removed Text/Callout pin @ {tc_str}")

    def _on_prev_callout_pin(self) -> None:
        if self._callout is None:
            return
        target = find_adjacent_callout_keyframe_time(self._callout, self._playhead_sec, -1)
        if target is not None:
            self.playheadJumpRequested.emit(target)

    def _on_next_callout_pin(self) -> None:
        if self._callout is None:
            return
        target = find_adjacent_callout_keyframe_time(self._callout, self._playhead_sec, 1)
        if target is not None:
            self.playheadJumpRequested.emit(target)

    def _on_delete_callout_clicked(self) -> None:
        if self._callout is not None:
            self.calloutDeleteRequested.emit(self._callout.id)
