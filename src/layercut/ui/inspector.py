"""Clip Inspector panel editing BlendMode, Opacity, Transform, Volume, and Mute."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from layercut.core.editing import (
    compute_fill_frame_scale,
    find_adjacent_keyframe_time,
    find_clip_keyframe_at,
    remove_clip_keyframe_at,
    upsert_clip_keyframe,
)
from layercut.core.media_probe import MediaInfo
from layercut.core.models import (
    BlendMode,
    Clip,
    Project,
    Track,
    TrackKind,
    Transform,
    evaluate_clip_opacity,
    evaluate_clip_transform,
)
from layercut.ui.theme import format_timecode


class ClipInspectorWidget(QFrame):
    """Top-right Inspector bound to the currently selected timeline Clip."""

    clipEdited = Signal(dict, str, str)
    playheadJumpRequested = Signal(float)
    statusMessage = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panelCard")
        self.setMinimumHeight(160)

        self._project: Project | None = None
        self._track: Track | None = None
        self._clip: Clip | None = None
        self._media_info: MediaInfo | None = None
        self._playhead_sec: float = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("Clip Inspector")
        title.setObjectName("panelTitle")
        header.addWidget(title)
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
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 4, 0)
        body.setSpacing(8)
        self._scroll_area.setWidget(content)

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
        self._pins_title_label = QLabel("Animation Pins: Position, Size & Opacity")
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

        body.addStretch(1)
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
                ]
                op_pct = eval_op * 100.0
                self._opacity_slider.setValue(int(round(op_pct)))
                self._opacity_spin.setValue(op_pct)
                scale_pct = eval_tf.scale * 100.0
                self._scale_slider.setValue(min(500, max(10, int(round(scale_pct)))))
                self._scale_spin.setValue(scale_pct)
                self._offset_x_spin.setValue(eval_tf.offset_x)
                self._offset_y_spin.setValue(eval_tf.offset_y)
                _ = blockers
            self._refresh_motion_pins_ui()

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
        self._media_info = media_info
        if playhead_sec is not None:
            self._playhead_sec = max(0.0, float(playhead_sec))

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

        if not has_clip or clip is None or track is None:
            self._track_badge.setText("No Selection")
            self._clip_name_label.setText("Select a clip on the timeline")
            self._refresh_motion_pins_ui()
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

        vol_pct = clip.volume * 100.0
        self._volume_slider.setValue(min(200, max(0, int(round(vol_pct)))))
        self._volume_spin.setValue(vol_pct)
        self._mute_check.setChecked(clip.muted)
        _ = blockers
        self._refresh_motion_pins_ui()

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
            Transform(scale=new_scale, offset_x=cur_tf.offset_x, offset_y=cur_tf.offset_y),
            "scale",
            "Change clip scale",
        )

    def _on_scale_slider(self, value: int) -> None:
        with QSignalBlocker(self._scale_spin):
            self._scale_spin.setValue(float(value))
        self._apply_scale_pct(float(value))

    def _on_scale_spin(self, value: float) -> None:
        with QSignalBlocker(self._scale_slider):
            self._scale_slider.setValue(min(500, max(10, int(round(value)))))
        self._apply_scale_pct(value)

    def _on_offset_x_changed(self, value: float) -> None:
        if self._project is None or self._clip is None:
            return
        cur_tf = evaluate_clip_transform(self._clip, self._playhead_sec)
        if abs(value - cur_tf.offset_x) < 1e-6:
            return
        self._apply_evaluated_transform(
            Transform(scale=cur_tf.scale, offset_x=float(value), offset_y=cur_tf.offset_y),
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
            Transform(scale=cur_tf.scale, offset_x=cur_tf.offset_x, offset_y=float(value)),
            "offset_y",
            "Change clip Y offset",
        )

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
        new_tf = Transform(scale=fill_scale, offset_x=0.0, offset_y=0.0)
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
        if t.scale == 1.0 and t.offset_x == 0.0 and t.offset_y == 0.0:
            return
        new_tf = Transform(scale=1.0, offset_x=0.0, offset_y=0.0)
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
