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
    QSlider,
    QVBoxLayout,
    QWidget,
)

from layercut.core.editing import compute_fill_frame_scale
from layercut.core.media_probe import MediaInfo
from layercut.core.models import BlendMode, Clip, Project, Track, TrackKind


class ClipInspectorWidget(QFrame):
    """Top-right Inspector bound to the currently selected timeline Clip."""

    clipEdited = Signal(dict, str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panelCard")

        self._project: Project | None = None
        self._track: Track | None = None
        self._clip: Clip | None = None
        self._media_info: MediaInfo | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("Clip Inspector")
        title.setObjectName("panelTitle")
        header.addWidget(title)
        header.addStretch(1)
        self._track_badge = QLabel("No Selection")
        self._track_badge.setObjectName("badgeLabel")
        header.addWidget(self._track_badge)
        layout.addLayout(header)

        self._clip_name_label = QLabel("Select a clip on the timeline")
        self._clip_name_label.setStyleSheet("color: #94a3b8; font-weight: 600;")
        self._clip_name_label.setWordWrap(True)
        layout.addWidget(self._clip_name_label)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setSpacing(8)

        self._blend_combo = QComboBox()
        self._blend_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for mode in BlendMode:
            self._blend_combo.addItem(mode.value.capitalize(), mode.value)
        self._blend_combo.currentIndexChanged.connect(self._on_blend_changed)
        form.addRow("Blend Mode", self._blend_combo)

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
        form.addRow("Opacity", opacity_row)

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
        form.addRow("Scale", scale_row)

        # Offset X / Y in canvas pixels
        self._offset_x_spin = QDoubleSpinBox()
        self._offset_x_spin.setRange(-4096.0, 4096.0)
        self._offset_x_spin.setDecimals(1)
        self._offset_x_spin.setSuffix(" px")
        self._offset_x_spin.setSingleStep(5.0)
        self._offset_x_spin.valueChanged.connect(self._on_offset_x_changed)
        form.addRow("Offset X", self._offset_x_spin)

        self._offset_y_spin = QDoubleSpinBox()
        self._offset_y_spin.setRange(-4096.0, 4096.0)
        self._offset_y_spin.setDecimals(1)
        self._offset_y_spin.setSuffix(" px")
        self._offset_y_spin.setSingleStep(5.0)
        self._offset_y_spin.valueChanged.connect(self._on_offset_y_changed)
        form.addRow("Offset Y", self._offset_y_spin)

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
        form.addRow("Volume", vol_row)

        self._mute_check = QCheckBox("Mute Clip Audio")
        self._mute_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mute_check.toggled.connect(self._on_mute_toggled)
        form.addRow("Audio", self._mute_check)

        layout.addLayout(form)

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

        layout.addLayout(fit_row)

        layout.addStretch(1)
        self.set_clip(None, None, None)

    def set_clip(
        self,
        project: Project | None,
        track: Track | None,
        clip: Clip | None,
        media_info: MediaInfo | None = None,
    ) -> None:
        """Bind widgets to the selected clip without firing edit signals."""
        self._project = project
        self._track = track
        self._clip = clip
        self._media_info = media_info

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

        op_pct = clip.opacity * 100.0
        self._opacity_slider.setValue(int(round(op_pct)))
        self._opacity_spin.setValue(op_pct)

        scale_pct = clip.transform.scale * 100.0
        self._scale_slider.setValue(min(500, max(10, int(round(scale_pct)))))
        self._scale_spin.setValue(scale_pct)

        self._offset_x_spin.setValue(clip.transform.offset_x)
        self._offset_y_spin.setValue(clip.transform.offset_y)

        vol_pct = clip.volume * 100.0
        self._volume_slider.setValue(min(200, max(0, int(round(vol_pct)))))
        self._volume_spin.setValue(vol_pct)
        self._mute_check.setChecked(clip.muted)

    def _snapshot(self) -> dict[str, Any] | None:
        if self._project is None or self._clip is None:
            return None
        return self._project.to_dict()

    def _emit_edit(self, before_dict: dict[str, Any], merge_key: str, desc: str) -> None:
        if self._clip is None:
            return
        full_key = f"{merge_key}:{self._clip.id}" if merge_key else ""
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
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_val = min(1.0, max(0.0, pct / 100.0))
        if abs(new_val - self._clip.opacity) < 1e-6:
            return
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

    def _apply_scale_pct(self, pct: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        new_scale = max(0.01, pct / 100.0)
        if abs(new_scale - self._clip.transform.scale) < 1e-6:
            return
        self._clip.transform.scale = new_scale
        self._emit_edit(before, "scale", "Change clip scale")

    def _on_scale_slider(self, value: int) -> None:
        with QSignalBlocker(self._scale_spin):
            self._scale_spin.setValue(float(value))
        self._apply_scale_pct(float(value))

    def _on_scale_spin(self, value: float) -> None:
        with QSignalBlocker(self._scale_slider):
            self._scale_slider.setValue(min(500, max(10, int(round(value)))))
        self._apply_scale_pct(value)

    def _on_offset_x_changed(self, value: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        if abs(value - self._clip.transform.offset_x) < 1e-6:
            return
        self._clip.transform.offset_x = float(value)
        self._emit_edit(before, "offset_x", "Change clip X offset")

    def _on_offset_y_changed(self, value: float) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        if abs(value - self._clip.transform.offset_y) < 1e-6:
            return
        self._clip.transform.offset_y = float(value)
        self._emit_edit(before, "offset_y", "Change clip Y offset")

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
        t = self._clip.transform
        if (
            abs(t.scale - fill_scale) < 1e-6
            and abs(t.offset_x) < 1e-6
            and abs(t.offset_y) < 1e-6
        ):
            return
        t.scale = fill_scale
        t.offset_x = 0.0
        t.offset_y = 0.0
        self.set_clip(self._project, self._track, self._clip, self._media_info)
        self._emit_edit(before, "", "Fill clip to frame")

    def _on_reset_transform(self) -> None:
        before = self._snapshot()
        if before is None or self._clip is None:
            return
        t = self._clip.transform
        if t.scale == 1.0 and t.offset_x == 0.0 and t.offset_y == 0.0:
            return
        t.scale = 1.0
        t.offset_x = 0.0
        t.offset_y = 0.0
        self.set_clip(self._project, self._track, self._clip, self._media_info)
        self._emit_edit(before, "", "Reset clip fit")
