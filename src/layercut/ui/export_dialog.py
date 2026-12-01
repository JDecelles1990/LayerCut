"""Non-blocking background MP4 Export dialog with NVENC/x264 detection and Cancel."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from layercut.core.models import Project, ResolutionPreset
from layercut.paths import cache_dir
from layercut.preview.callout_renderer import export_callout_png_layers
from layercut.render.exporter import (
    ExportCancelledError,
    ExportError,
    ExportProgress,
    ExportResult,
    export_project,
    probe_nvenc_available,
)

EXPORT_PRESETS: tuple[tuple[str, ResolutionPreset, int], ...] = (
    ("16:9 Landscape — 720p HD (1280x720) @ 30 fps", ResolutionPreset.HD_720P, 30),
    ("16:9 Landscape — 720p HD (1280x720) @ 60 fps", ResolutionPreset.HD_720P, 60),
    ("16:9 Landscape — 1080p Full HD (1920x1080) @ 30 fps", ResolutionPreset.FHD_1080P, 30),
    ("16:9 Landscape — 1080p Full HD (1920x1080) @ 60 fps", ResolutionPreset.FHD_1080P, 60),
    ("9:16 Vertical — 720p HD (720x1280) @ 30 fps", ResolutionPreset.HD_720P_9X16, 30),
    ("9:16 Vertical — 720p HD (720x1280) @ 60 fps", ResolutionPreset.HD_720P_9X16, 60),
    ("9:16 Vertical — 1080p Full HD (1080x1920) @ 30 fps", ResolutionPreset.FHD_1080P_9X16, 30),
    ("9:16 Vertical — 1080p Full HD (1080x1920) @ 60 fps", ResolutionPreset.FHD_1080P_9X16, 60),
)


class _NvencProbeWorker(QThread):
    """Probes h264_nvenc availability off the UI thread."""

    probed = Signal(bool)

    def run(self) -> None:
        try:
            available = probe_nvenc_available()
        except Exception:
            available = False
        self.probed.emit(available)


class ExportWorker(QThread):
    """QThread running export_project with live progress and cancellation support."""

    progressChanged = Signal(object)
    exportFinished = Signal(object)
    exportCancelled = Signal()
    exportFailed = Signal(str)

    def __init__(
        self,
        project_snapshot: Project,
        output_path: Path,
        cancel_event: threading.Event,
        callout_images: Mapping[str, Path] | None = None,
        callout_mask_images: Mapping[str, Path] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._project = project_snapshot
        self._output_path = output_path
        self._cancel_event = cancel_event
        self._callout_images = dict(callout_images) if callout_images else None
        self._callout_mask_images = dict(callout_mask_images) if callout_mask_images else None

    def run(self) -> None:
        try:
            result = export_project(
                self._project,
                self._output_path,
                on_progress=self.progressChanged.emit,
                cancel_event=self._cancel_event,
                prefer_nvenc=True,
                callout_images=self._callout_images,
                callout_mask_images=self._callout_mask_images,
            )
        except ExportCancelledError:
            self.exportCancelled.emit()
            return
        except (ExportError, ValueError, FileNotFoundError, OSError) as exc:
            self.exportFailed.emit(str(exc))
            return
        self.exportFinished.emit(result)


class ExportDialog(QDialog):
    """Modal background MP4 export dialog with preset picker, progress, and cancel."""

    def __init__(self, project: Project, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export MP4")
        self.setMinimumWidth(480)
        self.setModal(True)

        self._source_project = project
        self._cancel_event = threading.Event()
        self._worker: ExportWorker | None = None
        self._temp_callout_dir: Path | None = None
        self._export_start_mono: float = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(8)

        self._preset_combo = QComboBox()
        self._preset_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for idx, (label, res, fps) in enumerate(EXPORT_PRESETS):
            self._preset_combo.addItem(label, (res.value, int(fps)))
            if res is project.resolution and fps == project.fps:
                self._preset_combo.setCurrentIndex(idx)
        form.addRow("Export Preset", self._preset_combo)

        path_row = QHBoxLayout()
        default_name = f"{project.name.strip().replace(' ', '_') or 'layercut_export'}.mp4"
        self._path_edit = QLineEdit(str(Path.home() / "Videos" / default_name))
        self._browse_btn = QPushButton("Browse...")
        self._browse_btn.clicked.connect(self._on_browse)
        path_row.addWidget(self._path_edit, 1)
        path_row.addWidget(self._browse_btn)
        form.addRow("Output File", path_row)

        self._encoder_badge = QLabel("Probing encoder...")
        self._encoder_badge.setObjectName("badgeLabel")
        form.addRow("Video Encoder", self._encoder_badge)

        layout.addLayout(form)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        layout.addWidget(self._progress_bar)

        status_row = QHBoxLayout()
        self._status_label = QLabel("Ready to export")
        self._elapsed_label = QLabel("Elapsed: 0.0s")
        self._elapsed_label.setStyleSheet("font-family: 'Cascadia Mono', 'Consolas', monospace;")
        status_row.addWidget(self._status_label, 1)
        status_row.addWidget(self._elapsed_label)
        layout.addLayout(status_row)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        self._export_btn = QPushButton("Start Export")
        self._export_btn.setObjectName("primaryButton")
        self._export_btn.clicked.connect(self._on_start_export)
        buttons.addWidget(self._cancel_btn)
        buttons.addWidget(self._export_btn)
        layout.addLayout(buttons)

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(100)
        self._elapsed_timer.timeout.connect(self._update_elapsed_label)

        self._probe_worker = _NvencProbeWorker(self)
        self._probe_worker.probed.connect(self._on_nvenc_probed)
        self._probe_worker.start()

    def _on_nvenc_probed(self, available: bool) -> None:
        if self._worker is None:
            self._encoder_badge.setText(
                "NVENC (h264_nvenc)" if available else "CPU (libx264)"
            )

    def _on_browse(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Save Exported MP4",
            self._path_edit.text(),
            "MP4 Video (*.mp4)",
        )
        if chosen:
            if not chosen.lower().endswith(".mp4"):
                chosen += ".mp4"
            self._path_edit.setText(chosen)

    def _set_running_state(self, running: bool) -> None:
        self._preset_combo.setEnabled(not running)
        self._path_edit.setEnabled(not running)
        self._browse_btn.setEnabled(not running)
        self._export_btn.setEnabled(not running)
        self._cancel_btn.setText("Cancel Export" if running else "Close")

    def _on_start_export(self) -> None:
        out_str = self._path_edit.text().strip()
        if not out_str:
            QMessageBox.warning(self, "Export MP4", "Please choose an output .mp4 file path.")
            return

        if self._source_project.duration <= 0.0:
            QMessageBox.warning(
                self,
                "Export MP4",
                "Cannot export an empty or zero-duration timeline.",
            )
            return

        raw_preset, raw_fps = self._preset_combo.currentData()
        preset = ResolutionPreset(str(raw_preset))
        fps = int(raw_fps)
        snapshot = Project.from_dict(self._source_project.to_dict())
        snapshot.resolution = preset
        snapshot.fps = fps

        self._cancel_event.clear()
        self._cleanup_callout_temp_dir()
        callout_images: dict[str, Path] | None = None
        callout_mask_images: dict[str, Path] | None = None
        if snapshot.callouts:
            callout_root = cache_dir(ensure_exists=True) / "callouts"
            callout_root.mkdir(parents=True, exist_ok=True)
            self._temp_callout_dir = Path(tempfile.mkdtemp(prefix="export_", dir=str(callout_root)))
            callout_images, callout_mask_images = export_callout_png_layers(
                snapshot, self._temp_callout_dir
            )

        self._progress_bar.setValue(0)
        self._status_label.setText("Starting FFmpeg export...")
        self._export_start_mono = time.monotonic()
        self._set_running_state(True)
        self._elapsed_timer.start()

        self._worker = ExportWorker(
            snapshot,
            Path(out_str),
            self._cancel_event,
            callout_images=callout_images,
            callout_mask_images=callout_mask_images,
            parent=self,
        )
        self._worker.progressChanged.connect(self._on_progress)
        self._worker.exportFinished.connect(self._on_finished)
        self._worker.exportCancelled.connect(self._on_cancelled)
        self._worker.exportFailed.connect(self._on_failed)
        self._worker.start()

    def _cleanup_callout_temp_dir(self) -> None:
        if self._temp_callout_dir is not None:
            shutil.rmtree(self._temp_callout_dir, ignore_errors=True)
            self._temp_callout_dir = None

    def _update_elapsed_label(self) -> None:
        elapsed = max(0.0, time.monotonic() - self._export_start_mono)
        self._elapsed_label.setText(f"Elapsed: {elapsed:.1f}s")

    def _on_progress(self, progress: ExportProgress) -> None:
        pct = min(100, max(0, int(round(progress.fraction * 100.0))))
        self._progress_bar.setValue(pct)
        badge = "NVENC" if progress.encoder == "h264_nvenc" else "x264"
        self._encoder_badge.setText(f"{badge} ({progress.encoder})")
        self._status_label.setText(
            f"Rendering {progress.out_time_seconds:.2f}s / {progress.total_seconds:.2f}s"
        )

    def _on_finished(self, result: ExportResult) -> None:
        self._elapsed_timer.stop()
        self._worker = None
        self._cleanup_callout_temp_dir()
        self._progress_bar.setValue(100)
        badge = "NVENC" if result.encoder_used == "h264_nvenc" else "x264"
        self._encoder_badge.setText(f"{badge} ({result.encoder_used})")
        self._elapsed_label.setText(f"Elapsed: {result.elapsed_seconds:.1f}s")
        self._status_label.setText(f"Completed: {result.output_path.name}")
        self._set_running_state(False)
        QMessageBox.information(
            self,
            "Export Complete",
            f"Exported {result.duration_seconds:.2f}s video using {result.encoder_used}\n"
            f"Saved to:\n{result.output_path}",
        )
        self.accept()

    def _on_cancelled(self) -> None:
        self._elapsed_timer.stop()
        self._worker = None
        self._cleanup_callout_temp_dir()
        self._status_label.setText("Export cancelled")
        self._progress_bar.setValue(0)
        self._set_running_state(False)

    def _on_failed(self, detail: str) -> None:
        self._elapsed_timer.stop()
        self._worker = None
        self._cleanup_callout_temp_dir()
        self._status_label.setText("Export failed")
        self._set_running_state(False)
        QMessageBox.critical(self, "Export Failed", detail)

    def _on_cancel_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._cancel_event.set()
            self._status_label.setText("Cancelling export...")
            self._cancel_btn.setEnabled(False)
        else:
            self.reject()

    def closeEvent(self, event: Any) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._cancel_event.set()
            self._worker.wait(5000)
        if self._probe_worker.isRunning():
            self._probe_worker.wait(2000)
        self._cleanup_callout_temp_dir()
        self._elapsed_timer.stop()
        super().closeEvent(event)
