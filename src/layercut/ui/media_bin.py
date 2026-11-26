"""Media Bin widget with async QThreadPool ffprobe ingestion and MIME drag support."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QMimeData, QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from layercut.core.media_probe import MediaInfo, MediaProbeError, probe_media

MIME_LAYERCUT_MEDIA = "application/x-layercut-media-path"
SUPPORTED_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".mkv", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".wav", ".mp3"}
)


class _ProbeSignals(QObject):
    probed = Signal(object)
    failed = Signal(str, str)


class _MediaProbeRunnable(QRunnable):
    """Background QRunnable executing ffprobe off the Qt UI thread."""

    def __init__(self, path: Path, cancel_event: threading.Event) -> None:
        super().__init__()
        self._path = path
        self._cancel_event = cancel_event
        self.signals = _ProbeSignals()

    def run(self) -> None:
        if self._cancel_event.is_set():
            return
        try:
            info = probe_media(self._path)
        except (MediaProbeError, FileNotFoundError, OSError) as exc:
            if not self._cancel_event.is_set():
                self.signals.failed.emit(str(self._path), str(exc))
            return
        if not self._cancel_event.is_set():
            self.signals.probed.emit(info)


class _MediaListWidget(QListWidget):
    """QListWidget initiating custom LayerCut MIME drags for MediaInfo paths."""

    filesDropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setSelectionMode(QListWidget.SelectionMode.SingleSelection)

    def startDrag(self, supportedActions: Qt.DropAction) -> None:
        del supportedActions
        item = self.currentItem()
        if item is None:
            return
        path_str = item.data(Qt.ItemDataRole.UserRole)
        if not path_str:
            return
        mime = QMimeData()
        mime.setData(MIME_LAYERCUT_MEDIA, str(path_str).encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)

    def dragEnterEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            paths = [
                Path(url.toLocalFile())
                for url in event.mimeData().urls()
                if url.isLocalFile()
            ]
            if paths:
                self.filesDropped.emit(paths)
                event.acceptProposedAction()
                return
        super().dropEvent(event)


def _format_media_entry(info: MediaInfo) -> str:
    badges: list[str] = []
    if info.is_image:
        badges.append("[IMAGE]")
    elif info.has_video:
        badges.append("[VIDEO]")
        if info.has_audio:
            badges.append("[+AUD]")
    elif info.has_audio:
        badges.append("[AUDIO]")

    res = f"{info.width}x{info.height}" if info.has_video else "Audio"
    dur = "Still" if info.is_image else f"{info.duration:.2f}s"
    return f"{info.path.name}\n{' '.join(badges)}  {res}  •  {dur}"


class MediaBinWidget(QFrame):
    """Top-left Media Bin with background ffprobe ingestion and drag-to-timeline items."""

    mediaCatalogUpdated = Signal()
    statusMessage = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panelCard")
        self.setAcceptDrops(True)

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(4)
        self._cancel_event = threading.Event()
        self._catalog: dict[str, MediaInfo] = {}
        self._displayed_keys: set[str] = set()
        self._active_tasks: set[_MediaProbeRunnable] = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("Media Bin")
        title.setObjectName("panelTitle")
        header.addWidget(title)
        header.addStretch(1)

        self._import_btn = QPushButton("Import Media...")
        self._import_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._import_btn.clicked.connect(self._on_import_clicked)
        header.addWidget(self._import_btn)
        layout.addLayout(header)

        self._list = _MediaListWidget(self)
        self._list.filesDropped.connect(self.import_paths)
        layout.addWidget(self._list, 1)

        hint = QLabel("Drag files here or drag items onto V1-V4 / A1-A2 tracks")
        hint.setStyleSheet("color: #64748b; font-size: 11px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

    @property
    def media_catalog(self) -> dict[str, MediaInfo]:
        """Lookup mapping from source_path (raw and resolved) to MediaInfo."""
        return self._catalog

    def clear_media(self) -> None:
        """Clear displayed media items and catalog entries."""
        self._catalog.clear()
        self._displayed_keys.clear()
        self._list.clear()
        self.mediaCatalogUpdated.emit()

    def add_media_info(self, info: MediaInfo) -> None:
        """Register a probed MediaInfo item in the catalog and UI list."""
        resolved = str(info.path.resolve())
        self._catalog[str(info.path)] = info
        self._catalog[resolved] = info

        if resolved not in self._displayed_keys:
            self._displayed_keys.add(resolved)
            item = QListWidgetItem(_format_media_entry(info))
            item.setData(Qt.ItemDataRole.UserRole, resolved)
            item.setToolTip(resolved)
            self._list.addItem(item)

        self.mediaCatalogUpdated.emit()

    def lookup(self, source_path: str | Path) -> MediaInfo | None:
        """Look up MediaInfo by original or resolved path string."""
        raw = str(source_path)
        info = self._catalog.get(raw)
        if info is not None:
            return info
        try:
            return self._catalog.get(str(Path(raw).resolve()))
        except OSError:
            return None

    def import_paths(self, paths: Iterable[str | Path], *, silent: bool = False) -> None:
        """Queue ffprobe extraction on QThreadPool for one or more local media paths."""
        queued = 0
        for p in paths:
            path = Path(p)
            if not path.is_file():
                continue
            if not silent and path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            resolved = str(path.resolve())
            if resolved in self._catalog:
                continue

            task = _MediaProbeRunnable(path, self._cancel_event)
            self._active_tasks.add(task)
            task.signals.probed.connect(
                lambda info, t=task: self._on_probe_succeeded(info, t)
            )
            task.signals.failed.connect(
                lambda failed_path, err, t=task: self._on_probe_failed(failed_path, err, t)
            )
            self._pool.start(task)
            queued += 1

        if queued > 0 and not silent:
            self.statusMessage.emit(f"Probing {queued} media file(s)...")

    def probe_paths_silently(self, paths: Iterable[str | Path]) -> None:
        """Probe existing project media paths off-thread so trim bounds remain accurate."""
        self.import_paths(paths, silent=True)

    def _on_probe_succeeded(self, info: MediaInfo, task: _MediaProbeRunnable) -> None:
        self._active_tasks.discard(task)
        self.add_media_info(info)
        self.statusMessage.emit(f"Imported {info.path.name}")

    def _on_probe_failed(self, failed_path: str, err: str, task: _MediaProbeRunnable) -> None:
        self._active_tasks.discard(task)
        self.statusMessage.emit(f"Failed to probe {Path(failed_path).name}: {err}")

    def _on_import_clicked(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Import Media",
            "",
            "Media Files (*.mp4 *.mov *.mkv *.png *.jpg *.jpeg *.bmp *.webp *.wav *.mp3);;All Files (*)",
        )
        if files:
            self.import_paths(files)

    def dragEnterEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            paths = [
                Path(url.toLocalFile())
                for url in event.mimeData().urls()
                if url.isLocalFile()
            ]
            if paths:
                self.import_paths(paths)
                event.acceptProposedAction()
                return
        super().dropEvent(event)

    def shutdown(self) -> None:
        """Cancel pending probes and wait for worker pool shutdown."""
        self._cancel_event.set()
        self._pool.clear()
        self._pool.waitForDone(3000)
