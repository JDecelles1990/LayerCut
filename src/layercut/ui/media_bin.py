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
from layercut.preview.proxy_generator import (
    ProxyCancelledError,
    ProxyGenerationError,
    generate_proxy,
    proxy_cache_path,
    should_generate_proxy,
)

MIME_LAYERCUT_MEDIA = "application/x-layercut-media-path"
SUPPORTED_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".mkv", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".wav", ".mp3"}
)


class _ProbeSignals(QObject):
    probed = Signal(object)
    failed = Signal(str, str)


class _ProxySignals(QObject):
    finished = Signal(str, str, int)
    failed = Signal(str, str, int)


class _ProxyBuildRunnable(QRunnable):
    """Background QRunnable generating <=540p upright fastdecode proxies off the UI thread."""

    def __init__(
        self,
        info: MediaInfo,
        resolved_path: str,
        epoch: int,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._info = info
        self._resolved = resolved_path
        self._epoch = int(epoch)
        self._cancel_event = cancel_event
        self.signals = _ProxySignals()

    def run(self) -> None:
        if self._cancel_event.is_set():
            return
        try:
            proxy_path = generate_proxy(
                self._info.path,
                media_info=self._info,
                cancel_event=self._cancel_event,
            )
        except ProxyCancelledError:
            return
        except (ProxyGenerationError, FileNotFoundError, OSError) as exc:
            if not self._cancel_event.is_set():
                try:
                    self.signals.failed.emit(self._resolved, str(exc), self._epoch)
                except RuntimeError:
                    pass
            return

        if proxy_path is not None and not self._cancel_event.is_set():
            try:
                self.signals.finished.emit(self._resolved, str(proxy_path), self._epoch)
            except RuntimeError:
                pass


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


def _format_media_entry(
    info: MediaInfo,
    *,
    proxy_state: str = "",
    proxies_enabled: bool = True,
) -> str:
    badges: list[str] = []
    if info.is_image:
        badges.append("[IMAGE]")
    elif info.has_video:
        badges.append("[VIDEO]")
        if info.has_audio:
            badges.append("[+AUD]")
    elif info.has_audio:
        badges.append("[AUDIO]")

    if proxies_enabled and info.has_video and not info.is_image:
        if proxy_state == "ready":
            badges.append("[PROXY]")
        elif proxy_state == "building":
            badges.append("[PROXY…]")

    res = f"{info.width}x{info.height}" if info.has_video else "Audio"
    dur = "Still" if info.is_image else f"{info.duration:.2f}s"
    return f"{info.path.name}\n{' '.join(badges)}  {res}  •  {dur}"


class MediaBinWidget(QFrame):
    """Top-left Media Bin with background ffprobe ingestion and drag-to-timeline items."""

    mediaCatalogUpdated = Signal()
    statusMessage = Signal(str)
    proxyReady = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panelCard")
        self.setAcceptDrops(True)

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(4)
        self._proxy_pool = QThreadPool(self)
        self._proxy_pool.setMaxThreadCount(2)
        self._cancel_event = threading.Event()
        self._proxy_cancel_event = threading.Event()
        self._shutting_down = False
        self._proxies_enabled = True
        self._media_epoch = 0

        self._catalog: dict[str, MediaInfo] = {}
        self._displayed_keys: set[str] = set()
        self._items_by_resolved: dict[str, QListWidgetItem] = {}
        self._proxy_states: dict[str, str] = {}
        self._proxy_paths: dict[str, str] = {}
        self._active_tasks: set[_MediaProbeRunnable] = set()
        self._active_proxy_tasks: set[_ProxyBuildRunnable] = set()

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

    @property
    def proxies_enabled(self) -> bool:
        return self._proxies_enabled

    def proxy_state(self, source_path: str | Path) -> str:
        """Return proxy build state ('', 'building', or 'ready') for source_path."""
        try:
            resolved = str(Path(source_path).resolve())
        except OSError:
            resolved = str(source_path)
        return self._proxy_states.get(resolved, "")

    def _refresh_item_badge(self, resolved: str) -> None:
        item = self._items_by_resolved.get(resolved)
        info = self._catalog.get(resolved)
        if item is None or info is None:
            return
        state = self._proxy_states.get(resolved, "")
        item.setText(
            _format_media_entry(
                info,
                proxy_state=state,
                proxies_enabled=self._proxies_enabled,
            )
        )
        if self._proxies_enabled and state == "ready":
            p_path = self._proxy_paths.get(resolved, "")
            item.setToolTip(f"{resolved}\nFast proxy: {p_path}" if p_path else resolved)
        elif self._proxies_enabled and state == "building":
            item.setToolTip(f"{resolved}\nGenerating fast <=540p editing proxy...")
        else:
            item.setToolTip(resolved)

    def _maybe_schedule_proxy(self, info: MediaInfo, resolved: str) -> None:
        if self._shutting_down or not self._proxies_enabled or not should_generate_proxy(info):
            return

        try:
            cached = proxy_cache_path(info.path, rotation=info.rotation)
            if cached.is_file() and cached.stat().st_size > 0:
                cached_str = str(cached)
                self._proxy_states[resolved] = "ready"
                self._proxy_paths[resolved] = cached_str
                self._refresh_item_badge(resolved)
                self.proxyReady.emit(resolved, cached_str)
                return
        except OSError:
            pass

        if self._proxy_states.get(resolved) in ("building", "ready"):
            return

        self._proxy_states[resolved] = "building"
        self._refresh_item_badge(resolved)
        task = _ProxyBuildRunnable(info, resolved, self._media_epoch, self._proxy_cancel_event)
        self._active_proxy_tasks.add(task)
        task.signals.finished.connect(
            lambda src_res, proxy_p, ep, t=task: self._on_proxy_succeeded(src_res, proxy_p, ep, t)
        )
        task.signals.failed.connect(
            lambda src_res, err, ep, t=task: self._on_proxy_failed(src_res, err, ep, t)
        )
        self._proxy_pool.start(task)

    def _on_proxy_succeeded(
        self,
        resolved_source: str,
        proxy_path: str,
        epoch: int,
        task: _ProxyBuildRunnable,
    ) -> None:
        self._active_proxy_tasks.discard(task)
        if self._shutting_down or epoch != self._media_epoch:
            return
        self._proxy_states[resolved_source] = "ready"
        self._proxy_paths[resolved_source] = proxy_path
        self._refresh_item_badge(resolved_source)
        if self._proxies_enabled:
            self.proxyReady.emit(resolved_source, proxy_path)

    def _on_proxy_failed(
        self,
        resolved_source: str,
        err: str,
        epoch: int,
        task: _ProxyBuildRunnable,
    ) -> None:
        self._active_proxy_tasks.discard(task)
        if self._shutting_down or epoch != self._media_epoch:
            return
        self._proxy_states.pop(resolved_source, None)
        self._refresh_item_badge(resolved_source)
        self.statusMessage.emit(f"Proxy skipped for {Path(resolved_source).name}: {err}")

    def set_proxies_enabled(self, enabled: bool) -> None:
        """Enable or disable background fast-proxy generation and update badges."""
        flag = bool(enabled)
        if self._proxies_enabled == flag:
            return
        self._proxies_enabled = flag
        if not flag:
            self._proxy_cancel_event.set()
            self._proxy_pool.clear()
            self._active_proxy_tasks.clear()
            for res, st in list(self._proxy_states.items()):
                if st == "building":
                    self._proxy_states.pop(res, None)
            for res in self._displayed_keys:
                self._refresh_item_badge(res)
            return

        self._proxy_cancel_event = threading.Event()
        for res in list(self._displayed_keys):
            info = self._catalog.get(res)
            if info is not None:
                self._maybe_schedule_proxy(info, res)
                self._refresh_item_badge(res)

    def clear_media(self) -> None:
        """Clear displayed media items, catalog entries, and pending proxy jobs."""
        self._media_epoch += 1
        self._proxy_cancel_event.set()
        self._proxy_pool.clear()
        self._active_proxy_tasks.clear()
        self._proxy_cancel_event = threading.Event()
        self._proxy_states.clear()
        self._proxy_paths.clear()
        self._items_by_resolved.clear()
        self._catalog.clear()
        self._displayed_keys.clear()
        self._list.clear()
        self.mediaCatalogUpdated.emit()

    def add_media_info(self, info: MediaInfo) -> None:
        """Register a probed MediaInfo item in the catalog, UI list, and proxy queue."""
        resolved = str(info.path.resolve())
        self._catalog[str(info.path)] = info
        self._catalog[resolved] = info

        if resolved not in self._displayed_keys:
            self._displayed_keys.add(resolved)
            item = QListWidgetItem(
                _format_media_entry(
                    info,
                    proxy_state=self._proxy_states.get(resolved, ""),
                    proxies_enabled=self._proxies_enabled,
                )
            )
            item.setData(Qt.ItemDataRole.UserRole, resolved)
            item.setToolTip(resolved)
            self._list.addItem(item)
            self._items_by_resolved[resolved] = item

        self._maybe_schedule_proxy(info, resolved)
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
        """Cancel pending probes and proxy FFmpeg jobs and wait for worker pools."""
        self._shutting_down = True
        self._cancel_event.set()
        self._proxy_cancel_event.set()
        self._pool.clear()
        self._proxy_pool.clear()
        self._pool.waitForDone(3000)
        self._proxy_pool.waitForDone(5000)
        self._active_tasks.clear()
        self._active_proxy_tasks.clear()
