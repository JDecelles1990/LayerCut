"""Main desktop window coordinating Media Bin, Preview Monitor, Inspector, Timeline, and Undo."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QSignalBlocker, Qt
from PySide6.QtGui import QAction, QKeySequence, QUndoStack
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QFileDialog,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QSystemTrayIcon,
    QTextEdit,
    QToolButton,
    QWidget,
)

from layercut.ai import TrackSelection
from layercut.core.editing import (
    add_callout,
    apply_tracked_path_to_callout,
    apply_tracked_path_to_clip,
    clear_beat_markers,
    clear_callout_keyframes,
    clear_clip_keyframes,
    create_default_project,
    ensure_standard_tracks,
    find_callout,
    find_clip_and_track,
    replace_beat_markers,
)
from layercut.core.media_probe import IMAGE_EXTENSIONS, MediaInfo
from layercut.core.models import (
    CalloutStyle,
    Clip,
    CutoutMode,
    Project,
    ResolutionPreset,
    TextAlign,
    TrackKind,
    TrackerMode,
    evaluate_clip_opacity,
    is_clip_active_at_time,
)
from layercut.preview.callout_renderer import load_custom_fonts
from layercut.preview.viewport_math import hit_test_layers
from layercut.startup import is_startup_enabled, set_startup_enabled, startup_supported
from layercut.ui.demo_project import DemoSynthesisWorker
from layercut.ui.desktop_integration import HOTKEY_LABEL, bring_window_to_front, build_app_icon
from layercut.ui.export_dialog import ExportDialog
from layercut.ui.inspector import ClipInspectorWidget
from layercut.ui.media_bin import MediaBinWidget
from layercut.ui.preview_panel import PreviewPanel
from layercut.ui.timeline_widget import TimelineWidget
from layercut.ui.undo_commands import ProjectSnapshotCommand


class MainWindow(QMainWindow):
    """LayerCut dark-mode main editor window with 4 resizable zones and QUndoStack."""

    def __init__(self, parent: QWidget | None = None, *, minimize_to_tray: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("LayerCut — Multi-Layer Video Editor")
        self.setWindowIcon(build_app_icon())
        self.resize(1380, 860)

        self._minimize_to_tray: bool = bool(minimize_to_tray)
        self._force_quit: bool = False
        self._tray_notice_shown: bool = False
        self._hotkey_registered: bool = False
        self._hotkey_label: str = HOTKEY_LABEL
        self._tray_icon: QSystemTrayIcon | None = None
        self._tray_menu: QMenu | None = None
        self._startup_file_action: QAction | None = None
        self._startup_tray_action: QAction | None = None
        self._shutdown_hooks: list[Callable[[], None]] = []

        self._project: Project = create_default_project()
        self._project_path: Path | None = None
        self._temp_demo_dirs: list[Path] = []
        self._demo_worker: DemoSynthesisWorker | None = None
        self._undo_stack = QUndoStack(self)
        load_custom_fonts()

        self._media_bin = MediaBinWidget(self)
        self._preview_panel = PreviewPanel(self)
        self._inspector = ClipInspectorWidget(self)
        self._timeline = TimelineWidget(self)

        self._build_layout()
        self._build_menus_and_toolbar()
        self._connect_signals()

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        self._sync_all_views(select_clip_id=None)

    @property
    def project(self) -> Project:
        return self._project

    @property
    def undo_stack(self) -> QUndoStack:
        return self._undo_stack

    @property
    def media_bin(self) -> MediaBinWidget:
        return self._media_bin

    @property
    def preview_panel(self) -> PreviewPanel:
        return self._preview_panel

    @property
    def inspector(self) -> ClipInspectorWidget:
        return self._inspector

    @property
    def timeline(self) -> TimelineWidget:
        return self._timeline

    @property
    def tray_icon(self) -> QSystemTrayIcon | None:
        return self._tray_icon

    @property
    def minimize_to_tray(self) -> bool:
        return self._minimize_to_tray

    def set_minimize_to_tray(self, enabled: bool) -> None:
        self._minimize_to_tray = bool(enabled)

    def add_shutdown_hook(self, hook: Callable[[], None]) -> None:
        """Register an idempotent cleanup callback executed on real shutdown."""
        self._shutdown_hooks.append(hook)

    def install_tray_icon(
        self,
        *,
        hotkey_registered: bool = True,
        hotkey_label: str = HOTKEY_LABEL,
    ) -> QSystemTrayIcon:
        """Create and show the persistent system tray icon and context menu."""
        if self._tray_icon is not None:
            self.update_tray_tooltip(hotkey_registered=hotkey_registered, hotkey_label=hotkey_label)
            self._tray_icon.show()
            return self._tray_icon

        tray = QSystemTrayIcon(self.windowIcon(), self)
        menu = QMenu(self)

        show_act = QAction(f"Show LayerCut ({hotkey_label})", menu)
        bold_font = show_act.font()
        bold_font.setBold(True)
        show_act.setFont(bold_font)
        show_act.triggered.connect(self.show_and_activate)
        menu.addAction(show_act)

        menu.addSeparator()

        startup_act = QAction("Start at Windows Startup", menu)
        startup_act.setCheckable(True)
        startup_act.setEnabled(startup_supported())
        startup_act.triggered.connect(self._on_startup_toggled)
        menu.addAction(startup_act)

        menu.addSeparator()

        quit_act = QAction("Quit LayerCut", menu)
        quit_act.triggered.connect(self.quit_application)
        menu.addAction(quit_act)

        menu.aboutToShow.connect(self._sync_startup_actions)

        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        self._tray_icon = tray
        self._tray_menu = menu
        self._startup_tray_action = startup_act

        self._sync_startup_actions()
        self.update_tray_tooltip(hotkey_registered=hotkey_registered, hotkey_label=hotkey_label)
        tray.show()
        return tray

    def update_tray_tooltip(
        self,
        *,
        hotkey_registered: bool,
        hotkey_label: str = HOTKEY_LABEL,
    ) -> None:
        self._hotkey_registered = bool(hotkey_registered)
        self._hotkey_label = hotkey_label
        if self._tray_icon is None:
            return
        if hotkey_registered:
            self._tray_icon.setToolTip(f"LayerCut — Press {hotkey_label} to show")
        else:
            self._tray_icon.setToolTip(
                f"LayerCut — {hotkey_label} unavailable (click icon to show)"
            )

    def _sync_startup_actions(self) -> None:
        supported = startup_supported()
        checked = is_startup_enabled() if supported else False
        for action in (self._startup_file_action, self._startup_tray_action):
            if action is None:
                continue
            blocker = QSignalBlocker(action)
            action.setEnabled(supported)
            action.setChecked(checked)
            del blocker

    def _on_startup_toggled(self, checked: bool) -> None:
        if not startup_supported():
            self._sync_startup_actions()
            return
        try:
            enabled = set_startup_enabled(bool(checked))
        except OSError as exc:
            self._sync_startup_actions()
            self.statusBar().showMessage("Could not update Windows startup setting")
            QMessageBox.warning(
                self,
                "Windows Startup",
                f"Could not update the Windows startup entry:\n{exc}",
            )
            return
        self._sync_startup_actions()
        self.statusBar().showMessage(
            "LayerCut will start automatically in the tray at Windows login"
            if enabled
            else "Removed LayerCut from Windows startup"
        )

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.show_and_activate()

    def show_and_activate(self) -> None:
        """Show the window (restoring from tray or minimized state) and focus it."""
        bring_window_to_front(self)

    def prepare_for_quit(self) -> None:
        """Ensure the next closeEvent performs full shutdown instead of hiding to tray."""
        self._force_quit = True

    def quit_application(self) -> None:
        """Exit LayerCut completely, even when minimize-to-tray is active."""
        self._force_quit = True
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def cleanup_desktop_integration(self) -> None:
        """Idempotently release tray icon, global hotkey, and single-instance server."""
        hooks = self._shutdown_hooks
        self._shutdown_hooks = []
        for hook in hooks:
            hook()
        if self._tray_icon is not None:
            self._tray_icon.hide()
            self._tray_icon.deleteLater()
            self._tray_icon = None
        if self._tray_menu is not None:
            self._tray_menu.deleteLater()
            self._tray_menu = None
        self._startup_tray_action = None

    def _build_layout(self) -> None:
        top_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        top_splitter.setChildrenCollapsible(False)
        self._media_bin.setMinimumWidth(240)
        self._preview_panel.setMinimumWidth(420)
        self._inspector.setMinimumWidth(270)

        top_splitter.addWidget(self._media_bin)
        top_splitter.addWidget(self._preview_panel)
        top_splitter.addWidget(self._inspector)
        top_splitter.setSizes([280, 760, 320])

        main_splitter = QSplitter(Qt.Orientation.Vertical, self)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.addWidget(top_splitter)
        main_splitter.addWidget(self._timeline)
        main_splitter.setSizes([450, 360])

        self.setCentralWidget(main_splitter)
        self.statusBar().showMessage("Ready")

    def _build_menus_and_toolbar(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        edit_menu = self.menuBar().addMenu("&Edit")
        timeline_menu = self.menuBar().addMenu("&Timeline")
        playback_menu = self.menuBar().addMenu("&Playback")

        new_act = QAction("New Project", self)
        new_act.setShortcut(QKeySequence.StandardKey.New)
        new_act.triggered.connect(self.new_project)
        file_menu.addAction(new_act)

        open_act = QAction("Open Project...", self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(self._on_open_clicked)
        file_menu.addAction(open_act)

        save_act = QAction("Save", self)
        save_act.setShortcut(QKeySequence.StandardKey.Save)
        save_act.triggered.connect(self._on_save_clicked)
        file_menu.addAction(save_act)

        save_as_act = QAction("Save As...", self)
        save_as_act.setShortcut(QKeySequence("Ctrl+Shift+S"))
        save_as_act.triggered.connect(self._on_save_as_clicked)
        file_menu.addAction(save_as_act)

        file_menu.addSeparator()

        demo_act = QAction("Load Demo Project", self)
        demo_act.triggered.connect(self.start_demo_load)
        file_menu.addAction(demo_act)

        file_menu.addSeparator()

        export_act = QAction("Export MP4...", self)
        export_act.setShortcut(QKeySequence("Ctrl+E"))
        export_act.triggered.connect(self.open_export_dialog)
        file_menu.addAction(export_act)

        file_menu.addSeparator()

        self._startup_file_action = QAction("Start at Windows Startup", self)
        self._startup_file_action.setCheckable(True)
        self._startup_file_action.setEnabled(startup_supported())
        self._startup_file_action.setChecked(is_startup_enabled() if startup_supported() else False)
        self._startup_file_action.triggered.connect(self._on_startup_toggled)
        file_menu.addAction(self._startup_file_action)
        file_menu.aboutToShow.connect(self._sync_startup_actions)

        file_menu.addSeparator()

        exit_act = QAction("Exit", self)
        exit_act.setShortcut(QKeySequence.StandardKey.Quit)
        exit_act.triggered.connect(self.quit_application)
        file_menu.addAction(exit_act)

        undo_act = self._undo_stack.createUndoAction(self, "Undo")
        undo_act.setShortcut(QKeySequence.StandardKey.Undo)
        edit_menu.addAction(undo_act)

        redo_act = self._undo_stack.createRedoAction(self, "Redo")
        redo_act.setShortcut(QKeySequence("Ctrl+Y"))
        edit_menu.addAction(redo_act)

        edit_menu.addSeparator()

        copy_act = QAction("Copy\tCtrl+C", self)
        copy_act.triggered.connect(self._on_edit_copy_triggered)
        edit_menu.addAction(copy_act)

        paste_act = QAction("Paste\tCtrl+V", self)
        paste_act.triggered.connect(self._on_edit_paste_triggered)
        edit_menu.addAction(paste_act)

        dup_act = QAction("Duplicate\tCtrl+D", self)
        dup_act.triggered.connect(self._on_edit_duplicate_triggered)
        edit_menu.addAction(dup_act)

        split_act = QAction("Split Clip at Playhead", self)
        split_act.triggered.connect(self._timeline.split_selected_at_playhead)
        timeline_menu.addAction(split_act)

        delete_act = QAction("Delete Selected", self)
        delete_act.triggered.connect(self._timeline.delete_selected)
        timeline_menu.addAction(delete_act)

        timeline_menu.addSeparator()

        add_text_act = QAction("Add Text Overlay (T)", self)
        add_text_act.triggered.connect(self._on_add_text_requested)
        timeline_menu.addAction(add_text_act)

        drop_callout_act = QAction("Drop Callout Pin (P)", self)
        drop_callout_act.triggered.connect(self._preview_panel.toggle_callout_drop_armed)
        timeline_menu.addAction(drop_callout_act)

        add_anim_pin_act = QAction("Add/Update Animation Pin (K)", self)
        add_anim_pin_act.triggered.connect(self._timeline.add_animation_pin_at_playhead)
        timeline_menu.addAction(add_anim_pin_act)

        pin_marker_act = QAction("Add Ruler Marker (M)", self)
        pin_marker_act.triggered.connect(lambda: self._timeline.add_marker_at_playhead())
        timeline_menu.addAction(pin_marker_act)

        prev_marker_act = QAction("Previous Ruler Marker ([)", self)
        prev_marker_act.triggered.connect(lambda: self._timeline.jump_to_adjacent_marker(-1))
        timeline_menu.addAction(prev_marker_act)

        next_marker_act = QAction("Next Ruler Marker (])", self)
        next_marker_act.triggered.connect(lambda: self._timeline.jump_to_adjacent_marker(1))
        timeline_menu.addAction(next_marker_act)

        timeline_menu.addSeparator()

        detect_beats_act = QAction("Detect Audio Beats", self)
        detect_beats_act.triggered.connect(self._on_timeline_beat_sync_requested)
        timeline_menu.addAction(detect_beats_act)

        clear_beats_act = QAction("Clear Beat Markers", self)
        clear_beats_act.triggered.connect(self._on_clear_beats_requested)
        timeline_menu.addAction(clear_beats_act)

        self._use_proxies_act = QAction("Use Fast Editing Proxies", self)
        self._use_proxies_act.setCheckable(True)
        self._use_proxies_act.setChecked(True)
        self._use_proxies_act.setToolTip(
            "Automatically generate and decode <=540p upright fastdecode proxies for smooth preview "
            "(exports always use original files)"
        )
        self._use_proxies_act.toggled.connect(self._on_use_proxies_toggled)
        playback_menu.addAction(self._use_proxies_act)

        toolbar = self.addToolBar("Main")
        toolbar.setMovable(False)
        for act in (new_act, open_act, save_act):
            toolbar.addAction(act)
        toolbar.addSeparator()
        toolbar.addAction(undo_act)
        toolbar.addAction(redo_act)
        toolbar.addSeparator()
        toolbar.addAction(demo_act)
        toolbar.addAction(export_act)
        toolbar.addSeparator()
        toolbar.addAction(self._use_proxies_act)

        for btn in toolbar.findChildren(QToolButton):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _connect_signals(self) -> None:
        self._media_bin.statusMessage.connect(self.statusBar().showMessage)
        self._media_bin.mediaCatalogUpdated.connect(self._on_media_catalog_updated)
        self._media_bin.proxyReady.connect(self._on_media_proxy_ready)

        self._preview_panel.playheadChanged.connect(self._on_preview_playhead_changed)
        self._preview_panel.presetChanged.connect(self._on_preset_changed)
        self._preview_panel.clipSelected.connect(self._on_preview_clip_selected)
        self._preview_panel.calloutSelected.connect(self._on_preview_callout_selected)
        self._preview_panel.calloutDropRequested.connect(self._on_callout_drop_requested)
        self._preview_panel.calloutDropArmedChanged.connect(self._on_callout_drop_armed_changed)
        self._preview_panel.addTextRequested.connect(self._on_add_text_requested)
        self._preview_panel.trackPickRequested.connect(self._on_track_pick_requested)
        self._preview_panel.trackPickArmedChanged.connect(self._on_track_pick_armed_changed)
        self._preview_panel.liveTransformChanged.connect(self._on_preview_live_transform_changed)
        self._preview_panel.transformDragCommitted.connect(self._on_timeline_project_mutated)

        self._timeline.playheadChanged.connect(self._on_timeline_playhead_changed)
        self._timeline.selectionChanged.connect(self._on_selection_changed)
        self._timeline.calloutSelectionChanged.connect(self._on_callout_selection_changed)
        self._timeline.projectMutated.connect(self._on_timeline_project_mutated)
        self._timeline.liveRefreshRequested.connect(self._on_live_refresh)
        self._timeline.beatSyncRequested.connect(self._on_timeline_beat_sync_requested)
        self._timeline.clearBeatsRequested.connect(self._on_clear_beats_requested)
        self._timeline.statusMessage.connect(self.statusBar().showMessage)

        self._inspector.clipEdited.connect(self._on_inspector_clip_edited)
        self._inspector.cutoutGenerated.connect(self._on_inspector_cutout_generated)
        self._inspector.calloutEdited.connect(self._on_inspector_callout_edited)
        self._inspector.calloutDeleteRequested.connect(self._timeline.delete_callout_by_id)
        self._inspector.trackPickToggled.connect(self._on_track_pick_toggled)
        self._inspector.autoTrackHandRequested.connect(self._on_auto_track_hand_requested)
        self._inspector.trackCompleted.connect(self._on_inspector_track_completed)
        self._inspector.clearTrackPinsRequested.connect(self._on_inspector_clear_track_pins)
        self._inspector.beatsDetected.connect(self._on_inspector_beats_detected)
        self._inspector.clearBeatsRequested.connect(self._on_clear_beats_requested)
        self._inspector.beatBusyChanged.connect(self._timeline.set_beat_sync_busy)
        self._inspector.playheadJumpRequested.connect(self._on_inspector_playhead_jump)
        self._inspector.retimedProxyReady.connect(self._preview_panel.register_retimed_proxy)
        self._inspector.statusMessage.connect(self.statusBar().showMessage)

    def _focused_editable_widget(self) -> QWidget | None:
        focus = QApplication.focusWidget() or self.focusWidget()
        if isinstance(focus, (QAbstractSpinBox, QLineEdit, QTextEdit, QPlainTextEdit)):
            return focus
        return None

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.KeyPress
            and self.isActiveWindow()
            and self._focused_editable_widget() is None
        ):
            key = event.key()  # type: ignore[attr-defined]
            mods = event.modifiers()  # type: ignore[attr-defined]
            if mods == Qt.KeyboardModifier.ControlModifier:
                if key == Qt.Key.Key_C:
                    self._timeline.copy_selected()
                    return True
                if key == Qt.Key.Key_V:
                    self._timeline.paste_copied()
                    return True
                if key == Qt.Key.Key_D:
                    self._timeline.duplicate_selected()
                    return True
            if mods == Qt.KeyboardModifier.NoModifier:
                if key == Qt.Key.Key_Space:
                    self._preview_panel.toggle_play()
                    return True
                if key == Qt.Key.Key_Left:
                    self._preview_panel.step_frames(-1)
                    return True
                if key == Qt.Key.Key_Right:
                    self._preview_panel.step_frames(1)
                    return True
                if key == Qt.Key.Key_S:
                    self._timeline.split_selected_at_playhead()
                    return True
                if key == Qt.Key.Key_K:
                    self._timeline.add_animation_pin_at_playhead()
                    return True
                if key == Qt.Key.Key_P:
                    self._preview_panel.toggle_callout_drop_armed()
                    return True
                if key == Qt.Key.Key_T:
                    self._on_add_text_requested()
                    return True
                if key == Qt.Key.Key_Escape and self._preview_panel.is_track_pick_armed:
                    self._preview_panel.set_track_pick_armed(False)
                    self.statusBar().showMessage("Smart tracking cancelled")
                    return True
                if key == Qt.Key.Key_Escape and self._preview_panel.is_callout_drop_armed:
                    self._preview_panel.set_callout_drop_armed(False)
                    return True
                if key == Qt.Key.Key_M:
                    self._timeline.add_marker_at_playhead()
                    return True
                if key == Qt.Key.Key_BracketLeft:
                    self._timeline.jump_to_adjacent_marker(-1)
                    return True
                if key == Qt.Key.Key_BracketRight:
                    self._timeline.jump_to_adjacent_marker(1)
                    return True
                if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                    self._timeline.delete_selected()
                    return True
        return super().eventFilter(watched, event)

    def _on_edit_copy_triggered(self) -> None:
        focus = self._focused_editable_widget()
        if isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit)):
            focus.copy()
            return
        if isinstance(focus, QAbstractSpinBox):
            le = focus.lineEdit()
            if le is not None:
                le.copy()
            return
        self._timeline.copy_selected()

    def _on_edit_paste_triggered(self) -> None:
        focus = self._focused_editable_widget()
        if isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit)):
            focus.paste()
            return
        if isinstance(focus, QAbstractSpinBox):
            le = focus.lineEdit()
            if le is not None:
                le.paste()
            return
        self._timeline.paste_copied()

    def _on_edit_duplicate_triggered(self) -> None:
        if self._focused_editable_widget() is not None:
            return
        self._timeline.duplicate_selected()

    def _update_window_title(self) -> None:
        suffix = f" — {self._project_path.name}" if self._project_path else ""
        self.setWindowTitle(f"LayerCut — {self._project.name}{suffix}")

    def _current_selection_id(self) -> str | None:
        return self._timeline.selected_callout_id or self._timeline.selected_clip_id

    def _sync_all_views(
        self,
        *,
        select_clip_id: str | None = None,
        select_callout_id: str | None = None,
    ) -> None:
        catalog = self._media_bin.media_catalog
        self._timeline.set_project(self._project, catalog)
        if select_callout_id is not None:
            self._timeline.select_callout(select_callout_id)
        else:
            self._timeline.select_clip(select_clip_id)
        self._preview_panel.set_project(self._project, catalog)
        if self._timeline.selected_callout_id is not None:
            self._preview_panel.set_selected_callout(self._timeline.selected_callout_id)
        else:
            self._preview_panel.set_selected_clip(self._timeline.selected_clip_id)
        self._refresh_inspector()
        self._update_window_title()

    def _apply_snapshot(self, project_dict: dict[str, Any], selected_id: str | None) -> None:
        self._project = ensure_standard_tracks(Project.from_dict(project_dict))
        if selected_id is not None and find_callout(self._project, selected_id) is not None:
            self._sync_all_views(select_clip_id=None, select_callout_id=selected_id)
        else:
            self._sync_all_views(select_clip_id=selected_id, select_callout_id=None)

    def _refresh_inspector(self) -> None:
        playhead_sec = self._preview_panel.playhead_seconds
        sel_callout = self._timeline.selected_callout_id
        if sel_callout is not None:
            callout = find_callout(self._project, sel_callout)
            if callout is not None:
                self._inspector.set_callout(self._project, callout, playhead_sec=playhead_sec)
                return

        sel = self._timeline.selected_clip_id
        if sel is None:
            self._inspector.set_clip(self._project, None, None, playhead_sec=playhead_sec)
            return
        found = find_clip_and_track(self._project, sel)
        if found is None:
            self._inspector.set_clip(self._project, None, None, playhead_sec=playhead_sec)
            return
        track, clip = found
        info = self._media_bin.lookup(clip.source_path)
        self._inspector.set_clip(self._project, track, clip, info, playhead_sec=playhead_sec)

    def _on_media_catalog_updated(self) -> None:
        catalog = self._media_bin.media_catalog
        self._timeline.set_media_catalog(catalog)
        self._preview_panel.set_media_catalog(catalog)
        self._refresh_inspector()
        self._timeline._canvas.update()

    def _on_media_proxy_ready(self, source_path: str, proxy_path: str) -> None:
        self._preview_panel.register_proxy(source_path, proxy_path)

    def _on_use_proxies_toggled(self, checked: bool) -> None:
        flag = bool(checked)
        self._media_bin.set_proxies_enabled(flag)
        self._preview_panel.set_use_proxies(flag)
        self.statusBar().showMessage(
            "Fast editing proxies enabled"
            if flag
            else "Fast editing proxies disabled (decoding original source media)"
        )

    def _on_preview_playhead_changed(self, seconds: float) -> None:
        self._timeline.set_playhead(seconds, emit_signal=False)
        self._inspector.set_playhead(seconds)

    def _on_timeline_playhead_changed(self, seconds: float) -> None:
        self._preview_panel.pause()
        self._preview_panel.set_playhead(seconds, emit_signal=False)
        self._inspector.set_playhead(seconds)

    def _on_inspector_playhead_jump(self, seconds: float) -> None:
        self._preview_panel.pause()
        self._timeline.set_playhead(seconds, emit_signal=False)
        self._preview_panel.set_playhead(seconds, emit_signal=False)
        self._inspector.set_playhead(seconds)

    def _on_selection_changed(self, clip_id: object) -> None:
        if self._preview_panel.is_track_pick_armed:
            self._preview_panel.set_track_pick_armed(False)
        sel = clip_id if isinstance(clip_id, str) else None
        if sel is not None or self._timeline.selected_callout_id is None:
            self._preview_panel.set_selected_clip(sel)
        self._refresh_inspector()

    def _on_callout_selection_changed(self, callout_id: object) -> None:
        if self._preview_panel.is_track_pick_armed:
            self._preview_panel.set_track_pick_armed(False)
        sel = callout_id if isinstance(callout_id, str) else None
        self._preview_panel.set_selected_callout(sel)
        self._refresh_inspector()

    def _on_preview_clip_selected(self, clip_id: object) -> None:
        sel = clip_id if isinstance(clip_id, str) else None
        self._timeline.select_clip(sel)
        self._preview_panel.set_selected_clip(self._timeline.selected_clip_id)

    def _on_preview_callout_selected(self, callout_id: object) -> None:
        sel = callout_id if isinstance(callout_id, str) else None
        self._timeline.select_callout(sel)
        self._preview_panel.set_selected_callout(self._timeline.selected_callout_id)

    def _on_callout_drop_armed_changed(self, armed: bool) -> None:
        if armed:
            self.statusBar().showMessage("Click anywhere on the video frame to drop a Callout Pin (Esc to cancel)")
        else:
            self.statusBar().showMessage("Ready")

    def _on_track_pick_toggled(self, armed: bool) -> None:
        if armed:
            self._preview_panel.pause()
            prompt = (
                "Click on the target hand — Esc to cancel"
                if self._inspector.current_tracker_mode is TrackerMode.HAND_LANDMARK
                else "Click or drag a box around the moving subject — Esc to cancel"
            )
            self._preview_panel.set_track_pick_armed(True, prompt=prompt)
        else:
            self._preview_panel.set_track_pick_armed(False)

    def _on_track_pick_armed_changed(self, armed: bool) -> None:
        self._inspector.set_track_pick_checked(armed)
        if armed:
            msg = (
                "Click on the target hand on the video — Esc to cancel"
                if self._inspector.current_tracker_mode is TrackerMode.HAND_LANDMARK
                else "Click or drag a box around the moving subject on the video — Esc to cancel"
            )
            self.statusBar().showMessage(msg)
        else:
            self.statusBar().showMessage("Ready")

    def _on_auto_track_hand_requested(self) -> None:
        """Auto-track the topmost visible underlying video clip without pausing live playback."""
        playhead = self._preview_panel.playhead_seconds
        sel_callout = self._timeline.selected_callout_id
        sel_clip = self._timeline.selected_clip_id

        target_kind: str | None = None
        target_id: str | None = None
        t_start = 0.0
        t_end = 0.0
        exclude_clip_id: str | None = None
        below_track_id: str | None = None

        if sel_callout is not None:
            callout = find_callout(self._project, sel_callout)
            if callout is not None:
                target_kind = "callout"
                target_id = sel_callout
                t_start = callout.timeline_start
                t_end = callout.timeline_end
        elif sel_clip is not None:
            found = find_clip_and_track(self._project, sel_clip)
            if found is not None and found[0].kind is TrackKind.VIDEO:
                target_kind = "clip"
                target_id = sel_clip
                t_start = found[1].timeline_start
                t_end = found[1].timeline_end
                exclude_clip_id = sel_clip
                below_track_id = found[0].id

        if target_kind is None or target_id is None:
            self.statusBar().showMessage("Select an overlay clip (V2–V4) or Callout Pin before tracking")
            return

        video_tracks = [t for t in self._project.tracks if t.kind is TrackKind.VIDEO and t.visible]
        if below_track_id is not None:
            all_video = [t for t in self._project.tracks if t.kind is TrackKind.VIDEO]
            below_cap = next((idx for idx, tr in enumerate(all_video) if tr.id == below_track_id), None)
            if below_cap is not None:
                video_tracks = [tr for tr in video_tracks if all_video.index(tr) < below_cap]

        ref_pair: tuple[Any, Clip] | None = None
        anchor_t = playhead
        for track in reversed(video_tracks):
            for clip in sorted(track.clips, key=lambda c: (c.timeline_start, c.id), reverse=True):
                if exclude_clip_id is not None and clip.id == exclude_clip_id:
                    continue
                if is_clip_active_at_time(clip, playhead, track.clips) and evaluate_clip_opacity(clip, playhead) > 0.0:
                    ref_pair = (track, clip)
                    anchor_t = min(clip.timeline_end, max(clip.timeline_start, playhead))
                    break
            if ref_pair is not None:
                break

        if ref_pair is None:
            for track in reversed(video_tracks):
                for clip in sorted(track.clips, key=lambda c: (c.timeline_start, c.id), reverse=True):
                    if exclude_clip_id is not None and clip.id == exclude_clip_id:
                        continue
                    ov_start = max(t_start, clip.timeline_start)
                    ov_end = min(t_end, clip.timeline_end)
                    if ov_end > ov_start + 1e-4:
                        ref_pair = (track, clip)
                        anchor_t = min(ov_end, max(ov_start, playhead))
                        break
                if ref_pair is not None:
                    break

        if ref_pair is None:
            msg = "No active background video clip underneath to track."
            self._inspector.show_track_error(target_id, msg)
            self.statusBar().showMessage(msg)
            return

        ref_track, ref_clip = ref_pair
        cw, ch = self._project.resolution.dimensions
        selection = TrackSelection(
            anchor_time=anchor_t,
            canvas_x=cw * 0.5,
            canvas_y=ch * 0.5,
            has_pick_point=False,
        )
        ref_info = self._media_bin.lookup(ref_clip.source_path)
        started = self._inspector.start_object_tracking(
            target_kind=target_kind,
            target_id=target_id,
            ref_clip=ref_clip,
            selection=selection,
            canvas_size=(cw, ch),
            media_info=ref_info,
        )
        if started:
            self.statusBar().showMessage(
                f"Tracking hand on {ref_track.name} ({Path(ref_clip.source_path).name})..."
            )

    def _on_track_pick_requested(
        self,
        cx: float,
        cy: float,
        box_w: float,
        box_h: float,
    ) -> None:
        self._preview_panel.pause()
        playhead = self._preview_panel.playhead_seconds

        sel_callout = self._timeline.selected_callout_id
        sel_clip = self._timeline.selected_clip_id
        target_kind: str | None = None
        target_id: str | None = None
        exclude_clip_id: str | None = None
        below_track_id: str | None = None

        if sel_callout is not None and find_callout(self._project, sel_callout) is not None:
            target_kind = "callout"
            target_id = sel_callout
        elif sel_clip is not None:
            found = find_clip_and_track(self._project, sel_clip)
            if found is not None and found[0].kind is TrackKind.VIDEO:
                target_kind = "clip"
                target_id = sel_clip
                exclude_clip_id = sel_clip
                below_track_id = found[0].id

        if target_kind is None or target_id is None:
            self._preview_panel.set_track_pick_armed(False)
            self.statusBar().showMessage("Select an overlay clip (V2–V4) or Callout Pin before tracking")
            return

        media_dims = {
            k: (int(info.width), int(info.height))
            for k, info in self._media_bin.media_catalog.items()
            if info.width > 0 and info.height > 0
        }
        hit = hit_test_layers(
            cx,
            cy,
            self._project,
            playhead,
            media_dims,
            exclude_clip_id=exclude_clip_id,
            below_track_id=below_track_id,
        )
        self._preview_panel.set_track_pick_armed(False)

        # Safeguard #3: Clear empty-canvas feedback when no reference clip lies under the pick.
        if hit is None:
            self.statusBar().showMessage(
                "No active background video clip under that point at current playhead — "
                "move over a visible reference clip and try again"
            )
            return

        ref_track, ref_clip, _rect = hit
        selection = TrackSelection(
            anchor_time=playhead,
            canvas_x=cx,
            canvas_y=cy,
            canvas_box_w=box_w,
            canvas_box_h=box_h,
        )
        ref_info = self._media_bin.lookup(ref_clip.source_path)
        started = self._inspector.start_object_tracking(
            target_kind=target_kind,
            target_id=target_id,
            ref_clip=ref_clip,
            selection=selection,
            canvas_size=self._project.resolution.dimensions,
            media_info=ref_info,
        )
        if started:
            self.statusBar().showMessage(
                f"Tracking subject on {ref_track.name} ({Path(ref_clip.source_path).name})..."
            )

    def _on_inspector_track_completed(
        self,
        target_kind: str,
        target_id: str,
        samples: list[Any],
        anchor_time: float,
        track_scale: bool,
    ) -> None:
        """Apply smoothed + RDP-simplified tracked keyframes strictly by target ID."""
        if not samples:
            self.statusBar().showMessage("Object tracking returned no samples")
            return

        before_dict = self._project.to_dict()
        before_sel = self._current_selection_id()
        if target_kind == "callout":
            callout = find_callout(self._project, target_id)
            if callout is None:
                return
            kfs = apply_tracked_path_to_callout(
                callout,
                samples,
                anchor_time=anchor_time,
                track_scale=track_scale,
                clear_existing=True,
                project=self._project,
            )
            desc = "Smart track callout"
            label = callout.text or "Callout"
        elif target_kind == "clip":
            found = find_clip_and_track(self._project, target_id)
            if found is None:
                return
            _track, clip = found
            kfs = apply_tracked_path_to_clip(
                clip,
                samples,
                anchor_time=anchor_time,
                track_scale=track_scale,
                clear_existing=True,
            )
            desc = "Smart track clip"
            label = Path(clip.source_path).name
        else:
            return

        after_dict = self._project.to_dict()
        after_sel = before_sel
        self._undo_stack.push(
            ProjectSnapshotCommand(
                self._apply_snapshot,
                before_dict,
                after_dict,
                before_sel,
                after_sel,
                desc,
                already_applied=True,
            )
        )
        self._refresh_inspector()
        self._timeline._canvas.update()
        self._preview_panel.overlay.update()
        self._preview_panel.notify_project_edited()
        self._preview_panel.request_refresh()
        self.statusBar().showMessage(f"Tracked {label}: {len(kfs)} motion pins applied")

    def _on_inspector_clear_track_pins(self, target_kind: str, target_id: str) -> None:
        before_dict = self._project.to_dict()
        before_sel = self._current_selection_id()
        playhead = self._preview_panel.playhead_seconds
        if target_kind == "callout":
            callout = find_callout(self._project, target_id)
            if callout is None or not clear_callout_keyframes(callout, playhead):
                return
            desc = "Clear callout track pins"
        elif target_kind == "clip":
            found = find_clip_and_track(self._project, target_id)
            if found is None or not clear_clip_keyframes(found[1], playhead):
                return
            desc = "Clear clip track pins"
        else:
            return

        after_dict = self._project.to_dict()
        self._undo_stack.push(
            ProjectSnapshotCommand(
                self._apply_snapshot,
                before_dict,
                after_dict,
                before_sel,
                before_sel,
                desc,
                already_applied=True,
            )
        )
        self._refresh_inspector()
        self._timeline._canvas.update()
        self._preview_panel.overlay.update()
        self._preview_panel.notify_project_edited()
        self._preview_panel.request_refresh()
        self.statusBar().showMessage("Cleared track pins")

    def _is_audio_bearing_clip(self, track_kind: TrackKind, clip: Clip) -> bool:
        info = self._media_bin.lookup(clip.source_path)
        is_image = (
            info.is_image
            if info is not None
            else (Path(clip.source_path).suffix.lower() in IMAGE_EXTENSIONS)
        )
        if is_image:
            return False
        return track_kind is TrackKind.AUDIO or clip.has_audio

    def _find_beat_target_clip(self) -> Clip | None:
        sel = self._timeline.selected_clip_id
        if sel is not None:
            found = find_clip_and_track(self._project, sel)
            if found is not None and self._is_audio_bearing_clip(found[0].kind, found[1]):
                return found[1]

        playhead = self._preview_panel.playhead_seconds
        audio_tracks = [t for t in self._project.tracks if t.kind is TrackKind.AUDIO]
        for track in audio_tracks:
            if track.muted:
                continue
            for clip in track.clips:
                if is_clip_active_at_time(clip, playhead, track.clips):
                    return clip
        for track in audio_tracks:
            if not track.muted and track.clips:
                return track.clips[0]

        video_tracks = [t for t in self._project.tracks if t.kind is TrackKind.VIDEO]
        for track in reversed(video_tracks):
            if not track.visible or track.muted:
                continue
            for clip in track.clips:
                if self._is_audio_bearing_clip(track.kind, clip) and is_clip_active_at_time(
                    clip, playhead, track.clips
                ):
                    return clip
        for track in reversed(video_tracks):
            for clip in track.clips:
                if self._is_audio_bearing_clip(track.kind, clip):
                    return clip
        return None

    def _on_timeline_beat_sync_requested(self) -> None:
        if self._inspector.is_beat_detect_running:
            return
        target = self._find_beat_target_clip()
        if target is None:
            self.statusBar().showMessage("Add or select an audio/video clip with audio to detect beats")
            return
        self._timeline.select_clip(target.id)
        if self._inspector.start_beat_detection(target):
            self.statusBar().showMessage(f"Detecting beats in {Path(target.source_path).name}...")

    def _on_inspector_beats_detected(
        self,
        _clip_id: str,
        beat_times: list[Any],
        bpm: float,
    ) -> None:
        times = [float(t) for t in beat_times]
        before_dict = self._project.to_dict()
        created = replace_beat_markers(self._project, times)
        after_dict = self._project.to_dict()
        sel = self._current_selection_id()
        if after_dict != before_dict:
            self._undo_stack.push(
                ProjectSnapshotCommand(
                    self._apply_snapshot,
                    before_dict,
                    after_dict,
                    sel,
                    sel,
                    "Detect audio beats",
                    already_applied=True,
                )
            )
        self._timeline.sync_zoom_and_scroll()
        self._refresh_inspector()
        self._preview_panel.notify_project_edited()
        if created:
            self.statusBar().showMessage(f"Detected {len(created)} beats ({bpm:.1f} BPM)")
        else:
            self.statusBar().showMessage("No rhythmic beats detected in clip audio")

    def _on_clear_beats_requested(self) -> None:
        before_dict = self._project.to_dict()
        removed = clear_beat_markers(self._project)
        if removed <= 0:
            self._refresh_inspector()
            return
        after_dict = self._project.to_dict()
        sel = self._current_selection_id()
        self._undo_stack.push(
            ProjectSnapshotCommand(
                self._apply_snapshot,
                before_dict,
                after_dict,
                sel,
                sel,
                "Clear beat markers",
                already_applied=True,
            )
        )
        self._timeline.sync_zoom_and_scroll()
        self._refresh_inspector()
        self._preview_panel.notify_project_edited()
        self.statusBar().showMessage(f"Cleared {removed} beat markers")

    def _on_callout_drop_requested(self, offset_x: float, offset_y: float) -> None:
        before = self._project.to_dict()
        before_sel = self._current_selection_id()
        created = add_callout(
            self._project,
            text="Pin Label",
            timeline_start=self._preview_panel.playhead_seconds,
            duration=3.0,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        after = self._project.to_dict()
        self._preview_panel.set_callout_drop_armed(False)
        self._timeline.sync_zoom_and_scroll()
        self._timeline.select_callout(created.id)
        self._preview_panel.set_selected_callout(created.id)
        self._undo_stack.push(
            ProjectSnapshotCommand(
                self._apply_snapshot,
                before,
                after,
                before_sel,
                created.id,
                "Drop callout pin",
                already_applied=True,
            )
        )
        self._refresh_inspector()
        self._inspector.focus_callout_text()
        self._preview_panel.request_refresh()
        self.statusBar().showMessage("Dropped Callout Pin — type label in Inspector or drag to adjust")

    def _on_add_text_requested(self) -> None:
        before = self._project.to_dict()
        before_sel = self._current_selection_id()
        self._preview_panel.set_callout_drop_armed(False)
        self._preview_panel.set_track_pick_armed(False)
        created = add_callout(
            self._project,
            text="Your Text",
            timeline_start=self._preview_panel.playhead_seconds,
            duration=3.0,
            offset_x=0.0,
            offset_y=0.0,
            style=CalloutStyle.TEXT_OUTLINE,
            color="#22d3ee",
            text_color="#ffffff",
            font_size=56,
            font_family="Segoe UI",
            bold=True,
            italic=False,
            align=TextAlign.CENTER,
            stroke_color="#000000",
            stroke_width=6,
            shadow_enabled=True,
        )
        after = self._project.to_dict()
        self._timeline.sync_zoom_and_scroll()
        self._timeline.select_callout(created.id)
        self._preview_panel.set_selected_callout(created.id)
        self._undo_stack.push(
            ProjectSnapshotCommand(
                self._apply_snapshot,
                before,
                after,
                before_sel,
                created.id,
                "Add text overlay",
                already_applied=True,
            )
        )
        self._refresh_inspector()
        self._inspector.focus_callout_text()
        self._preview_panel.notify_project_edited()
        self._preview_panel.request_refresh()
        self.statusBar().showMessage("Added text overlay — start typing (Enter = new line)")

    def _on_preview_live_transform_changed(self) -> None:
        self._inspector.sync_live_transform_readout()
        self._timeline._canvas.update()
        self._preview_panel.notify_project_edited()
        self._preview_panel.refresh_live_transforms()

    def _on_live_refresh(self) -> None:
        self._refresh_inspector()
        self._preview_panel.overlay.update()
        self._preview_panel.notify_project_edited()
        self._preview_panel.request_refresh()

    def _on_timeline_project_mutated(
        self,
        before_dict: dict[str, Any],
        after_dict: dict[str, Any],
        before_sel: object,
        after_sel: object,
        description: str,
    ) -> None:
        cmd = ProjectSnapshotCommand(
            self._apply_snapshot,
            before_dict,
            after_dict,
            before_sel if isinstance(before_sel, str) else None,
            after_sel if isinstance(after_sel, str) else None,
            description,
            already_applied=True,
        )
        self._undo_stack.push(cmd)
        self._refresh_inspector()
        self._timeline._canvas.update()
        self._preview_panel.overlay.update()
        self._preview_panel.notify_project_edited()
        self._preview_panel.request_refresh()

    def _on_inspector_clip_edited(
        self,
        before_dict: dict[str, Any],
        merge_key: str,
        description: str,
    ) -> None:
        after_dict = self._project.to_dict()
        sel = self._timeline.selected_clip_id
        cmd = ProjectSnapshotCommand(
            self._apply_snapshot,
            before_dict,
            after_dict,
            sel,
            sel,
            description,
            already_applied=True,
            merge_key=merge_key if merge_key else None,
        )
        self._undo_stack.push(cmd)
        self._timeline.sync_zoom_and_scroll()
        self._preview_panel.overlay.update()
        self._preview_panel.notify_project_edited()
        self._preview_panel.request_refresh()

    def _on_inspector_cutout_generated(
        self,
        clip_id: str,
        source_path: str,
        matte_path: str,
        provider_label: str,
        mode_str: str = "body",
    ) -> None:
        """Apply a finished background matte onto its exact target clip_id safely."""
        found = find_clip_and_track(self._project, clip_id)
        if found is None:
            return
        _track, clip = found
        try:
            same_source = Path(clip.source_path).resolve() == Path(source_path).resolve()
        except OSError:
            same_source = clip.source_path == source_path
        if not same_source:
            return

        before_dict = self._project.to_dict()
        clip.cutout.mode = CutoutMode(mode_str)
        clip.cutout.matte_path = str(matte_path)
        clip.cutout.enabled = True
        after_dict = self._project.to_dict()
        sel = self._current_selection_id()
        cmd = ProjectSnapshotCommand(
            self._apply_snapshot,
            before_dict,
            after_dict,
            sel,
            sel,
            "Generate AI Cutout",
            already_applied=True,
        )
        self._undo_stack.push(cmd)
        self._refresh_inspector()
        self._preview_panel.overlay.update()
        self._preview_panel.request_refresh()
        self.statusBar().showMessage(
            f"AI Cutout ready ({provider_label}): {Path(clip.source_path).name}"
        )

    def _on_inspector_callout_edited(
        self,
        before_dict: dict[str, Any],
        merge_key: str,
        description: str,
    ) -> None:
        after_dict = self._project.to_dict()
        sel = self._timeline.selected_callout_id
        cmd = ProjectSnapshotCommand(
            self._apply_snapshot,
            before_dict,
            after_dict,
            sel,
            sel,
            description,
            already_applied=True,
            merge_key=merge_key if merge_key else None,
        )
        self._undo_stack.push(cmd)
        self._timeline.sync_zoom_and_scroll()
        self._preview_panel.overlay.update()
        self._preview_panel.notify_project_edited()
        self._preview_panel.request_refresh()

    def _on_preset_changed(self, preset: object, fps: int) -> None:
        if not isinstance(preset, ResolutionPreset):
            return
        if self._project.resolution is preset and self._project.fps == fps:
            return
        before = self._project.to_dict()
        self._project.resolution = preset
        self._project.fps = int(fps)
        after = self._project.to_dict()
        sel = self._current_selection_id()
        self._undo_stack.push(
            ProjectSnapshotCommand(
                self._apply_snapshot,
                before,
                after,
                sel,
                sel,
                f"Set canvas {preset.value} {fps}fps",
                already_applied=True,
            )
        )
        self._preview_panel.set_project(self._project, self._media_bin.media_catalog)
        self._refresh_inspector()

    def new_project(self) -> None:
        self._preview_panel.pause()
        self._project = create_default_project()
        self._project_path = None
        self._undo_stack.clear()
        self._media_bin.clear_media()
        self._preview_panel.set_playhead(0.0, emit_signal=False)
        self._timeline.set_playhead(0.0, emit_signal=False)
        self._inspector.set_playhead(0.0)
        self._sync_all_views(select_clip_id=None)
        self.statusBar().showMessage("Created new project")

    def load_project_file(self, path: str | Path) -> None:
        """Open a .lcut.json project and probe referenced media durations off-thread."""
        target = Path(path)
        loaded = ensure_standard_tracks(Project.load_json(target))
        self._preview_panel.pause()
        self._project = loaded
        self._project_path = target
        self._undo_stack.clear()
        self._media_bin.clear_media()

        referenced: list[Path] = []
        seen: set[str] = set()
        for track in self._project.tracks:
            for clip in track.clips:
                if clip.source_path not in seen:
                    seen.add(clip.source_path)
                    p = Path(clip.source_path)
                    if not p.is_absolute():
                        p = (target.parent / p).resolve()
                        clip.source_path = str(p)
                    if p.is_file():
                        referenced.append(p)
                if clip.cutout.matte_path:
                    mp = Path(clip.cutout.matte_path)
                    if not mp.is_absolute():
                        clip.cutout.matte_path = str((target.parent / mp).resolve())

        if referenced:
            self._media_bin.probe_paths_silently(referenced)

        self._preview_panel.set_playhead(0.0, emit_signal=False)
        self._timeline.set_playhead(0.0, emit_signal=False)
        self._inspector.set_playhead(0.0)
        self._sync_all_views(select_clip_id=None)
        self.statusBar().showMessage(f"Opened {target.name}")

    def load_demo_result(
        self,
        project: Project,
        media_items: list[MediaInfo],
        temp_dir: Path | None = None,
    ) -> None:
        """Populate editor state with a synthesized demo project and media items."""
        if temp_dir is not None:
            self._temp_demo_dirs.append(temp_dir)
        self._preview_panel.pause()
        self._project = ensure_standard_tracks(project)
        self._project_path = None
        self._undo_stack.clear()
        self._media_bin.clear_media()
        for info in media_items:
            self._media_bin.add_media_info(info)

        first_top_clip = (
            self._project.tracks[1].clips[0].id
            if len(self._project.tracks) > 1 and self._project.tracks[1].clips
            else None
        )
        self._preview_panel.set_playhead(0.0, emit_signal=False)
        self._timeline.set_playhead(0.0, emit_signal=False)
        self._inspector.set_playhead(0.0)
        self._sync_all_views(select_clip_id=first_top_clip)
        self.statusBar().showMessage("Loaded 2-layer Screen Blend demo project")

    def start_demo_load(self) -> None:
        """Synthesize demo clips off the UI thread and load the demo project."""
        if self._demo_worker is not None and self._demo_worker.isRunning():
            return
        self.statusBar().showMessage("Synthesizing 2-layer demo clips via FFmpeg...")
        self._demo_worker = DemoSynthesisWorker(self)
        self._demo_worker.demoReady.connect(self._on_demo_ready)
        self._demo_worker.demoFailed.connect(self._on_demo_failed)
        self._demo_worker.start()

    def _on_demo_ready(self, project: Project, media_list: list[MediaInfo], temp_dir: Path) -> None:
        self._demo_worker = None
        self.load_demo_result(project, media_list, temp_dir)

    def _on_demo_failed(self, detail: str) -> None:
        self._demo_worker = None
        self.statusBar().showMessage("Demo synthesis failed")
        QMessageBox.critical(self, "Demo Synthesis Failed", detail)

    def _on_open_clicked(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Open LayerCut Project",
            "",
            "LayerCut Project (*.lcut.json *.json);;All Files (*)",
        )
        if not chosen:
            return
        try:
            self.load_project_file(chosen)
        except Exception as exc:
            QMessageBox.critical(self, "Open Project Failed", str(exc))

    def _on_save_clicked(self) -> None:
        if self._project_path is None:
            self._on_save_as_clicked()
            return
        self._save_to_path(self._project_path)

    def _on_save_as_clicked(self) -> None:
        default_name = f"{self._project.name.strip().replace(' ', '_') or 'project'}.lcut.json"
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Save LayerCut Project",
            default_name,
            "LayerCut Project (*.lcut.json);;JSON Files (*.json)",
        )
        if not chosen:
            return
        if not chosen.endswith(".lcut.json") and not chosen.endswith(".json"):
            chosen += ".lcut.json"
        self._save_to_path(Path(chosen))

    def _save_to_path(self, target: Path) -> None:
        try:
            self._project.save_json(target)
        except Exception as exc:
            QMessageBox.critical(self, "Save Project Failed", str(exc))
            return
        self._project_path = target
        self._update_window_title()
        self.statusBar().showMessage(f"Saved {target.name}")

    def open_export_dialog(self) -> None:
        if self._project.duration <= 0.0:
            QMessageBox.information(
                self,
                "Export MP4",
                "Add at least one clip to the timeline before exporting.",
            )
            return
        self._preview_panel.pause()
        dlg = ExportDialog(self._project, self)
        dlg.exec()

    def closeEvent(self, event: Any) -> None:
        if (
            self._minimize_to_tray
            and not self._force_quit
            and self._tray_icon is not None
            and self._tray_icon.isVisible()
        ):
            self._preview_panel.pause()
            self.hide()
            if not self._tray_notice_shown:
                self._tray_notice_shown = True
                hint = (
                    f"Press {self._hotkey_label} to show the editor."
                    if self._hotkey_registered
                    else "Click the tray icon to show the editor."
                )
                self._tray_icon.showMessage(
                    "LayerCut is still running",
                    f"Minimized to the system tray. {hint}",
                    QSystemTrayIcon.MessageIcon.Information,
                    3500,
                )
            event.ignore()
            return

        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)

        self.cleanup_desktop_integration()

        if self._demo_worker is not None and self._demo_worker.isRunning():
            self._demo_worker.wait(5000)
        self._inspector.shutdown()
        self._preview_panel.shutdown()
        self._timeline.shutdown()
        self._media_bin.shutdown()

        for d in self._temp_demo_dirs:
            shutil.rmtree(d, ignore_errors=True)
        self._temp_demo_dirs.clear()

        super().closeEvent(event)
