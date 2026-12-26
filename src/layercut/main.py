"""LayerCut desktop application entry point and CLI launcher."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from layercut.preview.gl_preview import opengl_33_surface_format
from layercut.ui.aurora import install_aurora_fx
from layercut.ui.desktop_integration import (
    HOTKEY_LABEL,
    GlobalHotkeyManager,
    SingleInstanceBridge,
    build_app_icon,
    notify_existing_instance,
)
from layercut.ui.main_window import MainWindow
from layercut.ui.theme import DARK_STYLESHEET


def configure_default_surface_format() -> None:
    """Configure OpenGL 3.3 Core Profile prior to QApplication instantiation."""
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="layercut", description="LayerCut Multi-Layer Video Editor")
    parser.add_argument(
        "project",
        nargs="?",
        help="Optional path to a .lcut.json project file to open on startup.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Synthesize two 3s clips via FFmpeg and load a 2-layer screen blend demo project.",
    )
    parser.add_argument(
        "--tray",
        action="store_true",
        help="Start hidden in the system tray (used at Windows startup).",
    )
    parser.add_argument(
        "--quit-after-ms",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the LayerCut PySide6 editor."""
    args = parse_args(argv)
    configure_default_surface_format()

    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0]])
    assert isinstance(app, QApplication)
    app.setApplicationName("LayerCut")
    app.setWindowIcon(build_app_icon())
    app.setStyleSheet(DARK_STYLESHEET)

    is_timed_exit = bool(args.quit_after_ms and args.quit_after_ms > 0)
    if not is_timed_exit:
        payload = (
            {"action": "noop"}
            if args.tray
            else {"action": "show", "project": args.project, "demo": bool(args.demo)}
        )
        if notify_existing_instance(payload):
            return 0

    tray_available = QSystemTrayIcon.isSystemTrayAvailable()
    app.setQuitOnLastWindowClosed(not tray_available)

    window = MainWindow(minimize_to_tray=tray_available)
    if os.environ.get("LAYERCUT_FX", "1").strip() != "0":
        # Animated iridescent aurora backdrop, hover glow, click ripples & intro transition.
        install_aurora_fx(window, intro=not is_timed_exit)

    if not is_timed_exit:
        bridge = SingleInstanceBridge(window)
        bridge.start_listening()

        def _on_instance_message(message: dict[str, object]) -> None:
            action = str(message.get("action") or "show")
            if action == "noop":
                return
            window.show_and_activate()
            if message.get("demo"):
                window.start_demo_load()
            elif message.get("project"):
                window.load_project_file(str(message["project"]))

        bridge.activationRequested.connect(_on_instance_message)
        window.add_shutdown_hook(bridge.close)

        hotkey = GlobalHotkeyManager(window)
        hotkey_registered = hotkey.register()
        hotkey.activated.connect(window.show_and_activate, Qt.ConnectionType.QueuedConnection)
        window.add_shutdown_hook(hotkey.unregister)
    else:
        hotkey_registered = False

    if tray_available:
        window.install_tray_icon(
            hotkey_registered=hotkey_registered,
            hotkey_label=HOTKEY_LABEL,
        )
        if not is_timed_exit and not hotkey_registered:
            window.statusBar().showMessage(
                f"Global shortcut {HOTKEY_LABEL} could not be registered (already in use)"
            )

    app.commitDataRequest.connect(lambda _mgr: window.prepare_for_quit())
    app.aboutToQuit.connect(window.cleanup_desktop_integration)

    if not (args.tray and tray_available):
        window.show()

    if args.demo:
        window.start_demo_load()
    elif args.project:
        window.load_project_file(args.project)

    if is_timed_exit:
        QTimer.singleShot(int(args.quit_after_ms), window.quit_application)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
