"""LayerCut desktop application entry point and CLI launcher."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from PySide6.QtCore import QTimer
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from layercut.preview.gl_preview import opengl_33_surface_format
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
    app.setApplicationName("LayerCut")
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow()
    window.show()

    if args.demo:
        window.start_demo_load()
    elif args.project:
        window.load_project_file(args.project)

    if args.quit_after_ms and args.quit_after_ms > 0:
        QTimer.singleShot(int(args.quit_after_ms), window.close)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
