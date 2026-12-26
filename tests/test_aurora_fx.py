"""Smoke tests for the animated aurora backdrop, click ripples, and hover-glow transitions."""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QPushButton

from layercut.main import configure_default_surface_format
from layercut.ui.aurora import GLASS_STYLESHEET, install_aurora_fx
from layercut.ui.main_window import MainWindow
from layercut.ui.theme import DARK_STYLESHEET


def _get_app() -> QApplication:
    configure_default_surface_format()
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    if DARK_STYLESHEET not in app.styleSheet():
        app.setStyleSheet(DARK_STYLESHEET)
    return app


def _pump(app: QApplication, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _rgb(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h, bpl = conv.width(), conv.height(), conv.bytesPerLine()
    raw = np.frombuffer(conv.constBits(), dtype=np.uint8, count=h * bpl)
    return raw.reshape(h, bpl)[:, : w * 4].reshape(h, w, 4)[..., :3].astype(np.float32)


def test_aurora_backdrop_animates_ripples_and_hover_glow() -> None:
    app = _get_app()
    original_sheet = app.styleSheet()
    win = MainWindow()
    try:
        win.resize(1100, 720)
        win.show()
        fx = install_aurora_fx(win, intro=False)
        assert GLASS_STYLESHEET in app.styleSheet()
        _pump(app, 0.1)

        # Backdrop fills the window, sits behind central widget, overlay above everything.
        assert fx.backdrop.geometry() == win.rect()
        assert fx.overlay.geometry() == win.rect()
        children = win.children()
        assert children.index(fx.backdrop) < children.index(win.centralWidget())
        assert children.index(fx.overlay) > children.index(win.centralWidget())

        # Aurora renders colorful, non-flat pixels and changes as the phase advances.
        frame_a = _rgb(fx.backdrop.grab().toImage())
        assert float(np.var(frame_a)) > 5.0
        assert float(np.max(frame_a.max(axis=(0, 1)) - frame_a.min(axis=(0, 1)))) > 10.0
        phase0 = fx.backdrop.phase
        _pump(app, 0.4)
        assert fx.backdrop.phase > phase0
        frame_b = _rgb(fx.backdrop.grab().toImage())
        assert float(np.abs(frame_a - frame_b).mean()) > 0.01

        # Click ripples spawn, animate, and expire cleanly.
        fx.overlay.add_ripple(QPointF(300.0, 300.0))
        assert fx.overlay.ripple_count == 1
        _pump(app, 0.2)
        ripple_img = _rgb(fx.overlay.grab().toImage())
        assert float(ripple_img.max()) > 0.0
        _pump(app, 1.2)
        assert fx.overlay.ripple_count == 0

        # Hover glow: enter creates an effect with blur, leave fades it back out and removes it.
        btn = win.preview_panel._play_btn
        assert isinstance(btn, QPushButton)
        fx._glow_for(btn).enter()
        _pump(app, 0.4)
        effect = btn.graphicsEffect()
        assert effect is not None
        assert effect.blurRadius() > 10.0
        fx._glow_for(btn).leave()
        _pump(app, 0.7)
        assert btn.graphicsEffect() is None

        # Freeze gives deterministic output.
        fx.freeze(11.0)
        one = _rgb(fx.backdrop.grab().toImage())
        _pump(app, 0.15)
        two = _rgb(fx.backdrop.grab().toImage())
        assert float(np.abs(one - two).mean()) < 1e-6

        # Height budget must remain intact with effects installed.
        assert win.minimumSizeHint().height() <= 700
    finally:
        win.close()
        app.processEvents()
        app.setStyleSheet(original_sheet)
