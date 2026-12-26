"""Animated iridescent aurora backdrop, cursor spotlight, click ripples, and hover-glow transitions.

All visuals are pure QPainter / QGraphicsEffect UI chrome layered *around* the editor:

* ``AuroraBackdrop`` (behind every panel): low-resolution additive radial blobs + a slowly rotating
  conic sheen, upscaled smoothly, with a cursor-following spotlight and an iridescent top edge.
* ``FxOverlay`` (above every panel, mouse-transparent): expanding iridescent click ripples and an
  iris-reveal intro transition.
* ``AuroraFx`` controller: translucent "glass" panel stylesheet, hover glow + press pulse on buttons
  (``QGraphicsDropShadowEffect`` driven by ``QVariantAnimation``), dialog fade-ins, and a View menu.

Performance discipline: the backdrop renders at ~1/6 resolution, ticks at ~22 fps, pauses while the
window is hidden/minimized or while the preview is playing, and never touches the GL preview path.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QConicalGradient,
    QCursor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGraphicsDropShadowEffect,
    QMainWindow,
    QPushButton,
    QToolButton,
    QWidget,
)

BACKDROP_BASE_RGB = (7, 8, 13)
BACKDROP_DOWNSCALE = 6
BACKDROP_TICK_MS = 45
RIPPLE_SECONDS = 0.95
RIPPLE_MAX_RADIUS = 160.0
INTRO_SECONDS = 1.05
MAX_RIPPLES = 12

GLASS_STYLESHEET = """
QMainWindow {
    background-color: #07080d;
}

QMenuBar {
    background-color: rgba(16, 18, 26, 150);
    border-bottom: 1px solid rgba(255, 255, 255, 24);
}

QToolBar {
    background-color: rgba(16, 18, 26, 150);
    border-bottom: 1px solid rgba(255, 255, 255, 24);
}

QStatusBar {
    background-color: rgba(16, 18, 26, 165);
    border-top: 1px solid rgba(255, 255, 255, 24);
}

QSplitter::handle:horizontal {
    width: 8px;
}

QSplitter::handle:vertical {
    height: 8px;
}

QSplitter::handle {
    background-color: transparent;
}

QSplitter::handle:hover {
    background-color: rgba(139, 92, 246, 150);
}

QFrame#panelCard, QWidget#panelCard {
    background-color: rgba(13, 15, 22, 140);
    border: 1px solid rgba(255, 255, 255, 42);
    border-radius: 10px;
}
"""


def _hsv(h: float, s: float, v: float, a: float = 1.0) -> QColor:
    return QColor.fromHsvF(h % 1.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v)), max(0.0, min(1.0, a)))


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


class AuroraBackdrop(QWidget):
    """Animated iridescent aurora painted behind all editor panels."""

    def __init__(self, window: QMainWindow) -> None:
        super().__init__(window)
        self._window = window
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._phase = 11.0
        self._last_mono = time.monotonic()
        self._animate = True
        self._spot_enabled = True
        self._spot = QPointF(-1000.0, -1000.0)
        self._spot_energy = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(BACKDROP_TICK_MS)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    @property
    def phase(self) -> float:
        return self._phase

    def hue(self, offset: float = 0.0) -> float:
        return (self._phase * 0.035 + offset) % 1.0

    def set_animation_enabled(self, enabled: bool) -> None:
        self._animate = bool(enabled)
        self._last_mono = time.monotonic()
        self.update()

    def set_spotlight_enabled(self, enabled: bool) -> None:
        self._spot_enabled = bool(enabled)
        self.update()

    def freeze(self, phase: float) -> None:
        """Pin the animation to a deterministic phase (used for reproducible screenshots)."""
        self._animate = False
        self._spot_enabled = False
        self._phase = float(phase)
        self.update()

    def _preview_playing(self) -> bool:
        panel = getattr(self._window, "preview_panel", None)
        return bool(panel is not None and getattr(panel, "is_playing", False))

    def _tick(self) -> None:
        now = time.monotonic()
        dt = min(0.25, max(0.0, now - self._last_mono))
        self._last_mono = now
        if not self._window.isVisible() or self._window.isMinimized():
            return
        if not self._animate or self._preview_playing():
            return
        self._phase += dt
        inside = False
        if self._spot_enabled:
            local = self.mapFromGlobal(QCursor.pos())
            inside = self.rect().contains(local) and self._window.isActiveWindow()
            if inside:
                target = QPointF(local)
                if self._spot.x() < -500.0:
                    self._spot = target
                else:
                    self._spot += (target - self._spot) * 0.20
        self._spot_energy += ((1.0 if inside else 0.0) - self._spot_energy) * 0.12
        self.update()

    def paintEvent(self, event: object) -> None:
        del event
        w, h = max(1, self.width()), max(1, self.height())
        sw = max(48, w // BACKDROP_DOWNSCALE)
        sh = max(28, h // BACKDROP_DOWNSCALE)
        img = QImage(sw, sh, QImage.Format.Format_RGB32)
        img.fill(QColor(*BACKDROP_BASE_RGB))

        t = self._phase
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)

        for i in range(5):
            cx = (0.5 + 0.44 * math.sin(t * 0.21 * (1.0 + 0.17 * i) + i * 1.7)) * sw
            cy = (0.5 + 0.42 * math.cos(t * 0.17 * (1.0 + 0.13 * i) + i * 2.3)) * sh
            rad = sw * (0.36 + 0.08 * math.sin(t * 0.33 + i * 1.1))
            hue = t * 0.035 + i * 0.19
            grad = QRadialGradient(QPointF(cx, cy), rad)
            grad.setColorAt(0.0, _hsv(hue, 0.85, 1.0, 0.80))
            grad.setColorAt(0.55, _hsv(hue + 0.04, 0.85, 0.95, 0.30))
            grad.setColorAt(1.0, _hsv(hue + 0.08, 0.80, 0.90, 0.0))
            p.fillRect(img.rect(), QBrush(grad))

        # Iridescent sheen: slowly rotating conic hue wash.
        sheen = QConicalGradient(QPointF(sw * 0.5, sh * 0.55), (t * 9.0) % 360.0)
        for k in range(7):
            sheen.setColorAt(k / 6.0, _hsv(t * 0.03 + k / 6.0, 0.60, 1.0, 0.16))
        p.fillRect(img.rect(), QBrush(sheen))

        if self._spot_enabled and self._spot_energy > 0.01:
            sx = self._spot.x() * sw / float(w)
            sy = self._spot.y() * sh / float(h)
            srad = sw * 0.17
            spot = QRadialGradient(QPointF(sx, sy), srad)
            hue = t * 0.08
            spot.setColorAt(0.0, _hsv(hue, 0.35, 1.0, 0.34 * self._spot_energy))
            spot.setColorAt(0.5, _hsv(hue + 0.1, 0.6, 1.0, 0.12 * self._spot_energy))
            spot.setColorAt(1.0, _hsv(hue + 0.2, 0.6, 1.0, 0.0))
            p.fillRect(img.rect(), QBrush(spot))
        p.end()

        out = QPainter(self)
        out.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        out.drawImage(QRectF(0, 0, w, h), img)

        edge = QLinearGradient(0.0, 0.0, float(w), 0.0)
        for k in range(8):
            edge.setColorAt(k / 7.0, _hsv(t * 0.05 + k / 7.0, 0.65, 1.0, 0.85))
        out.fillRect(QRectF(0, 0, w, 2), QBrush(edge))
        out.end()


@dataclass
class _Ripple:
    x: float
    y: float
    t0: float
    hue: float


class FxOverlay(QWidget):
    """Mouse-transparent top layer drawing click ripples and the iris-reveal intro."""

    def __init__(self, window: QMainWindow, backdrop: AuroraBackdrop) -> None:
        super().__init__(window)
        self._backdrop = backdrop
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._ripples: list[_Ripple] = []
        self._intro_t0: float | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    @property
    def ripple_count(self) -> int:
        return len(self._ripples)

    @property
    def intro_active(self) -> bool:
        return self._intro_t0 is not None

    def add_ripple(self, pos: QPointF) -> None:
        self._ripples.append(_Ripple(pos.x(), pos.y(), time.monotonic(), self._backdrop.hue(0.0)))
        del self._ripples[:-MAX_RIPPLES]
        self.raise_()
        if not self._timer.isActive():
            self._timer.start()
        self.update()

    def start_intro(self) -> None:
        self._intro_t0 = time.monotonic()
        self.raise_()
        if not self._timer.isActive():
            self._timer.start()
        self.update()

    def _tick(self) -> None:
        now = time.monotonic()
        dirty = QRectF()
        for r in self._ripples:
            m = RIPPLE_MAX_RADIUS + 24.0
            dirty = dirty.united(QRectF(r.x - m, r.y - m, 2 * m, 2 * m))
        self._ripples = [r for r in self._ripples if (now - r.t0) < RIPPLE_SECONDS]
        if self._intro_t0 is not None and (now - self._intro_t0) >= INTRO_SECONDS:
            self._intro_t0 = None
            dirty = QRectF(self.rect())
        if self._intro_t0 is not None:
            self.update()
        elif not dirty.isNull():
            self.update(dirty.toAlignedRect())
        if not self._ripples and self._intro_t0 is None:
            self._timer.stop()

    def paintEvent(self, event: object) -> None:
        del event
        if not self._ripples and self._intro_t0 is None:
            return
        now = time.monotonic()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._intro_t0 is not None:
            age = (now - self._intro_t0) / INTRO_SECONDS
            e = _ease_out_cubic(age)
            cx, cy = self.width() * 0.5, self.height() * 0.5
            diag = math.hypot(self.width(), self.height())
            rad = max(1.0, e * diag * 0.62)
            curtain = QPainterPath()
            curtain.setFillRule(Qt.FillRule.OddEvenFill)
            curtain.addRect(QRectF(self.rect()))
            curtain.addEllipse(QPointF(cx, cy), rad, rad)
            alpha = int(255 * max(0.0, 1.0 - age ** 2.2))
            p.fillPath(curtain, QColor(BACKDROP_BASE_RGB[0], BACKDROP_BASE_RGB[1], BACKDROP_BASE_RGB[2], alpha))
            ring = QConicalGradient(QPointF(cx, cy), (age * 220.0) % 360.0)
            for k in range(7):
                ring.setColorAt(k / 6.0, _hsv(self._backdrop.hue(k / 6.0), 0.7, 1.0, 0.95 * (1.0 - age)))
            p.setPen(QPen(QBrush(ring), max(0.5, 7.0 * (1.0 - age))))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), rad, rad)

        for r in self._ripples:
            age = (now - r.t0) / RIPPLE_SECONDS
            if age >= 1.0:
                continue
            center = QPointF(r.x, r.y)
            bloom_r = 18.0 + 70.0 * _ease_out_cubic(age)
            bloom = QRadialGradient(center, bloom_r)
            bloom.setColorAt(0.0, _hsv(r.hue, 0.45, 1.0, 0.45 * (1.0 - age) ** 1.5))
            bloom.setColorAt(1.0, _hsv(r.hue + 0.1, 0.7, 1.0, 0.0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(bloom))
            p.drawEllipse(center, bloom_r, bloom_r)

            for ring_idx in range(3):
                a2 = age - ring_idx * 0.13
                if a2 <= 0.0:
                    continue
                e2 = _ease_out_cubic(a2)
                radius = 6.0 + RIPPLE_MAX_RADIUS * e2 * (1.0 - 0.18 * ring_idx)
                strength = (1.0 - a2) ** 1.6
                grad = QConicalGradient(center, (a2 * 260.0 + ring_idx * 40.0) % 360.0)
                for k in range(5):
                    grad.setColorAt(k / 4.0, _hsv(r.hue + k * 0.17 + ring_idx * 0.05, 0.72, 1.0, 0.85 * strength))
                p.setPen(QPen(QBrush(grad), 1.2 + 3.2 * (1.0 - a2)))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(center, radius, radius)
        p.end()


class _HoverGlow(QObject):
    """Per-button animated drop-shadow glow with hover fade and press pulse."""

    def __init__(self, button: QWidget, hue_fn) -> None:
        super().__init__(button)
        self.setObjectName("_hoverGlow")
        self._btn = button
        self._hue_fn = hue_fn
        self._fx: QGraphicsDropShadowEffect | None = None
        self._level = 0.0
        self._target = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.valueChanged.connect(self._apply)
        self._anim.finished.connect(self._done)

    def _ensure_fx(self) -> None:
        if self._fx is None:
            fx = QGraphicsDropShadowEffect()
            fx.setOffset(0.0, 0.0)
            fx.setBlurRadius(0.0)
            fx.setColor(QColor(0, 0, 0, 0))
            self._btn.setGraphicsEffect(fx)
            self._fx = fx

    def _run(self, start: float, target: float, ms: int, curve: QEasingCurve.Type) -> None:
        self._anim.stop()
        self._target = target
        self._anim.setStartValue(float(start))
        self._anim.setEndValue(float(target))
        self._anim.setDuration(ms)
        self._anim.setEasingCurve(curve)
        self._anim.start()

    def enter(self) -> None:
        self._ensure_fx()
        self._run(self._level, 1.0, 240, QEasingCurve.Type.OutCubic)

    def leave(self) -> None:
        if self._fx is None:
            return
        self._run(self._level, 0.0, 420, QEasingCurve.Type.InOutQuad)

    def pulse(self) -> None:
        self._ensure_fx()
        self._run(1.7, 1.0, 460, QEasingCurve.Type.OutCubic)

    def _apply(self, value: object) -> None:
        self._level = float(value)  # type: ignore[arg-type]
        if self._fx is None:
            return
        try:
            self._fx.setColor(_hsv(self._hue_fn(), 0.62, 1.0, min(1.0, self._level) * 0.9))
            self._fx.setBlurRadius(4.0 + 20.0 * self._level)
        except RuntimeError:
            self._fx = None

    def _done(self) -> None:
        if self._target <= 0.0 and self._fx is not None:
            try:
                self._btn.setGraphicsEffect(None)
            except RuntimeError:
                pass
            self._fx = None
            self._level = 0.0


class AuroraFx(QObject):
    """Installs the aurora backdrop, overlay, glass styling, hover glow, and transitions."""

    def __init__(self, window: QMainWindow, *, animate: bool = True, intro: bool = True) -> None:
        super().__init__(window)
        self._window = window
        self._interaction = True
        self._intro_pending = bool(intro)
        self._last_press_key: tuple[int, int, int] | None = None

        app = QApplication.instance()
        if isinstance(app, QApplication):
            sheet = app.styleSheet()
            if GLASS_STYLESHEET not in sheet:
                app.setStyleSheet(sheet + GLASS_STYLESHEET)
            app.installEventFilter(self)

        self._backdrop = AuroraBackdrop(window)
        self._overlay = FxOverlay(window, self._backdrop)
        self._sync_geometry()
        self._backdrop.lower()
        self._overlay.raise_()
        self._backdrop.set_animation_enabled(animate)
        window.installEventFilter(self)
        window.destroyed.connect(self._on_window_destroyed)
        self._build_view_menu(animate)
        if window.isVisible() and self._intro_pending:
            self._intro_pending = False
            self._overlay.start_intro()

    @property
    def backdrop(self) -> AuroraBackdrop:
        return self._backdrop

    @property
    def overlay(self) -> FxOverlay:
        return self._overlay

    def set_animation_enabled(self, enabled: bool) -> None:
        self._backdrop.set_animation_enabled(enabled)

    def set_interaction_enabled(self, enabled: bool) -> None:
        self._interaction = bool(enabled)
        self._backdrop.set_spotlight_enabled(enabled)

    def freeze(self, phase: float = 11.0) -> None:
        """Deterministic static aurora with no spotlight/intro (for reproducible screenshots)."""
        self._intro_pending = False
        self._backdrop.freeze(phase)

    def _on_window_destroyed(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)

    def _sync_geometry(self) -> None:
        rect = self._window.rect()
        self._backdrop.setGeometry(rect)
        self._overlay.setGeometry(rect)

    def _build_view_menu(self, animate: bool) -> None:
        menu = self._window.menuBar().addMenu("&View")
        anim_act = QAction("Animated Aurora Backdrop", menu)
        anim_act.setCheckable(True)
        anim_act.setChecked(animate)
        anim_act.toggled.connect(self.set_animation_enabled)
        menu.addAction(anim_act)

        fx_act = QAction("Hover Glow, Click Ripples && Spotlight", menu)
        fx_act.setCheckable(True)
        fx_act.setChecked(True)
        fx_act.toggled.connect(self.set_interaction_enabled)
        menu.addAction(fx_act)

    def _glow_for(self, button: QWidget) -> _HoverGlow:
        existing = button.findChild(_HoverGlow, "_hoverGlow")
        if existing is not None:
            return existing
        return _HoverGlow(button, lambda: self._backdrop.hue(0.12))

    @staticmethod
    def _is_glow_target(obj: object) -> bool:
        return isinstance(obj, (QPushButton, QToolButton)) and not isinstance(obj, QDialog)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        et = event.type()

        if watched is self._window:
            if et == QEvent.Type.Resize:
                self._sync_geometry()
                self._backdrop.lower()
            elif et == QEvent.Type.Show:
                self._sync_geometry()
                self._backdrop.lower()
                self._overlay.raise_()
                if self._intro_pending:
                    self._intro_pending = False
                    QTimer.singleShot(60, self._overlay.start_intro)
            return False

        if not isinstance(watched, QWidget):
            return False

        if et == QEvent.Type.Show and isinstance(watched, QDialog) and watched.isWindow():
            if not watched.property("_fxFaded"):
                watched.setProperty("_fxFaded", True)
                watched.setWindowOpacity(0.0)
                anim = QPropertyAnimation(watched, b"windowOpacity", watched)
                anim.setDuration(260)
                anim.setStartValue(0.0)
                anim.setEndValue(1.0)
                anim.setEasingCurve(QEasingCurve.Type.OutCubic)
                anim.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)
            return False

        if not self._interaction or watched.window() is not self._window:
            return False

        if et == QEvent.Type.MouseButtonPress:
            gp = event.globalPosition()  # type: ignore[attr-defined]
            key = (int(event.timestamp()), int(gp.x()), int(gp.y()))  # type: ignore[attr-defined]
            if key != self._last_press_key:
                self._last_press_key = key
                local = self._window.mapFromGlobal(gp.toPoint())
                self._overlay.add_ripple(QPointF(local))
                if self._is_glow_target(watched) and watched.isEnabled():
                    self._glow_for(watched).pulse()
        elif et == QEvent.Type.Enter and self._is_glow_target(watched) and watched.isEnabled():
            self._glow_for(watched).enter()
        elif et == QEvent.Type.Leave and self._is_glow_target(watched):
            glow = watched.findChild(_HoverGlow, "_hoverGlow")
            if glow is not None:
                glow.leave()
        return False


def install_aurora_fx(
    window: QMainWindow,
    *,
    animate: bool = True,
    intro: bool = True,
) -> AuroraFx:
    """Install the animated aurora backdrop and interactive effects on ``window``."""
    return AuroraFx(window, animate=animate, intro=intro)
