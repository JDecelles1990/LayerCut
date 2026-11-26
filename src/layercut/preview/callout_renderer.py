"""Qt QPainter callout rasterizer with LRU RGBA cache and PNG export for FFmpeg parity."""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)

from layercut.core.models import (
    CalloutStyle,
    CanvasCallout,
    Project,
    evaluate_callout_state,
)
from layercut.preview.compositor import LayerFrame

_SHADOW_PAD_X = 6.0
_SHADOW_PAD_Y = 6.0
_SHADOW_DX = 2.0
_SHADOW_DY = 3.0


def _ensure_gui_app() -> None:
    if QGuiApplication.instance() is None:
        QGuiApplication([])


def _parse_color(value: str, fallback: str) -> QColor:
    c = QColor(str(value))
    if not c.isValid():
        c = QColor(fallback)
    return c


def _callout_font(font_size: int) -> QFont:
    font = QFont("Segoe UI")
    font.setPixelSize(max(8, int(font_size)))
    font.setWeight(QFont.Weight.DemiBold)
    return font


def _render_qimage_for_signature(
    text: str,
    style_val: str,
    color_str: str,
    text_color_str: str,
    font_size: int,
) -> QImage:
    """Rasterize a callout badge/pill/pointer onto a tightly-sized straight-alpha QImage."""
    _ensure_gui_app()
    style = CalloutStyle(style_val)
    accent = _parse_color(color_str, "#f59e0b")
    fg = _parse_color(text_color_str, "#ffffff")
    fs = max(8, int(font_size))
    font = _callout_font(fs)
    metrics = QFontMetricsF(font)

    display_text = text if text else " "
    text_w = max(float(fs) * 0.6, metrics.horizontalAdvance(display_text))
    text_h = max(float(fs) * 1.15, metrics.height())

    if style is CalloutStyle.PIN_BADGE:
        pad_x = max(12.0, fs * 0.48)
        pad_y = max(8.0, fs * 0.30)
        dot_d = max(14.0, fs * 0.64)
        gap = max(8.0, fs * 0.30)
        tail_h = max(8.0, fs * 0.32)
        tail_half_w = max(6.0, fs * 0.25)

        card_w = pad_x + dot_d + gap + text_w + pad_x
        card_h = max(dot_d + pad_y * 1.4, text_h + pad_y * 2.0)
        raw_w = _SHADOW_PAD_X * 2.0 + card_w
        raw_h = _SHADOW_PAD_Y * 2.0 + card_h + tail_h

        img_w = max(4, (int(math.ceil(raw_w)) + 1) & ~1)
        img_h = max(4, (int(math.ceil(raw_h)) + 1) & ~1)
        card_x = (img_w - card_w) * 0.5
        card_y = (img_h - (card_h + tail_h)) * 0.5
        radius = min(14.0, card_h * 0.34)
        tip_x = card_x + card_w * 0.5
        tip_y = card_y + card_h + tail_h

        img = QImage(img_w, img_h, QImage.Format.Format_RGBA8888_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        card_rect = QRectF(card_x, card_y, card_w, card_h)
        tail_poly = QPolygonF(
            [
                QPointF(tip_x - tail_half_w, card_y + card_h - 1.0),
                QPointF(tip_x + tail_half_w, card_y + card_h - 1.0),
                QPointF(tip_x, tip_y),
            ]
        )

        # Soft drop shadow
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 88))
        painter.drawRoundedRect(card_rect.translated(_SHADOW_DX, _SHADOW_DY), radius, radius)
        painter.drawPolygon(tail_poly.translated(_SHADOW_DX, _SHADOW_DY))

        # Pointer tail + card body
        painter.setBrush(accent)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(tail_poly)

        painter.setBrush(QColor(15, 23, 42, 235))
        painter.setPen(QPen(accent, max(1.8, fs * 0.08)))
        painter.drawRoundedRect(card_rect, radius, radius)

        # Map-style circular pin medallion on left
        dot_cx = card_x + pad_x + dot_d * 0.5
        dot_cy = card_y + card_h * 0.5
        painter.setBrush(accent)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(dot_cx, dot_cy), dot_d * 0.5, dot_d * 0.5)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QPointF(dot_cx, dot_cy), dot_d * 0.21, dot_d * 0.21)

        # Label text
        if text:
            painter.setFont(font)
            painter.setPen(fg)
            text_rect = QRectF(
                card_x + pad_x + dot_d + gap,
                card_y,
                text_w + 4.0,
                card_h,
            )
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

        painter.end()
        return img.convertToFormat(QImage.Format.Format_RGBA8888)

    if style is CalloutStyle.STORY_PILL:
        pad_x = max(18.0, fs * 0.72)
        pad_y = max(9.0, fs * 0.34)
        pill_w = text_w + pad_x * 2.0
        pill_h = text_h + pad_y * 2.0
        raw_w = _SHADOW_PAD_X * 2.0 + pill_w
        raw_h = _SHADOW_PAD_Y * 2.0 + pill_h

        img_w = max(4, (int(math.ceil(raw_w)) + 1) & ~1)
        img_h = max(4, (int(math.ceil(raw_h)) + 1) & ~1)
        pill_x = (img_w - pill_w) * 0.5
        pill_y = (img_h - pill_h) * 0.5
        pill_rect = QRectF(pill_x, pill_y, pill_w, pill_h)
        radius = pill_h * 0.5

        img = QImage(img_w, img_h, QImage.Format.Format_RGBA8888_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 92))
        painter.drawRoundedRect(pill_rect.translated(_SHADOW_DX, _SHADOW_DY), radius, radius)

        painter.setBrush(accent)
        painter.setPen(QPen(QColor(255, 255, 255, 70), max(1.4, fs * 0.06)))
        painter.drawRoundedRect(pill_rect, radius, radius)

        if text:
            painter.setFont(font)
            painter.setPen(fg)
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, text)

        painter.end()
        return img.convertToFormat(QImage.Format.Format_RGBA8888)

    # CalloutStyle.POINTER_TAG
    pad_x = max(13.0, fs * 0.52)
    pad_y = max(8.0, fs * 0.32)
    stripe_w = max(4.0, fs * 0.16)
    card_w = stripe_w + pad_x + text_w + pad_x
    card_h = text_h + pad_y * 2.0
    stem_dx = max(24.0, fs * 1.05)
    stem_dy = max(20.0, fs * 0.85)
    anchor_r = max(5.0, fs * 0.22)

    raw_w = _SHADOW_PAD_X * 2.0 + anchor_r * 2.0 + stem_dx + card_w
    raw_h = _SHADOW_PAD_Y * 2.0 + card_h + stem_dy + anchor_r * 2.0
    img_w = max(4, (int(math.ceil(raw_w)) + 1) & ~1)
    img_h = max(4, (int(math.ceil(raw_h)) + 1) & ~1)

    content_w = anchor_r * 2.0 + stem_dx + card_w
    content_h = card_h + stem_dy + anchor_r * 2.0
    origin_x = (img_w - content_w) * 0.5
    origin_y = (img_h - content_h) * 0.5

    anchor_pt = QPointF(origin_x + anchor_r, origin_y + content_h - anchor_r)
    elbow_pt = QPointF(anchor_pt.x() + stem_dx * 0.62, origin_y + card_h * 0.5)
    card_x = origin_x + anchor_r * 2.0 + stem_dx
    card_y = origin_y
    card_rect = QRectF(card_x, card_y, card_w, card_h)
    radius = min(10.0, card_h * 0.25)

    img = QImage(img_w, img_h, QImage.Format.Format_RGBA8888_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    leader = QPainterPath()
    leader.moveTo(anchor_pt)
    leader.lineTo(elbow_pt)
    leader.lineTo(QPointF(card_x + 1.0, elbow_pt.y()))

    # Drop shadow
    painter.setPen(QPen(QColor(0, 0, 0, 90), max(3.2, fs * 0.13), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(leader.translated(_SHADOW_DX, _SHADOW_DY))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(0, 0, 0, 90))
    painter.drawEllipse(anchor_pt + QPointF(_SHADOW_DX, _SHADOW_DY), anchor_r + 1.5, anchor_r + 1.5)
    painter.drawRoundedRect(card_rect.translated(_SHADOW_DX, _SHADOW_DY), radius, radius)

    # Crisp leader line & anchor dot
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(accent, max(2.2, fs * 0.09), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.drawPath(leader)

    painter.setBrush(accent)
    painter.setPen(QPen(QColor("#ffffff"), max(1.6, fs * 0.07)))
    painter.drawEllipse(anchor_pt, anchor_r, anchor_r)

    # Label card + left accent stripe
    painter.setBrush(QColor(15, 23, 42, 235))
    painter.setPen(QPen(accent, max(1.6, fs * 0.07)))
    painter.drawRoundedRect(card_rect, radius, radius)

    clip_path = QPainterPath()
    clip_path.addRoundedRect(card_rect, radius, radius)
    painter.save()
    painter.setClipPath(clip_path)
    painter.setBrush(accent)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRect(QRectF(card_x, card_y, stripe_w, card_h))
    painter.restore()

    if text:
        painter.setFont(font)
        painter.setPen(fg)
        text_rect = QRectF(card_x + stripe_w + pad_x, card_y, text_w + 4.0, card_h)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    painter.end()
    return img.convertToFormat(QImage.Format.Format_RGBA8888)


@functools.lru_cache(maxsize=128)
def _render_rgba_cached(
    text: str,
    style_val: str,
    color_str: str,
    text_color_str: str,
    font_size: int,
) -> np.ndarray:
    qimg = _render_qimage_for_signature(text, style_val, color_str, text_color_str, font_size)
    w = qimg.width()
    h = qimg.height()
    bpl = qimg.bytesPerLine()
    raw = np.frombuffer(qimg.constBits(), dtype=np.uint8, count=h * bpl)
    arr = raw.reshape(h, bpl)[:, : w * 4].reshape(h, w, 4).copy()
    arr.flags.writeable = False
    return arr


def render_callout_qimage(callout: CanvasCallout) -> QImage:
    """Render callout to a straight-alpha Format_RGBA8888 QImage."""
    return _render_qimage_for_signature(
        callout.text,
        callout.style.value,
        callout.color,
        callout.text_color,
        int(callout.font_size),
    )


def render_callout_rgba(callout: CanvasCallout) -> np.ndarray:
    """Return an LRU-cached read-only HxWx4 straight-alpha uint8 RGBA array for callout."""
    return _render_rgba_cached(
        callout.text,
        callout.style.value,
        callout.color,
        callout.text_color,
        int(callout.font_size),
    )


def measure_callout_size(callout: CanvasCallout) -> tuple[int, int]:
    """Return the native (width, height) in pixels of the rasterized callout."""
    arr = render_callout_rgba(callout)
    return int(arr.shape[1]), int(arr.shape[0])


def build_callout_layer_frames(project: Project, timeline_time: float) -> list[LayerFrame]:
    """Evaluate active callouts at timeline_time and return LayerFrames ordered bottom-to-top."""
    layers: list[LayerFrame] = []
    t = max(0.0, float(timeline_time))
    for callout in project.callouts:
        state = evaluate_callout_state(callout, project, t)
        if state is None or state.opacity <= 0.0:
            continue
        rgba = render_callout_rgba(callout)
        layers.append(
            LayerFrame(
                rgba=rgba,
                blend_mode=callout.blend_mode,
                opacity=state.opacity,
                transform=state.transform,
                fit_to_canvas=False,
            )
        )
    return layers


def export_callout_pngs(project: Project, target_dir: Path) -> dict[str, Path]:
    """Pre-render every project callout to straight-alpha PNGs in target_dir for FFmpeg export."""
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for callout in project.callouts:
        out_path = out_dir / f"callout_{callout.id}.png"
        qimg = render_callout_qimage(callout)
        qimg.save(str(out_path), "PNG")
        result[callout.id] = out_path
    return result
