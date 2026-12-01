"""Qt QPainter text & callout rasterizer, font loader, LRU RGBA cache, and PNG export."""

from __future__ import annotations

import functools
import math
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)

from layercut.core.models import (
    DEFAULT_FONT_FAMILY,
    BlendMode,
    CalloutStyle,
    CanvasCallout,
    Project,
    TextAlign,
    callout_has_animated_text_color,
    evaluate_callout_state,
    evaluate_callout_text_color,
    parse_hex_rgb,
)
from layercut.paths import fonts_dir
from layercut.preview.compositor import LayerFrame

_SHADOW_PAD_X = 6.0
_SHADOW_PAD_Y = 6.0
_SHADOW_DX = 2.0
_SHADOW_DY = 3.0

_NEON_GLOW_PASSES: tuple[tuple[float, int], ...] = (
    (0.62, 24),
    (0.48, 38),
    (0.36, 58),
    (0.25, 86),
    (0.16, 122),
    (0.08, 168),
)

SUPPORTED_FONT_EXTENSIONS = {".ttf", ".otf"}

CURATED_FONT_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Modern Sans", ("Segoe UI", "Bahnschrift")),
    ("Bold Viral", ("Impact", "Arial Black")),
    ("Editorial Serif", ("Georgia", "Cambria")),
    ("Tech / Code Mono", ("Cascadia Mono", "Consolas")),
    ("Handwritten", ("Ink Free", "Comic Sans MS", "Segoe Script")),
)

_FONT_LOCK = threading.Lock()
_LOADED_CUSTOM_FONT_FILES: dict[Path, tuple[str, ...]] = {}
_CACHED_INSTALLED_FAMILIES: tuple[str, ...] | None = None


@dataclass(frozen=True)
class FontChoice:
    """Display metadata for a font family entry in the Inspector font picker."""

    category: str
    family: str


@dataclass(frozen=True)
class _CalloutRenderKey:
    """Hashable cache key covering every visual typography & style field."""

    text: str
    style: str
    color: str
    text_color: str
    font_size: int
    font_family: str
    bold: bool
    italic: bool
    align: str
    stroke_color: str
    stroke_width: int
    shadow_enabled: bool
    bg_opacity: float
    letter_spacing: float

    @classmethod
    def from_callout(
        cls,
        callout: CanvasCallout,
        *,
        text_color_override: str | None = None,
    ) -> _CalloutRenderKey:
        return cls(
            text=callout.text,
            style=callout.style.value,
            color=callout.color,
            text_color=str(text_color_override) if text_color_override is not None else callout.text_color,
            font_size=int(callout.font_size),
            font_family=callout.font_family,
            bold=bool(callout.bold),
            italic=bool(callout.italic),
            align=callout.align.value,
            stroke_color=callout.stroke_color,
            stroke_width=int(callout.stroke_width),
            shadow_enabled=bool(callout.shadow_enabled),
            bg_opacity=round(float(callout.bg_opacity), 4),
            letter_spacing=round(float(callout.letter_spacing), 3),
        )


@dataclass
class _TextBlock:
    """Multi-line text layout geometry, baselines, and outline path."""

    lines: list[str]
    baselines: list[QPointF]
    path: QPainterPath
    ink: QRectF
    layout_w: float
    layout_h: float


def _ensure_gui_app() -> None:
    if QGuiApplication.instance() is None:
        QGuiApplication([])
    load_custom_fonts()


def _invalidate_font_caches() -> None:
    global _CACHED_INSTALLED_FAMILIES
    _CACHED_INSTALLED_FAMILIES = None
    _render_rgba_cached.cache_clear()
    _render_rgba_split_cached.cache_clear()


def load_custom_fonts() -> list[str]:
    """Register any .ttf/.otf files stored in paths.fonts_dir() once via QFontDatabase."""
    if QGuiApplication.instance() is None:
        return []
    target_dir = fonts_dir(ensure_exists=False)
    try:
        if not target_dir.is_dir():
            return []
        entries = sorted(target_dir.iterdir())
    except OSError:
        return []

    newly_loaded: list[str] = []
    with _FONT_LOCK:
        for path in entries:
            try:
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_FONT_EXTENSIONS:
                    continue
                resolved = path.resolve()
            except OSError:
                continue
            if resolved in _LOADED_CUSTOM_FONT_FILES:
                continue
            font_id = QFontDatabase.addApplicationFont(str(resolved))
            if font_id >= 0:
                fams = tuple(QFontDatabase.applicationFontFamilies(font_id))
                _LOADED_CUSTOM_FONT_FILES[resolved] = fams
                newly_loaded.extend(fams)
        if newly_loaded:
            _invalidate_font_caches()
        seen: set[str] = set()
        result: list[str] = []
        for fams in _LOADED_CUSTOM_FONT_FILES.values():
            for fam in fams:
                if fam not in seen:
                    seen.add(fam)
                    result.append(fam)
        return result


def custom_font_families() -> list[str]:
    """Return custom font family names registered from the current paths.fonts_dir()."""
    load_custom_fonts()
    target_dir = fonts_dir(ensure_exists=False)
    try:
        if not target_dir.is_dir():
            return []
        resolved_dir = target_dir.resolve()
    except OSError:
        return []
    seen: set[str] = set()
    result: list[str] = []
    with _FONT_LOCK:
        for path, fams in _LOADED_CUSTOM_FONT_FILES.items():
            try:
                if path.parent != resolved_dir or not path.is_file():
                    continue
            except OSError:
                continue
            for fam in fams:
                if fam not in seen:
                    seen.add(fam)
                    result.append(fam)
    return result


def _unique_font_dest_path(dest_dir: Path, src_name: str) -> Path:
    candidate = dest_dir / src_name
    if not candidate.exists():
        return candidate
    stem = Path(src_name).stem
    suffix = Path(src_name).suffix
    idx = 2
    while True:
        alt = dest_dir / f"{stem}_{idx}{suffix}"
        if not alt.exists():
            return alt
        idx += 1


def import_custom_font(src_path: str | Path) -> str:
    """Copy a user-selected .ttf/.otf file into paths.fonts_dir() and register it immediately."""
    _ensure_gui_app()
    src = Path(src_path)
    if not src.is_file():
        raise ValueError(f"Font file does not exist: {src}")
    if src.suffix.lower() not in SUPPORTED_FONT_EXTENSIONS:
        raise ValueError(
            f"Unsupported font format '{src.suffix}'. Expected .ttf or .otf."
        )

    dest_dir = fonts_dir(ensure_exists=True)
    src_resolved = src.resolve()
    dest_dir_resolved = dest_dir.resolve()

    copied_new = False
    if src_resolved.parent == dest_dir_resolved:
        dest_path = src_resolved
    else:
        dest_path = _unique_font_dest_path(dest_dir_resolved, src.name)
        shutil.copy2(src_resolved, dest_path)
        copied_new = True

    with _FONT_LOCK:
        if dest_path in _LOADED_CUSTOM_FONT_FILES and _LOADED_CUSTOM_FONT_FILES[dest_path]:
            return _LOADED_CUSTOM_FONT_FILES[dest_path][0]
        font_id = QFontDatabase.addApplicationFont(str(dest_path))
        fams = tuple(QFontDatabase.applicationFontFamilies(font_id)) if font_id >= 0 else ()
        if font_id < 0 or not fams:
            if copied_new:
                try:
                    dest_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise ValueError(f"Could not load font file: {src.name}")
        _LOADED_CUSTOM_FONT_FILES[dest_path] = fams
        _invalidate_font_caches()
        return fams[0]


def installed_font_families() -> tuple[str, ...]:
    """Return sorted installed Qt font families (cached), excluding vertical '@' faces."""
    _ensure_gui_app()
    global _CACHED_INSTALLED_FAMILIES
    with _FONT_LOCK:
        if _CACHED_INSTALLED_FAMILIES is None:
            raw = [
                str(f)
                for f in QFontDatabase.families()
                if f and not str(f).startswith("@")
            ]
            _CACHED_INSTALLED_FAMILIES = tuple(sorted(set(raw), key=str.casefold))
        return _CACHED_INSTALLED_FAMILIES


def is_font_available(family: str) -> bool:
    """Return True if family resolves in QFontDatabase.families() or custom fonts."""
    target = str(family).strip()
    if not target:
        return False
    lowered = target.casefold()
    for fam in installed_font_families():
        if fam.casefold() == lowered:
            return True
    for fam in custom_font_families():
        if fam.casefold() == lowered:
            return True
    return False


def curated_font_choices() -> list[FontChoice]:
    """Return curated starter fonts verified against installed Windows/Qt font families."""
    available = installed_font_families()
    lookup = {fam.casefold(): fam for fam in available}
    choices: list[FontChoice] = []
    seen: set[str] = set()
    for category, candidates in CURATED_FONT_CANDIDATES:
        cat_added = False
        for cand in candidates:
            resolved = lookup.get(cand.casefold())
            if resolved is not None and resolved not in seen:
                seen.add(resolved)
                choices.append(FontChoice(category=category, family=resolved))
                cat_added = True
        if not cat_added and not available and DEFAULT_FONT_FAMILY not in seen:
            seen.add(DEFAULT_FONT_FAMILY)
            choices.append(FontChoice(category=category, family=DEFAULT_FONT_FAMILY))
    return choices


def font_choices() -> list[FontChoice]:
    """Return curated fonts followed by custom imported fonts and remaining installed fonts."""
    choices = curated_font_choices()
    seen = {c.family.casefold() for c in choices}

    for fam in custom_font_families():
        if fam.casefold() not in seen:
            seen.add(fam.casefold())
            choices.append(FontChoice(category="Custom", family=fam))

    for fam in installed_font_families():
        if fam.casefold() not in seen:
            seen.add(fam.casefold())
            choices.append(FontChoice(category="Installed", family=fam))
    return choices


def _parse_color(value: str, fallback: str) -> QColor:
    c = QColor(str(value))
    if not c.isValid():
        c = QColor(fallback)
    return c


def _make_font(key: _CalloutRenderKey) -> QFont:
    font = QFont(key.font_family or DEFAULT_FONT_FAMILY)
    font.setPixelSize(max(8, int(key.font_size)))
    style = CalloutStyle(key.style)
    if key.bold:
        font.setWeight(QFont.Weight.Bold if style.is_text else QFont.Weight.DemiBold)
    else:
        font.setWeight(QFont.Weight.Normal)
    font.setItalic(bool(key.italic))
    if abs(key.letter_spacing) > 1e-6:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(key.letter_spacing))
    # Force unhinted glyph metrics so QPainterPath.addText and QPainter.drawText align sub-pixel-cleanly
    # while drawText still renders color emoji glyphs.
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


def _layout_text(
    text: str,
    font: QFont,
    align: TextAlign,
    letter_spacing: float,
) -> _TextBlock:
    metrics = QFontMetricsF(font)
    raw = text if text else " "
    lines = raw.replace("\r\n", "\n").split("\n")
    fs = float(max(8, font.pixelSize()))

    widths: list[float] = []
    for ln in lines:
        if not ln:
            widths.append(0.0)
            continue
        adv = metrics.horizontalAdvance(ln)
        if abs(letter_spacing) > 1e-6:
            adv -= float(letter_spacing)
        widths.append(max(0.0, adv))

    block_w = max([fs * 0.6, *widths])
    line_step = max(fs * 1.12, metrics.lineSpacing())
    ascent = metrics.ascent()
    descent = metrics.descent()
    layout_h = max(
        fs * 1.15,
        ascent + descent + max(0, len(lines) - 1) * line_step,
    )

    baselines: list[QPointF] = []
    path = QPainterPath()
    for idx, (ln, lw) in enumerate(zip(lines, widths)):
        if align is TextAlign.LEFT:
            lx = 0.0
        elif align is TextAlign.CENTER:
            lx = (block_w - lw) * 0.5
        else:
            lx = block_w - lw
        ly = ascent + idx * line_step
        pt = QPointF(lx, ly)
        baselines.append(pt)
        if ln:
            path.addText(pt, font, ln)

    base_rect = QRectF(0.0, 0.0, block_w, layout_h)
    ink = base_rect.united(path.boundingRect()) if not path.isEmpty() else base_rect
    return _TextBlock(
        lines=lines,
        baselines=baselines,
        path=path,
        ink=ink,
        layout_w=block_w,
        layout_h=layout_h,
    )


def _draw_text_block(
    painter: QPainter,
    block: _TextBlock,
    font: QFont,
    origin: QPointF,
    fg: QColor,
    *,
    stroke_width: int = 0,
    stroke_color: QColor | None = None,
    text_shadow: bool = False,
    neon_color: QColor | None = None,
    font_size: int = 28,
    render_backdrop: bool = True,
    render_glyphs: bool = True,
) -> None:
    """Paint shadow/glow/stroke behind glyph fill using QPainterPath + drawText for color emoji."""
    fs = float(max(8, int(font_size)))
    sw = max(0, int(stroke_width))
    moved_path = block.path.translated(origin)

    if render_backdrop and text_shadow and not moved_path.isEmpty():
        dx = max(2.0, fs * 0.045)
        dy = max(3.0, fs * 0.065)
        shadow_path = moved_path.translated(dx, dy)
        soft_w = 2.0 * float(sw) + max(3.0, fs * 0.08)
        painter.strokePath(
            shadow_path,
            QPen(
                QColor(0, 0, 0, 62),
                soft_w,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            ),
        )
        if sw > 0:
            painter.strokePath(
                shadow_path,
                QPen(
                    QColor(0, 0, 0, 128),
                    2.0 * float(sw),
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                ),
            )
        painter.fillPath(shadow_path, QColor(0, 0, 0, 128))

    if render_backdrop and neon_color is not None and not moved_path.isEmpty():
        for factor, alpha in _NEON_GLOW_PASSES:
            r_i = max(2.0, fs * factor)
            glow_col = QColor(neon_color.red(), neon_color.green(), neon_color.blue(), alpha)
            glow_pen = QPen(
                glow_col,
                2.0 * float(sw) + 2.0 * r_i,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            painter.strokePath(moved_path, glow_pen)
        if sw == 0:
            rim_col = QColor(neon_color.red(), neon_color.green(), neon_color.blue(), 235)
            painter.strokePath(
                moved_path,
                QPen(
                    rim_col,
                    max(1.8, fs * 0.055),
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                ),
            )

    if render_backdrop and sw > 0 and stroke_color is not None and not moved_path.isEmpty():
        painter.strokePath(
            moved_path,
            QPen(
                stroke_color,
                2.0 * float(sw),
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            ),
        )

    if render_glyphs:
        painter.setFont(font)
        painter.setPen(fg)
        for ln, base_pt in zip(block.lines, block.baselines):
            if ln:
                painter.drawText(origin + base_pt, ln)


def _render_qimage_for_key(
    key: _CalloutRenderKey,
    *,
    render_backdrop: bool = True,
    render_glyphs: bool = True,
    glyph_color_override: str | None = None,
) -> QImage:
    """Rasterize any text or callout style onto a tightly-sized straight-alpha QImage."""
    _ensure_gui_app()
    style = CalloutStyle(key.style)
    align = TextAlign(key.align)
    accent = _parse_color(key.color, "#f59e0b")
    fg = _parse_color(
        glyph_color_override if glyph_color_override is not None else key.text_color,
        "#ffffff",
    )
    stroke_col = _parse_color(key.stroke_color, "#000000")
    fs = max(8, int(key.font_size))
    sw = max(0, int(key.stroke_width))
    font = _make_font(key)
    block = _layout_text(key.text, font, align, float(key.letter_spacing))

    if style is CalloutStyle.TEXT_CLEAN or style is CalloutStyle.TEXT_OUTLINE:
        sh_dx = max(2.0, float(fs) * 0.045) if key.shadow_enabled else 0.0
        sh_dy = max(3.0, float(fs) * 0.065) if key.shadow_enabled else 0.0
        sh_blur = max(3.0, float(fs) * 0.08) * 0.5 if key.shadow_enabled else 0.0
        pad_l = float(math.ceil(float(sw) + sh_blur + 6.0))
        pad_t = float(math.ceil(float(sw) + sh_blur + 6.0))
        pad_r = float(math.ceil(float(sw) + sh_dx + sh_blur + 6.0))
        pad_b = float(math.ceil(float(sw) + sh_dy + sh_blur + 6.0))

        img_w = max(4, (int(math.ceil(block.ink.width() + pad_l + pad_r)) + 1) & ~1)
        img_h = max(4, (int(math.ceil(block.ink.height() + pad_t + pad_b)) + 1) & ~1)
        origin = QPointF(
            (img_w - block.ink.width()) * 0.5 - block.ink.left() - sh_dx * 0.5,
            (img_h - block.ink.height()) * 0.5 - block.ink.top() - sh_dy * 0.5,
        )

        img = QImage(img_w, img_h, QImage.Format.Format_RGBA8888_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        if key.text:
            _draw_text_block(
                painter,
                block,
                font,
                origin,
                fg,
                stroke_width=sw,
                stroke_color=stroke_col,
                text_shadow=key.shadow_enabled,
                font_size=fs,
                render_backdrop=render_backdrop,
                render_glyphs=render_glyphs,
            )
        painter.end()
        return img.convertToFormat(QImage.Format.Format_RGBA8888)

    if style is CalloutStyle.TEXT_BOX:
        box_pad_x = max(14.0, float(fs) * 0.44) + float(sw)
        box_pad_y = max(8.0, float(fs) * 0.26) + float(sw)
        box_w = block.ink.width() + box_pad_x * 2.0
        box_h = block.ink.height() + box_pad_y * 2.0
        outer_x = _SHADOW_PAD_X * 2.0 if key.shadow_enabled else 8.0
        outer_y = _SHADOW_PAD_Y * 2.0 if key.shadow_enabled else 8.0
        img_w = max(4, (int(math.ceil(outer_x + box_w)) + 1) & ~1)
        img_h = max(4, (int(math.ceil(outer_y + box_h)) + 1) & ~1)
        box_x = (img_w - box_w) * 0.5
        box_y = (img_h - box_h) * 0.5
        box_rect = QRectF(box_x, box_y, box_w, box_h)
        radius = min(18.0, max(6.0, float(fs) * 0.30))
        bg_op = min(1.0, max(0.0, float(key.bg_opacity)))

        img = QImage(img_w, img_h, QImage.Format.Format_RGBA8888_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if render_backdrop:
            if key.shadow_enabled and bg_op > 0.01:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(0, 0, 0, int(round(88.0 * bg_op))))
                painter.drawRoundedRect(box_rect.translated(_SHADOW_DX, _SHADOW_DY), radius, radius)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), int(round(255.0 * bg_op))))
            painter.drawRoundedRect(box_rect, radius, radius)

        if key.text:
            origin = QPointF(
                box_x + box_pad_x - block.ink.left(),
                box_y + box_pad_y - block.ink.top(),
            )
            _draw_text_block(
                painter,
                block,
                font,
                origin,
                fg,
                stroke_width=sw,
                stroke_color=stroke_col,
                text_shadow=False,
                font_size=fs,
                render_backdrop=render_backdrop,
                render_glyphs=render_glyphs,
            )
        painter.end()
        return img.convertToFormat(QImage.Format.Format_RGBA8888)

    if style is CalloutStyle.TEXT_NEON:
        glow_r = max(2.0, float(fs) * _NEON_GLOW_PASSES[0][0])
        pad = float(math.ceil(float(sw) + glow_r + 8.0))
        img_w = max(4, (int(math.ceil(block.ink.width() + pad * 2.0)) + 1) & ~1)
        img_h = max(4, (int(math.ceil(block.ink.height() + pad * 2.0)) + 1) & ~1)
        origin = QPointF(
            (img_w - block.ink.width()) * 0.5 - block.ink.left(),
            (img_h - block.ink.height()) * 0.5 - block.ink.top(),
        )

        img = QImage(img_w, img_h, QImage.Format.Format_RGBA8888_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        if key.text:
            _draw_text_block(
                painter,
                block,
                font,
                origin,
                fg,
                stroke_width=sw,
                stroke_color=stroke_col,
                text_shadow=key.shadow_enabled,
                neon_color=accent,
                font_size=fs,
                render_backdrop=render_backdrop,
                render_glyphs=render_glyphs,
            )
        painter.end()
        return img.convertToFormat(QImage.Format.Format_RGBA8888)

    # Legacy Callout Styles: PIN_BADGE, STORY_PILL, POINTER_TAG (preserve card/pill geometry & fills)
    text_w = max(float(fs) * 0.6, block.ink.width() + 2.0 * float(sw))
    text_h = max(float(fs) * 1.15, block.ink.height() + 2.0 * float(sw))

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

        if render_backdrop:
            if key.shadow_enabled:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(0, 0, 0, 88))
                painter.drawRoundedRect(card_rect.translated(_SHADOW_DX, _SHADOW_DY), radius, radius)
                painter.drawPolygon(tail_poly.translated(_SHADOW_DX, _SHADOW_DY))

            painter.setBrush(accent)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(tail_poly)

            painter.setBrush(QColor(15, 23, 42, 235))
            painter.setPen(QPen(accent, max(1.8, fs * 0.08)))
            painter.drawRoundedRect(card_rect, radius, radius)

            dot_cx = card_x + pad_x + dot_d * 0.5
            dot_cy = card_y + card_h * 0.5
            painter.setBrush(accent)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(dot_cx, dot_cy), dot_d * 0.5, dot_d * 0.5)
            painter.setBrush(QColor("#ffffff"))
            painter.drawEllipse(QPointF(dot_cx, dot_cy), dot_d * 0.21, dot_d * 0.21)

        if key.text:
            origin = QPointF(
                card_x + pad_x + dot_d + gap + float(sw) - block.ink.left(),
                card_y + (card_h - block.ink.height()) * 0.5 - block.ink.top(),
            )
            _draw_text_block(
                painter,
                block,
                font,
                origin,
                fg,
                stroke_width=sw,
                stroke_color=stroke_col,
                text_shadow=False,
                font_size=fs,
                render_backdrop=render_backdrop,
                render_glyphs=render_glyphs,
            )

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
        radius = min(pill_h * 0.5, max(16.0, float(fs) * 0.72))

        img = QImage(img_w, img_h, QImage.Format.Format_RGBA8888_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if render_backdrop:
            if key.shadow_enabled:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(0, 0, 0, 92))
                painter.drawRoundedRect(pill_rect.translated(_SHADOW_DX, _SHADOW_DY), radius, radius)

            painter.setBrush(accent)
            painter.setPen(QPen(QColor(255, 255, 255, 70), max(1.4, fs * 0.06)))
            painter.drawRoundedRect(pill_rect, radius, radius)

        if key.text:
            origin = QPointF(
                pill_x + (pill_w - block.ink.width()) * 0.5 - block.ink.left(),
                pill_y + (pill_h - block.ink.height()) * 0.5 - block.ink.top(),
            )
            _draw_text_block(
                painter,
                block,
                font,
                origin,
                fg,
                stroke_width=sw,
                stroke_color=stroke_col,
                text_shadow=False,
                font_size=fs,
                render_backdrop=render_backdrop,
                render_glyphs=render_glyphs,
            )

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

    if render_backdrop:
        if key.shadow_enabled:
            painter.setPen(
                QPen(
                    QColor(0, 0, 0, 90),
                    max(3.2, fs * 0.13),
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(leader.translated(_SHADOW_DX, _SHADOW_DY))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 90))
            painter.drawEllipse(anchor_pt + QPointF(_SHADOW_DX, _SHADOW_DY), anchor_r + 1.5, anchor_r + 1.5)
            painter.drawRoundedRect(card_rect.translated(_SHADOW_DX, _SHADOW_DY), radius, radius)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(
                accent,
                max(2.2, fs * 0.09),
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPath(leader)

        painter.setBrush(accent)
        painter.setPen(QPen(QColor("#ffffff"), max(1.6, fs * 0.07)))
        painter.drawEllipse(anchor_pt, anchor_r, anchor_r)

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

    if key.text:
        origin = QPointF(
            card_x + stripe_w + pad_x + float(sw) - block.ink.left(),
            card_y + (card_h - block.ink.height()) * 0.5 - block.ink.top(),
        )
        _draw_text_block(
            painter,
            block,
            font,
            origin,
            fg,
            stroke_width=sw,
            stroke_color=stroke_col,
            text_shadow=False,
            font_size=fs,
            render_backdrop=render_backdrop,
            render_glyphs=render_glyphs,
        )

    painter.end()
    return img.convertToFormat(QImage.Format.Format_RGBA8888)


def _qimage_to_rgba(qimg: QImage) -> np.ndarray:
    w = qimg.width()
    h = qimg.height()
    bpl = qimg.bytesPerLine()
    raw = np.frombuffer(qimg.constBits(), dtype=np.uint8, count=h * bpl)
    arr = raw.reshape(h, bpl)[:, : w * 4].reshape(h, w, 4).copy()
    arr.flags.writeable = False
    return arr


def _rgba_to_qimage(rgba: np.ndarray) -> QImage:
    contig = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w = contig.shape[:2]
    qimg = QImage(contig.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
    return qimg.copy()


def _alpha_over_straight_u8(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Composite straight-alpha src RGBA over straight-alpha dst RGBA."""
    df = dst.astype(np.float32) / 255.0
    sf = src.astype(np.float32) / 255.0
    da = df[..., 3:4]
    sa = sf[..., 3:4]
    out_a = sa + da * (1.0 - sa)
    out_premul = sf[..., :3] * sa + df[..., :3] * da * (1.0 - sa)
    out_rgb = out_premul / np.maximum(out_a, 1e-6)
    out = np.empty_like(df)
    out[..., :3] = np.clip(out_rgb, 0.0, 1.0)
    out[..., 3:4] = np.clip(out_a, 0.0, 1.0)
    u8 = np.rint(out * 255.0).astype(np.uint8)
    u8.flags.writeable = False
    return u8


def _tint_and_composite_split_u8(
    backdrop_rgba: np.ndarray,
    glyph_mask_rgba: np.ndarray,
    rgb: tuple[int, int, int],
) -> np.ndarray:
    tinted = np.array(glyph_mask_rgba, dtype=np.uint8, copy=True)
    tinted[..., 0] = int(rgb[0])
    tinted[..., 1] = int(rgb[1])
    tinted[..., 2] = int(rgb[2])
    return _alpha_over_straight_u8(backdrop_rgba, tinted)


@functools.lru_cache(maxsize=256)
def _render_rgba_cached(key: _CalloutRenderKey) -> np.ndarray:
    return _qimage_to_rgba(_render_qimage_for_key(key))


@functools.lru_cache(maxsize=256)
def _render_rgba_split_cached(key: _CalloutRenderKey) -> tuple[np.ndarray, np.ndarray]:
    """Render static (backdrop_rgba, pure-white glyph_mask_rgba) preserving color emoji."""
    base_backdrop = _qimage_to_rgba(
        _render_qimage_for_key(key, render_backdrop=True, render_glyphs=False)
    )
    gw = _qimage_to_rgba(
        _render_qimage_for_key(
            key,
            render_backdrop=False,
            render_glyphs=True,
            glyph_color_override="#ffffff",
        )
    )
    gb = _qimage_to_rgba(
        _render_qimage_for_key(
            key,
            render_backdrop=False,
            render_glyphs=True,
            glyph_color_override="#000000",
        )
    )
    is_emoji = (gw[..., 3] > 0) & np.all(gw[..., :3] == gb[..., :3], axis=-1)
    emoji_rgba = np.where(is_emoji[..., None], gw, 0).astype(np.uint8)
    backdrop_rgba = _alpha_over_straight_u8(base_backdrop, emoji_rgba)
    glyph_mask = np.zeros_like(gw)
    glyph_mask[..., :3] = 255
    glyph_mask[..., 3] = np.where(is_emoji, 0, gw[..., 3])
    glyph_mask.flags.writeable = False
    return backdrop_rgba, glyph_mask


def render_callout_qimage(
    callout: CanvasCallout,
    *,
    text_color_override: str | None = None,
) -> QImage:
    """Render callout to a straight-alpha Format_RGBA8888 QImage."""
    return _render_qimage_for_key(
        _CalloutRenderKey.from_callout(callout, text_color_override=text_color_override)
    )


def render_callout_rgba(
    callout: CanvasCallout,
    *,
    text_color_override: str | None = None,
) -> np.ndarray:
    """Return an LRU-cached read-only HxWx4 straight-alpha uint8 RGBA array for callout."""
    return _render_rgba_cached(
        _CalloutRenderKey.from_callout(callout, text_color_override=text_color_override)
    )


def render_callout_split_rgba(callout: CanvasCallout) -> tuple[np.ndarray, np.ndarray]:
    """Return cached (backdrop_rgba, pure-white glyph_mask_rgba) for color-animated callouts."""
    return _render_rgba_split_cached(
        _CalloutRenderKey.from_callout(callout, text_color_override="#ffffff")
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
        if callout_has_animated_text_color(callout):
            backdrop_rgba, glyph_mask_rgba = render_callout_split_rgba(callout)
            rgb = parse_hex_rgb(state.text_color)
            if callout.blend_mode is BlendMode.NORMAL and state.opacity >= 0.9999:
                layers.append(
                    LayerFrame(
                        rgba=backdrop_rgba,
                        blend_mode=BlendMode.NORMAL,
                        opacity=1.0,
                        transform=state.transform,
                        fit_to_canvas=False,
                    )
                )
                layers.append(
                    LayerFrame(
                        rgba=glyph_mask_rgba,
                        blend_mode=BlendMode.NORMAL,
                        opacity=1.0,
                        transform=state.transform,
                        fit_to_canvas=False,
                        tint_rgba=(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0),
                    )
                )
            else:
                combined = _tint_and_composite_split_u8(backdrop_rgba, glyph_mask_rgba, rgb)
                layers.append(
                    LayerFrame(
                        rgba=combined,
                        blend_mode=callout.blend_mode,
                        opacity=state.opacity,
                        transform=state.transform,
                        fit_to_canvas=False,
                    )
                )
            continue

        rgba = render_callout_rgba(callout, text_color_override=state.text_color)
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


def export_callout_png_layers(
    project: Project,
    target_dir: Path,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Pre-render callout PNGs, writing backdrop + glyph-mask pairs for color-animated callouts."""
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_images: dict[str, Path] = {}
    mask_images: dict[str, Path] = {}
    for callout in project.callouts:
        out_path = out_dir / f"callout_{callout.id}.png"
        if callout_has_animated_text_color(callout):
            backdrop_rgba, glyph_mask_rgba = render_callout_split_rgba(callout)
            _rgba_to_qimage(backdrop_rgba).save(str(out_path), "PNG")
            mask_path = out_dir / f"callout_{callout.id}_mask.png"
            _rgba_to_qimage(glyph_mask_rgba).save(str(mask_path), "PNG")
            base_images[callout.id] = out_path
            mask_images[callout.id] = mask_path
        else:
            static_color = evaluate_callout_text_color(callout, callout.timeline_start)
            qimg = render_callout_qimage(callout, text_color_override=static_color)
            qimg.save(str(out_path), "PNG")
            base_images[callout.id] = out_path
    return base_images, mask_images


def export_callout_pngs(project: Project, target_dir: Path) -> dict[str, Path]:
    """Pre-render every project callout to straight-alpha PNGs in target_dir for FFmpeg export."""
    base_images, _mask_images = export_callout_png_layers(project, target_dir)
    return base_images
