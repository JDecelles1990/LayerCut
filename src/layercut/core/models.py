"""Pure-Python timeline project schema, dataclasses, and JSON serialization."""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
SUPPORTED_FPS = (30, 60)
MAX_VIDEO_TRACKS = 4
MAX_AUDIO_TRACKS = 2
VALID_MARKER_KINDS = ("manual", "beat")
MIN_ROTATION_DEG = -3600.0
MAX_ROTATION_DEG = 3600.0


def parse_hex_rgb(hex_color: str) -> tuple[int, int, int]:
    """Parse a CSS hex color ('#rgb' or '#rrggbb') into an (r, g, b) int tuple in 0..255."""
    cleaned = str(hex_color).strip()
    if cleaned.startswith("#"):
        cleaned = cleaned[1:]
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        raise ValueError(f"Expected 3- or 6-digit hex RGB color, got {hex_color!r}")
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex RGB color {hex_color!r}") from exc
    return r, g, b


def format_hex_rgb(r: int, g: int, b: int) -> str:
    """Format (r, g, b) ints clamped to 0..255 as lowercase '#rrggbb'."""
    rc = max(0, min(255, int(r)))
    gc = max(0, min(255, int(g)))
    bc = max(0, min(255, int(b)))
    return f"#{rc:02x}{gc:02x}{bc:02x}"


def _normalize_optional_hex_rgb(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return format_hex_rgb(*parse_hex_rgb(text))


def _validate_rotation_deg(name: str, value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if fval < MIN_ROTATION_DEG - 1e-6 or fval > MAX_ROTATION_DEG + 1e-6:
        raise ValueError(
            f"{name} must be in [{MIN_ROTATION_DEG}, {MAX_ROTATION_DEG}], got {fval}"
        )
    return min(MAX_ROTATION_DEG, max(MIN_ROTATION_DEG, fval))


class BlendMode(StrEnum):
    """Supported layer blend modes shared across schema, GLSL preview, and FFmpeg export."""

    NORMAL = "normal"
    MULTIPLY = "multiply"
    SCREEN = "screen"
    OVERLAY = "overlay"
    ADD = "add"
    DARKEN = "darken"
    LIGHTEN = "lighten"
    DIFFERENCE = "difference"


_PRESET_DIMENSIONS: dict[str, tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "720p_9x16": (720, 1280),
    "1080p_9x16": (1080, 1920),
}


class ResolutionPreset(StrEnum):
    """Export and canvas resolution presets (16:9 landscape and 9:16 vertical)."""

    HD_720P = "720p"
    FHD_1080P = "1080p"
    HD_720P_9X16 = "720p_9x16"
    FHD_1080P_9X16 = "1080p_9x16"

    @property
    def dimensions(self) -> tuple[int, int]:
        return _PRESET_DIMENSIONS[self.value]

    @property
    def width(self) -> int:
        return self.dimensions[0]

    @property
    def height(self) -> int:
        return self.dimensions[1]

    @property
    def is_portrait(self) -> bool:
        return self.height > self.width


class TrackKind(StrEnum):
    """Timeline track media kind."""

    VIDEO = "video"
    AUDIO = "audio"


class CalloutStyle(StrEnum):
    """Visual callout pin and on-video text styles shared across model, rasterizer, and UI."""

    PIN_BADGE = "pin_badge"
    STORY_PILL = "story_pill"
    POINTER_TAG = "pointer_tag"
    TEXT_CLEAN = "text_clean"
    TEXT_OUTLINE = "text_outline"
    TEXT_BOX = "text_box"
    TEXT_NEON = "text_neon"

    @property
    def is_text(self) -> bool:
        """Return True for pure on-video text/title styles (vs. pin/pill/pointer callouts)."""
        return self.value.startswith("text_")


class TextAlign(StrEnum):
    """Multi-line text alignment inside text & callout overlays."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


DEFAULT_FONT_FAMILY = "Segoe UI"
MAX_STROKE_WIDTH = 16
MIN_LETTER_SPACING = -4.0
MAX_LETTER_SPACING = 20.0


class CutoutMode(StrEnum):
    """AI matte segmentation mode."""

    BODY = "body"
    BODY_PLUS_HANDS = "body_plus_hands"
    HANDS_ONLY = "hands_only"


class HandAnchor(StrEnum):
    """21-keypoint hand landmark tracking anchor."""

    PALM_CENTER = "palm_center"
    INDEX_TIP = "index_tip"
    PINCH_POINT = "pinch_point"
    WRIST = "wrist"


class HandSide(StrEnum):
    """Target handedness filter for smart hand tracking."""

    AUTO = "auto"
    LEFT = "left"
    RIGHT = "right"


MIN_CLIP_SPEED = 0.25
MAX_CLIP_SPEED = 8.0


class TrackerMode(StrEnum):
    """Smart motion tracker backend mode."""

    OBJECT_CSRT = "object_csrt"
    HAND_LANDMARK = "hand_landmark"


class SmoothSlowMoMode(StrEnum):
    """Frame interpolation mode when clip speed < 1.0."""

    OFF = "off"
    FRAME_BLEND = "frame_blend"
    OPTICAL_FLOW = "optical_flow"


@dataclass
class Transform:
    """Spatial transform relative to canvas center."""

    scale: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    rotation_deg: float = 0.0

    def __post_init__(self) -> None:
        self.scale = float(self.scale)
        self.offset_x = float(self.offset_x)
        self.offset_y = float(self.offset_y)
        self.rotation_deg = _validate_rotation_deg("Transform.rotation_deg", self.rotation_deg)
        if self.scale <= 0.0:
            raise ValueError(f"Transform.scale must be > 0, got {self.scale}")

    def to_dict(self) -> dict[str, float]:
        return {
            "scale": self.scale,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "rotation_deg": self.rotation_deg,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transform:
        return cls(
            scale=float(data.get("scale", 1.0)),
            offset_x=float(data.get("offset_x", 0.0)),
            offset_y=float(data.get("offset_y", 0.0)),
            rotation_deg=float(data.get("rotation_deg", 0.0)),
        )


@dataclass
class TransformKeyframe:
    """An animation pin for position, scale, rotation, opacity, and optional callout text color."""

    time_offset: float
    offset_x: float = 0.0
    offset_y: float = 0.0
    scale: float = 1.0
    opacity: float = 1.0
    rotation_deg: float = 0.0
    text_color: str | None = None

    def __post_init__(self) -> None:
        self.time_offset = float(self.time_offset)
        self.offset_x = float(self.offset_x)
        self.offset_y = float(self.offset_y)
        self.scale = float(self.scale)
        self.opacity = float(self.opacity)
        self.rotation_deg = _validate_rotation_deg(
            "TransformKeyframe.rotation_deg", self.rotation_deg
        )
        self.text_color = _normalize_optional_hex_rgb(self.text_color)
        if self.time_offset < -1e-6:
            raise ValueError(f"TransformKeyframe.time_offset must be >= 0, got {self.time_offset}")
        if self.time_offset < 0.0:
            self.time_offset = 0.0
        if self.scale <= 0.0:
            raise ValueError(f"TransformKeyframe.scale must be > 0, got {self.scale}")
        if self.opacity < -1e-6 or self.opacity > 1.0 + 1e-6:
            raise ValueError(f"TransformKeyframe.opacity must be in [0.0, 1.0], got {self.opacity}")
        self.opacity = min(1.0, max(0.0, self.opacity))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "time_offset": self.time_offset,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "scale": self.scale,
            "opacity": self.opacity,
            "rotation_deg": self.rotation_deg,
        }
        if self.text_color is not None:
            payload["text_color"] = self.text_color
        return payload

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        default_opacity: float = 1.0,
    ) -> TransformKeyframe:
        raw_opacity = data["opacity"] if "opacity" in data else default_opacity
        return cls(
            time_offset=float(data.get("time_offset", 0.0)),
            offset_x=float(data.get("offset_x", 0.0)),
            offset_y=float(data.get("offset_y", 0.0)),
            scale=float(data.get("scale", 1.0)),
            opacity=float(raw_opacity),
            rotation_deg=float(data.get("rotation_deg", 0.0)),
            text_color=data.get("text_color"),
        )


@dataclass
class TimelineMarker:
    """A named, colored pin placed on the timeline ruler."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    time_sec: float = 0.0
    label: str = ""
    color: str = "#f59e0b"
    kind: str = "manual"

    def __post_init__(self) -> None:
        self.id = str(self.id) if self.id else uuid.uuid4().hex
        self.time_sec = float(self.time_sec)
        self.label = str(self.label)
        self.color = str(self.color) if self.color else "#f59e0b"
        self.kind = str(self.kind).strip().lower() if self.kind else "manual"
        if self.kind not in VALID_MARKER_KINDS:
            raise ValueError(
                f"TimelineMarker.kind must be one of {VALID_MARKER_KINDS}, got {self.kind!r}"
            )
        if self.time_sec < 0.0:
            raise ValueError(f"TimelineMarker.time_sec must be >= 0, got {self.time_sec}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "time_sec": self.time_sec,
            "label": self.label,
            "color": self.color,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TimelineMarker:
        raw_kind = data.get("kind")
        return cls(
            id=str(data["id"]) if data.get("id") else uuid.uuid4().hex,
            time_sec=float(data.get("time_sec", 0.0)),
            label=str(data.get("label", "")),
            color=str(data.get("color", "#f59e0b")),
            kind=str(raw_kind) if raw_kind else "manual",
        )


@dataclass
class CanvasCallout:
    """An on-video styled text or callout overlay that can be fixed on screen or attached to a clip."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    text: str = "Pin Label"
    timeline_start: float = 0.0
    duration: float = 3.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    scale: float = 1.0
    opacity: float = 1.0
    blend_mode: BlendMode = BlendMode.NORMAL
    style: CalloutStyle = CalloutStyle.PIN_BADGE
    color: str = "#f59e0b"
    text_color: str = "#ffffff"
    font_size: int = 28
    attached_clip_id: str | None = None
    keyframes: list[TransformKeyframe] = field(default_factory=list)
    font_family: str = DEFAULT_FONT_FAMILY
    bold: bool = True
    italic: bool = False
    align: TextAlign = TextAlign.CENTER
    stroke_color: str = "#000000"
    stroke_width: int = 0
    shadow_enabled: bool = True
    bg_opacity: float = 0.72
    letter_spacing: float = 0.0
    rotation_deg: float = 0.0

    def __post_init__(self) -> None:
        self.id = str(self.id) if self.id else uuid.uuid4().hex
        self.text = str(self.text)
        self.timeline_start = float(self.timeline_start)
        self.duration = float(self.duration)
        self.offset_x = float(self.offset_x)
        self.offset_y = float(self.offset_y)
        self.scale = float(self.scale)
        self.opacity = float(self.opacity)
        self.rotation_deg = _validate_rotation_deg(
            "CanvasCallout.rotation_deg", self.rotation_deg
        )
        self.blend_mode = BlendMode(self.blend_mode)
        self.style = CalloutStyle(self.style)
        self.color = str(self.color) if self.color else "#f59e0b"
        self.text_color = _normalize_optional_hex_rgb(self.text_color) or "#ffffff"
        self.font_size = int(self.font_size)
        self.attached_clip_id = (
            str(self.attached_clip_id) if self.attached_clip_id else None
        )
        raw_family = str(self.font_family).strip() if self.font_family else ""
        self.font_family = raw_family or DEFAULT_FONT_FAMILY
        self.bold = bool(self.bold)
        self.italic = bool(self.italic)
        self.align = TextAlign(self.align)
        raw_stroke = str(self.stroke_color).strip() if self.stroke_color else ""
        self.stroke_color = raw_stroke or "#000000"
        self.stroke_width = int(self.stroke_width)
        self.shadow_enabled = bool(self.shadow_enabled)

        if self.timeline_start < 0.0:
            raise ValueError(
                f"CanvasCallout.timeline_start must be >= 0, got {self.timeline_start}"
            )
        if self.duration <= 0.0:
            raise ValueError(
                f"CanvasCallout.duration must be > 0, got {self.duration}"
            )
        if self.scale <= 0.0:
            raise ValueError(f"CanvasCallout.scale must be > 0, got {self.scale}")
        if not (0.0 <= self.opacity <= 1.0):
            raise ValueError(
                f"CanvasCallout.opacity must be in [0.0, 1.0], got {self.opacity}"
            )
        if not (8 <= self.font_size <= 200):
            raise ValueError(
                f"CanvasCallout.font_size must be in [8, 200], got {self.font_size}"
            )
        if not (0 <= self.stroke_width <= MAX_STROKE_WIDTH):
            raise ValueError(
                f"CanvasCallout.stroke_width must be in [0, {MAX_STROKE_WIDTH}], got {self.stroke_width}"
            )
        self.bg_opacity = _clamp_validated_float(
            "CanvasCallout.bg_opacity", self.bg_opacity, 0.0, 1.0
        )
        self.letter_spacing = _clamp_validated_float(
            "CanvasCallout.letter_spacing",
            self.letter_spacing,
            MIN_LETTER_SPACING,
            MAX_LETTER_SPACING,
        )

        for kf in self.keyframes:
            if kf.time_offset < -1e-6 or kf.time_offset > self.duration + 1e-6:
                raise ValueError(
                    f"TransformKeyframe.time_offset {kf.time_offset} outside [0, {self.duration}]"
                )
            if kf.time_offset < 0.0:
                kf.time_offset = 0.0
            elif kf.time_offset > self.duration:
                kf.time_offset = self.duration
        self.keyframes.sort(key=lambda k: k.time_offset)

    @property
    def timeline_end(self) -> float:
        return self.timeline_start + self.duration

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "timeline_start": self.timeline_start,
            "duration": self.duration,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "scale": self.scale,
            "opacity": self.opacity,
            "blend_mode": self.blend_mode.value,
            "style": self.style.value,
            "color": self.color,
            "text_color": self.text_color,
            "font_size": self.font_size,
            "attached_clip_id": self.attached_clip_id,
            "keyframes": [kf.to_dict() for kf in self.keyframes],
            "font_family": self.font_family,
            "bold": self.bold,
            "italic": self.italic,
            "align": self.align.value,
            "stroke_color": self.stroke_color,
            "stroke_width": self.stroke_width,
            "shadow_enabled": self.shadow_enabled,
            "bg_opacity": self.bg_opacity,
            "letter_spacing": self.letter_spacing,
            "rotation_deg": self.rotation_deg,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CanvasCallout:
        raw_attached = data.get("attached_clip_id")
        callout_opacity = float(data.get("opacity", 1.0))
        keyframes_raw = data.get("keyframes", [])
        return cls(
            id=str(data["id"]) if data.get("id") else uuid.uuid4().hex,
            text=str(data.get("text", "Pin Label")),
            timeline_start=float(data.get("timeline_start", 0.0)),
            duration=float(data.get("duration", 3.0)),
            offset_x=float(data.get("offset_x", 0.0)),
            offset_y=float(data.get("offset_y", 0.0)),
            scale=float(data.get("scale", 1.0)),
            opacity=callout_opacity,
            blend_mode=BlendMode(data.get("blend_mode", BlendMode.NORMAL.value)),
            style=CalloutStyle(data.get("style", CalloutStyle.PIN_BADGE.value)),
            color=str(data.get("color", "#f59e0b")),
            text_color=str(data.get("text_color", "#ffffff")),
            font_size=int(data.get("font_size", 28)),
            attached_clip_id=str(raw_attached) if raw_attached else None,
            keyframes=[
                TransformKeyframe.from_dict(item, default_opacity=callout_opacity)
                for item in keyframes_raw
                if isinstance(item, dict)
            ],
            font_family=str(data.get("font_family", DEFAULT_FONT_FAMILY)),
            bold=bool(data.get("bold", True)),
            italic=bool(data.get("italic", False)),
            align=TextAlign(data.get("align", TextAlign.CENTER.value)),
            stroke_color=str(data.get("stroke_color", "#000000")),
            stroke_width=int(data.get("stroke_width", 0)),
            shadow_enabled=bool(data.get("shadow_enabled", True)),
            bg_opacity=float(data.get("bg_opacity", 0.72)),
            letter_spacing=float(data.get("letter_spacing", 0.0)),
            rotation_deg=float(data.get("rotation_deg", 0.0)),
        )


@dataclass(frozen=True)
class EvaluatedCallout:
    """World-space evaluated callout transform, opacity, and text color at a timeline timestamp."""

    callout: CanvasCallout
    offset_x: float
    offset_y: float
    scale: float
    opacity: float
    rotation_deg: float = 0.0
    text_color: str = "#ffffff"
    attached: bool = False

    @property
    def transform(self) -> Transform:
        rot = float(self.rotation_deg)
        while rot > MAX_ROTATION_DEG:
            rot -= 360.0
        while rot < MIN_ROTATION_DEG:
            rot += 360.0
        return Transform(
            scale=self.scale,
            offset_x=self.offset_x,
            offset_y=self.offset_y,
            rotation_deg=rot,
        )


@dataclass
class CutoutEffect:
    """Per-clip AI auto-cutout and neon body outline parameters."""

    enabled: bool = False
    mode: CutoutMode = CutoutMode.BODY
    remove_background: bool = True
    matte_path: str = ""
    outline_enabled: bool = False
    outline_color: str = "#00f5ff"
    outline_thickness: int = 6
    outline_glow: int = 12
    outline_opacity: float = 1.0
    matte_threshold: float = 0.5

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.mode = CutoutMode(self.mode)
        self.remove_background = bool(self.remove_background)
        self.matte_path = str(self.matte_path) if self.matte_path else ""
        self.outline_enabled = bool(self.outline_enabled)
        self.outline_color = str(self.outline_color).strip() if self.outline_color else "#00f5ff"
        if not self.outline_color:
            self.outline_color = "#00f5ff"
        self.outline_thickness = int(self.outline_thickness)
        self.outline_glow = int(self.outline_glow)
        self.outline_opacity = float(self.outline_opacity)
        self.matte_threshold = float(self.matte_threshold)

        if not (1 <= self.outline_thickness <= 24):
            raise ValueError(
                f"CutoutEffect.outline_thickness must be in [1, 24], got {self.outline_thickness}"
            )
        if not (0 <= self.outline_glow <= 32):
            raise ValueError(
                f"CutoutEffect.outline_glow must be in [0, 32], got {self.outline_glow}"
            )
        if self.outline_opacity < -1e-6 or self.outline_opacity > 1.0 + 1e-6:
            raise ValueError(
                f"CutoutEffect.outline_opacity must be in [0.0, 1.0], got {self.outline_opacity}"
            )
        self.outline_opacity = min(1.0, max(0.0, self.outline_opacity))
        if self.matte_threshold < 0.1 - 1e-6 or self.matte_threshold > 0.9 + 1e-6:
            raise ValueError(
                f"CutoutEffect.matte_threshold must be in [0.1, 0.9], got {self.matte_threshold}"
            )
        self.matte_threshold = min(0.9, max(0.1, self.matte_threshold))

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": self.mode.value,
            "remove_background": self.remove_background,
            "matte_path": self.matte_path,
            "outline_enabled": self.outline_enabled,
            "outline_color": self.outline_color,
            "outline_thickness": self.outline_thickness,
            "outline_glow": self.outline_glow,
            "outline_opacity": self.outline_opacity,
            "matte_threshold": self.matte_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CutoutEffect:
        return cls(
            enabled=bool(data.get("enabled", False)),
            mode=CutoutMode(data.get("mode", CutoutMode.BODY.value)),
            remove_background=bool(data.get("remove_background", True)),
            matte_path=str(data.get("matte_path", "")),
            outline_enabled=bool(data.get("outline_enabled", False)),
            outline_color=str(data.get("outline_color", "#00f5ff")),
            outline_thickness=int(data.get("outline_thickness", 6)),
            outline_glow=int(data.get("outline_glow", 12)),
            outline_opacity=float(data.get("outline_opacity", 1.0)),
            matte_threshold=float(data.get("matte_threshold", 0.5)),
        )


def _clamp_validated_float(name: str, value: float, low: float, high: float) -> float:
    fval = float(value)
    if fval < low - 1e-6 or fval > high + 1e-6:
        raise ValueError(f"{name} must be in [{low}, {high}], got {fval}")
    return min(high, max(low, fval))


@dataclass
class ColorGrade:
    """Per-clip color grading adjustments shared across preview and FFmpeg export."""

    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    vignette: float = 0.0
    brightness: float = 0.0
    temperature: float = 0.0
    tint: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    sharpness: float = 0.0

    def __post_init__(self) -> None:
        self.exposure = _clamp_validated_float("ColorGrade.exposure", self.exposure, -1.0, 1.0)
        self.contrast = _clamp_validated_float("ColorGrade.contrast", self.contrast, 0.0, 2.0)
        self.saturation = _clamp_validated_float("ColorGrade.saturation", self.saturation, 0.0, 2.0)
        self.vignette = _clamp_validated_float("ColorGrade.vignette", self.vignette, 0.0, 1.0)
        self.brightness = _clamp_validated_float("ColorGrade.brightness", self.brightness, -1.0, 1.0)
        self.temperature = _clamp_validated_float("ColorGrade.temperature", self.temperature, -1.0, 1.0)
        self.tint = _clamp_validated_float("ColorGrade.tint", self.tint, -1.0, 1.0)
        self.highlights = _clamp_validated_float("ColorGrade.highlights", self.highlights, -1.0, 1.0)
        self.shadows = _clamp_validated_float("ColorGrade.shadows", self.shadows, -1.0, 1.0)
        self.sharpness = _clamp_validated_float("ColorGrade.sharpness", self.sharpness, 0.0, 1.0)

    @property
    def is_identity(self) -> bool:
        return (
            abs(self.exposure) <= 1e-6
            and abs(self.contrast - 1.0) <= 1e-6
            and abs(self.saturation - 1.0) <= 1e-6
            and self.vignette <= 1e-6
            and abs(self.brightness) <= 1e-6
            and abs(self.temperature) <= 1e-6
            and abs(self.tint) <= 1e-6
            and abs(self.highlights) <= 1e-6
            and abs(self.shadows) <= 1e-6
            and self.sharpness <= 1e-6
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "exposure": self.exposure,
            "contrast": self.contrast,
            "saturation": self.saturation,
            "vignette": self.vignette,
            "brightness": self.brightness,
            "temperature": self.temperature,
            "tint": self.tint,
            "highlights": self.highlights,
            "shadows": self.shadows,
            "sharpness": self.sharpness,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColorGrade:
        return cls(
            exposure=float(data.get("exposure", 0.0)),
            contrast=float(data.get("contrast", 1.0)),
            saturation=float(data.get("saturation", 1.0)),
            vignette=float(data.get("vignette", 0.0)),
            brightness=float(data.get("brightness", 0.0)),
            temperature=float(data.get("temperature", 0.0)),
            tint=float(data.get("tint", 0.0)),
            highlights=float(data.get("highlights", 0.0)),
            shadows=float(data.get("shadows", 0.0)),
            sharpness=float(data.get("sharpness", 0.0)),
        )


@dataclass
class VideoFx:
    """Per-clip CapCut-style creative effects shared across preview and FFmpeg export."""

    rgb_split: float = 0.0
    glitch: float = 0.0
    zoom_blur: float = 0.0

    def __post_init__(self) -> None:
        self.rgb_split = float(self.rgb_split)
        self.glitch = float(self.glitch)
        self.zoom_blur = float(self.zoom_blur)

        for name, val in (
            ("rgb_split", self.rgb_split),
            ("glitch", self.glitch),
            ("zoom_blur", self.zoom_blur),
        ):
            if val < -1e-6 or val > 1.0 + 1e-6:
                raise ValueError(f"VideoFx.{name} must be in [0.0, 1.0], got {val}")

        self.rgb_split = min(1.0, max(0.0, self.rgb_split))
        self.glitch = min(1.0, max(0.0, self.glitch))
        self.zoom_blur = min(1.0, max(0.0, self.zoom_blur))

    @property
    def is_identity(self) -> bool:
        return (
            self.rgb_split <= 1e-6
            and self.glitch <= 1e-6
            and self.zoom_blur <= 1e-6
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "rgb_split": self.rgb_split,
            "glitch": self.glitch,
            "zoom_blur": self.zoom_blur,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoFx:
        return cls(
            rgb_split=float(data.get("rgb_split", 0.0)),
            glitch=float(data.get("glitch", 0.0)),
            zoom_blur=float(data.get("zoom_blur", 0.0)),
        )


@dataclass
class Clip:
    """A media clip placed on a timeline track."""

    source_path: str
    timeline_start: float = 0.0
    duration: float = 1.0
    source_in: float = 0.0
    opacity: float = 1.0
    blend_mode: BlendMode = BlendMode.NORMAL
    transform: Transform = field(default_factory=Transform)
    has_audio: bool = False
    volume: float = 1.0
    muted: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    keyframes: list[TransformKeyframe] = field(default_factory=list)
    cutout: CutoutEffect = field(default_factory=CutoutEffect)
    color_grade: ColorGrade = field(default_factory=ColorGrade)
    video_fx: VideoFx = field(default_factory=VideoFx)
    speed: float = 1.0
    reversed: bool = False
    smooth_slow_mo: SmoothSlowMoMode = SmoothSlowMoMode.OFF
    preserve_pitch: bool = True

    def __post_init__(self) -> None:
        if not self.source_path:
            raise ValueError("Clip.source_path must not be empty")
        self.timeline_start = float(self.timeline_start)
        self.duration = float(self.duration)
        self.source_in = float(self.source_in)
        self.opacity = float(self.opacity)
        self.volume = float(self.volume)
        self.speed = _clamp_validated_float("Clip.speed", self.speed, MIN_CLIP_SPEED, MAX_CLIP_SPEED)
        self.reversed = bool(self.reversed)
        self.smooth_slow_mo = SmoothSlowMoMode(self.smooth_slow_mo)
        self.preserve_pitch = bool(self.preserve_pitch)
        self.blend_mode = BlendMode(self.blend_mode)
        if isinstance(self.cutout, dict):
            self.cutout = CutoutEffect.from_dict(self.cutout)
        if isinstance(self.color_grade, dict):
            self.color_grade = ColorGrade.from_dict(self.color_grade)
        if isinstance(self.video_fx, dict):
            self.video_fx = VideoFx.from_dict(self.video_fx)
        if self.timeline_start < 0.0:
            raise ValueError(f"Clip.timeline_start must be >= 0, got {self.timeline_start}")
        if self.duration <= 0.0:
            raise ValueError(f"Clip.duration must be > 0, got {self.duration}")
        if self.source_in < 0.0:
            raise ValueError(f"Clip.source_in must be >= 0, got {self.source_in}")
        if not (0.0 <= self.opacity <= 1.0):
            raise ValueError(f"Clip.opacity must be in [0.0, 1.0], got {self.opacity}")
        if self.volume < 0.0:
            raise ValueError(f"Clip.volume must be >= 0, got {self.volume}")

        for kf in self.keyframes:
            if kf.time_offset < -1e-6 or kf.time_offset > self.duration + 1e-6:
                raise ValueError(
                    f"TransformKeyframe.time_offset {kf.time_offset} outside [0, {self.duration}]"
                )
            if kf.time_offset < 0.0:
                kf.time_offset = 0.0
            elif kf.time_offset > self.duration:
                kf.time_offset = self.duration
        self.keyframes.sort(key=lambda k: k.time_offset)

    @property
    def timeline_end(self) -> float:
        return self.timeline_start + self.duration

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_path": self.source_path,
            "timeline_start": self.timeline_start,
            "duration": self.duration,
            "source_in": self.source_in,
            "opacity": self.opacity,
            "blend_mode": self.blend_mode.value,
            "transform": self.transform.to_dict(),
            "has_audio": self.has_audio,
            "volume": self.volume,
            "muted": self.muted,
            "keyframes": [kf.to_dict() for kf in self.keyframes],
            "cutout": self.cutout.to_dict(),
            "color_grade": self.color_grade.to_dict(),
            "video_fx": self.video_fx.to_dict(),
            "speed": self.speed,
            "reversed": self.reversed,
            "smooth_slow_mo": self.smooth_slow_mo.value,
            "preserve_pitch": self.preserve_pitch,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Clip:
        transform_raw = data.get("transform")
        transform = (
            Transform.from_dict(transform_raw)
            if isinstance(transform_raw, dict)
            else Transform()
        )
        cutout_raw = data.get("cutout")
        cutout = (
            CutoutEffect.from_dict(cutout_raw)
            if isinstance(cutout_raw, dict)
            else CutoutEffect()
        )
        color_grade_raw = data.get("color_grade")
        color_grade = (
            ColorGrade.from_dict(color_grade_raw)
            if isinstance(color_grade_raw, dict)
            else ColorGrade()
        )
        video_fx_raw = data.get("video_fx")
        video_fx = (
            VideoFx.from_dict(video_fx_raw)
            if isinstance(video_fx_raw, dict)
            else VideoFx()
        )
        clip_opacity = float(data.get("opacity", 1.0))
        keyframes_raw = data.get("keyframes", [])
        return cls(
            id=str(data["id"]) if "id" in data else uuid.uuid4().hex,
            source_path=str(data["source_path"]),
            timeline_start=float(data.get("timeline_start", 0.0)),
            duration=float(data.get("duration", 1.0)),
            source_in=float(data.get("source_in", 0.0)),
            opacity=clip_opacity,
            blend_mode=BlendMode(data.get("blend_mode", BlendMode.NORMAL.value)),
            transform=transform,
            has_audio=bool(data.get("has_audio", False)),
            volume=float(data.get("volume", 1.0)),
            muted=bool(data.get("muted", False)),
            keyframes=[
                TransformKeyframe.from_dict(item, default_opacity=clip_opacity)
                for item in keyframes_raw
                if isinstance(item, dict)
            ],
            cutout=cutout,
            color_grade=color_grade,
            video_fx=video_fx,
            speed=float(data.get("speed", 1.0)),
            reversed=bool(data.get("reversed", False)),
            smooth_slow_mo=SmoothSlowMoMode(
                data.get("smooth_slow_mo", SmoothSlowMoMode.OFF.value)
            ),
            preserve_pitch=bool(data.get("preserve_pitch", True)),
        )


def clip_source_span(clip: Clip, *, is_image: bool = False) -> float:
    """Return the source media span in seconds consumed by clip."""
    if is_image:
        return clip.duration
    return clip.duration * clip.speed


def clip_timeline_to_source_time(
    clip: Clip,
    timeline_time: float,
    *,
    is_image: bool = False,
) -> float:
    """Map a timeline timestamp onto the underlying source timestamp accounting for speed & reverse."""
    if is_image:
        return 0.0
    local_t = min(clip.duration, max(0.0, float(timeline_time) - clip.timeline_start))
    span = clip.duration * clip.speed
    if clip.reversed:
        raw = clip.source_in + span - local_t * clip.speed
    else:
        raw = clip.source_in + local_t * clip.speed
    hi = clip.source_in + span
    return max(0.0, min(hi, max(clip.source_in, raw)))


def _evaluate_keyframes_transform(
    keyframes: Sequence[TransformKeyframe],
    base_transform: Transform,
    timeline_start: float,
    timeline_time: float,
) -> Transform:
    """Evaluate a Transform at timeline_time via piecewise-linear keyframe interpolation."""
    if not keyframes:
        return Transform(
            scale=base_transform.scale,
            offset_x=base_transform.offset_x,
            offset_y=base_transform.offset_y,
            rotation_deg=base_transform.rotation_deg,
        )

    local_t = float(timeline_time) - timeline_start
    if len(keyframes) == 1 or local_t <= keyframes[0].time_offset:
        first = keyframes[0]
        return Transform(
            scale=first.scale,
            offset_x=first.offset_x,
            offset_y=first.offset_y,
            rotation_deg=first.rotation_deg,
        )
    if local_t >= keyframes[-1].time_offset:
        last = keyframes[-1]
        return Transform(
            scale=last.scale,
            offset_x=last.offset_x,
            offset_y=last.offset_y,
            rotation_deg=last.rotation_deg,
        )

    for idx in range(len(keyframes) - 1):
        k0 = keyframes[idx]
        k1 = keyframes[idx + 1]
        if k0.time_offset <= local_t <= k1.time_offset:
            dt = k1.time_offset - k0.time_offset
            if dt <= 1e-9:
                return Transform(
                    scale=k1.scale,
                    offset_x=k1.offset_x,
                    offset_y=k1.offset_y,
                    rotation_deg=k1.rotation_deg,
                )
            alpha = (local_t - k0.time_offset) / dt
            return Transform(
                scale=k0.scale + (k1.scale - k0.scale) * alpha,
                offset_x=k0.offset_x + (k1.offset_x - k0.offset_x) * alpha,
                offset_y=k0.offset_y + (k1.offset_y - k0.offset_y) * alpha,
                rotation_deg=k0.rotation_deg + (k1.rotation_deg - k0.rotation_deg) * alpha,
            )

    last = keyframes[-1]
    return Transform(
        scale=last.scale,
        offset_x=last.offset_x,
        offset_y=last.offset_y,
        rotation_deg=last.rotation_deg,
    )


def _evaluate_keyframes_opacity(
    keyframes: Sequence[TransformKeyframe],
    base_opacity: float,
    timeline_start: float,
    timeline_time: float,
) -> float:
    """Evaluate opacity at timeline_time via piecewise-linear keyframe interpolation."""
    if not keyframes:
        return float(base_opacity)

    local_t = float(timeline_time) - timeline_start
    if len(keyframes) == 1 or local_t <= keyframes[0].time_offset:
        return min(1.0, max(0.0, float(keyframes[0].opacity)))
    if local_t >= keyframes[-1].time_offset:
        return min(1.0, max(0.0, float(keyframes[-1].opacity)))

    for idx in range(len(keyframes) - 1):
        k0 = keyframes[idx]
        k1 = keyframes[idx + 1]
        if k0.time_offset <= local_t <= k1.time_offset:
            dt = k1.time_offset - k0.time_offset
            if dt <= 1e-9:
                return min(1.0, max(0.0, float(k1.opacity)))
            alpha = (local_t - k0.time_offset) / dt
            return min(1.0, max(0.0, k0.opacity + (k1.opacity - k0.opacity) * alpha))

    return min(1.0, max(0.0, float(keyframes[-1].opacity)))


def evaluate_clip_transform(clip: Clip, timeline_time: float) -> Transform:
    """Evaluate a clip's Transform at timeline_time via piecewise-linear keyframe interpolation."""
    return _evaluate_keyframes_transform(
        clip.keyframes,
        clip.transform,
        clip.timeline_start,
        timeline_time,
    )


def evaluate_clip_opacity(clip: Clip, timeline_time: float) -> float:
    """Evaluate a clip's opacity at timeline_time via piecewise-linear keyframe interpolation."""
    return _evaluate_keyframes_opacity(
        clip.keyframes,
        clip.opacity,
        clip.timeline_start,
        timeline_time,
    )


def evaluate_callout_local_transform(callout: CanvasCallout, timeline_time: float) -> Transform:
    """Evaluate a callout's local Transform at timeline_time via piecewise-linear keyframes."""
    return _evaluate_keyframes_transform(
        callout.keyframes,
        Transform(
            scale=callout.scale,
            offset_x=callout.offset_x,
            offset_y=callout.offset_y,
            rotation_deg=callout.rotation_deg,
        ),
        callout.timeline_start,
        timeline_time,
    )


def evaluate_callout_local_opacity(callout: CanvasCallout, timeline_time: float) -> float:
    """Evaluate a callout's local opacity at timeline_time via piecewise-linear keyframes."""
    return _evaluate_keyframes_opacity(
        callout.keyframes,
        callout.opacity,
        callout.timeline_start,
        timeline_time,
    )


def callout_has_animated_text_color(callout: CanvasCallout) -> bool:
    """Return True when the callout defines keyframes that transition across >= 2 distinct colors."""
    colors = {kf.text_color for kf in callout.keyframes if kf.text_color is not None}
    return len(colors) >= 2


def evaluate_callout_text_color(callout: CanvasCallout, timeline_time: float) -> str:
    """Evaluate a callout's RGB text color '#rrggbb' via linear interpolation of pinned colors."""
    color_kfs = [kf for kf in callout.keyframes if kf.text_color is not None]
    if not color_kfs:
        return _normalize_optional_hex_rgb(callout.text_color) or "#ffffff"

    local_t = float(timeline_time) - callout.timeline_start
    if len(color_kfs) == 1 or local_t <= color_kfs[0].time_offset:
        return str(color_kfs[0].text_color)
    if local_t >= color_kfs[-1].time_offset:
        return str(color_kfs[-1].text_color)

    for idx in range(len(color_kfs) - 1):
        k0 = color_kfs[idx]
        k1 = color_kfs[idx + 1]
        if k0.time_offset <= local_t <= k1.time_offset:
            dt = k1.time_offset - k0.time_offset
            if dt <= 1e-9:
                return str(k1.text_color)
            alpha = (local_t - k0.time_offset) / dt
            r0, g0, b0 = parse_hex_rgb(str(k0.text_color))
            r1, g1, b1 = parse_hex_rgb(str(k1.text_color))
            return format_hex_rgb(
                round(r0 + (r1 - r0) * alpha),
                round(g0 + (g1 - g0) * alpha),
                round(b0 + (b1 - b0) * alpha),
            )

    return str(color_kfs[-1].text_color)


def is_clip_active_at_time(
    clip: Clip,
    timeline_time: float,
    track_clips: Sequence[Clip] | None = None,
) -> bool:
    """Return True on [start, end) and at exact end when no contiguous next clip starts there."""
    t = float(timeline_time)
    if clip.timeline_start <= t < clip.timeline_end:
        return True
    if abs(t - clip.timeline_end) <= 1e-6:
        if track_clips is not None and any(
            other.id != clip.id and (other.timeline_start <= t < other.timeline_end)
            for other in track_clips
        ):
            return False
        return True
    return False


def is_callout_active_at_time(callout: CanvasCallout, timeline_time: float) -> bool:
    """Return True on [start, end) and at exact timeline_end (inclusive endpoint parity)."""
    t = float(timeline_time)
    if callout.timeline_start <= t < callout.timeline_end:
        return True
    return abs(t - callout.timeline_end) <= 1e-6


def resolve_callout_attachment(
    callout: CanvasCallout,
    project: Project,
) -> tuple[Track, Clip] | None:
    """Resolve callout.attached_clip_id against visible video tracks, or return None."""
    if not callout.attached_clip_id:
        return None
    for track in project.tracks:
        if track.kind is not TrackKind.VIDEO or not track.visible:
            continue
        for clip in track.clips:
            if clip.id == callout.attached_clip_id:
                return track, clip
    return None


def evaluate_callout_state(
    callout: CanvasCallout,
    project: Project,
    timeline_time: float,
) -> EvaluatedCallout | None:
    """Evaluate callout world position, scale, rotation, opacity, and text color at timeline_time."""
    if not is_callout_active_at_time(callout, timeline_time):
        return None

    local_tf = evaluate_callout_local_transform(callout, timeline_time)
    local_op = evaluate_callout_local_opacity(callout, timeline_time)
    eval_color = evaluate_callout_text_color(callout, timeline_time)
    resolved = resolve_callout_attachment(callout, project)
    if resolved is None:
        return EvaluatedCallout(
            callout=callout,
            offset_x=local_tf.offset_x,
            offset_y=local_tf.offset_y,
            scale=local_tf.scale,
            opacity=local_op,
            rotation_deg=local_tf.rotation_deg,
            text_color=eval_color,
            attached=False,
        )

    _track, clip = resolved
    clip_tf = evaluate_clip_transform(clip, timeline_time)
    clip_op = evaluate_clip_opacity(clip, timeline_time)
    lx = local_tf.offset_x * clip_tf.scale
    ly = local_tf.offset_y * clip_tf.scale
    if abs(clip_tf.rotation_deg) > 1e-9:
        theta = math.radians(clip_tf.rotation_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        world_x = clip_tf.offset_x + (lx * cos_t - ly * sin_t)
        world_y = clip_tf.offset_y + (lx * sin_t + ly * cos_t)
    else:
        world_x = clip_tf.offset_x + lx
        world_y = clip_tf.offset_y + ly
    eff_scale = max(1e-4, local_tf.scale * clip_tf.scale)
    eff_opacity = min(1.0, max(0.0, local_op * clip_op))
    world_rotation = clip_tf.rotation_deg + local_tf.rotation_deg
    return EvaluatedCallout(
        callout=callout,
        offset_x=world_x,
        offset_y=world_y,
        scale=eff_scale,
        opacity=eff_opacity,
        rotation_deg=world_rotation,
        text_color=eval_color,
        attached=True,
    )


@dataclass
class Track:
    """A single video or audio timeline track."""

    name: str
    kind: TrackKind = TrackKind.VIDEO
    clips: list[Clip] = field(default_factory=list)
    muted: bool = False
    visible: bool = True
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Track.name must not be empty")
        self.kind = TrackKind(self.kind)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind.value,
            "muted": self.muted,
            "visible": self.visible,
            "clips": [clip.to_dict() for clip in self.clips],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Track:
        clips_raw = data.get("clips", [])
        return cls(
            id=str(data["id"]) if "id" in data else uuid.uuid4().hex,
            name=str(data["name"]),
            kind=TrackKind(data.get("kind", TrackKind.VIDEO.value)),
            muted=bool(data.get("muted", False)),
            visible=bool(data.get("visible", True)),
            clips=[Clip.from_dict(item) for item in clips_raw],
        )


@dataclass
class Project:
    """Root timeline document model."""

    name: str = "Untitled Project"
    resolution: ResolutionPreset = ResolutionPreset.HD_720P
    fps: int = 30
    tracks: list[Track] = field(default_factory=list)
    markers: list[TimelineMarker] = field(default_factory=list)
    callouts: list[CanvasCallout] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.resolution = ResolutionPreset(self.resolution)
        self.fps = int(self.fps)
        if self.fps not in SUPPORTED_FPS:
            raise ValueError(f"Project.fps must be one of {SUPPORTED_FPS}, got {self.fps}")
        video_count = sum(1 for t in self.tracks if t.kind is TrackKind.VIDEO)
        audio_count = sum(1 for t in self.tracks if t.kind is TrackKind.AUDIO)
        if video_count > MAX_VIDEO_TRACKS:
            raise ValueError(f"At most {MAX_VIDEO_TRACKS} video tracks allowed, got {video_count}")
        if audio_count > MAX_AUDIO_TRACKS:
            raise ValueError(f"At most {MAX_AUDIO_TRACKS} audio tracks allowed, got {audio_count}")
        self.markers.sort(key=lambda m: (m.time_sec, m.id))

    @property
    def duration(self) -> float:
        """Total timeline duration in seconds across active tracks and callouts."""
        end = 0.0
        for track in self.tracks:
            if track.kind is TrackKind.VIDEO and not track.visible:
                continue
            for clip in track.clips:
                if clip.timeline_end > end:
                    end = clip.timeline_end
        for callout in self.callouts:
            if callout.timeline_end > end:
                end = callout.timeline_end
        return end

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "resolution": self.resolution.value,
            "fps": self.fps,
            "tracks": [track.to_dict() for track in self.tracks],
            "markers": [marker.to_dict() for marker in self.markers],
            "callouts": [callout.to_dict() for callout in self.callouts],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Project:
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported project schema_version: {version!r} (expected {SCHEMA_VERSION})"
            )
        tracks_raw = data.get("tracks", [])
        markers_raw = data.get("markers", [])
        callouts_raw = data.get("callouts", [])
        return cls(
            name=str(data.get("name", "Untitled Project")),
            resolution=ResolutionPreset(data.get("resolution", ResolutionPreset.HD_720P.value)),
            fps=int(data.get("fps", 30)),
            tracks=[Track.from_dict(item) for item in tracks_raw],
            markers=[
                TimelineMarker.from_dict(item)
                for item in markers_raw
                if isinstance(item, dict)
            ],
            callouts=[
                CanvasCallout.from_dict(item)
                for item in callouts_raw
                if isinstance(item, dict)
            ],
        )

    def save_json(self, path: str | Path) -> Path:
        """Serialize the project to a human-readable .lcut.json file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> Project:
        """Load and validate a project from a .lcut.json file."""
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Project JSON root must be an object")
        return cls.from_dict(data)
