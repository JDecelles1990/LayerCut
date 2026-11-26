"""FFprobe wrapper for extracting media duration, fps, resolution, and audio presence."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from layercut.paths import find_ffprobe, subprocess_creationflags

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
IMAGE_CODECS = frozenset({"png", "mjpeg", "bmp", "webp"})


class MediaProbeError(RuntimeError):
    """Raised when ffprobe cannot inspect a media file."""


@dataclass(frozen=True)
class MediaInfo:
    """Extracted metadata for a video, image, or audio media asset."""

    path: Path
    duration: float
    fps: float
    width: int
    height: int
    has_audio: bool
    has_video: bool
    is_image: bool
    rotation: int = 0


def normalize_rotation_ccw(degrees: float | int) -> int:
    """Normalize an angle in counter-clockwise degrees to {0, 90, 180, 270}."""
    return (int(round(float(degrees) / 90.0)) * 90) % 360


def _extract_stream_rotation(video_stream: dict[str, Any] | None) -> int:
    """Extract normalized CCW rotation from ffprobe displaymatrix side data or legacy rotate tag."""
    if video_stream is None:
        return 0

    side_data_list = video_stream.get("side_data_list")
    if isinstance(side_data_list, list):
        for item in side_data_list:
            if not isinstance(item, dict):
                continue
            sd_type = str(item.get("side_data_type", "")).lower()
            if "rotation" in item and (not sd_type or sd_type == "display matrix"):
                try:
                    return normalize_rotation_ccw(float(item["rotation"]))
                except (TypeError, ValueError):
                    pass

    tags = video_stream.get("tags")
    if isinstance(tags, dict):
        for key, value in tags.items():
            if str(key).lower() == "rotate":
                try:
                    return normalize_rotation_ccw(-float(value))
                except (TypeError, ValueError):
                    pass

    return 0


def _parse_fps(rate_str: str | None) -> float:
    """Parse an ffprobe rational frame rate string such as '30000/1001' or '30/1'."""
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    try:
        frac = Fraction(rate_str)
    except (ValueError, ZeroDivisionError):
        return 0.0
    return float(frac) if frac > 0 else 0.0


def _parse_duration(value: str | float | int | None) -> float:
    """Parse a numeric duration string safely, returning 0.0 when unavailable."""
    if value is None or value == "N/A":
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, parsed)


def probe_media(path: str | Path, ffprobe_bin: str | Path | None = None) -> MediaInfo:
    """Run ffprobe on a media file and return normalized MediaInfo."""
    file_path = Path(path)
    if not file_path.is_file():
        raise MediaProbeError(f"Media file does not exist: {file_path}")

    ffprobe_exe = Path(ffprobe_bin) if ffprobe_bin is not None else find_ffprobe()
    cmd = [
        str(ffprobe_exe),
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(file_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=subprocess_creationflags(),
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise MediaProbeError(f"ffprobe failed for '{file_path}': {detail}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProbeError(f"Invalid ffprobe JSON output for '{file_path}'") from exc

    streams = payload.get("streams", [])
    fmt = payload.get("format", {})

    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video"),
        None,
    )
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    has_video = video_stream is not None
    has_audio = len(audio_streams) > 0
    if not has_video and not has_audio:
        raise MediaProbeError(f"No video or audio streams found in '{file_path}'")

    suffix = file_path.suffix.lower()
    codec_name = str(video_stream.get("codec_name", "")).lower() if video_stream else ""
    nb_frames = str(video_stream.get("nb_frames", "")) if video_stream else ""
    is_image = bool(
        has_video
        and not has_audio
        and (
            suffix in IMAGE_EXTENSIONS
            or (codec_name in IMAGE_CODECS and nb_frames in ("", "1", "N/A"))
        )
    )

    rotation = _extract_stream_rotation(video_stream)
    width = int(video_stream.get("width", 0)) if video_stream else 0
    height = int(video_stream.get("height", 0)) if video_stream else 0
    if rotation in (90, 270):
        width, height = height, width

    fps = 0.0
    if video_stream and not is_image:
        fps = _parse_fps(video_stream.get("avg_frame_rate")) or _parse_fps(
            video_stream.get("r_frame_rate")
        )

    duration = _parse_duration(fmt.get("duration"))
    if duration == 0.0 and video_stream:
        duration = _parse_duration(video_stream.get("duration"))
    if duration == 0.0 and audio_streams:
        duration = _parse_duration(audio_streams[0].get("duration"))
    if is_image:
        duration = 0.0

    return MediaInfo(
        path=file_path,
        duration=duration,
        fps=fps,
        width=width,
        height=height,
        has_audio=has_audio,
        has_video=has_video,
        is_image=is_image,
        rotation=rotation,
    )
