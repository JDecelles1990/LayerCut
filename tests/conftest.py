"""Shared pytest fixtures for generating deterministic synthetic media in tmp_path."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from layercut.paths import find_ffmpeg, subprocess_creationflags


@pytest.fixture
def make_color_clip(tmp_path: Path) -> Callable[..., Path]:
    """Generate a deterministic synthetic solid-color MP4 with sine audio in tmp_path."""

    def _factory(
        filename: str,
        color_hex: str,
        *,
        duration: float = 2.0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        freq_hz: int = 440,
    ) -> Path:
        out_path = tmp_path / filename
        ffmpeg = find_ffmpeg()
        cmd = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color_hex}:s={width}x{height}:r={fps}:d={duration:.6f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq_hz}:sample_rate=48000:duration={duration:.6f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_path),
        ]
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            creationflags=subprocess_creationflags(),
        )
        return out_path

    return _factory


@pytest.fixture
def make_testsrc_clip(tmp_path: Path) -> Callable[..., Path]:
    """Generate a deterministic synthetic testsrc2 MP4 with sine audio in tmp_path."""

    def _factory(
        filename: str = "testsrc.mp4",
        *,
        duration: float = 2.0,
        width: int = 640,
        height: int = 360,
        fps: int = 30,
    ) -> Path:
        out_path = tmp_path / filename
        ffmpeg = find_ffmpeg()
        cmd = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration={duration:.6f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=523:sample_rate=48000:duration={duration:.6f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_path),
        ]
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            creationflags=subprocess_creationflags(),
        )
        return out_path

    return _factory


@pytest.fixture
def make_png_image(tmp_path: Path) -> Callable[..., Path]:
    """Generate a deterministic synthetic PNG image in tmp_path."""

    def _factory(
        filename: str = "still.png",
        color_hex: str = "#22AA66",
        *,
        width: int = 320,
        height: int = 180,
    ) -> Path:
        out_path = tmp_path / filename
        ffmpeg = find_ffmpeg()
        cmd = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color_hex}:s={width}x{height}:d=0.04",
            "-frames:v",
            "1",
            str(out_path),
        ]
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            creationflags=subprocess_creationflags(),
        )
        return out_path

    return _factory
