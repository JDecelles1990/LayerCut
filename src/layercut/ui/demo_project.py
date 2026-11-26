"""Synthetic 2-layer screen-blend demo generator using FFmpeg for immediate testing."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from layercut.core.editing import create_default_project
from layercut.core.media_probe import MediaInfo, probe_media
from layercut.core.models import BlendMode, Clip, Project, ResolutionPreset, Transform
from layercut.paths import find_ffmpeg, subprocess_creationflags


def _run_ffmpeg(cmd: list[str]) -> None:
    subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        creationflags=subprocess_creationflags(),
    )


def build_demo_project(target_dir: Path | None = None) -> tuple[Project, list[MediaInfo], Path]:
    """Synthesize two 3-second 720p clips and return a 2-layer screen-blend demo Project."""
    if target_dir is None:
        out_dir = Path(tempfile.mkdtemp(prefix="layercut_demo_"))
    else:
        out_dir = Path(target_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = find_ffmpeg()
    base_path = out_dir / "demo_base.mp4"
    overlay_path = out_dir / "demo_overlay.mp4"

    _run_ffmpeg(
        [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=30:duration=3.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3.0",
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
            str(base_path),
        ]
    )

    _run_ffmpeg(
        [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#3399CC:s=1280x720:r=30:d=3.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=48000:duration=3.0",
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
            str(overlay_path),
        ]
    )

    base_info = probe_media(base_path)
    overlay_info = probe_media(overlay_path)

    project = create_default_project(
        name="LayerCut Demo (Screen Blend)",
        resolution=ResolutionPreset.HD_720P,
        fps=30,
    )
    project.tracks[0].clips.append(
        Clip(
            source_path=str(base_path),
            timeline_start=0.0,
            duration=3.0,
            source_in=0.0,
            opacity=1.0,
            blend_mode=BlendMode.NORMAL,
            has_audio=base_info.has_audio,
            volume=0.8,
        )
    )
    project.tracks[1].clips.append(
        Clip(
            source_path=str(overlay_path),
            timeline_start=0.0,
            duration=3.0,
            source_in=0.0,
            opacity=0.75,
            blend_mode=BlendMode.SCREEN,
            transform=Transform(scale=0.85, offset_x=0.0, offset_y=0.0),
            has_audio=overlay_info.has_audio,
            volume=0.5,
        )
    )
    return project, [base_info, overlay_info], out_dir


class DemoSynthesisWorker(QThread):
    """Background thread synthesizing the demo project clips without blocking the UI."""

    demoReady = Signal(object, list, object)
    demoFailed = Signal(str)

    def run(self) -> None:
        try:
            project, media_list, temp_dir = build_demo_project()
        except Exception as exc:
            self.demoFailed.emit(str(exc))
            return
        self.demoReady.emit(project, media_list, temp_dir)
