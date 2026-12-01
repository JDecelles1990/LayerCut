"""Headless FFmpeg export runner with NVENC probe, fallback, progress parsing, and cancel."""

from __future__ import annotations

import functools
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from layercut.core.media_probe import probe_media
from layercut.core.models import Project, TrackKind
from layercut.paths import find_ffmpeg, subprocess_creationflags
from layercut.render.ffmpeg_builder import build_export_command

FILTER_COMPLEX_SPILL_CHARS = 20_000


class ExportError(RuntimeError):
    """Raised when FFmpeg export fails."""


class ExportCancelledError(ExportError):
    """Raised when an active FFmpeg export is cancelled."""


@dataclass(frozen=True)
class ExportProgress:
    """Progress snapshot emitted while FFmpeg renders."""

    out_time_seconds: float
    total_seconds: float
    fraction: float
    elapsed_seconds: float
    encoder: str


@dataclass(frozen=True)
class ExportResult:
    """Metadata describing a completed export."""

    output_path: Path
    encoder_used: str
    elapsed_seconds: float
    duration_seconds: float


@functools.lru_cache(maxsize=4)
def _probe_nvenc_cached(ffmpeg_path_str: str) -> bool:
    cmd = [
        ffmpeg_path_str,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.04",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=subprocess_creationflags(),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def probe_nvenc_available(ffmpeg_bin: str | Path | None = None) -> bool:
    """Return True if FFmpeg can actually initialize and encode a frame with h264_nvenc."""
    ffmpeg_exe = Path(ffmpeg_bin) if ffmpeg_bin is not None else find_ffmpeg()
    return _probe_nvenc_cached(str(ffmpeg_exe.resolve()))


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    """Gracefully terminate an FFmpeg subprocess, escalating to kill if unresponsive."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)
    except OSError:
        pass


def _prepare_filter_complex_spill(
    cmd: list[str],
    output_file: Path,
    *,
    threshold_chars: int = FILTER_COMPLEX_SPILL_CHARS,
) -> tuple[list[str], Path | None]:
    """Spill long -filter_complex args to a plain UTF-8 script file using FFmpeg -/filter_complex."""
    if "-filter_complex" not in cmd:
        return cmd, None
    total_chars = sum(len(arg) + 1 for arg in cmd)
    if total_chars < int(threshold_chars):
        return cmd, None
    fc_idx = cmd.index("-filter_complex")
    if fc_idx + 1 >= len(cmd):
        return cmd, None
    spill_path = output_file.with_name(f"{output_file.stem}.{uuid.uuid4().hex[:8]}.fc.txt")
    spill_path.parent.mkdir(parents=True, exist_ok=True)
    spill_path.write_text(cmd[fc_idx + 1], encoding="utf-8")
    exec_cmd = [*cmd[:fc_idx], "-/filter_complex", str(spill_path), *cmd[fc_idx + 2 :]]
    return exec_cmd, spill_path


def _run_ffmpeg_encode(
    cmd: list[str],
    output_file: Path,
    total_duration: float,
    encoder: str,
    start_wall: float,
    on_progress: Callable[[ExportProgress], None] | None,
    cancel_event: threading.Event | None,
) -> tuple[int, str]:
    """Execute one FFmpeg encode invocation with live progress parsing and cancellation."""
    exec_cmd, spill_path = _prepare_filter_complex_spill(cmd, output_file)
    try:
        proc = subprocess.Popen(
            exec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess_creationflags(),
        )
    except Exception:
        if spill_path is not None:
            spill_path.unlink(missing_ok=True)
        raise

    stderr_chunks: list[str] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_chunks.append(line)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    done_event = threading.Event()
    cancelled = False

    def _watch_cancel() -> None:
        nonlocal cancelled
        if cancel_event is None:
            return
        while not done_event.is_set():
            if cancel_event.is_set():
                cancelled = True
                _terminate_process(proc)
                return
            done_event.wait(0.05)

    cancel_thread: threading.Thread | None = None
    if cancel_event is not None:
        cancel_thread = threading.Thread(target=_watch_cancel, daemon=True)
        cancel_thread.start()

    try:
        assert proc.stdout is not None
        out_time_sec = 0.0
        for raw_line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _terminate_process(proc)
                break

            line = raw_line.strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)

            if key == "out_time_us":
                try:
                    out_time_sec = max(0.0, int(value) / 1_000_000.0)
                except ValueError:
                    continue
            elif key == "out_time_ms":
                # Some FFmpeg builds emit microseconds under out_time_ms as well, or ms;
                # only use as fallback when out_time_us wasn't emitted.
                try:
                    out_time_sec = max(0.0, int(value) / 1_000_000.0)
                except ValueError:
                    continue
            elif key == "progress":
                elapsed = time.monotonic() - start_wall
                if value == "end":
                    out_time_sec = total_duration
                    fraction = 1.0
                else:
                    fraction = min(1.0, max(0.0, out_time_sec / total_duration))
                if on_progress is not None:
                    on_progress(
                        ExportProgress(
                            out_time_seconds=out_time_sec,
                            total_seconds=total_duration,
                            fraction=fraction,
                            elapsed_seconds=elapsed,
                            encoder=encoder,
                        )
                    )

        returncode = proc.wait()
    finally:
        done_event.set()
        if cancel_thread is not None:
            cancel_thread.join(timeout=1.0)
        stderr_thread.join(timeout=1.0)
        if spill_path is not None:
            spill_path.unlink(missing_ok=True)

    if cancelled or (cancel_event is not None and cancel_event.is_set()):
        output_file.unlink(missing_ok=True)
        raise ExportCancelledError("Export cancelled by user")

    return returncode, "".join(stderr_chunks)


def export_project(
    project: Project,
    output_path: str | Path,
    *,
    on_progress: Callable[[ExportProgress], None] | None = None,
    cancel_event: threading.Event | None = None,
    prefer_nvenc: bool = True,
    ffmpeg_bin: str | Path | None = None,
    callout_images: Mapping[str, Path | str] | None = None,
    callout_mask_images: Mapping[str, Path | str] | None = None,
) -> ExportResult:
    """Export a Project to MP4 using h264_nvenc when available with automatic libx264 fallback."""
    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelledError("Export cancelled before start")

    ffmpeg_exe = Path(ffmpeg_bin) if ffmpeg_bin is not None else find_ffmpeg()
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    total_duration = project.duration
    if total_duration <= 0.0:
        raise ValueError("Cannot export an empty or zero-duration project")

    export_proj = Project.from_dict(project.to_dict())
    clip_source_dims: dict[str, tuple[int, int]] = {}
    for track in export_proj.tracks:
        if track.kind is not TrackKind.VIDEO or not track.visible:
            continue
        for clip in track.clips:
            if clip.cutout.enabled:
                m_str = clip.cutout.matte_path.strip()
                if not m_str or not Path(m_str).is_file():
                    clip.cutout.enabled = False
            if not (clip.color_grade.is_identity and clip.video_fx.is_identity):
                try:
                    info = probe_media(Path(clip.source_path))
                    if info.width > 0 and info.height > 0:
                        clip_source_dims[clip.id] = (info.width, info.height)
                except Exception:
                    pass

    encoders = (
        ["h264_nvenc", "libx264"]
        if prefer_nvenc and probe_nvenc_available(ffmpeg_exe)
        else ["libx264"]
    )

    last_stderr = ""
    last_code = 1
    for idx, encoder in enumerate(encoders):
        start_wall = time.monotonic()
        cmd = build_export_command(
            export_proj,
            output_file,
            video_encoder=encoder,
            ffmpeg_bin=ffmpeg_exe,
            callout_images=callout_images,
            callout_mask_images=callout_mask_images,
            clip_source_dims=clip_source_dims or None,
        )
        returncode, stderr_text = _run_ffmpeg_encode(
            cmd=cmd,
            output_file=output_file,
            total_duration=total_duration,
            encoder=encoder,
            start_wall=start_wall,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        if returncode == 0:
            elapsed = time.monotonic() - start_wall
            return ExportResult(
                output_path=output_file,
                encoder_used=encoder,
                elapsed_seconds=elapsed,
                duration_seconds=total_duration,
            )

        last_code = returncode
        last_stderr = stderr_text
        output_file.unlink(missing_ok=True)

        # Only fall back if another encoder remains (e.g. h264_nvenc -> libx264).
        if idx + 1 < len(encoders):
            continue

    raise ExportError(
        f"FFmpeg export failed with exit code {last_code}:\n{last_stderr.strip()}"
    )
