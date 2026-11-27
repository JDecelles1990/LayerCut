"""Pure-Python FFmpeg generator for upright <=540p fastdecode editing proxies."""

from __future__ import annotations

import hashlib
import subprocess
import threading
import uuid
from pathlib import Path

from layercut.core.media_probe import MediaInfo, normalize_rotation_ccw, probe_media
from layercut.core.models import Clip, SmoothSlowMoMode, clip_source_span
from layercut.paths import find_ffmpeg, proxies_dir, subprocess_creationflags
from layercut.preview.proxy_decoder import (
    MAX_PREVIEW_HEIGHT,
    RetimedPreviewKey,
    compute_proxy_dimensions,
    make_retimed_preview_key,
    retimed_preview_cache_path,
)

PROXY_SCHEMA_TAG = "proxy_v1"


class ProxyGenerationError(RuntimeError):
    """Raised when FFmpeg fails to generate an editing proxy."""


class ProxyCancelledError(ProxyGenerationError):
    """Raised when proxy generation is cancelled via cancel_event."""


def proxy_cache_path(
    source_path: str | Path,
    *,
    rotation: int = 0,
    max_height: int = MAX_PREVIEW_HEIGHT,
    cache_root: Path | None = None,
) -> Path:
    """Return stat-keyed proxy cache path under proxies_dir() for source_path."""
    p = Path(source_path).resolve()
    st = p.stat()
    rot = normalize_rotation_ccw(rotation)
    limit = max(2, int(max_height))
    key_str = f"{p}|{st.st_size}|{st.st_mtime_ns}|{rot}|{limit}|{PROXY_SCHEMA_TAG}"
    digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]
    root = Path(cache_root) if cache_root is not None else proxies_dir(ensure_exists=True)
    root.mkdir(parents=True, exist_ok=True)
    return root / f"proxy_{digest}.mp4"


def should_generate_proxy(
    info: MediaInfo,
    *,
    max_height: int = MAX_PREVIEW_HEIGHT,
) -> bool:
    """Return True if a media item benefits from an upright <=540p fastdecode proxy."""
    if not info.has_video or info.is_image or info.width <= 0 or info.height <= 0:
        return False
    if normalize_rotation_ccw(info.rotation) != 0:
        return True
    pw, ph = compute_proxy_dimensions(info.width, info.height, max_height)
    return info.width > pw or info.height > ph


def _terminate_ffmpeg(proc: subprocess.Popen[str]) -> None:
    """Gracefully terminate an FFmpeg subprocess, escalating to kill if unresponsive."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except OSError:
            pass
    except OSError:
        pass


def generate_proxy(
    source_path: str | Path,
    *,
    media_info: MediaInfo | None = None,
    max_height: int = MAX_PREVIEW_HEIGHT,
    cache_root: Path | None = None,
    cancel_event: threading.Event | None = None,
    force: bool = False,
    ffmpeg_bin: str | Path | None = None,
) -> Path | None:
    """Generate an upright <=540p fastdecode video-only MP4 proxy atomically.

    Returns the cached proxy Path, or None if the source does not require a proxy
    (such as still images, audio-only files, or tiny upright clips when force=False).
    """
    if cancel_event is not None and cancel_event.is_set():
        raise ProxyCancelledError("Proxy generation cancelled before start")

    src = Path(source_path)
    if not src.is_file():
        raise ProxyGenerationError(f"Source file does not exist: {src}")

    info = media_info if media_info is not None else probe_media(src)
    if not info.has_video or info.is_image:
        return None
    if not force and not should_generate_proxy(info, max_height=max_height):
        return None

    target = proxy_cache_path(
        src,
        rotation=info.rotation,
        max_height=max_height,
        cache_root=cache_root,
    )
    if target.is_file() and target.stat().st_size > 0:
        return target

    pw, ph = compute_proxy_dimensions(info.width, info.height, max_height)
    part_path = target.with_name(f"{target.stem}.{uuid.uuid4().hex[:8]}.part.mp4")
    ffmpeg_exe = Path(ffmpeg_bin) if ffmpeg_bin is not None else find_ffmpeg()

    cmd = [
        str(ffmpeg_exe),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        f"settb=1/90000,scale={pw}:{ph}:flags=bicubic",
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "1/90000",
        "-video_track_timescale",
        "90000",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "fastdecode",
        "-bf",
        "0",
        "-g",
        "15",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-movflags",
        "+faststart",
        str(part_path),
    ]

def _run_ffmpeg_to_part(
    cmd: list[str],
    part_path: Path,
    target: Path,
    *,
    cancel_event: threading.Event | None = None,
    error_label: str = "Proxy generation",
    src_name: str = "",
) -> Path:
    """Run an FFmpeg proxy command atomically via part_path with cancel & handle cleanup."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=subprocess_creationflags(),
    )

    stderr_chunks: list[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                stderr_chunks.append(line)
        except ValueError:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    cancelled = False
    returncode = -1
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _terminate_ffmpeg(proc)
                break
            if cancel_event is not None:
                cancel_event.wait(0.03)
            else:
                proc.wait()
        returncode = proc.wait()
    finally:
        stderr_thread.join(timeout=1.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    if cancelled or (cancel_event is not None and cancel_event.is_set()):
        part_path.unlink(missing_ok=True)
        raise ProxyCancelledError(f"{error_label} cancelled")

    if returncode != 0 or not part_path.is_file() or part_path.stat().st_size == 0:
        part_path.unlink(missing_ok=True)
        detail = "".join(stderr_chunks).strip() or f"exit code {returncode}"
        raise ProxyGenerationError(
            f"{error_label} failed for '{src_name}': {detail}"
        )

    part_path.replace(target)
    return target


def generate_proxy(
    source_path: str | Path,
    *,
    media_info: MediaInfo | None = None,
    max_height: int = MAX_PREVIEW_HEIGHT,
    cache_root: Path | None = None,
    cancel_event: threading.Event | None = None,
    force: bool = False,
    ffmpeg_bin: str | Path | None = None,
) -> Path | None:
    """Generate an upright <=540p fastdecode video-only MP4 proxy atomically.

    Returns the cached proxy Path, or None if the source does not require a proxy
    (such as still images, audio-only files, or tiny upright clips when force=False).
    """
    if cancel_event is not None and cancel_event.is_set():
        raise ProxyCancelledError("Proxy generation cancelled before start")

    src = Path(source_path)
    if not src.is_file():
        raise ProxyGenerationError(f"Source file does not exist: {src}")

    info = media_info if media_info is not None else probe_media(src)
    if not info.has_video or info.is_image:
        return None
    if not force and not should_generate_proxy(info, max_height=max_height):
        return None

    target = proxy_cache_path(
        src,
        rotation=info.rotation,
        max_height=max_height,
        cache_root=cache_root,
    )
    if target.is_file() and target.stat().st_size > 0:
        return target

    pw, ph = compute_proxy_dimensions(info.width, info.height, max_height)
    part_path = target.with_name(f"{target.stem}.{uuid.uuid4().hex[:8]}.part.mp4")
    ffmpeg_exe = Path(ffmpeg_bin) if ffmpeg_bin is not None else find_ffmpeg()

    cmd = [
        str(ffmpeg_exe),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        f"settb=1/90000,scale={pw}:{ph}:flags=bicubic",
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "1/90000",
        "-video_track_timescale",
        "90000",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "fastdecode",
        "-bf",
        "0",
        "-g",
        "15",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-movflags",
        "+faststart",
        str(part_path),
    ]
    return _run_ffmpeg_to_part(
        cmd,
        part_path,
        target,
        cancel_event=cancel_event,
        error_label="FFmpeg proxy generation",
        src_name=src.name,
    )


def generate_retimed_preview_clip(
    source_path: str | Path,
    clip: Clip,
    *,
    media_info: MediaInfo | None = None,
    fps: int = 30,
    max_height: int = MAX_PREVIEW_HEIGHT,
    cache_root: Path | None = None,
    cancel_event: threading.Event | None = None,
    ffmpeg_bin: str | Path | None = None,
) -> tuple[RetimedPreviewKey, Path] | None:
    """Pre-render an upright <=540p fastdecode forward preview MP4 for reversed or minterpolated clips."""
    if cancel_event is not None and cancel_event.is_set():
        raise ProxyCancelledError("Retimed preview generation cancelled before start")

    src = Path(source_path)
    if not src.is_file():
        raise ProxyGenerationError(f"Source file does not exist: {src}")

    info = media_info if media_info is not None else probe_media(src)
    if not info.has_video or info.is_image:
        return None

    eff_fps = max(1, int(fps))
    key = make_retimed_preview_key(
        clip,
        fps=eff_fps,
        rotation=info.rotation,
        max_height=max_height,
        is_image=info.is_image,
    )
    if key is None:
        return None

    target = retimed_preview_cache_path(key, cache_root=cache_root)
    if target.is_file() and target.stat().st_size > 0:
        return key, target

    pw, ph = compute_proxy_dimensions(info.width, info.height, max_height)
    span = clip_source_span(clip, is_image=False)
    out_dur = clip.duration

    filters: list[str] = [
        f"trim=start={clip.source_in:.6f}:duration={span:.6f}",
        "setpts=PTS-STARTPTS",
        f"scale={pw}:{ph}:flags=bicubic",
    ]
    if clip.reversed:
        filters.extend(["reverse", "setpts=PTS-STARTPTS"])

    use_minterp = (
        clip.speed < 1.0 - 1e-4
        and clip.smooth_slow_mo is not SmoothSlowMoMode.OFF
    )
    if use_minterp:
        mi_mode = (
            "blend"
            if clip.smooth_slow_mo is SmoothSlowMoMode.FRAME_BLEND
            else "mci"
        )
        mi_opts = f"fps={eff_fps}:mi_mode={mi_mode}"
        if mi_mode == "mci":
            mi_opts += ":mc_mode=aobmc:me_mode=bidir:vsbmc=1"
        filters.extend(
            [
                f"setpts=(PTS-STARTPTS)/{clip.speed:.6f}",
                f"minterpolate={mi_opts}",
                "tpad=stop=-1:stop_mode=clone",
                f"trim=duration={out_dur:.6f}",
                f"fps={eff_fps}",
                "setpts=PTS-STARTPTS",
            ]
        )
    elif abs(clip.speed - 1.0) > 1e-4:
        filters.extend(
            [
                f"setpts=(PTS-STARTPTS)/{clip.speed:.6f}",
                f"fps={eff_fps}",
                f"trim=duration={out_dur:.6f}",
                "setpts=PTS-STARTPTS",
            ]
        )
    else:
        filters.extend(
            [
                f"fps={eff_fps}",
                f"trim=duration={out_dur:.6f}",
                "setpts=PTS-STARTPTS",
            ]
        )

    filters.append("settb=1/90000")
    vf_chain = ",".join(filters)

    part_path = target.with_name(f"{target.stem}.{uuid.uuid4().hex[:8]}.part.mp4")
    ffmpeg_exe = Path(ffmpeg_bin) if ffmpeg_bin is not None else find_ffmpeg()

    cmd = [
        str(ffmpeg_exe),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        vf_chain,
        "-enc_time_base",
        "1/90000",
        "-video_track_timescale",
        "90000",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "fastdecode",
        "-bf",
        "0",
        "-g",
        "15",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-movflags",
        "+faststart",
        str(part_path),
    ]
    _run_ffmpeg_to_part(
        cmd,
        part_path,
        target,
        cancel_event=cancel_event,
        error_label="FFmpeg retimed preview generation",
        src_name=src.name,
    )
    return key, target
