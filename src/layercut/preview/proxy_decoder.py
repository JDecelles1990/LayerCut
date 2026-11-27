"""Off-thread-ready PyAV proxy decoder with 540p downscaling and frame/still caching."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np

from layercut.core.media_probe import IMAGE_EXTENSIONS, MediaInfo, normalize_rotation_ccw
from layercut.core.models import (
    Project,
    TrackKind,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    is_clip_active_at_time,
)
from layercut.paths import proxies_dir
from layercut.preview.compositor import LayerFrame

MAX_PREVIEW_HEIGHT = 540


def compute_proxy_dimensions(
    width: int,
    height: int,
    max_height: int = MAX_PREVIEW_HEIGHT,
) -> tuple[int, int]:
    """Return even (width, height) downscaled to max_height short-edge while keeping aspect ratio."""
    safe_w = max(2, int(width))
    safe_h = max(2, int(height))
    max_short = max(2, int(max_height))
    max_long = max(2, int(round(max_short * 16.0 / 9.0)))
    short_edge = min(safe_w, safe_h)
    long_edge = max(safe_w, safe_h)
    scale = min(1.0, max_short / float(short_edge), max_long / float(long_edge))
    if scale >= 1.0:
        return (
            safe_w if safe_w % 2 == 0 else safe_w + 1,
            safe_h if safe_h % 2 == 0 else safe_h + 1,
        )

    proxy_w = max(2, int(round(safe_w * scale)) & ~1)
    proxy_h = max(2, int(round(safe_h * scale)) & ~1)
    return proxy_w, proxy_h


def _resolve_rotation_ccw(
    frame: Any,
    stream: Any,
    rotation_override: int | None = None,
) -> int:
    """Resolve counter-clockwise frame rotation in {0, 90, 180, 270}."""
    if rotation_override is not None:
        return normalize_rotation_ccw(rotation_override)

    raw_rot = getattr(frame, "rotation", None)
    if raw_rot:
        try:
            return normalize_rotation_ccw(float(raw_rot))
        except (TypeError, ValueError):
            pass

    metadata = getattr(stream, "metadata", None) if stream is not None else None
    if isinstance(metadata, Mapping):
        for key, value in metadata.items():
            if str(key).lower() == "rotate":
                try:
                    return normalize_rotation_ccw(-float(value))
                except (TypeError, ValueError):
                    pass

    return 0


def _apply_rotation_ccw(rgba: np.ndarray, rot_ccw: int) -> np.ndarray:
    """Rotate an HxWx4 RGBA array counter-clockwise by rot_ccw degrees, returning contiguous uint8."""
    k = (normalize_rotation_ccw(rot_ccw) // 90) % 4
    if k != 0:
        rgba = np.rot90(rgba, k=k)
    return np.ascontiguousarray(rgba, dtype=np.uint8)


@dataclass
class _VideoCursor:
    container: Any
    stream: Any
    time_base: float
    start_pts: int
    fps: float
    proxy_w: int
    proxy_h: int
    decoder_iter: Any
    last_pts_sec: float = -1.0


class ProxyDecoder:
    """Thread-safe PyAV frame decoder producing <=540p straight-alpha RGBA frames."""

    def __init__(
        self,
        *,
        max_height: int = MAX_PREVIEW_HEIGHT,
        max_cached_frames: int = 96,
        use_disk_cache: bool = True,
        proxy_cache_dir: Path | None = None,
    ) -> None:
        self._max_height = max(2, int(max_height))
        self._max_cached_frames = max(8, int(max_cached_frames))
        self._use_disk_cache = bool(use_disk_cache)
        self._proxy_cache_dir = proxy_cache_dir

        self._lock = threading.RLock()
        self._frame_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()
        self._still_cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._cursors: dict[str, _VideoCursor] = {}

    def _get_disk_cache_path(self, path: Path, rot_key: int = 0) -> Path | None:
        if not self._use_disk_cache:
            return None
        try:
            stat = path.stat()
            cache_root = (
                self._proxy_cache_dir
                if self._proxy_cache_dir is not None
                else proxies_dir(ensure_exists=True)
            )
            cache_root.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(
                f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}|{self._max_height}|{rot_key}|v2".encode(
                    "utf-8"
                )
            ).hexdigest()[:24]
            return cache_root / f"still_{digest}.npy"
        except OSError:
            return None

    def _cache_frame(self, key: tuple[str, int, int], rgba: np.ndarray) -> None:
        self._frame_cache[key] = rgba
        self._frame_cache.move_to_end(key)
        while len(self._frame_cache) > self._max_cached_frames:
            self._frame_cache.popitem(last=False)

    def _decode_still_image(
        self,
        path: Path,
        cancel_event: threading.Event | None = None,
        rotation: int | None = None,
    ) -> np.ndarray | None:
        rot_key = normalize_rotation_ccw(rotation) if rotation is not None else -1
        mem_key = (str(path.resolve()), rot_key)
        with self._lock:
            cached = self._still_cache.get(mem_key)
            if cached is not None:
                self._still_cache.move_to_end(mem_key)
                return cached

        disk_file = self._get_disk_cache_path(path, rot_key)
        if disk_file is not None and disk_file.is_file():
            try:
                loaded = np.load(disk_file, allow_pickle=False)
                if loaded.ndim == 3 and loaded.shape[2] == 4 and loaded.dtype == np.uint8:
                    rgba = np.ascontiguousarray(loaded)
                    with self._lock:
                        self._still_cache[mem_key] = rgba
                        self._still_cache.move_to_end(mem_key)
                    return rgba
            except (OSError, ValueError):
                pass

        if cancel_event is not None and cancel_event.is_set():
            return None

        try:
            with av.open(str(path)) as container:
                if not container.streams.video:
                    return None
                stream = container.streams.video[0]
                for frame in container.decode(stream):
                    if cancel_event is not None and cancel_event.is_set():
                        return None
                    pw, ph = compute_proxy_dimensions(
                        frame.width, frame.height, self._max_height
                    )
                    reformatted = frame.reformat(width=pw, height=ph, format="rgba")
                    rot_ccw = _resolve_rotation_ccw(frame, stream, rotation)
                    rgba = _apply_rotation_ccw(reformatted.to_ndarray(), rot_ccw)
                    if disk_file is not None:
                        try:
                            np.save(disk_file, rgba, allow_pickle=False)
                        except OSError:
                            pass
                    with self._lock:
                        self._still_cache[mem_key] = rgba
                        self._still_cache.move_to_end(mem_key)
                        while len(self._still_cache) > 32:
                            self._still_cache.popitem(last=False)
                    return rgba
        except av.AVError:
            return None
        return None

    def _open_cursor(self, path: Path) -> _VideoCursor | None:
        key = str(path.resolve())
        existing = self._cursors.get(key)
        if existing is not None:
            return existing

        try:
            container = av.open(str(path))
        except av.AVError:
            return None

        if not container.streams.video:
            container.close()
            return None

        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = float(stream.time_base) if stream.time_base else (1.0 / 30.0)
        start_pts = int(stream.start_time) if stream.start_time is not None else 0
        avg_rate = float(stream.average_rate) if stream.average_rate else 30.0
        fps = avg_rate if avg_rate > 0.0 else 30.0
        pw, ph = compute_proxy_dimensions(
            stream.codec_context.width or 1280,
            stream.codec_context.height or 720,
            self._max_height,
        )
        cursor = _VideoCursor(
            container=container,
            stream=stream,
            time_base=time_base,
            start_pts=start_pts,
            fps=fps,
            proxy_w=pw,
            proxy_h=ph,
            decoder_iter=container.decode(stream),
            last_pts_sec=-1.0,
        )
        self._cursors[key] = cursor
        return cursor

    def _reset_cursor(self, path_key: str) -> None:
        cursor = self._cursors.pop(path_key, None)
        if cursor is not None:
            try:
                cursor.container.close()
            except av.AVError:
                pass

    def decode_frame(
        self,
        source_path: str | Path,
        source_time_sec: float,
        *,
        is_image: bool | None = None,
        rotation: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray | None:
        """Decode a single <=540p straight-alpha RGBA frame at source_time_sec."""
        if cancel_event is not None and cancel_event.is_set():
            return None

        path = Path(source_path)
        if not path.is_file():
            return None

        image_flag = (
            bool(is_image)
            if is_image is not None
            else (path.suffix.lower() in IMAGE_EXTENSIONS)
        )
        if image_flag:
            return self._decode_still_image(path, cancel_event=cancel_event, rotation=rotation)

        t = max(0.0, float(source_time_sec))
        bucket = int(round(t * 60.0))
        path_key = str(path.resolve())
        rot_key = normalize_rotation_ccw(rotation) if rotation is not None else -1
        cache_key = (path_key, bucket, rot_key)

        with self._lock:
            cached = self._frame_cache.get(cache_key)
            if cached is not None:
                self._frame_cache.move_to_end(cache_key)
                return cached

            cursor = self._open_cursor(path)
            if cursor is None:
                return None

            half_frame = 0.5 / max(1.0, cursor.fps)
            # Seek only if the cursor is ahead of the target or too far behind.
            needs_seek = (
                cursor.last_pts_sec < 0.0
                or t < cursor.last_pts_sec - half_frame
                or (t - cursor.last_pts_sec) > 0.75
            )
            if needs_seek:
                target_pts = cursor.start_pts + int(max(0.0, t) / cursor.time_base)
                try:
                    cursor.container.seek(
                        target_pts,
                        backward=True,
                        any_frame=False,
                        stream=cursor.stream,
                    )
                    cursor.decoder_iter = cursor.container.decode(cursor.stream)
                    cursor.last_pts_sec = -1.0
                except av.AVError:
                    self._reset_cursor(path_key)
                    return None

            chosen_frame = None
            last_frame = None
            try:
                for frame in cursor.decoder_iter:
                    if cancel_event is not None and cancel_event.is_set():
                        return None
                    if frame.pts is not None:
                        pts_sec = max(0.0, (frame.pts - cursor.start_pts) * cursor.time_base)
                    else:
                        pts_sec = max(0.0, cursor.last_pts_sec + (1.0 / cursor.fps))
                    cursor.last_pts_sec = pts_sec
                    last_frame = frame
                    if pts_sec >= t - half_frame:
                        chosen_frame = frame
                        break
            except av.AVError:
                self._reset_cursor(path_key)

            target_frame = chosen_frame if chosen_frame is not None else last_frame
            if target_frame is None:
                return None

            pw, ph = compute_proxy_dimensions(
                target_frame.width, target_frame.height, self._max_height
            )
            reformatted = target_frame.reformat(width=pw, height=ph, format="rgba")
            rot_ccw = _resolve_rotation_ccw(target_frame, cursor.stream, rotation)
            rgba = _apply_rotation_ccw(reformatted.to_ndarray(), rot_ccw)
            self._cache_frame(cache_key, rgba)
            return rgba

    def decode_matte_frame(
        self,
        matte_path: str | Path,
        source_time_sec: float,
        *,
        is_image: bool | None = None,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray | None:
        """Decode a single <=540p upright HxW uint8 grayscale matte frame."""
        rgba = self.decode_frame(
            matte_path,
            source_time_sec,
            is_image=is_image,
            rotation=0,
            cancel_event=cancel_event,
        )
        if rgba is None:
            return None
        return np.ascontiguousarray(rgba[..., 0], dtype=np.uint8)

    def decode_project_layers(
        self,
        project: Project,
        timestamp_sec: float,
        *,
        media_catalog: Mapping[str, MediaInfo] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[LayerFrame]:
        """Decode all active visible video layers bottom-to-top (V1 -> V4) at timestamp_sec."""
        layers: list[LayerFrame] = []
        t = max(0.0, float(timestamp_sec))

        for track in project.tracks:
            if track.kind is not TrackKind.VIDEO or not track.visible:
                continue
            for clip in sorted(track.clips, key=lambda c: (c.timeline_start, c.id)):
                if cancel_event is not None and cancel_event.is_set():
                    return layers
                if not is_clip_active_at_time(clip, t, track.clips):
                    continue
                eval_opacity = evaluate_clip_opacity(clip, t)
                if eval_opacity <= 0.0:
                    continue

                is_image: bool | None = None
                rotation: int | None = None
                if media_catalog is not None:
                    info = media_catalog.get(clip.source_path) or media_catalog.get(
                        str(Path(clip.source_path).resolve())
                    )
                    if info is not None:
                        is_image = info.is_image
                        rotation = info.rotation

                if is_image is None:
                    is_image = Path(clip.source_path).suffix.lower() in IMAGE_EXTENSIONS

                half_frame = 0.5 / float(max(1, project.fps))
                local_offset = max(0.0, t - clip.timeline_start)
                if t >= clip.timeline_end - 1e-6:
                    local_offset = min(local_offset, max(0.0, clip.duration - half_frame))
                src_time = 0.0 if is_image else (clip.source_in + local_offset)
                rgba = self.decode_frame(
                    clip.source_path,
                    src_time,
                    is_image=is_image,
                    rotation=rotation,
                    cancel_event=cancel_event,
                )
                if rgba is None:
                    continue

                matte_arr: np.ndarray | None = None
                cutout_cfg = clip.cutout if clip.cutout.enabled else None
                if (
                    cutout_cfg is not None
                    and cutout_cfg.matte_path.strip()
                    and (cutout_cfg.remove_background or cutout_cfg.outline_enabled)
                ):
                    m_path = Path(cutout_cfg.matte_path)
                    if m_path.is_file():
                        matte_is_image = bool(is_image or (m_path.suffix.lower() in IMAGE_EXTENSIONS))
                        matte_time = 0.0 if (is_image or matte_is_image) else src_time
                        matte_arr = self.decode_matte_frame(
                            m_path,
                            matte_time,
                            is_image=matte_is_image,
                            cancel_event=cancel_event,
                        )

                layers.append(
                    LayerFrame(
                        rgba=rgba,
                        blend_mode=clip.blend_mode,
                        opacity=eval_opacity,
                        transform=evaluate_clip_transform(clip, t),
                        matte=matte_arr,
                        cutout=cutout_cfg if matte_arr is not None else None,
                        color_grade=clip.color_grade,
                        video_fx=clip.video_fx,
                        clip_time_sec=local_offset,
                    )
                )
        return layers

    def close(self) -> None:
        """Close all open PyAV containers and clear caches."""
        with self._lock:
            for key in list(self._cursors.keys()):
                self._reset_cursor(key)
            self._frame_cache.clear()
            self._still_cache.clear()
