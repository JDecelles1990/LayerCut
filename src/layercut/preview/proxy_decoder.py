"""Off-thread-ready PyAV proxy decoder with parallel multi-layer decode and seek discipline."""

from __future__ import annotations

import concurrent.futures
import hashlib
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np

from layercut.core.media_probe import IMAGE_EXTENSIONS, MediaInfo, normalize_rotation_ccw
from layercut.core.models import (
    Clip,
    CutoutEffect,
    Project,
    SmoothSlowMoMode,
    TrackKind,
    Transform,
    clip_source_span,
    clip_timeline_to_source_time,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    is_clip_active_at_time,
)
from layercut.paths import proxies_dir
from layercut.preview.compositor import LayerFrame

MAX_PREVIEW_HEIGHT = 540
RETIMED_CACHE_SCHEMA_TAG = "retimed_v1"


@dataclass(frozen=True)
class RetimedPreviewKey:
    """Signature key for retimed/reversed <=540p preview cache invalidation."""

    source_resolved: str
    file_size: int
    mtime_ns: int
    rotation_ccw: int
    max_height: int
    source_in_us: int
    source_span_us: int
    speed_milli: int
    reversed: bool
    smooth_slow_mo: str
    fps: int


def needs_retimed_preview_cache(clip: Clip, *, is_image: bool = False) -> bool:
    """Return True if a clip benefits from a pre-rendered retimed/reversed preview proxy."""
    if is_image:
        return False
    if clip.reversed:
        return True
    return clip.speed < 1.0 - 1e-4 and clip.smooth_slow_mo is not SmoothSlowMoMode.OFF


def make_retimed_preview_key(
    clip: Clip,
    *,
    fps: int = 30,
    rotation: int = 0,
    max_height: int = MAX_PREVIEW_HEIGHT,
    is_image: bool = False,
) -> RetimedPreviewKey | None:
    """Build a signature key capturing clip trim/speed/reverse parameters, or None if not needed."""
    if not needs_retimed_preview_cache(clip, is_image=is_image):
        return None
    src_path = Path(clip.source_path)
    try:
        resolved = str(src_path.resolve())
        st = src_path.stat()
        fsize = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)
    except OSError:
        resolved = str(src_path)
        fsize = 0
        mtime_ns = 0
    eff_smooth = (
        clip.smooth_slow_mo.value
        if clip.speed < 1.0 - 1e-4
        else SmoothSlowMoMode.OFF.value
    )
    span = clip_source_span(clip, is_image=False)
    return RetimedPreviewKey(
        source_resolved=resolved,
        file_size=fsize,
        mtime_ns=mtime_ns,
        rotation_ccw=normalize_rotation_ccw(rotation),
        max_height=max(2, int(max_height)),
        source_in_us=int(round(clip.source_in * 1_000_000.0)),
        source_span_us=int(round(span * 1_000_000.0)),
        speed_milli=int(round(clip.speed * 10_000.0)),
        reversed=bool(clip.reversed),
        smooth_slow_mo=eff_smooth,
        fps=max(1, int(fps)),
    )


def retimed_preview_cache_path(
    key: RetimedPreviewKey,
    *,
    cache_root: Path | None = None,
) -> Path:
    """Return content-keyed retimed preview cache MP4 path."""
    payload = (
        f"{key.source_resolved}|{key.file_size}|{key.mtime_ns}|{key.rotation_ccw}|"
        f"{key.max_height}|{key.source_in_us}|{key.source_span_us}|{key.speed_milli}|"
        f"{int(key.reversed)}|{key.smooth_slow_mo}|{key.fps}|{RETIMED_CACHE_SCHEMA_TAG}"
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    root = Path(cache_root) if cache_root is not None else proxies_dir(ensure_exists=True)
    root.mkdir(parents=True, exist_ok=True)
    return root / f"retimed_{digest}.mp4"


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
    if k == 0 and rgba.dtype == np.uint8 and rgba.flags.c_contiguous:
        return rgba
    if k != 0:
        rgba = np.rot90(rgba, k=k)
    return np.ascontiguousarray(rgba, dtype=np.uint8)


@dataclass
class _VideoCursor:
    source_resolved: str
    effective_path: str
    container: Any
    stream: Any
    time_base: float
    start_pts: int
    fps: float
    proxy_w: int
    proxy_h: int
    decoder_iter: Any
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_pts_sec: float = -1.0
    last_frame_rgba: np.ndarray | None = None
    last_rot_key: int = -2
    retire_after_use: bool = False
    closed: bool = False
    seek_count: int = 0


@dataclass(frozen=True)
class _LayerDecodeSpec:
    clip: Clip
    decode_path: str | Path
    is_image: bool
    rotation: int | None
    eval_opacity: float
    eval_transform: Transform
    local_offset: float
    src_time: float
    cursor_id: str
    cutout_cfg: CutoutEffect | None
    matte_path: Path | None
    matte_is_image: bool
    matte_time: float
    matte_cursor_id: str | None


class ProxyDecoder:
    """Thread-safe PyAV frame decoder producing <=540p straight-alpha RGBA frames."""

    def __init__(
        self,
        *,
        max_height: int = MAX_PREVIEW_HEIGHT,
        max_cached_frames: int = 96,
        use_disk_cache: bool = True,
        proxy_cache_dir: Path | None = None,
        max_workers: int = 4,
        max_open_cursors: int = 16,
    ) -> None:
        self._max_height = max(2, int(max_height))
        self._max_cached_frames = max(8, int(max_cached_frames))
        self._use_disk_cache = bool(use_disk_cache)
        self._proxy_cache_dir = proxy_cache_dir
        self._max_open_cursors = max(4, int(max_open_cursors))

        self._meta_lock = threading.RLock()
        self._frame_cache: OrderedDict[tuple[str, str, int, int], np.ndarray] = OrderedDict()
        self._still_cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._cursors: OrderedDict[tuple[str, str], _VideoCursor] = OrderedDict()
        self._proxy_map: dict[str, Path] = {}
        self._retimed_map: dict[RetimedPreviewKey, Path] = {}
        self._use_proxies: bool = True
        self._total_seeks: int = 0
        self._closed: bool = False

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="layercut-vdec",
        )

    @property
    def use_proxies(self) -> bool:
        with self._meta_lock:
            return self._use_proxies

    @property
    def total_seeks(self) -> int:
        with self._meta_lock:
            return self._total_seeks

    @staticmethod
    def _close_cursor_unlocked(cursor: _VideoCursor) -> None:
        if cursor.closed:
            return
        cursor.closed = True
        cursor.last_frame_rgba = None
        try:
            cursor.container.close()
        except av.AVError:
            pass

    def _retire_cursors_nonblocking(self, cursors: list[_VideoCursor]) -> None:
        for cur in cursors:
            if cur.lock.acquire(blocking=False):
                try:
                    self._close_cursor_unlocked(cur)
                finally:
                    cur.lock.release()
            else:
                cur.retire_after_use = True

    def _evict_source_locked(self, source_resolved: str | None) -> list[_VideoCursor]:
        if source_resolved is None:
            retired = list(self._cursors.values())
            self._cursors.clear()
            self._frame_cache.clear()
            return retired

        retired: list[_VideoCursor] = []
        drop_cursor_keys = [
            key
            for key, cur in self._cursors.items()
            if cur.source_resolved == source_resolved or cur.effective_path == source_resolved
        ]
        for key in drop_cursor_keys:
            cur = self._cursors.pop(key, None)
            if cur is not None:
                retired.append(cur)

        drop_frame_keys = [
            fkey
            for fkey in self._frame_cache.keys()
            if fkey[0] == source_resolved or fkey[1] == source_resolved
        ]
        for fkey in drop_frame_keys:
            self._frame_cache.pop(fkey, None)
        return retired

    def register_proxy(self, source_path: str | Path, proxy_path: str | Path) -> bool:
        """Bind a generated upright proxy to source_path and evict stale cursors/cache."""
        try:
            src_resolved = str(Path(source_path).resolve())
            proxy_resolved = Path(proxy_path).resolve()
        except OSError:
            return False
        if not proxy_resolved.is_file():
            return False

        with self._meta_lock:
            self._proxy_map[src_resolved] = proxy_resolved
            to_retire = self._evict_source_locked(src_resolved)
        self._retire_cursors_nonblocking(to_retire)
        return True

    def register_retimed_proxy(
        self,
        key: RetimedPreviewKey,
        proxy_path: str | Path,
    ) -> bool:
        """Bind a generated retimed/reversed preview cache for key and evict stale caches."""
        try:
            proxy_resolved = Path(proxy_path).resolve()
        except OSError:
            return False
        if not proxy_resolved.is_file() or proxy_resolved.stat().st_size <= 0:
            return False

        with self._meta_lock:
            self._retimed_map[key] = proxy_resolved
            to_retire = self._evict_source_locked(str(proxy_resolved))
            to_retire.extend(self._evict_source_locked(key.source_resolved))
        self._retire_cursors_nonblocking(to_retire)
        return True

    def resolve_retimed_proxy(self, key: RetimedPreviewKey | None) -> Path | None:
        """Return a valid cached retimed preview path matching key, or None."""
        if key is None:
            return None
        with self._meta_lock:
            cached = self._retimed_map.get(key)
            if cached is not None:
                if cached.is_file() and cached.stat().st_size > 0:
                    return cached
                self._retimed_map.pop(key, None)
        if self._use_disk_cache or self._proxy_cache_dir is not None:
            disk_candidate = retimed_preview_cache_path(key, cache_root=self._proxy_cache_dir)
            if disk_candidate.is_file() and disk_candidate.stat().st_size > 0:
                with self._meta_lock:
                    self._retimed_map[key] = disk_candidate.resolve()
                return disk_candidate.resolve()
        return None

    def unregister_proxy(self, source_path: str | Path) -> None:
        """Remove any proxy mapping for source_path and evict stale cursors/cache."""
        try:
            src_resolved = str(Path(source_path).resolve())
        except OSError:
            src_resolved = str(source_path)

        with self._meta_lock:
            self._proxy_map.pop(src_resolved, None)
            to_retire = self._evict_source_locked(src_resolved)
        self._retire_cursors_nonblocking(to_retire)

    def set_use_proxies(self, enabled: bool) -> None:
        """Toggle fast proxy substitution and evict cached frames/cursors cleanly."""
        flag = bool(enabled)
        with self._meta_lock:
            if self._use_proxies == flag:
                return
            self._use_proxies = flag
            to_retire = self._evict_source_locked(None)
        self._retire_cursors_nonblocking(to_retire)

    def _resolve_decode_target(
        self,
        path: Path,
        rotation: int | None,
    ) -> tuple[str, Path, int | None]:
        src_resolved = str(path.resolve())
        with self._meta_lock:
            proxy_path = self._proxy_map.get(src_resolved) if self._use_proxies else None
        if proxy_path is not None:
            if proxy_path.is_file():
                # Proxies are pre-rotated upright by FFmpeg so rotation=0 skips np.rot90.
                return src_resolved, proxy_path, 0
            with self._meta_lock:
                self._proxy_map.pop(src_resolved, None)
        return src_resolved, path, rotation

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

    def _cache_frame(self, key: tuple[str, str, int, int], rgba: np.ndarray) -> None:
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
        with self._meta_lock:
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
                    with self._meta_lock:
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
                    with self._meta_lock:
                        self._still_cache[mem_key] = rgba
                        self._still_cache.move_to_end(mem_key)
                        while len(self._still_cache) > 32:
                            self._still_cache.popitem(last=False)
                    return rgba
        except av.AVError:
            return None
        return None

    def _open_cursor(
        self,
        cursor_slot: str,
        src_resolved: str,
        effective_path: Path,
    ) -> _VideoCursor | None:
        eff_str = str(effective_path.resolve())
        key = (cursor_slot, eff_str)
        with self._meta_lock:
            if self._closed:
                return None
            existing = self._cursors.get(key)
            if existing is not None and not existing.closed and not existing.retire_after_use:
                self._cursors.move_to_end(key)
                return existing

        try:
            container = av.open(str(effective_path))
        except av.AVError:
            return None

        if not container.streams.video:
            container.close()
            return None

        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        time_base = float(stream.time_base) if stream.time_base else (1.0 / 30.0)
        start_pts = int(stream.start_time) if stream.start_time is not None else 0
        avg_rate = float(stream.average_rate) if stream.average_rate else 30.0
        fps = avg_rate if avg_rate > 0.0 else 30.0
        pw, ph = compute_proxy_dimensions(
            stream.codec_context.width or 1280,
            stream.codec_context.height or 720,
            self._max_height,
        )
        new_cursor = _VideoCursor(
            source_resolved=src_resolved,
            effective_path=eff_str,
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

        evicted: list[_VideoCursor] = []
        with self._meta_lock:
            if self._closed:
                try:
                    container.close()
                except av.AVError:
                    pass
                return None
            race_winner = self._cursors.get(key)
            if race_winner is not None and not race_winner.closed and not race_winner.retire_after_use:
                self._cursors.move_to_end(key)
                try:
                    container.close()
                except av.AVError:
                    pass
                return race_winner

            self._cursors[key] = new_cursor
            self._cursors.move_to_end(key)
            while len(self._cursors) > self._max_open_cursors:
                _old_k, old_cur = self._cursors.popitem(last=False)
                evicted.append(old_cur)

        if evicted:
            self._retire_cursors_nonblocking(evicted)
        return new_cursor

    def _drop_cursor_if_same(self, key: tuple[str, str], cursor: _VideoCursor) -> None:
        with self._meta_lock:
            if self._cursors.get(key) is cursor:
                self._cursors.pop(key, None)

    def decode_frame(
        self,
        source_path: str | Path,
        source_time_sec: float,
        *,
        is_image: bool | None = None,
        rotation: int | None = None,
        cancel_event: threading.Event | None = None,
        is_playing: bool = False,
        cursor_id: str | None = None,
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

        src_resolved, eff_path, eff_rotation = self._resolve_decode_target(path, rotation)
        eff_resolved = str(eff_path.resolve())
        t = max(0.0, float(source_time_sec))
        bucket = int(round(t * 60.0))
        rot_key = normalize_rotation_ccw(eff_rotation) if eff_rotation is not None else -1
        cache_key = (src_resolved, eff_resolved, bucket, rot_key)

        with self._meta_lock:
            cached = self._frame_cache.get(cache_key)
            if cached is not None:
                self._frame_cache.move_to_end(cache_key)
                return cached

        slot = cursor_id if cursor_id else f"default:{eff_resolved}"
        cursor = self._get_or_open_cursor_safe(slot, src_resolved, eff_path)
        if cursor is None:
            return None

        key = (slot, eff_resolved)
        with cursor.lock:
            try:
                if cursor.closed:
                    return None

                half_frame = 0.5 / max(1.0, cursor.fps)
                if (
                    cursor.last_frame_rgba is not None
                    and cursor.last_pts_sec >= 0.0
                    and cursor.last_rot_key == rot_key
                    and abs(t - cursor.last_pts_sec) <= half_frame
                ):
                    return cursor.last_frame_rgba

                forward_limit = 1.0 if is_playing else 0.45
                needs_seek = (
                    cursor.last_pts_sec < 0.0
                    or t < cursor.last_pts_sec - half_frame
                    or (t - cursor.last_pts_sec) > forward_limit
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
                        cursor.stream.codec_context.flush_buffers()
                        cursor.decoder_iter = cursor.container.decode(cursor.stream)
                        cursor.last_pts_sec = -1.0
                        cursor.last_frame_rgba = None
                        cursor.seek_count += 1
                        with self._meta_lock:
                            self._total_seeks += 1
                    except av.AVError:
                        self._drop_cursor_if_same(key, cursor)
                        self._close_cursor_unlocked(cursor)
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
                    self._drop_cursor_if_same(key, cursor)
                    self._close_cursor_unlocked(cursor)

                target_frame = chosen_frame if chosen_frame is not None else last_frame
                if (
                    target_frame is None
                    and cursor.last_frame_rgba is not None
                    and cursor.last_pts_sec >= 0.0
                    and t >= cursor.last_pts_sec
                ):
                    return cursor.last_frame_rgba
                if target_frame is None and t > 0.02 and not cursor.closed:
                    backoff_sec = max(0.0, t - max(0.05, 2.0 / max(1.0, cursor.fps)))
                    backoff_pts = cursor.start_pts + int(backoff_sec / cursor.time_base)
                    try:
                        cursor.container.seek(
                            backoff_pts,
                            backward=True,
                            any_frame=False,
                            stream=cursor.stream,
                        )
                        cursor.stream.codec_context.flush_buffers()
                        cursor.decoder_iter = cursor.container.decode(cursor.stream)
                        cursor.last_pts_sec = -1.0
                        cursor.seek_count += 1
                        with self._meta_lock:
                            self._total_seeks += 1
                        for frame in cursor.decoder_iter:
                            if cancel_event is not None and cancel_event.is_set():
                                return None
                            if frame.pts is not None:
                                pts_sec = max(
                                    0.0,
                                    (frame.pts - cursor.start_pts) * cursor.time_base,
                                )
                            else:
                                pts_sec = max(0.0, cursor.last_pts_sec + (1.0 / cursor.fps))
                            cursor.last_pts_sec = pts_sec
                            last_frame = frame
                        target_frame = last_frame
                    except av.AVError:
                        self._drop_cursor_if_same(key, cursor)
                        self._close_cursor_unlocked(cursor)
                        return None
                if target_frame is None:
                    return None

                pw, ph = compute_proxy_dimensions(
                    target_frame.width, target_frame.height, self._max_height
                )
                if target_frame.width == pw and target_frame.height == ph:
                    reformatted = target_frame.reformat(format="rgba")
                else:
                    reformatted = target_frame.reformat(width=pw, height=ph, format="rgba")
                rot_ccw = _resolve_rotation_ccw(target_frame, cursor.stream, eff_rotation)
                rgba = _apply_rotation_ccw(reformatted.to_ndarray(), rot_ccw)
                cursor.last_frame_rgba = rgba
                cursor.last_rot_key = rot_key

                if not cursor.retire_after_use:
                    with self._meta_lock:
                        still_valid = (
                            (not self._use_proxies and eff_resolved == src_resolved)
                            or (
                                self._use_proxies
                                and (
                                    (src_resolved in self._proxy_map and str(self._proxy_map[src_resolved]) == eff_resolved)
                                    or (src_resolved not in self._proxy_map and eff_resolved == src_resolved)
                                )
                            )
                        )
                        if still_valid:
                            self._cache_frame(cache_key, rgba)
                return rgba
            finally:
                if cursor.retire_after_use and not cursor.closed:
                    self._drop_cursor_if_same(key, cursor)
                    self._close_cursor_unlocked(cursor)

    def _get_or_open_cursor_safe(
        self,
        cursor_slot: str,
        src_resolved: str,
        effective_path: Path,
    ) -> _VideoCursor | None:
        return self._open_cursor(cursor_slot, src_resolved, effective_path)

    def decode_matte_frame(
        self,
        matte_path: str | Path,
        source_time_sec: float,
        *,
        is_image: bool | None = None,
        cancel_event: threading.Event | None = None,
        is_playing: bool = False,
        cursor_id: str | None = None,
    ) -> np.ndarray | None:
        """Decode a single <=540p upright HxW uint8 grayscale matte frame."""
        rgba = self.decode_frame(
            matte_path,
            source_time_sec,
            is_image=is_image,
            rotation=0,
            cancel_event=cancel_event,
            is_playing=is_playing,
            cursor_id=cursor_id,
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
        is_playing: bool = False,
    ) -> list[LayerFrame]:
        """Decode all active visible video layers bottom-to-top (V1 -> V4) at timestamp_sec."""
        t = max(0.0, float(timestamp_sec))
        half_frame = 0.5 / float(max(1, project.fps))
        specs: list[_LayerDecodeSpec] = []

        for track in project.tracks:
            if track.kind is not TrackKind.VIDEO or not track.visible:
                continue
            for clip in sorted(track.clips, key=lambda c: (c.timeline_start, c.id)):
                if cancel_event is not None and cancel_event.is_set():
                    return []
                if not is_clip_active_at_time(clip, t, track.clips):
                    continue
                eval_opacity = evaluate_clip_opacity(clip, t)
                if eval_opacity <= 0.0:
                    continue

                is_image: bool | None = None
                rotation: int | None = None
                if media_catalog is not None:
                    info = media_catalog.get(clip.source_path)
                    if info is None:
                        try:
                            info = media_catalog.get(str(Path(clip.source_path).resolve()))
                        except OSError:
                            info = None
                    if info is not None:
                        is_image = info.is_image
                        rotation = info.rotation

                if is_image is None:
                    is_image = Path(clip.source_path).suffix.lower() in IMAGE_EXTENSIONS

                local_offset = max(0.0, t - clip.timeline_start)
                if t >= clip.timeline_end - 1e-6:
                    local_offset = min(local_offset, max(0.0, clip.duration - half_frame))

                retimed_key = make_retimed_preview_key(
                    clip,
                    fps=project.fps,
                    rotation=rotation or 0,
                    max_height=self._max_height,
                    is_image=bool(is_image),
                )
                retimed_path = self.resolve_retimed_proxy(retimed_key)
                if retimed_path is not None:
                    decode_path: str | Path = retimed_path
                    src_time = min(max(0.0, local_offset), max(0.0, clip.duration - half_frame))
                    decode_rotation: int | None = 0
                    cursor_id = f"retimed:{clip.id}"
                else:
                    decode_path = clip.source_path
                    sample_t = t
                    if not is_image and clip.reversed and local_offset < half_frame and clip.duration > half_frame:
                        sample_t = min(clip.timeline_end, clip.timeline_start + half_frame)
                    src_time = clip_timeline_to_source_time(clip, sample_t, is_image=bool(is_image))
                    decode_rotation = rotation
                    cursor_id = f"clip:{clip.id}"

                matte_src_time = clip_timeline_to_source_time(clip, t, is_image=bool(is_image))

                cutout_cfg = clip.cutout if clip.cutout.enabled else None
                matte_path: Path | None = None
                matte_is_image = False
                matte_time = 0.0
                matte_cursor_id: str | None = None
                if (
                    cutout_cfg is not None
                    and cutout_cfg.matte_path.strip()
                    and (cutout_cfg.remove_background or cutout_cfg.outline_enabled)
                ):
                    m_path = Path(cutout_cfg.matte_path)
                    if m_path.is_file():
                        matte_path = m_path
                        matte_is_image = bool(is_image or (m_path.suffix.lower() in IMAGE_EXTENSIONS))
                        matte_time = 0.0 if (is_image or matte_is_image) else matte_src_time
                        matte_cursor_id = f"matte:{clip.id}"

                specs.append(
                    _LayerDecodeSpec(
                        clip=clip,
                        decode_path=decode_path,
                        is_image=bool(is_image),
                        rotation=decode_rotation,
                        eval_opacity=eval_opacity,
                        eval_transform=evaluate_clip_transform(clip, t),
                        local_offset=local_offset,
                        src_time=src_time,
                        cursor_id=cursor_id,
                        cutout_cfg=cutout_cfg,
                        matte_path=matte_path,
                        matte_is_image=matte_is_image,
                        matte_time=matte_time,
                        matte_cursor_id=matte_cursor_id,
                    )
                )

        if not specs:
            return []

        stream_task_count = sum(1 + (1 if s.matte_path is not None else 0) for s in specs)
        layers: list[LayerFrame] = []

        if stream_task_count <= 1:
            spec = specs[0]
            rgba = self.decode_frame(
                spec.decode_path,
                spec.src_time,
                is_image=spec.is_image,
                rotation=spec.rotation,
                cancel_event=cancel_event,
                is_playing=is_playing,
                cursor_id=spec.cursor_id,
            )
            if rgba is not None:
                matte_arr: np.ndarray | None = None
                if spec.matte_path is not None:
                    matte_arr = self.decode_matte_frame(
                        spec.matte_path,
                        spec.matte_time,
                        is_image=spec.matte_is_image,
                        cancel_event=cancel_event,
                        is_playing=is_playing,
                        cursor_id=spec.matte_cursor_id,
                    )
                layers.append(
                    LayerFrame(
                        rgba=rgba,
                        blend_mode=spec.clip.blend_mode,
                        opacity=spec.eval_opacity,
                        transform=spec.eval_transform,
                        matte=matte_arr,
                        cutout=spec.cutout_cfg if matte_arr is not None else None,
                        color_grade=spec.clip.color_grade,
                        video_fx=spec.clip.video_fx,
                        clip_time_sec=spec.local_offset,
                        source_clip_id=spec.clip.id,
                    )
                )
            return layers

        rgb_futures: list[concurrent.futures.Future[np.ndarray | None]] = []
        matte_futures: list[concurrent.futures.Future[np.ndarray | None] | None] = []
        for spec in specs:
            rgb_futures.append(
                self._executor.submit(
                    self.decode_frame,
                    spec.decode_path,
                    spec.src_time,
                    is_image=spec.is_image,
                    rotation=spec.rotation,
                    cancel_event=cancel_event,
                    is_playing=is_playing,
                    cursor_id=spec.cursor_id,
                )
            )
            if spec.matte_path is not None:
                matte_futures.append(
                    self._executor.submit(
                        self.decode_matte_frame,
                        spec.matte_path,
                        spec.matte_time,
                        is_image=spec.matte_is_image,
                        cancel_event=cancel_event,
                        is_playing=is_playing,
                        cursor_id=spec.matte_cursor_id,
                    )
                )
            else:
                matte_futures.append(None)

        for spec, rgb_fut, matte_fut in zip(specs, rgb_futures, matte_futures):
            rgba = rgb_fut.result()
            matte_arr = matte_fut.result() if matte_fut is not None else None
            if cancel_event is not None and cancel_event.is_set():
                return []
            if rgba is None:
                continue
            layers.append(
                LayerFrame(
                    rgba=rgba,
                    blend_mode=spec.clip.blend_mode,
                    opacity=spec.eval_opacity,
                    transform=spec.eval_transform,
                    matte=matte_arr,
                    cutout=spec.cutout_cfg if matte_arr is not None else None,
                    color_grade=spec.clip.color_grade,
                    video_fx=spec.clip.video_fx,
                    clip_time_sec=spec.local_offset,
                    source_clip_id=spec.clip.id,
                )
            )
        return layers

    def close(self) -> None:
        """Close all open PyAV containers, clear caches, and shut down decode pool."""
        with self._meta_lock:
            self._closed = True
            cursors = list(self._cursors.values())
            self._cursors.clear()
            self._frame_cache.clear()
            self._still_cache.clear()
        for cur in cursors:
            with cur.lock:
                self._close_cursor_unlocked(cur)
        self._executor.shutdown(wait=True, cancel_futures=True)
