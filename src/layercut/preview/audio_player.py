"""Off-thread PyAV 48kHz stereo audio mixer and QAudioSink synchronized preview player."""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices
from PySide6.QtWidgets import QApplication

from layercut.core.media_probe import IMAGE_EXTENSIONS
from layercut.core.models import Clip, Project, TrackKind, clip_source_span
from layercut.render.ffmpeg_builder import build_atempo_factors

AUDIO_SAMPLE_RATE = 48000
AUDIO_CHANNELS = 2
BYTES_PER_SAMPLE = 2
BYTES_PER_FRAME = AUDIO_CHANNELS * BYTES_PER_SAMPLE
CHUNK_FRAMES = 2048
_MAX_PREBUFFER_CHUNKS = 12
_MAX_RETIMED_AUDIO_BYTES = 64 * 1024 * 1024


def audio_state_signature(project: Project | None) -> tuple[Any, ...]:
    """Return a hashable signature of only audio-relevant state (ignoring visual-only edits)."""
    if project is None:
        return ()

    tracks_sig: list[Any] = []
    for track in project.tracks:
        if track.kind is TrackKind.VIDEO:
            clip_sigs = tuple(
                (
                    c.id,
                    c.source_path,
                    round(c.timeline_start, 6),
                    round(c.duration, 6),
                    round(c.source_in, 6),
                    round(c.volume, 6),
                    bool(c.muted),
                    round(c.speed, 6),
                    bool(c.reversed),
                    bool(c.preserve_pitch),
                )
                for c in sorted(track.clips, key=lambda x: (x.timeline_start, x.id))
                if c.has_audio and Path(c.source_path).suffix.lower() not in IMAGE_EXTENSIONS
            )
            tracks_sig.append((track.id, "v", bool(track.muted), clip_sigs))
        else:
            clip_sigs = tuple(
                (
                    c.id,
                    c.source_path,
                    round(c.timeline_start, 6),
                    round(c.duration, 6),
                    round(c.source_in, 6),
                    round(c.volume, 6),
                    bool(c.muted),
                    round(c.speed, 6),
                    bool(c.reversed),
                    bool(c.preserve_pitch),
                )
                for c in sorted(track.clips, key=lambda x: (x.timeline_start, x.id))
            )
            tracks_sig.append((track.id, "a", bool(track.muted), clip_sigs))
    return tuple(tracks_sig)


def _iter_active_audio_clips(project: Project) -> list[Clip]:
    """Collect all unmuted timeline clips contributing audio, matching ffmpeg_builder rules."""
    clips: list[Clip] = []
    for track in project.tracks:
        if track.muted:
            continue
        for clip in sorted(track.clips, key=lambda c: (c.timeline_start, c.id)):
            if clip.muted or clip.volume <= 0.0:
                continue
            if track.kind is TrackKind.VIDEO:
                if not clip.has_audio:
                    continue
                if Path(clip.source_path).suffix.lower() in IMAGE_EXTENSIONS:
                    continue
            clips.append(clip)
    return clips


@dataclass
class _AudioCursor:
    container: Any
    stream: Any
    time_base: float
    start_pts: int
    resampler: Any
    decoder_iter: Any
    buf: np.ndarray
    buf_start_sample: int = -1
    eof: bool = False


class ProjectAudioMixer:
    """Thread-safe PyAV mixer decoding and summing active tracks into 48kHz stereo s16 PCM."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cursors: dict[tuple[str, str], _AudioCursor] = {}
        self._retimed_pcm_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._retimed_pcm_bytes: int = 0

    @staticmethod
    def _clip_is_retimed(clip: Clip) -> bool:
        return bool(clip.reversed) or abs(float(clip.speed) - 1.0) > 1e-4

    @staticmethod
    def _retimed_pcm_key(clip: Clip) -> tuple[Any, ...] | None:
        path = Path(clip.source_path)
        try:
            resolved = str(path.resolve())
            st = path.stat()
            fsize = int(st.st_size)
            mtime_ns = int(st.st_mtime_ns)
        except OSError:
            return None
        return (
            resolved,
            fsize,
            mtime_ns,
            round(float(clip.source_in), 6),
            round(float(clip.duration), 6),
            round(float(clip.speed), 6),
            bool(clip.reversed),
            bool(clip.preserve_pitch),
        )

    def _get_or_render_retimed_pcm(
        self,
        clip: Clip,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        expected_frames = max(1, int(round(clip.duration * AUDIO_SAMPLE_RATE)))
        key = self._retimed_pcm_key(clip)
        if key is None:
            return np.zeros((2, expected_frames), dtype=np.float32)

        with self._lock:
            cached = self._retimed_pcm_cache.get(key)
            if cached is not None:
                self._retimed_pcm_cache.move_to_end(key)
                return cached

        pcm = self._render_retimed_pcm_via_graph(clip, expected_frames, cancel_event=cancel_event)
        with self._lock:
            if key not in self._retimed_pcm_cache and pcm.nbytes <= _MAX_RETIMED_AUDIO_BYTES:
                while (
                    self._retimed_pcm_cache
                    and self._retimed_pcm_bytes + pcm.nbytes > _MAX_RETIMED_AUDIO_BYTES
                ):
                    _, evicted = self._retimed_pcm_cache.popitem(last=False)
                    self._retimed_pcm_bytes = max(0, self._retimed_pcm_bytes - evicted.nbytes)
                self._retimed_pcm_cache[key] = pcm
                self._retimed_pcm_bytes += pcm.nbytes
        return pcm

    def _render_retimed_pcm_via_graph(
        self,
        clip: Clip,
        expected_frames: int,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        """Render reversed/sped stereo 48kHz float32 PCM via av.filter.Graph with seek-before-trim."""
        out = np.zeros((2, expected_frames), dtype=np.float32)
        path = Path(clip.source_path)
        if not path.is_file():
            return out

        span = clip_source_span(clip, is_image=False)
        if span <= 1e-6:
            return out

        try:
            container = av.open(str(path))
        except av.AVError:
            return out

        try:
            if not container.streams.audio:
                return out
            stream = container.streams.audio[0]
            time_base = float(stream.time_base) if stream.time_base else (1.0 / AUDIO_SAMPLE_RATE)
            start_pts = int(stream.start_time) if stream.start_time is not None else 0

            # Seek close to source_in before decoding/trimming so long files stay fast.
            if clip.source_in > 0.15:
                seek_sec = max(0.0, clip.source_in - 0.15)
                target_pts = start_pts + int(seek_sec / time_base)
                try:
                    container.seek(
                        target_pts,
                        backward=True,
                        any_frame=False,
                        stream=stream,
                    )
                except av.AVError:
                    pass

            graph = av.filter.Graph()
            sample_rate = int(getattr(stream, "rate", None) or AUDIO_SAMPLE_RATE)
            fmt_obj = getattr(stream, "format", None)
            fmt_name = fmt_obj.name if fmt_obj is not None else "fltp"
            layout_obj = getattr(stream, "layout", None)
            layout_name = layout_obj.name if layout_obj is not None else "stereo"
            tb_str = str(stream.time_base) if stream.time_base else f"1/{sample_rate}"
            abuf = graph.add(
                "abuffer",
                f"time_base={tb_str}:sample_rate={sample_rate}:sample_fmt={fmt_name}:channel_layout={layout_name}",
            )
            prev = abuf

            def _chain(flt_name: str, args: str | None = None) -> None:
                nonlocal prev
                node = graph.add(flt_name, args) if args is not None else graph.add(flt_name)
                prev.link_to(node)
                prev = node

            _chain("aresample", str(AUDIO_SAMPLE_RATE))
            _chain("aformat", f"sample_fmts=fltp:channel_layouts=stereo:sample_rates={AUDIO_SAMPLE_RATE}")
            _chain("atrim", f"start={clip.source_in:.6f}:duration={span:.6f}")
            _chain("asetpts", "PTS-STARTPTS")
            if clip.reversed:
                _chain("areverse")
                _chain("asetpts", "PTS-STARTPTS")
            if abs(clip.speed - 1.0) > 1e-6:
                if clip.preserve_pitch:
                    for fac in build_atempo_factors(clip.speed):
                        _chain("atempo", f"{fac:.6f}")
                else:
                    rate_hz = max(4000, int(round(AUDIO_SAMPLE_RATE * float(clip.speed))))
                    _chain("asetrate", str(rate_hz))
                    _chain("aresample", str(AUDIO_SAMPLE_RATE))
            _chain("atrim", f"duration={clip.duration:.6f}")
            _chain("aformat", f"sample_fmts=fltp:channel_layouts=stereo:sample_rates={AUDIO_SAMPLE_RATE}")
            sink = graph.add("abuffersink")
            prev.link_to(sink)
            graph.configure()

            stop_pts_sec = clip.source_in + span + 0.5
            for frame in container.decode(stream):
                if cancel_event is not None and cancel_event.is_set():
                    return out
                if frame.pts is not None:
                    norm_pts = int(frame.pts) - start_pts
                    frame_sec = norm_pts * time_base
                    if frame_sec > stop_pts_sec:
                        break
                    frame.pts = max(0, norm_pts)
                try:
                    abuf.push(frame)
                except av.EOFError:
                    break
                except av.AVError:
                    break
            if cancel_event is None or not cancel_event.is_set():
                try:
                    abuf.push(None)
                except (av.EOFError, av.AVError):
                    pass

            collected: list[av.AudioFrame] = []
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return out
                try:
                    out_frame = sink.pull()
                except av.EOFError:
                    break
                except av.AVError:
                    break
                collected.append(out_frame)

            arr = self._frames_to_stereo_float(collected)
            take = min(expected_frames, int(arr.shape[1]))
            if take > 0:
                out[:, :take] = arr[:, :take]
            return out
        finally:
            try:
                container.close()
            except av.AVError:
                pass

    def _open_cursor(self, clip_id: str, path: Path) -> _AudioCursor | None:
        key = (clip_id, str(path.resolve()))
        existing = self._cursors.get(key)
        if existing is not None:
            return existing

        try:
            container = av.open(str(path))
        except av.AVError:
            return None

        if not container.streams.audio:
            container.close()
            return None

        stream = container.streams.audio[0]
        time_base = float(stream.time_base) if stream.time_base else (1.0 / AUDIO_SAMPLE_RATE)
        start_pts = int(stream.start_time) if stream.start_time is not None else 0
        cursor = _AudioCursor(
            container=container,
            stream=stream,
            time_base=time_base,
            start_pts=start_pts,
            resampler=av.AudioResampler(format="fltp", layout="stereo", rate=AUDIO_SAMPLE_RATE),
            decoder_iter=container.decode(stream),
            buf=np.empty((2, 0), dtype=np.float32),
            buf_start_sample=-1,
            eof=False,
        )
        self._cursors[key] = cursor
        return cursor

    def _drop_cursor(self, key: tuple[str, str]) -> None:
        cursor = self._cursors.pop(key, None)
        if cursor is not None:
            try:
                cursor.container.close()
            except av.AVError:
                pass

    @staticmethod
    def _frames_to_stereo_float(frames: list[av.AudioFrame]) -> np.ndarray:
        chunks: list[np.ndarray] = []
        for frame in frames:
            arr = np.asarray(frame.to_ndarray(), dtype=np.float32)
            if arr.ndim == 1:
                arr = np.vstack((arr, arr))
            elif arr.shape[0] == 1:
                arr = np.vstack((arr[0], arr[0]))
            elif arr.shape[0] > 2:
                arr = arr[:2]
            if arr.shape[1] > 0:
                chunks.append(arr)
        if not chunks:
            return np.empty((2, 0), dtype=np.float32)
        return np.concatenate(chunks, axis=1)

    def _read_clip_samples(
        self,
        clip: Clip,
        src_sample0: int,
        count: int,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        out = np.zeros((2, count), dtype=np.float32)
        if count <= 0:
            return out

        path = Path(clip.source_path)
        if not path.is_file():
            return out

        key = (clip.id, str(path.resolve()))
        cursor = self._open_cursor(clip.id, path)
        if cursor is None:
            return out

        src_sample1 = src_sample0 + count
        seek_threshold = int(0.04 * AUDIO_SAMPLE_RATE)
        buf_end = cursor.buf_start_sample + int(cursor.buf.shape[1])
        needs_seek = (
            cursor.buf_start_sample < 0
            or src_sample0 < cursor.buf_start_sample - seek_threshold
            or src_sample0 > buf_end + int(0.5 * AUDIO_SAMPLE_RATE)
        )
        if needs_seek:
            seek_sec = max(0.0, (float(src_sample0) / float(AUDIO_SAMPLE_RATE)) - 0.05)
            target_pts = cursor.start_pts + int(seek_sec / cursor.time_base)
            try:
                cursor.container.seek(
                    target_pts,
                    backward=True,
                    any_frame=False,
                    stream=cursor.stream,
                )
                cursor.resampler = av.AudioResampler(
                    format="fltp", layout="stereo", rate=AUDIO_SAMPLE_RATE
                )
                cursor.decoder_iter = cursor.container.decode(cursor.stream)
                cursor.buf = np.empty((2, 0), dtype=np.float32)
                cursor.buf_start_sample = -1
                cursor.eof = False
            except av.AVError:
                self._drop_cursor(key)
                return out

        while not cursor.eof and (
            cursor.buf_start_sample < 0
            or cursor.buf_start_sample + int(cursor.buf.shape[1]) < src_sample1
        ):
            if cancel_event is not None and cancel_event.is_set():
                return out
            try:
                frame = next(cursor.decoder_iter)
            except StopIteration:
                flushed = self._frames_to_stereo_float(cursor.resampler.resample(None))
                if flushed.shape[1] > 0:
                    if cursor.buf_start_sample < 0:
                        cursor.buf_start_sample = 0
                        cursor.buf = flushed
                    else:
                        cursor.buf = np.concatenate((cursor.buf, flushed), axis=1)
                cursor.eof = True
                break
            except av.AVError:
                cursor.eof = True
                break

            resampled = self._frames_to_stereo_float(cursor.resampler.resample(frame))
            if resampled.shape[1] == 0:
                continue

            if cursor.buf_start_sample < 0:
                if frame.pts is not None:
                    frame_sec = max(0.0, (frame.pts - cursor.start_pts) * cursor.time_base)
                    cursor.buf_start_sample = int(round(frame_sec * AUDIO_SAMPLE_RATE))
                else:
                    cursor.buf_start_sample = 0
                cursor.buf = resampled
            else:
                cursor.buf = np.concatenate((cursor.buf, resampled), axis=1)

        if cursor.buf_start_sample < 0 or cursor.buf.shape[1] == 0:
            return out

        if cursor.buf_start_sample < src_sample0:
            drop = min(int(cursor.buf.shape[1]), src_sample0 - cursor.buf_start_sample)
            if drop > 0:
                cursor.buf = cursor.buf[:, drop:]
                cursor.buf_start_sample += drop

        if cursor.buf.shape[1] == 0:
            return out

        dst_offset = max(0, cursor.buf_start_sample - src_sample0)
        if dst_offset >= count:
            return out

        take = min(int(cursor.buf.shape[1]), count - dst_offset)
        if take > 0:
            out[:, dst_offset : dst_offset + take] = cursor.buf[:, :take]
            cursor.buf = cursor.buf[:, take:]
            cursor.buf_start_sample += take

        return out

    def mix_chunk(
        self,
        project: Project,
        start_sample: int,
        frame_count: int = CHUNK_FRAMES,
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        """Mix frame_count stereo s16 PCM samples starting at timeline sample start_sample."""
        count = max(1, int(frame_count))
        s0 = max(0, int(start_sample))
        s1 = s0 + count
        t0 = float(s0) / float(AUDIO_SAMPLE_RATE)
        t1 = float(s1) / float(AUDIO_SAMPLE_RATE)

        mixed = np.zeros((2, count), dtype=np.float32)
        active_clips = _iter_active_audio_clips(project)

        with self._lock:
            active_keys = {
                (c.id, str(Path(c.source_path).resolve()))
                for c in active_clips
                if not self._clip_is_retimed(c)
            }
            for stale_key in [k for k in self._cursors if k not in active_keys]:
                self._drop_cursor(stale_key)

            for clip in active_clips:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if clip.timeline_end <= t0 or clip.timeline_start >= t1:
                    continue

                ov_start_t = max(t0, clip.timeline_start)
                ov_end_t = min(t1, clip.timeline_end)
                dst0 = max(0, int(round((ov_start_t - t0) * AUDIO_SAMPLE_RATE)))
                dst1 = min(count, int(round((ov_end_t - t0) * AUDIO_SAMPLE_RATE)))
                seg_frames = dst1 - dst0
                if seg_frames <= 0:
                    continue

                if self._clip_is_retimed(clip):
                    pcm = self._get_or_render_retimed_pcm(clip, cancel_event=cancel_event)
                    loc0 = max(0, int(round((ov_start_t - clip.timeline_start) * AUDIO_SAMPLE_RATE)))
                    avail = max(0, min(seg_frames, int(pcm.shape[1]) - loc0))
                    if avail > 0:
                        mixed[:, dst0 : dst0 + avail] += pcm[:, loc0 : loc0 + avail] * float(clip.volume)
                else:
                    src_start_t = max(0.0, clip.source_in + (ov_start_t - clip.timeline_start))
                    src_sample0 = int(round(src_start_t * AUDIO_SAMPLE_RATE))
                    samples = self._read_clip_samples(
                        clip,
                        src_sample0,
                        seg_frames,
                        cancel_event=cancel_event,
                    )
                    mixed[:, dst0:dst1] += samples * float(clip.volume)

        clamped = np.clip(mixed, -1.0, 1.0)
        interleaved = np.rint(clamped.T * 32767.0).astype(np.int16)
        return np.ascontiguousarray(interleaved).tobytes()

    def close(self) -> None:
        """Close all open PyAV audio containers and release retimed audio cache."""
        with self._lock:
            for key in list(self._cursors.keys()):
                self._drop_cursor(key)
            self._retimed_pcm_cache.clear()
            self._retimed_pcm_bytes = 0


class _AudioMixWorker(QThread):
    """Background producer filling a bounded PCM queue ahead of QAudioSink."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._mixer = ProjectAudioMixer()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._cancel = threading.Event()

        self._active = False
        self._session_id = 0
        self._project: Project | None = None
        self._next_sample = 0
        self._end_sample = 0
        self._queue: deque[tuple[int, bytes]] = deque()

    def start_session(self, session_id: int, project: Project, start_sec: float) -> None:
        with self._lock:
            self._session_id = session_id
            self._project = project
            self._next_sample = max(0, int(round(max(0.0, float(start_sec)) * AUDIO_SAMPLE_RATE)))
            self._end_sample = max(
                self._next_sample,
                int(round(max(0.0, float(project.duration)) * AUDIO_SAMPLE_RATE)),
            )
            self._queue.clear()
            self._active = True
            self._cancel.set()
            self._wake.set()

    def stop_session(self) -> None:
        with self._lock:
            self._active = False
            self._session_id += 1
            self._queue.clear()
            self._cancel.set()
            self._wake.set()

    def pop_chunk(self, session_id: int) -> bytes | None:
        with self._lock:
            while self._queue and self._queue[0][0] != session_id:
                self._queue.popleft()
            if not self._queue:
                return None
            _sid, chunk = self._queue.popleft()
            self._wake.set()
            return chunk

    def run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.05)
            with self._lock:
                if self._stop.is_set():
                    break
                if (
                    not self._active
                    or self._project is None
                    or len(self._queue) >= _MAX_PREBUFFER_CHUNKS
                    or self._next_sample >= self._end_sample
                ):
                    self._wake.clear()
                    continue
                sid = self._session_id
                proj = self._project
                sample_pos = self._next_sample
                remaining = self._end_sample - sample_pos
                frame_count = min(CHUNK_FRAMES, remaining)
                self._cancel.clear()

            pcm = self._mixer.mix_chunk(
                proj,
                sample_pos,
                frame_count,
                cancel_event=self._cancel,
            )

            with self._lock:
                if self._stop.is_set():
                    break
                if self._active and self._session_id == sid and not self._cancel.is_set():
                    self._queue.append((sid, pcm))
                    self._next_sample = sample_pos + frame_count

    def shutdown(self) -> None:
        self._stop.set()
        self.stop_session()
        self.wait(3000)
        self._mixer.close()


class PreviewAudioPlayer(QObject):
    """Hardware-clocked stereo 48kHz QAudioSink player with silent headless fallback."""

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        force_null_device: bool = False,
    ) -> None:
        super().__init__(parent)
        self._sink: QAudioSink | None = None
        self._io_device: Any = None
        self._audio_available = False
        self._worker: _AudioMixWorker | None = None
        self._playing = False
        self._session_id = 0
        self._session_start_sec = 0.0
        self._bytes_written = 0
        self._pending_bytes = bytearray()
        self._resync_count = 0

        self._feed_timer = QTimer(self)
        self._feed_timer.setInterval(12)
        self._feed_timer.timeout.connect(self._pump_audio)

        if not force_null_device and QApplication.instance() is not None:
            fmt = QAudioFormat()
            fmt.setSampleRate(AUDIO_SAMPLE_RATE)
            fmt.setChannelCount(AUDIO_CHANNELS)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            try:
                dev = QMediaDevices.defaultAudioOutput()
                if not dev.isNull() and dev.isFormatSupported(fmt):
                    sink = QAudioSink(dev, fmt, self)
                    sink.setBufferSize(AUDIO_SAMPLE_RATE * BYTES_PER_FRAME // 4)
                    self._sink = sink
                    self._audio_available = True
                    self._worker = _AudioMixWorker(self)
                    self._worker.start()
            except Exception:
                self._sink = None
                self._audio_available = False

    @property
    def is_audio_available(self) -> bool:
        return self._audio_available

    @property
    def resync_count(self) -> int:
        return self._resync_count

    def play(self, project_snapshot: Project, start_sec: float) -> None:
        """Start synchronized audio playback from start_sec."""
        self._start_or_resync(project_snapshot, start_sec)

    def resync(self, project_snapshot: Project, current_sec: float) -> None:
        """Flush sink buffers and restart mixing from current_sec."""
        self._start_or_resync(project_snapshot, current_sec)

    def _start_or_resync(self, project_snapshot: Project, start_sec: float) -> None:
        self._resync_count += 1
        self._session_id += 1
        self._session_start_sec = max(0.0, float(start_sec))
        self._bytes_written = 0
        self._pending_bytes.clear()
        self._playing = True

        if not self._audio_available or self._sink is None or self._worker is None:
            return

        self._sink.reset()
        self._io_device = self._sink.start()
        self._worker.start_session(self._session_id, project_snapshot, self._session_start_sec)
        self._feed_timer.start()
        self._pump_audio()

    def pause(self) -> None:
        """Pause playback and flush queued audio buffers cleanly."""
        self._playing = False
        self._feed_timer.stop()
        self._pending_bytes.clear()
        self._bytes_written = 0
        if self._worker is not None:
            self._worker.stop_session()
        if self._sink is not None:
            self._sink.reset()
            self._io_device = None

    def current_time_seconds(self) -> float | None:
        """Return hardware-clocked timeline time if QAudioSink is actively outputting."""
        if not self._playing or not self._audio_available or self._sink is None:
            return None
        if self._bytes_written <= 0:
            return None
        processed_us = int(self._sink.processedUSecs())
        if processed_us <= 0:
            return None
        return self._session_start_sec + (float(processed_us) / 1_000_000.0)

    def _pump_audio(self) -> None:
        if not self._playing or self._sink is None or self._io_device is None or self._worker is None:
            return

        free = int(self._sink.bytesFree())
        while free > 0:
            if not self._pending_bytes:
                nxt = self._worker.pop_chunk(self._session_id)
                if nxt is None:
                    break
                self._pending_bytes.extend(nxt)

            to_write = min(free, len(self._pending_bytes))
            if to_write <= 0:
                break
            written = int(self._io_device.write(bytes(self._pending_bytes[:to_write])))
            if written <= 0:
                break
            del self._pending_bytes[:written]
            self._bytes_written += written
            free -= written

    def shutdown(self) -> None:
        """Stop timer, flush sink, and terminate the background audio mix worker."""
        self.pause()
        if self._worker is not None:
            self._worker.shutdown()
            self._worker = None
        if self._sink is not None:
            self._sink.stop()
            self._sink = None
