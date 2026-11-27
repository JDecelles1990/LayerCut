"""Off-thread-ready PyAV audio waveform peak extractor and LRU/disk cache."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from layercut.paths import cache_dir

DEFAULT_PEAKS_PER_SECOND = 100
_TARGET_DECODE_RATE = 8000


@dataclass(frozen=True)
class WaveformPeaks:
    """Normalized [0.0, 1.0] downsampled mono peak envelope for a media asset."""

    peaks: np.ndarray
    peaks_per_second: int
    duration: float

    def slice_for_clip(
        self,
        source_in: float,
        duration: float,
        num_columns: int,
        *,
        speed: float = 1.0,
        reversed: bool = False,
    ) -> np.ndarray:
        """Return a 1D float32 array of num_columns peak heights for [source_in, source_in + duration * speed)."""
        cols = max(0, int(num_columns))
        if cols == 0:
            return np.empty(0, dtype=np.float32)
        if self.peaks.size == 0 or duration <= 0.0 or self.peaks_per_second <= 0:
            return np.zeros(cols, dtype=np.float32)

        src_in = max(0.0, float(source_in))
        dur = float(duration) * max(0.01, float(speed))
        pps = float(self.peaks_per_second)
        n_peaks = int(self.peaks.size)

        edges = src_in + (np.arange(cols + 1, dtype=np.float64) / float(cols)) * dur
        b0 = np.floor(edges[:-1] * pps).astype(np.int64)
        b1 = np.maximum(b0 + 1, np.ceil(edges[1:] * pps).astype(np.int64))

        # Fast fully vectorized path when every column spans at most one bin (zoomed in).
        if int((b1 - b0).max()) <= 1:
            valid = (b0 >= 0) & (b0 < n_peaks)
            safe_idx = np.clip(b0, 0, n_peaks - 1)
            out = np.where(valid, self.peaks[safe_idx], 0.0).astype(np.float32)
        else:
            lo_list = np.clip(b0, 0, n_peaks).tolist()
            hi_list = np.clip(b1, 0, n_peaks).tolist()
            peaks_arr = self.peaks
            out = np.fromiter(
                (float(peaks_arr[lo:hi].max()) if hi > lo else 0.0 for lo, hi in zip(lo_list, hi_list)),
                dtype=np.float32,
                count=cols,
            )
        if reversed:
            return np.ascontiguousarray(out[::-1], dtype=np.float32)
        return out


def extract_waveform_peaks(
    source_path: str | Path,
    *,
    peaks_per_second: int = DEFAULT_PEAKS_PER_SECOND,
    cancel_event: threading.Event | None = None,
) -> WaveformPeaks | None:
    """Decode audio mono via PyAV and compute normalized max-abs peak bins."""
    if cancel_event is not None and cancel_event.is_set():
        return None

    path = Path(source_path)
    if not path.is_file():
        return None

    pps = max(1, int(peaks_per_second))
    samples_per_bin = max(1, int(round(_TARGET_DECODE_RATE / float(pps))))
    sample_rate = pps * samples_per_bin

    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)

            peak_chunks: list[np.ndarray] = []
            tail = np.empty(0, dtype=np.float32)
            total_samples = 0

            def _consume_frames(frames: list[av.AudioFrame]) -> None:
                nonlocal tail, total_samples
                for rf in frames:
                    arr = np.abs(rf.to_ndarray().reshape(-1)).astype(np.float32, copy=False)
                    if arr.size == 0:
                        continue
                    total_samples += int(arr.size)
                    if tail.size > 0:
                        buf = np.concatenate((tail, arr))
                    else:
                        buf = arr
                    n_bins = int(buf.size) // samples_per_bin
                    if n_bins > 0:
                        usable = n_bins * samples_per_bin
                        peak_chunks.append(buf[:usable].reshape(n_bins, samples_per_bin).max(axis=1))
                        tail = buf[usable:].copy()
                    else:
                        tail = buf.copy()

            for frame in container.decode(stream):
                if cancel_event is not None and cancel_event.is_set():
                    return None
                _consume_frames(resampler.resample(frame))

            if cancel_event is not None and cancel_event.is_set():
                return None
            _consume_frames(resampler.resample(None))
            if tail.size > 0:
                peak_chunks.append(np.array([float(tail.max())], dtype=np.float32))

            if not peak_chunks:
                return WaveformPeaks(
                    peaks=np.empty(0, dtype=np.float32),
                    peaks_per_second=pps,
                    duration=0.0,
                )

            peaks = np.clip(np.concatenate(peak_chunks), 0.0, 1.0).astype(np.float32)
            duration = float(total_samples) / float(sample_rate)
            return WaveformPeaks(peaks=peaks, peaks_per_second=pps, duration=duration)
    except av.AVError:
        return None


class WaveformCache:
    """Thread-safe LRU memory + optional .npz disk cache for WaveformPeaks."""

    def __init__(
        self,
        *,
        peaks_per_second: int = DEFAULT_PEAKS_PER_SECOND,
        max_entries: int = 64,
        use_disk_cache: bool = True,
        cache_root: Path | None = None,
    ) -> None:
        self._pps = max(1, int(peaks_per_second))
        self._max_entries = max(4, int(max_entries))
        self._use_disk_cache = bool(use_disk_cache)
        self._cache_root = cache_root
        self._lock = threading.RLock()
        self._mem: OrderedDict[tuple[str, int, int, int], WaveformPeaks] = OrderedDict()

    def _stat_key(self, path: Path) -> tuple[str, int, int, int] | None:
        try:
            resolved = path.resolve()
            st = resolved.stat()
        except OSError:
            return None
        return (str(resolved), int(st.st_size), int(st.st_mtime_ns), self._pps)

    def _disk_path(self, key: tuple[str, int, int, int]) -> Path | None:
        if not self._use_disk_cache:
            return None
        try:
            root = (
                self._cache_root
                if self._cache_root is not None
                else (cache_dir(ensure_exists=True) / "waveforms")
            )
            root.mkdir(parents=True, exist_ok=True)
            resolved_str, size, mtime_ns, pps = key
            digest = hashlib.sha256(
                f"{resolved_str}|{size}|{mtime_ns}|{pps}|v1".encode("utf-8")
            ).hexdigest()[:24]
            return root / f"wf_{digest}.npz"
        except OSError:
            return None

    def _store_mem(self, key: tuple[str, int, int, int], wf: WaveformPeaks) -> None:
        resolved_str = key[0]
        stale = [k for k in self._mem if k[0] == resolved_str and k != key]
        for k in stale:
            self._mem.pop(k, None)
        self._mem[key] = wf
        self._mem.move_to_end(key)
        while len(self._mem) > self._max_entries:
            self._mem.popitem(last=False)

    def get_if_cached(self, source_path: str | Path) -> WaveformPeaks | None:
        """Return cached WaveformPeaks from memory if source file stats still match."""
        key = self._stat_key(Path(source_path))
        if key is None:
            return None
        with self._lock:
            wf = self._mem.get(key)
            if wf is not None:
                self._mem.move_to_end(key)
            return wf

    def get_or_extract(
        self,
        source_path: str | Path,
        *,
        cancel_event: threading.Event | None = None,
    ) -> WaveformPeaks | None:
        """Return WaveformPeaks from memory, .npz disk cache, or fresh PyAV decode."""
        path = Path(source_path)
        key = self._stat_key(path)
        if key is None:
            return None

        with self._lock:
            wf = self._mem.get(key)
            if wf is not None:
                self._mem.move_to_end(key)
                return wf

        disk_file = self._disk_path(key)
        if disk_file is not None and disk_file.is_file():
            try:
                with np.load(disk_file, allow_pickle=False) as data:
                    peaks = np.asarray(data["peaks"], dtype=np.float32)
                    pps = int(data["peaks_per_second"])
                    dur = float(data["duration"])
                wf = WaveformPeaks(peaks=peaks, peaks_per_second=pps, duration=dur)
                with self._lock:
                    self._store_mem(key, wf)
                return wf
            except (OSError, ValueError, KeyError):
                pass

        if cancel_event is not None and cancel_event.is_set():
            return None

        wf = extract_waveform_peaks(
            path,
            peaks_per_second=self._pps,
            cancel_event=cancel_event,
        )
        if wf is None:
            return None

        if disk_file is not None:
            try:
                np.savez(
                    disk_file,
                    peaks=wf.peaks,
                    peaks_per_second=np.int32(wf.peaks_per_second),
                    duration=np.float64(wf.duration),
                )
            except OSError:
                pass

        with self._lock:
            self._store_mem(key, wf)
        return wf
