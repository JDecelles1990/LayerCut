"""Pure-Python + PyAV + NumPy audio onset and beat-sync detector (zero PySide6 imports)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

BEAT_SAMPLE_RATE = 22050
_N_FFT = 1024
_HOP_LENGTH = 256
_AV_ERROR: type[Exception] = getattr(av, "AVError", getattr(av, "FFmpegError", OSError))


class BeatDetectError(RuntimeError):
    """Raised when audio beat detection fails on an unreadable or empty stream."""


class BeatDetectCancelledError(BeatDetectError):
    """Raised when audio beat detection is cancelled via cancel_event."""


@dataclass(frozen=True)
class BeatDetectProgress:
    """Progress snapshot emitted while decoding audio and analyzing beats."""

    fraction: float
    stage: str


@dataclass(frozen=True)
class BeatDetectionResult:
    """Detected project-timeline beat timestamps and estimated tempo in BPM."""

    beat_times_sec: list[float]
    estimated_bpm: float


def _decode_mono_segment(
    path: Path,
    *,
    source_in: float,
    duration: float | None,
    on_progress: Callable[[BeatDetectProgress], None] | None,
    cancel_event: threading.Event | None,
) -> tuple[np.ndarray, float]:
    """Decode mono 22050 Hz float32 samples over [source_in, source_in + duration)."""
    if not path.is_file():
        raise BeatDetectError(f"Source file not found: {path}")

    src_in = max(0.0, float(source_in))
    dur_limit = max(0.0, float(duration)) if duration is not None and duration > 0.0 else None

    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise BeatDetectError("Selected clip contains no audio stream")
            stream = container.streams.audio[0]
            time_base = float(stream.time_base) if stream.time_base else (1.0 / float(BEAT_SAMPLE_RATE))
            start_pts = int(stream.start_time) if stream.start_time is not None else 0

            est_total_dur = 0.0
            if dur_limit is not None:
                est_total_dur = dur_limit
            elif stream.duration is not None and stream.time_base:
                est_total_dur = max(0.0, float(stream.duration * stream.time_base) - src_in)
            elif container.duration:
                est_total_dur = max(0.0, float(container.duration / 1_000_000.0) - src_in)

            if src_in > 0.35:
                seek_sec = max(0.0, src_in - 0.15)
                target_pts = start_pts + int(seek_sec / time_base)
                try:
                    container.seek(target_pts, backward=True, any_frame=False, stream=stream)
                except _AV_ERROR:
                    pass

            resampler = av.AudioResampler(format="flt", layout="mono", rate=BEAT_SAMPLE_RATE)
            chunks: list[np.ndarray] = []
            first_sample_idx: int | None = None
            target_start_sample = int(round(src_in * BEAT_SAMPLE_RATE))
            target_end_sample = (
                target_start_sample + int(round(dur_limit * BEAT_SAMPLE_RATE))
                if dur_limit is not None
                else None
            )
            collected_end_sample = 0

            def _append_frames(frames: list[av.AudioFrame], fallback_sec: float) -> None:
                nonlocal first_sample_idx, collected_end_sample
                for rf in frames:
                    arr = np.asarray(rf.to_ndarray(), dtype=np.float32).reshape(-1)
                    if arr.size == 0:
                        continue
                    if first_sample_idx is None:
                        if rf.pts is not None and rf.time_base:
                            rf_sec = float(rf.pts * rf.time_base) - (start_pts * time_base)
                            first_sample_idx = int(round(max(0.0, rf_sec) * BEAT_SAMPLE_RATE))
                        else:
                            first_sample_idx = int(round(fallback_sec * BEAT_SAMPLE_RATE))
                        collected_end_sample = first_sample_idx
                    chunks.append(arr.copy())
                    collected_end_sample += int(arr.size)

            last_report_samples = 0
            for frame in container.decode(stream):
                if cancel_event is not None and cancel_event.is_set():
                    raise BeatDetectCancelledError("Beat detection cancelled")
                fb_sec = (
                    max(0.0, (frame.pts - start_pts) * time_base)
                    if frame.pts is not None
                    else 0.0
                )
                _append_frames(resampler.resample(frame), fb_sec)

                if on_progress is not None and est_total_dur > 0.0 and first_sample_idx is not None:
                    decoded_in_window = max(0, collected_end_sample - target_start_sample)
                    if decoded_in_window - last_report_samples >= BEAT_SAMPLE_RATE // 2:
                        last_report_samples = decoded_in_window
                        frac = min(
                            0.8,
                            0.8 * (float(decoded_in_window) / (est_total_dur * BEAT_SAMPLE_RATE)),
                        )
                        on_progress(BeatDetectProgress(fraction=frac, stage="decoding"))

                if target_end_sample is not None and collected_end_sample >= target_end_sample + 2048:
                    break

            if cancel_event is not None and cancel_event.is_set():
                raise BeatDetectCancelledError("Beat detection cancelled")
            _append_frames(resampler.resample(None), 0.0)

            if not chunks or first_sample_idx is None:
                raise BeatDetectError("Audio stream decoded zero samples")

            mono = np.concatenate(chunks)
            offset = target_start_sample - first_sample_idx
            if offset > 0:
                if offset >= mono.size:
                    raise BeatDetectError("No audio samples found in clip trim window")
                mono = mono[offset:]
            elif offset < 0:
                mono = np.concatenate((np.zeros(-offset, dtype=np.float32), mono))

            if dur_limit is not None:
                max_samples = max(1, int(round(dur_limit * BEAT_SAMPLE_RATE)))
                mono = mono[:max_samples]

            actual_dur = float(mono.size) / float(BEAT_SAMPLE_RATE)
            return mono, actual_dur
    except BeatDetectError:
        raise
    except _AV_ERROR as exc:
        raise BeatDetectError(f"Failed to decode audio stream: {exc}") from exc


def _estimate_bpm(local_beats: list[float]) -> float:
    """Estimate dominant tempo in [70, 180] BPM from inter-onset intervals."""
    if len(local_beats) < 2:
        return 0.0
    iois = np.diff(np.asarray(local_beats, dtype=np.float64))
    valid_iois = iois[(iois >= 0.22) & (iois <= 2.2)]
    if valid_iois.size == 0:
        return 0.0

    bpms: list[float] = []
    for ioi in valid_iois:
        b = 60.0 / float(ioi)
        while b < 70.0:
            b *= 2.0
        while b > 180.0:
            b *= 0.5
        bpms.append(b)

    arr = np.asarray(bpms, dtype=np.float64)
    # Find dominant cluster within +/- 4 BPM to ignore occasional syncopated hits.
    best_center = float(np.median(arr))
    best_count = -1
    for candidate in arr:
        inliers = arr[np.abs(arr - candidate) <= 4.0]
        if inliers.size > best_count:
            best_count = int(inliers.size)
            best_center = float(np.median(inliers))
    return round(best_center, 1)


def detect_audio_beats(
    source_path: str | Path,
    *,
    source_in: float = 0.0,
    duration: float | None = None,
    timeline_start: float = 0.0,
    bass_focus: bool = True,
    sensitivity: float = 0.5,
    min_gap_sec: float = 0.25,
    on_progress: Callable[[BeatDetectProgress], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> BeatDetectionResult:
    """Detect musical beat/onset timestamps using PyAV + pure-NumPy STFT spectral flux."""
    if cancel_event is not None and cancel_event.is_set():
        raise BeatDetectCancelledError("Beat detection cancelled")

    if on_progress is not None:
        on_progress(BeatDetectProgress(fraction=0.05, stage="decoding"))

    samples, actual_dur = _decode_mono_segment(
        Path(source_path),
        source_in=source_in,
        duration=duration,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )

    if cancel_event is not None and cancel_event.is_set():
        raise BeatDetectCancelledError("Beat detection cancelled")

    if on_progress is not None:
        on_progress(BeatDetectProgress(fraction=0.85, stage="analyzing"))

    if samples.size < _HOP_LENGTH or float(np.max(np.abs(samples))) < 1e-4:
        if on_progress is not None:
            on_progress(BeatDetectProgress(fraction=1.0, stage="done"))
        return BeatDetectionResult(beat_times_sec=[], estimated_bpm=0.0)

    # Center-pad by n_fft // 2 so frame f aligns accurately with t = f * hop / sr.
    pad = _N_FFT // 2
    padded = np.pad(samples, (pad, pad), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, _N_FFT)[::_HOP_LENGTH]
    window = np.hanning(_N_FFT).astype(np.float32)
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    mag = np.abs(spec).astype(np.float32)

    freqs = np.fft.rfftfreq(_N_FFT, d=1.0 / float(BEAT_SAMPLE_RATE))
    if bass_focus:
        weights = np.where(
            freqs < 35.0,
            0.0,
            np.where(
                freqs <= 210.0,
                4.0,
                np.where(freqs <= 1000.0, 0.6, 0.25),
            ),
        ).astype(np.float32)
    else:
        weights = np.where(freqs >= 30.0, 1.0, 0.0).astype(np.float32)

    log_mag = np.log1p(10.0 * mag) * weights[None, :]
    flux = np.zeros(log_mag.shape[0], dtype=np.float32)
    if log_mag.shape[0] > 1:
        flux[1:] = np.maximum(0.0, log_mag[1:] - log_mag[:-1]).sum(axis=1)

    peak_ref = float(np.percentile(flux, 99)) if flux.size > 0 else 0.0
    if peak_ref < 1e-5 or float(flux.max()) < 1e-5:
        if on_progress is not None:
            on_progress(BeatDetectProgress(fraction=1.0, stage="done"))
        return BeatDetectionResult(beat_times_sec=[], estimated_bpm=0.0)

    env = flux / (peak_ref + 1e-8)
    win_half = 22
    kernel = np.ones(2 * win_half + 1, dtype=np.float32) / float(2 * win_half + 1)
    local_mean = np.convolve(np.pad(env, (win_half, win_half), mode="edge"), kernel, mode="valid")

    sens = min(1.0, max(0.0, float(sensitivity)))
    delta = 0.36 - 0.28 * sens
    floor_gate = 0.12 * (1.15 - 0.6 * sens)
    min_gap = max(0.05, float(min_gap_sec))

    picked_local: list[float] = []
    picked_env: list[float] = []
    n_frames = int(env.size)

    for idx in range(n_frames):
        if cancel_event is not None and cancel_event.is_set():
            raise BeatDetectCancelledError("Beat detection cancelled")
        val = float(env[idx])
        if val <= floor_gate or val <= float(local_mean[idx]) + delta:
            continue
        lo = max(0, idx - 2)
        hi = min(n_frames, idx + 3)
        if val < float(env[lo:hi].max()):
            continue

        t_sec = (float(idx) * float(_HOP_LENGTH)) / float(BEAT_SAMPLE_RATE)
        if t_sec > actual_dur + 1e-4:
            break

        if picked_local:
            dt = t_sec - picked_local[-1]
            if dt < min_gap:
                if dt <= 0.045 and val > picked_env[-1]:
                    picked_local[-1] = t_sec
                    picked_env[-1] = val
                continue
        picked_local.append(t_sec)
        picked_env.append(val)

    bpm = _estimate_bpm(picked_local)
    t_offset = max(0.0, float(timeline_start))
    timeline_beats = [round(t_offset + bt, 4) for bt in picked_local]

    if on_progress is not None:
        on_progress(BeatDetectProgress(fraction=1.0, stage="done"))

    return BeatDetectionResult(beat_times_sec=timeline_beats, estimated_bpm=bpm)
