"""Deterministic unit tests for pure-Python PyAV + NumPy audio beat detection."""

from __future__ import annotations

import threading
from pathlib import Path

import av
import numpy as np
import pytest

from layercut.preview.beat_detector import (
    BeatDetectCancelledError,
    BeatDetectError,
    detect_audio_beats,
)


def _write_beat_wav(
    out_path: Path,
    *,
    duration_sec: float = 4.0,
    beat_times_sec: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5),
    sample_rate: int = 44100,
) -> Path:
    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    # Subtle continuous low pad + crisp 80 Hz kick + high click at each beat timestamp.
    audio = 0.015 * np.sin(2.0 * np.pi * 220.0 * t)
    for bt in beat_times_sec:
        dt = t - float(bt)
        mask = (dt >= 0.0) & (dt < 0.14)
        env = np.exp(-dt[mask] * 28.0)
        kick = np.sin(2.0 * np.pi * (95.0 - 40.0 * (dt[mask] / 0.14)) * dt[mask])
        click = 0.35 * np.sin(2.0 * np.pi * 2200.0 * dt[mask]) * np.exp(-dt[mask] * 110.0)
        audio[mask] += 0.85 * env * kick + click

    pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("pcm_s16le", rate=sample_rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(pcm[None, :], format="s16", layout="mono")
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return out_path


def test_detect_audio_beats_120_bpm_and_offset_mapping(tmp_path: Path) -> None:
    true_beats = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
    wav_path = _write_beat_wav(tmp_path / "kick_120bpm.wav", duration_sec=4.0, beat_times_sec=true_beats)

    res = detect_audio_beats(wav_path, bass_focus=True, sensitivity=0.5)
    assert res.estimated_bpm == pytest.approx(120.0, abs=3.0)
    assert len(res.beat_times_sec) == len(true_beats)
    for detected, expected in zip(res.beat_times_sec, true_beats):
        assert abs(detected - expected) <= 0.040

    # Full-band mode also detects the beats cleanly.
    res_full = detect_audio_beats(wav_path, bass_focus=False, sensitivity=0.5)
    assert res_full.estimated_bpm == pytest.approx(120.0, abs=3.0)
    assert len(res_full.beat_times_sec) == len(true_beats)

    # Trimmed clip (source_in=1.0, duration=2.0, timeline_start=5.0) maps beats to 5.0, 5.5, 6.0, 6.5.
    res_trim = detect_audio_beats(
        wav_path,
        source_in=1.0,
        duration=2.0,
        timeline_start=5.0,
        bass_focus=True,
        sensitivity=0.5,
    )
    assert res_trim.estimated_bpm == pytest.approx(120.0, abs=3.0)
    assert len(res_trim.beat_times_sec) >= 3
    for bt in res_trim.beat_times_sec:
        assert 4.96 <= bt <= 7.04
        nearest = min(abs(bt - (5.0 + k * 0.5)) for k in range(5))
        assert nearest <= 0.040


def test_detect_audio_beats_silence_cancel_and_error_guards(tmp_path: Path, make_png_image) -> None:
    # Pure silence -> 0 beats, 0.0 BPM
    silent_wav = _write_beat_wav(tmp_path / "silence.wav", duration_sec=2.0, beat_times_sec=())
    silent_pcm = np.zeros((1, 44100 * 2), dtype=np.int16)
    with av.open(str(silent_wav), mode="w") as container:
        stream = container.add_stream("pcm_s16le", rate=44100)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(silent_pcm, format="s16", layout="mono")
        frame.sample_rate = 44100
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)

    res_silent = detect_audio_beats(silent_wav)
    assert res_silent.beat_times_sec == []
    assert res_silent.estimated_bpm == 0.0

    # Cancellation raises BeatDetectCancelledError
    wav_path = _write_beat_wav(tmp_path / "cancel_test.wav")
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(BeatDetectCancelledError):
        detect_audio_beats(wav_path, cancel_event=cancel_ev)

    # No audio stream or corrupt file raises BeatDetectError
    png_path = make_png_image("no_audio.png")
    with pytest.raises(BeatDetectError, match="no audio"):
        detect_audio_beats(png_path)

    bad_path = tmp_path / "corrupt.wav"
    bad_path.write_bytes(b"not a valid audio file")
    with pytest.raises(BeatDetectError):
        detect_audio_beats(bad_path)
