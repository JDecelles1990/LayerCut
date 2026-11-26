"""Unit tests for off-thread 48kHz audio mixing, audio signature filtering, and waveforms."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from layercut.core.models import (
    BlendMode,
    Clip,
    Project,
    ResolutionPreset,
    Track,
    TrackKind,
    Transform,
)
from layercut.paths import find_ffmpeg, subprocess_creationflags
from layercut.preview.audio_player import (
    AUDIO_SAMPLE_RATE,
    CHUNK_FRAMES,
    PreviewAudioPlayer,
    ProjectAudioMixer,
    audio_state_signature,
)
from layercut.preview.waveform import WaveformCache, extract_waveform_peaks


def _make_wav_two_part(out_path: Path, *, amp_first: float = 0.8, amp_second: float = 0.0) -> Path:
    """Generate a 2.0s stereo 48kHz WAV: [0,1s] sine at amp_first, [1,2s] sine at amp_second."""
    ffmpeg = find_ffmpeg()
    subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration=1.0,volume={amp_first * 8.0:.3f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration=1.0,volume={amp_second * 8.0:.3f}",
            "-filter_complex",
            "[0:a][1:a]concat=n=2:v=0:a=1,aformat=channel_layouts=stereo[a]",
            "-map",
            "[a]",
            str(out_path),
        ],
        check=True,
        capture_output=True,
        creationflags=subprocess_creationflags(),
    )
    return out_path


def _rms_s16(pcm_bytes: bytes) -> float:
    arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0


def test_project_audio_mixer_volume_mute_source_in_and_gaps(tmp_path: Path) -> None:
    wav_path = _make_wav_two_part(tmp_path / "tone_then_silence.wav", amp_first=0.8, amp_second=0.0)

    clip = Clip(
        id="c1",
        source_path=str(wav_path),
        timeline_start=1.0,
        duration=1.5,
        source_in=0.25,
        has_audio=True,
        volume=1.0,
        muted=False,
    )
    track = Track(id="a1", name="A1", kind=TrackKind.AUDIO, clips=[clip])
    project = Project(resolution=ResolutionPreset.HD_720P, fps=30, tracks=[track])

    mixer = ProjectAudioMixer()
    try:
        # Gap [0.0, 0.5s) -> pure silence
        gap_pcm = mixer.mix_chunk(project, start_sample=0, frame_count=CHUNK_FRAMES)
        assert len(gap_pcm) == CHUNK_FRAMES * 4
        assert _rms_s16(gap_pcm) == 0.0

        # Active loud region: timeline 1.1s -> source_in 0.25 + 0.1 = 0.35s (in loud [0,1s])
        loud_pcm = mixer.mix_chunk(
            project,
            start_sample=int(1.1 * AUDIO_SAMPLE_RATE),
            frame_count=CHUNK_FRAMES,
        )
        rms_full = _rms_s16(loud_pcm)
        assert rms_full > 5000.0

        # Volume scaling -> ~0.5x RMS
        clip.volume = 0.5
        half_pcm = mixer.mix_chunk(
            project,
            start_sample=int(1.1 * AUDIO_SAMPLE_RATE),
            frame_count=CHUNK_FRAMES,
        )
        rms_half = _rms_s16(half_pcm)
        assert rms_half == pytest.approx(rms_full * 0.5, rel=0.05)

        # source_in + 0.9s = 1.15s falls in silent second half -> ~0 RMS
        tail_pcm = mixer.mix_chunk(
            project,
            start_sample=int(1.9 * AUDIO_SAMPLE_RATE),
            frame_count=CHUNK_FRAMES,
        )
        assert _rms_s16(tail_pcm) < 5.0

        # Clip mute -> silence
        clip.muted = True
        assert _rms_s16(mixer.mix_chunk(project, int(1.1 * AUDIO_SAMPLE_RATE), CHUNK_FRAMES)) == 0.0

        # Track mute -> silence even when clip unmuted
        clip.muted = False
        track.muted = True
        assert _rms_s16(mixer.mix_chunk(project, int(1.1 * AUDIO_SAMPLE_RATE), CHUNK_FRAMES)) == 0.0
    finally:
        mixer.close()


def test_audio_state_signature_ignores_visual_only_edits() -> None:
    proj = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                id="v1",
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        id="c1",
                        source_path="clip.mp4",
                        timeline_start=0.0,
                        duration=2.0,
                        has_audio=True,
                        volume=0.8,
                    )
                ],
            )
        ],
    )
    sig_initial = audio_state_signature(proj)

    # Pure visual edits MUST NOT change audio_state_signature.
    proj.tracks[0].clips[0].blend_mode = BlendMode.SCREEN
    proj.tracks[0].clips[0].opacity = 0.45
    proj.tracks[0].clips[0].transform = Transform(scale=3.16, offset_x=25.0, offset_y=-40.0)
    proj.tracks[0].visible = False
    proj.resolution = ResolutionPreset.HD_720P_9X16
    assert audio_state_signature(proj) == sig_initial

    # Audio-relevant edits MUST change audio_state_signature.
    proj.tracks[0].clips[0].volume = 0.5
    sig_vol = audio_state_signature(proj)
    assert sig_vol != sig_initial

    proj.tracks[0].clips[0].muted = True
    assert audio_state_signature(proj) != sig_vol


def test_preview_audio_player_headless_fallback_and_lifecycle(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    wav_path = _make_wav_two_part(tmp_path / "play.wav", amp_first=0.5, amp_second=0.5)
    proj = Project(
        tracks=[
            Track(
                name="A1",
                kind=TrackKind.AUDIO,
                clips=[Clip(source_path=str(wav_path), timeline_start=0.0, duration=2.0, has_audio=True)],
            )
        ]
    )

    # Headless null-device fallback degrades cleanly with zero crashes.
    headless_player = PreviewAudioPlayer(force_null_device=True)
    assert headless_player.is_audio_available is False
    headless_player.play(proj, 0.0)
    assert headless_player.current_time_seconds() is None
    headless_player.resync(proj, 0.5)
    headless_player.pause()
    headless_player.shutdown()

    # Standard player on local Windows machine (or headless CI if no device) cleans up cleanly.
    player = PreviewAudioPlayer()
    try:
        player.play(proj, 0.0)
        app.processEvents()
        time.sleep(0.05)
        app.processEvents()
        player.resync(proj, 0.4)
        player.pause()
    finally:
        player.shutdown()


def test_waveform_extraction_trim_slicing_and_cache_invalidation(tmp_path: Path) -> None:
    wav_path = tmp_path / "wf_test.wav"
    _make_wav_two_part(wav_path, amp_first=0.8, amp_second=0.0)

    peaks = extract_waveform_peaks(wav_path, peaks_per_second=100)
    assert peaks is not None
    assert peaks.peaks.ndim == 1
    assert peaks.peaks.size >= 180

    # Full clip [0, 2s]: first half loud, second half silent.
    full_env = peaks.slice_for_clip(0.0, 2.0, 40)
    assert full_env[:15].mean() > 0.4
    assert full_env[25:].max() < 0.02

    # Split/trimmed right clip [source_in=1.1s, duration=0.8s] -> purely silent half.
    right_env = peaks.slice_for_clip(1.1, 0.8, 20)
    assert right_env.max() < 0.02

    # Cache test + Safeguard 4 file overwrite invalidation via (size, mtime_ns).
    cache = WaveformCache(use_disk_cache=True, cache_root=tmp_path / "wf_cache")
    first_cached = cache.get_or_extract(wav_path)
    assert first_cached is not None
    assert cache.get_if_cached(wav_path) is not None

    # Overwrite the exact same file path with loud audio in BOTH halves and verify invalidation.
    time.sleep(0.02)
    _make_wav_two_part(wav_path, amp_first=0.9, amp_second=0.9)
    assert cache.get_if_cached(wav_path) is None
    refreshed = cache.get_or_extract(wav_path)
    assert refreshed is not None
    refreshed_right = refreshed.slice_for_clip(1.1, 0.8, 20)
    assert refreshed_right.mean() > 0.5
