"""Milestone 8 tests for Speed Control, Smooth Slow-Mo, Reverse, Color Grading parity, and Audio/Decoder safeguards."""

from __future__ import annotations

import subprocess
from pathlib import Path

import av
import numpy as np
import pytest
from PySide6.QtGui import QImage, QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from layercut.core.media_probe import probe_media
from layercut.core.models import (
    BlendMode,
    Clip,
    ColorGrade,
    Project,
    ResolutionPreset,
    SmoothSlowMoMode,
    Track,
    TrackKind,
)
from layercut.paths import find_ffmpeg, subprocess_creationflags
from layercut.preview.audio_player import (
    _MAX_RETIMED_AUDIO_BYTES,
    AUDIO_SAMPLE_RATE,
    ProjectAudioMixer,
    audio_state_signature,
)
from layercut.preview.compositor import LayerFrame, composite_layers_cpu
from layercut.preview.gl_preview import GLCompositorRenderer
from layercut.preview.proxy_decoder import (
    ProxyDecoder,
    make_retimed_preview_key,
    needs_retimed_preview_cache,
)
from layercut.preview.proxy_generator import generate_retimed_preview_clip
from layercut.preview.waveform import extract_waveform_peaks
from layercut.render.exporter import export_project
from layercut.render.ffmpeg_builder import (
    build_atempo_chain,
    build_atempo_factors,
    build_filter_complex,
)


def _save_rgba_png(path: Path, rgba: np.ndarray) -> None:
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w, _ = arr.shape
    img = QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
    assert img.save(str(path), "PNG")


def _load_rgb_png(path: Path) -> np.ndarray:
    img = QImage(str(path)).convertToFormat(QImage.Format.Format_RGBA8888)
    assert not img.isNull()
    w, h = img.width(), img.height()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=h * w * 4).reshape((h, w, 4)).copy()
    return arr[..., :3]


def _run_ffmpeg(args: list[str]) -> None:
    ffmpeg = find_ffmpeg()
    res = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
        creationflags=subprocess_creationflags(),
    )
    if res.returncode != 0:
        raise AssertionError(f"FFmpeg failed ({res.returncode}): {res.stderr}")


def _make_red_then_blue_with_ramp_audio(out_path: Path) -> Path:
    """Create a 2.0s synthetic MP4: first 1.0s is pure red with 330Hz, second 1.0s is pure blue with 880Hz."""
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=#ff0000:s=160x90:r=30:d=1.0",
            "-f",
            "lavfi",
            "-i",
            "color=c=#0000ff:s=160x90:r=30:d=1.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:sample_rate=48000:duration=1.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=1.0",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v];[2:a][3:a]concat=n=2:v=0:a=1,aformat=sample_fmts=fltp:channel_layouts=stereo[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "10",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            str(out_path),
        ]
    )
    return out_path


def _read_video_rgb_at(mp4_path: Path, timestamp_sec: float) -> np.ndarray:
    dec = ProxyDecoder(max_height=540, use_disk_cache=False)
    try:
        arr = dec.decode_frame(mp4_path, timestamp_sec, is_image=False)
        assert arr is not None
        return arr[..., :3]
    finally:
        dec.close()


def test_atempo_chaining_and_ffmpeg_filter_builder_safeguards(tmp_path: Path) -> None:
    assert build_atempo_factors(1.0) == []
    assert build_atempo_chain(1.0) == ""
    assert build_atempo_factors(0.25) == [0.5, 0.5]
    assert build_atempo_chain(0.25) == "atempo=0.500000,atempo=0.500000"
    assert build_atempo_factors(4.0) == [2.0, 2.0]
    assert build_atempo_factors(8.0) == [2.0, 2.0, 2.0]

    png_path = tmp_path / "img.png"
    _save_rgba_png(png_path, np.full((64, 64, 4), [10, 200, 30, 255], dtype=np.uint8))
    img_clip = Clip(
        source_path=str(png_path),
        duration=2.0,
        speed=0.5,
        reversed=True,
        smooth_slow_mo=SmoothSlowMoMode.OPTICAL_FLOW,
    )
    vid_clip = Clip(
        source_path=str(tmp_path / "fake.mp4"),
        duration=2.0,
        source_in=0.5,
        speed=0.5,
        reversed=True,
        smooth_slow_mo=SmoothSlowMoMode.OPTICAL_FLOW,
        preserve_pitch=False,
        has_audio=True,
    )
    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[img_clip, vid_clip])],
    )
    # Build graph treating fake.mp4 as video and img.png as image
    vid_clip.timeline_start = 2.0
    spec = build_filter_complex(project)
    # Still image must never emit reverse/minterpolate; video clip emits reverse + mci + tpad + asetrate
    assert "[0:v]trim=start=0.000000:duration=2.000000,fps=30" in spec.filter_complex
    assert "reverse" in spec.filter_complex
    assert "minterpolate=fps=30:mi_mode=mci" in spec.filter_complex
    assert "tpad=stop=-1:stop_mode=clone" in spec.filter_complex
    assert "areverse" in spec.filter_complex
    assert "asetrate=24000" in spec.filter_complex


def test_export_slowmo_tpad_and_reverse_video_audio(tmp_path: Path) -> None:
    src = _make_red_then_blue_with_ramp_audio(tmp_path / "red_blue.mp4")

    # 1. Optical flow / Frame blend at 0.5x on 1.0s slice -> full 2.0s duration (tpad prevents frame drop)
    for mode in (SmoothSlowMoMode.FRAME_BLEND, SmoothSlowMoMode.OPTICAL_FLOW):
        proj_slow = Project(
            resolution=ResolutionPreset.HD_720P,
            fps=30,
            tracks=[
                Track(
                    name="V1",
                    kind=TrackKind.VIDEO,
                    clips=[
                        Clip(
                            source_path=str(src),
                            timeline_start=0.0,
                            duration=2.0,
                            source_in=0.0,
                            speed=0.5,
                            smooth_slow_mo=mode,
                            has_audio=True,
                        )
                    ],
                )
            ],
        )
        out_slow = tmp_path / f"slow_{mode.value}.mp4"
        export_project(proj_slow, out_slow, prefer_nvenc=False)
        info_slow = probe_media(out_slow)
        assert info_slow.duration == pytest.approx(2.0, abs=0.08)

    # 2. Reverse 2.0s clip -> t=0.2s is BLUE (from end) & high-freq (~880 Hz), t=1.8s is RED (from start) & ~330 Hz
    proj_rev = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path=str(src),
                        timeline_start=0.0,
                        duration=2.0,
                        source_in=0.0,
                        speed=1.0,
                        reversed=True,
                        has_audio=True,
                    )
                ],
            )
        ],
    )
    out_rev = tmp_path / "reversed_export.mp4"
    export_project(proj_rev, out_rev, prefer_nvenc=False)

    rgb_early = _read_video_rgb_at(out_rev, 0.25)
    rgb_late = _read_video_rgb_at(out_rev, 1.75)
    c_early = rgb_early[rgb_early.shape[0] // 2, rgb_early.shape[1] // 2]
    c_late = rgb_late[rgb_late.shape[0] // 2, rgb_late.shape[1] // 2]
    assert int(c_early[2]) > int(c_early[0]) + 150
    assert int(c_late[0]) > int(c_late[2]) + 150

    # Check reversed audio peak frequency: early window should have higher zero-crossing rate than late window
    with av.open(str(out_rev)) as container:
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=48000)
        pcm_parts = [
            f.to_ndarray()[0]
            for frame in container.decode(container.streams.audio[0])
            for f in resampler.resample(frame)
        ]
        mono = np.concatenate(pcm_parts)
    early_seg = mono[4800:24000]
    late_seg = mono[48000 + 24000 : 48000 + 43200]
    zc_early = int(np.sum((early_seg[:-1] < 0) & (early_seg[1:] >= 0)))
    zc_late = int(np.sum((late_seg[:-1] < 0) & (late_seg[1:] >= 0)))
    assert zc_early > zc_late * 2.0


def test_retimed_proxy_eof_safety_cache_invalidation_and_playback(tmp_path: Path) -> None:
    src = _make_red_then_blue_with_ramp_audio(tmp_path / "src_retimed.mp4")
    info = probe_media(src)
    clip = Clip(
        id="rev1",
        source_path=str(src),
        timeline_start=0.0,
        duration=2.0,
        source_in=0.0,
        speed=1.0,
        reversed=True,
    )
    assert needs_retimed_preview_cache(clip, is_image=False) is True
    assert needs_retimed_preview_cache(clip, is_image=True) is False
    assert generate_retimed_preview_clip(src, clip, media_info=info, fps=30, cache_root=tmp_path) is not None

    dec = ProxyDecoder(max_height=540, use_disk_cache=False, proxy_cache_dir=tmp_path)
    try:
        # Safeguard #2: direct decode at exact EOF timestamp must return last valid BLUE frame, not None
        eof_rgba = dec.decode_frame(src, info.duration, is_image=False)
        assert eof_rgba is not None
        center_eof = eof_rgba[eof_rgba.shape[0] // 2, eof_rgba.shape[1] // 2, :3]
        assert int(center_eof[2]) > int(center_eof[0]) + 150

        # Direct fallback (before retimed cache exists in a separate cache dir): play reversed clip frame 0 -> BLUE
        fresh_dir = tmp_path / "fresh"
        fresh_dir.mkdir()
        dec2 = ProxyDecoder(max_height=540, use_disk_cache=False, proxy_cache_dir=fresh_dir)
        try:
            proj = Project(
                resolution=ResolutionPreset.HD_720P,
                fps=30,
                tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[clip])],
            )
            layers0 = dec2.decode_project_layers(proj, 0.0, is_playing=False)
            assert len(layers0) == 1
            c0 = layers0[0].rgba[layers0[0].rgba.shape[0] // 2, layers0[0].rgba.shape[1] // 2, :3]
            assert int(c0[2]) > int(c0[0]) + 150

            # Generate + register retimed preview cache -> plays 30fps forward with <=1 initial seek!
            res = generate_retimed_preview_clip(
                src, clip, media_info=info, fps=30, cache_root=fresh_dir
            )
            assert res is not None
            key, retimed_mp4 = res
            assert dec2.register_retimed_proxy(key, retimed_mp4) is True
            seeks_before = dec2.total_seeks
            for idx in range(25):
                ls = dec2.decode_project_layers(proj, idx / 30.0, is_playing=True)
                assert len(ls) == 1
            assert (dec2.total_seeks - seeks_before) <= 1

            # Safeguard #3: editing speed immediately invalidates signature key lookup (stale proxy NOT used!)
            clip.speed = 2.0
            clip.duration = 1.0
            new_key = make_retimed_preview_key(clip, fps=30, rotation=info.rotation, is_image=False)
            assert new_key != key
            assert dec2.resolve_retimed_proxy(new_key) is None
        finally:
            dec2.close()
    finally:
        dec.close()


def test_audio_retimed_signature_lru_cap_and_waveform(tmp_path: Path) -> None:
    src = _make_red_then_blue_with_ramp_audio(tmp_path / "audio_retime.mp4")
    c_a = Clip(id="a1", source_path=str(src), timeline_start=0.0, duration=2.0, has_audio=True)
    proj = Project(tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[c_a])])

    sig0 = audio_state_signature(proj)
    # ColorGrade & smooth_slow_mo edits must NOT invalidate audio signature
    c_a.color_grade.temperature = 0.7
    c_a.color_grade.sharpness = 0.5
    c_a.smooth_slow_mo = SmoothSlowMoMode.OPTICAL_FLOW
    assert audio_state_signature(proj) == sig0

    # Speed, reverse, and preserve_pitch MUST invalidate audio signature
    c_a.speed = 2.0
    sig_spd = audio_state_signature(proj)
    assert sig_spd != sig0
    c_a.reversed = True
    assert audio_state_signature(proj) != sig_spd

    # Mixer decodes reversed audio + enforces LRU byte budget
    mixer = ProjectAudioMixer()
    try:
        c_rev = Clip(
            id="rev-aud",
            source_path=str(src),
            timeline_start=0.0,
            duration=2.0,
            source_in=0.0,
            speed=1.0,
            reversed=True,
            has_audio=True,
        )
        rev_proj = Project(tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[c_rev])])
        early_pcm = np.frombuffer(
            mixer.mix_chunk(rev_proj, int(0.25 * AUDIO_SAMPLE_RATE), 8192), dtype=np.int16
        )[::2]
        late_pcm = np.frombuffer(
            mixer.mix_chunk(rev_proj, int(1.65 * AUDIO_SAMPLE_RATE), 8192), dtype=np.int16
        )[::2]
        zc_e = int(np.sum((early_pcm[:-1] < 0) & (early_pcm[1:] >= 0)))
        zc_l = int(np.sum((late_pcm[:-1] < 0) & (late_pcm[1:] >= 0)))
        assert zc_e > zc_l * 2.0

        # Waveform slice flips when reversed=True
        wf = extract_waveform_peaks(src, peaks_per_second=50)
        assert wf is not None
        fwd_env = wf.slice_for_clip(0.0, 2.0, 40, speed=1.0, reversed=False)
        rev_env = wf.slice_for_clip(0.0, 2.0, 40, speed=1.0, reversed=True)
        np.testing.assert_allclose(rev_env, fwd_env[::-1])

        # Verify byte budget accounting is tracked and bounded
        assert mixer._retimed_pcm_bytes > 0
        assert mixer._retimed_pcm_bytes <= _MAX_RETIMED_AUDIO_BYTES
    finally:
        mixer.close()
        assert mixer._retimed_pcm_bytes == 0


def test_expanded_color_grade_3way_cpu_glsl_and_ffmpeg_parity(tmp_path: Path) -> None:
    _app = QApplication.instance() or QApplication([])
    # Build 1280x720 smooth textured test card with luma step edges (sharpness) & transparent top strip
    h, w = 720, 1280
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    step = ((xx // 24) % 2) * 28.0
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(95.0 + 70.0 * np.sin(xx * 0.015) + step, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(105.0 + 65.0 * np.cos(yy * 0.018) + step, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(115.0 + 60.0 * np.sin((xx + yy) * 0.012) + step, 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    rgba[:24, :, 3] = 0

    src_png = tmp_path / "color_card.png"
    _save_rgba_png(src_png, rgba)

    cg = ColorGrade(
        exposure=0.22,
        contrast=1.18,
        saturation=1.22,
        vignette=0.42,
        brightness=0.15,
        temperature=0.35,
        tint=-0.20,
        highlights=-0.25,
        shadows=0.30,
        sharpness=0.55,
    )

    # 1. CPU reference composite
    layer = LayerFrame(rgba=rgba, blend_mode=BlendMode.NORMAL, opacity=1.0, color_grade=cg)
    cpu_out = composite_layers_cpu([layer], (w, h), render_size=(w, h))

    # 2. GLSL 3.3 offscreen composite + Rule #9 glGetError() == 0 check
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    assert ctx.create()
    surf = QOffscreenSurface()
    surf.setFormat(fmt)
    surf.create()
    assert ctx.makeCurrent(surf)
    renderer = GLCompositorRenderer()
    try:
        assert renderer.initialize() is True
        gl = ctx.functions()
        fbo = renderer.render_to_fbo([layer], (w, h), render_size=(w, h))
        assert fbo is not None
        assert gl.glGetError() == 0
        gl_out = renderer.readback_rgba(fbo)
        mae_gl_cpu = float(
            np.abs(gl_out[..., :3].astype(np.float32) - cpu_out[..., :3].astype(np.float32)).mean()
        )
        assert mae_gl_cpu < 2.2
        # Transparent top row must remain transparent background color [0,0,0] in canvas
        np.testing.assert_allclose(gl_out[:12, w // 2, :3], 0, atol=2)
    finally:
        renderer.cleanup()
        ctx.doneCurrent()
        surf.destroy()

    # 3. FFmpeg 9.1 headless filter_complex execution matching CPU/GLSL
    clip = Clip(source_path=str(src_png), duration=0.5, color_grade=cg)
    proj = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[clip])],
    )
    fg = build_filter_complex(proj)
    out_png = tmp_path / "ff_color_out.png"
    _run_ffmpeg(
        [
            *fg.input_args,
            "-filter_complex",
            fg.filter_complex,
            "-map",
            fg.video_out_label,
            "-frames:v",
            "1",
            str(out_png),
            "-map",
            fg.audio_out_label,
            "-f",
            "null",
            "NUL",
        ]
    )
    ff_rgb = _load_rgb_png(out_png).astype(np.float32)
    mae_ff_cpu = float(np.abs(ff_rgb - cpu_out[..., :3].astype(np.float32)).mean())
    assert mae_ff_cpu < 3.0
    np.testing.assert_allclose(ff_rgb[:12, w // 2, :], 0, atol=2)
