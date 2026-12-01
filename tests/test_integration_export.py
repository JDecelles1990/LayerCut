"""End-to-end integration tests with real FFmpeg synthesis, export, ffprobe, and PyAV frame checks."""

from __future__ import annotations

import threading
from pathlib import Path

import av
import numpy as np
import pytest

from layercut.ai.matte_engine import write_grayscale_mp4, write_grayscale_png
from layercut.core.editing import compute_fill_frame_scale
from layercut.core.media_probe import probe_media
from layercut.core.models import (
    BlendMode,
    CalloutStyle,
    CanvasCallout,
    Clip,
    ColorGrade,
    CutoutEffect,
    Project,
    ResolutionPreset,
    TextAlign,
    Track,
    TrackKind,
    Transform,
    TransformKeyframe,
    VideoFx,
)
from layercut.preview.callout_renderer import build_callout_layer_frames, export_callout_pngs
from layercut.preview.compositor import composite_layers_cpu
from layercut.preview.proxy_decoder import ProxyDecoder
from layercut.render.exporter import (
    ExportCancelledError,
    ExportProgress,
    export_project,
)


def _decode_midpoint_rgb(video_path: Path, target_time_sec: float = 1.0) -> np.ndarray:
    """Decode the frame closest to target_time_sec as an HxWx3 float32 RGB array."""
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base) if stream.time_base else (1.0 / 30.0)
        best_frame: np.ndarray | None = None
        best_diff = float("inf")
        for frame in container.decode(stream):
            pts_sec = (frame.pts * time_base) if frame.pts is not None else 0.0
            diff = abs(pts_sec - target_time_sec)
            if diff < best_diff:
                best_diff = diff
                best_frame = frame.to_ndarray(format="rgb24").astype(np.float32)
            if pts_sec > target_time_sec + 0.1 and best_frame is not None:
                break
    assert best_frame is not None, f"Could not decode any video frame from {video_path}"
    return best_frame


def _center_mean_rgb(rgb_frame: np.ndarray) -> np.ndarray:
    """Average the central 50% crop to avoid edge artifacts."""
    h, w, _ = rgb_frame.shape
    crop = rgb_frame[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    return crop.mean(axis=(0, 1))


def test_media_probe_video_and_image(make_testsrc_clip, make_png_image) -> None:
    clip_path = make_testsrc_clip("probe_test.mp4", duration=1.5, width=640, height=360, fps=30)
    info = probe_media(clip_path)
    assert info.has_video is True
    assert info.has_audio is True
    assert info.is_image is False
    assert info.width == 640
    assert info.height == 360
    assert info.fps == pytest.approx(30.0, abs=0.1)
    assert info.duration == pytest.approx(1.5, abs=0.15)

    png_path = make_png_image("probe_still.png", width=320, height=180)
    png_info = probe_media(png_path)
    assert png_info.has_video is True
    assert png_info.has_audio is False
    assert png_info.is_image is True
    assert png_info.width == 320
    assert png_info.height == 180


def test_export_screen_blend_720p_with_pixel_verification(make_color_clip, tmp_path: Path) -> None:
    base_clip = make_color_clip("base_orange.mp4", "#CC6633", duration=2.0, freq_hz=440)
    top_clip = make_color_clip("top_blue.mp4", "#3399CC", duration=2.0, freq_hz=660)

    project = Project(
        name="Screen Blend Export",
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path=str(base_clip),
                        timeline_start=0.0,
                        duration=2.0,
                        has_audio=True,
                    )
                ],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path=str(top_clip),
                        timeline_start=0.0,
                        duration=2.0,
                        opacity=0.7,
                        blend_mode=BlendMode.SCREEN,
                        has_audio=True,
                    )
                ],
            ),
        ],
    )

    progress_events: list[ExportProgress] = []
    out_mp4 = tmp_path / "export_screen.mp4"
    result = export_project(
        project,
        out_mp4,
        on_progress=progress_events.append,
        prefer_nvenc=False,
    )

    assert result.output_path == out_mp4
    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 0
    assert progress_events and progress_events[-1].fraction == pytest.approx(1.0)

    info = probe_media(out_mp4)
    assert info.width == 1280
    assert info.height == 720
    assert info.fps == pytest.approx(30.0, abs=0.1)
    assert info.duration == pytest.approx(2.0, abs=0.15)
    assert info.has_audio is True

    base_rgb = _center_mean_rgb(_decode_midpoint_rgb(base_clip, 1.0)) / 255.0
    top_rgb = _center_mean_rgb(_decode_midpoint_rgb(top_clip, 1.0)) / 255.0
    screen_rgb = 1.0 - (1.0 - base_rgb) * (1.0 - top_rgb)
    expected_rgb = (0.3 * base_rgb + 0.7 * screen_rgb) * 255.0

    actual_rgb = _center_mean_rgb(_decode_midpoint_rgb(out_mp4, 1.0))
    np.testing.assert_allclose(actual_rgb, expected_rgb, atol=8.0)


def test_export_multiply_blend_720p_with_pixel_verification(make_color_clip, tmp_path: Path) -> None:
    base_clip = make_color_clip("base_orange.mp4", "#CC6633", duration=2.0, freq_hz=440)
    top_clip = make_color_clip("top_blue.mp4", "#3399CC", duration=2.0, freq_hz=660)

    project = Project(
        name="Multiply Blend Export",
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(base_clip), timeline_start=0.0, duration=2.0)],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path=str(top_clip),
                        timeline_start=0.0,
                        duration=2.0,
                        opacity=1.0,
                        blend_mode=BlendMode.MULTIPLY,
                    )
                ],
            ),
        ],
    )

    out_mp4 = tmp_path / "export_multiply.mp4"
    result = export_project(project, out_mp4, prefer_nvenc=False)
    assert result.encoder_used == "libx264"
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0

    info = probe_media(out_mp4)
    assert info.width == 1280
    assert info.height == 720
    assert info.fps == pytest.approx(30.0, abs=0.1)
    assert info.duration == pytest.approx(2.0, abs=0.15)

    base_rgb = _center_mean_rgb(_decode_midpoint_rgb(base_clip, 1.0)) / 255.0
    top_rgb = _center_mean_rgb(_decode_midpoint_rgb(top_clip, 1.0)) / 255.0
    expected_rgb = (base_rgb * top_rgb) * 255.0

    actual_rgb = _center_mean_rgb(_decode_midpoint_rgb(out_mp4, 1.0))
    np.testing.assert_allclose(actual_rgb, expected_rgb, atol=8.0)


def test_export_cancel_terminates_cleanly(make_testsrc_clip, tmp_path: Path) -> None:
    clip = make_testsrc_clip("long_src.mp4", duration=4.0, width=1280, height=720, fps=30)
    project = Project(
        resolution=ResolutionPreset.FHD_1080P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(clip), timeline_start=0.0, duration=4.0, has_audio=True)],
            )
        ],
    )

    cancel_event = threading.Event()

    def _cancel_on_first_progress(_: ExportProgress) -> None:
        cancel_event.set()

    out_mp4 = tmp_path / "cancelled.mp4"
    with pytest.raises(ExportCancelledError):
        export_project(
            project,
            out_mp4,
            on_progress=_cancel_on_first_progress,
            cancel_event=cancel_event,
            prefer_nvenc=False,
        )

    assert not out_mp4.exists()


def test_nvenc_failure_falls_back_to_libx264(
    monkeypatch: pytest.MonkeyPatch,
    make_color_clip,
    tmp_path: Path,
) -> None:
    base_clip = make_color_clip("base.mp4", "#808080", duration=1.0)
    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(base_clip), timeline_start=0.0, duration=1.0)],
            )
        ],
    )

    # Simulate probe reporting True while forcing h264_nvenc attempt to fail at runtime.
    monkeypatch.setattr("layercut.render.exporter.probe_nvenc_available", lambda _bin=None: True)
    real_run_encode = __import__("layercut.render.exporter", fromlist=["_run_ffmpeg_encode"])._run_ffmpeg_encode

    def _fake_run_encode(*, cmd, output_file, total_duration, encoder, start_wall, on_progress, cancel_event):
        if encoder == "h264_nvenc":
            return (1, "Simulated h264_nvenc initialization failure")
        return real_run_encode(
            cmd=cmd,
            output_file=output_file,
            total_duration=total_duration,
            encoder=encoder,
            start_wall=start_wall,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    monkeypatch.setattr("layercut.render.exporter._run_ffmpeg_encode", _fake_run_encode)

    out_mp4 = tmp_path / "fallback.mp4"
    result = export_project(project, out_mp4, prefer_nvenc=True)
    assert result.encoder_used == "libx264"
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0


def test_export_9x16_vertical_720p_blended_with_pixel_verification(
    make_color_clip,
    tmp_path: Path,
) -> None:
    # Base 16:9 horizontal clip scaled with Fill Frame to cover 9:16 (720x1280) without black bars.
    base_wide = make_color_clip("base_wide.mp4", "#CC6633", duration=1.5, width=1280, height=720, freq_hz=440)
    top_tall = make_color_clip("top_tall.mp4", "#3399CC", duration=1.5, width=720, height=1280, freq_hz=660)

    fill_scale = compute_fill_frame_scale(1280, 720, 720, 1280)
    project = Project(
        name="9x16 Vertical Story",
        resolution=ResolutionPreset.HD_720P_9X16,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path=str(base_wide),
                        timeline_start=0.0,
                        duration=1.5,
                        transform=Transform(scale=fill_scale),
                        has_audio=True,
                    )
                ],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path=str(top_tall),
                        timeline_start=0.0,
                        duration=1.5,
                        opacity=0.7,
                        blend_mode=BlendMode.SCREEN,
                        has_audio=True,
                    )
                ],
            ),
        ],
    )

    out_mp4 = tmp_path / "export_9x16.mp4"
    result = export_project(project, out_mp4, prefer_nvenc=False)
    assert result.output_path == out_mp4
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0

    info = probe_media(out_mp4)
    assert info.width == 720
    assert info.height == 1280
    assert info.fps == pytest.approx(30.0, abs=0.1)
    assert info.duration == pytest.approx(1.5, abs=0.15)
    assert info.has_audio is True

    base_rgb = _center_mean_rgb(_decode_midpoint_rgb(base_wide, 0.75)) / 255.0
    top_rgb = _center_mean_rgb(_decode_midpoint_rgb(top_tall, 0.75)) / 255.0
    screen_rgb = 1.0 - (1.0 - base_rgb) * (1.0 - top_rgb)
    expected_rgb = (0.3 * base_rgb + 0.7 * screen_rgb) * 255.0

    frame_rgb = _decode_midpoint_rgb(out_mp4, 0.75)
    assert frame_rgb.shape == (1280, 720, 3)
    # Verify top, center, and bottom regions all match the blended color (zero black bars).
    for y_band in (60, 640, 1220):
        np.testing.assert_allclose(frame_rgb[y_band, 360], expected_rgb, atol=8.0)


def test_export_keyframed_move_and_scale_with_screen_blend_matches_preview(
    make_color_clip,
    tmp_path: Path,
) -> None:
    base_clip = make_color_clip("kf_base.mp4", "#334466", duration=2.5, width=1280, height=720)
    top_clip = make_color_clip("kf_top.mp4", "#EE6622", duration=2.0, width=640, height=360)

    # Safeguard 2: non-zero timeline_start=0.5s animating position, scale, AND opacity (0.2 -> 1.0)
    project = Project(
        name="Keyframed Screen Blend + Opacity",
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(base_clip), timeline_start=0.0, duration=2.5)],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path=str(top_clip),
                        timeline_start=0.5,
                        duration=2.0,
                        opacity=0.85,
                        blend_mode=BlendMode.SCREEN,
                        keyframes=[
                            TransformKeyframe(
                                time_offset=0.0,
                                offset_x=-240.0,
                                offset_y=-40.0,
                                scale=0.25,
                                opacity=0.2,
                            ),
                            TransformKeyframe(
                                time_offset=2.0,
                                offset_x=240.0,
                                offset_y=40.0,
                                scale=0.55,
                                opacity=1.0,
                            ),
                        ],
                    )
                ],
            ),
        ],
    )

    out_mp4 = tmp_path / "export_keyframed_screen.mp4"
    result = export_project(project, out_mp4, prefer_nvenc=False)
    assert result.output_path == out_mp4
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0

    decoder = ProxyDecoder(max_height=540, use_disk_cache=False)
    try:
        # Before V2 starts (t=0.2s), exported frame matches V1 base color only.
        pre_exp = _decode_midpoint_rgb(out_mp4, 0.2)
        pre_cpu = composite_layers_cpu(
            decoder.decode_project_layers(project, 0.2),
            (1280, 720),
            render_size=(1280, 720),
        )[..., :3].astype(np.float32)
        np.testing.assert_allclose(_center_mean_rgb(pre_exp), _center_mean_rgb(pre_cpu), atol=8.0)

        for t in (0.7, 1.5, 2.3):
            exp_rgb = _decode_midpoint_rgb(out_mp4, t)
            layers = decoder.decode_project_layers(project, t)
            cpu_rgb = composite_layers_cpu(layers, (1280, 720), render_size=(1280, 720))[..., :3].astype(
                np.float32
            )

            # Locate the warmer Screen-blended foreground bounding box in both exported & CPU frames.
            exp_fg = exp_rgb[..., 0] > (exp_rgb[..., 2] + 10.0) if t > 1.0 else (exp_rgb[..., 0] > exp_rgb[..., 2] - 10.0)
            cpu_fg = cpu_rgb[..., 0] > (cpu_rgb[..., 2] + 10.0) if t > 1.0 else (cpu_rgb[..., 0] > cpu_rgb[..., 2] - 10.0)
            assert exp_fg.any() and cpu_fg.any(), f"Missing foreground layer at t={t}"

            ey, ex = np.where(exp_fg)
            cy, cx = np.where(cpu_fg)
            assert (ex.min() + ex.max()) * 0.5 == pytest.approx((cx.min() + cx.max()) * 0.5, abs=6.0)
            assert (ey.min() + ey.max()) * 0.5 == pytest.approx((cy.min() + cy.max()) * 0.5, abs=6.0)
            assert (ex.max() - ex.min() + 1) == pytest.approx(cx.max() - cx.min() + 1, abs=6.0)
            assert (ey.max() - ey.min() + 1) == pytest.approx(cy.max() - cy.min() + 1, abs=6.0)

            # Sample inside the foreground box center and background corner to verify blended + opacity parity.
            mid_y = int(round((cy.min() + cy.max()) * 0.5))
            mid_x = int(round((cx.min() + cx.max()) * 0.5))
            np.testing.assert_allclose(exp_rgb[mid_y, mid_x], cpu_rgb[mid_y, mid_x], atol=12.0)
            np.testing.assert_allclose(exp_rgb[20, 20], cpu_rgb[20, 20], atol=10.0)
    finally:
        decoder.close()


def test_export_9x16_attached_callout_tracks_keyframed_clip_and_matches_preview(
    make_color_clip,
    tmp_path: Path,
) -> None:
    base_clip = make_color_clip("story_base.mp4", "#1E293B", duration=2.0, width=720, height=1280)
    overlay_clip = make_color_clip("story_card.mp4", "#334155", duration=2.0, width=360, height=360)

    moving_clip = Clip(
        id="moving-card",
        source_path=str(overlay_clip),
        timeline_start=0.0,
        duration=2.0,
        keyframes=[
            TransformKeyframe(time_offset=0.0, offset_x=-140.0, offset_y=-240.0, scale=0.45, opacity=0.6),
            TransformKeyframe(time_offset=2.0, offset_x=140.0, offset_y=240.0, scale=0.75, opacity=1.0),
        ],
    )
    # Safeguard 3: non-zero timeline_start=0.25s so looped PNG PTS alignment is verified.
    callout = CanvasCallout(
        id="story-pin",
        text="Montréal • 9:16",
        timeline_start=0.25,
        duration=1.65,
        offset_x=0.0,
        offset_y=-120.0,
        scale=1.0,
        opacity=1.0,
        blend_mode=BlendMode.NORMAL,
        style=CalloutStyle.STORY_PILL,
        color="#f59e0b",
        text_color="#ffffff",
        font_size=28,
        attached_clip_id="moving-card",
    )
    project = Project(
        name="9x16 Attached Callout Export",
        resolution=ResolutionPreset.HD_720P_9X16,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(base_clip), timeline_start=0.0, duration=2.0)],
            ),
            Track(name="V2", kind=TrackKind.VIDEO, clips=[moving_clip]),
        ],
        callouts=[callout],
    )

    callout_pngs = export_callout_pngs(project, tmp_path / "callout_pngs")
    out_mp4 = tmp_path / "export_9x16_callout.mp4"
    result = export_project(
        project,
        out_mp4,
        prefer_nvenc=False,
        callout_images=callout_pngs,
    )
    assert result.output_path == out_mp4 and out_mp4.is_file()

    decoder = ProxyDecoder(max_height=540, use_disk_cache=False)
    try:
        # Before callout timeline_start=0.25s (t=0.1s), amber callout pill must be absent.
        pre_exp = _decode_midpoint_rgb(out_mp4, 0.1)
        amber_pre = (pre_exp[..., 0] - pre_exp[..., 2]) > 50.0
        assert not amber_pre.any()

        centers_y: list[float] = []
        centers_x: list[float] = []
        for t in (0.3, 1.7):
            exp_rgb = _decode_midpoint_rgb(out_mp4, t)
            layers = decoder.decode_project_layers(project, t) + build_callout_layer_frames(project, t)
            cpu_rgb = composite_layers_cpu(layers, (720, 1280), render_size=(720, 1280))[..., :3].astype(
                np.float32
            )

            exp_pill = (exp_rgb[..., 0] - exp_rgb[..., 2]) > 50.0
            cpu_pill = (cpu_rgb[..., 0] - cpu_rgb[..., 2]) > 50.0
            assert exp_pill.any() and cpu_pill.any(), f"Missing amber callout pill at t={t}"

            ey, ex = np.where(exp_pill)
            cy, cx = np.where(cpu_pill)
            exp_cx = float((ex.min() + ex.max()) * 0.5)
            exp_cy = float((ey.min() + ey.max()) * 0.5)
            cpu_cx = float((cx.min() + cx.max()) * 0.5)
            cpu_cy = float((cy.min() + cy.max()) * 0.5)

            assert exp_cx == pytest.approx(cpu_cx, abs=6.0)
            assert exp_cy == pytest.approx(cpu_cy, abs=6.0)
            assert (ex.max() - ex.min() + 1) == pytest.approx(cx.max() - cx.min() + 1, abs=8.0)
            centers_x.append(exp_cx)
            centers_y.append(exp_cy)

            # Verify blended opacity/color parity between FFmpeg export and CPU compositor across the pill
            exp_med = np.median(exp_rgb[exp_pill], axis=0)
            cpu_med = np.median(cpu_rgb[cpu_pill], axis=0)
            np.testing.assert_allclose(exp_med, cpu_med, atol=10.0)

        # Callout must move substantially down and right from t=0.3s to t=1.7s along with the clip.
        assert centers_x[1] > centers_x[0] + 150.0
        assert centers_y[1] > centers_y[0] + 220.0
    finally:
        decoder.close()


@pytest.mark.parametrize("remove_bg", [True, False])
def test_export_720p_cutout_and_neon_outline_matches_preview(
    remove_bg: bool,
    make_color_clip,
    tmp_path: Path,
) -> None:
    bg_clip = make_color_clip("v1_bg.mp4", "#1E293B", duration=1.2, width=1280, height=720)
    fg_clip = make_color_clip("v2_fg.mp4", "#EF4444", duration=1.2, width=1280, height=720)

    yy, xx = np.mgrid[0:720, 0:1280].astype(np.float32)
    circle = np.rint(np.clip(1.0 - (np.hypot(xx - 640.0, yy - 360.0) - 160.0), 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    matte_mp4 = tmp_path / f"matte_{remove_bg}.mp4"
    write_grayscale_mp4(matte_mp4, [circle] * 36, fps=30.0)

    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(bg_clip), timeline_start=0.0, duration=1.2)],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path=str(fg_clip),
                        timeline_start=0.0,
                        duration=1.2,
                        cutout=CutoutEffect(
                            enabled=True,
                            remove_background=remove_bg,
                            matte_path=str(matte_mp4),
                            outline_enabled=True,
                            outline_color="#00f5ff",
                            outline_thickness=6,
                            outline_glow=12,
                            outline_opacity=1.0,
                        ),
                    )
                ],
            ),
        ],
    )

    out_mp4 = tmp_path / f"export_cutout_{remove_bg}.mp4"
    res = export_project(project, out_mp4, prefer_nvenc=False)
    assert res.output_path == out_mp4 and out_mp4.is_file()

    exp_rgb = _decode_midpoint_rgb(out_mp4, 0.6)
    decoder = ProxyDecoder(max_height=720, use_disk_cache=False)
    try:
        layers = decoder.decode_project_layers(project, 0.6)
        cpu_rgb = composite_layers_cpu(layers, (1280, 720), render_size=(1280, 720))[..., :3].astype(
            np.float32
        )
    finally:
        decoder.close()

    # Center subject stays red, rim x=476 is bright cyan, far corner reflects remove_bg toggle.
    np.testing.assert_allclose(exp_rgb[360, 640], cpu_rgb[360, 640], atol=10.0)
    assert exp_rgb[360, 640, 0] > 200 and exp_rgb[360, 640, 2] < 90
    np.testing.assert_allclose(exp_rgb[360, 476], cpu_rgb[360, 476], atol=15.0)
    assert exp_rgb[360, 476, 2] > 210 and exp_rgb[360, 476, 0] < 40
    np.testing.assert_allclose(exp_rgb[80, 80], cpu_rgb[80, 80], atol=10.0)


def test_export_9x16_keyframed_cutout_and_still_image_png_matte(
    make_color_clip,
    make_png_image,
    tmp_path: Path,
) -> None:
    bg_clip = make_color_clip("v1_9x16.mp4", "#1E293B", duration=2.0, width=720, height=1280)
    fg_still = make_png_image("fg_still.png", "#EF4444", width=360, height=640)

    yy, xx = np.mgrid[0:640, 0:360].astype(np.float32)
    circle = np.rint(np.clip(1.0 - (np.hypot(xx - 180.0, yy - 320.0) - 90.0), 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    matte_png = write_grayscale_png(tmp_path / "still_matte.png", circle)

    project = Project(
        resolution=ResolutionPreset.HD_720P_9X16,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(bg_clip), timeline_start=0.0, duration=2.0)],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path=str(fg_still),
                        timeline_start=0.3,
                        duration=1.7,
                        keyframes=[
                            TransformKeyframe(time_offset=0.0, offset_x=-100.0, scale=0.6),
                            TransformKeyframe(time_offset=1.7, offset_x=100.0, scale=0.6),
                        ],
                        cutout=CutoutEffect(
                            enabled=True,
                            remove_background=True,
                            matte_path=str(matte_png),
                            outline_enabled=True,
                            outline_color="#00f5ff",
                            outline_thickness=6,
                            outline_glow=10,
                        ),
                    )
                ],
            ),
        ],
    )

    out_mp4 = tmp_path / "export_9x16_still_cutout.mp4"
    export_project(project, out_mp4, prefer_nvenc=False)
    assert out_mp4.is_file()

    # Sample late in the still clip (t=1.7s) to verify Safeguard #4 + animated neon rim shift right.
    exp_late = _decode_midpoint_rgb(out_mp4, 1.7)
    cyan = (exp_late[..., 2] > 190) & (exp_late[..., 1] > 170) & (exp_late[..., 0] < 80)
    assert int(cyan.sum()) > 500
    _ys, xs = np.where(cyan)
    assert float((xs.min() + xs.max()) * 0.5) > 410.0


def test_export_65_keyframe_tracked_callout_with_balanced_tree_and_spill_parity(
    make_color_clip,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bg_clip = make_color_clip("track_bg.mp4", "#0F172A", duration=2.0, width=1280, height=720)
    # 65 keyframes spanning [0.2s .. 1.8s] (non-zero timeline_start=0.2s) moving left-to-right & down.
    kfs = [
        TransformKeyframe(
            time_offset=(1.6 * i) / 64.0,
            offset_x=-320.0 + (640.0 * i) / 64.0,
            offset_y=-140.0 + (280.0 * i) / 64.0,
            scale=0.85 + (0.3 * i) / 64.0,
            opacity=1.0,
        )
        for i in range(65)
    ]
    callout = CanvasCallout(
        id="tracked-pill",
        text="Tracked 65",
        timeline_start=0.2,
        duration=1.6,
        blend_mode=BlendMode.NORMAL,
        style=CalloutStyle.STORY_PILL,
        color="#f59e0b",
        text_color="#ffffff",
        font_size=28,
        keyframes=kfs,
    )
    project = Project(
        name="Tracked Callout 65 KF",
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(bg_clip), timeline_start=0.0, duration=2.0)],
            )
        ],
        callouts=[callout],
    )
    callout_pngs = export_callout_pngs(project, tmp_path / "callout_pngs")
    out_mp4 = tmp_path / "export_tracked_65.mp4"

    # Force spill path during real FFmpeg 9.1 encode and confirm cleanup afterward.
    monkeypatch.setattr("layercut.render.exporter.FILTER_COMPLEX_SPILL_CHARS", 1000)
    res = export_project(
        project,
        out_mp4,
        prefer_nvenc=False,
        callout_images=callout_pngs,
    )
    assert res.output_path == out_mp4 and out_mp4.is_file()
    assert list(tmp_path.glob("*.fc.txt")) == []

    decoder = ProxyDecoder(max_height=540, use_disk_cache=False)
    try:
        exp_xs: list[float] = []
        exp_ys: list[float] = []
        for t in (0.3, 1.0, 1.7):
            exp_rgb = _decode_midpoint_rgb(out_mp4, t)
            layers = decoder.decode_project_layers(project, t) + build_callout_layer_frames(project, t)
            cpu_rgb = composite_layers_cpu(layers, (1280, 720), render_size=(1280, 720))[..., :3].astype(
                np.float32
            )
            exp_pill = (exp_rgb[..., 0] - exp_rgb[..., 2]) > 60.0
            cpu_pill = (cpu_rgb[..., 0] - cpu_rgb[..., 2]) > 60.0
            assert exp_pill.any() and cpu_pill.any(), f"Missing tracked callout at t={t}"
            ey, ex = np.where(exp_pill)
            cy, cx = np.where(cpu_pill)
            exp_cx = float((ex.min() + ex.max()) * 0.5)
            exp_cy = float((ey.min() + ey.max()) * 0.5)
            cpu_cx = float((cx.min() + cx.max()) * 0.5)
            cpu_cy = float((cy.min() + cy.max()) * 0.5)
            assert exp_cx == pytest.approx(cpu_cx, abs=8.0)
            assert exp_cy == pytest.approx(cpu_cy, abs=8.0)
            exp_xs.append(exp_cx)
            exp_ys.append(exp_cy)

        assert exp_xs[0] < exp_xs[1] < exp_xs[2]
        assert exp_ys[0] < exp_ys[1] < exp_ys[2]
        assert exp_xs[2] - exp_xs[0] > 450.0
        assert exp_ys[2] - exp_ys[0] > 180.0
    finally:
        decoder.close()


def test_export_720p_color_grade_rgb_split_zoom_blur_and_glitch_parity(
    make_testsrc_clip,
    tmp_path: Path,
) -> None:
    src_mp4 = make_testsrc_clip("fx_src.mp4", duration=1.5, width=1280, height=720, fps=30)

    # Safeguard 2: Non-zero timeline_start=0.4s verifies clip-local Glitch T parity vs ProxyDecoder.
    fx_clip = Clip(
        id="fx-test-clip",
        source_path=str(src_mp4),
        timeline_start=0.4,
        duration=1.1,
        color_grade=ColorGrade(exposure=0.3, contrast=1.25, saturation=1.4, vignette=0.6),
        video_fx=VideoFx(rgb_split=0.55, glitch=0.7, zoom_blur=0.5),
    )
    project = Project(
        name="M6 Color + FX Export",
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[fx_clip])],
    )

    out_mp4 = tmp_path / "export_m6_fx.mp4"
    res = export_project(project, out_mp4, prefer_nvenc=False)
    assert res.output_path == out_mp4 and out_mp4.is_file()

    decoder = ProxyDecoder(max_height=720, use_disk_cache=False)
    try:
        # Compare at t=0.6s (local_offset=0.2s) and t=0.9s (local_offset=0.5s).
        for ts in (0.6, 0.9):
            exp_rgb = _decode_midpoint_rgb(out_mp4, ts)
            layers = decoder.decode_project_layers(project, ts)
            assert len(layers) == 1
            cpu_rgb = composite_layers_cpu(layers, (1280, 720), render_size=(1280, 720))[..., :3].astype(
                np.float32
            )
            mae = float(np.abs(exp_rgb - cpu_rgb).mean())
            assert mae < 10.0, f"Export vs CPU parity mismatch at t={ts}: MAE={mae:.2f}"
    finally:
        decoder.close()


def test_export_720p_styled_multiline_text_outline_matches_preview(
    make_color_clip,
    tmp_path: Path,
) -> None:
    from PySide6.QtGui import QFontDatabase

    base_clip = make_color_clip("text_base.mp4", "#1E293B", duration=2.0, width=1280, height=720)
    fams = set(QFontDatabase.families())
    font_family = "Impact" if "Impact" in fams else ("Georgia" if "Georgia" in fams else "Segoe UI")

    text_overlay = CanvasCallout(
        id="title-overlay",
        text="LAYERCUT\nEn Direct",
        timeline_start=0.25,
        duration=1.6,
        offset_x=0.0,
        offset_y=0.0,
        scale=1.0,
        opacity=1.0,
        blend_mode=BlendMode.NORMAL,
        style=CalloutStyle.TEXT_OUTLINE,
        color="#22d3ee",
        text_color="#facc15",
        font_size=64,
        font_family=font_family,
        bold=True,
        italic=False,
        align=TextAlign.LEFT,
        stroke_color="#000000",
        stroke_width=6,
        shadow_enabled=True,
        letter_spacing=1.5,
        keyframes=[
            TransformKeyframe(time_offset=0.0, offset_x=-180.0, offset_y=-110.0, scale=1.0, opacity=1.0),
            TransformKeyframe(time_offset=1.6, offset_x=180.0, offset_y=110.0, scale=1.0, opacity=1.0),
        ],
    )
    project = Project(
        name="720p Styled Multi-Line Text Export",
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(base_clip), timeline_start=0.0, duration=2.0)],
            )
        ],
        callouts=[text_overlay],
    )

    callout_pngs = export_callout_pngs(project, tmp_path / "text_pngs")
    out_mp4 = tmp_path / "export_720p_text.mp4"
    res = export_project(project, out_mp4, prefer_nvenc=False, callout_images=callout_pngs)
    assert res.output_path == out_mp4 and out_mp4.is_file()

    decoder = ProxyDecoder(max_height=720, use_disk_cache=False)
    try:
        # Before timeline_start=0.25s, bright yellow text must be absent
        pre_rgb = _decode_midpoint_rgb(out_mp4, 0.08)
        pre_yellow = (pre_rgb[..., 0] > 180.0) & (pre_rgb[..., 1] > 150.0) & (pre_rgb[..., 2] < 100.0)
        assert not pre_yellow.any()

        xs: list[float] = []
        ys: list[float] = []
        for t in (0.4, 1.45):
            exp_rgb = _decode_midpoint_rgb(out_mp4, t)
            layers = decoder.decode_project_layers(project, t) + build_callout_layer_frames(project, t)
            cpu_rgb = composite_layers_cpu(layers, (1280, 720), render_size=(1280, 720))[..., :3].astype(
                np.float32
            )

            exp_y_mask = (exp_rgb[..., 0] > 180.0) & (exp_rgb[..., 1] > 150.0) & (exp_rgb[..., 2] < 100.0)
            cpu_y_mask = (cpu_rgb[..., 0] > 180.0) & (cpu_rgb[..., 1] > 150.0) & (cpu_rgb[..., 2] < 100.0)
            assert exp_y_mask.any() and cpu_y_mask.any(), f"Missing yellow text at t={t}"

            ey, ex = np.where(exp_y_mask)
            cy, cx = np.where(cpu_y_mask)
            exp_cx = float((ex.min() + ex.max()) * 0.5)
            exp_cy = float((ey.min() + ey.max()) * 0.5)
            cpu_cx = float((cx.min() + cx.max()) * 0.5)
            cpu_cy = float((cy.min() + cy.max()) * 0.5)

            assert exp_cx == pytest.approx(cpu_cx, abs=6.0)
            assert exp_cy == pytest.approx(cpu_cy, abs=6.0)
            assert (ex.max() - ex.min() + 1) == pytest.approx(cx.max() - cx.min() + 1, abs=8.0)
            assert (ey.max() - ey.min() + 1) == pytest.approx(cy.max() - cy.min() + 1, abs=8.0)
            np.testing.assert_allclose(np.median(exp_rgb[exp_y_mask], axis=0), np.median(cpu_rgb[cpu_y_mask], axis=0), atol=14.0)
            xs.append(exp_cx)
            ys.append(exp_cy)

        assert xs[1] > xs[0] + 180.0
        assert ys[1] > ys[0] + 100.0
    finally:
        decoder.close()


def test_export_rotated_clip_and_animated_text_color_parity(make_color_clip, tmp_path: Path) -> None:
    from layercut.preview.callout_renderer import export_callout_png_layers

    bg_clip = make_color_clip("bg_slate.mp4", "#182238", duration=2.0, width=1280, height=720)
    fg_clip = make_color_clip("fg_amber.mp4", "#E67E22", duration=2.0, width=640, height=360)

    fg_overlay = Clip(
        id="v2-rot",
        source_path=str(fg_clip),
        timeline_start=0.0,
        duration=2.0,
        keyframes=[
            TransformKeyframe(time_offset=0.0, scale=0.45, offset_x=-140.0, rotation_deg=-25.0),
            TransformKeyframe(time_offset=2.0, scale=0.65, offset_x=140.0, rotation_deg=35.0),
        ],
    )
    text_overlay = CanvasCallout(
        id="co-tint-rot",
        text="ROTATE",
        timeline_start=0.0,
        duration=2.0,
        style=CalloutStyle.TEXT_OUTLINE,
        text_color="#ff0000",
        stroke_color="#000000",
        stroke_width=4,
        font_size=68,
        shadow_enabled=False,
        keyframes=[
            TransformKeyframe(
                time_offset=0.0,
                offset_x=0.0,
                offset_y=-140.0,
                scale=1.0,
                rotation_deg=-20.0,
                text_color="#ff0000",
            ),
            TransformKeyframe(
                time_offset=2.0,
                offset_x=0.0,
                offset_y=140.0,
                scale=1.0,
                rotation_deg=20.0,
                text_color="#00ffff",
            ),
        ],
    )
    project = Project(
        name="Rotated Video + Animated Text Color Export",
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(bg_clip), timeline_start=0.0, duration=2.0)],
            ),
            Track(name="V2", kind=TrackKind.VIDEO, clips=[fg_overlay]),
        ],
        callouts=[text_overlay],
    )

    base_imgs, mask_imgs = export_callout_png_layers(project, tmp_path / "callout_layers")
    assert text_overlay.id in mask_imgs
    out_mp4 = tmp_path / "rotated_color_export.mp4"
    res = export_project(
        project,
        out_mp4,
        prefer_nvenc=False,
        callout_images=base_imgs,
        callout_mask_images=mask_imgs,
    )
    assert res.output_path == out_mp4 and out_mp4.is_file()

    decoder = ProxyDecoder(max_height=720, use_disk_cache=False)
    try:
        # Early frame t=0.2s -> predominantly red glyph pixels near top half; dark slate border preserved
        early_rgb = _decode_midpoint_rgb(out_mp4, 0.2)
        np.testing.assert_allclose(early_rgb[8, 8], [24.0, 34.0, 56.0], atol=12.0)
        red_mask = (early_rgb[:360, :, 0] > 180.0) & (early_rgb[:360, :, 1] < 90.0) & (early_rgb[:360, :, 2] < 90.0)
        assert int(red_mask.sum()) > 120

        # Late frame t=1.8s -> predominantly cyan glyph pixels near bottom half
        late_rgb = _decode_midpoint_rgb(out_mp4, 1.8)
        cyan_mask = (late_rgb[360:, :, 0] < 90.0) & (late_rgb[360:, :, 1] > 170.0) & (late_rgb[360:, :, 2] > 170.0)
        assert int(cyan_mask.sum()) > 120

        # Midpoint MAE vs CPU compositor should remain tight across rotated V2 + callout
        mid_exp = _decode_midpoint_rgb(out_mp4, 1.0)
        layers = decoder.decode_project_layers(project, 1.0) + build_callout_layer_frames(project, 1.0)
        mid_cpu = composite_layers_cpu(layers, (1280, 720), render_size=(1280, 720))[..., :3].astype(np.float32)
        mae = float(np.abs(mid_exp - mid_cpu).mean())
        assert mae < 5.0, f"Rotated export vs CPU compositor MAE too high: {mae:.3f}"
    finally:
        decoder.close()
