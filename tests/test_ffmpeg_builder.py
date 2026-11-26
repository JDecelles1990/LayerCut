"""Unit tests for deterministic FFmpeg filter_complex generation."""

from __future__ import annotations

import pytest

from layercut.core.editing import compute_fill_frame_scale
from layercut.core.models import (
    BlendMode,
    Clip,
    Project,
    ResolutionPreset,
    Track,
    TrackKind,
    Transform,
)
from layercut.render.ffmpeg_builder import FFMPEG_BLEND_MODES, build_export_command, build_filter_complex


def test_blend_mode_mapping_covers_all_enum_members() -> None:
    assert set(FFMPEG_BLEND_MODES.keys()) == set(BlendMode)


@pytest.mark.parametrize(
    ("resolution", "fps", "expected_size"),
    [
        (ResolutionPreset.HD_720P, 30, "1280x720"),
        (ResolutionPreset.HD_720P, 60, "1280x720"),
        (ResolutionPreset.FHD_1080P, 30, "1920x1080"),
        (ResolutionPreset.FHD_1080P, 60, "1920x1080"),
        (ResolutionPreset.HD_720P_9X16, 30, "720x1280"),
        (ResolutionPreset.HD_720P_9X16, 60, "720x1280"),
        (ResolutionPreset.FHD_1080P_9X16, 30, "1080x1920"),
        (ResolutionPreset.FHD_1080P_9X16, 60, "1080x1920"),
    ],
)
def test_resolution_and_fps_presets(
    resolution: ResolutionPreset,
    fps: int,
    expected_size: str,
) -> None:
    project = Project(
        resolution=resolution,
        fps=fps,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path="base.mp4", timeline_start=0.0, duration=2.0)],
            )
        ],
    )
    spec = build_filter_complex(project)
    assert f"color=c=black:s={expected_size}:r={fps}:d=2.000000,format=rgba[v_base_0]" in spec.filter_complex
    assert f"fps={fps}" in spec.filter_complex


def test_timeline_gaps_render_over_black_canvas() -> None:
    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(id="c1", source_path="a.mp4", timeline_start=1.0, duration=1.5),
                    Clip(id="c2", source_path="b.mp4", timeline_start=4.0, duration=1.0),
                ],
            )
        ],
    )
    spec = build_filter_complex(project)
    assert spec.total_duration == pytest.approx(5.0)
    assert "color=c=black:s=1280x720:r=30:d=5.000000,format=rgba[v_base_0]" in spec.filter_complex
    assert "setpts=PTS-STARTPTS+1.000000/TB" in spec.filter_complex
    assert "enable='gte(t,1.000000)*lt(t,2.500000)'" in spec.filter_complex
    assert "setpts=PTS-STARTPTS+4.000000/TB" in spec.filter_complex
    assert "enable='gte(t,4.000000)*lt(t,5.000000)'" in spec.filter_complex


@pytest.mark.parametrize("blend_mode", list(BlendMode))
def test_every_blend_mode_builds_valid_rgb_graph(blend_mode: BlendMode) -> None:
    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(id="base", source_path="base.mp4", timeline_start=0.0, duration=2.0)],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        id="top",
                        source_path="top.mp4",
                        timeline_start=0.0,
                        duration=2.0,
                        opacity=0.7,
                        blend_mode=blend_mode,
                        transform=Transform(scale=0.5, offset_x=50.0, offset_y=-25.0),
                    )
                ],
            ),
        ],
    )
    spec = build_filter_complex(project)

    assert "scale=w=640:h=360:force_original_aspect_ratio=decrease" in spec.filter_complex
    assert "x=(W-w)/2+50:y=(H-h)/2-25" in spec.filter_complex
    assert "colorchannelmixer=aa=0.700000" in spec.filter_complex

    expected_ff_mode = FFMPEG_BLEND_MODES[blend_mode]
    if expected_ff_mode is None:
        assert "blend=all_mode=" not in spec.filter_complex
    else:
        assert "format=gbrp" in spec.filter_complex
        assert f"blend=all_mode={expected_ff_mode},format=rgba" in spec.filter_complex
        assert "alphaextract" in spec.filter_complex
        assert "alphamerge" in spec.filter_complex


def test_overlapping_layers_and_audio_mixing() -> None:
    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        id="v1",
                        source_path="v1.mp4",
                        timeline_start=0.0,
                        duration=3.0,
                        has_audio=True,
                        volume=0.8,
                    )
                ],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        id="v2",
                        source_path="overlay.png",
                        timeline_start=1.0,
                        duration=1.5,
                        blend_mode=BlendMode.ADD,
                    )
                ],
            ),
            Track(
                name="A1",
                kind=TrackKind.AUDIO,
                clips=[
                    Clip(
                        id="a1",
                        source_path="sfx.wav",
                        timeline_start=1.25,
                        duration=0.75,
                        has_audio=True,
                        volume=0.6,
                    )
                ],
            ),
        ],
    )
    cmd = build_export_command(project, "out.mp4", video_encoder="libx264", ffmpeg_bin="ffmpeg")
    fc_idx = cmd.index("-filter_complex") + 1
    fc = cmd[fc_idx]

    assert "-loop" in cmd and "overlay.png" in cmd
    assert "blend=all_mode=addition" in fc
    assert "volume=0.800000" in fc
    assert "adelay=1250:all=1" in fc
    assert "amix=inputs=3:duration=first:normalize=0:dropout_transition=0[aout]" in fc
    assert "[vout]" in cmd and "[aout]" in cmd


def test_9x16_fill_frame_scale_avoids_1px_undershoot() -> None:
    fill_scale = compute_fill_frame_scale(1920, 1080, 1080, 1920)
    project = Project(
        resolution=ResolutionPreset.FHD_1080P_9X16,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="wide.mp4",
                        timeline_start=0.0,
                        duration=2.0,
                        transform=Transform(scale=fill_scale),
                    )
                ],
            )
        ],
    )
    spec = build_filter_complex(project)
    assert "color=c=black:s=1080x1920:r=30:d=2.000000,format=rgba[v_base_0]" in spec.filter_complex
    assert "scale=w=3414:h=6069:force_original_aspect_ratio=decrease" in spec.filter_complex
