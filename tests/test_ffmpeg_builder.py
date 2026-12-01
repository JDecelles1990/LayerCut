"""Unit tests for deterministic FFmpeg filter_complex generation."""

from __future__ import annotations

import pytest

from layercut.core.editing import compute_fill_frame_scale
from layercut.core.models import (
    BlendMode,
    CalloutStyle,
    CanvasCallout,
    Clip,
    ColorGrade,
    CutoutEffect,
    Project,
    ResolutionPreset,
    Track,
    TrackKind,
    Transform,
    TransformKeyframe,
    VideoFx,
)
from layercut.render.exporter import _prepare_filter_complex_spill, _run_ffmpeg_encode
from layercut.render.ffmpeg_builder import (
    FFMPEG_BLEND_MODES,
    _build_piecewise_linear_expr,
    build_export_command,
    build_filter_complex,
)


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


def test_single_keyframe_uses_static_fast_path_with_pin_transform() -> None:
    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="clip.mp4",
                        timeline_start=0.0,
                        duration=2.0,
                        transform=Transform(scale=1.0, offset_x=0.0, offset_y=0.0),
                        keyframes=[
                            TransformKeyframe(
                                time_offset=1.0,
                                offset_x=120.0,
                                offset_y=-40.0,
                                scale=0.5,
                            )
                        ],
                    )
                ],
            )
        ],
    )
    spec = build_filter_complex(project)
    assert "eval=frame" not in spec.filter_complex
    assert "scale=w=640:h=360:force_original_aspect_ratio=decrease" in spec.filter_complex
    assert "x=(W-w)/2+120:y=(H-h)/2-40" in spec.filter_complex


def test_multi_keyframe_rgba_first_scale_eval_frame_and_constant_scale_fast_path() -> None:
    proj_pos_only = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="clip.mp4",
                        timeline_start=0.0,
                        duration=2.0,
                        keyframes=[
                            TransformKeyframe(time_offset=0.0, offset_x=-200.0, offset_y=0.0, scale=0.5),
                            TransformKeyframe(time_offset=2.0, offset_x=200.0, offset_y=0.0, scale=0.5),
                        ],
                    )
                ],
            )
        ],
    )
    spec_pos = build_filter_complex(proj_pos_only)
    assert "scale=w=640:h=360:force_original_aspect_ratio=decrease" in spec_pos.filter_complex
    assert "overlay=x='((W-w)/2+(" in spec_pos.filter_complex
    assert ":eval=frame:format=rgb" in spec_pos.filter_complex

    proj_scale = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="clip.mp4",
                        timeline_start=0.0,
                        duration=2.0,
                        opacity=0.8,
                        keyframes=[
                            TransformKeyframe(
                                time_offset=0.0,
                                offset_x=-200.0,
                                offset_y=-50.0,
                                scale=0.25,
                                opacity=0.8,
                            ),
                            TransformKeyframe(
                                time_offset=2.0,
                                offset_x=200.0,
                                offset_y=50.0,
                                scale=0.5,
                                opacity=0.8,
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    spec_scale = build_filter_complex(proj_scale)
    rgba_idx = spec_scale.filter_complex.index("format=rgba,colorchannelmixer=aa=0.800000")
    scale_idx = spec_scale.filter_complex.index(":eval=frame")
    assert rgba_idx < scale_idx
    assert "force_original_aspect_ratio=decrease:eval=frame" in spec_scale.filter_complex


def test_dynamic_opacity_2x2_geq_for_normal_and_screen_modes() -> None:
    proj_norm = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="clip.mp4",
                        timeline_start=0.5,
                        duration=2.0,
                        keyframes=[
                            TransformKeyframe(time_offset=0.0, scale=0.4, opacity=0.2),
                            TransformKeyframe(time_offset=2.0, scale=0.6, opacity=1.0),
                        ],
                    )
                ],
            )
        ],
    )
    fc_norm = build_filter_complex(proj_norm).filter_complex
    assert "color=c=black:s=2x2:r=30:d=2.000000,setpts=PTS-STARTPTS+0.500000/TB,format=gray,geq=" in fc_norm
    assert "scale2ref=flags=neighbor" in fc_norm
    assert "blend=all_mode=multiply" in fc_norm

    proj_screen = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path="base.mp4", timeline_start=0.0, duration=2.5)],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="top.mp4",
                        timeline_start=0.5,
                        duration=2.0,
                        blend_mode=BlendMode.SCREEN,
                        keyframes=[
                            TransformKeyframe(time_offset=0.0, scale=0.4, opacity=0.2),
                            TransformKeyframe(time_offset=2.0, scale=0.6, opacity=1.0),
                        ],
                    )
                ],
            ),
        ],
    )
    fc_screen = build_filter_complex(proj_screen).filter_complex
    assert "blend=all_mode=screen" in fc_screen
    assert "color=c=black:s=2x2:r=30:d=2.500000,setpts=PTS-STARTPTS,format=gray,geq=" in fc_screen
    assert "scale=w=1280:h=720:flags=neighbor" in fc_screen


def test_callout_static_attached_dynamic_and_blended_filter_graphs() -> None:
    moving_clip = Clip(
        id="clip-1",
        source_path="base.mp4",
        timeline_start=0.0,
        duration=2.5,
        keyframes=[
            TransformKeyframe(time_offset=0.0, offset_x=-150.0, offset_y=-30.0, scale=0.5, opacity=0.3),
            TransformKeyframe(time_offset=2.0, offset_x=150.0, offset_y=30.0, scale=1.0, opacity=1.0),
        ],
    )
    c_static = CanvasCallout(
        id="c_static",
        text="Fixed",
        timeline_start=0.4,
        duration=1.5,
        offset_x=20.0,
        offset_y=-40.0,
        scale=1.0,
        opacity=0.8,
        blend_mode=BlendMode.SCREEN,
        style=CalloutStyle.STORY_PILL,
    )
    c_attached = CanvasCallout(
        id="c_attached",
        text="Attached",
        timeline_start=0.4,
        duration=1.6,
        offset_x=30.0,
        offset_y=-20.0,
        scale=0.9,
        opacity=0.9,
        blend_mode=BlendMode.NORMAL,
        style=CalloutStyle.PIN_BADGE,
        attached_clip_id="clip-1",
    )
    track = Track(name="V1", kind=TrackKind.VIDEO, visible=True, clips=[moving_clip])
    project = Project(
        resolution=ResolutionPreset.HD_720P_9X16,
        fps=30,
        tracks=[track],
        callouts=[c_static, c_attached],
    )
    callout_imgs = {"c_static": "c_static.png", "c_attached": "c_attached.png"}
    spec = build_filter_complex(project, callout_images=callout_imgs)
    fc = spec.filter_complex

    # Safeguard 3: looped PNGs always apply trim + fps + setpts=PTS-STARTPTS+<start>/TB
    assert "trim=start=0.000000:duration=1.500000,fps=30,setpts=PTS-STARTPTS+0.400000/TB" in fc
    assert "trim=start=0.000000:duration=1.600000,fps=30,setpts=PTS-STARTPTS+0.400000/TB" in fc
    # Static callout uses Screen blend via gbrp
    assert "blend=all_mode=screen" in fc
    # Attached callout emits dynamic native-pixel scale=eval=frame, overlay=eval=frame, and 2x2 geq opacity
    assert "scale=w='max(2,round(iw*(" in fc
    assert ":flags=bilinear:eval=frame" in fc
    assert "overlay=x='((W-w)/2+(" in fc
    assert ":eval=frame:format=rgb:eof_action=pass:enable='gte(t,0.400000)*lt(t,2.000000)'" in fc
    assert "color=c=black:s=2x2:r=30:d=1.600000,setpts=PTS-STARTPTS+0.400000/TB,format=gray,geq=" in fc

    # Safeguard 4: hiding the attached clip's track falls back identically to static unattached values
    track.visible = False
    spec_hidden = build_filter_complex(project, callout_images={"c_attached": "c_attached.png"})
    assert "eval=frame" not in spec_hidden.filter_complex
    assert "x=(W-w)/2+30:y=(H-h)/2-20" in spec_hidden.filter_complex


def test_cutout_and_neon_outline_filter_graphs_and_still_matte_loop() -> None:
    # 1) Cutout-only (remove_background=True, outline_enabled=False)
    proj_cut = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="person.mp4",
                        timeline_start=0.5,
                        duration=2.0,
                        cutout=CutoutEffect(
                            enabled=True,
                            remove_background=True,
                            matte_path="matte.mp4",
                            outline_enabled=False,
                        ),
                    )
                ],
            )
        ],
    )
    spec_cut = build_filter_complex(proj_cut)
    assert "scale2ref=flags=bilinear" in spec_cut.filter_complex
    assert "alphamerge" in spec_cut.filter_complex
    assert "dilation=" not in spec_cut.filter_complex

    # 2) Neon outline + glow + Screen blend + keyframes + keep_bg=False/True
    proj_neon = Project(
        resolution=ResolutionPreset.HD_720P_9X16,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path="bg.mp4", timeline_start=0.0, duration=2.5)],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="person.mp4",
                        timeline_start=0.5,
                        duration=1.5,
                        blend_mode=BlendMode.SCREEN,
                        keyframes=[
                            TransformKeyframe(time_offset=0.0, offset_x=-80.0, scale=0.6, opacity=0.7),
                            TransformKeyframe(time_offset=1.5, offset_x=80.0, scale=0.8, opacity=1.0),
                        ],
                        cutout=CutoutEffect(
                            enabled=True,
                            remove_background=False,
                            matte_path="matte.mp4",
                            outline_enabled=True,
                            outline_color="#00f5ff",
                            outline_thickness=6,
                            outline_glow=12,
                            outline_opacity=0.9,
                        ),
                    )
                ],
            ),
        ],
    )
    spec_neon = build_filter_complex(proj_neon)
    fc = spec_neon.filter_complex
    assert "dilation=coordinates=255" in fc
    assert "dilation=coordinates=90" in fc
    assert "gblur=sigma=0.85:steps=2" in fc
    assert "gblur=sigma=6.0000:steps=2" in fc
    assert "lut2=c0=" in fc
    assert "color=c=#00f5ff" in fc
    assert "blend=all_mode=screen" in fc

    # 3) Still-image source with .png matte (-loop 1) and .mp4 matte (-stream_loop -1)
    proj_img_png = Project(
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="still.png",
                        duration=3.0,
                        cutout=CutoutEffect(enabled=True, matte_path="still_matte.png"),
                    )
                ],
            )
        ]
    )
    spec_img_png = build_filter_complex(proj_img_png)
    assert spec_img_png.input_args.count("-loop") == 2

    proj_img_mp4 = Project(
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        source_path="still.png",
                        duration=3.0,
                        cutout=CutoutEffect(enabled=True, matte_path="single_frame_matte.mp4"),
                    )
                ],
            )
        ]
    )
    spec_img_mp4 = build_filter_complex(proj_img_mp4)
    assert "-stream_loop" in spec_img_mp4.input_args


def test_balanced_tree_expr_65_keyframes_callout_modes_and_filter_spill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _max_paren_depth(expr: str) -> int:
        depth = 0
        max_d = 0
        for ch in expr:
            if ch == "(":
                depth += 1
                max_d = max(max_d, depth)
            elif ch == ")":
                depth -= 1
        return max_d

    pts = [(i * 0.03, -200.0 + i * 6.5) for i in range(68)]
    tree_expr = _build_piecewise_linear_expr(pts, time_var="t")
    # Balanced binary tree depth for 68 points must remain tiny (<= 12) vs 68+ linear nesting.
    assert _max_paren_depth(tree_expr) <= 12

    # Unattached keyframed CanvasCallouts with 65 keyframes across NORMAL and SCREEN (gbrp) modes.
    kfs = [
        TransformKeyframe(
            time_offset=i * 0.03,
            offset_x=-180.0 + i * 5.0,
            offset_y=-60.0 + (i % 7) * 15.0,
            scale=0.85 + 0.005 * i,
            opacity=0.6 + 0.005 * i,
        )
        for i in range(65)
    ]
    c_norm = CanvasCallout(
        id="c_norm",
        text="NormTrack",
        timeline_start=0.2,
        duration=2.0,
        blend_mode=BlendMode.NORMAL,
        keyframes=list(kfs),
    )
    c_scr = CanvasCallout(
        id="c_scr",
        text="ScreenTrack",
        timeline_start=0.2,
        duration=2.0,
        blend_mode=BlendMode.SCREEN,
        keyframes=list(kfs),
    )
    proj = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path="base.mp4", timeline_start=0.0, duration=2.5)],
            )
        ],
        callouts=[c_norm, c_scr],
    )
    cmd = build_export_command(
        proj,
        tmp_path / "out.mp4",
        callout_images={"c_norm": "c_norm.png", "c_scr": "c_scr.png"},
        ffmpeg_bin="ffmpeg",
    )
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "blend=all_mode=screen" in fc
    assert "flags=bilinear:eval=frame" in fc
    assert "enable='gte(t,0.200000)*lt(t,2.200000)'" in fc

    # Safeguard #4: Spill triggers cleanly above threshold, writes plain UTF-8 without BOM,
    # passes -/filter_complex, and deletes the temporary script file in finally: on success & error.
    out_mp4 = tmp_path / "spill_test.mp4"
    exec_cmd, spill_path = _prepare_filter_complex_spill(cmd, out_mp4, threshold_chars=100)
    assert spill_path is not None and spill_path.is_file()
    assert "-filter_complex" not in exec_cmd
    assert "-/filter_complex" in exec_cmd
    raw_bytes = spill_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert raw_bytes.decode("utf-8") == fc
    spill_path.unlink(missing_ok=True)

    # Verify _run_ffmpeg_encode cleans up spill file even when subprocess.Popen fails.
    monkeypatch.setattr("layercut.render.exporter.FILTER_COMPLEX_SPILL_CHARS", 100)

    def _boom_popen(*_args, **_kwargs):
        raise OSError("Simulated Popen failure")

    monkeypatch.setattr("layercut.render.exporter.subprocess.Popen", _boom_popen)
    with pytest.raises(OSError, match="Simulated Popen failure"):
        _run_ffmpeg_encode(
            cmd=cmd,
            output_file=out_mp4,
            total_duration=2.5,
            encoder="libx264",
            start_wall=0.0,
            on_progress=None,
            cancel_event=None,
        )
    assert list(tmp_path.glob("*.fc.txt")) == []


def test_color_grade_and_video_fx_identity_fast_path_and_safeguards() -> None:
    proj_id = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path="plain.mp4", timeline_start=0.0, duration=2.0)],
            )
        ],
    )
    fc_id = build_filter_complex(proj_id).filter_complex
    assert "lutrgb" not in fc_id
    assert "rgbashift" not in fc_id
    assert "displace" not in fc_id
    assert "mix=inputs=7" not in fc_id

    # Non-identity ColorGrade + VideoFx with non-zero timeline_start and source dims (Safeguards 1 & 2)
    clip_fx = Clip(
        id="c-fx",
        source_path="fx.mp4",
        timeline_start=0.4,
        duration=2.0,
        color_grade=ColorGrade(exposure=0.3, contrast=1.2, saturation=1.4, vignette=0.5),
        video_fx=VideoFx(rgb_split=0.6, glitch=0.7, zoom_blur=0.5),
    )
    proj_fx = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[clip_fx])],
    )
    fc_fx = build_filter_complex(proj_fx, clip_source_dims={"c-fx": (1280, 720)}).filter_complex
    assert "lutrgb=" in fc_fx
    assert "colorchannelmixer=" in fc_fx
    assert "rgbashift=rh=19:bh=-19:edge=smear" in fc_fx
    assert "mix=inputs=7:weights='1 1 1 1 1 1 1'" in fc_fx
    assert "128+clip((" in fc_fx and ",-127,127)" in fc_fx
    assert "displace=edge=smear" in fc_fx
    # Safeguard 2: geq runs BEFORE setpts=PTS-STARTPTS+0.400000/TB on the 2x16 glitch map
    geq_idx = fc_fx.index("s=2x16:r=30:d=2.000000,format=rgba,geq=")
    setpts_idx = fc_fx.index("setpts=PTS-STARTPTS+0.400000/TB", geq_idx)
    assert geq_idx < setpts_idx


def test_rotation_and_callout_color_tint_filter_complex() -> None:
    # 1. Zero overhead when rotation_deg == 0
    plain = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path="plain.mp4", timeline_start=0.0, duration=2.0)],
            )
        ],
    )
    assert "rotate=" not in build_filter_complex(plain).filter_complex

    # 2. Animated rotation + dynamic scale uses static s_ref pre-scale BEFORE rotate BEFORE eval=frame scale
    anim_clip = Clip(
        id="c-anim",
        source_path="clip.mp4",
        timeline_start=0.0,
        duration=2.0,
        keyframes=[
            TransformKeyframe(time_offset=0.0, scale=0.4, rotation_deg=0.0),
            TransformKeyframe(time_offset=2.0, scale=0.8, rotation_deg=45.0),
        ],
    )
    cut_clip = Clip(
        id="c-cut",
        source_path="sub.mp4",
        timeline_start=0.0,
        duration=2.0,
        transform=Transform(scale=0.6, rotation_deg=30.0),
        cutout=CutoutEffect(
            enabled=True,
            remove_background=True,
            matte_path="matte.mp4",
            outline_enabled=True,
            outline_color="#00f5ff",
            outline_thickness=5,
            outline_glow=6,
        ),
    )
    callout = CanvasCallout(
        id="co-anim",
        text="COLOR",
        timeline_start=0.0,
        duration=2.0,
        style=CalloutStyle.TEXT_OUTLINE,
        stroke_width=4,
        keyframes=[
            TransformKeyframe(time_offset=0.0, rotation_deg=-20.0, text_color="#ff0000"),
            TransformKeyframe(time_offset=2.0, rotation_deg=20.0, text_color="#00ffff"),
        ],
    )
    proj = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(name="V1", kind=TrackKind.VIDEO, clips=[anim_clip]),
            Track(name="V2", kind=TrackKind.VIDEO, clips=[cut_clip]),
        ],
        callouts=[callout],
    )
    fc = build_filter_complex(
        proj,
        callout_images={"co-anim": "callout.png"},
        callout_mask_images={"co-anim": "callout_mask.png"},
    ).filter_complex

    assert "rotate=a='" in fc
    assert "ow='hypot(iw,ih)':oh='hypot(iw,ih)':fillcolor=0x00000000:bilinear=1" in fc
    # Pre-scale precedes rotate precedes eval=frame for anim_clip
    pre_idx = fc.index("scale=w=1024:h=576:force_original_aspect_ratio=decrease,format=rgba,rotate=")
    dyn_idx = fc.index(":flags=bilinear:eval=frame", pre_idx)
    assert pre_idx < dyn_idx
    # Dynamic text color geq + gbrp multiply present
    assert "geq=r='round(clip(" in fc
    assert ":g='round(clip(" in fc
    assert ":b='round(clip(" in fc
    assert "blend=all_mode=multiply,format=rgba[c_tint_rgb_" in fc
