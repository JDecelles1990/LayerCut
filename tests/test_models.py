"""Unit tests for core timeline models, JSON round-trips, and architecture boundaries."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from layercut.core.editing import (
    TextPreset,
    add_callout,
    apply_callout_text_preset,
    clone_callout,
    update_callout,
)
from layercut.core.models import (
    DEFAULT_FONT_FAMILY,
    SCHEMA_VERSION,
    BlendMode,
    CalloutStyle,
    CanvasCallout,
    Clip,
    ColorGrade,
    CutoutEffect,
    CutoutMode,
    HandAnchor,
    HandSide,
    Project,
    ResolutionPreset,
    SmoothSlowMoMode,
    TextAlign,
    TimelineMarker,
    Track,
    TrackKind,
    TrackerMode,
    Transform,
    TransformKeyframe,
    VideoFx,
    clip_source_span,
    clip_timeline_to_source_time,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
    evaluate_callout_state,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    resolve_callout_attachment,
)
from layercut.paths import ai_masks_dir, fonts_dir, models_dir
from layercut.preview.audio_player import audio_state_signature


def test_project_json_round_trip(tmp_path: Path) -> None:
    project = Project(
        name="RoundTrip Demo",
        resolution=ResolutionPreset.FHD_1080P,
        fps=60,
        tracks=[
            Track(
                id="track-v1",
                name="V1",
                kind=TrackKind.VIDEO,
                visible=True,
                muted=False,
                clips=[
                    Clip(
                        id="clip-1",
                        source_path="media/base.mp4",
                        timeline_start=0.5,
                        duration=3.25,
                        source_in=1.0,
                        opacity=0.85,
                        blend_mode=BlendMode.SCREEN,
                        transform=Transform(scale=0.75, offset_x=120.0, offset_y=-45.5),
                        has_audio=True,
                        volume=0.9,
                        muted=False,
                        keyframes=[
                            TransformKeyframe(
                                time_offset=0.0,
                                offset_x=-50.0,
                                offset_y=0.0,
                                scale=0.5,
                                opacity=0.35,
                            ),
                            TransformKeyframe(
                                time_offset=2.5,
                                offset_x=50.0,
                                offset_y=20.0,
                                scale=0.8,
                                opacity=0.95,
                            ),
                        ],
                        cutout=CutoutEffect(
                            enabled=True,
                            remove_background=False,
                            matte_path="cache/matte.mp4",
                            outline_enabled=True,
                            outline_color="#ff00aa",
                            outline_thickness=8,
                            outline_glow=14,
                            outline_opacity=0.85,
                            matte_threshold=0.6,
                        ),
                        color_grade=ColorGrade(
                            exposure=0.35,
                            contrast=1.25,
                            saturation=1.4,
                            vignette=0.5,
                        ),
                        video_fx=VideoFx(
                            rgb_split=0.4,
                            glitch=0.6,
                            zoom_blur=0.3,
                        ),
                    )
                ],
            ),
            Track(
                id="track-a1",
                name="A1",
                kind=TrackKind.AUDIO,
                muted=True,
                clips=[
                    Clip(
                        id="clip-2",
                        source_path="media/music.wav",
                        timeline_start=0.0,
                        duration=5.0,
                        source_in=0.25,
                        has_audio=True,
                        volume=0.5,
                    )
                ],
            ),
        ],
        markers=[
            TimelineMarker(id="m-2", time_sec=2.5, label="Beat", color="#ec4899", kind="beat"),
            TimelineMarker(id="m-1", time_sec=0.5, label="Intro", color="#f59e0b"),
        ],
        callouts=[
            CanvasCallout(
                id="cal-1",
                text="Montréal • 9:16",
                timeline_start=0.5,
                duration=2.5,
                offset_x=45.0,
                offset_y=-110.0,
                scale=1.25,
                opacity=0.9,
                blend_mode=BlendMode.SCREEN,
                style=CalloutStyle.STORY_PILL,
                color="#3b82f6",
                text_color="#ffffff",
                font_size=32,
                attached_clip_id="clip-1",
                keyframes=[
                    TransformKeyframe(time_offset=0.0, offset_x=10.0, offset_y=-20.0, scale=1.0, opacity=0.9),
                    TransformKeyframe(time_offset=2.0, offset_x=60.0, offset_y=15.0, scale=1.2, opacity=0.5),
                ],
            )
        ],
    )

    out_file = tmp_path / "demo.lcut.json"
    project.save_json(out_file)

    raw = json.loads(out_file.read_text(encoding="utf-8"))
    assert raw["schema_version"] == SCHEMA_VERSION

    loaded = Project.load_json(out_file)
    assert loaded == project
    assert loaded.resolution.dimensions == (1920, 1080)
    assert loaded.resolution.is_portrait is False
    assert loaded.duration == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("preset", "raw_val", "expected_dims", "expected_portrait"),
    [
        (ResolutionPreset.HD_720P, "720p", (1280, 720), False),
        (ResolutionPreset.FHD_1080P, "1080p", (1920, 1080), False),
        (ResolutionPreset.HD_720P_9X16, "720p_9x16", (720, 1280), True),
        (ResolutionPreset.FHD_1080P_9X16, "1080p_9x16", (1080, 1920), True),
    ],
)
def test_resolution_presets_9x16_and_m1_backwards_compat(
    preset: ResolutionPreset,
    raw_val: str,
    expected_dims: tuple[int, int],
    expected_portrait: bool,
    tmp_path: Path,
) -> None:
    assert preset.value == raw_val
    assert preset.dimensions == expected_dims
    assert (preset.width, preset.height) == expected_dims
    assert preset.is_portrait is expected_portrait

    # Load a Milestone-1-style JSON payload (without newer optional fields or with 9:16 preset).
    payload = {
        "schema_version": SCHEMA_VERSION,
        "name": "Compat Check",
        "resolution": raw_val,
        "fps": 30,
        "tracks": [
            {
                "name": "V1",
                "kind": "video",
                "clips": [{"source_path": "clip.mp4", "timeline_start": 0.0, "duration": 2.0}],
            }
        ],
    }
    json_path = tmp_path / f"{raw_val}.lcut.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = Project.load_json(json_path)
    assert loaded.resolution is preset
    assert loaded.resolution.dimensions == expected_dims

    # Backwards compatibility: legacy callout JSON without "keyframes" loads cleanly with []
    legacy_callout = CanvasCallout.from_dict(
        {
            "id": "legacy-cal",
            "text": "Old Pin",
            "timeline_start": 0.25,
            "duration": 1.5,
            "opacity": 0.75,
        }
    )
    assert legacy_callout.keyframes == []
    assert legacy_callout.opacity == pytest.approx(0.75)


def test_project_rejects_bad_schema_version(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.lcut.json"
    bad_file.write_text(json.dumps({"schema_version": 999, "name": "Old"}), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version"):
        Project.load_json(bad_file)


def test_model_validation_constraints() -> None:
    with pytest.raises(ValueError, match="opacity"):
        Clip(source_path="a.mp4", opacity=1.2)

    with pytest.raises(ValueError, match="duration"):
        Clip(source_path="a.mp4", duration=0.0)

    with pytest.raises(ValueError, match="scale"):
        Transform(scale=0.0)

    with pytest.raises(ValueError, match="fps"):
        Project(fps=24)

    with pytest.raises(ValueError, match="video tracks"):
        Project(
            tracks=[Track(name=f"V{i}", kind=TrackKind.VIDEO) for i in range(1, 6)]
        )

    with pytest.raises(ValueError, match="audio tracks"):
        Project(
            tracks=[Track(name=f"A{i}", kind=TrackKind.AUDIO) for i in range(1, 4)]
        )


def test_core_and_render_never_import_pyside6() -> None:
    check_code = (
        "import sys; "
        "import layercut.paths, layercut.core, layercut.core.models, layercut.core.media_probe, "
        "layercut.core.editing, layercut.core.tracking, layercut.render, layercut.render.ffmpeg_builder, layercut.render.exporter, "
        "layercut.preview, layercut.preview.compositor, layercut.preview.viewport_math, layercut.preview.waveform, layercut.preview.beat_detector, "
        "layercut.ai, layercut.ai.model_manager, layercut.ai.hand_detector, layercut.ai.matte_engine, layercut.ai.tracker_engine; "
        "assert 'PySide6' not in sys.modules, 'PySide6 imported in core/render/preview/ai pure modules!'; "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime eagerly imported at module import time!'; "
        "assert 'cv2' not in sys.modules, 'cv2 eagerly imported at module import time!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cutout_effect_validation_paths_and_backwards_compat() -> None:
    assert models_dir().name == "models"
    assert ai_masks_dir().name == "ai_masks"
    assert ai_masks_dir().parent.name == "cache"

    legacy_clip = Clip.from_dict({"source_path": "old.mp4", "duration": 2.0})
    assert legacy_clip.cutout == CutoutEffect()
    assert legacy_clip.cutout.enabled is False
    assert legacy_clip.cutout.mode is CutoutMode.BODY

    # Milestone 7 enums + CutoutMode serialization round-trip & legacy default compat
    assert CutoutMode("body") is CutoutMode.BODY
    assert CutoutMode("body_plus_hands") is CutoutMode.BODY_PLUS_HANDS
    assert CutoutMode("hands_only") is CutoutMode.HANDS_ONLY
    assert [a.value for a in HandAnchor] == ["palm_center", "index_tip", "pinch_point", "wrist"]
    assert [s.value for s in HandSide] == ["auto", "left", "right"]
    assert [m.value for m in TrackerMode] == ["object_csrt", "hand_landmark"]

    for cm in (CutoutMode.BODY_PLUS_HANDS, CutoutMode.HANDS_ONLY):
        ce = CutoutEffect(enabled=True, mode=cm, outline_enabled=True)
        d = ce.to_dict()
        assert d["mode"] == cm.value
        assert CutoutEffect.from_dict(d).mode is cm

    legacy_cutout_no_mode = CutoutEffect.from_dict(
        {"enabled": True, "remove_background": True, "matte_path": "m.mp4"}
    )
    assert legacy_cutout_no_mode.mode is CutoutMode.BODY
    with pytest.raises(ValueError):
        CutoutEffect(mode="invalid_mode")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="outline_thickness"):
        CutoutEffect(outline_thickness=0)
    with pytest.raises(ValueError, match="outline_thickness"):
        CutoutEffect(outline_thickness=25)
    with pytest.raises(ValueError, match="outline_glow"):
        CutoutEffect(outline_glow=33)
    with pytest.raises(ValueError, match="outline_opacity"):
        CutoutEffect(outline_opacity=1.2)
    with pytest.raises(ValueError, match="matte_threshold"):
        CutoutEffect(matte_threshold=0.05)


def test_marker_and_keyframe_validation_and_interpolation() -> None:
    with pytest.raises(ValueError, match="time_sec"):
        TimelineMarker(time_sec=-0.1)
    with pytest.raises(ValueError, match="time_offset"):
        TransformKeyframe(time_offset=-0.1)
    with pytest.raises(ValueError, match="scale"):
        TransformKeyframe(time_offset=0.5, scale=0.0)
    with pytest.raises(ValueError, match="opacity"):
        TransformKeyframe(time_offset=0.5, opacity=1.2)
    with pytest.raises(ValueError, match="outside"):
        Clip(
            source_path="a.mp4",
            duration=2.0,
            keyframes=[TransformKeyframe(time_offset=2.5)],
        )

    clip = Clip(
        source_path="a.mp4",
        timeline_start=1.0,
        duration=4.0,
        opacity=0.5,
        transform=Transform(scale=1.0, offset_x=0.0, offset_y=0.0),
        keyframes=[
            TransformKeyframe(time_offset=3.0, offset_x=200.0, offset_y=100.0, scale=0.8, opacity=1.0),
            TransformKeyframe(time_offset=1.0, offset_x=-100.0, offset_y=-50.0, scale=0.4, opacity=0.2),
        ],
    )
    # Clamps flat before first pin (t <= 2.0) and after last pin (t >= 4.0)
    assert evaluate_clip_transform(clip, 1.0) == Transform(scale=0.4, offset_x=-100.0, offset_y=-50.0)
    assert evaluate_clip_transform(clip, 2.0) == Transform(scale=0.4, offset_x=-100.0, offset_y=-50.0)
    mid = evaluate_clip_transform(clip, 3.0)
    assert mid.scale == pytest.approx(0.6)
    assert mid.offset_x == pytest.approx(50.0)
    assert mid.offset_y == pytest.approx(25.0)
    assert evaluate_clip_transform(clip, 5.0) == Transform(scale=0.8, offset_x=200.0, offset_y=100.0)

    assert evaluate_clip_opacity(clip, 1.0) == pytest.approx(0.2)
    assert evaluate_clip_opacity(clip, 3.0) == pytest.approx(0.6)
    assert evaluate_clip_opacity(clip, 5.0) == pytest.approx(1.0)

    # Backwards-compatible .lcut.json: keyframe lacking "opacity" inherits parent clip.opacity
    legacy_clip = Clip.from_dict(
        {
            "source_path": "legacy.mp4",
            "duration": 2.0,
            "opacity": 0.65,
            "keyframes": [{"time_offset": 0.5, "offset_x": 10.0, "offset_y": -5.0, "scale": 0.8}],
        }
    )
    assert legacy_clip.keyframes[0].opacity == pytest.approx(0.65)


def test_callout_validation_and_evaluate_callout_state() -> None:
    with pytest.raises(ValueError, match="timeline_start"):
        CanvasCallout(timeline_start=-0.5)
    with pytest.raises(ValueError, match="duration"):
        CanvasCallout(duration=0.0)
    with pytest.raises(ValueError, match="scale"):
        CanvasCallout(scale=0.0)
    with pytest.raises(ValueError, match="opacity"):
        CanvasCallout(opacity=1.5)
    with pytest.raises(ValueError, match="font_size"):
        CanvasCallout(font_size=4)

    moving_clip = Clip(
        id="clip-move",
        source_path="clip.mp4",
        timeline_start=0.5,
        duration=2.0,
        keyframes=[
            TransformKeyframe(time_offset=0.0, offset_x=-100.0, offset_y=20.0, scale=0.5, opacity=0.4),
            TransformKeyframe(time_offset=2.0, offset_x=100.0, offset_y=-20.0, scale=1.5, opacity=1.0),
        ],
    )
    track = Track(name="V1", kind=TrackKind.VIDEO, visible=True, clips=[moving_clip])
    attached = CanvasCallout(
        id="c-attached",
        timeline_start=0.25,
        duration=2.5,
        offset_x=40.0,
        offset_y=-10.0,
        scale=0.8,
        opacity=0.5,
        attached_clip_id="clip-move",
    )
    fixed = CanvasCallout(
        id="c-fixed",
        timeline_start=0.5,
        duration=1.5,
        offset_x=25.0,
        offset_y=30.0,
        scale=1.2,
        opacity=0.9,
    )
    project = Project(tracks=[track], callouts=[attached, fixed])

    # Outside active window returns None; inclusive endpoint returns EvaluatedCallout
    assert evaluate_callout_state(fixed, project, 0.49) is None
    assert evaluate_callout_state(fixed, project, 2.0) is not None
    assert evaluate_callout_state(fixed, project, 2.01) is None

    # Fixed callout preserves its own coordinates
    st_fixed = evaluate_callout_state(fixed, project, 1.0)
    assert st_fixed is not None and st_fixed.attached is False
    assert (st_fixed.offset_x, st_fixed.offset_y, st_fixed.scale, st_fixed.opacity) == pytest.approx(
        (25.0, 30.0, 1.2, 0.9)
    )

    # Attached callout at midpoint t=1.5 (clip: x=0, y=0, scale=1.0, opacity=0.7)
    st_mid = evaluate_callout_state(attached, project, 1.5)
    assert st_mid is not None and st_mid.attached is True
    assert st_mid.offset_x == pytest.approx(0.0 + 40.0 * 1.0)
    assert st_mid.offset_y == pytest.approx(0.0 + -10.0 * 1.0)
    assert st_mid.scale == pytest.approx(0.8 * 1.0)
    assert st_mid.opacity == pytest.approx(0.5 * 0.7)

    # Before clip starts (t=0.25s), attached clip clamps flat to first keyframe (x=-100, y=20, scale=0.5, op=0.4)
    st_pre = evaluate_callout_state(attached, project, 0.25)
    assert st_pre is not None and st_pre.attached is True
    assert st_pre.offset_x == pytest.approx(-100.0 + 40.0 * 0.5)
    assert st_pre.offset_y == pytest.approx(20.0 + -10.0 * 0.5)
    assert st_pre.scale == pytest.approx(0.8 * 0.5)
    assert st_pre.opacity == pytest.approx(0.5 * 0.4)

    # Hidden track falls back cleanly to unattached values via shared resolve_callout_attachment
    track.visible = False
    assert resolve_callout_attachment(attached, project) is None
    st_hidden = evaluate_callout_state(attached, project, 1.5)
    assert st_hidden is not None and st_hidden.attached is False
    assert st_hidden.offset_x == pytest.approx(40.0)
    assert st_hidden.scale == pytest.approx(0.8)

    # Unattached keyframed callout interpolates local transform and opacity across time
    kf_callout = CanvasCallout(
        id="c-kf",
        timeline_start=1.0,
        duration=2.0,
        keyframes=[
            TransformKeyframe(time_offset=0.0, offset_x=-100.0, offset_y=-40.0, scale=0.8, opacity=0.4),
            TransformKeyframe(time_offset=2.0, offset_x=100.0, offset_y=40.0, scale=1.6, opacity=1.0),
        ],
    )
    project.callouts.append(kf_callout)
    st_kf_mid = evaluate_callout_state(kf_callout, project, 2.0)
    assert st_kf_mid is not None and st_kf_mid.attached is False
    assert st_kf_mid.offset_x == pytest.approx(0.0)
    assert st_kf_mid.offset_y == pytest.approx(0.0)
    assert st_kf_mid.scale == pytest.approx(1.2)
    assert st_kf_mid.opacity == pytest.approx(0.7)
    local_tf = evaluate_callout_local_transform(kf_callout, 2.0)
    assert local_tf.scale == pytest.approx(1.2)
    assert local_tf.offset_x == pytest.approx(0.0)
    assert local_tf.offset_y == pytest.approx(0.0)
    assert evaluate_callout_local_opacity(kf_callout, 2.0) == pytest.approx(0.7)


def test_color_grade_video_fx_and_marker_kind_validation_and_compat() -> None:
    cg_id = ColorGrade()
    fx_id = VideoFx()
    assert cg_id.is_identity is True
    assert fx_id.is_identity is True

    assert ColorGrade(exposure=0.2).is_identity is False
    assert ColorGrade(contrast=1.2).is_identity is False
    assert ColorGrade(saturation=0.5).is_identity is False
    assert ColorGrade(vignette=0.3).is_identity is False
    assert VideoFx(rgb_split=0.1).is_identity is False
    assert VideoFx(glitch=0.1).is_identity is False
    assert VideoFx(zoom_blur=0.1).is_identity is False

    for kwargs in ({"exposure": -1.2}, {"exposure": 1.2}, {"contrast": 2.5}, {"saturation": -0.1}, {"vignette": 1.1}):
        with pytest.raises(ValueError):
            ColorGrade(**kwargs)

    for kwargs in ({"rgb_split": -0.1}, {"glitch": 1.1}, {"zoom_blur": 1.5}):
        with pytest.raises(ValueError):
            VideoFx(**kwargs)

    with pytest.raises(ValueError, match="kind"):
        TimelineMarker(time_sec=1.0, kind="invalid")

    # Legacy JSON without color_grade, video_fx, or marker.kind loads cleanly with defaults
    legacy_clip = Clip.from_dict({"source_path": "old.mp4", "duration": 2.0})
    assert legacy_clip.color_grade.is_identity is True
    assert legacy_clip.video_fx.is_identity is True
    assert legacy_clip.speed == pytest.approx(1.0)
    assert legacy_clip.reversed is False
    assert legacy_clip.smooth_slow_mo is SmoothSlowMoMode.OFF
    assert legacy_clip.preserve_pitch is True
    legacy_marker = TimelineMarker.from_dict({"time_sec": 1.5, "label": "Old"})
    assert legacy_marker.kind == "manual"


def test_expanded_color_grade_and_clip_speed_reverse_round_trip() -> None:
    cg = ColorGrade(
        exposure=0.25,
        contrast=1.2,
        saturation=1.15,
        vignette=0.35,
        brightness=-0.2,
        temperature=0.45,
        tint=-0.15,
        highlights=-0.3,
        shadows=0.5,
        sharpness=0.6,
    )
    assert cg.is_identity is False
    cg_rt = ColorGrade.from_dict(cg.to_dict())
    assert cg_rt == cg

    for bad_kw in (
        {"brightness": 1.2},
        {"temperature": -1.2},
        {"tint": 1.2},
        {"highlights": -1.2},
        {"shadows": 1.2},
        {"sharpness": -0.1},
        {"sharpness": 1.1},
    ):
        with pytest.raises(ValueError):
            ColorGrade(**bad_kw)

    for bad_spd in (0.1, 8.5):
        with pytest.raises(ValueError):
            Clip(source_path="vid.mp4", duration=2.0, speed=bad_spd)

    clip = Clip(
        source_path="vid.mp4",
        timeline_start=1.0,
        duration=4.0,
        source_in=2.0,
        speed=0.5,
        reversed=True,
        smooth_slow_mo=SmoothSlowMoMode.OPTICAL_FLOW,
        preserve_pitch=False,
    )
    rt = Clip.from_dict(clip.to_dict())
    assert rt == clip
    assert clip_source_span(clip, is_image=False) == pytest.approx(2.0)
    assert clip_source_span(clip, is_image=True) == pytest.approx(4.0)
    assert clip_timeline_to_source_time(clip, 1.0, is_image=False) == pytest.approx(4.0)
    assert clip_timeline_to_source_time(clip, 3.0, is_image=False) == pytest.approx(3.0)
    assert clip_timeline_to_source_time(clip, 5.0, is_image=False) == pytest.approx(2.0)
    assert clip_timeline_to_source_time(clip, 3.0, is_image=True) == pytest.approx(0.0)

    fwd = Clip(source_path="vid.mp4", timeline_start=0.0, duration=1.5, source_in=1.0, speed=2.0)
    assert clip_timeline_to_source_time(fwd, 0.0) == pytest.approx(1.0)
    assert clip_timeline_to_source_time(fwd, 0.75) == pytest.approx(2.5)
    assert clip_timeline_to_source_time(fwd, 1.5) == pytest.approx(4.0)


def test_callout_typography_schema_presets_backwards_compat_and_audio_sig(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localapp"))
    fdir = fonts_dir(ensure_exists=True)
    assert fdir.is_dir() and fdir.name == "fonts" and fdir.parent.name == "LayerCut"

    assert [s.value for s in CalloutStyle] == [
        "pin_badge",
        "story_pill",
        "pointer_tag",
        "text_clean",
        "text_outline",
        "text_box",
        "text_neon",
    ]
    assert CalloutStyle.PIN_BADGE.is_text is False
    assert CalloutStyle.TEXT_OUTLINE.is_text is True
    assert [a.value for a in TextAlign] == ["left", "center", "right"]

    # Validation bounds
    CanvasCallout(font_size=8, stroke_width=0, bg_opacity=0.0, letter_spacing=-4.0)
    CanvasCallout(font_size=200, stroke_width=16, bg_opacity=1.0, letter_spacing=20.0)
    assert CanvasCallout(font_family="   ").font_family == DEFAULT_FONT_FAMILY

    for bad_kw in (
        {"font_size": 7},
        {"font_size": 201},
        {"stroke_width": -1},
        {"stroke_width": 17},
        {"bg_opacity": -0.1},
        {"bg_opacity": 1.1},
        {"letter_spacing": -4.5},
        {"letter_spacing": 20.5},
    ):
        with pytest.raises(ValueError):
            CanvasCallout(**bad_kw)

    # Full round-trip + JSON persistence keeping SCHEMA_VERSION == 1
    styled = CanvasCallout(
        id="txt-1",
        text="Line 1\nLine 2",
        style=CalloutStyle.TEXT_NEON,
        color="#22d3ee",
        text_color="#ffffff",
        font_size=140,
        font_family="Impact",
        bold=True,
        italic=True,
        align=TextAlign.RIGHT,
        stroke_color="#111827",
        stroke_width=8,
        shadow_enabled=False,
        bg_opacity=0.45,
        letter_spacing=3.5,
    )
    rt = CanvasCallout.from_dict(styled.to_dict())
    assert rt == styled

    proj = Project(
        tracks=[Track(name="V1", kind=TrackKind.VIDEO)],
        callouts=[styled],
    )
    out_json = tmp_path / "styled.lcut.json"
    proj.save_json(out_json)
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    loaded = Project.load_json(out_json)
    assert loaded == proj

    # Legacy .lcut.json callout dict without typography keys loads cleanly
    legacy = CanvasCallout.from_dict(
        {
            "id": "legacy-pin",
            "text": "Legacy",
            "style": "pin_badge",
            "timeline_start": 0.0,
            "duration": 2.0,
        }
    )
    assert legacy.font_family == DEFAULT_FONT_FAMILY
    assert legacy.bold is True
    assert legacy.italic is False
    assert legacy.align is TextAlign.CENTER
    assert legacy.stroke_color == "#000000"
    assert legacy.stroke_width == 0
    assert legacy.shadow_enabled is True
    assert legacy.bg_opacity == pytest.approx(0.72)
    assert legacy.letter_spacing == pytest.approx(0.0)

    # Presets, update_callout, clone_callout, and audio_state_signature invariance
    sig0 = audio_state_signature(proj)
    added = add_callout(
        proj,
        text="Title",
        style=CalloutStyle.TEXT_BOX,
        font_family="Georgia",
        italic=True,
        align=TextAlign.LEFT,
        stroke_width=4,
        bg_opacity=0.55,
        letter_spacing=1.5,
    )
    assert added.bg_opacity == pytest.approx(0.55)
    assert update_callout(proj, added.id, stroke_width=10, bold=False) is True
    assert added.stroke_width == 10 and added.bold is False
    cloned = clone_callout(added)
    assert cloned.id != added.id and cloned.font_family == "Georgia" and cloned.stroke_width == 10

    for preset in TextPreset:
        apply_callout_text_preset(added, preset)
    assert audio_state_signature(proj) == sig0


def test_rotation_and_text_color_schema_interpolation_and_attachment(tmp_path: Path) -> None:
    from layercut.core.models import (
        MAX_ROTATION_DEG,
        MIN_ROTATION_DEG,
        Transform,
        TransformKeyframe,
        callout_has_animated_text_color,
        evaluate_callout_state,
        evaluate_callout_text_color,
        evaluate_clip_transform,
        format_hex_rgb,
        parse_hex_rgb,
    )
    from layercut.preview.audio_player import audio_state_signature

    assert parse_hex_rgb("#ff8040") == (255, 128, 64)
    assert parse_hex_rgb("#0f8") == (0, 255, 136)
    assert format_hex_rgb(255, 128, 64) == "#ff8040"

    # Never modulo-clamp multi-turn angles within [-3600, 3600]
    tf_spin = Transform(scale=1.0, offset_x=10.0, offset_y=-5.0, rotation_deg=720.0)
    assert tf_spin.rotation_deg == pytest.approx(720.0)
    with pytest.raises(ValueError):
        Transform(rotation_deg=MAX_ROTATION_DEG + 1.0)
    with pytest.raises(ValueError):
        TransformKeyframe(time_offset=0.0, rotation_deg=MIN_ROTATION_DEG - 1.0)

    # Legacy JSON omitting rotation_deg and text_color defaults cleanly under SCHEMA_VERSION = 1
    legacy_kf = TransformKeyframe.from_dict({"time_offset": 0.5, "offset_x": 12.0, "scale": 1.2})
    assert legacy_kf.rotation_deg == pytest.approx(0.0)
    assert legacy_kf.text_color is None
    legacy_tf = Transform.from_dict({"scale": 1.1, "offset_x": 3.0, "offset_y": 4.0})
    assert legacy_tf.rotation_deg == pytest.approx(0.0)

    parent_clip = Clip(
        id="p1",
        source_path="parent.mp4",
        timeline_start=0.0,
        duration=4.0,
        transform=Transform(scale=2.0, offset_x=50.0, offset_y=20.0, rotation_deg=90.0),
        keyframes=[
            TransformKeyframe(time_offset=0.0, offset_x=50.0, offset_y=20.0, scale=2.0, rotation_deg=0.0),
            TransformKeyframe(time_offset=2.0, offset_x=50.0, offset_y=20.0, scale=2.0, rotation_deg=180.0),
        ],
    )
    assert evaluate_clip_transform(parent_clip, 1.0).rotation_deg == pytest.approx(90.0)

    callout = CanvasCallout(
        id="co-rot",
        text="Spin & Tint",
        timeline_start=0.0,
        duration=4.0,
        offset_x=100.0,
        offset_y=0.0,
        scale=0.5,
        rotation_deg=15.0,
        attached_clip_id="p1",
        text_color="#ffffff",
        keyframes=[
            TransformKeyframe(
                time_offset=0.0,
                offset_x=100.0,
                offset_y=0.0,
                scale=0.5,
                rotation_deg=0.0,
                text_color="#ff0000",
            ),
            TransformKeyframe(
                time_offset=2.0,
                offset_x=100.0,
                offset_y=0.0,
                scale=0.5,
                rotation_deg=30.0,
                text_color="#00ff00",
            ),
        ],
    )
    assert callout_has_animated_text_color(callout) is True
    assert evaluate_callout_text_color(callout, 0.0) == "#ff0000"
    assert evaluate_callout_text_color(callout, 1.0) == "#808000"
    assert evaluate_callout_text_color(callout, 2.0) == "#00ff00"

    proj = Project(tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[parent_clip])], callouts=[callout])
    st = evaluate_callout_state(callout, proj, 1.0)
    assert st is not None
    # At t=1.0: parent clip rotation = +90 deg clockwise, scale=2, local=(100,0) -> (0, +200) -> world (50, 220)
    assert st.offset_x == pytest.approx(50.0, abs=1e-4)
    assert st.offset_y == pytest.approx(220.0, abs=1e-4)
    assert st.rotation_deg == pytest.approx(105.0, abs=1e-4)
    assert st.text_color == "#808000"

    sig0 = audio_state_signature(proj)
    callout.rotation_deg = 45.0
    callout.keyframes[1].text_color = "#0000ff"
    parent_clip.transform.rotation_deg = -45.0
    assert audio_state_signature(proj) == sig0

    out_path = tmp_path / "rot_color.lcut.json"
    proj.save_json(out_path)
    loaded = Project.load_json(out_path)
    assert loaded == proj
