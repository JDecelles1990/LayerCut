"""Unit tests for TimelineScale, pure-Python clip editing, and architecture boundaries."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from layercut.core.editing import (
    add_clip_to_track,
    clamp_clip_move,
    compute_fill_frame_scale,
    create_default_project,
    delete_clip,
    ensure_standard_tracks,
    is_media_compatible_with_track,
    move_clip,
    split_clip_at_playhead,
    trim_clip_left,
    trim_clip_right,
)
from layercut.core.media_probe import MediaInfo
from layercut.core.models import BlendMode, Clip, Project, Track, TrackKind, Transform
from layercut.preview.compositor import compute_layer_placement
from layercut.ui.timeline_scale import TimelineScale


def test_timeline_scale_conversions_and_zoom_clamping() -> None:
    scale = TimelineScale(pixels_per_second=100.0, header_width_px=150.0, scroll_x_px=50.0)
    assert scale.seconds_to_px(2.5) == pytest.approx(250.0)
    assert scale.px_to_seconds(250.0) == pytest.approx(2.5)

    x = scale.time_to_x(2.0)
    assert x == pytest.approx(150.0 + 200.0 - 50.0)
    assert scale.x_to_time(x) == pytest.approx(2.0)
    assert scale.x_to_time(0.0, clamp_non_negative=True) == 0.0

    scale.set_zoom(50000.0)
    assert scale.pixels_per_second == pytest.approx(scale.max_pps)
    scale.set_zoom(0.5)
    assert scale.pixels_per_second == pytest.approx(scale.min_pps)


def test_timeline_scale_cursor_anchored_zoom_and_snapping() -> None:
    scale = TimelineScale(pixels_per_second=100.0, header_width_px=140.0, scroll_x_px=80.0)
    anchor_x = 340.0
    time_before = scale.x_to_time(anchor_x)
    scale.zoom_by(2.0, anchor_x_px=anchor_x)
    time_after = scale.x_to_time(anchor_x)
    assert time_after == pytest.approx(time_before, abs=1e-6)

    # At 200 pps, an 8px threshold is 0.04s.
    assert scale.snap_time(2.03, [1.0, 2.0, 4.0], threshold_px=8.0) == pytest.approx(2.0)
    assert scale.snap_time(2.08, [1.0, 2.0, 4.0], threshold_px=8.0) == pytest.approx(2.08)

    ticks = scale.ruler_ticks(800.0)
    assert ticks and any(is_major for _, _, is_major in ticks)


def test_default_project_track_order_and_compatibility() -> None:
    project = create_default_project()
    assert [t.name for t in project.tracks] == ["V1", "V2", "V3", "V4", "A1", "A2"]
    assert [t.kind for t in project.tracks] == [
        TrackKind.VIDEO,
        TrackKind.VIDEO,
        TrackKind.VIDEO,
        TrackKind.VIDEO,
        TrackKind.AUDIO,
        TrackKind.AUDIO,
    ]

    video_info = MediaInfo(Path("v.mp4"), 3.0, 30.0, 1280, 720, True, True, False)
    image_info = MediaInfo(Path("img.png"), 0.0, 0.0, 640, 360, False, True, True)
    audio_info = MediaInfo(Path("a.wav"), 4.0, 0.0, 0, 0, True, False, False)

    v1 = project.tracks[0]
    a1 = project.tracks[4]
    assert is_media_compatible_with_track(video_info, v1) is True
    assert is_media_compatible_with_track(image_info, v1) is True
    assert is_media_compatible_with_track(audio_info, v1) is False
    assert is_media_compatible_with_track(audio_info, a1) is True
    assert is_media_compatible_with_track(image_info, a1) is False

    partial = Project(tracks=[Track(name="V1", kind=TrackKind.VIDEO)])
    ensure_standard_tracks(partial)
    assert [t.name for t in partial.tracks] == ["V1", "V2", "V3", "V4", "A1", "A2"]


def test_overlap_prevention_move_trim_split_and_delete() -> None:
    project = create_default_project()
    v1, v2, a1 = project.tracks[0], project.tracks[1], project.tracks[4]
    media_v = MediaInfo(Path("clip.mp4"), 4.0, 30.0, 1280, 720, True, True, False)
    media_img = MediaInfo(Path("still.png"), 0.0, 0.0, 320, 180, False, True, True)

    c1 = add_clip_to_track(project, v1.id, media_v, 0.0)
    c2 = add_clip_to_track(project, v1.id, media_v, 1.0)  # overlaps c1 [0,4] -> placed at 4.0
    assert c1 is not None and c2 is not None
    assert c2.timeline_start == pytest.approx(4.0)

    # Moving c2 left into c1 clamps flush to 4.0 instead of overlapping.
    assert move_clip(project, c2.id, v1.id, 2.0) is True
    assert c2.timeline_start == pytest.approx(4.0)

    # Moving c2 vertically to video track V2 succeeds; moving to audio track A1 is rejected.
    assert move_clip(project, c2.id, v2.id, 1.5) is True
    assert c2 in v2.clips and c2 not in v1.clips
    assert move_clip(project, c2.id, a1.id, 1.5) is False

    # Split c1 at 1.5s preserving transform/blend/opacity and advancing source_in.
    c1.blend_mode = BlendMode.SCREEN
    c1.opacity = 0.65
    c1.transform = Transform(scale=0.5, offset_x=20.0, offset_y=-10.0)
    split_res = split_clip_at_playhead(project, c1.id, 1.5, is_image=False)
    assert split_res is not None
    left, right = split_res
    assert left.duration == pytest.approx(1.5)
    assert right.timeline_start == pytest.approx(1.5)
    assert right.duration == pytest.approx(2.5)
    assert right.source_in == pytest.approx(1.5)
    assert right.blend_mode is BlendMode.SCREEN
    assert right.opacity == pytest.approx(0.65)
    assert right.transform == Transform(scale=0.5, offset_x=20.0, offset_y=-10.0)

    # Left-trim right clip back toward left clip stops flush at 1.5; forward to 2.0 advances source_in.
    assert trim_clip_left(project, right.id, 1.0, is_image=False) is True
    assert right.timeline_start == pytest.approx(1.5)
    assert trim_clip_left(project, right.id, 2.0, is_image=False) is True
    assert right.timeline_start == pytest.approx(2.0)
    assert right.source_in == pytest.approx(2.0)
    assert right.duration == pytest.approx(2.0)

    # Right-trim respects max_source_duration for video, but allows unbounded extension for still images.
    assert trim_clip_right(project, right.id, 10.0, max_source_duration=4.0, is_image=False) is True
    assert right.timeline_end == pytest.approx(4.0)

    img_clip = add_clip_to_track(project, v2.id, media_img, 10.0)
    assert img_clip is not None
    assert trim_clip_right(project, img_clip.id, 25.0, max_source_duration=0.0, is_image=True) is True
    assert img_clip.duration == pytest.approx(15.0)

    # Clamp returns None when a gap is narrower than the clip duration.
    narrow_track = Track(
        name="V3",
        kind=TrackKind.VIDEO,
        clips=[
            Clip(source_path="a.mp4", timeline_start=0.0, duration=1.0),
            Clip(source_path="b.mp4", timeline_start=2.0, duration=1.0),
        ],
    )
    assert clamp_clip_move(narrow_track, 1.2, 5.0) == pytest.approx(3.0)
    assert delete_clip(project, img_clip.id) is True


def test_pure_python_modules_never_import_pyside6() -> None:
    check_code = (
        "import sys; "
        "import layercut.paths, layercut.core, layercut.core.editing, "
        "layercut.render, layercut.ui.timeline_scale, "
        "layercut.preview, layercut.preview.compositor, layercut.preview.proxy_decoder, "
        "layercut.preview.waveform; "
        "assert 'PySide6' not in sys.modules, f'Unexpected PySide6 import: {list(sys.modules)}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_timeline_mouse_handlers_use_only_timeline_scale() -> None:
    source = Path("src/layercut/ui/timeline_widget.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    checked_methods = {
        "mousePressEvent",
        "mouseMoveEvent",
        "mouseReleaseEvent",
        "wheelEvent",
        "dragMoveEvent",
        "dropEvent",
    }
    found_methods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in checked_methods:
            found_methods.add(node.name)
            for child in ast.walk(node):
                if isinstance(child, ast.Attribute) and child.attr == "pixels_per_second":
                    pytest.fail(
                        f"{node.name} must route coordinate math through TimelineScale, not access pixels_per_second"
                    )
    assert found_methods == checked_methods


def test_compute_fill_frame_scale_math() -> None:
    # 16:9 horizontal B-roll covering a 9:16 vertical story -> (16/9) / (9/16) = 256/81
    s_wide_in_tall = compute_fill_frame_scale(1920, 1080, 1080, 1920)
    assert s_wide_in_tall == pytest.approx(256.0 / 81.0, rel=1e-6)
    placement = compute_layer_placement(1920, 1080, 1080, 1920, Transform(scale=s_wide_in_tall))
    assert placement.u_size >= 1.0 - 1e-6
    assert placement.v_size >= 1.0 - 1e-6

    # 9:16 portrait clip covering a 16:9 canvas -> 256/81
    assert compute_fill_frame_scale(720, 1280, 1280, 720) == pytest.approx(256.0 / 81.0, rel=1e-6)
    # Matching aspect -> 1.0
    assert compute_fill_frame_scale(1280, 720, 1920, 1080) == pytest.approx(1.0, rel=1e-6)
    # 1:1 square inside 9:16 -> 16/9
    assert compute_fill_frame_scale(1000, 1000, 720, 1280) == pytest.approx(16.0 / 9.0, rel=1e-6)
