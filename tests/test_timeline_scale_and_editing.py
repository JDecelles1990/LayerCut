"""Unit tests for TimelineScale, pure-Python clip editing, and architecture boundaries."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from layercut.core.editing import (
    add_callout,
    add_clip_to_track,
    add_marker,
    clamp_clip_move,
    clear_beat_markers,
    clear_callout_keyframes,
    compute_fill_frame_scale,
    create_default_project,
    delete_callout,
    delete_clip,
    delete_marker,
    ensure_standard_tracks,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    find_adjacent_callout_keyframe_time,
    find_adjacent_keyframe_time,
    find_adjacent_marker,
    find_callout,
    is_media_compatible_with_track,
    move_callout,
    move_clip,
    move_marker,
    remove_callout_keyframe_at,
    remove_clip_keyframe_at,
    replace_beat_markers,
    split_clip_at_playhead,
    trim_callout_left,
    trim_callout_right,
    trim_clip_left,
    trim_clip_right,
    update_callout,
    update_marker,
    upsert_callout_keyframe,
    upsert_clip_keyframe,
    clone_clip,
    copy_track_clips,
    duplicate_callout,
    duplicate_clip,
    duplicate_track_to_next_free,
    paste_clip_to_track,
    paste_track_clips,
    set_clip_reversed,
    set_clip_speed,
)
from layercut.core.media_probe import MediaInfo
from layercut.core.models import (
    BlendMode,
    CalloutStyle,
    Clip,
    ColorGrade,
    Project,
    Track,
    TrackKind,
    Transform,
    TransformKeyframe,
    VideoFx,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
)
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
        "layercut.preview.viewport_math, layercut.preview.waveform, layercut.preview.beat_detector; "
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
        "mouseDoubleClickEvent",
        "contextMenuEvent",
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


def test_marker_crud_navigation_and_snapping() -> None:
    project = create_default_project()
    m_late = add_marker(project, 4.0, label="Outro", color="#3b82f6")
    m_early = add_marker(project, 1.25, label="Intro")
    assert [m.id for m in project.markers] == [m_early.id, m_late.id]

    assert update_marker(project, m_early.id, label="Hook", color="#ef4444") is True
    assert m_early.label == "Hook" and m_early.color == "#ef4444"

    assert move_marker(project, m_early.id, 5.5) is True
    assert [m.id for m in project.markers] == [m_late.id, m_early.id]

    assert find_adjacent_marker(project.markers, 0.0, 1) == m_late
    assert find_adjacent_marker(project.markers, 4.0, 1) == m_early
    assert find_adjacent_marker(project.markers, 5.5, 1) is None
    assert find_adjacent_marker(project.markers, 5.5, -1) == m_late
    assert find_adjacent_marker(project.markers, 4.0, -1) is None

    scale = TimelineScale(pixels_per_second=100.0)
    targets = scale.project_snap_targets(project, playhead_sec=2.0)
    assert 4.0 in targets and 5.5 in targets
    assert scale.snap_time(4.04, targets, threshold_px=8.0) == pytest.approx(4.0)

    assert delete_marker(project, m_late.id) is True
    assert [m.id for m in project.markers] == [m_early.id]


def test_keyframe_upsert_clamp_trim_and_split_continuity() -> None:
    project = create_default_project()
    v1 = project.tracks[0]
    clip = Clip(source_path="motion.mp4", timeline_start=1.0, duration=4.0)
    v1.clips.append(clip)

    # Off-clip playhead clamp safeguard: t=0.0 -> 0.0, t=10.0 -> duration (4.0)
    upsert_clip_keyframe(
        clip,
        0.0,
        Transform(scale=0.4, offset_x=-200.0, offset_y=-40.0),
        opacity=0.2,
    )
    upsert_clip_keyframe(
        clip,
        10.0,
        Transform(scale=0.8, offset_x=200.0, offset_y=40.0),
        opacity=1.0,
    )
    assert [kf.time_offset for kf in clip.keyframes] == [0.0, 4.0]
    assert find_adjacent_keyframe_time(clip, 2.5, -1) == pytest.approx(1.0)
    assert find_adjacent_keyframe_time(clip, 2.5, 1) == pytest.approx(5.0)

    # Split at t=3.0s (midway through [1.0, 5.0]) -> left=[1.0, 3.0], right=[3.0, 5.0]
    split_res = split_clip_at_playhead(project, clip.id, 3.0, is_image=False)
    assert split_res is not None
    left, right = split_res
    assert evaluate_clip_transform(left, 2.0).offset_x == pytest.approx(-100.0)
    assert evaluate_clip_transform(left, 3.0).offset_x == pytest.approx(0.0)
    assert evaluate_clip_opacity(left, 2.0) == pytest.approx(0.4)
    assert evaluate_clip_opacity(left, 3.0) == pytest.approx(0.6)
    assert evaluate_clip_transform(right, 3.0).offset_x == pytest.approx(0.0)
    assert evaluate_clip_transform(right, 4.0).offset_x == pytest.approx(100.0)
    assert evaluate_clip_transform(right, 4.0).scale == pytest.approx(0.7)
    assert evaluate_clip_opacity(right, 3.0) == pytest.approx(0.6)
    assert evaluate_clip_opacity(right, 4.0) == pytest.approx(0.8)

    # Left-trim right clip from 3.0 to 3.5 -> new start interpolates at t=3.5 (offset_x=50, scale=0.65, op=0.7)
    assert trim_clip_left(project, right.id, 3.5, is_image=True) is True
    assert evaluate_clip_transform(right, 3.5).offset_x == pytest.approx(50.0)
    assert evaluate_clip_transform(right, 3.5).scale == pytest.approx(0.65)
    assert evaluate_clip_opacity(right, 3.5) == pytest.approx(0.7)
    assert evaluate_clip_transform(right, 5.0).offset_x == pytest.approx(200.0)

    # Right-trim left clip from 3.0 to 2.0 -> new end interpolates at t=2.0 (offset_x=-100, scale=0.5, op=0.4)
    assert trim_clip_right(project, left.id, 2.0, is_image=True) is True
    assert evaluate_clip_transform(left, 2.0).offset_x == pytest.approx(-100.0)
    assert evaluate_clip_transform(left, 2.0).scale == pytest.approx(0.5)
    assert evaluate_clip_opacity(left, 2.0) == pytest.approx(0.4)

    # Removing last pin preserves evaluated transform and opacity on clip
    assert remove_clip_keyframe_at(left, 1.0) is True
    assert remove_clip_keyframe_at(left, 2.0) is True
    assert left.keyframes == []
    assert left.transform.offset_x == pytest.approx(-100.0)
    assert left.opacity == pytest.approx(0.4)


def test_callout_editing_crud_detachment_and_snap_targets() -> None:
    project = create_default_project()
    v1 = project.tracks[0]
    clip = Clip(id="clip-v1", source_path="clip.mp4", timeline_start=0.0, duration=3.0)
    v1.clips.append(clip)

    c = add_callout(
        project,
        text="Café",
        timeline_start=0.5,
        duration=2.0,
        offset_x=10.0,
        offset_y=-20.0,
        style=CalloutStyle.POINTER_TAG,
        attached_clip_id=clip.id,
    )
    assert find_callout(project, c.id) is c
    assert project.duration == pytest.approx(3.0)

    assert update_callout(
        project,
        c.id,
        text="Montréal",
        style=CalloutStyle.STORY_PILL,
        color="#3b82f6",
        font_size=36,
        opacity=0.85,
        scale=1.25,
    ) is True
    assert c.text == "Montréal" and c.style is CalloutStyle.STORY_PILL
    assert c.color == "#3b82f6" and c.font_size == 36

    assert move_callout(project, c.id, 1.5) is True
    assert c.timeline_start == pytest.approx(1.5)
    assert project.duration == pytest.approx(3.5)

    assert trim_callout_left(project, c.id, 2.0) is True
    assert c.timeline_start == pytest.approx(2.0)
    assert c.duration == pytest.approx(1.5)

    assert trim_callout_right(project, c.id, 4.25) is True
    assert c.timeline_end == pytest.approx(4.25)

    scale = TimelineScale(pixels_per_second=100.0)
    targets = scale.project_snap_targets(project)
    assert 2.0 in targets and 4.25 in targets

    # Deleting the attached clip cleanly detaches attached_clip_id -> None
    assert delete_clip(project, clip.id) is True
    assert c.attached_clip_id is None

    assert delete_callout(project, c.id) is True
    assert find_callout(project, c.id) is None


def test_callout_keyframe_crud_and_trim_continuity() -> None:
    project = create_default_project()
    c = add_callout(project, text="Tracked", timeline_start=1.0, duration=4.0, opacity=1.0)
    upsert_callout_keyframe(c, 1.0, Transform(scale=0.8, offset_x=-200.0, offset_y=-40.0), opacity=0.4)
    upsert_callout_keyframe(c, 5.0, Transform(scale=1.6, offset_x=200.0, offset_y=40.0), opacity=1.0)

    assert find_adjacent_callout_keyframe_time(c, 3.0, -1) == pytest.approx(1.0)
    assert find_adjacent_callout_keyframe_time(c, 3.0, 1) == pytest.approx(5.0)

    # Left-trim from 1.0 to 2.0 preserves interpolated value at t=2.0 (-100, -20, 1.0, 0.55)
    assert trim_callout_left(project, c.id, 2.0) is True
    assert c.timeline_start == pytest.approx(2.0)
    assert c.duration == pytest.approx(3.0)
    tf_start = evaluate_callout_local_transform(c, 2.0)
    assert tf_start.offset_x == pytest.approx(-100.0)
    assert tf_start.scale == pytest.approx(1.0)
    assert evaluate_callout_local_opacity(c, 2.0) == pytest.approx(0.55)

    # Right-trim from 5.0 to 4.0 preserves interpolated value at t=4.0 (100, 20, 1.4, 0.85)
    assert trim_callout_right(project, c.id, 4.0) is True
    assert c.duration == pytest.approx(2.0)
    tf_end = evaluate_callout_local_transform(c, 4.0)
    assert tf_end.offset_x == pytest.approx(100.0)
    assert tf_end.scale == pytest.approx(1.4)
    assert evaluate_callout_local_opacity(c, 4.0) == pytest.approx(0.85)

    assert remove_callout_keyframe_at(c, 2.0) is True
    assert len(c.keyframes) == 1
    assert clear_callout_keyframes(c, 3.0) is True
    assert c.keyframes == []
    assert c.offset_x == pytest.approx(100.0)


def test_split_clip_deep_copies_color_grade_and_video_fx_and_beat_marker_helpers() -> None:
    project = create_default_project()
    clip = Clip(
        id="fx-clip",
        source_path="fx.mp4",
        timeline_start=0.0,
        duration=4.0,
        color_grade=ColorGrade(exposure=0.4, contrast=1.3, saturation=1.2, vignette=0.5),
        video_fx=VideoFx(rgb_split=0.5, glitch=0.4, zoom_blur=0.6),
    )
    project.tracks[0].clips.append(clip)

    split_res = split_clip_at_playhead(project, "fx-clip", 2.0)
    assert split_res is not None
    left, right = split_res
    assert left.color_grade == right.color_grade
    assert left.color_grade is not right.color_grade
    assert left.video_fx == right.video_fx
    assert left.video_fx is not right.video_fx
    right.color_grade.exposure = -0.5
    right.video_fx.glitch = 0.9
    assert left.color_grade.exposure == pytest.approx(0.4)
    assert left.video_fx.glitch == pytest.approx(0.4)

    # Manual markers stay untouched when replacing or clearing beat markers
    manual = add_marker(project, 1.2, label="Hook", color="#f59e0b")
    beats1 = replace_beat_markers(project, [0.5, 1.0, 1.00001, 1.5])
    assert len(beats1) == 3
    assert all(m.kind == "beat" and m.color == "#ec4899" for m in beats1)
    assert manual in project.markers

    beats2 = replace_beat_markers(project, [2.0, 2.5])
    assert [m.time_sec for m in project.markers if m.kind == "beat"] == [2.0, 2.5]
    assert [m.time_sec for m in project.markers if m.kind == "manual"] == [1.2]
    assert len(beats2) == 2

    scale = TimelineScale(pixels_per_second=100.0)
    targets = scale.project_snap_targets(project)
    assert scale.snap_time(2.53, targets, threshold_px=8.0) == pytest.approx(2.5)

    assert clear_beat_markers(project) == 2
    assert project.markers == [manual]
    assert clear_beat_markers(project) == 0


def test_speed_reverse_trim_split_and_copy_paste_duplicate_ops() -> None:
    from layercut.core.models import CanvasCallout, Transform, TransformKeyframe

    project = create_default_project()
    clip = Clip(
        id="c1",
        source_path="vid.mp4",
        timeline_start=0.0,
        duration=4.0,
        source_in=1.0,
        keyframes=[
            TransformKeyframe(time_offset=0.0, offset_x=0.0, scale=1.0, opacity=1.0),
            TransformKeyframe(time_offset=4.0, offset_x=100.0, scale=1.5, opacity=0.5),
        ],
    )
    blocker = Clip(id="blk", source_path="other.mp4", timeline_start=6.0, duration=2.0)
    project.tracks[0].clips.extend([clip, blocker])

    # Still-image guard on speed & reverse helpers
    assert set_clip_speed(project, "c1", 2.0, is_image=True) is False
    assert set_clip_reversed(project, "c1", True, is_image=True) is False

    # 2x speed halves duration & retimes keyframes proportionally
    assert set_clip_speed(project, "c1", 2.0) is True
    assert clip.duration == pytest.approx(2.0)
    assert clip.keyframes[1].time_offset == pytest.approx(2.0)

    # 0.25x would need 16s duration, clamped cleanly against right neighbor at t=6.0
    assert set_clip_speed(project, "c1", 0.25) is True
    assert clip.speed == pytest.approx(0.25)
    assert clip.duration == pytest.approx(6.0)
    assert clip.timeline_end == pytest.approx(6.0)

    # Reset to clean 2x reversed clip without blocker for trim & split continuity verification
    project.tracks[0].clips.remove(blocker)
    clip.timeline_start = 1.0
    clip.duration = 2.0
    clip.source_in = 1.0
    clip.speed = 2.0
    assert set_clip_reversed(project, "c1", True) is True
    # clip consumes source [1.0, 5.0] played 5.0 -> 1.0 over timeline [1.0, 3.0]
    assert trim_clip_left(project, "c1", 1.5, max_source_duration=8.0) is True
    # dropping top 0.5s*2 = 1.0s keeps source_in=1.0, span=3.0 (plays 4.0 -> 1.0 over [1.5, 3.0])
    assert clip.duration == pytest.approx(1.5)
    assert clip.source_in == pytest.approx(1.0)
    assert trim_clip_right(project, "c1", 2.5, max_source_duration=8.0) is True
    # dropping tail 0.5s*2 = 1.0s raises source_in to 2.0 (plays 4.0 -> 2.0 over [1.5, 2.5])
    assert clip.duration == pytest.approx(1.0)
    assert clip.source_in == pytest.approx(2.0)

    split_rev = split_clip_at_playhead(project, "c1", 1.9)
    assert split_rev is not None
    left, right = split_rev
    # left plays 4.0 -> 3.2 (source_in=3.2, dur=0.4); right plays 3.2 -> 2.0 (source_in=2.0, dur=0.6)
    assert left.reversed is True and right.reversed is True
    assert left.speed == pytest.approx(2.0) and right.speed == pytest.approx(2.0)
    assert left.source_in == pytest.approx(3.2)
    assert right.source_in == pytest.approx(2.0)

    # Copy / Paste / Duplicate clip, callout, and whole track
    cloned = clone_clip(left, timeline_start=5.0)
    assert cloned.id != left.id
    assert cloned.reversed is True and cloned.speed == pytest.approx(2.0)

    dup = duplicate_clip(project, right.id)
    assert dup is not None
    assert dup.timeline_start >= right.timeline_end - 1e-6

    pasted_v2 = paste_clip_to_track(project, 1, left, 0.0)
    assert pasted_v2 is not None and pasted_v2 in project.tracks[1].clips

    co = CanvasCallout(id="co1", text="Hi", timeline_start=0.0, duration=1.5)
    project.callouts.append(co)
    dup_co = duplicate_callout(project, "co1")
    assert dup_co is not None and dup_co.timeline_start == pytest.approx(1.5)

    snaps = copy_track_clips(project, 0)
    assert len(snaps) == 3
    pasted_v3 = paste_track_clips(project, 2, snaps, start_offset=10.0)
    assert len(pasted_v3) == 3
    assert min(c.timeline_start for c in pasted_v3) == pytest.approx(10.0)

    dup_tr_res = duplicate_track_to_next_free(project, 0)
    assert dup_tr_res is not None
    target_idx, dup_track_clips = dup_tr_res
    assert target_idx == 3
    assert len(dup_track_clips) == 3


def test_rotation_and_text_color_continuity_across_edits() -> None:
    from layercut.core.editing import (
        set_clip_speed,
        split_clip_at_playhead,
        trim_callout_left,
        trim_callout_right,
        trim_clip_left,
        trim_clip_right,
        update_callout,
        upsert_callout_keyframe,
        upsert_clip_keyframe,
    )
    from layercut.core.models import (
        CanvasCallout,
        Clip,
        Project,
        Track,
        TrackKind,
        Transform,
        TransformKeyframe,
        evaluate_callout_local_transform,
        evaluate_callout_text_color,
    )

    clip = Clip(
        id="c_rot",
        source_path="clip.mp4",
        timeline_start=0.0,
        duration=4.0,
        transform=Transform(scale=1.0, offset_x=0.0, offset_y=0.0, rotation_deg=0.0),
        keyframes=[
            TransformKeyframe(time_offset=0.0, rotation_deg=0.0),
            TransformKeyframe(time_offset=4.0, rotation_deg=120.0),
        ],
    )
    callout = CanvasCallout(
        id="co_rot",
        text="Anim",
        timeline_start=0.0,
        duration=4.0,
        text_color="#ff0000",
        keyframes=[
            TransformKeyframe(time_offset=0.0, rotation_deg=-40.0, text_color="#ff0000"),
            TransformKeyframe(time_offset=4.0, rotation_deg=40.0, text_color="#0000ff"),
        ],
    )
    project = Project(
        tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[clip])],
        callouts=[callout],
    )

    # Split clip at t=2.0 -> midpoint rotation 60 deg preserved on boundary keyframes
    split_res = split_clip_at_playhead(project, "c_rot", 2.0)
    assert split_res is not None
    left_c, right_c = split_res
    assert evaluate_clip_transform(left_c, 2.0).rotation_deg == pytest.approx(60.0)
    assert evaluate_clip_transform(right_c, 2.0).rotation_deg == pytest.approx(60.0)

    # Trim left & right preserve boundary rotation
    assert trim_clip_left(project, left_c.id, 1.0, max_source_duration=8.0) is True
    assert evaluate_clip_transform(left_c, 1.0).rotation_deg == pytest.approx(30.0)
    assert trim_clip_right(project, right_c.id, 3.0, max_source_duration=8.0) is True
    assert evaluate_clip_transform(right_c, 3.0).rotation_deg == pytest.approx(90.0)
    assert set_clip_speed(project, right_c.id, 2.0) is True
    upsert_clip_keyframe(right_c, right_c.timeline_start, Transform(rotation_deg=45.0))
    assert right_c.keyframes[0].rotation_deg == pytest.approx(45.0)

    # Callout left/right trim interpolates rotation_deg and text_color cleanly
    assert trim_callout_left(project, "co_rot", 1.0) is True
    assert evaluate_callout_local_transform(callout, 1.0).rotation_deg == pytest.approx(-20.0)
    assert evaluate_callout_text_color(callout, 1.0) == "#bf0040"
    assert trim_callout_right(project, "co_rot", 3.0) is True
    assert evaluate_callout_local_transform(callout, 3.0).rotation_deg == pytest.approx(20.0)
    assert evaluate_callout_text_color(callout, 3.0) == "#4000bf"

    upsert_callout_keyframe(callout, 2.0, Transform(rotation_deg=90.0), text_color="#00ff00")
    assert evaluate_callout_text_color(callout, 2.0) == "#00ff00"
    assert update_callout(project, "co_rot", rotation_deg=15.0) is True
    clear_callout_keyframes(callout, 2.0)
    assert callout.text_color == "#00ff00" and callout.rotation_deg == pytest.approx(90.0)
