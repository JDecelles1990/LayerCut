"""Unit & OpenCV end-to-end tests for Milestone 5 Smart Object & Face Motion Tracking."""

from __future__ import annotations

import math
import subprocess
import threading
from pathlib import Path

import pytest

from layercut.ai import (
    ObjectTrackerEngine,
    OpenCvTrackerEngine,
    TrackProgress,
    TrackSample,
    TrackSelection,
    TrackingCancelledError,
    probe_tracker_available,
)
from layercut.core.editing import (
    apply_tracked_path_to_callout,
    apply_tracked_path_to_clip,
    simplify_track_keyframes,
    smooth_track_samples,
)
from layercut.core.media_probe import probe_media
from layercut.core.models import (
    CanvasCallout,
    Clip,
    Project,
    ResolutionPreset,
    Track,
    TrackKind,
    Transform,
    TransformKeyframe,
    evaluate_callout_state,
    evaluate_clip_transform,
)
from layercut.paths import find_ffmpeg, subprocess_creationflags


def _make_moving_square_clip(
    out_path: Path,
    *,
    duration: float = 2.0,
    width: int = 640,
    height: int = 360,
    fps: int = 30,
    box_size: int = 56,
    x0: float = 90.0,
    y0: float = 80.0,
    vx: float = 200.0,
    vy: float = 80.0,
    display_rotation: int | None = None,
) -> Path:
    """Synthesize a textured testsrc2 clip with a high-contrast square moving linearly."""
    ffmpeg = find_ffmpeg()
    raw_path = out_path if display_rotation is None else out_path.with_name(f"raw_{out_path.name}")
    fc = (
        f"[0:v]hue=s=0.35,eq=brightness=-0.25[bg];"
        f"[bg][1:v]overlay=x='{x0:.2f}+{vx:.2f}*t':y='{y0:.2f}+{vy:.2f}*t':eval=frame[v]"
    )
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}:duration={duration:.6f}",
        "-f",
        "lavfi",
        "-i",
        f"color=c=#ff2244:s={box_size}x{box_size}:r={fps}:d={duration:.6f},drawbox=x=4:y=4:w={box_size - 8}:h={box_size - 8}:color=#00ffff@1:t=4",
        "-filter_complex",
        fc,
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        str(raw_path),
    ]
    subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        creationflags=subprocess_creationflags(),
    )
    if display_rotation is not None:
        subprocess.run(
            [
                str(ffmpeg),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-display_rotation:v:0",
                str(display_rotation),
                "-i",
                str(raw_path),
                "-c",
                "copy",
                str(out_path),
            ],
            check=True,
            capture_output=True,
            creationflags=subprocess_creationflags(),
        )
    return out_path


def test_smooth_simplify_rdp_and_relative_anchor_offset_preservation() -> None:
    # 1) Linear ramp with a single-frame 80px outlier spike -> spike suppressed & endpoints preserved.
    raw = [
        TrackSample(
            timeline_time=i * 0.1,
            canvas_x=100.0 + i * 20.0 + (80.0 if i == 5 else 0.0),
            canvas_y=200.0 - i * 10.0 - (70.0 if i == 5 else 0.0),
            box_w=60.0,
            box_h=60.0,
        )
        for i in range(11)
    ]
    smoothed = smooth_track_samples(raw, window=5)
    assert len(smoothed) == len(raw)
    assert smoothed[0].canvas_x == pytest.approx(100.0)
    assert smoothed[-1].canvas_x == pytest.approx(300.0)
    assert smoothed[5].canvas_x == pytest.approx(200.0, abs=3.0)
    assert smoothed[5].canvas_y == pytest.approx(150.0, abs=3.0)

    # 2) RDP collapses exact collinear samples to just 2 endpoint keyframes.
    collinear = [
        TransformKeyframe(time_offset=i * 0.1, offset_x=i * 15.0, offset_y=-i * 8.0, scale=1.0)
        for i in range(25)
    ]
    simplified_line = simplify_track_keyframes(collinear, pos_tolerance_px=2.5, max_keyframes=60)
    assert len(simplified_line) == 2
    assert simplified_line[0].time_offset == pytest.approx(0.0)
    assert simplified_line[-1].time_offset == pytest.approx(2.4)

    # 3) Curved trajectory respects max_keyframes cap while keeping inflection points & endpoints.
    dense_curve = [
        TransformKeyframe(
            time_offset=i * 0.05,
            offset_x=120.0 * math.sin(i * 0.25),
            offset_y=80.0 * math.cos(i * 0.18),
            scale=1.0 + 0.3 * math.sin(i * 0.2),
        )
        for i in range(80)
    ]
    capped = simplify_track_keyframes(
        dense_curve,
        pos_tolerance_px=1.0,
        scale_tolerance=0.01,
        max_keyframes=18,
    )
    assert len(capped) == 18
    assert capped[0].time_offset == pytest.approx(0.0)
    assert capped[-1].time_offset == pytest.approx(dense_curve[-1].time_offset)

    # 4) Relative anchor offset preservation for Clip and Callout (including Safeguard #2 clamping).
    path_samples = [
        TrackSample(timeline_time=0.0, canvas_x=400.0, canvas_y=360.0, box_w=40.0, box_h=40.0),
        TrackSample(timeline_time=1.0, canvas_x=640.0, canvas_y=360.0, box_w=40.0, box_h=40.0),
        TrackSample(timeline_time=2.0, canvas_x=880.0, canvas_y=360.0, box_w=200.0, box_h=200.0),
    ]
    # Callout placed 100px above the subject at anchor_time=1.0s (world offset_x=50, offset_y=-100).
    callout = CanvasCallout(
        id="cal-head",
        timeline_start=0.0,
        duration=2.0,
        offset_x=50.0,
        offset_y=-100.0,
        scale=1.0,
        opacity=0.85,
        attached_clip_id="some-parent",
    )
    apply_tracked_path_to_callout(
        callout,
        path_samples,
        anchor_time=1.0,
        track_scale=True,
        pos_tolerance_px=2.0,
        smooth_window=1,
    )
    assert callout.attached_clip_id is None  # Detached so world-space pins never double-offset
    proj = Project(callouts=[callout])
    st0 = evaluate_callout_state(callout, proj, 0.0)
    st1 = evaluate_callout_state(callout, proj, 1.0)
    st2 = evaluate_callout_state(callout, proj, 2.0)
    assert st0 is not None and st1 is not None and st2 is not None
    assert (st0.offset_x, st0.offset_y) == pytest.approx((-190.0, -100.0), abs=3.0)
    assert (st1.offset_x, st1.offset_y) == pytest.approx((50.0, -100.0), abs=3.0)
    assert (st2.offset_x, st2.offset_y) == pytest.approx((290.0, -100.0), abs=3.0)
    # Safeguard #2: 5x box width (25x area) clamps relative scale at <= 4.0x!
    assert st2.scale == pytest.approx(4.0, abs=0.05)

    # Zero-area boxes with track_scale=True must safely keep init_scale without division by zero.
    clip = Clip(
        source_path="overlay.png",
        timeline_start=0.0,
        duration=2.0,
        transform=Transform(scale=0.5, offset_x=15.0, offset_y=-35.0),
    )
    zero_area_samples = [
        TrackSample(timeline_time=0.0, canvas_x=300.0, canvas_y=300.0, box_w=0.0, box_h=0.0),
        TrackSample(timeline_time=2.0, canvas_x=500.0, canvas_y=340.0, box_w=0.0, box_h=0.0),
    ]
    apply_tracked_path_to_clip(clip, zero_area_samples, anchor_time=0.0, track_scale=True)
    assert evaluate_clip_transform(clip, 2.0).scale == pytest.approx(0.5)
    assert evaluate_clip_transform(clip, 2.0).offset_x == pytest.approx(215.0, abs=2.0)
    assert evaluate_clip_transform(clip, 2.0).offset_y == pytest.approx(5.0, abs=2.0)


def test_opencv_csrt_bidirectional_and_click_or_box_tracking_16x9(tmp_path: Path) -> None:
    assert probe_tracker_available() is True
    vid = _make_moving_square_clip(
        tmp_path / "diag_16x9.mp4",
        duration=2.0,
        width=640,
        height=360,
        fps=30,
        box_size=56,
        x0=90.0,
        y0=70.0,
        vx=200.0,
        vy=80.0,
    )
    info = probe_media(vid)
    clip = Clip(source_path=str(vid), timeline_start=0.0, duration=2.0)
    engine = OpenCvTrackerEngine(reverse_chunk_seconds=0.45)
    assert isinstance(engine, ObjectTrackerEngine)

    # Project canvas is 1280x720 (2x source pixels). Anchor at t=1.0s:
    # source top-left=(90+200*1, 70+80*1)=(290,150), center=(318,178) -> canvas=(636, 356)
    anchor_t = 1.0
    sel_click = TrackSelection(
        anchor_time=anchor_t,
        canvas_x=(290.0 + 28.0) * 2.0,
        canvas_y=(70.0 + 80.0 + 28.0) * 2.0,
    )
    progress_events: list[TrackProgress] = []
    samples = engine.track_clip(
        clip,
        sel_click,
        (1280, 720),
        media_info=info,
        bidirectional=True,
        sample_fps=15.0,
        on_progress=progress_events.append,
    )
    assert len(samples) >= 25
    # Safeguard #1: reverse_chunk_seconds=0.45 over ~1.0s reverse span triggers multiple bounded chunks.
    assert engine.last_reverse_chunk_count >= 2
    assert progress_events and progress_events[-1].fraction == pytest.approx(1.0)
    assert any(p.direction == "backward" for p in progress_events)

    # Check start (t=0.0s), anchor (t=1.0s), and end (t=2.0s) match ground truth closely.
    last_frame_t = 59.0 / 30.0
    for target_t in (0.0, 0.5, 1.0, 1.5, 2.0):
        nearest = min(samples, key=lambda s: abs(s.timeline_time - target_t))
        eff_t = min(nearest.timeline_time, last_frame_t)
        gt_cx = (90.0 + 200.0 * eff_t + 28.0) * 2.0
        gt_cy = (70.0 + 80.0 * eff_t + 28.0) * 2.0
        assert nearest.canvas_x == pytest.approx(gt_cx, abs=16.0)
        assert nearest.canvas_y == pytest.approx(gt_cy, abs=16.0)

    # Drag-box selection forward-only from t=0.2s
    sel_box = TrackSelection(
        anchor_time=0.2,
        canvas_x=(90.0 + 200.0 * 0.2 + 28.0) * 2.0,
        canvas_y=(70.0 + 80.0 * 0.2 + 28.0) * 2.0,
        canvas_box_w=112.0,
        canvas_box_h=112.0,
    )
    fwd_samples = engine.track_clip(
        clip,
        sel_box,
        (1280, 720),
        media_info=info,
        bidirectional=False,
        sample_fps=15.0,
    )
    assert engine.last_reverse_chunk_count == 0
    assert fwd_samples[0].timeline_time == pytest.approx(0.2)
    last_s = fwd_samples[-1]
    eff_last_t = min(last_s.timeline_time, last_frame_t)
    assert last_s.canvas_x == pytest.approx((90.0 + 200.0 * eff_last_t + 28.0) * 2.0, abs=16.0)
    assert last_s.canvas_y == pytest.approx((70.0 + 80.0 * eff_last_t + 28.0) * 2.0, abs=16.0)


def test_opencv_tracking_9x16_rotated_clip_lost_track_and_cancel(tmp_path: Path) -> None:
    # 640x360 raw rotated -90 deg -> upright 360x640 (9:16).
    # In raw (640x360), a box moving along +x corresponds to moving DOWN (+y) in upright -90 deg view!
    # Wait: np.rot90(..., k=3) (CCW 270 == CW 90 == FFmpeg -90):
    # (row_r, col_c) -> upright row = col_c, upright col = H_raw - 1 - row_r.
    vid_rot = _make_moving_square_clip(
        tmp_path / "rot_9x16.mp4",
        duration=1.5,
        width=640,
        height=360,
        fps=30,
        box_size=56,
        x0=120.0,
        y0=152.0,
        vx=220.0,
        vy=0.0,
        display_rotation=-90,
    )
    info = probe_media(vid_rot)
    assert (info.width, info.height) == (360, 640)
    assert info.rotation == 270

    # Upright 360x640 placed inside 720x1280 9:16 canvas (exact 2x scale):
    # At t=0: raw center (148, 180) -> upright (180, 148) -> canvas (360, 296).
    # At t=1.5: raw center (478, 180) -> upright (180, 478) -> canvas (360, 956).
    clip = Clip(source_path=str(vid_rot), timeline_start=0.0, duration=1.5)
    engine = OpenCvTrackerEngine()
    samples = engine.track_clip(
        clip,
        TrackSelection(
            anchor_time=0.0,
            canvas_x=360.0,
            canvas_y=296.0,
            canvas_box_w=112.0,
            canvas_box_h=112.0,
        ),
        (720, 1280),
        media_info=info,
        bidirectional=False,
        sample_fps=15.0,
    )
    assert samples[0].canvas_x == pytest.approx(360.0, abs=10.0)
    assert samples[0].canvas_y == pytest.approx(296.0, abs=10.0)
    assert samples[-1].canvas_x == pytest.approx(360.0, abs=24.0)
    assert samples[-1].canvas_y == pytest.approx(956.0, abs=24.0)

    # Cancel event terminates tracking cleanly with TrackingCancelledError
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(TrackingCancelledError):
        engine.track_clip(
            clip,
            TrackSelection(anchor_time=0.0, canvas_x=360.0, canvas_y=296.0),
            (720, 1280),
            media_info=info,
            cancel_event=cancel_ev,
        )

    # Lost-track graceful stop: target moves rapidly off the right edge -> stops cleanly instead of jumping to (0, 0).
    exit_vid = _make_moving_square_clip(
        tmp_path / "exit_right.mp4",
        duration=1.5,
        width=640,
        height=360,
        fps=30,
        box_size=48,
        x0=420.0,
        y0=156.0,
        vx=350.0,
        vy=0.0,
    )
    exit_info = probe_media(exit_vid)
    exit_samples = engine.track_clip(
        Clip(source_path=str(exit_vid), timeline_start=0.0, duration=1.5),
        TrackSelection(
            anchor_time=0.0,
            canvas_x=(420.0 + 24.0) * 2.0,
            canvas_y=(156.0 + 24.0) * 2.0,
            canvas_box_w=96.0,
            canvas_box_h=96.0,
        ),
        (1280, 720),
        media_info=exit_info,
        bidirectional=False,
        sample_fps=15.0,
    )
    assert len(exit_samples) >= 2
    assert all(s.canvas_x > 700.0 for s in exit_samples)
