"""Unit tests for pure-Python preview viewport coordinate mapping, hit-testing, and center-snap."""

from __future__ import annotations

import pytest

from layercut.core.models import (
    Clip,
    Project,
    ResolutionPreset,
    Track,
    TrackKind,
    Transform,
    TransformKeyframe,
)
from layercut.preview.viewport_math import (
    CornerHandle,
    canvas_to_widget,
    compute_canvas_viewport,
    compute_clip_widget_rect,
    compute_corner_scale,
    hit_test_corner_handle,
    hit_test_layers,
    snap_offset_to_center,
    widget_to_canvas,
)


@pytest.mark.parametrize(
    ("widget_size", "canvas_size"),
    [
        ((800.0, 300.0), (1280, 720)),   # 16:9 pillarboxed in wide widget
        ((400.0, 600.0), (1920, 1080)),  # 16:9 letterboxed in tall widget
        ((800.0, 450.0), (720, 1280)),   # 9:16 pillarboxed in 16:9 widget
        ((300.0, 800.0), (1080, 1920)),  # 9:16 letterboxed in ultra-tall widget
    ],
)
def test_widget_canvas_coordinate_round_trips_16x9_and_9x16(
    widget_size: tuple[float, float],
    canvas_size: tuple[int, int],
) -> None:
    ww, wh = widget_size
    cw, ch = canvas_size
    vp = compute_canvas_viewport(ww, wh, cw, ch)
    assert vp.width > 0.0 and vp.height > 0.0
    assert vp.width / vp.height == pytest.approx(cw / ch, rel=1e-4)

    for cx, cy in ((0.0, 0.0), (cw * 0.5, ch * 0.5), (cw * 0.25, ch * 0.75), (float(cw), float(ch))):
        wx, wy = canvas_to_widget(cx, cy, ww, wh, cw, ch)
        rx, ry = widget_to_canvas(wx, wy, ww, wh, cw, ch)
        assert rx == pytest.approx(cx, abs=1e-5)
        assert ry == pytest.approx(cy, abs=1e-5)


def test_hit_test_layers_top_down_v4_to_v1_and_keyframes() -> None:
    v1_clip = Clip(id="v1", source_path="v1.mp4", timeline_start=0.0, duration=4.0)
    v2_clip = Clip(
        id="v2",
        source_path="v2.mp4",
        timeline_start=0.0,
        duration=4.0,
        keyframes=[
            TransformKeyframe(time_offset=0.0, offset_x=-300.0, offset_y=0.0, scale=0.25),
            TransformKeyframe(time_offset=2.0, offset_x=300.0, offset_y=0.0, scale=0.25),
        ],
    )
    v3_hidden = Clip(id="v3", source_path="v3.mp4", timeline_start=0.0, duration=4.0)
    v4_zero_opacity = Clip(
        id="v4", source_path="v4.mp4", timeline_start=0.0, duration=4.0, opacity=0.0
    )

    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(name="V1", kind=TrackKind.VIDEO, visible=True, clips=[v1_clip]),
            Track(name="V2", kind=TrackKind.VIDEO, visible=True, clips=[v2_clip]),
            Track(name="V3", kind=TrackKind.VIDEO, visible=False, clips=[v3_hidden]),
            Track(name="V4", kind=TrackKind.VIDEO, visible=True, clips=[v4_zero_opacity]),
        ],
    )
    dims = {"v1.mp4": (1280, 720), "v2.mp4": (1280, 720), "v3.mp4": (1280, 720), "v4.mp4": (1280, 720)}

    # At t=0.0s, V2 is centered at (640-300, 360) = (340, 360); V3 is hidden and V4 has opacity=0.
    hit_left = hit_test_layers(340.0, 360.0, project, 0.0, dims)
    assert hit_left is not None and hit_left[1].id == "v2"

    # Canvas center (640, 360) at t=0.0s misses V2 and falls through to V1.
    hit_center_t0 = hit_test_layers(640.0, 360.0, project, 0.0, dims)
    assert hit_center_t0 is not None and hit_center_t0[1].id == "v1"

    # At t=2.0s, V2 has moved to (640+300, 360) = (940, 360).
    hit_right_t2 = hit_test_layers(940.0, 360.0, project, 2.0, dims)
    assert hit_right_t2 is not None and hit_right_t2[1].id == "v2"


def test_corner_handle_hit_test_proportional_scale_and_center_snap() -> None:
    rect = compute_clip_widget_rect(
        1280,
        720,
        widget_w=800.0,
        widget_h=450.0,
        canvas_w=1280,
        canvas_h=720,
        transform=Transform(scale=0.5, offset_x=0.0, offset_y=0.0),
    )
    # 50% centered in 800x450 -> [200, 112.5] .. [600, 337.5]
    assert hit_test_corner_handle(202.0, 114.0, rect) is CornerHandle.TOP_LEFT
    assert hit_test_corner_handle(598.0, 114.0, rect) is CornerHandle.TOP_RIGHT
    assert hit_test_corner_handle(202.0, 335.0, rect) is CornerHandle.BOTTOM_LEFT
    assert hit_test_corner_handle(598.0, 335.0, rect) is CornerHandle.BOTTOM_RIGHT
    assert hit_test_corner_handle(400.0, 225.0, rect) is None

    # Dragging corner twice as far from center doubles scale proportionally.
    doubled = compute_corner_scale(
        cx=840.0,
        cy=460.0,
        start_cx=740.0,
        start_cy=410.0,
        center_cx=640.0,
        center_cy=360.0,
        start_scale=0.5,
    )
    assert doubled == pytest.approx(1.0)

    sx, sy, ax, ay = snap_offset_to_center(6.5, -14.0, threshold_px=10.0, disable_snap=False)
    assert sx == 0.0 and ax is True
    assert sy == pytest.approx(-14.0) and ay is False

    # Alt bypasses center snapping.
    bx, by, bax, bay = snap_offset_to_center(6.5, -4.0, threshold_px=10.0, disable_snap=True)
    assert bx == pytest.approx(6.5) and by == pytest.approx(-4.0)
    assert bax is False and bay is False
