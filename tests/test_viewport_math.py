"""Unit tests for pure-Python preview viewport coordinate mapping, hit-testing, and center-snap."""

from __future__ import annotations

import pytest

from layercut.core.models import (
    CanvasCallout,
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
    canvas_delta_to_callout_local_offset,
    canvas_to_widget,
    compute_callout_canvas_rect,
    compute_canvas_viewport,
    compute_clip_widget_rect,
    compute_corner_scale,
    hit_test_callouts,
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


def test_hit_test_callouts_top_down_and_attached_local_delta() -> None:
    clip = Clip(
        id="v1",
        source_path="v1.mp4",
        timeline_start=0.0,
        duration=4.0,
        transform=Transform(scale=0.5, offset_x=100.0, offset_y=-40.0),
    )
    c_bottom = CanvasCallout(
        id="c1",
        timeline_start=0.0,
        duration=3.0,
        offset_x=0.0,
        offset_y=0.0,
        scale=1.0,
    )
    c_top = CanvasCallout(
        id="c2",
        timeline_start=0.0,
        duration=3.0,
        offset_x=0.0,
        offset_y=0.0,
        scale=1.0,
        attached_clip_id="v1",
    )
    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[clip])],
        callouts=[c_bottom, c_top],
    )
    sizes = {"c1": (180, 60), "c2": (180, 60)}

    # c_bottom sits at canvas center (640, 360)
    rect_c1 = compute_callout_canvas_rect(180, 60, 1280, 720, Transform())
    assert rect_c1.center_x == pytest.approx(640.0)
    assert rect_c1.center_y == pytest.approx(360.0)
    assert rect_c1.width == pytest.approx(180.0)

    hit_center = hit_test_callouts(640.0, 360.0, project, 1.0, sizes)
    assert hit_center is not None and hit_center[0].id == "c1"

    # c_top rides with clip center (640+100, 360-40) = (740, 320)
    hit_attached = hit_test_callouts(740.0, 320.0, project, 1.0, sizes)
    assert hit_attached is not None and hit_attached[0].id == "c2"

    # Moving a callout +30px in canvas space when attached clip scale=0.5 adds +60px to local offset
    nx, ny = canvas_delta_to_callout_local_offset(10.0, -5.0, 30.0, -15.0, 0.5)
    assert nx == pytest.approx(70.0)
    assert ny == pytest.approx(-35.0)


def test_rotated_hit_testing_handles_and_unwrapped_drag() -> None:
    from layercut.preview.viewport_math import (
        ROTATION_HANDLE_STEM_PX,
        compute_clip_canvas_rect,
        compute_rotation_handle_points,
        hit_test_rotation_handle,
        snap_rotation_deg,
        unwrap_rotation_delta_deg,
    )

    # Wide clip (scale=0.5 -> 640x360) rotated 90 deg -> becomes tall 360x640 around (640, 360)
    clip = Clip(
        id="c-rot",
        source_path="rot.mp4",
        timeline_start=0.0,
        duration=3.0,
        transform=Transform(scale=0.5, offset_x=0.0, offset_y=0.0, rotation_deg=90.0),
    )
    callout = CanvasCallout(
        id="co-rot",
        timeline_start=0.0,
        duration=3.0,
        offset_x=0.0,
        offset_y=0.0,
        scale=1.0,
        rotation_deg=45.0,
    )
    proj = Project(
        resolution=ResolutionPreset.HD_720P,
        tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[clip])],
        callouts=[callout],
    )
    # Point (640 + 300, 360) was inside unrotated wide 640x360, outside tall 360x640!
    assert hit_test_layers(940.0, 360.0, proj, 1.0, {"rot.mp4": (1280, 720)}) is None
    # Point (640, 360 + 250) was outside unrotated 640x360 (|y-360|<=180), inside rotated 90 deg!
    hit_layer = hit_test_layers(640.0, 610.0, proj, 1.0, {"rot.mp4": (1280, 720)})
    assert hit_layer is not None and hit_layer[1].id == "c-rot"

    # Rotated 45 deg callout (200x60) hits along its 45 deg diagonal
    assert hit_test_callouts(640.0 + 50.0, 360.0 + 50.0, proj, 1.0, {"co-rot": (200, 60)}) is not None
    assert hit_test_callouts(640.0 + 80.0, 360.0, proj, 1.0, {"co-rot": (200, 60)}) is None

    # Rotation handle sits ROTATION_HANDLE_STEM_PX above rotated top-center
    rect = compute_clip_canvas_rect(1280, 720, 1280, 720, clip.transform)
    top_c, rot_h = compute_rotation_handle_points(rect, 90.0, stem_px=ROTATION_HANDLE_STEM_PX)
    # Rotated +90 deg top-center goes right (+180px from center 640 -> 820) + 28px right = 848
    assert top_c[0] == pytest.approx(640.0 + 180.0)
    assert rot_h[0] == pytest.approx(640.0 + 180.0 + ROTATION_HANDLE_STEM_PX)
    assert hit_test_rotation_handle(rot_h[0], rot_h[1], rect, 90.0) is True

    # Corner handle hit-testing tracks rotated corner
    tr_hit = hit_test_corner_handle(640.0 + 180.0, 360.0 + 320.0, rect, rotation_deg=90.0)
    assert tr_hit is CornerHandle.TOP_RIGHT

    # Unwrapped multi-turn delta crosses 180 -> -179 cleanly as +1 deg
    assert unwrap_rotation_delta_deg(179.0, -179.0) == pytest.approx(2.0)
    assert unwrap_rotation_delta_deg(-179.0, 179.0) == pytest.approx(-2.0)
    assert snap_rotation_deg(37.0, step_deg=15.0, snap=True) == pytest.approx(30.0)

    # Attached drag delta with 90 deg parent clip rotation
    lx, ly = canvas_delta_to_callout_local_offset(0.0, 0.0, 0.0, 100.0, 0.5, 90.0)
    assert lx == pytest.approx(200.0, abs=1e-4)
    assert ly == pytest.approx(0.0, abs=1e-4)


def test_visible_rotation_handle_adaptive_corners_and_alpha_hit_test() -> None:
    from layercut.preview.viewport_math import (
        ROTATION_HANDLE_STEM_PX,
        ViewportRect,
        compute_adaptive_corner_hit_radius,
        compute_visible_rotation_handle_points,
        hit_test_rotation_handle,
    )

    ww, wh = 694.0, 274.0
    # 1. Full-frame 100% clip & 85% demo V2 clip & zoomed 150% clip -> handle always inside visible widget!
    for sc_w, sc_h, top_y in ((487.1, 274.0, 0.0), (414.0, 232.9, 20.55), (730.0, 411.0, -68.5)):
        rect = ViewportRect(x=(ww - sc_w) * 0.5, y=top_y, width=sc_w, height=sc_h)
        for ang in (0.0, 45.0, 90.0, 180.0):
            _anchor, (hx, hy) = compute_visible_rotation_handle_points(
                rect, ang, ww, wh, stem_px=ROTATION_HANDLE_STEM_PX
            )
            assert 12.0 <= hx <= ww - 12.0
            assert 12.0 <= hy <= wh - 12.0
            assert hit_test_rotation_handle(
                hx, hy, rect, ang, widget_size=(ww, wh)
            ) is True

    # 2. Small text near top edge flips handle below box cleanly
    top_text_rect = ViewportRect(x=300.0, y=6.0, width=94.0, height=22.0)
    anchor_t, (thx, thy) = compute_visible_rotation_handle_points(top_text_rect, 0.0, ww, wh)
    assert anchor_t[1] == pytest.approx(28.0)
    assert thy > 28.0 and thy <= wh - 12.0

    # 3. Adaptive corner radius leaves >55% center grab area on compact callouts
    assert compute_adaptive_corner_hit_radius(top_text_rect) == pytest.approx(22.0 * 0.22)
    assert compute_adaptive_corner_hit_radius(ViewportRect(0.0, 0.0, 300.0, 200.0)) == pytest.approx(9.0)

    # 4. Transparent pixel sampler on V2 passes clicks through to V1
    c1 = Clip(id="v1", source_path="v1.mp4", timeline_start=0.0, duration=3.0)
    c2 = Clip(id="v2", source_path="v2.mp4", timeline_start=0.0, duration=3.0)
    proj = Project(
        resolution=ResolutionPreset.HD_720P,
        tracks=[
            Track(name="V1", kind=TrackKind.VIDEO, clips=[c1]),
            Track(name="V2", kind=TrackKind.VIDEO, clips=[c2]),
        ],
    )
    dims = {"v1.mp4": (1280, 720), "v2.mp4": (1280, 720)}
    # Simulate V2 transparent at left half (u < 0.4), opaque at center (u >= 0.4)
    def _sampler(clip_id: str, u: float, _v: float) -> float:
        if clip_id == "v2":
            return 0.0 if u < 0.4 else 1.0
        return 1.0

    hit_left = hit_test_layers(200.0, 360.0, proj, 1.0, dims, alpha_sampler=_sampler)
    assert hit_left is not None and hit_left[1].id == "v1"
    hit_mid = hit_test_layers(640.0, 360.0, proj, 1.0, dims, alpha_sampler=_sampler)
    assert hit_mid is not None and hit_mid[1].id == "v2"
