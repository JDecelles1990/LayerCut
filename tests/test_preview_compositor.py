"""Unit tests for BlendMode/Transform preview compositor, PyAV proxy decode, and GLSL parity."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from layercut.core.editing import split_clip_at_playhead
from layercut.core.media_probe import probe_media
from layercut.core.models import (
    BlendMode,
    Clip,
    ColorGrade,
    CutoutEffect,
    Project,
    ResolutionPreset,
    Track,
    TrackKind,
    Transform,
    VideoFx,
)
from layercut.paths import find_ffmpeg, subprocess_creationflags
from layercut.preview.compositor import (
    BLEND_MODE_GLSL_IDS,
    LayerFrame,
    blend_rgb_numpy,
    composite_layers_cpu,
    compute_preview_render_size,
)
from layercut.preview.gl_preview import GLCompositorRenderer, opengl_33_surface_format
from layercut.preview.proxy_decoder import ProxyDecoder, compute_proxy_dimensions
from layercut.render.exporter import export_project


def _solid_rgba(w: int, h: int, rgba: tuple[int, int, int, int]) -> np.ndarray:
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[..., 0] = rgba[0]
    arr[..., 1] = rgba[1]
    arr[..., 2] = rgba[2]
    arr[..., 3] = rgba[3]
    return arr


def _asymmetric_quadrant_rgba(w: int = 120, h: int = 80) -> np.ndarray:
    """Create a 4-quadrant asymmetric image: TL=Red, TR=Green, BL=Blue, BR=Yellow."""
    arr = np.empty((h, w, 4), dtype=np.uint8)
    hy, hx = h // 2, w // 2
    arr[:hy, :hx] = [220, 40, 40, 255]
    arr[:hy, hx:] = [40, 220, 60, 255]
    arr[hy:, :hx] = [40, 80, 230, 255]
    arr[hy:, hx:] = [230, 220, 40, 255]
    return arr


def test_blend_mode_glsl_ids_cover_all_enum_members() -> None:
    assert set(BLEND_MODE_GLSL_IDS.keys()) == set(BlendMode)
    assert len(set(BLEND_MODE_GLSL_IDS.values())) == len(BlendMode)


@pytest.mark.parametrize("mode", list(BlendMode))
def test_cpu_compositor_matches_all_eight_blend_formulas(mode: BlendMode) -> None:
    base_rgb = (200, 100, 60)
    top_rgb = (60, 180, 210)
    opacity = 0.7

    base = _solid_rgba(32, 32, (*base_rgb, 255))
    top = _solid_rgba(32, 32, (*top_rgb, 255))

    out = composite_layers_cpu(
        [
            LayerFrame(rgba=base, blend_mode=BlendMode.NORMAL, opacity=1.0),
            LayerFrame(rgba=top, blend_mode=mode, opacity=opacity),
        ],
        canvas_size=(1280, 720),
        render_size=(32, 32),
    )

    b = np.array(base_rgb, dtype=np.float32) / 255.0
    t = np.array(top_rgb, dtype=np.float32) / 255.0
    blended = np.clip(blend_rgb_numpy(b, t, mode), 0.0, 1.0)
    expected = ((1.0 - opacity) * b + opacity * blended) * 255.0
    np.testing.assert_allclose(out[16, 16, :3], expected, atol=1.5)
    assert out[16, 16, 3] == 255


def test_cpu_compositor_aspect_fit_and_downward_offset_y() -> None:
    # 100x200 portrait layer at scale=1.0 on 1280x720 canvas fits height=720 -> width=360.
    portrait = _solid_rgba(100, 200, (255, 255, 255, 255))
    out_fit = composite_layers_cpu(
        [LayerFrame(rgba=portrait, transform=Transform(scale=1.0, offset_x=0.0, offset_y=0.0))],
        canvas_size=(1280, 720),
        render_size=(640, 360),
    )
    # Center is white, left/right letterbox margins are black.
    assert out_fit[180, 320, :3].tolist() == [255, 255, 255]
    assert out_fit[180, 50, :3].tolist() == [0, 0, 0]
    assert out_fit[180, 590, :3].tolist() == [0, 0, 0]

    # Positive offset_y moves downward (+Y down) and positive offset_x moves right.
    square = _solid_rgba(100, 100, (0, 200, 255, 255))
    out_shifted = composite_layers_cpu(
        [
            LayerFrame(
                rgba=square,
                transform=Transform(scale=0.25, offset_x=150.0, offset_y=120.0),
            )
        ],
        canvas_size=(1280, 720),
        render_size=(1280, 720),
    )
    # Canvas center (x=640, y=360) should be black; shifted center (x=790, y=480) is cyan.
    assert out_shifted[360, 640, :3].tolist() == [0, 0, 0]
    assert out_shifted[480, 790, :3].tolist() == [0, 200, 255]
    # Opposite upward offset (y=240) must remain black.
    assert out_shifted[240, 790, :3].tolist() == [0, 0, 0]


@pytest.mark.parametrize(
    ("blend_mode", "opacity"),
    [
        (BlendMode.NORMAL, 1.0),
        (BlendMode.SCREEN, 0.8),
        (BlendMode.OVERLAY, 0.75),
    ],
)
def test_glsl_330_fbo_matches_cpu_compositor_with_asymmetric_quadrants_and_offset_y(
    blend_mode: BlendMode,
    opacity: float,
) -> None:
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())
    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    ctx = QOpenGLContext()
    ctx.setFormat(opengl_33_surface_format())
    if not ctx.create():
        pytest.skip("OpenGL 3.3 Core context unavailable in this environment")

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        surface.destroy()
        pytest.skip("Could not make offscreen OpenGL 3.3 Core context current")

    renderer = GLCompositorRenderer()
    try:
        if not renderer.initialize():
            pytest.skip("OpenGL 3.3 shader compilation unavailable")

        base_layer = LayerFrame(
            rgba=_solid_rgba(320, 180, (90, 110, 140, 255)),
            blend_mode=BlendMode.NORMAL,
            opacity=1.0,
        )
        top_layer = LayerFrame(
            rgba=_asymmetric_quadrant_rgba(160, 120),
            blend_mode=blend_mode,
            opacity=opacity,
            transform=Transform(scale=0.5, offset_x=60.0, offset_y=50.0),
        )
        layers = [base_layer, top_layer]
        canvas_size = (1280, 720)
        render_size = (960, 540)

        fbo = renderer.render_to_fbo(layers, canvas_size, render_size=render_size)
        assert fbo is not None
        gl_rgba = renderer.readback_rgba(fbo)
        cpu_rgba = composite_layers_cpu(layers, canvas_size, render_size=render_size)

        assert gl_rgba.shape == cpu_rgba.shape == (540, 960, 4)

        # In 960x540 (0.75x of 1280x720), top layer (160x120 aspect 4:3, scale=0.5 -> height 270*0.75?
        # Wait: target_h = 720*0.5 = 360 -> 480x360 on 1280x720 -> center=(640+60, 360+50)=(700, 410).
        # Scaled to 960x540 (x0.75): center=(525, 307.5), half-size=(180, 135).
        # Sample safely inside each of the 4 quadrants:
        quadrant_points = {
            "TL": (240, 435),
            "TR": (240, 615),
            "BL": (375, 435),
            "BR": (375, 615),
        }
        for name, (py, px) in quadrant_points.items():
            np.testing.assert_allclose(
                gl_rgba[py, px, :3].astype(np.float32),
                cpu_rgba[py, px, :3].astype(np.float32),
                atol=3.0,
                err_msg=f"Mismatch in quadrant {name} for {blend_mode.value}",
            )

        # Explicitly verify quadrant color asymmetry (TL red-dominant, TR green-dominant, BL blue-dominant)
        # and confirm upward mirrored spot above center is purely the base color.
        assert gl_rgba[240, 435, 0] > gl_rgba[240, 435, 1] and gl_rgba[240, 435, 0] > gl_rgba[240, 435, 2]
        assert gl_rgba[240, 615, 1] > gl_rgba[240, 615, 0] and gl_rgba[240, 615, 1] > gl_rgba[240, 615, 2]
        assert gl_rgba[375, 435, 2] > gl_rgba[375, 435, 0] and gl_rgba[375, 435, 2] > gl_rgba[375, 435, 1]
        np.testing.assert_allclose(gl_rgba[100, 525, :3], [90, 110, 140], atol=2)

        # Confirm overall image parity across all pixels (excluding 1px bilinear boundary rounding).
        mean_abs_err = float(
            np.abs(gl_rgba[..., :3].astype(np.float32) - cpu_rgba[..., :3].astype(np.float32)).mean()
        )
        assert mean_abs_err < 1.5
    finally:
        renderer.cleanup()
        ctx.doneCurrent()
        surface.destroy()


def test_glsl_330_all_eight_blend_modes_match_cpu_and_produce_distinct_outputs() -> None:
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())
    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    ctx = QOpenGLContext()
    ctx.setFormat(opengl_33_surface_format())
    if not ctx.create():
        pytest.skip("OpenGL 3.3 Core context unavailable in this environment")

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        surface.destroy()
        pytest.skip("Could not make offscreen OpenGL 3.3 Core context current")

    renderer = GLCompositorRenderer()
    try:
        if not renderer.initialize():
            pytest.skip("OpenGL 3.3 shader compilation unavailable")

        base_layer = LayerFrame(
            rgba=_solid_rgba(64, 64, (180, 90, 60, 255)),
            blend_mode=BlendMode.NORMAL,
            opacity=1.0,
        )
        canvas_size = (128, 128)
        render_size = (64, 64)
        gl_outputs: dict[BlendMode, np.ndarray] = {}

        for mode in BlendMode:
            top_layer = LayerFrame(
                rgba=_solid_rgba(64, 64, (60, 160, 210, 255)),
                blend_mode=mode,
                opacity=0.8,
            )
            fbo = renderer.render_to_fbo(
                [base_layer, top_layer],
                canvas_size,
                render_size=render_size,
            )
            assert fbo is not None
            gl_rgba = renderer.readback_rgba(fbo)
            cpu_rgba = composite_layers_cpu(
                [base_layer, top_layer],
                canvas_size,
                render_size=render_size,
            )
            np.testing.assert_allclose(
                gl_rgba[32, 32, :3].astype(np.float32),
                cpu_rgba[32, 32, :3].astype(np.float32),
                atol=2.0,
                err_msg=f"GLSL vs CPU mismatch for BlendMode.{mode.name}",
            )
            gl_outputs[mode] = gl_rgba[32, 32, :3].astype(np.int32)

        distinct_modes = [
            BlendMode.NORMAL,
            BlendMode.MULTIPLY,
            BlendMode.SCREEN,
            BlendMode.OVERLAY,
            BlendMode.ADD,
            BlendMode.DIFFERENCE,
        ]
        for i, mode_a in enumerate(distinct_modes):
            for mode_b in distinct_modes[i + 1 :]:
                max_diff = int(np.abs(gl_outputs[mode_a] - gl_outputs[mode_b]).max())
                assert max_diff >= 10, (
                    f"Expected distinct GLSL outputs for {mode_a.value} vs {mode_b.value}, "
                    f"got {gl_outputs[mode_a].tolist()} vs {gl_outputs[mode_b].tolist()}"
                )
    finally:
        renderer.cleanup()
        ctx.doneCurrent()
        surface.destroy()


def test_proxy_decoder_video_and_still_image_540p_rgba(
    make_color_clip,
    make_png_image,
    tmp_path,
) -> None:
    mp4_path = make_color_clip("hd_clip.mp4", "#CC4422", duration=1.5, width=1280, height=720)
    png_path = make_png_image("still_hd.png", "#22CC88", width=1920, height=1080)

    decoder = ProxyDecoder(max_height=540, use_disk_cache=True, proxy_cache_dir=tmp_path / "proxies")
    try:
        vid_rgba = decoder.decode_frame(mp4_path, 0.5, is_image=False)
        assert vid_rgba is not None
        assert vid_rgba.shape == (540, 960, 4)
        assert vid_rgba.dtype == np.uint8
        assert vid_rgba[270, 480, 0] > 180

        still_rgba = decoder.decode_frame(png_path, 0.0, is_image=True)
        assert still_rgba is not None
        assert still_rgba.shape == (540, 960, 4)
        assert still_rgba[270, 480, 1] > 180

        project = Project(
            resolution=ResolutionPreset.HD_720P,
            fps=30,
            tracks=[
                Track(
                    name="V1",
                    kind=TrackKind.VIDEO,
                    visible=True,
                    clips=[Clip(source_path=str(mp4_path), timeline_start=0.0, duration=1.5)],
                ),
                Track(
                    name="V2",
                    kind=TrackKind.VIDEO,
                    visible=False,
                    clips=[Clip(source_path=str(png_path), timeline_start=0.0, duration=1.5)],
                ),
            ],
        )
        layers = decoder.decode_project_layers(project, 0.5)
        assert len(layers) == 1
    finally:
        decoder.close()


def test_dynamic_preview_render_size_and_proxy_portrait_dimensions() -> None:
    assert compute_preview_render_size((1280, 720)) == (960, 540)
    assert compute_preview_render_size((1920, 1080)) == (960, 540)
    assert compute_preview_render_size((720, 1280)) == (540, 960)
    assert compute_preview_render_size((1080, 1920)) == (540, 960)

    assert compute_proxy_dimensions(1920, 1080, 540) == (960, 540)
    assert compute_proxy_dimensions(1080, 1920, 540) == (540, 960)


@pytest.mark.parametrize(
    ("blend_mode", "opacity"),
    [
        (BlendMode.NORMAL, 1.0),
        (BlendMode.SCREEN, 0.8),
        (BlendMode.OVERLAY, 0.75),
    ],
)
def test_glsl_330_9x16_vertical_parity_with_asymmetric_quadrants_and_offset_y(
    blend_mode: BlendMode,
    opacity: float,
) -> None:
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())
    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    ctx = QOpenGLContext()
    ctx.setFormat(opengl_33_surface_format())
    if not ctx.create():
        pytest.skip("OpenGL 3.3 Core context unavailable in this environment")

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        surface.destroy()
        pytest.skip("Could not make offscreen OpenGL 3.3 Core context current")

    renderer = GLCompositorRenderer()
    try:
        if not renderer.initialize():
            pytest.skip("OpenGL 3.3 shader compilation unavailable")

        base_layer = LayerFrame(
            rgba=_solid_rgba(180, 320, (90, 110, 140, 255)),
            blend_mode=BlendMode.NORMAL,
            opacity=1.0,
        )
        top_layer = LayerFrame(
            rgba=_asymmetric_quadrant_rgba(160, 120),
            blend_mode=blend_mode,
            opacity=opacity,
            transform=Transform(scale=0.5, offset_x=40.0, offset_y=80.0),
        )
        layers = [base_layer, top_layer]
        canvas_size = (720, 1280)
        render_size = compute_preview_render_size(canvas_size)
        assert render_size == (540, 960)

        fbo = renderer.render_to_fbo(layers, canvas_size, render_size=render_size)
        assert fbo is not None
        gl_rgba = renderer.readback_rgba(fbo)
        cpu_rgba = composite_layers_cpu(layers, canvas_size, render_size=render_size)
        assert gl_rgba.shape == cpu_rgba.shape == (960, 540, 4)

        quadrant_points = {
            "TL": (490, 230),
            "TR": (490, 370),
            "BL": (590, 230),
            "BR": (590, 370),
        }
        for name, (py, px) in quadrant_points.items():
            np.testing.assert_allclose(
                gl_rgba[py, px, :3].astype(np.float32),
                cpu_rgba[py, px, :3].astype(np.float32),
                atol=3.0,
                err_msg=f"9:16 mismatch in quadrant {name} for {blend_mode.value}",
            )

        assert gl_rgba[490, 230, 0] > gl_rgba[490, 230, 1] and gl_rgba[490, 230, 0] > gl_rgba[490, 230, 2]
        assert gl_rgba[490, 370, 1] > gl_rgba[490, 370, 0] and gl_rgba[490, 370, 1] > gl_rgba[490, 370, 2]
        assert gl_rgba[590, 230, 2] > gl_rgba[590, 230, 0] and gl_rgba[590, 230, 2] > gl_rgba[590, 230, 1]
        np.testing.assert_allclose(gl_rgba[300, 300, :3], [90, 110, 140], atol=2)

        mean_abs_err = float(
            np.abs(gl_rgba[..., :3].astype(np.float32) - cpu_rgba[..., :3].astype(np.float32)).mean()
        )
        assert mean_abs_err < 1.5
    finally:
        renderer.cleanup()
        ctx.doneCurrent()
        surface.destroy()


def test_glsl_330_runtime_fbo_resize_between_16x9_and_9x16() -> None:
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())
    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    ctx = QOpenGLContext()
    ctx.setFormat(opengl_33_surface_format())
    if not ctx.create():
        pytest.skip("OpenGL 3.3 Core context unavailable in this environment")

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        surface.destroy()
        pytest.skip("Could not make offscreen OpenGL 3.3 Core context current")

    renderer = GLCompositorRenderer()
    try:
        if not renderer.initialize():
            pytest.skip("OpenGL 3.3 shader compilation unavailable")

        layers = [
            LayerFrame(
                rgba=_asymmetric_quadrant_rgba(160, 120),
                blend_mode=BlendMode.NORMAL,
                opacity=1.0,
            )
        ]

        for canvas_size, expected_shape in (
            ((1280, 720), (540, 960, 4)),
            ((720, 1280), (960, 540, 4)),
            ((1280, 720), (540, 960, 4)),
        ):
            render_size = compute_preview_render_size(canvas_size)
            fbo = renderer.render_to_fbo(layers, canvas_size, render_size=render_size)
            assert fbo is not None
            gl_rgba = renderer.readback_rgba(fbo)
            cpu_rgba = composite_layers_cpu(layers, canvas_size, render_size=render_size)
            assert gl_rgba.shape == cpu_rgba.shape == expected_shape
            mean_abs_err = float(
                np.abs(gl_rgba[..., :3].astype(np.float32) - cpu_rgba[..., :3].astype(np.float32)).mean()
            )
            assert mean_abs_err < 1.5
    finally:
        renderer.cleanup()
        ctx.doneCurrent()
        surface.destroy()


@pytest.mark.parametrize("display_rot_deg", [-90, 90])
def test_rotated_phone_clip_displaymatrix_probe_and_proxy_decoder_match_ffmpeg_export(
    display_rot_deg: int,
    tmp_path: Path,
) -> None:
    ffmpeg = find_ffmpeg()
    src_mp4 = tmp_path / f"raw_{display_rot_deg}.mp4"
    rot_mp4 = tmp_path / f"phone_{display_rot_deg}.mp4"

    # Generate an asymmetric 4-quadrant 320x180 video, then tag it with displaymatrix rotation.
    subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=30:d=0.6,"
            "drawbox=x=0:y=0:w=160:h=90:color=red@1:t=fill,"
            "drawbox=x=160:y=0:w=160:h=90:color=green@1:t=fill,"
            "drawbox=x=0:y=90:w=160:h=90:color=blue@1:t=fill,"
            "drawbox=x=160:y=90:w=160:h=90:color=yellow@1:t=fill",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
        creationflags=subprocess_creationflags(),
    )
    subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-display_rotation:v:0",
            str(display_rot_deg),
            "-i",
            str(src_mp4),
            "-c",
            "copy",
            str(rot_mp4),
        ],
        check=True,
        capture_output=True,
        creationflags=subprocess_creationflags(),
    )

    info = probe_media(rot_mp4)
    assert info.width == 180
    assert info.height == 320
    assert info.rotation == (display_rot_deg % 360)

    # Export on a 720x1280 9:16 portrait canvas and compare ProxyDecoder + CPU compositor vs export.
    project = Project(
        resolution=ResolutionPreset.HD_720P_9X16,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(source_path=str(rot_mp4), timeline_start=0.0, duration=0.5)],
            )
        ],
    )
    exported_mp4 = tmp_path / f"exported_{display_rot_deg}.mp4"
    export_project(project, exported_mp4, prefer_nvenc=False)

    exp_info = probe_media(exported_mp4)
    assert (exp_info.width, exp_info.height) == (720, 1280)

    import av

    with av.open(str(exported_mp4)) as container:
        exp_frame = next(container.decode(container.streams.video[0]))
        exp_rgb = exp_frame.to_ndarray(format="rgb24").astype(np.float32)

    decoder = ProxyDecoder(max_height=540, use_disk_cache=False)
    try:
        # Both standalone decode_frame and catalog-aware decode_project_layers must output upright (H=320, W=180).
        decoded_rgba = decoder.decode_frame(rot_mp4, 0.25, is_image=False)
        assert decoded_rgba is not None
        assert decoded_rgba.shape == (320, 180, 4)

        layers = decoder.decode_project_layers(
            project,
            0.25,
            media_catalog={str(rot_mp4): info},
        )
        assert len(layers) == 1
        assert layers[0].rgba.shape == (320, 180, 4)

        preview_full = composite_layers_cpu(layers, (720, 1280), render_size=(720, 1280))[..., :3].astype(
            np.float32
        )
    finally:
        decoder.close()

    # Sample the 4 quadrants of the upright 720x1280 frame and ensure preview & FFmpeg export agree.
    for py, px in ((320, 180), (320, 540), (960, 180), (960, 540)):
        np.testing.assert_allclose(preview_full[py, px], exp_rgb[py, px], atol=12.0)

    # Specifically confirm -90 vs +90 rotated quadrants are distinct and properly oriented.
    if display_rot_deg == -90:
        # Blue top-left, Red top-right, Yellow bottom-left, Green (0,128,0) bottom-right
        assert preview_full[320, 180, 2] > 180 and preview_full[320, 540, 0] > 180
        assert preview_full[960, 540, 1] > 100 and preview_full[960, 540, 0] < 30
    else:
        # Green (0,128,0) top-left, Yellow top-right, Red bottom-left, Blue bottom-right
        assert preview_full[320, 180, 1] > 100 and preview_full[320, 180, 0] < 30
        assert preview_full[960, 180, 0] > 180


def _circle_matte(w: int, h: int, cx: float, cy: float, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)
    alpha = np.clip(1.0 - (dist - radius), 0.0, 1.0)
    return np.rint(alpha * 255.0).astype(np.uint8)


@pytest.mark.parametrize(
    ("canvas_size", "remove_bg", "outline_enabled"),
    [
        ((1280, 720), True, False),
        ((1280, 720), True, True),
        ((1280, 720), False, True),
        ((720, 1280), True, True),
    ],
)
def test_glsl_330_cutout_and_neon_outline_matches_cpu_compositor(
    canvas_size: tuple[int, int],
    remove_bg: bool,
    outline_enabled: bool,
) -> None:
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())
    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    ctx = QOpenGLContext()
    ctx.setFormat(opengl_33_surface_format())
    if not ctx.create():
        pytest.skip("OpenGL 3.3 Core context unavailable in this environment")

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        surface.destroy()
        pytest.skip("Could not make offscreen OpenGL 3.3 Core context current")

    renderer = GLCompositorRenderer()
    try:
        if not renderer.initialize():
            pytest.skip("OpenGL 3.3 shader compilation unavailable")

        cw, ch = canvas_size
        rw, rh = compute_preview_render_size(canvas_size)
        base_layer = LayerFrame(
            rgba=_solid_rgba(rw, rh, (30, 42, 68, 255)),
            blend_mode=BlendMode.NORMAL,
            opacity=1.0,
        )
        fg_w, fg_h = 320, 180
        matte = _circle_matte(fg_w, fg_h, fg_w * 0.5, fg_h * 0.5, 45.0)
        top_layer = LayerFrame(
            rgba=_solid_rgba(fg_w, fg_h, (235, 70, 70, 255)),
            blend_mode=BlendMode.NORMAL,
            opacity=1.0,
            matte=matte,
            cutout=CutoutEffect(
                enabled=True,
                remove_background=remove_bg,
                matte_path="synthetic.mp4",
                outline_enabled=outline_enabled,
                outline_color="#00f5ff",
                outline_thickness=6,
                outline_glow=12,
                outline_opacity=1.0,
                matte_threshold=0.5,
            ),
        )
        layers = [base_layer, top_layer]
        fbo = renderer.render_to_fbo(layers, canvas_size, render_size=(rw, rh))
        assert fbo is not None
        assert ctx.functions().glGetError() == 0
        gl_rgba = renderer.readback_rgba(fbo)
        assert ctx.functions().glGetError() == 0
        cpu_rgba = composite_layers_cpu(layers, canvas_size, render_size=(rw, rh))

        assert gl_rgba.shape == cpu_rgba.shape == (rh, rw, 4)
        mean_abs_err = float(
            np.abs(gl_rgba[..., :3].astype(np.float32) - cpu_rgba[..., :3].astype(np.float32)).mean()
        )
        assert mean_abs_err < 2.5

        cy, cx = rh // 2, rw // 2
        # Subject interior stays untinted red.
        assert gl_rgba[cy, cx, 0] > 210 and gl_rgba[cy, cx, 2] < 90
        # Corner far outside subject shows V1 slate when remove_bg=True, or V2 red when remove_bg=False.
        if remove_bg:
            np.testing.assert_allclose(gl_rgba[20, 20, :3], [30, 42, 68], atol=3)
        else:
            np.testing.assert_allclose(gl_rgba[20, 20, :3], [235, 70, 70], atol=3)

        # Neon cyan rim appears outside silhouette radius when outline_enabled=True.
        cyan_mask = (gl_rgba[..., 2] > 200) & (gl_rgba[..., 1] > 180) & (gl_rgba[..., 0] < 80)
        if outline_enabled:
            assert int(cyan_mask.sum()) > 100
        else:
            assert int(cyan_mask.sum()) == 0
    finally:
        renderer.cleanup()
        ctx.doneCurrent()
        surface.destroy()


def test_glsl_330_clamp_to_edge_no_wrap_and_runtime_resize_with_outline() -> None:
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())
    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    ctx = QOpenGLContext()
    ctx.setFormat(opengl_33_surface_format())
    if not ctx.create():
        pytest.skip("OpenGL 3.3 Core context unavailable")

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        surface.destroy()
        pytest.skip("Could not make offscreen OpenGL 3.3 Core context current")

    renderer = GLCompositorRenderer()
    try:
        if not renderer.initialize():
            pytest.skip("OpenGL 3.3 shader compilation unavailable")

        # Safeguard #2: Subject touching left edge (x=0) must NOT wrap cyan glow to right border (x=rw-1).
        matte_edge = _circle_matte(320, 180, 10.0, 90.0, 30.0)
        layer = LayerFrame(
            rgba=_solid_rgba(320, 180, (220, 80, 60, 255)),
            matte=matte_edge,
            cutout=CutoutEffect(
                enabled=True,
                remove_background=True,
                matte_path="edge.mp4",
                outline_enabled=True,
                outline_color="#00f5ff",
                outline_thickness=8,
                outline_glow=16,
            ),
        )
        for canvas_size in ((1280, 720), (720, 1280), (1280, 720)):
            rw, rh = compute_preview_render_size(canvas_size)
            fbo = renderer.render_to_fbo([layer], canvas_size, render_size=(rw, rh))
            assert fbo is not None
            gl_rgba = renderer.readback_rgba(fbo)
            assert gl_rgba.shape == (rh, rw, 4)
            # Right border column must remain pure black (no horizontal wrap-around glow).
            assert int(gl_rgba[:, -1, :3].max()) == 0
    finally:
        renderer.cleanup()
        assert renderer.is_initialized is False
        assert renderer._subj_fbo is None and renderer._rim_fbo is None and renderer._glow_fbo is None
        ctx.doneCurrent()
        surface.destroy()


def test_split_clip_preserves_independent_cutout_effect_copy() -> None:
    clip = Clip(
        id="c1",
        source_path="person.mp4",
        timeline_start=0.0,
        duration=4.0,
        cutout=CutoutEffect(
            enabled=True,
            remove_background=True,
            matte_path="cached/matte.mp4",
            outline_enabled=True,
            outline_color="#ff00aa",
            outline_thickness=10,
        ),
    )
    project = Project(
        tracks=[Track(name="V1", kind=TrackKind.VIDEO, clips=[clip])]
    )
    res = split_clip_at_playhead(project, "c1", 2.0)
    assert res is not None
    left, right = res
    assert left.cutout == right.cutout
    assert left.cutout is not right.cutout
    right.cutout.outline_color = "#a3e635"
    assert left.cutout.outline_color == "#ff00aa"


@pytest.mark.parametrize(
    "canvas_size",
    [(1280, 720), (720, 1280)],
)
def test_glsl_330_color_grade_and_capcut_fx_parity_asymmetric_with_cutout_and_gl_error_zero(
    canvas_size: tuple[int, int],
) -> None:
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())
    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    ctx = QOpenGLContext()
    ctx.setFormat(opengl_33_surface_format())
    if not ctx.create():
        pytest.skip("OpenGL 3.3 Core context unavailable in this environment")

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        surface.destroy()
        pytest.skip("Could not make offscreen OpenGL 3.3 Core context current")

    renderer = GLCompositorRenderer()
    try:
        if not renderer.initialize():
            pytest.skip("OpenGL 3.3 shader compilation unavailable")

        gl = ctx.functions()
        rw, rh = compute_preview_render_size(canvas_size)
        base_layer = LayerFrame(
            rgba=_solid_rgba(rw, rh, (24, 34, 56, 255)),
            blend_mode=BlendMode.NORMAL,
            opacity=1.0,
        )

        # Safeguard 3: Asymmetric 4-quadrant RGBA (with transparent alpha border) + ColorGrade + all 3 VideoFx + Cutout.
        fg = _asymmetric_quadrant_rgba(240, 180)
        fg[:16, :, 3] = 0
        fg[-16:, :, 3] = 128
        matte = _circle_matte(240, 180, 120.0, 90.0, 70.0)

        cases = [
            (
                "color_grade",
                ColorGrade(exposure=0.35, contrast=1.25, saturation=1.45, vignette=0.65),
                VideoFx(),
                0.0,
                None,
                None,
            ),
            (
                "rgb_split",
                ColorGrade(),
                VideoFx(rgb_split=0.75),
                0.0,
                None,
                None,
            ),
            (
                "zoom_blur",
                ColorGrade(),
                VideoFx(zoom_blur=0.8),
                0.0,
                None,
                None,
            ),
            (
                "glitch_t0",
                ColorGrade(),
                VideoFx(glitch=0.8),
                0.0,
                None,
                None,
            ),
            (
                "glitch_t1",
                ColorGrade(),
                VideoFx(glitch=0.8),
                0.20,
                None,
                None,
            ),
            (
                "all_combined_cutout",
                ColorGrade(exposure=0.25, contrast=1.2, saturation=1.35, vignette=0.5),
                VideoFx(rgb_split=0.5, glitch=0.6, zoom_blur=0.45),
                0.15,
                matte,
                CutoutEffect(
                    enabled=True,
                    remove_background=True,
                    matte_path="synthetic.mp4",
                    outline_enabled=True,
                    outline_color="#00f5ff",
                    outline_thickness=4,
                    outline_glow=8,
                ),
            ),
        ]

        glitch_frames: list[np.ndarray] = []
        for label, cg, fx, t_clip, m_arr, cut_cfg in cases:
            top_layer = LayerFrame(
                rgba=fg,
                blend_mode=BlendMode.NORMAL,
                opacity=1.0,
                matte=m_arr,
                cutout=cut_cfg,
                color_grade=cg,
                video_fx=fx,
                clip_time_sec=t_clip,
            )
            fbo = renderer.render_to_fbo([base_layer, top_layer], canvas_size, render_size=(rw, rh))
            assert fbo is not None
            assert gl.glGetError() == 0, f"OpenGL error after rendering {label}"
            gl_rgba = renderer.readback_rgba(fbo)
            cpu_rgba = composite_layers_cpu([base_layer, top_layer], canvas_size, render_size=(rw, rh))
            assert gl_rgba.shape == cpu_rgba.shape == (rh, rw, 4)

            mae = float(
                np.abs(gl_rgba[..., :3].astype(np.float32) - cpu_rgba[..., :3].astype(np.float32)).mean()
            )
            assert mae < 2.2, f"GLSL vs CPU parity failed for {label} on {canvas_size}: MAE={mae:.3f}"

            if label == "color_grade":
                # Transparent top strip (fg[:16]) must reveal V1 base slate untouched (alpha preserved).
                cy_top = int(round((rh - rw * 0.75) * 0.5)) if canvas_size[0] < canvas_size[1] else 4
                np.testing.assert_allclose(gl_rgba[cy_top + 2, rw // 2, :3], [24, 34, 56], atol=3)
            if label.startswith("glitch_t"):
                glitch_frames.append(gl_rgba)

        # Two distinct 15 Hz glitch buckets must produce visually distinct shifted bands.
        assert float(np.abs(glitch_frames[0][..., :3].astype(np.float32) - glitch_frames[1][..., :3].astype(np.float32)).mean()) > 1.0

        # Runtime resize cleanup check on _fx_fbo_a / _fx_fbo_b
        assert renderer._fx_fbo_a is not None and renderer._fx_fbo_b is not None
    finally:
        renderer.cleanup()
        assert renderer._fx_fbo_a is None and renderer._fx_fbo_b is None
        ctx.doneCurrent()
        surface.destroy()


@pytest.mark.parametrize("canvas_size", [(1280, 720), (720, 1280)])
def test_rotated_layers_cutout_and_tint_glsl_cpu_parity(
    canvas_size: tuple[int, int],
) -> None:
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())
    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    ctx = QOpenGLContext()
    ctx.setFormat(opengl_33_surface_format())
    if not ctx.create():
        pytest.skip("OpenGL 3.3 Core context unavailable in this environment")

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        surface.destroy()
        pytest.skip("Could not make offscreen OpenGL 3.3 Core context current")

    renderer = GLCompositorRenderer()
    try:
        if not renderer.initialize():
            pytest.skip("OpenGL 3.3 shader compilation unavailable")
        gl = ctx.functions()
        base_img = np.zeros((180, 320, 4), dtype=np.uint8)
        base_img[..., :3] = (20, 30, 50)
        base_img[..., 3] = 255
        base_layer = LayerFrame(rgba=base_img, blend_mode=BlendMode.NORMAL, opacity=1.0)

        fg = np.zeros((180, 240, 4), dtype=np.uint8)
        fg[20:160, 20:220, :3] = (220, 90, 40)
        fg[20:160, 20:220, 3] = 255

        matte = np.zeros((180, 240), dtype=np.uint8)
        matte[45:135, 65:175] = 255

        white_glyphs = np.zeros((64, 160, 4), dtype=np.uint8)
        white_glyphs[16:48, 24:136, :3] = 255
        white_glyphs[16:48, 24:136, 3] = 255

        cw, ch = canvas_size
        rw, rh = (320, 180) if cw > ch else (180, 320)

        cases = [
            (
                "rot_35",
                [
                    base_layer,
                    LayerFrame(
                        rgba=fg,
                        transform=Transform(scale=0.65, offset_x=15.0, offset_y=-10.0, rotation_deg=35.0),
                    ),
                ],
            ),
            (
                "rot_cutout_outline",
                [
                    base_layer,
                    LayerFrame(
                        rgba=fg,
                        matte=matte,
                        transform=Transform(scale=0.7, rotation_deg=-25.0),
                        cutout=CutoutEffect(
                            enabled=True,
                            remove_background=True,
                            matte_path="m.mp4",
                            outline_enabled=True,
                            outline_color="#00f5ff",
                            outline_thickness=4,
                            outline_glow=6,
                        ),
                    ),
                ],
            ),
            (
                "rot_tint_callout",
                [
                    base_layer,
                    LayerFrame(
                        rgba=white_glyphs,
                        fit_to_canvas=False,
                        transform=Transform(scale=1.2, offset_x=-10.0, offset_y=20.0, rotation_deg=22.0),
                        tint_rgba=(0.0, 1.0, 0.5, 1.0),
                    ),
                ],
            ),
        ]

        for label, layers in cases:
            fbo = renderer.render_to_fbo(layers, canvas_size, render_size=(rw, rh))
            assert fbo is not None
            assert gl.glGetError() == 0, f"OpenGL error on {label}"
            gl_rgba = renderer.readback_rgba(fbo)
            cpu_rgba = composite_layers_cpu(layers, canvas_size, render_size=(rw, rh))
            mae = float(
                np.abs(gl_rgba[..., :3].astype(np.float32) - cpu_rgba[..., :3].astype(np.float32)).mean()
            )
            assert mae < 2.2, f"GLSL vs CPU rotated parity failed ({label} {canvas_size}): MAE={mae:.3f}"
    finally:
        renderer.cleanup()
        ctx.doneCurrent()
        surface.destroy()
