"""Performance & reliability tests for proxies, parallel PyAV decode, prefetch, and GL textures."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from layercut.ai import write_grayscale_mp4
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
from layercut.main import configure_default_surface_format
from layercut.paths import find_ffmpeg, subprocess_creationflags
from layercut.preview.compositor import (
    LayerFrame,
    composite_layers_cpu,
    compute_preview_render_size,
)
from layercut.preview.gl_preview import (
    PREFETCH_LOOKAHEAD_FRAMES,
    GLCompositorRenderer,
    PreviewDecodeWorker,
    opengl_33_surface_format,
)
from layercut.preview.proxy_decoder import ProxyDecoder
from layercut.preview.proxy_generator import (
    ProxyCancelledError,
    generate_proxy,
    proxy_cache_path,
    should_generate_proxy,
)
from layercut.render.ffmpeg_builder import build_export_command
from layercut.ui.main_window import MainWindow


def _get_app() -> QApplication:
    configure_default_surface_format()
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_rotated_quadrant_clip(tmp_path: Path, name: str, display_rot_deg: int) -> Path:
    ffmpeg = find_ffmpeg()
    raw_mp4 = tmp_path / f"raw_{name}"
    rot_mp4 = tmp_path / name
    flags = subprocess_creationflags()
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
            "color=c=black:s=1280x720:r=30:d=0.8,"
            "drawbox=x=0:y=0:w=640:h=360:color=red@1:t=fill,"
            "drawbox=x=640:y=0:w=640:h=360:color=green@1:t=fill,"
            "drawbox=x=0:y=360:w=640:h=360:color=blue@1:t=fill,"
            "drawbox=x=640:y=360:w=640:h=360:color=yellow@1:t=fill",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            str(raw_mp4),
        ],
        check=True,
        capture_output=True,
        creationflags=flags,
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
            str(raw_mp4),
            "-c",
            "copy",
            str(rot_mp4),
        ],
        check=True,
        capture_output=True,
        creationflags=flags,
    )
    return rot_mp4


def test_proxy_generator_stat_key_invalidation_vfr_and_windows_cancel_cleanup(
    tmp_path: Path,
    make_color_clip,
    make_png_image,
) -> None:
    cache_dir = tmp_path / "proxies"

    # Still images, audio-only, and tiny upright <=540p clips should be skipped cleanly.
    png = make_png_image("still.png", width=1920, height=1080)
    png_info = probe_media(png)
    assert should_generate_proxy(png_info) is False
    assert generate_proxy(png, media_info=png_info, cache_root=cache_dir) is None

    tiny = make_color_clip("tiny.mp4", "#336699", duration=0.5, width=320, height=180)
    tiny_info = probe_media(tiny)
    assert should_generate_proxy(tiny_info) is False
    assert generate_proxy(tiny, media_info=tiny_info, cache_root=cache_dir) is None

    # 720p clip generates a cached 540p proxy, hits cache on repeat, and invalidates on mtime/rot change.
    hd = make_color_clip("hd_clip.mp4", "#cc4422", duration=0.8, width=1280, height=720)
    hd_info = probe_media(hd)
    assert should_generate_proxy(hd_info) is True

    key_0 = proxy_cache_path(hd, rotation=0, cache_root=cache_dir)
    key_90 = proxy_cache_path(hd, rotation=90, cache_root=cache_dir)
    assert key_0 != key_90

    out_1 = generate_proxy(hd, media_info=hd_info, cache_root=cache_dir)
    assert out_1 == key_0 and out_1.is_file()
    out_1_mtime = out_1.stat().st_mtime_ns

    out_2 = generate_proxy(hd, media_info=hd_info, cache_root=cache_dir)
    assert out_2 == out_1
    assert out_2.stat().st_mtime_ns == out_1_mtime

    st = hd.stat()
    os.utime(hd, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    key_after_touch = proxy_cache_path(hd, rotation=0, cache_root=cache_dir)
    assert key_after_touch != key_0

    # VFR 1/90000 timestamp preservation check (Rule #10).
    vfr_src = tmp_path / "vfr_src.mp4"
    expected_pts = [0.0, 0.05, 0.17, 0.21, 0.40, 0.55]
    with av.open(str(vfr_src), mode="w") as oc:
        st_v = oc.add_stream("libx264", rate=Fraction(90000, 1))
        st_v.width = 1280
        st_v.height = 720
        st_v.pix_fmt = "yuv420p"
        st_v.codec_context.time_base = Fraction(1, 90000)
        st_v.time_base = Fraction(1, 90000)
        for idx, ts in enumerate(expected_pts):
            arr = np.full((720, 1280, 3), 30 + idx * 30, dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p")
            vf.pts = int(round(ts * 90000))
            vf.time_base = Fraction(1, 90000)
            for pkt in st_v.encode(vf):
                oc.mux(pkt)
        for pkt in st_v.encode(None):
            oc.mux(pkt)

    vfr_proxy = generate_proxy(vfr_src, cache_root=cache_dir)
    assert vfr_proxy is not None and vfr_proxy.is_file()
    with av.open(str(vfr_proxy)) as ic:
        ps = ic.streams.video[0]
        tb = float(ps.time_base)
        s0 = int(ps.start_time or 0)
        actual_pts = [(f.pts - s0) * tb for f in ic.decode(ps)]
    assert len(actual_pts) == len(expected_pts)
    np.testing.assert_allclose(actual_pts, expected_pts, atol=1e-3)

    # Mid-encode cancellation cleanup on Windows: zero .part.mp4 left and no locked handles.
    long_hd = make_color_clip("long_cancel.mp4", "#224488", duration=8.0, width=1920, height=1080)
    cancel_ev = threading.Event()
    timer = threading.Timer(0.08, cancel_ev.set)
    timer.start()
    try:
        with pytest.raises(ProxyCancelledError):
            generate_proxy(long_hd, cache_root=cache_dir, cancel_event=cancel_ev)
    finally:
        timer.cancel()

    part_leftovers = list(cache_dir.glob("*.part.mp4"))
    assert part_leftovers == []
    long_hd.unlink()


@pytest.mark.parametrize("display_rot_deg", [-90, 90])
def test_upright_rotated_9x16_proxy_parity_and_export_source_isolation(
    display_rot_deg: int,
    tmp_path: Path,
) -> None:
    rot_mp4 = _make_rotated_quadrant_clip(tmp_path, f"phone_{display_rot_deg}.mp4", display_rot_deg)
    info = probe_media(rot_mp4)
    assert (info.width, info.height) == (720, 1280)
    assert info.rotation == (display_rot_deg % 360)

    proxy_path = generate_proxy(rot_mp4, media_info=info, cache_root=tmp_path / "proxies")
    assert proxy_path is not None and proxy_path.is_file()
    proxy_info = probe_media(proxy_path)
    assert proxy_info.rotation == 0
    assert proxy_info.has_audio is False
    assert (proxy_info.width, proxy_info.height) == (540, 960)

    orig_decoder = ProxyDecoder(max_height=540, use_disk_cache=False)
    proxy_decoder = ProxyDecoder(max_height=540, use_disk_cache=False)
    try:
        assert proxy_decoder.register_proxy(rot_mp4, proxy_path) is True
        orig_rgba = orig_decoder.decode_frame(rot_mp4, 0.3, is_image=False, rotation=info.rotation)
        prox_rgba = proxy_decoder.decode_frame(rot_mp4, 0.3, is_image=False, rotation=info.rotation)
        assert orig_rgba is not None and prox_rgba is not None
        assert orig_rgba.shape == prox_rgba.shape == (960, 540, 4)
        mean_diff = float(np.abs(orig_rgba.astype(np.float32) - prox_rgba.astype(np.float32)).mean())
        assert mean_diff < 8.0

        # Confirm final export builder ALWAYS uses original source path, never proxy_path.
        project = Project(
            resolution=ResolutionPreset.HD_720P_9X16,
            fps=30,
            tracks=[
                Track(
                    name="V1",
                    kind=TrackKind.VIDEO,
                    clips=[Clip(source_path=str(rot_mp4), timeline_start=0.0, duration=0.8)],
                )
            ],
        )
        cmd = build_export_command(project, tmp_path / "export.mp4", video_encoder="libx264")
        joined = " ".join(cmd)
        assert str(rot_mp4) in joined
        assert str(proxy_path) not in joined
    finally:
        orig_decoder.close()
        proxy_decoder.close()


def test_parallel_multilayer_proxy_decoder_same_source_and_matte_stress(
    tmp_path: Path,
    make_testsrc_clip,
) -> None:
    clip_mp4 = make_testsrc_clip("shared_src.mp4", duration=2.2, width=640, height=360, fps=30)
    matte_mp4 = tmp_path / "matte.mp4"
    yy, xx = np.mgrid[0:180, 0:320].astype(np.float32)
    circle = np.rint(np.clip(1.0 - (np.hypot(xx - 160.0, yy - 90.0) - 45.0), 0.0, 1.0) * 255.0).astype(np.uint8)
    write_grayscale_mp4(matte_mp4, [circle] * 45, fps=30.0)

    info = probe_media(clip_mp4)
    project = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(
                name="V1",
                kind=TrackKind.VIDEO,
                clips=[Clip(id="v1", source_path=str(clip_mp4), timeline_start=0.0, duration=1.4, source_in=0.0)],
            ),
            Track(
                name="V2",
                kind=TrackKind.VIDEO,
                clips=[
                    Clip(
                        id="v2",
                        source_path=str(clip_mp4),
                        timeline_start=0.0,
                        duration=1.4,
                        source_in=0.7,
                        blend_mode=BlendMode.SCREEN,
                        opacity=0.85,
                        cutout=CutoutEffect(
                            enabled=True,
                            remove_background=True,
                            outline_enabled=True,
                            matte_path=str(matte_mp4),
                        ),
                    )
                ],
            ),
        ],
    )
    catalog = {str(clip_mp4): info, str(clip_mp4.resolve()): info}

    par_dec = ProxyDecoder(max_height=540, use_disk_cache=False, max_workers=4)
    seq_dec = ProxyDecoder(max_height=540, use_disk_cache=False, max_workers=1)
    try:
        for frame_idx in range(36):
            ts = frame_idx / 30.0
            par_layers = par_dec.decode_project_layers(project, ts, media_catalog=catalog, is_playing=True)
            seq_layers = seq_dec.decode_project_layers(project, ts, media_catalog=catalog, is_playing=True)
            assert len(par_layers) == len(seq_layers) == 2
            for pl, sl in zip(par_layers, seq_layers):
                assert np.array_equal(pl.rgba, sl.rgba)
            assert par_layers[0].matte is None and seq_layers[0].matte is None
            assert par_layers[1].matte is not None and seq_layers[1].matte is not None
            assert np.array_equal(par_layers[1].matte, seq_layers[1].matte)
        # Only 1 initial seek per isolated stream cursor (V1, V2, V2-matte) across 36 forward frames!
        assert par_dec.total_seeks <= 3
    finally:
        par_dec.close()
        seq_dec.close()


def test_seek_discipline_prefetch_bounds_live_edit_and_proxy_hotswap_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_testsrc_clip,
    make_color_clip,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    app = _get_app()

    # 1) ProxyDecoder seek discipline: zero seeks on forward step <= 1.0s, seeks on backward & > 1.0s jumps.
    src_mp4 = make_testsrc_clip("seek_disc.mp4", duration=3.0, width=640, height=360, fps=30)
    dec = ProxyDecoder(max_height=540, use_disk_cache=False)
    try:
        assert dec.decode_frame(src_mp4, 0.0, is_playing=True) is not None
        seeks_after_open = dec.total_seeks
        assert seeks_after_open == 1
        # Same-frame hold + forward steps + small 0.35s frame-drop jump must NOT trigger container.seek().
        for ts in (0.01, 1 / 30.0, 2 / 30.0, 0.40, 0.75):
            assert dec.decode_frame(src_mp4, ts, is_playing=True) is not None
        assert dec.total_seeks == seeks_after_open
        # Backward jump & large > 1.0s jump MUST seek + flush_buffers().
        assert dec.decode_frame(src_mp4, 0.1, is_playing=True) is not None
        assert dec.total_seeks == seeks_after_open + 1
        assert dec.decode_frame(src_mp4, 2.0, is_playing=True) is not None
        assert dec.total_seeks == seeks_after_open + 2
    finally:
        dec.close()

    # 2) PreviewDecodeWorker lookahead prefetch bounds, <1ms pop, and invalidation.
    v1_path = make_testsrc_clip("pw_v1.mp4", duration=2.0, width=640, height=360, fps=30)
    v2_path = make_color_clip("pw_v2.mp4", "#3399cc", duration=2.0, width=1280, height=720, fps=30)
    v1_info = probe_media(v1_path)
    v2_info = probe_media(v2_path)
    proj = Project(
        resolution=ResolutionPreset.HD_720P,
        fps=30,
        tracks=[
            Track(name="V1", kind=TrackKind.VIDEO, clips=[Clip(source_path=str(v1_path), timeline_start=0.0, duration=2.0)]),
            Track(name="V2", kind=TrackKind.VIDEO, clips=[Clip(source_path=str(v2_path), timeline_start=0.0, duration=2.0, blend_mode=BlendMode.SCREEN, opacity=0.8)]),
        ],
    )
    catalog = {str(v1_path): v1_info, str(v1_path.resolve()): v1_info, str(v2_path): v2_info, str(v2_path.resolve()): v2_info}

    worker = PreviewDecodeWorker()
    worker.start()
    try:
        worker.start_playback(1, proj, 0.0, catalog)
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and worker.prefetch_buffer_len < PREFETCH_LOOKAHEAD_FRAMES:
            time.sleep(0.01)
        assert 1 <= worker.prefetch_buffer_len <= 12

        t0 = time.perf_counter()
        pf0 = worker.pop_playback_frame(1, 0)
        pop_ms = (time.perf_counter() - t0) * 1000.0
        assert pf0 is not None and len(pf0.layers) == 2
        assert pop_ms < 2.0

        # Generation bump flushes stale frames immediately; stop_playback() clears queue.
        worker.start_playback(2, proj, 0.5, catalog)
        assert worker.pop_playback_frame(1, 1) is None
        worker.stop_playback()
        assert worker.prefetch_buffer_len == 0
    finally:
        worker.shutdown()

    # 3) MainWindow end-to-end auto-proxy [PROXY] badge, live edit during play() without audio resync, and toggle.
    win = MainWindow()
    try:
        assert win.minimumSizeHint().height() <= 700
        win.resize(1280, 720)
        win.show()
        win.media_bin.import_paths([v2_path, v1_path])

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.media_bin.proxy_state(v2_path) == "ready" and win.media_bin.lookup(v1_path) is not None:
                break
            time.sleep(0.02)

        assert win.media_bin.proxy_state(v2_path) == "ready"
        v2_item_text = win.media_bin._items_by_resolved[str(v2_path.resolve())].text()
        assert "[PROXY]" in v2_item_text

        proj_ui = Project(
            resolution=ResolutionPreset.HD_720P,
            fps=30,
            tracks=[
                Track(name="V1", kind=TrackKind.VIDEO, clips=[Clip(source_path=str(v1_path), timeline_start=0.0, duration=2.0, has_audio=True)]),
                Track(name="V2", kind=TrackKind.VIDEO, clips=[Clip(source_path=str(v2_path), timeline_start=0.0, duration=2.0, blend_mode=BlendMode.SCREEN, opacity=0.8, has_audio=True)]),
            ],
        )
        win.load_demo_result(proj_ui, [v1_info, v2_info])
        app.processEvents()
        undo_count_before = win.undo_stack.count()

        win.preview_panel.play()
        resyncs_before = win.preview_panel._audio_player.resync_count
        win.timeline.select_clip(win.project.tracks[1].clips[0].id)
        app.processEvents()
        # Live visual edit during active play() updates prefetch snapshot without resyncing audio.
        win.inspector._opacity_spin.setValue(35.0)
        win.inspector._exposure_spin.setValue(45.0)
        app.processEvents()
        time.sleep(0.15)
        app.processEvents()
        assert win.project.tracks[1].clips[0].color_grade.exposure == pytest.approx(0.45)
        assert win.preview_panel._audio_player.resync_count == resyncs_before
        win.preview_panel.pause()

        # Proxy toggle works cleanly without modifying Clip.source_path or QUndoStack.
        assert win.project.tracks[1].clips[0].source_path == str(v2_path)
        win._use_proxies_act.setChecked(False)
        app.processEvents()
        assert win.preview_panel._worker.decoder.use_proxies is False
        assert win.media_bin.proxies_enabled is False
        win._use_proxies_act.setChecked(True)
        app.processEvents()
        assert win.preview_panel._worker.decoder.use_proxies is True
        assert win.undo_stack.count() == undo_count_before + 2  # only opacity + exposure edits
    finally:
        win.close()
        app.processEvents()


def test_persistent_gl_textures_reuse_r8_odd_width_fx_and_16x9_9x16_resize() -> None:
    QSurfaceFormat.setDefaultFormat(opengl_33_surface_format())
    _get_app()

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

    gl = ctx.functions()
    renderer = GLCompositorRenderer()
    try:
        if not renderer.initialize():
            pytest.skip("OpenGL 3.3 shader compilation unavailable")

        # Odd-width (150x100, not multiple of 4) matte verifies QOpenGLPixelTransferOptions alignment=1 + R8_UNorm.
        matte = np.zeros((100, 150), dtype=np.uint8)
        matte[20:80, 35:115] = 255
        cut_fx = CutoutEffect(
            enabled=True,
            remove_background=True,
            matte_path="odd.mp4",
            outline_enabled=True,
            outline_color="#00f5ff",
            outline_thickness=5,
            outline_glow=10,
        )

        first_ids: dict[tuple[str, int], int] | None = None
        for step in range(5):
            base = np.full((180, 320, 4), [30, 50 + step * 10, 90, 255], dtype=np.uint8)
            top = np.full((100, 150, 4), [220 - step * 10, 70, 60, 255], dtype=np.uint8)
            layers = [
                LayerFrame(rgba=base, blend_mode=BlendMode.NORMAL, opacity=1.0),
                LayerFrame(
                    rgba=top,
                    blend_mode=BlendMode.NORMAL,
                    opacity=0.9,
                    transform=Transform(scale=0.8),
                    matte=matte,
                    cutout=cut_fx,
                    color_grade=ColorGrade(exposure=0.2, contrast=1.1, saturation=1.15),
                    video_fx=VideoFx(rgb_split=0.25),
                ),
            ]
            fbo = renderer.render_to_fbo(layers, (1280, 720), render_size=(640, 360))
            assert fbo is not None
            assert gl.glGetError() == 0

            ids_now = renderer.pooled_texture_ids()
            assert set(ids_now.keys()) == {("layer", 0), ("layer", 1), ("matte", 1)}
            if first_ids is None:
                first_ids = ids_now
            else:
                assert ids_now == first_ids

            if step == 4:
                gl_rgba = renderer.readback_rgba(fbo)
                cpu_rgba = composite_layers_cpu(layers, (1280, 720), render_size=(640, 360))
                mean_err = float(
                    np.abs(gl_rgba[..., :3].astype(np.float32) - cpu_rgba[..., :3].astype(np.float32)).mean()
                )
                assert mean_err < 2.5

        # Changing layer dimensions reallocates cleanly + runtime 16:9 <-> 9:16 resize keeps glGetError() == 0.
        for canvas_size in ((720, 1280), (1280, 720)):
            rw, rh = compute_preview_render_size(canvas_size)
            resized_layers = [
                LayerFrame(rgba=np.full((240, 426, 4), [80, 120, 160, 255], dtype=np.uint8)),
                LayerFrame(
                    rgba=np.full((140, 210, 4), [230, 90, 40, 255], dtype=np.uint8),
                    blend_mode=BlendMode.SCREEN,
                    opacity=0.85,
                    matte=np.full((140, 210), 255, dtype=np.uint8),
                    cutout=cut_fx,
                ),
            ]
            fbo = renderer.render_to_fbo(resized_layers, canvas_size, render_size=(rw, rh))
            assert fbo is not None
            assert gl.glGetError() == 0
            gl_rgba = renderer.readback_rgba(fbo)
            cpu_rgba = composite_layers_cpu(resized_layers, canvas_size, render_size=(rw, rh))
            assert gl_rgba.shape == cpu_rgba.shape == (rh, rw, 4)
            mean_err = float(
                np.abs(gl_rgba[..., :3].astype(np.float32) - cpu_rgba[..., :3].astype(np.float32)).mean()
            )
            assert mean_err < 2.5
    finally:
        renderer.cleanup()
        assert renderer.texture_pool_size == 0
        assert gl.glGetError() == 0
        ctx.doneCurrent()
        surface.destroy()
