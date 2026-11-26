"""Qt UI smoke tests covering demo project, split/undo/redo, focus policy, and async probe."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QLineEdit, QSplitter

from layercut.core.editing import compute_fill_frame_scale
from layercut.core.models import BlendMode, CalloutStyle, ResolutionPreset, TrackKind
from layercut.main import configure_default_surface_format
from layercut.preview.viewport_math import canvas_to_widget
from layercut.ui.demo_project import build_demo_project
from layercut.ui.export_dialog import ExportDialog
from layercut.ui.main_window import MainWindow
from layercut.ui.theme import DARK_STYLESHEET
from layercut.ui.timeline_widget import RULER_HEIGHT_PX


def _get_app() -> QApplication:
    configure_default_surface_format()
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    if DARK_STYLESHEET not in app.styleSheet():
        app.setStyleSheet(DARK_STYLESHEET)
    return app


def test_main_window_demo_split_undo_and_json_reprobe(tmp_path: Path) -> None:
    app = _get_app()
    project, media_list, demo_dir = build_demo_project(tmp_path / "demo")

    win = MainWindow()
    try:
        win.load_demo_result(project, media_list)
        app.processEvents()

        # Verify visual track order (V4..V1, A1..A2) while model stores V1..V4, A1..A2.
        visual_names = [t.name for t in win.timeline._canvas._visual_tracks()]
        assert visual_names == ["V4", "V3", "V2", "V1", "A1", "A2"]
        assert [t.name for t in win.project.tracks if t.kind is TrackKind.VIDEO] == [
            "V1",
            "V2",
            "V3",
            "V4",
        ]

        # Safeguard 4: transport and timeline buttons must use NoFocus so Space toggles Play/Pause.
        assert win.preview_panel._play_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert win.timeline._split_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert win.media_bin._import_btn.focusPolicy() == Qt.FocusPolicy.NoFocus

        # Split selected V2 clip at 1.5s, then undo/redo via QUndoStack.
        win.timeline.set_playhead(1.5, emit_signal=True)
        assert len(win.project.tracks[1].clips) == 1
        assert win.timeline.split_selected_at_playhead() is True
        assert len(win.project.tracks[1].clips) == 2

        win.undo_stack.undo()
        assert len(win.project.tracks[1].clips) == 1
        win.undo_stack.redo()
        assert len(win.project.tracks[1].clips) == 2

        # Save .lcut.json and reopen in a fresh project state to verify async media re-probe.
        saved_json = tmp_path / "demo_saved.lcut.json"
        win.project.save_json(saved_json)
        win.load_project_file(saved_json)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.media_bin.lookup(str(demo_dir / "demo_base.mp4")) is not None:
                break
            time.sleep(0.02)

        probed = win.media_bin.lookup(str(demo_dir / "demo_base.mp4"))
        assert probed is not None
        assert probed.duration > 2.5
    finally:
        win.close()
        app.processEvents()


def _grab_preview_rgb(win: MainWindow, app: QApplication) -> np.ndarray:
    """Read the current rendered RGB frame from either GLPreviewWidget or CpuPreviewCanvas."""
    app.processEvents()
    if win.preview_panel.is_using_cpu_fallback:
        img = win.preview_panel._cpu_canvas._image
        assert img is not None
        qimg = img.convertToFormat(QImage.Format.Format_RGBA8888)
    else:
        qimg = win.preview_panel._gl_canvas.grabFramebuffer().convertToFormat(
            QImage.Format.Format_RGBA8888
        )
    w, h, bpl = qimg.width(), qimg.height(), qimg.bytesPerLine()
    raw = np.frombuffer(qimg.constBits(), dtype=np.uint8, count=h * bpl)
    return raw.reshape(h, bpl)[:, : w * 4].reshape(h, w, 4)[..., :3].astype(np.float32).copy()


def test_inspector_blend_mode_change_updates_clip_and_paused_preview(tmp_path: Path) -> None:
    app = _get_app()
    project, media_list, _demo_dir = build_demo_project(tmp_path / "demo_blend")

    win = MainWindow()
    try:
        win.resize(960, 600)
        win.show()
        win.load_demo_result(project, media_list)
        assert win.preview_panel.is_playing is False
        assert win.project.tracks[1].clips[0].blend_mode is BlendMode.SCREEN

        # Wait for the initial paused demo frame layers to reach the preview canvas.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.preview_panel.is_using_cpu_fallback:
                if win.preview_panel._cpu_canvas._image is not None:
                    break
            elif len(win.preview_panel._gl_canvas._layers) == 2:
                break
            time.sleep(0.02)

        screen_rgb = _grab_preview_rgb(win, app)

        # Change the Inspector Blend Mode dropdown from Screen to Multiply while paused.
        mul_idx = win.inspector._blend_combo.findText("Multiply")
        assert mul_idx >= 0
        win.inspector._blend_combo.setCurrentIndex(mul_idx)

        assert win.project.tracks[1].clips[0].blend_mode is BlendMode.MULTIPLY

        # Wait for the updated paused preview frame to reach the canvas and verify pixels changed.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if not win.preview_panel.is_using_cpu_fallback:
                layers = win.preview_panel._gl_canvas._layers
                if len(layers) == 2 and layers[1].blend_mode is BlendMode.MULTIPLY:
                    break
            time.sleep(0.02)

        multiply_rgb = _grab_preview_rgb(win, app)
        assert float(np.abs(multiply_rgb - screen_rgb).mean()) > 10.0
    finally:
        win.close()
        app.processEvents()


def test_9x16_preset_enums_fill_frame_undo_and_audio_resync_guard(tmp_path: Path) -> None:
    app = _get_app()
    project, media_list, _demo_dir = build_demo_project(tmp_path / "demo_9x16")

    win = MainWindow()
    try:
        win.resize(1100, 720)
        win.show()
        win.load_demo_result(project, media_list)
        app.processEvents()

        # Verify Scale % range safeguard (>= 500%) and NoFocus policy on Fill Frame / Reset Fit.
        assert win.inspector._scale_slider.maximum() >= 500
        assert win.inspector._scale_spin.decimals() >= 2
        assert win.inspector._fill_frame_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert win.inspector._reset_fit_btn.focusPolicy() == Qt.FocusPolicy.NoFocus

        # Switch Program Monitor preset combo to 9:16 720p 30fps (guardrail: must reconstruct enum).
        idx_9x16 = win.preview_panel._preset_combo.findText("9:16 • 720p 30fps")
        assert idx_9x16 >= 0
        win.preview_panel._preset_combo.setCurrentIndex(idx_9x16)
        assert win.project.resolution is ResolutionPreset.HD_720P_9X16
        assert type(win.project.resolution) is ResolutionPreset

        # Verify ExportDialog also stores primitive tuples and reconstructs ResolutionPreset.
        dlg = ExportDialog(win.project, win)
        try:
            exp_idx = dlg._preset_combo.findText("9:16 Vertical — 1080p Full HD (1080x1920) @ 60 fps")
            assert exp_idx >= 0
            dlg._preset_combo.setCurrentIndex(exp_idx)
            raw_res, raw_fps = dlg._preset_combo.currentData()
            assert ResolutionPreset(str(raw_res)) is ResolutionPreset.FHD_1080P_9X16
            assert int(raw_fps) == 60
        finally:
            dlg.close()

        # Select V1 horizontal 1280x720 clip, click Fill Frame -> scale == 256/81 (~316.05%), undo/redo.
        v1_clip = win.project.tracks[0].clips[0]
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        expected_fill = compute_fill_frame_scale(1280, 720, 720, 1280)

        win.inspector._fill_frame_btn.click()
        assert win.project.tracks[0].clips[0].transform.scale == pytest.approx(expected_fill, rel=1e-5)
        assert win.inspector._scale_spin.value() == pytest.approx(expected_fill * 100.0, abs=0.02)

        win.undo_stack.undo()
        assert win.project.tracks[0].clips[0].transform.scale == pytest.approx(1.0)
        win.undo_stack.redo()
        assert win.project.tracks[0].clips[0].transform.scale == pytest.approx(expected_fill, rel=1e-5)

        win.inspector._reset_fit_btn.click()
        assert win.project.tracks[0].clips[0].transform.scale == pytest.approx(1.0)

        # Safeguard 4: visual-only edits during playback must NOT trigger audio resync.
        win.preview_panel.play()
        resyncs_after_play = win.preview_panel._audio_player.resync_count
        blend_idx = win.inspector._blend_combo.findText("Overlay")
        win.inspector._blend_combo.setCurrentIndex(blend_idx)
        assert win.preview_panel._audio_player.resync_count == resyncs_after_play

        # Wait briefly for background timeline waveform extraction to populate at least one clip.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.timeline._waveform_cache.get_if_cached(v1_clip.source_path) is not None:
                break
            time.sleep(0.02)
        assert win.timeline._waveform_cache.get_if_cached(v1_clip.source_path) is not None
        win.timeline._canvas.repaint()
    finally:
        win.close()
        app.processEvents()


def _send_overlay_mouse(
    widget,
    ev_type: QEvent.Type,
    pos: QPointF,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    buttons: Qt.MouseButton = Qt.MouseButton.LeftButton,
    mods: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    ev = QMouseEvent(ev_type, pos, pos, button, buttons, mods)
    if ev_type == QEvent.Type.MouseButtonPress:
        widget.mousePressEvent(ev)
    elif ev_type == QEvent.Type.MouseMove:
        widget.mouseMoveEvent(ev)
    elif ev_type == QEvent.Type.MouseButtonRelease:
        widget.mouseReleaseEvent(ev)


def test_preview_overlay_drag_single_undo_markers_and_motion_pins(tmp_path: Path) -> None:
    app = _get_app()
    project, media_list, _demo_dir = build_demo_project(tmp_path / "demo_m3a")

    win = MainWindow()
    try:
        win.resize(1100, 720)
        win.show()
        win.load_demo_result(project, media_list)
        app.processEvents()

        # Safeguard 3: overlay geometry must match stacked canvas and stay raised.
        overlay = win.preview_panel.overlay
        assert overlay.geometry() == win.preview_panel._stack.geometry()
        assert overlay.width() > 100 and overlay.height() > 100

        # Select V1 first, then click center of preview to hit-test V2 top-down and drag to move.
        v1_clip = win.project.tracks[0].clips[0]
        v2_clip = win.project.tracks[1].clips[0]
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()

        cw, ch = win.project.resolution.dimensions
        cx0, cy0 = cw * 0.5 + v2_clip.transform.offset_x, ch * 0.5 + v2_clip.transform.offset_y
        p0 = QPointF(*canvas_to_widget(cx0, cy0, overlay.width(), overlay.height(), cw, ch))
        p1 = QPointF(*canvas_to_widget(cx0 + 80.0, cy0 + 40.0, overlay.width(), overlay.height(), cw, ch))
        p2 = QPointF(*canvas_to_widget(cx0 + 160.0, cy0 + 80.0, overlay.width(), overlay.height(), cw, ch))

        undo_before = win.undo_stack.count()
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonPress, p0)
        assert win.timeline.selected_clip_id == v2_clip.id
        _send_overlay_mouse(overlay, QEvent.Type.MouseMove, p1)
        _send_overlay_mouse(overlay, QEvent.Type.MouseMove, p2)
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonRelease, p2, buttons=Qt.MouseButton.NoButton)
        app.processEvents()

        assert win.undo_stack.count() == undo_before + 1
        assert win.project.tracks[1].clips[0].transform.offset_x == pytest.approx(v2_clip.transform.offset_x, abs=1.0)
        moved_x = win.project.tracks[1].clips[0].transform.offset_x
        assert abs(moved_x) > 100.0

        # Single Ctrl+Z undoes the entire drag in one step.
        win.undo_stack.undo()
        assert win.project.tracks[1].clips[0].transform.offset_x == pytest.approx(0.0, abs=1.0)
        win.undo_stack.redo()
        assert win.project.tracks[1].clips[0].transform.offset_x == pytest.approx(moved_x, abs=1.0)

        # Marker shortcuts: M drops marker, [ and ] navigate, and QLineEdit/QDoubleSpinBox blocks them (Safeguard 4).
        assert win.timeline._marker_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        win.timeline.set_playhead(0.5, emit_signal=True)
        win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_M, Qt.KeyboardModifier.NoModifier))
        win.timeline.set_playhead(2.0, emit_signal=True)
        win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_M, Qt.KeyboardModifier.NoModifier))
        assert len(win.project.markers) == 2

        win.timeline.set_playhead(1.2, emit_signal=True)
        win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_BracketLeft, Qt.KeyboardModifier.NoModifier))
        assert win.timeline.playhead_seconds == pytest.approx(0.5)
        win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_BracketRight, Qt.KeyboardModifier.NoModifier))
        assert win.timeline.playhead_seconds == pytest.approx(2.0)

        # Focus inside QLineEdit or QDoubleSpinBox must block M, [, ].
        line_edit = QLineEdit(win)
        line_edit.show()
        line_edit.setFocus()
        app.processEvents()
        win.timeline.set_playhead(1.0, emit_signal=True)
        assert win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_M, Qt.KeyboardModifier.NoModifier)) is False
        assert len(win.project.markers) == 2

        win.inspector._offset_x_spin.setFocus()
        app.processEvents()
        assert win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_BracketLeft, Qt.KeyboardModifier.NoModifier)) is False
        win.setFocus()
        app.processEvents()

        # Safeguard 2: Add/Update Pin disabled when playhead is outside clip bounds, enabled inside.
        win.timeline.select_clip(win.project.tracks[1].clips[0].id)
        v2_clip = win.project.tracks[1].clips[0]
        win.timeline.set_playhead(v2_clip.timeline_end + 1.0, emit_signal=True)
        app.processEvents()
        assert win.inspector._pin_add_btn.isEnabled() is False
        assert "inside clip bounds" in win.inspector._pin_add_btn.toolTip().lower()

        # Pin at t=0.0s, move to t=2.0s, edit offset_x -> auto-creates 2nd pin & updates live preview.
        win.timeline.set_playhead(v2_clip.timeline_start, emit_signal=True)
        app.processEvents()
        assert win.inspector._pin_add_btn.isEnabled() is True
        win.inspector._pin_add_btn.click()
        assert len(win.project.tracks[1].clips[0].keyframes) == 1
        assert win.inspector._pin_count_label.text() == "On Pin 1/1"

        win.timeline.set_playhead(v2_clip.timeline_start + 1.0, emit_signal=True)
        app.processEvents()
        win.inspector._offset_x_spin.setValue(-120.0)
        app.processEvents()
        assert len(win.project.tracks[1].clips[0].keyframes) == 2
        assert win.inspector._pin_count_label.text() == "On Pin 2/2"

        # Scrub to midpoint (0.5s) -> Inspector reflects interpolated offset_x & preview repaints cleanly.
        win.timeline.set_playhead(v2_clip.timeline_start + 0.5, emit_signal=True)
        app.processEvents()
        expected_mid = 0.5 * (moved_x - 120.0)
        assert win.inspector._offset_x_spin.value() == pytest.approx(expected_mid, abs=1.5)
        win.timeline._canvas.repaint()
        overlay.repaint()
    finally:
        win.close()
        app.processEvents()


def _send_canvas_mouse(
    widget,
    ev_type: QEvent.Type,
    pos: QPointF,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    buttons: Qt.MouseButton = Qt.MouseButton.LeftButton,
    mods: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    ev = QMouseEvent(ev_type, pos, pos, button, buttons, mods)
    if ev_type == QEvent.Type.MouseButtonPress:
        widget.mousePressEvent(ev)
    elif ev_type == QEvent.Type.MouseMove:
        widget.mouseMoveEvent(ev)
    elif ev_type == QEvent.Type.MouseButtonRelease:
        widget.mouseReleaseEvent(ev)


def _wait_for_gen(win: MainWindow, app: QApplication, delivered: list[int], target_gen: int) -> None:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        app.processEvents()
        if any(g >= target_gen for g in delivered):
            app.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError(f"Timed out waiting for preview generation >= {target_gen}")


def test_live_animation_pins_position_size_and_opacity_workflow(tmp_path: Path) -> None:
    app = _get_app()
    project, media_list, _demo_dir = build_demo_project(tmp_path / "demo_live_pins")

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        win.resize(1200, 760)
        win.show()
        win.load_demo_result(project, media_list)
        app.processEvents()

        assert win.timeline._marker_btn.text() == "Ruler Marker (M)"
        assert "position, size & opacity" in win.inspector._pins_title_label.text().lower()
        assert "no pins" in win.inspector._pin_status_label.text().lower()

        tc = win.timeline._canvas
        # Click directly on V2 clip bar (visual index 2) at t=0.5s -> moves playhead to ~0.5s while keeping V2 selected.
        x_05 = win.timeline.scale.time_to_x(0.5)
        top_v2, bot_v2 = tc._track_y_bounds(2)
        pos_v2_05 = QPointF(x_05, (top_v2 + bot_v2) * 0.5)
        _send_canvas_mouse(tc, QEvent.Type.MouseButtonPress, pos_v2_05)
        _send_canvas_mouse(tc, QEvent.Type.MouseButtonRelease, pos_v2_05, buttons=Qt.MouseButton.NoButton)
        app.processEvents()

        v2_clip = win.project.tracks[1].clips[0]
        assert win.timeline.selected_clip_id == v2_clip.id
        assert win.timeline.playhead_seconds == pytest.approx(0.5, abs=0.05)

        # Pin at t=0.5s with 100% opacity.
        win.inspector._opacity_spin.setValue(100.0)
        app.processEvents()
        win.inspector._pin_add_btn.click()
        app.processEvents()
        assert len(v2_clip.keyframes) == 1
        assert v2_clip.keyframes[0].opacity == pytest.approx(1.0)
        assert "on pin" in win.inspector._pin_status_label.text().lower()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        frame_05 = _grab_preview_rgb(win, app)

        # Click-drag (>3px) in empty V4 lane (visual index 0) to scrub to t=2.0s while preserving selection!
        top_v4, bot_v4 = tc._track_y_bounds(0)
        y_v4 = (top_v4 + bot_v4) * 0.5
        p_drag0 = QPointF(win.timeline.scale.time_to_x(1.0), y_v4)
        p_drag1 = QPointF(win.timeline.scale.time_to_x(2.0), y_v4)
        _send_canvas_mouse(tc, QEvent.Type.MouseButtonPress, p_drag0)
        _send_canvas_mouse(tc, QEvent.Type.MouseMove, p_drag1)
        _send_canvas_mouse(tc, QEvent.Type.MouseButtonRelease, p_drag1, buttons=Qt.MouseButton.NoButton)
        app.processEvents()
        assert win.timeline.selected_clip_id == v2_clip.id
        assert win.timeline.playhead_seconds == pytest.approx(2.0, abs=0.05)

        # Adjust Offset X to 180px and Opacity to 20% -> auto-upserts 2nd pin at t=2.0s.
        win.inspector._offset_x_spin.setValue(180.0)
        win.inspector._opacity_spin.setValue(20.0)
        app.processEvents()
        assert len(v2_clip.keyframes) == 2
        assert v2_clip.keyframes[1].opacity == pytest.approx(0.2)
        assert v2_clip.keyframes[1].offset_x == pytest.approx(180.0)
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        frame_20 = _grab_preview_rgb(win, app)

        # Scrub to midpoint t=1.25s -> Inspector shows ~60% opacity, ~90px offset_x, "Interpolated", and distinct frame.
        win.timeline.set_playhead(1.25, emit_signal=True)
        app.processEvents()
        assert "interpolated" in win.inspector._pin_status_label.text().lower()
        assert win.inspector._opacity_spin.value() == pytest.approx(60.0, abs=2.0)
        assert win.inspector._offset_x_spin.value() == pytest.approx(90.0, abs=2.0)
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        frame_125 = _grab_preview_rgb(win, app)

        assert float(np.abs(frame_125 - frame_05).mean()) > 4.0
        assert float(np.abs(frame_20 - frame_125).mean()) > 4.0

        # Ruler snap near clip end (2.97s -> snaps to 3.0s): preview must NOT black out & overlay stays active.
        x_end = win.timeline.scale.time_to_x(2.97)
        _send_canvas_mouse(tc, QEvent.Type.MouseButtonPress, QPointF(x_end, 14.0))
        _send_canvas_mouse(tc, QEvent.Type.MouseButtonRelease, QPointF(x_end, 14.0), buttons=Qt.MouseButton.NoButton)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        assert win.timeline.playhead_seconds == pytest.approx(3.0)
        assert win.preview_panel.overlay._active_selected_clip_widget_rect() is not None
        if not win.preview_panel.is_using_cpu_fallback:
            assert len(win.preview_panel._gl_canvas._layers) == 2

        # Safeguard 1: dragging a selected 0%-opacity clip on PreviewOverlayWidget moves it without deselecting.
        win.timeline.set_playhead(2.0, emit_signal=True)
        win.inspector._opacity_spin.setValue(0.0)
        app.processEvents()
        overlay = win.preview_panel.overlay
        cw, ch = win.project.resolution.dimensions
        cx0, cy0 = cw * 0.5 + 180.0, ch * 0.5
        op0 = QPointF(*canvas_to_widget(cx0, cy0, overlay.width(), overlay.height(), cw, ch))
        op1 = QPointF(*canvas_to_widget(cx0 - 60.0, cy0, overlay.width(), overlay.height(), cw, ch))
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonPress, op0)
        _send_overlay_mouse(overlay, QEvent.Type.MouseMove, op1)
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonRelease, op1, buttons=Qt.MouseButton.NoButton)
        app.processEvents()
        assert win.timeline.selected_clip_id == v2_clip.id
        assert v2_clip.keyframes[1].offset_x < 150.0
    finally:
        win.close()
        app.processEvents()


def test_toolbar_add_pin_auto_select_inspector_visibility_and_gl_playback(tmp_path: Path) -> None:
    app = _get_app()
    project, media_list, _demo_dir = build_demo_project(tmp_path / "demo_pin_ux")

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        win.resize(1280, 720)
        win.show()
        win.load_demo_result(project, media_list)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        # Window must fit cleanly inside 1280x720 with Animation Pins visible (not clipped) in Inspector.
        assert win.width() == 1280
        assert win.height() == 720
        vp = win.inspector._scroll_area.viewport()
        pin_btn = win.inspector._pin_add_btn
        top_in_vp = pin_btn.mapTo(vp, pin_btn.rect().topLeft()).y()
        bot_in_vp = pin_btn.mapTo(vp, pin_btn.rect().bottomLeft()).y()
        assert pin_btn.isVisible() is True
        assert 0 <= top_in_vp < bot_in_vp <= vp.height()

        add_pin_btn = win.timeline._add_pin_btn
        assert add_pin_btn.text() == "◆ Add Pin (K)"
        assert add_pin_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert add_pin_btn.isEnabled() is True

        tc = win.timeline._canvas
        # Ruler Marker (M) at t=0.0s must paint unmistakable visible pixels immediately.
        win.timeline.set_playhead(0.0, emit_signal=True)
        app.processEvents()
        before_ruler = tc.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        win.timeline._marker_btn.click()
        app.processEvents()
        after_ruler = tc.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        b_arr = np.frombuffer(
            before_ruler.constBits(),
            dtype=np.uint8,
            count=before_ruler.height() * before_ruler.bytesPerLine(),
        ).reshape(before_ruler.height(), before_ruler.bytesPerLine())[:RULER_HEIGHT_PX, : before_ruler.width() * 4]
        a_arr = np.frombuffer(
            after_ruler.constBits(),
            dtype=np.uint8,
            count=after_ruler.height() * after_ruler.bytesPerLine(),
        ).reshape(after_ruler.height(), after_ruler.bytesPerLine())[:RULER_HEIGHT_PX, : after_ruler.width() * 4]
        diff_mask = np.abs(
            a_arr.reshape(RULER_HEIGHT_PX, after_ruler.width(), 4)[..., :3].astype(np.int16)
            - b_arr.reshape(RULER_HEIGHT_PX, before_ruler.width(), 4)[..., :3].astype(np.int16)
        ).sum(axis=2) > 20
        assert int(diff_mask.sum()) >= 60
        win.undo_stack.undo()
        app.processEvents()

        # Safeguard 1: When timeline is compact (~180px canvas), vertical scroll reaches A1 & A2 cleanly.
        main_splitter = win.centralWidget()
        assert isinstance(main_splitter, QSplitter)
        orig_sizes = main_splitter.sizes()
        main_splitter.setSizes([500, 200])
        app.processEvents()
        assert win.timeline._vscroll.maximum() > 0
        win.timeline._vscroll.setValue(win.timeline._vscroll.maximum())
        app.processEvents()
        a1_top, a1_bot = tc._track_y_bounds(4)
        a2_top, a2_bot = tc._track_y_bounds(5)
        assert a1_top >= RULER_HEIGHT_PX - 1.0 and a2_bot <= tc.height() + 1.0
        assert a2_top > a1_top
        win.timeline._vscroll.setValue(0)
        main_splitter.setSizes(orig_sizes)
        app.processEvents()

        # Safeguard 2: Auto-select skips hidden tracks (V2 hidden -> K selects V1), and QLineEdit blocks K.
        v1_clip = win.project.tracks[0].clips[0]
        v2_track = win.project.tracks[1]
        v2_clip = v2_track.clips[0]
        win.timeline.toggle_track_visible(v2_track.id)
        win.timeline.select_clip(None)
        win.timeline.set_playhead(0.4, emit_signal=True)
        app.processEvents()

        blocker_edit = QLineEdit(win)
        blocker_edit.show()
        blocker_edit.setFocus()
        app.processEvents()
        assert win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_K, Qt.KeyboardModifier.NoModifier)) is False
        assert v1_clip.keyframes == []
        win.setFocus()
        blocker_edit.deleteLater()
        app.processEvents()

        assert win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_K, Qt.KeyboardModifier.NoModifier)) is True
        app.processEvents()
        assert win.timeline.selected_clip_id == v1_clip.id
        assert len(v1_clip.keyframes) == 1
        assert v2_clip.keyframes == []
        win.undo_stack.undo()  # undo V1 pin
        win.undo_stack.undo()  # undo V2 hide
        app.processEvents()

        # Step 3.2: With nothing manually selected, seek to t=0.4s and click Timeline Add Pin (K).
        win.timeline.select_clip(None)
        win.timeline.set_playhead(0.4, emit_signal=True)
        app.processEvents()
        add_pin_btn.click()
        app.processEvents()

        v2_clip = win.project.tracks[1].clips[0]
        assert win.timeline.selected_clip_id == v2_clip.id
        assert len(v2_clip.keyframes) == 1
        assert v2_clip.keyframes[0].opacity == pytest.approx(1.0)
        assert "Pinned V2" in win.statusBar().currentMessage()

        # Step 3.3: Seek to t=2.0s and change Inspector Opacity to 15% and Offset X to +150 -> auto Pin 2.
        win.timeline.set_playhead(2.0, emit_signal=True)
        app.processEvents()
        win.inspector._opacity_spin.setValue(15.0)
        win.inspector._offset_x_spin.setValue(150.0)
        app.processEvents()
        assert len(v2_clip.keyframes) == 2
        assert v2_clip.keyframes[1].opacity == pytest.approx(0.15)
        assert v2_clip.keyframes[1].offset_x == pytest.approx(150.0)

        # Safeguard 3: Left-clicking Pin 1 diamond with 10px jitter jumps to 0.4s WITHOUT dragging clip!
        top_v2, _bot_v2 = tc._track_y_bounds(2)
        rect_v2 = tc._clip_rect(v2_clip, top_v2)
        kx1, ky1 = tc._diamond_center(v2_clip, rect_v2, v2_clip.keyframes[0])
        _send_canvas_mouse(tc, QEvent.Type.MouseButtonPress, QPointF(kx1, ky1))
        _send_canvas_mouse(tc, QEvent.Type.MouseMove, QPointF(kx1 + 10.0, ky1))
        _send_canvas_mouse(
            tc,
            QEvent.Type.MouseButtonRelease,
            QPointF(kx1 + 10.0, ky1),
            buttons=Qt.MouseButton.NoButton,
        )
        app.processEvents()
        assert win.timeline.playhead_seconds == pytest.approx(0.4, abs=1e-3)
        assert v2_clip.timeline_start == pytest.approx(0.0, abs=1e-6)

        # Diamond context-menu delete action removes pin cleanly and is undoable.
        assert win.timeline.delete_clip_keyframe_at_time(v2_clip.id, 2.0) is True
        assert len(v2_clip.keyframes) == 1
        win.undo_stack.undo()
        app.processEvents()
        v2_clip = win.project.tracks[1].clips[0]
        assert len(v2_clip.keyframes) == 2

        # Step 3.4a: Grab real GLPreviewWidget framebuffers during paused scrubbing at 0.4s, 1.2s, 2.0s.
        assert win.preview_panel.is_using_cpu_fallback is False
        scrub_frames: list[np.ndarray] = []
        for ts in (0.4, 1.2, 2.0):
            win.timeline.set_playhead(ts, emit_signal=True)
            app.processEvents()
            _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
            scrub_frames.append(_grab_preview_rgb(win, app))

        f04, f12, f20 = scrub_frames
        assert float(np.abs(f12 - f04).mean()) > 8.0
        assert float(np.abs(f20 - f12).mean()) > 8.0
        assert float(np.abs(f20 - f04).mean()) > 15.0

        # Position shift + opacity drop checks mapped via canvas_to_widget (accounting for pillarboxing):
        # At t=0.4s (scale=0.85, offset_x=0), V2 spans canvas x=[96..1184]; at t=2.0s (+150px), x=[246..1280+].
        # On testsrc2: left strip [110..220] has B=0 base (loses V2 blue), right strip [1195..1255] has R=0 cyan base (gains V2 red),
        # and center [500..780] loses overall brightness strictly as opacity fades 100% -> 57.5% -> 15%.
        fh, fw = f04.shape[:2]
        cw, ch = win.project.resolution.dimensions
        ly0 = int(canvas_to_widget(0.0, 120.0, fw, fh, cw, ch)[1])
        ly1 = int(canvas_to_widget(0.0, 600.0, fw, fh, cw, ch)[1])
        lx0 = int(canvas_to_widget(110.0, 0.0, fw, fh, cw, ch)[0])
        lx1 = int(canvas_to_widget(220.0, 0.0, fw, fh, cw, ch)[0])
        cx0 = int(canvas_to_widget(500.0, 0.0, fw, fh, cw, ch)[0])
        cx1 = int(canvas_to_widget(780.0, 0.0, fw, fh, cw, ch)[0])
        rx0 = int(canvas_to_widget(1195.0, 0.0, fw, fh, cw, ch)[0])
        rx1 = int(canvas_to_widget(1255.0, 0.0, fw, fh, cw, ch)[0])
        assert f04[ly0:ly1, lx0:lx1, 2].mean() > f20[ly0:ly1, lx0:lx1, 2].mean() + 25.0
        assert f12[ly0:ly1, rx0:rx1, 0].mean() > f04[ly0:ly1, rx0:rx1, 0].mean() + 15.0
        assert f04[ly0:ly1, cx0:cx1].mean() > f12[ly0:ly1, cx0:cx1].mean() > f20[ly0:ly1, cx0:cx1].mean()

        # Step 3.4b: Grab real GLPreviewWidget framebuffers during live play() playback across 0.4s -> 1.2s -> 2.0s.
        win.timeline.set_playhead(0.32, emit_signal=True)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        win.preview_panel.play()
        try:
            play_frames: list[np.ndarray] = []
            for target_t in (0.35, 1.15, 1.95):
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline:
                    app.processEvents()
                    if win.preview_panel.playhead_seconds >= target_t:
                        break
                    time.sleep(0.01)
                assert win.preview_panel.playhead_seconds >= target_t
                _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
                play_frames.append(_grab_preview_rgb(win, app))
        finally:
            win.preview_panel.pause()

        p04, p12, p20 = play_frames
        assert float(np.abs(p12 - p04).mean()) > 8.0
        assert float(np.abs(p20 - p12).mean()) > 6.0
        assert float(np.abs(p20 - p04).mean()) > 15.0
        ph, pw = p04.shape[:2]
        ply0 = int(canvas_to_widget(0.0, 120.0, pw, ph, cw, ch)[1])
        ply1 = int(canvas_to_widget(0.0, 600.0, pw, ph, cw, ch)[1])
        plx0 = int(canvas_to_widget(110.0, 0.0, pw, ph, cw, ch)[0])
        plx1 = int(canvas_to_widget(220.0, 0.0, pw, ph, cw, ch)[0])
        pcx0 = int(canvas_to_widget(500.0, 0.0, pw, ph, cw, ch)[0])
        pcx1 = int(canvas_to_widget(780.0, 0.0, pw, ph, cw, ch)[0])
        prx0 = int(canvas_to_widget(1195.0, 0.0, pw, ph, cw, ch)[0])
        prx1 = int(canvas_to_widget(1255.0, 0.0, pw, ph, cw, ch)[0])
        assert p04[ply0:ply1, plx0:plx1, 2].mean() > p20[ply0:ply1, plx0:plx1, 2].mean() + 25.0
        assert p12[ply0:ply1, prx0:prx1, 0].mean() > p04[ply0:ply1, prx0:prx1, 0].mean() + 15.0
        assert p04[ply0:ply1, pcx0:pcx1].mean() > p12[ply0:ply1, pcx0:pcx1].mean() > p20[ply0:ply1, pcx0:pcx1].mean()
    finally:
        win.close()
        app.processEvents()


def test_1280x720_height_budget_callout_pin_drop_gl_preview_and_undo(tmp_path: Path) -> None:
    app = _get_app()
    project, media_list, _demo_dir = build_demo_project(tmp_path / "demo_m3b")

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        # Guardrail #8: 1280x720 Window Height Budget
        assert win.minimumSizeHint().height() <= 700
        win.resize(1280, 720)
        win.show()
        win.load_demo_result(project, media_list)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        pin_btn = win.preview_panel._callout_pin_btn
        assert pin_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert pin_btn.isCheckable() is True
        assert pin_btn.isChecked() is False

        win.timeline.set_playhead(0.5, emit_signal=True)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        before_rgb = _grab_preview_rgb(win, app)

        # Arm Callout Pin mode -> overlay switches to CrossCursor -> click canvas to drop pin
        pin_btn.click()
        app.processEvents()
        assert win.preview_panel.is_callout_drop_armed is True
        overlay = win.preview_panel.overlay
        assert overlay.cursor().shape() == Qt.CursorShape.CrossCursor

        cw, ch = win.project.resolution.dimensions
        drop_pos = QPointF(*canvas_to_widget(cw * 0.5, ch * 0.5, overlay.width(), overlay.height(), cw, ch))
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonPress, drop_pos)
        app.processEvents()

        assert len(win.project.callouts) == 1
        callout = win.project.callouts[0]
        assert callout.timeline_start == pytest.approx(0.5)
        assert win.timeline.selected_callout_id == callout.id
        assert win.preview_panel.is_callout_drop_armed is False
        assert win.inspector._callout_text_edit.hasFocus() is True
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        pin_badge_rgb = _grab_preview_rgb(win, app)

        # Safeguard 2: Delete, Backspace, and P must NOT trigger global actions while editing text
        assert win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier)) is False
        assert win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)) is False
        assert win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_P, Qt.KeyboardModifier.NoModifier)) is False
        assert len(win.project.callouts) == 1
        assert win.preview_panel.is_callout_drop_armed is False

        # Edit callout label and style in Inspector -> updates GLPreviewWidget framebuffer
        win.inspector._callout_text_edit.setText("Montréal • 9:16")
        pill_idx = win.inspector._callout_style_combo.findData(CalloutStyle.STORY_PILL.value)
        assert pill_idx >= 0
        win.inspector._callout_style_combo.setCurrentIndex(pill_idx)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        after_rgb = _grab_preview_rgb(win, app)
        assert callout.style is CalloutStyle.STORY_PILL
        assert callout.text == "Montréal • 9:16"
        fh, fw = after_rgb.shape[:2]
        cx0, cy0 = canvas_to_widget(cw * 0.5 - 120.0, ch * 0.5 - 40.0, fw, fh, cw, ch)
        cx1, cy1 = canvas_to_widget(cw * 0.5 + 120.0, ch * 0.5 + 40.0, fw, fh, cw, ch)
        center_delta_drop = float(np.abs(after_rgb[int(cy0):int(cy1), int(cx0):int(cx1)] - before_rgb[int(cy0):int(cy1), int(cx0):int(cx1)]).mean())
        center_delta_style = float(np.abs(after_rgb[int(cy0):int(cy1), int(cx0):int(cx1)] - pin_badge_rgb[int(cy0):int(cy1), int(cx0):int(cx1)]).mean())
        assert center_delta_drop > 15.0
        assert center_delta_style > 10.0

        # Timeline Callouts lane drag + trim
        tc = win.timeline._canvas
        ctop, cbot = tc._callout_lane_y_bounds()
        cy = (ctop + cbot) * 0.5
        p_start = QPointF(win.timeline.scale.time_to_x(callout.timeline_start + 0.5), cy)
        p_move = QPointF(win.timeline.scale.time_to_x(callout.timeline_start + 1.0), cy)
        _send_canvas_mouse(tc, QEvent.Type.MouseButtonPress, p_start)
        _send_canvas_mouse(tc, QEvent.Type.MouseMove, p_move)
        _send_canvas_mouse(tc, QEvent.Type.MouseButtonRelease, p_move, buttons=Qt.MouseButton.NoButton)
        app.processEvents()
        assert win.project.callouts[0].timeline_start > 0.8

        # Ctrl+Z cleanly undoes timeline move, style, text edits, and drop
        win.undo_stack.undo()  # undo timeline move
        assert win.project.callouts[0].timeline_start == pytest.approx(0.5)
        while win.undo_stack.canUndo():
            win.undo_stack.undo()
        app.processEvents()
        assert len(win.project.callouts) == 0
    finally:
        win.close()
        app.processEvents()


def test_ai_cutout_worker_target_safety_cache_reuse_undo_and_live_neon_gl_preview(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    from layercut.ai import MatteProgress, matte_cache_path, write_grayscale_mp4
    from layercut.core.editing import split_clip_at_playhead

    app = _get_app()
    project, media_list, _demo_dir = build_demo_project(tmp_path / "demo_m4_ai")
    v1_clip = project.tracks[0].clips[0]
    v2_clip = project.tracks[1].clips[0]
    assert v2_clip.source_path != v1_clip.source_path

    # Mock MatteEngine that pauses briefly so we can switch selection to V1 mid-flight (Safeguard #1).
    worker_started = __import__("threading").Event()
    allow_finish = __import__("threading").Event()
    engine_runs = {"count": 0}

    class _MockMatteEngine:
        @property
        def active_provider_label(self) -> str:
            return "GPU (DirectML)"

        def generate_matte(
            self,
            source_path,
            output_matte_path,
            *,
            media_info=None,
            on_progress=None,
            cancel_event=None,
        ):
            del source_path, media_info, cancel_event
            engine_runs["count"] += 1
            worker_started.set()
            allow_finish.wait(timeout=4.0)
            yy, xx = np.mgrid[0:180, 0:320].astype(np.float32)
            circle = np.rint(
                np.clip(1.0 - (np.hypot(xx - 160.0, yy - 90.0) - 45.0), 0.0, 1.0) * 255.0
            ).astype(np.uint8)
            out = write_grayscale_mp4(output_matte_path, [circle] * 30, fps=30.0)
            if on_progress is not None:
                on_progress(
                    MatteProgress(
                        stage="inferring",
                        frame_index=30,
                        total_frames=30,
                        fraction=1.0,
                        fps=60.0,
                        eta_seconds=0.0,
                        provider_label="GPU (DirectML)",
                    )
                )
            return out

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        # Guardrail #8: height budget and Animation Pins visibility at 1280x720
        assert win.minimumSizeHint().height() <= 700
        win.resize(1280, 720)
        win.show()
        win.load_demo_result(project, media_list)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        vp = win.inspector._scroll_area.viewport()
        pin_btn = win.inspector._pin_add_btn
        assert 0 <= pin_btn.mapTo(vp, pin_btn.rect().topLeft()).y() < pin_btn.mapTo(vp, pin_btn.rect().bottomLeft()).y() <= vp.height()

        # Verify NoFocus on new AI Inspector controls
        for w in (
            win.inspector._ai_generate_btn,
            win.inspector._ai_enabled_check,
            win.inspector._ai_cancel_btn,
            win.inspector._remove_bg_check,
            win.inspector._outline_enabled_check,
            win.inspector._outline_color_pick_btn,
            win.inspector._outline_thickness_slider,
            win.inspector._outline_glow_slider,
            win.inspector._outline_opacity_slider,
            win.inspector._matte_threshold_slider,
        ):
            assert w.focusPolicy() == Qt.FocusPolicy.NoFocus

        win.inspector.set_matte_engine_factory(_MockMatteEngine)
        # Ensure clean disk cache slot for V2 so mock engine actually executes.
        v2_info = win.media_bin.lookup(v2_clip.source_path)
        expected_cache = matte_cache_path(
            v2_clip.source_path,
            rotation=v2_info.rotation if v2_info else 0,
            is_image=False,
        )
        expected_cache.unlink(missing_ok=True)

        # Select V2, click Generate AI Cutout, then immediately switch selection to V1 mid-flight!
        win.timeline.select_clip(v2_clip.id)
        app.processEvents()
        win.inspector._ai_generate_btn.click()
        assert worker_started.wait(timeout=3.0)

        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        assert win.timeline.selected_clip_id == v1_clip.id

        allow_finish.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.project.tracks[1].clips[0].cutout.enabled:
                break
            time.sleep(0.01)

        # Safeguard #1: V2 got the matte, V1 stayed untouched and still selected!
        live_v1 = win.project.tracks[0].clips[0]
        live_v2 = win.project.tracks[1].clips[0]
        assert engine_runs["count"] == 1
        assert live_v2.cutout.enabled is True
        assert live_v2.cutout.matte_path == str(expected_cache)
        assert live_v1.cutout.enabled is False
        assert live_v1.cutout.matte_path == ""
        assert win.timeline.selected_clip_id == live_v1.id

        # Reselect V2, set Normal blend, capture cutout-only GL frame, then enable Neon Outline + Magenta & Thickness -> GL changes!
        win.timeline.select_clip(live_v2.id)
        app.processEvents()
        norm_idx = win.inspector._blend_combo.findData(BlendMode.NORMAL.value)
        assert norm_idx >= 0
        win.inspector._blend_combo.setCurrentIndex(norm_idx)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        cutout_rgb = _grab_preview_rgb(win, app)

        win.inspector._outline_enabled_check.setChecked(True)
        win.inspector._outline_color_btns[1].click()  # Magenta #ff00aa
        win.inspector._outline_thickness_spin.setValue(12)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        neon_rgb = _grab_preview_rgb(win, app)

        assert float(np.abs(neon_rgb - cutout_rgb).mean()) > 1.5
        assert float(np.abs(neon_rgb - cutout_rgb).max()) > 80.0
        magenta_pixels = (neon_rgb[..., 0] > 180) & (neon_rgb[..., 2] > 120) & (neon_rgb[..., 1] < 90)
        assert int(magenta_pixels.sum()) > 100

        # Toggling outline during playback must NOT trigger audio resync!
        win.preview_panel.play()
        resyncs = win.preview_panel._audio_player.resync_count
        win.inspector._outline_color_btns[0].click()  # Cyan #00f5ff
        app.processEvents()
        assert win.preview_panel._audio_player.resync_count == resyncs
        win.preview_panel.pause()

        # Undo/Redo works cleanly; splitting preserves cutout & disabling + clicking Apply reuses cache instantly!
        win.undo_stack.undo()
        assert win.project.tracks[1].clips[0].cutout.outline_color == "#ff00aa"
        split_clip_at_playhead(win.project, win.project.tracks[1].clips[0].id, 1.5)
        right_half = win.project.tracks[1].clips[1]
        right_half.cutout.enabled = False
        right_half.cutout.matte_path = ""
        win.timeline.select_clip(right_half.id)
        app.processEvents()
        win.inspector._ai_generate_btn.click()
        app.processEvents()
        assert right_half.cutout.enabled is True
        assert right_half.cutout.matte_path == str(expected_cache)
        assert engine_runs["count"] == 1  # Instant disk-cache hit, no second inference!
    finally:
        win.close()
        app.processEvents()
        expected_cache_cleanup = locals().get("expected_cache")
        if expected_cache_cleanup is not None:
            expected_cache_cleanup.unlink(missing_ok=True)
